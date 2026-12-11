//! Savestates of the kernel side of the console: both cores, the kernel
//! (address space, allocators, objects, handles, threads, the timed event
//! queue, the process), every HLE service and the system clocks.
//! Physical memory and the GPU are saved by the console (`N3ds`).
//!
//! Loading is two-step: `read_state` parses and checks everything into a
//! `Restored` without touching the running system, `apply_state` then
//! swaps it in, so a refused state leaves the machine as it was. The
//! cores' code caches and recompiled blocks are dropped on apply.

use super::hle::Services;
use super::hle::hid::Inputs;
use super::object::{
    HandleTable, KObject, ObjId, Objects, read_obj, read_str, write_obj, write_str,
};
use super::state::Process;
use super::thread::{Context, Ev, Status, Thread, Wait, WaitKind};
use super::vm::{Memory, PageAllocator};
use super::{GxBackend, System};
use aruan_arm11::Arm11;
use aruan_snap::{Reader, Result, Writer};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const VERSION: u8 = 1;

/// A parsed kernel-side state, ready to be applied.
pub struct Restored {
    cores: Vec<Vec<u8>>,
    map: Vec<(u32, u32)>,
    app_heap: PageAllocator,
    sys_heap: PageAllocator,
    system_region: PageAllocator,
    objects: Objects,
    handles: HandleTable,
    threads: Vec<Thread>,
    time: u64,
    queue: BinaryHeap<Reverse<(u64, u64, Ev)>>,
    seq: u64,
    proc: Process,
    current: [Option<usize>; 2],
    next_thread_id: u32,
    tls_slots: Vec<bool>,
    config_pa: u32,
    shared_page_pa: u32,
    boot_unix_ms: u64,
    resource_limit: Option<ObjId>,
    services: Services,
    inputs: Inputs,
    clocks: [u64; 9],
}

fn status_code(s: Status) -> u8 {
    match s {
        Status::Ready => 0,
        Status::Running => 1,
        Status::Waiting => 2,
        Status::Dead => 3,
    }
}

fn save_thread(w: &mut Writer, t: &Thread) {
    w.u32(t.id);
    w.u32(t.obj);
    w.u8(t.priority);
    w.u8(t.core as u8);
    w.u8(status_code(t.status));
    w.u32s(&t.ctx.r);
    w.u32(t.ctx.cpsr);
    w.u32s(&t.ctx.s);
    w.u32(t.ctx.fpscr);
    w.u32(t.tls);
    w.u32(t.entry);
    w.u32(t.stack_top);
    w.bool(t.wait.is_some());
    if let Some(wt) = &t.wait {
        match &wt.kind {
            WaitKind::Objects { objs, all, index } => {
                w.u8(0);
                w.u32s(objs);
                w.bool(*all);
                w.bool(*index);
            }
            WaitKind::Sleep => w.u8(1),
            WaitKind::Arbiter { arbiter, addr } => {
                w.u8(2);
                w.u32(*arbiter);
                w.u32(*addr);
            }
        }
        w.u64(wt.seq);
        w.bool(wt.deadline.is_some());
        w.u64(wt.deadline.unwrap_or(0));
    }
    w.u64(t.ready_seq);
    w.u32s(&t.held);
    w.bool(t.fault.is_some());
    write_str(w, t.fault.as_deref().unwrap_or(""));
    w.u64(t.executed);
    w.u32(t.last_svc);
    w.u64(t.svcs);
}

fn fixed<const N: usize>(v: Vec<u32>) -> Result<[u32; N]> {
    v.try_into()
        .map_err(|_| "savestate size mismatch".to_string())
}

fn load_thread(r: &mut Reader) -> Result<Thread> {
    let id = r.u32()?;
    let obj = r.u32()?;
    let priority = r.u8()?;
    let core = r.u8()? as usize;
    let status = match r.u8()? {
        0 => Status::Ready,
        1 => Status::Running,
        2 => Status::Waiting,
        3 => Status::Dead,
        _ => return Err("savestate: bad thread status".into()),
    };
    let ctx = Context {
        r: fixed(r.u32s()?)?,
        cpsr: r.u32()?,
        s: fixed(r.u32s()?)?,
        fpscr: r.u32()?,
    };
    let tls = r.u32()?;
    let entry = r.u32()?;
    let stack_top = r.u32()?;
    let wait = if r.bool()? {
        let kind = match r.u8()? {
            0 => WaitKind::Objects {
                objs: r.u32s()?,
                all: r.bool()?,
                index: r.bool()?,
            },
            1 => WaitKind::Sleep,
            2 => WaitKind::Arbiter {
                arbiter: r.u32()?,
                addr: r.u32()?,
            },
            _ => return Err("savestate: bad wait".into()),
        };
        let seq = r.u64()?;
        let has = r.bool()?;
        let d = r.u64()?;
        Some(Wait {
            kind,
            seq,
            deadline: has.then_some(d),
        })
    } else {
        None
    };
    let ready_seq = r.u64()?;
    let held = r.u32s()?;
    let has_fault = r.bool()?;
    let f = read_str(r)?;
    Ok(Thread {
        id,
        obj,
        priority,
        core,
        status,
        ctx,
        tls,
        entry,
        stack_top,
        wait,
        ready_seq,
        held,
        fault: has_fault.then_some(f),
        executed: r.u64()?,
        last_svc: r.u32()?,
        svcs: r.u64()?,
    })
}

fn save_ev(w: &mut Writer, ev: &Ev) {
    match *ev {
        Ev::Timeout { thread, wait } => {
            w.u8(0);
            w.u64(thread as u64);
            w.u64(wait);
        }
        Ev::Timer { obj, generation } => {
            w.u8(1);
            w.u64(obj as u64);
            w.u64(generation as u64);
        }
    }
}

fn load_ev(r: &mut Reader) -> Result<Ev> {
    Ok(match r.u8()? {
        0 => Ev::Timeout {
            thread: r.u64()? as usize,
            wait: r.u64()?,
        },
        1 => Ev::Timer {
            obj: r.u64()? as ObjId,
            generation: r.u64()? as u32,
        },
        _ => return Err("savestate: bad kernel event".into()),
    })
}

fn save_inputs(w: &mut Writer, i: &Inputs) {
    w.u32(i.buttons);
    w.u16(i.circle.0 as u16);
    w.u16(i.circle.1 as u16);
    w.bool(i.touch.is_some());
    let (x, y) = i.touch.unwrap_or((0, 0));
    w.u16(x);
    w.u16(y);
    for v in i.accel.iter().chain(&i.gyro) {
        w.u16(*v as u16);
    }
    w.u32(i.slider.to_bits());
}

fn load_inputs(r: &mut Reader) -> Result<Inputs> {
    let buttons = r.u32()?;
    let circle = (r.u16()? as i16, r.u16()? as i16);
    let touched = r.bool()?;
    let t = (r.u16()?, r.u16()?);
    let mut accel = [0i16; 3];
    let mut gyro = [0i16; 3];
    for v in accel.iter_mut().chain(gyro.iter_mut()) {
        *v = r.u16()? as i16;
    }
    Ok(Inputs {
        buttons,
        circle,
        touch: touched.then_some(t),
        accel,
        gyro,
        slider: f32::from_bits(r.u32()?),
    })
}

fn opt_slot(w: &mut Writer, v: Option<usize>) {
    w.opt(v);
}

impl<G: GxBackend> System<G> {
    /// Everything but physical memory and the GPU.
    pub fn save_state(&self, w: &mut Writer) {
        w.u8(VERSION);
        let k = &self.k;
        w.bool(k.new_3ds);
        w.u32(k.app_mem_type);
        w.u32(self.cores.len() as u32);
        for c in &self.cores {
            let mut cw = Writer::new();
            c.save(&mut cw);
            w.bytes(&cw.buf);
        }
        k.mem.save_map(w);
        k.app_heap.save(w);
        k.sys_heap.save(w);
        k.system_region.save(w);
        k.objects.save(w);
        k.handles.save(w);
        w.u32(k.threads.len() as u32);
        for t in &k.threads {
            save_thread(w, t);
        }
        w.u64(k.time);
        let events: Vec<_> = k.queue.clone().into_sorted_vec();
        w.u32(events.len() as u32);
        for Reverse((at, seq, ev)) in events.iter().rev() {
            w.u64(*at);
            w.u64(*seq);
            save_ev(w, ev);
        }
        w.u64(k.seq);
        let p = &k.proc;
        w.u32(p.pid);
        w.u32(p.obj);
        w.u32(p.linear_base);
        w.u8(p.ideal_core as u8);
        w.bool(p.exited);
        w.bool(p.stop.is_some());
        write_str(w, p.stop.as_deref().unwrap_or(""));
        w.u64(p.created_tick);
        for c in k.current {
            opt_slot(w, c);
        }
        w.u32(k.next_thread_id);
        let tls: Vec<u8> = k.tls_slots.iter().map(|&b| b as u8).collect();
        w.bytes(&tls);
        w.u32(k.config_pa);
        w.u32(k.shared_page_pa);
        w.u64(k.boot_unix_ms);
        write_obj(w, k.resource_limit);
        self.services.save(w, k);
        save_inputs(w, &self.inputs);
        for v in self.clocks() {
            w.u64(v);
        }
    }

    fn clocks(&self) -> [u64; 9] {
        [
            self.now,
            self.frames,
            self.instructions,
            self.idle_ticks,
            self.cpi,
            self.slice,
            self.next_vblank,
            self.next_hid,
            self.next_audio,
        ]
    }

    /// Parses and checks a state written by `save_state`; nothing changes.
    pub fn read_state(&self, r: &mut Reader) -> Result<Restored> {
        if r.u8()? != VERSION {
            return Err("unsupported 3DS kernel state version".into());
        }
        let k = &self.k;
        if r.bool()? != k.new_3ds || r.u32()? != k.app_mem_type {
            return Err("savestate is from a different console setup".into());
        }
        let n = r.u32()? as usize;
        if n != self.cores.len() {
            return Err("savestate: core count differs".into());
        }
        let mut cores = Vec::with_capacity(n);
        for i in 0..n {
            let b = r.bytes()?;
            // Parse into a scratch core: a bad state fails here.
            Arm11::new(i).load(&mut Reader::new(&b))?;
            cores.push(b);
        }
        let map = Memory::read_map(r)?;
        let app_heap = k.app_heap.read(r)?;
        let sys_heap = k.sys_heap.read(r)?;
        let system_region = k.system_region.read(r)?;
        let objects = Objects::load(r)?;
        let handles = HandleTable::load(r)?;
        let nt = r.u32()? as usize;
        if nt > r.remaining() {
            return Err("savestate truncated".into());
        }
        let threads = (0..nt)
            .map(|_| load_thread(r))
            .collect::<Result<Vec<_>>>()?;
        let time = r.u64()?;
        let ne = r.u32()? as usize;
        if ne > r.remaining() {
            return Err("savestate truncated".into());
        }
        let mut queue = BinaryHeap::with_capacity(ne);
        for _ in 0..ne {
            let at = r.u64()?;
            let seq = r.u64()?;
            queue.push(Reverse((at, seq, load_ev(r)?)));
        }
        let seq = r.u64()?;
        let proc = Process {
            pid: r.u32()?,
            obj: r.u32()?,
            linear_base: r.u32()?,
            ideal_core: r.u8()? as usize,
            exited: r.bool()?,
            stop: {
                let some = r.bool()?;
                let s = read_str(r)?;
                some.then_some(s)
            },
            created_tick: r.u64()?,
        };
        let current = [r.opt()?, r.opt()?];
        let next_thread_id = r.u32()?;
        let tls_slots = r.bytes()?.iter().map(|&b| b != 0).collect();
        let config_pa = r.u32()?;
        let shared_page_pa = r.u32()?;
        let boot_unix_ms = r.u64()?;
        let resource_limit = read_obj(r)?;
        let services = Services::load(r, k)?;
        let inputs = load_inputs(r)?;
        let mut clocks = [0u64; 9];
        for c in clocks.iter_mut() {
            *c = r.u64()?;
        }

        // Cross-references must stay in range: the scheduler and the
        // services index with them.
        let nsvc = services.list.len();
        let bad = |m: &str| Err(format!("savestate: inconsistent {m}"));
        if !objects.iter().all(|o| o.refs_ok(threads.len(), nsvc)) {
            return bad("kernel objects");
        }
        for (i, t) in threads.iter().enumerate() {
            if t.core > 1 || t.priority > 0x3F {
                return bad("thread");
            }
            let own = matches!(objects.get(t.obj), Some(KObject::Thread(x)) if *x == i);
            if t.status != Status::Dead && !own {
                return bad("thread object");
            }
        }
        if current.iter().flatten().any(|&t| t >= threads.len()) {
            return bad("current thread");
        }
        for Reverse((_, _, ev)) in queue.iter() {
            if let Ev::Timeout { thread, .. } = ev
                && *thread >= threads.len()
            {
                return bad("event queue");
            }
        }
        let svc = &services;
        if svc.srv >= nsvc || svc.apt >= nsvc || svc.gsp >= nsvc || svc.dsp >= nsvc {
            return bad("service table");
        }
        if clocks[4] == 0 || clocks[5] == 0 {
            return bad("clock settings");
        }
        Ok(Restored {
            cores,
            map,
            app_heap,
            sys_heap,
            system_region,
            objects,
            handles,
            threads,
            time,
            queue,
            seq,
            proc,
            current,
            next_thread_id,
            tls_slots,
            config_pa,
            shared_page_pa,
            boot_unix_ms,
            resource_limit,
            services,
            inputs,
            clocks,
        })
    }

    /// Swaps a parsed state in. Physical memory must be restored before
    /// (the fast-memory table is rebuilt here from the page table).
    pub fn apply_state(&mut self, s: Restored) {
        for (c, b) in self.cores.iter_mut().zip(&s.cores) {
            // Checked by `read_state`; drops the code cache and the
            // recompiled blocks.
            let _ = c.load(&mut Reader::new(b));
            c.invalidate_all();
        }
        let k = &mut self.k;
        k.mem.set_map(&s.map);
        k.app_heap = s.app_heap;
        k.sys_heap = s.sys_heap;
        k.system_region = s.system_region;
        k.objects = s.objects;
        k.handles = s.handles;
        k.threads = s.threads;
        k.time = s.time;
        k.queue = s.queue;
        k.seq = s.seq;
        k.proc = s.proc;
        k.current = s.current;
        k.next_thread_id = s.next_thread_id;
        k.tls_slots = s.tls_slots;
        k.config_pa = s.config_pa;
        k.shared_page_pa = s.shared_page_pa;
        k.boot_unix_ms = s.boot_unix_ms;
        k.resource_limit = s.resource_limit;
        self.services = s.services;
        self.inputs = s.inputs;
        let [
            now,
            frames,
            instructions,
            idle,
            cpi,
            slice,
            vblank,
            hid,
            audio,
        ] = s.clocks;
        self.now = now;
        self.frames = frames;
        self.instructions = instructions;
        self.idle_ticks = idle;
        self.cpi = cpi;
        self.slice = slice;
        self.next_vblank = vblank;
        self.next_hid = hid;
        self.next_audio = audio;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::{BootOptions, ProcessParams, RecordingGx};
    use crate::n3ds::loader::{CodeImage, Segment};

    const TEXT: u32 = 0x0010_0000;
    const DATA: u32 = 0x0010_2000;

    fn seg(address: u32, words: &[u32]) -> Segment {
        let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Segment {
            address,
            size: data.len() as u32,
            pages: 1,
            data,
        }
    }

    /// Counts in a loop and sleeps 65 us per pass (kernel timeouts, the
    /// scheduler and the clocks all take part).
    fn boot() -> System {
        let code = [
            0xE3A0_5601, // mov r5, #0x100000
            0xE285_5A02, // add r5, r5, #0x2000
            0xE595_0000, // loop: ldr r0, [r5]
            0xE280_0001, // add r0, r0, #1
            0xE585_0000, // str r0, [r5]
            0xE3A0_0801, // mov r0, #0x10000 (ns)
            0xE3A0_1000, // mov r1, #0
            0xEF00_000A, // svc SleepThread
            0xEAFF_FFF8, // b loop
        ];
        let image = CodeImage {
            text: seg(TEXT, &code),
            ro: seg(0x0010_1000, &[0]),
            data: seg(DATA, &[0; 4]),
            bss_size: 0,
            entry: TEXT,
            stack_size: 0x4000,
        };
        let opts = BootOptions {
            save_root: std::env::temp_dir().join("aruannex-3ds-unit"),
            ..BootOptions::default()
        };
        System::boot_image(
            &image,
            Default::default(),
            ProcessParams::default(),
            opts,
            RecordingGx::default(),
        )
        .unwrap()
    }

    fn snapshot(sys: &System) -> (Vec<u8>, Vec<u8>) {
        let mut w = Writer::new();
        sys.save_state(&mut w);
        let mut m = Writer::new();
        sys.k.mem.phys.save(&mut m);
        (w.buf, m.buf)
    }

    #[test]
    fn kernel_state_resumes_exactly_and_refuses_damage() {
        let mut sys = boot();
        sys.run_ms(3);
        let count = sys.k.mem.read32(DATA).unwrap();
        assert!(count > 10, "the loop ran ({count})");
        let (state, mem) = snapshot(&sys);
        sys.run_ms(3);
        let after = snapshot(&sys);
        assert_ne!(after.1, mem);

        // Truncated states fail to parse and change nothing.
        for cut in [0, 1, 7, state.len() / 3, state.len() / 2, state.len() - 1] {
            assert!(sys.read_state(&mut Reader::new(&state[..cut])).is_err());
        }
        assert_eq!(snapshot(&sys), after);

        let parsed = sys.read_state(&mut Reader::new(&state)).unwrap();
        sys.k.mem.phys.load(&mut Reader::new(&mem)).unwrap();
        sys.apply_state(parsed);
        assert_eq!(sys.k.mem.read32(DATA), Some(count));
        assert_eq!(snapshot(&sys), (state, mem));
        sys.run_ms(3);
        assert_eq!(snapshot(&sys), after, "the same 3 ms after a load");
    }
}
