//! High-level emulation of the 3DS kernel (Horizon) and system services.
//!
//! Written from 3dbrew (memory layout and management, SVCs and their
//! register usage, kernel objects, IPC, thread-local storage,
//! configuration memory / shared page, each service's commands).
//!
//! [`System`] loads a title, creates its process (code, stack, TLS,
//! configuration memory, shared page, VRAM / DSP RAM mappings) and runs
//! its threads on two emulated ARM11 cores (0 = application core,
//! 1 = system core) in round-robin instruction slices on one global tick
//! counter (268,111,856 Hz). Within a core the scheduler is strict
//! priority (no time slicing); when no thread can run the clock jumps to
//! the next timed event. SVCs trap out of the CPU and are serviced here;
//! `SendSyncRequest` goes to HLE services (`hle`), which reach the GPU
//! through a [`gx::GxBackend`].

pub mod gx;
pub mod hle;
pub mod ipc;
pub mod object;
pub mod shared;
pub mod snapshot;
pub mod state;
pub mod svc;
pub mod thread;
pub mod trace;
pub mod vm;

pub use gx::{GxBackend, RecordingGx};
pub use hle::hid::{Inputs, button};

use crate::n3ds::loader::{Title, smdh};
use aruan_arm11::{Arm11, Exit};
use hle::Services;
use state::Kernel;
use std::fmt::Write as _;
use std::path::PathBuf;
use thread::{Context, Status};
use vm::{CpuBus, PAGE, perm, state as mstate};

/// ARM11 clock (CPU ticks per second, what svcGetSystemTick counts).
pub const TICKS_PER_SEC: u64 = 268_111_856;
/// Ticks per 59.83 Hz frame.
pub const FRAME_TICKS: u64 = 4_481_136;
/// CPU time an SVC costs (kernel entry, the call, return).
pub const SVC_TICKS: u64 = 256;
/// HID refresh period (about 4 ms).
pub const HID_TICKS: u64 = TICKS_PER_SEC / 250;
/// How long a service request keeps its client blocked (estimate: the
/// round trip through the kernel to a system module's thread and back).
/// HLE services answer at once, but on the console the client waits and
/// its core runs other threads meanwhile — code may rely on that order.
pub const IPC_REPLY_NS: i64 = 10_000;

/// Result codes used by the kernel.
pub mod result {
    pub const TIMEOUT: u32 = 0x0940_1BFE;
    pub const INVALID_HANDLE: u32 = 0xD8E0_07F7;
    pub const INVALID_ENUM: u32 = 0xD8E0_07ED;
    pub const OUT_OF_MEMORY: u32 = 0xC860_180A;
    pub const INVALID_ADDRESS: u32 = 0xE0E0_1BF5;
    pub const INVALID_ADDRESS_STATE: u32 = 0xE0A0_1BF5;
    pub const MISALIGNED_ADDRESS: u32 = 0xE0E0_1BF1;
    pub const MISALIGNED_SIZE: u32 = 0xE0E0_1BF2;
    pub const OUT_OF_RANGE: u32 = 0xE0E0_1BFD;
    pub const NOT_OWNER: u32 = 0xD8E0_041F;
    /// Stubbed / unsupported call.
    pub const STUB: u32 = 0xF8C0_07F4;
}

/// How to start a title.
pub struct BootOptions {
    /// Host directory for save data, extdata and the SD card.
    pub save_root: PathBuf,
    /// Run as a New 3DS (256 MiB FCRAM, CheckNew3DS = 1).
    pub new_3ds: bool,
    /// CPU ticks per executed instruction (the ARM11 does not retire one
    /// instruction per cycle; 2 is a fair average).
    pub ticks_per_instruction: u64,
    /// Instructions per scheduling slice.
    pub slice: u64,
}

impl Default for BootOptions {
    fn default() -> Self {
        BootOptions {
            save_root: std::env::temp_dir().join("aruannex-3ds"),
            new_3ds: false,
            ticks_per_instruction: 2,
            slice: 16_384,
        }
    }
}

/// Process parameters normally taken from the ExHeader.
#[derive(Clone, Copy, Debug)]
pub struct ProcessParams {
    /// Main thread priority.
    pub priority: u8,
    pub ideal_core: usize,
    /// APPMEMTYPE (old 3DS system mode).
    pub mem_type: u32,
    /// Kernel version the title was built for (major << 8 | minor).
    pub kernel_version: u32,
}

impl Default for ProcessParams {
    fn default() -> Self {
        ProcessParams {
            priority: 0x30,
            ideal_core: 0,
            mem_type: 0,
            kernel_version: 0x0237,
        }
    }
}

/// The emulated console running one title.
pub struct System<G: GxBackend = RecordingGx> {
    pub k: Kernel,
    pub cores: Vec<Arm11>,
    pub services: Services,
    pub gx: G,
    pub inputs: Inputs,
    /// Tick at the start of the current slice (all cores).
    pub now: u64,
    pub frames: u64,
    pub instructions: u64,
    pub idle_ticks: u64,
    cpi: u64,
    slice: u64,
    next_vblank: u64,
    next_hid: u64,
    next_audio: u64,
}

impl System<RecordingGx> {
    /// Boot a title with the recording GX backend.
    pub fn boot(title: &Title, opts: BootOptions) -> Result<Self, String> {
        Self::boot_with(title, opts, RecordingGx::default())
    }
}

impl<G: GxBackend> System<G> {
    pub fn boot_with(title: &Title, opts: BootOptions, gx: G) -> Result<Self, String> {
        let code = title.code.as_ref().ok_or("title has no code")?;
        let ex = title.exheader();
        let caps = ex.map(|e| &e.aci.arm11_local);
        let params = ProcessParams {
            priority: caps.map_or(0x30, |c| c.priority),
            ideal_core: caps.map_or(0, |c| c.ideal_processor as usize),
            mem_type: caps.map_or(0, |c| c.system_mode as u32),
            kernel_version: ex
                .and_then(|e| e.aci.kernel.kernel_version)
                .map_or(0x0200, |(a, b)| (a as u32) << 8 | b as u32),
        };
        let mut info = state::TitleInfo {
            program_id: title.program_id,
            product_code: title.product_code.clone(),
            name: title.name(smdh::LANG_ENGLISH),
            romfs: title.romfs.as_ref().map(|r| r.source().clone()),
            exefs: title.exefs().cloned(),
            region_bits: title.smdh.as_ref().map_or(0, |s| s.region_lockout),
            save_size: ex.map_or(0, |e| e.sci.save_data_size),
            ..Default::default()
        };
        if let Some(c) = caps {
            info.services = c.services.clone();
            info.extdata_id = c.storage.extdata_id;
        }
        Self::boot_image(code, info, params, opts, gx)
    }

    /// Boot a code image directly (tests, homebrew without a container).
    pub fn boot_image(
        code: &crate::n3ds::loader::CodeImage,
        mut info: state::TitleInfo,
        params: ProcessParams,
        opts: BootOptions,
        gx: G,
    ) -> Result<Self, String> {
        let mut k = Kernel::new(opts.new_3ds, params.mem_type);
        k.boot_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        shared::update_shared_page(&mut k);
        // LINEAR heap at 0x30000000 for titles built for kernel >= 2.44.
        k.proc.linear_base = if params.kernel_version >= 0x022C {
            state::LINEAR_NEW
        } else {
            state::LINEAR_OLD
        };
        k.proc.ideal_core = params.ideal_core.min(1);

        // Code segments.
        let seg = |k: &mut Kernel,
                   s: &crate::n3ds::loader::Segment,
                   extra: u32,
                   p: u8,
                   st: u8|
         -> Result<(), String> {
            let size = (s.size + extra).max(s.pages * PAGE).div_ceil(PAGE) * PAGE;
            if size == 0 {
                return Ok(());
            }
            k.map_private(s.address, size, p, st)
                .map_err(|e| format!("out of memory mapping code ({e:08X})"))?;
            k.mem.write_bytes(s.address, &s.data);
            Ok(())
        };
        seg(&mut k, &code.text, 0, perm::RX, mstate::CODE)?;
        seg(&mut k, &code.ro, 0, perm::R, mstate::CODE)?;
        seg(&mut k, &code.data, code.bss_size, perm::RW, mstate::PRIVATE)?;
        // Main thread stack below 0x10000000.
        let stack = code.stack_size.max(0x4000).div_ceil(PAGE) * PAGE;
        k.map_private(0x1000_0000 - stack, stack, perm::RW, mstate::LOCKED)
            .map_err(|_| "out of memory for the stack")?;

        info.save_root = opts.save_root.clone();
        k.info = info;
        let core = k.proc.ideal_core;
        k.create_thread(code.entry, 0, 0x1000_0000, params.priority.min(0x3F), core)
            .map_err(|e| format!("cannot create the main thread ({e:08X})"))?;

        let fm = k.mem.fastmem();
        let cores = (0..2)
            .map(|i| {
                let mut c = Arm11::new(i);
                // SAFETY: every fast-memory entry points into PhysMem's
                // boxed regions, which live (unmoved) as long as the
                // kernel that owns both them and these cores.
                unsafe { c.set_fastmem(fm.clone()) };
                c
            })
            .collect();
        Ok(System {
            k,
            cores,
            services: Services::new(),
            gx,
            inputs: Inputs::default(),
            now: 0,
            frames: 0,
            instructions: 0,
            idle_ticks: 0,
            cpi: opts.ticks_per_instruction.max(1),
            slice: opts.slice.max(64),
            next_vblank: FRAME_TICKS,
            next_hid: HID_TICKS,
            next_audio: hle::dsp::FRAME_TICKS,
        })
    }

    pub fn set_inputs(&mut self, i: Inputs) {
        self.inputs = i;
    }

    /// The same machine with its GX backend wrapped or replaced (probes
    /// time the backend calls of a machine loaded from a savestate).
    pub fn map_gx<H: GxBackend>(self, f: impl FnOnce(G) -> H) -> System<H> {
        System {
            k: self.k,
            cores: self.cores,
            services: self.services,
            gx: f(self.gx),
            inputs: self.inputs,
            now: self.now,
            frames: self.frames,
            instructions: self.instructions,
            idle_ticks: self.idle_ticks,
            cpi: self.cpi,
            slice: self.slice,
            next_vblank: self.next_vblank,
            next_hid: self.next_hid,
            next_audio: self.next_audio,
        }
    }

    /// CPU ticks per executed instruction (`BootOptions::
    /// ticks_per_instruction`; a savestate restores its own value).
    pub fn set_ticks_per_instruction(&mut self, cpi: u64) {
        self.cpi = cpi.max(1);
    }

    pub fn set_verbose(&mut self, on: bool) {
        self.k.trace.verbose = on;
    }

    /// False once the process exited or stopped (svcBreak, a fault).
    pub fn running(&self) -> bool {
        !self.k.proc.exited && self.k.proc.stop.is_none()
    }

    /// Why the process stopped, if it did.
    pub fn stop_reason(&self) -> Option<&str> {
        self.k.proc.stop.as_deref()
    }

    /// Emulate one frame (1/59.83 s).
    pub fn run_frame(&mut self) {
        self.run_ticks(FRAME_TICKS);
    }

    pub fn run_ms(&mut self, ms: u64) {
        self.run_ticks(ms * TICKS_PER_SEC / 1000);
    }

    fn next_timed(&self) -> u64 {
        let mut t = self.next_vblank.min(self.next_hid).min(self.next_audio);
        if let Some(e) = self.k.next_event() {
            t = t.min(e);
        }
        t
    }

    fn fire(&mut self, now: u64) {
        self.k.time = now;
        self.k.fire_due(now);
        if now >= self.next_hid {
            self.next_hid += HID_TICKS;
            let inputs = self.inputs;
            let i = self.services.hid;
            let hid: &mut hle::hid::Hid = self.services.get_mut(i);
            hid.update(&mut self.k, &inputs);
        }
        if now >= self.next_audio {
            self.next_audio += hle::dsp::FRAME_TICKS;
            let i = self.services.dsp;
            let dsp: &mut hle::dsp::Dsp = self.services.get_mut(i);
            dsp.frame(&mut self.k);
        }
        if now >= self.next_vblank {
            self.next_vblank += FRAME_TICKS;
            self.frames += 1;
            shared::update_shared_page(&mut self.k);
            let i = self.services.gsp;
            let gsp: &mut hle::gsp::Gsp = self.services.list[i]
                .as_any()
                .downcast_mut()
                .expect("gsp service");
            gsp.vblank(&mut self.k, &mut self.gx);
        }
    }

    /// Run `ticks` of emulated time.
    pub fn run_ticks(&mut self, ticks: u64) {
        let end = self.now + ticks;
        while self.now < end && self.running() {
            self.fire(self.now);
            let next = self.next_timed().max(self.now + 1);
            let any = self.k.any_ready();
            let limit = if any {
                (self.now + self.slice * self.cpi).min(next).min(end)
            } else {
                next.min(end)
            };
            let limit = limit.max(self.now + 1);
            let mut ran = false;
            if any {
                for c in 0..self.cores.len() {
                    ran |= self.run_core(c, self.now, limit - self.now);
                }
            }
            if !ran {
                self.idle_ticks += limit - self.now;
            }
            self.now = limit;
            self.k.time = self.now;
        }
    }

    /// Run core `c` for `span` ticks starting at `start`. True when any
    /// thread ran.
    fn run_core(&mut self, c: usize, start: u64, span: u64) -> bool {
        let budget = (span / self.cpi).max(1);
        let mut used = 0u64;
        let mut ran = false;
        while used < budget && self.running() {
            self.k.time = start + used * self.cpi;
            // Waits that time out inside the slice (sleeps, IPC replies,
            // timers) wake their thread on time: a woken higher priority
            // thread preempts there, not at the next slice.
            self.k.fire_due(self.k.time);
            let stop = match self.k.next_event() {
                Some(e) if e < start + budget * self.cpi => {
                    (e - start).div_ceil(self.cpi).clamp(used + 1, budget)
                }
                _ => budget,
            };
            let Some(t) = self.k.pick(c) else {
                if stop < budget {
                    // Idle until the event.
                    used = stop;
                    continue;
                }
                break;
            };
            self.switch_to(c, t);
            ran = true;
            let run = {
                let mut bus = CpuBus {
                    mem: &mut self.k.mem,
                };
                self.cores[c].run(&mut bus, stop - used)
            };
            let n = run.executed.max(1);
            used += n;
            self.instructions += run.executed;
            self.k.threads[t].executed += run.executed;
            self.k.time = start + used * self.cpi;
            match run.exit {
                Exit::Budget => {}
                Exit::Svc(imm) => {
                    self.svc(c, imm & 0xFF);
                    // Kernel entry / exit and the call itself take time:
                    // tick-polling loops advance the clock like on hardware.
                    used += SVC_TICKS / self.cpi;
                }
                Exit::Wfi | Exit::Wfe => {
                    let seq = self.k.next_seq();
                    self.k.threads[t].status = Status::Ready;
                    self.k.threads[t].ready_seq = seq;
                }
                other => self.fault(c, t, other),
            }
            self.settle(c);
        }
        ran
    }

    /// Make thread `t` current on core `c` (saving the previous one).
    fn switch_to(&mut self, c: usize, t: usize) {
        if self.k.current[c] == Some(t) && self.k.threads[t].status == thread::Status::Running {
            return;
        }
        if let Some(old) = self.k.current[c] {
            if self.k.threads[old].status != Status::Dead {
                self.k.threads[old].ctx = Context::save(&self.cores[c]);
            }
            if self.k.threads[old].status == Status::Running {
                self.k.threads[old].status = Status::Ready;
            }
        }
        let th = &mut self.k.threads[t];
        th.ctx.load(&mut self.cores[c]);
        self.cores[c].set_tls(1, th.tls);
        th.status = Status::Running;
        self.k.current[c] = Some(t);
    }

    /// After an exit from the CPU: a thread that blocked, yielded or died
    /// leaves the core.
    fn settle(&mut self, c: usize) {
        if let Some(t) = self.k.current[c] {
            let st = self.k.threads[t].status;
            if st != Status::Running {
                if st != Status::Dead {
                    self.k.threads[t].ctx = Context::save(&self.cores[c]);
                }
                self.k.current[c] = None;
            }
        }
    }

    fn fault(&mut self, c: usize, t: usize, e: Exit) {
        let cpu = &self.cores[c];
        let msg = format!(
            "thread {} faulted: {e:?} at pc {:#010x} (lr {:#010x}, sp {:#010x}, {})",
            self.k.threads[t].id,
            cpu.pc(),
            cpu.reg(14),
            cpu.reg(13),
            if cpu.thumb() { "thumb" } else { "arm" }
        );
        self.k.trace.note(msg.clone());
        let regs: Vec<String> = cpu.regs()[..13]
            .iter()
            .map(|r| format!("{r:08x}"))
            .collect();
        self.k.trace.note(format!("  r0-r12: {}", regs.join(" ")));
        self.k.threads[t].fault = Some(msg.clone());
        self.k.threads[t].ctx = Context::save(cpu);
        self.k.proc.stop = Some(msg);
    }

    /// PC / LR of a thread (live registers when it is current).
    pub fn thread_regs(&self, t: usize) -> [u32; 16] {
        for (c, cur) in self.k.current.iter().enumerate() {
            if *cur == Some(t) {
                return *self.cores[c].regs();
            }
        }
        self.k.threads[t].ctx.r
    }

    /// The GSP service state (framebuffers, rights, counts).
    pub fn gsp(&mut self) -> &mut hle::gsp::Gsp {
        let i = self.services.gsp;
        self.services.get_mut(i)
    }

    /// Text report: threads, SVCs, services, notes.
    pub fn report(&self) -> String {
        let k = &self.k;
        let mut s = String::new();
        let secs = self.now as f64 / TICKS_PER_SEC as f64;
        let _ = writeln!(
            s,
            "time {secs:.3} s ({} frames), {} instructions, idle {:.1}%",
            self.frames,
            self.instructions,
            100.0 * self.idle_ticks as f64 / self.now.max(1) as f64
        );
        if let Some(r) = &k.proc.stop {
            let _ = writeln!(s, "STOPPED: {r}");
        }
        if k.proc.exited {
            let _ = writeln!(s, "process exited");
        }
        let _ = writeln!(s, "threads:");
        for (i, t) in k.threads.iter().enumerate() {
            let r = self.thread_regs(i);
            let wait = match (&t.status, t.wait.as_ref().map(|w| &w.kind)) {
                (Status::Waiting, Some(thread::WaitKind::Objects { objs, all, .. })) => {
                    let names: Vec<String> = objs
                        .iter()
                        .map(|&o| match k.objects.get(o) {
                            Some(object::KObject::Event(e)) => format!("event:{}", e.name),
                            Some(x) => x.kind().to_string(),
                            None => "?".into(),
                        })
                        .collect();
                    format!(
                        "wait {} [{}]",
                        if *all { "all" } else { "any" },
                        names.join(", ")
                    )
                }
                (Status::Waiting, Some(thread::WaitKind::Sleep)) => "sleep".into(),
                (Status::Waiting, Some(thread::WaitKind::Arbiter { addr, .. })) => {
                    format!("arbiter {addr:#010x}")
                }
                _ => String::new(),
            };
            let _ = writeln!(
                s,
                "  #{:<3} prio {:#04x} core {} {:<8} pc {:#010x} lr {:#010x} sp {:#010x} svcs {:<7} last {:<22} instr {:<11} {wait}",
                t.id,
                t.priority,
                t.core,
                format!("{:?}", t.status),
                r[15],
                r[14],
                r[13],
                t.svcs,
                trace::svc_name(t.last_svc),
                t.executed
            );
        }
        let _ = writeln!(
            s,
            "memory: app {:#x} / {:#x} bytes used",
            k.app_used(),
            k.app_heap.size()
        );
        let _ = writeln!(s, "SVCs:");
        let mut svcs: Vec<_> = k.trace.svc_counts.iter().collect();
        svcs.sort_by(|a, b| b.1.cmp(a.1));
        for (n, c) in svcs {
            let _ = writeln!(s, "  {n:#04x} {:<28} {c}", trace::svc_name(*n));
        }
        let _ = writeln!(s, "services opened: {}", k.trace.services_opened.join(", "));
        let _ = writeln!(s, "service calls:");
        for ((svc, h), c) in &k.trace.calls {
            let _ = writeln!(s, "  {svc:<10} {h:08X} x{c}");
        }
        let _ = writeln!(
            s,
            "GX: {:?}, buffer swaps {}, vblanks {}",
            k.trace.gx_commands, k.trace.buffer_swaps, k.trace.vblanks
        );
        if !k.trace.notes.is_empty() {
            let _ = writeln!(s, "notes:");
            for n in &k.trace.notes {
                let _ = writeln!(s, "  {n}");
            }
        }
        if !k.trace.debug_output.is_empty() {
            let _ = writeln!(s, "debug output (last 20):");
            for d in k.trace.debug_output.iter().rev().take(20).rev() {
                let _ = writeln!(s, "  {}", d.trim_end());
            }
        }
        let _ = writeln!(s, "recent service calls:");
        for l in &k.trace.recent {
            let _ = writeln!(s, "  {l}");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::loader::{CodeImage, Segment};

    const TEXT: u32 = 0x0010_0000;
    const RO: u32 = 0x0010_1000;
    const DATA: u32 = 0x0010_2000;

    /// A tiny ARM assembler for test programs: code words followed by a
    /// literal pool.
    struct Asm {
        code: Vec<u32>,
        lits: Vec<(usize, usize, u32)>,
    }

    impl Asm {
        fn new() -> Asm {
            Asm {
                code: Vec::new(),
                lits: Vec::new(),
            }
        }
        fn op(&mut self, w: u32) -> &mut Self {
            self.code.push(w);
            self
        }
        /// `ldr rd, =value`
        fn ldr(&mut self, rd: u32, value: u32) -> &mut Self {
            self.lits.push((self.code.len(), rd as usize, value));
            self.code.push(0);
            self
        }
        fn mov(&mut self, rd: u32, imm: u32) -> &mut Self {
            self.op(0xE3A0_0000 | rd << 12 | imm)
        }
        fn movr(&mut self, rd: u32, rm: u32) -> &mut Self {
            self.op(0xE1A0_0000 | rd << 12 | rm)
        }
        fn str(&mut self, rd: u32, rn: u32, off: u32) -> &mut Self {
            self.op(0xE580_0000 | rn << 16 | rd << 12 | off)
        }
        fn ldri(&mut self, rd: u32, rn: u32, off: u32) -> &mut Self {
            self.op(0xE590_0000 | rn << 16 | rd << 12 | off)
        }
        fn svc(&mut self, n: u32) -> &mut Self {
            self.op(0xEF00_0000 | n)
        }
        fn here(&self) -> u32 {
            TEXT + self.code.len() as u32 * 4
        }
        fn finish(&self) -> Vec<u8> {
            let mut code = self.code.clone();
            let pool = code.len();
            for (i, &(at, rd, v)) in self.lits.iter().enumerate() {
                code.push(v);
                let lit = (pool + i) * 4;
                let off = lit - (at * 4 + 8);
                code[at] = 0xE59F_0000 | (rd as u32) << 12 | off as u32;
            }
            code.iter().flat_map(|w| w.to_le_bytes()).collect()
        }
    }

    fn seg(address: u32, data: Vec<u8>) -> Segment {
        Segment {
            address,
            size: data.len() as u32,
            pages: 1,
            data,
        }
    }

    fn boot(asm: &Asm, ro: &[u8]) -> System {
        let code = CodeImage {
            text: seg(TEXT, asm.finish()),
            ro: seg(RO, ro.to_vec()),
            data: seg(DATA, vec![0; 0x10]),
            bss_size: 0,
            entry: TEXT,
            stack_size: 0x4000,
        };
        let opts = BootOptions {
            save_root: std::env::temp_dir().join("aruannex-3ds-unit"),
            ..BootOptions::default()
        };
        System::boot_image(
            &code,
            Default::default(),
            ProcessParams::default(),
            opts,
            RecordingGx::default(),
        )
        .unwrap()
    }

    fn out(sys: &System, i: u32) -> u32 {
        sys.k.mem.read32(DATA + i * 4).unwrap()
    }

    #[test]
    fn guest_opens_a_service_through_srv() {
        let mut a = Asm::new();
        a.ldr(1, RO).svc(0x2D).movr(5, 1);
        a.op(0xEE1D_4F70); // mrc p15, 0, r4, c13, c0, 3 (TLS)
        a.ldr(0, ipc::header(5, 4, 0)).str(0, 4, 0x80);
        a.ldr(0, u32::from_le_bytes(*b"hid:")).str(0, 4, 0x84);
        a.ldr(0, u32::from_le_bytes(*b"USER")).str(0, 4, 0x88);
        a.mov(0, 8).str(0, 4, 0x8C).mov(0, 0).str(0, 4, 0x90);
        a.movr(0, 5).svc(0x32);
        a.ldri(1, 4, 0x84).ldri(2, 4, 0x8C).ldr(3, DATA);
        a.str(1, 3, 0).str(2, 3, 4).str(0, 3, 8).svc(0x09);
        let mut sys = boot(&a, b"srv:\0");
        sys.run_frame();
        assert_eq!(out(&sys, 0), 0, "GetServiceHandle result");
        assert_ne!(out(&sys, 1), 0, "a session handle");
        assert_eq!(out(&sys, 2), 0, "SendSyncRequest result");
        assert_eq!(sys.k.trace.services_opened, vec!["hid:USER".to_string()]);
        let h = out(&sys, 1);
        let obj = sys.k.handles.get(h).unwrap();
        assert!(matches!(
            sys.k.objects.get(obj),
            Some(object::KObject::ClientSession(t)) if t.service == sys.services.hid
        ));
        assert_eq!(sys.k.threads[0].status, Status::Dead);
        assert!(
            sys.k
                .trace
                .notes
                .iter()
                .all(|n| !n.contains("unsupported SVC"))
        );
    }

    #[test]
    fn higher_priority_thread_preempts_and_wait_sees_it_dead() {
        let mut a = Asm::new();
        // Main thread.
        a.mov(0, 0x20);
        let entry_lit = a.code.len();
        a.ldr(1, 0).mov(2, 7).ldr(3, DATA + 0x1000 - 0x100);
        a.op(0xE3E0_4001); // mvn r4, #1 (processor -2)
        a.svc(0x08).movr(6, 1).ldr(5, DATA);
        a.mov(0, 1).str(0, 5, 4);
        a.movr(0, 6);
        a.op(0xE3E0_2000).op(0xE3E0_3000); // r2 = r3 = -1: no timeout
        a.svc(0x24).str(0, 5, 12).svc(0x09);
        // Second thread.
        let entry = a.here();
        a.ldr(5, DATA)
            .str(0, 5, 0)
            .ldri(1, 5, 4)
            .str(1, 5, 8)
            .svc(0x09);
        a.lits.iter_mut().find(|l| l.0 == entry_lit).unwrap().2 = entry;
        let mut sys = boot(&a, b"");
        sys.run_frame();
        assert_eq!(out(&sys, 0), 7, "argument in r0");
        assert_eq!(out(&sys, 2), 0, "ran before main continued");
        assert_eq!(out(&sys, 1), 1);
        assert_eq!(out(&sys, 3), 0, "waiting on a dead thread succeeds");
        assert!(sys.k.threads.iter().all(|t| t.status == Status::Dead));
    }

    #[test]
    fn sleep_skips_idle_time() {
        let mut a = Asm::new();
        a.ldr(5, DATA).svc(0x28).str(0, 5, 0);
        a.ldr(0, 5_000_000).mov(1, 0).svc(0x0A);
        a.svc(0x28).str(0, 5, 4).svc(0x09);
        let mut sys = boot(&a, b"");
        sys.run_ms(10);
        let (t0, t1) = (out(&sys, 0), out(&sys, 1));
        let five_ms = Kernel::ns_to_ticks(5_000_000) as u32;
        assert!(t1 - t0 >= five_ms, "{t0} {t1}");
        assert!(t1 - t0 < five_ms + 100_000);
        assert!(sys.idle_ticks > 0, "the wait was skipped, not executed");
        assert!(sys.instructions < 100);
    }

    /// Star Fox 64 3D's save setup: the main thread starts a higher
    /// priority worker and only then marks the job "running"; the worker
    /// formats + mounts through fs and marks it "done". On the console the
    /// worker sleeps in each request, so "running" is written first and
    /// "done" last. Answering at once let the worker finish before the
    /// creator resumed: the job stayed "running" forever ("Initializing
    /// game data" never ended).
    #[test]
    fn service_request_lets_lower_priority_threads_run_until_the_reply() {
        let mut a = Asm::new();
        // Main thread (priority 0x30).
        a.ldr(1, RO).svc(0x2D).ldr(5, DATA).str(1, 5, 4);
        a.mov(0, 0x20);
        let entry_lit = a.code.len();
        a.ldr(1, 0).mov(2, 0).ldr(3, DATA + 0x1000 - 0x100);
        a.op(0xE3E0_4001); // mvn r4, #1 (processor -2)
        a.svc(0x08).mov(0, 1).str(0, 5, 0);
        a.op(0xEAFF_FFFE); // b .
        // Worker: one request, then "done".
        let entry = a.here();
        a.op(0xEE1D_4F70); // mrc p15, 0, r4, c13, c0, 3 (TLS)
        a.ldr(0, ipc::header(5, 4, 0)).str(0, 4, 0x80);
        a.ldr(0, u32::from_le_bytes(*b"hid:")).str(0, 4, 0x84);
        a.ldr(0, u32::from_le_bytes(*b"USER")).str(0, 4, 0x88);
        a.mov(0, 8).str(0, 4, 0x8C).mov(0, 0).str(0, 4, 0x90);
        a.ldr(5, DATA).ldri(0, 5, 4).svc(0x32).str(0, 5, 8);
        a.mov(0, 2).str(0, 5, 0).svc(0x09);
        a.lits.iter_mut().find(|l| l.0 == entry_lit).unwrap().2 = entry;
        let mut sys = boot(&a, b"srv:\0");
        sys.run_frame();
        assert_eq!(out(&sys, 2), 0, "SendSyncRequest result");
        assert_eq!(out(&sys, 0), 2, "the worker's mark comes last");
    }

    #[test]
    fn timed_wake_preempts_inside_a_slice() {
        let mut a = Asm::new();
        // Main thread (priority 0x30) spins after starting the sleeper.
        a.mov(0, 0x20);
        let entry_lit = a.code.len();
        a.ldr(1, 0).mov(2, 0).ldr(3, DATA + 0x1000 - 0x100);
        a.op(0xE3E0_4001); // mvn r4, #1 (processor -2)
        a.svc(0x08);
        a.op(0xEAFF_FFFE); // b .
        // Sleeper: 20 us between two GetSystemTick.
        let entry = a.here();
        a.ldr(5, DATA).svc(0x28).str(0, 5, 0);
        a.ldr(0, 20_000).mov(1, 0).svc(0x0A);
        a.svc(0x28).str(0, 5, 4).svc(0x09);
        a.lits.iter_mut().find(|l| l.0 == entry_lit).unwrap().2 = entry;
        let mut sys = boot(&a, b"");
        sys.run_frame();
        let (t0, t1) = (out(&sys, 0), out(&sys, 1));
        let us20 = Kernel::ns_to_ticks(20_000) as u32;
        assert!(t1 - t0 >= us20, "{t0} {t1}");
        assert!(t1 - t0 < us20 + 1000, "woken late: {t0} {t1}");
    }

    #[test]
    fn unknown_svc_returns_an_error_and_continues() {
        let mut a = Asm::new();
        a.ldr(5, DATA).svc(0x6E).str(0, 5, 0).svc(0x09);
        let mut sys = boot(&a, b"");
        sys.run_frame();
        assert_eq!(out(&sys, 0), result::STUB);
        assert!(
            sys.k
                .trace
                .notes
                .iter()
                .any(|n| n.contains("unsupported SVC 0x6e"))
        );
        assert!(sys.k.proc.exited, "the process ended with its last thread");
        assert!(sys.stop_reason().is_none());
    }

    #[test]
    fn reply_static_buffer_lands_in_the_receive_buffer() {
        let mut a = Asm::new();
        a.svc(0x09);
        let mut sys = boot(&a, b"");
        let tls = sys.k.threads[0].tls;
        let gsp = sys.services.gsp;
        let (h, _) = sys
            .k
            .create_handle(object::KObject::ClientSession(object::SessionTarget {
                service: gsp,
                sub: 0,
            }));
        sys.gx
            .write_reg(&mut sys.k.mem.phys, 0x40_0468, 0x1111_2222);
        sys.gx
            .write_reg(&mut sys.k.mem.phys, 0x40_046C, 0x3333_4444);
        let m = &mut sys.k.mem;
        m.write32(tls + 0x180, 0x10 << 14 | 2);
        m.write32(tls + 0x184, DATA);
        m.write32(tls + 0x80, ipc::header(4, 2, 0));
        m.write32(tls + 0x84, 0x40_0468);
        m.write32(tls + 0x88, 8);
        assert_eq!(sys.send_sync_request(0, h), 0);
        let m = &sys.k.mem;
        assert_eq!(m.read32(tls + 0x80), Some(ipc::header(4, 1, 2)));
        assert_eq!(m.read32(tls + 0x84), Some(0));
        assert_eq!(
            m.read32(tls + 0x88),
            Some(8 << 14 | 2),
            "descriptor with the copied size"
        );
        assert_eq!(m.read32(tls + 0x8C), Some(DATA));
        assert_eq!((out(&sys, 0), out(&sys, 1)), (0x1111_2222, 0x3333_4444));
        assert_eq!(
            sys.k
                .trace
                .calls
                .get(&("gsp::Gpu".to_string(), ipc::header(4, 2, 0))),
            Some(&1)
        );
    }

    #[test]
    fn data_abort_stops_with_a_report() {
        let mut a = Asm::new();
        a.mov(1, 0).ldri(0, 1, 8).svc(0x09);
        let mut sys = boot(&a, b"");
        sys.run_frame();
        assert!(!sys.running());
        assert!(sys.stop_reason().unwrap().contains("DataAbort"));
        assert!(sys.report().contains("STOPPED"));
    }
}
