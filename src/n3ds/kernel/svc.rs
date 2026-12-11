//! Supervisor calls (3dbrew "SVC", register usage per "Kernel ABI").

use super::gx::GxBackend;
use super::hle::Ctx;
use super::ipc::{self, Out};
use super::object::*;
use super::state::{CMD_BUF, STATIC_BUFS};
use super::thread::{Status, WaitKind};
use super::{System, result};

/// Name of a port for svcConnectToPort.
const PORTS: [&str; 2] = ["srv:", "err:f"];

impl<G: GxBackend> System<G> {
    /// Service SVC `n` for the current thread of `core`.
    pub(crate) fn svc(&mut self, core: usize, n: u32) {
        let Some(t) = self.k.current[core] else {
            return;
        };
        let mut r = *self.cores[core].regs();
        self.k.trace.svc(n);
        self.k.threads[t].svcs += 1;
        self.k.threads[t].last_svc = n;
        let s64 = |lo: u32, hi: u32| (lo as u64 | (hi as u64) << 32) as i64;
        let k = &mut self.k;
        match n {
            0x01 => match k.control_memory(r[0], r[1], r[2], r[3], r[4]) {
                Ok(a) => {
                    r[0] = 0;
                    r[1] = a;
                }
                Err(e) => r[0] = e,
            },
            0x02 | 0x7D => {
                let addr = if n == 0x02 { r[2] } else { r[3] };
                let b = k.mem.query(addr);
                r[0] = 0;
                r[1] = b.base;
                r[2] = b.size;
                r[3] = b.perm as u32;
                r[4] = b.state as u32;
                r[5] = 0;
            }
            0x03 => {
                k.trace.note("ExitProcess".into());
                k.proc.exited = true;
                for i in 0..k.threads.len() {
                    k.exit_thread(i);
                }
            }
            0x04 => {
                k.mem.write8(r[0], 1);
                r[0] = 0;
            }
            0x05 | 0x07 => r[0] = 0,
            0x06 => {
                r[0] = 0;
                r[1] = k.proc.ideal_core as u32;
            }
            0x08 => {
                let prio = r[0];
                let core_req = r[4] as i32;
                if prio > 0x3F {
                    r[0] = 0xE0E0_1BFD;
                } else {
                    let c = match core_req {
                        -2 | -1 => k.proc.ideal_core,
                        0 | 1 => core_req as usize,
                        2 | 3 if k.new_3ds => 1,
                        _ => usize::MAX,
                    };
                    if c == usize::MAX {
                        r[0] = 0xD8E0_07FD;
                    } else {
                        match k.create_thread(r[1], r[2], r[3], prio as u8, c) {
                            Ok(slot) => {
                                let obj = k.threads[slot].obj;
                                r[0] = 0;
                                r[1] = k.add_handle(obj);
                            }
                            Err(e) => r[0] = e,
                        }
                    }
                }
            }
            0x09 => k.exit_thread(t),
            0x0A => {
                let ns = s64(r[0], r[1]);
                if ns <= 0 {
                    // Yield: back of the queue of its priority.
                    let seq = k.next_seq();
                    k.threads[t].status = Status::Ready;
                    k.threads[t].ready_seq = seq;
                } else {
                    k.block(t, WaitKind::Sleep, ns);
                }
            }
            0x0B | 0x0F => match self.thread_of(r[1], t) {
                Some(th) => {
                    r[0] = 0;
                    r[1] = if n == 0x0B {
                        self.k.threads[th].priority as u32
                    } else {
                        self.k.threads[th].core as u32
                    };
                }
                None => r[0] = result::INVALID_HANDLE,
            },
            0x0C => match self.thread_of(r[0], t) {
                Some(th) if r[1] <= 0x3F => {
                    self.k.threads[th].priority = r[1] as u8;
                    r[0] = 0;
                }
                Some(_) => r[0] = 0xE0E0_1BFD,
                None => r[0] = result::INVALID_HANDLE,
            },
            0x0D => match self.thread_of(r[1], t) {
                Some(th) => {
                    let c = self.k.threads[th].core;
                    self.k.mem.write8(r[0], 1 << c);
                    r[0] = 0;
                }
                None => r[0] = result::INVALID_HANDLE,
            },
            0x0E | 0x10 => r[0] = 0,
            0x11 => r[0] = core as u32,
            0x13 => {
                let locked = r[1] & 0xFF != 0;
                let (h, id) = k.create_handle(KObject::Mutex(Mutex {
                    owner: locked.then_some(t),
                    count: locked as u32,
                }));
                if locked {
                    k.threads[t].held.push(id);
                }
                r[0] = 0;
                r[1] = h;
            }
            0x14 => {
                r[0] = match k.resolve(r[0], Some(t)) {
                    Some(o) => k.release_mutex(o, t).err().unwrap_or(0),
                    None => result::INVALID_HANDLE,
                }
            }
            0x15 => {
                let (init, max) = (r[1] as i32, r[2] as i32);
                if init > max || init < 0 {
                    r[0] = result::OUT_OF_RANGE;
                } else {
                    let (h, _) =
                        k.create_handle(KObject::Semaphore(Semaphore { count: init, max }));
                    r[0] = 0;
                    r[1] = h;
                }
            }
            0x16 => match k.resolve(r[1], Some(t)) {
                Some(o) => match k.release_semaphore(o, r[2] as i32) {
                    Ok(prev) => {
                        r[0] = 0;
                        r[1] = prev as u32;
                    }
                    Err(e) => r[0] = e,
                },
                None => r[0] = result::INVALID_HANDLE,
            },
            0x17 | 0x1A => match ResetType::from_u32(r[1]) {
                Some(reset) => {
                    let obj = if n == 0x17 {
                        KObject::Event(Event {
                            signaled: false,
                            reset,
                            name: "app",
                        })
                    } else {
                        KObject::Timer(Timer {
                            signaled: false,
                            reset,
                            generation: 0,
                            interval: 0,
                            armed: false,
                        })
                    };
                    let (h, _) = k.create_handle(obj);
                    r[0] = 0;
                    r[1] = h;
                }
                None => r[0] = result::INVALID_ENUM,
            },
            0x18 | 0x19 => match k.resolve(r[0], Some(t)) {
                Some(o) if matches!(k.objects.get(o), Some(KObject::Event(_))) => {
                    if n == 0x18 {
                        k.signal_event(o);
                    } else {
                        k.clear_event(o);
                    }
                    r[0] = 0;
                }
                _ => r[0] = result::INVALID_HANDLE,
            },
            0x1B => {
                r[0] = match k.resolve(r[0], Some(t)) {
                    Some(o) => k
                        .set_timer(o, s64(r[2], r[3]), s64(r[1], r[4]))
                        .err()
                        .unwrap_or(0),
                    None => result::INVALID_HANDLE,
                }
            }
            0x1C => {
                r[0] = match k.resolve(r[0], Some(t)) {
                    Some(o) => k.cancel_timer(o).err().unwrap_or(0),
                    None => result::INVALID_HANDLE,
                }
            }
            0x1D => {
                r[0] = match k.resolve(r[0], Some(t)).and_then(|o| k.objects.get_mut(o)) {
                    Some(KObject::Timer(tm)) => {
                        tm.signaled = false;
                        0
                    }
                    _ => result::INVALID_HANDLE,
                }
            }
            0x1E => match k.create_memory_block(r[1], r[2], r[3], r[0]) {
                Ok(id) => {
                    r[0] = 0;
                    r[1] = k.handles.insert(id);
                }
                Err(e) => r[0] = e,
            },
            0x1F => {
                let (h, addr) = (r[0], r[1]);
                r[0] = match k.resolve(h, Some(t)) {
                    Some(o) => match k.map_memory_block(o, addr, r[2]) {
                        Ok(_) => 0,
                        Err(e) => e,
                    },
                    None => result::INVALID_HANDLE,
                };
                let name = k
                    .resolve(h, Some(t))
                    .and_then(|o| k.shared(o))
                    .map_or("?", |s| s.name);
                let res = r[0];
                k.trace.note(format!(
                    "MapMemoryBlock({name}) at {addr:#010x} -> {res:08X}"
                ));
            }
            0x20 => {
                r[0] = match k.resolve(r[0], Some(t)) {
                    Some(o) => k.unmap_memory_block(o, r[1]).err().unwrap_or(0),
                    None => result::INVALID_HANDLE,
                }
            }
            0x21 => {
                let (h, _) = k.create_handle(KObject::AddressArbiter);
                r[0] = 0;
                r[1] = h;
            }
            0x22 => match k.resolve(r[0], Some(t)) {
                Some(a) if matches!(k.objects.get(a), Some(KObject::AddressArbiter)) => {
                    match k.arbitrate(t, a, r[1], r[2], r[3] as i32, s64(r[4], r[5])) {
                        Ok(_) => r[0] = 0,
                        Err(e) => r[0] = e,
                    }
                }
                _ => r[0] = result::INVALID_HANDLE,
            },
            0x23 => {
                r[0] = if self.close_handle(r[0]) {
                    0
                } else {
                    result::INVALID_HANDLE
                }
            }
            0x24 => {
                let ns = s64(r[2], r[3]);
                match k.resolve(r[0], Some(t)) {
                    Some(o) => {
                        if k.try_wait(t, &[o], false).is_some() {
                            r[0] = 0;
                        } else if ns == 0 {
                            r[0] = result::TIMEOUT;
                        } else {
                            k.block(
                                t,
                                WaitKind::Objects {
                                    objs: vec![o],
                                    all: false,
                                    index: false,
                                },
                                ns,
                            );
                        }
                    }
                    None => r[0] = result::INVALID_HANDLE,
                }
            }
            0x25 => {
                let (ptr, count, all) = (r[1], r[2] as i32, r[3] & 0xFF != 0);
                let ns = s64(r[0], r[4]);
                if !(0..=64).contains(&count) {
                    r[0] = result::OUT_OF_RANGE;
                } else {
                    let mut objs = Vec::with_capacity(count as usize);
                    let mut bad = false;
                    for i in 0..count as u32 {
                        let h = k.mem.read32(ptr + i * 4).unwrap_or(0);
                        match k.resolve(h, Some(t)) {
                            Some(o) => objs.push(o),
                            None => bad = true,
                        }
                    }
                    if bad {
                        r[0] = result::INVALID_HANDLE;
                    } else if let Some(i) = k.try_wait(t, &objs, all) {
                        r[0] = 0;
                        r[1] = i;
                    } else if ns == 0 {
                        r[0] = result::TIMEOUT;
                    } else {
                        k.block(
                            t,
                            WaitKind::Objects {
                                objs,
                                all,
                                index: true,
                            },
                            ns,
                        );
                    }
                }
            }
            0x26 => r[0] = result::STUB,
            0x27 => match k.resolve(r[1], Some(t)) {
                Some(o) => {
                    r[0] = 0;
                    r[1] = k.add_handle(o);
                }
                None => r[0] = result::INVALID_HANDLE,
            },
            0x28 => {
                r[0] = k.time as u32;
                r[1] = (k.time >> 32) as u32;
            }
            0x29 => {
                let v: u64 = match (k.resolve(r[1], Some(t)), r[2]) {
                    (Some(o), 0) if o == k.proc.obj => k.proc.created_tick,
                    (Some(o), 1) => k.objects.refs(o).saturating_sub(1) as u64,
                    (Some(_), _) => 0,
                    (None, _) => {
                        r[0] = result::INVALID_HANDLE;
                        u64::MAX
                    }
                };
                if v != u64::MAX {
                    r[0] = 0;
                    r[1] = v as u32;
                    r[2] = (v >> 32) as u32;
                }
            }
            0x2A => {
                let v: Option<u64> = match (r[1], r[2]) {
                    (0, 1) => Some(k.app_used() as u64),
                    (0, 2) => Some(0),
                    (0, 3) => Some(k.sys_heap.used_bytes() as u64),
                    (0, _) => Some((k.app_used() + k.sys_heap.used_bytes()) as u64),
                    (2, _) => Some(k.sys_heap.used_bytes() as u64),
                    (25, _) => Some(5),
                    (26, _) => Some(5),
                    _ => None,
                };
                match v {
                    Some(v) => {
                        r[0] = 0;
                        r[1] = v as u32;
                        r[2] = (v >> 32) as u32;
                    }
                    None => r[0] = result::INVALID_ENUM,
                }
            }
            0x2B => {
                let ok = matches!(k.resolve(r[1], Some(t)), Some(o) if o == k.proc.obj);
                let live = k
                    .threads
                    .iter()
                    .filter(|th| th.status != Status::Dead)
                    .count();
                let v: Option<u64> = match r[2] {
                    _ if !ok => None,
                    0 | 2 => Some(k.app_used() as u64),
                    1 | 3 => Some(0),
                    4 => Some(k.handles.len() as u64),
                    5 => Some(k.handles.peak as u64),
                    6 | 8 => Some(0),
                    7 => Some(live as u64),
                    19 => Some(0x100),
                    20 => Some(0x2000_0000u32.wrapping_sub(k.proc.linear_base) as u64),
                    _ => None,
                };
                match v {
                    Some(v) => {
                        r[0] = 0;
                        r[1] = v as u32;
                        r[2] = (v >> 32) as u32;
                    }
                    None => {
                        r[0] = if ok {
                            result::INVALID_ENUM
                        } else {
                            result::INVALID_HANDLE
                        }
                    }
                }
            }
            0x2C => {
                r[0] = match self.thread_of(r[1], t) {
                    Some(_) => result::INVALID_ENUM,
                    None => result::INVALID_HANDLE,
                }
            }
            0x2D => {
                let name = self.k.mem.read_cstr(r[1], 12);
                match PORTS.iter().position(|p| *p == name) {
                    Some(_) => {
                        let service = self.services.registry.names[name.as_str()];
                        let (h, _) = self.k.create_handle(KObject::ClientSession(SessionTarget {
                            service,
                            sub: 0,
                        }));
                        r[0] = 0;
                        r[1] = h;
                    }
                    None => {
                        self.k
                            .trace
                            .note(format!("ConnectToPort(\"{name}\"): no such port"));
                        r[0] = 0xD880_07FA;
                    }
                }
            }
            0x32 => {
                r[0] = self.send_sync_request(t, r[0]);
                // The client sleeps until the reply; other threads of its
                // core run meanwhile (when there are none, nothing could
                // tell the difference, so it carries on at once).
                let k = &mut self.k;
                if r[0] == 0
                    && k.threads[t].status == Status::Running
                    && k.best_ready(core).is_some()
                {
                    k.block(t, WaitKind::Sleep, super::IPC_REPLY_NS);
                }
            }
            0x33 => {
                if r[1] == k.proc.pid {
                    let p = k.proc.obj;
                    r[0] = 0;
                    r[1] = k.add_handle(p);
                } else {
                    r[0] = 0xD880_1803;
                }
            }
            0x34 => match k
                .threads
                .iter()
                .position(|th| th.id == r[2] && th.status != Status::Dead)
            {
                Some(th) => {
                    let o = k.threads[th].obj;
                    r[0] = 0;
                    r[1] = k.add_handle(o);
                }
                None => r[0] = 0xD880_1803,
            },
            0x35 => {
                r[0] = match k.resolve(r[1], Some(t)) {
                    Some(o) if o == k.proc.obj => {
                        r[1] = k.proc.pid;
                        0
                    }
                    _ => result::INVALID_HANDLE,
                }
            }
            0x36 | 0x37 => match self.thread_of(r[1], t) {
                Some(th) => {
                    r[0] = 0;
                    r[1] = if n == 0x36 {
                        self.k.proc.pid
                    } else {
                        self.k.threads[th].id
                    };
                }
                None => r[0] = result::INVALID_HANDLE,
            },
            0x38 => {
                let rl = match k.resource_limit {
                    Some(o) => o,
                    None => {
                        let o = k.objects.create(KObject::ResourceLimit);
                        k.resource_limit = Some(o);
                        o
                    }
                };
                r[0] = 0;
                r[1] = k.add_handle(rl);
            }
            0x39 | 0x3A => {
                let (out, names, count) = (r[0], r[2], r[3].min(32));
                for i in 0..count {
                    let name = k.mem.read32(names + i * 4).unwrap_or(0);
                    let v: u64 = if n == 0x39 {
                        match name {
                            0 => 0x18,
                            1 => k.app_heap.size() as u64,
                            2 => 32,
                            3..=8 => 64,
                            9 => 30,
                            _ => 0,
                        }
                    } else {
                        match name {
                            0 => 0x18,
                            1 => k.app_used() as u64,
                            2 => k
                                .threads
                                .iter()
                                .filter(|th| th.status != Status::Dead)
                                .count() as u64,
                            _ => 0,
                        }
                    };
                    k.mem.write32(out + i * 8, v as u32);
                    k.mem.write32(out + i * 8 + 4, (v >> 32) as u32);
                }
                r[0] = 0;
            }
            0x3B => r[0] = result::STUB,
            0x3C => {
                let reason = r[0];
                if reason == 3 || reason == 4 {
                    // CRO load / unload notification for a debugger.
                    r[0] = 0;
                } else {
                    let pc = self.cores[core].pc();
                    let msg = format!(
                        "svcBreak(reason {reason}) from thread {} at {pc:#010x} (lr {:#010x})",
                        self.k.threads[t].id, r[14]
                    );
                    self.k.trace.note(msg.clone());
                    self.k.proc.stop = Some(msg);
                }
            }
            0x3D => {
                let len = (r[1] as usize).min(0x1000);
                let s = self
                    .k
                    .mem
                    .read_vec(r[0], len)
                    .map(|b| String::from_utf8_lossy(&b).into_owned())
                    .unwrap_or_default();
                self.k.trace.debug(s);
                r[0] = 0;
            }
            0x3E => {
                r[0] = 0;
                r[1] = 0;
                r[2] = 0;
            }
            0x52..=0x54 => {
                for c in self.cores.iter_mut() {
                    c.invalidate_range(r[1], r[2]);
                }
                r[0] = 0;
            }
            0x70 => {
                let ty = r[4] & 0xFF;
                let res = if matches!(ty, 4..=6) {
                    self.k.control_memory(ty, r[1], r[2], r[3], r[5])
                } else {
                    Err(result::INVALID_ENUM)
                };
                for c in self.cores.iter_mut() {
                    c.invalidate_range(r[1], r[3]);
                }
                r[0] = res.err().unwrap_or(0);
            }
            0x7C => r[0] = 0,
            0xFF => r[0] = 0,
            _ => {
                let name = super::trace::svc_name(n);
                self.k.trace.note(format!(
                    "unsupported SVC {n:#04x} ({name}) from thread {}",
                    self.k.threads[t].id
                ));
                r[0] = result::STUB;
            }
        }
        *self.cores[core].regs_mut() = r;
    }

    /// Thread slot behind a handle (pseudo handle included).
    fn thread_of(&self, h: u32, cur: usize) -> Option<usize> {
        match self.k.objects.get(self.k.resolve(h, Some(cur))?)? {
            KObject::Thread(s) => Some(*s),
            _ => None,
        }
    }

    /// svcCloseHandle, telling services when a session's last handle goes.
    pub(crate) fn close_handle(&mut self, h: u32) -> bool {
        let Some(id) = self.k.handles.get(h) else {
            return false;
        };
        if let Some(KObject::ClientSession(tg)) = self.k.objects.get(id) {
            let tg = *tg;
            if self.k.objects.refs(id) == 1 && tg.sub != 0 {
                let super::hle::Services { list, registry, .. } = &mut self.services;
                if let Some(svc) = list.get_mut(tg.service) {
                    let mut ctx = Ctx {
                        k: &mut self.k,
                        gx: &mut self.gx,
                        target: tg,
                        thread: 0,
                        registry,
                    };
                    svc.session_closed(&mut ctx, tg.sub);
                }
            }
        }
        self.k.close_handle(h)
    }

    /// svcSendSyncRequest to an HLE service.
    pub(crate) fn send_sync_request(&mut self, t: usize, h: u32) -> u32 {
        let Some(obj) = self.k.resolve(h, Some(t)) else {
            return result::INVALID_HANDLE;
        };
        let target = match self.k.objects.get(obj) {
            Some(KObject::ClientSession(tg)) => *tg,
            _ => return result::INVALID_HANDLE,
        };
        let tls = self.k.threads[t].tls;
        let cmd = tls + CMD_BUF;
        let mut raw = [0u32; 64];
        for (i, w) in raw.iter_mut().enumerate() {
            *w = self.k.mem.read32(cmd + i as u32 * 4).unwrap_or(0);
        }
        let req = {
            let k = &self.k;
            ipc::decode(raw, k.proc.pid, |hv| k.resolve(hv, Some(t)))
        };
        let super::hle::Services { list, registry, .. } = &mut self.services;
        let svc = &mut list[target.service];
        let name = svc.name().to_string();
        let mut ctx = Ctx {
            k: &mut self.k,
            gx: &mut self.gx,
            target,
            thread: t,
            registry,
        };
        let reply = svc.handle(&mut ctx, &req);
        let tick = self.k.time;
        match &reply {
            Some(rep) => {
                let res = rep.result();
                self.k
                    .trace
                    .call(tick, &name, req.header, &format!("-> {res:08X}"));
            }
            None => {
                self.k.trace.unknown(&name, req.header);
                self.k.trace.call(tick, &name, req.header, "-> stub");
            }
        }
        self.services.materialize();

        // Moved handles are gone from the sender now.
        for hv in ipc::moved_handles(&raw) {
            self.k.close_handle(hv);
        }

        let mut out = [0u32; 64];
        let mut w = 0usize;
        let mut push = |out: &mut [u32; 64], v: u32| {
            if w < 64 {
                out[w] = v;
                w += 1;
            }
        };
        match reply {
            None => {
                push(&mut out, ipc::header(req.command(), 1, 0));
                push(&mut out, 0);
                // Zeroed output words for whatever the caller reads.
                for _ in 2..16 {
                    push(&mut out, 0);
                }
            }
            Some(rep) => {
                push(
                    &mut out,
                    ipc::header(
                        rep.cmd,
                        rep.normal.len() as u32,
                        ipc::translate_words(&rep.translate),
                    ),
                );
                for v in &rep.normal {
                    push(&mut out, *v);
                }
                for o in rep.translate {
                    match o {
                        Out::Copy(objs) | Out::Move(objs) if objs.is_empty() => {}
                        Out::Copy(objs) => {
                            push(&mut out, ((objs.len() as u32 - 1) << 26) & 0xFC00_0000);
                            for id in objs {
                                let h = self.k.add_handle(id);
                                push(&mut out, h);
                            }
                        }
                        Out::Move(objs) => {
                            push(
                                &mut out,
                                (((objs.len() as u32 - 1) << 26) & 0xFC00_0000) | 0x10,
                            );
                            for id in objs {
                                let h = self.k.handles.insert(id);
                                push(&mut out, h);
                            }
                        }
                        Out::Static { index, data } => {
                            let slot = tls + STATIC_BUFS + index as u32 * 8;
                            let desc = self.k.mem.read32(slot).unwrap_or(0);
                            let addr = self.k.mem.read32(slot + 4).unwrap_or(0);
                            let cap = (desc >> 14) as usize;
                            let n = if addr == 0 { 0 } else { data.len().min(cap) };
                            self.k.mem.write_bytes(addr, &data[..n]);
                            push(&mut out, (n as u32) << 14 | (index as u32 & 0xF) << 10 | 2);
                            push(&mut out, addr);
                        }
                        Out::Mapped { perm, addr, size } => {
                            push(&mut out, size << 4 | 8 | (perm as u32 & 3) << 1);
                            push(&mut out, addr);
                        }
                        Out::Raw(a, b) => {
                            push(&mut out, a);
                            push(&mut out, b);
                        }
                    }
                }
            }
        }
        for (i, v) in out.iter().enumerate().take(w.max(16)) {
            self.k.mem.write32(cmd + i as u32 * 4, *v);
        }
        0
    }
}
