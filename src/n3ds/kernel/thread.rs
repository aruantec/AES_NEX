//! Threads, synchronization (waits, mutexes, semaphores, events, timers,
//! address arbiters) and the per-core priority scheduler.
//!
//! The scheduler is the one 3dbrew describes: on each core the highest
//! priority runnable thread runs (0 = highest .. 63) and keeps running
//! until it blocks, yields or a higher priority thread becomes runnable;
//! threads of equal priority run in FIFO order (`ready_seq`).

use super::object::*;
use super::result;
use super::state::Kernel;
use aruan_arm11::{Arm11, mode};

/// Default FPSCR of new threads: round towards zero, flush to zero,
/// default NaN.
pub const FPSCR_DEFAULT: u32 = 0x03C0_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Runnable, not on a core.
    Ready,
    /// The current thread of its core.
    Running,
    Waiting,
    Dead,
}

/// Saved user-mode context.
#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub r: [u32; 16],
    pub cpsr: u32,
    pub s: [u32; 32],
    pub fpscr: u32,
}

impl Context {
    pub fn new(entry: u32, arg: u32, sp: u32) -> Context {
        let mut r = [0; 16];
        r[0] = arg;
        r[13] = sp & !7;
        r[15] = entry & !1;
        Context {
            r,
            cpsr: mode::USER | if entry & 1 != 0 { 1 << 5 } else { 0 },
            s: [0; 32],
            fpscr: FPSCR_DEFAULT,
        }
    }

    pub fn save(cpu: &Arm11) -> Context {
        let mut s = [0; 32];
        for (i, v) in s.iter_mut().enumerate() {
            *v = cpu.vfp_s(i);
        }
        Context {
            r: *cpu.regs(),
            cpsr: cpu.cpsr(),
            s,
            fpscr: cpu.fpscr(),
        }
    }

    pub fn load(&self, cpu: &mut Arm11) {
        cpu.set_cpsr(self.cpsr);
        *cpu.regs_mut() = self.r;
        let pc = self.r[15];
        cpu.set_pc(pc);
        for (i, &v) in self.s.iter().enumerate() {
            cpu.set_vfp_s(i, v);
        }
        cpu.set_fpscr(self.fpscr);
        cpu.set_fpexc(0x4000_0000);
        cpu.clear_exclusive();
    }
}

#[derive(Clone, Debug)]
pub enum WaitKind {
    /// WaitSynchronization1/N. `index` = write the satisfied index to r1.
    Objects {
        objs: Vec<ObjId>,
        all: bool,
        index: bool,
    },
    Sleep,
    Arbiter {
        arbiter: ObjId,
        addr: u32,
    },
}

#[derive(Clone, Debug)]
pub struct Wait {
    pub kind: WaitKind,
    pub seq: u64,
    pub deadline: Option<u64>,
}

pub struct Thread {
    pub id: u32,
    pub obj: ObjId,
    pub priority: u8,
    pub core: usize,
    pub status: Status,
    pub ctx: Context,
    pub tls: u32,
    pub entry: u32,
    pub stack_top: u32,
    pub wait: Option<Wait>,
    pub ready_seq: u64,
    /// Mutexes this thread owns.
    pub held: Vec<ObjId>,
    pub fault: Option<String>,
    pub executed: u64,
    pub last_svc: u32,
    pub svcs: u64,
}

/// Timed kernel events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ev {
    /// A thread's wait (identified by its wait seq) times out.
    Timeout { thread: usize, wait: u64 },
    /// A timer fires (generation must still match).
    Timer { obj: ObjId, generation: u32 },
}

impl Kernel {
    // ---- event queue ----

    pub(crate) fn schedule(&mut self, at: u64, ev: Ev) {
        let s = self.next_seq();
        self.queue.push(std::cmp::Reverse((at, s, ev)));
    }

    /// Tick of the next queued event.
    pub fn next_event(&self) -> Option<u64> {
        self.queue.peek().map(|r| r.0.0)
    }

    /// Fire every queued event due at or before `now`.
    pub fn fire_due(&mut self, now: u64) {
        while let Some(&std::cmp::Reverse((at, _, ev))) = self.queue.peek() {
            if at > now {
                break;
            }
            self.queue.pop();
            let saved = self.time;
            self.time = self.time.max(at);
            match ev {
                Ev::Timeout { thread, wait } => self.timeout(thread, wait),
                Ev::Timer { obj, generation } => self.fire_timer(obj, generation, at),
            }
            self.time = saved.max(self.time);
        }
    }

    fn timeout(&mut self, t: usize, wait: u64) {
        let Some(w) = self.threads.get(t).and_then(|t| t.wait.as_ref()) else {
            return;
        };
        if w.seq != wait || self.threads[t].status != Status::Waiting {
            return;
        }
        let code = match w.kind {
            WaitKind::Sleep => 0,
            _ => result::TIMEOUT,
        };
        self.wake(t, code, None);
    }

    fn fire_timer(&mut self, obj: ObjId, generation: u32, at: u64) {
        let (reset, interval) = match self.objects.get_mut(obj) {
            Some(KObject::Timer(tm)) if tm.generation == generation && tm.armed => {
                tm.signaled = true;
                (tm.reset, tm.interval)
            }
            _ => return,
        };
        if interval > 0 {
            self.schedule(at + interval, Ev::Timer { obj, generation });
        } else if let Some(KObject::Timer(tm)) = self.objects.get_mut(obj) {
            tm.armed = false;
        }
        self.resolve_waits();
        if reset == ResetType::Pulse {
            if let Some(KObject::Timer(tm)) = self.objects.get_mut(obj) {
                tm.signaled = false;
            }
        }
    }

    // ---- threads ----

    /// Create a thread (Ready). Returns its slot.
    pub fn create_thread(
        &mut self,
        entry: u32,
        arg: u32,
        stack_top: u32,
        priority: u8,
        core: usize,
    ) -> Result<usize, u32> {
        let tls = self.alloc_tls().ok_or(result::OUT_OF_MEMORY)?;
        let slot = self
            .threads
            .iter()
            .position(|t| t.status == Status::Dead && self.objects.refs(t.obj) == 0)
            .unwrap_or(self.threads.len());
        let obj = self.objects.create(KObject::Thread(slot));
        let id = self.next_thread_id;
        self.next_thread_id += 1;
        let seq = self.next_seq();
        let t = Thread {
            id,
            obj,
            priority,
            core,
            status: Status::Ready,
            ctx: Context::new(entry, arg, stack_top),
            tls,
            entry,
            stack_top,
            wait: None,
            ready_seq: seq,
            held: Vec::new(),
            fault: None,
            executed: 0,
            last_svc: 0,
            svcs: 0,
        };
        if slot == self.threads.len() {
            self.threads.push(t);
        } else {
            self.threads[slot] = t;
        }
        Ok(slot)
    }

    /// End a thread: releases its mutexes, signals its object.
    pub fn exit_thread(&mut self, t: usize) {
        if self.threads[t].status == Status::Dead {
            return;
        }
        self.cancel_wait(t);
        self.threads[t].status = Status::Dead;
        for c in self.current.iter_mut() {
            if *c == Some(t) {
                *c = None;
            }
        }
        let held = std::mem::take(&mut self.threads[t].held);
        for m in held {
            if let Some(KObject::Mutex(mx)) = self.objects.get_mut(m) {
                mx.owner = None;
                mx.count = 0;
            }
        }
        let tls = self.threads[t].tls;
        self.free_tls(tls);
        self.resolve_waits();
        // The kernel's own reference to a running thread.
        let obj = self.threads[t].obj;
        self.release(obj);
        // A process ends with its last thread.
        if self.threads.iter().all(|th| th.status == Status::Dead) {
            self.proc.exited = true;
        }
    }

    /// Highest priority ready thread for `core` (lower value first, FIFO
    /// within a priority).
    pub fn best_ready(&self, core: usize) -> Option<usize> {
        self.threads
            .iter()
            .enumerate()
            .filter(|(_, t)| t.status == Status::Ready && t.core == core)
            .min_by_key(|(_, t)| (t.priority, t.ready_seq))
            .map(|(i, _)| i)
    }

    /// The thread that should run on `core` now.
    pub fn pick(&self, core: usize) -> Option<usize> {
        let best = self.best_ready(core);
        match self.current[core] {
            Some(c) if self.threads[c].status == Status::Running => match best {
                Some(b) if self.threads[b].priority < self.threads[c].priority => Some(b),
                _ => Some(c),
            },
            _ => best,
        }
    }

    pub fn any_ready(&self) -> bool {
        self.threads
            .iter()
            .any(|t| matches!(t.status, Status::Ready | Status::Running))
    }

    // ---- waiting ----

    /// Block thread `t`.
    pub fn block(&mut self, t: usize, kind: WaitKind, timeout_ns: i64) {
        if let WaitKind::Objects { objs, .. } = &kind {
            for &o in objs {
                self.objects.retain(o);
            }
        }
        let seq = self.next_seq();
        let deadline = (timeout_ns >= 0).then(|| self.time + Self::ns_to_ticks(timeout_ns));
        self.threads[t].wait = Some(Wait {
            kind,
            seq,
            deadline,
        });
        self.threads[t].status = Status::Waiting;
        if let Some(d) = deadline {
            self.schedule(
                d,
                Ev::Timeout {
                    thread: t,
                    wait: seq,
                },
            );
        }
    }

    fn cancel_wait(&mut self, t: usize) {
        if let Some(w) = self.threads[t].wait.take() {
            if let WaitKind::Objects { objs, .. } = w.kind {
                for o in objs {
                    self.release(o);
                }
            }
        }
    }

    /// Make a waiting thread runnable with `r0 = code` (and `r1 = index`).
    pub fn wake(&mut self, t: usize, code: u32, index: Option<u32>) {
        let set_index = matches!(
            self.threads[t].wait.as_ref().map(|w| &w.kind),
            Some(WaitKind::Objects { index: true, .. })
        );
        self.cancel_wait(t);
        let seq = self.next_seq();
        let th = &mut self.threads[t];
        th.ctx.r[0] = code;
        if set_index {
            th.ctx.r[1] = index.unwrap_or(0);
        }
        th.status = Status::Ready;
        th.ready_seq = seq;
    }

    /// Is `obj` signaled for thread `t`?
    pub fn signaled(&self, obj: ObjId, t: usize) -> bool {
        match self.objects.get(obj) {
            Some(KObject::Event(e)) => e.signaled,
            Some(KObject::Timer(tm)) => tm.signaled,
            Some(KObject::Semaphore(s)) => s.count > 0,
            Some(KObject::Mutex(m)) => m.owner.is_none() || m.owner == Some(t),
            Some(KObject::Thread(s)) => self.threads[*s].status == Status::Dead,
            Some(KObject::Process) => self.proc.exited,
            Some(KObject::ClientPort(_)) => true,
            _ => false,
        }
    }

    /// Take a signaled object (one-shot reset, semaphore count, mutex).
    pub fn acquire(&mut self, obj: ObjId, t: usize) {
        match self.objects.get_mut(obj) {
            Some(KObject::Event(e)) => {
                if e.reset == ResetType::OneShot {
                    e.signaled = false;
                }
            }
            Some(KObject::Timer(tm)) => {
                if tm.reset == ResetType::OneShot {
                    tm.signaled = false;
                }
            }
            Some(KObject::Semaphore(s)) => s.count -= 1,
            Some(KObject::Mutex(m)) => {
                let first = m.owner.is_none();
                m.owner = Some(t);
                m.count += 1;
                if first {
                    self.threads[t].held.push(obj);
                }
            }
            _ => {}
        }
    }

    /// Try to satisfy a wait right away: Some((index)) when done.
    pub fn try_wait(&mut self, t: usize, objs: &[ObjId], all: bool) -> Option<u32> {
        if all {
            if !objs.is_empty() && objs.iter().all(|&o| self.signaled(o, t)) {
                for &o in objs {
                    self.acquire(o, t);
                }
                return Some(0);
            }
            None
        } else {
            let i = objs.iter().position(|&o| self.signaled(o, t))?;
            self.acquire(objs[i], t);
            Some(i as u32)
        }
    }

    /// Wake every waiting thread whose objects are now signaled, highest
    /// priority first (FIFO among equals).
    ///
    /// Runs on every release, signal and exit - games poll with a mutex
    /// thousands of times per frame (SF64: ~1400 ReleaseMutex) - so it
    /// does not allocate: the candidates sit on the stack and a thread's
    /// objects are only copied once they can satisfy its wait.
    pub fn resolve_waits(&mut self) {
        let mut buf = [0usize; 64];
        let mut more: Vec<usize> = Vec::new();
        let mut n = 0;
        for (i, t) in self.threads.iter().enumerate() {
            let objects = matches!(
                t.wait.as_ref().map(|w| &w.kind),
                Some(WaitKind::Objects { .. })
            );
            if t.status == Status::Waiting && objects {
                if n < buf.len() {
                    buf[n] = i;
                } else {
                    if more.is_empty() {
                        more.extend_from_slice(&buf);
                    }
                    more.push(i);
                }
                n += 1;
            }
        }
        let order: &mut [usize] = if n <= buf.len() {
            &mut buf[..n]
        } else {
            &mut more
        };
        order.sort_by_key(|&i| {
            (
                self.threads[i].priority,
                self.threads[i].wait.as_ref().unwrap().seq,
            )
        });
        for &t in order.iter() {
            // `try_wait`'s condition, without taking anything.
            let ready = match self.threads[t].wait.as_ref() {
                Some(Wait {
                    kind: WaitKind::Objects { objs, all, .. },
                    ..
                }) => {
                    if *all {
                        !objs.is_empty() && objs.iter().all(|&o| self.signaled(o, t))
                    } else {
                        objs.iter().any(|&o| self.signaled(o, t))
                    }
                }
                _ => false,
            };
            if !ready {
                continue;
            }
            let Some(Wait {
                kind: WaitKind::Objects { objs, all, .. },
                ..
            }) = self.threads[t].wait.clone()
            else {
                continue;
            };
            if let Some(i) = self.try_wait(t, &objs, all) {
                self.wake(t, 0, Some(i));
            }
        }
    }

    // ---- events / timers / semaphores / mutexes ----

    pub fn signal_event(&mut self, obj: ObjId) {
        let reset = match self.objects.get_mut(obj) {
            Some(KObject::Event(e)) => {
                e.signaled = true;
                e.reset
            }
            _ => return,
        };
        self.resolve_waits();
        if reset == ResetType::Pulse {
            if let Some(KObject::Event(e)) = self.objects.get_mut(obj) {
                e.signaled = false;
            }
        }
    }

    pub fn clear_event(&mut self, obj: ObjId) {
        if let Some(KObject::Event(e)) = self.objects.get_mut(obj) {
            e.signaled = false;
        }
    }

    pub fn set_timer(&mut self, obj: ObjId, initial: i64, interval: i64) -> Result<(), u32> {
        let generation = match self.objects.get_mut(obj) {
            Some(KObject::Timer(tm)) => {
                tm.generation = tm.generation.wrapping_add(1);
                tm.interval = Self::ns_to_ticks(interval);
                tm.armed = true;
                tm.generation
            }
            _ => return Err(result::INVALID_HANDLE),
        };
        let at = self.time + Self::ns_to_ticks(initial);
        self.schedule(at, Ev::Timer { obj, generation });
        Ok(())
    }

    pub fn cancel_timer(&mut self, obj: ObjId) -> Result<(), u32> {
        match self.objects.get_mut(obj) {
            Some(KObject::Timer(tm)) => {
                tm.generation = tm.generation.wrapping_add(1);
                tm.armed = false;
                Ok(())
            }
            _ => Err(result::INVALID_HANDLE),
        }
    }

    /// Returns the previous count.
    pub fn release_semaphore(&mut self, obj: ObjId, n: i32) -> Result<i32, u32> {
        let prev = match self.objects.get_mut(obj) {
            Some(KObject::Semaphore(s)) => {
                if n < 0 || s.count + n > s.max {
                    return Err(result::OUT_OF_RANGE);
                }
                let p = s.count;
                s.count += n;
                p
            }
            _ => return Err(result::INVALID_HANDLE),
        };
        self.resolve_waits();
        Ok(prev)
    }

    pub fn release_mutex(&mut self, obj: ObjId, t: usize) -> Result<(), u32> {
        match self.objects.get_mut(obj) {
            Some(KObject::Mutex(m)) => {
                if m.owner != Some(t) {
                    return Err(result::NOT_OWNER);
                }
                m.count -= 1;
                if m.count == 0 {
                    m.owner = None;
                    self.threads[t].held.retain(|&h| h != obj);
                }
            }
            _ => return Err(result::INVALID_HANDLE),
        }
        self.resolve_waits();
        Ok(())
    }

    // ---- address arbiter ----

    /// svcArbitrateAddress. `Ok(true)` = the thread blocked.
    pub fn arbitrate(
        &mut self,
        t: usize,
        arbiter: ObjId,
        addr: u32,
        ty: u32,
        value: i32,
        timeout_ns: i64,
    ) -> Result<bool, u32> {
        match ty {
            0 => {
                let mut waiters: Vec<usize> = self
                    .threads
                    .iter()
                    .enumerate()
                    .filter(|(_, th)| {
                        th.status == Status::Waiting
                            && matches!(
                                th.wait.as_ref().map(|w| &w.kind),
                                Some(WaitKind::Arbiter { arbiter: a, addr: x }) if *a == arbiter && *x == addr
                            )
                    })
                    .map(|(i, _)| i)
                    .collect();
                waiters.sort_by_key(|&i| {
                    (
                        self.threads[i].priority,
                        self.threads[i].wait.as_ref().unwrap().seq,
                    )
                });
                let n = if value < 0 {
                    waiters.len()
                } else {
                    (value as usize).min(waiters.len())
                };
                for &w in &waiters[..n] {
                    self.wake(w, 0, None);
                }
                Ok(false)
            }
            1..=4 => {
                let cur = self.mem.read32(addr).ok_or(result::INVALID_ADDRESS)? as i32;
                if cur < value {
                    if ty == 2 || ty == 4 {
                        self.mem.write32(addr, cur.wrapping_sub(1) as u32);
                    }
                    let timeout = if ty >= 3 { timeout_ns.max(0) } else { -1 };
                    self.block(t, WaitKind::Arbiter { arbiter, addr }, timeout);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            _ => Err(result::INVALID_ENUM),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel_with_threads(prios: &[u8]) -> (Kernel, Vec<usize>) {
        let mut k = Kernel::new(false, 0);
        let ts = prios
            .iter()
            .map(|&p| k.create_thread(0x0010_0000, 0, 0x0F00_0000, p, 0).unwrap())
            .collect();
        (k, ts)
    }

    #[test]
    fn scheduler_picks_priority_then_fifo() {
        let (mut k, t) = kernel_with_threads(&[0x30, 0x20, 0x20]);
        assert_eq!(k.pick(0), Some(t[1]), "lowest value wins, oldest first");
        k.threads[t[1]].status = Status::Running;
        k.current[0] = Some(t[1]);
        assert_eq!(k.pick(0), Some(t[1]), "no time slicing among equals");
        k.threads[t[0]].priority = 0x18;
        assert_eq!(k.pick(0), Some(t[0]), "a higher priority thread preempts");
        assert_eq!(k.pick(1), None, "core 1 has nothing");
    }

    #[test]
    fn oneshot_event_wakes_one_waiter_sticky_wakes_all() {
        let (mut k, t) = kernel_with_threads(&[0x30, 0x28]);
        let e = k.new_event(ResetType::OneShot, "e");
        for &th in &t {
            k.block(
                th,
                WaitKind::Objects {
                    objs: vec![e],
                    all: false,
                    index: false,
                },
                -1,
            );
        }
        k.signal_event(e);
        assert_eq!(
            k.threads[t[1]].status,
            Status::Ready,
            "higher priority first"
        );
        assert_eq!(k.threads[t[0]].status, Status::Waiting);
        k.signal_event(e);
        assert_eq!(k.threads[t[0]].status, Status::Ready);

        let (mut k, t) = kernel_with_threads(&[0x30, 0x28]);
        let s = k.new_event(ResetType::Sticky, "s");
        for &th in &t {
            k.block(
                th,
                WaitKind::Objects {
                    objs: vec![s],
                    all: false,
                    index: false,
                },
                -1,
            );
        }
        k.signal_event(s);
        assert!(t.iter().all(|&th| k.threads[th].status == Status::Ready));
        assert!(k.signaled(s, t[0]), "sticky stays signaled");
    }

    /// One-shot signals wake one waiter each: highest priority first,
    /// FIFO among equals - with few waiters (kept on the stack) and with
    /// more than `resolve_waits` keeps there.
    #[test]
    fn waiters_wake_by_priority_then_fifo() {
        for count in [5usize, 70] {
            let prios: Vec<u8> = (0..count).map(|i| 0x18 + (i * 7 % 5) as u8).collect();
            let (mut k, t) = kernel_with_threads(&prios);
            let e = k.new_event(ResetType::OneShot, "e");
            for &th in &t {
                k.block(
                    th,
                    WaitKind::Objects {
                        objs: vec![e],
                        all: false,
                        index: false,
                    },
                    -1,
                );
            }
            let mut want: Vec<usize> = (0..count).collect();
            want.sort_by_key(|&i| prios[i]);
            let mut got = Vec::new();
            for _ in 0..count {
                k.signal_event(e);
                let woken: Vec<usize> = (0..count)
                    .filter(|&i| !got.contains(&i))
                    .filter(|&i| k.threads[t[i]].status == Status::Ready)
                    .collect();
                assert_eq!(woken.len(), 1, "one waiter per one-shot signal");
                got.push(woken[0]);
            }
            assert_eq!(got, want, "{count} waiters");
        }
    }

    #[test]
    fn pulse_event_resets_after_waking() {
        let (mut k, t) = kernel_with_threads(&[0x30]);
        let p = k.new_event(ResetType::Pulse, "p");
        k.block(
            t[0],
            WaitKind::Objects {
                objs: vec![p],
                all: false,
                index: false,
            },
            -1,
        );
        k.signal_event(p);
        assert_eq!(k.threads[t[0]].status, Status::Ready);
        assert!(!k.signaled(p, t[0]));
    }

    #[test]
    fn wait_any_reports_index_and_wait_all_needs_every_object() {
        let (mut k, t) = kernel_with_threads(&[0x30, 0x30]);
        let a = k.new_event(ResetType::OneShot, "a");
        let b = k.new_event(ResetType::OneShot, "b");
        k.block(
            t[0],
            WaitKind::Objects {
                objs: vec![a, b],
                all: false,
                index: true,
            },
            -1,
        );
        k.block(
            t[1],
            WaitKind::Objects {
                objs: vec![a, b],
                all: true,
                index: true,
            },
            -1,
        );
        k.signal_event(b);
        assert_eq!(k.threads[t[0]].status, Status::Ready);
        assert_eq!(k.threads[t[0]].ctx.r[1], 1);
        assert_eq!(
            k.threads[t[1]].status,
            Status::Waiting,
            "b was consumed by t0"
        );
        k.signal_event(a);
        k.signal_event(b);
        assert_eq!(k.threads[t[1]].status, Status::Ready);
    }

    #[test]
    fn timeouts_fire_at_their_tick() {
        let (mut k, t) = kernel_with_threads(&[0x30, 0x30]);
        let e = k.new_event(ResetType::OneShot, "e");
        k.block(
            t[0],
            WaitKind::Objects {
                objs: vec![e],
                all: false,
                index: false,
            },
            1_000_000,
        );
        k.block(t[1], WaitKind::Sleep, 2_000_000);
        let one_ms = Kernel::ns_to_ticks(1_000_000);
        k.fire_due(one_ms - 1);
        assert_eq!(k.threads[t[0]].status, Status::Waiting);
        k.fire_due(one_ms);
        assert_eq!(k.threads[t[0]].status, Status::Ready);
        assert_eq!(k.threads[t[0]].ctx.r[0], result::TIMEOUT);
        k.fire_due(2 * one_ms);
        assert_eq!(k.threads[t[1]].ctx.r[0], 0, "sleep ends with success");
    }

    #[test]
    fn mutex_is_recursive_and_hands_over_on_release() {
        let (mut k, t) = kernel_with_threads(&[0x30, 0x30]);
        let m = k.objects.create(KObject::Mutex(Mutex {
            owner: None,
            count: 0,
        }));
        assert_eq!(k.try_wait(t[0], &[m], false), Some(0));
        assert_eq!(k.try_wait(t[0], &[m], false), Some(0), "recursive");
        assert_eq!(k.try_wait(t[1], &[m], false), None);
        k.block(
            t[1],
            WaitKind::Objects {
                objs: vec![m],
                all: false,
                index: false,
            },
            -1,
        );
        assert_eq!(k.release_mutex(m, t[1]), Err(result::NOT_OWNER));
        k.release_mutex(m, t[0]).unwrap();
        assert_eq!(k.threads[t[1]].status, Status::Waiting, "still held once");
        k.release_mutex(m, t[0]).unwrap();
        assert_eq!(k.threads[t[1]].status, Status::Ready);
        assert!(
            matches!(k.objects.get(m), Some(KObject::Mutex(Mutex { owner: Some(o), .. })) if *o == t[1])
        );
    }

    #[test]
    fn semaphore_counts() {
        let (mut k, t) = kernel_with_threads(&[0x30]);
        let s = k
            .objects
            .create(KObject::Semaphore(Semaphore { count: 0, max: 2 }));
        k.block(
            t[0],
            WaitKind::Objects {
                objs: vec![s],
                all: false,
                index: false,
            },
            -1,
        );
        assert_eq!(k.release_semaphore(s, 2), Ok(0));
        assert_eq!(k.threads[t[0]].status, Status::Ready);
        assert!(matches!(
            k.objects.get(s),
            Some(KObject::Semaphore(Semaphore { count: 1, .. }))
        ));
        assert_eq!(k.release_semaphore(s, 2), Err(result::OUT_OF_RANGE));
    }

    #[test]
    fn timer_periodic_and_cancel() {
        let (mut k, t) = kernel_with_threads(&[0x30]);
        let tm = k.objects.create(KObject::Timer(Timer {
            signaled: false,
            reset: ResetType::OneShot,
            generation: 0,
            interval: 0,
            armed: false,
        }));
        k.set_timer(tm, 1000, 1000).unwrap();
        k.block(
            t[0],
            WaitKind::Objects {
                objs: vec![tm],
                all: false,
                index: false,
            },
            -1,
        );
        let step = Kernel::ns_to_ticks(1000);
        k.fire_due(step);
        assert_eq!(k.threads[t[0]].status, Status::Ready);
        k.fire_due(2 * step);
        assert!(k.signaled(tm, t[0]), "fired again");
        k.cancel_timer(tm).unwrap();
        k.acquire(tm, t[0]);
        k.fire_due(10 * step);
        assert!(!k.signaled(tm, t[0]), "cancelled");
    }

    #[test]
    fn arbiter_wait_signal_and_decrement() {
        let (mut k, t) = kernel_with_threads(&[0x30, 0x20, 0x28]);
        let arb = k.objects.create(KObject::AddressArbiter);
        let addr = k.threads[t[0]].tls; // any mapped word
        k.mem.write32(addr, 0);
        assert_eq!(
            k.arbitrate(t[0], arb, addr, 1, 0, -1),
            Ok(false),
            "0 < 0 is false"
        );
        assert_eq!(k.arbitrate(t[0], arb, addr, 2, 1, -1), Ok(true));
        assert_eq!(k.mem.read32(addr), Some(u32::MAX), "decremented");
        assert_eq!(k.arbitrate(t[1], arb, addr, 1, 1, -1), Ok(true));
        assert_eq!(k.arbitrate(t[2], arb, addr, 3, 1, 5000), Ok(true));
        // Signal one: the highest priority waiter (t1).
        k.arbitrate(t[2], arb, addr, 0, 1, 0).unwrap();
        assert_eq!(k.threads[t[1]].status, Status::Ready);
        assert_eq!(k.threads[t[0]].status, Status::Waiting);
        k.fire_due(Kernel::ns_to_ticks(5000));
        assert_eq!(k.threads[t[2]].ctx.r[0], result::TIMEOUT);
        k.arbitrate(t[1], arb, addr, 0, -1, 0).unwrap();
        assert_eq!(k.threads[t[0]].status, Status::Ready);
    }

    #[test]
    fn exiting_thread_signals_and_frees_mutexes() {
        let (mut k, t) = kernel_with_threads(&[0x30, 0x30]);
        let m = k.objects.create(KObject::Mutex(Mutex {
            owner: None,
            count: 0,
        }));
        k.try_wait(t[0], &[m], false).unwrap();
        let th = k.threads[t[0]].obj;
        k.objects.retain(th);
        k.block(
            t[1],
            WaitKind::Objects {
                objs: vec![th, m],
                all: true,
                index: false,
            },
            -1,
        );
        k.exit_thread(t[0]);
        assert_eq!(k.threads[t[1]].status, Status::Ready);
    }
}
