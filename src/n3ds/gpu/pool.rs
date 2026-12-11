//! Persistent helper threads for drawing batches in bands.
//!
//! `Pool::run(n, f)` calls `f(0) .. f(n - 1)` spread over the helpers and
//! the calling thread and returns when all calls have returned. Helpers
//! spin briefly for the next job, then sleep on a condition variable.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

struct Task {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}

// SAFETY: `f` is only called while `run` (which owns the closure) waits
// for the task to finish; once `next >= n` nobody calls it again.
unsafe impl Send for Task {}
unsafe impl Sync for Task {}

impl Task {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::AcqRel);
            if i >= self.n {
                return;
            }
            unsafe { (*self.f)(i) };
            self.done.fetch_add(1, Ordering::AcqRel);
        }
    }
}

struct Shared {
    slot: Mutex<Option<Arc<Task>>>,
    wake: Condvar,
    generation: AtomicU64,
    quit: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

const SPIN: u32 = 4000;

impl Pool {
    /// `helpers` threads besides the caller (0 = everything inline).
    pub fn new(helpers: usize) -> Pool {
        let shared = Arc::new(Shared {
            slot: Mutex::new(None),
            wake: Condvar::new(),
            generation: AtomicU64::new(0),
            quit: AtomicBool::new(false),
        });
        let threads = (0..helpers)
            .map(|i| {
                let sh = shared.clone();
                std::thread::Builder::new()
                    .name(format!("n3ds-gpu{i}"))
                    .spawn(move || helper(sh))
                    .expect("spawn GPU helper")
            })
            .collect();
        Pool { shared, threads }
    }

    pub fn helpers(&self) -> usize {
        self.threads.len()
    }

    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if self.threads.is_empty() || n == 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        // SAFETY: lifetime erased; this function does not return before
        // every call of the task has returned (see `Task`).
        let f: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(f) };
        let task = Arc::new(Task {
            f,
            n,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        });
        {
            let mut s = self.shared.slot.lock().unwrap();
            *s = Some(task.clone());
            self.shared.generation.fetch_add(1, Ordering::AcqRel);
            self.shared.wake.notify_all();
        }
        task.work();
        let mut spins = 0u32;
        while task.done.load(Ordering::Acquire) < n {
            spins += 1;
            if spins < 1 << 12 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        *self.shared.slot.lock().unwrap() = None;
    }
}

fn helper(sh: Arc<Shared>) {
    // Below normal priority (Windows): a front end's UI and audio threads
    // win whenever every core is busy (same rule as the N64 helpers).
    crate::n64::threads::below_normal_priority();
    let mut seen = 0u64;
    loop {
        let mut spins = 0;
        while sh.generation.load(Ordering::Acquire) == seen
            && !sh.quit.load(Ordering::Acquire)
            && spins < SPIN
        {
            std::hint::spin_loop();
            spins += 1;
        }
        let task = {
            let mut s = sh.slot.lock().unwrap();
            loop {
                if sh.quit.load(Ordering::Acquire) {
                    return;
                }
                let g = sh.generation.load(Ordering::Acquire);
                if g != seen {
                    seen = g;
                    break s.clone();
                }
                s = sh.wake.wait(s).unwrap();
            }
        };
        if let Some(t) = task {
            t.work();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Release);
        {
            let _s = self.shared.slot.lock().unwrap();
            self.shared.wake.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_leave_cores_to_the_front_end() {
        use crate::n3ds::gpu::{RESERVED_CORES, threads_for};
        assert_eq!(RESERVED_CORES, 2);
        // 16 logical cores: 14 drawing threads would exceed the cap of 12.
        assert_eq!(threads_for(16), 12);
        assert_eq!(threads_for(8), 6);
        assert_eq!(threads_for(4), 2);
        // Never below one (the calling thread alone).
        assert_eq!(threads_for(2), 1);
        assert_eq!(threads_for(1), 1);
        for cores in 3..=14 {
            assert!(threads_for(cores) + RESERVED_CORES <= cores, "{cores}");
        }
    }

    #[test]
    fn runs_every_task_once() {
        let p = Pool::new(3);
        for round in 0..50 {
            let hits: Vec<AtomicUsize> = (0..37).map(|_| AtomicUsize::new(0)).collect();
            p.run(37, &|i| {
                hits[i].fetch_add(round + 1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == round + 1));
        }
        drop(p);
    }
}
