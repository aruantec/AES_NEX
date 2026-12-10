//! Helper threads for drawing one large primitive in bands of rows.
//!
//! `Pool::run(n, f)` calls `f(0) .. f(n - 1)` spread over the helpers
//! and the calling thread, and returns when every call has returned.
//! Helpers spin briefly between jobs (primitives come in quick
//! succession), then sleep.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// A job: the task function (lifetime erased; `run` outlives its use),
/// how many tasks it has, the next task to hand out and how many are
/// done. Each job has its own counters, so a helper still holding an
/// old job finds no task left in it.
struct Job {
    f: *const (dyn Fn(usize) + Sync),
    tasks: usize,
    next: AtomicUsize,
    finished: AtomicUsize,
}

// SAFETY: `f` points at a `Sync` closure that `run` keeps alive until
// every task of the job has finished; after that no task is handed out.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Take and run tasks until none are left.
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::AcqRel);
            if i >= self.tasks {
                break;
            }
            // SAFETY: see `Job`.
            unsafe { (*self.f)(i) };
            self.finished.fetch_add(1, Ordering::AcqRel);
        }
    }
}

struct Shared {
    /// (job generation, job).
    slot: Mutex<(u64, Option<Arc<Job>>)>,
    start: Condvar,
    generation: AtomicUsize,
    quit: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Pool {
    /// `helpers` threads besides the caller.
    pub fn new(helpers: usize) -> Pool {
        Pool::with_spin(helpers, SPIN, "n64-rdp-band")
    }
}

/// Spin iterations a helper waits for the next job before sleeping.
const SPIN: u32 = 2_000;

impl Pool {
    /// `helpers` threads named `name<i>` that spin `spin` iterations
    /// for the next job before sleeping (jobs that come in bursts want
    /// a long spin; occasional ones a short one, not to hold cores the
    /// other threads need).
    pub fn with_spin(helpers: usize, spin: u32, name: &str) -> Pool {
        let shared = Arc::new(Shared {
            slot: Mutex::new((0, None)),
            start: Condvar::new(),
            generation: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
        });
        let threads = (0..helpers)
            .map(|i| {
                let sh = shared.clone();
                std::thread::Builder::new()
                    .name(format!("{name}{i}"))
                    .spawn(move || helper(&sh, spin))
                    .expect("RDP helper thread")
            })
            .collect();
        Pool { shared, threads }
    }

    /// Threads that work on a job (helpers + the caller).
    pub fn width(&self) -> usize {
        self.threads.len() + 1
    }

    pub fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if tasks == 0 {
            return;
        }
        let sh = &*self.shared;
        // SAFETY: the reference only lives on in helpers until
        // `finished` reaches `tasks`, which this call waits for.
        let f: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
        let job = Arc::new(Job {
            f,
            tasks,
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
        });
        {
            let mut g = sh.slot.lock().unwrap();
            g.0 += 1;
            g.1 = Some(job.clone());
            sh.generation.store(g.0 as usize, Ordering::Release);
        }
        sh.start.notify_all();
        // Work alongside the helpers.
        job.work();
        while job.finished.load(Ordering::Acquire) < tasks {
            std::hint::spin_loop();
        }
        sh.slot.lock().unwrap().1 = None;
    }
}

fn helper(sh: &Shared, spin: u32) {
    let _helper = crate::n64::threads::helper_started();
    let mut seen = 0usize;
    loop {
        // Wait for a new generation: spin first, then sleep.
        let mut spins = 0;
        while sh.generation.load(Ordering::Acquire) == seen {
            if sh.quit.load(Ordering::Relaxed) {
                return;
            }
            spins += 1;
            if spins < spin {
                std::hint::spin_loop();
                continue;
            }
            let g = sh.slot.lock().unwrap();
            if g.0 as usize == seen && !sh.quit.load(Ordering::Relaxed) {
                drop(sh.start.wait(g).unwrap());
            }
        }
        let job = {
            let g = sh.slot.lock().unwrap();
            seen = g.0 as usize;
            g.1.clone()
        };
        if let Some(job) = job {
            job.work();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Relaxed);
        {
            let _g = self.shared.slot.lock().unwrap();
        }
        self.shared.start.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
