//! Host threads: how many the N64 core keeps busy, and how they are
//! shared out between the RDP worker's band helpers, the upscaled
//! (shadow) drawing and the VI scan-out.
//!
//! The budget counts every thread the core may keep busy, the
//! emulation thread included. By default it is the host's hardware
//! threads minus two (left to the front end: its UI, audio and other
//! threads stay fluid); `N64_THREADS=<n>` in the environment or
//! `N64::set_threads(n)` override it.
//!
//! Every helper thread (RDP worker and band helpers, shadow drawing,
//! VI scan-out) starts with `helper_started`: it runs below normal
//! priority (Windows; the emulation thread keeps normal priority, so
//! the host's UI and audio win over the helpers) and is counted in
//! `live_helpers` until it exits. Idle helpers block (a short bounded
//! spin first), they never poll.

use std::sync::atomic::{AtomicUsize, Ordering};

static LIVE: AtomicUsize = AtomicUsize::new(0);

/// Helper threads of every N64 instance currently running.
pub fn live_helpers() -> usize {
    LIVE.load(Ordering::SeqCst)
}

/// Held by a helper thread for its lifetime (see the module notes).
pub(crate) struct Helper(());

impl Drop for Helper {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Call first thing on a helper thread; keep the result alive.
pub(crate) fn helper_started() -> Helper {
    LIVE.fetch_add(1, Ordering::SeqCst);
    below_normal_priority();
    Helper(())
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    pub struct FileTime {
        lo: u32,
        hi: u32,
    }
    impl FileTime {
        pub fn ns(&self) -> u64 {
            ((self.hi as u64) << 32 | self.lo as u64) * 100
        }
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetCurrentThread() -> *mut c_void;
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
        pub fn GetProcessTimes(
            process: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    pub const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
}

pub(crate) fn below_normal_priority() {
    #[cfg(windows)]
    // SAFETY: plain Win32 calls on the current thread's pseudo handle.
    unsafe {
        os::SetThreadPriority(os::GetCurrentThread(), os::THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// CPU time this process has used so far (all threads, user + kernel),
/// in ns; None where it can't be read.
pub fn process_cpu_ns() -> Option<u64> {
    #[cfg(windows)]
    {
        let (mut c, mut e, mut k, mut u) = Default::default();
        // SAFETY: valid out pointers, the current process' pseudo handle.
        let ok =
            unsafe { os::GetProcessTimes(os::GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
        let _ = (&c, &e);
        (ok != 0).then(|| k.ns() + u.ns())
    }
    #[cfg(target_os = "linux")]
    {
        // utime + stime in clock ticks (USER_HZ, 100 on every Linux ABI).
        let s = std::fs::read_to_string("/proc/self/stat").ok()?;
        let rest = &s[s.rfind(')')? + 2..];
        let f: Vec<&str> = rest.split_whitespace().collect();
        let ticks: u64 = f.get(11)?.parse::<u64>().ok()? + f.get(12)?.parse::<u64>().ok()?;
        Some(ticks * 10_000_000)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// The default budget: `N64_THREADS`, else the hardware threads less
/// two, at least 1.
pub fn default_threads() -> usize {
    if let Some(n) = std::env::var("N64_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return n;
    }
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2))
        .unwrap_or(1)
        .max(1)
}

/// How a budget is spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    /// Band helpers of the native RDP worker (besides the worker).
    pub native_helpers: usize,
    /// Band helpers of the shadow drawing thread (besides that thread).
    pub hires_helpers: usize,
    /// Threads of the VI scan-out (the emulation thread included).
    pub vi: usize,
}

/// Share `threads` out for upscale factor `upscale` (1 = off). The
/// emulation thread and the RDP worker always exist; at 2x and up so
/// does the shadow drawing thread. The native VI scan-out runs at the
/// end of a field while the drawing threads idle or wait for it, so it
/// may use them all.
pub fn split(threads: usize, upscale: u32) -> Split {
    let threads = threads.max(1);
    // Beyond the emulation thread and the worker.
    let spare = threads.saturating_sub(2);
    // Upscaled pictures are scanned out on the shadow drawing's bands;
    // this share only serves the native fallback.
    let vi = if upscale <= 1 {
        threads
    } else {
        threads.div_ceil(2)
    }
    .clamp(1, 16);
    if upscale <= 1 {
        return Split {
            native_helpers: spare.min(15),
            hires_helpers: 0,
            vi,
        };
    }
    // The shadows are n^2 times the native pixels: their drawing gets
    // every thread left. The native helpers only wake for the few
    // large primitives, so they share cores with it.
    let spare = spare.saturating_sub(1);
    Split {
        native_helpers: (spare / 4).min(3),
        hires_helpers: spare.min(31),
        vi,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_is_shared_out() {
        // A budget of 15 (17 hardware threads).
        assert_eq!(
            split(15, 1),
            Split {
                native_helpers: 13,
                hires_helpers: 0,
                vi: 15
            }
        );
        assert_eq!(
            split(15, 4),
            Split {
                native_helpers: 3,
                hires_helpers: 12,
                vi: 8
            }
        );
        // A single thread: no helpers at all.
        assert_eq!(
            split(1, 4),
            Split {
                native_helpers: 0,
                hires_helpers: 0,
                vi: 1
            }
        );
        assert!(default_threads() >= 1);
    }
}
