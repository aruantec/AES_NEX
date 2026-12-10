//! The N64 core's helper threads, as a host application sees them: idle
//! helpers use no CPU, and dropping the instance stops every one. (A
//! test binary of its own: the process-wide counters must not see other
//! tests' threads.)

use aruannex::n64::{N64, threads};
use std::time::Duration;

/// A minimal image: header and an empty boot area (runs NOPs).
fn image() -> Vec<u8> {
    let mut v = vec![0u8; 0x101000];
    v[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
    v[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
    v[0x20..0x24].copy_from_slice(b"TEST");
    v[0x3B..0x3F].copy_from_slice(b"NTSE");
    v
}

#[test]
fn helpers_idle_without_cpu_and_stop_on_drop() {
    assert_eq!(threads::live_helpers(), 0);
    let mut n = N64::from_bytes(image()).unwrap();
    n.set_threads(6);
    // Every pool: native bands, shadow drawing + bands, VI scan-out.
    n.set_upscale(4);
    for _ in 0..20 {
        n.run_frame();
        n.take_audio();
    }
    let live = threads::live_helpers();
    assert!(live >= 3, "{live} helpers");

    // Paused (no frames run): the helpers must block, not spin.
    std::thread::sleep(Duration::from_millis(200));
    if let Some(t0) = threads::process_cpu_ns() {
        std::thread::sleep(Duration::from_millis(500));
        let used = threads::process_cpu_ns().unwrap() - t0;
        eprintln!("paused: {:.2} ms of CPU in 500 ms", used as f64 / 1e6);
        // Well under 5% of one core over the half second.
        assert!(
            used < 25_000_000,
            "paused core used {} ms of CPU",
            used / 1_000_000
        );
    }

    // Changing the budget or the scale rebuilds the pools without
    // leaking the old threads.
    n.set_threads(3);
    n.set_upscale(2);
    n.run_frame();
    n.set_upscale(1);
    n.run_frame();
    assert!(threads::live_helpers() <= live);

    drop(n);
    assert_eq!(threads::live_helpers(), 0, "helper threads left after drop");
}
