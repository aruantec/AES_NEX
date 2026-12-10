//! The N64's speed paths (idle-loop skipping, the RDP worker thread, the
//! RSP's compiled blocks) must not change a single bit: games run with
//! them and with the plain reference configuration reach identical
//! machine states (savestate bytes) and pictures. Uses the local game collection (`N64_GAMES`,
//! default F:\Games\Consoles\Nintendo\N64); skips games that are absent.

use aruannex::n64::N64;
use std::path::PathBuf;

fn games() -> Option<PathBuf> {
    let p = std::env::var_os("N64_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\N64"));
    p.is_dir().then_some(p)
}

fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
    }
    h
}

/// (frame, framebuffer hash, savestate hash) every `every` frames.
fn trace(path: &std::path::Path, frames: u64, every: u64, fast: bool) -> Vec<(u64, u64, u64)> {
    let mut n = N64::load(path).unwrap();
    n.idle_skip = fast;
    n.set_rdp_threaded(fast);
    n.bus.rsp.set_fast(fast);
    let mut out = Vec::new();
    for f in 1..=frames {
        n.run_frame();
        n.take_audio();
        if f % every == 0 {
            let (px, _, _) = n.framebuffer();
            let bytes: Vec<u8> = px.iter().flat_map(|p| p.to_le_bytes()).collect();
            out.push((f, fnv(&bytes), fnv(&n.save_state())));
        }
    }
    out
}

fn check(name: &str, frames: u64) {
    let Some(dir) = games() else {
        eprintln!("skipped: game directory not found");
        return;
    };
    let p = dir.join(name);
    if !p.exists() {
        eprintln!("skipped: {name} not found");
        return;
    }
    let reference = trace(&p, frames, 50, false);
    let fast = trace(&p, frames, 50, true);
    assert_eq!(reference, fast, "{name}: fast path diverged");
}

#[test]
fn super_mario_64_fast_path_is_exact() {
    check("Super Mario 64 (USA).zip", 400);
}

#[test]
fn mario_kart_64_fast_path_is_exact() {
    check("Mario Kart 64 (USA).zip", 400);
}

#[test]
fn ocarina_of_time_fast_path_is_exact() {
    check("Legend of Zelda, The - Ocarina of Time (USA).zip", 400);
}

#[test]
fn goldeneye_fast_path_is_exact() {
    check("GoldenEye 007.zip", 400);
}

#[test]
fn banjo_kazooie_fast_path_is_exact() {
    // Large primitives drawn in bands, scan-outs racing the worker.
    check("Banjo-Kazooie.zip", 300);
}

#[test]
fn resident_evil_2_fast_path_is_exact() {
    // A counting idle loop (b self; daddiu).
    check("Resident Evil 2.zip", 300);
}
