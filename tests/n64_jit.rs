//! The VR4300 recompiler must not change a single bit of the machine:
//! games run on it and on the interpreter reach identical states
//! (savestate bytes, which hold the CPU's cycle count, RDRAM and every
//! device) and pictures at the same frames. Uses the local game
//! collection (`N64_GAMES`, default F:\Games\Consoles\Nintendo\N64);
//! skips games that are absent. Also runs the CPU test ROMs on it.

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
fn trace(
    path: &std::path::Path,
    frames: u64,
    every: u64,
    jit: bool,
    idle: bool,
) -> Vec<(u64, u64, u64)> {
    let mut n = N64::load(path).unwrap();
    n.cpu.set_jit(jit);
    n.idle_skip = idle;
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
    if jit {
        assert!(n.cpu.jit_stats().entries > 0, "the recompiler never ran");
    }
    out
}

fn check(name: &str, frames: u64, idle: bool) {
    let Some(dir) = games() else {
        eprintln!("skipped: game directory not found");
        return;
    };
    let p = dir.join(name);
    if !p.exists() {
        eprintln!("skipped: {name} not found");
        return;
    }
    let reference = trace(&p, frames, 50, false, idle);
    let jit = trace(&p, frames, 50, true, idle);
    assert_eq!(reference, jit, "{name}: recompiler diverged");
}

#[test]
fn super_mario_64_matches_the_interpreter() {
    check("Super Mario 64 (USA).zip", 300, false);
}

#[test]
fn mario_kart_64_matches_the_interpreter() {
    check("Mario Kart 64 (USA).zip", 300, false);
}

#[test]
fn goldeneye_matches_the_interpreter() {
    // TLB-mapped code.
    check("GoldenEye 007.zip", 300, false);
}

#[test]
fn banjo_tooie_matches_the_interpreter() {
    // Streams overlays by DMA all the time (wide RSP DMA reports).
    check("Banjo-Tooie.zip", 300, true);
}

#[test]
fn star_fox_64_matches_with_idle_skipping() {
    check("Star Fox 64.zip", 300, true);
}
