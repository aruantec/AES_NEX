//! The ARM11 recompiler against the interpreter on the local games
//! (skipped when absent; `N3DS_GAMES` overrides the folder; only the
//! images at the top level are used). Each game runs the same frames
//! twice, compiled and interpreted, with a fixed clock; the screens and
//! the instruction counts must match at every checkpoint.
//! `cargo test --release --test n3ds_jit -- --ignored --nocapture`
//! (`N3DS_JIT_FRAMES` = frames per game, default 600).

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::kernel::{BootOptions, Inputs};
use std::path::{Path, PathBuf};

fn games() -> Option<PathBuf> {
    let p = std::env::var_os("N3DS_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\3DS"));
    p.is_dir().then_some(p)
}

fn images(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("3ds") || e.eq_ignore_ascii_case("cci"))
        })
        .collect();
    v.sort();
    v
}

/// (screen hash, instructions) every 60 frames; A tapped now and then.
/// Each run starts from its own EMPTY save folder: a game that writes its
/// save (SF64 3D creates its files on first boot) takes another path
/// when the files exist, so a shared folder made the second run differ.
fn trace(path: &Path, frames: u64, jit: bool) -> Vec<(u64, u64)> {
    let saves = std::env::temp_dir().join(format!(
        "aruannex-3ds-jit-{}-{jit}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&saves);
    let opts = BootOptions {
        save_root: saves.clone(),
        ..BootOptions::default()
    };
    let Ok(mut n) = N3ds::load(path, opts) else {
        return Vec::new();
    };
    n.sys.k.boot_unix_ms = 1_700_000_000_000;
    for c in n.sys.cores.iter_mut() {
        c.set_jit(jit);
    }
    let mut out = Vec::new();
    for f in 0..frames {
        let mut i = Inputs::default();
        if f % 150 >= 140 {
            i.buttons |= 1;
        }
        n.set_inputs(i);
        n.run_frame();
        if (f + 1) % 60 == 0 {
            let s = n.screens();
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for p in s.top.iter().chain(s.bottom.iter()) {
                h = (h ^ *p as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
            out.push((h, n.sys.instructions));
        }
        if !n.sys.running() {
            break;
        }
    }
    drop(n);
    let _ = std::fs::remove_dir_all(&saves);
    out
}

#[test]
#[ignore]
fn n3ds_recompiler_matches_interpreter_in_games() {
    if !aruan_arm11::JIT_SUPPORTED {
        return;
    }
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let frames = std::env::var("N3DS_JIT_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    for path in images(&dir) {
        let a = trace(&path, frames, false);
        let b = trace(&path, frames, true);
        let name = path.file_name().unwrap().to_string_lossy();
        println!("{name}: {} checkpoints", a.len());
        assert_eq!(a, b, "{name}: compiled run differs from the interpreter");
    }
}
