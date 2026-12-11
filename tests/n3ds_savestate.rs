//! 3DS savestates on the local games (skipped when absent; `N3DS_GAMES`
//! overrides the folder): a loaded state resumes exactly (screens and the
//! whole machine state after the same frames, with the recompiler on and
//! across recompiler / interpreter), shows the saved picture at once, and
//! states of another game or damaged ones are refused without changing
//! the running machine.
//! `cargo test --release --test n3ds_savestate -- --nocapture`

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::kernel::{BootOptions, Inputs};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn games() -> Option<PathBuf> {
    let p = std::env::var_os("N3DS_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\3DS"));
    p.is_dir().then_some(p)
}

/// The top-level image whose name contains `part`.
fn find(part: &str) -> Option<PathBuf> {
    let dir = games()?;
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains(part))
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("3ds") || e.eq_ignore_ascii_case("cci"))
        })
}

fn boot(path: &Path, tag: &str, jit: bool) -> N3ds {
    let root = std::env::temp_dir().join(format!("aruannex-3ds-state-{tag}"));
    let _ = std::fs::remove_dir_all(&root);
    let opts = BootOptions {
        save_root: root,
        ..BootOptions::default()
    };
    let mut n = N3ds::load(path, opts).expect("boot");
    n.sys.k.boot_unix_ms = 1_700_000_000_000;
    for c in n.sys.cores.iter_mut() {
        c.set_jit(jit);
    }
    n
}

fn fnv(h: u64, words: impl Iterator<Item = u64>) -> u64 {
    words.fold(h, |h, w| (h ^ w).wrapping_mul(0x0000_0100_0000_01B3))
}

fn screen_hash(n: &N3ds) -> u64 {
    let s = n.screens();
    fnv(
        0xCBF2_9CE4_8422_2325,
        s.top.iter().chain(s.bottom.iter()).map(|&p| p as u64),
    )
}

/// The same inputs for the same frame number on every run: A tapped now
/// and then, a touch held for a few frames.
fn step(n: &mut N3ds) {
    let f = n.sys.frames;
    let mut i = Inputs::default();
    if f % 90 >= 84 {
        i.buttons |= 1;
    }
    n.set_inputs(i);
    n.set_touch((f % 200 >= 195).then_some((160, 120)));
    n.run_frame();
}

/// Per frame: screens, instruction count and both cores' registers; then
/// the hash of a complete savestate.
fn run(n: &mut N3ds, frames: u64) -> (Vec<u64>, u64) {
    let mut trace = Vec::new();
    for _ in 0..frames {
        step(n);
        let regs = n
            .sys
            .cores
            .iter()
            .flat_map(|c| c.regs().iter().copied().chain([c.cpsr()]))
            .map(u64::from);
        trace.push(fnv(
            screen_hash(n),
            regs.chain([n.sys.instructions, n.sys.now]),
        ));
    }
    let st = n.save_state();
    (
        trace,
        fnv(0xCBF2_9CE4_8422_2325, st.iter().map(|&b| b as u64)),
    )
}

#[test]
fn n3ds_savestate_round_trip_in_ocarina_of_time() {
    let Some(path) = find("Ocarina of Time") else {
        eprintln!("no Ocarina of Time 3D image, skipped");
        return;
    };
    let before: u64 = std::env::var("N3DS_STATE_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(400);
    let after = 150;
    let mut a = boot(&path, "a", true);
    for _ in 0..before {
        step(&mut a);
    }
    assert!(a.sys.running(), "{}", a.sys.report());
    let shown = screen_hash(&a);
    let t = Instant::now();
    let state = a.save_state();
    let save_ms = t.elapsed().as_millis();
    eprintln!(
        "OoT3D state at frame {before}: {:.1} MiB, saved in {save_ms} ms",
        state.len() as f64 / (1 << 20) as f64
    );
    let first = run(&mut a, after);
    assert_ne!(screen_hash(&a), shown, "the picture changes after the save");

    // Same instance: the saved picture at once, then the same frames.
    let t = Instant::now();
    a.load_state(&state).expect("load");
    eprintln!("loaded in {} ms", t.elapsed().as_millis());
    assert_eq!(
        screen_hash(&a),
        shown,
        "the saved picture is on screen at once"
    );
    let again = run(&mut a, after);
    assert_eq!(first.0, again.0, "frames after a load differ");
    assert_eq!(first.1, again.1, "machine state after a load differs");

    // A new instance with the interpreter resumes identically.
    let mut b = boot(&path, "b", false);
    for _ in 0..30 {
        step(&mut b);
    }
    b.load_state(&state).expect("load into a new instance");
    assert_eq!(screen_hash(&b), shown);
    let interp = run(&mut b, after);
    assert_eq!(first.0, interp.0, "interpreter after a load differs");
    assert_eq!(first.1, interp.1);
}

/// The native pictures in memory (what a 1x console shows), whatever
/// the internal scale.
fn native_hash(n: &N3ds) -> u64 {
    let (mut top, mut bottom) = (vec![0u32; 400 * 240], vec![0u32; 320 * 240]);
    let mem = &n.sys.k.mem.phys;
    n.sys.gx.pica.render_screen(mem, 0, false, &mut top);
    n.sys.gx.pica.render_screen(mem, 1, false, &mut bottom);
    fnv(
        0xCBF2_9CE4_8422_2325,
        top.iter().chain(bottom.iter()).map(|&p| p as u64),
    )
}

/// Per frame: instruction count, clock and both cores' registers.
fn cpu_trace(n: &mut N3ds, frames: u64) -> Vec<u64> {
    (0..frames)
        .map(|_| {
            step(n);
            let regs = n
                .sys
                .cores
                .iter()
                .flat_map(|c| c.regs().iter().copied().chain([c.cpsr()]))
                .map(u64::from);
            fnv(0, regs.chain([n.sys.instructions, n.sys.now]))
        })
        .collect()
}

/// A state saved while drawing at 2x holds the native pictures (memory is
/// written back at the end of every frame) and loads into a 1x console,
/// which shows them at once; the machine runs on the same either way —
/// the internal resolution only changes pictures.
#[test]
fn n3ds_savestate_at_a_scale_loads_at_native() {
    let Some(path) = find("Ocarina of Time") else {
        eprintln!("no Ocarina of Time 3D image, skipped");
        return;
    };
    let mut a = boot(&path, "scaled-a", true);
    a.set_scale(2);
    for _ in 0..400 {
        step(&mut a);
    }
    assert_eq!(a.screens().scale, 2);
    assert_eq!(a.screens().top.len(), 800 * 480);
    let shown = native_hash(&a);
    let state = a.save_state();
    let mut b = boot(&path, "scaled-b", true);
    b.load_state(&state).expect("load at 1x");
    assert_eq!(b.scale(), 1);
    assert_eq!(screen_hash(&b), shown, "the saved picture, native, at once");
    // The same instance (its save folder) from the state at 2x, then at
    // 1x: the same run.
    let t2 = cpu_trace(&mut a, 120);
    a.load_state(&state).expect("load");
    a.set_scale(1);
    assert_eq!(screen_hash(&a), shown);
    let t1 = cpu_trace(&mut a, 120);
    assert_eq!(t2, t1, "the internal resolution changed the machine's run");
    // And back: a 1x state loads into a 3x console (surfaces drawn anew).
    let state = b.save_state();
    let mut c = boot(&path, "scaled-c", true);
    c.set_scale(3);
    c.load_state(&state).expect("load at 3x");
    assert_eq!(native_hash(&c), native_hash(&b));
    let s = c.screens();
    assert_eq!(
        (s.scale, s.top.len(), s.bottom.len()),
        (3, 1200 * 720, 960 * 720)
    );
    for _ in 0..30 {
        step(&mut c);
    }
}

#[test]
fn n3ds_savestate_refuses_other_games_and_damaged_data() {
    let (Some(oot), Some(other)) = (find("Ocarina of Time"), find("Star Fox")) else {
        eprintln!("games absent, skipped");
        return;
    };
    let mut a = boot(&oot, "c", true);
    for _ in 0..120 {
        step(&mut a);
    }
    let state = a.save_state();
    let mut b = boot(&other, "d", true);
    for _ in 0..60 {
        step(&mut b);
    }
    let shown = screen_hash(&b);
    let before = b.save_state();
    let err = b.load_state(&state).unwrap_err();
    assert!(err.contains("another game"), "{err}");

    // Damaged copies of its own state.
    let mut bad: Vec<(&str, Vec<u8>)> = Vec::new();
    bad.push(("empty", Vec::new()));
    bad.push(("garbage", vec![0x5A; 4096]));
    bad.push(("truncated", before[..before.len() / 2].to_vec()));
    let mut flip = before.clone();
    let mid = flip.len() / 3;
    flip[mid] ^= 0x40;
    bad.push(("flipped byte", flip));
    let mut magic = before.clone();
    magic[0] = b'Z';
    bad.push(("bad magic", magic));
    let mut version = before.clone();
    version[8] = 99;
    bad.push(("future version", version));
    for (what, data) in &bad {
        assert!(b.load_state(data).is_err(), "{what} accepted");
    }
    assert_eq!(
        screen_hash(&b),
        shown,
        "a refused state changed the machine"
    );
    assert_eq!(
        b.save_state(),
        before,
        "a refused state changed the machine"
    );
    for _ in 0..30 {
        step(&mut b);
    }
    assert!(b.sys.running());
}

/// Every local game: save after `N3DS_STATE_FRAMES` (default 900), run
/// 120 frames, load, run them again — same frames, same final state.
/// `cargo test --release --test n3ds_savestate -- --ignored --nocapture`
#[test]
#[ignore]
fn n3ds_savestate_round_trip_in_every_game() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let before: u64 = std::env::var("N3DS_STATE_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(900);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("3ds") || e.eq_ignore_ascii_case("cci"))
        })
        .collect();
    paths.sort();
    for (i, path) in paths.iter().enumerate() {
        let mut n = boot(path, &format!("all{i}"), true);
        for _ in 0..before {
            step(&mut n);
        }
        let shown = screen_hash(&n);
        let t = Instant::now();
        let state = n.save_state();
        let save_ms = t.elapsed().as_millis();
        let first = run(&mut n, 120);
        let t = Instant::now();
        n.load_state(&state).expect("load");
        let load_ms = t.elapsed().as_millis();
        assert_eq!(screen_hash(&n), shown);
        let again = run(&mut n, 120);
        let name = path.file_name().unwrap().to_string_lossy();
        eprintln!(
            "{name}: {:.1} MiB, save {save_ms} ms, load {load_ms} ms, running {}",
            state.len() as f64 / (1 << 20) as f64,
            n.sys.running()
        );
        assert_eq!(first.0, again.0, "{name}: frames after a load differ");
        assert_eq!(first.1, again.1, "{name}: state after a load differs");
    }
}
