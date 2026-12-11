//! Boots every local decrypted 3DS game on the HLE kernel for a few
//! seconds of emulated time (skipped when the folder is absent;
//! `N3DS_GAMES` overrides it) and prints how far each gets. Games may stop
//! on their own (missing system data, an unemulated feature); the kernel
//! itself must never panic or meet an SVC it does not know.

use aruannex::n3ds::kernel::{BootOptions, System, TICKS_PER_SEC};
use aruannex::n3ds::loader;
use std::path::PathBuf;

const FRAMES: u64 = 300;

fn games() -> Option<PathBuf> {
    let p = std::env::var_os("N3DS_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\3DS"));
    p.is_dir().then_some(p)
}

fn images(dir: &std::path::Path) -> Vec<PathBuf> {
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

#[test]
fn n3ds_kernel_boots_local_games() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let list = images(&dir);
    if list.is_empty() {
        eprintln!("no .3ds/.cci images, skipped");
        return;
    }
    let saves = std::env::temp_dir().join(format!("aruannex-3ds-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&saves);
    println!(
        "{:<36} {:>6} {:>6} {:>7} {:>6} {:>6}  {}",
        "game", "frames", "swaps", "cmdlist", "x real", "svcs", "outcome"
    );
    for path in list {
        let name: String = path
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .chars()
            .take(35)
            .collect();
        let title = loader::open(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let opts = BootOptions {
            save_root: saves.clone(),
            ..BootOptions::default()
        };
        let mut sys = System::boot(&title, opts).unwrap_or_else(|e| panic!("{name}: {e}"));
        let t0 = std::time::Instant::now();
        let mut frames = 0;
        while frames < FRAMES && sys.running() {
            sys.run_frame();
            frames += 1;
        }
        let wall = t0.elapsed().as_secs_f64();
        let emu = sys.now as f64 / TICKS_PER_SEC as f64;
        let notes = &sys.k.trace.notes;
        let unknown_svc: Vec<&String> = notes
            .iter()
            .filter(|n| n.contains("unsupported SVC"))
            .collect();
        assert!(unknown_svc.is_empty(), "{name}: {unknown_svc:?}");
        let svcs: u64 = sys.k.trace.svc_counts.values().sum();
        assert!(svcs > 100, "{name}: the game's code barely ran");
        let outcome = match sys.stop_reason() {
            Some(r) => format!("stopped: {r}"),
            None if sys.k.trace.buffer_swaps > 0 => "frame loop running".to_string(),
            None => "running, no frame shown yet".to_string(),
        };
        let blocker = notes
            .iter()
            .find(|n| n.starts_with("BLOCKER"))
            .map(|b| format!(" [{b}]"))
            .unwrap_or_default();
        println!(
            "{name:<36} {frames:>6} {:>6} {:>7} {:>6.1} {svcs:>6}  {outcome}{blocker}",
            sys.k.trace.buffer_swaps,
            sys.gx.command_lists,
            emu / wall.max(1e-9),
        );
    }
    let _ = std::fs::remove_dir_all(&saves);
}
