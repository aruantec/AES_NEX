//! Kirby: Planet Robobot from an empty save through the opening movie
//! (skipped when the game is absent; `N3DS_GAMES` overrides the folder).
//! The movie's player marks its last audio buffer done only when the DSP
//! status reports the voice running dry (buffer-change flag, current id 0,
//! finished id = that buffer); without it the movie never ends and the
//! game stays on a black screen. ~10500 frames:
//! `cargo test --release --test n3ds_kirby -- --ignored --nocapture`

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::kernel::{BootOptions, Inputs};
use std::path::PathBuf;

fn find(part: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("N3DS_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\3DS"));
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

/// Share of top-screen pixels that are not (nearly) black.
fn lit(n: &N3ds) -> f64 {
    let s = n.screens();
    let on = s
        .top
        .iter()
        .filter(|&&p| (p & 0xFF) + (p >> 8 & 0xFF) + (p >> 16 & 0xFF) > 48)
        .count();
    on as f64 / s.top.len() as f64
}

#[test]
#[ignore]
fn opening_movie_ends_and_the_game_goes_on() {
    let Some(path) = find("Kirby") else {
        eprintln!("Kirby: Planet Robobot not found, skipped");
        return;
    };
    let root = std::env::temp_dir().join("aruannex-3ds-kirby-movie");
    let _ = std::fs::remove_dir_all(&root);
    let opts = BootOptions {
        save_root: root,
        ..BootOptions::default()
    };
    let mut n = N3ds::load(&path, opts).expect("boot");
    n.sys.k.boot_unix_ms = 1_700_000_000_000;
    // Title, save creation, StreetPass prompts, file 1, then the opening
    // (A does not skip it); the movie's last part ends near frame 8700.
    let a_at = |f: u64| {
        (600..2400).contains(&f) && (f - 600) % 300 < 6
            || (2420..10500).contains(&f) && (f - 2420) % 150 < 6
    };
    let mut lit_frames = 0;
    for f in 0..10500u64 {
        n.set_inputs(Inputs {
            buttons: a_at(f) as u32,
            ..Inputs::default()
        });
        n.run_frame();
        if f >= 9600 && f % 100 == 0 {
            let l = lit(&n);
            eprintln!("frame {f}: {:.0}% lit", l * 100.0);
            if l > 0.5 {
                lit_frames += 1;
            }
        }
        assert!(n.sys.running(), "stopped: {:?}", n.sys.stop_reason());
    }
    assert!(
        lit_frames >= 5,
        "still black after the opening movie ({lit_frames} of 9 frames lit)"
    );
}
