//! Fragment lighting in a game: Star Fox 64 3D from an empty save to the
//! intro's hangar scene, where Slippy, Peppy, Falco and Fox walk up to
//! the camera (skipped when the game is absent; `N3DS_GAMES` overrides
//! the folder). Their materials use distance attenuation and an N.V
//! specular table whose entries step by small negative differences; read
//! with the wrong sign format they came out black with stripes and
//! speckles. ~3800 frames:
//! `cargo test --release --test n3ds_lighting_games -- --ignored --nocapture`

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::kernel::BootOptions;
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

/// Mean luminance (0-255) of the top screen's centre box, where the
/// character walking up to the camera stands.
fn centre_luma(n: &N3ds) -> f64 {
    let s = n.screens();
    let (w, h) = s.top_size();
    let (x0, x1, y0, y1) = (w * 3 / 8, w * 5 / 8, h / 4, h * 5 / 6);
    let mut sum = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = s.top[y * w + x];
            sum += (2 * (p & 0xFF) + 5 * (p >> 8 & 0xFF) + (p >> 16 & 0xFF)) as u64;
        }
    }
    sum as f64 / 8.0 / ((x1 - x0) * (y1 - y0)) as f64
}

#[test]
#[ignore]
fn star_fox_hangar_characters_are_lit() {
    let Some(rom) = find("Star Fox 64 3D") else {
        eprintln!("Star Fox 64 3D not found, skipped");
        return;
    };
    let saves = std::env::temp_dir().join(format!("aruannex-light-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&saves);
    let opts = BootOptions {
        save_root: saves.clone(),
        ..BootOptions::default()
    };
    let mut n = N3ds::load(&rom, opts).unwrap();
    n.sys.k.boot_unix_ms = 1_700_000_000_000;
    let mut samples = Vec::new();
    for f in 1..=3800u32 {
        n.run_frame();
        if f >= 3300 && f % 50 == 0 {
            let l = centre_luma(&n);
            eprintln!("frame {f}: centre luma {l:.1}");
            samples.push(l);
        }
    }
    drop(n);
    let _ = std::fs::remove_dir_all(&saves);
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    // Lit characters: ~55 (every sample > 40); black ones: ~29 (< 37).
    eprintln!("mean {mean:.1}");
    assert!(mean > 42.0, "hangar characters too dark: {samples:?}");
}
