//! Kingdom Hearts 3D's intro is a video converted by y2r: after ~15 s the
//! Disney Interactive logo over a cloudy night sky must be on the top
//! screen (it was black while y2r only signalled completion). Skipped
//! when the game is absent (`N3DS_GAMES` overrides the folder).

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::kernel::BootOptions;
use aruannex::n3ds::kernel::hle::y2r::Y2r;
use std::path::PathBuf;

fn kh3d() -> Option<PathBuf> {
    let dir = std::env::var_os("N3DS_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\3DS"));
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.starts_with("Kingdom Hearts 3D")
                        && (n.ends_with(".3ds") || n.ends_with(".cci"))
                })
        })
}

#[test]
fn kh3d_intro_video_is_converted() {
    let Some(path) = kh3d() else {
        eprintln!("Kingdom Hearts 3D not found, skipped");
        return;
    };
    let saves = std::env::temp_dir().join(format!("aruannex-3ds-y2r-{}", std::process::id()));
    let opts = BootOptions {
        save_root: saves.clone(),
        ..BootOptions::default()
    };
    let mut n = N3ds::load(&path, opts).unwrap();
    for _ in 0..1000 {
        n.run_frame();
    }
    let idx = n.sys.services.registry.names["y2r:u"];
    let conversions = n.sys.services.get_mut::<Y2r>(idx).conversions;
    let top = n.screens().top;
    let _ = std::fs::remove_dir_all(&saves);
    assert!(conversions > 100, "y2r conversions: {conversions}");
    // Non-black and coloured: the sky is blue-ish (blue above red).
    let (mut lum, mut blue, mut red) = (0u64, 0u64, 0u64);
    for p in &top {
        let (r, g, b) = (
            (p & 0xFF) as u64,
            (p >> 8 & 0xFF) as u64,
            (p >> 16 & 0xFF) as u64,
        );
        lum += r + g + b;
        blue += b;
        red += r;
    }
    let mean = lum as f64 / (3 * top.len()) as f64;
    println!("y2r conversions {conversions}, top mean {mean:.1}, blue {blue} red {red}");
    assert!(mean > 20.0, "top screen still dark: mean {mean:.1}");
    assert!(
        blue > red,
        "night sky should be blue: blue {blue} red {red}"
    );
}
