//! The HLE DSP mixes a real game's sound: Ocarina of Time 3D must produce
//! non-silent, tonal (not noise) audio within 10 s of emulated time.
//! Skipped when the game is absent (`N3DS_GAMES` overrides the folder).

use aruannex::n3ds::console::{AUDIO_HZ, N3ds};
use aruannex::n3ds::kernel::BootOptions;
use std::path::PathBuf;

fn find(needle: &str) -> Option<PathBuf> {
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
                    .is_some_and(|n| n.contains(needle))
        })
}

#[test]
fn n3ds_game_audio_is_not_silent() {
    let Some(rom) = find("Ocarina of Time 3D") else {
        eprintln!("Ocarina of Time 3D not found, skipped");
        return;
    };
    assert_eq!(N3ds::audio_rate(), 32728);
    let saves = std::env::temp_dir().join(format!("aruannex-3ds-audio-{}", std::process::id()));
    let opts = BootOptions {
        save_root: saves.clone(),
        ..BootOptions::default()
    };
    let mut n = N3ds::load(&rom, opts).expect("load");
    let mut audio = Vec::new();
    let mut heard = None;
    for f in 0..600 {
        n.run_frame();
        let chunk = n.take_audio();
        if heard.is_none() && chunk.iter().any(|v| v.unsigned_abs() > 1000) {
            heard = Some(f);
        }
        audio.extend(chunk);
    }
    let _ = std::fs::remove_dir_all(&saves);
    // 600 frames at 59.83 Hz = 10.03 s of stereo at AUDIO_HZ.
    let expect = 600.0 / 59.83 * AUDIO_HZ as f64 * 2.0;
    assert!(
        (audio.len() as f64 - expect).abs() < expect * 0.01,
        "{} samples, expected ~{expect:.0}",
        audio.len()
    );
    let heard = heard.expect("no audible sample in 10 s");
    println!("first audible frame {heard}");
    // Tonal content: decoded music crosses zero rarely; garbage from a
    // wrong decoder (or random data) crosses it on ~half the samples.
    let left: Vec<i16> = audio.iter().step_by(2).copied().collect();
    let loud = &left[left.len() / 2..];
    let crossings = loud.windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count();
    let zcr = crossings as f64 / loud.len() as f64;
    let rms = (loud.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / loud.len() as f64).sqrt();
    println!("second half: rms {rms:.0}, zero-crossing rate {zcr:.3}");
    assert!(rms > 200.0, "rms {rms}");
    assert!(zcr < 0.2, "zero-crossing rate {zcr}");
}
