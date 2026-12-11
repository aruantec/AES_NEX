//! The N64's GPU renderer against the software one on the local game
//! collection (`N64_GAMES`, default F:\Games\Consoles\Nintendo\N64): the
//! same frames drawn both ways at 2x / 3x, the pictures compared. Run
//! with `--ignored` (minutes); skips without games or a GPU.

use aruannex::n64::{Inputs, N64, Pad, Renderer, button};
use std::path::PathBuf;

fn games() -> Option<Vec<PathBuf>> {
    let dir = std::env::var_os("N64_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\N64"));
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")))
        .collect();
    v.sort();
    Some(v)
}

/// START + A pressed now and then, as `n64digest` does, so games leave
/// their title screens.
fn press(n: &mut N64, f: u64) {
    let mut i = Inputs::default();
    i.pads[0] = Pad {
        buttons: if f % 120 >= 100 {
            button::START | button::A
        } else {
            0
        },
        x: 0,
        y: 0,
        connected: true,
    };
    n.set_inputs(i);
}

/// Share of pixels with a channel more than `tol` apart.
fn off(a: &[u32], b: &[u32], tol: i32) -> f64 {
    let bad = a
        .iter()
        .zip(b)
        .filter(|&(&p, &q)| {
            [16, 8, 0]
                .iter()
                .any(|&s| ((p >> s & 0xFF) as i32 - (q >> s & 0xFF) as i32).abs() > tol)
        })
        .count();
    bad as f64 / a.len().max(1) as f64
}

#[test]
#[ignore]
fn gpu_renderer_matches_software_in_games() {
    let Some(list) = games() else {
        eprintln!("skipped: no games");
        return;
    };
    let frames: u64 = std::env::var("FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(900);
    let mut worst = (0.0f64, String::new());
    for p in list {
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        let Ok(mut sw) = N64::load(&p) else {
            continue;
        };
        let mut gpu = N64::load(&p).unwrap();
        let k = 2 + (name.len() % 2) as u32;
        sw.set_upscale(k);
        gpu.set_upscale(k);
        if let Err(e) = gpu.set_renderer(Renderer::Gpu) {
            eprintln!("skipped: {e}");
            return;
        }
        let mut max = 0.0f64;
        for f in 1..=frames {
            press(&mut sw, f);
            press(&mut gpu, f);
            sw.run_frame();
            gpu.run_frame();
            sw.take_audio();
            gpu.take_audio();
            if f % 150 == 0 {
                let (a, w, h) = sw.framebuffer();
                let (b, w2, h2) = gpu.framebuffer();
                assert_eq!((w, h), (w2, h2), "{name} frame {f}: picture size");
                let r = off(a, b, 16);
                max = max.max(r);
                if r > 0.005
                    && let Ok(dir) = std::env::var("SHOTS")
                {
                    for (tag, px) in [("sw", a), ("gpu", b)] {
                        let data: Vec<u8> = px
                            .iter()
                            .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
                            .collect();
                        let file =
                            std::fs::File::create(format!("{dir}/{name}_{f}_{tag}.png")).unwrap();
                        let mut e =
                            png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
                        e.set_color(png::ColorType::Rgb);
                        e.write_header().unwrap().write_image_data(&data).unwrap();
                    }
                }
            }
        }
        eprintln!(
            "{name} ({k}x): worst {:.3}% of pixels off by > 16",
            max * 100.0
        );
        if max > worst.0 {
            worst = (max, name.clone());
        }
        // Noise bits differ by design (a per-pixel hash on the GPU): Star
        // Fox 64's map, its nebulae noise-dithered, is the worst at ~1%.
        assert!(max < 0.02, "{name}: {:.2}% of pixels differ", max * 100.0);
    }
    eprintln!("worst: {} {:.3}%", worst.1, worst.0 * 100.0);
}
