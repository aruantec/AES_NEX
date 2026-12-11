//! The PICA200 fast paths (span fragment pipeline, four-lane vertex
//! shading, SIMD lighting / LOD) against the reference paths
//! (`Pica::set_reference`) in the local games (skipped when absent;
//! `N3DS_GAMES` overrides the folder; only the images at the top level
//! are used). Each game runs the same frames twice with a fixed clock and
//! an empty save folder; the screens must match at every checkpoint.
//! `cargo test --release --test n3ds_gpu_games -- --ignored --nocapture`
//! (`N3DS_GPU_FRAMES` = frames per game, default 900).
//! `gpu_renderer_matches_software_in_games` runs every game on the host
//! GPU and in software and compares the screens with a tolerance.

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::gpu::Renderer;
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

/// Screen hash every 60 frames; A tapped now and then.
fn trace(path: &Path, frames: u64, reference: bool) -> Vec<u64> {
    let saves = std::env::temp_dir().join(format!(
        "aruannex-gpu-paths-{}-{}",
        std::process::id(),
        reference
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
    n.sys.gx.pica.set_reference(reference);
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
            out.push(h);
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
fn fast_paths_match_reference_in_games() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let frames = std::env::var("N3DS_GPU_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(900);
    let mut failed = Vec::new();
    for path in images(&dir) {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let t0 = std::time::Instant::now();
        let fast = trace(&path, frames, false);
        let t1 = std::time::Instant::now();
        let reference = trace(&path, frames, true);
        let first_diff = fast.iter().zip(&reference).position(|(a, b)| a != b);
        eprintln!(
            "{name}: {} checkpoints, fast {:.1} s, reference {:.1} s, {}",
            fast.len(),
            (t1 - t0).as_secs_f64(),
            t1.elapsed().as_secs_f64(),
            match first_diff {
                None if fast.len() == reference.len() => "same".to_string(),
                None => "different length".to_string(),
                Some(k) => format!("differs from frame {}", (k + 1) * 60),
            }
        );
        if first_diff.is_some() || fast.len() != reference.len() {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// The screens every 60 frames (A tapped now and then), drawn by
/// `renderer`; None without a GPU.
fn screens(path: &Path, frames: u64, renderer: Renderer) -> Option<Vec<(Vec<u32>, Vec<u32>)>> {
    screens_with(path, frames, renderer, true)
}

/// `screens`, the GPU renderer running geometry on the GPU or not.
fn screens_with(
    path: &Path,
    frames: u64,
    renderer: Renderer,
    gpu_geometry: bool,
) -> Option<Vec<(Vec<u32>, Vec<u32>)>> {
    let saves = std::env::temp_dir().join(format!("aruannex-gpu-host-{}-{:?}", std::process::id(), renderer));
    let _ = std::fs::remove_dir_all(&saves);
    let opts = BootOptions {
        save_root: saves.clone(),
        ..BootOptions::default()
    };
    // Pictures compared across renderers: every draw waits for its
    // pipeline.
    aruannex::n3ds::gpu::host::set_pipe_budget(None);
    let mut n = N3ds::load(path, opts).ok()?;
    n.sys.k.boot_unix_ms = 1_700_000_000_000;
    if let Err(e) = n.set_renderer(renderer) {
        eprintln!("no GPU renderer: {e}");
        return None;
    }
    n.set_gpu_geometry(gpu_geometry);
    if renderer == Renderer::Gpu && gpu_geometry {
        // From the first frame (the kernels are made in the background).
        assert!(aruannex::n3ds::gpu::host::wait_geometry(
            std::time::Duration::from_secs(120)
        ));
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
            out.push((s.top, s.bottom));
        }
        if !n.sys.running() {
            break;
        }
    }
    if renderer == Renderer::Gpu {
        let h = n.sys.gx.pica.host_stats().unwrap();
        let draws = n.sys.gx.pica.stats.draws;
        eprintln!("  draws {draws}, geometry on the GPU: {}", h.geo_draws);
        assert!(!gpu_geometry || h.geo_draws > 0, "GPU geometry in use");
    }
    drop(n);
    let _ = std::fs::remove_dir_all(&saves);
    Some(out)
}

/// (mean absolute channel difference, share of pixels whose largest
/// channel difference exceeds 16).
fn difference(a: &[u32], b: &[u32]) -> (f64, f64) {
    let mut sum = 0u64;
    let mut over = 0usize;
    for (p, q) in a.iter().zip(b) {
        let (p, q) = (p.to_le_bytes(), q.to_le_bytes());
        let mut m = 0;
        for c in 0..3 {
            let d = p[c].abs_diff(q[c]);
            sum += d as u64;
            m = m.max(d);
        }
        over += (m > 16) as usize;
    }
    (sum as f64 / (a.len() * 3).max(1) as f64, over as f64 / a.len().max(1) as f64)
}

#[test]
#[ignore]
fn gpu_renderer_matches_software_in_games() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let frames = std::env::var("N3DS_GPU_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(900);
    let mut failed = Vec::new();
    for path in images(&dir) {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let Some(gpu) = screens(&path, frames, Renderer::Gpu) else { return };
        let sw = screens(&path, frames, Renderer::Software).unwrap();
        let mut worst = (0.0f64, 0.0f64, 0);
        for (k, (g, s)) in gpu.iter().zip(&sw).enumerate() {
            for (a, b) in [(&g.0, &s.0), (&g.1, &s.1)] {
                let d = difference(a, b);
                if d.1 > worst.1 || d.0 > worst.0 {
                    worst = (worst.0.max(d.0), worst.1.max(d.1), (k + 1) * 60);
                }
            }
        }
        eprintln!(
            "{name}: {} checkpoints, worst mean {:.3}, worst {:.2}% pixels off by more than 16 (frame {})",
            gpu.len(),
            worst.0,
            100.0 * worst.1,
            worst.2
        );
        // Tolerance: rounding (float blending, GPU tie rules on edges,
        // procedural noise) stays far below these; a missing effect or a
        // wrong pass does not.
        if gpu.len() != sw.len() || worst.0 > 2.0 || worst.1 > 0.03 {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// The GPU renderer with its geometry on the GPU against the same with
/// the geometry on the CPU: the vertex stage is bit-exact and the setup
/// nearly so, the pictures must agree far tighter than across renderers.
#[test]
#[ignore]
fn gpu_geometry_matches_cpu_geometry_in_games() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let frames = std::env::var("N3DS_GPU_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(900);
    let mut failed = Vec::new();
    for path in images(&dir) {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let Some(g) = screens_with(&path, frames, Renderer::Gpu, true) else { return };
        let c = screens_with(&path, frames, Renderer::Gpu, false).unwrap();
        let mut worst = (0.0f64, 0.0f64, 0);
        for (k, (a, b)) in g.iter().zip(&c).enumerate() {
            for (x, y) in [(&a.0, &b.0), (&a.1, &b.1)] {
                let d = difference(x, y);
                if d.1 > worst.1 || d.0 > worst.0 {
                    worst = (worst.0.max(d.0), worst.1.max(d.1), (k + 1) * 60);
                }
            }
        }
        eprintln!(
            "{name}: {} checkpoints, worst mean {:.4}, worst {:.3}% pixels off by more than 16 (frame {})",
            g.len(),
            worst.0,
            100.0 * worst.1,
            worst.2
        );
        if g.len() != c.len() || worst.0 > 0.5 || worst.1 > 0.005 {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// A savestate made while drawing on the GPU at 3x is the native,
/// renderer-independent state: loaded into a software console at 1x and
/// a GPU one at 1x, both continue with the same pictures.
#[test]
#[ignore]
fn gpu_savestates_load_in_software_and_at_native() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let Some(path) = images(&dir).into_iter().find(|p| p.to_string_lossy().contains("Ocarina")) else {
        return;
    };
    let saves = std::env::temp_dir().join(format!("aruannex-gpu-state-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&saves);
    let opts = || BootOptions {
        save_root: saves.clone(),
        ..BootOptions::default()
    };
    // Pictures compared across renderers: every draw waits for its
    // pipeline.
    aruannex::n3ds::gpu::host::set_pipe_budget(None);
    let mut n = N3ds::load(&path, opts()).unwrap();
    n.sys.k.boot_unix_ms = 1_700_000_000_000;
    if n.set_renderer(Renderer::Gpu).is_err() {
        return;
    }
    n.set_scale(3);
    for f in 0..400 {
        let mut i = Inputs::default();
        if f % 150 >= 140 {
            i.buttons |= 1;
        }
        n.set_inputs(i);
        n.run_frame();
    }
    let state = n.save_state();
    let shown = n.screens();
    drop(n);
    let run = |r: Renderer| {
        let mut m = N3ds::load(&path, opts()).unwrap();
        m.set_renderer(r).unwrap();
        m.load_state(&state).unwrap();
        let first = m.screens();
        for _ in 0..120 {
            m.run_frame();
        }
        (first, m.screens())
    };
    let (sw0, sw) = run(Renderer::Software);
    let (gpu0, gpu) = run(Renderer::Gpu);
    assert_eq!((sw0.scale, gpu0.scale), (1, 1), "states carry no scale");
    // The loaded picture is the 3x one boxed down to native.
    let native: Vec<u32> = (0..240usize)
        .flat_map(|y| (0..400usize).map(move |x| (x, y)))
        .map(|(x, y)| {
            let mut acc = [0u32; 3];
            for dy in 0..3 {
                for dx in 0..3 {
                    let p = shown.top[(y * 3 + dy) * 1200 + x * 3 + dx].to_le_bytes();
                    for c in 0..3 {
                        acc[c] += p[c] as u32;
                    }
                }
            }
            u32::from_le_bytes([(acc[0] / 9) as u8, (acc[1] / 9) as u8, (acc[2] / 9) as u8, 255])
        })
        .collect();
    for (what, a, b) in [
        ("loaded (software)", &sw0.top, &native),
        ("loaded (GPU)", &gpu0.top, &native),
        ("120 frames later", &sw.top, &gpu.top),
    ] {
        let d = difference(a, b);
        eprintln!("{what}: mean {:.3}, {:.2}% off by more than 16", d.0, 100.0 * d.1);
        assert!(d.0 < 2.0 && d.1 < 0.03, "{what}: {d:?}");
    }
    let _ = std::fs::remove_dir_all(&saves);
}

/// Star Fox 64 3D over Corneria's sea, from a savestate
/// (`N3DS_SF64_WATER_STATE`, default
/// `%LOCALAPPDATA%\AruanNEX\testdata\n3ds\sf64_water.state`; skipped when
/// it or the game is absent). The water samples a 256x128 reflection
/// target at physical 0x1819A000. The game clears that target's stencil
/// with the stencil TEST off (ZERO ops, stencil writes on), then darkens
/// where the stencil is not 0; skipping updates with the test off left the
/// stale stencil bytes (every other column non-zero) and striped the
/// reflection and the whole sea. Measured: the mean difference of a column
/// against the average of its neighbours in the reflection's sky
/// (~50 striped, ~3 clean), in software at 1x and on the GPU at 3x.
#[test]
#[ignore]
fn star_fox_water_reflection_has_no_column_stripes() {
    use aruannex::n3ds::gpu::fb::tiled_index;
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let Some(rom) = images(&dir)
        .into_iter()
        .find(|p| p.to_string_lossy().contains("Star Fox 64 3D"))
    else {
        eprintln!("Star Fox 64 3D not found, skipped");
        return;
    };
    let state = std::env::var_os("N3DS_SF64_WATER_STATE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|d| PathBuf::from(d).join(r"AruanNEX\testdata\n3ds\sf64_water.state"))
        });
    let Some(state) = state.and_then(|p| std::fs::read(p).ok()) else {
        eprintln!("no Star Fox water savestate, skipped");
        return;
    };
    let saves = std::env::temp_dir().join(format!("aruannex-sf64-water-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&saves);
    for (renderer, k) in [(Renderer::Software, 1), (Renderer::Gpu, 3)] {
        let opts = BootOptions {
            save_root: saves.clone(),
            ..BootOptions::default()
        };
        // Pictures compared across renderers: every draw waits for its
        // pipeline.
        aruannex::n3ds::gpu::host::set_pipe_budget(None);
        let mut n = N3ds::load(&rom, opts).unwrap();
        if let Err(e) = n.set_renderer(renderer) {
            eprintln!("{renderer:?}: {e}, skipped");
            continue;
        }
        n.set_scale(k);
        n.load_state(&state).unwrap();
        for _ in 0..4 {
            n.run_frame();
        }
        // The reflection's sky: stored rows 8..64, columns 0..216 (luma).
        let mem = &n.sys.k.mem.phys;
        let luma = |x: u32, y: u32| {
            let p = mem
                .read32(0x1819_A000 + tiled_index(x, y, 256, false) * 4)
                .to_be_bytes();
            p[0] as f64 + p[1] as f64 + p[2] as f64
        };
        let mut sum = 0.0;
        let mut count = 0;
        for y in 8..64 {
            for x in 1..215 {
                sum += (luma(x, y) - (luma(x - 1, y) + luma(x + 1, y)) / 2.0).abs() / 3.0;
                count += 1;
            }
        }
        let stripes = sum / count as f64;
        eprintln!("{renderer:?} {k}x: column stripes {stripes:.2}");
        assert!(
            stripes < 16.0,
            "{renderer:?} {k}x: the reflection is striped ({stripes:.2})"
        );
    }
    let _ = std::fs::remove_dir_all(&saves);
}

/// Star Fox 64 3D's Corneria city (the savestate in `%LOCALAPPDATA%/
/// AruanNEX/testdata/n3ds/sf64_city.state` or `N3DS_SF64_CITY_STATE`; a
/// raw `N3ds::save_state`): a 30 Hz scene by design - one command list
/// every second V-blank, also with the CPU twice as fast - whose list
/// frames carry ~270 draws, ~110k triangles (~90% outside the view or
/// culled) and ~60k shaded vertices. Checks the cadence and that the
/// per-list work stays lean: textures validated once per list, not per
/// draw (games set "clear texture cache" before every draw). Prints the
/// frame times of both kinds of frames.
#[test]
#[ignore]
fn star_fox_city_runs_its_30hz_frames_lean() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let Some(rom) = images(&dir)
        .into_iter()
        .find(|p| p.to_string_lossy().contains("Star Fox 64 3D"))
    else {
        eprintln!("Star Fox 64 3D not found, skipped");
        return;
    };
    let state = std::env::var_os("N3DS_SF64_CITY_STATE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|d| PathBuf::from(d).join(r"AruanNEX\testdata\n3ds\sf64_city.state"))
        });
    let Some(state) = state.and_then(|p| std::fs::read(p).ok()) else {
        eprintln!("no Star Fox city savestate, skipped");
        return;
    };
    let saves = std::env::temp_dir().join(format!("aruannex-sf64-city-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&saves);
    for renderer in [Renderer::Software, Renderer::Gpu] {
        let opts = BootOptions {
            save_root: saves.clone(),
            ..BootOptions::default()
        };
        let mut n = N3ds::load(&rom, opts).unwrap();
        if let Err(e) = n.set_renderer(renderer) {
            eprintln!("{renderer:?}: {e}, skipped");
            continue;
        }
        n.load_state(&state).unwrap();
        // Settle (pipelines, textures), then measure.
        for _ in 0..60 {
            n.run_frame();
        }
        let s0 = n.sys.gx.pica.stats;
        let (mut heavy, mut light) = (Vec::new(), Vec::new());
        let mut lists = 0u64;
        let mut cadence = Vec::new();
        for _ in 0..240 {
            let before = n.sys.gx.pica.stats.draws;
            let t = std::time::Instant::now();
            n.run_frame();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let drew = n.sys.gx.pica.stats.draws > before;
            lists += drew as u64;
            cadence.push(drew);
            if drew { heavy.push(ms) } else { light.push(ms) }
        }
        let st = n.sys.gx.pica.stats;
        let draws = st.draws - s0.draws;
        let hashes = st.texture_hashes - s0.texture_hashes;
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        eprintln!(
            "{renderer:?}: {lists} list frames of 240, {} draws / {} texture hashes per list; \
             frame ms median: list {:.2}, other {:.2}",
            draws / lists.max(1),
            hashes / lists.max(1),
            med(&mut heavy),
            med(&mut light)
        );
        // Every other frame draws (30 Hz); where in the frame the list
        // lands drifts a little, so a phase shift now and then.
        let alternating = cadence.windows(2).filter(|w| w[0] != w[1]).count();
        assert!((119..=121).contains(&lists), "{renderer:?}: {cadence:?}");
        assert!(alternating >= 228, "{renderer:?}: {cadence:?}");
        // Validated per list, not per draw.
        assert!(hashes * 2 < draws, "{renderer:?}: {hashes} texture hashes for {draws} draws");
    }
    let _ = std::fs::remove_dir_all(&saves);
}
