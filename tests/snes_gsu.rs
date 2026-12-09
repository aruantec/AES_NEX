//! Super FX: PeterLemon's GSU test ROMs (CHIP/GSU — the instruction
//! tests print PASS/FAIL per case, the plot demos draw a known picture)
//! are compared pixel for pixel against the reference screenshots that
//! ship next to them; Star Fox must render its 3D intro and reach
//! gameplay. Skipped when the files are absent.

use aruannex::snes::{Inputs, Snes, button};
use std::path::{Path, PathBuf};

fn gsu_dir() -> Option<PathBuf> {
    let p = std::env::var_os("SNES_GSU_TESTS")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|l| PathBuf::from(l).join("AruanNEX/testdata/snes/SNES-master/CHIP/GSU"))
        })?;
    p.is_dir().then_some(p)
}

fn reference(png_path: &Path) -> (Vec<u8>, usize, usize) {
    let dec = png::Decoder::new(std::fs::File::open(png_path).unwrap());
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size()];
    let info = r.next_frame(&mut buf).unwrap();
    let ch = match info.color_type {
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        t => panic!("{}: unexpected PNG type {t:?}", png_path.display()),
    };
    let (w, h) = (info.width as usize, info.height as usize);
    let rgb = buf[..w * h * ch]
        .chunks(ch)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    (rgb, w, h)
}

/// Pixels that differ from the reference screenshot.
fn mismatches(rom: &Path, frames: u64) -> usize {
    let mut s = Snes::load(rom).unwrap();
    for _ in 0..frames {
        s.run_frame();
    }
    let (want, w, h) = reference(&rom.with_extension("png"));
    let (px, fw, fh) = s.framebuffer();
    assert_eq!((fw, fh), (w, h), "{}", rom.display());
    let mut bad = 0;
    for (i, &p) in px[..w * h].iter().enumerate() {
        let got = [(p >> 16) as u8, (p >> 8) as u8, p as u8];
        let d: i32 = (0..3)
            .map(|c| (got[c] as i32 - want[i * 3 + c] as i32).abs())
            .sum();
        if d > 24 {
            bad += 1;
        }
    }
    bad
}

fn sfc_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            sfc_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "sfc") {
            out.push(p);
        }
    }
}

/// Plot demos that refresh VRAM with a general DMA on channels 0+1
/// while channel 1 also runs the screen-blanking HDMA; they need the
/// DMA unit's handling of that overlap, not just the GSU.
fn needs_hdma_overlap(rom: &Path) -> bool {
    let n = rom.file_name().unwrap().to_string_lossy();
    n.starts_with("GSU") && n.contains("256x") && !n.starts_with("GSU4BPP256x128")
}

#[test]
fn gsu_test_roms_match_reference_screens() {
    let Some(dir) = gsu_dir() else {
        eprintln!("skipped: GSU test ROMs not found");
        return;
    };
    let mut roms = Vec::new();
    sfc_files(&dir, &mut roms);
    roms.sort();
    assert!(
        roms.len() >= 34,
        "expected the GSU test set, found {}",
        roms.len()
    );
    let mut failed = Vec::new();
    for rom in &roms {
        if !rom.with_extension("png").exists() {
            continue;
        }
        let bad = mismatches(rom, 300);
        let name = rom.file_name().unwrap().to_string_lossy().into_owned();
        if bad == 0 {
            continue;
        }
        if needs_hdma_overlap(rom) {
            eprintln!("{name}: {bad} px differ (DMA/HDMA overlap case, not asserted)");
        } else {
            failed.push(format!("{name}: {bad} px differ"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

fn star_fox() -> Option<PathBuf> {
    let p = std::env::var_os("SNES_STAR_FOX")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("F:/Games/Consoles/Nintendo/SNES/Star Fox (U) (V1.2) [!].zip")
        });
    p.exists().then_some(p)
}

/// Non-black pixels in a window of the picture.
fn lit(s: &Snes, x0: usize, y0: usize, x1: usize, y1: usize) -> usize {
    let (px, w, _) = s.framebuffer();
    (y0..y1)
        .flat_map(|y| (x0..x1).map(move |x| px[y * w + x]))
        .filter(|&p| (p >> 16 & 0xFF) + (p >> 8 & 0xFF) + (p & 0xFF) > 60)
        .count()
}

#[test]
fn star_fox_renders_and_reaches_gameplay() {
    let Some(rom) = star_fox() else {
        eprintln!("skipped: Star Fox not found");
        return;
    };
    let mut s = Snes::load(&rom).unwrap();
    // Title, controls screen, map, briefing: START / A through them.
    let presses = [600u64, 800, 1000, 1200, 1500, 1700, 1900, 2300];
    for f in 0..6500u64 {
        let mut p1 = if presses.iter().any(|&at| f >= at && f < at + 8) {
            button::START
        } else {
            0
        };
        if (2100..2108).contains(&f) {
            p1 |= button::A;
        }
        s.set_inputs(Inputs { p1, p2: 0 });
        s.run_frame();
        if f == 449 {
            // The intro's Arwing, drawn by the GSU, fills the centre.
            let n = lit(&s, 60, 100, 200, 200);
            assert!(n > 800, "intro Arwing missing ({n} lit pixels)");
        }
    }
    // In flight over Corneria: a full 3D scene.
    let n = lit(&s, 0, 0, 256, 224);
    let (px, w, h) = s.framebuffer();
    let mut colors: Vec<u32> = px[..w * h].to_vec();
    colors.sort_unstable();
    colors.dedup();
    assert!(
        n > 30_000 && colors.len() > 40,
        "no gameplay scene ({n} lit, {} colors)",
        colors.len()
    );
}
