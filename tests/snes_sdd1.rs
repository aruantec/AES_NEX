//! S-DD1: Street Fighter Alpha 2's title art and fighters are
//! compressed; a decoder bug shows as garbage tiles. Skipped when the
//! cartridge isn't present (`SNES_SDD1_ROM` overrides the path).

use aruannex::snes::{Inputs, Snes, button};

const DEFAULT_ROM: &str = "F:/Games/Consoles/Nintendo/SNES/Street Fighter Alpha 2 (U) [!].zip";

/// FNV-1a of the whole title screen at frame 1500 (no input).
const TITLE: u64 = 0xf656_574f_d460_924a;

fn frame_hash(s: &Snes) -> u64 {
    let (px, w, h) = s.framebuffer();
    let mut x = 0xCBF2_9CE4_8422_2325u64;
    for &p in &px[..w * h] {
        x ^= p as u64;
        x = x.wrapping_mul(0x100_0000_01B3);
    }
    x
}

fn colours(s: &Snes) -> usize {
    let (px, w, h) = s.framebuffer();
    let mut v: Vec<u32> = px[..w * h].to_vec();
    v.sort_unstable();
    v.dedup();
    v.len()
}

fn run(s: &mut Snes, frames: std::ops::Range<u64>, presses: &[(u16, u64)]) {
    for f in frames {
        let p1 = presses
            .iter()
            .filter(|&&(_, at)| f >= at && f < at + 8)
            .fold(0, |m, &(b, _)| m | b);
        s.set_inputs(Inputs { p1, p2: 0 });
        s.run_frame();
    }
}

#[test]
fn sfa2_title_and_fight() {
    let path = std::env::var("SNES_SDD1_ROM").unwrap_or_else(|_| DEFAULT_ROM.into());
    let path = std::path::Path::new(&path);
    if !path.is_file() {
        eprintln!("skipped: {} not found", path.display());
        return;
    }
    let mut s = Snes::load(path).unwrap();
    run(&mut s, 0..1500, &[]);
    let title = frame_hash(&s);
    assert!(
        colours(&s) > 64,
        "title screen is blank or flat ({} colours)",
        colours(&s)
    );
    if TITLE == 0 {
        panic!("title fingerprint: {title:#018x}");
    }
    assert_eq!(
        title, TITLE,
        "title screen differs from the known-good frame"
    );
    // Arcade mode, Ryu vs the first opponent: the fight's sprites and
    // stage are decompressed on the fly.
    let presses = [
        (button::START, 1500),
        (button::START, 1650),
        (button::START, 1800),
        (button::START, 1950),
        (button::A, 2300),
        (button::A, 2450),
        (button::A, 2600),
    ];
    run(&mut s, 1500..4000, &presses);
    assert!(
        colours(&s) > 64,
        "fight scene is blank ({} colours)",
        colours(&s)
    );
}
