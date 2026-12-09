//! Super Mario Kart on the built-in DSP-1 command set: menus through to
//! a Mushroom Cup race, then drive. The DSP must be busy every frame
//! (projection, rotation, object placement) and the race view must be a
//! varied, moving picture. Skipped when the ROM isn't present
//! (`SNES_SMK_ROM` overrides the path).

use aruannex::snes::{Inputs, Snes, button};

const DEFAULT_ROM: &str = "F:/Games/Consoles/Nintendo/SNES/Super Mario Kart (U) [!].zip";

/// Distinct colours and an FNV-1a hash of lines `y0..y1`.
fn region(s: &Snes, y0: usize, y1: usize) -> (usize, u64) {
    let (px, w, _) = s.framebuffer();
    let rows = &px[y0 * w..y1 * w];
    let mut colours: Vec<u32> = rows.to_vec();
    colours.sort_unstable();
    colours.dedup();
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &p in rows {
        h ^= p as u64;
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    (colours.len(), h)
}

/// The built-in DSP-1's command count, from its description.
fn commands(s: &Snes) -> u64 {
    let d = s.bus.coproc.as_ref().unwrap().describe();
    let n = d.rsplit("; ").next().unwrap().split(' ').next().unwrap();
    n.parse()
        .unwrap_or_else(|_| panic!("unexpected description: {d}"))
}

#[test]
fn super_mario_kart_reaches_a_race() {
    let path = std::env::var("SNES_SMK_ROM").unwrap_or_else(|_| DEFAULT_ROM.into());
    let path = std::path::Path::new(&path);
    if !path.is_file() {
        eprintln!("skipped: {} not found", path.display());
        return;
    }
    let mut s = Snes::load(path).unwrap();
    assert!(
        s.bus
            .coproc
            .as_ref()
            .unwrap()
            .describe()
            .starts_with("DSP-1")
    );
    // Title -> 1P game -> Mario Kart GP -> 50cc -> OK -> driver -> OK ->
    // Mushroom Cup; then hold B (accelerate) from the countdown on.
    let mut presses = vec![(button::START, 300), (button::UP, 400)];
    presses.extend((500..=1300).step_by(100).map(|f| (button::START, f)));
    let mut snaps = Vec::new();
    for f in 0..2100u64 {
        let mut p1 = presses
            .iter()
            .filter(|&&(_, at)| f >= at && f < at + 8)
            .fold(0, |m, &(b, _)| m | b);
        if f >= 1600 {
            p1 |= button::B;
        }
        s.set_inputs(Inputs { p1, p2: 0 });
        s.run_frame();
        if f == 1999 || f == 2099 {
            snaps.push((region(&s, 32, 104), commands(&s)));
        }
    }
    let ((c1, h1), r1) = snaps[0];
    let ((c2, h2), r2) = snaps[1];
    // Projection setup, sin/cos and object projection every frame (the
    // per-line raster table comes earlier, during the course intro).
    assert!(
        r2 - r1 >= 1000,
        "DSP traffic: {} commands in 100 frames",
        r2 - r1
    );
    // Sky, track and verges: many colours, and the view moves.
    assert!(c1 >= 12 && c2 >= 12, "flat picture: {c1} / {c2} colours");
    assert_ne!(h1, h2, "the race view does not move");
    // The lower screen (course map) is drawn too.
    let (map_colours, _) = region(&s, 130, 220);
    assert!(
        map_colours >= 8,
        "course map missing: {map_colours} colours"
    );
}
