//! SNES CPU and SPC700 test ROMs (gilyon's snes-tests): each draws
//! "Running tests... Success" (or "Failed") on its first text line. The
//! line's pixels are compared against the success line's fingerprint.

mod common;
use aruannex::snes::{button, Inputs, Snes};

/// FNV-1a of the first text line's pixels on a passing run.
const SUCCESS_LINE: u64 = 0x0b73_464b_e911_db91;

fn first_line_hash(s: &Snes) -> u64 {
    let (px, w, _) = s.framebuffer();
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &p in &px[8 * w..16 * w] {
        h ^= p as u64;
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

fn run(rom: &std::path::Path, frames: u64) -> u64 {
    let mut s = Snes::load(rom).unwrap();
    for f in 0..frames {
        // cputest-full pauses between groups until A is pressed.
        let p1 = if f % 600 >= 590 { button::A } else { 0 };
        s.set_inputs(Inputs { p1, p2: 0 });
        s.run_frame();
    }
    first_line_hash(&s)
}

#[test]
fn snes_cpu_and_spc_test_roms_pass() {
    let Some(dir) = common::roms() else {
        eprintln!("skipped: test data not found");
        return;
    };
    let dir = dir.parent().unwrap().join("snes/built");
    if !dir.is_dir() {
        eprintln!("skipped: {} not found", dir.display());
        return;
    }
    let results: Vec<(&str, u64)> = [("cputest/cputest-basic.sfc", 900), ("cputest/cputest-full.sfc", 2400), ("spctest/spctest.sfc", 3000)]
        .iter()
        .map(|&(r, f)| (r, run(&dir.join(r), f)))
        .collect();
    if SUCCESS_LINE == 0 {
        panic!("fingerprints: {results:x?}");
    }
    for (rom, h) in results {
        assert_eq!(h, SUCCESS_LINE, "{rom} did not report Success");
    }
}
