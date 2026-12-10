//! `n64krom <dir> [frames]`: run every krom (PeterLemon) .N64 test under
//! a folder and read the "Test Result" column: green PASS boxes, red
//! FAIL boxes. Prints PASS / FAIL / ---- (no result column) per ROM.
use aruannex::n64::N64;
use std::path::{Path, PathBuf};

fn walk(d: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(d) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("n64")) {
            out.push(p);
        }
    }
}

/// (green, red) pixel counts in the result column.
pub fn result_boxes(px: &[u32], w: usize, h: usize) -> (usize, usize) {
    let (mut g, mut r) = (0, 0);
    for y in 24..h.min(470) {
        for x in 500..w {
            let p = px[y * w + x];
            let (cr, cg, cb) = ((p >> 16) & 255, (p >> 8) & 255, p & 255);
            if cg >= 100 && cr < 60 && cb < 60 {
                g += 1;
            }
            if cr >= 100 && cg < 60 && cb < 60 {
                r += 1;
            }
        }
    }
    (g, r)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(120);
    let mut roms = Vec::new();
    walk(Path::new(&a[1]), &mut roms);
    roms.sort();
    let (mut pass, mut fail) = (0, 0);
    for p in roms {
        let r = std::panic::catch_unwind(|| {
            let mut n = N64::load(&p).unwrap();
            for _ in 0..frames {
                n.run_frame();
            }
            let (px, w, h) = n.framebuffer();
            result_boxes(px, w, h)
        });
        let verdict = match r {
            Ok((g, 0)) if g > 0 => {
                pass += 1;
                "PASS"
            }
            Ok((_, r)) if r > 0 => {
                fail += 1;
                "FAIL"
            }
            Ok(_) => "----",
            Err(_) => "PANIC",
        };
        println!(
            "{verdict} {}",
            p.strip_prefix(&a[1]).unwrap_or(&p).display()
        );
    }
    println!("{pass} passed, {fail} failed");
}
