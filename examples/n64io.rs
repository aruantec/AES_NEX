//! `n64io <rom> <frames> [from-to hex filter]`: log register accesses
//! (RDRAM regs, RCP units) during the first frames.
use aruannex::n64::N64;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut n = N64::load(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    let frames: u64 = a[2].parse().unwrap();
    let (lo, hi) = a
        .get(3)
        .map(|r| {
            let (l, h) = r.split_once('-').unwrap();
            (
                u32::from_str_radix(l, 16).unwrap(),
                u32::from_str_radix(h, 16).unwrap(),
            )
        })
        .unwrap_or((0, u32::MAX));
    let max: usize = std::env::var("MAX")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(400);
    n.bus.io_trace = Some(Vec::new());
    n.bus.trace_range = (lo, hi);
    for _ in 0..frames {
        n.run_frame();
    }
    let t = n.bus.io_trace.take().unwrap();
    for (now, w, addr, v) in t.iter().filter(|e| e.2 >= lo && e.2 <= hi).take(max) {
        println!(
            "{now:>10} {} {addr:08X} {v:08X}",
            if *w { "W" } else { "R" }
        );
    }
}
