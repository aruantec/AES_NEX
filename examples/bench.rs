//! `bench <rom> [frames]`: emulation speed in frames per second.
use aruannex::nes::Nes;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut nes = Nes::load(std::path::Path::new(&a[1])).unwrap();
    let frames: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(3000);
    let t = std::time::Instant::now();
    for _ in 0..frames {
        nes.run_frame();
        nes.take_audio();
    }
    let s = t.elapsed().as_secs_f64();
    println!("{frames} frames in {s:.2}s: {:.0} fps ({:.1}x real time)", frames as f64 / s, frames as f64 / s / nes.refresh_rate());
}
