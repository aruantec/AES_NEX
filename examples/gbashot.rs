//! `gbashot <rom> <frames> <out.png> [key@frame[-frame],...]`: run a GBA
//! game headless, write the last picture and print the debug report.
//! Keys: a b select start right left up down r l (e.g. `start@200-205`).
//! `STATE=<file>` loads a raw state first, `SAVE=<file>` the backup
//! memory; AUDIO=1 prints the audio level.
use std::io::BufWriter;
use std::time::Instant;

use aruannex::gba::{Gba, Inputs, button};

fn key(name: &str) -> u16 {
    match name {
        "a" => button::A,
        "b" => button::B,
        "select" => button::SELECT,
        "start" => button::START,
        "right" => button::RIGHT,
        "left" => button::LEFT,
        "up" => button::UP,
        "down" => button::DOWN,
        "r" => button::R,
        "l" => button::L,
        _ => panic!("unknown key {name}"),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut g = Gba::load(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    if let Ok(p) = std::env::var("STATE") {
        g.load_state(&std::fs::read(p).unwrap()).unwrap();
    }
    if let Ok(p) = std::env::var("SAVE") {
        g.set_nvram(&std::fs::read(p).unwrap());
    }
    let frames: u64 = a[2].parse().unwrap();
    let mut presses: Vec<(u16, u64, u64)> = Vec::new();
    if let Some(spec) = a.get(4) {
        for p in spec.split(',') {
            let (k, at) = p.split_once('@').unwrap();
            let (f0, f1) = match at.split_once('-') {
                Some((x, y)) => (x.parse().unwrap(), y.parse().unwrap()),
                None => {
                    let f: u64 = at.parse().unwrap();
                    (f, f + 5)
                }
            };
            presses.push((key(k), f0, f1));
        }
    }
    let mut peak = 0i32;
    let mut samples = 0usize;
    let t = Instant::now();
    for f in 0..frames {
        let keys = presses.iter().filter(|p| f >= p.1 && f < p.2).fold(0, |k, p| k | p.0);
        g.set_inputs(Inputs { keys });
        g.run_frame();
        let s = g.take_audio();
        samples += s.len() / 2;
        peak = peak.max(s.iter().map(|&v| (v as i32).abs()).max().unwrap_or(0));
    }
    let el = t.elapsed();
    println!(
        "{frames} frames in {:.2}s ({:.0} fps), {samples} audio frames, peak {peak}",
        el.as_secs_f64(),
        frames as f64 / el.as_secs_f64()
    );
    let (px, w, h) = g.framebuffer();
    let f = std::fs::File::create(&a[3]).unwrap();
    let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = px.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect();
    e.write_header().unwrap().write_image_data(&data).unwrap();
    print!("{}", g.debug_report());
}
