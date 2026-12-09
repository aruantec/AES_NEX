//! `shot <rom> <frames> <out.png> [press]`: run a game headless and save
//! the last frame. `press` = comma list of `button@frame` (a, b, select,
//! start, up, down, left, right), each held 8 frames.
use aruannex::nes::{button, Inputs, Nes};
use std::io::BufWriter;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut nes = Nes::load(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    let frames: u64 = a[2].parse().unwrap();
    let presses: Vec<(u8, u64)> = a
        .get(4)
        .map(|s| {
            s.split(',')
                .filter(|p| !p.is_empty())
                .map(|p| {
                    let (b, f) = p.split_once('@').unwrap();
                    let bit = match b {
                        "a" => button::A,
                        "b" => button::B,
                        "select" => button::SELECT,
                        "start" => button::START,
                        "up" => button::UP,
                        "down" => button::DOWN,
                        "left" => button::LEFT,
                        _ => button::RIGHT,
                    };
                    (bit, f.parse().unwrap())
                })
                .collect()
        })
        .unwrap_or_default();
    let mut peaks = std::collections::BTreeMap::new();
    for f in 0..frames {
        let mut p1 = 0;
        for &(b, at) in &presses {
            if f >= at && f < at + 8 {
                p1 |= b;
            }
        }
        nes.set_inputs(Inputs { p1, p2: 0 });
        nes.run_frame();
        // AUDIO=1: the loudest sample of each second.
        let peak = nes.take_audio().iter().map(|&s| (s as i32).abs()).max().unwrap_or(0);
        if std::env::var_os("AUDIO").is_some() {
            *peaks.entry(f / 60).or_insert(0) = peak.max(*peaks.get(&(f / 60)).unwrap_or(&0));
        }
    }
    if !peaks.is_empty() {
        println!("audio peak per second: {:?}", peaks.values().collect::<Vec<_>>());
    }
    let f = std::fs::File::create(&a[3]).unwrap();
    let mut e = png::Encoder::new(BufWriter::new(f), 256, 240);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = nes.framebuffer().iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect();
    e.write_header().unwrap().write_image_data(&data).unwrap();
    println!("{}", nes.debug_report().lines().take(5).collect::<Vec<_>>().join("\n"));
}
