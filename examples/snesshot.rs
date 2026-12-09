//! `snesshot <rom> <frames> <out.png> [button@frame,...]`: run a SNES
//! game headless (each press held 8 frames) and save the last frame at
//! its native size; prints the debug report's head and, with AUDIO=1,
//! the loudest sample per second.
use aruannex::snes::{button, Inputs, Snes};
use std::io::BufWriter;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut s = Snes::load(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    let frames: u64 = a[2].parse().unwrap();
    let presses: Vec<(u16, u64)> = a
        .get(4)
        .map(|v| {
            v.split(',')
                .filter(|p| !p.is_empty())
                .map(|p| {
                    let (b, f) = p.split_once('@').unwrap();
                    let bit = match b {
                        "a" => button::A,
                        "b" => button::B,
                        "x" => button::X,
                        "y" => button::Y,
                        "l" => button::L,
                        "r" => button::R,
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
    let mut peaks = Vec::new();
    let t = std::time::Instant::now();
    for f in 0..frames {
        let p1 = presses.iter().filter(|&&(_, at)| f >= at && f < at + 8).fold(0, |m, &(b, _)| m | b);
        s.set_inputs(Inputs { p1, p2: 0 });
        s.run_frame();
        let peak = s.take_audio().iter().map(|&v| (v as i32).abs()).max().unwrap_or(0);
        if f % 60 == 0 {
            peaks.push(0);
        }
        let last = peaks.last_mut().unwrap();
        *last = (*last).max(peak);
    }
    let el = t.elapsed().as_secs_f64();
    let (px, w, h) = s.framebuffer();
    let f = std::fs::File::create(&a[3]).unwrap();
    let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = px[..w * h].iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect();
    e.write_header().unwrap().write_image_data(&data).unwrap();
    println!("{frames} frames in {el:.2}s ({:.0} fps), picture {w}x{h}", frames as f64 / el);
    if std::env::var_os("AUDIO").is_some() {
        println!("audio peak per second: {peaks:?}");
    }
    println!("{}", s.debug_report().lines().take(4).collect::<Vec<_>>().join("\n"));
}
