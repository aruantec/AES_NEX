//! `montage <out.png> <frames> <rom>...`: run each ROM headless for
//! `frames` frames and tile the last frames, four per row (for test ROMs
//! that report on screen, or a quick look at many games). `PRESS` =
//! comma list of `button@frame` held 8 frames (start, a, b, select).
use aruannex::nes::{button, Inputs, Nes};
use std::io::BufWriter;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a[2].parse().unwrap();
    let roms = &a[3..];
    let presses: Vec<(u8, u64)> = std::env::var("PRESS")
        .unwrap_or_default()
        .split(',')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (b, f) = p.split_once('@').unwrap();
            let bit = match b {
                "a" => button::A,
                "b" => button::B,
                "select" => button::SELECT,
                "right" => button::RIGHT,
                _ => button::START,
            };
            (bit, f.parse().unwrap())
        })
        .collect();
    let cols = 4.min(roms.len()).max(1);
    let rows = roms.len().div_ceil(cols);
    let (w, h) = (cols * 256, rows * 240);
    let mut img = vec![0u32; w * h];
    for (i, r) in roms.iter().enumerate() {
        let mut nes = match Nes::load(std::path::Path::new(r)) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("{r}: {e}");
                continue;
            }
        };
        for f in 0..frames {
            let p1 = presses.iter().filter(|&&(_, at)| f >= at && f < at + 8).fold(0, |m, &(b, _)| m | b);
            nes.set_inputs(Inputs { p1, p2: 0 });
            nes.run_frame();
        }
        let (ox, oy) = ((i % cols) * 256, (i / cols) * 240);
        for y in 0..240 {
            img[(oy + y) * w + ox..(oy + y) * w + ox + 256].copy_from_slice(&nes.framebuffer()[y * 256..y * 256 + 256]);
        }
    }
    let f = std::fs::File::create(&a[1]).unwrap();
    let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = img.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect();
    e.write_header().unwrap().write_image_data(&data).unwrap();
}
