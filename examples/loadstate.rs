//! `loadstate <rom> <state> <frames> <out prefix>`: load an AES
//! savestate (AESSTATE container or a raw `core.state`), run headless
//! and write `<prefix>_0.png` (right after the load) and
//! `<prefix>_<frames>.png`; prints the debug report's first lines and
//! the APU status per second.
use aruannex::nes::Nes;
use std::io::BufWriter;

fn png(path: &str, px: &[u32]) {
    let f = std::fs::File::create(path).unwrap();
    let mut e = png::Encoder::new(BufWriter::new(f), 256, 240);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = px.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect();
    e.write_header().unwrap().write_image_data(&data).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut nes = Nes::load(std::path::Path::new(&a[1])).unwrap();
    let bytes = std::fs::read(&a[2]).unwrap();
    let core = if bytes.len() > 16 && &bytes[..8] == b"AESSTATE" {
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        &bytes[16 + n..]
    } else {
        &bytes[..]
    };
    nes.load_state(core).unwrap();
    png(&format!("{}_0.png", a[4]), nes.framebuffer());
    let frames: u64 = a[3].parse().unwrap();
    // APU_PCS=1: the PC after each instruction that wrote the APU
    // during the first frame, plus RAM pages 0 and 3-7.
    if std::env::var_os("APU_PCS").is_some() {
        nes.bus.apu.trace = Some(Vec::new());
        nes.bus.ppu.frame_done = false;
        let mut seen = 0;
        // WATCH=<hex addr>: report instructions that change that RAM byte.
        let watch = std::env::var("WATCH").ok().and_then(|w| u16::from_str_radix(&w, 16).ok());
        while !nes.bus.ppu.frame_done {
            let pc = nes.cpu.pc;
            let before = watch.map(|w| nes.peek(w));
            nes.cpu.step(&mut nes.bus);
            if let (Some(w), Some(b)) = (watch, before) {
                let now = nes.peek(w);
                if now != b {
                    let bytes: Vec<String> = (0..3).map(|i| format!("{:02X}", nes.peek(pc.wrapping_add(i)))).collect();
                    println!("{pc:04X} [{}] set {w:04X}: {b:02X} -> {now:02X}  ppu line {}", bytes.join(" "), nes.bus.ppu.line);
                }
            }
            let n = nes.bus.apu.trace.as_ref().unwrap().len();
            if n > seen {
                let (_, ad, v) = nes.bus.apu.trace.as_ref().unwrap()[n - 1];
                println!("insn at {pc:04X} wrote {ad:04X}={v:02X}");
                if seen == 0 {
                    // The code as mapped right now (banks switch in NMI).
                    let code: Vec<u8> = (0x8000..0xA000u32).map(|a| nes.peek(a as u16)).collect();
                    std::fs::write("apu_code_8000.bin", code).unwrap();
                }
                seen = n;
            }
        }
        nes.bus.apu.trace = None;
        for page in [0u16, 3, 4, 5, 6, 7] {
            for row in 0..16u16 {
                let base = page * 0x100 + row * 16;
                let bytes: Vec<String> = (0..16).map(|i| format!("{:02X}", nes.peek(base + i))).collect();
                println!("{base:04X}: {}", bytes.join(" "));
            }
        }
        return;
    }
    let mut peak = 0i32;
    if std::env::var_os("APU_TRACE").is_some() {
        nes.bus.apu.trace = Some(Vec::new());
    }
    for f in 0..frames {
        nes.run_frame();
        for s in nes.take_audio() {
            peak = peak.max((s as i32).abs());
        }
        if let Some(t) = nes.bus.apu.trace.as_mut() {
            if f < 4 {
                let line: Vec<String> = t.iter().map(|(c, a, v)| format!("{:04X}={v:02X}@{}", a, c % 100000)).collect();
                println!("frame {f} writes: {}", line.join(" "));
            }
            t.clear();
        }
        if f % 60 == 59 {
            println!("frame {f}: {} audio peak {peak}", nes.bus.apu.status_line());
            peak = 0;
        }
    }
    png(&format!("{}_{frames}.png", a[4]), nes.framebuffer());
    println!("{}", nes.debug_report().lines().take(6).collect::<Vec<_>>().join("\n"));
}
