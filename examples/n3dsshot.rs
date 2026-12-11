//! `n3dsshot <rom> <frames> <out prefix>`: run a 3DS game headless and
//! write `<prefix>_top.png` / `<prefix>_bottom.png`; `EVERY=<n>` also
//! writes a frame every n frames. `A=<frame>,...` taps A at those frames;
//! `TOUCH=<frame>:<x>:<y>,...` taps the bottom screen at pixel (x, y);
//! `KEYS=<frame>:<hex pad bits>,...` holds those buttons for 6 frames;
//! `TEXT=<name>` answers the software keyboard; `N3DS_SAVES=<dir>` sets
//! the save root; `N3DS_TRACE=1` logs every service call;
//! `STATE_IN=<file>` starts from a savestate (raw or an AES `.stateN`
//! container), `STATE_OUT=<file>` writes one
//! at the end; `CIRCLE=<frame>:<x>:<y>:<frames>,...` holds the circle pad;
//! `VOICES=1` prints the DSP sources playing every 60 frames; `REPORT=1`
//! prints the kernel report and every thread's registers; `SCALE=k`
//! draws at internal resolution k (the pictures are k times larger);
//! `RENDERER=gpu` draws on the host GPU.
use std::io::BufWriter;
use std::time::Instant;

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::kernel::{BootOptions, Inputs};

fn png(path: &str, px: &[u32], w: usize, h: usize) {
    let f = std::fs::File::create(path).unwrap();
    let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let d: Vec<u8> = px.iter().flat_map(|p| [*p as u8, (p >> 8) as u8, (p >> 16) as u8]).collect();
    e.write_header().unwrap().write_image_data(&d).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut opts = BootOptions::default();
    if let Some(d) = std::env::var_os("N3DS_SAVES") {
        opts.save_root = d.into();
    }
    let mut n = N3ds::load(std::path::Path::new(&a[1]), opts).unwrap_or_else(|e| panic!("{e}"));
    n.sys.set_verbose(std::env::var_os("N3DS_TRACE").is_some());
    if let Ok(t) = std::env::var("TEXT") {
        n.set_keyboard_text(&t);
    }
    if std::env::var("RENDERER").is_ok_and(|r| r.eq_ignore_ascii_case("gpu")) {
        n.set_renderer(aruannex::n3ds::gpu::Renderer::Gpu)
            .unwrap_or_else(|e| panic!("GPU renderer: {e}"));
    }
    if let Some(k) = std::env::var("SCALE").ok().and_then(|v| v.parse().ok()) {
        n.set_scale(k);
    }
    // STATE_IN=<file>: start from a savestate (frame numbers count from it).
    if let Some(p) = std::env::var_os("STATE_IN") {
        let mut b = std::fs::read(p).unwrap();
        // An AES `.stateN`: "AESSTATE", u32 version, u32 PNG length, PNG, state.
        if b.starts_with(b"AESSTATE") {
            let png_len = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
            b.drain(..16 + png_len);
        }
        n.load_state(&b).unwrap();
    }
    let list = |k: &str| -> Vec<Vec<u64>> {
        std::env::var(k)
            .ok()
            .map(|s| {
                s.split(',')
                    .map(|e| {
                        e.split(':')
                            .filter_map(|x| {
                                u64::from_str_radix(
                                    x.trim_start_matches("0x"),
                                    if x.starts_with("0x") { 16 } else { 10 },
                                )
                                .ok()
                            })
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    // CIRCLE=<frame>:<x>:<y>:<frames>,...: hold the circle pad (signed,
    // about -156..156, +y = up) for that many frames.
    let circles: Vec<Vec<i64>> = std::env::var("CIRCLE")
        .ok()
        .map(|s| {
            s.split(',')
                .map(|e| e.split(':').filter_map(|x| x.parse().ok()).collect())
                .collect()
        })
        .unwrap_or_default();
    let touches = list("TOUCH");
    let keys = list("KEYS");
    let frames: u64 = a[2].parse().unwrap();
    let every: u64 = std::env::var("EVERY").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let taps: Vec<u64> = std::env::var("A").ok().map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
    let t = Instant::now();
    for f in 0..frames {
        let mut i = Inputs::default();
        if taps.iter().any(|&x| f >= x && f < x + 6) {
            i.buttons |= 1; // A
        }
        for c in &circles {
            if c.len() == 4 && f as i64 >= c[0] && (f as i64) < c[0] + c[3] {
                i.circle = (c[1] as i16, c[2] as i16);
            }
        }
        for k in &keys {
            if k.len() == 2 && f >= k[0] && f < k[0] + 6 {
                i.buttons |= k[1] as u32;
            }
        }
        let t = touches
            .iter()
            .find(|t| t.len() == 3 && f >= t[0] && f < t[0] + 6);
        n.set_touch(t.map(|t| (t[1] as u16, t[2] as u16)));
        n.set_inputs(i);
        n.run_frame();
        // VOICES=1: the DSP sources playing, every 60 frames.
        if f % 60 == 0 && std::env::var_os("VOICES").is_some() {
            let i = n.sys.services.dsp;
            let dsp: &mut aruannex::n3ds::kernel::hle::dsp::Dsp = n.sys.services.get_mut(i);
            let src = &dsp.mixer.sources;
            for k in (0..src.len()).filter(|&k| src[k].playing()) {
                let v = &src[k];
                let q: Vec<(u16, u32, bool)> = v.queue.iter().map(|b| (b.id, b.len, b.looping)).collect();
                let c = v.cur.unwrap();
                println!(
                    "{f:5} src {k}: {:?} {}ch rate {:.3} cur id {} @{:08x} len {} loop {} pos {} queue {q:?}",
                    v.codec, 1 + v.stereo as u8, v.rate, c.id, c.addr, c.len, c.looping, v.pos
                );
            }
        }
        if every > 0 && f % every == 0 {
            let s = n.screens();
            let ((tw, th), (bw, bh)) = (s.top_size(), s.bottom_size());
            png(&format!("{}_{f:05}_top.png", a[3]), &s.top, tw, th);
            png(&format!("{}_{f:05}_bottom.png", a[3]), &s.bottom, bw, bh);
        }
    }
    let el = t.elapsed().as_secs_f64();
    println!("{frames} frames in {el:.1}s ({:.1} fps)", frames as f64 / el);
    let s = n.screens();
    let ((tw, th), (bw, bh)) = (s.top_size(), s.bottom_size());
    png(&format!("{}_top.png", a[3]), &s.top, tw, th);
    png(&format!("{}_bottom.png", a[3]), &s.bottom, bw, bh);
    println!("{:?}", n.sys.gx.pica.stats);
    // STATE_OUT=<file>: write a savestate at the end.
    if let Some(p) = std::env::var_os("STATE_OUT") {
        std::fs::write(p, n.save_state()).unwrap();
    }
    // DUMP=<hex addr>,<hex len>,<file>: write guest memory at the end.
    if let Ok(d) = std::env::var("DUMP") {
        let v: Vec<&str> = d.split(',').collect();
        let addr = u32::from_str_radix(v[0].trim_start_matches("0x"), 16).unwrap();
        let len = usize::from_str_radix(v[1].trim_start_matches("0x"), 16).unwrap();
        let bytes: Vec<u8> = (0..len as u32)
            .map(|i| n.sys.k.mem.read8(addr + i).unwrap_or(0))
            .collect();
        std::fs::write(v[2], bytes).unwrap();
    }
    // REPORT=1: the kernel report (threads, waits, SVC / service counts).
    if std::env::var_os("REPORT").is_some() {
        println!("{}", n.sys.report());
        for t in 0..n.sys.k.threads.len() {
            let r = n.sys.thread_regs(t);
            let s: Vec<String> = r.iter().map(|v| format!("{v:08x}")).collect();
            println!("  #{} regs {}", n.sys.k.threads[t].id, s.join(" "));
        }
    }
    if let Some(r) = n.sys.stop_reason() {
        println!("stopped: {r}");
    }
    for note in n.sys.k.trace.notes.iter().rev().take(12) {
        println!("note: {note}");
    }
}
