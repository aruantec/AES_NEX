//! `n64shot <rom> <frames> <out.png> [button@frame,...]`: run an N64
//! game headless (each press held 8 frames; `reset@N` presses the
//! reset button) and save the last frame;
//! prints the debug report, the IS-Viewer log tail and, with AUDIO=1,
//! the loudest sample per second. `SAVE=<file>` imports a save file
//! first (by extension), `RAW=<out.png>` also writes the raw frame
//! buffer view. `UPSCALE=<n>` renders at n times the native
//! resolution, `VI_FILTERS=0` turns the VI's filters off, INTERP=1 /
//! NO_IDLE=1 / RSP_INTERP=1 / INLINE_RDP=1 select the reference paths, `STATE=<file>`
//! writes a savestate at the end (for `n64state`), `TRACE=<file>`
//! (`TRACE_FROM=<frame>`, default the last) the RDP commands.
use aruannex::n64::{Inputs, N64, Pad, button};
use std::io::BufWriter;

fn write_png(path: &str, px: &[u32], w: usize, h: usize) {
    let f = std::fs::File::create(path).unwrap();
    let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = px[..w * h]
        .iter()
        .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
        .collect();
    e.write_header().unwrap().write_image_data(&data).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut n = N64::load(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    if let Some(k) = std::env::var("UPSCALE").ok().and_then(|s| s.parse().ok()) {
        n.set_upscale(k);
    }
    if std::env::var("RENDERER").is_ok_and(|v| v.eq_ignore_ascii_case("gpu")) {
        n.set_renderer(aruannex::n64::Renderer::Gpu)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    if std::env::var_os("INTERP").is_some() {
        n.cpu.set_jit(false);
    }
    if std::env::var_os("NO_IDLE").is_some() {
        n.idle_skip = false;
    }
    if std::env::var_os("RSP_INTERP").is_some() {
        n.bus.rsp.set_fast(false);
    }
    if std::env::var_os("INLINE_RDP").is_some() {
        n.set_rdp_threaded(false);
    }
    if std::env::var("VI_FILTERS").is_ok_and(|v| v == "0") {
        n.set_vi_filters(false);
    }
    if let Ok(s) = std::env::var("SAVE") {
        n.import_save_file(std::path::Path::new(&s)).unwrap();
    }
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
                        "z" => button::Z,
                        "l" => button::L,
                        "r" => button::R,
                        "start" => button::START,
                        "up" => button::D_UP,
                        "down" => button::D_DOWN,
                        "left" => button::D_LEFT,
                        "right" => button::D_RIGHT,
                        "cu" => button::C_UP,
                        "cd" => button::C_DOWN,
                        "cl" => button::C_LEFT,
                        "reset" => 0,
                        _ => button::C_RIGHT,
                    };
                    (bit, f.parse().unwrap())
                })
                .collect()
        })
        .unwrap_or_default();
    let mut peaks = Vec::new();
    let mut log = String::new();
    let t = std::time::Instant::now();
    let trace = std::env::var("TRACE").ok();
    let trace_from: u64 = std::env::var("TRACE_FROM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(frames.saturating_sub(1));
    for f in 0..frames {
        if f == trace_from && trace.is_some() {
            n.sync_rdp();
            n.bus.rdp.trace = true;
            n.bus.rdp.trace_log.clear();
        }
        if presses.iter().any(|&(b, at)| b == 0 && at == f) {
            n.reset();
        }
        let b = presses
            .iter()
            .filter(|&&(_, at)| f >= at && f < at + 8)
            .fold(0, |m, &(b, _)| m | b);
        let mut i = Inputs::default();
        i.pads[0] = Pad {
            buttons: b,
            x: 0,
            y: 0,
            connected: true,
        };
        n.set_inputs(i);
        n.run_frame();
        log.push_str(&n.take_log());
        let peak = n
            .take_audio()
            .iter()
            .map(|&v| (v as i32).abs())
            .max()
            .unwrap_or(0);
        if f % 60 == 0 {
            peaks.push(0);
        }
        let last = peaks.last_mut().unwrap();
        *last = (*last).max(peak);
    }
    let el = t.elapsed().as_secs_f64();
    if let Some(t) = trace {
        n.sync_rdp();
        std::fs::write(
            t,
            n.bus.rdp.trace_log.join(
                "
",
            ),
        )
        .unwrap();
    }
    if let Ok(st) = std::env::var("STATE") {
        std::fs::write(st, n.save_state()).unwrap();
    }
    let (px, w, h) = n.framebuffer();
    write_png(&a[3], px, w, h);
    if let Ok(raw) = std::env::var("RAW") {
        if let Some((_, w, h, px)) = n.debug_views().into_iter().next() {
            write_png(&raw, &px, w, h);
        }
    }
    println!(
        "{frames} frames in {el:.2}s ({:.0} fps), picture {w}x{h}",
        frames as f64 / el
    );
    if std::env::var_os("AUDIO").is_some() {
        println!("audio peak per second: {peaks:?}");
    }
    print!("{}", n.debug_report());
    if !log.is_empty() {
        let tail: Vec<&str> = log.lines().rev().take(20).collect();
        println!("--- IS-Viewer log (tail) ---");
        for l in tail.iter().rev() {
            println!("{l}");
        }
    }
}
