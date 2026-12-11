//! `n64state <rom> <core.state> <frames> <out prefix>`: load a raw N64
//! savestate (a debug dump's `core.state`), run `frames` frames and
//! write `<prefix>_native.png` (the frame buffer in RDRAM) and
//! `<prefix>_vi.png` (the VI picture). `UPSCALE=<n>`, `VI_FILTERS=0`,
//! `INLINE_RDP=1` as in `n64shot`; `TRACE=<file>` writes the RDP
//! commands of the last frame; REPORT=1 prints the debug report.
use aruannex::n64::N64;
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
    if std::env::var_os("INLINE_RDP").is_some() {
        n.set_rdp_threaded(false);
    }
    if let Some(k) = std::env::var("UPSCALE").ok().and_then(|s| s.parse().ok()) {
        n.set_upscale(k);
    }
    if std::env::var("RENDERER").is_ok_and(|v| v.eq_ignore_ascii_case("gpu")) {
        n.set_renderer(aruannex::n64::Renderer::Gpu)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    if std::env::var("VI_FILTERS").is_ok_and(|v| v == "0") {
        n.set_vi_filters(false);
    }
    n.load_state(&std::fs::read(&a[2]).unwrap()).unwrap();
    let frames: u64 = a[3].parse().unwrap();
    let c0 = n.bus.rdp.raster().stats.commands;
    let trace = std::env::var("TRACE").ok();
    let trace_frames: u64 = std::env::var("TRACE_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    for f in 0..frames {
        if f + trace_frames == frames && trace.is_some() {
            n.sync_rdp();
            n.bus.rdp.trace = true;
            n.bus.rdp.trace_log.clear();
        }
        n.run_frame();
        n.take_audio();
    }
    if let Some(t) = trace {
        n.sync_rdp();
        std::fs::write(t, n.bus.rdp.trace_log.join("\n")).unwrap();
    }
    let [hi, lo] = n.bus.vi.hi_fields;
    println!(
        "rdp commands {} | upscaled fields: {hi} from shadows, {lo} native enlarged",
        n.bus.rdp.raster().stats.commands - c0
    );
    if std::env::var_os("REPORT").is_some() {
        print!("{}", n.debug_report());
    }
    let (px, w, h) = n.framebuffer();
    write_png(&format!("{}_vi.png", a[4]), px, w, h);
    if let Some((_, w, h, px)) = n.debug_views().into_iter().next() {
        write_png(&format!("{}_native.png", a[4]), &px, w, h);
    }
}
