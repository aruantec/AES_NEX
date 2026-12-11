//! `n3dsprof <rom> <frames> [window]`: run a 3DS game headless with the
//! PICA200 and split the wall time into GPU (every GX backend call) and
//! the rest (CPU emulation + HLE kernel), per window of frames.
//! `A=<frame>,...` / `START=<frame>,...` tap buttons at those frames;
//! `SHOT=<prefix>` writes the last top screen as `<prefix>_top.png`;
//! `SCALE=k` draws at internal resolution k (`SCALE_AT=<frame>` switches
//! to it at that frame instead of at boot); `RENDERER=gpu` draws on the
//! host GPU (`n3ds::gpu::host`) instead of the software renderer.
//! `STATE_IN=<file>` starts from a savestate (raw or an AES `.stateN`
//! container; frame numbers count from it); `N3DS_SAVES=<dir>` sets the
//! save root; `N3DS_CPI=<ticks>` overrides ticks per instruction;
//! `N3DS_GPU_VERTEX=0` keeps the geometry on the CPU with the GPU
//! renderer; `PER_FRAME=1` prints one line per frame; `SCREENS=1` takes the
//! screens after every frame (as a front end does); `REPORT=1` prints the kernel report at the end. Each window also prints how many backend calls of each
//! kind ran (`present` = the game's buffer swaps, `vblank` = V-blanks).
use std::io::BufWriter;
use std::time::{Duration, Instant};

use aruannex::n3ds::console::{N3ds, PicaGx};
use aruannex::n3ds::gpu::{Pica, Renderer};
use aruannex::n3ds::kernel::gx::{Fill, FrameBuffer, GxBackend, Screen, TexCopy, Transfer};
use aruannex::n3ds::kernel::{BootOptions, Inputs, System, TICKS_PER_SEC};
use aruannex::n3ds::loader;
use aruannex::n3ds::mem::PhysMem;

/// Backend call kinds, in `Timed::by` order.
const KINDS: [&str; 9] = [
    "list", "fill", "transfer", "copy", "dma", "flush", "reg", "present", "vblank",
];

struct Timed {
    inner: PicaGx,
    spent: Duration,
    /// Per backend call kind: list, fill, transfer, copy, dma, flush, reg, present, vblank.
    by: [Duration; 9],
    /// Calls per kind (same order).
    calls: [u64; 9],
}

macro_rules! timed {
    ($s:ident, $k:expr, $e:expr) => {{
        let t = Instant::now();
        let r = $e;
        let d = t.elapsed();
        $s.spent += d;
        $s.by[$k] += d;
        $s.calls[$k] += 1;
        r
    }};
}

impl GxBackend for Timed {
    fn process_command_list(&mut self, mem: &mut PhysMem, paddr: u32, size: u32) {
        timed!(self, 0, self.inner.process_command_list(mem, paddr, size))
    }
    fn memory_fill(&mut self, mem: &mut PhysMem, fills: [Option<Fill>; 2]) {
        timed!(self, 1, self.inner.memory_fill(mem, fills))
    }
    fn display_transfer(&mut self, mem: &mut PhysMem, t: &Transfer) {
        timed!(self, 2, self.inner.display_transfer(mem, t))
    }
    fn texture_copy(&mut self, mem: &mut PhysMem, t: &TexCopy) {
        timed!(self, 3, self.inner.texture_copy(mem, t))
    }
    fn dma(&mut self, mem: &mut PhysMem, src: u32, dst: u32, size: u32) {
        timed!(self, 4, self.inner.dma(mem, src, dst, size))
    }
    fn flush(&mut self, mem: &mut PhysMem, paddr: u32, size: u32) {
        timed!(self, 5, self.inner.flush(mem, paddr, size))
    }
    fn write_reg(&mut self, mem: &mut PhysMem, offset: u32, value: u32) {
        timed!(self, 6, self.inner.write_reg(mem, offset, value))
    }
    fn read_reg(&mut self, offset: u32) -> u32 {
        self.inner.read_reg(offset)
    }
    fn present(&mut self, mem: &mut PhysMem, screen: Screen, fb: &FrameBuffer) {
        timed!(self, 7, self.inner.present(mem, screen, fb))
    }
    fn vblank(&mut self, mem: &mut PhysMem) {
        timed!(self, 8, self.inner.vblank(mem))
    }
}

/// CPU seconds of the calling thread and of the whole process.
#[cfg(windows)]
fn cpu_times() -> (f64, f64) {
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Ft(u32, u32);
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetCurrentProcess() -> isize;
        fn GetThreadTimes(h: isize, c: *mut Ft, e: *mut Ft, k: *mut Ft, u: *mut Ft) -> i32;
        fn GetProcessTimes(h: isize, c: *mut Ft, e: *mut Ft, k: *mut Ft, u: *mut Ft) -> i32;
    }
    let sec = |f: Ft| ((f.1 as u64) << 32 | f.0 as u64) as f64 * 1e-7;
    let (mut c, mut e, mut k, mut u) = (Ft::default(), Ft::default(), Ft::default(), Ft::default());
    let (mut c2, mut e2, mut k2, mut u2) =
        (Ft::default(), Ft::default(), Ft::default(), Ft::default());
    unsafe {
        GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u);
        GetProcessTimes(GetCurrentProcess(), &mut c2, &mut e2, &mut k2, &mut u2);
    }
    (sec(k) + sec(u), sec(k2) + sec(u2))
}

#[cfg(not(windows))]
fn cpu_times() -> (f64, f64) {
    (0.0, 0.0)
}

fn list(var: &str) -> Vec<u64> {
    std::env::var(var)
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let title = loader::open(&a[1]).unwrap_or_else(|e| panic!("{e}"));
    let frames: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(600);
    let window: u64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(120);
    let mut opts = BootOptions::default();
    if let Some(d) = std::env::var_os("N3DS_SAVES") {
        opts.save_root = d.into();
    }
    let gpu = std::env::var("RENDERER").is_ok_and(|r| r.eq_ignore_ascii_case("gpu"));
    let wrap = |inner: PicaGx| Timed {
        inner,
        spent: Duration::ZERO,
        by: [Duration::ZERO; 9],
        calls: [0; 9],
    };
    let mut sys = if let Some(p) = std::env::var_os("STATE_IN") {
        let mut n = N3ds::load(std::path::Path::new(&a[1]), opts).unwrap_or_else(|e| panic!("{e}"));
        if gpu {
            n.set_renderer(Renderer::Gpu)
                .unwrap_or_else(|e| panic!("GPU renderer: {e}"));
        }
        let mut b = std::fs::read(p).unwrap();
        // An AES `.stateN`: "AESSTATE", u32 version, u32 PNG length, PNG, state.
        if b.starts_with(b"AESSTATE") {
            let png_len = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
            b.drain(..16 + png_len);
        }
        n.load_state(&b).unwrap_or_else(|e| panic!("{e}"));
        n.sys.map_gx(wrap)
    } else {
        let mut sys = System::boot_with(&title, opts, wrap(PicaGx { pica: Pica::new() }))
            .unwrap_or_else(|e| panic!("{e}"));
        // A fixed wall clock: runs are repeatable (games read the RTC).
        sys.k.boot_unix_ms = 1_700_000_000_000;
        if gpu {
            sys.gx
                .inner
                .pica
                .set_renderer(&mut sys.k.mem.phys, Renderer::Gpu)
                .unwrap_or_else(|e| panic!("GPU renderer: {e}"));
        }
        sys
    };
    // N3DS_CPI=<ticks per instruction>: override the CPU timing.
    if let Some(v) = std::env::var("N3DS_CPI").ok().and_then(|v| v.parse().ok()) {
        sys.set_ticks_per_instruction(v);
    }
    if gpu {
        println!("GPU: {}", sys.gx.inner.pica.gpu_adapter().unwrap_or_default());
        // Geometry on the GPU from the first frame (`N3DS_GPU_VERTEX=0`:
        // on the CPU).
        if sys.gx.inner.pica.gpu_geometry() {
            let ok = aruannex::n3ds::gpu::host::wait_geometry(Duration::from_secs(120));
            println!("GPU geometry: {}", if ok { "on" } else { "unavailable" });
        } else {
            println!("GPU geometry: off");
        }
    }
    let scale: u32 = std::env::var("SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let scale_at: u64 = std::env::var("SCALE_AT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let (ta, ts) = (list("A"), list("START"));
    println!("{}", title.name(1));
    let t_all = Instant::now();
    let (mut w0, mut g0, mut i0, mut idle0, mut n0) =
        (Instant::now(), Duration::ZERO, 0u64, 0u64, 0u64);
    let mut s0 = sys.gx.inner.pica.stats;
    let mut by0 = sys.gx.by;
    let mut calls0 = sys.gx.calls;
    let mut c0 = cpu_times();
    let mut frame_ms: Vec<f64> = Vec::new();
    let per_frame = std::env::var_os("PER_FRAME").is_some();
    let take_screens = std::env::var_os("SCREENS").is_some();
    let mut pf = (sys.gx.spent, sys.gx.by[0], sys.gx.inner.pica.stats, sys.gx.by);
    for f in 0..frames {
        if f == scale_at {
            sys.gx.inner.pica.set_scale(&mut sys.k.mem.phys, scale);
        }
        let mut i = Inputs::default();
        if ta.iter().any(|&x| f >= x && f < x + 6) {
            i.buttons |= 1;
        }
        if ts.iter().any(|&x| f >= x && f < x + 6) {
            i.buttons |= 1 << 3;
        }
        sys.set_inputs(i);
        let tf = Instant::now();
        sys.run_frame();
        // As `N3ds::run_frame`: memory gets every picture at the frame end.
        let t = Instant::now();
        sys.gx.inner.pica.resolve_range(&mut sys.k.mem.phys, 0, u32::MAX);
        let wb = t.elapsed();
        sys.gx.inner.pica.prefetch_screens(&sys.k.mem.phys);
        let pfd = t.elapsed() - wb;
        // SCREENS=1: take the screens every frame, as a front end does.
        if take_screens {
            std::hint::black_box(sys.gx.inner.pica.screens(&sys.k.mem.phys));
        }
        let scd = t.elapsed() - wb - pfd;
        sys.gx.spent += t.elapsed();
        sys.gx.by[8] += t.elapsed();
        let ft = tf.elapsed();
        frame_ms.push(ft.as_secs_f64() * 1e3);
        // PER_FRAME=1: one line per frame (wall, backend calls, the
        // command processor's split, the rest = CPU emulation + HLE).
        if per_frame {
            let st = sys.gx.inner.pica.stats;
            let gx = (sys.gx.spent - pf.0).as_secs_f64() * 1e3;
            let list = (sys.gx.by[0] - pf.1).as_secs_f64() * 1e3;
            let ms = |a: u64, b: u64| (a - b) as f64 / 1e6;
            let other: Vec<String> = (1..9)
                .filter(|&k| sys.gx.by[k] > pf.3[k])
                .map(|k| {
                    let ms = (sys.gx.by[k] - pf.3[k]).as_secs_f64() * 1e3;
                    format!("{} {ms:.2}", KINDS[k])
                })
                .collect();
            println!(
                "  f{f}: {:.2} ms  gx {gx:.2} (list {list:.2}: vertex {:.2} setup {:.2} state {:.2} raster {:.2})  emu {:.2}  [{}] end: write-back {:.2} prefetch {:.2} screens {:.2}",
                ft.as_secs_f64() * 1e3,
                ms(st.vertex_ns, pf.2.vertex_ns),
                ms(st.setup_ns, pf.2.setup_ns),
                ms(st.state_ns, pf.2.state_ns),
                ms(st.raster_ns, pf.2.raster_ns),
                ft.as_secs_f64() * 1e3 - gx,
                other.join(", "),
                wb.as_secs_f64() * 1e3,
                pfd.as_secs_f64() * 1e3,
                scd.as_secs_f64() * 1e3
            );
        }
        pf = (sys.gx.spent, sys.gx.by[0], sys.gx.inner.pica.stats, sys.gx.by);
        if (f + 1) % window == 0 || f + 1 == frames {
            let wall = w0.elapsed().as_secs_f64();
            let gpu = (sys.gx.spent - g0).as_secs_f64();
            let instr = sys.instructions - i0;
            let emu = (sys.now - n0) as f64 / TICKS_PER_SEC as f64;
            let idle = (sys.idle_ticks - idle0) as f64 / (sys.now - n0).max(1) as f64;
            println!(
                "frames {:5}-{:5}: {:6.1} fps ({:4.2}x)  gpu {:5.1}%  cpu+hle {:5.1}%  {:6.1} M instr/emu-s  {:6.0} MIPS  idle {:4.1}%",
                f + 1 - window.min(f + 1),
                f + 1,
                window as f64 / wall,
                emu / wall,
                100.0 * gpu / wall,
                100.0 * (wall - gpu) / wall,
                instr as f64 / emu / 1e6,
                instr as f64 / (wall - gpu).max(1e-9) / 1e6,
                100.0 * idle
            );
            let c1 = cpu_times();
            println!(
                "    cpu time per frame: main {:.2} ms, process {:.2} ms",
                (c1.0 - c0.0) * 1e3 / window as f64,
                (c1.1 - c0.1) * 1e3 / window as f64
            );
            c0 = c1;
            frame_ms.sort_by(f64::total_cmp);
            if let Some(&max) = frame_ms.last() {
                let p = |q: f64| frame_ms[((frame_ms.len() - 1) as f64 * q) as usize];
                println!(
                    "    frame ms: median {:.2} p95 {:.2} p99 {:.2} max {:.2}, over 16.7: {}",
                    p(0.5),
                    p(0.95),
                    p(0.99),
                    max,
                    frame_ms.iter().filter(|&&m| m > 16.7).count()
                );
            }
            frame_ms.clear();
            let st = &sys.gx.inner.pica.stats;
            println!(
                "    draws {} verts {} tris {}/{} batches {} tex decodes {} hashes {}",
                st.draws - s0.draws,
                st.vertices - s0.vertices,
                st.triangles_drawn - s0.triangles_drawn,
                st.triangles_in - s0.triangles_in,
                st.batches - s0.batches,
                st.texture_decodes - s0.texture_decodes,
                st.texture_hashes - s0.texture_hashes
            );
            let ms = |a: u64, b: u64| (a - b) as f64 / 1e6 / window as f64;
            println!(
                "    per frame: vertex {:.2} ms, setup {:.2} ms, state {:.2} ms, raster {:.2} ms",
                ms(st.vertex_ns, s0.vertex_ns),
                ms(st.setup_ns, s0.setup_ns),
                ms(st.state_ns, s0.state_ns),
                ms(st.raster_ns, s0.raster_ns)
            );
            s0 = *st;
            if let Some(h) = sys.gx.inner.pica.host_stats() {
                println!("    host x{}: {:?}", sys.gx.inner.pica.scale(), h);
            } else if sys.gx.inner.pica.scale() > 1 {
                println!(
                    "    hires x{}: {} surfaces {:?}",
                    sys.gx.inner.pica.scale(),
                    sys.gx.inner.pica.hires_surfaces(),
                    sys.gx.inner.pica.hires_stats()
                );
            }
            let by = sys.gx.by;
            println!(
                "    gx ms/frame: list {:.2} fill {:.2} transfer {:.2} copy {:.2} dma {:.2} flush {:.2} reg {:.2} present {:.2} vblank {:.2}",
                (by[0] - by0[0]).as_secs_f64() * 1e3 / window as f64,
                (by[1] - by0[1]).as_secs_f64() * 1e3 / window as f64,
                (by[2] - by0[2]).as_secs_f64() * 1e3 / window as f64,
                (by[3] - by0[3]).as_secs_f64() * 1e3 / window as f64,
                (by[4] - by0[4]).as_secs_f64() * 1e3 / window as f64,
                (by[5] - by0[5]).as_secs_f64() * 1e3 / window as f64,
                (by[6] - by0[6]).as_secs_f64() * 1e3 / window as f64,
                (by[7] - by0[7]).as_secs_f64() * 1e3 / window as f64,
                (by[8] - by0[8]).as_secs_f64() * 1e3 / window as f64
            );
            by0 = by;
            let calls = sys.gx.calls;
            let d: Vec<u64> = (0..9).map(|k| calls[k] - calls0[k]).collect();
            println!(
                "    gx calls: list {} fill {} transfer {} copy {} dma {} flush {} reg {} present {} vblank {}",
                d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8]
            );
            calls0 = calls;
            let sc = sys.gx.inner.pica.screens(&sys.k.mem.phys);
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for p in sc.top.iter().chain(sc.bottom.iter()) {
                h = (h ^ *p as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
            println!("    screens {h:016x}");
            (w0, g0, i0, idle0, n0) = (
                Instant::now(),
                sys.gx.spent,
                sys.instructions,
                sys.idle_ticks,
                sys.now,
            );
        }
        if !sys.running() {
            println!("stopped: {:?}", sys.stop_reason());
            break;
        }
    }
    let wall = t_all.elapsed().as_secs_f64();
    println!(
        "total {:.1} s, gpu {:.1}% ({:.2} emu s, {:.2}x)",
        wall,
        100.0 * sys.gx.spent.as_secs_f64() / wall,
        sys.now as f64 / TICKS_PER_SEC as f64,
        sys.now as f64 / TICKS_PER_SEC as f64 / wall
    );
    for c in &sys.cores {
        println!("jit {:?}", c.jit_stats());
    }
    // REPORT=1: the kernel report (threads, SVC and service counts).
    if std::env::var_os("REPORT").is_some() {
        println!("{}", sys.report());
    }
    if let Ok(p) = std::env::var("SHOT") {
        let s = sys.gx.inner.pica.screens(&sys.k.mem.phys);
        let f = std::fs::File::create(format!("{p}_top.png")).unwrap();
        let (w, h) = s.top_size();
        let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        let d: Vec<u8> = s
            .top
            .iter()
            .flat_map(|p| [*p as u8, (p >> 8) as u8, (p >> 16) as u8])
            .collect();
        e.write_header().unwrap().write_image_data(&d).unwrap();
    }
}
