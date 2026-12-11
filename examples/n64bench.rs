//! `n64bench <rom|dir> [frames]`: frames per second, headless, with a
//! per-component wall-clock breakdown. INLINE_RDP=1 rasterizes on the
//! emulation thread, NO_IDLE=1 executes idle loops, INTERP=1 runs the CPU
//! on the interpreter instead of the recompiler, UPSCALE=<n> renders at n
//! times the native resolution ("rdp-hires" = the upscaled drawing),
//! RSP_INTERP=1 interprets the RSP instruction by instruction,
//! N64_THREADS=<n> sets the host thread budget (`N64::set_threads`),
//! RENDERER=gpu draws the upscaled pictures on the host GPU, SKIP=<n>
//! runs n frames before timing starts.
use aruannex::n64::N64;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(600);
    let root = std::path::PathBuf::from(&a[1]);
    if root.is_dir() {
        let mut roms: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("z64"))
            })
            .collect();
        roms.sort();
        for p in roms {
            println!("{}", p.file_stem().unwrap().to_string_lossy());
            bench(&p, frames);
        }
    } else {
        bench(&root, frames);
    }
}

fn bench(path: &std::path::Path, frames: u64) {
    let mut n = match N64::load(path) {
        Ok(n) => n,
        Err(e) => {
            println!("  skipped: {e}");
            return;
        }
    };
    n.bus.profile = true;
    if std::env::var_os("INLINE_RDP").is_some() {
        n.set_rdp_threaded(false);
    }
    if let Some(t) = std::env::var("VI_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        n.bus.vi.threads = t;
    }
    if std::env::var_os("NO_IDLE").is_some() {
        n.idle_skip = false;
    }
    if std::env::var_os("INTERP").is_some() {
        n.cpu.set_jit(false);
    }
    if std::env::var_os("RSP_INTERP").is_some() {
        n.bus.rsp.set_fast(false);
    }
    if let Some(k) = std::env::var("UPSCALE").ok().and_then(|s| s.parse().ok()) {
        n.set_upscale(k);
    }
    if std::env::var("RENDERER").is_ok_and(|v| v.eq_ignore_ascii_case("gpu")) {
        if let Some(d) = std::env::var_os("N64_GPU_CACHE") {
            aruannex::n64::rdp::gpu::set_cache_dir(Some(d.into()));
        }
        match n.set_renderer(aruannex::n64::Renderer::Gpu) {
            Ok(()) => println!(
                "  gpu: {}, kernels built in {:.1} ms",
                n.gpu_adapter().unwrap_or_default(),
                aruannex::n64::rdp::gpu::pipeline_time().unwrap_or_default().as_secs_f64() * 1e3
            ),

            Err(e) => println!("  gpu unavailable: {e}"),
        }
    }
    let skip: u64 = std::env::var("SKIP").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    for _ in 0..skip {
        n.run_frame();
        n.take_audio();
    }
    n.sync_rdp();
    n.bus.prof = Default::default();
    n.bus.rdp.wait_ns = 0;
    n.bus.rdp.busy_ns = 0;
    n.bus.rdp.waits = 0;
    let hi0 = n.bus.rdp.hi_busy_ns();

    let i0 = n.cpu.instret;
    let c0 = aruannex::n64::threads::process_cpu_ns();
    let t = std::time::Instant::now();
    for _ in 0..frames {
        n.run_frame();
        n.take_audio();
    }
    n.sync_rdp();
    let el = t.elapsed().as_secs_f64();
    let cpu_used = c0
        .zip(aruannex::n64::threads::process_cpu_ns())
        .map(|(a, b)| (b - a) as f64 * 1e-9 / el);
    let p = n.bus.prof;
    let s = |ns: u64| ns as f64 * 1e-9;
    let threaded = n.bus.rdp.threaded();
    let ms = |x: f64| x * 1e3 / frames as f64;
    // Emulation-thread time per component (ms per frame). With the
    // worker, "rdp" is the time the emulation thread waited for it and
    // "rdp-worker" what the worker spent drawing (in parallel).
    let (rdp_main, rdp_in_rsp) = if threaded {
        (s(n.bus.rdp.wait_ns), 0.0)
    } else {
        (s(n.bus.rdp.busy_ns), s(p[3]))
    };
    let rsp = s(p[0]) - rdp_in_rsp;
    let vi = s(p[2]);
    let ev = s(p[1]) - vi;
    let cpu = el - s(p[0]) - s(p[1]) - (rdp_main - rdp_in_rsp);
    println!(
        "  ms/frame: cpu {:.2} rsp {:.2} rdp {:.2} vi {:.2} other {:.2} | rdp-worker {:.2} ({} waits) rdp-hires {:.2}",
        ms(cpu),
        ms(rsp),
        ms(rdp_main),
        ms(vi),
        ms(ev),
        if threaded {
            ms(s(n.bus.rdp.busy_ns))
        } else {
            0.0
        },
        n.bus.rdp.waits,
        ms(s(n.bus.rdp.hi_busy_ns() - hi0))

    );
    println!(
        "  {frames} frames in {el:.2}s: {:.1} fps ({:.2}x real time), {} threads, {:.1} cores busy",
        frames as f64 / el,
        frames as f64 / el / n.refresh_rate(),
        n.threads(),
        cpu_used.unwrap_or(0.0)
    );
    let st = n.bus.rdp.raster().stats;
    println!(
        "  rdp: {:.0} commands, {:.0} triangles, {:.0} rects, {:.0} pixels per frame | {} threads",
        st.commands as f64 / frames as f64,
        st.triangles as f64 / frames as f64,
        st.rects as f64 / frames as f64,
        st.pixels as f64 / frames as f64,
        n.threads()
    );
    if n.upscale() > 1 {
        let [hi, lo] = n.bus.vi.hi_fields;
        println!("  upscaled fields: {hi} from shadows, {lo} native enlarged");
    }
    let js = n.cpu.jit_stats();
    let instrs = (n.cpu.instret - i0) as f64;
    println!(
        "  cpu: {:.1} M instructions, {:.0} MIPS of cpu time | jit: {} blocks, {} entries, {} steps, {} helper calls, {} invalidations ({} pages by DMA)",
        instrs / 1e6,
        instrs / 1e6 / cpu,
        js.blocks,
        js.entries,
        js.steps,
        js.helper_calls,
        js.invalidations,
        js.dma_invalidations
    );
}
