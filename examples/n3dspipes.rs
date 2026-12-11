//! `n3dspipes <rom> <frames> <cache dir | ->`: run a 3DS game on the
//! host GPU the way a front end does (device + pipelines warmed on a
//! background thread while the game loads) and report what pipeline
//! creation cost the frames: the worst frame, the worst frame that waited
//! for a pipeline, stand-ins and skipped draws. `-` = no cache dir (memory
//! only). `A=<frame>,...` / `START=<frame>,...` tap buttons as `n3dsprof`.
//! Run it twice on one cache dir to compare a first start with a later
//! one; run a renamed copy of the executable to see a cold driver cache
//! (drivers key theirs per executable). `N3DS_PIPE_BUDGET_MS=100000` makes
//! every draw wait for its pipeline (a synchronous renderer).
use std::time::{Duration, Instant};

use aruannex::n3ds::console::PicaGx;
use aruannex::n3ds::gpu::{Pica, Renderer, host};
use aruannex::n3ds::kernel::{BootOptions, Inputs, System};
use aruannex::n3ds::loader;

fn list(var: &str) -> Vec<u64> {
    std::env::var(var)
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t_start = Instant::now();
    let frames: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1200);
    let dir = a.get(3).filter(|d| *d != "-").map(std::path::PathBuf::from);
    host::set_gpu_cache_dir(dir);
    let warm = std::thread::spawn(host::warm_up);
    let title = loader::open(&a[1]).unwrap_or_else(|e| panic!("{e}"));
    host::begin_title(title.program_id);
    let saves = std::env::temp_dir().join(format!("n3dspipes-saves-{}", std::process::id()));
    let opts = BootOptions {
        save_root: saves.clone(),
        ..Default::default()
    };
    let mut sys = System::boot_with(&title, opts, PicaGx { pica: Pica::new() })
        .unwrap_or_else(|e| panic!("{e}"));
    sys.k.boot_unix_ms = 1_700_000_000_000;
    let t_set = Instant::now();
    sys.gx
        .pica
        .set_renderer(&mut sys.k.mem.phys, Renderer::Gpu)
        .unwrap_or_else(|e| panic!("GPU renderer: {e}"));
    let adapter = warm.join().ok().and_then(|r| r.ok()).unwrap_or_default();
    // `WAIT_TITLE=1`: the title's recorded pipelines before the first
    // frame, as AES does.
    if std::env::var_os("WAIT_TITLE").is_some() {
        host::wait_title_pipelines(Duration::from_secs(20));
    }
    println!(
        "{} on {adapter}: load + GPU ready {:.0} ms (set_renderer waited {:.0} ms)",
        title.name(1),
        t_start.elapsed().as_secs_f64() * 1e3,
        t_set.elapsed().as_secs_f64() * 1e3
    );
    if std::env::var_os("PREBUILD_ONLY").is_some() {
        let t = Instant::now();
        let idle = host::wait_pipelines(Duration::from_secs(600));
        let p = host::pipeline_stats().unwrap_or_default();
        println!(
            "prebuild: {} pipelines ready {:.0} ms after the GPU ({idle}), {:.0} ms of compiles",
            p.made,
            t.elapsed().as_secs_f64() * 1e3,
            p.make_ns as f64 / 1e6
        );
        return;
    }
    let (ta, ts) = (list("A"), list("START"));
    let mut worst = (0.0f64, 0u64);
    let mut worst_miss = (0.0f64, 0u64, 0u64);
    let mut over = 0;
    let mut prev = sys.gx.pica.host_stats().unwrap_or_default();
    for f in 0..frames {
        let mut i = Inputs::default();
        if ta.iter().any(|&x| f >= x && f < x + 6) {
            i.buttons |= 1;
        }
        if ts.iter().any(|&x| f >= x && f < x + 6) {
            i.buttons |= 1 << 3;
        }
        sys.set_inputs(i);
        let t = Instant::now();
        sys.run_frame();
        sys.gx.pica.resolve_range(&mut sys.k.mem.phys, 0, u32::MAX);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let s = sys.gx.pica.host_stats().unwrap_or_default();
        if ms > worst.0 {
            worst = (ms, f);
        }
        if ms > 16.7 {
            over += 1;
        }
        let wait = s.pipeline_wait_us - prev.pipeline_wait_us;
        if s.pipeline_misses > prev.pipeline_misses && ms > worst_miss.0 {
            worst_miss = (ms, f, wait);
        }
        prev = s;
        if !sys.running() {
            println!("stopped at {f}: {:?}", sys.stop_reason());
            break;
        }
    }
    let s = sys.gx.pica.host_stats().unwrap_or_default();
    println!(
        "worst frame {:.1} ms (#{}), frames over 16.7 ms: {over}",
        worst.0, worst.1
    );
    println!(
        "worst frame with a pipeline miss {:.1} ms (#{}, waited {:.1} ms); misses {} waited {:.1} ms in all, stand-ins {}, skipped runs {}",
        worst_miss.0,
        worst_miss.1,
        worst_miss.2 as f64 / 1e3,
        s.pipeline_misses,
        s.pipeline_wait_us as f64 / 1e3,
        s.pipeline_stand_ins,
        s.pipeline_skips
    );
    let t = Instant::now();
    let idle = host::wait_pipelines(Duration::from_secs(120));
    let p = host::pipeline_stats().unwrap_or_default();
    println!(
        "pipelines {} made, {:.0} ms of compiles (longest {:.1} ms); settled {idle} after {:.0} ms",
        p.made,
        p.make_ns as f64 / 1e6,
        p.make_max_ns as f64 / 1e6,
        t.elapsed().as_secs_f64() * 1e3
    );
    let _ = std::fs::remove_dir_all(&saves);
}
