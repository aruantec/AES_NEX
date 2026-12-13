//! The upscaled shadows drawn on the host GPU (wgpu).
//!
//! RDRAM keeps being drawn by the software rasterizer, bit-exact: games
//! read frame buffers and Z back with the CPU, DMA them, sample them as
//! textures, and the RDP worker's footprint already keeps all of that
//! coherent at no GPU wait. What the GPU takes over is the expensive
//! part of upscaling: drawing every primitive a second time into the
//! `n` x `n` shadows (`hires.rs`). The interface side (`hires::Hi`) is
//! unchanged — slots, seeds from RDRAM, stale spans, the VI's choice of
//! shadow — and this engine is a drop-in for the software `Engine`:
//!
//! - Shadows live in one storage buffer (the heap), one word per shadow
//!   pixel (16-bit pixels with their hidden bits, 32-bit pixels whole,
//!   Z with its delta-Z bits), sub-allocated per slot.
//! - State commands and texture loads run on a CPU raster (the tile /
//!   TMEM state); each drawing command becomes a primitive record (the
//!   scaled edge walk of `hires::scale_walk`, or a fill / copy
//!   rectangle) pointing at a deduplicated state block and a TMEM
//!   snapshot. Primitives are binned per native 8 x 8 tile, and one
//!   compute dispatch per run of primitives into the same target draws
//!   them: an invocation per shadow pixel walks its tile's list in
//!   order, so blending, Z, coverage and every read-modify-write are
//!   exact program order without fixed-function state (`rdp.wgsl`, a
//!   step-by-step port of walk.rs / pixel.rs / tex.rs / tmem.rs).
//! - One program for every state: the per-primitive state is data, so
//!   there are exactly four compute pipelines (draw, seed, fill, copy),
//!   built once per process (`warm_up`) — a game can never make the
//!   renderer compile anything.
//! - Frame-buffer textures (Load Tile from a shadow) are sampled from
//!   the shadow in the heap. Runs that read a slot an earlier primitive
//!   of the run writes (or the other way round) are split.
//! - The VI's scan-out reads the shadow back (one word per pixel, the
//!   rows of the slot) on the drawing thread, in queue order, and runs
//!   the existing CPU scan-out on it.
//!
//! Approximation: the noise generator is a per-pixel hash instead of one
//! sequence stepped in drawing order (noise dither, the combiner's noise
//! input and dithered alpha compare differ in their random bits only).

use super::Vram;
use super::hires::{
    HiScan, NONE, SLOTS, ScanJob, ScanSpec, Shared, View, bpp, entry, rect_st_range, scale_walk,
};
use super::pool::Pool;
use super::raster::Raster;
use super::state::{cycle, size};
use super::tmem::Texels;
use super::walk::Walk;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

// Primitive record (`P_WORDS` i32 words).
const P_WORDS: u32 = 48;
const P_KIND: u32 = 0;
const P_STATE: u32 = 1;
const P_YH: u32 = 2;
const P_YM: u32 = 3;
const P_YL: u32 = 4;
const P_XH: u32 = 5;
const P_XM: u32 = 6;
const P_XL: u32 = 7;
const P_DXH: u32 = 8;
const P_DXM: u32 = 9;
const P_DXL: u32 = 10;
const P_BASE: u32 = 11;
const P_DX: u32 = 19;
const P_DE: u32 = 27;
const P_DY: u32 = 35;
const P_CLAMP: u32 = 43;
// Fill / copy rectangles: fine inclusive bounds, then the copy fields
// (xh, yh, s, t, dsdx, dtdy, tile).
const R_X0: u32 = 2;
const R_XH: u32 = 6;
// Kinds (low byte of P_KIND), flags above it.
const K_WALK: u32 = 0;
const K_WALK_FILL: u32 = 1;
const K_FILL: u32 = 2;
const K_COPY: u32 = 3;
const FL_LFT: u32 = 1;
const FL_SHADE: u32 = 2;
const FL_TEX: u32 = 4;
const FL_RECT: u32 = 8;
const FL_INT_ORIGIN: u32 = 16;
const FL_CLAMPED: u32 = 32;
const FL_FLIP: u32 = 64;
// State block (`S_WORDS` words).
const S_WORDS: u32 = 128;
const S_MODES: u32 = 0;
const S_COMBINE: u32 = 2;
const S_USES: u32 = 4;
const S_PRIM: u32 = 5;
const S_ENV: u32 = 6;
const S_BLEND: u32 = 7;
const S_FOG: u32 = 8;
const S_FILL: u32 = 9;
const S_PRIM_LOD_FRAC: u32 = 10;
const S_PRIM_MIN_LEVEL: u32 = 11;
const S_PRIM_Z: u32 = 12;
const S_PRIM_DZ: u32 = 13;
const S_KEY_WIDTH: u32 = 14;
const S_KEY_CENTER: u32 = 17;
const S_KEY_SCALE: u32 = 20;
const S_K: u32 = 23;
const S_CSIZE: u32 = 29;
const S_HW: u32 = 30;
const S_HR: u32 = 31;
const S_SC: u32 = 32;
const S_N: u32 = 38;
const S_COFF: u32 = 39;
const S_ZOFF: u32 = 40;
const S_TMEM: u32 = 41;
const S_TILES: u32 = 42;
const S_FB: u32 = 74;
// Frame-buffer texture binding (`F_WORDS` words each, four).
const F_WORDS: u32 = 11;
const F_VALID: u32 = 0;
const F_TMEM: u32 = 1;
const F_LINE: u32 = 2;
const F_SIZE: u32 = 3;
const F_OFF: u32 = 4;
const F_WIDTH: u32 = 5;
const F_X0: u32 = 6;
const F_Y0: u32 = 7;
const F_W: u32 = 8;
const F_H: u32 = 9;
const F_LEN: u32 = 10;
// Dispatch header words: draw …
const H_TX0: u32 = 0;
const H_TY0: u32 = 1;
const H_RW: u32 = 2;
const H_N: u32 = 3;
const H_HW: u32 = 4;
const H_HR: u32 = 5;
const H_BINS: u32 = 6;
const H_TILES: u32 = 7;
const H_FRAME: u32 = 8;
// … seed / fill / copy.
const H_OFF: u32 = 0;
const H_COUNT: u32 = 1;
const H_BPP: u32 = 2;
const H_WIDTH: u32 = 3;
const H_SN: u32 = 4;
const H_FIRST: u32 = 5;
const H_ROWS: u32 = 6;
const H_MEM: u32 = 7;
const H_HID: u32 = 8;
const H_HAS_HID: u32 = 9;
const H_VALUE: u32 = 10;
const H_SRC: u32 = 11;
// … and the scan-out (`ScanSpec`).
const V_SLOT: u32 = 0;
const V_W: u32 = 1;
const V_H: u32 = 2;
const V_N: u32 = 3;
const V_X0: u32 = 4;
const V_Y0: u32 = 5;
const V_STEP: u32 = 6;
const V_HC: u32 = 7;
const V_HR: u32 = 8;
const V_RAW: u32 = 9;
const V_DITHER: u32 = 10;
const V_SIZE: u32 = 11;
const V_DED: u32 = 12;
const V_OW: u32 = 13;
const V_OH: u32 = 14;
const V_INTERLACED: u32 = 15;
const V_FIELD: u32 = 16;
const V_VSTART: u32 = 17;
const V_VEND: u32 = 18;
const V_VREF: u32 = 19;
const V_OUT: u32 = 20;
const V_RESAMPLE: u32 = 21;
const V_YOFF: u32 = 22;
const V_YSCALE: u32 = 23;
const V_HREF: u32 = 24;
const V_HSTART: u32 = 25;
const V_HEND: u32 = 26;
const V_XOFF: u32 = 27;
const V_XSCALE: u32 = 28;
const V_SRC: u32 = 29;
const V_GAMMA: u32 = 30;
/// Header words the uniform binding holds.
const HDR_WORDS: u64 = 32;
/// Bytes between dispatch headers (the dynamic uniform offset).
const HDR_STRIDE: u64 = 256;
/// Native pixels per bin tile side.
const TILE: u32 = 8;

/// The layout constants as WGSL.
fn prelude() -> String {
    let c: &[(&str, u32)] = &[
        ("P_WORDS", P_WORDS),
        ("P_KIND", P_KIND),
        ("P_STATE", P_STATE),
        ("P_YH", P_YH),
        ("P_YM", P_YM),
        ("P_YL", P_YL),
        ("P_XH", P_XH),
        ("P_XM", P_XM),
        ("P_XL", P_XL),
        ("P_DXH", P_DXH),
        ("P_DXM", P_DXM),
        ("P_DXL", P_DXL),
        ("P_BASE", P_BASE),
        ("P_DX", P_DX),
        ("P_DE", P_DE),
        ("P_DY", P_DY),
        ("P_CLAMP", P_CLAMP),
        ("R_X0", R_X0),
        ("R_XH", R_XH),
        ("FL_LFT", FL_LFT),
        ("FL_SHADE", FL_SHADE),
        ("FL_TEX", FL_TEX),
        ("FL_RECT", FL_RECT),
        ("FL_INT_ORIGIN", FL_INT_ORIGIN),
        ("FL_CLAMPED", FL_CLAMPED),
        ("FL_FLIP", FL_FLIP),
        ("S_WORDS", S_WORDS),
        ("S_MODES", S_MODES),
        ("S_COMBINE", S_COMBINE),
        ("S_USES", S_USES),
        ("S_PRIM", S_PRIM),
        ("S_ENV", S_ENV),
        ("S_BLEND", S_BLEND),
        ("S_FOG", S_FOG),
        ("S_FILL", S_FILL),
        ("S_PRIM_LOD_FRAC", S_PRIM_LOD_FRAC),
        ("S_PRIM_MIN_LEVEL", S_PRIM_MIN_LEVEL),
        ("S_PRIM_Z", S_PRIM_Z),
        ("S_PRIM_DZ", S_PRIM_DZ),
        ("S_KEY_WIDTH", S_KEY_WIDTH),
        ("S_KEY_CENTER", S_KEY_CENTER),
        ("S_KEY_SCALE", S_KEY_SCALE),
        ("S_K", S_K),
        ("S_CSIZE", S_CSIZE),
        ("S_HW", S_HW),
        ("S_HR", S_HR),
        ("S_SC", S_SC),
        ("S_N", S_N),
        ("S_COFF", S_COFF),
        ("S_ZOFF", S_ZOFF),
        ("S_TMEM", S_TMEM),
        ("S_TILES", S_TILES),
        ("S_FB", S_FB),
        ("F_WORDS", F_WORDS),
        ("F_VALID", F_VALID),
        ("F_TMEM", F_TMEM),
        ("F_LINE", F_LINE),
        ("F_SIZE", F_SIZE),
        ("F_OFF", F_OFF),
        ("F_WIDTH", F_WIDTH),
        ("F_X0", F_X0),
        ("F_Y0", F_Y0),
        ("F_W", F_W),
        ("F_H", F_H),
        ("F_LEN", F_LEN),
        ("H_TX0", H_TX0),
        ("H_TY0", H_TY0),
        ("H_RW", H_RW),
        ("H_N", H_N),
        ("H_HW", H_HW),
        ("H_HR", H_HR),
        ("H_BINS", H_BINS),
        ("H_TILES", H_TILES),
        ("H_FRAME", H_FRAME),
        ("H_OFF", H_OFF),
        ("H_COUNT", H_COUNT),
        ("H_BPP", H_BPP),
        ("H_WIDTH", H_WIDTH),
        ("H_SN", H_SN),
        ("H_FIRST", H_FIRST),
        ("H_ROWS", H_ROWS),
        ("H_MEM", H_MEM),
        ("H_HID", H_HID),
        ("H_HAS_HID", H_HAS_HID),
        ("H_VALUE", H_VALUE),
        ("H_SRC", H_SRC),
        ("V_SLOT", V_SLOT),
        ("V_W", V_W),
        ("V_H", V_H),
        ("V_N", V_N),
        ("V_X0", V_X0),
        ("V_Y0", V_Y0),
        ("V_STEP", V_STEP),
        ("V_HC", V_HC),
        ("V_HR", V_HR),
        ("V_RAW", V_RAW),
        ("V_DITHER", V_DITHER),
        ("V_SIZE", V_SIZE),
        ("V_DED", V_DED),
        ("V_OW", V_OW),
        ("V_OH", V_OH),
        ("V_INTERLACED", V_INTERLACED),
        ("V_FIELD", V_FIELD),
        ("V_VSTART", V_VSTART),
        ("V_VEND", V_VEND),
        ("V_VREF", V_VREF),
        ("V_OUT", V_OUT),
        ("V_RESAMPLE", V_RESAMPLE),
        ("V_YOFF", V_YOFF),
        ("V_YSCALE", V_YSCALE),
        ("V_HREF", V_HREF),
        ("V_HSTART", V_HSTART),
        ("V_HEND", V_HEND),
        ("V_XOFF", V_XOFF),
        ("V_XSCALE", V_XSCALE),
        ("V_SRC", V_SRC),
        ("V_GAMMA", V_GAMMA),
    ];

    let mut s = String::new();
    for (name, v) in c {
        s.push_str(&format!("const {name}: u32 = {v}u;\n"));
    }
    s
}

/// The WGSL program (constants + `rdp.wgsl`).
pub fn shader_source() -> String {
    prelude() + include_str!("rdp.wgsl")
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let mut f = std::pin::pin!(f);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// The kernels. Fixed: the program reads every state as data, so this is
/// the whole set, made once per process.
struct Kernels {
    bgl: wgpu::BindGroupLayout,
    draw: Arc<wgpu::ComputePipeline>,
    seed: Arc<wgpu::ComputePipeline>,
    fill: Arc<wgpu::ComputePipeline>,
    copy: Arc<wgpu::ComputePipeline>,
    vi_decode: Arc<wgpu::ComputePipeline>,
    vi_dedither: Arc<wgpu::ComputePipeline>,
    vi_resample: Arc<wgpu::ComputePipeline>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kern {
    Draw,
    Seed,
    Fill,
    Copy,
    ViDecode,
    ViDedither,
    ViResample,
}

impl Kern {
    const ALL: [Kern; 7] = [
        Kern::Draw,
        Kern::Seed,
        Kern::Fill,
        Kern::Copy,
        Kern::ViDecode,
        Kern::ViDedither,
        Kern::ViResample,
    ];

    fn entry(self) -> &'static str {
        match self {
            Kern::Draw => "draw",
            Kern::Seed => "seed",
            Kern::Fill => "fill",
            Kern::Copy => "copy",
            Kern::ViDecode => "vi_decode",
            Kern::ViDedither => "vi_dedither",
            Kern::ViResample => "vi_resample",
        }
    }
}

/// The kernels as keys of the shared compile machinery
/// (`hostgpu::Pipelines`): the set is fixed, so all of it is built at
/// once, in parallel, when the GPU opens.
impl crate::hostgpu::PipeKey for Kern {
    const FORMAT: u32 = 1;

    fn encode(&self, out: &mut Vec<u8>) {
        out.push(Kern::ALL.iter().position(|k| k == self).unwrap_or(0) as u8);
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        match bytes {
            [b] => Kern::ALL.get(*b as usize).copied(),
            _ => None,
        }
    }
}

/// Pipeline creation goes through here, with the persisted driver cache
/// (`hostgpu::DiskCache`) when there is one. Returns the kernels and the
/// time it took.
fn build_kernels(
    dev: &wgpu::Device,
    cache: Option<Arc<crate::hostgpu::DiskCache>>,
) -> (Kernels, std::time::Duration) {
    let t0 = std::time::Instant::now();
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("n64 rdp"),
        source: wgpu::ShaderSource::Wgsl(shader_source().into()),
    });
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("n64 rdp"),
        entries: &[
            storage(0, false),
            storage(1, true),
            storage(2, true),
            storage(3, true),
            storage(4, true),
            storage(5, true),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(HDR_WORDS * 4),
                },
                count: None,
            },
        ],
    });
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("n64 rdp"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    // All seven compile in parallel on the shared machinery's threads.
    let make = {
        let (dev, module, layout, cache) = (dev.clone(), module.clone(), layout.clone(), cache);
        move |k: &Kern| {
            Arc::new(
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(k.entry()),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(k.entry()),
                    compilation_options: Default::default(),
                    cache: cache.as_ref().map(|d| d.cache()),
                }),
            )
        }
    };
    let set = crate::hostgpu::Pipelines::new(
        crate::hostgpu::KeyLog::new(None, "n64-rdp"),
        crate::hostgpu::Options::default(),
        make,
    );
    set.prebuild(Kern::ALL, crate::hostgpu::Prio::Urgent);
    let mut got: Vec<Arc<wgpu::ComputePipeline>> = Kern::ALL
        .iter()
        .map(|k| set.wait(*k).expect("kernel built"))
        .collect();
    let mut take = || got.remove(0);
    let k = Kernels {
        draw: take(),
        seed: take(),
        fill: take(),
        copy: take(),
        vi_decode: take(),
        vi_dedither: take(),
        vi_resample: take(),
        bgl,
    };
    (k, t0.elapsed())
}

/// The device, queue and kernels (one per process).
pub struct Core {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    /// First uncaptured device error (the renderer is then unusable).
    error: Arc<Mutex<Option<String>>>,
    kern: Kernels,
    /// Largest heap (words) a binding may hold.
    max_words: u64,
    /// Time spent creating the shader module and pipelines.
    pub pipeline_time: std::time::Duration,
}

impl Core {
    fn new() -> Result<Core, String> {
        let shared = crate::present::host();
        let adapter = if let Some((a, ..)) = shared {
            a.clone()
        } else {
            let inst =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let adapter = block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
            .map_err(|e| format!("no GPU adapter: {e}"))?;
            adapter
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu
            && std::env::var_os("N64_GPU_ALLOW_CPU").is_none()
        {
            return Err(format!("only a software adapter ({})", info.name));
        }
        let limits = shared.map_or_else(|| adapter.limits(), |(_, d, _)| d.limits());
        let mut want = wgpu::Limits::default();
        want.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(1 << 30);
        want.max_buffer_size = limits.max_buffer_size.min(1 << 30);
        let cache_dir = CACHE_DIR.lock().unwrap_or_else(|p| p.into_inner()).clone().filter(|_| shared.is_none());
        let features = if cache_dir.is_some() {
            crate::hostgpu::DiskCache::feature(&adapter)
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = if let Some((_, d, q)) = shared {
            (d.clone(), q.clone())
        } else {
            block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("n64"),
                required_features: features,
                required_limits: want.clone(),
                ..Default::default()
            }))
            .map_err(|e| format!("GPU device: {e}"))?
        };
        let error: Arc<Mutex<Option<String>>> = Arc::default();
        let e2 = error.clone();
        if shared.is_none() {
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
                if g.is_none() {
                    *g = Some(e.to_string());
                }
            }));
        }
        let disk = cache_dir.and_then(|d| {
            std::fs::create_dir_all(&d).ok()?;
            crate::hostgpu::DiskCache::open(&device, &info, &d, "n64-rdp").map(Arc::new)
        });
        let (kern, pipeline_time) = build_kernels(&device, disk.clone());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(d) = &disk {
            let _ = d.save();
        }
        if let Some(e) = error.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            return Err(format!("GPU kernels: {e}"));
        }
        let max_words = (want.max_storage_buffer_binding_size as u64).min(want.max_buffer_size) / 4;
        Ok(Core {
            device,
            queue,
            name: format!("{} ({:?})", info.name, info.backend),
            error,
            kern,
            max_words,
            pipeline_time,
        })
    }

    fn failed(&self) -> bool {
        self.error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
    }
}

static CORE: OnceLock<Result<Arc<Core>, String>> = OnceLock::new();

/// Where the driver's compiled kernels are kept between runs (None: not
/// kept; `set_cache_dir`).
static CACHE_DIR: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

/// Keep the driver's compiled kernels in `dir` (a `wgpu::PipelineCache`
/// file, Vulkan only), so a new build of the front end does not compile
/// them from scratch. Call before the GPU opens (`warm_up`).
pub fn set_cache_dir(dir: Option<std::path::PathBuf>) {
    *CACHE_DIR.lock().unwrap_or_else(|p| p.into_inner()) = dir;
}

/// `N64_GPU_LOG=1`: per-field timings of the GPU drawing side on stderr.
fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("N64_GPU_LOG").is_some())
}

fn core() -> Result<Arc<Core>, String> {
    CORE.get_or_init(|| Core::new().map(Arc::new)).clone()
}

/// The GPU, for `Rdp::set_renderer`. `N64_GPU=off` behaves as a machine
/// without a usable adapter.
pub(crate) fn open() -> Result<Arc<Core>, String> {
    if std::env::var("N64_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("off")) {
        return Err("disabled by N64_GPU=off".into());
    }
    core()
}

pub(crate) fn adapter_name(c: &Core) -> String {
    c.name.clone()
}

/// Opens the GPU and builds the kernels (the whole pipeline set; the
/// first run of a new build pays the driver's cold shader cache): call
/// it on a background thread before the first `set_renderer(Gpu)` so the
/// game never waits. Returns the adapter name.
pub fn warm_up() -> Result<String, String> {
    core().map(|c| c.name.clone())
}

/// Time the kernels took to build (None: the GPU is not open).
pub fn pipeline_time() -> Option<std::time::Duration> {
    CORE.get()
        .and_then(|c| c.as_ref().ok())
        .map(|c| c.pipeline_time)
}

/// A shadow's place in the heap.
#[derive(Clone, Copy)]
struct GSlot {
    addr: u32,
    width: u32,
    size: u8,
    rows: u32,
    off: u32,
    words: u32,
}

/// A texture loaded from a shadowed frame buffer (`tex.rs::FbTex`).
#[derive(Clone, Copy)]
struct GFb {
    slot: u8,
    tmem: u16,
    line: u16,
    size: u8,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
}

/// The heap buffer and its allocation.
struct Heap {
    buf: wgpu::Buffer,
    alloc: Alloc,
}

/// First-fit allocation of heap words.
#[derive(Default)]
struct Alloc {
    words: u64,
    /// Allocated (offset, length), sorted.
    used: Vec<(u32, u32)>,
}

impl Alloc {
    fn alloc(&mut self, len: u32) -> Option<u32> {
        let mut at = 0u64;
        for (i, &(o, l)) in self.used.iter().enumerate() {
            if o as u64 - at >= len as u64 {
                self.used.insert(i, (at as u32, len));
                return Some(at as u32);
            }
            at = o as u64 + l as u64;
        }
        if self.words - at >= len as u64 {
            self.used.push((at as u32, len));
            return Some(at as u32);
        }
        None
    }

    fn free(&mut self, off: u32) {
        self.used.retain(|&(o, _)| o != off);
    }

    fn end(&self) -> u64 {
        self.used.last().map_or(0, |&(o, l)| o as u64 + l as u64)
    }
}

/// A run of primitives into one target, drawn by one dispatch.
#[derive(Default)]
struct Seg {
    cs: u8,
    zs: u8,
    /// Shadow width and rows (fine pixels) of the colour target.
    hw: u32,
    hr: u32,
    /// (primitive index, fine bounds x0 y0 x1 y1 inclusive).
    prims: Vec<(u32, [u32; 4])>,
    /// Slots drawn into / read as textures by the run.
    written: u32,
    reading: u32,
}

/// What a submit uploads and runs.
#[derive(Default)]
struct Rec {
    prims: Vec<i32>,
    states: Vec<u32>,
    tmem: Vec<u32>,
    bins: Vec<u32>,
    bytes: Vec<u32>,
    hdrs: Vec<u32>,
    ops: Vec<(Kern, u32, u32, u32)>,
    /// The last state block (its words) and its index.
    last_state: Option<(Vec<u32>, u32)>,
    /// Word offset of the current TMEM snapshot.
    tmem_at: Option<u32>,
    seg: Seg,
}

/// Upload buffers (grown as needed) and the bind group over them.
struct Bufs {
    prims: wgpu::Buffer,
    states: wgpu::Buffer,
    tmem: wgpu::Buffer,
    bins: wgpu::Buffer,
    bytes: wgpu::Buffer,
    hdrs: wgpu::Buffer,
    group: Option<wgpu::BindGroup>,
    /// Read-back buffer.
    back: Option<wgpu::Buffer>,
}

fn upload_buf(
    dev: &wgpu::Device,
    label: &str,
    bytes: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(256),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn as_bytes<T: Copy>(w: &[T]) -> &[u8] {
    // SAFETY: plain integers, no padding; any byte view of them is valid.
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, std::mem::size_of_val(w)) }
}

/// Counters (cumulative).
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuStats {
    pub submits: u64,
    pub dispatches: u64,
    pub prims: u64,
    pub state_blocks: u64,
    pub tmem_snapshots: u64,
    pub readback_bytes: u64,
    pub scans: u64,
    /// Time on the drawing thread: reading shadows back (GPU waits
    /// included), the CPU scan-out, recording + submitting the rest.
    pub read_ns: u64,
    pub scan_ns: u64,
    pub record_ns: u64,
}

/// The drawing side on the GPU (see the module notes).
pub struct GpuEngine {
    core: Arc<Core>,
    n: u32,
    shared: Arc<Shared>,
    /// Threads for the CPU scan-out of read-back shadows.
    pool: Option<Arc<Pool>>,
    /// Tile / TMEM / register state.
    r: Raster,
    tmem_dirty: bool,
    slots: [Option<GSlot>; SLOTS],
    /// Z for draws whose Z image has no shadow: (offset, words).
    scratch: Option<(u32, u32)>,
    /// The scan-out's buffers: (offset, words).
    vi_buf: Option<(u32, u32)>,
    display: crate::present::Pool,
    direct: Option<crate::present::Frame>,
    heap: Heap,
    fbs: [Option<GFb>; 4],
    rec: Rec,
    bufs: Bufs,
    frame: u32,
    /// A device error was seen: nothing more goes to the GPU.
    dead: bool,
    pub stats: GpuStats,
}

impl GpuEngine {
    pub(super) fn new(
        core: Arc<Core>,
        native: &Raster,
        n: u32,
        shared: Arc<Shared>,
        helpers: usize,
    ) -> GpuEngine {
        let dev = &core.device;
        let heap_words = (4u64 << 20).min(core.max_words);
        let heap = Heap {
            buf: dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("n64 heap"),
                size: heap_words * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            alloc: Alloc {
                words: heap_words,
                used: Vec::new(),
            },
        };
        let st = wgpu::BufferUsages::STORAGE;
        let bufs = Bufs {
            prims: upload_buf(dev, "n64 prims", 1 << 20, st),
            states: upload_buf(dev, "n64 states", 1 << 18, st),
            tmem: upload_buf(dev, "n64 tmem", 1 << 20, st),
            bins: upload_buf(dev, "n64 bins", 1 << 20, st),
            bytes: upload_buf(dev, "n64 bytes", 1 << 20, st),
            hdrs: upload_buf(dev, "n64 hdrs", 1 << 16, wgpu::BufferUsages::UNIFORM),
            group: None,
            back: None,
        };
        let mut r = native.clone_state();
        r.hi_n = n;
        GpuEngine {
            core,
            n,
            shared,
            // The scan-out runs on the GPU: helpers only for the CPU
            // fallback of a field the GPU can't scan (a few at most).
            pool: (helpers > 0).then(|| Arc::new(Pool::new(helpers.min(3)))),
            r,
            tmem_dirty: true,
            slots: [None; SLOTS],
            scratch: None,
            vi_buf: None,
            display: Default::default(),
            direct: None,
            heap,
            fbs: [None; 4],
            rec: Rec::default(),
            bufs,
            frame: 0,
            dead: false,
            stats: GpuStats::default(),
        }
    }

    fn check(&mut self) {
        if !self.dead && self.core.failed() {
            self.dead = true;
            self.shared.failed.store(true, Ordering::Relaxed);
        }
    }

    // ------------------------------------------------------- heap

    /// `len` heap words (the heap grows, submitting what is recorded
    /// first, when they don't fit). None: past the device's limit.
    fn alloc(&mut self, len: u32) -> Option<u32> {
        if let Some(o) = self.heap.alloc.alloc(len) {
            return Some(o);
        }
        let need = self.heap.alloc.end() + len as u64;
        let words = (self.heap.alloc.words * 2)
            .max(need.next_power_of_two())
            .min(self.core.max_words);
        if words < need {
            return None;
        }
        self.submit();
        let dev = &self.core.device;
        let buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("n64 heap"),
            size: words * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let keep = self.heap.alloc.end() * 4;
        if keep > 0 {
            enc.copy_buffer_to_buffer(&self.heap.buf, 0, &buf, 0, keep);
        }
        self.core.queue.submit([enc.finish()]);
        self.heap.buf = buf;
        self.heap.alloc.words = words;
        self.bufs.group = None;
        self.heap.alloc.alloc(len)
    }

    fn header(&mut self, words: &[(u32, u32)]) -> u32 {
        let i = (self.rec.hdrs.len() as u64 * 4 / HDR_STRIDE) as u32;
        let base = self.rec.hdrs.len();
        self.rec.hdrs.resize(base + (HDR_STRIDE / 4) as usize, 0);
        for &(k, v) in words {
            self.rec.hdrs[base + k as usize] = v;
        }
        i
    }

    fn fill_words(&mut self, off: u32, count: u32, value: u32) {
        if count == 0 {
            return;
        }
        let h = self.header(&[(H_OFF, off), (H_COUNT, count), (H_VALUE, value)]);
        self.rec.ops.push((Kern::Fill, h, count.div_ceil(64), 1));
    }

    fn copy_words(&mut self, src: u32, dst: u32, count: u32) {
        if count == 0 {
            return;
        }
        let h = self.header(&[(H_OFF, dst), (H_SRC, src), (H_COUNT, count)]);
        self.rec.ops.push((Kern::Copy, h, count.div_ceil(64), 1));
    }

    // ------------------------------------------------------ slots

    fn unbind_fb(&mut self, slot: usize) {
        for f in self.fbs.iter_mut() {
            if f.is_some_and(|f| f.slot as usize == slot) {
                *f = None;
            }
        }
    }

    pub(super) fn bind(&mut self, slot: usize, addr: u32, width: u32, sz: u8, rows: u32) {
        self.close_seg();
        self.unbind_fb(slot);
        let n = self.n;
        let words = |rows: u32| (width * n) as u64 * (rows * n) as u64;
        let want = words(rows);
        if want > u32::MAX as u64 {
            return;
        }
        let old = self.slots[slot];
        match old {
            Some(s) if s.addr == addr && s.width == width && s.size == sz => {
                if rows <= s.rows {
                    return;
                }
                // Grown: the old rows move along, the new ones start blank
                // (the interface seeds them).
                let Some(off) = self.alloc(want as u32) else {
                    return;
                };
                // `alloc` may have submitted: `s` stays valid (the heap
                // keeps its contents when it grows).
                self.copy_words(s.off, off, s.words);
                self.fill_words(off + s.words, want as u32 - s.words, 0);
                self.heap.alloc.free(s.off);
                self.slots[slot] = Some(GSlot {
                    rows,
                    off,
                    words: want as u32,
                    ..s
                });
            }
            _ => {
                if let Some(s) = old {
                    self.heap.alloc.free(s.off);
                    self.slots[slot] = None;
                }
                let Some(off) = self.alloc(want as u32) else {
                    return;
                };
                self.fill_words(off, want as u32, 0);
                self.slots[slot] = Some(GSlot {
                    addr,
                    width,
                    size: sz,
                    rows,
                    off,
                    words: want as u32,
                });
            }
        }
        let mut s = self.shared.slots[slot].lock().unwrap();
        s.addr = addr;
        s.width = width;
        s.size = sz;
        s.rows = rows;
        s.n = n;
        s.mem = Vec::new();
        s.hidden = Vec::new();
        s.words = Vec::new();
    }

    pub(super) fn drop_slot(&mut self, slot: usize) {
        self.close_seg();
        self.unbind_fb(slot);
        if let Some(s) = self.slots[slot].take() {
            self.heap.alloc.free(s.off);
        }
        *self.shared.slots[slot].lock().unwrap() = Default::default();
    }

    /// Native pixels from image byte `off` on into `slot`.
    pub(super) fn seed(&mut self, slot: usize, off: u32, mem: &[u8], hid: &[u8]) {
        let Some(s) = self.slots.get(slot).copied().flatten() else {
            return;
        };
        let b = bpp(s.size);
        if b == 0 || s.width == 0 {
            return;
        }
        let count = mem.len() as u32 / b;
        if count == 0 {
            return;
        }
        self.close_seg();
        let mem_at = self.push_bytes(mem);
        let has_hid = s.size == size::B16 && !hid.is_empty();
        let hid_at = if has_hid { self.push_bytes(hid) } else { 0 };
        let h = self.header(&[
            (H_OFF, s.off),
            (H_COUNT, count),
            (H_BPP, b),
            (H_WIDTH, s.width),
            (H_SN, self.n),
            (H_FIRST, off / b),
            (H_ROWS, s.rows),
            (H_MEM, mem_at),
            (H_HID, hid_at),
            (H_HAS_HID, has_hid as u32),
        ]);
        self.rec.ops.push((Kern::Seed, h, count.div_ceil(64), 1));
    }

    /// Bytes into the upload (whole words); their byte offset.
    fn push_bytes(&mut self, b: &[u8]) -> u32 {
        let at = self.rec.bytes.len() as u32 * 4;
        for c in b.chunks(4) {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            self.rec.bytes.push(u32::from_le_bytes(w));
        }
        at
    }

    // --------------------------------------------------- commands

    /// One command (state and loads on the raster, drawing recorded).
    pub(super) fn command(&mut self, cs: u8, zs: u8, cmd: &[u64], tex: Option<&Texels>) {
        if self.dead {
            return;
        }
        let id = (cmd[0] >> 56) as u8 & 0x3F;
        match id {
            0x08..=0x0F | 0x24 | 0x25 | 0x36 => self.draw(cs, zs, id, cmd),
            _ => {
                let mut none = Vram {
                    mem: &mut [],
                    hidden: &mut [],
                };
                self.r.execute_with(cmd, &mut none, tex);
                if matches!(id, 0x30 | 0x33 | 0x34) {
                    self.tmem_dirty = true;
                    self.bind_fb(cmd[0], cs);
                }
            }
        }
    }

    /// `hires::bind_fb` for the GPU's slots.
    fn bind_fb(&mut self, w0: u64, slot: u8) {
        let tile = self.r.tiles[(w0 >> 24) as usize & 7];
        let id = (w0 >> 56) as u8 & 0x3F;
        let start = tile.tmem as u32;
        let words = if id == 0x34 {
            tile.line as u32 * (((tile.th >> 2) as u32).saturating_sub((tile.tl >> 2) as u32) + 1)
        } else {
            512
        };
        for b in self.fbs.iter_mut() {
            if let Some(f) = b {
                let (lo, hi) = (f.tmem as u32, f.tmem as u32 + f.line as u32 * f.h);
                if lo < start + words.max(1) && start < hi.max(lo + 1) {
                    *b = None;
                }
            }
        }
        let Some(v) = self.slots.get(slot as usize).copied().flatten() else {
            return;
        };
        let img = self.r.tex_image;
        let b = bpp(v.size);
        if id != 0x34 || img.size != v.size || img.width != v.width || b == 0 {
            return;
        }
        let (s0, t0) = ((tile.sl >> 2) as u32, (tile.tl >> 2) as u32);
        let (s1, t1) = ((tile.sh >> 2) as u32, (tile.th >> 2) as u32);
        if s1 < s0 || t1 < t0 {
            return;
        }
        let off = (img.addr & 0x7F_FFFF).wrapping_sub(v.addr) / b;
        let (ox, oy) = (off % v.width, off / v.width);
        let fb = GFb {
            slot,
            tmem: tile.tmem,
            line: tile.line,
            size: v.size,
            x0: ox + s0,
            y0: oy + t0,
            w: s1 - s0 + 1,
            h: t1 - t0 + 1,
        };
        if fb.y0 + fb.h > v.rows {
            return;
        }
        if let Some(b) = self.fbs.iter_mut().find(|b| b.is_none()) {
            *b = Some(fb);
        } else {
            self.fbs[0] = Some(fb);
        }
    }

    /// Scratch Z of at least `words` (far plane, full delta Z).
    fn scratch_for(&mut self, words: u32) -> Option<u32> {
        if let Some((o, l)) = self.scratch
            && l >= words
        {
            return Some(o);
        }
        if let Some((o, _)) = self.scratch.take() {
            self.heap.alloc.free(o);
        }
        let o = self.alloc(words)?;
        self.fill_words(o, words, 0x3_FFFF);
        self.scratch = Some((o, words));
        Some(o)
    }

    /// The state block for a draw into `c` (hw x hr fine pixels, Z at
    /// `zoff`); its index.
    fn state(&mut self, c: &GSlot, hr: u32, zoff: u32) -> u32 {
        if self.tmem_dirty || self.rec.tmem_at.is_none() {
            let at = self.rec.tmem.len() as u32;
            for w in self.r.tmem.bytes.chunks_exact(4) {
                self.rec
                    .tmem
                    .push(u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
            }
            self.rec.tmem_at = Some(at);
            self.tmem_dirty = false;
            self.stats.tmem_snapshots += 1;
        }
        let r = &self.r;
        let n = self.n;
        let hw = c.width * n;
        let mut s = vec![0u32; S_WORDS as usize];
        let mut put = |i: u32, v: u32| s[i as usize] = v;
        put(S_MODES, r.modes.raw as u32);
        put(S_MODES + 1, (r.modes.raw >> 32) as u32);
        put(S_COMBINE, r.combine.raw as u32);
        put(S_COMBINE + 1, (r.combine.raw >> 32) as u32);
        let u = r.combine.uses;
        put(
            S_USES,
            u[0] as u32 | (u[1] as u32) << 1 | (u[2] as u32) << 2,
        );
        put(S_PRIM, r.prim.to_word());
        put(S_ENV, r.env.to_word());
        put(S_BLEND, r.blend.to_word());
        put(S_FOG, r.fog.to_word());
        put(S_FILL, r.fill);
        put(S_PRIM_LOD_FRAC, r.prim_lod_frac as u32);
        put(S_PRIM_MIN_LEVEL, r.prim_min_level as u32);
        put(S_PRIM_Z, r.prim_z as u32);
        put(S_PRIM_DZ, r.prim_dz as u32);
        for i in 0..3 {
            put(S_KEY_WIDTH + i, r.key.width[i as usize] as u32);
            put(S_KEY_CENTER + i, r.key.center[i as usize] as u32);
            put(S_KEY_SCALE + i, r.key.scale[i as usize] as u32);
        }
        for i in 0..6 {
            put(S_K + i, r.k[i as usize] as u32);
        }
        put(S_CSIZE, r.color_image.size as u32);
        put(S_HW, hw);
        put(S_HR, hr);
        let sc = r.scissor;
        let ni = n as i32;
        put(S_SC, (sc.xh * ni) as u32);
        put(S_SC + 1, (sc.yh * ni) as u32);
        put(S_SC + 2, (sc.xl * ni).min(hw as i32 * 4) as u32);
        put(S_SC + 3, (sc.yl * ni).min(hr as i32 * 4) as u32);
        put(S_SC + 4, sc.field as u32);
        put(S_SC + 5, sc.odd as u32);
        put(S_N, n);
        put(S_COFF, c.off);
        put(S_ZOFF, zoff);
        put(S_TMEM, self.rec.tmem_at.unwrap_or(0));
        for (i, t) in r.tiles.iter().enumerate() {
            let b = S_TILES + i as u32 * 4;
            put(
                b,
                t.fmt as u32
                    | (t.size as u32) << 3
                    | (t.line as u32) << 5
                    | (t.tmem as u32) << 14
                    | (t.palette as u32) << 23
                    | (t.ct as u32) << 27
                    | (t.mt as u32) << 28
                    | (t.cs as u32) << 29
                    | (t.ms as u32) << 30,
            );
            put(
                b + 1,
                t.mask_t as u32
                    | (t.shift_t as u32) << 4
                    | (t.mask_s as u32) << 8
                    | (t.shift_s as u32) << 12,
            );
            put(b + 2, t.sl as u32 | (t.tl as u32) << 16);
            put(b + 3, t.sh as u32 | (t.th as u32) << 16);
        }
        for (k, f) in self.fbs.iter().enumerate() {
            let Some(f) = f else {
                continue;
            };
            let Some(v) = self.slots[f.slot as usize] else {
                continue;
            };
            let b = S_FB + k as u32 * F_WORDS;
            put(b + F_VALID, 1);
            put(b + F_TMEM, f.tmem as u32);
            put(b + F_LINE, f.line as u32);
            put(b + F_SIZE, f.size as u32);
            put(b + F_OFF, v.off);
            put(b + F_WIDTH, v.width);
            put(b + F_X0, f.x0);
            put(b + F_Y0, f.y0);
            put(b + F_W, f.w);
            put(b + F_H, f.h);
            put(b + F_LEN, v.words);
        }
        if let Some((last, i)) = &self.rec.last_state
            && *last == s
        {
            return *i;
        }
        let i = (self.rec.states.len() / S_WORDS as usize) as u32;
        self.rec.states.extend_from_slice(&s);
        self.rec.last_state = Some((s, i));
        self.stats.state_blocks += 1;
        i
    }

    /// Slots the bound frame-buffer textures read.
    fn fb_reads(&self) -> u32 {
        self.fbs
            .iter()
            .flatten()
            .fold(0, |m, f| m | 1u32 << (f.slot as u32 % 32))
    }

    /// A drawing command into colour shadow `cs`, Z shadow `zs`
    /// (`hires::draw`).
    fn draw(&mut self, cs: u8, zs: u8, id: u8, cmd: &[u64]) {
        let Some(c) = self.slots.get(cs as usize).copied().flatten() else {
            return;
        };
        let n = self.n;
        let ni = n as i32;
        let hw = c.width * n;
        let mut hr = c.rows * n;
        let m = self.r.modes;
        let uses_z =
            (m.cycle == cycle::ONE || m.cycle == cycle::TWO) && (m.z_compare || m.z_update);
        let z = if zs != cs {
            self.slots
                .get(zs as usize)
                .copied()
                .flatten()
                .filter(|z| uses_z && z.width == c.width && z.size == size::B16)
        } else {
            None
        };
        if let Some(z) = z {
            hr = hr.min(z.rows * n);
        }
        let zoff = match z {
            Some(z) => z.off,
            None if uses_z => match self.scratch_for(hw * hr) {
                Some(o) => o,
                None => return,
            },
            None => 0,
        };
        // `scratch_for` may have grown the heap (the slots keep their
        // offsets) and submitted.
        let zslot = if z.is_some() { zs } else { NONE };
        let w0 = cmd[0];
        let bounds = self.r.inclusive_bounds(
            (w0 >> 12) as i32 & 0xFFF,
            w0 as i32 & 0xFFF,
            (w0 >> 44) as i32 & 0xFFF,
            (w0 >> 32) as i32 & 0xFFF,
        );
        let lim = (hw as i32 - 1, hr as i32 - 1);
        let fine = |b: (i32, i32, i32, i32)| {
            let (x0, x1, y0, y1) = b;
            [
                x0 * ni,
                y0 * ni,
                ((x1 + 1) * ni - 1).min(lim.0),
                ((y1 + 1) * ni - 1).min(lim.1),
            ]
        };
        let state = self.state(&c, hr, zoff);
        let rect =
            |kind: u32, flags: u32, extra: &[i32]| -> Option<([i32; P_WORDS as usize], [i32; 4])> {
                let b = fine(bounds?);
                let mut p = [0i32; P_WORDS as usize];
                p[P_KIND as usize] = (kind | flags << 8) as i32;
                p[P_STATE as usize] = state as i32;
                p[R_X0 as usize] = b[0];
                p[R_X0 as usize + 1] = b[2];
                p[R_X0 as usize + 2] = b[1];
                p[R_X0 as usize + 3] = b[3];
                p[R_XH as usize..R_XH as usize + extra.len()].copy_from_slice(extra);
                Some((p, b))
            };
        let walk = |w: &Walk, kind: u32| {
            let w = scale_walk(w, ni);
            let p = walk_record(&w, kind, state);
            let b = walk_bounds(&w, &self.r.scissor, ni, hw as i32, hr as i32);
            b.map(|b| (p, b))
        };
        let prim = match id {
            0x08..=0x0F => match m.cycle {
                cycle::COPY => None,
                cycle::FILL => walk(&Raster::triangle_walk(id, cmd), K_WALK_FILL),
                _ => walk(&Raster::triangle_walk(id, cmd), K_WALK),
            },
            0x24 | 0x25 => match m.cycle {
                cycle::COPY => {
                    let [xh, yh, _, _, tile, s, t, dsdx, dtdy] = Raster::tex_rect_fields(cmd);
                    let flags = if id == 0x25 { FL_FLIP } else { 0 };
                    rect(K_COPY, flags, &[xh, yh, s, t, dsdx, dtdy, tile])
                }
                cycle::FILL => rect(K_FILL, 0, &[]),
                _ => {
                    let mut w = Raster::tex_rect_walk(cmd, id == 0x25);
                    w.clamped = true;
                    w.clamp_st = rect_st_range(cmd, id == 0x25);
                    walk(&w, K_WALK)
                }
            },
            _ => match m.cycle {
                cycle::FILL | cycle::COPY => rect(K_FILL, 0, &[]),
                _ => walk(&Raster::fill_rect_walk(cmd[0]), K_WALK),
            },
        };
        let Some((p, b)) = prim else {
            return;
        };
        // Clip to the target.
        let b = [b[0].max(0), b[1].max(0), b[2].min(lim.0), b[3].min(lim.1)];
        if b[0] > b[2] || b[1] > b[3] {
            return;
        }
        let reads = self.fb_reads();
        let wr = 1u32 << (cs as u32 % 32)
            | if zslot != NONE {
                1u32 << (zslot as u32 % 32)
            } else {
                0
            };
        let seg = &self.rec.seg;
        if !seg.prims.is_empty()
            && (seg.cs != cs
                || seg.zs != zslot
                || seg.hw != hw
                || seg.hr != c.rows * n
                || reads & seg.written != 0
                || wr & seg.reading != 0)
        {
            self.close_seg();
        }
        let seg = &mut self.rec.seg;
        if seg.prims.is_empty() {
            seg.cs = cs;
            seg.zs = zslot;
            seg.hw = hw;
            seg.hr = c.rows * n;
            seg.written = 0;
            seg.reading = 0;
        }
        seg.written |= wr;
        seg.reading |= reads;
        let idx = (self.rec.prims.len() / P_WORDS as usize) as u32;
        self.rec.prims.extend_from_slice(&p);
        seg.prims
            .push((idx, [b[0] as u32, b[1] as u32, b[2] as u32, b[3] as u32]));
        self.stats.prims += 1;
    }

    /// Bin the open run per native tile and record its dispatch.
    fn close_seg(&mut self) {
        let seg = std::mem::take(&mut self.rec.seg);
        if seg.prims.is_empty() {
            return;
        }
        let t = TILE * self.n;
        let (mut tx0, mut ty0, mut tx1, mut ty1) = (u32::MAX, u32::MAX, 0, 0);
        for (_, b) in &seg.prims {
            tx0 = tx0.min(b[0] / t);
            ty0 = ty0.min(b[1] / t);
            tx1 = tx1.max(b[2] / t);
            ty1 = ty1.max(b[3] / t);
        }
        let (rw, rh) = (tx1 - tx0 + 1, ty1 - ty0 + 1);
        let tiles = (rw * rh) as usize;
        let mut count = vec![0u32; tiles + 1];
        for (_, b) in &seg.prims {
            for ty in b[1] / t..=b[3] / t {
                for tx in b[0] / t..=b[2] / t {
                    count[((ty - ty0) * rw + tx - tx0) as usize + 1] += 1;
                }
            }
        }
        for i in 0..tiles {
            count[i + 1] += count[i];
        }
        let base = self.rec.bins.len();
        self.rec.bins.extend_from_slice(&count);
        let list = self.rec.bins.len();
        self.rec.bins.resize(list + count[tiles] as usize, 0);
        let mut at = count;
        for (p, b) in &seg.prims {
            for ty in b[1] / t..=b[3] / t {
                for tx in b[0] / t..=b[2] / t {
                    let k = ((ty - ty0) * rw + tx - tx0) as usize;
                    self.rec.bins[list + at[k] as usize] = *p;
                    at[k] += 1;
                }
            }
        }
        let h = self.header(&[
            (H_TX0, tx0),
            (H_TY0, ty0),
            (H_RW, rw),
            (H_N, self.n),
            (H_HW, seg.hw),
            (H_HR, seg.hr),
            (H_BINS, base as u32),
            (H_TILES, tiles as u32),
            (H_FRAME, self.frame),
        ]);
        self.rec.ops.push((Kern::Draw, h, rw * self.n, rh * self.n));
        // Keep the vector's allocation for the next run.
        let mut prims = seg.prims;
        prims.clear();
        self.rec.seg.prims = prims;
    }

    // ---------------------------------------------------- submits

    fn ensure(
        dev: &wgpu::Device,
        buf: &mut wgpu::Buffer,
        bytes: u64,
        group: &mut Option<wgpu::BindGroup>,
    ) {
        if buf.size() >= bytes {
            return;
        }
        let usage = buf.usage();
        let label = "n64 upload";
        *buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.next_power_of_two(),
            usage,
            mapped_at_creation: false,
        });
        *group = None;
    }

    /// Send everything recorded to the GPU.
    fn submit(&mut self) {
        self.close_seg();
        if self.rec.ops.is_empty() {
            self.reset_rec();
            return;
        }
        if self.dead {
            self.rec.ops.clear();
            self.reset_rec();
            return;
        }
        let dev = &self.core.device;
        let q = &self.core.queue;
        let b = &mut self.bufs;
        let rec = &self.rec;
        Self::ensure(
            dev,
            &mut b.prims,
            as_bytes(&rec.prims).len() as u64,
            &mut b.group,
        );
        Self::ensure(
            dev,
            &mut b.states,
            as_bytes(&rec.states).len() as u64,
            &mut b.group,
        );
        Self::ensure(
            dev,
            &mut b.tmem,
            as_bytes(&rec.tmem).len() as u64,
            &mut b.group,
        );
        Self::ensure(
            dev,
            &mut b.bins,
            as_bytes(&rec.bins).len() as u64,
            &mut b.group,
        );
        Self::ensure(
            dev,
            &mut b.bytes,
            as_bytes(&rec.bytes).len() as u64,
            &mut b.group,
        );
        Self::ensure(
            dev,
            &mut b.hdrs,
            as_bytes(&rec.hdrs).len() as u64,
            &mut b.group,
        );
        for (buf, data) in [
            (&b.prims, as_bytes(&rec.prims)),
            (&b.states, as_bytes(&rec.states)),
            (&b.tmem, as_bytes(&rec.tmem)),
            (&b.bins, as_bytes(&rec.bins)),
            (&b.bytes, as_bytes(&rec.bytes)),
            (&b.hdrs, as_bytes(&rec.hdrs)),
        ] {
            if !data.is_empty() {
                q.write_buffer(buf, 0, data);
            }
        }
        if b.group.is_none() {
            fn whole(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                }
            }
            b.group = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("n64 rdp"),
                layout: &self.core.kern.bgl,
                entries: &[
                    whole(0, &self.heap.buf),
                    whole(1, &b.prims),
                    whole(2, &b.states),
                    whole(3, &b.tmem),
                    whole(4, &b.bins),
                    whole(5, &b.bytes),
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &b.hdrs,
                            offset: 0,
                            size: std::num::NonZeroU64::new(HDR_WORDS * 4),
                        }),
                    },
                ],
            }));
        }
        let group = b.group.as_ref().unwrap();
        let k = &self.core.kern;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for &(kern, h, x, y) in &rec.ops {
            // A pass per dispatch: each sees everything before it.
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(match kern {
                Kern::Draw => &k.draw,
                Kern::Seed => &k.seed,
                Kern::Fill => &k.fill,
                Kern::Copy => &k.copy,
                Kern::ViDecode => &k.vi_decode,
                Kern::ViDedither => &k.vi_dedither,
                Kern::ViResample => &k.vi_resample,
            });
            pass.set_bind_group(0, group, &[(h as u64 * HDR_STRIDE) as u32]);
            pass.dispatch_workgroups(x.max(1), y.max(1), 1);
        }
        q.submit([enc.finish()]);
        self.stats.submits += 1;
        self.stats.dispatches += rec.ops.len() as u64;
        self.frame = self.frame.wrapping_add(1);
        self.reset_rec();
        self.check();
    }

    fn reset_rec(&mut self) {
        let r = &mut self.rec;
        r.prims.clear();
        r.states.clear();
        r.tmem.clear();
        r.bins.clear();
        r.bytes.clear();
        r.hdrs.clear();
        r.ops.clear();
        r.last_state = None;
        r.tmem_at = None;
    }

    /// `dst.len()` heap words from `off` (submits and waits for the GPU).
    fn fetch(&mut self, off: u32, dst: &mut [u32]) {
        self.submit();
        if self.dead || dst.is_empty() {
            return;
        }
        let bytes = dst.len() as u64 * 4;
        let dev = &self.core.device;
        if self.bufs.back.as_ref().is_none_or(|b| b.size() < bytes) {
            self.bufs.back = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("n64 read-back"),
                size: bytes.next_power_of_two(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let back = self.bufs.back.as_ref().unwrap();
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&self.heap.buf, off as u64 * 4, back, 0, bytes);
        self.core.queue.submit([enc.finish()]);
        let slice = back.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(data) = slice.get_mapped_range() {
            // SAFETY: `dst` holds exactly `bytes` bytes; u32 accepts any
            // bit pattern.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    dst.as_mut_ptr() as *mut u8,
                    bytes as usize,
                );
            }
        }
        back.unmap();
        self.stats.readback_bytes += bytes;
        self.check();
    }

    /// Heap words for the scan-out's buffers (decoded, de-dithered,
    /// picture).
    fn vi_area(&mut self, words: u64) -> Option<u32> {
        if words > u32::MAX as u64 {
            return None;
        }
        if let Some((o, l)) = self.vi_buf
            && l as u64 >= words
        {
            return Some(o);
        }
        if let Some((o, _)) = self.vi_buf.take() {
            self.heap.alloc.free(o);
        }
        let o = self.alloc(words as u32)?;
        self.vi_buf = Some((o, words as u32));
        Some(o)
    }

    /// Run `job` on the shadow `view` names, in queue order; it scans out
    /// on the GPU (`HiScan`).
    pub(super) fn scan(&mut self, view: &View, job: ScanJob) {
        let t0 = std::time::Instant::now();
        let pool = self.pool.clone();
        job(view, pool.as_ref(), Some(self));
        self.stats.scan_ns += t0.elapsed().as_nanos() as u64;
        self.stats.scans += 1;
        if log_on() && self.stats.scans % 300 == 0 {
            let s = &self.stats;
            let k = s.scans as f64 * 1e6;
            eprintln!(
                "n64 gpu: per field scan-out {:.2} ms (read-back {:.2}), record {:.2} ms; {:.0} prims, {:.0} dispatches, {:.0} states, {:.0} tmem, {:.1} MB back",
                s.scan_ns as f64 / k,
                s.read_ns as f64 / k,
                s.record_ns as f64 / k,
                s.prims as f64 / s.scans as f64,
                s.dispatches as f64 / s.scans as f64,
                s.state_blocks as f64 / s.scans as f64,
                s.tmem_snapshots as f64 / s.scans as f64,
                s.readback_bytes as f64 / s.scans as f64 / 1e6,
            );
        }
    }

    /// Run the entries of queued batches, in order (`hires::Engine`).
    pub(super) fn run_batches(&mut self, batches: &[Vec<u64>]) {
        let t0 = std::time::Instant::now();
        let scan0 = self.stats.scan_ns;
        for batch in batches {
            let mut i = 0;
            while i < batch.len() {
                let w0 = batch[i];
                let slot = (w0 & 0xFF) as usize;
                match w0 >> 56 {
                    entry::CMD => {
                        let len = (w0 >> 16 & 0xFFFF_FFFF) as usize;
                        let (cs, zs) = ((w0 >> 8) as u8, w0 as u8);
                        let words = &batch[i + 1..i + 1 + len];
                        let id = (words[0] >> 56) as u8 & 0x3F;
                        if super::worker::is_load(id) {
                            let head = words[1];
                            let bytes_len = head as u32 as usize;
                            let data = &words[2..2 + bytes_len.div_ceil(8)];
                            // SAFETY: plain u64s viewed as their bytes.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes_len)
                            };
                            let t = Texels {
                                mem: bytes,
                                base: (head >> 32) as u32,
                            };
                            self.command(cs, zs, &words[..1], Some(&t));
                        } else {
                            self.command(cs, zs, words, None);
                        }
                        i += 1 + len;
                    }
                    entry::SEED => {
                        let off = batch[i + 1] as u32;
                        let (ml, hl) =
                            ((batch[i + 2] >> 32) as usize, batch[i + 2] as u32 as usize);
                        let (mw, hwds) = (ml.div_ceil(8), hl.div_ceil(8));
                        let words = &batch[i + 3..i + 3 + mw + hwds];
                        // SAFETY: plain u64s viewed as their bytes.
                        let (mem, hid) = unsafe {
                            (
                                std::slice::from_raw_parts(words.as_ptr() as *const u8, ml),
                                std::slice::from_raw_parts(words[mw..].as_ptr() as *const u8, hl),
                            )
                        };
                        self.seed(slot, off, mem, hid);
                        i += 3 + mw + hwds;
                    }
                    entry::SCAN => {
                        let (x0, y0) = ((batch[i + 1] >> 32) as u32, batch[i + 1] as u32);
                        let job = self.shared.scans.lock().unwrap().pop_front();
                        if let Some(job) = job {
                            let view = View {
                                shared: self.shared.clone(),
                                slot,
                                x0,
                                y0,
                                step: (w0 >> 8) as u32 & 0xFF,
                            };
                            self.scan(&view, job);
                        }
                        i += 2;
                    }
                    entry::BIND => {
                        let (addr, width) = ((batch[i + 1] >> 32) as u32, batch[i + 1] as u32);
                        self.bind(slot, addr, width, (w0 >> 8) as u8, batch[i + 2] as u32);
                        i += 3;
                    }
                    _ => {
                        self.drop_slot(slot);
                        i += 1;
                    }
                }
            }
        }
        // Get the GPU going on what is recorded.
        self.submit();
        let scans = self.stats.scan_ns - scan0;
        self.stats.record_ns += (t0.elapsed().as_nanos() as u64).saturating_sub(scans);
    }
}

impl HiScan for GpuEngine {
    fn take_direct(&mut self) -> Option<crate::present::Frame> {
        self.direct.take()
    }

    fn scan(&mut self, view: &View, spec: &ScanSpec, out: &mut Vec<u32>) -> bool {
        let t0 = std::time::Instant::now();
        let Some(s) = self.slots.get(view.slot).copied().flatten() else {
            return false;
        };
        if self.dead || spec.n != self.n {
            return false;
        }
        let area = spec.hc as u64 * spec.hr as u64;
        let pic = spec.ow as u64 * spec.oh as u64;
        let Some(base) = self.vi_area(2 * area + pic) else {
            return false;
        };
        self.close_seg();
        let (raw, ded, pic_at) = (base, base + area as u32, base + 2 * area as u32);
        let h = self.header(&[
            (V_SLOT, s.off),
            (V_W, s.width * self.n),
            (V_H, s.rows * self.n),
            (V_N, self.n),
            (V_X0, view.x0 * self.n),
            (V_Y0, view.y0),
            (V_STEP, view.step.max(1)),
            (V_HC, spec.hc),
            (V_HR, spec.hr),
            (V_RAW, raw),
            (V_DITHER, spec.dither as u32),
            (V_SIZE, s.size as u32),
            (V_DED, ded),
            (V_OW, spec.ow),
            (V_OH, spec.oh),
            (V_INTERLACED, spec.interlaced as u32),
            (V_FIELD, spec.field),
            (V_VSTART, spec.v_start as u32),
            (V_VEND, spec.v_end as u32),
            (V_VREF, spec.v_ref as u32),
            (V_OUT, pic_at),
            (V_RESAMPLE, spec.resample as u32),
            (V_YOFF, spec.y_off as u32),
            (V_YSCALE, spec.y_scale as u32),
            (V_HREF, spec.h_ref as u32),
            (V_HSTART, spec.h_start as u32),
            (V_HEND, spec.h_end as u32),
            (V_XOFF, spec.x_off as u32),
            (V_XSCALE, spec.x_scale as u32),
            (V_SRC, if spec.dither { ded } else { raw }),
            (V_GAMMA, spec.gamma as u32),
        ]);
        let (gx, gy) = (spec.hc.div_ceil(8), spec.hr.div_ceil(8));
        self.rec.ops.push((Kern::ViDecode, h, gx, gy));
        if spec.dither {
            self.rec.ops.push((Kern::ViDedither, h, gx, gy));
        }
        self.rec.ops.push((
            Kern::ViResample,
            h,
            spec.ow.div_ceil(8),
            spec.oh.div_ceil(8),
        ));
        if !spec.interlaced && crate::present::host().is_some() {
            self.submit();
            if self.dead {
                return false;
            }
            let mut enc = self.core.device.create_command_encoder(&Default::default());
            self.direct = self.display.copy(&mut enc, &self.heap.buf, pic_at as u64 * 4, pic * 4);
            if self.direct.is_some() {
                self.core.queue.submit([enc.finish()]);
                return true;
            }
        }
        out.resize(pic as usize, 0);
        let t1 = std::time::Instant::now();
        self.fetch(pic_at, out);
        self.stats.read_ns += t1.elapsed().as_nanos() as u64;
        let _ = t0;
        !self.dead
    }

    fn read_back(&mut self, view: &View) {
        let Some(s) = self.slots.get(view.slot).copied().flatten() else {
            return;
        };
        let mut words = std::mem::take(&mut self.shared.slots[view.slot].lock().unwrap().words);
        words.resize(s.words as usize, 0);
        self.fetch(s.off, &mut words);
        self.shared.slots[view.slot].lock().unwrap().words = words;
    }
}

/// The primitive record of a (scaled) walk.
fn walk_record(w: &Walk, kind: u32, state: u32) -> [i32; P_WORDS as usize] {
    let mut p = [0i32; P_WORDS as usize];
    let flags = (w.lft as u32) * FL_LFT
        | (w.shade as u32) * FL_SHADE
        | (w.tex as u32) * FL_TEX
        | (w.rect as u32) * FL_RECT
        | (w.int_origin as u32) * FL_INT_ORIGIN
        | (w.clamped as u32) * FL_CLAMPED;
    p[P_KIND as usize] =
        (kind | flags << 8 | ((w.levels as u32) & 7) << 16 | ((w.tile as u32) & 7) << 20) as i32;
    p[P_STATE as usize] = state as i32;
    let f = [
        w.yh, w.ym, w.yl, w.xh, w.xm, w.xl, w.dxhdy, w.dxmdy, w.dxldy,
    ];
    p[P_YH as usize..P_YH as usize + 9].copy_from_slice(&f);
    let lanes = |a: &super::walk::Attr| [a.r, a.g, a.b, a.a, a.s, a.t, a.w, a.z];
    p[P_BASE as usize..P_BASE as usize + 8].copy_from_slice(&lanes(&w.base));
    p[P_DX as usize..P_DX as usize + 8].copy_from_slice(&lanes(&w.dx));
    p[P_DE as usize..P_DE as usize + 8].copy_from_slice(&lanes(&w.de));
    p[P_DY as usize..P_DY as usize + 8].copy_from_slice(&lanes(&w.dy));
    p[P_CLAMP as usize..P_CLAMP as usize + 4].copy_from_slice(&w.clamp_st);
    p
}

/// Fine pixel bounds (x0, y0, x1, y1 inclusive, a pixel of margin) of a
/// scaled walk under the native scissor `sc` scaled by `n`; None: empty.
fn walk_bounds(w: &Walk, sc: &super::state::Scissor, n: i32, hw: i32, hr: i32) -> Option<[i32; 4]> {
    let (syh, syl) = (sc.yh * n, (sc.yl * n).min(hr * 4));
    let (sxh, sxl) = (sc.xh * n, (sc.xl * n).min(hw * 4));
    let y_lo = w.yh.max(syh);
    let y_hi = w.yl.min(syl);
    if y_lo >= y_hi {
        return None;
    }
    let ystart = (w.yh & !3) as i64;
    let major = |ys: i64| w.xh as i64 + ((w.dxhdy as i64 * (ys - ystart)) >> 2);
    let minor = |ys: i64| {
        if ys < w.ym as i64 {
            w.xm as i64 + ((w.dxmdy as i64 * (ys - ystart)) >> 2)
        } else {
            w.xl as i64 + ((w.dxldy as i64 * (ys - w.ym as i64)) >> 2)
        }
    };
    let (lo, hi) = (y_lo as i64, y_hi as i64 - 1);
    let mut xs = [lo, hi, w.ym as i64 - 1, w.ym as i64]
        .into_iter()
        .map(|y| y.clamp(lo, hi))
        .flat_map(|y| [major(y), minor(y)]);
    let first = xs.next()?;
    let (mut mn, mut mx) = (first, first);
    for x in xs {
        mn = mn.min(x);
        mx = mx.max(x);
    }
    let (cl, cr) = ((sxh as i64) << 14, (sxl as i64) << 14);
    let (mn, mx) = (mn.max(cl), mx.min(cr));
    if mn > mx {
        return None;
    }
    Some([
        ((mn >> 16) - 1).max(0) as i32,
        y_lo >> 2,
        ((mx >> 16) + 1).min(i32::MAX as i64) as i32,
        (y_hi - 1) >> 2,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The program builds (naga validates it) without a device.
    #[test]
    fn shader_parses_and_validates() {
        let src = shader_source();
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
            panic!("{}", e.emit_to_string(&src));
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn heap_first_fit_reuses_gaps() {
        let mut h = Alloc {
            words: 100,
            used: Vec::new(),
        };
        assert_eq!(h.alloc(40), Some(0));
        assert_eq!(h.alloc(40), Some(40));
        assert_eq!(h.alloc(40), None);
        h.free(0);
        assert_eq!(h.alloc(30), Some(0));
        assert_eq!(h.alloc(20), Some(80));
        assert_eq!(h.end(), 100);
    }
}
