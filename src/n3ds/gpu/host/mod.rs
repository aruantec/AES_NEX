//! The PICA200 drawn on the host GPU (wgpu).
//!
//! Command processing stays as it is (`Pica`); the geometry of most draws
//! (vertex fetch, shading, clipping, setup) runs on the GPU too (`geo`),
//! the rest on the CPU (`geoqueue`). A batch's set-up triangles are drawn
//! by `draw.wgsl`, a port of the software fragment pipeline that reads
//! the same attribute planes. Render targets live in GPU "surfaces" at
//! the internal scale k (k = 1 included), keyed like `hires` surfaces
//! (address, width, rows, layout, format); memory keeps the native
//! picture and the two are kept coherent the same way:
//!
//! - Drawing, display transfers out of a surface, texture copies of a
//!   surface's row bands and fills covering a whole surface happen on the
//!   GPU only; the surface is then `dirty` and memory is written back
//!   (averaged down, encoded, tiled — on the GPU, read back at native
//!   size) when something reads it through memory: a native engine, a
//!   DMA, a texture that is not served from a surface, a partial fill,
//!   and the end of every `N3ds::run_frame` (savestates, the CPU).
//! - Writes from elsewhere are found by comparing memory with `snap`
//!   (memory at the last agreement) before a surface is used; changed
//!   pixels are copied up.
//! - Textures with a surface's address, width, format and one level are
//!   sampled from the surface itself (render to texture stays on the
//!   GPU); the LCD reads its buffer's surface.

mod draw;
pub(crate) mod geo;

pub use draw::{PipeKey, pipe_budget, set_pipe_budget};

use super::fb::{ColorFmt, DepthFmt, MemRaw};
use super::hires::{Key, Kind, Layout};
use super::lcd;
use super::raster::Batch;
use super::texture::{Decoded, Level, TexFmt, TexKey};
use super::transfer::{Shape, Transfer};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use wgpu::util::DeviceExt;

/// Highest internal scale on the GPU (8 x a 1024-pixel buffer = the
/// default texture size limit).
pub const MAX_SCALE: u32 = 8;

/// Surfaces not used for this many frames are dropped.
const KEEP_FRAMES: u64 = 120;
/// Most surfaces kept.
const MAX_SURFACES: usize = 48;

pub(crate) const COLOR_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Depth buffers hold the PICA's integer depth n as n / 2^24 in a 32-bit
/// float (exact: n < 2^24, compares and reads back bit for bit). Without
/// the float + stencil format: n / max in a 24-bit buffer (reads back
/// within 1).
static DEPTH_EXACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn depth_exact() -> bool {
    DEPTH_EXACT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn depth_fmt() -> wgpu::TextureFormat {
    if depth_exact() {
        wgpu::TextureFormat::Depth32FloatStencil8
    } else {
        wgpu::TextureFormat::Depth24PlusStencil8
    }
}

/// The depth buffer value of PICA depth `n` (format maximum `max`).
pub(crate) fn depth_value(n: u32, max: u32) -> f32 {
    if depth_exact() {
        n as f32 / 16_777_216.0
    } else {
        n as f32 / max as f32
    }
}

/// `const DEPTH_EXACT` for the shaders.
pub(crate) fn depth_const() -> String {
    format!(
        "const DEPTH_EXACT: bool = {};
",
        depth_exact()
    )
}

/// Counters (cumulative).
#[derive(Clone, Copy, Debug, Default)]
pub struct HostStats {
    pub batches: u64,
    pub triangles: u64,
    pub draw_calls: u64,
    /// Surfaces created.
    pub created: u64,
    /// Uploads of pixels written behind a surface's back.
    pub reseeds: u64,
    /// Write-backs to memory (each one waits for the GPU).
    pub resolves: u64,
    pub resolved_bytes: u64,
    /// Display transfers / texture copies done on the GPU, and those done
    /// natively in memory.
    pub gpu_transfers: u64,
    pub native_transfers: u64,
    /// Overlaps of sibling colour buffers copied on the GPU.
    pub sibling_copies: u64,
    /// Textures sampled straight from a surface.
    pub surface_textures: u64,
    /// Decoded textures uploaded.
    pub texture_uploads: u64,
    /// Draw pipelines made so far (all renderers of the process).
    pub pipelines: u64,
    /// State runs whose pipeline was not made yet, the time their draws
    /// waited (within `draw::pipe_budget`), and how they were drawn: with
    /// a stand-in (same blending, other depth / stencil state) or not at
    /// all.
    pub pipeline_misses: u64,
    pub pipeline_wait_us: u64,
    pub pipeline_stand_ins: u64,
    pub pipeline_skips: u64,
    /// GPU waits for the screens.
    pub screen_reads: u64,
    /// Draw states with a logic op that reads the destination (AND, OR,
    /// XOR, ...): drawn as copy.
    pub unsupported_logic: u64,
    /// Draws whose geometry ran on the GPU (`geo`), their input triangles
    /// and shaded vertices.
    pub geo_draws: u64,
    pub geo_triangles: u64,
    pub geo_vertices: u64,
}

/// The device and queue.
pub(crate) struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    pub info: wgpu::AdapterInfo,
    /// First uncaptured device error (the renderer is then unusable).
    pub error: Arc<Mutex<Option<String>>>,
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

impl Gpu {
    fn new() -> Result<Gpu, String> {
        // WGPU_BACKEND / WGPU_DX12_COMPILER etc. may override the choice.
        let inst =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu
            && std::env::var_os("N3DS_GPU_ALLOW_CPU").is_none()
        {
            return Err(format!("only a software adapter ({})", info.name));
        }
        let limits = adapter.limits();
        let mut want = wgpu::Limits::default();
        want.max_texture_dimension_2d = limits.max_texture_dimension_2d.max(
            want.max_texture_dimension_2d
                .min(limits.max_texture_dimension_2d),
        );
        want.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(1 << 30);
        want.max_buffer_size = limits.max_buffer_size.min(1 << 30);
        let exact = adapter
            .features()
            .contains(wgpu::Features::DEPTH32FLOAT_STENCIL8);
        DEPTH_EXACT.store(exact, std::sync::atomic::Ordering::Relaxed);
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("n3ds"),
            required_features: if exact {
                wgpu::Features::DEPTH32FLOAT_STENCIL8
            } else {
                wgpu::Features::empty()
            } | if crate::hostgpu::disk_cache_wanted() {
                crate::hostgpu::DiskCache::feature(&adapter)
            } else {
                wgpu::Features::empty()
            },
            required_limits: want,
            ..Default::default()
        }))
        .map_err(|e| format!("GPU device: {e}"))?;
        let error: Arc<Mutex<Option<String>>> = Arc::default();
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
            if g.is_none() {
                *g = Some(e.to_string());
            }
        }));
        Ok(Gpu {
            device,
            queue,
            name: format!("{} ({:?})", info.name, info.backend),
            info,
            error,
        })
    }

    fn uniform(&self, p: &[u32; 16]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("n3ds params"),
                contents: words_bytes(p),
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    fn storage(&self, bytes: &[u8]) -> wgpu::Buffer {
        let mut v = bytes.to_vec();
        v.resize(bytes.len().next_multiple_of(4).max(4), 0);
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("n3ds bytes"),
                contents: &v,
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("n3ds"),
            })
    }

    /// Maps `bufs` (submitted already) and returns their bytes; waits
    /// for the GPU.
    fn read(&self, bufs: &[&wgpu::Buffer]) -> Vec<Vec<u8>> {
        for b in bufs {
            b.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        bufs.iter()
            .map(|b| {
                let v = b
                    .slice(..)
                    .get_mapped_range()
                    .map(|m| m.to_vec())
                    .unwrap_or_default();
                b.unmap();
                v
            })
            .collect()
    }
}

pub(crate) fn words_bytes(w: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding; any byte view of it is valid.
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) }
}

fn color_code(f: ColorFmt) -> u32 {
    match f {
        ColorFmt::Rgba8 => 0,
        ColorFmt::Rgb8 => 1,
        ColorFmt::Rgb565 => 2,
        ColorFmt::Rgb5a1 => 3,
        ColorFmt::Rgba4 => 4,
    }
}

fn depth_code(f: DepthFmt) -> u32 {
    match f {
        DepthFmt::D16 => 0,
        DepthFmt::D24 => 1,
        DepthFmt::D24S8 => 2,
    }
}

fn layout_code(l: Layout) -> u32 {
    match l {
        Layout::Tiled => 0,
        Layout::Block32 => 1,
        Layout::Linear => 2,
    }
}

fn band_rows(l: Layout) -> u32 {
    match l {
        Layout::Tiled => 8,
        Layout::Block32 => 32,
        Layout::Linear => 1,
    }
}

fn key_valid(key: &Key) -> bool {
    let unit = match key.layout {
        Layout::Tiled => 8,
        Layout::Block32 => 32,
        Layout::Linear => 1,
    };
    key.w > 0 && key.h > 0 && key.w % unit == 0 && key.h % band_rows(key.layout) == 0
}

fn overlaps(key: &Key, start: u32, end: u32) -> bool {
    key.addr < end && start < key.end()
}

/// Two colour buffers of the same width, layout and format that overlap
/// on whole row bands ("siblings": games draw into a buffer and into one
/// starting some tile rows further in). Returns (first row in `a`, first
/// row in `b`, rows) of the overlap.
fn siblings(a: &Key, b: &Key) -> Option<(u32, u32, u32)> {
    if a.w != b.w || a.layout != b.layout || a.kind != b.kind || !matches!(a.kind, Kind::Color(_)) {
        return None;
    }
    let row = a.w * a.bpp() as u32;
    let band = row * band_rows(a.layout);
    let (lo, hi) = (a.addr.max(b.addr), a.end().min(b.end()));
    if lo >= hi || a.addr.abs_diff(b.addr) % band != 0 {
        return None;
    }
    Some(((lo - a.addr) / row, (lo - b.addr) / row, (hi - lo) / row))
}

/// The surface parameter block (`P` in `surf.wgsl`).
fn params(key: &Key, k: u32, mode: u32, extra: [u32; 8]) -> [u32; 16] {
    let fmt = match key.kind {
        Kind::Color(f) => color_code(f),
        Kind::Depth(f) => depth_code(f),
    };
    let mut p = [
        key.w,
        key.h,
        k,
        layout_code(key.layout),
        fmt,
        key.bpp() as u32,
        key.len() as u32,
        mode,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    p[8..].copy_from_slice(&extra);
    p
}

pub(crate) struct Surf {
    pub id: u64,
    pub key: Key,
    pub tex: wgpu::Texture,
    /// Colour: the image; depth: the depth / stencil attachment.
    pub view: wgpu::TextureView,
    /// Depth surfaces: (depth aspect, stencil aspect) for reading.
    aspects: Option<(wgpu::TextureView, wgpu::TextureView)>,
    /// Memory as it was when surface and memory last agreed.
    snap: Vec<u8>,
    /// Drawn on the GPU but not yet in memory.
    pub dirty: bool,
    used: u64,
}

/// A texture handed to a draw state that is really a surface.
struct Marker {
    tex: Weak<Decoded>,
    surf: u64,
    /// First image row of the texture (at the scale); its size is the
    /// marker's level.
    row_off: u32,
}

/// Compute / render programs of `surf.wgsl`.
struct Kernels {
    seed_color: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    seed_depth_bgl: wgpu::BindGroupLayout,
    seed_depth: wgpu::RenderPipeline,
    seed_stencil: Vec<wgpu::RenderPipeline>,
    gather_color: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    gather_depth: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    transfer: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    screen: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
}

fn bgl_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    }
}

fn uniform_ty() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn storage_ty(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn tex_ty(sample_type: wgpu::TextureSampleType) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

fn store_ty() -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format: COLOR_FMT,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}

impl Kernels {
    fn new(dev: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Kernels {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("n3ds surf"),
            source: wgpu::ShaderSource::Wgsl((depth_const() + include_str!("surf.wgsl")).into()),
        });
        let float = wgpu::TextureSampleType::Float { filterable: false };
        let compute = |entries: &[wgpu::BindGroupLayoutEntry], entry: &str| {
            let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries,
            });
            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            });
            (bgl, pipe)
        };
        let seed_color = compute(
            &[
                bgl_entry(0, uniform_ty()),
                bgl_entry(1, storage_ty(true)),
                bgl_entry(2, storage_ty(true)),
                bgl_entry(3, store_ty()),
            ],
            "seed_color",
        );
        let gather_color = compute(
            &[
                bgl_entry(0, uniform_ty()),
                bgl_entry(4, tex_ty(float)),
                bgl_entry(5, storage_ty(false)),
            ],
            "gather_color",
        );
        let gather_depth = compute(
            &[
                bgl_entry(0, uniform_ty()),
                bgl_entry(5, storage_ty(false)),
                bgl_entry(6, tex_ty(wgpu::TextureSampleType::Depth)),
                bgl_entry(7, tex_ty(wgpu::TextureSampleType::Uint)),
            ],
            "gather_depth",
        );
        let transfer = compute(
            &[
                bgl_entry(0, uniform_ty()),
                bgl_entry(4, tex_ty(float)),
                bgl_entry(8, store_ty()),
            ],
            "transfer",
        );
        let screen = compute(
            &[
                bgl_entry(0, uniform_ty()),
                bgl_entry(4, tex_ty(float)),
                bgl_entry(5, storage_ty(false)),
            ],
            "screen",
        );
        let seed_depth_bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("seed depth"),
            entries: &[
                bgl_entry(0, uniform_ty()),
                bgl_entry(1, storage_ty(true)),
                bgl_entry(2, storage_ty(true)),
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("seed depth"),
            bind_group_layouts: &[Some(&seed_depth_bgl)],
            immediate_size: 0,
        });
        let render = |entry: &str, depth_write: bool, write_mask: u32| {
            let face = wgpu::StencilFaceState {
                compare: wgpu::CompareFunction::Always,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op: wgpu::StencilOperation::Replace,
            };
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_fmt(),
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState {
                        front: face,
                        back: face,
                        read_mask: 0xFF,
                        write_mask,
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache,
            })
        };
        let seed_depth = render("seed_depth", true, 0xFF);
        let seed_stencil = (0..8)
            .map(|b| render("seed_stencil", false, 1 << b))
            .collect();
        Kernels {
            seed_color,
            seed_depth_bgl,
            seed_depth,
            seed_stencil,
            gather_color,
            gather_depth,
            transfer,
            screen,
        }
    }
}

/// What every renderer instance shares: the device, the compiled
/// shaders and pipelines (made once per process; `warm_up`).
pub(crate) struct Core {
    pub gpu: Gpu,
    kern: Kernels,
    pub draw: draw::Shared,
    /// The geometry kernels, made on a background thread (None inside:
    /// they failed; geometry stays on the CPU).
    pub geo: Arc<std::sync::OnceLock<Option<geo::Kernels>>>,
}

static CORE: std::sync::OnceLock<Result<Arc<Core>, String>> = std::sync::OnceLock::new();

/// The front end's cache dir (`set_gpu_cache_dir`) and the title to
/// prepare once the device is open (`begin_title`).
static CACHE_DIR: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);
static TITLE: Mutex<Option<u64>> = Mutex::new(None);

fn core() -> Result<Arc<Core>, String> {
    CORE.get_or_init(|| {
        let t0 = std::time::Instant::now();
        let lap = |what: &str| {
            if log_on() {
                eprintln!("core: {what} at {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
        };
        let gpu = Gpu::new()?;
        lap("device");
        let dir = CACHE_DIR.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let disk = dir.as_ref().and_then(|d| {
            crate::hostgpu::DiskCache::open(&gpu.device, &gpu.info, d, "n3ds").map(Arc::new)
        });
        let kern = Kernels::new(&gpu.device, disk.as_ref().map(|d| d.cache()));
        lap("surface kernels");
        let draw = draw::Shared::new(&gpu.device, dir, disk.clone());
        let geo: Arc<std::sync::OnceLock<Option<geo::Kernels>>> = Arc::default();
        {
            // The interpreter shader is large: compiled in the background,
            // the CPU runs all geometry until it is there.
            let (dev, cell) = (gpu.device.clone(), geo.clone());
            let cache = disk.clone();
            let _ = std::thread::Builder::new()
                .name("n3ds geo kernels".into())
                .spawn(move || {
                    let t0 = std::time::Instant::now();
                    let k = geo::Kernels::new(&dev, cache.as_deref());
                    if log_on() {
                        eprintln!(
                            "geometry kernels {} in {:.0} ms",
                            if k.is_some() { "made" } else { "failed" },
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    let _ = cell.set(k);
                });
        }
        let c = Core {
            gpu,
            kern,
            draw,
            geo,
        };
        // Compile errors show up as device errors.
        let _ = c.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(d) = disk {
            let _ = d.save();
        }
        c.draw.warm();
        lap("base pipelines");
        let title = *TITLE.lock().unwrap_or_else(|p| p.into_inner());
        c.draw.pipes.begin_title(title.map(title_name).as_deref());
        Ok(Arc::new(c))
    })
    .clone()
}

fn title_name(id: u64) -> String {
    format!("{id:016X}")
}

/// Where the GPU renderer keeps what makes later starts compile-free: the
/// draw-state keys every game used (per title and all together) and,
/// where wgpu supports it (Vulkan), the driver's compiled pipelines
/// (`crate::hostgpu`). Call it before `warm_up` / the first
/// `set_renderer(Gpu)` — the device and its pipeline set are made once per
/// process; false when that already happened (the call then changes
/// nothing). None (the default) = memory only.
pub fn set_gpu_cache_dir(dir: Option<std::path::PathBuf>) -> bool {
    if CORE.get().is_some() {
        return false;
    }
    *CACHE_DIR.lock().unwrap_or_else(|p| p.into_inner()) = dir;
    true
}

/// Starts compiling the pipelines title `program_id` used before (its
/// recorded keys first, then those of every other title) on background
/// threads, and records its keys from now on. `N3ds::load` calls it;
/// it only notes the title while the GPU is not open yet (the device
/// open does the rest), so the software renderer never opens a device.
pub fn begin_title(program_id: u64) {
    let mut t = TITLE.lock().unwrap_or_else(|p| p.into_inner());
    if *t == Some(program_id) {
        return;
    }
    *t = Some(program_id);
    drop(t);
    if let Some(Ok(c)) = CORE.get() {
        c.draw.pipes.begin_title(Some(&title_name(program_id)));
    }
}

/// Opens the GPU, compiles the shaders and the two base pipelines, and
/// queues the others (common ones, the title's recorded keys) on
/// background threads: call it on a background thread before the first
/// `Pica::set_renderer(Gpu)` so the game never waits.
pub fn warm_up() -> Result<String, String> {
    let c = core()?;
    Ok(c.gpu.name.clone())
}

/// Waits until the geometry kernels are made (true) or failed / time
/// out (false; false without a GPU). For probes and tests comparing the
/// GPU geometry with the CPU's.
pub fn wait_geometry(timeout: std::time::Duration) -> bool {
    let Some(Ok(c)) = CORE.get() else {
        return false;
    };
    let t0 = std::time::Instant::now();
    loop {
        if let Some(k) = c.geo.get() {
            return k.is_some();
        }
        if t0.elapsed() > timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Waits until every queued pipeline is made and the caches are saved
/// (false on timeout; false without a GPU). For probes and tests.
pub fn wait_pipelines(timeout: std::time::Duration) -> bool {
    match CORE.get() {
        Some(Ok(c)) => c.draw.pipes.wait_idle(timeout),
        _ => false,
    }
}

/// Waits until the pipelines the running title used before are made
/// (`begin_title`; false on timeout or without a GPU). Instant when they
/// come from a warm driver cache (~2 ms each); after a driver update or
/// from a new install path the driver compiles each from scratch (~1 s,
/// in parallel) — a front end that waits here before the first frame
/// turns that into load time instead of draws left out while they
/// compile.
pub fn wait_title_pipelines(timeout: std::time::Duration) -> bool {
    match CORE.get() {
        Some(Ok(c)) => c.draw.pipes.wait_for(crate::hostgpu::Prio::Title, timeout),
        _ => false,
    }
}

/// The pipeline set's counters (None without a GPU).
pub fn pipeline_stats() -> Option<crate::hostgpu::PipeStats> {
    match CORE.get() {
        Some(Ok(c)) => Some(c.draw.pipes.stats()),
        _ => None,
    }
}

/// `N3DS_HOST_LOG=1`: why work left the GPU (native transfers, texture
/// write-backs), on stderr.
fn log_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("N3DS_HOST_LOG").is_some())
}

macro_rules! hlog {
    ($($t:tt)*) => {
        if log_on() {
            eprintln!($($t)*);
        }
    };
}

/// The renderer: device, surfaces, the draw pipeline.
pub struct HostGpu {
    core: Arc<Core>,
    k: u32,
    surfs: Vec<Surf>,
    next_id: u64,
    frame: u64,
    drawer: draw::Drawer,
    markers: HashMap<usize, Marker>,
    /// Marker per (surface, row offset, height), reused while alive.
    marker_of: HashMap<(u64, u32, u32), Arc<Decoded>>,
    /// Read-back buffers of the screens (storage, mappable) by size.
    screen_bufs: HashMap<u64, (wgpu::Buffer, ReadPool)>,
    /// A screens read-back started by `prefetch_screens`.
    pending: Option<PendingScreens>,
    /// Changes whenever a surface may have changed (a prefetched
    /// read-back is only used while it did not).
    generation: u64,
    pub stats: HostStats,
}

fn dispatch(
    enc: &mut wgpu::CommandEncoder,
    pipe: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    x: u32,
    y: u32,
) {
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: None,
        timestamp_writes: None,
    });
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(x.max(1), y.max(1), 1);
}

impl HostGpu {
    /// Opens the GPU (the high-performance adapter). Err when there is
    /// none or only a software one.
    pub fn new(k: u32) -> Result<HostGpu, String> {
        // `N3DS_GPU=off`: behave as a machine without a usable adapter.
        if std::env::var("N3DS_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("off")) {
            return Err("disabled by N3DS_GPU=off".into());
        }
        let core = core()?;
        // A title noted while the device was being opened.
        if let Some(id) = *TITLE.lock().unwrap_or_else(|p| p.into_inner()) {
            let name = title_name(id);
            if core.draw.pipes.title().as_deref() != Some(name.as_str()) {
                core.draw.pipes.begin_title(Some(&name));
            }
        }
        let h = HostGpu {
            core,
            k: k.clamp(1, MAX_SCALE),
            surfs: Vec::new(),
            next_id: 1,
            frame: 0,
            drawer: draw::Drawer::default(),
            markers: HashMap::new(),
            marker_of: HashMap::new(),
            screen_bufs: HashMap::new(),
            pending: None,
            generation: 0,
            stats: HostStats::default(),
        };
        h.check()?;
        Ok(h)
    }

    /// The geometry kernels are made: draws may run their geometry here.
    pub fn geometry_ready(&self) -> bool {
        matches!(self.core.geo.get(), Some(Some(_)))
    }

    /// The adapter in use.
    pub fn adapter(&self) -> &str {
        &self.core.gpu.name
    }

    /// The renderer's counters.
    pub fn stats(&self) -> HostStats {
        self.stats
    }

    /// Counts a transfer or copy that ran on the CPU against memory.
    pub fn count_native_transfer(&mut self) {
        self.stats.native_transfers += 1;
    }

    /// Err once the device reported an error (or was lost).
    pub fn check(&self) -> Result<(), String> {
        match &*self
            .core
            .gpu
            .error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
        {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    pub fn scale(&self) -> u32 {
        self.k
    }

    pub fn surfaces(&self) -> usize {
        self.surfs.len()
    }

    /// Changes the scale: memory gets every picture, surfaces are dropped.
    pub fn set_scale(&mut self, raw: &MemRaw, k: u32) {
        self.resolve_range(raw, 0, u32::MAX);
        self.clear();
        self.screen_bufs.clear();
        self.k = k.clamp(1, MAX_SCALE);
    }

    /// Drops every surface without writing it back (memory was replaced).
    pub fn clear(&mut self) {
        self.generation += 1;
        self.pending = None;
        self.surfs.clear();
        self.markers.clear();
        self.marker_of.clear();
    }

    fn find(&self, key: &Key) -> Option<usize> {
        self.surfs.iter().position(|s| s.key == *key)
    }

    fn index_of(&self, id: u64) -> Option<usize> {
        self.surfs.iter().position(|s| s.id == id)
    }

    fn new_texture(
        &self,
        key: &Key,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        Option<(wgpu::TextureView, wgpu::TextureView)>,
    ) {
        let color = matches!(key.kind, Kind::Color(_));
        let tex = self
            .core
            .gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("n3ds surface"),
                size: wgpu::Extent3d {
                    width: key.w * self.k,
                    height: key.h * self.k,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if color { COLOR_FMT } else { depth_fmt() },
                usage: if color {
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST
                } else {
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
                },
                view_formats: &[],
            });
        let view = tex.create_view(&Default::default());
        let aspects = (!color).then(|| {
            let v = |aspect| {
                tex.create_view(&wgpu::TextureViewDescriptor {
                    aspect,
                    ..Default::default()
                })
            };
            (
                v(wgpu::TextureAspect::DepthOnly),
                v(wgpu::TextureAspect::StencilOnly),
            )
        });
        (tex, view, aspects)
    }

    /// A new surface for `key`: from memory (`seed`) or left to be
    /// written whole by the caller. None when the buffer is not in memory.
    fn create(&mut self, raw: &MemRaw, key: Key, seed: bool) -> Option<usize> {
        if !key_valid(&key) || key.w * self.k > 8192 || key.h * self.k > 8192 {
            return None;
        }
        hlog!(
            "create {:08x} {}x{} {:?} {:?}",
            key.addr,
            key.w,
            key.h,
            key.layout,
            key.kind
        );
        self.drop_overlapping(raw, key, key.addr, key.end());
        // SAFETY: nothing draws while the command processor runs.
        let native = unsafe { raw.slice(key.addr, key.len()) }?.to_vec();
        let (tex, view, aspects) = self.new_texture(&key);
        self.surfs.push(Surf {
            id: self.next_id,
            key,
            tex,
            view,
            aspects,
            snap: native,
            dirty: false,
            used: self.frame,
        });
        self.next_id += 1;
        self.stats.created += 1;
        let i = self.surfs.len() - 1;
        if seed {
            let native = self.surfs[i].snap.clone();
            self.seed(i, &native, None);
        }
        // Siblings hold the overlap as drawn (maybe newer than memory).
        let sib: Vec<usize> = (0..i)
            .filter(|&j| siblings(&self.surfs[j].key, &key).is_some())
            .collect();
        for j in sib {
            self.copy_overlap(j, i);
        }
        Some(i)
    }

    /// Copies the overlap of sibling surfaces `from` -> `to` (GPU) and
    /// hands over its dirty state and snapshot.
    fn copy_overlap(&mut self, from: usize, to: usize) {
        self.generation += 1;
        let Some((rf, rt, n)) = siblings(&self.surfs[from].key, &self.surfs[to].key) else {
            return;
        };
        let k = self.k;
        let mut enc = self.core.gpu.encoder();
        enc.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.surfs[from].tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: rf * k,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.surfs[to].tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: rt * k,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.surfs[to].key.w * k,
                height: n * k,
                depth_or_array_layers: 1,
            },
        );
        self.core.gpu.queue.submit([enc.finish()]);
        let row = (self.surfs[to].key.w * self.surfs[to].key.bpp() as u32) as usize;
        let (a, b, len) = (rf as usize * row, rt as usize * row, n as usize * row);
        let snap: Vec<u8> = self.surfs[from].snap[a..a + len].to_vec();
        self.surfs[to].snap[b..b + len].copy_from_slice(&snap);
        if self.surfs[from].dirty {
            self.surfs[to].dirty = true;
        }
        self.stats.sibling_copies += 1;
    }

    /// After GPU work wrote surface `i`: its siblings get the overlap.
    fn propagate(&mut self, i: usize) {
        let key = self.surfs[i].key;
        let sib: Vec<usize> = (0..self.surfs.len())
            .filter(|&j| j != i && siblings(&key, &self.surfs[j].key).is_some())
            .collect();
        for j in sib {
            self.copy_overlap(i, j);
        }
    }

    /// The surface for `key`, up to date with memory.
    fn acquire(&mut self, raw: &MemRaw, key: Key) -> Option<usize> {
        if let Some(i) = self.find(&key) {
            self.validate(raw, i);
            self.surfs[i].used = self.frame;
            return Some(i);
        }
        self.create(raw, key, true)
    }

    /// Copies pixels memory changed since `snap` into surface `i`.
    fn validate(&mut self, raw: &MemRaw, i: usize) -> bool {
        let key = self.surfs[i].key;
        // SAFETY: nothing draws while the command processor runs.
        let Some(native) = (unsafe { raw.slice(key.addr, key.len()) }) else {
            return false;
        };
        if native == &self.surfs[i].snap[..] {
            return false;
        }
        let native = native.to_vec();
        let old = std::mem::replace(&mut self.surfs[i].snap, native.clone());
        self.seed(i, &native, Some(&old));
        self.stats.reseeds += 1;
        true
    }

    /// Writes `native` (the buffer's bytes) into surface `i`'s image,
    /// only where it differs from `old` when given.
    fn seed(&mut self, i: usize, native: &[u8], old: Option<&[u8]>) {
        self.generation += 1;
        let s = &self.surfs[i];
        let key = s.key;
        let k = self.k;
        let p = self
            .core
            .gpu
            .uniform(&params(&key, k, old.is_some() as u32, [0; 8]));
        let nb = self.core.gpu.storage(native);
        let ob = self.core.gpu.storage(old.unwrap_or(&[0; 4]));
        let mut enc = self.core.gpu.encoder();
        match key.kind {
            Kind::Color(_) => {
                let (bgl, pipe) = &self.core.kern.seed_color;
                let bg = self
                    .core
                    .gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: p.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: nb.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: ob.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&s.view),
                            },
                        ],
                    });
                dispatch(
                    &mut enc,
                    pipe,
                    &bg,
                    (key.w * k).div_ceil(8),
                    (key.h * k).div_ceil(8),
                );
            }
            Kind::Depth(f) => {
                let bg = self
                    .core
                    .gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.core.kern.seed_depth_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: p.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: nb.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: ob.as_entire_binding(),
                            },
                        ],
                    });
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("seed depth"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &s.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&self.core.kern.seed_depth);
                pass.set_stencil_reference(0);
                pass.draw(0..3, 0..1);
                if f == DepthFmt::D24S8 {
                    // One stencil bit per draw (`seed_stencil`).
                    for b in 0..8u32 {
                        let pb = self.core.gpu.uniform(&params(
                            &key,
                            k,
                            old.is_some() as u32,
                            [b, 0, 0, 0, 0, 0, 0, 0],
                        ));
                        let bgb =
                            self.core
                                .gpu
                                .device
                                .create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.core.kern.seed_depth_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry {
                                            binding: 0,
                                            resource: pb.as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 1,
                                            resource: nb.as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 2,
                                            resource: ob.as_entire_binding(),
                                        },
                                    ],
                                });
                        pass.set_bind_group(0, &bgb, &[]);
                        pass.set_pipeline(&self.core.kern.seed_stencil[b as usize]);
                        pass.set_stencil_reference(0xFF);
                        pass.draw(0..3, 0..1);
                    }
                }
            }
        }
        self.core.gpu.queue.submit([enc.finish()]);
    }

    /// Writes the surfaces `idx` back into memory (one GPU wait).
    fn resolve(&mut self, raw: &MemRaw, idx: &[usize]) {
        let idx: Vec<usize> = idx
            .iter()
            .copied()
            .filter(|&i| self.surfs[i].dirty)
            .collect();
        if idx.is_empty() {
            return;
        }
        for &i in &idx {
            // Writes from elsewhere first, as the software surfaces do.
            self.validate(raw, i);
        }
        let mut enc = self.core.gpu.encoder();
        let mut staging = Vec::new();
        for &i in &idx {
            let s = &self.surfs[i];
            let key = s.key;
            let size = (key.len().next_multiple_of(4)) as u64;
            let out = self.core.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("n3ds resolve"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read = self.core.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("n3ds resolve read"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let p = self.core.gpu.uniform(&params(&key, self.k, 0, [0; 8]));
            let words = (size / 4) as u32;
            match (&s.aspects, key.kind) {
                (Some((dv, sv)), Kind::Depth(_)) => {
                    let (bgl, pipe) = &self.core.kern.gather_depth;
                    let bg = self
                        .core
                        .gpu
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: p.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: out.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: wgpu::BindingResource::TextureView(dv),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: wgpu::BindingResource::TextureView(sv),
                                },
                            ],
                        });
                    dispatch(&mut enc, pipe, &bg, words.div_ceil(64), 1);
                }
                _ => {
                    let (bgl, pipe) = &self.core.kern.gather_color;
                    let bg = self
                        .core
                        .gpu
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: p.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::TextureView(&s.view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: out.as_entire_binding(),
                                },
                            ],
                        });
                    dispatch(&mut enc, pipe, &bg, words.div_ceil(64), 1);
                }
            }
            enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
            staging.push(read);
        }
        self.core.gpu.queue.submit([enc.finish()]);
        let refs: Vec<&wgpu::Buffer> = staging.iter().collect();
        let data = self.core.gpu.read(&refs);
        self.stats.resolves += 1;
        for (&i, bytes) in idx.iter().zip(data) {
            let s = &mut self.surfs[i];
            let len = s.key.len();
            if let Some(p) = raw.ptr(s.key.addr, len) {
                // SAFETY: inside memory; nothing else accesses it now.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, len) };
                s.snap.copy_from_slice(&bytes[..len]);
            }
            s.dirty = false;
            self.stats.resolved_bytes += len as u64;
            // Siblings hold the same pixels in the overlap: memory now
            // agrees with them there.
            let key = s.key;
            for o in self.surfs.iter_mut() {
                if let Some((_, ro, n)) = siblings(&key, &o.key).filter(|_| o.key != key) {
                    let row = (o.key.w * o.key.bpp() as u32) as usize;
                    let (a, len) = (ro as usize * row, n as usize * row);
                    // SAFETY: inside memory (the resolved surface's range).
                    if let Some(m) = unsafe { raw.slice(o.key.addr + a as u32, len) } {
                        o.snap[a..a + len].copy_from_slice(m);
                    }
                }
            }
        }
    }

    /// Writes back every dirty surface overlapping `start..end`. Returns
    /// the memory ranges written (empty: memory did not change).
    pub fn resolve_range(&mut self, raw: &MemRaw, start: u32, end: u32) -> Vec<(u32, u32)> {
        let idx: Vec<usize> = (0..self.surfs.len())
            .filter(|&i| self.surfs[i].dirty && overlaps(&self.surfs[i].key, start, end))
            .collect();
        let ranges = idx
            .iter()
            .map(|&i| (self.surfs[i].key.addr, self.surfs[i].key.end()))
            .collect();
        if !idx.is_empty() && end != u32::MAX {
            hlog!(
                "write back {start:08x}..{end:08x}: {:?}",
                idx.iter().map(|&i| self.surfs[i].key).collect::<Vec<_>>()
            );
        }
        self.resolve(raw, &idx);
        ranges
    }

    /// Drops the surfaces overlapping `start..end` (written back first),
    /// except siblings of `key`.
    fn drop_overlapping(&mut self, raw: &MemRaw, key: Key, start: u32, end: u32) {
        let hit = |s: &Surf| overlaps(&s.key, start, end) && siblings(&s.key, &key).is_none();
        let idx: Vec<usize> = (0..self.surfs.len())
            .filter(|&i| hit(&self.surfs[i]))
            .collect();
        if idx.is_empty() {
            return;
        }
        self.resolve(raw, &idx);
        self.surfs.retain(|s| !hit(s));
    }

    /// End of a frame (V-blank): surfaces holding `keep` stay, old ones
    /// are written back and dropped.
    pub fn end_frame(&mut self, raw: &MemRaw, keep: &[u32]) {
        for &a in keep {
            for s in &mut self.surfs {
                if overlaps(&s.key, a, a.saturating_add(1)) {
                    s.used = self.frame;
                }
            }
        }
        self.frame += 1;
        let f = self.frame;
        let mut order: Vec<usize> = (0..self.surfs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.surfs[i].used));
        let gone: Vec<usize> = order
            .iter()
            .enumerate()
            .filter(|&(rank, &i)| f - self.surfs[i].used > KEEP_FRAMES || rank >= MAX_SURFACES)
            .map(|(_, &i)| i)
            .collect();
        if !gone.is_empty() {
            self.resolve(raw, &gone);
            let ids: Vec<u64> = gone.iter().map(|&i| self.surfs[i].id).collect();
            self.surfs.retain(|s| !ids.contains(&s.id));
        }
        self.markers.retain(|_, m| m.tex.strong_count() > 0);
        let live: Vec<u64> = self.surfs.iter().map(|s| s.id).collect();
        self.marker_of.retain(|(id, _, _), _| live.contains(id));
        self.drawer.end_frame();
    }

    /// The surface holding `rows` rows of a `w`-wide buffer at `addr`
    /// starting on a band boundary, validated: (index, byte offset).
    fn locate(
        &mut self,
        raw: &MemRaw,
        addr: u32,
        w: u32,
        rows: u32,
        bpp: usize,
        layout: Layout,
    ) -> Option<(usize, usize)> {
        let i = self.surfs.iter().position(|s| {
            let k = &s.key;
            if k.w != w || k.bpp() != bpp || k.layout != layout || addr < k.addr {
                return false;
            }
            let off = (addr - k.addr) as usize;
            let band = (k.w * band_rows(k.layout)) as usize * k.bpp();
            off % band == 0 && off + (w * rows) as usize * bpp <= k.len()
        })?;
        self.validate(raw, i);
        self.surfs[i].used = self.frame;
        Some((i, (addr - self.surfs[i].key.addr) as usize))
    }

    /// A texture sampled straight from a colour surface (one level, the
    /// surface's format, width and address band). The returned texture
    /// is a marker the draw resolves to the surface.
    pub fn texture(&mut self, raw: &MemRaw, key: TexKey) -> Option<Arc<Decoded>> {
        let fmt = match key.fmt {
            TexFmt::Rgba8 => ColorFmt::Rgba8,
            TexFmt::Rgb8 => ColorFmt::Rgb8,
            TexFmt::Rgb565 => ColorFmt::Rgb565,
            TexFmt::Rgb5a1 => ColorFmt::Rgb5a1,
            TexFmt::Rgba4 => ColorFmt::Rgba4,
            _ => return None,
        };
        if key.levels != 1 {
            hlog!("texture {key:?}: mip-mapped");
            return None;
        }
        let (w, h) = (key.w as u32, key.h as u32);
        let (i, off) = match self.locate(raw, key.addr, w, h, fmt.bytes(), Layout::Tiled) {
            Some(v) => v,
            None => {
                // A texture reaching past a colour surface of its shape (a
                // 256x256 texture over a 256x200 target): a sibling
                // surface for the texture's rows, the drawn part copied.
                let tk = Key {
                    addr: key.addr,
                    w,
                    h,
                    layout: Layout::Tiled,
                    kind: Kind::Color(fmt),
                };
                if !self.surfs.iter().any(|s| siblings(&s.key, &tk).is_some()) {
                    return None;
                }
                (self.create(raw, tk, true)?, 0)
            }
        };
        let s = &self.surfs[i];
        if s.key.kind != Kind::Color(fmt) {
            return None;
        }
        let k = self.k;
        let row_off = (off / (w as usize * fmt.bytes())) as u32 * k;
        let id = s.id;
        self.stats.surface_textures += 1;
        if let Some(t) = self.marker_of.get(&(id, row_off, h * k)) {
            return Some(t.clone());
        }
        let t = Arc::new(Decoded {
            levels: vec![Level {
                w: w * k,
                h: h * k,
                px: Vec::new(),
            }],
        });
        self.markers.insert(
            Arc::as_ptr(&t) as usize,
            Marker {
                tex: Arc::downgrade(&t),
                surf: id,
                row_off,
            },
        );
        self.marker_of.insert((id, row_off, h * k), t.clone());
        Some(t)
    }

    /// Draws a batch into its target's surfaces.
    pub fn draw(&mut self, raw: &MemRaw, batch: &Batch, color: Key, depth: Option<Key>) {
        if batch.is_empty() {
            return;
        }
        hlog!(
            "draw {} tris + {} GPU draws into {:08x} {}x{} {:?} {:?}",
            batch.tris.len(),
            batch.gpu.draws.len(),
            color.addr,
            color.w,
            color.h,
            color.layout,
            color.kind
        );
        let Some(_) = self.acquire(raw, color) else {
            return;
        };
        let depth = depth
            .filter(|d| !overlaps(d, color.addr, color.end()))
            .and_then(|d| self.acquire(raw, d).map(|_| d));
        let Some(ci) = self.find(&color) else { return };
        let di = depth.and_then(|d| self.find(&d));
        self.generation += 1;
        draw::draw(self, raw, batch, ci, di);
        self.surfs[ci].dirty = true;
        self.surfs[ci].used = self.frame;
        self.propagate(ci);
        if let Some(d) = di {
            self.surfs[d].dirty = true;
            self.surfs[d].used = self.frame;
        }
        self.stats.batches += 1;
        self.stats.triangles += batch.tris.len() as u64;
    }

    /// Before a memory fill of `start..end`: surfaces it covers whole are
    /// set afterwards (`after_fill`); the others overlapping it are
    /// written back first so the fill lands on current memory.
    pub fn before_fill(&mut self, raw: &MemRaw, start: u32, end: u32) -> Vec<u64> {
        let mut whole = Vec::new();
        let mut partial = Vec::new();
        for (i, s) in self.surfs.iter().enumerate() {
            if !overlaps(&s.key, start, end) {
                continue;
            }
            if s.key.addr >= start && s.key.end() <= end {
                whole.push(s.id);
            } else {
                partial.push(i);
            }
        }
        self.resolve(raw, &partial);
        whole
    }

    /// After the fill (memory holds it): covered surfaces take it on the
    /// GPU.
    pub fn after_fill(&mut self, raw: &MemRaw, ids: &[u64]) {
        self.generation += 1;
        for &id in ids {
            let Some(i) = self.index_of(id) else { continue };
            let key = self.surfs[i].key;
            // SAFETY: nothing draws while the command processor runs.
            let Some(native) = (unsafe { raw.slice(key.addr, key.len()) }) else {
                continue;
            };
            let native = native.to_vec();
            let bpp = key.bpp();
            let uniform = native.chunks_exact(bpp).all(|c| c == &native[..bpp]);
            self.surfs[i].dirty = false;
            self.surfs[i].snap.copy_from_slice(&native);
            if !uniform {
                self.seed(i, &native, None);
                continue;
            }
            let s = &self.surfs[i];
            let mut enc = self.core.gpu.encoder();
            match key.kind {
                Kind::Color(f) => {
                    let c = f.decode(&native[..bpp]);
                    let v = |x: u8| x as f64 / 255.0;
                    let _ = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("fill"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &s.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: v(c[0]),
                                    g: v(c[1]),
                                    b: v(c[2]),
                                    a: v(c[3]),
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                }
                Kind::Depth(f) => {
                    let (d, st) = f.read(&native[..bpp]);
                    let _ = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("fill"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &s.view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(depth_value(d, f.max())),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(st as u32),
                                store: wgpu::StoreOp::Store,
                            }),
                        }),
                        ..Default::default()
                    });
                }
            }
            self.core.gpu.queue.submit([enc.finish()]);
        }
    }

    /// A display transfer whose input is a colour surface, done on the
    /// GPU into the output's surface (memory gets it when written back).
    /// False when it has to run natively.
    pub fn transfer(&mut self, raw: &MemRaw, t: &Transfer, sh: &Shape) -> bool {
        hlog!(
            "transfer {:08x} {}x{} -> {:08x} {}x{} {:?}",
            t.input,
            t.in_w,
            t.in_h,
            t.output,
            t.out_w,
            t.out_h,
            sh
        );
        let in_layout = match (sh.in_tiled, sh.block32) {
            (false, _) => Layout::Linear,
            (true, false) => Layout::Tiled,
            (true, true) => Layout::Block32,
        };
        let out_layout = match (sh.out_tiled, sh.block32) {
            (false, _) => Layout::Linear,
            (true, false) => Layout::Tiled,
            (true, true) => Layout::Block32,
        };
        let key = Key {
            addr: t.output,
            w: sh.out_stride,
            h: sh.out_rows,
            layout: out_layout,
            kind: Kind::Color(sh.fout),
        };
        if !key_valid(&key) || raw.ptr(key.addr, key.len()).is_none() {
            hlog!("transfer native: output {key:?}");
            return false;
        }
        let in_end = t.input.saturating_add(sh.in_len as u32);
        if overlaps(&key, t.input, in_end) {
            return false;
        }
        // The rows the transfer reads (a shorter output reads fewer).
        let band = band_rows(in_layout);
        let rows = ((sh.oh << sh.sy).div_ceil(band) * band).min(t.in_h);
        let Some((si, off)) = self.locate(raw, t.input, t.in_w, rows, sh.fin.bytes(), in_layout)
        else {
            hlog!(
                "transfer native: no surface at {:08x} {}x{} {:?} {:?} (surfaces {:?})",
                t.input,
                t.in_w,
                t.in_h,
                sh.fin,
                in_layout,
                self.surfs
                    .iter()
                    .map(|s| (
                        format!("{:08x}", s.key.addr),
                        s.key.w,
                        s.key.h,
                        s.key.layout,
                        s.key.kind
                    ))
                    .collect::<Vec<_>>()
            );
            return false;
        };
        if self.surfs[si].key.kind != Kind::Color(sh.fin) {
            hlog!(
                "transfer native: {:?} read as {:?}",
                self.surfs[si].key.kind,
                sh.fin
            );
            return false;
        }
        let src_id = self.surfs[si].id;
        let full = sh.ow == sh.out_stride && sh.oh == sh.out_rows;
        let di = match self.find(&key) {
            Some(i) if full => Some(i),
            _ if full => self.create(raw, key, false),
            _ => self.acquire(raw, key),
        };
        let (Some(di), Some(si)) = (di, self.index_of(src_id)) else {
            return false;
        };
        let k = self.k;
        let row0 = (off / (t.in_w as usize * sh.fin.bytes())) as u32 * k;
        let p = self.core.gpu.uniform(&params(
            &self.surfs[si].key,
            k,
            0,
            [
                row0,
                sh.sx | sh.sy << 4 | (sh.flip as u32) << 8,
                sh.ow * k,
                sh.oh * k,
                sh.out_stride * k,
                sh.out_rows * k,
                color_code(sh.fout),
                0,
            ],
        ));
        let (bgl, pipe) = &self.core.kern.transfer;
        let bg = self
            .core
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.surfs[si].view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.surfs[di].view),
                    },
                ],
            });
        let mut enc = self.core.gpu.encoder();
        dispatch(
            &mut enc,
            pipe,
            &bg,
            (sh.ow * k).div_ceil(8),
            (sh.oh * k).div_ceil(8),
        );
        self.core.gpu.queue.submit([enc.finish()]);
        self.surfs[di].dirty = true;
        self.surfs[di].used = self.frame;
        self.generation += 1;
        self.propagate(di);
        self.stats.gpu_transfers += 1;
        true
    }

    /// A contiguous texture copy of whole row bands of a colour surface,
    /// done on the GPU. False when it has to run natively.
    pub fn copy(
        &mut self,
        raw: &MemRaw,
        input: u32,
        output: u32,
        size: u32,
        in_lg: u32,
        out_lg: u32,
    ) -> bool {
        let unit = |v: u32| (v & 0xFFFF) * 16;
        let size = size & !15;
        let flat = |lg: u32| {
            let (l, g) = (unit(lg), unit(lg >> 16));
            l == 0 || g == 0 || l >= size
        };
        if size == 0 || !(flat(in_lg) && flat(out_lg)) {
            return false;
        }
        let Some(si) = self.surfs.iter().position(|s| {
            let k = &s.key;
            let band = (k.w * band_rows(k.layout)) as usize * k.bpp();
            matches!(k.kind, Kind::Color(_))
                && input >= k.addr
                && (input - k.addr) as usize % band == 0
                && size as usize % band == 0
                && (input - k.addr) as usize + size as usize <= k.len()
        }) else {
            return false;
        };
        self.validate(raw, si);
        let sk = self.surfs[si].key;
        let rows = size / (sk.w * sk.bpp() as u32);
        let key = Key {
            addr: output,
            h: rows,
            ..sk
        };
        if overlaps(&key, input, input + size) || raw.ptr(key.addr, key.len()).is_none() {
            return false;
        }
        let src_id = self.surfs[si].id;
        let di = match self.find(&key) {
            Some(i) => Some(i),
            None => self.create(raw, key, false),
        };
        let (Some(di), Some(si)) = (di, self.index_of(src_id)) else {
            return false;
        };
        let k = self.k;
        let row0 = (input - sk.addr) / (sk.w * sk.bpp() as u32) * k;
        let mut enc = self.core.gpu.encoder();
        enc.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.surfs[si].tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: row0,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.surfs[di].tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: sk.w * k,
                height: rows * k,
                depth_or_array_layers: 1,
            },
        );
        self.core.gpu.queue.submit([enc.finish()]);
        self.surfs[di].dirty = true;
        self.surfs[di].used = self.frame;
        self.generation += 1;
        self.propagate(di);
        self.stats.gpu_transfers += 1;
        true
    }

    /// Both screens at the scale (`Pica::screens`): from the surface of
    /// each LCD buffer where memory still matches it, else memory's
    /// picture enlarged.
    pub fn screens(&mut self, mem: &crate::n3ds::mem::PhysMem, regs: [&[u32]; 2]) -> [Vec<u32>; 2] {
        let p = self.take_prefetched(regs).unwrap_or_else(|| self.start_screens(mem, regs));
        p.with_pixels(|_, top, bottom| [top.to_vec(), bottom.to_vec()])
    }

    /// Hand off a complete LCD snapshot without waiting for the GPU.
    pub(super) fn take_prefetched(&mut self, regs: [&[u32]; 2]) -> Option<PendingScreens> {
        let p = self.pending.take()?;
        (p.generation == self.generation && p.regs[0] == regs[0] && p.regs[1] == regs[1]).then_some(p)
    }

    pub fn prefetch_screens(&mut self, mem: &crate::n3ds::mem::PhysMem, regs: [&[u32]; 2]) {
        // A skipped frame can release its mapping without copying the LCDs.
        self.pending = None;
        self.pending = Some(self.start_screens(mem, regs));
    }

    fn start_screens(
        &mut self,
        mem: &crate::n3ds::mem::PhysMem,
        regs: [&[u32]; 2],
    ) -> PendingScreens {
        let k = self.k as usize;
        let mut out: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut enc = self.core.gpu.encoder();
        let mut reads = Vec::with_capacity(2);
        for screen in 0..2 {
            let w = if screen == 0 {
                lcd::TOP_W
            } else {
                lcd::BOTTOM_W
            };
            let pdc = lcd::Pdc(regs[screen]);
            let fmt = ColorFmt::from_external(pdc.format());
            let bpp = fmt.bytes();
            let addr = pdc.addr(false);
            let stride = match pdc.stride() as usize {
                0 => lcd::SCREEN_H * bpp,
                s => s,
            };
            let rows_len = w * stride;
            let found = self.surfs.iter().position(|s| {
                let kk = &s.key;
                kk.layout == Layout::Linear
                    && kk.kind == Kind::Color(fmt)
                    && kk.w as usize * bpp == stride
                    && kk.w >= 240
                    && addr >= kk.addr
                    && (addr - kk.addr) as usize % stride == 0
                    && (addr - kk.addr) as usize + rows_len <= kk.len()
                    && mem
                        .slice(kk.addr, kk.len())
                        .is_some_and(|m| m == &s.snap[..])
            });
            let Some(i) = found else {
                let mut native = vec![0u32; w * lcd::SCREEN_H];
                pdc.render(mem, w, false, &mut native);
                // Expand native LCDs on the consumer, outside the audio deadline.
                out[screen] = native;
                continue;
            };
            let s = &self.surfs[i];
            let row0 = ((addr - s.key.addr) as usize / stride) as u32 * self.k;
            let (ow, oh) = ((w * k) as u32, (lcd::SCREEN_H * k) as u32);
            let size = (ow * oh * 4) as u64;
            let dev = &self.core.gpu.device;
            // Keyed by size and screen (top and bottom may be the same size).
            let make = |usage| dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("n3ds screen"), size, usage, mapped_at_creation: false,
            });
            let (ob, pool) = self.screen_bufs.entry(size << 1 | screen as u64)
                .or_insert_with(|| (make(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
                                    ReadPool::default()));
            // The queue serializes use of the storage buffer. A mapped copy
            // stays exclusively with its consumer until the frame is released.
            let rb = pool.lock().unwrap_or_else(|e| e.into_inner()).pop()
                .unwrap_or_else(|| make(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST));
            let p =
                self.core
                    .gpu
                    .uniform(&params(&s.key, self.k, 0, [row0, 0, ow, oh, 0, 0, 0, 0]));
            let (bgl, pipe) = &self.core.kern.screen;
            let bg = self
                .core
                .gpu
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: p.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&s.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: ob.as_entire_binding(),
                        },
                    ],
                });
            dispatch(&mut enc, pipe, &bg, ow.div_ceil(8), oh.div_ceil(8));
            enc.copy_buffer_to_buffer(&*ob, 0, &rb, 0, size);
            reads.push(ScreenRead { screen, buffer: rb, pool: pool.clone() });
        }
        let wait = if reads.is_empty() {
            None
        } else {
            let gpu = &self.core.gpu;
            let index = gpu.queue.submit([enc.finish()]);
            for read in &reads {
                read.buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            }
            self.stats.screen_reads += 1;
            Some((gpu.device.clone(), index))
        };
        PendingScreens {
            scale: self.k,
            wait,
            regs: [regs[0].to_vec(), regs[1].to_vec()],
            generation: self.generation,
            cpu: out,
            reads,
        }
    }
}

type ReadPool = Arc<Mutex<Vec<wgpu::Buffer>>>;

struct ScreenRead {
    screen: usize,
    buffer: wgpu::Buffer,
    pool: ReadPool,
}

impl Drop for ScreenRead {
    fn drop(&mut self) {
        // Also cancels pending maps when a more recent frame wins.
        self.buffer.unmap();
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 3 {
            pool.push(self.buffer.clone());
        }
    }
}

/// One in-flight pair of LCDs. Can be sent to a display thread or dropped.
pub struct PendingScreens {
    regs: [Vec<u32>; 2],
    generation: u64,
    scale: u32,
    wait: Option<(wgpu::Device, wgpu::SubmissionIndex)>,
    cpu: [Vec<u32>; 2],
    reads: Vec<ScreenRead>,
}

impl PendingScreens {
    /// Lend the scaled RGBA pixels directly to the consumer. The callback
    /// ends before the mappings are released and recycled for another frame.
    pub fn with_pixels<R>(mut self, consume: impl FnOnce(u32, &[u32], &[u32]) -> R) -> R {
        let k = self.scale as usize;
        if k > 1 {
            for (native, w) in self.cpu.iter_mut().zip([lcd::TOP_W, lcd::BOTTOM_W]) {
                if native.is_empty() { continue; }
                let stride = w * k;
                let mut enlarged = Vec::with_capacity(stride * lcd::SCREEN_H * k);
                for row in native.chunks_exact(w) {
                    let start = enlarged.len();
                    for &p in row {
                        enlarged.extend(std::iter::repeat_n(p, k));
                    }
                    for _ in 1..k {
                        enlarged.extend_from_within(start..start + stride);
                    }
                }
                *native = enlarged;
            }
        }
        let mut views = [None, None];
        if let Some((device, index)) = self.wait.take() {
            // Later emulated frames may already be queued on the device.
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None });
            for read in &self.reads {
                views[read.screen] = read.buffer.slice(..).get_mapped_range().ok();
            }
        }
        let pixels = |i: usize| -> &[u32] {
            let Some(view) = &views[i] else { return &self.cpu[i] };
            // SAFETY: the complete mapping starts at offset zero, contains
            // only RGBA words and every u32 bit pattern is valid.
            let (prefix, words, suffix) = unsafe { view.align_to::<u32>() };
            assert!(prefix.is_empty() && suffix.is_empty());
            words
        };
        consume(self.scale, pixels(0), pixels(1))
    }
}
