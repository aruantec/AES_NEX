//! A batch on the GPU: draw states and triangles packed into storage
//! buffers (`draw.wgsl` reads them), the fixed-function part (depth,
//! stencil, blending, colour mask) as pipeline state, decoded textures
//! uploaded once per decoded image.
//!
//! One shader serves every draw state: its branches only depend on the
//! state, which is uniform per draw call, so there is nothing to compile
//! when a game sets up a new combination (no stutter, no pipeline-compile
//! fallback needed). Pipelines differ only in the fixed-function state —
//! a few dozen per game (`PipeKey`, normalized so equivalent states share
//! one), compiled on worker threads (`crate::hostgpu::Pipelines`): the
//! keys a game used are recorded and compiled again at its next start
//! while it boots, and a draw never waits for a compile beyond a small
//! per-frame budget (`Drawer::wait_left`).

use super::{COLOR_FMT, HostGpu, depth_fmt, words_bytes};
use crate::hostgpu::{DiskCache, KeyLog, Lookup, Pipelines, Prio};
use crate::n3ds::gpu::fb::{ColorFmt, DepthFmt, MemRaw};
use crate::n3ds::gpu::hires::Kind;
use crate::n3ds::gpu::raster::Batch;
use crate::n3ds::gpu::state::{DrawState, NSLOT};
use crate::n3ds::gpu::texture::{Decoded, TexKind, Wrap};
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::Duration;

// Triangle block (words).
pub const TRI_WORDS: u32 = 72;
pub(crate) const T_STATE: u32 = 6;
pub(crate) const T_ORIGIN: u32 = 7;
pub(crate) const T_INVW: u32 = 9;
pub(crate) const T_DEPTH: u32 = 12;
pub(crate) const T_ATTR: u32 = 15;

// Draw state block (words).
pub const STATE_WORDS: u32 = 328;
const S_FLAGS: u32 = 0;
const S_WIDTH: u32 = 1;
const S_HEIGHT: u32 = 2;
const S_DMAX: u32 = 3;
const S_PXDIV: u32 = 4;
const S_SCISSOR: u32 = 5;
const S_NEEDTEX: u32 = 9;
const S_LOGIC: u32 = 10;
const S_LUTBASE: u32 = 11;
const S_CFMT: u32 = 12;
const S_AREF: u32 = 13;
const S_NSLOTS: u32 = 14;
const S_COMB: u32 = 16;
const S_STAGES: u32 = 20;
const S_FOG: u32 = 44;
const S_TEX: u32 = 48;
const TEX_WORDS: u32 = 16;
const S_PT: u32 = 96;
const S_LIGHT: u32 = 112;
const S_LIGHTS: u32 = 132;
const LIGHT_WORDS: u32 = 24;

const F_FLIP: u32 = 0;
const F_WBUF: u32 = 1;
const F_LOD: u32 = 2;
const F_TEX2_TC1: u32 = 3;
const F_TEX3: u32 = 4;
const F_LIGHT: u32 = 6;
const F_FOG: u32 = 7;
const F_ATEST: u32 = 8;
const F_AFUNC: u32 = 9;
const F_PIXMASK: u32 = 12;
const F_SCISSOR: u32 = 14;
const F_QUANT: u32 = 16;
const F_DSTZERO: u32 = 17;
/// Depth reads off: the test compares with 0 (in the shader).
const F_ZREAD0: u32 = 18;
const S_DFUNC: u32 = 324;
const S_BLENDZ: u32 = 15;
const S_BCONST: u32 = 19;

const U_KIND: u32 = 0;
const U_FLAGS: u32 = 1;
const U_BORDER: u32 = 2;
const U_BIAS: u32 = 3;
const U_MINL: u32 = 4;
const U_MAXL: u32 = 5;
const U_LEVELS: u32 = 6;
const U_ROWOFF: u32 = 7;
const U_W: u32 = 8;
const U_H: u32 = 9;
const KIND_NONE: u32 = 255;

// LUT block (words): lighting 24 x 256, fog 128, procedural texture.
const L_LIGHT: u32 = 0;
const L_FOG: u32 = 6144;
const L_PT_NOISE: u32 = 6272;
const L_PT_RGB: u32 = 6400;
const L_PT_ALPHA: u32 = 6528;
const L_PT_COLOR: u32 = 6656;
const L_PT_DIFF: u32 = 6912;
const LUT_WORDS: u32 = 7168;

/// `draw.wgsl` with its layout constants.
fn shader_source() -> String {
    use crate::n3ds::gpu::lighting::*;
    use crate::n3ds::gpu::state::*;
    let mut s = String::new();
    let mut c = |n: &str, v: u32| s.push_str(&format!("const {n}: u32 = {v}u;\n"));
    for (n, v) in [
        ("TRI_WORDS", TRI_WORDS),
        ("T_STATE", T_STATE),
        ("T_ORIGIN", T_ORIGIN),
        ("T_INVW", T_INVW),
        ("T_DEPTH", T_DEPTH),
        ("T_ATTR", T_ATTR),
        ("STATE_WORDS", STATE_WORDS),
        ("S_FLAGS", S_FLAGS),
        ("S_WIDTH", S_WIDTH),
        ("S_HEIGHT", S_HEIGHT),
        ("S_DMAX", S_DMAX),
        ("S_PXDIV", S_PXDIV),
        ("S_SCISSOR", S_SCISSOR),
        ("S_NEEDTEX", S_NEEDTEX),
        ("S_LOGIC", S_LOGIC),
        ("S_LUTBASE", S_LUTBASE),
        ("S_CFMT", S_CFMT),
        ("S_AREF", S_AREF),
        ("S_NSLOTS", S_NSLOTS),
        ("S_COMB", S_COMB),
        ("S_STAGES", S_STAGES),
        ("S_FOG", S_FOG),
        ("S_TEX", S_TEX),
        ("TEX_WORDS", TEX_WORDS),
        ("S_PT", S_PT),
        ("S_LIGHT", S_LIGHT),
        ("S_LIGHTS", S_LIGHTS),
        ("LIGHT_WORDS", LIGHT_WORDS),
        ("F_FLIP", F_FLIP),
        ("F_WBUF", F_WBUF),
        ("F_LOD", F_LOD),
        ("F_TEX2_TC1", F_TEX2_TC1),
        ("F_TEX3", F_TEX3),
        ("F_LIGHT", F_LIGHT),
        ("F_FOG", F_FOG),
        ("F_ATEST", F_ATEST),
        ("F_AFUNC", F_AFUNC),
        ("F_PIXMASK", F_PIXMASK),
        ("F_SCISSOR", F_SCISSOR),
        ("F_QUANT", F_QUANT),
        ("F_DSTZERO", F_DSTZERO),
        ("F_ZREAD0", F_ZREAD0),
        ("S_DFUNC", S_DFUNC),
        ("S_BLENDZ", S_BLENDZ),
        ("S_BCONST", S_BCONST),
        ("U_KIND", U_KIND),
        ("U_FLAGS", U_FLAGS),
        ("U_BORDER", U_BORDER),
        ("U_BIAS", U_BIAS),
        ("U_MINL", U_MINL),
        ("U_MAXL", U_MAXL),
        ("U_LEVELS", U_LEVELS),
        ("U_ROWOFF", U_ROWOFF),
        ("U_W", U_W),
        ("U_H", U_H),
        ("KIND_NONE", KIND_NONE),
        ("L_LIGHT", L_LIGHT),
        ("L_FOG", L_FOG),
        ("L_PT_NOISE", L_PT_NOISE),
        ("L_PT_RGB", L_PT_RGB),
        ("L_PT_ALPHA", L_PT_ALPHA),
        ("L_PT_COLOR", L_PT_COLOR),
        ("L_PT_DIFF", L_PT_DIFF),
        ("SLOT_TC0", SLOT_TC0 as u32),
        ("SLOT_TC1", SLOT_TC1 as u32),
        ("SLOT_TC0W", SLOT_TC0W as u32),
        ("SLOT_TC2", SLOT_TC2 as u32),
        ("SLOT_QUAT", SLOT_QUAT as u32),
        ("SLOT_VIEW", SLOT_VIEW as u32),
        ("LUT_D0", LUT_D0 as u32),
        ("LUT_D1", LUT_D1 as u32),
        ("LUT_FR", LUT_FR as u32),
        ("LUT_RB", LUT_RB as u32),
        ("LUT_RG", LUT_RG as u32),
        ("LUT_RR", LUT_RR as u32),
        ("LUT_SP", LUT_SP as u32),
        ("LUT_DA", LUT_DA as u32),
    ] {
        c(n, v);
    }
    s.push_str(&super::depth_const());
    s.push_str(include_str!("draw.wgsl"));
    s
}

/// The fixed-function state of a draw.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PipeKey {
    pub depth: bool,
    pub dcmp: u8,
    pub dwrite: bool,
    /// func, fail, zfail, zpass, read mask, write mask (None = off).
    pub stencil: Option<[u8; 6]>,
    /// (eq, src, dst) for RGB and alpha, PICA numbering; None = replace.
    pub blend: Option<[u8; 6]>,
    pub wmask: u8,
}

struct TexEntry {
    faces: Vec<Weak<Decoded>>,
    view: wgpu::TextureView,
    used: u64,
}

impl PipeKey {
    /// The same pipeline with every setting that cannot change the result
    /// at its default, so equivalent states share one pipeline: no depth
    /// buffer = no depth / stencil state; stencil ops that can never run
    /// or write, masks nothing reads; blend factors of min / max, of
    /// channels not written, alpha factors that mean the same for alpha
    /// (colour = alpha, saturate = one), the two constant spellings (one
    /// blend constant serves both); replace blending = no blending.
    pub fn normalized(self) -> PipeKey {
        let mut k = self;
        if !k.depth {
            k.dcmp = 1;
            k.dwrite = false;
            k.stencil = None;
        }
        k.dcmp &= 7;
        if let Some(mut s) = k.stencil {
            s[0] &= 7;
            for op in &mut s[1..4] {
                *op &= 7;
            }
            // Read mask 0: both sides compare as 0, the test is constant
            // (equal, less-equal, greater-equal pass; the rest fail).
            if s[4] == 0 && s[0] >= 2 {
                s[0] = matches!(s[0], 2 | 5 | 7) as u8;
            }
            // Never: only the fail op runs; always: it never does.
            match s[0] {
                0 => {
                    s[2] = 0;
                    s[3] = 0;
                }
                1 => s[1] = 0,
                _ => {}
            }
            // The depth test always / never passes.
            match k.dcmp {
                1 => s[2] = 0,
                0 => s[3] = 0,
                _ => {}
            }
            if s[5] == 0 {
                s[1] = 0;
                s[2] = 0;
                s[3] = 0;
            }
            if s[1..4] == [0, 0, 0] {
                s[5] = 0;
            }
            // Never / always read nothing — but wgpu turns the stencil
            // test off when both masks are 0, so never keeps a read mask.
            match s[0] {
                0 => s[4] = 0xFF,
                1 => s[4] = 0,
                _ => {}
            }
            k.stencil = if s[0] == 1 && s[5] == 0 {
                None
            } else {
                Some(s)
            };
        }
        k.wmask &= 15;
        if let Some(mut b) = k.blend {
            for (c, alpha) in [(0, false), (3, true)] {
                if b[c] > 4 {
                    b[c] = 0;
                }
                for f in &mut b[c + 1..c + 3] {
                    *f = match *f {
                        12 => 10,
                        13 => 11,
                        2 if alpha => 6,
                        3 if alpha => 7,
                        4 if alpha => 8,
                        5 if alpha => 9,
                        14 if alpha => 1,
                        f if f > 14 => 0,
                        f => f,
                    };
                }
                if matches!(b[c], 3 | 4) {
                    b[c + 1] = 1;
                    b[c + 2] = 1;
                }
                let written = if alpha { k.wmask & 8 } else { k.wmask & 7 };
                if written == 0 {
                    b[c..c + 3].copy_from_slice(&[0, 1, 0]);
                }
            }
            k.blend = (b != [0, 1, 0, 0, 1, 0]).then_some(b);
        }
        k
    }
}

impl crate::hostgpu::PipeKey for PipeKey {
    const FORMAT: u32 = 1;

    fn encode(&self, out: &mut Vec<u8>) {
        out.push(self.depth as u8 | (self.dwrite as u8) << 1);
        out.push(self.dcmp);
        out.push(self.wmask);
        for o in [self.stencil, self.blend] {
            match o {
                Some(v) => {
                    out.push(1);
                    out.extend_from_slice(&v);
                }
                None => out.extend_from_slice(&[0; 7]),
            }
        }
    }

    fn decode(b: &[u8]) -> Option<Self> {
        if b.len() != 17 || b[0] > 3 || b[1] > 7 || b[2] > 15 || b[3] > 1 || b[10] > 1 {
            return None;
        }
        let six = |at: usize| -> Option<[u8; 6]> {
            (b[at] == 1).then(|| b[at + 1..at + 7].try_into().unwrap())
        };
        Some(PipeKey {
            depth: b[0] & 1 != 0,
            dwrite: b[0] & 2 != 0,
            dcmp: b[1],
            wmask: b[2],
            stencil: six(3),
            blend: six(10),
        })
    }

    /// Stand-ins only for the depth / stencil part: a pipeline with other
    /// blending or channel writes would paint visibly wrong pixels (an
    /// opaque box for a translucent effect), so such a draw rather waits a
    /// frame or two for its own pipeline.
    fn distance(&self, o: &Self) -> Option<u32> {
        if self.depth != o.depth || self.blend != o.blend || self.wmask != o.wmask {
            return None;
        }
        Some(
            (self.dcmp != o.dcmp) as u32 * 2
                + (self.dwrite != o.dwrite) as u32 * 2
                + (self.stencil != o.stencil) as u32 * 3,
        )
    }
}

/// Builds the pipeline of a key (on the compile workers).
struct Maker {
    device: wgpu::Device,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    disk: Option<Arc<DiskCache>>,
}

/// The shader, layouts and pipelines (one set per process).
pub(crate) struct Shared {
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    pub pipes: Pipelines<PipeKey, wgpu::RenderPipeline>,
    dummy: wgpu::TextureView,
}

/// Per-renderer buffers and uploaded textures.
#[derive(Default)]
pub(crate) struct Drawer {
    tris: Option<wgpu::Buffer>,
    states: Option<wgpu::Buffer>,
    luts: Option<wgpu::Buffer>,
    textures: HashMap<Vec<usize>, TexEntry>,
    frame: u64,
    tri_words: Vec<u32>,
    /// Buffers of the GPU geometry passes.
    geo: super::geo::GeoBufs,
    /// What draws of this frame may still wait for pipelines being made
    /// (`pipe_budget`, renewed every frame; None inside = no limit).
    wait_left: Option<Option<Duration>>,
}

/// The default `pipe_budget`.
const PIPE_BUDGET: Duration = Duration::from_millis(3);

/// `pipe_budget` in ns; `EXACT` = wait for every pipeline, `UNSET` = not
/// read from the environment yet.
static BUDGET_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(UNSET);
const EXACT: u64 = u64::MAX;
const UNSET: u64 = u64::MAX - 1;

/// The longest a frame waits for pipelines being made, in total (None:
/// every draw waits for its own pipeline). A pipeline the driver has
/// cached is made in ~2 ms and is worth waiting for; a cold compile
/// (~0.1-1 s) is not — those draws use a stand-in or are left out for the
/// frames it takes instead. Default 3 ms; `N3DS_PIPE_BUDGET_MS` (`exact`
/// = None) or `set_pipe_budget` change it.
pub fn pipe_budget() -> Option<Duration> {
    use std::sync::atomic::Ordering;
    let mut ns = BUDGET_NS.load(Ordering::Relaxed);
    if ns == UNSET {
        ns = match std::env::var("N3DS_PIPE_BUDGET_MS") {
            Ok(v) if v.eq_ignore_ascii_case("exact") => EXACT,
            Ok(v) => v
                .parse::<f64>()
                .map_or(PIPE_BUDGET.as_nanos() as u64, |ms| {
                    (ms.max(0.0) * 1e6) as u64
                })
                .min(UNSET - 1),
            Err(_) => PIPE_BUDGET.as_nanos() as u64,
        };
        let _ = BUDGET_NS.compare_exchange(UNSET, ns, Ordering::Relaxed, Ordering::Relaxed);
        ns = BUDGET_NS.load(Ordering::Relaxed);
    }
    (ns != EXACT).then(|| Duration::from_nanos(ns))
}

/// Sets `pipe_budget` for every renderer of the process (None: draws wait
/// for their pipelines — exact pictures from the first frame, for tests
/// and reference captures).
pub fn set_pipe_budget(budget: Option<Duration>) {
    let ns = budget.map_or(EXACT, |d| (d.as_nanos() as u64).min(UNSET - 1));
    BUDGET_NS.store(ns, std::sync::atomic::Ordering::Relaxed);
}

fn compare(f: u8) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as C;
    match f & 7 {
        0 => C::Never,
        1 => C::Always,
        2 => C::Equal,
        3 => C::NotEqual,
        4 => C::Less,
        5 => C::LessEqual,
        6 => C::Greater,
        _ => C::GreaterEqual,
    }
}

fn stencil_op(op: u8) -> wgpu::StencilOperation {
    use wgpu::StencilOperation as O;
    match op & 7 {
        0 => O::Keep,
        1 => O::Zero,
        2 => O::Replace,
        3 => O::IncrementClamp,
        4 => O::DecrementClamp,
        5 => O::Invert,
        6 => O::IncrementWrap,
        _ => O::DecrementWrap,
    }
}

fn factor(f: u8) -> wgpu::BlendFactor {
    use wgpu::BlendFactor as B;
    match f {
        0 => B::Zero,
        1 => B::One,
        2 => B::Src,
        3 => B::OneMinusSrc,
        4 => B::Dst,
        5 => B::OneMinusDst,
        6 => B::SrcAlpha,
        7 => B::OneMinusSrcAlpha,
        8 => B::DstAlpha,
        9 => B::OneMinusDstAlpha,
        // Constant alpha: the blend constant is set to (a, a, a, a).
        10 | 12 => B::Constant,
        11 | 13 => B::OneMinusConstant,
        14 => B::SrcAlphaSaturated,
        _ => B::Zero,
    }
}

fn component(eq: u8, sf: u8, df: u8) -> wgpu::BlendComponent {
    use wgpu::BlendOperation as O;
    let operation = match eq {
        1 => O::Subtract,
        2 => O::ReverseSubtract,
        3 => O::Min,
        4 => O::Max,
        _ => O::Add,
    };
    let (src_factor, dst_factor) = if matches!(operation, O::Min | O::Max) {
        (wgpu::BlendFactor::One, wgpu::BlendFactor::One)
    } else {
        (factor(sf), factor(df))
    };
    wgpu::BlendComponent {
        src_factor,
        dst_factor,
        operation,
    }
}

impl Shared {
    /// The shader and an empty pipeline set recording its keys in `dir`
    /// (None: memory only); `disk` = the driver cache pipelines go into.
    pub fn new(
        dev: &wgpu::Device,
        dir: Option<std::path::PathBuf>,
        disk: Option<Arc<DiskCache>>,
    ) -> Shared {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("n3ds draw"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let st = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl0 = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("n3ds draw 0"),
            entries: &[st(0), st(1), st(2)],
        });
        let tx = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };
        let bgl1 = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("n3ds draw 1"),
            entries: &[tx(0), tx(1), tx(2)],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("n3ds draw"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });
        let dummy = dev
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("n3ds dummy"),
                size: wgpu::Extent3d {
                    width: 8,
                    height: 8,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR_FMT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let maker = Maker {
            device: dev.clone(),
            module,
            layout,
            disk: disk.clone(),
        };
        let pipes = Pipelines::new(
            KeyLog::new(dir, "n3ds-draw"),
            Default::default(),
            move |k: &PipeKey| maker.make(*k),
        );
        if let Some(d) = disk {
            pipes.set_idle_hook(move || {
                let _ = d.save();
            });
        }
        Shared {
            bgl0,
            bgl1,
            pipes,
            dummy,
        }
    }

    /// Makes the two pipelines every game starts with (opaque, with and
    /// without a depth buffer) and queues the others nearly every game
    /// uses (alpha-blended, the common depth tests) behind the recorded
    /// keys of the title (`begin_title`).
    pub fn warm(&self) {
        let base = |depth| PipeKey {
            depth,
            dcmp: if depth { 4 } else { 1 },
            dwrite: depth,
            stencil: None,
            blend: None,
            wmask: 15,
        };
        // Both at once: on a cold driver cache each is a whole compile.
        self.pipes.prebuild([base(false), base(true)], Prio::Urgent);
        let _ = self.pipes.wait(base(false));
        let _ = self.pipes.wait(base(true));
        let mut common = Vec::new();
        for depth in [false, true] {
            for blend in [None, Some([0, 6, 7, 0, 6, 7]), Some([0, 6, 7, 0, 1, 0])] {
                for (dcmp, dwrite) in [
                    (1, false),
                    (4, true),
                    (5, true),
                    (6, true),
                    (7, true),
                    (4, false),
                    (7, false),
                ] {
                    if !depth && (dcmp, dwrite) != (1, false) {
                        continue;
                    }
                    common.push(
                        PipeKey {
                            depth,
                            dcmp,
                            dwrite,
                            stencil: None,
                            blend,
                            wmask: 15,
                        }
                        .normalized(),
                    );
                }
            }
        }
        self.pipes.prebuild(common, Prio::Background);
    }
}

impl Maker {
    fn make(&self, key: PipeKey) -> wgpu::RenderPipeline {
        let (dev, module, layout) = (&self.device, &self.module, &self.layout);
        let t0 = std::time::Instant::now();
        let p = {
            let depth_stencil = key.depth.then(|| {
                let face = match key.stencil {
                    Some(s) => wgpu::StencilFaceState {
                        compare: compare(s[0]),
                        fail_op: stencil_op(s[1]),
                        depth_fail_op: stencil_op(s[2]),
                        pass_op: stencil_op(s[3]),
                    },
                    None => wgpu::StencilFaceState::IGNORE,
                };
                wgpu::DepthStencilState {
                    format: depth_fmt(),
                    depth_write_enabled: Some(key.dwrite),
                    depth_compare: Some(compare(key.dcmp)),
                    stencil: wgpu::StencilState {
                        front: face,
                        back: face,
                        read_mask: key.stencil.map_or(0, |s| s[4] as u32),
                        write_mask: key.stencil.map_or(0, |s| s[5] as u32),
                    },
                    bias: wgpu::DepthBiasState::default(),
                }
            });
            let blend = key.blend.map(|b| wgpu::BlendState {
                color: component(b[0], b[1], b[2]),
                alpha: component(b[3], b[4], b[5]),
            });
            let m = key.wmask;
            let mut wm = wgpu::ColorWrites::empty();
            for (bit, w) in [
                (1, wgpu::ColorWrites::RED),
                (2, wgpu::ColorWrites::GREEN),
                (4, wgpu::ColorWrites::BLUE),
                (8, wgpu::ColorWrites::ALPHA),
            ] {
                if m & bit != 0 {
                    wm |= w;
                }
            }
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("n3ds draw"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(if key.depth { "fs_depth" } else { "fs_color" }),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FMT,
                        blend,
                        write_mask: wm,
                    })],
                }),
                multiview_mask: None,
                cache: self.disk.as_ref().map(|d| d.cache()),
            })
        };
        if super::log_on() {
            eprintln!(
                "pipeline {key:?} made in {:.1} ms",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        p
    }
}

impl Drawer {
    pub fn end_frame(&mut self) {
        self.wait_left = None;
        self.frame += 1;
        let f = self.frame;
        self.textures
            .retain(|_, e| e.faces.iter().all(|w| w.strong_count() > 0) && f - e.used < 600);
    }

    /// The GPU texture of decoded `faces` (one layer each), uploaded on
    /// first use.
    fn texture(
        &mut self,
        gpu: &super::Gpu,
        faces: &[Arc<Decoded>],
        uploads: &mut u64,
    ) -> wgpu::TextureView {
        let key: Vec<usize> = faces.iter().map(|f| Arc::as_ptr(f) as usize).collect();
        if let Some(e) = self.textures.get_mut(&key) {
            if e.faces
                .iter()
                .zip(faces)
                .all(|(w, f)| w.upgrade().is_some_and(|w| Arc::ptr_eq(&w, f)))
            {
                e.used = self.frame;
                return e.view.clone();
            }
        }
        let lv0 = &faces[0].levels[0];
        let levels = faces[0].levels.len() as u32;
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("n3ds texture"),
            size: wgpu::Extent3d {
                width: lv0.w,
                height: lv0.h,
                depth_or_array_layers: faces.len() as u32,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FMT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (layer, f) in faces.iter().enumerate() {
            for (l, lv) in f.levels.iter().enumerate().take(levels as usize) {
                if lv.px.len() < (lv.w * lv.h) as usize {
                    continue;
                }
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: l as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    words_bytes(&lv.px[..(lv.w * lv.h) as usize]),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(lv.w * 4),
                        rows_per_image: Some(lv.h),
                    },
                    wgpu::Extent3d {
                        width: lv.w,
                        height: lv.h,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        *uploads += 1;
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        self.textures.insert(
            key,
            TexEntry {
                faces: faces.iter().map(Arc::downgrade).collect(),
                view: view.clone(),
                used: self.frame,
            },
        );
        view
    }
}

/// A storage buffer of at least `size` bytes starting with `bytes`.
fn buffer_with<'a>(
    gpu: &super::Gpu,
    slot: &'a mut Option<wgpu::Buffer>,
    bytes: &[u8],
    size: u64,
) -> &'a wgpu::Buffer {
    let need = (bytes.len() as u64).max(size).next_multiple_of(256).max(256);
    if slot.as_ref().is_none_or(|b| b.size() < need) {
        *slot = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("n3ds draw data"),
            size: need.next_power_of_two(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    let b = slot.as_ref().unwrap();
    if !bytes.is_empty() {
        gpu.queue.write_buffer(b, 0, bytes);
    }
    b
}

fn buffer_for<'a>(
    gpu: &super::Gpu,
    slot: &'a mut Option<wgpu::Buffer>,
    bytes: &[u8],
) -> &'a wgpu::Buffer {
    let need = (bytes.len() as u64).next_multiple_of(256).max(256);
    if slot.as_ref().is_none_or(|b| b.size() < need) {
        *slot = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("n3ds draw data"),
            size: need.next_power_of_two(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    let b = slot.as_ref().unwrap();
    gpu.queue.write_buffer(b, 0, bytes);
    b
}

fn wrap_code(w: Wrap) -> u32 {
    match w {
        Wrap::Edge => 0,
        Wrap::Border => 1,
        Wrap::Repeat => 2,
        Wrap::Mirror => 3,
    }
}

fn kind_code(k: TexKind) -> u32 {
    match k {
        TexKind::Tex2d => 0,
        TexKind::Cube => 1,
        TexKind::Shadow2d => 2,
        TexKind::Projection => 3,
        TexKind::ShadowCube => 4,
        TexKind::Disabled => KIND_NONE,
    }
}

fn fbits(v: f32) -> u32 {
    v.to_bits()
}

/// The words of one draw state for a `w` x `h` target (drawn pixels).
fn pack_state(
    st: &DrawState,
    out: &mut [u32],
    target: (u32, u32, bool),
    dfmt: Option<DepthFmt>,
    cfmt: ColorFmt,
    lut_base: u32,
    quant: bool,
    logic: u32,
    dst_zero: bool,
) {
    let (w, h, flip) = target;
    let mut flags = 0u32;
    flags |= (flip as u32) << F_FLIP;
    flags |= (st.w_buffer as u32) << F_WBUF;
    flags |= (st.lod as u32) << F_LOD;
    flags |= (st.tex2_from_tc1 as u32) << F_TEX2_TC1;
    flags |= (st.tex3_coords as u32 & 3) << F_TEX3;
    flags |= (st.light.is_some() as u32) << F_LIGHT;
    flags |= (st.fog.active() as u32) << F_FOG;
    if let Some((func, r)) = st.alpha_test {
        flags |= 1 << F_ATEST | (func as u32 & 7) << F_AFUNC;
        out[S_AREF as usize] = r as u32;
    }
    flags |= (st.pixel_mask as u32 & 3) << F_PIXMASK;
    flags |= (st.scissor.mode as u32 & 3) << F_SCISSOR;
    flags |= (quant as u32) << F_QUANT;
    flags |= (dst_zero as u32) << F_DSTZERO;
    flags |= ((dfmt.is_some() && !st.depth_read) as u32) << F_ZREAD0;
    out[S_DFUNC as usize] = st.depth_func as u32;
    let b = &st.blend;
    let mask = st
        .color_mask
        .iter()
        .enumerate()
        .fold(0u32, |m, (c, &on)| m | (on as u32) << c);
    out[S_BLENDZ as usize] = b.eq_rgb as u32 & 7
        | (b.eq_a as u32 & 7) << 4
        | (b.sf_rgb as u32 & 15) << 8
        | (b.sf_a as u32 & 15) << 12
        | (b.logic_op as u32 & 15) << 16
        | mask << 20
        | (b.enabled as u32) << 24;
    out[S_BCONST as usize] = u32::from_le_bytes(b.constant);
    out[S_FLAGS as usize] = flags;
    out[S_WIDTH as usize] = w;
    out[S_HEIGHT as usize] = h;
    out[S_DMAX as usize] = dfmt.map_or(0xFF_FFFF, |d| d.max());
    out[S_PXDIV as usize] = st.px_div.max(1) as u32;
    let sc = st.scissor;
    for (i, v) in [sc.x1, sc.y1, sc.x2, sc.y2].into_iter().enumerate() {
        out[S_SCISSOR as usize + i] = v as u32;
    }
    out[S_NEEDTEX as usize] = st.need_tex as u32;
    out[S_LOGIC as usize] = logic;
    out[S_LUTBASE as usize] = lut_base;
    out[S_CFMT as usize] = super::color_code(cfmt);
    out[S_NSLOTS as usize] = st.nslots.min(NSLOT) as u32;
    // Combiners.
    let c = &st.comb;
    out[S_COMB as usize] = u32::from_le_bytes(c.buffer_color);
    out[S_COMB as usize + 1] = c.update_rgb as u32 | (c.update_a as u32) << 8;
    out[S_COMB as usize + 2] = c.active as u32;
    for (k, s) in c.stages.iter().enumerate() {
        let b = S_STAGES as usize + k * 4;
        let n = |v: [u8; 3], sh: u32| {
            (v[0] as u32 & 15 | (v[1] as u32 & 15) << 4 | (v[2] as u32 & 15) << 8) << sh
        };
        out[b] = n(s.src_rgb, 0) | n(s.src_a, 16);
        out[b + 1] = n(s.op_rgb, 0) | n(s.op_a, 16);
        out[b + 2] = s.fn_rgb as u32 & 15
            | (s.fn_a as u32 & 15) << 8
            | (s.scale_rgb as u32 & 3) << 16
            | (s.scale_a as u32 & 3) << 24;
        out[b + 3] = u32::from_le_bytes(s.color);
    }
    // Fog.
    let f = &st.fog;
    out[S_FOG as usize] = f.mode as u32 & 7 | (f.z_flip as u32) << 8;
    out[S_FOG as usize + 1] = u32::from_le_bytes([f.color[0], f.color[1], f.color[2], 0]);
    out[S_FOG as usize + 2] = fbits(f.slope);
    out[S_FOG as usize + 3] = fbits(f.offset);
    // Procedural texture.
    if let Some(p) = &st.proc {
        let b = S_PT as usize;
        out[b] = p.clamp_u as u32 & 7
            | (p.clamp_v as u32 & 7) << 3
            | (p.rgb_func as u32 & 15) << 6
            | (p.alpha_func as u32 & 15) << 10
            | (p.separate_alpha as u32) << 14
            | (p.noise as u32) << 15
            | (p.shift_u as u32 & 3) << 16
            | (p.shift_v as u32 & 3) << 18;
        out[b + 1] = fbits(p.amp[0]);
        out[b + 2] = fbits(p.amp[1]);
        out[b + 3] = fbits(p.phase[0]);
        out[b + 4] = fbits(p.phase[1]);
        out[b + 5] = fbits(p.freq[0]);
        out[b + 6] = fbits(p.freq[1]);
        out[b + 9] = p.width;
        out[b + 10] = p.offset;
    }
    // Lighting.
    if let Some(l) = &st.light {
        let b = S_LIGHT as usize;
        out[b] = l.lights.len().min(8) as u32;
        let uses_tangent = l.inputs.iter().any(|i| i.enabled && i.select == 5);
        let rr_only = l.inputs[6].enabled && !l.inputs[5].enabled && !l.inputs[4].enabled;
        out[b + 1] = (l.shadow_enable as u32)
            | (l.fresnel as u32 & 3) << 1
            | (l.shadow_primary as u32) << 3
            | (l.shadow_secondary as u32) << 4
            | (l.shadow_invert as u32) << 5
            | (l.shadow_alpha as u32) << 6
            | (l.bump_unit as u32 & 3) << 7
            | (l.shadow_unit as u32 & 3) << 9
            | (l.clamp_highlights as u32) << 11
            | (l.bump_mode as u32 & 3) << 12
            | (l.bump_renorm as u32) << 14
            | (uses_tangent as u32) << 15
            | (rr_only as u32) << 16;
        for c in 0..3 {
            out[b + 2 + c] = fbits(l.ambient[c]);
        }
        for (k, i) in l.inputs.iter().enumerate() {
            out[b + 5 + 2 * k] =
                i.select as u32 & 7 | (i.abs as u32) << 4 | (i.enabled as u32) << 5;
            out[b + 6 + 2 * k] = fbits(i.scale);
        }
        for (k, lt) in l.lights.iter().take(8).enumerate() {
            let o = S_LIGHTS as usize + k * LIGHT_WORDS as usize;
            for (j, v) in [
                lt.specular0,
                lt.specular1,
                lt.diffuse,
                lt.ambient,
                lt.pos,
                lt.spot_neg,
            ]
            .iter()
            .enumerate()
            {
                for c in 0..3 {
                    out[o + j * 3 + c] = fbits(v[c]);
                }
            }
            out[o + 18] = lt.id as u32 & 7
                | (lt.directional as u32) << 4
                | (lt.two_sided as u32) << 5
                | (lt.geo0 as u32) << 6
                | (lt.geo1 as u32) << 7
                | (lt.shadow as u32) << 8
                | (lt.spot as u32) << 9
                | (lt.dist_atten as u32) << 10;
            out[o + 19] = fbits(lt.da_bias);
            out[o + 20] = fbits(lt.da_scale);
        }
    }
}

/// The LUT words of a state (lighting, fog, procedural texture).
fn pack_luts(st: &DrawState, out: &mut Vec<u32>) {
    let base = out.len();
    out.resize(base + LUT_WORDS as usize, 0);
    let o = &mut out[base..];
    if let Some(l) = &st.light {
        for (t, tab) in l.luts.t.iter().enumerate() {
            o[t * 256..(t + 1) * 256].copy_from_slice(tab);
        }
    }
    o[L_FOG as usize..L_FOG as usize + 128].copy_from_slice(&st.fog.lut[..]);
    if let Some(p) = &st.proc {
        let l = &p.luts;
        o[L_PT_NOISE as usize..][..128].copy_from_slice(&l.noise);
        o[L_PT_RGB as usize..][..128].copy_from_slice(&l.rgb_map);
        o[L_PT_ALPHA as usize..][..128].copy_from_slice(&l.alpha_map);
        o[L_PT_COLOR as usize..][..256].copy_from_slice(&l.color);
        o[L_PT_DIFF as usize..][..256].copy_from_slice(&l.color_diff);
    }
}

/// The pipeline key, logic mode and whether to quantize the output.
/// What `fixed_function` decided beyond the pipeline.
pub(crate) struct Ff {
    pub key: PipeKey,
    pub logic: u32,
    pub quant: bool,
    /// The colour buffer is not read (COLORBUFFER_READ off): blending /
    /// logic ops / masked channels see a zero destination, done in the
    /// shader.
    pub dst_zero: bool,
    /// A logic op that needs the destination (drawn as copy).
    pub unsupported: bool,
    pub stencil_ref: u32,
}

fn fixed_function(st: &DrawState, depth: Option<DepthFmt>, cfmt: ColorFmt) -> Ff {
    let no_alpha = matches!(cfmt, ColorFmt::Rgb8 | ColorFmt::Rgb565);
    let s = &st.stencil;
    let mut stencil_ref = s.reference as u32;
    let stencil = match depth {
        Some(DepthFmt::D24S8) if s.enabled && st.stencil_read => Some([
            s.func,
            s.op_fail,
            s.op_zfail,
            s.op_zpass,
            s.mask,
            if st.stencil_write { s.write_mask } else { 0 },
        ]),
        Some(DepthFmt::D24S8) if s.enabled => {
            // Stencil reads off: the stored value reads as 0, so the test
            // and the new values are known per draw; a new value is
            // written whole (and after a pass only when it is not 0).
            let wm = if st.stencil_write { 0xFF } else { 0 };
            if !s.passes(0) {
                stencil_ref = s.update(s.op_fail, 0) as u32;
                Some([0, 2, 0, 0, 0xFF, wm])
            } else {
                let (vp, vz) = (s.update(s.op_zpass, 0), s.update(s.op_zfail, 0));
                stencil_ref = if vp != 0 { vp } else { vz } as u32;
                Some([
                    1,
                    0,
                    if vz != 0 { 2 } else { 0 },
                    if vp != 0 { 2 } else { 0 },
                    0xFF,
                    wm,
                ])
            }
        }
        _ => None,
    };
    let needs_dst = if st.blend.enabled {
        !st.blend.is_replace()
    } else {
        st.blend.logic_op & 15 != 3
    } || st.color_mask.iter().any(|&m| !m);
    if !st.color_read && st.color_write && needs_dst {
        let key = PipeKey {
            depth: depth.is_some(),
            dcmp: if depth.is_some() && st.depth_read {
                st.depth_func
            } else {
                1
            },
            dwrite: depth.is_some() && st.depth_write,
            stencil,
            blend: None,
            wmask: if no_alpha { 7 } else { 15 },
        };
        return Ff {
            key,
            logic: 0,
            quant: true,
            dst_zero: true,
            unsupported: false,
            stencil_ref,
        };
    }
    let mut unsupported = false;
    let mut wmask = 0u8;
    if st.color_write {
        for c in 0..4 {
            if st.color_mask[c] {
                wmask |= 1 << c;
            }
        }
    }
    // The format keeps no alpha: the image's stays 255.
    if no_alpha {
        wmask &= 7;
    }
    let mut logic = 0;
    let blend = if st.blend.enabled {
        let b = &st.blend;
        (!b.is_replace()).then_some([b.eq_rgb, b.sf_rgb, b.df_rgb, b.eq_a, b.sf_a, b.df_a])
    } else {
        match st.blend.logic_op & 15 {
            0 => {
                logic = 1;
                None
            }
            4 => {
                logic = 2;
                None
            }
            5 => {
                logic = 3;
                None
            }
            6 => {
                wmask = 0;
                None
            }
            7 => {
                // !dst = 1 - dst: output one, subtract the destination.
                logic = 2;
                Some([1, 1, 1, 1, 1, 1])
            }
            3 => None,
            _ => {
                unsupported = true;
                None
            }
        }
    };
    let key = PipeKey {
        depth: depth.is_some(),
        dcmp: if depth.is_some() && st.depth_read {
            st.depth_func
        } else {
            1
        },
        dwrite: depth.is_some() && st.depth_write,
        stencil,
        blend,
        wmask,
    };
    Ff {
        key,
        logic,
        quant: blend.is_none(),
        dst_zero: false,
        unsupported,
        stencil_ref,
    }
}

/// The blend constant (RGBA in 0..1): constant alpha factors use (a, a,
/// a, a) when no constant colour factor needs the colour.
fn blend_constant(st: &DrawState) -> wgpu::Color {
    let b = &st.blend;
    let fs = [b.sf_rgb, b.df_rgb, b.sf_a, b.df_a];
    let colour = fs.iter().any(|&f| f == 10 || f == 11);
    let alpha = fs.iter().any(|&f| f == 12 || f == 13);
    let k = b.constant.map(|v| v as f64 / 255.0);
    if alpha && !colour {
        wgpu::Color {
            r: k[3],
            g: k[3],
            b: k[3],
            a: k[3],
        }
    } else {
        wgpu::Color {
            r: k[0],
            g: k[1],
            b: k[2],
            a: k[3],
        }
    }
}

/// Draws `batch` into surface `ci` (colour) / `di` (depth).
pub(crate) fn draw(h: &mut HostGpu, _raw: &MemRaw, batch: &Batch, ci: usize, di: Option<usize>) {
    let Some(t) = batch.target else { return };
    let core = h.core.clone();
    let cfmt = match h.surfs[ci].key.kind {
        Kind::Color(f) => f,
        Kind::Depth(_) => return,
    };
    let dfmt = di.and_then(|d| match h.surfs[d].key.kind {
        Kind::Depth(f) => Some(f),
        Kind::Color(_) => None,
    });
    let color_id = h.surfs[ci].id;
    let target_tex = h.surfs[ci].tex.clone();
    let (tw, th) = (target_tex.width(), target_tex.height());
    // States, their LUTs and texture bindings.
    let ns = batch.states.len();
    let mut words = vec![0u32; ns * STATE_WORDS as usize];
    let mut luts: Vec<u32> = Vec::new();
    let mut lut_keys: Vec<(usize, usize, usize)> = Vec::new();
    let mut fixed: Vec<(PipeKey, wgpu::Color, u32)> = Vec::with_capacity(ns);
    let mut binds: Vec<usize> = Vec::with_capacity(ns);
    let mut bind_groups: Vec<wgpu::BindGroup> = Vec::new();
    let mut bind_keys: HashMap<[usize; 3], usize> = HashMap::new();
    // A copy of the target when a draw samples it (feedback).
    let mut target_copy: Option<wgpu::TextureView> = None;
    for (si, st) in batch.states.iter().enumerate() {
        let lk = (
            st.light
                .as_ref()
                .map_or(0, |l| Arc::as_ptr(&l.luts) as usize),
            Arc::as_ptr(&st.fog.lut) as usize,
            st.proc
                .as_ref()
                .map_or(0, |p| Arc::as_ptr(&p.luts) as usize),
        );
        let li = match lut_keys.iter().position(|&k| k == lk) {
            Some(i) => i,
            None => {
                lut_keys.push(lk);
                pack_luts(st, &mut luts);
                lut_keys.len() - 1
            }
        };
        let ff = fixed_function(st, dfmt, cfmt);
        let key = ff.key.normalized();
        h.stats.unsupported_logic += ff.unsupported as u64;
        let out = &mut words[si * STATE_WORDS as usize..(si + 1) * STATE_WORDS as usize];
        pack_state(
            st,
            out,
            (t.width, t.height, t.flip),
            dfmt,
            cfmt,
            li as u32 * LUT_WORDS,
            ff.quant,
            ff.logic,
            ff.dst_zero,
        );
        // Texture units.
        let mut views: [Option<wgpu::TextureView>; 3] = [None, None, None];
        let mut ids = [0usize; 3];
        for u in 0..3 {
            let b = (S_TEX + u as u32 * TEX_WORDS) as usize;
            out[b + U_KIND as usize] = KIND_NONE;
            let Some(smp) = st.tex[u].as_ref() else {
                continue;
            };
            if st.need_tex >> u & 1 == 0 || smp.faces.is_empty() {
                continue;
            }
            let f0 = &smp.faces[0];
            let lv0 = &f0.levels[0];
            let mut flags = smp.mag_linear as u32
                | (smp.min_linear as u32) << 1
                | (smp.mip_linear as u32) << 2
                | wrap_code(smp.wrap_s) << 4
                | wrap_code(smp.wrap_t) << 6;
            let marker = h
                .markers
                .get(&(Arc::as_ptr(f0) as usize))
                .filter(|m| m.tex.strong_count() > 0);
            let view = match marker {
                Some(m) => {
                    let Some(i) = h.index_of(m.surf) else {
                        continue;
                    };
                    flags |= 1 << 8;
                    out[b + U_ROWOFF as usize] = m.row_off;
                    if h.surfs[i].id == color_id {
                        // Sampling the target itself: from a copy.
                        target_copy
                            .get_or_insert_with(|| copy_texture(&core.gpu, &target_tex))
                            .clone()
                    } else {
                        h.surfs[i].tex.create_view(&wgpu::TextureViewDescriptor {
                            dimension: Some(wgpu::TextureViewDimension::D2Array),
                            ..Default::default()
                        })
                    }
                }
                None => {
                    if smp.faces.iter().any(|f| {
                        f.levels.is_empty() || f.levels[0].w != lv0.w || f.levels[0].h != lv0.h
                    }) {
                        continue;
                    }
                    h.drawer
                        .texture(&core.gpu, &smp.faces, &mut h.stats.texture_uploads)
                }
            };
            out[b + U_KIND as usize] = kind_code(smp.kind);
            out[b + U_FLAGS as usize] = flags;
            out[b + U_BORDER as usize] = smp.border;
            out[b + U_BIAS as usize] = fbits(smp.bias);
            out[b + U_MINL as usize] = fbits(smp.min_level);
            out[b + U_MAXL as usize] = fbits(smp.max_level);
            out[b + U_LEVELS as usize] = f0.levels.len().max(1) as u32;
            out[b + U_W as usize] = lv0.w;
            out[b + U_H as usize] = lv0.h;
            ids[u] = Arc::as_ptr(f0) as usize;
            views[u] = Some(view);
        }
        let bi = *bind_keys.entry(ids).or_insert_with(|| {
            let v = |i: usize| views[i].clone().unwrap_or_else(|| core.draw.dummy.clone());
            let (v0, v1, v2) = (v(0), v(1), v(2));
            bind_groups.push(
                core.gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &core.draw.bgl1,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&v0),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&v1),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&v2),
                            },
                        ],
                    }),
            );
            bind_groups.len() - 1
        });
        binds.push(bi);
        fixed.push((key, blend_constant(st), ff.stencil_ref));
    }
    // Triangles.
    let mut tw_words = std::mem::take(&mut h.drawer.tri_words);
    tw_words.clear();
    tw_words.resize(batch.tris.len() * TRI_WORDS as usize, 0);
    for (tri, o) in batch
        .tris
        .iter()
        .zip(tw_words.chunks_exact_mut(TRI_WORDS as usize))
    {
        pack_tri(tri, o);
    }
    if luts.is_empty() {
        luts.push(0);
    }
    let gpu = &core.gpu;
    let d = &mut h.drawer;
    // Draws whose geometry runs here write their records after the CPU's.
    let kernels = core.geo.get().and_then(|k| k.as_ref());
    let geo_draws = if kernels.is_some() {
        batch.gpu.draws.len()
    } else {
        0
    };
    let cpu_tris = batch.tris.len() as u32;
    let cap = if geo_draws > 0 {
        super::geo::capacity(batch.gpu.tris_in)
    } else {
        0
    };
    let tri_bytes = (cpu_tris + cap) as u64 * TRI_WORDS as u64 * 4;
    let tb = buffer_with(gpu, &mut d.tris, words_bytes(&tw_words), tri_bytes).clone();
    let sbuf = buffer_for(gpu, &mut d.states, words_bytes(&words)).clone();
    let lbuf = buffer_for(gpu, &mut d.luts, words_bytes(&luts)).clone();
    d.tri_words = tw_words;
    let bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &core.draw.bgl0,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: tb.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: lbuf.as_entire_binding(),
            },
        ],
    });
    let mut enc = gpu.encoder();
    let args = kernels.filter(|_| geo_draws > 0).map(|k| {
        h.stats.geo_draws += geo_draws as u64;
        h.stats.geo_triangles += batch.gpu.tris_in as u64;
        h.stats.geo_vertices += batch.gpu.verts as u64;
        super::geo::encode(gpu, k, &mut d.geo, batch, &tb, cpu_tris, cap, &mut enc)
    });
    // Runs of triangles with the same state, cut where a GPU draw goes.
    let ats: Vec<usize> = batch.gpu.draws[..geo_draws].iter().map(|g| g.at).collect();
    let mut runs: Vec<(u32, u32, u32)> = Vec::new();
    let mut cut = 0;
    for (i, tri) in batch.tris.iter().enumerate() {
        let split = ats.get(cut).is_some_and(|&a| a == i);
        while ats.get(cut).is_some_and(|&a| a <= i) {
            cut += 1;
        }
        match runs.last_mut() {
            Some(r) if !split && r.0 == tri.state && r.2 == i as u32 => r.2 += 1,
            _ => runs.push((tri.state, i as u32, i as u32 + 1)),
        }
    }
    let gpu_states: Vec<u32> = batch.gpu.draws[..geo_draws]
        .iter()
        .map(|g| g.draw.sidx)
        .collect();
    // Pipelines: made, a stand-in while one is being made, or the run is
    // not drawn (`pipe_budget`).
    let mut pipes: Vec<Option<wgpu::RenderPipeline>> = vec![None; ns];
    let mut asked = vec![false; ns];
    for s in runs.iter().map(|r| r.0).chain(gpu_states.iter().copied()) {
        let s = s as usize;
        if std::mem::replace(&mut asked[s], true) {
            continue;
        }
        let key = fixed[s].0;
        let left = *h.drawer.wait_left.get_or_insert_with(pipe_budget);
        let t0 = std::time::Instant::now();
        let found = match left {
            Some(left) => core.draw.pipes.lookup(key, left),
            None => match core.draw.pipes.wait(key) {
                Some(p) => Lookup::Ready(p),
                None => Lookup::Missing,
            },
        };
        pipes[s] = match found {
            Lookup::Ready(p) => Some(p),
            Lookup::Substitute(k, p) => {
                if super::log_on() {
                    eprintln!("pipeline {key:?} not ready: drawn with {k:?}");
                }
                h.stats.pipeline_stand_ins += 1;
                Some(p)
            }
            Lookup::Missing => {
                if super::log_on() {
                    eprintln!("pipeline {key:?} not ready: not drawn");
                }
                h.stats.pipeline_skips += 1;
                None
            }
        };
        let waited = t0.elapsed();
        if waited > Duration::from_micros(50) {
            h.stats.pipeline_misses += 1;
            h.stats.pipeline_wait_us += waited.as_micros() as u64;
            h.drawer.wait_left = Some(left.map(|l| l.saturating_sub(waited)));
        }
    }
    h.stats.pipelines = core.draw.pipes.len() as u64;
    let dview = di.map(|i| &h.surfs[i].view);
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("n3ds batch"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &h.surfs[ci].view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: dview.map(|view| wgpu::RenderPassDepthStencilAttachment {
                view,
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
        pass.set_viewport(0.0, 0.0, tw as f32, th as f32, 0.0, 1.0);
        pass.set_bind_group(0, &bg0, &[]);
        let mut last: Option<u32> = None;
        // CPU runs and GPU draws in batch order (a GPU draw at `at` comes
        // before the CPU triangle `at`).
        let mut next_gpu = 0;
        let mut items = runs.iter().peekable();
        loop {
            let gpu_first = match (ats.get(next_gpu), items.peek()) {
                (Some(&a), Some(r)) => a <= r.1 as usize,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            let s = if gpu_first {
                gpu_states[next_gpu]
            } else {
                items.peek().unwrap().0
            };
            let Some(pipe) = &pipes[s as usize] else {
                if gpu_first {
                    next_gpu += 1;
                } else {
                    items.next();
                }
                continue;
            };
            if last != Some(s) {
                let (_, k, r) = fixed[s as usize];
                pass.set_pipeline(pipe);
                pass.set_bind_group(1, &bind_groups[binds[s as usize]], &[]);
                pass.set_blend_constant(k);
                pass.set_stencil_reference(r);
                last = Some(s);
            }
            if gpu_first {
                if let Some(args) = &args {
                    pass.draw_indirect(args, next_gpu as u64 * 16);
                }
                next_gpu += 1;
            } else {
                let &(_, a, b) = items.next().unwrap();
                pass.draw(a * 3..b * 3, 0..1);
            }
            h.stats.draw_calls += 1;
        }
    }
    gpu.queue.submit([enc.finish()]);
}

/// The record of a set-up triangle (`TRI_WORDS`, `draw.wgsl`).
pub(crate) fn pack_tri(tri: &crate::n3ds::gpu::raster::Tri, o: &mut [u32]) {
    for c in 0..3 {
        o[c * 2] = fbits(tri.pos[c][0]);
        o[c * 2 + 1] = fbits(tri.pos[c][1]);
    }
    o[T_STATE as usize] = tri.state;
    o[T_ORIGIN as usize] = fbits(tri.ox);
    o[T_ORIGIN as usize + 1] = fbits(tri.oy);
    for c in 0..3 {
        o[T_INVW as usize + c] = fbits(tri.inv_w[c]);
        o[T_DEPTH as usize + c] = fbits(tri.depth[c]);
    }
    let a = T_ATTR as usize;
    for s in 0..NSLOT {
        o[a + s] = fbits(tri.ac[s]);
        o[a + NSLOT + s] = fbits(tri.adx[s]);
        o[a + 2 * NSLOT + s] = fbits(tri.ady[s]);
    }
}

fn copy_texture(gpu: &super::Gpu, src: &wgpu::Texture) -> wgpu::TextureView {
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("n3ds target copy"),
        size: src.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FMT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut enc = gpu.encoder();
    enc.copy_texture_to_texture(src.as_image_copy(), tex.as_image_copy(), src.size());
    gpu.queue.submit([enc.finish()]);
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::gpu::regs::*;
    use crate::n3ds::gpu::state::Tables;
    use crate::n3ds::gpu::texture::TexCache;
    use crate::n3ds::mem::PhysMem;

    /// A draw state from registers: colour / depth reads and writes on,
    /// all channels written, then `f`.
    fn state(f: impl Fn(&mut Vec<u32>)) -> DrawState {
        let mut r = vec![0u32; 0x300];
        r[COLORBUFFER_READ] = 0xF;
        r[COLORBUFFER_WRITE] = 0xF;
        r[DEPTHBUFFER_READ] = 3;
        r[DEPTHBUFFER_WRITE] = 3;
        r[DEPTH_COLOR_MASK] = 1 | 4 << 4 | 0xF << 8 | 1 << 12;
        r[LOGIC_OP] = 3;
        f(&mut r);
        let mut mem = PhysMem::new(false);
        let raw = MemRaw::new(&mut mem);
        let t = Tables {
            light: Arc::default(),
            fog: Arc::new([0; 128]),
            proc: Arc::default(),
        };
        DrawState::build(&r, &t, &mut TexCache::default(), &raw, 1)
    }

    fn ff(f: impl Fn(&mut Vec<u32>), d: Option<DepthFmt>, c: ColorFmt) -> Ff {
        fixed_function(&state(f), d, c)
    }

    #[test]
    fn pipeline_keys_follow_the_fixed_function_state() {
        let d = Some(DepthFmt::D24S8);
        let base = ff(|_| {}, d, ColorFmt::Rgba8);
        assert_eq!(
            base.key,
            ff(|_| {}, d, ColorFmt::Rgba8).key,
            "same state, same pipeline"
        );
        assert_eq!(
            (
                base.key.dcmp,
                base.key.dwrite,
                base.key.blend,
                base.key.stencil,
                base.key.wmask
            ),
            (4, true, None, None, 15)
        );
        assert!(base.quant && !base.dst_zero && !base.unsupported);
        // Depth function and writes.
        let k = ff(
            |r| r[DEPTH_COLOR_MASK] = 1 | 6 << 4 | 0xF << 8,
            d,
            ColorFmt::Rgba8,
        )
        .key;
        assert_eq!((k.dcmp, k.dwrite), (6, false));
        // No depth buffer: no depth / stencil state at all.
        let k = ff(|_| {}, None, ColorFmt::Rgba8).key;
        assert_eq!(
            (k.depth, k.dcmp, k.dwrite, k.stencil),
            (false, 1, false, None)
        );
        // Alpha blending; replace blending is no blending.
        let alpha = |r: &mut Vec<u32>| {
            r[COLOR_OPERATION] = 1 << 8;
            r[BLEND_FUNC] = 6 << 16 | 7 << 20 | 6 << 24 | 7 << 28;
        };
        let k = ff(alpha, d, ColorFmt::Rgba8);
        assert_eq!(k.key.blend, Some([0, 6, 7, 0, 6, 7]));
        assert!(!k.quant, "blended output is not quantized");
        let k = ff(
            |r| {
                r[COLOR_OPERATION] = 1 << 8;
                r[BLEND_FUNC] = 1 << 16 | 1 << 24;
            },
            d,
            ColorFmt::Rgba8,
        );
        assert_eq!(k.key.blend, None);
        // Stencil only with a stencil buffer; reads off -> per-draw values.
        let st = |r: &mut Vec<u32>| {
            r[STENCIL_TEST] = 1 | 2 << 4 | 0xFF << 8 | 0x42 << 16 | 0xFF << 24;
            r[STENCIL_OP] = 2 << 8;
        };
        let k = ff(st, d, ColorFmt::Rgba8);
        assert_eq!(
            (k.key.stencil, k.stencil_ref),
            (Some([2, 0, 0, 2, 0xFF, 0xFF]), 0x42)
        );
        assert_eq!(
            ff(st, Some(DepthFmt::D24), ColorFmt::Rgba8).key.stencil,
            None
        );
        let k = ff(
            |r| {
                st(r);
                r[DEPTHBUFFER_READ] = 2;
            },
            d,
            ColorFmt::Rgba8,
        );
        assert_eq!(
            k.key.stencil.map(|s| s[0]),
            Some(0),
            "0x42 == 0 never passes"
        );
        // Colour masks; formats without alpha never write the image's alpha.
        let m = |r: &mut Vec<u32>| r[DEPTH_COLOR_MASK] = 1 | 4 << 4 | 0b1011 << 8 | 1 << 12;
        assert_eq!(ff(m, d, ColorFmt::Rgba8).key.wmask, 0b1011);
        assert_eq!(ff(m, d, ColorFmt::Rgb565).key.wmask, 0b0011);
        // Colour reads off: blending against zero happens in the shader.
        let k = ff(
            |r| {
                alpha(r);
                r[COLORBUFFER_READ] = 0;
            },
            d,
            ColorFmt::Rgba8,
        );
        assert!(k.dst_zero && k.key.blend.is_none() && k.key.wmask == 15);
        // Logic ops: NOOP masks, INVERT subtracts, AND is not supported.
        assert_eq!(ff(|r| r[LOGIC_OP] = 6, d, ColorFmt::Rgba8).key.wmask, 0);
        let k = ff(|r| r[LOGIC_OP] = 7, d, ColorFmt::Rgba8);
        assert_eq!((k.logic, k.key.blend), (2, Some([1, 1, 1, 1, 1, 1])));
        assert!(ff(|r| r[LOGIC_OP] = 1, d, ColorFmt::Rgba8).unsupported);
    }

    fn key(depth: bool, dcmp: u8, dwrite: bool) -> PipeKey {
        PipeKey {
            depth,
            dcmp,
            dwrite,
            stencil: None,
            blend: None,
            wmask: 15,
        }
    }

    #[test]
    fn equivalent_states_share_a_pipeline_key() {
        let n = |k: PipeKey| k.normalized();
        let same = |a: PipeKey, b: PipeKey| assert_eq!(n(a), n(b), "{a:?} vs {b:?}");
        let differ = |a: PipeKey, b: PipeKey| assert_ne!(n(a), n(b), "{a:?} vs {b:?}");
        let d = key(true, 4, true);
        // No depth buffer: depth and stencil settings mean nothing.
        same(
            key(false, 1, false),
            PipeKey {
                stencil: Some([3, 1, 2, 3, 0xF0, 0xFF]),
                ..key(false, 6, true)
            },
        );
        // Stencil that never writes and always passes is no stencil.
        let st = |s: [u8; 6]| PipeKey {
            stencil: Some(s),
            ..d
        };
        same(d, st([1, 0, 0, 0, 0xFF, 0xFF]));
        same(d, st([1, 2, 3, 2, 0x0F, 0]));
        // Masks and ops nothing reads or runs.
        same(st([0, 2, 3, 2, 0xFF, 0xFF]), st([0, 2, 0, 0, 0x0F, 0xFF]));
        same(st([1, 5, 2, 2, 0xFF, 0xFF]), st([1, 0, 2, 2, 0x0F, 0xFF]));
        same(st([2, 0, 0, 0, 0xFF, 0x0F]), st([2, 0, 0, 0, 0xFF, 0xFF]));
        // A test that never writes still discards fragments.
        differ(st([2, 0, 0, 0, 0xFF, 0]), d);
        same(
            PipeKey {
                dcmp: 1,
                ..st([2, 1, 3, 2, 0xFF, 0xFF])
            },
            PipeKey {
                dcmp: 1,
                ..st([2, 1, 0, 2, 0xFF, 0xFF])
            },
        );
        differ(st([2, 0, 0, 2, 0xFF, 0xFF]), st([4, 0, 0, 2, 0xFF, 0xFF]));
        differ(st([2, 0, 0, 2, 0xFF, 0xFF]), st([2, 0, 0, 2, 0x0F, 0xFF]));
        differ(st([2, 0, 3, 2, 0xFF, 0xFF]), st([2, 0, 0, 2, 0xFF, 0xFF]));
        differ(st([0, 1, 0, 0, 0xFF, 0xFF]), d);
        // A never-passing test that writes nothing must stay a test: wgpu
        // drops the stencil test when both masks are 0.
        for rm in [0x01, 0x80, 0xFF] {
            let k = n(st([0, 2, 0, 0, rm, 0]));
            let s = k.stencil.expect("never passes");
            assert!(s[4] != 0 || s[5] != 0, "{k:?}");
            same(st([0, 2, 0, 0, rm, 0]), st([0, 0, 0, 0, 0xFF, 0]));
        }
        // A zero read mask makes the test constant: never both masks 0
        // unless the test always passes.
        same(st([4, 0, 0, 2, 0, 0xFF]), st([0, 0, 0, 0, 0xFF, 0]));
        same(st([5, 0, 0, 2, 0, 0xFF]), st([1, 0, 0, 2, 0, 0xFF]));
        same(st([7, 0, 0, 0, 0, 0]), d);
        assert!(n(st([3, 0, 0, 0, 0, 0])).stencil.is_some_and(|s| s[4] != 0));
        // Blending.
        let bl = |b: [u8; 6], wmask: u8| PipeKey {
            blend: Some(b),
            wmask,
            ..d
        };
        same(d, bl([0, 1, 0, 0, 1, 0], 15));
        same(bl([3, 6, 7, 4, 2, 9], 15), bl([3, 1, 1, 4, 0, 0], 15));
        same(bl([0, 6, 7, 0, 2, 3], 15), bl([0, 6, 7, 0, 6, 7], 15));
        same(bl([0, 6, 7, 0, 14, 5], 15), bl([0, 6, 7, 0, 1, 9], 15));
        same(
            bl([0, 12, 13, 0, 12, 13], 15),
            bl([0, 10, 11, 0, 10, 11], 15),
        );
        same(bl([0, 15, 1, 0, 1, 0], 15), bl([0, 0, 1, 0, 1, 0], 15));
        // Channels not written: their blending means nothing.
        same(bl([0, 6, 7, 0, 6, 7], 0), PipeKey { wmask: 0, ..d });
        same(bl([0, 6, 7, 0, 6, 7], 7), bl([0, 6, 7, 2, 4, 4], 7));
        same(bl([1, 6, 7, 0, 1, 0], 8), PipeKey { wmask: 8, ..d });
        differ(bl([0, 6, 7, 0, 6, 7], 15), bl([1, 6, 7, 0, 6, 7], 15));
        differ(bl([0, 2, 7, 0, 6, 7], 15), bl([0, 6, 7, 0, 6, 7], 15));
        differ(d, key(true, 5, true));
        differ(d, key(true, 4, false));
        differ(d, key(false, 1, false));
        differ(d, PipeKey { wmask: 7, ..d });
    }

    /// Random keys: normalizing twice changes nothing more, and the
    /// recorded form reads back.
    #[test]
    fn pipeline_keys_round_trip_and_normalize_once() {
        use crate::hostgpu::PipeKey as _;
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut r = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % m) as u8
        };
        for _ in 0..5000 {
            let (depth, dcmp, dwrite, wmask) = (r(2) == 1, r(8), r(2) == 1, r(16));
            let st = [8, 8, 8, 8, 256, 256].map(|l| r(l));
            let bl = [5, 15, 15, 5, 15, 15].map(|l| r(l));
            let k = PipeKey {
                depth,
                dcmp,
                dwrite,
                stencil: (r(2) == 1).then_some(st),
                blend: (r(2) == 1).then_some(bl),
                wmask,
            };
            let n = k.normalized();
            assert_eq!(n.normalized(), n, "{k:?}");
            // wgpu runs no stencil test when both masks are 0: only a
            // test that always passes and never writes may get there.
            if let Some(s) = n.stencil {
                assert!(s[4] != 0 || s[5] != 0, "{k:?} -> {n:?}");
            }
            let mut b = Vec::new();
            n.encode(&mut b);
            assert_eq!(PipeKey::decode(&b), Some(n));
            assert_eq!(n.distance(&n), Some(0));
        }
        assert_eq!(PipeKey::decode(&[0; 16]), None);
    }

    #[test]
    fn stand_ins_never_change_blending_or_written_channels() {
        use crate::hostgpu::PipeKey as _;
        let d = key(true, 4, true);
        let blended = PipeKey {
            blend: Some([0, 6, 7, 0, 6, 7]),
            ..d
        };
        assert_eq!(d.distance(&blended), None);
        assert_eq!(d.distance(&PipeKey { wmask: 0, ..d }), None);
        assert_eq!(d.distance(&key(false, 1, false)), None);
        assert!(d.distance(&key(true, 5, true)).is_some());
        let stencil = PipeKey {
            stencil: Some([2, 0, 0, 2, 0xFF, 0xFF]),
            ..d
        };
        assert!(
            d.distance(&key(true, 5, true)).unwrap() < d.distance(&stencil).unwrap(),
            "a depth test difference is the smaller error"
        );
    }

    #[test]
    fn shader_source_has_every_layout_constant() {
        let s = shader_source();
        for name in [
            "TRI_WORDS",
            "STATE_WORDS",
            "S_DFUNC",
            "F_ZREAD0",
            "L_PT_DIFF",
            "LUT_DA",
            "DEPTH_EXACT",
        ] {
            assert!(s.contains(&format!("const {name}")), "{name}");
        }
        assert!((S_DFUNC as usize) < STATE_WORDS as usize);
        assert!(S_LIGHTS + 8 * LIGHT_WORDS <= S_DFUNC);
        assert!((T_ATTR as usize) + 3 * NSLOT <= TRI_WORDS as usize);
    }
}
