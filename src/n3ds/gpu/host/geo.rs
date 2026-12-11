//! Geometry on the GPU: a batch's `GpuDraw`s (dense draws whose vertex
//! program cannot see the previous vertex, `shader::carry`) are fetched,
//! shaded, assembled, clipped and set up by `geo.wgsl`, which writes the
//! same triangle records the CPU path packs for `draw.wgsl`. Nothing goes
//! back to the CPU: the triangle counts become indirect draws.
//!
//! Passes (one compute pass, before the batch's render pass):
//! 1. `vs_main`, one invocation per vertex of every draw (dense draws
//!    shade `lo..=hi` once, as on the CPU): attribute fetch from the
//!    copied vertex memory, the vertex program (interpreted: one shader
//!    for every program, nothing to compile when a game loads a new one),
//!    the output map.
//! 2. `tri_count`, per input triangle: clip (positions only) and count
//!    the set-up triangles; prefix sums per block of 256.
//! 3. `scan_blocks`: block offsets, then each draw's indirect arguments.
//! 4. `tri_emit`: clip and set up again, writing the records in order.
//!
//! The input is one word buffer: header, draw descriptors, programs and
//! uniforms (once per distinct `Arc`), index slots, vertex memory.

use super::Gpu;
use super::draw::{T_ATTR, T_DEPTH, T_INVW, T_ORIGIN, T_STATE, TRI_WORDS};
use crate::hostgpu::DiskCache;
use crate::n3ds::gpu::geoqueue::GpuGeo;
use crate::n3ds::gpu::num::{EXP_C, INV_LN2, LN2, LOG_C, SQRT2};
use crate::n3ds::gpu::raster::Batch;
use crate::n3ds::gpu::shader::{Instr, Op, REG_OUT, STEP_LIMIT};
use crate::n3ds::gpu::state::{NSLOT, SLOT_SEM};
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;

// Header words.
const H_ZERO: u32 = 0;
const H_NDRAW: u32 = 1;
const H_NVERT: u32 = 2;
const H_NTRI: u32 = 3;
const H_DESC: u32 = 4;
/// Byte offset of the vertex memory in the buffer.
const H_BLOB: u32 = 5;
/// First triangle record the draws write.
const H_TBASE: u32 = 6;
/// Records they may write.
const H_CAP: u32 = 7;
const H_NBLOCK: u32 = 8;
const HEADER_WORDS: usize = 16;

// Draw descriptor words.
const D_VBASE: u32 = 0;
const D_VCOUNT: u32 = 1;
const D_TBASE: u32 = 2;
const D_TCOUNT: u32 = 3;
const D_SLOTS: u32 = 4;
const D_NSLOTS: u32 = 5;
const D_MODE: u32 = 6;
const D_PROG: u32 = 7;
const D_PLEN: u32 = 8;
const D_ENTRY: u32 = 9;
const D_UNI: u32 = 10;
const D_BOOLS: u32 = 11;
const D_INTS: u32 = 12;
const D_LCOUNT: u32 = 16;
const D_PERM: u32 = 17;
const D_NBUF: u32 = 19;
/// 12 buffers x (blob offset of the first vertex, stride, count | first
/// component << 8).
const D_BUFS: u32 = 20;
/// Components: attribute | type << 4 | count << 6 | offset << 9.
const D_COMPS: u32 = 56;
const D_DEF: u32 = 80;
const D_OUTMAP: u32 = 144;
/// half w, half h, x, y, depth scale, depth offset, user plane on, plane.
const D_VP: u32 = 150;
const D_STATE: u32 = 161;
const D_CULL: u32 = 162;
const D_FLAT: u32 = 163;
/// mode, x1, y1, x2, y2.
const D_SCISSOR: u32 = 164;
const D_NSLOT: u32 = 169;
const D_WIDTH: u32 = 170;
const D_HEIGHT: u32 = 171;
const DESC_WORDS: usize = 176;

const _: () = assert!(D_COMPS as usize - D_BUFS as usize >= 3 * 12);
const _: () = assert!(D_DEF as usize - D_COMPS as usize >= crate::n3ds::gpu::geoqueue::GPU_COMPS);

/// The WGSL: layout constants, op numbers and tables, then `geo.wgsl`.
pub(crate) fn source() -> String {
    let mut s = String::new();
    let consts = [
        ("H_ZERO", H_ZERO),
        ("H_NDRAW", H_NDRAW),
        ("H_NVERT", H_NVERT),
        ("H_NTRI", H_NTRI),
        ("H_DESC", H_DESC),
        ("H_BLOB", H_BLOB),
        ("H_TBASE", H_TBASE),
        ("H_CAP", H_CAP),
        ("H_NBLOCK", H_NBLOCK),
        ("D_VBASE", D_VBASE),
        ("D_VCOUNT", D_VCOUNT),
        ("D_TBASE", D_TBASE),
        ("D_TCOUNT", D_TCOUNT),
        ("D_SLOTS", D_SLOTS),
        ("D_NSLOTS", D_NSLOTS),
        ("D_MODE", D_MODE),
        ("D_PROG", D_PROG),
        ("D_PLEN", D_PLEN),
        ("D_ENTRY", D_ENTRY),
        ("D_UNI", D_UNI),
        ("D_BOOLS", D_BOOLS),
        ("D_INTS", D_INTS),
        ("D_LCOUNT", D_LCOUNT),
        ("D_PERM", D_PERM),
        ("D_NBUF", D_NBUF),
        ("D_BUFS", D_BUFS),
        ("D_COMPS", D_COMPS),
        ("D_DEF", D_DEF),
        ("D_OUTMAP", D_OUTMAP),
        ("D_VP", D_VP),
        ("D_STATE", D_STATE),
        ("D_CULL", D_CULL),
        ("D_FLAT", D_FLAT),
        ("D_SCISSOR", D_SCISSOR),
        ("D_NSLOT", D_NSLOT),
        ("D_WIDTH", D_WIDTH),
        ("D_HEIGHT", D_HEIGHT),
        ("DESC_WORDS", DESC_WORDS as u32),
        ("TRI_WORDS", TRI_WORDS),
        ("T_STATE", T_STATE),
        ("T_ORIGIN", T_ORIGIN),
        ("T_INVW", T_INVW),
        ("T_DEPTH", T_DEPTH),
        ("T_ATTR", T_ATTR),
        ("NSLOT", NSLOT as u32),
        ("STEP_LIMIT", STEP_LIMIT),
    ];
    for (n, v) in consts {
        let _ = writeln!(s, "const {n}: u32 = {v}u;");
    }
    let ops = [
        ("OP_ADD", Op::Add),
        ("OP_DP3", Op::Dp3),
        ("OP_DP4", Op::Dp4),
        ("OP_DPH", Op::Dph),
        ("OP_DST", Op::Dst),
        ("OP_EX2", Op::Ex2),
        ("OP_LG2", Op::Lg2),
        ("OP_LITP", Op::Litp),
        ("OP_MUL", Op::Mul),
        ("OP_SGE", Op::Sge),
        ("OP_SLT", Op::Slt),
        ("OP_FLR", Op::Flr),
        ("OP_MAX", Op::Max),
        ("OP_MIN", Op::Min),
        ("OP_RCP", Op::Rcp),
        ("OP_RSQ", Op::Rsq),
        ("OP_MOVA", Op::Mova),
        ("OP_MOV", Op::Mov),
        ("OP_BREAK", Op::Break),
        ("OP_END", Op::End),
        ("OP_BREAKC", Op::Breakc),
        ("OP_CALL", Op::Call),
        ("OP_CALLC", Op::Callc),
        ("OP_CALLU", Op::Callu),
        ("OP_IFU", Op::Ifu),
        ("OP_IFC", Op::Ifc),
        ("OP_LOOP", Op::Loop),
        ("OP_JMPC", Op::Jmpc),
        ("OP_JMPU", Op::Jmpu),
        ("OP_CMP", Op::Cmp),
        ("OP_MAD", Op::Mad),
    ];
    for (n, op) in ops {
        let _ = writeln!(s, "const {n}: u32 = {}u;", op as u32);
    }
    // f32 literals that parse back to the same bits.
    let f = |x: f32| format!("{x:?}f");
    let list = |v: &[f32]| v.iter().map(|&x| f(x)).collect::<Vec<_>>().join(", ");
    let _ = writeln!(s, "const C_LN2: f32 = {};", f(LN2));
    let _ = writeln!(s, "const C_INV_LN2: f32 = {};", f(INV_LN2));
    let _ = writeln!(s, "const C_SQRT2: f32 = {};", f(SQRT2));
    let _ = writeln!(
        s,
        "var<private> exp_c: array<f32, 9> = array<f32, 9>({});",
        list(&EXP_C)
    );
    let _ = writeln!(
        s,
        "var<private> log_c: array<f32, 6> = array<f32, 6>({});",
        list(&LOG_C)
    );
    let sem: Vec<String> = SLOT_SEM.iter().map(|v| format!("{v}u")).collect();
    let _ = writeln!(
        s,
        "var<private> slot_sem: array<u32, {NSLOT}> = array<u32, {NSLOT}>({});",
        sem.join(", ")
    );
    s.push_str(include_str!("geo.wgsl"));
    s
}

/// The compiled passes.
pub(crate) struct Kernels {
    bgl: wgpu::BindGroupLayout,
    vs: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    blocks: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
}

impl Kernels {
    /// Compiles the shader (None if it fails: the CPU keeps the geometry).
    pub fn new(dev: &wgpu::Device, disk: Option<&DiskCache>) -> Option<Kernels> {
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("n3ds geometry"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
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
            label: Some("n3ds geometry"),
            entries: &[
                entry(0, true),
                entry(1, false),
                entry(2, false),
                entry(3, false),
                entry(4, false),
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("n3ds geometry"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = |e: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("n3ds geometry"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(e),
                compilation_options: Default::default(),
                cache: disk.map(|d| d.cache()),
            })
        };
        let k = Kernels {
            vs: pipe("vs_main"),
            count: pipe("tri_count"),
            blocks: pipe("scan_blocks"),
            emit: pipe("tri_emit"),
            bgl,
        };
        match super::block_on(scope.pop()) {
            None => Some(k),
            Some(e) => {
                if super::log_on() {
                    eprintln!("geometry kernels: {e}");
                }
                None
            }
        }
    }
}

/// Buffers reused from batch to batch.
#[derive(Default)]
pub(crate) struct GeoBufs {
    input: Option<wgpu::Buffer>,
    verts: Option<wgpu::Buffer>,
    scan: Option<wgpu::Buffer>,
    args: Option<wgpu::Buffer>,
    words: Vec<u32>,
}

fn sized<'a>(
    gpu: &Gpu,
    slot: &'a mut Option<wgpu::Buffer>,
    bytes: u64,
    usage: wgpu::BufferUsages,
    label: &str,
) -> &'a wgpu::Buffer {
    let need = bytes.next_multiple_of(256).max(256);
    if slot.as_ref().is_none_or(|b| b.size() < need) {
        *slot = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: need.next_power_of_two(),
            usage,
            mapped_at_creation: false,
        }));
    }
    slot.as_ref().unwrap()
}

/// The words of one instruction (`geo.wgsl` `run_program`).
fn pack_instr(i: &Instr, out: &mut Vec<u32>) {
    let dst = if i.dst as usize >= REG_OUT {
        i.dst as u32 - REG_OUT as u32 + 32
    } else {
        i.dst as u32
    };
    out.push(i.op as u32 | dst << 8 | (i.src[0] as u32) << 16 | (i.src[1] as u32) << 24);
    out.push(
        i.src[2] as u32
            | (i.idx as u32 & 3) << 8
            | (i.idx_src as u32 & 3) << 10
            | (i.mask as u32 & 15) << 12
            | (i.neg as u32 & 7) << 16
            | (i.cond as u32) << 20
            | (i.uid as u32 & 15) << 28,
    );
    out.push(i.swz[0] as u32 | (i.swz[1] as u32) << 8 | (i.swz[2] as u32) << 16);
    out.push(i.fdst as u32 | (i.num as u32) << 16);
}

/// Most triangle records the batch's GPU draws may write after the CPU's
/// (`tris_in` assembled): clipping turns one into several only at the
/// view's edges, while most of a scene's triangles draw one or none.
pub(crate) fn capacity(tris_in: usize) -> u32 {
    (tris_in + (tris_in / 2).max(8192)) as u32
}

/// Records the geometry passes of the batch's GPU draws into `enc`:
/// triangle records from `base` on in `tris` (at most `cap`). Returns the
/// indirect draw arguments (16 bytes per draw, in order).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode(
    gpu: &Gpu,
    k: &Kernels,
    b: &mut GeoBufs,
    batch: &Batch,
    tris: &wgpu::Buffer,
    base: u32,
    cap: u32,
    enc: &mut wgpu::CommandEncoder,
) -> wgpu::Buffer {
    let g: &GpuGeo = &batch.gpu;
    let t = batch.target.expect("a batch with draws has a target");
    let nd = g.draws.len();
    let w = &mut b.words;
    w.clear();
    w.resize(HEADER_WORDS + nd * DESC_WORDS, 0);
    let mut progs: HashMap<usize, u32> = HashMap::new();
    let mut unis: HashMap<usize, u32> = HashMap::new();
    let (mut vbase, mut tbase) = (0u32, 0u32);
    for (i, gd) in g.draws.iter().enumerate() {
        let d = &gd.draw;
        let st = &batch.states[d.sidx as usize];
        let prog = match progs.get(&(Arc::as_ptr(&d.prog) as usize)) {
            Some(&at) => at,
            None => {
                let at = w.len() as u32;
                for ins in &d.prog.instrs {
                    pack_instr(ins, w);
                }
                progs.insert(Arc::as_ptr(&d.prog) as usize, at);
                at
            }
        };
        let uni = match unis.get(&(Arc::as_ptr(&d.uniforms) as usize)) {
            Some(&at) => at,
            None => {
                let at = w.len() as u32;
                w.extend(d.uniforms.iter().flatten().map(|f| f.to_bits()));
                unis.insert(Arc::as_ptr(&d.uniforms) as usize, at);
                at
            }
        };
        let slots = w.len() as u32;
        w.extend(
            g.indices[d.idx.0..d.idx.1]
                .iter()
                .map(|&ix| ix.wrapping_sub(d.lo)),
        );
        let o = HEADER_WORDS + i * DESC_WORDS;
        let desc = &mut w[o..o + DESC_WORDS];
        let mut put = |at: u32, v: u32| desc[at as usize] = v;
        put(D_VBASE, vbase);
        put(D_VCOUNT, d.span as u32);
        put(D_TBASE, tbase);
        put(D_TCOUNT, gd.tris);
        put(D_SLOTS, slots);
        put(D_NSLOTS, (d.idx.1 - d.idx.0) as u32);
        put(D_MODE, d.mode as u32);
        put(D_PROG, prog);
        put(D_PLEN, d.prog.instrs.len() as u32);
        put(D_ENTRY, d.entry as u32);
        put(D_UNI, uni);
        put(D_BOOLS, d.iu.bools as u32);
        for (k, v) in d.iu.ints.iter().enumerate() {
            put(D_INTS + k as u32, u32::from_le_bytes(*v));
        }
        let inp = &gd.input;
        put(D_LCOUNT, inp.count as u32);
        for (k, &p) in inp.perm.iter().enumerate() {
            let at = D_PERM + k as u32 / 8;
            let v = desc[at as usize] | (p as u32 & 15) << (4 * (k % 8));
            desc[at as usize] = v;
        }
        let mut put = |at: u32, v: u32| desc[at as usize] = v;
        put(D_NBUF, inp.bufs.len() as u32);
        let mut first = 0u32;
        for (k, buf) in inp.bufs.iter().enumerate() {
            let at = D_BUFS + 3 * k as u32;
            put(at, buf.at);
            put(at + 1, buf.stride);
            put(at + 2, buf.comps.len() as u32 | first << 8);
            for &(attr, off, ty, n) in &buf.comps {
                put(
                    D_COMPS + first,
                    attr as u32 & 15 | (ty as u32 & 3) << 4 | (n as u32 & 7) << 6 | off << 9,
                );
                first += 1;
            }
        }
        for (k, v) in inp.defaults.iter().flatten().enumerate() {
            put(D_DEF + k as u32, v.to_bits());
        }
        let om = d.outmap.entries();
        for (s, &(r, c)) in om.iter().enumerate() {
            let e = if r == 0xFF {
                0xFF
            } else {
                (r as u32 & 15) << 2 | c as u32 & 3
            };
            let at = (D_OUTMAP + s as u32 / 4) as usize;
            desc[at] |= e << (8 * (s % 4));
        }
        let mut put = |at: u32, v: u32| desc[at as usize] = v;
        let vp = &d.vp;
        for (k, v) in [
            vp.half_w,
            vp.half_h,
            vp.x,
            vp.y,
            vp.depth_scale,
            vp.depth_offset,
        ]
        .iter()
        .enumerate()
        {
            put(D_VP + k as u32, v.to_bits());
        }
        put(D_VP + 6, vp.clip.is_some() as u32);
        if let Some(c) = vp.clip {
            for (k, v) in c.iter().enumerate() {
                put(D_VP + 7 + k as u32, v.to_bits());
            }
        }
        put(D_STATE, d.sidx);
        put(D_CULL, st.cull as u32);
        put(D_FLAT, st.flat as u32);
        let sc = &st.scissor;
        put(D_SCISSOR, sc.mode as u32);
        put(D_SCISSOR + 1, sc.x1 as u32);
        put(D_SCISSOR + 2, sc.y1 as u32);
        put(D_SCISSOR + 3, sc.x2 as u32);
        put(D_SCISSOR + 4, sc.y2 as u32);
        put(D_NSLOT, st.nslots as u32);
        put(D_WIDTH, t.width);
        put(D_HEIGHT, t.height);
        vbase += d.span as u32;
        tbase += gd.tris;
    }
    // Vertex memory after the words (written as it is).
    let blob_at = (w.len() * 4) as u32;
    let blob = &g.blob.bytes;
    let nblock = tbase.div_ceil(256);
    w[H_ZERO as usize] = 0;
    w[H_NDRAW as usize] = nd as u32;
    w[H_NVERT as usize] = vbase;
    w[H_NTRI as usize] = tbase;
    w[H_DESC as usize] = HEADER_WORDS as u32;
    w[H_BLOB as usize] = blob_at;
    w[H_TBASE as usize] = base;
    w[H_CAP as usize] = cap;
    w[H_NBLOCK as usize] = nblock;
    let bytes = super::words_bytes(w);
    let s = wgpu::BufferUsages::STORAGE;
    let blob_len = (blob.len() as u64).next_multiple_of(4);
    let input = sized(
        gpu,
        &mut b.input,
        bytes.len() as u64 + blob_len,
        s | wgpu::BufferUsages::COPY_DST,
        "n3ds geometry input",
    )
    .clone();
    gpu.queue.write_buffer(&input, 0, bytes);
    if blob_len > 0 {
        // Writes are whole words: the tail padded.
        let whole = blob.len() / 4 * 4;
        if whole > 0 {
            gpu.queue
                .write_buffer(&input, blob_at as u64, &blob[..whole]);
        }
        if whole < blob.len() {
            let mut tail = [0u8; 4];
            tail[..blob.len() - whole].copy_from_slice(&blob[whole..]);
            gpu.queue
                .write_buffer(&input, (blob_at as usize + whole) as u64, &tail);
        }
    }
    let s = s | wgpu::BufferUsages::COPY_SRC;
    let verts = sized(gpu, &mut b.verts, vbase as u64 * 96, s, "n3ds vertices").clone();
    let scan = sized(
        gpu,
        &mut b.scan,
        (tbase + nblock + 1) as u64 * 4,
        s,
        "n3ds triangle offsets",
    )
    .clone();
    let args = sized(
        gpu,
        &mut b.args,
        (nd as u64 * 4 + 1) * 4,
        s | wgpu::BufferUsages::INDIRECT,
        "n3ds indirect draws",
    )
    .clone();
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("n3ds geometry"),
        layout: &k.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: verts.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: scan.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tris.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: args.as_entire_binding(),
            },
        ],
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("n3ds geometry"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, &bg, &[]);
    pass.set_pipeline(&k.vs);
    pass.dispatch_workgroups(vbase.div_ceil(64).max(1), 1, 1);
    pass.set_pipeline(&k.count);
    pass.dispatch_workgroups(nblock.max(1), 1, 1);
    pass.set_pipeline(&k.blocks);
    pass.dispatch_workgroups(1, 1, 1);
    pass.set_pipeline(&k.emit);
    pass.dispatch_workgroups(nblock.max(1), 1, 1);
    drop(pass);
    args
}

#[cfg(test)]
mod tests {
    //! The GPU geometry against the CPU's: vertex outputs bit for bit,
    //! clipping and setup (triangle counts, corners, origins exact; the
    //! attribute planes within float error). Skipped without an adapter.

    use super::*;
    use crate::n3ds::gpu::fb::MemRaw;
    use crate::n3ds::gpu::geometry::{Loader, OutMap};
    use crate::n3ds::gpu::geoqueue::{GeoDraw, GeoQueue, GpuDraw};
    use crate::n3ds::gpu::pool::Pool;
    use crate::n3ds::gpu::raster::{Batch, Target};
    use crate::n3ds::gpu::regs::*;
    use crate::n3ds::gpu::shader::asm::*;
    use crate::n3ds::gpu::shader::{IntUniforms, ShaderSetup, Unit};
    use crate::n3ds::gpu::state::{DrawState, Scissor, Tables, Viewport};
    use crate::n3ds::gpu::texture::TexCache;
    use crate::n3ds::mem::{PhysMem, VRAM_BASE};

    /// The shader compiles on the machine's adapter (skipped without one).
    #[test]
    fn the_kernels_compile() {
        let Ok(c) = super::super::core() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let k = Kernels::new(&c.gpu.device, None);
        assert!(
            k.is_some(),
            "geometry kernels failed (N3DS_HOST_LOG=1 shows why)"
        );
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u32) -> u32 {
            (self.next() % n as u64) as u32
        }
        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
        fn one_in(&mut self, n: u32) -> bool {
            self.below(n) == 0
        }
    }

    const VB: u32 = VRAM_BASE + 0x1000;
    const STRIDE: u32 = 40;

    /// Loader registers: buffer 0 at `VB`, stride 40: attr 0 / 1 float x4,
    /// attr 2 short x2, attr 3 byte x3; attr 4 fixed; inputs = attributes.
    fn loader_regs() -> Vec<u32> {
        let mut r = vec![0u32; 0x300];
        r[ATTRIBBUFFERS_LOC] = VRAM_BASE >> 3;
        r[ATTRIBBUFFERS_FORMAT_LOW] = 0xF | 0xF << 4 | 6 << 8 | 8 << 12;
        r[ATTRIBBUFFERS_FORMAT_HIGH] = 4 << 28 | 1 << 20;
        r[ATTRIBBUFFER0_OFFSET] = VB - VRAM_BASE;
        r[ATTRIBBUFFER0_OFFSET + 1] = 0x3210;
        r[ATTRIBBUFFER0_OFFSET + 2] = 4 << 28 | STRIDE << 16;
        r[VSH_BASE + SH_PERMUTATION_LOW] = 0x43210;
        // o0-o5 -> semantics 0-23 in order.
        r[SH_OUTMAP_TOTAL] = 6;
        for o in 0..6 {
            let b = 4 * o as u32;
            r[SH_OUTMAP_O0 + o] = b | (b + 1) << 8 | (b + 2) << 16 | (b + 3) << 24;
        }
        r
    }

    fn special(rng: &mut Rng) -> f32 {
        match rng.below(12) {
            0 => 0.0,
            1 => -0.0,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            4 => f32::NAN,
            5 => 1e-15,
            6 => -3e18,
            7 => 1.0,
            _ => rng.f(-4.0, 4.0),
        }
    }

    /// Writes `n` vertices: positions from `pos`, the rest random.
    fn write_vertices(
        mem: &mut PhysMem,
        rng: &mut Rng,
        n: u32,
        pos: &dyn Fn(&mut Rng) -> [f32; 4],
    ) {
        for i in 0..n {
            let a = (VB - VRAM_BASE + i * STRIDE) as usize;
            let p = pos(rng);
            let col = [0; 4].map(|_| {
                if rng.one_in(6) {
                    special(rng)
                } else {
                    rng.f(0.0, 1.0)
                }
            });
            for (k, v) in p.iter().chain(col.iter()).enumerate() {
                mem.vram[a + 4 * k..a + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
            }
            for k in 0..2 {
                let v = rng.next() as i16;
                mem.vram[a + 32 + 2 * k..a + 34 + 2 * k].copy_from_slice(&v.to_le_bytes());
            }
            for k in 0..3 {
                mem.vram[a + 36 + k] = rng.next() as u8;
            }
        }
    }

    fn program(code: &[u32], descs: &[u32]) -> Arc<crate::n3ds::gpu::shader::Program> {
        let mut s = ShaderSetup::default();
        s.set_code_index(0);
        for &w in code {
            s.push_code(w);
        }
        s.set_opdesc_index(0);
        for &d in descs {
            s.push_opdesc(d);
        }
        s.program()
    }

    fn state(rng: &mut Rng, w: u32, h: u32) -> DrawState {
        let mut mem = PhysMem::new(false);
        let raw = MemRaw::new(&mut mem);
        let t = Tables {
            light: Arc::default(),
            fog: Arc::new([0; 128]),
            proc: Arc::default(),
        };
        let mut st = DrawState::build(&vec![0u32; 0x300], &t, &mut TexCache::default(), &raw, 1);
        st.cull = rng.below(3) as u8;
        st.flat = rng.one_in(4);
        st.nslots = 4 + rng.below(15) as usize;
        if rng.one_in(3) {
            let x1 = rng.below(w / 2) as i32;
            let y1 = rng.below(h / 2) as i32;
            st.scissor = Scissor {
                mode: 3,
                x1,
                y1,
                x2: x1 + rng.below(w / 2) as i32,
                y2: y1 + rng.below(h / 2) as i32,
            };
        }
        st
    }

    /// Runs the geometry passes of `batch` and reads back (vertices,
    /// triangle records, indirect arguments). None without a GPU.
    fn run_gpu(batch: &Batch) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let c = super::super::core().ok()?;
        assert!(super::super::wait_geometry(std::time::Duration::from_secs(
            60
        )));
        let k = c.geo.get().unwrap().as_ref().unwrap();
        let gpu = &c.gpu;
        let mut bufs = GeoBufs::default();
        let cap = capacity(batch.gpu.tris_in);
        let tris = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (cap as u64 * TRI_WORDS as u64 * 4).next_multiple_of(256),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut enc = gpu.encoder();
        let args = encode(gpu, k, &mut bufs, batch, &tris, 0, cap, &mut enc);
        let verts = bufs.verts.clone().unwrap();
        let mut back = |b: &wgpu::Buffer| {
            let r = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: b.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(b, 0, &r, 0, b.size());
            r
        };
        let (rv, rt, ra) = (back(&verts), back(&tris), back(&args));
        gpu.queue.submit([enc.finish()]);
        let out = gpu.read(&[&rv, &rt, &ra]);
        assert!(gpu.error.lock().unwrap().is_none(), "device error");
        let words = |b: &Vec<u8>| -> Vec<u32> {
            b.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        Some((words(&out[0]), words(&out[1]), words(&out[2])))
    }

    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
    }

    /// Random structured programs (IF / LOOP / CALL / JMP / BREAK blocks,
    /// every ALU op, relative addressing) over inputs, temporaries and
    /// uniforms with special values.
    struct Gen<'a> {
        rng: &'a mut Rng,
        code: Vec<u32>,
        subs: Vec<Vec<u32>>,
        calls: Vec<(usize, usize)>,
        depth: u32,
        in_loop: bool,
    }

    impl Gen<'_> {
        fn src(&mut self, wide: bool) -> u32 {
            match self.rng.below(if wide { 4 } else { 3 }) {
                0 => self.rng.below(5),
                1 | 2 => 0x10 + self.rng.below(4),
                _ => 0x20 + self.rng.below(24),
            }
        }
        fn dst(&mut self) -> u32 {
            if self.rng.one_in(3) {
                self.rng.below(6)
            } else {
                0x10 + self.rng.below(4)
            }
        }
        fn alu(&mut self) -> u32 {
            let d = self.rng.below(8);
            let idx = if self.rng.one_in(4) {
                1 + self.rng.below(3)
            } else {
                0
            };
            match self.rng.below(22) {
                0..=15 => {
                    let op = [
                        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
                        0x0C, 0x0D, 0x0E, 0x0F,
                    ][self.rng.below(16) as usize];
                    let (s1, s2) = (self.src(true), self.src(false));
                    let dst = self.dst();
                    f1(op, dst, s1, s2, idx, d)
                }
                16 => {
                    // Inverted forms: the 7-bit field second.
                    let op = [0x18, 0x19, 0x1A, 0x1B][self.rng.below(4) as usize];
                    let (s1, s2) = (self.src(false), self.src(true));
                    let dst = self.dst();
                    f1i(op, dst, s1, s2, idx, d)
                }
                17 => {
                    let (a, b, c) = (self.src(false), self.src(true), self.src(false));
                    let dst = self.dst();
                    mad(dst, a, b, c, d & 7)
                }
                18 => {
                    let (a, b, c) = (self.src(false), self.src(false), self.src(true));
                    let dst = self.dst();
                    madi(dst, a, b, c, d & 7)
                }
                19 => {
                    let s = self.src(true);
                    f1(0x12, 0, s, 0, 0, d)
                }
                20 => {
                    let (a, b) = (self.src(true), self.src(false));
                    cmp(a, b, self.rng.below(8), self.rng.below(8), d)
                }
                _ => {
                    let (s, dst) = (self.src(true), self.dst());
                    f1(0x13, dst, s, 0, idx, d)
                }
            }
        }
        fn block(&mut self, n: u32) {
            for _ in 0..n {
                let r = if self.depth < 3 {
                    self.rng.below(14)
                } else {
                    0
                };
                self.depth += 1;
                match r {
                    10 => {
                        // IFC / IFU with an ELSE part.
                        let at = self.code.len();
                        self.code.push(0);
                        let k = 1 + self.rng.below(3);
                        self.block(k);
                        let else_at = self.code.len();
                        let k = self.rng.below(3);
                        self.block(k);
                        let num = (self.code.len() - else_at) as u32;
                        self.code[at] = if self.rng.one_in(2) {
                            f3(0x27, else_at as u32, num, self.rng.below(16))
                        } else {
                            let (x, y) = (self.rng.one_in(2), self.rng.one_in(2));
                            f2(0x28, else_at as u32, num, self.rng.below(4), x, y)
                        };
                    }
                    11 => {
                        // LOOP over int uniform i0-i3 (0..3 -> 1..4 times).
                        let at = self.code.len();
                        self.code.push(0);
                        let was = self.in_loop;
                        self.in_loop = true;
                        let k = 1 + self.rng.below(3);
                        self.block(k);
                        self.in_loop = was;
                        let last = self.code.len() as u32 - 1;
                        self.code[at] = f3(0x29, last, 0, self.rng.below(4));
                    }
                    12 => {
                        // CALL / CALLC / CALLU of a subroutine after END.
                        let sub = self.subs.len();
                        let mut g = Gen {
                            rng: &mut *self.rng,
                            code: Vec::new(),
                            subs: Vec::new(),
                            calls: Vec::new(),
                            depth: 3,
                            in_loop: false,
                        };
                        let k = 1 + g.rng.below(4);
                        g.block(k);
                        let body = g.code;
                        self.subs.push(body);
                        self.calls.push((self.code.len(), sub));
                        let w = match self.rng.below(3) {
                            0 => f2(0x24, 0, 0, 0, false, false),
                            1 => {
                                let (x, y) = (self.rng.one_in(2), self.rng.one_in(2));
                                f2(0x25, 0, 0, self.rng.below(4), x, y)
                            }
                            _ => f3(0x26, 0, 0, self.rng.below(16)),
                        };
                        self.code.push(w);
                    }
                    13 => {
                        // JMPC / JMPU forward over a block, or BREAKC.
                        if self.in_loop && self.rng.one_in(2) {
                            let (x, y) = (self.rng.one_in(2), self.rng.one_in(2));
                            self.code.push(f2(0x23, 0, 0, self.rng.below(4), x, y));
                        } else {
                            let at = self.code.len();
                            self.code.push(0);
                            let k = 1 + self.rng.below(2);
                            self.block(k);
                            let to = self.code.len() as u32;
                            self.code[at] = if self.rng.one_in(2) {
                                let (x, y) = (self.rng.one_in(2), self.rng.one_in(2));
                                f2(0x2C, to, 0, self.rng.below(4), x, y)
                            } else {
                                f3(0x2D, to, self.rng.below(2), self.rng.below(16))
                            };
                        }
                    }
                    _ => {
                        let w = self.alu();
                        self.code.push(w);
                    }
                }
                self.depth -= 1;
            }
        }
        /// The program: temporaries initialized, the body, END, the
        /// subroutines (calls patched).
        fn program(mut self) -> Vec<u32> {
            for r in 0..4 {
                let s = self.src(true);
                self.code.push(f1(0x13, 0x10 + r, s, 0, 0, 0));
            }
            let n = 6 + self.rng.below(20);
            self.block(n);
            self.code.push(END);
            let mut at = Vec::new();
            for b in std::mem::take(&mut self.subs) {
                at.push((self.code.len(), b.len()));
                self.code.extend(b);
                self.code.push(END);
            }
            for &(p, sub) in &self.calls {
                let (start, len) = at[sub];
                self.code[p] |= (start as u32) << 10 | len as u32;
            }
            self.code
        }
    }

    fn rand_desc(rng: &mut Rng) -> u32 {
        let sw = |r: &mut Rng| r.below(256);
        desc(
            1 + rng.below(15),
            sw(rng),
            rng.one_in(3),
            sw(rng),
            rng.one_in(3),
            sw(rng),
            rng.one_in(3),
        )
    }

    fn uniforms(rng: &mut Rng) -> Arc<[[f32; 4]; 96]> {
        let mut u = [[0.0f32; 4]; 96];
        for (i, c) in u.iter_mut().enumerate() {
            for v in c.iter_mut() {
                *v = if i >= 20 && i < 24 {
                    // Small integers for MOVA / relative addressing.
                    rng.below(9) as f32 - 4.0
                } else if rng.one_in(5) {
                    special(rng)
                } else {
                    rng.f(-3.0, 3.0)
                };
                *v = crate::n3ds::gpu::num::f24_round(*v);
            }
        }
        Arc::new(u)
    }

    /// A draw of vertices `0..n` (a triangle list) with `prog`.
    fn draw_of(
        r: &[u32],
        raw: &MemRaw,
        prog: Arc<crate::n3ds::gpu::shader::Program>,
        iu: IntUniforms,
        uniforms: Arc<[[f32; 4]; 96]>,
        vp: Viewport,
        sidx: u32,
        mode: u8,
        n: u32,
    ) -> GeoDraw {
        let mut fixed = [[0.0f32; 4]; 12];
        fixed[4] = [0.25, -1.5, 3.0, 0.5];
        let mut loader = Loader::from_regs(r, &fixed);
        loader.bind(raw, 0, n - 1);
        GeoDraw {
            sidx,
            loader,
            vp,
            outmap: OutMap::from_regs(r, 0x3F),
            prog,
            entry: 0,
            iu,
            uniforms,
            mode,
            idx: (0, 0),
            lo: 0,
            span: n as usize,
            dense: true,
        }
    }

    /// Every vertex of random programs: the GPU interpreter against the
    /// CPU unit (a fresh unit per vertex, as the GPU runs them), bit for
    /// bit (any NaN equals any NaN).
    #[test]
    fn random_programs_shade_like_the_cpu() {
        if super::super::core().is_err() {
            eprintln!("skipped: no GPU");
            return;
        }
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut mem = PhysMem::new(false);
        const N: u32 = 48;
        let (mut checked, mut programs) = (0, 0);
        for round in 0..12 {
            write_vertices(&mut mem, &mut rng, N, &|r| [0; 4].map(|_| special(r)));
            let raw = MemRaw::new(&mut mem);
            let r = loader_regs();
            let mut batch = Batch {
                target: Some(Target {
                    color: VRAM_BASE,
                    depth: VRAM_BASE,
                    width: 64,
                    height: 64,
                    cfmt: crate::n3ds::gpu::fb::ColorFmt::Rgba8,
                    dfmt: crate::n3ds::gpu::fb::DepthFmt::D24S8,
                    block32: false,
                    flip: false,
                    scale: 1,
                }),
                ..Default::default()
            };
            let mut expect: Vec<Vec<[f32; 24]>> = Vec::new();
            for _ in 0..40 {
                let code = Gen {
                    rng: &mut rng,
                    code: Vec::new(),
                    subs: Vec::new(),
                    calls: Vec::new(),
                    depth: 0,
                    in_loop: false,
                }
                .program();
                let descs: Vec<u32> = (0..8).map(|_| rand_desc(&mut rng)).collect();
                let prog = program(&code, &descs);
                let mut iu = IntUniforms {
                    bools: rng.next() as u16,
                    ints: [[0; 4]; 4],
                };
                for i in &mut iu.ints {
                    *i = [rng.below(4) as u8, rng.below(5) as u8, rng.next() as u8, 0];
                }
                let uni = uniforms(&mut rng);
                let vp = Viewport {
                    half_w: 32.0,
                    half_h: 32.0,
                    x: 0.0,
                    y: 0.0,
                    depth_scale: -1.0,
                    depth_offset: 0.0,
                    clip: None,
                };
                let d = draw_of(&r, &raw, prog.clone(), iu, uni.clone(), vp, 0, 0, N);
                let mut want = Vec::new();
                for v in 0..N {
                    let mut u = Unit::default();
                    u.load_uniforms(&uni);
                    d.loader.load(&raw, v, &mut u.regs[..16]);
                    u.run(&prog, 0, &iu, None);
                    want.push(d.outmap.map(u.outputs()));
                }
                expect.push(want);
                let input = d.loader.gpu_input(&raw, &mut batch.gpu.blob).unwrap();
                let first = batch.gpu.indices.len();
                batch.gpu.indices.extend(0..N);
                let mut draw = d;
                draw.idx = (first, batch.gpu.indices.len());
                batch.gpu.draws.push(GpuDraw {
                    at: 0,
                    draw,
                    input,
                    tris: N / 3,
                });
                batch.gpu.tris_in += (N / 3) as usize;
                batch.gpu.verts += N as usize;
                programs += 1;
            }
            batch.states.push(Arc::new(state(&mut rng, 64, 64)));
            let Some((verts, _, _)) = run_gpu(&batch) else {
                return;
            };
            for (k, want) in expect.iter().enumerate() {
                for (v, w) in want.iter().enumerate() {
                    let o = (k * N as usize + v) * 24;
                    for s in 0..24 {
                        let g = f32::from_bits(verts[o + s]);
                        assert!(
                            same(g, w[s]),
                            "round {round} program {k} vertex {v} value {s}: GPU {g:?} CPU {:?}\n{:08x?}",
                            w[s],
                            batch.gpu.draws[k].draw.prog.instrs.len()
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(programs >= 480 && checked > 0);
    }

    /// Clipping and setup of random triangles around the view volume:
    /// the same triangles in the same order, corners and origins exact,
    /// attribute planes (double-f32 against the CPU's f64) mostly
    /// bit-exact (~91%), the rest within 1e-6 of the values (a last-bit
    /// rounding of the f32 coefficients).
    #[test]
    fn clipping_and_setup_match_the_cpu() {
        if super::super::core().is_err() {
            eprintln!("skipped: no GPU");
            return;
        }
        let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
        let pool = Pool::new(2);
        let (w, h) = (256u32, 192u32);
        let target = Target {
            color: VRAM_BASE,
            depth: VRAM_BASE,
            width: w,
            height: h,
            cfmt: crate::n3ds::gpu::fb::ColorFmt::Rgba8,
            dfmt: crate::n3ds::gpu::fb::DepthFmt::D24S8,
            block32: false,
            flip: false,
            scale: 1,
        };
        // o0 = position (rows c0-c3 . v0), o1 = v1, o2 = v2 * c4,
        // o3 = v3, o4 = v4 (fixed), o5 = v1 * c5 + v0.
        let x = |m| desc(m, XYZW, false, XYZW, false, XYZW, false);
        let descs = [x(0xF), x(0x8), x(0x4), x(0x2), x(0x1)];
        let code = [
            f1(0x02, 0, 0x20, 0, 0, 1),
            f1(0x02, 0, 0x21, 0, 0, 2),
            f1(0x02, 0, 0x22, 0, 0, 3),
            f1(0x02, 0, 0x23, 0, 0, 4),
            f1(0x13, 1, 1, 0, 0, 0),
            f1(0x08, 2, 0x24, 2, 0, 0),
            f1(0x13, 3, 3, 0, 0, 0),
            f1(0x13, 4, 4, 0, 0, 0),
            mad(5, 1, 0x25, 0, 0),
            END,
        ];
        let prog = program(&code, &descs);
        let (mut total, mut planes, mut exact) = (0usize, 0usize, 0usize);
        for round in 0..40 {
            let mut mem = PhysMem::new(false);
            const N: u32 = 600;
            write_vertices(&mut mem, &mut rng, N, &|r| {
                let w = if r.one_in(8) {
                    r.f(-1.0, 0.2)
                } else {
                    r.f(0.2, 3.0)
                };
                let mut p = [
                    r.f(-2.0, 2.0) * w,
                    r.f(-2.0, 2.0) * w,
                    r.f(-1.6, 0.6) * w,
                    w,
                ];
                match r.below(24) {
                    0 => p[0] = w,
                    1 => p[1] = -w,
                    2 => p[2] = 0.0,
                    3 => p[2] = -w,
                    4 => p[r.below(4) as usize] = f32::NAN,
                    5 => p[r.below(4) as usize] = f32::INFINITY,
                    _ => {}
                }
                p
            });
            let raw = MemRaw::new(&mut mem);
            let r = loader_regs();
            let mut states = Vec::new();
            let mut q_cpu = GeoQueue::default();
            for k in 0..30 {
                states.push(Arc::new(state(&mut rng, w, h)));
                let mut u = *uniforms(&mut rng);
                for (row, c) in u[..4].iter_mut().enumerate() {
                    *c = [0.0; 4];
                    c[row] = 1.0;
                    if rng.one_in(3) {
                        for v in c.iter_mut() {
                            *v += rng.f(-0.3, 0.3);
                        }
                    }
                }
                let vp = Viewport {
                    half_w: rng.f(20.0, 160.0),
                    half_h: rng.f(20.0, 120.0),
                    x: rng.f(-40.0, 120.0).round(),
                    y: rng.f(-40.0, 80.0).round(),
                    depth_scale: if rng.one_in(2) {
                        -1.0
                    } else {
                        rng.f(-2.0, 2.0)
                    },
                    depth_offset: rng.f(-0.5, 0.5),
                    clip: rng.one_in(3).then(|| [0; 4].map(|_| rng.f(-1.0, 1.0))),
                };
                let mode = rng.below(4) as u8;
                let lo = rng.below(N / 2);
                let n = 3 + rng.below(120);
                let mut d = draw_of(
                    &r,
                    &raw,
                    prog.clone(),
                    IntUniforms::default(),
                    Arc::new(u),
                    vp,
                    k,
                    mode,
                    N,
                );
                // Dense indices within lo..lo + 2n.
                let ix: Vec<u32> = (0..n).map(|_| lo + rng.below(2 * n)).collect();
                let (a, b) = (*ix.iter().min().unwrap(), *ix.iter().max().unwrap());
                d.loader.bind(&raw, a, b);
                d.lo = a;
                d.span = (b - a + 1) as usize;
                let first = q_cpu.indices.len();
                q_cpu.indices.extend_from_slice(&ix);
                d.idx = (first, q_cpu.indices.len());
                q_cpu.draws.push(d);
            }
            let draws: Vec<GeoDraw> = q_cpu.draws.clone();
            let indices = q_cpu.indices.clone();
            let mut unit = Unit::default();
            let mut cpu_tris = Vec::new();
            q_cpu.run(
                &pool,
                &raw,
                &mut unit,
                &states,
                Some(target),
                &mut cpu_tris,
                None,
            );
            let mut batch = Batch {
                target: Some(target),
                states: states.clone(),
                ..Default::default()
            };
            let mut q = GeoQueue::default();
            q.draws = draws;
            q.indices = indices;
            q.run(
                &pool,
                &raw,
                &mut unit,
                &states,
                Some(target),
                &mut batch.tris,
                Some(&mut batch.gpu),
            );
            assert!(batch.tris.is_empty(), "every draw went to the GPU");
            let Some((_, recs, args)) = run_gpu(&batch) else {
                return;
            };
            let nd = batch.gpu.draws.len();
            let gpu_total: u32 = (0..nd).map(|d| args[4 * d] / 3).sum();
            assert_eq!(
                args[4 * nd] as usize,
                cpu_tris.len(),
                "round {round}: wanted records"
            );
            assert_eq!(
                gpu_total as usize,
                cpu_tris.len(),
                "round {round}: triangle count"
            );
            for d in 0..nd {
                let first = args[4 * d + 2] / 3;
                let prev: u32 = (0..d).map(|e| args[4 * e] / 3).sum();
                assert_eq!(first, prev, "draws in order");
            }
            let tw = TRI_WORDS as usize;
            let mut cw = vec![0u32; tw];
            for (i, tri) in cpu_tris.iter().enumerate() {
                crate::n3ds::gpu::host::draw::pack_tri(tri, &mut cw);
                let g = &recs[i * tw..(i + 1) * tw];
                assert_eq!(
                    &g[..9],
                    &cw[..9],
                    "round {round} triangle {i}: corners / state / origin"
                );
                // Planes: compare the values at the three corners.
                let corner = |c: usize| (f32::from_bits(cw[2 * c]), f32::from_bits(cw[2 * c + 1]));
                let (ox, oy) = (f32::from_bits(cw[7]), f32::from_bits(cw[8]));
                let mut p = vec![T_INVW, T_DEPTH];
                p.extend((0..NSLOT as u32).map(|s| T_ATTR + s));
                for (pi, &at) in p.iter().enumerate() {
                    let step = if pi < 2 { 1 } else { NSLOT };
                    let at = at as usize;
                    let val = |wd: &[u32], c: usize| {
                        let (x, y) = corner(c);
                        let f = |k: usize| f32::from_bits(wd[at + k * step]) as f64;
                        f(0) + f(1) * (x - ox) as f64 + f(2) * (y - oy) as f64
                    };
                    // Relative to the values, and to the terms that make
                    // them (a far origin cancels large terms: the f32
                    // coefficients alone are off by that much).
                    let terms = |c: usize| {
                        let (x, y) = corner(c);
                        let f = |k: usize| (f32::from_bits(cw[at + k * step]) as f64).abs();
                        f(0) + f(1) * (x - ox).abs() as f64 + f(2) * (y - oy).abs() as f64
                    };
                    let tscale = (0..3).map(terms).fold(0.0, f64::max);
                    // Slivers under a pixel thick: more cancellation.
                    let thin = {
                        let q = [0, 1, 2].map(|c| corner(c));
                        let det = ((q[1].0 - q[0].0) * (q[2].1 - q[0].1)
                            - (q[2].0 - q[0].0) * (q[1].1 - q[0].1))
                            .abs();
                        let edge = (0..3)
                            .map(|k| {
                                let (a, b) = (q[k], q[(k + 1) % 3]);
                                ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
                            })
                            .fold(0.0f32, f32::max);
                        det < edge
                    };
                    let scale = (0..3).map(|c| val(&cw, c).abs()).fold(1e-3, f64::max);
                    let scale = if thin { scale * 4.0 } else { scale };
                    for c in 0..3 {
                        let (a, b) = (val(&cw, c), val(g, c));
                        if a.is_finite() {
                            assert!(
                                (a - b).abs() <= 1e-6 * scale + 1e-7 * tscale,
                                "round {round} triangle {i} plane {pi} corner {c}: CPU {a} GPU {b}
                                 cpu {:?}
gpu {:?}
corners {:?} origin {:?}",
                                [0, 1, 2].map(|k| f32::from_bits(cw[at + k * step])),
                                [0, 1, 2].map(|k| f32::from_bits(g[at + k * step])),
                                [0, 1, 2].map(corner),
                                (ox, oy)
                            );
                        }
                    }
                    planes += 1;
                    exact += (0..3).all(|k| g[at + k * step] == cw[at + k * step]) as usize;
                }
            }
            total += cpu_tris.len();
        }
        eprintln!("{total} triangles, {exact} of {planes} planes bit-exact");
        assert!(
            total > 5000 && exact * 100 > planes * 85,
            "{exact} of {planes} planes exact"
        );
    }
}
