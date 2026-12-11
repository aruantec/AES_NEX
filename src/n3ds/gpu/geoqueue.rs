//! Deferred geometry: draws queue their vertex work here and are shaded
//! and set up together when the batch is drawn, so a frame's many small
//! draws fill the pool instead of waking it once per draw.
//!
//! Results are those of processing every draw on its own, in order:
//! vertices of a dense draw are shaded in chunks on fresh units (as
//! before), sparse draws share the persistent unit in submission order,
//! and the triangles join the batch in draw order.
//!
//! With the host-GPU renderer, dense draws whose vertex program cannot
//! depend on the previous vertex (`shader::carry`) skip all of that: they
//! become `GpuDraw`s that the GPU fetches, shades, clips and sets up
//! itself (`host::geo`), drawn at their place among the batch's triangles.

use super::fb::MemRaw;
use super::geometry::{Assembler, Blob, GpuInput, Loader, OutMap, OutVert, POLY_MAX, clip};
use super::pool::Pool;
use super::raster::{Target, Tri, WinVert, setup_tri};
use super::shader::carry::carry_free;
use super::shader::lanes::Lanes;
use super::shader::{IntUniforms, Program, Unit};
use super::state::{DrawState, NSLOT, Viewport};
use std::collections::HashMap;
use std::sync::Arc;

/// Vertices per shading task.
const SHADE_CHUNK: usize = 64;
/// Triangles per setup task.
const SETUP_CHUNK: usize = 256;
/// Most attribute components a host-GPU draw's loader may have.
pub const GPU_COMPS: usize = 24;

/// One queued draw.
#[derive(Clone)]
pub struct GeoDraw {
    pub sidx: u32,
    pub loader: Loader,
    pub vp: Viewport,
    pub outmap: OutMap,
    pub prog: Arc<Program>,
    pub entry: usize,
    pub iu: IntUniforms,
    pub uniforms: Arc<[[f32; 4]; 96]>,
    pub mode: u8,
    /// Indices: `GeoQueue::indices[idx.0..idx.1]`.
    pub idx: (usize, usize),
    /// Lowest index (dense draws shade `lo..lo + span`).
    pub lo: u32,
    pub span: usize,
    /// Shade the referenced range once (else one vertex per index, on
    /// the persistent unit).
    pub dense: bool,
}

#[derive(Default)]
pub struct GeoQueue {
    pub draws: Vec<GeoDraw>,
    pub indices: Vec<u32>,
    verts: Vec<OutVert>,
    /// Per draw: first vertex in `verts`.
    vbase: Vec<usize>,
    /// Assembled triangles: (draw, vertex slots).
    tris: Vec<(u32, [u32; 3])>,
    /// Set-up triangles per setup task.
    out: Vec<Vec<Tri>>,
    /// Indices queued since the last run.
    pub pending: usize,
    /// Shade one vertex per shader run (the reference path).
    pub reference: bool,
    /// `carry_free` per (program, entry, bool / int uniforms, outputs
    /// used).
    carry: HashMap<(u64, usize, u16, [[u8; 4]; 4], u64), bool>,
    /// Per draw: its index in `GpuGeo::draws`, `NOT_GPU` (on the CPU) or
    /// `NOT_GPU - 1` (nothing to draw).
    gpu_of: Vec<u32>,
    /// Per setup task: (GPU draw, triangles of the task before it).
    marks: Vec<Vec<(u32, usize)>>,
}

const NOT_GPU: u32 = u32::MAX;
/// Assembled-triangle marker: a GPU draw's place in the order.
const MARK: u32 = u32::MAX;

/// A draw the host GPU shades and sets up (`host::geo`).
pub struct GpuDraw {
    /// Set-up (CPU) triangles of the batch drawn before it.
    pub at: usize,
    /// The draw (`idx` into `GpuGeo::indices`; kept to run it on the CPU
    /// if the GPU goes away before the batch is drawn).
    pub draw: GeoDraw,
    pub input: GpuInput,
    /// Triangles assembled from its indices.
    pub tris: u32,
}

/// The host-GPU draws of a batch.
#[derive(Default)]
pub struct GpuGeo {
    pub draws: Vec<GpuDraw>,
    pub indices: Vec<u32>,
    /// Vertex memory they read.
    pub blob: Blob,
    /// Input triangles and shaded vertices in total.
    pub tris_in: usize,
    pub verts: usize,
}

impl GpuGeo {
    pub fn clear(&mut self) {
        self.draws.clear();
        self.indices.clear();
        self.blob.clear();
        self.tris_in = 0;
        self.verts = 0;
    }

    /// Runs the draws on the CPU instead (the GPU went away before the
    /// batch was drawn): their triangles take their places in `tris`.
    pub fn run_on_cpu(
        &mut self,
        pool: &Pool,
        raw: &MemRaw,
        states: &[Arc<DrawState>],
        target: Option<Target>,
        tris: &mut Vec<Tri>,
    ) {
        let mut out = Vec::with_capacity(tris.len());
        let mut last = 0;
        let mut unit = Unit::default();
        for g in self.draws.drain(..) {
            out.extend_from_slice(&tris[last..g.at]);
            last = g.at;
            let mut q = GeoQueue::default();
            q.indices = self.indices[g.draw.idx.0..g.draw.idx.1].to_vec();
            let mut d = g.draw;
            d.idx = (0, q.indices.len());
            q.draws.push(d);
            q.run(pool, raw, &mut unit, states, target, &mut out, None);
        }
        out.extend_from_slice(&tris[last..]);
        *tris = out;
        self.clear();
    }
}

/// Triangles `n` indices assemble into.
pub fn triangle_count(mode: u8, n: usize) -> usize {
    match mode {
        1 | 2 => n.saturating_sub(2),
        _ => n / 3,
    }
}

/// Raw pointer that may cross threads (the tasks write disjoint parts).
struct Ptr<T>(*mut T);
impl<T> Clone for Ptr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Ptr<T> {}
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}

impl<T> Ptr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

fn win_scratch() -> Box<[WinVert; POLY_MAX]> {
    Box::new(
        [WinVert {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            inv_w: 0.0,
            attr: [0.0; NSLOT],
        }; POLY_MAX],
    )
}

/// Clips and sets up one triangle into `out` (flat shading applied).
/// Returns the number of triangles produced.
pub fn setup_triangle(
    st: &DrawState,
    sidx: u32,
    vp: &Viewport,
    t: [&OutVert; 3],
    target: &Target,
    poly: &mut [WinVert; POLY_MAX],
    out: &mut Vec<Tri>,
) -> u64 {
    let flat_copy;
    let t = if st.flat {
        let mut f = [*t[0], *t[1], *t[2]];
        let c = [f[2][8], f[2][9], f[2][10], f[2][11]];
        for v in &mut f[..2] {
            v[8..12].copy_from_slice(&c);
        }
        flat_copy = f;
        [&flat_copy[0], &flat_copy[1], &flat_copy[2]]
    } else {
        t
    };
    let n = clip(vp, t, poly);
    let mut drawn = 0;
    for k in 1..n.saturating_sub(1) {
        if let Some(tri) = setup_tri(
            [&poly[0], &poly[k], &poly[k + 1]],
            2,
            st,
            sidx,
            target.width,
            target.height,
        ) {
            out.push(tri);
            drawn += 1;
        }
    }
    drawn
}

/// Shades `out.len()` vertices (vertex k = attribute index `index(k)`)
/// on `unit`, four at a time on `lanes` when the program allows it
/// (`lanes` None: one at a time). Same results as running them one by
/// one on `unit`.
#[allow(clippy::too_many_arguments)]
pub fn shade_vertices(
    lanes: Option<&mut Lanes>,
    unit: &mut Unit,
    raw: &MemRaw,
    loader: &Loader,
    prog: &Program,
    entry: usize,
    iu: &IntUniforms,
    outmap: &OutMap,
    index: impl Fn(usize) -> u32,
    out: &mut [OutVert],
) {
    let n = out.len();
    let mut k = 0;
    let mut inputs = [[[0.0f32; 4]; 16]; 4];
    let mut outs = [[[0.0f32; 4]; 16]; 4];
    let Some(lanes) = lanes else {
        for (k, o) in out.iter_mut().enumerate() {
            loader.load(raw, index(k), &mut unit.regs[..16]);
            unit.run(prog, entry, iu, None);
            *o = outmap.map(unit.outputs());
        }
        return;
    };
    while k + 4 <= n {
        for l in 0..4 {
            inputs[l] = if l == 0 {
                std::array::from_fn(|r| unit.regs[r])
            } else {
                inputs[l - 1]
            };
            loader.load(raw, index(k + l), &mut inputs[l]);
        }
        if lanes.run(prog, entry, iu, &inputs, unit, &mut outs) {
            for l in 0..4 {
                out[k + l] = outmap.map(&outs[l]);
            }
        } else {
            for l in 0..4 {
                unit.regs[..16].copy_from_slice(&inputs[l]);
                unit.run(prog, entry, iu, None);
                out[k + l] = outmap.map(unit.outputs());
            }
        }
        k += 4;
    }
    while k < n {
        loader.load(raw, index(k), &mut unit.regs[..16]);
        unit.run(prog, entry, iu, None);
        out[k] = outmap.map(unit.outputs());
        k += 1;
    }
}

/// What a run did, for the statistics.
#[derive(Default)]
pub struct RunStats {
    pub vertex_ns: u64,
    pub setup_ns: u64,
    pub triangles_in: u64,
    pub triangles_drawn: u64,
}

impl GeoQueue {
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    /// Shades and sets up every queued draw; the triangles are appended
    /// to `tris` in draw order. `unit` = the persistent unit (sparse
    /// draws); `states` = the batch's draw states. With `gpu` (the host
    /// GPU can run geometry), the draws it can take join `gpu` instead,
    /// placed in the order.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        pool: &Pool,
        raw: &MemRaw,
        unit: &mut Unit,
        states: &[Arc<DrawState>],
        target: Option<Target>,
        tris: &mut Vec<Tri>,
        mut gpu: Option<&mut GpuGeo>,
    ) -> RunStats {
        let mut rs = RunStats::default();
        if self.draws.is_empty() {
            return rs;
        }
        let t0 = std::time::Instant::now();
        // Draws for the GPU: dense ones (fresh units, like there) whose
        // program cannot see the previous vertex.
        self.gpu_of.clear();
        self.gpu_of.resize(self.draws.len(), NOT_GPU);
        if let (Some(g), Some(_), false) = (gpu.as_deref_mut(), target, self.reference) {
            if self.carry.len() > 4096 {
                self.carry.clear();
            }
            for (k, d) in self.draws.iter().enumerate() {
                if !d.dense {
                    continue;
                }
                let used = d.outmap.used();
                let key = (d.prog.hash, d.entry, d.iu.bools, d.iu.ints, used);
                let free = *self
                    .carry
                    .entry(key)
                    .or_insert_with(|| carry_free(&d.prog, d.entry, &d.iu, used));
                if !free {
                    continue;
                }
                let n = triangle_count(d.mode, d.idx.1 - d.idx.0);
                if n == 0 {
                    // Nothing to draw (fresh units: nothing carried on).
                    self.gpu_of[k] = NOT_GPU - 1;
                    continue;
                }
                let Some(input) = d.loader.gpu_input(raw, &mut g.blob) else {
                    continue;
                };
                if input.bufs.iter().map(|b| b.comps.len()).sum::<usize>() > GPU_COMPS {
                    continue;
                }
                let first = g.indices.len();
                g.indices.extend_from_slice(&self.indices[d.idx.0..d.idx.1]);
                let mut draw = d.clone();
                draw.idx = (first, g.indices.len());
                self.gpu_of[k] = g.draws.len() as u32;
                g.draws.push(GpuDraw {
                    at: tris.len(),
                    draw,
                    input,
                    tris: n as u32,
                });
                g.tris_in += n;
                g.verts += d.span;
                rs.triangles_in += n as u64;
            }
        }
        // Vertex slots per draw.
        self.vbase.clear();
        let mut total = 0;
        for (k, d) in self.draws.iter().enumerate() {
            self.vbase.push(total);
            if self.gpu_of[k] == NOT_GPU {
                total += if d.dense { d.span } else { d.idx.1 - d.idx.0 };
            }
        }
        self.verts.clear();
        self.verts.resize(total, [0.0; 24]);
        // Tasks: dense chunks, then one task with every sparse draw.
        let mut tasks: Vec<(u32, usize, usize)> = Vec::new();
        let mut any_sparse = false;
        for (k, d) in self.draws.iter().enumerate() {
            if self.gpu_of[k] != NOT_GPU {
                continue;
            }
            if d.dense {
                let mut s = 0;
                while s < d.span {
                    let e = (s + SHADE_CHUNK).min(d.span);
                    tasks.push((k as u32, s, e));
                    s = e;
                }
            } else {
                any_sparse = true;
            }
        }
        if any_sparse {
            tasks.push((u32::MAX, 0, 0));
        }
        {
            let verts = Ptr(self.verts.as_mut_ptr());
            let unit_p = Ptr(unit as *mut Unit);
            let draws = &self.draws;
            let vbase = &self.vbase;
            let indices = &self.indices;
            let tasks_ref = &tasks;
            let reference = self.reference;
            let job = |t: usize| {
                let (k, s, e) = tasks_ref[t];
                let mut lanes = Lanes::default();
                if k == u32::MAX {
                    // SAFETY: only this task touches the persistent unit.
                    let unit = unsafe { &mut *unit_p.get() };
                    for (k, d) in draws.iter().enumerate() {
                        if d.dense {
                            continue;
                        }
                        let ix = &indices[d.idx.0..d.idx.1];
                        unit.load_uniforms(&d.uniforms);
                        lanes.load_uniforms(&d.uniforms);
                        // SAFETY: each draw's vertex slots are its own.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(verts.get().add(vbase[k]), ix.len())
                        };
                        shade_vertices(
                            (!reference).then_some(&mut lanes),
                            unit,
                            raw,
                            &d.loader,
                            &d.prog,
                            d.entry,
                            &d.iu,
                            &d.outmap,
                            |j| ix[j],
                            dst,
                        );
                    }
                    return;
                }
                let d = &draws[k as usize];
                let mut unit = Unit::default();
                unit.load_uniforms(&d.uniforms);
                lanes.load_uniforms(&d.uniforms);
                // SAFETY: each task writes its own chunk.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(verts.get().add(vbase[k as usize] + s), e - s)
                };
                let lo = d.lo;
                shade_vertices(
                    (!reference).then_some(&mut lanes),
                    &mut unit,
                    raw,
                    &d.loader,
                    &d.prog,
                    d.entry,
                    &d.iu,
                    &d.outmap,
                    |j| lo.wrapping_add((s + j) as u32),
                    dst,
                );
            };
            pool.run(tasks.len(), &job);
        }
        let t1 = std::time::Instant::now();
        rs.vertex_ns = (t1 - t0).as_nanos() as u64;
        // Primitive assembly (cheap, in order), then clipping and setup
        // in parallel.
        self.tris.clear();
        for (k, d) in self.draws.iter().enumerate() {
            match self.gpu_of[k] {
                NOT_GPU => {}
                g if g < NOT_GPU - 1 => {
                    self.tris.push((k as u32, [MARK, g, 0]));
                    continue;
                }
                _ => continue,
            }
            let mut asm = Assembler::new(d.mode);
            let base = self.vbase[k] as u32;
            for (j, &i) in self.indices[d.idx.0..d.idx.1].iter().enumerate() {
                let slot = if d.dense { i - d.lo } else { j as u32 };
                if let Some(t) = asm.push(base + slot) {
                    self.tris.push((k as u32, t));
                }
            }
        }
        rs.triangles_in += self.tris.iter().filter(|t| t.1[0] != MARK).count() as u64;
        if let Some(target) = target {
            let n = self.tris.len().div_ceil(SETUP_CHUNK);
            if self.out.len() < n {
                self.out.resize_with(n, Vec::new);
                self.marks.resize_with(n, Vec::new);
            }
            for o in &mut self.out[..n] {
                o.clear();
            }
            for m in &mut self.marks[..n] {
                m.clear();
            }
            let outs = Ptr(self.out.as_mut_ptr());
            let marks = Ptr(self.marks.as_mut_ptr());
            let all = &self.tris;
            let verts = &self.verts;
            let draws = &self.draws;
            let job = |c: usize| {
                // SAFETY: each task fills its own output list.
                let out = unsafe { &mut *outs.get().add(c) };
                // SAFETY: and its own marker list.
                let mark = unsafe { &mut *marks.get().add(c) };
                let mut poly = win_scratch();
                let end = ((c + 1) * SETUP_CHUNK).min(all.len());
                for &(k, [a, b, v]) in &all[c * SETUP_CHUNK..end] {
                    if a == MARK {
                        mark.push((b, out.len()));
                        continue;
                    }
                    let d = &draws[k as usize];
                    let st = &states[d.sidx as usize];
                    let t = [&verts[a as usize], &verts[b as usize], &verts[v as usize]];
                    setup_triangle(st, d.sidx, &d.vp, t, &target, &mut poly, out);
                }
            };
            pool.run(n, &job);
            for (o, m) in self.out[..n].iter().zip(&self.marks[..n]) {
                rs.triangles_drawn += o.len() as u64;
                let mut from = 0;
                for &(gi, at) in m {
                    tris.extend_from_slice(&o[from..at]);
                    from = at;
                    if let Some(g) = gpu.as_deref_mut() {
                        g.draws[gi as usize].at = tris.len();
                    }
                }
                tris.extend_from_slice(&o[from..]);
            }
        }
        rs.setup_ns = t1.elapsed().as_nanos() as u64;
        self.draws.clear();
        self.indices.clear();
        self.pending = 0;
        rs
    }
}

