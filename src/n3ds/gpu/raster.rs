//! Triangle setup and the multi-threaded rasterizer.
//!
//! Triangles are queued in a `Batch` (setup done, sharing `DrawState`
//! snapshots) and drawn when the batch is flushed: the render target is
//! split into bands of whole tile rows, each band is drawn by one thread
//! going through ALL triangles of the batch in submission order, so every
//! pixel sees the triangles in order and bands never share memory.
//!
//! Coverage: edge functions in 1/16 pixel fixed point, sampled at pixel
//! centres, top-left fill rule; each row's span is solved from the edge
//! functions, so only covered pixels are visited. Attributes are planes
//! of attribute / w and 1 / w (perspective-correct), depth a plane of the
//! mapped z (times w for the W-buffer).

use super::combiner::{Px, SPAN};
use super::fb::{ColorFmt, DepthFmt, MemRaw, tiled_index};
use super::fragment::{logic_op, test};
use super::pool::Pool;
use super::simd::F4;
use super::state::*;
use super::texture::TexKind;
use std::sync::Arc;

/// A vertex after the viewport transform.
#[derive(Clone, Copy, Debug)]
pub struct WinVert {
    pub x: f32,
    pub y: f32,
    /// The depth map output (scale * z / w + offset), before W-buffering.
    pub z: f32,
    pub inv_w: f32,
    pub attr: [f32; NSLOT],
}

#[derive(Clone, Copy, Debug, Default)]
struct Edge {
    a: i64,
    b: i64,
    c: i64,
}

/// A set-up triangle.
#[derive(Clone, Debug)]
pub struct Tri {
    pub state: u32,
    pub(crate) ymin: i32,
    pub(crate) ymax: i32,
    xmin: i32,
    xmax: i32,
    edges: [Edge; 3],
    /// The corners in window pixels (the 1/16 pixel fixed-point
    /// positions coverage uses), counter-clockwise (y up). Only the
    /// host-GPU renderer reads them.
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    pub(crate) pos: [[f32; 2]; 3],
    /// Plane origin (pixel coordinates).
    pub(crate) ox: f32,
    pub(crate) oy: f32,
    pub(crate) inv_w: [f32; 3],
    pub(crate) depth: [f32; 3],
    /// Per slot: value / w at the origin, d/dx, d/dy.
    pub(crate) ac: [f32; NSLOT],
    pub(crate) adx: [f32; NSLOT],
    pub(crate) ady: [f32; NSLOT],
}

/// The render target of a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub color: u32,
    pub depth: u32,
    pub width: u32,
    pub height: u32,
    pub cfmt: ColorFmt,
    pub dfmt: DepthFmt,
    pub block32: bool,
    /// Rows stored top first (window y flipped).
    pub flip: bool,
    /// Internal scale: `width` / `height` count drawn pixels, k per
    /// pixel of the buffer in memory (1 = drawn into memory).
    pub scale: u32,
}

impl Target {
    /// Bytes of the colour buffer as drawn (at the scale).
    pub fn color_bytes(&self) -> usize {
        (self.width * self.height) as usize * self.cfmt.bytes()
    }
    /// Bytes of the depth buffer as drawn (at the scale).
    pub fn depth_bytes(&self) -> usize {
        (self.width * self.height) as usize * self.dfmt.bytes()
    }
    /// Bytes of the colour / depth buffer in memory.
    pub fn native_color_bytes(&self) -> usize {
        self.color_bytes() / (self.scale * self.scale) as usize
    }
    pub fn native_depth_bytes(&self) -> usize {
        self.depth_bytes() / (self.scale * self.scale) as usize
    }
}

#[derive(Default)]
pub struct Batch {
    pub target: Option<Target>,
    pub tris: Vec<Tri>,
    pub states: Vec<Arc<DrawState>>,
    /// Triangle indices per band (scratch, reused).
    pub bins: Vec<Vec<u32>>,
    /// Band drawing order (scratch, reused).
    pub order: Vec<u32>,
    /// Draw with the per-fragment reference pipeline (A/B checks).
    pub reference: bool,
    /// Draws whose geometry the host GPU runs (host-GPU renderer only),
    /// each placed among `tris`.
    pub gpu: super::geoqueue::GpuGeo,
}

impl Batch {
    pub fn clear(&mut self) {
        self.tris.clear();
        self.states.clear();
        self.gpu.clear();
    }

    /// Nothing to draw.
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty() && self.gpu.draws.is_empty()
    }
}

/// Plane through three (x, y, v) points: (value at origin, dx, dy).
#[inline]
fn plane(p: [(f64, f64); 3], v: [f64; 3], inv_det: f64, ox: f64, oy: f64) -> [f32; 3] {
    let (x0, y0) = p[0];
    let (x1, y1) = p[1];
    let (x2, y2) = p[2];
    let dx = ((v[1] - v[0]) * (y2 - y0) - (v[2] - v[0]) * (y1 - y0)) * inv_det;
    let dy = ((v[2] - v[0]) * (x1 - x0) - (v[1] - v[0]) * (x2 - x0)) * inv_det;
    let c = v[0] + dx * (ox - x0) + dy * (oy - y0);
    [c as f32, dx as f32, dy as f32]
}

/// Sets up a triangle for drawing into a `width` x `height` target.
/// `provoking` = the vertex whose colour flat shading uses. None when
/// culled or empty.
pub fn setup_tri(
    v: [&WinVert; 3],
    provoking: usize,
    st: &DrawState,
    state: u32,
    width: u32,
    height: u32,
) -> Option<Tri> {
    let fx = |f: f32| super::num::iround(f * 16.0) as i64;
    let mut p = [
        (fx(v[0].x), fx(v[0].y)),
        (fx(v[1].x), fx(v[1].y)),
        (fx(v[2].x), fx(v[2].y)),
    ];
    let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0);
    if area == 0 {
        return None;
    }
    // Counter-clockwise (positive area, y up) is the front face.
    match st.cull {
        1 if area > 0 => return None,
        2 if area < 0 => return None,
        _ => {}
    }
    let mut vs = v;
    if area < 0 {
        vs.swap(1, 2);
        p.swap(1, 2);
    }
    let minx = p.iter().map(|q| q.0).min().unwrap();
    let maxx = p.iter().map(|q| q.0).max().unwrap();
    let miny = p.iter().map(|q| q.1).min().unwrap();
    let maxy = p.iter().map(|q| q.1).max().unwrap();
    // Pixel centres (16 px + 8) inside the bounds.
    let lo = |m: i64| (m - 8 + 15).div_euclid(16) as i32;
    let hi = |m: i64| (m - 8).div_euclid(16) as i32;
    let mut xmin = lo(minx).max(0);
    let mut xmax = hi(maxx).min(width as i32 - 1);
    let mut ymin = lo(miny).max(0);
    let mut ymax = hi(maxy).min(height as i32 - 1);
    if st.scissor.mode == 3 {
        xmin = xmin.max(st.scissor.x1);
        xmax = xmax.min(st.scissor.x2);
        ymin = ymin.max(st.scissor.y1);
        ymax = ymax.min(st.scissor.y2);
    }
    if xmin > xmax || ymin > ymax {
        return None;
    }
    let mut edges = [Edge::default(); 3];
    for k in 0..3 {
        let (xi, yi) = p[k];
        let (xj, yj) = p[(k + 1) % 3];
        let (dx, dy) = (xj - xi, yj - yi);
        let top_left = dy < 0 || (dy == 0 && dx < 0);
        edges[k] = Edge {
            a: -16 * dy,
            b: 16 * dx,
            c: dx * (8 - yi) - dy * (8 - xi) - if top_left { 0 } else { 1 },
        };
    }
    let pts = p.map(|q| (q.0 as f64 / 16.0, q.1 as f64 / 16.0));
    let det = (pts[1].0 - pts[0].0) * (pts[2].1 - pts[0].1)
        - (pts[2].0 - pts[0].0) * (pts[1].1 - pts[0].1);
    let inv_det = 1.0 / det;
    let (ox, oy) = (xmin as f64 + 0.5, ymin as f64 + 0.5);
    let iw = vs.map(|q| q.inv_w as f64);
    let inv_w = plane(pts, iw, inv_det, ox, oy);
    let depth = plane(pts, vs.map(|q| q.z as f64), inv_det, ox, oy);
    let mut ac = [0.0; NSLOT];
    let mut adx = [0.0; NSLOT];
    let mut ady = [0.0; NSLOT];
    for s in 0..st.nslots {
        let vals = if st.flat && s < 4 {
            let c = v[provoking].attr[s] as f64;
            [c * iw[0], c * iw[1], c * iw[2]]
        } else {
            [
                vs[0].attr[s] as f64 * iw[0],
                vs[1].attr[s] as f64 * iw[1],
                vs[2].attr[s] as f64 * iw[2],
            ]
        };
        let pl = plane(pts, vals, inv_det, ox, oy);
        ac[s] = pl[0];
        adx[s] = pl[1];
        ady[s] = pl[2];
    }
    Some(Tri {
        state,
        pos: p.map(|q| [q.0 as f32 / 16.0, q.1 as f32 / 16.0]),
        ymin,
        ymax,
        xmin,
        xmax,
        edges,
        ox: ox as f32,
        oy: oy as f32,
        inv_w,
        depth,
        ac,
        adx,
        ady,
    })
}

/// Rows of a band: one tile row (8), 32 for block32 targets. Narrow
/// bands balance the threads better (a busy part of the screen is spread
/// over more of them).
fn band_rows(t: &Target) -> u32 {
    if t.block32 { 32 } else { 8 }
}

/// Memory rows of the target (as drawn) the batch's triangles reach,
/// inclusive; None for an empty batch.
pub fn drawn_rows(batch: &Batch) -> Option<(u32, u32)> {
    let t = batch.target?;
    if t.height == 0 {
        return None;
    }
    let mut span: Option<(u32, u32)> = None;
    for tri in &batch.tris {
        let ylo = (tri.ymin.max(0) as u32).min(t.height - 1);
        let yhi = (tri.ymax.max(0) as u32).min(t.height - 1);
        let (a, b) = if t.flip {
            (t.height - 1 - yhi, t.height - 1 - ylo)
        } else {
            (ylo, yhi)
        };
        span = Some(span.map_or((a, b), |(x, y)| (x.min(a), y.max(b))));
    }
    span
}

/// Draws a batch on the pool into memory. The caller checked that the
/// target's buffers lie in memory.
pub fn draw_batch(pool: &Pool, raw: MemRaw, batch: &mut Batch) {
    let Some(t) = batch.target else { return };
    let Some(cptr) = raw.ptr(t.color, t.color_bytes()) else {
        return;
    };
    let dptr = raw.ptr(t.depth, t.depth_bytes());
    draw_batch_into(pool, cptr, dptr, batch);
}

/// Draws a batch into the given colour / depth buffers (`batch.target`
/// sized: `color_bytes` / `depth_bytes`).
pub fn draw_batch_into(pool: &Pool, cptr: *mut u8, dptr: Option<*mut u8>, batch: &mut Batch) {
    let Some(t) = batch.target else { return };
    if batch.tris.is_empty() || t.width == 0 || t.height == 0 {
        return;
    }
    let cbuf = cptr as usize;
    let dbuf = dptr.map(|p| p as usize);
    let rows = band_rows(&t);
    let bands = t.height.div_ceil(rows) as usize;
    // Bin the triangles by band (each band then walks only its own list,
    // still in submission order).
    let mut bins = std::mem::take(&mut batch.bins);
    bins.resize_with(bands, Vec::new);
    for b in bins.iter_mut() {
        b.clear();
    }
    for (i, tri) in batch.tris.iter().enumerate() {
        let (ylo, yhi) = (
            tri.ymin.max(0) as u32,
            (tri.ymax.max(0) as u32).min(t.height - 1),
        );
        let (m_lo, m_hi) = if t.flip {
            (t.height - 1 - yhi, t.height - 1 - ylo)
        } else {
            (ylo, yhi)
        };
        for b in (m_lo / rows)..=(m_hi / rows).min(bands as u32 - 1) {
            bins[b as usize].push(i as u32);
        }
    }
    // Busiest bands first (by triangle count), so the last ones handed
    // out are short and the threads finish together.
    let mut order = std::mem::take(&mut batch.order);
    order.clear();
    order.extend(0..bands as u32);
    order.sort_by_key(|&b| std::cmp::Reverse(bins[b as usize].len()));
    let bat = &*batch;
    let bins_ref = &bins;
    let order_ref = &order;
    let job = |k: usize| {
        let b = order_ref[k] as usize;
        let m0 = b as u32 * rows;
        let m1 = (m0 + rows).min(t.height);
        // Memory rows m0..m1 -> window rows.
        let (y0, y1) = if t.flip {
            (t.height - m1, t.height - 1 - m0)
        } else {
            (m0, m1 - 1)
        };
        let mut ctx = Band {
            t,
            cbuf: cbuf as *mut u8,
            dbuf: dbuf.map(|d| d as *mut u8),
        };
        if bat.reference {
            for &i in &bins_ref[b] {
                let tri = &bat.tris[i as usize];
                let st = &*bat.states[tri.state as usize];
                ctx.draw(st, tri, y0 as i32, y1 as i32);
            }
        } else {
            let mut sp = Box::new(Span::default());
            for &i in &bins_ref[b] {
                let tri = &bat.tris[i as usize];
                let st = &*bat.states[tri.state as usize];
                ctx.draw_spans(&mut sp, st, tri, y0 as i32, y1 as i32);
            }
        }
    };
    pool.run(bands, &job);
    batch.bins = bins;
    batch.order = order;
}

struct Band {
    t: Target,
    cbuf: *mut u8,
    dbuf: Option<*mut u8>,
}

#[inline(always)]
fn row_span(e: &Edge, y: i32) -> (i64, i64) {
    // A x + K >= 0 with K = B y + C.
    let k = e.b * y as i64 + e.c;
    if e.a > 0 {
        ((-k + e.a - 1).div_euclid(e.a), i64::MAX)
    } else if e.a < 0 {
        (i64::MIN, k.div_euclid(-e.a))
    } else if k >= 0 {
        (i64::MIN, i64::MAX)
    } else {
        (1, 0)
    }
}

impl Band {
    fn draw(&mut self, st: &DrawState, tri: &Tri, y0: i32, y1: i32) {
        let ya = tri.ymin.max(y0);
        let yb = tri.ymax.min(y1);
        let n = st.nslots;
        let mut cur = [0.0f32; NSLOT];
        for y in ya..=yb {
            let mut xl = tri.xmin as i64;
            let mut xr = tri.xmax as i64;
            for e in &tri.edges {
                let (l, r) = row_span(e, y);
                xl = xl.max(l);
                xr = xr.min(r);
            }
            if xl > xr {
                continue;
            }
            let (xl, xr) = (xl as i32, xr as i32);
            let fx = xl as f32 + 0.5 - tri.ox;
            let fy = y as f32 + 0.5 - tri.oy;
            let mut iw = tri.inv_w[0] + tri.inv_w[1] * fx + tri.inv_w[2] * fy;
            let mut dz = tri.depth[0] + tri.depth[1] * fx + tri.depth[2] * fy;
            for s in 0..n {
                cur[s] = tri.ac[s] + tri.adx[s] * fx + tri.ady[s] * fy;
            }
            for x in xl..=xr {
                self.pixel(st, tri, x, y, iw, dz, &cur);
                iw += tri.inv_w[1];
                dz += tri.depth[1];
                for s in 0..n {
                    cur[s] += tri.adx[s];
                }
            }
        }
    }

    #[inline(always)]
    fn pixel(
        &mut self,
        st: &DrawState,
        tri: &Tri,
        x: i32,
        y: i32,
        iw: f32,
        dz: f32,
        cur: &[f32; NSLOT],
    ) {
        match st.scissor.mode {
            1 if x >= st.scissor.x1
                && x <= st.scissor.x2
                && y >= st.scissor.y1
                && y <= st.scissor.y2 =>
            {
                return;
            }
            _ => {}
        }
        match st.pixel_mask {
            1 if (x / st.px_div) & 1 != 0 => return,
            2 if (x / st.px_div) & 1 != 0 || (y / st.px_div) & 1 == 0 => return,
            _ => {}
        }
        let t = &self.t;
        let row = if t.flip {
            t.height - 1 - y as u32
        } else {
            y as u32
        };
        let idx = tiled_index(x as u32, row, t.width, t.block32) as usize;
        let w = if iw != 0.0 { 1.0 / iw } else { 0.0 };
        let zf = if st.w_buffer { dz * w } else { dz };
        let dmax = t.dfmt.max();
        let depth = (zf.clamp(0.0, 1.0) * dmax as f32) as u32;
        let dptr = self.dbuf.map(|d| unsafe { d.add(idx * t.dfmt.bytes()) });
        let dslice = dptr.map(|p| unsafe { std::slice::from_raw_parts_mut(p, t.dfmt.bytes()) });
        let (stored_z, stored_s) = match &dslice {
            Some(s) if st.depth_read || st.stencil_read => t.dfmt.read(s),
            _ => (0, 0),
        };
        let has_stencil = t.dfmt == DepthFmt::D24S8 && dslice.is_some();
        let stencil_on = st.stencil.enabled && has_stencil;
        // Early depth rejection when nothing after it can have effects.
        let early = st.alpha_test.is_none() && !stencil_on && dslice.is_some();
        if early && !test(st.depth_func, depth, stored_z) {
            return;
        }
        // Attributes.
        let mut a = [0.0f32; NSLOT];
        for s in 0..st.nslots {
            a[s] = cur[s] * w;
        }
        // Textures.
        let mut tex = [0u32; 4];
        if st.need_tex != 0 {
            for u in 0..3 {
                if st.need_tex >> u & 1 == 0 {
                    continue;
                }
                let Some(smp) = &st.tex[u] else { continue };
                let (su, sv) = match u {
                    0 => (SLOT_TC0, SLOT_TC0 + 1),
                    1 => (SLOT_TC1, SLOT_TC1 + 1),
                    _ if st.tex2_from_tc1 => (SLOT_TC1, SLOT_TC1 + 1),
                    _ => (SLOT_TC2, SLOT_TC2 + 1),
                };
                let (mut tu, mut tv) = (a[su], a[sv]);
                tex[u] = match smp.kind {
                    TexKind::Cube | TexKind::ShadowCube => smp.sample_cube(tu, tv, a[SLOT_TC0W]),
                    _ => {
                        if smp.kind == TexKind::Projection {
                            let q = a[SLOT_TC0W];
                            if q != 0.0 {
                                tu /= q;
                                tv /= q;
                            }
                        }
                        let tex0 = &smp.faces[0];
                        let lod = if st.lod {
                            let lv = &tex0.levels[0];
                            // d(attr)/dx = (dA/dx - attr * dW/dx) * w.
                            let dudx = (tri.adx[su] - tu * tri.inv_w[1]) * w * lv.w as f32;
                            let dvdx = (tri.adx[sv] - tv * tri.inv_w[1]) * w * lv.h as f32;
                            let dudy = (tri.ady[su] - tu * tri.inv_w[2]) * w * lv.w as f32;
                            let dvdy = (tri.ady[sv] - tv * tri.inv_w[2]) * w * lv.h as f32;
                            let rho = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
                            Some(0.5 * rho.max(1e-12).log2())
                        } else {
                            None
                        };
                        smp.sample(tex0, tu, tv, lod)
                    }
                };
            }
            if st.need_tex & 8 != 0 {
                if let Some(p) = &st.proc {
                    let (su, sv) = match st.tex3_coords {
                        0 => (SLOT_TC0, SLOT_TC0 + 1),
                        1 => (SLOT_TC1, SLOT_TC1 + 1),
                        _ => (SLOT_TC2, SLOT_TC2 + 1),
                    };
                    tex[3] = p.sample(a[su], a[sv]);
                }
            }
        }
        let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let primary = [to8(a[0]), to8(a[1]), to8(a[2]), to8(a[3])];
        let (lp, ls) = match &st.light {
            Some(l) => {
                let q = [
                    a[SLOT_QUAT],
                    a[SLOT_QUAT + 1],
                    a[SLOT_QUAT + 2],
                    a[SLOT_QUAT + 3],
                ];
                let v = [a[SLOT_VIEW], a[SLOT_VIEW + 1], a[SLOT_VIEW + 2]];
                let (p, s) = l.shade(q, v, &tex);
                (p.map(to8), s.map(to8))
            }
            None => ([0; 4], [0; 4]),
        };
        let inputs = [
            primary,
            lp,
            ls,
            tex[0].to_le_bytes(),
            tex[1].to_le_bytes(),
            tex[2].to_le_bytes(),
            tex[3].to_le_bytes(),
        ];
        let mut color = st.comb.run(&inputs);
        if st.fog.active() {
            color = st.fog.apply(color, zf.clamp(0.0, 1.0));
        }
        if let Some((func, reference)) = st.alpha_test {
            if !test(func, color[3] as u32, reference as u32) {
                return;
            }
        }
        // Stencil and depth.
        if let Some(ds) = dslice {
            let mut new_s = stored_s;
            if stencil_on {
                if !st.stencil.passes(stored_s) {
                    if st.stencil_write {
                        let s = st.stencil.update(st.stencil.op_fail, stored_s);
                        ds[3] = s;
                    }
                    return;
                }
            }
            let zpass = early || test(st.depth_func, depth, stored_z);
            if stencil_on {
                new_s = st.stencil.update(
                    if zpass {
                        st.stencil.op_zpass
                    } else {
                        st.stencil.op_zfail
                    },
                    stored_s,
                );
            }
            if stencil_on && st.stencil_write && new_s != stored_s {
                ds[3] = new_s;
            }
            if !zpass {
                return;
            }
            if st.depth_write {
                t.dfmt.write_depth(ds, depth);
            }
        }
        if !st.color_write {
            return;
        }
        let cp = unsafe {
            std::slice::from_raw_parts_mut(self.cbuf.add(idx * t.cfmt.bytes()), t.cfmt.bytes())
        };
        let dst = if st.color_read {
            t.cfmt.decode(cp)
        } else {
            [0; 4]
        };
        let mut out = if st.blend.enabled {
            if st.blend.is_replace() {
                color
            } else {
                st.blend.apply(color, dst)
            }
        } else {
            let op = st.blend.logic_op;
            [0, 1, 2, 3].map(|c| logic_op(op, color[c], dst[c]))
        };
        for c in 0..4 {
            if !st.color_mask[c] {
                out[c] = dst[c];
            }
        }
        t.cfmt.encode(out, cp);
    }
}

/// `(v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8` per lane.
#[inline(always)]
fn to8x4(v: F4) -> [u8; 4] {
    v.clamp(0.0, 1.0)
        .mul(F4::splat(255.0))
        .add(F4::splat(0.5))
        .to_i32()
        .map(|x| x.clamp(0, 255) as u8)
}

/// Fragments of one row segment that passed the early tests, gathered
/// so the shading stages run over many fragments per decision.
struct Span {
    m: usize,
    idx: [u32; SPAN],
    zf: [f32; SPAN],
    depth: [u32; SPAN],
    stored_z: [u32; SPAN],
    stored_s: [u8; SPAN],
    /// Perspective-corrected attributes per slot.
    attr: [[f32; SPAN]; NSLOT],
    /// The inverse of the interpolated 1 / w (LOD needs it).
    w: [f32; SPAN],
    /// Combiner sources 0-6.
    inputs: [[Px; SPAN]; 7],
    color: [Px; SPAN],
}

impl Default for Span {
    fn default() -> Self {
        Span {
            m: 0,
            idx: [0; SPAN],
            zf: [0.0; SPAN],
            depth: [0; SPAN],
            stored_z: [0; SPAN],
            stored_s: [0; SPAN],
            attr: [[0.0; SPAN]; NSLOT],
            w: [0.0; SPAN],
            inputs: [[[0; 4]; SPAN]; 7],
            color: [[0; 4]; SPAN],
        }
    }
}

impl Band {
    /// `draw` with the fragment stages run per span: the per-pixel part
    /// (coverage, attribute stepping, the tests before shading) stays in
    /// pixel order, then texturing, lighting and the combiners run over
    /// the gathered fragments, then the per-pixel tail. Every fragment
    /// sees exactly the arithmetic of `pixel`.
    fn draw_spans(&mut self, sp: &mut Span, st: &DrawState, tri: &Tri, y0: i32, y1: i32) {
        let ya = tri.ymin.max(y0);
        let yb = tri.ymax.min(y1);
        let n = st.nslots;
        let t = self.t;
        let dbytes = t.dfmt.bytes();
        let dmax = t.dfmt.max() as f32;
        let read_ds = self.dbuf.is_some() && (st.depth_read || st.stencil_read);
        let has_stencil = t.dfmt == DepthFmt::D24S8 && self.dbuf.is_some();
        let stencil_on = st.stencil.enabled && has_stencil;
        let early = st.alpha_test.is_none() && !stencil_on && self.dbuf.is_some();
        let sc = st.scissor;
        let mut cur = [0.0f32; NSLOT];
        sp.m = 0;
        for y in ya..=yb {
            let mut xl = tri.xmin as i64;
            let mut xr = tri.xmax as i64;
            for e in &tri.edges {
                let (l, r) = row_span(e, y);
                xl = xl.max(l);
                xr = xr.min(r);
            }
            if xl > xr {
                continue;
            }
            let (xl, xr) = (xl as i32, xr as i32);
            let fx = xl as f32 + 0.5 - tri.ox;
            let fy = y as f32 + 0.5 - tri.oy;
            let mut iw = tri.inv_w[0] + tri.inv_w[1] * fx + tri.inv_w[2] * fy;
            let mut dz = tri.depth[0] + tri.depth[1] * fx + tri.depth[2] * fy;
            for s in 0..n {
                cur[s] = tri.ac[s] + tri.adx[s] * fx + tri.ady[s] * fy;
            }
            let row = if t.flip {
                t.height - 1 - y as u32
            } else {
                y as u32
            };
            let row_mask_out = st.pixel_mask == 2 && (y / st.px_div) & 1 == 0;
            let row_in_scissor = sc.mode == 1 && y >= sc.y1 && y <= sc.y2;
            for x in xl..=xr {
                let killed = (row_in_scissor && x >= sc.x1 && x <= sc.x2)
                    || ((st.pixel_mask == 1 || st.pixel_mask == 2)
                        && ((x / st.px_div) & 1 != 0 || row_mask_out));
                if !killed {
                    let idx = tiled_index(x as u32, row, t.width, t.block32);
                    let w = if iw != 0.0 { 1.0 / iw } else { 0.0 };
                    let zf = if st.w_buffer { dz * w } else { dz };
                    let depth = (zf.clamp(0.0, 1.0) * dmax) as u32;
                    let (stored_z, stored_s) = if read_ds {
                        // SAFETY: the band owns these rows of the buffer.
                        let p = unsafe { self.dbuf.unwrap().add(idx as usize * dbytes) };
                        t.dfmt
                            .read(unsafe { std::slice::from_raw_parts(p, dbytes) })
                    } else {
                        (0, 0)
                    };
                    if !(early && !test(st.depth_func, depth, stored_z)) {
                        let m = sp.m;
                        sp.idx[m] = idx;
                        sp.zf[m] = zf;
                        sp.depth[m] = depth;
                        sp.stored_z[m] = stored_z;
                        sp.stored_s[m] = stored_s;
                        sp.w[m] = w;
                        for s in 0..n {
                            sp.attr[s][m] = cur[s] * w;
                        }
                        sp.m = m + 1;
                        if sp.m == SPAN {
                            self.shade_span(sp, st, tri, early, stencil_on);
                        }
                    }
                }
                iw += tri.inv_w[1];
                dz += tri.depth[1];
                for s in 0..n {
                    cur[s] += tri.adx[s];
                }
            }
        }
        if sp.m > 0 {
            self.shade_span(sp, st, tri, early, stencil_on);
        }
    }

    fn shade_span(
        &mut self,
        sp: &mut Span,
        st: &DrawState,
        tri: &Tri,
        early: bool,
        stencil_on: bool,
    ) {
        let m = sp.m;
        sp.m = 0;
        let srcs = st.comb.sources_used();
        // Textures (combiner sources 3-6); zero where not sampled.
        for u in 0..4 {
            if srcs >> (3 + u) & 1 != 0 || st.light.is_some() {
                sp.inputs[3 + u][..m].fill([0; 4]);
            }
        }
        if st.need_tex != 0 {
            for u in 0..3 {
                if st.need_tex >> u & 1 == 0 {
                    continue;
                }
                let Some(smp) = &st.tex[u] else { continue };
                let (su, sv) = match u {
                    0 => (SLOT_TC0, SLOT_TC0 + 1),
                    1 => (SLOT_TC1, SLOT_TC1 + 1),
                    _ if st.tex2_from_tc1 => (SLOT_TC1, SLOT_TC1 + 1),
                    _ => (SLOT_TC2, SLOT_TC2 + 1),
                };
                let out = &mut sp.inputs[3 + u];
                let (au, av, aw) = (&sp.attr[su], &sp.attr[sv], &sp.attr[SLOT_TC0W]);
                match smp.kind {
                    TexKind::Cube | TexKind::ShadowCube => {
                        for i in 0..m {
                            out[i] = smp.sample_cube(au[i], av[i], aw[i]).to_le_bytes();
                        }
                    }
                    kind => {
                        let tex0 = &smp.faces[0];
                        let proj = kind == TexKind::Projection;
                        if !st.lod && !proj {
                            for i in 0..m {
                                out[i] = smp.sample(tex0, au[i], av[i], None).to_le_bytes();
                            }
                            continue;
                        }
                        let lv = &tex0.levels[0];
                        let (lw, lh) = (lv.w as f32, lv.h as f32);
                        if !proj && tex0.levels.len() == 1 && smp.mag_linear == smp.min_linear {
                            // One level, one filter: the LOD picks nothing.
                            for i in 0..m {
                                out[i] = smp
                                    .sample_level(tex0, 0, au[i], av[i], smp.mag_linear)
                                    .to_le_bytes();
                            }
                            continue;
                        }
                        if !proj {
                            // LOD for four fragments at once (same arithmetic).
                            let (adu, adv) = (F4::splat(tri.adx[su]), F4::splat(tri.adx[sv]));
                            let (ayu, ayv) = (F4::splat(tri.ady[su]), F4::splat(tri.ady[sv]));
                            let (iw1, iw2) = (F4::splat(tri.inv_w[1]), F4::splat(tri.inv_w[2]));
                            let (fw, fh) = (F4::splat(lw), F4::splat(lh));
                            let mut i = 0;
                            while i < m {
                                let lane = |k: usize| (i + k).min(m - 1);
                                let tu = F4::from_array([0, 1, 2, 3].map(|k| au[lane(k)]));
                                let tv = F4::from_array([0, 1, 2, 3].map(|k| av[lane(k)]));
                                let w = F4::from_array([0, 1, 2, 3].map(|k| sp.w[lane(k)]));
                                let dudx = adu.sub(tu.mul(iw1)).mul(w).mul(fw);
                                let dvdx = adv.sub(tv.mul(iw1)).mul(w).mul(fh);
                                let dudy = ayu.sub(tu.mul(iw2)).mul(w).mul(fw);
                                let dvdy = ayv.sub(tv.mul(iw2)).mul(w).mul(fh);
                                let rho = dudx
                                    .mul(dudx)
                                    .add(dvdx.mul(dvdx))
                                    .max(dudy.mul(dudy).add(dvdy.mul(dvdy)))
                                    .max(F4::splat(1e-12));
                                let lod = rho.to_array();
                                let (tu, tv) = (tu.to_array(), tv.to_array());
                                for k in 0..(m - i).min(4) {
                                    let l = 0.5 * lod[k].log2();
                                    out[i + k] =
                                        smp.sample(tex0, tu[k], tv[k], Some(l)).to_le_bytes();
                                }
                                i += 4;
                            }
                            continue;
                        }
                        for i in 0..m {
                            let (mut tu, mut tv) = (au[i], av[i]);
                            if proj {
                                let q = aw[i];
                                if q != 0.0 {
                                    tu /= q;
                                    tv /= q;
                                }
                            }
                            let lod = if st.lod {
                                let w = sp.w[i];
                                let dudx = (tri.adx[su] - tu * tri.inv_w[1]) * w * lw;
                                let dvdx = (tri.adx[sv] - tv * tri.inv_w[1]) * w * lh;
                                let dudy = (tri.ady[su] - tu * tri.inv_w[2]) * w * lw;
                                let dvdy = (tri.ady[sv] - tv * tri.inv_w[2]) * w * lh;
                                let rho =
                                    (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
                                Some(0.5 * rho.max(1e-12).log2())
                            } else {
                                None
                            };
                            out[i] = smp.sample(tex0, tu, tv, lod).to_le_bytes();
                        }
                    }
                }
            }
            if st.need_tex & 8 != 0 {
                if let Some(p) = &st.proc {
                    let (su, sv) = match st.tex3_coords {
                        0 => (SLOT_TC0, SLOT_TC0 + 1),
                        1 => (SLOT_TC1, SLOT_TC1 + 1),
                        _ => (SLOT_TC2, SLOT_TC2 + 1),
                    };
                    let out = &mut sp.inputs[6];
                    for i in 0..m {
                        out[i] = p.sample(sp.attr[su][i], sp.attr[sv][i]).to_le_bytes();
                    }
                }
            }
        }
        let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        if srcs & 1 != 0 {
            let prim = &mut sp.inputs[0];
            for i in 0..m {
                prim[i] = [
                    to8(sp.attr[0][i]),
                    to8(sp.attr[1][i]),
                    to8(sp.attr[2][i]),
                    to8(sp.attr[3][i]),
                ];
            }
        }
        if srcs & 6 != 0 {
            match &st.light {
                Some(l) => {
                    // Four fragments per call; a partial group repeats its
                    // last fragment (results of the copies are dropped).
                    let mut i = 0;
                    while i < m {
                        let lane = |k: usize| (i + k).min(m - 1);
                        let a =
                            |s: usize| F4::from_array([0, 1, 2, 3].map(|k| sp.attr[s][lane(k)]));
                        let q = [
                            a(SLOT_QUAT),
                            a(SLOT_QUAT + 1),
                            a(SLOT_QUAT + 2),
                            a(SLOT_QUAT + 3),
                        ];
                        let v = [a(SLOT_VIEW), a(SLOT_VIEW + 1), a(SLOT_VIEW + 2)];
                        let tex: [[u32; 4]; 4] = std::array::from_fn(|k| {
                            [3, 4, 5, 6].map(|u| u32::from_le_bytes(sp.inputs[u][lane(k)]))
                        });
                        let (p, s) = l.shade4(q, v, &tex);
                        let (p, s) = (p.map(to8x4), s.map(to8x4));
                        for k in 0..(m - i).min(4) {
                            sp.inputs[1][i + k] = [p[0][k], p[1][k], p[2][k], p[3][k]];
                            sp.inputs[2][i + k] = [s[0][k], s[1][k], s[2][k], s[3][k]];
                        }
                        i += 4;
                    }
                }
                None => {
                    sp.inputs[1][..m].fill([0; 4]);
                    sp.inputs[2][..m].fill([0; 4]);
                }
            }
        }
        st.comb.run_span(&sp.inputs, m, &mut sp.color);
        let t = self.t;
        let dbytes = t.dfmt.bytes();
        let cbytes = t.cfmt.bytes();
        for i in 0..m {
            let mut color = sp.color[i];
            let zf = sp.zf[i];
            if st.fog.active() {
                color = st.fog.apply(color, zf.clamp(0.0, 1.0));
            }
            if let Some((func, reference)) = st.alpha_test {
                if !test(func, color[3] as u32, reference as u32) {
                    continue;
                }
            }
            let idx = sp.idx[i] as usize;
            if let Some(d) = self.dbuf {
                // SAFETY: the band owns these rows of the buffer.
                let ds = unsafe { std::slice::from_raw_parts_mut(d.add(idx * dbytes), dbytes) };
                let (stored_z, stored_s) = (sp.stored_z[i], sp.stored_s[i]);
                let depth = sp.depth[i];
                let mut new_s = stored_s;
                if stencil_on {
                    if !st.stencil.passes(stored_s) {
                        if st.stencil_write {
                            let s = st.stencil.update(st.stencil.op_fail, stored_s);
                            ds[3] = s;
                        }
                        continue;
                    }
                }
                let zpass = early || test(st.depth_func, depth, stored_z);
                if stencil_on {
                    new_s = st.stencil.update(
                        if zpass {
                            st.stencil.op_zpass
                        } else {
                            st.stencil.op_zfail
                        },
                        stored_s,
                    );
                }
                if stencil_on && st.stencil_write && new_s != stored_s {
                    ds[3] = new_s;
                }
                if !zpass {
                    continue;
                }
                if st.depth_write {
                    t.dfmt.write_depth(ds, depth);
                }
            }
            if !st.color_write {
                continue;
            }
            // SAFETY: the band owns these rows of the buffer.
            let cp = unsafe { std::slice::from_raw_parts_mut(self.cbuf.add(idx * cbytes), cbytes) };
            let dst = if st.color_read {
                t.cfmt.decode(cp)
            } else {
                [0; 4]
            };
            let mut out = if st.blend.enabled {
                if st.blend.is_replace() {
                    color
                } else {
                    st.blend.apply(color, dst)
                }
            } else {
                let op = st.blend.logic_op;
                [0, 1, 2, 3].map(|c| logic_op(op, color[c], dst[c]))
            };
            for c in 0..4 {
                if !st.color_mask[c] {
                    out[c] = dst[c];
                }
            }
            t.cfmt.encode(out, cp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_span_solves_edges() {
        // A x + B y + C >= 0 with A = 2, C = -5 -> x >= 2.5 -> 3.
        let e = Edge { a: 2, b: 0, c: -5 };
        assert_eq!(row_span(&e, 0).0, 3);
        let e = Edge { a: 2, b: 0, c: -4 };
        assert_eq!(row_span(&e, 0).0, 2);
        let e = Edge { a: -2, b: 0, c: 5 };
        assert_eq!(row_span(&e, 0).1, 2);
        let e = Edge { a: -2, b: 0, c: -1 };
        assert_eq!(row_span(&e, 0).1, -1);
        let e = Edge { a: 0, b: 1, c: -3 };
        assert!(row_span(&e, 2).0 > row_span(&e, 2).1);
        assert_eq!(row_span(&e, 3), (i64::MIN, i64::MAX));
    }
}
