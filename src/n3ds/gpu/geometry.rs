//! Geometry pipeline: vertex attribute loading, output mapping,
//! primitive assembly, clipping and the viewport transform.

use super::fb::MemRaw;
use super::raster::WinVert;
use super::regs::*;
use super::state::{NSLOT, SLOT_SEM, Viewport};

/// A shaded vertex by output semantic (3dbrew SH_OUTMAP values):
/// 0-3 position, 4-7 normal quaternion, 8-11 colour, 12-13 texcoord0,
/// 14-15 texcoord1, 16 texcoord0.w, 18-20 view, 22-23 texcoord2.
pub type OutVert = [f32; 24];

#[derive(Clone, Copy, Debug)]
struct Comp {
    /// Attribute index, or 0xFF for padding.
    attr: u8,
    offset: u32,
    ty: u8,
    n: u8,
}

#[derive(Clone, Debug)]
struct Buffer {
    addr: u32,
    stride: u32,
    comps: Vec<Comp>,
    /// Bytes of one vertex that the components read.
    span: u32,
    /// Host address of vertex 0 when `bind` validated the range.
    host: Option<usize>,
}

/// Vertex attribute loader configuration for one draw.
#[derive(Clone, Debug)]
pub struct Loader {
    bufs: Vec<Buffer>,
    /// Vertex index range `bind` checked.
    bound: (u32, u32),
    /// Value per attribute when no array provides it.
    defaults: [[f32; 4]; 16],
    count: usize,
    /// Attribute k -> input register.
    perm: [u8; 16],
}

impl Loader {
    pub fn from_regs(r: &[u32], fixed: &[[f32; 4]; 12]) -> Loader {
        let base = (r[ATTRIBBUFFERS_LOC] & 0x1FFF_FFFE) << 3;
        let fmt = r[ATTRIBBUFFERS_FORMAT_LOW] as u64
            | ((r[ATTRIBBUFFERS_FORMAT_HIGH] as u64 & 0xFFFF) << 32);
        let count = ((r[ATTRIBBUFFERS_FORMAT_HIGH] >> 28) + 1) as usize;
        let mut bufs = Vec::new();
        let mut from_array = 0u32;
        for i in 0..12 {
            let b = ATTRIBBUFFER0_OFFSET + i * 3;
            let c1 = r[b + 1] as u64 | (r[b + 2] as u64 & 0xFFFF) << 32;
            let c2 = r[b + 2];
            let n = (c2 >> 28) as usize;
            let stride = (c2 >> 16) & 0xFF;
            if n == 0 {
                continue;
            }
            let mut comps = Vec::with_capacity(n);
            let mut off = 0u32;
            for k in 0..n {
                let v = ((c1 >> (4 * k)) & 15) as u8;
                if v < 12 {
                    let ty = ((fmt >> (4 * v)) & 3) as u8;
                    let size = ((fmt >> (4 * v + 2)) & 3) as u8 + 1;
                    let el = [1, 1, 2, 4][ty as usize];
                    off = off.next_multiple_of(el);
                    comps.push(Comp {
                        attr: v,
                        offset: off,
                        ty,
                        n: size,
                    });
                    from_array |= 1 << v;
                    off += el * size as u32;
                } else {
                    off = off.next_multiple_of(4) + 4 * (v as u32 - 11);
                }
            }
            let span = comps
                .iter()
                .map(|c| c.offset + [1, 1, 2, 4][c.ty as usize] * c.n as u32)
                .max()
                .unwrap_or(0);
            bufs.push(Buffer {
                addr: base.wrapping_add(r[b] & 0x0FFF_FFFF),
                stride,
                comps,
                span,
                host: None,
            });
        }
        let mut defaults = [[0.0, 0.0, 0.0, 1.0]; 16];
        for k in 0..12 {
            if from_array >> k & 1 == 0 {
                defaults[k] = fixed[k];
            }
        }
        let p = r[VSH_BASE + SH_PERMUTATION_LOW] as u64
            | (r[VSH_BASE + SH_PERMUTATION_HIGH] as u64) << 32;
        let perm = std::array::from_fn(|k| ((p >> (4 * k)) & 15) as u8);
        Loader {
            bufs,
            bound: (1, 0),
            defaults,
            count: count.min(16),
            perm,
        }
    }

    /// Resolves the buffers for vertices `lo..=hi` once, so `load` reads
    /// them without per-access address checks.
    pub fn bind(&mut self, raw: &MemRaw, lo: u32, hi: u32) {
        let mut ok = true;
        for b in &mut self.bufs {
            let start = b.addr.wrapping_add(lo.wrapping_mul(b.stride));
            let len = (hi - lo) as u64 * b.stride as u64 + b.span as u64;
            b.host = match raw.ptr(start, len as usize) {
                Some(p) if len < 1 << 31 => {
                    Some((p as usize).wrapping_sub((lo as usize).wrapping_mul(b.stride as usize)))
                }
                _ => {
                    ok = false;
                    None
                }
            };
        }
        self.bound = if ok { (lo, hi) } else { (1, 0) };
    }

    /// Fills the input registers v0-v15 for vertex `index`.
    #[inline]
    pub fn load(&self, raw: &MemRaw, index: u32, v: &mut [[f32; 4]]) {
        let mut vals = self.defaults;
        if index >= self.bound.0 && index <= self.bound.1 {
            for b in &self.bufs {
                let Some(h) = b.host else { continue };
                let p = h.wrapping_add(index as usize * b.stride as usize) as *const u8;
                for c in &b.comps {
                    let q = unsafe { p.add(c.offset as usize) };
                    let mut out = [0.0, 0.0, 0.0, 1.0];
                    // SAFETY: `bind` checked the whole range.
                    unsafe {
                        for k in 0..c.n as usize {
                            out[k] = match c.ty {
                                0 => *q.add(k) as i8 as f32,
                                1 => *q.add(k) as f32,
                                2 => (q.add(2 * k) as *const i16).read_unaligned() as f32,
                                _ => (q.add(4 * k) as *const f32).read_unaligned(),
                            };
                        }
                    }
                    vals[c.attr as usize] = out;
                }
            }
            for k in 0..self.count {
                v[self.perm[k] as usize & 15] = vals[k];
            }
            return;
        }
        for b in &self.bufs {
            let base = b.addr.wrapping_add(index.wrapping_mul(b.stride));
            for c in &b.comps {
                let el = [1usize, 1, 2, 4][c.ty as usize];
                let len = el * c.n as usize;
                // SAFETY: only read while no drawing threads run.
                let Some(p) = (unsafe { raw.slice(base.wrapping_add(c.offset), len) }) else {
                    continue;
                };
                let mut out = [0.0, 0.0, 0.0, 1.0];
                for k in 0..c.n as usize {
                    out[k] = match c.ty {
                        0 => p[k] as i8 as f32,
                        1 => p[k] as f32,
                        2 => i16::from_le_bytes([p[2 * k], p[2 * k + 1]]) as f32,
                        _ => {
                            f32::from_le_bytes([p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]])
                        }
                    };
                }
                vals[c.attr as usize] = out;
            }
        }
        for k in 0..self.count {
            v[self.perm[k] as usize & 15] = vals[k];
        }
    }

    /// Places immediate-mode / fixed attribute values (attribute order).
    pub fn place(&self, attrs: &[[f32; 4]], v: &mut [[f32; 4]]) {
        for (k, a) in attrs.iter().enumerate().take(16) {
            v[self.perm[k] as usize & 15] = *a;
        }
    }

    /// The loader as the host-GPU vertex fetch runs it, over vertices
    /// `bind` resolved (their bytes copied into `blob`). None when `bind`
    /// found a buffer outside memory (the CPU path reads what it can).
    pub fn gpu_input(&self, raw: &MemRaw, blob: &mut Blob) -> Option<GpuInput> {
        let (lo, hi) = self.bound;
        if lo > hi {
            return None;
        }
        let mut bufs = Vec::with_capacity(self.bufs.len());
        for b in &self.bufs {
            if b.comps.is_empty() {
                continue;
            }
            let start = b.addr.wrapping_add(lo.wrapping_mul(b.stride));
            let len = (hi - lo) as usize * b.stride as usize + b.span as usize;
            bufs.push(GpuBuf {
                at: blob.place(raw, start, len)?,
                stride: b.stride,
                comps: b.comps.iter().map(|c| (c.attr, c.offset, c.ty, c.n)).collect(),
            });
        }
        Some(GpuInput {
            bufs,
            defaults: self.defaults,
            count: self.count,
            perm: self.perm,
        })
    }
}

/// Memory a batch's host-GPU draws read, each range copied once.
#[derive(Default)]
pub struct Blob {
    pub bytes: Vec<u8>,
    /// (physical start, end, offset in `bytes`).
    ranges: Vec<(u32, u64, u32)>,
}

impl Blob {
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.ranges.clear();
    }

    /// Offset in `bytes` of physical `start..start + len` (copied unless
    /// a copied range holds it); None outside memory.
    pub fn place(&mut self, raw: &MemRaw, start: u32, len: usize) -> Option<u32> {
        let end = start as u64 + len as u64;
        for &(s, e, at) in &self.ranges {
            if start >= s && end <= e {
                return Some(at + (start - s));
            }
        }
        // SAFETY: read while no drawing threads run.
        let src = unsafe { raw.slice(start, len) }?;
        let at = self.bytes.len();
        if at + len >= 1 << 30 {
            return None;
        }
        self.bytes.extend_from_slice(src);
        self.ranges.push((start, end, at as u32));
        Some(at as u32)
    }
}

/// One attribute buffer of a host-GPU draw.
#[derive(Clone, Debug)]
pub struct GpuBuf {
    /// Offset in the blob of the first bound vertex.
    pub at: u32,
    pub stride: u32,
    /// (attribute, offset in the vertex, type, count).
    pub comps: Vec<(u8, u32, u8, u8)>,
}

/// A loader for the host-GPU vertex fetch.
#[derive(Clone, Debug)]
pub struct GpuInput {
    pub bufs: Vec<GpuBuf>,
    pub defaults: [[f32; 4]; 16],
    pub count: usize,
    pub perm: [u8; 16],
}

/// Output register components -> semantics.
#[derive(Clone, Copy, Debug)]
pub struct OutMap {
    /// Per semantic: output register (0xFF = unmapped) and component.
    src: [(u8, u8); 24],
}

impl OutMap {
    /// `mask` = the unit's OUTMAP_MASK (enabled output registers).
    pub fn from_regs(r: &[u32], mask: u32) -> OutMap {
        let total = (r[SH_OUTMAP_TOTAL] & 7) as usize;
        let mut src = [(0xFF, 0); 24];
        let mut slot = 0;
        for o in 0..16 {
            if mask >> o & 1 == 0 {
                continue;
            }
            if slot >= total.min(7) {
                break;
            }
            let m = r[SH_OUTMAP_O0 + slot];
            for c in 0..4 {
                let sem = ((m >> (8 * c)) & 0x1F) as usize;
                if sem < 24 {
                    src[sem] = (o as u8, c as u8);
                }
            }
            slot += 1;
        }
        OutMap { src }
    }

    /// Per semantic: (output register, component), register 0xFF =
    /// unmapped (0).
    pub fn entries(&self) -> [(u8, u8); 24] {
        self.src
    }

    /// Output components read (bit 4 * register + component).
    pub fn used(&self) -> u64 {
        self.src
            .iter()
            .filter(|e| e.0 != 0xFF)
            .fold(0, |m, &(o, c)| m | 1 << (4 * (o as u32 & 15) + c as u32))
    }

    #[inline]
    pub fn map(&self, out: &[[f32; 4]]) -> OutVert {
        let mut v = [0.0; 24];
        for (s, &(o, c)) in self.src.iter().enumerate() {
            if o != 0xFF {
                v[s] = out[o as usize][c as usize];
            }
        }
        v
    }
}

/// Primitive assembly (triangle lists, strips, fans) over vertex
/// handles (indices into shaded vertices, or the vertices themselves).
#[derive(Clone)]
pub struct Assembler<T: Copy> {
    pub mode: u8,
    buf: [Option<T>; 2],
    n: usize,
    odd: bool,
}

impl<T: Copy> Assembler<T> {
    pub fn new(mode: u8) -> Assembler<T> {
        Assembler {
            mode,
            buf: [None, None],
            n: 0,
            odd: false,
        }
    }

    pub fn reset(&mut self) {
        self.n = 0;
        self.odd = false;
    }

    /// Savestates: the vertices waiting for a triangle, their count and
    /// the strip parity.
    pub fn pending(&self) -> ([Option<T>; 2], usize, bool) {
        (self.buf, self.n, self.odd)
    }

    pub fn with_pending(mode: u8, buf: [Option<T>; 2], n: usize, odd: bool) -> Assembler<T> {
        let n = n.min(2);
        // `push` relies on the first `n` slots being filled.
        let n = if buf[..n].iter().all(|v| v.is_some()) {
            n
        } else {
            0
        };
        Assembler { mode, buf, n, odd }
    }

    /// Adds a vertex; returns a triangle when one is complete.
    #[inline]
    pub fn push(&mut self, v: T) -> Option<[T; 3]> {
        if self.n < 2 {
            self.buf[self.n] = Some(v);
            self.n += 1;
            return None;
        }
        let (a, b) = (self.buf[0].unwrap(), self.buf[1].unwrap());
        match self.mode {
            1 => {
                let t = if self.odd { [b, a, v] } else { [a, b, v] };
                self.buf = [Some(b), Some(v)];
                self.odd = !self.odd;
                Some(t)
            }
            2 => {
                self.buf[1] = Some(v);
                Some([a, b, v])
            }
            _ => {
                self.n = 0;
                Some([a, b, v])
            }
        }
    }
}

const MAX_POLY: usize = 12;

#[inline]
fn dist(p: &[f32; 4], v: &OutVert, bias: f32) -> f32 {
    p[0] * v[0] + p[1] * v[1] + p[2] * v[2] + p[3] * v[3] - bias
}

/// Clip planes: -w <= x <= w, -w <= y <= w, -w <= z <= 0, w > 0.
const PLANES: [([f32; 4], f32); 7] = [
    ([-1.0, 0.0, 0.0, 1.0], 0.0),
    ([1.0, 0.0, 0.0, 1.0], 0.0),
    ([0.0, -1.0, 0.0, 1.0], 0.0),
    ([0.0, 1.0, 0.0, 1.0], 0.0),
    ([0.0, 0.0, -1.0, 0.0], 0.0),
    ([0.0, 0.0, 1.0, 1.0], 0.0),
    ([0.0, 0.0, 0.0, 1.0], 1.0e-6),
];

/// Clips a triangle and transforms it to window space. Returns the
/// number of polygon vertices written to `out` (0 = rejected).
pub fn clip(vp: &Viewport, tri: [&OutVert; 3], out: &mut [WinVert; MAX_POLY]) -> usize {
    let mut planes: [([f32; 4], f32); 8] = [([0.0; 4], 0.0); 8];
    planes[..7].copy_from_slice(&PLANES);
    let np = if let Some(c) = vp.clip {
        planes[7] = (c, 0.0);
        8
    } else {
        7
    };
    // Fast accept: -w <= x, y <= w, -w <= z <= 0, w > 0 (+ user plane).
    let inside = |v: &OutVert| {
        let w = v[3];
        w > 1.0e-6
            && v[0].abs() <= w
            && v[1].abs() <= w
            && v[2] <= 0.0
            && v[2] >= -w
            && vp.clip.is_none_or(|c| dist(&c, v, 0.0) >= 0.0)
    };
    if tri.iter().all(|v| inside(v)) {
        for k in 0..3 {
            out[k] = to_win(vp, tri[k]);
        }
        return 3;
    }
    // Until a plane cuts it, the polygon is the triangle itself: a plane
    // with every corner inside keeps it as it is, one with every corner
    // outside leaves nothing - what the general loop below gives for
    // them, decided from the three corners without copying them. Most
    // triangles that are not drawn are rejected here (whole meshes
    // outside the view).
    let mut first = np;
    for (i, (p, bias)) in planes[..np].iter().enumerate() {
        let d = tri.map(|v| dist(p, v, *bias));
        if d.iter().all(|&x| x >= 0.0) {
            continue;
        }
        if d.iter().all(|&x| x < 0.0) {
            return 0;
        }
        first = i;
        break;
    }
    if first == np {
        for k in 0..3 {
            out[k] = to_win(vp, tri[k]);
        }
        return 3;
    }
    let mut buf_a: [OutVert; MAX_POLY] = [[0.0; 24]; MAX_POLY];
    let mut buf_b: [OutVert; MAX_POLY] = [[0.0; 24]; MAX_POLY];
    // The polygon and the next one; swapped by reference per plane.
    let (mut a, mut b) = (&mut buf_a, &mut buf_b);
    for k in 0..3 {
        a[k] = *tri[k];
    }
    let mut n = 3;
    for (p, bias) in &planes[first..np] {
        let mut m = 0;
        for i in 0..n {
            let cur = &a[i];
            let nxt = &a[(i + 1) % n];
            let dc = dist(p, cur, *bias);
            let dn = dist(p, nxt, *bias);
            if dc >= 0.0 {
                if m < MAX_POLY {
                    b[m] = *cur;
                    m += 1;
                }
            }
            if (dc >= 0.0) != (dn >= 0.0) {
                let t = dc / (dc - dn);
                let mut v = [0.0; 24];
                for k in 0..24 {
                    v[k] = cur[k] + (nxt[k] - cur[k]) * t;
                }
                if m < MAX_POLY {
                    b[m] = v;
                    m += 1;
                }
            }
        }
        n = m;
        std::mem::swap(&mut a, &mut b);
        if n < 3 {
            return 0;
        }
    }
    for k in 0..n {
        out[k] = to_win(vp, &a[k]);
    }
    n
}

#[inline]
pub fn to_win(vp: &Viewport, v: &OutVert) -> WinVert {
    let inv_w = 1.0 / v[3];
    let mut attr = [0.0; NSLOT];
    for s in 0..NSLOT {
        attr[s] = v[SLOT_SEM[s]];
    }
    WinVert {
        x: v[0] * inv_w * vp.half_w + vp.half_w + vp.x,
        y: v[1] * inv_w * vp.half_h + vp.half_h + vp.y,
        z: vp.depth_scale * v[2] * inv_w + vp.depth_offset,
        inv_w,
        attr,
    }
}

pub const POLY_MAX: usize = MAX_POLY;

#[cfg(test)]
mod tests {
    use super::*;

    fn vp() -> Viewport {
        Viewport {
            half_w: 50.0,
            half_h: 50.0,
            x: 0.0,
            y: 0.0,
            depth_scale: -1.0,
            depth_offset: 0.0,
            clip: None,
        }
    }

    fn v(x: f32, y: f32, z: f32, w: f32) -> OutVert {
        let mut o = [0.0; 24];
        o[..4].copy_from_slice(&[x, y, z, w]);
        o[8] = x; // colour r follows x for interpolation checks
        o
    }

    #[test]
    fn inside_triangle_maps_to_window() {
        let mut out = [to_win(&vp(), &v(0.0, 0.0, 0.0, 1.0)); MAX_POLY];
        let n = clip(
            &vp(),
            [
                &v(-1.0, -1.0, -0.5, 1.0),
                &v(1.0, -1.0, -0.5, 1.0),
                &v(0.0, 1.0, -0.5, 1.0),
            ],
            &mut out,
        );
        assert_eq!(n, 3);
        assert_eq!((out[0].x, out[0].y, out[0].z), (0.0, 0.0, 0.5));
        assert_eq!((out[2].x, out[2].y), (50.0, 100.0));
    }

    #[test]
    fn clipping_against_the_frustum() {
        let mut out = [to_win(&vp(), &v(0.0, 0.0, 0.0, 1.0)); MAX_POLY];
        // One vertex far right: clipped at x = w.
        let n = clip(
            &vp(),
            [
                &v(0.0, -0.5, -0.5, 1.0),
                &v(3.0, 0.0, -0.5, 1.0),
                &v(0.0, 0.5, -0.5, 1.0),
            ],
            &mut out,
        );
        assert_eq!(n, 4);
        assert!(out[..n].iter().all(|p| p.x <= 100.0 + 1e-3));
        // Colour interpolated at the cut: r = x = 1 there.
        assert!(out[..n].iter().any(|p| (p.attr[0] - 1.0).abs() < 1e-5));
        // Entirely behind the near plane (z > 0): rejected.
        assert_eq!(
            clip(
                &vp(),
                [
                    &v(0.0, 0.0, 0.5, 1.0),
                    &v(1.0, 0.0, 0.5, 1.0),
                    &v(0.0, 1.0, 0.5, 1.0)
                ],
                &mut out
            ),
            0
        );
        // Behind the eye (w < 0): rejected.
        assert_eq!(
            clip(
                &vp(),
                [
                    &v(0.0, 0.0, 0.5, -1.0),
                    &v(1.0, 0.0, 0.5, -1.0),
                    &v(0.0, 1.0, 0.5, -1.0)
                ],
                &mut out
            ),
            0
        );
        // User clip plane x >= 0 keeps the right half.
        let mut p = vp();
        p.clip = Some([1.0, 0.0, 0.0, 0.0]);
        let n = clip(
            &p,
            [
                &v(-1.0, -1.0, -0.5, 1.0),
                &v(1.0, -1.0, -0.5, 1.0),
                &v(0.0, 1.0, -0.5, 1.0),
            ],
            &mut out,
        );
        assert!(n >= 3 && out[..n].iter().all(|q| q.x >= 50.0 - 1e-3));
    }

    /// The fast accept, then plain Sutherland-Hodgman over every plane
    /// (what `clip` did before deciding uncut planes from the corners):
    /// the spec for the test.
    fn clip_every_plane(
        vp: &Viewport,
        tri: [&OutVert; 3],
        out: &mut [WinVert; MAX_POLY],
    ) -> usize {
        let mut planes = PLANES.to_vec();
        if let Some(c) = vp.clip {
            planes.push((c, 0.0));
        }
        let inside = |v: &OutVert| {
            let w = v[3];
            w > 1.0e-6
                && v[0].abs() <= w
                && v[1].abs() <= w
                && v[2] <= 0.0
                && v[2] >= -w
                && vp.clip.is_none_or(|c| dist(&c, v, 0.0) >= 0.0)
        };
        let mut a: Vec<OutVert> = tri.iter().map(|v| **v).collect();
        let run = if a.iter().all(|v| inside(v)) { 0 } else { planes.len() };
        for (p, bias) in &planes[..run] {
            let mut b = Vec::new();
            for i in 0..a.len() {
                let (cur, nxt) = (&a[i], &a[(i + 1) % a.len()]);
                let (dc, dn) = (dist(p, cur, *bias), dist(p, nxt, *bias));
                if dc >= 0.0 && b.len() < MAX_POLY {
                    b.push(*cur);
                }
                if (dc >= 0.0) != (dn >= 0.0) {
                    let t = dc / (dc - dn);
                    let mut v = [0.0; 24];
                    for k in 0..24 {
                        v[k] = cur[k] + (nxt[k] - cur[k]) * t;
                    }
                    if b.len() < MAX_POLY {
                        b.push(v);
                    }
                }
            }
            a = b;
            if a.len() < 3 {
                return 0;
            }
        }
        for (k, v) in a.iter().enumerate() {
            out[k] = to_win(vp, v);
        }
        a.len()
    }

    #[test]
    fn clip_matches_clipping_at_every_plane() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let zero = to_win(&vp(), &v(0.0, 0.0, 0.0, 1.0));
        let (mut rejected, mut cut) = (0, 0);
        for round in 0..200_000 {
            let mut p = vp();
            if round % 3 == 0 {
                p.clip = Some([1.0, -0.5, 0.25, 0.1]);
            }
            // Corners around the view volume, some exactly on its planes,
            // some behind the eye, a few NaN / infinite.
            let mut c = [[0.0f32; 24]; 3];
            for q in &mut c {
                for k in (0..24).rev() {
                    let r = rnd();
                    q[k] = match (r >> 56) as u8 {
                        0 if k < 4 => f32::NAN,
                        1 if k < 4 => f32::INFINITY,
                        2..=9 if k < 3 => q[3],
                        10..=17 if k < 3 => -q[3],
                        _ => ((r & 0xFFFF) as f32 / 65535.0 - 0.5) * 6.0,
                    };
                }
                if rnd() % 4 != 0 {
                    q[3] = q[3].abs() + 0.5;
                }
            }
            let (mut o1, mut o2) = ([zero; MAX_POLY], [zero; MAX_POLY]);
            let n1 = clip(&p, [&c[0], &c[1], &c[2]], &mut o1);
            let n2 = clip_every_plane(&p, [&c[0], &c[1], &c[2]], &mut o2);
            assert_eq!(n1, n2, "round {round}: {c:?}");
            for k in 0..n1 {
                // Bit-exact; a NaN is any NaN (its sign depends on the
                // order the compiler gives the operands, nothing reads it).
                let bits = |w: &WinVert| {
                    let mut b = vec![w.x, w.y, w.z, w.inv_w];
                    b.extend(w.attr);
                    b.iter()
                        .map(|f| if f.is_nan() { u32::MAX } else { f.to_bits() })
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&o1[k]), bits(&o2[k]), "round {round} vertex {k}");
            }
            rejected += (n1 == 0) as u32;
            cut += (n1 > 3) as u32;
        }
        // The rounds cover all three outcomes.
        assert!(rejected > 10_000 && cut > 10_000, "{rejected} rejected, {cut} cut");
    }

    #[test]
    fn strips_and_fans() {
        let vs: Vec<OutVert> = (0..5).map(|i| v(i as f32, 0.0, 0.0, 1.0)).collect();
        let ids = |t: [OutVert; 3]| t.map(|q| q[0] as i32);
        let mut a = Assembler::new(1);
        let tris: Vec<_> = vs.iter().filter_map(|q| a.push(*q)).map(ids).collect();
        assert_eq!(tris, vec![[0, 1, 2], [2, 1, 3], [2, 3, 4]]);
        let mut a = Assembler::new(2);
        let tris: Vec<_> = vs.iter().filter_map(|q| a.push(*q)).map(ids).collect();
        assert_eq!(tris, vec![[0, 1, 2], [0, 2, 3], [0, 3, 4]]);
        let mut a = Assembler::new(0);
        let tris: Vec<_> = vs
            .iter()
            .chain(vs.iter())
            .filter_map(|q| a.push(*q))
            .map(ids)
            .collect();
        assert_eq!(tris, vec![[0, 1, 2], [3, 4, 0], [1, 2, 3]]);
    }

    #[test]
    fn loader_formats_alignment_and_permutation() {
        let mut mem = crate::n3ds::mem::PhysMem::new(false);
        let base = crate::n3ds::mem::VRAM_BASE;
        // Vertex: byte x3 (attr 0), pad to 2, short x2 (attr 1), float x1 (attr 2).
        // Layout: b b b . s s s s f f f f  = 12 bytes, stride 12.
        let mut bytes = vec![];
        for i in 0..2i32 {
            bytes.extend_from_slice(&[(-1 - i) as i8 as u8, 2, 3, 0xEE]);
            bytes.extend_from_slice(&(-300i16 - i as i16).to_le_bytes());
            bytes.extend_from_slice(&7i16.to_le_bytes());
            bytes.extend_from_slice(&(1.5f32 + i as f32).to_le_bytes());
        }
        mem.vram[0x100..0x100 + bytes.len()].copy_from_slice(&bytes);
        let mut r = vec![0u32; 0x300];
        r[ATTRIBBUFFERS_LOC] = base >> 3;
        // attr0: byte (0) size 3 (2); attr1: short (2) size 2 (1); attr2: float (3) size 1 (0); attr3 fixed.
        r[ATTRIBBUFFERS_FORMAT_LOW] = (0 | 2 << 2) | (2 | 1 << 2) << 4 | 3 << 8;
        r[ATTRIBBUFFERS_FORMAT_HIGH] = 3 << 28 | 1 << 19;
        r[ATTRIBBUFFER0_OFFSET] = 0x100;
        r[ATTRIBBUFFER0_OFFSET + 1] = 0x210;
        r[ATTRIBBUFFER0_OFFSET + 2] = 3 << 28 | 12 << 16;
        // attr k -> v(3 - k)
        r[VSH_BASE + SH_PERMUTATION_LOW] = 3 | 2 << 4 | 1 << 8 | 0 << 12;
        let mut fixed = [[0.0; 4]; 12];
        fixed[3] = [9.0, 8.0, 7.0, 6.0];
        let l = Loader::from_regs(&r, &fixed);
        let raw = MemRaw::new(&mut mem);
        let mut v = [[0.0f32; 4]; 16];
        l.load(&raw, 1, &mut v);
        assert_eq!(v[3], [-2.0, 2.0, 3.0, 1.0]);
        assert_eq!(v[2], [-301.0, 7.0, 0.0, 1.0]);
        assert_eq!(v[1], [2.5, 0.0, 0.0, 1.0]);
        assert_eq!(v[0], [9.0, 8.0, 7.0, 6.0], "fixed attribute");
    }

    #[test]
    fn outmap_skips_disabled_registers() {
        let mut r = vec![0u32; 0x300];
        r[SH_OUTMAP_TOTAL] = 2;
        r[SH_OUTMAP_O0] = 0x0302_0100;
        r[SH_OUTMAP_O0 + 1] = 0x0B0A_0908;
        let m = OutMap::from_regs(&r, 0b1_0001);
        let mut out = [[0.0f32; 4]; 16];
        out[0] = [1.0, 2.0, 3.0, 4.0];
        out[4] = [0.1, 0.2, 0.3, 0.4];
        let v = m.map(&out);
        assert_eq!(&v[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&v[8..12], &[0.1, 0.2, 0.3, 0.4]);
    }
}
