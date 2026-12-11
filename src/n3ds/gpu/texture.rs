//! Textures: the 14 formats, the 8x8 Morton-tiled layout, ETC1 /
//! ETC1A4 (Khronos OES_compressed_ETC1_RGB8_texture block format), a
//! decode cache and the sampler (wrap modes, nearest / bilinear, mip
//! levels, cube maps).
//!
//! Decoded levels are linear RGBA (`u32`, red in the low byte), row 0 =
//! texture coordinate t = 0. Memory stores the rows the other way round
//! (the first stored row is the top one, t = 1), like render targets.

use super::fb::{ColorFmt, MemRaw, morton8};
use super::num::{ifloor, iround};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TexFmt {
    Rgba8,
    Rgb8,
    Rgb5a1,
    Rgb565,
    Rgba4,
    Ia8,
    Hilo8,
    I8,
    A8,
    Ia4,
    I4,
    A4,
    Etc1,
    Etc1a4,
}

impl TexFmt {
    pub fn from_reg(v: u32) -> TexFmt {
        use TexFmt::*;
        [
            Rgba8, Rgb8, Rgb5a1, Rgb565, Rgba4, Ia8, Hilo8, I8, A8, Ia4, I4, A4, Etc1, Etc1a4,
            Rgba8, Rgba8,
        ][(v & 15) as usize]
    }

    pub fn bits(self) -> u32 {
        use TexFmt::*;
        match self {
            Rgba8 => 32,
            Rgb8 => 24,
            Rgb5a1 | Rgb565 | Rgba4 | Ia8 | Hilo8 => 16,
            I8 | A8 | Ia4 | Etc1a4 => 8,
            I4 | A4 | Etc1 => 4,
        }
    }

    /// Bytes of a `w` x `h` image.
    pub fn size(self, w: u32, h: u32) -> usize {
        (w as usize * h as usize * self.bits() as usize) / 8
    }
}

#[inline(always)]
fn rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_le_bytes([r, g, b, a])
}

/// Decodes texel `i` (index in Morton order within a tile; for 4-bit
/// formats the nibble) of an uncompressed tile.
#[inline(always)]
fn texel(fmt: TexFmt, tile: &[u8], i: usize) -> u32 {
    use TexFmt::*;
    match fmt {
        Rgba8 => {
            let p = &tile[i * 4..];
            rgba(p[3], p[2], p[1], p[0])
        }
        Rgb8 => {
            let p = &tile[i * 3..];
            rgba(p[2], p[1], p[0], 255)
        }
        Rgb5a1 => u32::from_le_bytes(ColorFmt::Rgb5a1.decode(&tile[i * 2..])),
        Rgb565 => u32::from_le_bytes(ColorFmt::Rgb565.decode(&tile[i * 2..])),
        Rgba4 => u32::from_le_bytes(ColorFmt::Rgba4.decode(&tile[i * 2..])),
        Ia8 => {
            let (a, l) = (tile[i * 2], tile[i * 2 + 1]);
            rgba(l, l, l, a)
        }
        Hilo8 => {
            let (lo, hi) = (tile[i * 2], tile[i * 2 + 1]);
            rgba(hi, lo, 0, 255)
        }
        I8 => {
            let l = tile[i];
            rgba(l, l, l, 255)
        }
        A8 => rgba(0, 0, 0, tile[i]),
        Ia4 => {
            let v = tile[i];
            let (l, a) = ((v >> 4) * 17, (v & 15) * 17);
            rgba(l, l, l, a)
        }
        I4 | A4 => {
            let b = tile[i / 2];
            let n = if i & 1 == 0 { b & 15 } else { b >> 4 } * 17;
            if fmt == I4 {
                rgba(n, n, n, 255)
            } else {
                rgba(0, 0, 0, n)
            }
        }
        Etc1 | Etc1a4 => 0,
    }
}

const ETC_MODIFIERS: [[i32; 2]; 8] = [
    [2, 8],
    [5, 17],
    [9, 29],
    [13, 42],
    [18, 60],
    [24, 80],
    [33, 106],
    [47, 183],
];

/// Decodes one ETC1 block (the 64-bit value) into `out[y][x]` RGB.
pub fn etc1_block(v: u64, out: &mut [[[u8; 3]; 4]; 4]) {
    let hi = (v >> 32) as u32;
    let lo = v as u32;
    let diff = hi & 2 != 0;
    let flip = hi & 1 != 0;
    let (base1, base2) = if diff {
        let c5 = |s: u32| (hi >> s) & 31;
        let d3 = |s: u32| super::num::sext((hi >> s) & 7, 3);
        let e5 = |c: i32| {
            let c = (c & 31) as u32;
            ((c << 3) | (c >> 2)) as i32
        };
        let (r, g, b) = (c5(27), c5(19), c5(11));
        (
            [e5(r as i32), e5(g as i32), e5(b as i32)],
            [
                e5(r as i32 + d3(24)),
                e5(g as i32 + d3(16)),
                e5(b as i32 + d3(8)),
            ],
        )
    } else {
        let c4 = |s: u32| (((hi >> s) & 15) * 17) as i32;
        ([c4(28), c4(20), c4(12)], [c4(24), c4(16), c4(8)])
    };
    let tables = [(hi >> 5) & 7, (hi >> 2) & 7];
    for x in 0..4 {
        for y in 0..4 {
            let second = if flip { y >= 2 } else { x >= 2 };
            let (base, table) = if second {
                (base2, tables[1])
            } else {
                (base1, tables[0])
            };
            let p = x * 4 + y;
            let idx = ((lo >> (16 + p)) & 1) << 1 | (lo >> p) & 1;
            let m = ETC_MODIFIERS[table as usize];
            let d = match idx {
                0 => m[0],
                1 => m[1],
                2 => -m[0],
                _ => -m[1],
            };
            out[y][x] = base.map(|c| (c + d).clamp(0, 255) as u8);
        }
    }
}

/// Decodes a whole `w` x `h` image (one mip level) from `src`.
pub fn decode_image(fmt: TexFmt, w: u32, h: u32, src: &[u8], out: &mut Vec<u32>) {
    out.clear();
    out.resize((w * h) as usize, 0);
    decode_tile_rows(fmt, w, h, src, out.as_mut_ptr(), 0..h / 8);
}

/// `decode_image` of an uncompressed image with its tile rows spread over
/// `pool` (large render targets read back as textures).
pub fn decode_image_on(
    pool: &super::pool::Pool,
    fmt: TexFmt,
    w: u32,
    h: u32,
    src: &[u8],
    out: &mut Vec<u32>,
) {
    out.clear();
    out.resize((w * h) as usize, 0);
    #[derive(Clone, Copy)]
    struct Out(*mut u32);
    // SAFETY: each task writes the rows of its own tile rows only.
    unsafe impl Send for Out {}
    unsafe impl Sync for Out {}
    let o = Out(out.as_mut_ptr());
    const ROWS: u32 = 8;
    let tile_rows = h / 8;
    pool.run(tile_rows.div_ceil(ROWS) as usize, &|t| {
        let o = o;
        let a = t as u32 * ROWS;
        decode_tile_rows(fmt, w, h, src, o.0, a..(a + ROWS).min(tile_rows));
    });
}

/// Tile rows `rows` of `decode_image` into `out` (`w * h` pixels).
fn decode_tile_rows(
    fmt: TexFmt,
    w: u32,
    h: u32,
    src: &[u8],
    out: *mut u32,
    rows: std::ops::Range<u32>,
) {
    let tile_bytes = fmt.size(8, 8);
    let tiles_x = w / 8;
    for ty in rows {
        for tx in 0..tiles_x {
            let off = ((ty * tiles_x + tx) as usize) * tile_bytes;
            let Some(tile) = src.get(off..off + tile_bytes) else {
                return;
            };
            // Memory row `ty * 8 + my` is texture row `h - 1 - (...)`.
            let put = |mx: u32, my: u32, c: u32| {
                let row = h - 1 - (ty * 8 + my);
                let i = (row * w + tx * 8 + mx) as usize;
                debug_assert!(i < (w * h) as usize);
                // SAFETY: `out` holds `w * h` pixels; callers give
                // disjoint tile rows.
                unsafe { *out.add(i) = c };
            };
            match fmt {
                TexFmt::Etc1 | TexFmt::Etc1a4 => {
                    let block_bytes = if fmt == TexFmt::Etc1 { 8 } else { 16 };
                    for b in 0..4u32 {
                        let p = &tile[(b as usize) * block_bytes..];
                        let (alpha, color) = if fmt == TexFmt::Etc1a4 {
                            (
                                Some(u64::from_le_bytes(p[..8].try_into().unwrap())),
                                &p[8..16],
                            )
                        } else {
                            (None, &p[..8])
                        };
                        let mut px = [[[0u8; 3]; 4]; 4];
                        etc1_block(u64::from_le_bytes(color.try_into().unwrap()), &mut px);
                        let (bx, by) = ((b & 1) * 4, (b >> 1) * 4);
                        for y in 0..4u32 {
                            for x in 0..4u32 {
                                let a = match alpha {
                                    Some(av) => (((av >> ((x * 4 + y) * 4)) & 15) * 17) as u8,
                                    None => 255,
                                };
                                let [r, g, b2] = px[y as usize][x as usize];
                                put(bx + x, by + y, rgba(r, g, b2, a));
                            }
                        }
                    }
                }
                _ => {
                    for my in 0..8 {
                        for mx in 0..8 {
                            put(mx, my, texel(fmt, tile, morton8(mx, my) as usize));
                        }
                    }
                }
            }
        }
    }
}

pub struct Level {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u32>,
}

/// A decoded texture with its mip levels.
pub struct Decoded {
    pub levels: Vec<Level>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TexKey {
    pub addr: u32,
    pub w: u16,
    pub h: u16,
    pub fmt: TexFmt,
    pub levels: u8,
}

impl TexKey {
    pub fn bytes(&self) -> usize {
        (0..self.levels as u32)
            .map(|l| {
                self.fmt
                    .size((self.w as u32 >> l).max(8), (self.h as u32 >> l).max(8))
            })
            .sum()
    }
}

struct Entry {
    tex: Arc<Decoded>,
    hash: u64,
    epoch: u64,
}

/// Decoded textures, re-validated (content hash) once per epoch.
#[derive(Default)]
pub struct TexCache {
    map: HashMap<TexKey, Entry>,
    pub decodes: u64,
    /// Content hashes taken (re-validations included).
    pub hashes: u64,
}

/// Content hash (four independent lanes over 32-byte chunks).
pub fn hash_bytes(b: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut lanes = [
        K ^ b.len() as u64,
        K.rotate_left(17),
        K.rotate_left(31),
        K.rotate_left(47),
    ];
    let mut it = b.chunks_exact(32);
    for c in &mut it {
        for (k, l) in lanes.iter_mut().enumerate() {
            let v = u64::from_le_bytes(c[k * 8..k * 8 + 8].try_into().unwrap());
            *l = (*l ^ v).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(27);
        }
    }
    let mut h =
        lanes[0] ^ lanes[1].rotate_left(13) ^ lanes[2].rotate_left(29) ^ lanes[3].rotate_left(43);
    for &x in it.remainder() {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^ (h >> 31)
}

impl TexCache {
    pub fn get(&mut self, raw: &MemRaw, key: TexKey, epoch: u64) -> Option<Arc<Decoded>> {
        if key.w < 8 || key.h < 8 {
            return None;
        }
        let len = key.bytes();
        if let Some(e) = self.map.get_mut(&key) {
            if e.epoch == epoch {
                return Some(e.tex.clone());
            }
        }
        // SAFETY: no drawing runs while the command processor decodes.
        let src = unsafe { raw.slice(key.addr, len) }?;
        let hash = hash_bytes(src);
        self.hashes += 1;
        if let Some(e) = self.map.get_mut(&key) {
            if e.hash == hash {
                e.epoch = epoch;
                return Some(e.tex.clone());
            }
        }
        let mut levels = Vec::with_capacity(key.levels as usize);
        let mut off = 0;
        for l in 0..key.levels as u32 {
            let (w, h) = ((key.w as u32 >> l).max(8), (key.h as u32 >> l).max(8));
            let mut px = Vec::new();
            decode_image(key.fmt, w, h, &src[off..], &mut px);
            off += key.fmt.size(w, h);
            levels.push(Level { w, h, px });
        }
        self.decodes += 1;
        let tex = Arc::new(Decoded { levels });
        if self.map.len() > 512 {
            self.map.clear();
        }
        self.map.insert(
            key,
            Entry {
                tex: tex.clone(),
                hash,
                epoch,
            },
        );
        Some(tex)
    }

    /// Drops every texture overlapping `start..end` (the GPU wrote there).
    pub fn invalidate(&mut self, start: u32, end: u32) {
        self.map.retain(|k, _| {
            let ks = k.addr;
            let ke = k.addr.saturating_add(k.bytes() as u32);
            ke <= start || ks >= end
        });
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    Edge,
    Border,
    Repeat,
    Mirror,
}

impl Wrap {
    pub fn from_reg(v: u32) -> Wrap {
        match v & 7 {
            1 | 5 => Wrap::Border,
            2 | 6 => Wrap::Repeat,
            3 | 7 => Wrap::Mirror,
            _ => Wrap::Edge,
        }
    }
}

/// Wraps texel coordinate `i` into `0..n`; None = border colour.
#[inline(always)]
fn wrap(i: i32, n: i32, mode: Wrap) -> Option<i32> {
    let w = wrap_i(i, n, mode);
    if w < 0 { None } else { Some(w) }
}

/// `wrap` with -1 for the border colour.
#[inline(always)]
fn wrap_i(i: i32, n: i32, mode: Wrap) -> i32 {
    match mode {
        Wrap::Repeat => {
            if n & (n - 1) == 0 {
                i & (n - 1)
            } else {
                i.rem_euclid(n)
            }
        }
        Wrap::Edge => i.clamp(0, n - 1),
        Wrap::Border => {
            if (i as u32) < n as u32 {
                i
            } else {
                -1
            }
        }
        Wrap::Mirror => {
            let m = i.rem_euclid(2 * n);
            if m >= n { 2 * n - 1 - m } else { m }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexKind {
    Tex2d,
    Cube,
    Shadow2d,
    Projection,
    ShadowCube,
    Disabled,
}

/// One texture unit's configuration for a draw.
#[derive(Clone)]
pub struct Sampler {
    pub kind: TexKind,
    /// 2D: one texture; cube maps: +X, -X, +Y, -Y, +Z, -Z.
    pub faces: Vec<Arc<Decoded>>,
    pub mag_linear: bool,
    pub min_linear: bool,
    pub mip_linear: bool,
    pub wrap_s: Wrap,
    pub wrap_t: Wrap,
    pub border: u32,
    pub bias: f32,
    pub min_level: f32,
    pub max_level: f32,
}

/// Per-channel blend of two packed RGBA texels, `w` in 0..=256 (two
/// channels per 32-bit multiply).
#[inline(always)]
fn lerp4(a: u32, b: u32, w: u32) -> u32 {
    let iw = 256 - w;
    let rb = (((a & 0x00FF_00FF) * iw + (b & 0x00FF_00FF) * w + 0x0080_0080) >> 8) & 0x00FF_00FF;
    let ga =
        (((a >> 8) & 0x00FF_00FF) * iw + ((b >> 8) & 0x00FF_00FF) * w + 0x0080_0080) & 0xFF00_FF00;
    rb | ga
}

/// Bilinear blend of a 2x2 quad (`a b` top / first row, `c d` second),
/// weights in 0..=256.
#[inline(always)]
fn bilerp(a: u32, b: u32, c: u32, d: u32, fs: u32, ft: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is part of the x86-64 baseline.
        unsafe {
            use std::arch::x86_64::*;
            let z = _mm_setzero_si128();
            let r = _mm_set1_epi16(128);
            // 16-bit lanes: [a.rgba, b.rgba] and [c.rgba, d.rgba].
            let ab = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, b as i32, a as i32), z);
            let cd = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, d as i32, c as i32), z);
            let (wt, iwt) = (_mm_set1_epi16(ft as i16), _mm_set1_epi16((256 - ft) as i16));
            let v = _mm_srli_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(ab, iwt), _mm_mullo_epi16(cd, wt)),
                    r,
                ),
                8,
            );
            let hi = _mm_unpackhi_epi64(v, v);
            let (ws, iws) = (_mm_set1_epi16(fs as i16), _mm_set1_epi16((256 - fs) as i16));
            let h = _mm_srli_epi16(
                _mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(v, iws), _mm_mullo_epi16(hi, ws)),
                    r,
                ),
                8,
            );
            return _mm_cvtsi128_si32(_mm_packus_epi16(h, z)) as u32;
        }
    }
    #[allow(unreachable_code)]
    lerp4(lerp4(a, c, ft), lerp4(b, d, ft), fs)
}

impl Sampler {
    #[inline(always)]
    fn fetch(&self, lv: &Level, s: i32, t: i32) -> u32 {
        match (
            wrap(s, lv.w as i32, self.wrap_s),
            wrap(t, lv.h as i32, self.wrap_t),
        ) {
            (Some(s), Some(t)) => lv.px[(t as u32 * lv.w + s as u32) as usize],
            _ => self.border,
        }
    }

    pub fn sample_level(&self, tex: &Decoded, level: usize, u: f32, v: f32, linear: bool) -> u32 {
        let lv = &tex.levels[level.min(tex.levels.len() - 1)];
        let s = u * lv.w as f32;
        let t = v * lv.h as f32;
        if !linear {
            return self.fetch(lv, ifloor(s), ifloor(t));
        }
        let (s, t) = (s - 0.5, t - 0.5);
        let (s0, t0) = (ifloor(s), ifloor(t));
        let fs = ((s - s0 as f32) * 256.0) as i32 as u32;
        let ft = ((t - t0 as f32) * 256.0) as i32 as u32;
        let (w, h) = (lv.w as i32, lv.h as i32);
        let (x0, x1) = (wrap_i(s0, w, self.wrap_s), wrap_i(s0 + 1, w, self.wrap_s));
        let (y0, y1) = (wrap_i(t0, h, self.wrap_t), wrap_i(t0 + 1, h, self.wrap_t));
        let px = &lv.px[..];
        let border = self.border;
        let (a, b, c, d) = if (x0 | x1 | y0 | y1) >= 0 {
            let (r0, r1) = ((y0 * w) as usize, (y1 * w) as usize);
            // SAFETY: wrapped coordinates are inside the level.
            unsafe {
                (
                    *px.get_unchecked(r0 + x0 as usize),
                    *px.get_unchecked(r0 + x1 as usize),
                    *px.get_unchecked(r1 + x0 as usize),
                    *px.get_unchecked(r1 + x1 as usize),
                )
            }
        } else {
            let get = |x: i32, y: i32| {
                if (x | y) < 0 {
                    border
                } else {
                    px[(y * w + x) as usize]
                }
            };
            (get(x0, y0), get(x1, y0), get(x0, y1), get(x1, y1))
        };
        bilerp(a, b, c, d, fs, ft)
    }

    /// Samples at `(u, v)` with level of detail `lod` (log2 of texels
    /// per pixel; None when LOD is disabled).
    pub fn sample(&self, tex: &Decoded, u: f32, v: f32, lod: Option<f32>) -> u32 {
        let Some(lod) = lod else {
            let l = self.min_level.max(0.0) as usize;
            return self.sample_level(tex, l, u, v, self.mag_linear);
        };
        let lod = lod + self.bias;
        if lod <= 0.0 {
            let l = self.min_level.max(0.0) as usize;
            return self.sample_level(tex, l, u, v, self.mag_linear);
        }
        let top = (tex.levels.len() as f32 - 1.0).min(self.max_level);
        let lod = lod.clamp(self.min_level, top.max(self.min_level));
        if self.mip_linear {
            let l0 = ifloor(lod) as f32;
            let f = ((lod - l0) * 256.0) as u32;
            let a = self.sample_level(tex, l0 as usize, u, v, self.min_linear);
            if f == 0 || l0 >= top {
                return a;
            }
            let b = self.sample_level(tex, l0 as usize + 1, u, v, self.min_linear);
            lerp4(a, b, f)
        } else {
            self.sample_level(tex, iround(lod).max(0) as usize, u, v, self.min_linear)
        }
    }

    /// Cube map lookup by direction.
    pub fn sample_cube(&self, x: f32, y: f32, z: f32) -> u32 {
        let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
        // (face, s coordinate, t coordinate, major axis)
        let (face, sc, tc, ma) = if ax >= ay && ax >= az {
            if x >= 0.0 {
                (0, -z, y, ax)
            } else {
                (1, z, y, ax)
            }
        } else if ay >= az {
            if y >= 0.0 {
                (2, x, -z, ay)
            } else {
                (3, x, z, ay)
            }
        } else if z >= 0.0 {
            (4, x, y, az)
        } else {
            (5, -x, y, az)
        };
        let Some(tex) = self.faces.get(face) else {
            return self.border;
        };
        let ma = if ma == 0.0 { 1.0 } else { ma };
        self.sample(tex, (sc / ma + 1.0) * 0.5, (tc / ma + 1.0) * 0.5, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes a w x h linear image (row 0 = t 0) into tiled memory.
    fn tile_image(fmt: TexFmt, w: u32, h: u32, f: impl Fn(u32, u32) -> Vec<u8>) -> Vec<u8> {
        let bpp = fmt.bits() as usize;
        let mut out = vec![0u8; fmt.size(w, h)];
        for row in 0..h {
            for x in 0..w {
                let t = h - 1 - row;
                let i = super::super::fb::tiled_index(x, row, w, false) as usize;
                let bytes = f(x, t);
                if bpp >= 8 {
                    out[i * bpp / 8..][..bytes.len()].copy_from_slice(&bytes);
                } else {
                    let b = &mut out[i / 2];
                    if i & 1 == 0 {
                        *b |= bytes[0] & 15
                    } else {
                        *b |= bytes[0] << 4
                    }
                }
            }
        }
        out
    }

    fn decode(fmt: TexFmt, w: u32, h: u32, src: &[u8]) -> Vec<u32> {
        let mut v = Vec::new();
        decode_image(fmt, w, h, src, &mut v);
        v
    }

    #[test]
    fn every_uncompressed_format() {
        let cases: &[(TexFmt, Vec<u8>, [u8; 4])] = &[
            (
                TexFmt::Rgba8,
                vec![0x44, 0x33, 0x22, 0x11],
                [0x11, 0x22, 0x33, 0x44],
            ),
            (
                TexFmt::Rgb8,
                vec![0x33, 0x22, 0x11],
                [0x11, 0x22, 0x33, 0xFF],
            ),
            (
                TexFmt::Rgb5a1,
                0xF801u16.to_le_bytes().to_vec(),
                [0xFF, 0, 0, 0xFF],
            ),
            (
                TexFmt::Rgb565,
                0x07E0u16.to_le_bytes().to_vec(),
                [0, 0xFF, 0, 0xFF],
            ),
            (
                TexFmt::Rgba4,
                0x123Fu16.to_le_bytes().to_vec(),
                [0x11, 0x22, 0x33, 0xFF],
            ),
            (TexFmt::Ia8, vec![0x40, 0x80], [0x80, 0x80, 0x80, 0x40]),
            (TexFmt::Hilo8, vec![0x40, 0x80], [0x80, 0x40, 0, 0xFF]),
            (TexFmt::I8, vec![0x77], [0x77, 0x77, 0x77, 0xFF]),
            (TexFmt::A8, vec![0x77], [0, 0, 0, 0x77]),
            (TexFmt::Ia4, vec![0x3C], [0x33, 0x33, 0x33, 0xCC]),
            (TexFmt::I4, vec![0x5], [0x55, 0x55, 0x55, 0xFF]),
            (TexFmt::A4, vec![0xA], [0, 0, 0, 0xAA]),
        ];
        for (fmt, bytes, want) in cases {
            let src = tile_image(*fmt, 8, 8, |_, _| bytes.clone());
            let out = decode(*fmt, 8, 8, &src);
            assert!(
                out.iter().all(|&c| c == u32::from_le_bytes(*want)),
                "{fmt:?}: {:08X}",
                out[0]
            );
        }
    }

    #[test]
    fn tiled_layout_and_row_order() {
        // 16x16 I8 texture whose value encodes (x, t).
        let src = tile_image(TexFmt::I8, 16, 16, |x, t| vec![(t * 16 + x) as u8]);
        let out = decode(TexFmt::I8, 16, 16, &src);
        for t in 0..16 {
            for x in 0..16 {
                assert_eq!(out[(t * 16 + x) as usize] & 0xFF, t * 16 + x);
            }
        }
        // The first stored texel is the top-left one (t = h - 1).
        assert_eq!(src[0], (15 * 16) as u8);
        // 4-bit formats: two texels per byte, low nibble first.
        let src = tile_image(TexFmt::I4, 8, 8, |x, _| vec![(x & 15) as u8]);
        assert_eq!(src[0], 0x10, "Morton index 0 (x 0) low, index 1 (x 1) high");
    }

    /// Builds an ETC1 block from its fields (individual or differential).
    fn etc1(
        diff: bool,
        flip: bool,
        c1: [u32; 3],
        c2: [u32; 3],
        t1: u32,
        t2: u32,
        idx: impl Fn(u32, u32) -> u32,
    ) -> u64 {
        let mut hi = (t1 << 5) | (t2 << 2) | ((diff as u32) << 1) | flip as u32;
        if diff {
            for (k, s) in [27, 19, 11].iter().enumerate() {
                hi |= c1[k] << s;
                let d = (c2[k] as i32 - c1[k] as i32) as u32 & 7;
                hi |= d << (s - 3);
            }
        } else {
            for (k, s) in [28, 20, 12].iter().enumerate() {
                hi |= c1[k] << s | c2[k] << (s - 4);
            }
        }
        let mut lo = 0u32;
        for x in 0..4 {
            for y in 0..4 {
                let i = idx(x, y);
                let p = x * 4 + y;
                lo |= (i >> 1) << (16 + p) | (i & 1) << p;
            }
        }
        (hi as u64) << 32 | lo as u64
    }

    #[test]
    fn etc1_blocks_per_the_khronos_format() {
        // Individual mode, side by side: left 4-bit colour 0x8 (136), right
        // 0x4 (68); table 0 (2, 8); index 1 = +8, 3 = -8.
        let v = etc1(false, false, [8, 8, 8], [4, 4, 4], 0, 0, |x, _| {
            if x == 0 { 1 } else { 3 }
        });
        let mut px = [[[0u8; 3]; 4]; 4];
        etc1_block(v, &mut px);
        assert_eq!(px[0][0], [144; 3]);
        assert_eq!(px[3][1], [128; 3]);
        assert_eq!(px[2][2], [60; 3]);
        // Differential mode, flipped (top / bottom halves): base 5-bit 16
        // (132), second +3 (19 -> 156); table 7 (47, 183), index 0 = +47.
        let v = etc1(true, true, [16, 16, 16], [19, 19, 19], 7, 7, |_, _| 0);
        etc1_block(v, &mut px);
        assert_eq!(px[0][3], [179; 3]);
        assert_eq!(px[3][0], [203; 3]);
        // Negative delta and clamping: index 3 = -183.
        let v = etc1(true, false, [31, 0, 16], [28, 0, 16], 7, 7, |_, _| 3);
        etc1_block(v, &mut px);
        assert_eq!(px[0][0], [255 - 183, 0, 0]);
        assert_eq!(px[0][0][2], 0, "clamped at zero");
    }

    #[test]
    fn etc1a4_tiles() {
        // One 8x8 ETC1A4 tile: 4 blocks of (alpha u64, colour u64).
        let mut src = Vec::new();
        for b in 0..4u64 {
            let mut alpha = 0u64;
            for x in 0..4u64 {
                for y in 0..4u64 {
                    alpha |= ((x + b) & 15) << ((x * 4 + y) * 4);
                }
            }
            src.extend_from_slice(&alpha.to_le_bytes());
            let c = etc1(
                false,
                false,
                [b as u32 * 4; 3],
                [b as u32 * 4; 3],
                0,
                0,
                |_, _| 0,
            );
            src.extend_from_slice(&c.to_le_bytes());
        }
        let out = decode(TexFmt::Etc1a4, 8, 8, &src);
        // Block 3 = tile-local (4, 4) in memory rows -> texture row 3.
        let px = out[(3 * 8 + 5) as usize].to_le_bytes();
        assert_eq!(px[0], (12 * 17 + 2) as u8);
        assert_eq!(px[3], ((1 + 3) * 17) as u8, "alpha nibble x * 4 + y");
        // Block 0 = memory rows 0..4 = texture rows 4..8.
        let px = out[(7 * 8) as usize].to_le_bytes();
        assert_eq!(px[0], 2);
        assert_eq!(px[3], 0);
        let out = decode(TexFmt::Etc1, 8, 8, &[0u8; 32]);
        assert_eq!(out.len(), 64);
    }

    fn sampler(wrap_s: Wrap, wrap_t: Wrap, linear: bool) -> Sampler {
        Sampler {
            kind: TexKind::Tex2d,
            faces: vec![],
            mag_linear: linear,
            min_linear: linear,
            mip_linear: false,
            wrap_s,
            wrap_t,
            border: 0xDEAD_BEEF,
            bias: 0.0,
            min_level: 0.0,
            max_level: 15.0,
        }
    }

    fn checker() -> Decoded {
        let px = (0..64)
            .map(|i| {
                if (i % 8 + i / 8) % 2 == 0 {
                    0xFF00_0000
                } else {
                    0xFFFF_FFFF
                }
            })
            .collect();
        Decoded {
            levels: vec![Level { w: 8, h: 8, px }],
        }
    }

    #[test]
    fn wrap_modes() {
        let t = checker();
        let s = sampler(Wrap::Repeat, Wrap::Repeat, false);
        assert_eq!(
            s.sample(&t, 1.0 / 16.0 + 1.0, 1.0 / 16.0, None),
            0xFF00_0000
        );
        let s = sampler(Wrap::Border, Wrap::Edge, false);
        assert_eq!(s.sample(&t, -0.1, 0.5, None), 0xDEAD_BEEF);
        let s = sampler(Wrap::Edge, Wrap::Edge, false);
        assert_eq!(s.sample(&t, -5.0, 1.0 / 16.0, None), 0xFF00_0000);
        assert_eq!(s.sample(&t, 5.0, 1.0 / 16.0, None), 0xFFFF_FFFF);
        // Mirror: texel -1 is texel 0.
        let s = sampler(Wrap::Mirror, Wrap::Edge, false);
        assert_eq!(s.sample(&t, -1.0 / 16.0, 1.0 / 16.0, None), 0xFF00_0000);
        assert_eq!(wrap(-1, 8, Wrap::Mirror), Some(0));
        assert_eq!(wrap(8, 8, Wrap::Mirror), Some(7));
        assert_eq!(wrap(17, 8, Wrap::Mirror), Some(1));
        assert_eq!(wrap(-3, 6, Wrap::Repeat), Some(3));
    }

    #[test]
    fn bilinear_and_mipmaps() {
        let t = checker();
        let s = sampler(Wrap::Repeat, Wrap::Repeat, true);
        // Between two texels horizontally: half grey.
        let c = s.sample(&t, 1.0 / 8.0, 1.0 / 16.0, None).to_le_bytes();
        assert_eq!(c[0], 128);
        assert_eq!(c[3], 255);
        // Mip chain: level 1 solid red.
        let mut m = checker();
        m.levels.push(Level {
            w: 4,
            h: 4,
            px: vec![0xFF00_00FF; 16],
        });
        let mut s = sampler(Wrap::Repeat, Wrap::Repeat, false);
        assert_eq!(s.sample(&m, 0.0, 0.0, Some(1.0)), 0xFF00_00FF);
        assert_eq!(
            s.sample(&m, 0.0, 0.0, Some(-1.0)),
            0xFF00_0000,
            "magnified: level 0"
        );
        s.mip_linear = true;
        let c = s
            .sample(&m, 1.0 / 16.0 + 1.0 / 8.0, 1.0 / 16.0, Some(0.5))
            .to_le_bytes();
        assert_eq!((c[0], c[1]), (255, 128), "halfway between white and red");
        s.max_level = 0.0;
        assert_eq!(
            s.sample(&m, 0.0, 0.0, Some(3.0)),
            0xFF00_0000,
            "max level clamps"
        );
    }

    #[test]
    fn cube_faces() {
        let faces = (0..6u32)
            .map(|f| {
                Arc::new(Decoded {
                    levels: vec![Level {
                        w: 8,
                        h: 8,
                        px: vec![f; 64],
                    }],
                })
            })
            .collect();
        let s = Sampler {
            kind: TexKind::Cube,
            faces,
            ..sampler(Wrap::Edge, Wrap::Edge, false)
        };
        assert_eq!(s.sample_cube(1.0, 0.1, 0.2), 0);
        assert_eq!(s.sample_cube(-1.0, 0.1, 0.2), 1);
        assert_eq!(s.sample_cube(0.1, 1.0, 0.2), 2);
        assert_eq!(s.sample_cube(0.1, -1.0, 0.2), 3);
        assert_eq!(s.sample_cube(0.1, 0.2, 1.0), 4);
        assert_eq!(s.sample_cube(0.1, 0.2, -1.0), 5);
    }

    #[test]
    fn cache_revalidates_by_content() {
        let mut mem = crate::n3ds::mem::PhysMem::new(false);
        let base = crate::n3ds::mem::VRAM_BASE;
        let raw = MemRaw::new(&mut mem);
        let mut c = TexCache::default();
        let key = TexKey {
            addr: base,
            w: 8,
            h: 8,
            fmt: TexFmt::I8,
            levels: 1,
        };
        let a = c.get(&raw, key, 1).unwrap();
        let b = c.get(&raw, key, 2).unwrap();
        assert!(Arc::ptr_eq(&a, &b), "same bytes: reused");
        mem.vram[0] = 0x55;
        let raw = MemRaw::new(&mut mem);
        let b = c.get(&raw, key, 2).unwrap();
        assert!(Arc::ptr_eq(&a, &b), "same epoch: not re-checked");
        let d = c.get(&raw, key, 3).unwrap();
        assert!(!Arc::ptr_eq(&a, &d), "changed bytes: decoded again");
        c.invalidate(base, base + 1);
        let e = c.get(&raw, key, 3).unwrap();
        assert!(!Arc::ptr_eq(&d, &e));
        assert_eq!(c.decodes, 3);
    }
}
/// Sampler speed (`--ignored --nocapture`).
#[cfg(test)]
mod perf_probe {
    use super::*;

    #[test]
    #[ignore]
    fn sample_speed() {
        let px = (0..64 * 64).map(|i| i as u32 * 2654435761).collect();
        let t = Decoded {
            levels: vec![Level { w: 64, h: 64, px }],
        };
        for linear in [false, true] {
            let s = Sampler {
                kind: TexKind::Tex2d,
                faces: vec![],
                mag_linear: linear,
                min_linear: linear,
                mip_linear: false,
                wrap_s: Wrap::Repeat,
                wrap_t: Wrap::Repeat,
                border: 0,
                bias: 0.0,
                min_level: 0.0,
                max_level: 0.0,
            };
            let n = 20_000_000;
            let t0 = std::time::Instant::now();
            let mut acc = 0u32;
            let (mut u, mut v) = (0.0f32, 0.0f32);
            for _ in 0..n {
                u += 0.0041;
                v += 0.0007;
                if u > 4.0 {
                    u -= 4.0;
                }
                if v > 4.0 {
                    v -= 4.0;
                }
                acc = acc.wrapping_add(s.sample(std::hint::black_box(&t), u, v, None));
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
            println!("linear {linear}: {ns:.2} ns/sample ({acc})");
        }
    }
}
