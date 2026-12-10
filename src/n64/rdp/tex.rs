//! Texture unit: perspective divide, tile coordinate pipeline (shift,
//! offset, clamp, mirror, mask), filtering and LOD selection.

use super::raster::Raster;
use super::state::{Modes, Rgba, Tile};

/// Normalized reciprocal of a positive value: the hardware divides by
/// way of a reciprocal with 15 significant bits; returns (1/m scaled by
/// 2^30 with m in [2^14, 2^15), exponent e) such that
/// `v = m * 2^e`.
#[inline]
fn reciprocal(v: u32) -> (i64, i32) {
    let bits = 32 - v.leading_zeros() as i32;
    let e = bits - 15;
    let m = if e >= 0 { v >> e } else { v << -e };
    // floor(2^30 / m) for m in [2^14, 2^15): the double quotient is
    // within 2^-37 of the true one, which is either an integer (exact)
    // or at least 1/m away from one, so the floor is exact.
    (((1u64 << 30) as f64 / m as f64) as i64, e)
}

/// Perspective-correct S/T (s10.5) from the interpolated S, T, W lanes:
/// `s * 2^15 / w` (W is a 1.15 normalized inverse depth in its integer
/// part). Results saturate at the 16-bit coordinate range.
#[inline]
pub fn persp(s: i32, t: i32, w: i32) -> (i32, i32) {
    if w <= 0 {
        let sat = |c: i32| if c < 0 { -0x8000 } else { 0x7FFF };
        return (sat(s), sat(t));
    }
    let (r, e) = reciprocal(w as u32);
    let div = |c: i32| {
        // c * 2^15 / (m * 2^e) = c * r * 2^(15 - 30 - e)
        let p = c as i64 * r;
        let sh = 15 + e;
        let q = if sh >= 0 { p >> sh } else { p << -sh };
        q.clamp(-0x8000, 0x7FFF) as i32
    };
    (div(s), div(t))
}

/// One axis of the tile pipeline: shift, subtract the tile origin,
/// clamp. Returns (integer texel, 5-bit fraction).
#[inline]
pub fn axis(c: i32, shift: u8, lo: u16, hi: u16, clamp: bool) -> (i32, i32) {
    let mut c = if shift < 11 {
        c >> shift
    } else {
        c << (16 - shift as i32)
    };
    c -= (lo as i32) << 3;
    if clamp {
        let max = ((hi as i32) - (lo as i32)) << 3;
        if c < 0 {
            return (0, 0);
        }
        if c >= max {
            return (max.max(0) >> 5, 0);
        }
    }
    (c >> 5, c & 0x1F)
}

/// Mirror and mask an integer texel coordinate.
#[inline]
pub fn wrap(c: i32, mask: u8, mirror: bool) -> u32 {
    if mask == 0 {
        return c as u32 & 0x3FF;
    }
    let m = mask.min(10);
    let c = if mirror && (c >> m) & 1 != 0 { !c } else { c };
    c as u32 & ((1u32 << m) - 1)
}

#[inline]
fn lerp3(t0: i32, ta: i32, tb: i32, fa: i32, fb: i32) -> i32 {
    t0 + (((ta - t0) * fa + (tb - t0) * fb + 0x10) >> 5)
}

/// The last four filter taps fetched per sampler (texel 0 / texel 1),
/// keyed by tile and texel coordinates: neighbouring pixels of a
/// magnified texture (every upscaled one) read the same four texels.
/// Lives for one scanline of one primitive (TMEM can't change). Only
/// used upscaled: at native size neighbours rarely share all four taps
/// and the check costs more than it saves.
#[derive(Clone, Copy)]
pub struct Taps {
    on: bool,
    key: [u64; 2],
    val: [[Rgba; 4]; 2],
}

impl Taps {
    pub fn new(on: bool) -> Self {
        Taps {
            on,
            key: [u64::MAX; 2],
            val: [[Rgba::default(); 4]; 2],
        }
    }
}

/// Upscaled drawing: a texture loaded (Load Tile) from a frame buffer
/// that has a shadow. Texels of TMEM rows at `tmem` (`line` words per
/// row, `size` texels) are then read from the shadow at its finer
/// resolution: render-to-texture effects (Majora's Mask's title mask,
/// pause captures) stay upscaled instead of showing magnified native
/// pixels and their dither.
#[derive(Clone, Copy, Debug)]
pub struct FbTex {
    /// The shadow slot it reads.
    pub slot: u8,
    pub tmem: u16,
    pub line: u16,
    pub size: u8,
    /// Shadow: pixels (pointer, bytes), width in native pixels, scale.
    pub mem: (usize, usize),
    pub width: u32,
    pub n: u32,
    /// Native image position of TMEM texel (0, 0) and the loaded
    /// extent.
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

impl FbTex {
    /// Shadow pixel (fine x, fine y) as RGBA.
    #[inline]
    fn fine(&self, x: i32, y: i32) -> Rgba {
        let n = self.n as i32;
        let (lx, ly) = (self.x0 as i32 * n, self.y0 as i32 * n);
        let x = x.clamp(lx, lx + self.w as i32 * n - 1) as usize;
        let y = y.clamp(ly, ly + self.h as i32 * n - 1) as usize;
        let i = y * (self.width * self.n) as usize + x;
        // SAFETY: the shadow outlives the draw (`run_ops` holds it) and
        // nothing writes it meanwhile (the engine's barrier); the index
        // is checked.
        let mem = unsafe { std::slice::from_raw_parts(self.mem.0 as *const u8, self.mem.1) };
        if self.size == super::state::size::B32 {
            match mem.get(i * 4..i * 4 + 4) {
                Some(b) => Rgba::from_word(u32::from_be_bytes([b[0], b[1], b[2], b[3]])),
                None => Rgba::default(),
            }
        } else {
            match mem.get(i * 2..i * 2 + 2) {
                Some(b) => Rgba::from_5551(u16::from_be_bytes([b[0], b[1]])),
                None => Rgba::default(),
            }
        }
    }
}

impl Raster {
    /// The frame-buffer binding a drawing tile reads, if any.
    #[inline]
    pub(super) fn fb_for(&self, tile: &Tile, m: &Modes) -> Option<FbTex> {
        if m.tlut || tile.fmt != super::state::fmt::RGBA {
            return None;
        }
        self.fb
            .iter()
            .flatten()
            .find(|b| b.tmem == tile.tmem && b.line == tile.line && b.size == tile.size)
            .copied()
    }

    /// `sample` for a tile bound to a frame buffer (`FbTex`): the same
    /// tile coordinate pipeline, then the texel position taken on the
    /// shadow's finer grid (bilinear there when the game filters).
    pub(super) fn fb_sample(&self, m: &Modes, b: &FbTex, tile: &Tile, s: i32, t: i32) -> Rgba {
        // The tile pipeline's shift and origin, then the position kept
        // within the loaded texels at 1/32 texel (a TMEM tile clamps to
        // its last texel's origin; the shadow has finer texels up to the
        // edge) or wrapped by the mask.
        let axis32 = |c: i32, shift: u8, lo: u16, mask: u8, mirror: bool, len: u32| {
            let c = if shift < 11 {
                c >> shift
            } else {
                c << (16 - shift as i32)
            } - ((lo as i32) << 3);
            if mask == 0 {
                return c.clamp(0, len as i32 * 32 - 1);
            }
            let i = wrap(c >> 5, mask, mirror) as i32;
            (i * 32 + (c & 31)).clamp(0, len as i32 * 32 - 1)
        };
        let ps = axis32(s, tile.shift_s, tile.sl, tile.mask_s, tile.ms, b.w);
        let pt = axis32(t, tile.shift_t, tile.tl, tile.mask_t, tile.mt, b.h);
        let n = b.n as i32;
        // Native position (1/32 texel) -> fine position: fine pixel j of
        // the shadow was drawn at native position j/n, the same grid the
        // upscaled drawing samples on.
        let fx = (b.x0 as i32 * 32 + ps) * n;
        let fy = (b.y0 as i32 * 32 + pt) * n;
        let (x, xf, y, yf) = (fx >> 5, fx & 31, fy >> 5, fy & 31);
        if !m.bilinear {
            return b.fine(x + (xf >= 16) as i32, y + (yf >= 16) as i32);
        }
        let (a, bb, c, d) = (
            b.fine(x, y),
            b.fine(x + 1, y),
            b.fine(x, y + 1),
            b.fine(x + 1, y + 1),
        );
        let l = |p: i32, q: i32, r: i32, u: i32| {
            let top = p * (32 - xf) + q * xf;
            let bot = r * (32 - xf) + u * xf;
            (top * (32 - yf) + bot * yf + 512) >> 10
        };
        Rgba::new(
            l(a.r, bb.r, c.r, d.r),
            l(a.g, bb.g, c.g, d.g),
            l(a.b, bb.b, c.b, d.b),
            l(a.a, bb.a, c.a, d.a),
        )
    }

    /// Filtered texel of tile `ti` at s10.5 coordinates (s, t), as
    /// sampler `k` (0: texel 0, 1: texel 1).
    pub(super) fn sample(
        &self,
        m: &Modes,
        ti: usize,
        s: i32,
        t: i32,
        taps: &mut Taps,
        k: usize,
    ) -> Rgba {
        let tile: &Tile = &self.tiles[ti & 7];
        let (si, sf) = axis(
            s,
            tile.shift_s,
            tile.sl,
            tile.sh,
            tile.cs || tile.mask_s == 0,
        );
        let (tj, tf) = axis(
            t,
            tile.shift_t,
            tile.tl,
            tile.th,
            tile.ct || tile.mask_t == 0,
        );
        let tlut = m.tlut.then_some(m.tlut_ia);
        let s0 = wrap(si, tile.mask_s, tile.ms);
        let t0 = wrap(tj, tile.mask_t, tile.mt);
        if !m.bilinear {
            return self.tmem.texel(tile, s0, t0, tlut, 0);
        }
        let s1 = wrap(si + 1, tile.mask_s, tile.ms);
        let t1 = wrap(tj + 1, tile.mask_t, tile.mt);
        let key = (ti & 7) as u64
            | (s0 as u64) << 3
            | (s1 as u64) << 14
            | (t0 as u64) << 25
            | (t1 as u64) << 36;
        let [a, b, c, d] = if !taps.on {
            self.tmem.quad(tile, [s0, s1], [t0, t1], tlut)
        } else {
            if taps.key[k] != key {
                taps.key[k] = key;
                taps.val[k] = self.tmem.quad(tile, [s0, s1], [t0, t1], tlut);
            }
            taps.val[k]
        };
        if m.mid_texel && sf == 0x10 && tf == 0x10 {
            let avg = |p: i32, q: i32, r: i32, u: i32| (p + q + r + u + 2) >> 2;
            return Rgba::new(
                avg(a.r, b.r, c.r, d.r),
                avg(a.g, b.g, c.g, d.g),
                avg(a.b, b.b, c.b, d.b),
                avg(a.a, b.a, c.a, d.a),
            );
        }
        // Three-point filter: the triangle of the texel square the
        // sample falls in.
        if sf + tf < 0x20 {
            Rgba::new(
                lerp3(a.r, b.r, c.r, sf, tf),
                lerp3(a.g, b.g, c.g, sf, tf),
                lerp3(a.b, b.b, c.b, sf, tf),
                lerp3(a.a, b.a, c.a, sf, tf),
            )
        } else {
            let (fs, ft) = (0x20 - sf, 0x20 - tf);
            Rgba::new(
                lerp3(d.r, c.r, b.r, fs, ft),
                lerp3(d.g, c.g, b.g, fs, ft),
                lerp3(d.b, c.b, b.b, fs, ft),
                lerp3(d.a, c.a, b.a, fs, ft),
            )
        }
    }

    /// The filter stage with bilerp off: YUV -> RGB with K0..K3 on a
    /// texel holding (U, V, Y, alpha). The combiner finishes the job
    /// with K4/K5.
    #[inline]
    pub(super) fn convert(&self, t: Rgba) -> Rgba {
        let u = t.r - 0x80;
        let v = t.g - 0x80;
        let y = t.b;
        let k = &self.k;
        Rgba::new(
            y + ((k[0] * v) >> 7),
            y + ((k[1] * u + k[2] * v) >> 7),
            y + ((k[3] * u) >> 7),
            t.a,
        )
    }

    /// LOD from the texel-space footprint of one pixel step in x and y
    /// (s10.5 deltas). Returns (tile for texel 0, tile for texel 1,
    /// LOD fraction 0..255, negative when sharpening).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lod_tiles(
        &self,
        m: &Modes,
        base: u8,
        levels: u8,
        dsx: i32,
        dtx: i32,
        dsy: i32,
        dty: i32,
    ) -> (usize, usize, i32) {
        let mut lod = dsx.abs().max(dtx.abs()).max(dsy.abs()).max(dty.abs());
        // Prim min level (1.4) as a floor, in 10.5.
        lod = lod.max(self.prim_min_level << 1).min(0x7FFF);
        let base = base as usize;
        if lod < 0x20 {
            let frac = if m.sharpen {
                (lod << 3) - 0x100
            } else if m.detail {
                lod << 3
            } else {
                0
            };
            return (base & 7, (base + 1) & 7, frac);
        }
        let level = (31 - lod.leading_zeros() as i32) - 5;
        let (level, frac) = if level >= levels as i32 {
            (levels as i32, 0xFF)
        } else {
            (level, ((lod << 3) >> level) - 0x100)
        };
        let first = base + level as usize + m.detail as usize;
        (first & 7, (first + 1) & 7, frac)
    }
}
