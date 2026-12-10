//! Per-pixel pipeline for 1- and 2-cycle modes (texture -> combiner ->
//! alpha/coverage -> Z -> blender -> memory), and copy mode.

use super::raster::Raster;
use super::state::{CycleMux, Image, Modes, Rgba, cycle, size};
use super::tex::{Taps, axis, persp, wrap};
use super::walk::{Attr, Walk};
use super::{Target, Vram};

/// 4x4 ordered dither matrices (3-bit thresholds).
const MAGIC_SQUARE: [u8; 16] = [0, 6, 1, 7, 4, 2, 5, 3, 3, 5, 2, 4, 7, 1, 6, 0];
const BAYER: [u8; 16] = [0, 4, 1, 5, 4, 0, 5, 1, 3, 7, 2, 6, 7, 3, 6, 2];

/// Shade colours: the integer part's low 9 bits, with 0x100-0x17F
/// saturating high and 0x180-0x1FF (negative) to zero.
#[inline]
pub fn shade_clamp(v: i32) -> i32 {
    let c = (v >> 16) & 0x1FF;
    if c & 0x100 == 0 {
        c
    } else if c & 0x80 == 0 {
        0xFF
    } else {
        0
    }
}

/// The combiner's 9-bit value domain: wraps to 9 bits, read as
/// -128..=383 (0x180-0x1FF are the negatives).
#[inline]
pub fn wrap9(v: i32) -> i32 {
    let c = v & 0x1FF;
    if c >= 0x180 { c - 0x200 } else { c }
}

/// Final clamp of a combiner result to 0..255.
#[inline]
pub fn clamp8(v: i32) -> i32 {
    v.clamp(0, 0xFF)
}

/// (A - B) * C + D with C in 1.8 and the 0.5 rounding term.
#[inline]
pub fn cc_eq(a: i32, b: i32, c: i32, d: i32) -> i32 {
    wrap9((((a - b) * c) + (d << 8) + 0x80) >> 8)
}

/// Combiner inputs for one cycle.
#[derive(Clone, Copy, Default)]
pub struct Src {
    pub comb: Rgba,
    pub t0: Rgba,
    pub t1: Rgba,
    pub prim: Rgba,
    pub shade: Rgba,
    pub env: Rgba,
    pub key_center: Rgba,
    pub key_scale: Rgba,
    pub noise: i32,
    pub lod: i32,
    pub prim_lod: i32,
    pub k4: i32,
    pub k5: i32,
}

#[inline]
fn splat(v: i32) -> Rgba {
    Rgba::new(v, v, v, v)
}

impl Src {
    #[inline]
    fn rgb_a(&self, i: u8) -> Rgba {
        match i {
            0 => self.comb,
            1 => self.t0,
            2 => self.t1,
            3 => self.prim,
            4 => self.shade,
            5 => self.env,
            6 => splat(0x100),
            7 => splat(self.noise),
            _ => Rgba::default(),
        }
    }

    #[inline]
    fn rgb_b(&self, i: u8) -> Rgba {
        match i {
            0 => self.comb,
            1 => self.t0,
            2 => self.t1,
            3 => self.prim,
            4 => self.shade,
            5 => self.env,
            6 => self.key_center,
            7 => splat(self.k4),
            _ => Rgba::default(),
        }
    }

    #[inline]
    fn rgb_c(&self, i: u8) -> Rgba {
        match i {
            0 => self.comb,
            1 => self.t0,
            2 => self.t1,
            3 => self.prim,
            4 => self.shade,
            5 => self.env,
            6 => self.key_scale,
            7 => splat(self.comb.a),
            8 => splat(self.t0.a),
            9 => splat(self.t1.a),
            10 => splat(self.prim.a),
            11 => splat(self.shade.a),
            12 => splat(self.env.a),
            13 => splat(self.lod),
            14 => splat(self.prim_lod),
            15 => splat(self.k5),
            _ => Rgba::default(),
        }
    }

    #[inline]
    fn rgb_d(&self, i: u8) -> Rgba {
        match i {
            0 => self.comb,
            1 => self.t0,
            2 => self.t1,
            3 => self.prim,
            4 => self.shade,
            5 => self.env,
            6 => splat(0x100),
            _ => Rgba::default(),
        }
    }

    /// Alpha A/B/D inputs.
    #[inline]
    fn alpha_abd(&self, i: u8) -> i32 {
        match i {
            0 => self.comb.a,
            1 => self.t0.a,
            2 => self.t1.a,
            3 => self.prim.a,
            4 => self.shade.a,
            5 => self.env.a,
            6 => 0x100,
            _ => 0,
        }
    }

    #[inline]
    fn alpha_c(&self, i: u8) -> i32 {
        match i {
            0 => self.lod,
            1 => self.t0.a,
            2 => self.t1.a,
            3 => self.prim.a,
            4 => self.shade.a,
            5 => self.env.a,
            6 => self.prim_lod,
            _ => 0,
        }
    }

    /// One combiner cycle; the result stays in the 9-bit domain.
    #[inline]
    pub fn cycle(&self, c: &CycleMux) -> Rgba {
        let (a, b, cc, d) = (
            self.rgb_a(c.rgb[0]),
            self.rgb_b(c.rgb[1]),
            self.rgb_c(c.rgb[2]),
            self.rgb_d(c.rgb[3]),
        );
        let aa = self.alpha_abd(c.alpha[0]);
        let ab = self.alpha_abd(c.alpha[1]);
        let ac = self.alpha_c(c.alpha[2]);
        let ad = self.alpha_abd(c.alpha[3]);
        Rgba::new(
            cc_eq(a.r, b.r, cc.r, d.r),
            cc_eq(a.g, b.g, cc.g, d.g),
            cc_eq(a.b, b.b, cc.b, d.b),
            cc_eq(aa, ab, ac, ad),
        )
    }
}

/// 18-bit Z -> 14-bit floating point (3-bit exponent = leading ones,
/// 11-bit mantissa).
#[inline]
pub fn z_compress(z: u32) -> u32 {
    let z = z & 0x3FFFF;
    let ones = (!(z << 14)).leading_zeros().min(7);
    let mant = if ones < 7 {
        (z >> (6 - ones)) & 0x7FF
    } else {
        z & 0x7FF
    };
    ones << 11 | mant
}

/// 14-bit floating point Z -> 18 bits.
#[inline]
pub fn z_decompress(c: u32) -> u32 {
    let e = (c >> 11) & 7;
    let mant = c & 0x7FF;
    let prefix = (0x3FFFFu32 << (18 - e)) & 0x3FFFF;
    if e < 7 {
        prefix | mant << (6 - e)
    } else {
        0x3F800 | mant
    }
}

/// Delta-Z -> its 4-bit power-of-two code.
#[inline]
pub fn dz_encode(dz: u32) -> u32 {
    31 - dz.clamp(1, 0xFFFF).leading_zeros()
}

/// The depth test of Z mode `mode` (0 opaque, 1 interpenetrating, 2
/// transparent, 3 decal) given where the pixel lies against memory:
/// `front` (nearer), `close` (within the larger delta-Z of the two),
/// memory at the far plane (`max`), and whether memory and pixel
/// coverage together overflow a pixel. An opaque pixel within reach
/// of memory but behind it only passes as a partial edge (coverage not
/// overflowing, the two surfaces meet there); a fully covered one
/// behind is hidden. Passing those too let slivers of facets just
/// behind a surface overwrite whole pixels of it (the dark dashed line
/// down GoldenEye 007's rock).
#[inline]
pub fn depth_pass(mode: u8, front: bool, close: bool, max: bool, overflow: bool) -> bool {
    match mode {
        3 => close,
        2 => front || close,
        _ => max || front || (close && !overflow),
    }
}

/// A 16-bit colour pixel + its two hidden bits -> 3-bit coverage.
#[inline]
pub fn coverage16(pixel: u16, hidden: u8) -> u8 {
    ((pixel as u8 & 1) << 2) | (hidden & 3)
}

#[inline]
fn blend_color(sel: u8, pix: Rgba, mem: Rgba, blend: Rgba, fog: Rgba) -> Rgba {
    match sel {
        0 => pix,
        1 => mem,
        2 => blend,
        _ => fog,
    }
}

impl Raster {
    /// Memory colour + coverage (0..7) of pixel `idx`.
    #[inline]
    fn read_color<T: Target>(rd: &mut T, img: &Image, idx: u32) -> (Rgba, i32) {
        let (mem, hidden) = rd.color();
        match img.size {
            size::B16 => {
                let a = (img.addr.wrapping_add(idx << 1) & (T::MASK & !1)) as usize;
                let v = u16::from_be_bytes([mem[a], mem[a + 1]]);
                // The blender sees 5-bit memory channels shifted left by
                // 3, low bits zero (texels widen by replication instead):
                // a transparent blend then writes memory back unchanged
                // under any RGB dither.
                let ch = |c: u16| ((c & 0x1F) << 3) as i32;
                let c = Rgba::new(ch(v >> 11), ch(v >> 6), ch(v >> 1), 0xFF);
                (c, coverage16(v, hidden[a >> 1]) as i32)
            }
            size::B32 => {
                let a = (img.addr.wrapping_add(idx << 2) & (T::MASK & !3)) as usize;
                let v = u32::from_be_bytes([mem[a], mem[a + 1], mem[a + 2], mem[a + 3]]);
                let mut c = Rgba::from_word(v);
                let cvg = c.a >> 5;
                c.a = 0xFF;
                (c, cvg)
            }
            size::B8 => {
                let a = (img.addr.wrapping_add(idx) & T::MASK) as usize;
                let i = mem[a] as i32;
                (Rgba::new(i, i, i, 0xFF), 7)
            }
            _ => (Rgba::default(), 7),
        }
    }

    /// Texel inputs of one pixel: (texel0, texel1, LOD fraction).
    #[inline]
    fn texels(
        &self,
        m: &Modes,
        w: &Walk,
        v: &Attr,
        hi: bool,
        taps: &mut Taps,
    ) -> (Rgba, Rgba, i32) {
        let persp_on = m.persp && !w.rect;
        let st = |a: &Attr| {
            if persp_on {
                persp(a.s, a.t, a.w)
            } else {
                (a.s >> 16, a.t >> 16)
            }
        };
        let (mut s, mut t) = st(v);
        // A frame-buffer texture is read at the finer grid up to the
        // edge of what was loaded (`FbTex::fine` clamps there).
        let (fs, ft) = (s, t);
        if hi && w.clamped {
            // An upscaled rectangle samples only where the native one
            // does (its last pixels would reach past the loaded tile).
            let c = &w.clamp_st;
            s = s.clamp(c[0], c[1]);
            t = t.clamp(c[2], c[3]);
        }
        let (tile0, tile1, lod) = if m.lod {
            let (sx, tx) = st(&v.stepped(&w.dx, 1 << 16));
            let (sy, ty) = st(&v.stepped(&w.dy, 1 << 16));
            self.lod_tiles(m, w.tile, w.levels, sx - s, tx - t, sy - s, ty - t)
        } else {
            (w.tile as usize, (w.tile as usize + 1) & 7, 0)
        };
        // Samples no combiner input reads are skipped (`Combine::uses`).
        let two = m.cycle == cycle::TWO;
        let u = &self.combine.uses;
        let need0 = if two {
            u[1] || (m.convert_one && u[2])
        } else {
            u[0]
        };
        let sample = |ti: usize, taps: &mut Taps, k: usize| {
            if hi && self.fb[0].is_some() {
                let tile = &self.tiles[ti & 7];
                if let Some(b) = self.fb_for(tile, m) {
                    return self.fb_sample(m, &b, tile, fs, ft);
                }
            }
            self.sample(m, ti, s, t, taps, k)
        };
        let t0 = if need0 {
            let raw0 = sample(tile0, taps, 0);
            if m.bi_lerp0 { raw0 } else { self.convert(raw0) }
        } else {
            Rgba::default()
        };
        let t1 = if !two {
            t0
        } else if !u[2] {
            Rgba::default()
        } else if m.convert_one {
            self.convert(t0)
        } else {
            let raw1 = sample(tile1, taps, 1);
            if m.bi_lerp1 { raw1 } else { self.convert(raw1) }
        };
        (t0, t1, lod)
    }

    /// Chroma key alpha of a combined colour: 0 inside the key window
    /// on every channel, ramping up with distance outside it.
    #[inline]
    fn key_alpha(&self, c: Rgba) -> i32 {
        let ch = [c.r, c.g, c.b];
        let mut a = 0;
        for (i, &c) in ch.iter().enumerate() {
            let d = (c - self.key.center[i]).abs();
            let v = ((d * self.key.scale[i]) - self.key.width[i]) >> 4;
            a = a.max(v.clamp(0, 0xFF));
        }
        a
    }

    /// Shade one 1/2-cycle pixel. Returns true when memory was written.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pixel<T: Target>(
        &self,
        rd: &mut T,
        w: &Walk,
        x: i32,
        y: i32,
        cvg: u32,
        v: &Attr,
        rng: &mut u32,
        taps: &mut Taps,
    ) -> bool {
        let m = &self.modes;
        let img = self.color_image;
        let idx = (y as u32).wrapping_mul(img.width).wrapping_add(x as u32);
        // Depth first (the rest is wasted on a hidden pixel).
        let zaddr = (self.z_image.wrapping_add(idx << 1) & (T::MASK & !1)) as usize;
        let (z, dz) = if m.z_prim {
            ((self.prim_z as u32 & 0x7FFF) << 3, self.prim_dz as u32)
        } else {
            let z = (v.z >> 13).clamp(0, 0x3FFFF) as u32;
            let mut sum = w.dx.z.unsigned_abs() as u64 + w.dy.z.unsigned_abs() as u64;
            if T::HI {
                // Slopes are per upscaled pixel: the native-size delta Z.
                sum *= self.hi_n as u64;
            }
            let dz = (sum >> 13).min(0xFFFF) as u32;
            (z, dz)
        };
        let dz_code = dz_encode(dz);
        let (mem, mem_cvg) = Self::read_color(rd, &img, idx);
        let mem_cvg = if m.image_read { mem_cvg } else { 7 };
        let mut clear_mem = false;
        // Opaque depth decided by a coverage scaled by alpha: after
        // shading.
        let mut late_z = None;
        if m.z_compare {
            let (zm, zh) = rd.depth();
            let zraw = u16::from_be_bytes([zm[zaddr], zm[zaddr + 1]]) as u32;
            let zmem = z_decompress(zraw >> 2);
            let dz_mem = 1u32 << (((zraw & 3) << 2) | (zh[zaddr >> 1] & 3) as u32);
            let dz_max = dz_mem.max(1 << dz_code) as i32;
            let diff = z as i32 - zmem as i32;
            let front = diff < 0;
            let close = diff.abs() <= dz_max;
            let max = zmem == 0x3FFFF;
            if m.z_mode < 2 && m.cvg_x_alpha {
                late_z = Some((front, close, max));
            }
            let pass = late_z.is_some()
                || depth_pass(m.z_mode, front, close, max, mem_cvg + cvg as i32 > 7);
            if !pass {
                // Nothing before the depth test has a lasting effect but
                // the noise steps the shading would have taken (texture,
                // combiner and the alpha / coverage tests only decide
                // what gets written): skip to the outcome.
                let steps = 1 + (m.alpha_compare && m.dither_alpha) as u32;
                for _ in 0..steps {
                    let mut r = *rng;
                    r ^= r << 13;
                    r ^= r >> 17;
                    r ^= r << 5;
                    *rng = r;
                }
                return false;
            }
            clear_mem = front && !close && m.z_mode != 3;
        }

        let mut noise = || {
            let mut r = *rng;
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            *rng = r;
            r
        };
        let shade = if w.shade {
            Rgba::new(
                shade_clamp(v.r),
                shade_clamp(v.g),
                shade_clamp(v.b),
                shade_clamp(v.a),
            )
        } else {
            Rgba::default()
        };
        let (t0, t1, lod) = if w.tex {
            self.texels(m, w, v, T::HI, taps)
        } else {
            Default::default()
        };
        let to9 = |c: Rgba| Rgba::new(wrap9(c.r), wrap9(c.g), wrap9(c.b), wrap9(c.a));
        let mut src = Src {
            comb: Rgba::default(),
            t0: to9(t0),
            t1: to9(t1),
            prim: self.prim,
            shade,
            env: self.env,
            key_center: Rgba::new(
                self.key.center[0],
                self.key.center[1],
                self.key.center[2],
                0,
            ),
            key_scale: Rgba::new(self.key.scale[0], self.key.scale[1], self.key.scale[2], 0),
            noise: (noise() & 0xFF) as i32,
            lod,
            prim_lod: self.prim_lod_frac,
            k4: self.k[4],
            k5: self.k[5],
        };
        let out = if m.cycle == cycle::TWO {
            src.comb = src.cycle(&self.combine.c[0]);
            // Second cycle: the texel inputs move up one stage.
            src.t0 = to9(t1);
            src.t1 = to9(t0);
            src.cycle(&self.combine.c[1])
        } else {
            src.cycle(&self.combine.c[1])
        };
        let mut pix = Rgba::new(clamp8(out.r), clamp8(out.g), clamp8(out.b), clamp8(out.a));
        if m.key {
            pix.a = self.key_alpha(pix);
        }

        if m.alpha_compare {
            let threshold = if m.dither_alpha {
                (noise() & 0xFF) as i32
            } else {
                self.blend.a
            };
            if pix.a < threshold {
                return false;
            }
        }
        let mut cvg = cvg as i32;
        if m.cvg_x_alpha {
            cvg = (cvg * pix.a + 0x80) >> 8;
            if cvg == 0 {
                return false;
            }
        }
        if let Some((front, close, max)) = late_z
            && !depth_pass(m.z_mode, front, close, max, mem_cvg + cvg > 7)
        {
            return false;
        }
        let blend_a = if m.alpha_cvg_sel {
            (cvg << 5).min(0xFF)
        } else {
            pix.a
        };

        // Coverage arithmetic: stored coverage n means n + 1 eighths.
        let mem_eff = if clear_mem { -1 } else { mem_cvg };
        let sum = mem_eff + cvg;
        let overflow = sum > 7;
        let new_cvg = match m.cvg_dest {
            0 => {
                if overflow {
                    7
                } else {
                    sum
                }
            }
            1 => sum & 7,
            2 => 7,
            _ => mem_cvg,
        };
        let mem_a = if mem_eff < 0 {
            0
        } else {
            ((mem_eff + 1) << 5).min(0xFF)
        };

        let bl_a = |sel: u8| match sel {
            0 => blend_a,
            1 => self.fog.a,
            2 => shade.a,
            _ => 0,
        };
        let bl_b = |sel: u8, a: i32| match sel {
            0 => 0xFF - a,
            1 => mem_a,
            2 => 0xFF,
            _ => 0,
        };
        // The blender's alpha inputs keep their top 5 bits: an alpha of
        // 253 (248..255) is fully opaque. Blending with 8-bit factors let
        // a nearly opaque black fade quad leak 2/255 of the glow under it
        // (Banjo-Kazooie's intro: a faint square around the light sprite,
        // plainly visible once upscaled).
        let straight = |p: Rgba, mc: Rgba, a: i32, b: i32| {
            let (a, b) = (a >> 3, b >> 3);
            let f = |p: i32, q: i32| ((p * a + q * b + 15) / 31).clamp(0, 0xFF);
            Rgba::new(f(p.r, mc.r), f(p.g, mc.g), f(p.b, mc.b), p.a)
        };
        let mut p_in = pix;
        let last = if m.cycle == cycle::TWO {
            let s = m.blend[0];
            let a = bl_a(s[1]);
            let b = bl_b(s[3], a);
            let p = blend_color(s[0], pix, mem, self.blend, self.fog);
            let mc = blend_color(s[2], pix, mem, self.blend, self.fog);
            p_in = straight(p, mc, a, b);
            m.blend[1]
        } else {
            m.blend[0]
        };
        let a = bl_a(last[1]);
        let b = bl_b(last[3], a);
        let p = blend_color(last[0], p_in, mem, self.blend, self.fog);
        let mc = blend_color(last[2], p_in, mem, self.blend, self.fog);
        let color = if m.force_blend {
            straight(p, mc, a, b)
        } else if m.aa && !overflow && !clear_mem {
            // An edge of the surface already in memory (depth within
            // reach of it, coverage not yet full): blend by coverage. A
            // pixel in front of what memory holds belongs to another
            // surface: it replaces it, keeping only its own (partial)
            // coverage, and the VI filter resolves the silhouette.
            let (a, b) = (a >> 3, b >> 3);
            let sum_ab = a + b;
            if sum_ab == 0 {
                p
            } else {
                let f = |p: i32, q: i32| ((p * a + q * b) / sum_ab).clamp(0, 0xFF);
                Rgba::new(f(p.r, mc.r), f(p.g, mc.g), f(p.b, mc.b), p.a)
            }
        } else {
            p
        };
        // Colour on coverage tests the coverage memory really holds: a
        // pixel in front of memory still overflows a fully covered one
        // (only the coverage blend above starts from empty memory there).
        let write_color = !(m.color_on_cvg && mem_cvg + cvg <= 7);

        // Memory
        let (cm, ch) = rd.color();
        match img.size {
            size::B16 => {
                let a = (img.addr.wrapping_add(idx << 1) & (T::MASK & !1)) as usize;
                let old = u16::from_be_bytes([cm[a], cm[a + 1]]);
                let mut v = if write_color {
                    let d = match m.rgb_dither {
                        0 => MAGIC_SQUARE[((y & 3) << 2 | (x & 3)) as usize] as i32,
                        1 => BAYER[((y & 3) << 2 | (x & 3)) as usize] as i32,
                        2 => (noise() & 7) as i32,
                        _ => -1,
                    };
                    let q = |c: i32| {
                        let c5 = c >> 3;
                        if d >= 0 && (c & 7) > d {
                            (c5 + 1).min(31)
                        } else {
                            c5
                        }
                    };
                    (q(color.r) << 11 | q(color.g) << 6 | q(color.b) << 1) as u16
                } else {
                    old & !1
                };
                v |= (new_cvg >> 2) as u16 & 1;
                cm[a] = (v >> 8) as u8;
                cm[a + 1] = v as u8;
                ch[a >> 1] = new_cvg as u8 & 3;
            }
            size::B32 => {
                let a = (img.addr.wrapping_add(idx << 2) & (T::MASK & !3)) as usize;
                if write_color {
                    cm[a] = color.r as u8;
                    cm[a + 1] = color.g as u8;
                    cm[a + 2] = color.b as u8;
                }
                cm[a + 3] = (new_cvg << 5) as u8;
            }
            size::B8 => {
                if write_color {
                    let a = (img.addr.wrapping_add(idx) & T::MASK) as usize;
                    cm[a] = color.r as u8;
                }
            }
            _ => return false,
        }
        if m.z_update {
            let (zm, zh) = rd.depth();
            let zc = z_compress(z) << 2 | dz_code >> 2;
            zm[zaddr] = (zc >> 8) as u8;
            zm[zaddr + 1] = zc as u8;
            zh[zaddr >> 1] = dz_code as u8 & 3;
        }
        true
    }

    /// Copy-mode texture rectangle: raw texels straight to memory,
    /// four pixels per clock, X stepping by DsDx / 4 per pixel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_rect(
        &mut self,
        rd: &mut Vram,
        tile: u8,
        xh: i32,
        yh: i32,
        xl: i32,
        yl: i32,
        s: i32,
        t: i32,
        dsdx: i32,
        dtdy: i32,
        flip: bool,
    ) {
        let Some((x0, x1, y0, y1)) = self.inclusive_bounds(xh, yh, xl, yl) else {
            return;
        };
        let m = self.modes;
        let tl = self.tiles[tile as usize];
        let img = self.color_image;
        let mut count = 0u32;
        for y in y0..=y1 {
            if !self.line_kept(y) {
                continue;
            }
            let dy = y - (yh >> 2);
            for x in x0..=x1 {
                let dx = x - (xh >> 2);
                let (ss, tt) = if flip {
                    (s + ((dsdx * dy) >> 5), t + ((dtdy * dx) >> 7))
                } else {
                    (s + ((dsdx * dx) >> 7), t + ((dtdy * dy) >> 5))
                };
                let (si, _) = axis(ss, tl.shift_s, tl.sl, tl.sh, tl.cs || tl.mask_s == 0);
                let (ti, _) = axis(tt, tl.shift_t, tl.tl, tl.th, tl.ct || tl.mask_t == 0);
                let (si, ti) = (wrap(si, tl.mask_s, tl.ms), wrap(ti, tl.mask_t, tl.mt));
                let idx = (y as u32).wrapping_mul(img.width).wrapping_add(x as u32);
                match img.size {
                    size::B16 => {
                        let raw = self.tmem.raw16(&tl, si, ti, m.tlut);
                        if m.alpha_compare && raw & 1 == 0 {
                            continue;
                        }
                        let a = (img.addr.wrapping_add(idx << 1) & 0x7F_FFFE) as usize;
                        rd.mem[a] = (raw >> 8) as u8;
                        rd.mem[a + 1] = raw as u8;
                        rd.hidden[a >> 1] = if raw & 1 != 0 { 3 } else { 0 };
                    }
                    size::B8 => {
                        let raw = self.tmem.raw16(&tl, si, ti, m.tlut);
                        let a = (img.addr.wrapping_add(idx) & 0x7F_FFFF) as usize;
                        rd.mem[a] = (raw >> 8) as u8;
                    }
                    size::B32 => {
                        let tlut = m.tlut.then_some(m.tlut_ia);
                        let c = self.tmem.texel(&tl, si, ti, tlut, 0);
                        if m.alpha_compare && c.a == 0 {
                            continue;
                        }
                        let a = (img.addr.wrapping_add(idx << 2) & 0x7F_FFFC) as usize;
                        rd.mem[a..a + 4].copy_from_slice(&c.to_word().to_be_bytes());
                    }
                    _ => continue,
                }
                count += 1;
            }
        }
        self.stats.pixels += count as u64;
        self.work = self.work.saturating_add(count / 4 + 8);
    }
}
