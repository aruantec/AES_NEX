//! Procedural texture unit (texture unit 3). 3dbrew documents the
//! registers and the four stages (noise, repeat, base shape G(u, v),
//! F(g) + colour table) but not their exact arithmetic; this follows the
//! register descriptions with straightforward choices for the rest
//! (value noise from the noise table, linear interpolation in every
//! table with its difference entries).

use super::num::{f16, sext, sfixed};
use super::regs::*;
use std::sync::Arc;

#[derive(Clone)]
pub struct ProcTexLuts {
    pub noise: [u32; 128],
    pub rgb_map: [u32; 128],
    pub alpha_map: [u32; 128],
    pub color: [u32; 256],
    pub color_diff: [u32; 256],
}

impl Default for ProcTexLuts {
    fn default() -> Self {
        ProcTexLuts {
            noise: [0; 128],
            rgb_map: [0; 128],
            alpha_map: [0; 128],
            color: [0; 256],
            color_diff: [0; 256],
        }
    }
}

impl ProcTexLuts {
    /// The entry `write` would set (None: a table it ignores).
    pub fn read(&self, table: u32, index: u32) -> Option<u32> {
        let i = index as usize;
        match table {
            0 => Some(self.noise[i & 127]),
            2 => Some(self.rgb_map[i & 127]),
            3 => Some(self.alpha_map[i & 127]),
            4 => Some(self.color[i & 255]),
            5 => Some(self.color_diff[i & 255]),
            _ => None,
        }
    }

    /// One write through GPUREG_PROCTEX_LUT_DATA; returns the next index.
    pub fn write(&mut self, table: u32, index: u32, v: u32) {
        let i = index as usize;
        match table {
            0 => self.noise[i & 127] = v,
            2 => self.rgb_map[i & 127] = v,
            3 => self.alpha_map[i & 127] = v,
            4 => self.color[i & 255] = v,
            5 => self.color_diff[i & 255] = v,
            _ => {}
        }
    }
}

#[derive(Clone)]
pub struct ProcTex {
    pub clamp_u: u8,
    pub clamp_v: u8,
    pub rgb_func: u8,
    pub alpha_func: u8,
    pub separate_alpha: bool,
    pub noise: bool,
    pub shift_u: u8,
    pub shift_v: u8,
    pub amp: [f32; 2],
    pub phase: [f32; 2],
    pub freq: [f32; 2],
    pub width: u32,
    pub offset: u32,
    pub luts: Arc<ProcTexLuts>,
}

/// Table entry with 12-bit value and two's complement difference.
#[inline]
fn map12(t: &[u32; 128], x: f32) -> f32 {
    let v = (x.clamp(0.0, 1.0) * 127.0).min(126.999);
    let i = v as usize;
    let e = t[i];
    let value = (e & 0xFFF) as f32 / 4096.0;
    let diff = sext((e >> 12) & 0xFFF, 12) as f32 / 2048.0;
    (value + diff * (v - i as f32)).clamp(0.0, 1.0)
}

fn clamp_mode(x: f32, mode: u8) -> f32 {
    match mode {
        0 => {
            if x > 1.0 {
                0.0
            } else {
                x
            }
        }
        1 => x.min(1.0),
        2 => x.fract(),
        3 => {
            let m = x % 2.0;
            if m > 1.0 { 2.0 - m } else { m }
        }
        4 => {
            if x > 0.5 {
                1.0
            } else {
                0.0
            }
        }
        _ => x.min(1.0),
    }
}

fn shape(f: u8, u: f32, v: f32) -> f32 {
    let g = match f {
        0 => u,
        1 => u * u,
        2 => v,
        3 => v * v,
        4 => (u + v) * 0.5,
        5 => (u * u + v * v) * 0.5,
        6 => (u * u + v * v).sqrt(),
        7 => u.min(v),
        8 => u.max(v),
        _ => ((u + v) * 0.5 + (u * u + v * v).sqrt()) * 0.5,
    };
    g.clamp(0.0, 1.0)
}

impl ProcTex {
    pub fn from_regs(r: &[u32], luts: &Arc<ProcTexLuts>) -> ProcTex {
        let p0 = r[PROCTEX0];
        let p4 = r[PROCTEX0 + 4];
        ProcTex {
            clamp_u: bits(p0, 0, 2) as u8,
            clamp_v: bits(p0, 3, 5) as u8,
            rgb_func: bits(p0, 6, 9) as u8,
            alpha_func: bits(p0, 10, 13) as u8,
            separate_alpha: p0 >> 14 & 1 != 0,
            noise: p0 >> 15 & 1 != 0,
            shift_u: bits(p0, 16, 17) as u8,
            shift_v: bits(p0, 18, 19) as u8,
            amp: [
                sfixed(r[PROCTEX0 + 1], 16, 12),
                sfixed(r[PROCTEX0 + 2], 16, 12),
            ],
            phase: [f16(r[PROCTEX0 + 1] >> 16), f16(r[PROCTEX0 + 2] >> 16)],
            freq: [f16(r[PROCTEX0 + 3]), f16(r[PROCTEX0 + 3] >> 16)],
            width: bits(p4, 11, 18).max(1),
            offset: bits(r[PROCTEX0 + 5], 0, 7),
            luts: luts.clone(),
        }
    }

    fn noise_at(&self, x: f32, y: f32) -> f32 {
        let (ix, iy) = (x.floor(), y.floor());
        let (fx, fy) = (x - ix, y - iy);
        let h = |a: i32, b: i32| {
            let e = self.luts.noise[((a.wrapping_mul(31) ^ b.wrapping_mul(17)) & 127) as usize];
            (e & 0xFFF) as f32 / 4096.0 * 2.0 - 1.0
        };
        let (ix, iy) = (ix as i32, iy as i32);
        let s = |t: f32| t * t * (3.0 - 2.0 * t);
        let (sx, sy) = (s(fx), s(fy));
        let a = h(ix, iy) + (h(ix + 1, iy) - h(ix, iy)) * sx;
        let b = h(ix, iy + 1) + (h(ix + 1, iy + 1) - h(ix, iy + 1)) * sx;
        a + (b - a) * sy
    }

    fn color(&self, f: f32) -> [f32; 4] {
        let pos = self.offset as f32 + f * (self.width - 1) as f32;
        let i = (pos as usize).min(255);
        let frac = pos - i as f32;
        let c = self.luts.color[i].to_le_bytes();
        let d = self.luts.color_diff[i].to_le_bytes();
        let mut o = [0.0; 4];
        for k in 0..4 {
            o[k] = (c[k] as f32 + 2.0 * (d[k] as i8) as f32 * frac).clamp(0.0, 255.0);
        }
        o
    }

    /// The texel at `(u, v)` as RGBA (red in the low byte).
    pub fn sample(&self, u: f32, v: f32) -> u32 {
        let (mut u, mut v) = (u.abs(), v.abs());
        if self.noise {
            let n = self.noise_at(
                u * self.freq[0] + self.phase[0],
                v * self.freq[1] + self.phase[1],
            );
            u += self.amp[0] * n;
            v += self.amp[1] * n;
            u = u.abs();
            v = v.abs();
        }
        let shift = |x: f32, other: f32, mode: u8| match mode {
            1 if (other.floor() as i32) & 1 == 1 => x + 0.5,
            2 if (other.floor() as i32) & 1 == 0 => x + 0.5,
            _ => x,
        };
        let (su, sv) = (shift(u, v, self.shift_u), shift(v, u, self.shift_v));
        let (u, v) = (clamp_mode(su, self.clamp_u), clamp_mode(sv, self.clamp_v));
        let rgb = self.color(map12(&self.luts.rgb_map, shape(self.rgb_func, u, v)));
        let a = if self.separate_alpha {
            self.color(map12(&self.luts.alpha_map, shape(self.alpha_func, u, v)))[3]
        } else {
            rgb[3]
        };
        u32::from_le_bytes([rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, a as u8])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_maps_give_a_gradient() {
        let mut l = ProcTexLuts::default();
        for i in 0..128 {
            l.rgb_map[i] = (i as u32 * 4096 / 127).min(4095);
        }
        for i in 0..256 {
            l.color[i] = u32::from_le_bytes([i as u8, 0, 255 - i as u8, 255]);
        }
        let mut r = vec![0u32; 0x300];
        // clamp to edge both ways, G = U, width 256.
        r[PROCTEX0] = 1 | 1 << 3;
        r[PROCTEX0 + 4] = 256u32.min(255) << 11;
        let p = ProcTex::from_regs(&r, &Arc::new(l));
        let a = p.sample(0.0, 0.3).to_le_bytes();
        let b = p.sample(1.0, 0.3).to_le_bytes();
        let m = p.sample(0.5, 0.9).to_le_bytes();
        assert_eq!(a[0], 0);
        assert!(b[0] >= 250, "{b:?}");
        assert!((m[0] as i32 - 127).abs() <= 2, "{m:?}");
        assert_eq!(m[3], 255);
        // Mirrored repeat folds 1.5 back to 0.5.
        let mut r2 = r.clone();
        r2[PROCTEX0] = 3 | 3 << 3;
        let p2 = ProcTex::from_regs(&r2, &p.luts);
        assert_eq!(p2.sample(1.5, 0.0), p.sample(0.5, 0.0));
    }
}
