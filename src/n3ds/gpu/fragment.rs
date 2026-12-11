//! Per-fragment operations after the combiners: fog, alpha / stencil /
//! depth tests, stencil updates, blending and logic ops.

use super::num::sext;
use super::regs::*;
use std::sync::Arc;

/// Test functions (alpha, stencil, depth): `a FUNC b`.
#[inline(always)]
pub fn test(func: u8, a: u32, b: u32) -> bool {
    match func & 7 {
        0 => false,
        1 => true,
        2 => a == b,
        3 => a != b,
        4 => a < b,
        5 => a <= b,
        6 => a > b,
        _ => a >= b,
    }
}

#[inline(always)]
pub fn stencil_op(op: u8, cur: u8, reference: u8) -> u8 {
    match op & 7 {
        0 => cur,
        1 => 0,
        2 => reference,
        3 => cur.saturating_add(1),
        4 => cur.saturating_sub(1),
        5 => !cur,
        6 => cur.wrapping_add(1),
        _ => cur.wrapping_sub(1),
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stencil {
    /// The stencil stage runs: the test is on, or the test is off but the
    /// draw still updates the buffer (then `func` is ALWAYS).
    pub enabled: bool,
    pub func: u8,
    pub write_mask: u8,
    pub reference: u8,
    pub mask: u8,
    pub op_fail: u8,
    pub op_zfail: u8,
    pub op_zpass: u8,
}

impl Stencil {
    /// GPUREG_STENCIL_TEST bit 0 enables the TEST only: with it off, the
    /// stencil operations still update the buffer (stencil writes on,
    /// GPUREG_DEPTHBUFFER_WRITE bit 0) as if the test always passed. Star
    /// Fox 64 3D draws its shadow volumes (z-fail increment / decrement)
    /// and clears the stencil (ZERO on every outcome) that way, then
    /// darkens where the stencil is not 0; skipping those updates left
    /// stale stencil bytes and darkened every other column of the water's
    /// reflection.
    pub fn from_regs(r: &[u32]) -> Stencil {
        let t = r[STENCIL_TEST];
        let o = r[STENCIL_OP];
        let test = t & 1 != 0;
        let write_mask = bits(t, 8, 15) as u8;
        let (op_fail, op_zfail, op_zpass) = (
            bits(o, 0, 2) as u8,
            bits(o, 4, 6) as u8,
            bits(o, 8, 10) as u8,
        );
        let updates =
            r[DEPTHBUFFER_WRITE] & 1 != 0 && write_mask != 0 && (op_zfail != 0 || op_zpass != 0);
        Stencil {
            enabled: test || updates,
            func: if test { bits(t, 4, 6) as u8 } else { 1 },
            write_mask,
            reference: bits(t, 16, 23) as u8,
            mask: bits(t, 24, 31) as u8,
            op_fail,
            op_zfail,
            op_zpass,
        }
    }

    #[inline(always)]
    pub fn passes(&self, stored: u8) -> bool {
        test(
            self.func,
            (self.reference & self.mask) as u32,
            (stored & self.mask) as u32,
        )
    }

    /// The stencil value after `op` (write mask applied).
    #[inline(always)]
    pub fn update(&self, op: u8, stored: u8) -> u8 {
        let n = stencil_op(op, stored, self.reference);
        (stored & !self.write_mask) | (n & self.write_mask)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Blend {
    pub enabled: bool,
    pub eq_rgb: u8,
    pub eq_a: u8,
    pub sf_rgb: u8,
    pub df_rgb: u8,
    pub sf_a: u8,
    pub df_a: u8,
    pub constant: [u8; 4],
    pub logic_op: u8,
}

impl Blend {
    pub fn from_regs(r: &[u32]) -> Blend {
        let f = r[BLEND_FUNC];
        Blend {
            enabled: r[COLOR_OPERATION] >> 8 & 1 != 0,
            eq_rgb: bits(f, 0, 2) as u8,
            eq_a: bits(f, 8, 10) as u8,
            sf_rgb: bits(f, 16, 19) as u8,
            df_rgb: bits(f, 20, 23) as u8,
            sf_a: bits(f, 24, 27) as u8,
            df_a: bits(f, 28, 31) as u8,
            constant: r[BLEND_COLOR].to_le_bytes(),
            logic_op: bits(r[LOGIC_OP], 0, 3) as u8,
        }
    }

    /// Blending that just replaces the destination.
    pub fn is_replace(&self) -> bool {
        self.eq_rgb == 0
            && self.eq_a == 0
            && self.sf_rgb == 1
            && self.sf_a == 1
            && self.df_rgb == 0
            && self.df_a == 0
    }

    /// Factor `f` for channel `c` (3 = alpha).
    #[inline(always)]
    fn factor(&self, f: u8, c: usize, s: [u8; 4], d: [u8; 4]) -> i32 {
        let k = self.constant;
        (match f {
            0 => 0,
            1 => 255,
            2 => s[c],
            3 => 255 - s[c],
            4 => d[c],
            5 => 255 - d[c],
            6 => s[3],
            7 => 255 - s[3],
            8 => d[3],
            9 => 255 - d[3],
            10 => k[c],
            11 => 255 - k[c],
            12 => k[3],
            13 => 255 - k[3],
            14 => {
                if c == 3 {
                    255
                } else {
                    s[3].min(255 - d[3])
                }
            }
            _ => 0,
        }) as i32
    }

    #[inline(always)]
    fn channel(&self, eq: u8, c: usize, sf: i32, df: i32, s: [u8; 4], d: [u8; 4]) -> u8 {
        let (a, b) = (s[c] as i32 * sf, d[c] as i32 * df);
        let v = match eq {
            1 => (a - b) / 255,
            2 => (b - a) / 255,
            3 => s[c].min(d[c]) as i32,
            4 => s[c].max(d[c]) as i32,
            _ => (a + b + 127) / 255,
        };
        v.clamp(0, 255) as u8
    }

    #[inline(always)]
    pub fn apply(&self, s: [u8; 4], d: [u8; 4]) -> [u8; 4] {
        let mut o = [0u8; 4];
        for c in 0..3 {
            let sf = self.factor(self.sf_rgb, c, s, d);
            let df = self.factor(self.df_rgb, c, s, d);
            o[c] = self.channel(self.eq_rgb, c, sf, df, s, d);
        }
        let sf = self.factor(self.sf_a, 3, s, d);
        let df = self.factor(self.df_a, 3, s, d);
        o[3] = self.channel(self.eq_a, 3, sf, df, s, d);
        o
    }
}

#[inline(always)]
pub fn logic_op(op: u8, s: u8, d: u8) -> u8 {
    match op & 15 {
        0 => 0,
        1 => s & d,
        2 => s & !d,
        3 => s,
        4 => 255,
        5 => !s,
        6 => d,
        7 => !d,
        8 => !(s & d),
        9 => s | d,
        10 => !(s | d),
        11 => s ^ d,
        12 => !(s ^ d),
        13 => !s & d,
        14 => s | !d,
        _ => !s | d,
    }
}

/// Fog configuration (linear fog and the fog LUT; gas is not drawn).
#[derive(Clone, Debug)]
pub struct Fog {
    pub mode: u8,
    pub color: [u8; 3],
    pub z_flip: bool,
    pub slope: f32,
    pub offset: f32,
    pub lut: Arc<[u32; 128]>,
}

impl Fog {
    pub fn from_regs(r: &[u32], lut: &Arc<[u32; 128]>) -> Fog {
        let u = r[TEXENV_UPDATE_BUFFER];
        let c = r[FOG_COLOR].to_le_bytes();
        Fog {
            mode: bits(u, 0, 2) as u8,
            color: [c[0], c[1], c[2]],
            z_flip: u >> 16 & 1 != 0,
            slope: sext(r[FOG_LINEAR_SLOPE] & 0xFFFF, 16) as f32 / 2048.0,
            offset: sext(r[FOG_LINEAR_OFFSET] & 0xFFFF, 16) as f32 / 2048.0,
            lut: lut.clone(),
        }
    }

    pub fn active(&self) -> bool {
        self.mode == 1 || self.mode == 5
    }

    /// The fog factor for depth `z` in [0, 1] (after the depth map).
    #[inline]
    pub fn factor(&self, z: f32) -> f32 {
        let z = if self.z_flip { 1.0 - z } else { z };
        if self.mode == 1 {
            return ((self.slope * z + self.offset).clamp(0.0, 1.0) * 256.0).floor() / 256.0;
        }
        let x = (z * 128.0).clamp(0.0, 127.999);
        let i = x as usize;
        let e = self.lut[i];
        let value = ((e >> 13) & 0x7FF) as f32 / 2048.0;
        let diff = sext(e & 0x1FFF, 13) as f32 / 2048.0;
        (value + diff * (x - i as f32)).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn apply(&self, c: [u8; 4], z: f32) -> [u8; 4] {
        let f = self.factor(z);
        let mut o = c;
        for k in 0..3 {
            o[k] =
                (f * c[k] as f32 + (1.0 - f) * self.color[k] as f32 + 0.5).clamp(0.0, 255.0) as u8;
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_functions() {
        assert!(!test(0, 1, 1));
        assert!(test(1, 0, 9));
        assert!(test(2, 5, 5) && !test(2, 5, 6));
        assert!(test(3, 5, 6));
        assert!(test(4, 4, 5) && !test(4, 5, 5));
        assert!(test(5, 5, 5));
        assert!(test(6, 6, 5));
        assert!(test(7, 5, 5) && !test(7, 4, 5));
    }

    #[test]
    fn stencil_ops_and_masks() {
        assert_eq!(stencil_op(3, 255, 0), 255, "increment saturates");
        assert_eq!(stencil_op(6, 255, 0), 0, "increment wraps");
        assert_eq!(stencil_op(4, 0, 0), 0);
        assert_eq!(stencil_op(7, 0, 0), 255);
        assert_eq!(stencil_op(5, 0x0F, 0), 0xF0);
        assert_eq!(stencil_op(2, 1, 0x42), 0x42);
        let s = Stencil {
            enabled: true,
            func: 2,
            write_mask: 0x0F,
            reference: 0x35,
            mask: 0x0F,
            op_fail: 0,
            op_zfail: 0,
            op_zpass: 2,
        };
        assert!(s.passes(0xA5), "masked compare");
        assert!(!s.passes(0xA4));
        assert_eq!(s.update(2, 0xA0), 0xA5, "write mask keeps the high bits");
    }

    #[test]
    fn stencil_ops_run_with_the_test_off() {
        let mut r = vec![0u32; NUM_REGS];
        // Test off, func NEVER, write mask 0xFF; ZERO on every outcome.
        r[STENCIL_TEST] = 0xFF << 8;
        r[STENCIL_OP] = 0x111;
        r[DEPTHBUFFER_WRITE] = 3;
        let s = Stencil::from_regs(&r);
        assert!(s.enabled, "the operations run");
        assert!(s.passes(0x37), "the test always passes");
        assert_eq!(s.update(s.op_zpass, 0x37), 0);
        r[DEPTHBUFFER_WRITE] = 2;
        assert!(!Stencil::from_regs(&r).enabled, "stencil writes off");
        r[DEPTHBUFFER_WRITE] = 3;
        r[STENCIL_OP] = 0x007;
        assert!(
            !Stencil::from_regs(&r).enabled,
            "only the fail op: never runs"
        );
        r[STENCIL_OP] = 0x111;
        r[STENCIL_TEST] = 0;
        assert!(!Stencil::from_regs(&r).enabled, "write mask 0");
        r[STENCIL_TEST] = 1 | 4 << 4;
        let s = Stencil::from_regs(&r);
        assert!(s.enabled && s.func == 4, "the test on keeps its function");
    }

    fn blend(eq: u8, sf: u8, df: u8) -> Blend {
        Blend {
            enabled: true,
            eq_rgb: eq,
            eq_a: eq,
            sf_rgb: sf,
            df_rgb: df,
            sf_a: sf,
            df_a: df,
            constant: [64, 64, 64, 128],
            logic_op: 0,
        }
    }

    #[test]
    fn blending() {
        let s = [200, 100, 0, 128];
        let d = [0, 100, 200, 255];
        // Classic alpha blending.
        let o = blend(0, 6, 7).apply(s, d);
        assert_eq!(o[0], 100);
        assert_eq!(o[2], 100);
        assert_eq!(
            blend(0, 1, 1).apply(s, d),
            [200, 200, 200, 255],
            "additive saturates"
        );
        assert_eq!(blend(1, 1, 1).apply(s, d), [200, 0, 0, 0], "subtract");
        assert_eq!(
            blend(2, 1, 1).apply(s, d),
            [0, 0, 200, 127],
            "reverse subtract"
        );
        assert_eq!(
            blend(3, 0, 0).apply(s, d),
            [0, 100, 0, 128],
            "min ignores factors"
        );
        assert_eq!(blend(4, 0, 0).apply(s, d), [200, 100, 200, 255]);
        assert_eq!(blend(0, 10, 0).apply(s, d)[0], 50, "constant colour");
        // Saturate: min(As, 1 - Ad) = 0 for rgb.
        assert_eq!(blend(0, 14, 0).apply(s, d), [0, 0, 0, 128]);
    }

    #[test]
    fn logic_ops() {
        let (s, d) = (0b1100u8, 0b1010u8);
        let want = [
            0,
            0b1000,
            0b0100,
            s,
            255,
            !s,
            d,
            !d,
            !0b1000,
            0b1110,
            !0b1110,
            0b0110,
            !0b0110,
            !s & d,
            s | !d,
            !s | d,
        ];
        for (op, &w) in want.iter().enumerate() {
            assert_eq!(logic_op(op as u8, s, d), w, "op {op}");
        }
    }

    #[test]
    fn fog_lut_and_linear() {
        let mut lut = [0u32; 128];
        for i in 0..128 {
            // Value 1 - i/128, difference -1/128.
            let v = ((1.0 - i as f32 / 128.0) * 2047.0) as u32;
            lut[i] = v << 13 | (sext(0x1FFF & (-16i32 as u32), 13) as u32 & 0x1FFF);
        }
        let mut r = vec![0u32; 0x300];
        r[TEXENV_UPDATE_BUFFER] = 5;
        r[FOG_COLOR] = 0x00FF_FFFF;
        let f = Fog::from_regs(&r, &Arc::new(lut));
        assert!((f.factor(0.0) - 1.0).abs() < 0.01);
        assert!((f.factor(0.5) - 0.5).abs() < 0.01);
        let c = f.apply([0, 0, 0, 7], 0.5);
        assert!((c[0] as i32 - 128).abs() <= 2 && c[3] == 7, "{c:?}");
        // Linear: f = clamp(slope * z + offset).
        r[TEXENV_UPDATE_BUFFER] = 1;
        r[FOG_LINEAR_SLOPE] = (-2048i32 as u32) & 0xFFFF;
        r[FOG_LINEAR_OFFSET] = 2048;
        let f = Fog::from_regs(&r, &Arc::new(lut));
        assert_eq!(f.factor(0.25), 0.75);
        r[TEXENV_UPDATE_BUFFER] = 1 | 1 << 16;
        let f = Fog::from_regs(&r, &Arc::new(lut));
        assert_eq!(f.factor(0.25), 0.25, "z flip");
    }
}
