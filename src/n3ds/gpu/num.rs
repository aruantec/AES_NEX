//! Number formats of the PICA200 registers and shader units.
//!
//! - float24 (1.7.16): the shader units' internal format and most
//!   geometry registers. Exponent bias 63, no subnormals, no -0.
//! - float16 (1.5.10), float20 (1.7.12), float31 (1.7.23).
//! - Signed / unsigned fixed point fields.

/// A float with `e` exponent bits (bias `2^(e-1) - 1`) and `m` mantissa
/// bits, sign above them. Subnormals read as zero.
#[inline]
fn small_float(bits: u32, e: u32, m: u32) -> f32 {
    let sign = (bits >> (e + m)) & 1;
    let exp = (bits >> m) & ((1 << e) - 1);
    let man = bits & ((1 << m) - 1);
    let bias = (1i32 << (e - 1)) - 1;
    let out = if exp == 0 {
        0
    } else if exp == (1 << e) - 1 {
        0x7F80_0000 | (man << (23 - m))
    } else {
        let e32 = exp as i32 - bias + 127;
        if e32 <= 0 {
            0
        } else if e32 >= 255 {
            0x7F80_0000
        } else {
            ((e32 as u32) << 23) | (man << (23 - m))
        }
    };
    if out == 0 {
        return 0.0;
    }
    f32::from_bits(out | (sign << 31))
}

/// float24 (1.7.16) to f32.
#[inline]
pub fn f24(bits: u32) -> f32 {
    small_float(bits & 0xFF_FFFF, 7, 16)
}

/// float16 (1.5.10) to f32.
#[inline]
pub fn f16(bits: u32) -> f32 {
    small_float(bits & 0xFFFF, 5, 10)
}

/// float20 (1.7.12) to f32.
#[inline]
pub fn f20(bits: u32) -> f32 {
    small_float(bits & 0xF_FFFF, 7, 12)
}

/// float31 (1.7.23) to f32.
#[inline]
pub fn f31(bits: u32) -> f32 {
    small_float(bits & 0x7FFF_FFFF, 7, 23)
}

/// f32 to float24 bits (truncating the mantissa).
pub fn to_f24(x: f32) -> u32 {
    let b = x.to_bits();
    let sign = (b >> 31) << 23;
    let e32 = ((b >> 23) & 0xFF) as i32;
    let man = (b & 0x7F_FFFF) >> 7;
    if e32 == 0xFF {
        return sign
            | (0x7F << 16)
            | if man == 0 && b & 0x7F_FFFF != 0 {
                1
            } else {
                man
            };
    }
    let e = e32 - 127 + 63;
    if e <= 0 {
        return 0;
    }
    if e >= 0x7F {
        return sign | (0x7F << 16);
    }
    sign | ((e as u32) << 16) | man
}

/// Rounds an f32 to what the shader units hold: float24 precision,
/// subnormals (below 2^-62) flushed to +0, overflow to infinity, no -0.
#[inline]
pub fn f24_round(x: f32) -> f32 {
    let b = x.to_bits();
    let e = (b >> 23) & 0xFF;
    if e == 0xFF {
        return x;
    }
    // float24 normal range: 2^-62 ..< 2^64 (exponent 127-62 .. 127+63).
    if e < 127 - 62 {
        return 0.0;
    }
    if e > 127 + 63 {
        return f32::from_bits((b & 0x8000_0000) | 0x7F80_0000);
    }
    f32::from_bits(b & !0x7F)
}

/// ln 2, 1 / ln 2 and sqrt 2 as f32 (the shader units' EX2 / LG2).
pub const LN2: f32 = std::f32::consts::LN_2;
pub const INV_LN2: f32 = std::f32::consts::LOG2_E;
pub const SQRT2: f32 = std::f32::consts::SQRT_2;
/// e^y = sum y^k / k!, highest power first (Horner), k = 8 .. 0.
pub const EXP_C: [f32; 9] = [
    1.0 / 40320.0,
    1.0 / 5040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
    1.0,
    1.0,
];
/// ln m = s * sum 2 s^2k / (2k + 1), s = (m - 1) / (m + 1); k = 5 .. 0.
pub const LOG_C: [f32; 6] = [2.0 / 11.0, 2.0 / 9.0, 2.0 / 7.0, 2.0 / 5.0, 2.0 / 3.0, 2.0];

/// 2^x for the shader units' EX2. Only f32 additions, multiplications and
/// integer operations in a fixed order (no library call), so the
/// software and the host-GPU vertex paths get the same bits; within a few
/// ulp of the exact value. Results below 2^-126 are left to rounding
/// (EX2 rounds to float24, which flushes them anyway).
pub fn pica_exp2(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x >= 128.0 {
        return f32::INFINITY;
    }
    if x < -150.0 {
        return 0.0;
    }
    let n = iround(x);
    // Exact: n is the nearest integer, |f| <= 0.5.
    let f = x - n as f32;
    let y = f * LN2;
    let mut p = EXP_C[0];
    for c in &EXP_C[1..] {
        p = p * y + c;
    }
    // 2^n in two halves (each a normal power of two).
    let n1 = n / 2;
    let n2 = n - n1;
    let pow = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
    p * pow(n1) * pow(n2)
}

/// log2(x) for the shader units' LG2, made like `pica_exp2` (fixed f32
/// operations; the one division is an IEEE division).
pub fn pica_log2(x: f32) -> f32 {
    let b = x.to_bits();
    if x.is_nan() {
        return x;
    }
    if b & 0x7FFF_FFFF == 0 {
        return f32::NEG_INFINITY;
    }
    if b >> 31 != 0 {
        return f32::NAN;
    }
    if b == 0x7F80_0000 {
        return x;
    }
    let mut ex = ((b >> 23) & 0xFF) as i32;
    let mut frac = b & 0x7F_FFFF;
    if ex == 0 {
        // Subnormal: normalize the fraction.
        let hb = 31 - frac.leading_zeros() as i32;
        frac = (frac << (23 - hb)) & 0x7F_FFFF;
        ex = hb - 22;
    }
    let mut e = ex - 127;
    let mut m = f32::from_bits(0x3F80_0000 | frac);
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = LOG_C[0];
    for c in &LOG_C[1..] {
        p = p * s2 + c;
    }
    e as f32 + s * p * INV_LN2
}

/// floor() as an integer without a libm call (the baseline x86-64
/// target has no SSE4.1 rounding instruction). Saturates like `as`.
#[inline(always)]
pub fn ifloor(x: f32) -> i32 {
    let i = x as i32;
    if (i as f32) > x { i - 1 } else { i }
}

/// round() (half away from zero) without a libm call.
#[inline(always)]
pub fn iround(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        -((-x + 0.5) as i32)
    }
}

/// Sign-extends the low `n` bits.
#[inline]
pub fn sext(v: u32, n: u32) -> i32 {
    ((v << (32 - n)) as i32) >> (32 - n)
}

/// Signed fixed point with `frac` fractional bits in the low `n` bits.
#[inline]
pub fn sfixed(v: u32, n: u32, frac: u32) -> f32 {
    sext(v & ((1u64 << n) - 1) as u32, n) as f32 / (1u32 << frac) as f32
}

/// Unsigned fixed point.
#[inline]
pub fn ufixed(v: u32, n: u32, frac: u32) -> f32 {
    (v & ((1u64 << n) - 1) as u32) as f32 / (1u32 << frac) as f32
}

/// The four float24 values packed in three words (first word first):
/// `w:24 z:24 y:24 x:24` read as one 96-bit big-endian number. Used by
/// fixed attributes, immediate-mode vertices and float24 uniforms.
pub fn unpack_f24x4(w: [u32; 3]) -> [f32; 4] {
    let wv = w[0] >> 8;
    let z = ((w[0] & 0xFF) << 16) | (w[1] >> 16);
    let y = ((w[1] & 0xFFFF) << 8) | (w[2] >> 24);
    let x = w[2] & 0xFF_FFFF;
    [f24(x), f24(y), f24(z), f24(wv)]
}

/// Inverse of `unpack_f24x4` (tests and tools).
pub fn pack_f24x4(v: [f32; 4]) -> [u32; 3] {
    let [x, y, z, w] = v.map(to_f24);
    [
        (w << 8) | (z >> 16),
        ((z & 0xFFFF) << 16) | (y >> 8),
        ((y & 0xFF) << 24) | x,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp2_and_log2_are_close_to_the_exact_values() {
        let ulps = |a: f32, b: f64| ((a as f64 - b) / (b.abs() * f32::EPSILON as f64)).abs();
        let mut worst = (0.0f64, 0.0f64);
        let mut x = -125.0f32;
        while x < 127.9 {
            worst.0 = worst.0.max(ulps(pica_exp2(x), (x as f64).exp2()));
            x += 0.0137;
        }
        let mut x = 1e-30f32;
        while x < 1e30 {
            let exact = (x as f64).log2();
            // Absolute near 1 (log2 -> 0), relative elsewhere.
            let err = if exact.abs() < 1.0 {
                (pica_log2(x) as f64 - exact).abs() / f32::EPSILON as f64
            } else {
                ulps(pica_log2(x), exact)
            };
            worst.1 = worst.1.max(err);
            x *= 1.0137;
        }
        assert!(worst.0 < 4.0 && worst.1 < 4.0, "worst ulps {worst:?}");
        assert_eq!(pica_exp2(0.0), 1.0);
        assert_eq!(pica_exp2(3.0), 8.0);
        assert_eq!(pica_exp2(-1.0), 0.5);
        assert_eq!(pica_exp2(200.0), f32::INFINITY);
        assert_eq!(pica_exp2(-200.0), 0.0);
        assert!(pica_exp2(f32::NAN).is_nan());
        assert_eq!(pica_log2(1.0), 0.0);
        assert_eq!(pica_log2(16.0), 4.0);
        assert_eq!(pica_log2(0.0), f32::NEG_INFINITY);
        assert_eq!(pica_log2(-0.0), f32::NEG_INFINITY);
        assert!(pica_log2(-1.0).is_nan());
        assert_eq!(pica_log2(f32::INFINITY), f32::INFINITY);
        assert_eq!(pica_log2(f32::from_bits(1)), -149.0, "subnormal input");
    }

    #[test]
    fn float24_round_trip_and_specials() {
        for v in [1.0f32, -2.5, 0.125, 1234.5, -0.000_976_562_5] {
            assert_eq!(f24(to_f24(v)), v);
        }
        assert_eq!(to_f24(1.0), 0x3F_0000);
        assert_eq!(f24(0x7F_0000), f32::INFINITY);
        assert_eq!(f24(0xFF_0000), f32::NEG_INFINITY);
        assert!(f24(0x7F_0001).is_nan());
        assert_eq!(f24(0x00_1234), 0.0, "subnormal reads as zero");
        assert_eq!(to_f24(-0.0), 0, "no negative zero");
    }

    #[test]
    fn f24_round_flushes_like_the_hardware() {
        // 1.0 halved 63 times reaches zero (7-bit exponent, flushed
        // subnormals).
        let mut v = 1.0f32;
        let mut n = 0;
        while v != 0.0 {
            v = f24_round(v * 0.5);
            n += 1;
        }
        assert_eq!(n, 63);
        assert_eq!(f24_round(1e30), f32::INFINITY);
        assert_eq!(f24_round(1.0 + 1.0 / 65536.0), 1.0 + 1.0 / 65536.0);
        assert_eq!(f24_round(1.0 + 1.0 / 131072.0), 1.0, "16 mantissa bits");
    }

    #[test]
    fn packed_quads() {
        let v = [1.0, -2.0, 0.5, 3.0];
        let p = pack_f24x4(v);
        assert_eq!(unpack_f24x4(p), v);
        // W in the top 24 bits of the first word.
        assert_eq!(p[0] >> 8, to_f24(3.0));
        assert_eq!(p[2] & 0xFF_FFFF, to_f24(1.0));
    }

    #[test]
    fn integer_floor_and_round() {
        for x in [-2.5f32, -2.0, -0.1, 0.0, 0.1, 1.0, 1.9, 1e6, -1e6] {
            assert_eq!(ifloor(x), x.floor() as i32, "{x}");
            assert_eq!(iround(x), x.round() as i32, "{x}");
        }
    }

    #[test]
    fn small_formats() {
        assert_eq!(f16(0x3C00), 1.0);
        assert_eq!(f16(0xC000), -2.0);
        assert_eq!(f20(0x3F000), 1.0);
        assert_eq!(f31(0x3F80_0000 >> 0), f31(0x3F80_0000));
        assert_eq!(f31(63 << 23), 1.0);
        assert_eq!(sfixed(0x1FFF, 13, 11), -1.0 / 2048.0);
        assert_eq!(sfixed(0x800, 13, 11), 1.0);
        assert_eq!(ufixed(0x800, 12, 12), 0.5);
    }
}
