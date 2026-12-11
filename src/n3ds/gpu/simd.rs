//! Four f32 lanes (`F4`): SSE2 on x86-64 (part of its baseline, no
//! runtime detection needed), plain arrays elsewhere. Every operation
//! gives per lane exactly what the scalar Rust expression named in its
//! comment gives, so lane code stays bit-identical to scalar code.

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F4(pub(super) __m128);

    // SAFETY (whole impl): SSE / SSE2 are part of the x86-64 baseline.
    impl F4 {
        #[inline(always)]
        pub fn splat(x: f32) -> F4 {
            unsafe { F4(_mm_set1_ps(x)) }
        }
        #[inline(always)]
        pub fn from_array(a: [f32; 4]) -> F4 {
            unsafe { F4(_mm_loadu_ps(a.as_ptr())) }
        }
        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            let mut a = [0.0; 4];
            unsafe { _mm_storeu_ps(a.as_mut_ptr(), self.0) };
            a
        }
        /// Lanes as integers converted to f32 (`i as f32`).
        #[inline(always)]
        pub fn from_i32(a: [i32; 4]) -> F4 {
            unsafe {
                F4(_mm_cvtepi32_ps(_mm_loadu_si128(
                    a.as_ptr() as *const __m128i
                )))
            }
        }
        /// `m ? a : b` per lane (`m` from a comparison).
        #[inline(always)]
        pub fn select(m: F4, a: F4, b: F4) -> F4 {
            unsafe { F4(_mm_or_ps(_mm_and_ps(m.0, a.0), _mm_andnot_ps(m.0, b.0))) }
        }
        #[inline(always)]
        pub fn and(self, b: F4) -> F4 {
            unsafe { F4(_mm_and_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn or(self, b: F4) -> F4 {
            unsafe { F4(_mm_or_ps(self.0, b.0)) }
        }
        /// Lane bits (bit l = lane l) of a comparison mask.
        #[inline(always)]
        pub fn bits(self) -> u8 {
            unsafe { _mm_movemask_ps(self.0) as u8 }
        }
        #[inline(always)]
        pub fn add(self, b: F4) -> F4 {
            unsafe { F4(_mm_add_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn sub(self, b: F4) -> F4 {
            unsafe { F4(_mm_sub_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn mul(self, b: F4) -> F4 {
            unsafe { F4(_mm_mul_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn div(self, b: F4) -> F4 {
            unsafe { F4(_mm_div_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn sqrt(self) -> F4 {
            unsafe { F4(_mm_sqrt_ps(self.0)) }
        }
        #[inline(always)]
        pub fn neg(self) -> F4 {
            unsafe { F4(_mm_xor_ps(self.0, _mm_set1_ps(-0.0))) }
        }
        #[inline(always)]
        pub fn abs(self) -> F4 {
            unsafe { F4(_mm_andnot_ps(_mm_set1_ps(-0.0), self.0)) }
        }
        #[inline(always)]
        pub fn gt(self, b: F4) -> F4 {
            unsafe { F4(_mm_cmpgt_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn ge(self, b: F4) -> F4 {
            unsafe { F4(_mm_cmpge_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn lt(self, b: F4) -> F4 {
            unsafe { F4(_mm_cmplt_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn le(self, b: F4) -> F4 {
            unsafe { F4(_mm_cmple_ps(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn is_nan(self) -> F4 {
            unsafe { F4(_mm_cmpunord_ps(self.0, self.0)) }
        }
        /// `a.min(b)` (Rust: a NaN operand yields the other one).
        #[inline(always)]
        pub fn min(self, b: F4) -> F4 {
            let m = unsafe { F4(_mm_min_ps(self.0, b.0)) };
            F4::select(b.is_nan(), self, m)
        }
        /// `a.max(b)` (Rust: a NaN operand yields the other one).
        #[inline(always)]
        pub fn max(self, b: F4) -> F4 {
            let m = unsafe { F4(_mm_max_ps(self.0, b.0)) };
            F4::select(b.is_nan(), self, m)
        }
        /// `a as i32` (truncating, saturating, NaN -> 0).
        #[inline(always)]
        pub fn to_i32(self) -> [i32; 4] {
            let a = self.to_array();
            a.map(|x| x as i32)
        }
        /// Truncation for lanes known to lie in i32 range (no NaN).
        #[inline(always)]
        pub fn trunc_in_range(self) -> [i32; 4] {
            let mut o = [0i32; 4];
            unsafe {
                _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, _mm_cvttps_epi32(self.0));
            }
            o
        }
        /// 4x4 transpose: rows <-> columns.
        #[inline(always)]
        pub fn transpose(r: [F4; 4]) -> [F4; 4] {
            unsafe {
                let t0 = _mm_unpacklo_ps(r[0].0, r[1].0);
                let t1 = _mm_unpacklo_ps(r[2].0, r[3].0);
                let t2 = _mm_unpackhi_ps(r[0].0, r[1].0);
                let t3 = _mm_unpackhi_ps(r[2].0, r[3].0);
                [
                    F4(_mm_movelh_ps(t0, t1)),
                    F4(_mm_movehl_ps(t1, t0)),
                    F4(_mm_movelh_ps(t2, t3)),
                    F4(_mm_movehl_ps(t3, t2)),
                ]
            }
        }
        /// Bit-pattern operations for float24 rounding.
        #[inline(always)]
        pub fn f24(self) -> F4 {
            unsafe {
                let b = _mm_castps_si128(self.0);
                let e = _mm_and_si128(_mm_srli_epi32(b, 23), _mm_set1_epi32(0xFF));
                let r = _mm_and_si128(b, _mm_set1_epi32(!0x7F));
                let inf = _mm_or_si128(
                    _mm_and_si128(b, _mm_set1_epi32(0x8000_0000u32 as i32)),
                    _mm_set1_epi32(0x7F80_0000),
                );
                let sel = |m: __m128i, a: __m128i, b: __m128i| {
                    _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b))
                };
                let r = sel(_mm_cmpgt_epi32(e, _mm_set1_epi32(127 + 63)), inf, r);
                let r = _mm_andnot_si128(_mm_cmplt_epi32(e, _mm_set1_epi32(127 - 62)), r);
                let r = sel(_mm_cmpeq_epi32(e, _mm_set1_epi32(0xFF)), b, r);
                F4(_mm_castsi128_ps(r))
            }
        }
        /// The NaN fix of the PICA multiply: lanes where `p` is NaN but
        /// neither operand is become 0.
        #[inline(always)]
        pub fn pmul(self, b: F4) -> F4 {
            unsafe {
                let p = _mm_mul_ps(self.0, b.0);
                let fix = _mm_and_ps(_mm_cmpunord_ps(p, p), _mm_cmpord_ps(self.0, b.0));
                F4(_mm_andnot_ps(fix, p))
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    #[derive(Clone, Copy)]
    pub struct F4(pub(super) [f32; 4]);

    fn m(b: bool) -> f32 {
        f32::from_bits(if b { u32::MAX } else { 0 })
    }

    impl F4 {
        fn zip(self, b: F4, f: impl Fn(f32, f32) -> f32) -> F4 {
            F4(std::array::from_fn(|l| f(self.0[l], b.0[l])))
        }
        fn map(self, f: impl Fn(f32) -> f32) -> F4 {
            F4(self.0.map(f))
        }
        pub fn splat(x: f32) -> F4 {
            F4([x; 4])
        }
        pub fn from_array(a: [f32; 4]) -> F4 {
            F4(a)
        }
        pub fn to_array(self) -> [f32; 4] {
            self.0
        }
        pub fn from_i32(a: [i32; 4]) -> F4 {
            F4(a.map(|x| x as f32))
        }
        pub fn select(mk: F4, a: F4, b: F4) -> F4 {
            F4(std::array::from_fn(|l| {
                if mk.0[l].to_bits() != 0 {
                    a.0[l]
                } else {
                    b.0[l]
                }
            }))
        }
        pub fn and(self, b: F4) -> F4 {
            self.zip(b, |x, y| f32::from_bits(x.to_bits() & y.to_bits()))
        }
        pub fn or(self, b: F4) -> F4 {
            self.zip(b, |x, y| f32::from_bits(x.to_bits() | y.to_bits()))
        }
        pub fn bits(self) -> u8 {
            (0..4).fold(0, |a, l| a | ((self.0[l].to_bits() >> 31) as u8) << l)
        }
        pub fn add(self, b: F4) -> F4 {
            self.zip(b, |x, y| x + y)
        }
        pub fn sub(self, b: F4) -> F4 {
            self.zip(b, |x, y| x - y)
        }
        pub fn mul(self, b: F4) -> F4 {
            self.zip(b, |x, y| x * y)
        }
        pub fn div(self, b: F4) -> F4 {
            self.zip(b, |x, y| x / y)
        }
        pub fn sqrt(self) -> F4 {
            self.map(f32::sqrt)
        }
        pub fn neg(self) -> F4 {
            self.map(|x| -x)
        }
        pub fn abs(self) -> F4 {
            self.map(f32::abs)
        }
        pub fn gt(self, b: F4) -> F4 {
            self.zip(b, |x, y| m(x > y))
        }
        pub fn ge(self, b: F4) -> F4 {
            self.zip(b, |x, y| m(x >= y))
        }
        pub fn lt(self, b: F4) -> F4 {
            self.zip(b, |x, y| m(x < y))
        }
        pub fn le(self, b: F4) -> F4 {
            self.zip(b, |x, y| m(x <= y))
        }
        pub fn is_nan(self) -> F4 {
            self.map(|x| m(x.is_nan()))
        }
        pub fn min(self, b: F4) -> F4 {
            self.zip(b, f32::min)
        }
        pub fn max(self, b: F4) -> F4 {
            self.zip(b, f32::max)
        }
        pub fn to_i32(self) -> [i32; 4] {
            self.0.map(|x| x as i32)
        }
        pub fn trunc_in_range(self) -> [i32; 4] {
            self.0.map(|x| x as i32)
        }
        pub fn transpose(r: [F4; 4]) -> [F4; 4] {
            std::array::from_fn(|c| F4(std::array::from_fn(|l| r[l].0[c])))
        }
        pub fn f24(self) -> F4 {
            self.map(super::super::num::f24_round)
        }
        pub fn pmul(self, b: F4) -> F4 {
            self.zip(b, super::super::shader::pmul)
        }
    }
}

pub use imp::F4;

impl F4 {
    /// A scalar function per lane.
    #[inline(always)]
    pub fn lanes(self, f: impl Fn(f32) -> f32) -> F4 {
        F4::from_array(self.to_array().map(f))
    }

    /// `x.clamp(lo, hi)` (NaN passes through).
    #[inline(always)]
    pub fn clamp(self, lo: f32, hi: f32) -> F4 {
        let (l, h) = (F4::splat(lo), F4::splat(hi));
        let x = F4::select(self.lt(l), l, self);
        F4::select(x.gt(h), h, x)
    }

    /// The shader `MAX`: `if a > b { a } else { b }`.
    #[inline(always)]
    pub fn pmax(self, b: F4) -> F4 {
        F4::select(self.gt(b), self, b)
    }

    /// The shader `MIN`: `if a < b { a } else { b }`.
    #[inline(always)]
    pub fn pmin(self, b: F4) -> F4 {
        F4::select(self.lt(b), self, b)
    }

    /// 1.0 where `(a >= b) == ge`, else 0.0.
    #[inline(always)]
    pub fn sge(self, b: F4, ge: bool) -> F4 {
        let m = self.ge(b);
        let one = F4::splat(1.0);
        if ge {
            F4::select(m, one, F4::splat(0.0))
        } else {
            F4::select(m, F4::splat(0.0), one)
        }
    }

    /// `if a == 0.0 { inf } else { 1.0 / a }`.
    #[inline(always)]
    pub fn rcp(self) -> F4 {
        let z = self.le(F4::splat(0.0)).and(self.ge(F4::splat(0.0)));
        F4::select(z, F4::splat(f32::INFINITY), F4::splat(1.0).div(self))
    }

    /// `if a == 0.0 { inf } else { 1.0 / a.sqrt() }`.
    #[inline(always)]
    pub fn rsq(self) -> F4 {
        let z = self.le(F4::splat(0.0)).and(self.ge(F4::splat(0.0)));
        F4::select(z, F4::splat(f32::INFINITY), F4::splat(1.0).div(self.sqrt()))
    }

    /// Lane bits of `a >= 0.0`.
    #[inline(always)]
    pub fn ge_zero(self) -> u8 {
        self.ge(F4::splat(0.0)).bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> Vec<f32> {
        let mut v = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-40,
            -3e38,
            255.999,
            127.9961,
        ];
        let mut s = 0x1234_5678u32;
        for _ in 0..400 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            v.push(f32::from_bits(s));
            v.push((s % 20000) as f32 / 100.0 - 100.0);
        }
        v
    }

    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn lanes_match_scalar_rust() {
        let v = samples();
        for w in v.windows(8) {
            let a = F4::from_array([w[0], w[1], w[2], w[3]]);
            let b = F4::from_array([w[4], w[5], w[6], w[7]]);
            let (x, y) = (a.to_array(), b.to_array());
            let check = |r: F4, f: &dyn Fn(f32, f32) -> f32, name: &str| {
                let r = r.to_array();
                for l in 0..4 {
                    let e = f(x[l], y[l]);
                    // min / max of +-0 may return either zero.
                    let zero_tie = x[l] == 0.0 && y[l] == 0.0 && (name == "min" || name == "max");
                    assert!(
                        same(r[l], e) || zero_tie,
                        "{name}({}, {}) = {} want {}",
                        x[l],
                        y[l],
                        r[l],
                        e
                    );
                }
            };
            check(a.add(b), &|p, q| p + q, "add");
            check(a.sub(b), &|p, q| p - q, "sub");
            check(a.mul(b), &|p, q| p * q, "mul");
            check(a.div(b), &|p, q| p / q, "div");
            check(a.sqrt(), &|p, _| p.sqrt(), "sqrt");
            check(a.abs(), &|p, _| p.abs(), "abs");
            check(a.neg(), &|p, _| -p, "neg");
            check(a.min(b), &|p, q| p.min(q), "min");
            check(a.max(b), &|p, q| p.max(q), "max");
            check(a.clamp(-1.0, 2.0), &|p, _| p.clamp(-1.0, 2.0), "clamp");
            check(a.f24(), &|p, _| crate::n3ds::gpu::num::f24_round(p), "f24");
            check(
                a.pmul(b),
                &|p, q| crate::n3ds::gpu::shader::pmul(p, q),
                "pmul",
            );
            check(a.pmax(b), &|p, q| if p > q { p } else { q }, "pmax");
            check(a.pmin(b), &|p, q| if p < q { p } else { q }, "pmin");
            check(
                a.rcp(),
                &|p, _| if p == 0.0 { f32::INFINITY } else { 1.0 / p },
                "rcp",
            );
            check(
                a.rsq(),
                &|p, _| {
                    if p == 0.0 {
                        f32::INFINITY
                    } else {
                        1.0 / p.sqrt()
                    }
                },
                "rsq",
            );
            check(
                a.sge(b, true),
                &|p, q| if p >= q { 1.0 } else { 0.0 },
                "sge",
            );
            check(
                a.sge(b, false),
                &|p, q| if p >= q { 0.0 } else { 1.0 },
                "slt",
            );
            assert_eq!(a.to_i32(), x.map(|p| p as i32));
        }
    }

    #[test]
    fn transpose_swaps_rows_and_columns() {
        let r = [0, 1, 2, 3].map(|i| F4::from_array([0, 1, 2, 3].map(|j| (i * 4 + j) as f32)));
        let t = F4::transpose(r);
        for i in 0..4 {
            assert_eq!(t[i].to_array(), [0, 1, 2, 3].map(|j| (j * 4 + i) as f32));
        }
    }
}
