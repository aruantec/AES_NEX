//! Eight 16-bit lanes as one value: SSE2 on x86-64 (always available
//! there), plain arrays elsewhere. Only what the vector unit needs.
//!
//! Masks are lanes of all ones / all zeros. Lane `i` of a `V` is element
//! `i` of the `[u16; 8]` it was loaded from.

pub type Lanes = [u16; 8];

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::Lanes;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct V(__m128i);

    // SAFETY (whole module): SSE2 is part of the x86-64 baseline, and
    // the loads/stores go through `[u16; 8]` references of exactly 16 bytes.

    #[inline(always)]
    pub fn ld(a: &Lanes) -> V {
        unsafe { V(_mm_loadu_si128(a.as_ptr() as *const __m128i)) }
    }
    #[inline(always)]
    pub fn st(v: V) -> Lanes {
        let mut out = [0u16; 8];
        unsafe { _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, v.0) };
        out
    }
    #[inline(always)]
    pub fn splat(x: u16) -> V {
        unsafe { V(_mm_set1_epi16(x as i16)) }
    }
    #[inline(always)]
    pub fn zero() -> V {
        unsafe { V(_mm_setzero_si128()) }
    }
    #[inline(always)]
    pub fn add(a: V, b: V) -> V {
        unsafe { V(_mm_add_epi16(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn sub(a: V, b: V) -> V {
        unsafe { V(_mm_sub_epi16(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn subs(a: V, b: V) -> V {
        unsafe { V(_mm_subs_epi16(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn and(a: V, b: V) -> V {
        unsafe { V(_mm_and_si128(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn or(a: V, b: V) -> V {
        unsafe { V(_mm_or_si128(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn xor(a: V, b: V) -> V {
        unsafe { V(_mm_xor_si128(a.0, b.0)) }
    }
    /// `!a & b`
    #[inline(always)]
    pub fn andn(a: V, b: V) -> V {
        unsafe { V(_mm_andnot_si128(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn eq(a: V, b: V) -> V {
        unsafe { V(_mm_cmpeq_epi16(a.0, b.0)) }
    }
    /// Signed `a > b`.
    #[inline(always)]
    pub fn gt(a: V, b: V) -> V {
        unsafe { V(_mm_cmpgt_epi16(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn mullo(a: V, b: V) -> V {
        unsafe { V(_mm_mullo_epi16(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn mulhi(a: V, b: V) -> V {
        unsafe { V(_mm_mulhi_epi16(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn mulhiu(a: V, b: V) -> V {
        unsafe { V(_mm_mulhi_epu16(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn sra15(a: V) -> V {
        unsafe { V(_mm_srai_epi16::<15>(a.0)) }
    }
    #[inline(always)]
    pub fn srl15(a: V) -> V {
        unsafe { V(_mm_srli_epi16::<15>(a.0)) }
    }
    #[inline(always)]
    pub fn shl1(a: V) -> V {
        unsafe { V(_mm_slli_epi16::<1>(a.0)) }
    }

    /// Per lane: clamp the signed 32-bit value `hi:lo` to 16 bits.
    #[inline(always)]
    pub fn pack_sat(lo: V, hi: V) -> V {
        unsafe {
            let a = _mm_unpacklo_epi16(lo.0, hi.0);
            let b = _mm_unpackhi_epi16(lo.0, hi.0);
            V(_mm_packs_epi32(a, b))
        }
    }

    /// Per lane: clamp `(hi:lo) >> 1` (signed) to 16 bits.
    #[inline(always)]
    pub fn pack_sat_shr1(lo: V, hi: V) -> V {
        unsafe {
            let a = _mm_srai_epi32::<1>(_mm_unpacklo_epi16(lo.0, hi.0));
            let b = _mm_srai_epi32::<1>(_mm_unpackhi_epi16(lo.0, hi.0));
            V(_mm_packs_epi32(a, b))
        }
    }

    /// Per lane: clamp `a + b + c` (signed; `c` is 0 or 1) to 16 bits.
    #[inline(always)]
    pub fn add3_sat(a: V, b: V, c: V) -> V {
        unsafe {
            let (sa, sb) = (_mm_srai_epi16::<15>(a.0), _mm_srai_epi16::<15>(b.0));
            let z = _mm_setzero_si128();
            let lo = _mm_add_epi32(
                _mm_add_epi32(_mm_unpacklo_epi16(a.0, sa), _mm_unpacklo_epi16(b.0, sb)),
                _mm_unpacklo_epi16(c.0, z),
            );
            let hi = _mm_add_epi32(
                _mm_add_epi32(_mm_unpackhi_epi16(a.0, sa), _mm_unpackhi_epi16(b.0, sb)),
                _mm_unpackhi_epi16(c.0, z),
            );
            V(_mm_packs_epi32(lo, hi))
        }
    }

    /// Per lane: clamp `a - b - c` (signed; `c` is 0 or 1) to 16 bits.
    #[inline(always)]
    pub fn sub3_sat(a: V, b: V, c: V) -> V {
        unsafe {
            let (sa, sb) = (_mm_srai_epi16::<15>(a.0), _mm_srai_epi16::<15>(b.0));
            let z = _mm_setzero_si128();
            let lo = _mm_sub_epi32(
                _mm_sub_epi32(_mm_unpacklo_epi16(a.0, sa), _mm_unpacklo_epi16(b.0, sb)),
                _mm_unpacklo_epi16(c.0, z),
            );
            let hi = _mm_sub_epi32(
                _mm_sub_epi32(_mm_unpackhi_epi16(a.0, sa), _mm_unpackhi_epi16(b.0, sb)),
                _mm_unpackhi_epi16(c.0, z),
            );
            V(_mm_packs_epi32(lo, hi))
        }
    }

    /// Element (broadcast) modifier `e`.
    #[inline(always)]
    pub fn select(v: V, e: u32) -> V {
        unsafe {
            let x = v.0;
            V(match e & 15 {
                0 | 1 => x,
                2 => _mm_shufflehi_epi16::<0xA0>(_mm_shufflelo_epi16::<0xA0>(x)),
                3 => _mm_shufflehi_epi16::<0xF5>(_mm_shufflelo_epi16::<0xF5>(x)),
                4 => _mm_shufflehi_epi16::<0x00>(_mm_shufflelo_epi16::<0x00>(x)),
                5 => _mm_shufflehi_epi16::<0x55>(_mm_shufflelo_epi16::<0x55>(x)),
                6 => _mm_shufflehi_epi16::<0xAA>(_mm_shufflelo_epi16::<0xAA>(x)),
                7 => _mm_shufflehi_epi16::<0xFF>(_mm_shufflelo_epi16::<0xFF>(x)),
                8 => _mm_shuffle_epi32::<0x00>(_mm_shufflelo_epi16::<0x00>(x)),
                9 => _mm_shuffle_epi32::<0x00>(_mm_shufflelo_epi16::<0x55>(x)),
                10 => _mm_shuffle_epi32::<0x00>(_mm_shufflelo_epi16::<0xAA>(x)),
                11 => _mm_shuffle_epi32::<0x00>(_mm_shufflelo_epi16::<0xFF>(x)),
                12 => _mm_shuffle_epi32::<0xAA>(_mm_shufflehi_epi16::<0x00>(x)),
                13 => _mm_shuffle_epi32::<0xAA>(_mm_shufflehi_epi16::<0x55>(x)),
                14 => _mm_shuffle_epi32::<0xAA>(_mm_shufflehi_epi16::<0xAA>(x)),
                _ => _mm_shuffle_epi32::<0xAA>(_mm_shufflehi_epi16::<0xFF>(x)),
            })
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    use super::Lanes;

    #[derive(Clone, Copy)]
    pub struct V(Lanes);

    #[inline(always)]
    fn map(a: V, f: impl Fn(u16) -> u16) -> V {
        let mut o = [0u16; 8];
        for i in 0..8 {
            o[i] = f(a.0[i]);
        }
        V(o)
    }
    #[inline(always)]
    fn map2(a: V, b: V, f: impl Fn(u16, u16) -> u16) -> V {
        let mut o = [0u16; 8];
        for i in 0..8 {
            o[i] = f(a.0[i], b.0[i]);
        }
        V(o)
    }
    #[inline(always)]
    fn sat(x: i32) -> u16 {
        x.clamp(-32768, 32767) as i16 as u16
    }
    #[inline(always)]
    fn mask(b: bool) -> u16 {
        if b { 0xFFFF } else { 0 }
    }

    pub fn ld(a: &Lanes) -> V {
        V(*a)
    }
    pub fn st(v: V) -> Lanes {
        v.0
    }
    pub fn splat(x: u16) -> V {
        V([x; 8])
    }
    pub fn zero() -> V {
        V([0; 8])
    }
    pub fn add(a: V, b: V) -> V {
        map2(a, b, |x, y| x.wrapping_add(y))
    }
    pub fn sub(a: V, b: V) -> V {
        map2(a, b, |x, y| x.wrapping_sub(y))
    }
    pub fn subs(a: V, b: V) -> V {
        map2(a, b, |x, y| sat(x as i16 as i32 - y as i16 as i32))
    }
    pub fn and(a: V, b: V) -> V {
        map2(a, b, |x, y| x & y)
    }
    pub fn or(a: V, b: V) -> V {
        map2(a, b, |x, y| x | y)
    }
    pub fn xor(a: V, b: V) -> V {
        map2(a, b, |x, y| x ^ y)
    }
    pub fn andn(a: V, b: V) -> V {
        map2(a, b, |x, y| !x & y)
    }
    pub fn eq(a: V, b: V) -> V {
        map2(a, b, |x, y| mask(x == y))
    }
    pub fn gt(a: V, b: V) -> V {
        map2(a, b, |x, y| mask((x as i16) > (y as i16)))
    }
    pub fn mullo(a: V, b: V) -> V {
        map2(a, b, |x, y| x.wrapping_mul(y))
    }
    pub fn mulhi(a: V, b: V) -> V {
        map2(a, b, |x, y| {
            ((x as i16 as i32 * y as i16 as i32) >> 16) as u16
        })
    }
    pub fn mulhiu(a: V, b: V) -> V {
        map2(a, b, |x, y| ((x as u32 * y as u32) >> 16) as u16)
    }
    pub fn sra15(a: V) -> V {
        map(a, |x| ((x as i16) >> 15) as u16)
    }
    pub fn srl15(a: V) -> V {
        map(a, |x| x >> 15)
    }
    pub fn shl1(a: V) -> V {
        map(a, |x| x << 1)
    }
    pub fn pack_sat(lo: V, hi: V) -> V {
        map2(lo, hi, |l, h| sat((((h as u32) << 16) | l as u32) as i32))
    }
    pub fn pack_sat_shr1(lo: V, hi: V) -> V {
        map2(lo, hi, |l, h| {
            sat(((((h as u32) << 16) | l as u32) as i32) >> 1)
        })
    }
    pub fn add3_sat(a: V, b: V, c: V) -> V {
        let mut o = [0u16; 8];
        for i in 0..8 {
            o[i] = sat(a.0[i] as i16 as i32 + b.0[i] as i16 as i32 + c.0[i] as i32);
        }
        V(o)
    }
    pub fn sub3_sat(a: V, b: V, c: V) -> V {
        let mut o = [0u16; 8];
        for i in 0..8 {
            o[i] = sat(a.0[i] as i16 as i32 - b.0[i] as i16 as i32 - c.0[i] as i32);
        }
        V(o)
    }
    pub fn select(v: V, e: u32) -> V {
        let e = (e & 15) as usize;
        let mut o = [0u16; 8];
        for i in 0..8 {
            let l = match e {
                0 | 1 => i,
                2 | 3 => (i & !1) | (e & 1),
                4..=7 => (i & !3) | (e & 3),
                _ => e & 7,
            };
            o[i] = v.0[l];
        }
        V(o)
    }
}

pub use imp::*;

/// `m ? a : b` per lane (m is a mask).
#[inline(always)]
pub fn blend(m: V, a: V, b: V) -> V {
    or(and(m, a), andn(m, b))
}

#[inline(always)]
pub fn not(a: V) -> V {
    xor(a, splat(0xFFFF))
}

/// Unsigned `a < b`.
#[inline(always)]
pub fn ltu(a: V, b: V) -> V {
    let k = splat(0x8000);
    gt(xor(b, k), xor(a, k))
}
