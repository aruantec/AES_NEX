//! Host-arithmetic fast paths for the common case: normal operands (or
//! any operands outside flush-to-zero mode) and a normal result outside
//! the lowest binade. The host computes the round-to-nearest result; the
//! exact sign of the rounding error (error-free transforms for addition,
//! exact wide products for the rest) turns it into the result of any
//! FPSCR rounding mode and decides IXC. Anything else returns `None` and
//! goes through `soft`, which these paths must match bit for bit (the
//! tests compare them).
//!
//! A path returning `None` leaves the FPSCR untouched.

use super::soft::{F32, F64, FZ, Fmt, IXC, RM, RN, RP, rmode};
use std::cmp::Ordering;

/// Normal, and not in the lowest binade (where tininess could occur).
#[inline(always)]
fn ok(fmt: Fmt, v: u64) -> bool {
    let e = fmt.exp_field(v);
    e >= 2 && e < fmt.exp_max()
}

/// Exact (mantissa, exponent) of a finite non-zero encoding.
#[inline(always)]
fn parts(fmt: Fmt, v: u64) -> (u128, i32) {
    let ef = fmt.exp_field(v);
    let frac = v & fmt.frac_mask();
    let f = fmt.f as i32;
    if ef == 0 {
        (frac as u128, 1 - fmt.bias() - f)
    } else {
        ((frac | 1 << fmt.f) as u128, ef as i32 - fmt.bias() - f)
    }
}

/// cmp(p * 2^pe, m * 2^me) for non-zero p, m.
#[inline(always)]
fn cmp_scaled(p: u128, pe: i32, m: u128, me: i32) -> Ordering {
    if pe >= me {
        let d = (pe - me) as u32;
        if d >= p.leading_zeros() {
            return Ordering::Greater;
        }
        (p << d).cmp(&m)
    } else {
        let d = (me - pe) as u32;
        if d >= m.leading_zeros() {
            return Ordering::Less;
        }
        p.cmp(&(m << d))
    }
}

/// Turn the nearest result `r` into the FPSCR-mode result, given
/// cmp(|exact|, |r|).
#[inline(always)]
fn finish(fmt: Fmt, r: u64, mag: Ordering, fpscr: &mut u32) -> Option<u64> {
    if mag == Ordering::Equal {
        return Some(r);
    }
    let neg = r & fmt.sign_bit() != 0;
    let out = match rmode(*fpscr) {
        RN => r,
        RP => match (neg, mag) {
            (false, Ordering::Greater) => r + 1,
            (true, Ordering::Less) => r - 1,
            _ => r,
        },
        RM => match (neg, mag) {
            (true, Ordering::Greater) => r + 1,
            (false, Ordering::Less) => r - 1,
            _ => r,
        },
        _ => {
            if mag == Ordering::Less {
                r - 1
            } else {
                r
            }
        }
    };
    if !ok(fmt, out) {
        return None;
    }
    *fpscr |= IXC;
    Some(out)
}

/// Round-to-nearest with IXC already raised: the host result as is.
#[inline(always)]
fn nearest_sticky(fpscr: u32) -> bool {
    rmode(fpscr) == RN && fpscr & IXC != 0
}

#[inline(always)]
fn fz_denormal(fmt: Fmt, fpscr: u32, a: u64, b: u64) -> bool {
    fpscr & FZ != 0 && (fmt.is_denormal(a) || fmt.is_denormal(b))
}

pub(crate) fn add32(a: u32, b: u32, sub: bool, fpscr: &mut u32) -> Option<u32> {
    if fz_denormal(F32, *fpscr, a as u64, b as u64) {
        return None;
    }
    let x = f32::from_bits(a);
    let y = if sub {
        -f32::from_bits(b)
    } else {
        f32::from_bits(b)
    };
    let s = x + y;
    let r = s.to_bits() as u64;
    if !ok(F32, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r as u32);
    }
    let bb = s - x;
    let err = (x - (s - bb)) + (y - bb);
    let mag = if err == 0.0 {
        Ordering::Equal
    } else if (err > 0.0) == (s > 0.0) {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    finish(F32, r, mag, fpscr).map(|v| v as u32)
}

pub(crate) fn add64(a: u64, b: u64, sub: bool, fpscr: &mut u32) -> Option<u64> {
    if fz_denormal(F64, *fpscr, a, b) {
        return None;
    }
    let x = f64::from_bits(a);
    let y = if sub {
        -f64::from_bits(b)
    } else {
        f64::from_bits(b)
    };
    let s = x + y;
    let r = s.to_bits();
    if !ok(F64, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r);
    }
    let bb = s - x;
    let err = (x - (s - bb)) + (y - bb);
    let mag = if err == 0.0 {
        Ordering::Equal
    } else if (err > 0.0) == (s > 0.0) {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    finish(F64, r, mag, fpscr)
}

pub(crate) fn mul32(a: u32, b: u32, fpscr: &mut u32) -> Option<u32> {
    if fz_denormal(F32, *fpscr, a as u64, b as u64) {
        return None;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    let p = x * y;
    let r = p.to_bits() as u64;
    if !ok(F32, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r as u32);
    }
    let exact = (x as f64 * y as f64).abs();
    let mag = exact.partial_cmp(&(p as f64).abs())?;
    finish(F32, r, mag, fpscr).map(|v| v as u32)
}

pub(crate) fn mul64(a: u64, b: u64, fpscr: &mut u32) -> Option<u64> {
    if fz_denormal(F64, *fpscr, a, b) {
        return None;
    }
    let p = f64::from_bits(a) * f64::from_bits(b);
    let r = p.to_bits();
    if !ok(F64, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r);
    }
    let (ma, ea) = parts(F64, a);
    let (mb, eb) = parts(F64, b);
    let (mr, er) = parts(F64, r);
    let mag = cmp_scaled(ma * mb, ea + eb, mr, er);
    finish(F64, r, mag, fpscr)
}

pub(crate) fn div32(a: u32, b: u32, fpscr: &mut u32) -> Option<u32> {
    if fz_denormal(F32, *fpscr, a as u64, b as u64) {
        return None;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    let q = x / y;
    let r = q.to_bits() as u64;
    if !ok(F32, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r as u32);
    }
    // |exact| vs |q|  <=>  |x| vs |q * y| (the product is exact in f64).
    let qy = (q as f64 * y as f64).abs();
    let mag = (x as f64).abs().partial_cmp(&qy)?;
    finish(F32, r, mag, fpscr).map(|v| v as u32)
}

pub(crate) fn div64(a: u64, b: u64, fpscr: &mut u32) -> Option<u64> {
    if fz_denormal(F64, *fpscr, a, b) {
        return None;
    }
    let q = f64::from_bits(a) / f64::from_bits(b);
    let r = q.to_bits();
    if !ok(F64, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r);
    }
    let (ma, ea) = parts(F64, a);
    let (mb, eb) = parts(F64, b);
    let (mq, eq) = parts(F64, r);
    let mag = cmp_scaled(ma, ea, mq * mb, eq + eb);
    finish(F64, r, mag, fpscr)
}

pub(crate) fn sqrt32(a: u32, fpscr: &mut u32) -> Option<u32> {
    if fz_denormal(F32, *fpscr, a as u64, 0) {
        return None;
    }
    let x = f32::from_bits(a);
    let s = x.sqrt();
    let r = s.to_bits() as u64;
    if !ok(F32, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r as u32);
    }
    let sq = s as f64 * s as f64;
    let mag = (x as f64).partial_cmp(&sq)?;
    finish(F32, r, mag, fpscr).map(|v| v as u32)
}

pub(crate) fn sqrt64(a: u64, fpscr: &mut u32) -> Option<u64> {
    if fz_denormal(F64, *fpscr, a, 0) {
        return None;
    }
    let s = f64::from_bits(a).sqrt();
    let r = s.to_bits();
    if !ok(F64, r) {
        return None;
    }
    if nearest_sticky(*fpscr) {
        return Some(r);
    }
    let (ma, ea) = parts(F64, a);
    let (mr, er) = parts(F64, r);
    let mag = cmp_scaled(ma, ea, mr * mr, 2 * er);
    finish(F64, r, mag, fpscr)
}
