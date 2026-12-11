//! Reference floating-point arithmetic following the architecture's
//! IEEE 754 model: operands unpacked to exact (mantissa, exponent)
//! pairs, results rounded once by `round` under the FPSCR's rounding
//! mode, flush-to-zero and default-NaN settings. Every cumulative flag
//! is raised here. Values travel as raw bit patterns in a `u64` with a
//! `Fmt` describing the format.

use std::cmp::Ordering;

pub(crate) const IOC: u32 = 1 << 0;
pub(crate) const DZC: u32 = 1 << 1;
pub(crate) const OFC: u32 = 1 << 2;
pub(crate) const UFC: u32 = 1 << 3;
pub(crate) const IXC: u32 = 1 << 4;
pub(crate) const IDC: u32 = 1 << 7;
pub(crate) const FZ: u32 = 1 << 24;
pub(crate) const DN: u32 = 1 << 25;

/// Rounding modes (FPSCR.RMode).
pub(crate) const RN: u32 = 0;
pub(crate) const RP: u32 = 1;
pub(crate) const RM: u32 = 2;
pub(crate) const RZ: u32 = 3;

#[inline(always)]
pub(crate) fn rmode(fpscr: u32) -> u32 {
    (fpscr >> 22) & 3
}

/// A binary floating-point format: exponent and fraction widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fmt {
    pub e: u32,
    pub f: u32,
}

pub(crate) const F32: Fmt = Fmt { e: 8, f: 23 };
pub(crate) const F64: Fmt = Fmt { e: 11, f: 52 };

impl Fmt {
    #[inline(always)]
    pub fn bias(self) -> i32 {
        (1 << (self.e - 1)) - 1
    }
    #[inline(always)]
    pub fn exp_max(self) -> u64 {
        (1 << self.e) - 1
    }
    #[inline(always)]
    pub fn sign_bit(self) -> u64 {
        1 << (self.e + self.f)
    }
    #[inline(always)]
    pub fn frac_mask(self) -> u64 {
        (1 << self.f) - 1
    }
    #[inline(always)]
    pub fn quiet_bit(self) -> u64 {
        1 << (self.f - 1)
    }
    #[inline(always)]
    pub fn exp_field(self, v: u64) -> u64 {
        (v >> self.f) & self.exp_max()
    }
    pub fn zero(self, sign: bool) -> u64 {
        if sign { self.sign_bit() } else { 0 }
    }
    pub fn inf(self, sign: bool) -> u64 {
        self.zero(sign) | self.exp_max() << self.f
    }
    pub fn max_normal(self, sign: bool) -> u64 {
        self.zero(sign) | (self.exp_max() - 1) << self.f | self.frac_mask()
    }
    pub fn default_nan(self) -> u64 {
        self.exp_max() << self.f | self.quiet_bit()
    }
    #[cfg(test)]
    pub fn is_nan(self, v: u64) -> bool {
        self.exp_field(v) == self.exp_max() && v & self.frac_mask() != 0
    }
    /// Denormal (subnormal, non-zero) encoding.
    #[inline(always)]
    pub fn is_denormal(self, v: u64) -> bool {
        self.exp_field(v) == 0 && v & self.frac_mask() != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Zero,
    Num,
    Inf,
    QNan,
    SNan,
}

/// An unpacked operand: value = (-1)^sign * mant * 2^exp for `Num`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Unpacked {
    pub class: Class,
    pub sign: bool,
    pub exp: i32,
    pub mant: u64,
}

impl Unpacked {
    fn is_nan(&self) -> bool {
        matches!(self.class, Class::QNan | Class::SNan)
    }
}

/// FPUnpack: classify, flushing denormal inputs when FZ (raising IDC).
pub(crate) fn unpack(fmt: Fmt, v: u64, fpscr: &mut u32) -> Unpacked {
    let sign = v & fmt.sign_bit() != 0;
    let ef = fmt.exp_field(v);
    let frac = v & fmt.frac_mask();
    let bias = fmt.bias();
    let f = fmt.f as i32;
    let (class, exp, mant) = if ef == 0 {
        if frac == 0 {
            (Class::Zero, 0, 0)
        } else if *fpscr & FZ != 0 {
            *fpscr |= IDC;
            (Class::Zero, 0, 0)
        } else {
            (Class::Num, 1 - bias - f, frac)
        }
    } else if ef == fmt.exp_max() {
        if frac == 0 {
            (Class::Inf, 0, 0)
        } else if frac & fmt.quiet_bit() != 0 {
            (Class::QNan, 0, 0)
        } else {
            (Class::SNan, 0, 0)
        }
    } else {
        (Class::Num, ef as i32 - bias - f, frac | 1 << fmt.f)
    };
    Unpacked {
        class,
        sign,
        exp,
        mant,
    }
}

/// FPProcessNaN: quiet a NaN operand (IOC for a signalling one); the
/// default NaN in DN mode.
fn process_nan(fmt: Fmt, u: &Unpacked, v: u64, fpscr: &mut u32) -> u64 {
    if u.class == Class::SNan {
        *fpscr |= IOC;
    }
    if *fpscr & DN != 0 {
        fmt.default_nan()
    } else {
        v | fmt.quiet_bit()
    }
}

/// FPProcessNaNs: signalling NaNs first, then quiet, operand order.
fn process_nans(
    fmt: Fmt,
    ua: &Unpacked,
    a: u64,
    ub: &Unpacked,
    b: u64,
    fpscr: &mut u32,
) -> Option<u64> {
    if ua.class == Class::SNan {
        Some(process_nan(fmt, ua, a, fpscr))
    } else if ub.class == Class::SNan {
        Some(process_nan(fmt, ub, b, fpscr))
    } else if ua.class == Class::QNan {
        Some(process_nan(fmt, ua, a, fpscr))
    } else if ub.class == Class::QNan {
        Some(process_nan(fmt, ub, b, fpscr))
    } else {
        None
    }
}

fn invalid(fmt: Fmt, fpscr: &mut u32) -> u64 {
    *fpscr |= IOC;
    fmt.default_nan()
}

/// FPRound: round (-1)^sign * mant * 2^exp (mant != 0; when it carries
/// a sticky bit in bit 0 it must have at least f + 3 significant bits).
pub(crate) fn round(fmt: Fmt, fpscr: &mut u32, sign: bool, exp: i32, mant: u128) -> u64 {
    debug_assert!(mant != 0);
    let msb = 127 - mant.leading_zeros() as i32;
    let e_top = exp + msb;
    let emin = 1 - fmt.bias();
    let f = fmt.f as i32;
    if *fpscr & FZ != 0 && e_top < emin {
        *fpscr |= UFC;
        return fmt.zero(sign);
    }
    let (shift, mut biased): (i32, i64) = if e_top >= emin {
        (msb - f, (e_top + fmt.bias()) as i64)
    } else {
        ((emin - f) - exp, 0)
    };
    // int_mant = mant / 2^shift; class: 0 exact, 1 below half, 2 half,
    // 3 above half.
    let (mut int_mant, class): (u64, u8) = if shift <= 0 {
        ((mant << (-shift) as u32) as u64, 0)
    } else if shift > 128 {
        (0, 1)
    } else if shift == 128 {
        let half = 1u128 << 127;
        (
            0,
            match mant.cmp(&half) {
                Ordering::Less => 1,
                Ordering::Equal => 2,
                Ordering::Greater => 3,
            },
        )
    } else {
        let s = shift as u32;
        let int = (mant >> s) as u64;
        let rem = mant & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        let class = if rem == 0 {
            0
        } else {
            match rem.cmp(&half) {
                Ordering::Less => 1,
                Ordering::Equal => 2,
                Ordering::Greater => 3,
            }
        };
        (int, class)
    };
    let inexact = class != 0;
    if biased == 0 && inexact {
        *fpscr |= UFC;
    }
    let mode = rmode(*fpscr);
    let round_up = match mode {
        RN => class == 3 || (class == 2 && int_mant & 1 != 0),
        RP => inexact && !sign,
        RM => inexact && sign,
        _ => false,
    };
    let overflow_to_inf = match mode {
        RN => true,
        RP => !sign,
        RM => sign,
        _ => false,
    };
    if round_up {
        int_mant += 1;
        if biased == 0 && int_mant == 1 << fmt.f {
            biased = 1;
        }
        if int_mant == 1 << (fmt.f + 1) {
            biased += 1;
            int_mant >>= 1;
        }
    }
    if biased >= fmt.exp_max() as i64 {
        *fpscr |= OFC | IXC;
        return if overflow_to_inf {
            fmt.inf(sign)
        } else {
            fmt.max_normal(sign)
        };
    }
    if inexact {
        *fpscr |= IXC;
    }
    fmt.zero(sign) | (biased as u64) << fmt.f | (int_mant & fmt.frac_mask())
}

/// Right shift with the lost bits ORed into bit 0.
#[inline]
fn shr_sticky(v: u128, s: u32) -> u128 {
    if s == 0 {
        v
    } else if s >= 127 {
        (v != 0) as u128
    } else {
        (v >> s) | ((v & ((1u128 << s) - 1)) != 0) as u128
    }
}

/// FPAdd, or FPSub when `sub` (op2's sign flipped after NaN handling).
pub(crate) fn add(fmt: Fmt, a: u64, b: u64, sub: bool, fpscr: &mut u32) -> u64 {
    let ua = unpack(fmt, a, fpscr);
    let mut ub = unpack(fmt, b, fpscr);
    if let Some(n) = process_nans(fmt, &ua, a, &ub, b, fpscr) {
        return n;
    }
    if sub {
        ub.sign = !ub.sign;
    }
    let inf_a = ua.class == Class::Inf;
    let inf_b = ub.class == Class::Inf;
    if inf_a && inf_b && ua.sign != ub.sign {
        return invalid(fmt, fpscr);
    }
    if inf_a {
        return fmt.inf(ua.sign);
    }
    if inf_b {
        return fmt.inf(ub.sign);
    }
    let zero_a = ua.class == Class::Zero;
    let zero_b = ub.class == Class::Zero;
    if zero_a && zero_b {
        let sign = if ua.sign == ub.sign {
            ua.sign
        } else {
            rmode(*fpscr) == RM
        };
        return fmt.zero(sign);
    }
    if zero_a {
        return round(fmt, fpscr, ub.sign, ub.exp, ub.mant as u128);
    }
    if zero_b {
        return round(fmt, fpscr, ua.sign, ua.exp, ua.mant as u128);
    }
    let (mut ea, mut eb) = (ua.exp - 64, ub.exp - 64);
    let (mut ma, mut mb) = ((ua.mant as u128) << 64, (ub.mant as u128) << 64);
    if ea > eb {
        mb = shr_sticky(mb, (ea - eb) as u32);
        eb = ea;
    } else if eb > ea {
        ma = shr_sticky(ma, (eb - ea) as u32);
        ea = eb;
    }
    let _ = eb;
    let (sign, m) = if ua.sign == ub.sign {
        (ua.sign, ma + mb)
    } else if ma >= mb {
        (ua.sign, ma - mb)
    } else {
        (ub.sign, mb - ma)
    };
    if m == 0 {
        return fmt.zero(rmode(*fpscr) == RM);
    }
    round(fmt, fpscr, sign, ea, m)
}

pub(crate) fn mul(fmt: Fmt, a: u64, b: u64, fpscr: &mut u32) -> u64 {
    let ua = unpack(fmt, a, fpscr);
    let ub = unpack(fmt, b, fpscr);
    if let Some(n) = process_nans(fmt, &ua, a, &ub, b, fpscr) {
        return n;
    }
    let sign = ua.sign != ub.sign;
    let (za, zb) = (ua.class == Class::Zero, ub.class == Class::Zero);
    let (ia, ib) = (ua.class == Class::Inf, ub.class == Class::Inf);
    if (ia && zb) || (za && ib) {
        return invalid(fmt, fpscr);
    }
    if ia || ib {
        return fmt.inf(sign);
    }
    if za || zb {
        return fmt.zero(sign);
    }
    round(
        fmt,
        fpscr,
        sign,
        ua.exp + ub.exp,
        ua.mant as u128 * ub.mant as u128,
    )
}

pub(crate) fn div(fmt: Fmt, a: u64, b: u64, fpscr: &mut u32) -> u64 {
    let ua = unpack(fmt, a, fpscr);
    let ub = unpack(fmt, b, fpscr);
    if let Some(n) = process_nans(fmt, &ua, a, &ub, b, fpscr) {
        return n;
    }
    let sign = ua.sign != ub.sign;
    let (za, zb) = (ua.class == Class::Zero, ub.class == Class::Zero);
    let (ia, ib) = (ua.class == Class::Inf, ub.class == Class::Inf);
    if (ia && ib) || (za && zb) {
        return invalid(fmt, fpscr);
    }
    if ia || zb {
        if !ia {
            *fpscr |= DZC;
        }
        return fmt.inf(sign);
    }
    if za || ib {
        return fmt.zero(sign);
    }
    let sa = ua.mant.leading_zeros();
    let sb = ub.mant.leading_zeros();
    let na = (ua.mant << sa) as u128;
    let nb = (ub.mant << sb) as u128;
    let num = na << 64;
    let q = num / nb;
    let rem = num % nb;
    let m = q << 1 | (rem != 0) as u128;
    let exp = (ua.exp - sa as i32) - (ub.exp - sb as i32) - 64 - 1;
    round(fmt, fpscr, sign, exp, m)
}

/// Integer square root (floor).
fn isqrt(v: u128) -> u128 {
    if v == 0 {
        return 0;
    }
    let mut r = (v as f64).sqrt() as u128;
    if r == 0 {
        r = 1;
    }
    // Newton steps from the estimate, then exact correction.
    for _ in 0..3 {
        r = (r + v / r) >> 1;
    }
    while r * r > v {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= v {
        r += 1;
    }
    r
}

pub(crate) fn sqrt(fmt: Fmt, a: u64, fpscr: &mut u32) -> u64 {
    let ua = unpack(fmt, a, fpscr);
    if ua.is_nan() {
        return process_nan(fmt, &ua, a, fpscr);
    }
    match ua.class {
        Class::Zero => return fmt.zero(ua.sign),
        Class::Inf if !ua.sign => return fmt.inf(false),
        _ => {}
    }
    if ua.sign {
        return invalid(fmt, fpscr);
    }
    let msb = 63 - ua.mant.leading_zeros() as i32;
    let mut s = 120 - msb;
    if (ua.exp - s) & 1 != 0 {
        s += 1;
    }
    let big = (ua.mant as u128) << s as u32;
    let e = ua.exp - s;
    let root = isqrt(big);
    let rem = big - root * root;
    let m = root << 1 | (rem != 0) as u128;
    round(fmt, fpscr, false, e / 2 - 1, m)
}

/// FPCompare: NZCV (equal 0110, less 1000, greater 0010, unordered
/// 0011). `quiet_nan_exc` (VCMPE) raises IOC for quiet NaNs too.
pub(crate) fn compare(fmt: Fmt, a: u64, b: u64, quiet_nan_exc: bool, fpscr: &mut u32) -> u32 {
    let ua = unpack(fmt, a, fpscr);
    let ub = unpack(fmt, b, fpscr);
    if ua.is_nan() || ub.is_nan() {
        if ua.class == Class::SNan || ub.class == Class::SNan || quiet_nan_exc {
            *fpscr |= IOC;
        }
        return 0b0011;
    }
    let key = |u: &Unpacked, v: u64| -> i128 {
        if u.class == Class::Zero {
            0
        } else {
            let mag = (v & !fmt.sign_bit()) as i128;
            if u.sign { -mag } else { mag }
        }
    };
    match key(&ua, a).cmp(&key(&ub, b)) {
        Ordering::Equal => 0b0110,
        Ordering::Less => 0b1000,
        Ordering::Greater => 0b0010,
    }
}

/// FPConvert between formats.
pub(crate) fn convert(from: Fmt, to: Fmt, a: u64, fpscr: &mut u32) -> u64 {
    let ua = unpack(from, a, fpscr);
    match ua.class {
        Class::QNan | Class::SNan => {
            if ua.class == Class::SNan {
                *fpscr |= IOC;
            }
            if *fpscr & DN != 0 {
                return to.default_nan();
            }
            let frac = (a | from.quiet_bit()) & from.frac_mask();
            let frac = if to.f >= from.f {
                frac << (to.f - from.f)
            } else {
                frac >> (from.f - to.f)
            };
            to.inf(ua.sign) | frac | to.quiet_bit()
        }
        Class::Inf => to.inf(ua.sign),
        Class::Zero => to.zero(ua.sign),
        Class::Num => round(to, fpscr, ua.sign, ua.exp, ua.mant as u128),
    }
}

/// FPToFixed with zero fraction bits: to a 32-bit integer, saturating
/// (IOC) and rounding with `mode`.
pub(crate) fn to_int(fmt: Fmt, a: u64, signed: bool, mode: u32, fpscr: &mut u32) -> u32 {
    let ua = unpack(fmt, a, fpscr);
    let (lo, hi): (i64, i64) = if signed {
        (i32::MIN as i64, i32::MAX as i64)
    } else {
        (0, u32::MAX as i64)
    };
    let (v, inexact): (i64, bool) = match ua.class {
        Class::QNan | Class::SNan => {
            *fpscr |= IOC;
            return 0;
        }
        Class::Inf => (if ua.sign { i64::MIN } else { i64::MAX }, false),
        Class::Zero => (0, false),
        Class::Num => {
            let (int, class): (u64, u8) = if ua.exp >= 0 {
                if ua.exp > 40 {
                    (u64::MAX >> 1, 0)
                } else {
                    let wide = (ua.mant as u128) << ua.exp as u32;
                    (wide.min((u64::MAX >> 2) as u128) as u64, 0)
                }
            } else {
                let s = (-ua.exp) as u32;
                if s > 64 {
                    (0, 1)
                } else {
                    let m = ua.mant as u128;
                    let int = (m >> s) as u64;
                    let rem = m & ((1u128 << s) - 1);
                    let half = 1u128 << (s - 1);
                    let class = if rem == 0 {
                        0
                    } else {
                        match rem.cmp(&half) {
                            Ordering::Less => 1,
                            Ordering::Equal => 2,
                            Ordering::Greater => 3,
                        }
                    };
                    (int, class)
                }
            };
            let inexact = class != 0;
            let up = match mode {
                RN => class == 3 || (class == 2 && int & 1 != 0),
                RP => inexact && !ua.sign,
                RM => inexact && ua.sign,
                _ => false,
            };
            let mag = (int.min(u64::MAX >> 2) + up as u64) as i64;
            (if ua.sign { -mag } else { mag }, inexact)
        }
    };
    if v < lo || v > hi {
        *fpscr |= IOC;
        return v.clamp(lo, hi) as u32;
    }
    if inexact {
        *fpscr |= IXC;
    }
    v as u32
}

/// FixedToFP: a 32-bit integer to `fmt`, rounded per FPSCR.
pub(crate) fn from_int(fmt: Fmt, v: u32, signed: bool, fpscr: &mut u32) -> u64 {
    let (sign, mag) = if signed && (v as i32) < 0 {
        (true, (v as i32 as i64).unsigned_abs())
    } else {
        (false, v as u64)
    };
    if mag == 0 {
        return 0;
    }
    round(fmt, fpscr, sign, 0, mag as u128)
}
