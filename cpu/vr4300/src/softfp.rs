//! IEEE-754 single/double arithmetic with the VR4300 FPU's rounding,
//! status flags and exception rules.
//!
//! Every operation returns `Option<u64>`: `None` means the hardware
//! raises an Unimplemented Operation (the E cause bit, which can never
//! be masked). Other conditions are ORed into `cause` (the low five
//! bits use the FCR31 cause/flag/enable order: I U O Z V).
//!
//! Rounding is exact in all four modes without touching the host's
//! floating-point environment:
//! - single-precision add/mul/div/sqrt run on host doubles, whose
//!   53-bit result is either exact (mul, and add when the two-sum error
//!   term is zero) or provably never lands on a single-precision value
//!   or rounding midpoint (div, sqrt: 53 >= 2*24 + 2); the error term of
//!   an inexact add gives the direction of the true value;
//! - double-precision mul/div/sqrt are computed on wide integers with a
//!   sticky bit; add uses the host sum plus its exact two-sum error.
//!
//! The FPU never produces a denormal: a tiny result either raises E or,
//! with FS set and the underflow/inexact enables clear, is flushed.

pub const FI: u32 = 1;
pub const FU: u32 = 2;
pub const FO: u32 = 4;
pub const FZ: u32 = 8;
pub const FV: u32 = 16;
pub const FE: u32 = 32;

/// The parts of FCR31 that steer an operation.
#[derive(Clone, Copy, Debug)]
pub struct Env {
    /// Rounding mode: 0 nearest-even, 1 toward zero, 2 toward +inf,
    /// 3 toward -inf.
    pub rm: u32,
    /// Flush tiny results (FS).
    pub fs: bool,
    pub en_u: bool,
    pub en_i: bool,
}

impl Env {
    pub fn from_fcr31(fcr31: u32) -> Self {
        Env {
            rm: fcr31 & 3,
            fs: fcr31 & (1 << 24) != 0,
            en_u: fcr31 & (FU << 7) != 0,
            en_i: fcr31 & (FI << 7) != 0,
        }
    }
}

/// A binary floating-point format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fmt {
    /// Precision including the hidden bit.
    p: u32,
    /// Total width in bits.
    width: u32,
    emin: i32,
    emax: i32,
}

pub const SGL: Fmt = Fmt {
    p: 24,
    width: 32,
    emin: -126,
    emax: 127,
};
pub const DBL: Fmt = Fmt {
    p: 53,
    width: 64,
    emin: -1022,
    emax: 1023,
};

impl Fmt {
    #[inline]
    fn sign_bit(self) -> u64 {
        1 << (self.width - 1)
    }
    #[inline]
    fn frac_mask(self) -> u64 {
        (1 << (self.p - 1)) - 1
    }
    #[inline]
    fn exp_ones(self) -> u64 {
        (1 << (self.width - self.p)) - 1
    }
    #[inline]
    fn exp_field(self, bits: u64) -> u64 {
        (bits >> (self.p - 1)) & self.exp_ones()
    }
    #[inline]
    fn bias(self) -> i32 {
        self.emax
    }
    #[inline]
    fn sign(self, neg: bool) -> u64 {
        if neg { self.sign_bit() } else { 0 }
    }
    #[inline]
    fn is_neg(self, bits: u64) -> bool {
        bits & self.sign_bit() != 0
    }
    /// The VR4300's default quiet NaN (legacy MIPS encoding: the top
    /// fraction bit CLEAR means quiet).
    pub fn default_nan(self) -> u64 {
        if self.width == 32 {
            0x7FBF_FFFF
        } else {
            0x7FF7_FFFF_FFFF_FFFF
        }
    }
    fn inf(self, neg: bool) -> u64 {
        self.sign(neg) | (self.exp_ones() << (self.p - 1))
    }
    fn zero(self, neg: bool) -> u64 {
        self.sign(neg)
    }
    fn max_finite(self, neg: bool) -> u64 {
        self.sign(neg) | (((self.exp_ones() - 1) << (self.p - 1)) | self.frac_mask())
    }
    fn min_normal(self, neg: bool) -> u64 {
        self.sign(neg) | (1 << (self.p - 1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Zero,
    Denorm,
    Normal,
    Inf,
    QNan,
    SNan,
}

pub fn class(bits: u64, f: Fmt) -> Class {
    let exp = f.exp_field(bits);
    let frac = bits & f.frac_mask();
    if exp == 0 {
        if frac == 0 {
            Class::Zero
        } else {
            Class::Denorm
        }
    } else if exp == f.exp_ones() {
        if frac == 0 {
            Class::Inf
        } else if frac >> (f.p - 2) & 1 != 0 {
            Class::SNan
        } else {
            Class::QNan
        }
    } else {
        Class::Normal
    }
}

#[inline]
fn is_nan(c: Class) -> bool {
    matches!(c, Class::QNan | Class::SNan)
}

/// Operand screening shared by all computing operations: a denormal or
/// quiet-NaN operand is unimplemented, a signaling NaN is an invalid
/// operation that yields the default NaN.
#[inline]
fn screen(f: Fmt, ops: &[Class], cause: &mut u32) -> Option<Option<u64>> {
    let mut snan = false;
    for &c in ops {
        match c {
            Class::Denorm | Class::QNan => return Some(None),
            Class::SNan => snan = true,
            _ => {}
        }
    }
    if snan {
        *cause |= FV;
        return Some(Some(f.default_nan()));
    }
    None
}

#[inline]
fn invalid(f: Fmt, cause: &mut u32) -> Option<u64> {
    *cause |= FV;
    Some(f.default_nan())
}

/// Normal operand -> (negative, integer significand, exponent) with
/// value = significand * 2^exponent.
#[inline]
fn unpack(bits: u64, f: Fmt) -> (bool, u64, i32) {
    let exp = f.exp_field(bits) as i32;
    (
        f.is_neg(bits),
        (bits & f.frac_mask()) | (1 << (f.p - 1)),
        exp - f.bias() - (f.p as i32 - 1),
    )
}

/// A finite, non-denormal operand as a host double (exact for both
/// formats; also exact for single denormals, which compares accept).
#[inline]
fn to_host(bits: u64, f: Fmt) -> f64 {
    if f.width == 32 {
        f32::from_bits(bits as u32) as f64
    } else {
        f64::from_bits(bits)
    }
}

fn overflow(neg: bool, f: Fmt, env: Env, cause: &mut u32) -> u64 {
    *cause |= FO | FI;
    let to_inf = match env.rm & 3 {
        0 => true,
        1 => false,
        2 => !neg,
        _ => neg,
    };
    if to_inf {
        f.inf(neg)
    } else {
        f.max_finite(neg)
    }
}

fn underflow(neg: bool, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    if !env.fs || env.en_u || env.en_i {
        return None;
    }
    *cause |= FU | FI;
    Some(match env.rm & 3 {
        2 if !neg => f.min_normal(false),
        3 if neg => f.min_normal(true),
        _ => f.zero(neg),
    })
}

/// Round the exact value `m * 2^e` (m != 0; the lowest bit may carry a
/// sticky OR as long as at least two bits lie below the target
/// precision) into `f`.
fn round_pack(neg: bool, m: u64, e: i32, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    debug_assert!(m != 0);
    let lz = m.leading_zeros();
    let mm = m << lz;
    let mut exp = e + 63 - lz as i32;
    if exp < f.emin {
        return underflow(neg, f, env, cause);
    }
    let sh = 64 - f.p;
    let mut q = mm >> sh;
    let rem = mm & ((1u64 << sh) - 1);
    let half = 1u64 << (sh - 1);
    let up = match env.rm & 3 {
        0 => rem > half || (rem == half && q & 1 == 1),
        1 => false,
        2 => !neg && rem != 0,
        _ => neg && rem != 0,
    };
    if rem != 0 {
        *cause |= FI;
    }
    if up {
        q += 1;
        if q >> f.p != 0 {
            q >>= 1;
            exp += 1;
        }
    }
    if exp > f.emax {
        return Some(overflow(neg, f, env, cause));
    }
    Some(f.sign(neg) | (((exp + f.bias()) as u64) << (f.p - 1)) | (q & f.frac_mask()))
}

/// Round a host double `v` (non-zero, finite) whose true value lies
/// strictly on the `dir` side of it (or equals it for dir == 0), with
/// |true - v| at most half an ulp of `v`.
#[inline]
fn pack_host(v: f64, dir: i32, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    let b = v.to_bits();
    let neg = b >> 63 != 0;
    let exp = ((b >> 52) & 0x7FF) as i32;
    let frac = b & ((1 << 52) - 1);
    let (m, e) = if exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), exp - 1075)
    };
    // Two guard bits: the true value sits strictly between v and the
    // next quarter-ulp step, which no rounding boundary can separate.
    let d = if neg { -dir } else { dir };
    let m4 = ((m << 2) as i64 + d as i64) as u64;
    round_pack(neg, m4, e - 2, f, env, cause)
}

/// Collapse a wide significand to 64 bits with a sticky lowest bit.
#[inline]
fn collapse(x: u128, e: i32) -> (u64, i32) {
    let bits = 128 - x.leading_zeros();
    if bits <= 64 {
        (x as u64, e)
    } else {
        let sh = bits - 64;
        let sticky = (x & ((1u128 << sh) - 1) != 0) as u64;
        ((x >> sh) as u64 | sticky, e + sh as i32)
    }
}

fn isqrt(n: u128) -> u128 {
    let mut r = (n as f64).sqrt() as u128;
    if r != 0 {
        r = (r + n / r) / 2;
    }
    loop {
        if r.checked_mul(r).is_none_or(|s| s > n) {
            r -= 1;
        } else if (r + 1).checked_mul(r + 1).is_some_and(|s| s <= n) {
            r += 1;
        } else {
            return r;
        }
    }
}

#[inline]
fn two_sum(a: f64, b: f64, s: f64) -> f64 {
    let bp = s - a;
    let ap = s - bp;
    (a - ap) + (b - bp)
}

#[inline]
fn sign_of(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

pub fn add(a: u64, b: u64, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    let (ca, cb) = (class(a, f), class(b, f));
    if let Some(r) = screen(f, &[ca, cb], cause) {
        return r;
    }
    let (na, nb) = (f.is_neg(a), f.is_neg(b));
    match (ca == Class::Inf, cb == Class::Inf) {
        (true, true) => return if na == nb { Some(a) } else { invalid(f, cause) },
        (true, false) => return Some(a),
        (false, true) => return Some(b),
        _ => {}
    }
    if ca == Class::Zero && cb == Class::Zero {
        return Some(f.zero(if na == nb { na } else { env.rm & 3 == 3 }));
    }
    let (x, y) = (to_host(a, f), to_host(b, f));
    let s = x + y;
    if s.is_infinite() {
        return Some(overflow(s < 0.0, f, env, cause));
    }
    let err = two_sum(x, y, s);
    if s == 0.0 {
        // Exact cancellation of two non-zero operands.
        return Some(f.zero(env.rm & 3 == 3));
    }
    pack_host(s, sign_of(err), f, env, cause)
}

pub fn sub(a: u64, b: u64, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    let cb = class(b, f);
    if is_nan(cb) {
        return add(a, b, f, env, cause);
    }
    add(a, b ^ f.sign_bit(), f, env, cause)
}

pub fn mul(a: u64, b: u64, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    let (ca, cb) = (class(a, f), class(b, f));
    if let Some(r) = screen(f, &[ca, cb], cause) {
        return r;
    }
    let neg = f.is_neg(a) != f.is_neg(b);
    let (za, zb) = (ca == Class::Zero, cb == Class::Zero);
    let (ia, ib) = (ca == Class::Inf, cb == Class::Inf);
    if (za && ib) || (zb && ia) {
        return invalid(f, cause);
    }
    if ia || ib {
        return Some(f.inf(neg));
    }
    if za || zb {
        return Some(f.zero(neg));
    }
    if f == SGL {
        // 24x24 bits: exact in a double.
        let v = to_host(a, f) * to_host(b, f);
        return pack_host(v, 0, f, env, cause);
    }
    let (_, ma, ea) = unpack(a, f);
    let (_, mb, eb) = unpack(b, f);
    let (m, e) = collapse(ma as u128 * mb as u128, ea + eb);
    round_pack(neg, m, e, f, env, cause)
}

pub fn div(a: u64, b: u64, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    let (ca, cb) = (class(a, f), class(b, f));
    if let Some(r) = screen(f, &[ca, cb], cause) {
        return r;
    }
    let neg = f.is_neg(a) != f.is_neg(b);
    match (ca, cb) {
        (Class::Inf, Class::Inf) | (Class::Zero, Class::Zero) => return invalid(f, cause),
        (Class::Inf, _) => return Some(f.inf(neg)),
        (_, Class::Inf) | (Class::Zero, _) => return Some(f.zero(neg)),
        (_, Class::Zero) => {
            *cause |= FZ;
            return Some(f.inf(neg));
        }
        _ => {}
    }
    if f == SGL {
        let v = to_host(a, f) / to_host(b, f);
        return pack_host(v, 0, f, env, cause);
    }
    let (_, ma, ea) = unpack(a, f);
    let (_, mb, eb) = unpack(b, f);
    let num = (ma as u128) << 75;
    let q = num / mb as u128;
    let sticky = (num % mb as u128 != 0) as u128;
    let (m, e) = collapse(q | sticky, ea - eb - 75);
    round_pack(neg, m, e, f, env, cause)
}

pub fn sqrt(a: u64, f: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    let ca = class(a, f);
    if let Some(r) = screen(f, &[ca], cause) {
        return r;
    }
    if ca == Class::Zero {
        return Some(a);
    }
    if f.is_neg(a) {
        return invalid(f, cause);
    }
    if ca == Class::Inf {
        return Some(a);
    }
    if f == SGL {
        let v = to_host(a, f).sqrt();
        return pack_host(v, 0, f, env, cause);
    }
    let (_, mut m, mut e) = unpack(a, f);
    if e & 1 != 0 {
        m <<= 1;
        e -= 1;
    }
    let big = (m as u128) << 74;
    let r = isqrt(big);
    let sticky = (r * r != big) as u128;
    let (m, e2) = collapse(r | sticky, (e - 74) / 2);
    round_pack(false, m, e2, f, env, cause)
}

pub fn abs(a: u64, f: Fmt, cause: &mut u32) -> Option<u64> {
    if let Some(r) = screen(f, &[class(a, f)], cause) {
        return r;
    }
    Some(a & !f.sign_bit())
}

pub fn neg(a: u64, f: Fmt, cause: &mut u32) -> Option<u64> {
    if let Some(r) = screen(f, &[class(a, f)], cause) {
        return r;
    }
    Some(a ^ f.sign_bit())
}

/// Float -> float (CVT.S.D / CVT.D.S).
pub fn convert(a: u64, from: Fmt, to: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    let ca = class(a, from);
    if let Some(r) = screen(to, &[ca], cause) {
        return r;
    }
    let neg = from.is_neg(a);
    match ca {
        Class::Zero => Some(to.zero(neg)),
        Class::Inf => Some(to.inf(neg)),
        _ => {
            let (_, m, e) = unpack(a, from);
            round_pack(neg, m, e, to, env, cause)
        }
    }
}

/// Integer -> float (CVT.S.W/L, CVT.D.W/L). 64-bit sources must fit
/// in 56 signed bits; wider ones are unimplemented.
pub fn from_int(v: i64, long: bool, to: Fmt, env: Env, cause: &mut u32) -> Option<u64> {
    if long && !(-(1i64 << 55)..(1i64 << 55)).contains(&v) {
        return None;
    }
    if v == 0 {
        return Some(0);
    }
    round_pack(v < 0, v.unsigned_abs(), 0, to, env, cause)
}

/// Float -> integer with an explicit rounding mode (CVT.W/L uses
/// FCR31's, ROUND/TRUNC/CEIL/FLOOR their own). NaN, infinity, denormal
/// and out-of-range sources are unimplemented; 64-bit results are
/// limited to magnitudes below 2^53.
pub fn to_int(a: u64, f: Fmt, rm: u32, long: bool, cause: &mut u32) -> Option<i64> {
    match class(a, f) {
        Class::Zero => return Some(0),
        Class::Normal => {}
        _ => return None,
    }
    let (neg, m, e) = unpack(a, f);
    let top = e + f.p as i32 - 1; // exponent of the leading bit
    if top >= if long { 53 } else { 32 } {
        return None;
    }
    let (mut q, rem, half) = if e >= 0 {
        ((m as u128) << e, 0u128, 1u128)
    } else {
        let sh = (-e) as u32;
        if sh >= 120 {
            (0, 1, 1u128 << 119)
        } else {
            let mm = m as u128;
            (mm >> sh, mm & ((1u128 << sh) - 1), 1u128 << (sh - 1))
        }
    };
    let up = match rm & 3 {
        0 => rem > half || (rem == half && q & 1 == 1),
        1 => false,
        2 => !neg && rem != 0,
        _ => neg && rem != 0,
    };
    if rem != 0 {
        *cause |= FI;
    }
    if up {
        q += 1;
    }
    let limit: u128 = if long { 1 << 63 } else { 1 << 31 };
    if q > limit || (q == limit && !neg) {
        return None;
    }
    let v = q as i64;
    Some(if neg { v.wrapping_neg() } else { v })
}

/// C.cond.fmt: returns the condition, flags invalid operations.
pub fn compare(a: u64, b: u64, f: Fmt, cond: u32, cause: &mut u32) -> bool {
    let (ca, cb) = (class(a, f), class(b, f));
    let unordered = is_nan(ca) || is_nan(cb);
    if ca == Class::SNan || cb == Class::SNan || (cond & 8 != 0 && unordered) {
        *cause |= FV;
    }
    if unordered {
        return cond & 1 != 0;
    }
    let (x, y) = (to_host(a, f), to_host(b, f));
    (cond & 2 != 0 && x == y) || (cond & 4 != 0 && x < y)
}
