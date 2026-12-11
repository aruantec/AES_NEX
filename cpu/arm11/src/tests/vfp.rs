//! VFPv2: reference arithmetic edge cases, fast paths against the
//! reference, directed rounding against an independent oracle,
//! instruction-level behaviour (short vectors, transfers, FPSCR).

use super::*;
use crate::vfp::{fast, soft};
use soft::{DN, DZC, F32, F64, FZ, IDC, IOC, IXC, OFC, UFC};

const RN: u32 = 0;
const RP: u32 = 1 << 22;
const RM: u32 = 2 << 22;
const RZ: u32 = 3 << 22;
const FLAGS: u32 = 0x9F;

fn f(v: f32) -> u64 {
    v.to_bits() as u64
}
fn d(v: f64) -> u64 {
    v.to_bits()
}

fn add32(a: f32, b: f32, mode: u32) -> (u32, u32) {
    let mut s = mode;
    let r = soft::add(F32, f(a), f(b), false, &mut s);
    (r as u32, s & FLAGS)
}

#[test]
fn invalid_operations_give_the_default_nan() {
    let mut s = 0;
    assert_eq!(
        soft::add(F32, f(f32::INFINITY), f(f32::NEG_INFINITY), false, &mut s),
        0x7FC0_0000
    );
    assert_eq!(s, IOC);
    let mut s = 0;
    assert_eq!(
        soft::mul(F32, f(0.0), f(f32::INFINITY), &mut s),
        0x7FC0_0000
    );
    assert_eq!(s, IOC);
    let mut s = 0;
    assert_eq!(
        soft::div(F64, d(0.0), d(-0.0), &mut s),
        0x7FF8_0000_0000_0000
    );
    assert_eq!(s, IOC);
    let mut s = 0;
    assert_eq!(soft::sqrt(F32, f(-1.0), &mut s), 0x7FC0_0000);
    assert_eq!(s, IOC);
    let mut s = 0;
    assert_eq!(soft::sqrt(F32, f(-0.0), &mut s), 0x8000_0000);
    assert_eq!(s, 0);
    let mut s = 0;
    assert_eq!(
        soft::div(F32, f(-1.0), f(0.0), &mut s),
        f(f32::NEG_INFINITY)
    );
    assert_eq!(s, DZC);
}

#[test]
fn nan_propagation() {
    let q1 = 0x7FC0_0001u64; // quiet
    let s2 = 0x7F80_0002u64; // signalling
    let mut s = 0;
    // The signalling NaN wins even as the second operand, quieted.
    assert_eq!(soft::add(F32, q1, s2, false, &mut s), 0x7FC0_0002);
    assert_eq!(s, IOC);
    let mut s = 0;
    assert_eq!(soft::mul(F32, q1, f(2.0), &mut s), q1);
    assert_eq!(s, 0);
    // Subtraction does not flip the sign of a propagated NaN.
    let mut s = 0;
    assert_eq!(soft::add(F32, f(1.0), q1, true, &mut s), q1);
    // Default-NaN mode replaces every NaN result.
    let mut s = DN;
    assert_eq!(
        soft::add(F32, q1 | 0x8000_0000, f(1.0), false, &mut s),
        0x7FC0_0000
    );
    // Conversions carry the payload's top bits.
    let mut s = 0;
    assert_eq!(soft::convert(F32, F64, s2, &mut s), 0x7FF8_0000_4000_0000);
    assert_eq!(s, IOC);
    let mut s = 0;
    assert_eq!(
        soft::convert(F64, F32, 0xFFF0_0000_2000_0001, &mut s),
        0xFFC0_0001
    );
}

#[test]
fn signed_zeros() {
    assert_eq!(add32(1.5, -1.5, RN).0, 0);
    assert_eq!(add32(1.5, -1.5, RM).0, 0x8000_0000);
    assert_eq!(add32(-0.0, -0.0, RN).0, 0x8000_0000);
    assert_eq!(add32(-0.0, 0.0, RN).0, 0);
    assert_eq!(add32(-0.0, 0.0, RM).0, 0x8000_0000);
}

#[test]
fn denormals_and_underflow() {
    let tiny = f32::from_bits(1); // 2^-149
    let mut s = 0;
    // 1.5 * 2^-126 * 0.5 is exactly representable: no flags.
    let r = soft::mul(F32, f(1.5 * f32::MIN_POSITIVE), f(0.5), &mut s);
    assert_eq!(r, f(0.75 * f32::MIN_POSITIVE));
    assert_eq!(s, 0);
    // 2^-150 rounds (ties to even) to zero: underflow + inexact.
    let mut s = 0;
    assert_eq!(soft::mul(F32, f(tiny), f(0.5), &mut s), 0);
    assert_eq!(s, UFC | IXC);
    // Flush-to-zero: denormal inputs read as zero (IDC) ...
    let mut s = FZ;
    assert_eq!(soft::add(F32, f(tiny), f(1.0), false, &mut s), f(1.0));
    assert_eq!(s & FLAGS, IDC);
    let mut s = FZ;
    assert_eq!(soft::mul(F32, f(tiny), f(1e30), &mut s), 0);
    assert_eq!(s & FLAGS, IDC);
    // ... and tiny results become zero with UFC only (no IXC).
    let mut s = FZ;
    assert_eq!(soft::mul(F32, f(f32::MIN_POSITIVE), f(0.5), &mut s), 0);
    assert_eq!(s & FLAGS, UFC);
    let mut s = FZ;
    assert_eq!(
        soft::mul(F32, f(-f32::MIN_POSITIVE), f(0.75), &mut s),
        0x8000_0000
    );
    // Without FZ, a denormal result with exact value raises nothing.
    let mut s = 0;
    assert_eq!(
        soft::mul(F32, f(f32::MIN_POSITIVE), f(0.5), &mut s),
        0x0040_0000
    );
    assert_eq!(s, 0);
}

#[test]
fn overflow_by_rounding_mode() {
    let big = f32::MAX;
    for (mode, pos, neg) in [
        (RN, 0x7F80_0000u32, 0xFF80_0000u32),
        (RZ, 0x7F7F_FFFF, 0xFF7F_FFFF),
        (RP, 0x7F80_0000, 0xFF7F_FFFF),
        (RM, 0x7F7F_FFFF, 0xFF80_0000),
    ] {
        let mut s = mode;
        assert_eq!(soft::mul(F32, f(big), f(2.0), &mut s) as u32, pos);
        assert_eq!(s & FLAGS, OFC | IXC);
        let mut s = mode;
        assert_eq!(soft::mul(F32, f(big), f(-2.0), &mut s) as u32, neg);
    }
}

#[test]
fn integer_conversions() {
    let cvt = |v: f32, signed: bool, mode: u32| -> (u32, u32) {
        let mut s = 0;
        let r = soft::to_int(F32, f(v), signed, mode >> 22, &mut s);
        (r, s & FLAGS)
    };
    assert_eq!(cvt(-1.5, true, RZ), ((-1i32) as u32, IXC));
    assert_eq!(cvt(-1.5, true, RN), ((-2i32) as u32, IXC));
    assert_eq!(cvt(2.5, true, RN), (2, IXC));
    assert_eq!(cvt(2.5, true, RP), (3, IXC));
    assert_eq!(cvt(-2.5, true, RM), ((-3i32) as u32, IXC));
    assert_eq!(cvt(f32::NAN, true, RZ), (0, IOC));
    assert_eq!(cvt(3e9, true, RZ), (0x7FFF_FFFF, IOC));
    assert_eq!(cvt(3e9, false, RZ), (3_000_000_000, 0));
    assert_eq!(cvt(-1e10, true, RZ), (0x8000_0000, IOC));
    assert_eq!(cvt(-1.0, false, RZ), (0, IOC));
    assert_eq!(cvt(-0.3, false, RZ), (0, IXC));
    assert_eq!(cvt(f32::INFINITY, false, RZ), (0xFFFF_FFFF, IOC));
    assert_eq!(cvt(-2147483648.0, true, RZ), (0x8000_0000, 0));
    let mut s = 0;
    assert_eq!(
        soft::to_int(F64, d(4294967295.4), false, 0, &mut s),
        0xFFFF_FFFF
    );
    let mut s = 0;
    assert_eq!(soft::from_int(F32, 0x7FFF_FFFF, true, &mut s), 0x4F00_0000);
    assert_eq!(s, IXC);
    let mut s = RZ;
    assert_eq!(soft::from_int(F32, 0x7FFF_FFFF, true, &mut s), 0x4EFF_FFFF);
    let mut s = 0;
    assert_eq!(
        soft::from_int(F64, 0x8000_0000, true, &mut s),
        d(-2147483648.0)
    );
    assert_eq!(
        soft::from_int(F64, 0xFFFF_FFFF, false, &mut s),
        d(4294967295.0)
    );
    assert_eq!(s, 0);
}

#[test]
fn format_conversions() {
    let mut s = 0;
    assert_eq!(
        soft::convert(F64, F32, d(1.0 + f64::EPSILON), &mut s),
        f(1.0)
    );
    assert_eq!(s, IXC);
    let mut s = RP;
    assert_eq!(
        soft::convert(F64, F32, d(1.0 + f64::EPSILON), &mut s),
        f(1.0) + 1
    );
    let mut s = 0;
    assert_eq!(soft::convert(F64, F32, d(1e300), &mut s), f(f32::INFINITY));
    assert_eq!(s, OFC | IXC);
    let mut s = 0;
    assert_eq!(
        soft::convert(F32, F64, f(f32::from_bits(1)), &mut s),
        d(f32::from_bits(1) as f64)
    );
    assert_eq!(s, 0);
    let mut s = FZ;
    assert_eq!(
        soft::convert(F32, F64, f(-f32::from_bits(1)), &mut s),
        d(-0.0)
    );
    assert_eq!(s, FZ | IDC);
}

#[test]
fn comparisons() {
    let cmp = |a: f32, b: f32, e: bool| {
        let mut s = 0;
        (soft::compare(F32, f(a), f(b), e, &mut s), s & FLAGS)
    };
    assert_eq!(cmp(1.0, 2.0, false), (0b1000, 0));
    assert_eq!(cmp(2.0, 1.0, false), (0b0010, 0));
    assert_eq!(cmp(-0.0, 0.0, false), (0b0110, 0));
    assert_eq!(cmp(f32::NEG_INFINITY, -1e38, false), (0b1000, 0));
    assert_eq!(cmp(f32::NAN, 1.0, false), (0b0011, 0));
    assert_eq!(cmp(f32::NAN, 1.0, true), (0b0011, IOC));
    let mut s = 0;
    assert_eq!(
        soft::compare(F32, 0x7F80_0001, f(1.0), false, &mut s),
        0b0011
    );
    assert_eq!(s, IOC);
}

/// Values exercising every class: zeros, denormals, normals near the
/// ends of the range, infinities, NaNs, and plain random patterns.
fn interesting32(rng: &mut Rng) -> u32 {
    let sign = (rng.u32() & 1) << 31;
    let frac = rng.u32() & 0x7F_FFFF;
    match rng.u32() % 12 {
        0 => sign,
        1 => sign | frac.max(1),
        2 => sign | 0x7F80_0000,
        3 => sign | 0x7F80_0000 | frac.max(1),
        4 => sign | (1 + rng.u32() % 3) << 23 | frac,
        5 => sign | (0xFC + rng.u32() % 3) << 23 | frac,
        6 => sign | 0x3F80_0000 | (frac & 0xFF),
        _ => sign | (rng.u32() % 0xFF) << 23 | frac,
    }
}

fn interesting64(rng: &mut Rng) -> u64 {
    let sign = ((rng.u32() & 1) as u64) << 63;
    let frac = rng.next() & 0xF_FFFF_FFFF_FFFF;
    match rng.u32() % 12 {
        0 => sign,
        1 => sign | frac.max(1),
        2 => sign | 0x7FF0_0000_0000_0000,
        3 => sign | 0x7FF0_0000_0000_0000 | frac.max(1),
        4 => sign | ((1 + rng.u32() % 3) as u64) << 52 | frac,
        5 => sign | ((0x7FC + rng.u32() % 3) as u64) << 52 | frac,
        6 => sign | 0x3FF0_0000_0000_0000 | (frac & 0xFFFF),
        _ => sign | ((rng.u32() % 0x7FF) as u64) << 52 | frac,
    }
}

const MODES: [u32; 8] = [RN, RP, RM, RZ, RN | FZ, RZ | FZ | DN, RP | FZ, RM | DN];

#[test]
fn fast_paths_match_the_reference() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut hits = 0;
    for i in 0..400_000 {
        let mode = MODES[i % MODES.len()] | if i % 3 == 0 { IXC } else { 0 };
        let (a, b) = (interesting32(&mut rng), interesting32(&mut rng));
        let (x, y) = (interesting64(&mut rng), interesting64(&mut rng));
        macro_rules! check {
            ($fast:expr, $soft:expr, $what:expr) => {{
                let mut sf = mode;
                if let Some(v) = $fast(&mut sf) {
                    let mut ss = mode;
                    let w = $soft(&mut ss);
                    assert_eq!(
                        (v as u64, sf),
                        (w, ss),
                        "{} {:#x} {:#x} / {:#x} {:#x} mode {:#x}",
                        $what,
                        a,
                        b,
                        x,
                        y,
                        mode
                    );
                    hits += 1;
                } else {
                    assert_eq!(
                        sf, mode,
                        "{}: a declined fast path changed the FPSCR",
                        $what
                    );
                }
            }};
        }
        check!(
            |s: &mut u32| fast::add32(a, b, false, s),
            |s: &mut u32| soft::add(F32, a as u64, b as u64, false, s),
            "add32"
        );
        check!(
            |s: &mut u32| fast::add32(a, b, true, s),
            |s: &mut u32| soft::add(F32, a as u64, b as u64, true, s),
            "sub32"
        );
        check!(
            |s: &mut u32| fast::mul32(a, b, s),
            |s: &mut u32| soft::mul(F32, a as u64, b as u64, s),
            "mul32"
        );
        check!(
            |s: &mut u32| fast::div32(a, b, s),
            |s: &mut u32| soft::div(F32, a as u64, b as u64, s),
            "div32"
        );
        check!(
            |s: &mut u32| fast::sqrt32(a, s),
            |s: &mut u32| soft::sqrt(F32, a as u64, s),
            "sqrt32"
        );
        check!(
            |s: &mut u32| fast::add64(x, y, false, s),
            |s: &mut u32| soft::add(F64, x, y, false, s),
            "add64"
        );
        check!(
            |s: &mut u32| fast::add64(x, y, true, s),
            |s: &mut u32| soft::add(F64, x, y, true, s),
            "sub64"
        );
        check!(
            |s: &mut u32| fast::mul64(x, y, s),
            |s: &mut u32| soft::mul(F64, x, y, s),
            "mul64"
        );
        check!(
            |s: &mut u32| fast::div64(x, y, s),
            |s: &mut u32| soft::div(F64, x, y, s),
            "div64"
        );
        check!(
            |s: &mut u32| fast::sqrt64(x, s),
            |s: &mut u32| soft::sqrt(F64, x, s),
            "sqrt64"
        );
    }
    assert!(hits > 1_000_000, "fast paths rarely taken: {hits}");
}

#[test]
fn reference_matches_the_host_in_round_to_nearest() {
    // The host is IEEE round-to-nearest-even; away from NaN sign / payload
    // conventions the reference must agree bit for bit.
    let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
    for _ in 0..300_000 {
        let (a, b) = (interesting32(&mut rng), interesting32(&mut rng));
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        let host = [fa + fb, fa - fb, fa * fb, fa / fb, fa.sqrt()];
        let mut s = 0;
        let mine = [
            soft::add(F32, a as u64, b as u64, false, &mut s),
            soft::add(F32, a as u64, b as u64, true, &mut s),
            soft::mul(F32, a as u64, b as u64, &mut s),
            soft::div(F32, a as u64, b as u64, &mut s),
            soft::sqrt(F32, a as u64, &mut s),
        ];
        for (h, m) in host.iter().zip(mine) {
            if h.is_nan() {
                assert!(F32.is_nan(m));
            } else {
                assert_eq!(h.to_bits() as u64, m, "{a:#x} {b:#x}");
            }
        }
        let (x, y) = (interesting64(&mut rng), interesting64(&mut rng));
        let (fx, fy) = (f64::from_bits(x), f64::from_bits(y));
        let host = [
            fx + fy,
            fx - fy,
            fx * fy,
            fx / fy,
            fx.sqrt(),
            fx as f32 as f64,
        ];
        let mine = [
            soft::add(F64, x, y, false, &mut s),
            soft::add(F64, x, y, true, &mut s),
            soft::mul(F64, x, y, &mut s),
            soft::div(F64, x, y, &mut s),
            soft::sqrt(F64, x, &mut s),
            soft::convert(F32, F64, soft::convert(F64, F32, x, &mut s), &mut s),
        ];
        for (h, m) in host.iter().zip(mine) {
            if h.is_nan() {
                assert!(F64.is_nan(m));
            } else {
                assert_eq!(h.to_bits(), m, "{x:#x} {y:#x}");
            }
        }
    }
}

/// Round an exact f64 value to f32 in a directed mode (normal range).
fn oracle(x: f64, mode: u32) -> u32 {
    let r = x as f32;
    if r as f64 == x {
        return r.to_bits();
    }
    let up = |v: f32| {
        if v >= 0.0 {
            v.to_bits() + 1
        } else {
            v.to_bits() - 1
        }
    };
    let down = |v: f32| {
        if v > 0.0 {
            v.to_bits() - 1
        } else {
            v.to_bits() + 1
        }
    };
    let (lo, hi) = if (r as f64) < x {
        (r.to_bits(), up(r))
    } else {
        (down(r), r.to_bits())
    };
    match mode {
        RP => hi,
        RM => lo,
        _ => {
            if x > 0.0 {
                lo
            } else {
                hi
            }
        }
    }
}

#[test]
fn directed_rounding_against_an_oracle() {
    let mut rng = Rng(0x0F0F_1234_5555_AAAA);
    let mut checked = 0;
    for i in 0..200_000 {
        let mode = [RP, RM, RZ][i % 3];
        let a = f32::from_bits(rng.u32() & 0x807F_FFFF | (100 + rng.u32() % 50) << 23);
        let b = f32::from_bits(rng.u32() & 0x807F_FFFF | (100 + rng.u32() % 50) << 23);
        // Products and sums of these are exact in f64.
        for (exact, got) in [
            (
                a as f64 * b as f64,
                soft::mul(F32, f(a), f(b), &mut mode.clone()) as u32,
            ),
            (
                a as f64 + b as f64,
                soft::add(F32, f(a), f(b), false, &mut mode.clone()) as u32,
            ),
        ] {
            if exact != 0.0
                && exact.abs() > f32::MIN_POSITIVE as f64 * 4.0
                && exact.abs() < f32::MAX as f64 / 4.0
            {
                assert_eq!(got, oracle(exact, mode), "{a} {b} mode {mode:#x}");
                checked += 1;
            }
        }
    }
    assert!(checked > 300_000);
}

// ---- instruction level ----

/// Single-precision data-processing encoding with registers d, n, m.
fn sp(base: u32, d: u32, n: u32, m: u32) -> u32 {
    base | (d & 1) << 22 | (n >> 1) << 16 | (d >> 1) << 12 | (n & 1) << 7 | (m & 1) << 5 | (m >> 1)
}

fn dp(base: u32, d: u32, n: u32, m: u32) -> u32 {
    base | 0x100 | n << 16 | d << 12 | m
}

const VADD: u32 = 0xEE30_0A00;
const VSUB: u32 = 0xEE30_0A40;
const VMUL: u32 = 0xEE20_0A00;
const VNMUL: u32 = 0xEE20_0A40;
const VMLA: u32 = 0xEE00_0A00;
const VMLS: u32 = 0xEE00_0A40;
const VNMLS: u32 = 0xEE10_0A00;
const VNMLA: u32 = 0xEE10_0A40;
const VDIV: u32 = 0xEE80_0A00;

fn vt(code: &[u32]) -> T {
    T::arm(code)
}

fn sv(t: &T, i: usize) -> f32 {
    f32::from_bits(t.cpu.vfp_s(i))
}

#[test]
fn arithmetic_instructions() {
    let mut t = vt(&[
        sp(VADD, 2, 0, 1),
        sp(VSUB, 3, 0, 1),
        sp(VMUL, 4, 0, 1),
        sp(VNMUL, 5, 0, 1),
        sp(VDIV, 6, 0, 1),
        sp(VMLA, 7, 0, 1),
        sp(VMLS, 8, 0, 1),
        sp(VNMLS, 9, 0, 1),
        sp(VNMLA, 10, 0, 1),
    ]);
    t.cpu.set_vfp_s(0, 3.0f32.to_bits());
    t.cpu.set_vfp_s(1, 4.0f32.to_bits());
    for i in 7..=10 {
        t.cpu.set_vfp_s(i, 100.0f32.to_bits());
    }
    t.done();
    let got: Vec<f32> = (2..=10).map(|i| sv(&t, i)).collect();
    assert_eq!(
        got,
        vec![7.0, -1.0, 12.0, -12.0, 0.75, 112.0, 88.0, -88.0, -112.0]
    );
    // Doubles.
    let mut t = vt(&[dp(VADD, 2, 0, 1), dp(VDIV, 3, 0, 1)]);
    t.cpu.set_vfp_d(0, d(1.0));
    t.cpu.set_vfp_d(1, d(3.0));
    t.done();
    assert_eq!(f64::from_bits(t.cpu.vfp_d(2)), 4.0);
    assert_eq!(f64::from_bits(t.cpu.vfp_d(3)), 1.0 / 3.0);
    assert!(t.cpu.fpscr() & IXC != 0);
}

#[test]
fn monadic_instructions_and_compare() {
    // VMOV s2, s0 ; VABS s3, s0 ; VNEG s4, s0 ; VSQRT s5, s1 ; VCMP s0, s1 ; VMRS APSR_nzcv
    let mut t = vt(&[
        sp(0xEEB0_0A40, 2, 0, 0),
        sp(0xEEB0_0AC0, 3, 0, 0),
        sp(0xEEB1_0A40, 4, 0, 0),
        sp(0xEEB1_0AC0, 5, 0, 1),
        sp(0xEEB4_0A40, 0, 0, 1),
        0xEEF1_FA10,
    ]);
    t.cpu.set_vfp_s(0, (-2.0f32).to_bits());
    t.cpu.set_vfp_s(1, 16.0f32.to_bits());
    t.done();
    assert_eq!(
        (sv(&t, 2), sv(&t, 3), sv(&t, 4), sv(&t, 5)),
        (-2.0, 2.0, 2.0, 4.0)
    );
    assert_eq!(t.flags(), 0b1000);
    assert_eq!(t.cpu.fpscr() >> 28, 0b1000);
    // VCMPE with zero on a quiet NaN raises IOC.
    let mut t = vt(&[sp(0xEEB5_0AC0, 0, 0, 0), 0xEEF1_FA10]);
    t.cpu.set_vfp_s(0, 0x7FC0_0000);
    t.done();
    assert_eq!(t.flags(), 0b0011);
    assert!(t.cpu.fpscr() & IOC != 0);
}

#[test]
fn conversion_instructions() {
    // VCVT.F64.F32 d1, s0 ; VCVT.F32.F64 s4, d1 ; VCVT.S32.F32 s5, s6 (RZ) ;
    // VCVTR.S32.F32 s7, s6 ; VCVT.F32.S32 s8, s9 ; VCVT.F64.U32 d5, s9
    let mut t = vt(&[
        0xEEB7_1AC0,
        0xEEB7_2BC1,
        sp(0xEEBD_0AC0, 5, 0, 6),
        sp(0xEEBD_0A40, 7, 0, 6),
        sp(0xEEB8_0AC0, 8, 0, 9),
        0xEEB8_5B64,
    ]);
    t.cpu.set_vfp_s(0, 1.25f32.to_bits());
    t.cpu.set_vfp_s(6, (-2.5f32).to_bits());
    t.cpu.set_vfp_s(9, (-7i32) as u32);
    t.done();
    assert_eq!(f64::from_bits(t.cpu.vfp_d(1)), 1.25);
    assert_eq!(sv(&t, 4), 1.25);
    assert_eq!(t.cpu.vfp_s(5), (-2i32) as u32);
    assert_eq!(t.cpu.vfp_s(7), (-2i32) as u32); // ties to even
    assert_eq!(sv(&t, 8), -7.0);
    assert_eq!(f64::from_bits(t.cpu.vfp_d(5)), 4294967289.0);
}

#[test]
fn fpscr_rounding_mode_applies() {
    // VMSR FPSCR, r0 ; VDIV s2, s0, s1 ; VMRS r1, FPSCR
    let code = [0xEEE1_0A10, sp(VDIV, 2, 0, 1), 0xEEF1_1A10];
    let run = |mode: u32| {
        let mut t = vt(&code);
        t.set(0, mode);
        t.cpu.set_vfp_s(0, 1.0f32.to_bits());
        t.cpu.set_vfp_s(1, 3.0f32.to_bits());
        t.done();
        (t.cpu.vfp_s(2), t.r(1))
    };
    let (rn, fl) = run(RN);
    assert_eq!(rn, (1.0f32 / 3.0).to_bits());
    assert_eq!(fl, IXC);
    // Nearest rounds 1/3 up (0x3EAAAAAB): toward zero is one below,
    // toward plus infinity is the nearest value itself.
    let (rz, fl) = run(RZ);
    assert_eq!(rz, rn - 1);
    assert_eq!(fl, RZ | IXC);
    let (rp, _) = run(RP);
    assert_eq!(rp, rn);
    let (rm, _) = run(RM);
    assert_eq!(rm, rn - 1);
    // 3DS default: RZ + FZ + DN.
    let (_, fl) = run(0x03C0_0000);
    assert_eq!(fl, 0x03C0_0000 | IXC);
}

#[test]
fn short_vectors() {
    // LEN = 4, STRIDE = 1: VADD s8, s16, s24 adds four elements.
    let mut t = vt(&[0xEEE1_0A10, sp(VADD, 8, 16, 24)]);
    t.set(0, 3 << 16);
    for i in 0..4 {
        t.cpu.set_vfp_s(16 + i, (i as f32).to_bits());
        t.cpu.set_vfp_s(24 + i, 10f32.to_bits());
    }
    t.done();
    assert_eq!(
        (8..12).map(|i| sv(&t, i)).collect::<Vec<_>>(),
        vec![10.0, 11.0, 12.0, 13.0]
    );
    // Scalar operand from bank 0 (mixed), wrap-around inside the bank,
    // stride 2.
    let mut t = vt(&[0xEEE1_0A10, sp(VMUL, 14, 22, 1)]);
    t.set(0, 2 << 16 | 3 << 20);
    t.cpu.set_vfp_s(1, 2f32.to_bits());
    for (i, r) in [22usize, 16, 18].iter().enumerate() {
        t.cpu.set_vfp_s(*r, (i as f32 + 1.0).to_bits());
    }
    t.done();
    // d: 14, 8 (wrapped), 10 ; n: 22, 16, 18
    assert_eq!((sv(&t, 14), sv(&t, 8), sv(&t, 10)), (2.0, 4.0, 6.0));
    // A destination in bank 0 is always scalar.
    let mut t = vt(&[0xEEE1_0A10, sp(VADD, 2, 16, 24)]);
    t.set(0, 3 << 16);
    t.cpu.set_vfp_s(16, 1f32.to_bits());
    t.cpu.set_vfp_s(24, 1f32.to_bits());
    t.cpu.set_vfp_s(17, 5f32.to_bits());
    t.done();
    assert_eq!((sv(&t, 2), sv(&t, 3)), (2.0, 0.0));
    // Doubles: banks of four, LEN = 2.
    let mut t = vt(&[0xEEE1_0A10, dp(VADD, 4, 8, 12)]);
    t.set(0, 1 << 16);
    for i in 0..2 {
        t.cpu.set_vfp_d(8 + i, d(i as f64));
        t.cpu.set_vfp_d(12 + i, d(0.5));
    }
    t.done();
    assert_eq!(
        (
            f64::from_bits(t.cpu.vfp_d(4)),
            f64::from_bits(t.cpu.vfp_d(5))
        ),
        (0.5, 1.5)
    );
    // Compares stay scalar under a vector length.
    let mut t = vt(&[0xEEE1_0A10, sp(0xEEB4_0A40, 8, 0, 9), 0xEEF1_FA10]);
    t.set(0, 3 << 16);
    t.cpu.set_vfp_s(8, 1f32.to_bits());
    t.cpu.set_vfp_s(9, 1f32.to_bits());
    t.done();
    assert_eq!(t.flags(), 0b0110);
}

#[test]
fn register_transfers() {
    // VMOV s3, r0 ; VMOV r1, s3 ; VMOV.32 d2[1], r0 ; VMOV r2, r3, d2 ;
    // VMOV d3, r4, r5 ; VMOV s6, s7, r4, r5 ; VMOV r6, r7, s6, s7
    let mut t = vt(&[
        0xEE01_0A90,
        0xEE11_1A90,
        0xEE22_0B10,
        0xEC53_2B12,
        0xEC45_4B13,
        0xEC45_4A13,
        0xEC57_6A13,
    ]);
    t.set(0, 0xAAAA_5555).set(4, 0x1111).set(5, 0x2222);
    t.done();
    assert_eq!(t.cpu.vfp_s(3), 0xAAAA_5555);
    assert_eq!(t.r(1), 0xAAAA_5555);
    assert_eq!(t.r(3), 0xAAAA_5555);
    assert_eq!(t.r(2), 0);
    assert_eq!(t.cpu.vfp_d(3), 0x2222_0000_1111);
    assert_eq!((t.cpu.vfp_s(6), t.cpu.vfp_s(7)), (0x1111, 0x2222));
    assert_eq!((t.r(6), t.r(7)), (0x1111, 0x2222));
}

#[test]
fn loads_and_stores() {
    // VLDR s1, [r0, #4] ; VLDR d1, [r0, #8] ; VSTR s1, [r0, #-4] ;
    // VPUSH {d8, d9} ; VLDMIA r0!, {s4-s6} ; VPOP {d10, d11}
    let mut t = vt(&[
        0xEDD0_0A01,
        0xED90_1B02,
        0xED40_0A01,
        0xED2D_8B04,
        0xECB0_2A03,
        0xECBD_AB04,
    ]);
    t.mem.words(DATA, &[1, 2, 3, 4, 5]);
    t.set(0, DATA).set(13, DATA + 0x100);
    t.cpu.set_vfp_d(8, 0x0808_0808_0808_0808);
    t.cpu.set_vfp_d(9, 0x0909_0909_0909_0909);
    t.done();
    assert_eq!(t.cpu.vfp_s(1), 2);
    assert_eq!(t.cpu.vfp_d(1), 0x0000_0004_0000_0003);
    assert_eq!(t.mem.get(DATA - 4, 4), 2);
    assert_eq!(t.mem.get(DATA + 0xF0, 4), 0x0808_0808);
    assert_eq!((t.cpu.vfp_s(4), t.cpu.vfp_s(5), t.cpu.vfp_s(6)), (1, 2, 3));
    assert_eq!(t.r(0), DATA + 12);
    assert_eq!(t.cpu.vfp_d(10), 0x0808_0808_0808_0808);
    assert_eq!(t.cpu.vfp_d(11), 0x0909_0909_0909_0909);
    assert_eq!(t.r(13), DATA + 0x100);
}

#[test]
fn vfp_enable_and_system_registers() {
    // VMRS r0, FPSID ; VMRS r1, FPEXC ; VMRS r2, MVFR0
    let mut t = vt(&[0xEEF0_0A10, 0xEEF8_1A10, 0xEEF7_2A10]);
    t.done();
    assert_eq!((t.r(0), t.r(1), t.r(2)), (FPSID, 1 << 30, 0x1111_1111));
    // Disabled: arithmetic is undefined, FPEXC still reachable.
    let op = sp(VADD, 2, 0, 1);
    let mut t = vt(&[0xEEE8_0A10, op]); // VMSR FPEXC, r0
    t.set(0, 0);
    assert_eq!(t.run(), Exit::Undefined(op));
    assert_eq!(t.cpu.fpexc(), 0);
    // User mode: only FPSCR.
    let mut t = vt(&[0xEEF1_0A10, 0xEEF8_1A10]);
    t.cpu.set_cpsr(mode::USER);
    assert_eq!(t.run(), Exit::Undefined(0xEEF8_1A10));
}

#[test]
fn fast_and_slow_paths_give_identical_instruction_results() {
    // The same VMLA chain under every rounding mode and FZ / DN, with
    // values that hit the fast path and some that do not.
    let vals = [
        1.5f32,
        -0.1,
        3.4e38,
        1e-40,
        f32::MIN_POSITIVE,
        7.0,
        -0.0,
        f32::INFINITY,
    ];
    for mode in MODES {
        let mut t = vt(&[
            0xEEE1_0A10,
            sp(VMLA, 2, 0, 1),
            sp(VMLA, 2, 2, 1),
            sp(VDIV, 3, 2, 0),
            0xEEF1_1A10,
        ]);
        t.set(0, mode);
        for (i, &a) in vals.iter().enumerate() {
            for &b in &vals {
                t.cpu.set_vfp_s(0, a.to_bits());
                t.cpu.set_vfp_s(1, b.to_bits());
                t.cpu.set_vfp_s(2, vals[(i + 3) % vals.len()].to_bits());
                t.cpu.set_pc(CODE);
                t.done();
                // Recompute with the reference only.
                let mut s = mode;
                let p = soft::mul(F32, f(a), f(b), &mut s);
                let acc = soft::add(F32, f(vals[(i + 3) % vals.len()]), p, false, &mut s);
                let p2 = soft::mul(F32, acc, f(b), &mut s);
                let acc2 = soft::add(F32, acc, p2, false, &mut s);
                let q = soft::div(F32, acc2, f(a), &mut s);
                assert_eq!(t.cpu.vfp_s(2) as u64, acc2, "{a} {b} {mode:#x}");
                assert_eq!(t.cpu.vfp_s(3) as u64, q, "{a} {b} {mode:#x}");
                assert_eq!(t.r(1), s, "{a} {b} {mode:#x}");
            }
        }
    }
}
