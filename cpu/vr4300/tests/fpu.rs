mod common;

use aruannex_vr4300::softfp::{self, DBL, Env, FE, FI, FO, FU, FV, FZ, SGL};
use aruannex_vr4300::{Vr4300, exc, reg};
use common::*;

fn env(rm: u32) -> Env {
    Env {
        rm,
        fs: false,
        en_u: false,
        en_i: false,
    }
}

fn s(x: f32) -> u64 {
    x.to_bits() as u64
}
fn d(x: f64) -> u64 {
    x.to_bits()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A normal double with exponent in [-emax, emax].
    fn f64(&mut self, emax: i64) -> f64 {
        let r = self.next();
        let e = (r % (2 * emax as u64 + 1)) as i64 - emax;
        let frac = self.next() & ((1 << 52) - 1);
        let sign = r >> 63;
        f64::from_bits((sign << 63) | (((e + 1023) as u64) << 52) | frac)
    }
    fn f32(&mut self, emax: i64) -> f32 {
        let r = self.next();
        let e = (r % (2 * emax as u64 + 1)) as i64 - emax;
        let frac = (self.next() as u32) & ((1 << 23) - 1);
        let sign = (r >> 63) as u32;
        f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | frac)
    }
}

/// Directed results from the nearest result and the sign of the error
/// (true - nearest).
fn directed64(rn: f64, err_sign: i32, rm: u32) -> f64 {
    if err_sign == 0 {
        return rn;
    }
    let up = rn.next_up();
    let down = rn.next_down();
    match rm {
        0 => rn,
        1 => {
            // toward zero
            if rn > 0.0 {
                if err_sign < 0 { down } else { rn }
            } else if err_sign > 0 {
                up
            } else {
                rn
            }
        }
        2 => {
            if err_sign > 0 {
                up
            } else {
                rn
            }
        }
        _ => {
            if err_sign < 0 {
                down
            } else {
                rn
            }
        }
    }
}

fn directed32(rn: f32, err_sign: i32, rm: u32) -> f32 {
    if err_sign == 0 {
        return rn;
    }
    let up = rn.next_up();
    let down = rn.next_down();
    match rm {
        0 => rn,
        1 => {
            if rn > 0.0 {
                if err_sign < 0 { down } else { rn }
            } else if err_sign > 0 {
                up
            } else {
                rn
            }
        }
        2 => {
            if err_sign > 0 {
                up
            } else {
                rn
            }
        }
        _ => {
            if err_sign < 0 {
                down
            } else {
                rn
            }
        }
    }
}

fn sgn(x: f64) -> i32 {
    (x > 0.0) as i32 - (x < 0.0) as i32
}

#[test]
fn double_ops_match_reference_in_all_modes() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for _ in 0..200_000 {
        let a = rng.f64(400);
        let b = rng.f64(400);
        let a_pos = a.abs();
        // Reference error signs from fused multiply-add (exact).
        let sum = a + b;
        let sum_err = {
            let bp = sum - a;
            (a - (sum - bp)) + (b - bp)
        };
        let prod = a * b;
        let prod_err = a.mul_add(b, -prod);
        let quo = a / b;
        let quo_err = (-quo).mul_add(b, a) * b.signum();
        let root = a_pos.sqrt();
        let root_err = (-root).mul_add(root, a_pos);
        for rm in 0..4 {
            let cases = [
                (
                    "add",
                    softfp::add(d(a), d(b), DBL, env(rm), &mut 0),
                    sum,
                    sgn(sum_err),
                ),
                (
                    "mul",
                    softfp::mul(d(a), d(b), DBL, env(rm), &mut 0),
                    prod,
                    sgn(prod_err),
                ),
                (
                    "div",
                    softfp::div(d(a), d(b), DBL, env(rm), &mut 0),
                    quo,
                    sgn(quo_err),
                ),
                (
                    "sqrt",
                    softfp::sqrt(d(a_pos), DBL, env(rm), &mut 0),
                    root,
                    sgn(root_err),
                ),
            ];
            for (name, got, rn, es) in cases {
                if rn == 0.0 {
                    continue;
                }
                let want = directed64(rn, es, rm);
                assert_eq!(
                    got.map(f64::from_bits),
                    Some(want),
                    "{name} {a:e} {b:e} rm={rm}"
                );
            }
            // Inexact flag agrees with the reference.
            let mut c = 0;
            softfp::mul(d(a), d(b), DBL, env(rm), &mut c);
            assert_eq!(c & FI != 0, prod_err != 0.0);
        }
    }
}

#[test]
fn single_ops_match_reference_in_all_modes() {
    let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
    for _ in 0..200_000 {
        let a = rng.f32(50);
        let b = rng.f32(50);
        let a_pos = a.abs();
        let (ad, bd) = (a as f64, b as f64);
        // f32 products/sums of these ranges are exact in f64 (sum only
        // when the exponents are close: check by two-sum).
        let prod_exact = ad * bd;
        let prod = a * b;
        let sum_exact = ad + bd;
        let bp = sum_exact - ad;
        let sum_ok = (ad - (sum_exact - bp)) + (bd - bp) == 0.0;
        let sum = a + b;
        let quo = a / b;
        let quo_err = (ad - quo as f64 * bd) * bd.signum(); // exact (24x24 bits)
        let root = a_pos.sqrt();
        let root_err = a_pos as f64 - root as f64 * root as f64;
        for rm in 0..4 {
            let got =
                softfp::mul(s(a), s(b), SGL, env(rm), &mut 0).map(|v| f32::from_bits(v as u32));
            assert_eq!(
                got,
                Some(directed32(prod, sgn(prod_exact - prod as f64), rm)),
                "mul {a:e} {b:e} {rm}"
            );
            if sum_ok && sum != 0.0 {
                let got =
                    softfp::add(s(a), s(b), SGL, env(rm), &mut 0).map(|v| f32::from_bits(v as u32));
                assert_eq!(
                    got,
                    Some(directed32(sum, sgn(sum_exact - sum as f64), rm)),
                    "add {a:e} {b:e} {rm}"
                );
            }
            let got =
                softfp::div(s(a), s(b), SGL, env(rm), &mut 0).map(|v| f32::from_bits(v as u32));
            assert_eq!(
                got,
                Some(directed32(quo, sgn(quo_err), rm)),
                "div {a:e} {b:e} {rm}"
            );
            let got =
                softfp::sqrt(s(a_pos), SGL, env(rm), &mut 0).map(|v| f32::from_bits(v as u32));
            assert_eq!(
                got,
                Some(directed32(root, sgn(root_err), rm)),
                "sqrt {a_pos:e} {rm}"
            );
        }
    }
}

#[test]
fn single_add_far_operands_round_by_the_lost_bits() {
    let one = s(1.0);
    let tiny = s(f32::from_bits(0x2180_0000)); // 2^-60
    let mut c = 0;
    assert_eq!(softfp::add(one, tiny, SGL, env(0), &mut c), Some(one));
    assert_eq!(c, FI);
    assert_eq!(
        softfp::add(one, tiny, SGL, env(2), &mut 0),
        Some(s(1.0f32.next_up()))
    );
    assert_eq!(
        softfp::add(one, tiny | 0x8000_0000, SGL, env(1), &mut 0),
        Some(s(1.0f32.next_down()))
    );
    assert_eq!(
        softfp::add(one, tiny | 0x8000_0000, SGL, env(0), &mut 0),
        Some(one)
    );
}

#[test]
fn signed_zero_sums() {
    assert_eq!(softfp::add(s(1.0), s(-1.0), SGL, env(0), &mut 0), Some(0));
    assert_eq!(
        softfp::add(s(1.0), s(-1.0), SGL, env(3), &mut 0),
        Some(0x8000_0000)
    );
    assert_eq!(
        softfp::add(s(-0.0), s(-0.0), SGL, env(0), &mut 0),
        Some(0x8000_0000)
    );
    assert_eq!(
        softfp::sub(d(0.0), d(0.0), DBL, env(3), &mut 0),
        Some(d(-0.0))
    );
}

#[test]
fn overflow_by_rounding_mode() {
    let big = s(f32::MAX);
    for (rm, want) in [
        (0, f32::INFINITY),
        (1, f32::MAX),
        (2, f32::INFINITY),
        (3, f32::MAX),
    ] {
        let mut c = 0;
        let r = softfp::mul(big, s(2.0), SGL, env(rm), &mut c).unwrap();
        assert_eq!(f32::from_bits(r as u32), want, "rm {rm}");
        assert_eq!(c, FO | FI);
    }
    let mut c = 0;
    let r = softfp::add(d(f64::MAX), d(f64::MAX), DBL, env(3), &mut c).unwrap();
    assert_eq!(f64::from_bits(r), f64::MAX);
    assert_eq!(c, FO | FI);
    let r = softfp::mul(d(-f64::MAX), d(2.0), DBL, env(2), &mut 0).unwrap();
    assert_eq!(f64::from_bits(r), -f64::MAX);
}

#[test]
fn underflow_is_unimplemented_unless_flushed() {
    let tiny = s(1e-30);
    assert_eq!(softfp::mul(tiny, tiny, SGL, env(0), &mut 0), None);
    let flush = |rm| Env {
        rm,
        fs: true,
        en_u: false,
        en_i: false,
    };
    let mut c = 0;
    assert_eq!(softfp::mul(tiny, tiny, SGL, flush(0), &mut c), Some(0));
    assert_eq!(c, FU | FI);
    assert_eq!(
        softfp::mul(tiny, tiny, SGL, flush(2), &mut 0),
        Some(0x0080_0000)
    );
    assert_eq!(
        softfp::mul(tiny, s(-1e-30), SGL, flush(2), &mut 0),
        Some(0x8000_0000)
    );
    assert_eq!(
        softfp::mul(tiny, s(-1e-30), SGL, flush(3), &mut 0),
        Some(0x8080_0000)
    );
    // Flushing needs the underflow and inexact enables clear.
    let en = Env {
        rm: 0,
        fs: true,
        en_u: false,
        en_i: true,
    };
    assert_eq!(softfp::mul(tiny, tiny, SGL, en, &mut 0), None);
}

#[test]
fn operand_screening() {
    let denorm = 1u64;
    let qnan = 0x7FBF_FFFFu64;
    let snan = 0x7FC0_0000u64;
    assert_eq!(softfp::add(denorm, s(1.0), SGL, env(0), &mut 0), None);
    assert_eq!(softfp::add(qnan, s(1.0), SGL, env(0), &mut 0), None);
    let mut c = 0;
    assert_eq!(
        softfp::add(snan, s(1.0), SGL, env(0), &mut c),
        Some(0x7FBF_FFFF)
    );
    assert_eq!(c, FV);
    assert_eq!(softfp::neg(qnan, SGL, &mut 0), None);
    let mut c = 0;
    assert_eq!(
        softfp::sqrt(d(-1.0), DBL, env(0), &mut c),
        Some(0x7FF7_FFFF_FFFF_FFFF)
    );
    assert_eq!(c, FV);
    let mut c = 0;
    assert_eq!(
        softfp::div(s(1.0), 0, SGL, env(0), &mut c),
        Some(s(f32::INFINITY))
    );
    assert_eq!(c, FZ);
    let mut c = 0;
    softfp::div(0, 0, SGL, env(0), &mut c);
    assert_eq!(c, FV);
    let mut c = 0;
    softfp::add(s(f32::INFINITY), s(f32::NEG_INFINITY), SGL, env(0), &mut c);
    assert_eq!(c, FV);
}

#[test]
fn float_to_int_conversions() {
    let cases = [
        (2.5f32, [2, 2, 3, 2]),
        (-2.5, [-2, -2, -2, -3]),
        (3.5, [4, 3, 4, 3]),
        (-0.4, [0, 0, 0, -1]),
    ];
    for (x, wants) in cases {
        for rm in 0..4 {
            let mut c = 0;
            assert_eq!(
                softfp::to_int(s(x), SGL, rm, false, &mut c),
                Some(wants[rm as usize]),
                "{x} {rm}"
            );
            assert_eq!(c, FI);
        }
    }
    assert_eq!(softfp::to_int(s(3e9), SGL, 0, false, &mut 0), None);
    assert_eq!(
        softfp::to_int(s(-2147483648.0), SGL, 0, false, &mut 0),
        Some(-2147483648)
    );
    assert_eq!(softfp::to_int(d(2147483648.0), DBL, 0, false, &mut 0), None);
    assert_eq!(
        softfp::to_int(d(9007199254740991.0), DBL, 0, true, &mut 0),
        Some(9007199254740991)
    );
    assert_eq!(
        softfp::to_int(d(9007199254740992.0), DBL, 0, true, &mut 0),
        None
    );
    assert_eq!(
        softfp::to_int(s(f32::INFINITY), SGL, 0, false, &mut 0),
        None
    );
    assert_eq!(softfp::to_int(0x7FC0_0000, SGL, 0, false, &mut 0), None);
    assert_eq!(softfp::from_int(1 << 55, true, DBL, env(0), &mut 0), None);
    assert_eq!(
        softfp::from_int((1 << 55) - 1, true, DBL, env(0), &mut 0),
        Some(d(((1i64 << 55) - 1) as f64))
    );
    let mut c = 0;
    assert_eq!(
        softfp::from_int(16_777_217, false, SGL, env(2), &mut c),
        Some(s(16_777_218.0))
    );
    assert_eq!(c, FI);
}

#[test]
fn compares_and_nan_signalling() {
    let qnan = 0x7FBF_FFFFu64;
    let mut c = 0;
    assert!(softfp::compare(qnan, s(1.0), SGL, 1, &mut c)); // c.un
    assert_eq!(c, 0);
    assert!(!softfp::compare(qnan, s(1.0), SGL, 2, &mut c)); // c.eq
    assert_eq!(c, 0);
    softfp::compare(qnan, s(1.0), SGL, 12, &mut c); // c.lt signals
    assert_eq!(c, FV);
    assert!(softfp::compare(s(-0.0), s(0.0), SGL, 2, &mut 0));
    assert!(softfp::compare(s(1.0), s(2.0), SGL, 12, &mut 0));
    assert!(!softfp::compare(s(2.0), s(2.0), SGL, 12, &mut 0));
    assert!(softfp::compare(s(2.0), s(2.0), SGL, 14, &mut 0));
}

// --- Through the CPU ---------------------------------------------------

/// Run COP1 instructions with FR=1, CU1 set; returns the CPU.
fn fp_run(prog: &[u32], init: impl FnOnce(&mut Vr4300)) -> Vr4300 {
    let (mut cpu, mut bus) = setup(prog);
    init(&mut cpu);
    run_prog(&mut cpu, &mut bus, prog.len());
    cpu
}

fn ctc1(rt: u32) -> u32 {
    c1move(6, rt, 31)
}

#[test]
fn rounding_mode_from_fcr31() {
    // 1/3 in single precision under each mode.
    for rm in 0..4u32 {
        let p = [i(ADDIU, 0, 8, rm as u16), ctc1(8), fop(16, 3, 2, 1, 3)];
        let cpu = fp_run(&p, |c| {
            c.fpr[1] = s(1.0);
            c.fpr[2] = s(3.0);
        });
        let q = 1.0f32 / 3.0; // nearest is above the true value
        let want = match rm {
            0 | 2 => q,
            _ => q.next_down(),
        };
        assert_eq!(f32::from_bits(cpu.fpr[3] as u32), want, "rm {rm}");
        assert_eq!(cpu.fcr31 & 0x0003_F07C, (FI << 12) | (FI << 2));
    }
}

#[test]
fn unimplemented_operation_traps_and_keeps_destination() {
    let p = [fop(16, 0, 2, 1, 3), NOP];
    let (mut cpu, mut bus) = setup(&p);
    cpu.fpr[1] = 1; // denormal
    cpu.fpr[2] = s(1.0);
    cpu.fpr[3] = 0x5555;
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::FPE);
    assert_eq!(cpu.fpr[3], 0x5555);
    assert_eq!((cpu.fcr31 >> 12) & 0x3F, FE);
}

#[test]
fn enabled_overflow_traps_without_setting_flags() {
    let p = [fop(16, 2, 2, 1, 3), NOP];
    let (mut cpu, mut bus) = setup(&p);
    cpu.fcr31 = FO << 7;
    cpu.fpr[1] = s(f32::MAX);
    cpu.fpr[2] = s(4.0);
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::FPE);
    assert_eq!((cpu.fcr31 >> 12) & 0x3F, FO | FI);
    assert_eq!((cpu.fcr31 >> 2) & 0x1F, 0);
    // Disabled: infinity and sticky flags.
    let cpu = fp_run(&p[..1], |c| {
        c.fpr[1] = s(f32::MAX);
        c.fpr[2] = s(4.0);
    });
    assert_eq!(cpu.fpr[3] as u32, f32::INFINITY.to_bits());
    assert_eq!((cpu.fcr31 >> 2) & 0x1F, FO | FI);
}

#[test]
fn ctc1_with_enabled_cause_traps() {
    let p = [i(ORI, 0, 8, 0x1080), ctc1(8), NOP]; // cause I + enable I
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 2);
    assert_eq!(cause_code(&cpu), exc::FPE);
}

#[test]
fn cfc1_reads_revision() {
    let cpu = fp_run(&[c1move(2, 8, 0)], |_| {});
    assert_eq!(cpu.gpr[8], 0xA00);
}

#[test]
fn compare_and_branch() {
    let p = [
        fop(16, 0x3C, 2, 1, 0),                   // c.lt.s f1, f2
        (0x11 << 26) | (8 << 21) | (1 << 16) | 2, // bc1t +2
        i(ADDIU, 0, 8, 1),
        i(ADDIU, 0, 9, 1),
        i(ADDIU, 0, 10, 1),
    ];
    let cpu = fp_run(&p, |c| {
        c.fpr[1] = s(1.0);
        c.fpr[2] = s(2.0);
    });
    assert_ne!(cpu.fcr31 & (1 << 23), 0);
    assert_eq!((cpu.gpr[8], cpu.gpr[9], cpu.gpr[10]), (1, 0, 1));
}

#[test]
fn half_mode_register_pairs() {
    let p = [
        i(ADDIU, 0, 8, 0x1111),
        i(ADDIU, 0, 9, 0x2222),
        c1move(4, 8, 4),  // mtc1 t0, f4
        c1move(4, 9, 5),  // mtc1 t1, f5 -> high half of f4
        c1move(0, 10, 5), // mfc1 t2, f5
        c1move(1, 11, 5), // dmfc1 t3, f5 -> f4 pair
    ];
    let (mut cpu, mut bus) = setup(&p);
    cpu.cop0_write(reg::STATUS, 0x3000_0000); // CU1, FR = 0
    run_prog(&mut cpu, &mut bus, p.len());
    assert_eq!(cpu.fpr[4], 0x0000_2222_0000_1111);
    assert_eq!(cpu.gpr[10], 0x2222);
    assert_eq!(cpu.gpr[11], 0x0000_2222_0000_1111);
}

#[test]
fn half_mode_double_arith_uses_even_pairs() {
    let p = [fop(17, 0, 2, 0, 4)]; // add.d f4, f0, f2
    let (mut cpu, mut bus) = setup(&p);
    cpu.cop0_write(reg::STATUS, 0x3000_0000);
    cpu.fpr[0] = d(1.5);
    cpu.fpr[2] = d(2.25);
    run_prog(&mut cpu, &mut bus, p.len());
    assert_eq!(f64::from_bits(cpu.fpr[4]), 3.75);
}

#[test]
fn mov_keeps_cause_bits() {
    let p = [fop(16, 3, 2, 1, 3), fop(16, 6, 0, 3, 4)];
    let cpu = fp_run(&p, |c| {
        c.fpr[1] = s(1.0);
        c.fpr[2] = s(3.0);
    });
    assert_eq!((cpu.fcr31 >> 12) & 0x3F, FI);
    assert_eq!(cpu.fpr[4] as u32, cpu.fpr[3] as u32);
}

#[test]
fn conversions_through_the_cpu() {
    let p = [
        fop(16, 0x0D, 0, 1, 2), // trunc.w.s f2, f1
        fop(20, 0x21, 0, 2, 3), // cvt.d.w f3, f2
        fop(17, 0x20, 0, 3, 4), // cvt.s.d f4, f3
        fop(16, 0x25, 0, 1, 5), // cvt.l.s f5, f1 (RN)
    ];
    let cpu = fp_run(&p, |c| c.fpr[1] = s(-7.75));
    assert_eq!(cpu.fpr[2] as u32 as i32, -7);
    assert_eq!(f64::from_bits(cpu.fpr[3]), -7.0);
    assert_eq!(f32::from_bits(cpu.fpr[4] as u32), -7.0);
    assert_eq!(cpu.fpr[5] as i64, -8);
}

#[test]
fn fpu_load_store() {
    let p = [
        i(LWC1, 28, 1, 0x200),
        i(LDC1, 28, 2, 0x208),
        i(0x39, 28, 1, 0x210),
        i(0x3D, 28, 2, 0x218),
    ];
    let (mut cpu, mut bus) = setup(&p);
    bus.w32(0x200, 0x3F80_0000);
    bus.w64(0x208, 0x4000_0000_0000_0000);
    run_prog(&mut cpu, &mut bus, p.len());
    assert_eq!(cpu.fpr[1] as u32, 0x3F80_0000);
    assert_eq!(cpu.fpr[2], 0x4000_0000_0000_0000);
    assert_eq!(bus.r32(0x210), 0x3F80_0000);
    assert_eq!(bus.r64(0x218), 0x4000_0000_0000_0000);
}

#[test]
fn fpu_op_latency() {
    // Stalls follow the documented latencies minus the two overlapped
    // stages; multiply/divide/sqrt and int->float conversions skip the
    // array for zero (or other non-normal) operands.
    let p = [
        fop(16, 3, 2, 1, 3),    // div.s f3, f1, f2
        fop(17, 3, 2, 0, 4),    // div.d f4, f0, f2
        fop(16, 0, 2, 1, 3),    // add.s
        fop(17, 3, 2, 6, 4),    // div.d f4, f6(=0), f2
        fop(16, 2, 2, 1, 3),    // mul.s
        fop(16, 0x0A, 0, 1, 3), // ceil.l.s
        fop(20, 0x21, 0, 7, 3), // cvt.d.w of 0
        fop(16, 0x05, 0, 1, 3), // abs.s
    ];
    let (mut cpu, mut bus) = setup(&p);
    cpu.fpr[1] = s(1.0);
    cpu.fpr[2] = s(3.0);
    cpu.fpr[0] = d(1.0);
    cpu.fpr[6] = 0;
    cpu.fpr[7] = 0;
    assert_eq!(cpu.step(&mut bus), 28);
    cpu.fpr[2] = d(3.0);
    assert_eq!(cpu.step(&mut bus), 57);
    cpu.fpr[2] = s(3.0);
    assert_eq!(cpu.step(&mut bus), 2);
    cpu.fpr[2] = d(3.0);
    assert_eq!(cpu.step(&mut bus), 1);
    cpu.fpr[2] = s(3.0);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.step(&mut bus), 1);
    assert_eq!(cpu.step(&mut bus), 1);
}
