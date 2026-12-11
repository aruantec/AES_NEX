//! VFP data processing, core <-> VFP register transfers and FPSCR access,
//! emitted inline.
//!
//! Arithmetic runs on the host's SSE unit under the FPSCR's rounding mode
//! (MXCSR switched around the SSE instructions only, see `jit/mod.rs`).
//! IEEE 754 rounds the same way on both sides, so the host's result is
//! the architecture's (`vfp/soft.rs`) whenever no flag but IXC can be
//! raised and no flush-to-zero / NaN rule applies. Instead of reading the
//! host's exception flags the code checks values:
//! - FPSCR.IXC is already set (the games run with it set: the flag is
//!   cumulative), so an inexact result changes nothing in the FPSCR;
//! - no operand is denormal (FZ flushes those and raises IDC);
//! - the result is a normal number outside the lowest binade (tininess is
//!   detected before rounding: an exact result just below the smallest
//!   normal that rounds up to it is an underflow, and FZ flushes it) and
//!   outside the highest one (directed rounding turns an overflow into
//!   the largest normal number), and not Inf / NaN (OFC, DZC, IOC, NaN
//!   propagation, default NaN);
//! - or the result is a zero that is exact: an addition's (exact
//!   cancellation; its sign follows the rounding mode as in IEEE 754), a
//!   square root's (of a zero), a product with a zero operand or a
//!   quotient with a zero dividend. Any other zero is an underflow.
//!
//! Everything else - FPEXC.EN clear, FPSCR.LEN / STRIDE != 0 (short
//! vectors), IXC clear, an operand or result the checks reject - calls
//! the interpreter's handler (`step`) for the whole instruction, which
//! has not changed any state at that point.

use super::super::x64::{Alu, Asm, Cc, Label, Mem, R, Sh, m, mi};
use super::super::{
    C_OFF, FPEXC_OFF, FPSCR_OFF, GUEST_MXCSR, N_OFF, PLAIN_MXCSR, V_OFF, VFP_S_OFF, Z_OFF, reg,
};
use super::Gen;
use crate::cache::Inst;
use crate::vfp::FPSCR_MASK;

/// FPEXC.EN.
const EN: u32 = 1 << 30;
const IXC: u32 = 1 << 4;
/// FPSCR.LEN and STRIDE.
const VECTOR: u32 = 0x0037_0000;
const RMODE: u32 = 0x00C0_0000;
const SIGN32: u32 = 0x8000_0000;

const ADDS: u8 = 0x58;
const MULS: u8 = 0x59;
const CVTS: u8 = 0x5A;
const SUBS: u8 = 0x5C;
const DIVS: u8 = 0x5E;
const SQRTS: u8 = 0x51;

/// sN or dN in the core.
fn loc(dbl: bool, i: usize) -> Mem {
    if dbl {
        m(R::Rbx, VFP_S_OFF + 8 * i as i32)
    } else {
        m(R::Rbx, VFP_S_OFF + 4 * i as i32)
    }
}

/// Single register number from a 4-bit field and its extra bit.
fn sreg(op: u32, field: u32, bit: u32) -> usize {
    ((((op >> field) & 15) << 1) | ((op >> bit) & 1)) as usize
}

/// Double register number (16 registers: the extra bit must be 0).
fn dreg(op: u32, field: u32, bit: u32) -> Option<usize> {
    ((op >> bit) & 1 == 0).then_some(((op >> field) & 15) as usize)
}

/// A register of the instruction's precision.
fn freg(dbl: bool, op: u32, field: u32, bit: u32) -> Option<usize> {
    if dbl {
        dreg(op, field, bit)
    } else {
        Some(sreg(op, field, bit))
    }
}

/// Flip the sign of the value in `r`.
fn negate(a: &mut Asm, dbl: bool, r: R) {
    if dbl {
        a.bt_ri(7, true, r, 63);
    } else {
        a.alu_ri(Alu::Xor, false, r, SIGN32 as i32);
    }
}

impl Gen<'_, '_> {
    /// To `slow` unless FPEXC.EN is set and FPSCR & `mask` == `want`.
    fn vfp_guard(&mut self, slow: Label, mask: u32, want: u32) {
        let a = &mut *self.a;
        a.test_mi(m(R::Rbx, FPEXC_OFF), EN);
        a.jcc(Cc::E, slow);
        if mask != 0 {
            a.mov_rm(false, R::R9, m(R::Rbx, FPSCR_OFF));
            a.alu_ri(Alu::And, false, R::R9, mask as i32);
            if want != 0 {
                a.alu_ri(Alu::Cmp, false, R::R9, want as i32);
            }
            a.jcc(Cc::Ne, slow);
        }
    }

    /// `ops` with the host rounding as FPSCR.RMode says (round to nearest
    /// is the plain setting: no switch).
    fn rounded(&mut self, ops: impl Fn(&mut Asm)) {
        let a = &mut *self.a;
        let nearest = a.label();
        let after = a.label();
        a.test_mi(m(R::Rbx, FPSCR_OFF), RMODE);
        a.jcc(Cc::E, nearest);
        a.mov_rm(false, R::R9, m(R::Rbx, FPSCR_OFF));
        a.shift_ri(Sh::Shr, false, R::R9, 22);
        a.alu_ri(Alu::And, false, R::R9, 3);
        a.mov_ri(R::R11, GUEST_MXCSR.as_ptr() as u64);
        a.ldmxcsr(Mem {
            base: R::R11,
            index: Some((R::R9, 4)),
            disp: 0,
        });
        ops(a);
        a.ldmxcsr(m(R::Rsp, PLAIN_MXCSR));
        a.jmp(after);
        a.bind(nearest);
        ops(a);
        a.bind(after);
    }

    /// To `slow` when the operand in `r` is denormal (doubles: or the
    /// smallest normal number, which the one-shift test includes).
    fn no_denormal(&mut self, dbl: bool, r: R, slow: Label) {
        let a = &mut *self.a;
        a.lea(
            dbl,
            R::R10,
            Mem {
                base: r,
                index: Some((r, 1)),
                disp: -2,
            },
        );
        if dbl {
            a.shift_ri(Sh::Shr, true, R::R10, 53);
            a.jcc(Cc::E, slow);
        } else {
            a.alu_ri(Alu::Cmp, false, R::R10, 0x00FF_FFFD);
            a.jcc(Cc::B, slow);
        }
    }

    /// To `slow` when the operand in `r` is a NaN.
    fn no_nan(&mut self, dbl: bool, r: R, slow: Label) {
        let a = &mut *self.a;
        a.lea(dbl, R::R10, mi(r, r, 0));
        if dbl {
            a.mov_ri(R::R11, 0xFFE0_0000_0000_0000);
            a.alu_rr(Alu::Cmp, true, R::R10, R::R11);
        } else {
            a.alu_ri(Alu::Cmp, false, R::R10, 0xFF00_0000u32 as i32);
        }
        a.jcc(Cc::A, slow);
    }

    /// To `special` unless the result in `r` is a normal number with a
    /// biased exponent in 2 ..= max - 2.
    fn safe_result(&mut self, dbl: bool, r: R, special: Label) {
        let a = &mut *self.a;
        a.lea(dbl, R::R10, mi(r, r, 0));
        if dbl {
            a.shift_ri(Sh::Shr, true, R::R10, 53);
            a.alu_ri(Alu::Sub, false, R::R10, 2);
            a.alu_ri(Alu::Cmp, false, R::R10, 0x7FC);
        } else {
            a.alu_ri(Alu::Sub, false, R::R10, 0x0200_0000);
            a.alu_ri(Alu::Cmp, false, R::R10, 0xFC00_0000u32 as i32);
        }
        a.jcc(Cc::Ae, special);
    }

    /// To `to` when `r` holds +-0.
    fn if_zero(&mut self, dbl: bool, r: R, to: Label) {
        let a = &mut *self.a;
        a.lea(dbl, R::R10, mi(r, r, 0));
        a.test_rr(dbl, R::R10, R::R10);
        a.jcc(Cc::E, to);
    }

    /// Load register `i` of the precision into `r`, to `slow` when it is
    /// denormal.
    fn operand(&mut self, dbl: bool, r: R, i: usize, slow: Label) {
        self.a.mov_rm(dbl, r, loc(dbl, i));
        self.no_denormal(dbl, r, slow);
    }

    /// The interpreter for the instruction at `slow` (the code before it
    /// jumps to `done` or falls into it); `done` after it.
    fn slow_path(&mut self, i: u32, inst: Inst, pcv: u32, slow: Label, done: Label) {
        self.a.bind(slow);
        self.fallback(i, inst, pcv);
        self.a.bind(done);
    }

    /// CDP 10 / 11: VFP data processing. False = not handled.
    pub(super) fn vfp_dp(&mut self, i: u32, inst: Inst, pcv: u32) -> bool {
        let op = inst.op;
        let dbl = op & 0x100 != 0;
        let opc = ((op >> 20) & 8) | ((op >> 19) & 4) | ((op >> 19) & 2) | ((op >> 6) & 1);
        if opc == 15 {
            return self.vfp_ext(i, inst, pcv, dbl);
        }
        if opc > 8 {
            return false;
        }
        let (Some(d), Some(n), Some(mr)) = (
            freg(dbl, op, 12, 22),
            freg(dbl, op, 16, 7),
            freg(dbl, op, 0, 5),
        ) else {
            return false;
        };
        let slow = self.a.label();
        let done = self.a.label();
        let ok = self.a.label();
        let special = self.a.label();
        self.vfp_guard(slow, VECTOR | IXC, IXC);
        self.operand(dbl, R::Rax, n, slow);
        self.operand(dbl, R::Rcx, mr, slow);
        if opc <= 3 {
            // VMLA / VMLS / VNMLS / VNMLA: the product rounded, then the
            // sum with the (negated) accumulator. acc - prod is
            // acc + (-prod) exactly (IEEE 754), in every rounding mode.
            self.operand(dbl, R::Rdx, d, slow);
            if opc & 2 != 0 {
                negate(self.a, dbl, R::Rdx);
            }
            let sum = if opc & 1 != 0 { SUBS } else { ADDS };
            self.rounded(|a| {
                a.movd_xr(dbl, 0, R::Rdx);
                a.movd_xr(dbl, 1, R::Rax);
                a.movd_xr(dbl, 2, R::Rcx);
                a.arith_xx(dbl, MULS, 1, 2);
                a.arith_xx(dbl, sum, 0, 1);
            });
            self.a.movd_rx(dbl, R::R8, 1);
            self.a.movd_rx(dbl, R::Rdx, 0);
            let prod_ok = self.a.label();
            let prod_special = self.a.label();
            self.safe_result(dbl, R::R8, prod_special);
            self.a.bind(prod_ok);
            self.safe_result(dbl, R::Rdx, special);
            self.a.bind(ok);
            self.a.mov_mr(dbl, loc(dbl, d), R::Rdx);
            self.a.jmp(done);
            // A zero product is exact when an operand is zero.
            self.a.bind(prod_special);
            self.a.lea(dbl, R::R10, mi(R::R8, R::R8, 0));
            self.a.test_rr(dbl, R::R10, R::R10);
            self.a.jcc(Cc::Ne, slow);
            self.if_zero(dbl, R::Rax, prod_ok);
            self.if_zero(dbl, R::Rcx, prod_ok);
            self.a.jmp(slow);
            // A zero sum is exact.
            self.a.bind(special);
            self.if_zero(dbl, R::Rdx, ok);
            self.slow_path(i, inst, pcv, slow, done);
            return true;
        }
        let sse = [MULS, MULS, ADDS, SUBS, DIVS][opc as usize - 4];
        self.rounded(|a| {
            a.movd_xr(dbl, 0, R::Rax);
            a.movd_xr(dbl, 1, R::Rcx);
            a.arith_xx(dbl, sse, 0, 1);
        });
        self.a.movd_rx(dbl, R::Rdx, 0);
        self.safe_result(dbl, R::Rdx, special);
        self.a.bind(ok);
        if opc == 5 {
            // VNMUL: the rounded product, negated.
            negate(self.a, dbl, R::Rdx);
        }
        self.a.mov_mr(dbl, loc(dbl, d), R::Rdx);
        self.a.jmp(done);
        self.a.bind(special);
        match opc {
            6 | 7 => {
                self.if_zero(dbl, R::Rdx, ok);
            }
            _ => {
                // Products: a zero operand; quotients: a zero dividend.
                self.a.lea(dbl, R::R10, mi(R::Rdx, R::Rdx, 0));
                self.a.test_rr(dbl, R::R10, R::R10);
                self.a.jcc(Cc::Ne, slow);
                self.if_zero(dbl, R::Rax, ok);
                if opc != 8 {
                    self.if_zero(dbl, R::Rcx, ok);
                }
            }
        }
        self.slow_path(i, inst, pcv, slow, done);
        true
    }

    /// The extension opcodes (p:q:r:s = 1111).
    fn vfp_ext(&mut self, i: u32, inst: Inst, pcv: u32, dbl: bool) -> bool {
        let op = inst.op;
        let opc2 = (op >> 16) & 15;
        let nbit = (op >> 7) & 1;
        let slow = self.a.label();
        let done = self.a.label();
        match opc2 {
            0 | 1 => {
                // VMOV / VABS / VNEG / VSQRT.
                let (Some(d), Some(mr)) = (freg(dbl, op, 12, 22), freg(dbl, op, 0, 5)) else {
                    return false;
                };
                let kind = opc2 * 2 + nbit;
                if kind < 3 {
                    self.vfp_guard(slow, VECTOR, 0);
                    self.a.mov_rm(dbl, R::Rax, loc(dbl, mr));
                    match (kind, dbl) {
                        (1, false) => self.a.alu_ri(Alu::And, false, R::Rax, !SIGN32 as i32),
                        (1, true) => self.a.bt_ri(6, true, R::Rax, 63),
                        (2, _) => negate(self.a, dbl, R::Rax),
                        _ => {}
                    }
                    self.a.mov_mr(dbl, loc(dbl, d), R::Rax);
                    self.a.jmp(done);
                } else {
                    let ok = self.a.label();
                    let special = self.a.label();
                    self.vfp_guard(slow, VECTOR | IXC, IXC);
                    self.operand(dbl, R::Rax, mr, slow);
                    self.rounded(|a| {
                        a.movd_xr(dbl, 0, R::Rax);
                        a.arith_xx(dbl, SQRTS, 0, 0);
                    });
                    self.a.movd_rx(dbl, R::Rdx, 0);
                    self.safe_result(dbl, R::Rdx, special);
                    self.a.bind(ok);
                    self.a.mov_mr(dbl, loc(dbl, d), R::Rdx);
                    self.a.jmp(done);
                    // The root of a zero (Inf, NaN and negative operands
                    // never give one).
                    self.a.bind(special);
                    self.if_zero(dbl, R::Rdx, ok);
                }
            }
            4 | 5 => {
                // VCMP(E) Fd, Fm / #0: NaN operands (IOC) and denormal
                // ones (IDC with FZ) go to the interpreter, so no flag
                // can be raised here.
                let (Some(d), Some(mr)) = (freg(dbl, op, 12, 22), freg(dbl, op, 0, 5)) else {
                    return false;
                };
                self.vfp_guard(slow, 0, 0);
                self.a.mov_rm(dbl, R::Rax, loc(dbl, d));
                self.no_nan(dbl, R::Rax, slow);
                self.no_denormal(dbl, R::Rax, slow);
                if opc2 == 4 {
                    self.a.mov_rm(dbl, R::Rcx, loc(dbl, mr));
                    self.no_nan(dbl, R::Rcx, slow);
                    self.no_denormal(dbl, R::Rcx, slow);
                } else {
                    self.a.alu_rr(Alu::Xor, false, R::Rcx, R::Rcx);
                }
                let a = &mut *self.a;
                a.movd_xr(dbl, 0, R::Rax);
                a.movd_xr(dbl, 1, R::Rcx);
                a.ucomi_xx(dbl, 0, 1);
                // Greater 0010, equal 0110, less 1000.
                a.mov_ri(R::R8, 0x2000_0000);
                a.mov_ri(R::R9, 0x6000_0000);
                a.cmov(Cc::E, false, R::R8, R::R9);
                a.mov_ri(R::R9, 0x8000_0000);
                a.cmov(Cc::B, false, R::R8, R::R9);
                a.mov_rm(false, R::R9, m(R::Rbx, FPSCR_OFF));
                a.alu_ri(Alu::And, false, R::R9, 0x0FFF_FFFF);
                a.alu_rr(Alu::Or, false, R::R9, R::R8);
                a.mov_mr(false, m(R::Rbx, FPSCR_OFF), R::R9);
                a.jmp(done);
            }
            7 if nbit == 1 => {
                if dbl {
                    // VCVT.F32.F64 Sd, Dm: rounded.
                    let Some(mr) = dreg(op, 0, 5) else {
                        return false;
                    };
                    let d = sreg(op, 12, 22);
                    let ok = self.a.label();
                    let special = self.a.label();
                    self.vfp_guard(slow, IXC, IXC);
                    self.operand(true, R::Rax, mr, slow);
                    self.rounded(|a| {
                        a.movd_xr(true, 0, R::Rax);
                        a.arith_xx(true, CVTS, 0, 0);
                    });
                    self.a.movd_rx(false, R::Rdx, 0);
                    self.safe_result(false, R::Rdx, special);
                    self.a.bind(ok);
                    self.a.mov_mr(false, loc(false, d), R::Rdx);
                    self.a.jmp(done);
                    // A zero from a zero.
                    self.a.bind(special);
                    self.a.lea(false, R::R10, mi(R::Rdx, R::Rdx, 0));
                    self.a.test_rr(false, R::R10, R::R10);
                    self.a.jcc(Cc::Ne, slow);
                    self.if_zero(true, R::Rax, ok);
                } else {
                    // VCVT.F64.F32 Dd, Sm: exact for normal numbers and
                    // zeros.
                    let Some(d) = dreg(op, 12, 22) else {
                        return false;
                    };
                    let mr = sreg(op, 0, 5);
                    self.vfp_guard(slow, 0, 0);
                    self.operand(false, R::Rax, mr, slow);
                    let a = &mut *self.a;
                    a.lea(false, R::R10, mi(R::Rax, R::Rax, 0));
                    a.alu_ri(Alu::Cmp, false, R::R10, 0xFF00_0000u32 as i32);
                    a.jcc(Cc::Ae, slow);
                    a.movd_xr(false, 0, R::Rax);
                    a.arith_xx(false, CVTS, 0, 0);
                    a.movd_rx(true, R::Rdx, 0);
                    a.mov_mr(true, loc(true, d), R::Rdx);
                    a.jmp(done);
                }
            }
            8 => {
                // VCVT.F32/F64.U32/S32 from Sm (S32 when N).
                let mr = sreg(op, 0, 5);
                let Some(d) = freg(dbl, op, 12, 22) else {
                    return false;
                };
                if dbl {
                    // Exact.
                    self.vfp_guard(slow, 0, 0);
                } else {
                    self.vfp_guard(slow, IXC, IXC);
                }
                if nbit != 0 {
                    self.a.movsxd_rm(R::Rax, loc(false, mr));
                } else {
                    self.a.mov_rm(false, R::Rax, loc(false, mr));
                }
                if dbl {
                    self.a.cvt_int_xr(true, true, 0, R::Rax);
                } else {
                    self.rounded(|a| a.cvt_int_xr(false, true, 0, R::Rax));
                }
                self.a.movd_rx(dbl, R::Rdx, 0);
                self.a.mov_mr(dbl, loc(dbl, d), R::Rdx);
                self.a.jmp(done);
            }
            12 | 13 => {
                // VCVT(R).U32/S32 Sd, Fm (S32 for 13): N = toward zero,
                // else the FPSCR's mode. Out of range / NaN -> the
                // interpreter (saturation and IOC).
                let d = sreg(op, 12, 22);
                let Some(mr) = freg(dbl, op, 0, 5) else {
                    return false;
                };
                self.vfp_guard(slow, IXC, IXC);
                self.operand(dbl, R::Rax, mr, slow);
                if nbit != 0 {
                    self.a.movd_xr(dbl, 0, R::Rax);
                    self.a.cvt_x_int(dbl, true, true, R::Rdx, 0);
                } else {
                    self.rounded(|a| {
                        a.movd_xr(dbl, 0, R::Rax);
                        a.cvt_x_int(dbl, true, false, R::Rdx, 0);
                    });
                }
                let a = &mut *self.a;
                if opc2 == 13 {
                    a.movsxd(R::R10, R::Rdx);
                    a.alu_rr(Alu::Cmp, true, R::R10, R::Rdx);
                } else {
                    a.mov_rr(true, R::R10, R::Rdx);
                    a.shift_ri(Sh::Shr, true, R::R10, 32);
                }
                a.jcc(Cc::Ne, slow);
                a.mov_mr(false, loc(false, d), R::Rdx);
                a.jmp(done);
            }
            _ => return false,
        }
        self.slow_path(i, inst, pcv, slow, done);
        true
    }

    /// MRC / MCR 10 / 11: VMOV Sn <-> Rt, VMOV Dn[x] <-> Rt, VMRS / VMSR
    /// FPSCR (APSR_nzcv included). False = not handled.
    pub(super) fn vfp_reg(&mut self, i: u32, inst: Inst, pcv: u32) -> bool {
        let op = inst.op;
        let cp = (op >> 8) & 15;
        let opc1 = (op >> 21) & 7;
        let load = op & (1 << 20) != 0;
        let rt = (op >> 12) & 15;
        let fpscr_reg = cp == 10 && opc1 == 7;
        if rt == 15 && !(fpscr_reg && load) {
            return false;
        }
        let slot = match (cp, opc1) {
            (10, 7) => {
                if (op >> 16) & 15 != 1 {
                    return false;
                }
                m(R::Rbx, FPSCR_OFF)
            }
            (10, 0) => loc(false, sreg(op, 16, 7)),
            (11, 0) | (11, 1) => {
                let Some(n) = dreg(op, 16, 7) else {
                    return false;
                };
                loc(false, 2 * n + opc1 as usize)
            }
            _ => return false,
        };
        let slow = self.a.label();
        let done = self.a.label();
        self.vfp_guard(slow, 0, 0);
        let a = &mut *self.a;
        if load {
            a.mov_rm(false, R::Rax, slot);
            if rt == 15 {
                // VMRS APSR_nzcv, FPSCR.
                for (bit, off) in [(31, N_OFF), (30, Z_OFF), (29, C_OFF), (28, V_OFF)] {
                    a.bt_ri(4, false, R::Rax, bit);
                    a.setcc_m(Cc::B, m(R::Rbx, off));
                }
            } else {
                a.mov_mr(false, reg(rt as usize), R::Rax);
            }
        } else {
            a.mov_rm(false, R::Rax, reg(rt as usize));
            if fpscr_reg {
                a.alu_ri(Alu::And, false, R::Rax, FPSCR_MASK as i32);
            }
            a.mov_mr(false, slot, R::Rax);
        }
        self.a.jmp(done);
        self.slow_path(i, inst, pcv, slow, done);
        true
    }

    /// MCRR / MRRC 10 / 11: VMOV two core registers <-> two S registers
    /// or a D register. False = not handled.
    pub(super) fn vfp_mov2(&mut self, i: u32, inst: Inst, pcv: u32) -> bool {
        let op = inst.op;
        let rt = (op >> 12) & 15;
        let rt2 = (op >> 16) & 15;
        let load = op & (1 << 20) != 0;
        let first = if (op >> 8) & 15 == 10 {
            let mr = sreg(op, 0, 5);
            if mr == 31 {
                return false;
            }
            mr
        } else {
            let Some(mr) = dreg(op, 0, 5) else {
                return false;
            };
            2 * mr
        };
        if rt == 15 || rt2 == 15 || (load && rt == rt2) {
            return false;
        }
        let slow = self.a.label();
        let done = self.a.label();
        self.vfp_guard(slow, 0, 0);
        let a = &mut *self.a;
        for (k, r) in [(0, rt), (1, rt2)] {
            let s = loc(false, first + k);
            if load {
                a.mov_rm(false, R::Rax, s);
                a.mov_mr(false, reg(r as usize), R::Rax);
            } else {
                a.mov_rm(false, R::Rax, reg(r as usize));
                a.mov_mr(false, s, R::Rax);
            }
        }
        self.a.jmp(done);
        self.slow_path(i, inst, pcv, slow, done);
        true
    }
}
