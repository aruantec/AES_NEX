//! ARM-state handlers (also used by the translated Thumb instructions)
//! and the kind dispatcher.

use crate::cache::Inst;
use crate::decode::k;
use crate::{Arm11, Bus, Cp15, T_BIT, bank_of, flow, valid_mode};

macro_rules! dispatch {
    ($s:ident, $b:ident, $op:ident, $kind:expr; [$($n:literal)*]; $($rest:tt)*) => {
        match $kind {
            $( $n => $s.dp::<B, { $n & 15 }, { $n & 16 != 0 }, { $n >> 5 }>($b, $op), )*
            $($rest)*
        }
    };
}

/// Barrel shifter with an immediate amount (LSR/ASR #0 = #32, ROR #0 =
/// RRX). Returns (value, carry out).
#[inline(always)]
pub(crate) fn shift_imm(kind: u32, amount: u32, v: u32, c: bool) -> (u32, bool) {
    match kind {
        0 => {
            if amount == 0 {
                (v, c)
            } else {
                (v << amount, (v >> (32 - amount)) & 1 != 0)
            }
        }
        1 => {
            if amount == 0 {
                (0, v >> 31 != 0)
            } else {
                (v >> amount, (v >> (amount - 1)) & 1 != 0)
            }
        }
        2 => {
            if amount == 0 {
                (((v as i32) >> 31) as u32, v >> 31 != 0)
            } else {
                (((v as i32) >> amount) as u32, (v >> (amount - 1)) & 1 != 0)
            }
        }
        _ => {
            if amount == 0 {
                ((c as u32) << 31 | v >> 1, v & 1 != 0)
            } else {
                (v.rotate_right(amount), (v >> (amount - 1)) & 1 != 0)
            }
        }
    }
}

/// Barrel shifter with a register amount (low byte, 0..255).
#[inline(always)]
pub(crate) fn shift_reg(kind: u32, amount: u32, v: u32, c: bool) -> (u32, bool) {
    if amount == 0 {
        return (v, c);
    }
    match kind {
        0 => match amount {
            1..=31 => (v << amount, (v >> (32 - amount)) & 1 != 0),
            32 => (0, v & 1 != 0),
            _ => (0, false),
        },
        1 => match amount {
            1..=31 => (v >> amount, (v >> (amount - 1)) & 1 != 0),
            32 => (0, v >> 31 != 0),
            _ => (0, false),
        },
        2 => {
            if amount < 32 {
                (((v as i32) >> amount) as u32, (v >> (amount - 1)) & 1 != 0)
            } else {
                (((v as i32) >> 31) as u32, v >> 31 != 0)
            }
        }
        _ => {
            let r = amount & 31;
            if r == 0 {
                (v, v >> 31 != 0)
            } else {
                (v.rotate_right(r), (v >> (r - 1)) & 1 != 0)
            }
        }
    }
}

#[inline(always)]
fn sext24(op: u32) -> u32 {
    ((op << 8) as i32 >> 6) as u32
}

impl Arm11 {
    #[inline(always)]
    pub(crate) fn exec<B: Bus>(&mut self, bus: &mut B, inst: Inst) {
        let op = inst.op;
        dispatch!(self, bus, op, inst.kind;
            [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
             16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
             32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
             48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
             64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79
             80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95];
            k::B => {
                let t = self.r[15].wrapping_add(sext24(op));
                self.r[15] = t;
                self.flow = flow::BRANCH;
            }
            k::BL => {
                self.r[14] = self.r[15].wrapping_sub(4);
                let t = self.r[15].wrapping_add(sext24(op));
                self.r[15] = t;
                self.flow = flow::BRANCH;
            }
            k::BX => {
                let t = self.r[(op & 15) as usize];
                self.branch_x(t);
            }
            k::BLX_REG => {
                let t = self.r[(op & 15) as usize];
                let lr = self.next_pc() | (self.ctl & T_BIT != 0) as u32;
                self.r[14] = lr;
                self.branch_x(t);
            }
            k::BLX_IMM => {
                self.r[14] = self.r[15].wrapping_sub(4);
                let t = self.r[15].wrapping_add(sext24(op)).wrapping_add((op >> 23) & 2);
                self.ctl |= T_BIT;
                self.r[15] = t;
                self.flow = flow::BRANCH;
            }
            k::MRS => self.mrs(op),
            k::MSR_REG => {
                let v = self.r[(op & 15) as usize];
                self.msr(op, v);
            }
            k::MSR_IMM => {
                let v = (op & 0xFF).rotate_right((op >> 7) & 30);
                self.msr(op, v);
            }
            k::HINT => self.hint(bus, op & 0xFF),
            k::CLZ => {
                self.r[((op >> 12) & 15) as usize] = self.r[(op & 15) as usize].leading_zeros();
            }
            k::QADDSUB => self.qaddsub(op),
            k::BKPT => self.bkpt((op >> 4) & 0xFFF0 | (op & 0xF)),
            k::SMLAXY => self.smlaxy(op),
            k::MUL => self.mul(op),
            k::MULL => self.mull(op),
            k::UMAAL => {
                let lo = ((op >> 12) & 15) as usize;
                let hi = ((op >> 16) & 15) as usize;
                let res = self.r[(op & 15) as usize] as u64 * self.r[((op >> 8) & 15) as usize] as u64
                    + self.r[hi] as u64
                    + self.r[lo] as u64;
                self.r[lo] = res as u32;
                self.r[hi] = (res >> 32) as u32;
            }
            k::SWP => self.swp(bus, op),
            k::LDREX => self.ldrex(bus, op),
            k::STREX => self.strex(bus, op),
            k::LDRH => self.ldst_x::<B, 0>(bus, op),
            k::STRH => self.ldst_x::<B, 1>(bus, op),
            k::LDRSB => self.ldst_x::<B, 2>(bus, op),
            k::LDRSH => self.ldst_x::<B, 3>(bus, op),
            k::LDRD => self.ldst_x::<B, 4>(bus, op),
            k::STRD => self.ldst_x::<B, 5>(bus, op),
            k::LDR_IMM => self.ldst::<B, true, false, false>(bus, op),
            k::STR_IMM => self.ldst::<B, false, false, false>(bus, op),
            k::LDRB_IMM => self.ldst::<B, true, true, false>(bus, op),
            k::STRB_IMM => self.ldst::<B, false, true, false>(bus, op),
            k::LDR_REG => self.ldst::<B, true, false, true>(bus, op),
            k::STR_REG => self.ldst::<B, false, false, true>(bus, op),
            k::LDRB_REG => self.ldst::<B, true, true, true>(bus, op),
            k::STRB_REG => self.ldst::<B, false, true, true>(bus, op),
            k::LDM => self.ldm(bus, op),
            k::STM => self.stm(bus, op),
            k::SVC => self.svc(bus, op & 0x00FF_FFFF),
            k::CP15 => {
                let reg = Cp15 {
                    crn: ((op >> 16) & 15) as u8,
                    op1: ((op >> 21) & 7) as u8,
                    crm: (op & 15) as u8,
                    op2: ((op >> 5) & 7) as u8,
                };
                let rt = ((op >> 12) & 15) as usize;
                if !self.cp15_access(bus, reg, rt, op & (1 << 20) != 0) {
                    self.undefined(op);
                }
            }
            k::CP15_64 => self.cp15_64(bus, op),
            k::VFP_DP => self.vfp_dp(op),
            k::VFP_REG => self.vfp_reg(op),
            k::VFP_LS => self.vfp_ls(bus, op),
            k::VFP_MOV2 => self.vfp_mov2(op),
            k::CPS => self.cps(op),
            k::SETEND => {
                self.ctl = (self.ctl & !crate::E_BIT) | (op & crate::E_BIT);
            }
            k::CLREX => {
                self.excl = None;
                bus.clear_exclusive(self.core_id());
            }
            k::NOP => {}
            k::RFE => self.rfe(bus, op),
            k::SRS => self.srs(bus, op),
            k::PAR => self.parallel(op),
            k::PKH => self.pkh(op),
            k::EXTEND => self.extend(op),
            k::SEL => self.sel(op),
            k::SAT => self.sat(op),
            k::SAT16 => self.sat16(op),
            k::REV => self.rev(op),
            k::SMLAD => self.smlad(op),
            k::SMLALD => self.smlald(op),
            k::SMMUL => self.smmul(op),
            k::USAD8 => self.usad8(op),
            k::T_BCOND | k::T_B => {
                let t = self.r[15].wrapping_add(op);
                self.r[15] = t;
                self.flow = flow::BRANCH;
            }
            k::T_BL_HI => {
                self.r[14] = self.r[15].wrapping_add(op);
            }
            k::T_BL_LO => {
                let t = self.r[14].wrapping_add(op);
                self.r[14] = self.r[15].wrapping_sub(2) | 1;
                self.r[15] = t & !1;
                self.flow = flow::BRANCH;
            }
            k::T_BLX_LO => {
                let t = self.r[14].wrapping_add(op) & !3;
                self.r[14] = self.r[15].wrapping_sub(2) | 1;
                self.ctl &= !T_BIT;
                self.r[15] = t;
                self.flow = flow::BRANCH;
            }
            k::T_LDR_PC => {
                let a = (self.r[15] & !3).wrapping_add(op & 0xFFFF);
                match self.ld32(bus, a) {
                    Ok(v) => self.r[(op >> 16) as usize] = v,
                    Err(f) => self.data_abort(bus, f),
                }
            }
            k::T_ADD_PC => {
                self.r[(op >> 16) as usize] = (self.r[15] & !3).wrapping_add(op & 0xFFFF);
            }
            _ => self.undefined(op),
        );
    }

    // ---- data processing ----

    #[inline(always)]
    pub(crate) fn add_flags(&mut self, a: u32, b: u32, cin: bool) -> u32 {
        let (r1, c1) = a.overflowing_add(b);
        let (r, c2) = r1.overflowing_add(cin as u32);
        self.c = c1 | c2;
        self.v = ((a ^ r) & (b ^ r)) >> 31 != 0;
        self.set_nz(r);
        r
    }

    #[inline(always)]
    fn dp<B: Bus, const OPC: u32, const S: bool, const SHAPE: u32>(
        &mut self,
        bus: &mut B,
        op: u32,
    ) {
        let _ = bus;
        let rn = ((op >> 16) & 15) as usize;
        let rd = ((op >> 12) & 15) as usize;
        let logical = matches!(OPC, 0 | 1 | 8 | 9 | 12 | 13 | 14 | 15);
        let (b, sc) = match SHAPE {
            0 => {
                let rot = (op >> 7) & 30;
                let v = (op & 0xFF).rotate_right(rot);
                let c = if S && logical && rot != 0 {
                    v >> 31 != 0
                } else {
                    self.c
                };
                (v, c)
            }
            1 => {
                let rm = self.r[(op & 15) as usize];
                let amount = (op >> 7) & 31;
                let kind = (op >> 5) & 3;
                if !(S && logical) {
                    // Carry out unused: plain shifts.
                    let v = match kind {
                        0 => rm << amount,
                        1 => {
                            if amount == 0 {
                                0
                            } else {
                                rm >> amount
                            }
                        }
                        2 => ((rm as i32) >> if amount == 0 { 31 } else { amount }) as u32,
                        _ => {
                            if amount == 0 {
                                (self.c as u32) << 31 | rm >> 1
                            } else {
                                rm.rotate_right(amount)
                            }
                        }
                    };
                    (v, self.c)
                } else {
                    shift_imm(kind, amount, rm, self.c)
                }
            }
            _ => {
                let amount = self.r[((op >> 8) & 15) as usize] & 0xFF;
                let m = (op & 15) as usize;
                let mv = if m == 15 {
                    self.r[15].wrapping_add(4)
                } else {
                    self.r[m]
                };
                shift_reg((op >> 5) & 3, amount, mv, self.c)
            }
        };
        let a = if SHAPE == 2 && rn == 15 {
            self.r[15].wrapping_add(4)
        } else {
            self.r[rn]
        };
        let res = match OPC {
            0 | 8 => a & b,
            1 | 9 => a ^ b,
            2 | 10 => {
                if S {
                    self.add_flags(a, !b, true)
                } else {
                    a.wrapping_sub(b)
                }
            }
            3 => {
                if S {
                    self.add_flags(b, !a, true)
                } else {
                    b.wrapping_sub(a)
                }
            }
            4 | 11 => {
                if S {
                    self.add_flags(a, b, false)
                } else {
                    a.wrapping_add(b)
                }
            }
            5 => {
                let c = self.c;
                if S {
                    self.add_flags(a, b, c)
                } else {
                    a.wrapping_add(b).wrapping_add(c as u32)
                }
            }
            6 => {
                let c = self.c;
                if S {
                    self.add_flags(a, !b, c)
                } else {
                    a.wrapping_sub(b).wrapping_sub(!c as u32)
                }
            }
            7 => {
                let c = self.c;
                if S {
                    self.add_flags(b, !a, c)
                } else {
                    b.wrapping_sub(a).wrapping_sub(!c as u32)
                }
            }
            12 => a | b,
            13 => b,
            14 => a & !b,
            _ => !b,
        };
        if S && logical {
            self.set_nz(res);
            self.c = sc;
        }
        if (8..=11).contains(&OPC) {
            return;
        }
        if rd == 15 {
            self.dp_write_pc(res, S);
        } else {
            self.r[rd] = res;
        }
    }

    /// Data-processing write to r15; with S, an exception return.
    #[cold]
    fn dp_write_pc(&mut self, v: u32, s: bool) {
        if s && bank_of(self.ctl) != 0 {
            let spsr = self.spsr();
            self.write_cpsr_masked(spsr, 0xF, true);
        }
        self.branch(v);
    }

    // ---- PSR transfer ----

    fn mrs(&mut self, op: u32) {
        let v = if op & (1 << 22) != 0 {
            self.spsr()
        } else {
            self.cpsr()
        };
        self.r[((op >> 12) & 15) as usize] = v;
    }

    fn msr(&mut self, op: u32, v: u32) {
        let mask = (op >> 16) & 15;
        if op & (1 << 22) != 0 {
            let b = bank_of(self.ctl);
            if b != 0 {
                let mut bits = 0u32;
                for i in 0..4 {
                    if mask & (1 << i) != 0 {
                        bits |= 0xFF << (8 * i);
                    }
                }
                let s = self.spsr();
                self.set_spsr((s & !bits) | (v & bits));
            }
            return;
        }
        self.write_cpsr_masked(v, mask, false);
        if mask & 3 != 0 {
            self.flow = flow::SYNC;
        }
    }

    fn cps(&mut self, op: u32) {
        if !self.privileged() {
            return;
        }
        let imod = (op >> 18) & 3;
        let bits = op & 0x1C0;
        match imod {
            2 => self.ctl &= !bits,
            3 => self.ctl |= bits,
            _ => {}
        }
        if op & (1 << 17) != 0 && valid_mode(op) {
            self.switch_mode(op & 0x1F);
        }
        self.flow = flow::SYNC;
    }

    // ---- multiplies ----

    fn mul(&mut self, op: u32) {
        let rd = ((op >> 16) & 15) as usize;
        let mut res = self.r[(op & 15) as usize].wrapping_mul(self.r[((op >> 8) & 15) as usize]);
        if op & (1 << 21) != 0 {
            res = res.wrapping_add(self.r[((op >> 12) & 15) as usize]);
        }
        if op & (1 << 20) != 0 {
            self.set_nz(res);
        }
        self.r[rd] = res;
    }

    fn mull(&mut self, op: u32) {
        let hi = ((op >> 16) & 15) as usize;
        let lo = ((op >> 12) & 15) as usize;
        let rs = self.r[((op >> 8) & 15) as usize];
        let rm = self.r[(op & 15) as usize];
        let mut res = if op & (1 << 22) != 0 {
            (rm as i32 as i64).wrapping_mul(rs as i32 as i64) as u64
        } else {
            rm as u64 * rs as u64
        };
        if op & (1 << 21) != 0 {
            res = res.wrapping_add((self.r[hi] as u64) << 32 | self.r[lo] as u64);
        }
        if op & (1 << 20) != 0 {
            self.n = (res as i64) < 0;
            self.z = res == 0;
        }
        self.r[lo] = res as u32;
        self.r[hi] = (res >> 32) as u32;
    }

    /// SMLA<x><y>, SMLAW<y>, SMULW<y>, SMLAL<x><y>, SMUL<x><y>.
    fn smlaxy(&mut self, op: u32) {
        let rd = ((op >> 16) & 15) as usize;
        let rn = ((op >> 12) & 15) as usize;
        let rs = self.r[((op >> 8) & 15) as usize];
        let rm = self.r[(op & 15) as usize];
        let half = |v: u32, top: bool| -> i32 {
            if top {
                (v as i32) >> 16
            } else {
                v as i16 as i32
            }
        };
        let x = op & (1 << 5) != 0;
        let y = op & (1 << 6) != 0;
        match (op >> 21) & 3 {
            0 => {
                let p = half(rm, x) * half(rs, y);
                let (r, o) = p.overflowing_add(self.r[rn] as i32);
                self.q |= o;
                self.r[rd] = r as u32;
            }
            1 => {
                let p = ((rm as i32 as i64 * half(rs, y) as i64) >> 16) as i32;
                if x {
                    self.r[rd] = p as u32;
                } else {
                    let (r, o) = p.overflowing_add(self.r[rn] as i32);
                    self.q |= o;
                    self.r[rd] = r as u32;
                }
            }
            2 => {
                let p = (half(rm, x) * half(rs, y)) as i64 as u64;
                let acc = (self.r[rd] as u64) << 32 | self.r[rn] as u64;
                let r = acc.wrapping_add(p);
                self.r[rn] = r as u32;
                self.r[rd] = (r >> 32) as u32;
            }
            _ => {
                self.r[rd] = (half(rm, x) * half(rs, y)) as u32;
            }
        }
    }

    // ---- saturating add / subtract ----

    fn qaddsub(&mut self, op: u32) {
        let rd = ((op >> 12) & 15) as usize;
        let a = self.r[(op & 15) as usize] as i32;
        let mut b = self.r[((op >> 16) & 15) as usize] as i32;
        if op & (1 << 22) != 0 {
            b = self.sat_i64(b as i64 * 2);
        }
        let r = if op & (1 << 21) != 0 {
            self.sat_i64(a as i64 - b as i64)
        } else {
            self.sat_i64(a as i64 + b as i64)
        };
        self.r[rd] = r as u32;
    }

    /// Signed 32-bit saturation, setting Q when it clips.
    #[inline]
    pub(crate) fn sat_i64(&mut self, v: i64) -> i32 {
        if v > i32::MAX as i64 {
            self.q = true;
            i32::MAX
        } else if v < i32::MIN as i64 {
            self.q = true;
            i32::MIN
        } else {
            v as i32
        }
    }

    // ---- loads / stores ----

    #[inline(always)]
    fn ldst<B: Bus, const L: bool, const BYTE: bool, const REG: bool>(
        &mut self,
        bus: &mut B,
        op: u32,
    ) {
        let rn = ((op >> 16) & 15) as usize;
        let rd = ((op >> 12) & 15) as usize;
        let off = if REG {
            shift_imm(
                (op >> 5) & 3,
                (op >> 7) & 31,
                self.r[(op & 15) as usize],
                self.c,
            )
            .0
        } else {
            op & 0xFFF
        };
        let base = self.r[rn];
        let moved = if op & (1 << 23) != 0 {
            base.wrapping_add(off)
        } else {
            base.wrapping_sub(off)
        };
        let pre = op & (1 << 24) != 0;
        let addr = if pre { moved } else { base };
        let wb = (!pre || op & (1 << 21) != 0) && rn != 15;
        if L {
            let r = if BYTE {
                self.ld8(bus, addr)
            } else {
                self.ld32(bus, addr)
            };
            match r {
                Ok(v) => {
                    if wb {
                        self.r[rn] = moved;
                    }
                    if rd == 15 {
                        self.branch_x(v);
                    } else {
                        self.r[rd] = v;
                    }
                }
                Err(f) => self.data_abort(bus, f),
            }
        } else {
            let v = self.r[rd];
            let r = if BYTE {
                self.st8(bus, addr, v)
            } else {
                self.st32(bus, addr, v)
            };
            match r {
                Ok(()) => {
                    if wb {
                        self.r[rn] = moved;
                    }
                }
                Err(f) => self.data_abort(bus, f),
            }
        }
    }

    /// Extra loads / stores: 0 LDRH, 1 STRH, 2 LDRSB, 3 LDRSH, 4 LDRD,
    /// 5 STRD.
    #[inline(always)]
    fn ldst_x<B: Bus, const KIND: u32>(&mut self, bus: &mut B, op: u32) {
        let rn = ((op >> 16) & 15) as usize;
        let rd = ((op >> 12) & 15) as usize;
        let off = if op & (1 << 22) != 0 {
            (op >> 4) & 0xF0 | (op & 0xF)
        } else {
            self.r[(op & 15) as usize]
        };
        let base = self.r[rn];
        let moved = if op & (1 << 23) != 0 {
            base.wrapping_add(off)
        } else {
            base.wrapping_sub(off)
        };
        let pre = op & (1 << 24) != 0;
        let addr = if pre { moved } else { base };
        let wb = (!pre || op & (1 << 21) != 0) && rn != 15;
        if KIND >= 4 && (rd & 1 != 0 || rd == 14) {
            self.undefined(op);
            return;
        }
        let r = match KIND {
            0 => self.ld16(bus, addr).map(Some),
            1 => self.st16(bus, addr, self.r[rd]).map(|_| None),
            2 => self.ld8(bus, addr).map(|v| Some(v as i8 as i32 as u32)),
            3 => self.ld16s(bus, addr).map(Some),
            4 => match self.ld32a(bus, addr) {
                Ok(lo) => match self.ld32a(bus, addr.wrapping_add(4)) {
                    Ok(hi) => {
                        self.r[rd] = lo;
                        self.r[rd + 1] = hi;
                        Ok(None)
                    }
                    Err(f) => Err(f),
                },
                Err(f) => Err(f),
            },
            _ => {
                let (lo, hi) = (self.r[rd], self.r[rd + 1]);
                match self.st32a(bus, addr, lo) {
                    Ok(()) => self.st32a(bus, addr.wrapping_add(4), hi).map(|_| None),
                    Err(f) => Err(f),
                }
            }
        };
        match r {
            Ok(v) => {
                if wb {
                    self.r[rn] = moved;
                }
                if let Some(v) = v {
                    if rd == 15 {
                        self.branch_x(v);
                    } else {
                        self.r[rd] = v;
                    }
                }
            }
            Err(f) => self.data_abort(bus, f),
        }
    }

    /// LDRSH.
    #[inline(always)]
    fn ld16s<B: Bus>(&self, bus: &mut B, a: u32) -> Result<u32, crate::Fault> {
        if a & 1 != 0 && !self.unaligned && !self.strict_align {
            // Legacy: an odd address loads the signed byte.
            return self.ld8(bus, a).map(|v| v as i8 as i32 as u32);
        }
        self.ld16(bus, a).map(|v| v as i16 as i32 as u32)
    }

    fn swp<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let addr = self.r[((op >> 16) & 15) as usize];
        let rd = ((op >> 12) & 15) as usize;
        let src = self.r[(op & 15) as usize];
        let r = if op & (1 << 22) != 0 {
            self.ld8(bus, addr)
                .and_then(|v| self.st8(bus, addr, src).map(|_| v))
        } else {
            match self.word_addr(addr, false) {
                Ok(_) => self
                    .ld32(bus, addr)
                    .and_then(|v| self.st32(bus, addr & !3, src).map(|_| v)),
                Err(f) => Err(f),
            }
        };
        match r {
            Ok(v) => {
                if rd == 15 {
                    self.branch(v);
                } else {
                    self.r[rd] = v;
                }
            }
            Err(f) => self.data_abort(bus, f),
        }
    }

    fn ldrex<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let addr = self.r[((op >> 16) & 15) as usize];
        let rt = ((op >> 12) & 15) as usize;
        let size = match (op >> 21) & 3 {
            0 => 4,
            1 => 8,
            2 => 1,
            _ => 2,
        };
        if size == 8 && (rt & 1 != 0 || rt == 14) {
            self.undefined(op);
            return;
        }
        match self.ld_excl(bus, addr, size) {
            Ok(v) => {
                self.r[rt] = v as u32;
                if size == 8 {
                    self.r[rt + 1] = (v >> 32) as u32;
                }
            }
            Err(f) => self.data_abort(bus, f),
        }
    }

    fn strex<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let addr = self.r[((op >> 16) & 15) as usize];
        let rd = ((op >> 12) & 15) as usize;
        let rt = (op & 15) as usize;
        let size = match (op >> 21) & 3 {
            0 => 4,
            1 => 8,
            2 => 1,
            _ => 2,
        };
        if size == 8 && (rt & 1 != 0 || rt == 14) {
            self.undefined(op);
            return;
        }
        let v = if size == 8 {
            (self.r[rt + 1] as u64) << 32 | self.r[rt] as u64
        } else {
            self.r[rt] as u64
        };
        match self.st_excl(bus, addr, size, v) {
            Ok(stored) => self.r[rd] = !stored as u32,
            Err(f) => self.data_abort(bus, f),
        }
    }

    // ---- block transfers ----

    /// Start address and written-back base of a block transfer.
    #[inline(always)]
    fn block_addrs(op: u32, base: u32, count: u32) -> (u32, u32) {
        let span = count * 4;
        match (op >> 23) & 3 {
            0 => (
                base.wrapping_sub(span).wrapping_add(4),
                base.wrapping_sub(span),
            ), // DA
            1 => (base, base.wrapping_add(span)), // IA
            2 => (base.wrapping_sub(span), base.wrapping_sub(span)), // DB
            _ => (base.wrapping_add(4), base.wrapping_add(span)), // IB
        }
    }

    /// User-mode r8..r14 (LDM/STM with the S bit and no PC).
    fn user_reg(&self, i: usize) -> u32 {
        self.reg_in_mode(crate::mode::USER, i)
    }

    fn ldm<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rn = ((op >> 16) & 15) as usize;
        let list = op & 0xFFFF;
        if list == 0 {
            return;
        }
        let base = self.r[rn];
        let (mut addr, new_base) = Self::block_addrs(op, base, list.count_ones());
        let mut vals = [0u32; 16];
        let mut bits = list;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            match self.ld32a(bus, addr) {
                Ok(v) => vals[i] = v,
                Err(f) => {
                    self.data_abort(bus, f);
                    return;
                }
            }
            addr = addr.wrapping_add(4);
        }
        let user = op & (1 << 22) != 0;
        let with_pc = list & 0x8000 != 0;
        if op & (1 << 21) != 0 {
            self.r[rn] = new_base;
        }
        let mut bits = list & 0x7FFF;
        if user && !with_pc {
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.set_reg_in_mode(crate::mode::USER, i, vals[i]);
            }
            return;
        }
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.r[i] = vals[i];
        }
        if with_pc {
            if user {
                if bank_of(self.ctl) != 0 {
                    let spsr = self.spsr();
                    self.write_cpsr_masked(spsr, 0xF, true);
                }
                self.branch(vals[15]);
            } else {
                self.branch_x(vals[15]);
            }
        }
    }

    fn stm<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rn = ((op >> 16) & 15) as usize;
        let list = op & 0xFFFF;
        if list == 0 {
            return;
        }
        let base = self.r[rn];
        let (mut addr, new_base) = Self::block_addrs(op, base, list.count_ones());
        let user = op & (1 << 22) != 0;
        let mut bits = list;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let v = if user { self.user_reg(i) } else { self.r[i] };
            if let Err(f) = self.st32a(bus, addr, v) {
                self.data_abort(bus, f);
                return;
            }
            addr = addr.wrapping_add(4);
        }
        if op & (1 << 21) != 0 {
            self.r[rn] = new_base;
        }
    }

    fn rfe<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rn = ((op >> 16) & 15) as usize;
        let base = self.r[rn];
        let inc = op & (1 << 23) != 0;
        let higher = (op >> 24) & 1 == (op >> 23) & 1;
        let mut addr = if inc { base } else { base.wrapping_sub(8) };
        if higher {
            addr = addr.wrapping_add(4);
        }
        let pc = match self.ld32a(bus, addr) {
            Ok(v) => v,
            Err(f) => return self.data_abort(bus, f),
        };
        let psr = match self.ld32a(bus, addr.wrapping_add(4)) {
            Ok(v) => v,
            Err(f) => return self.data_abort(bus, f),
        };
        if op & (1 << 21) != 0 {
            self.r[rn] = if inc {
                base.wrapping_add(8)
            } else {
                base.wrapping_sub(8)
            };
        }
        self.write_cpsr_masked(psr, 0xF, true);
        self.branch(pc);
    }

    fn srs<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let m = op & 0x1F;
        if !valid_mode(m) {
            self.undefined(op);
            return;
        }
        let base = self.reg_in_mode(m, 13);
        let inc = op & (1 << 23) != 0;
        let higher = (op >> 24) & 1 == (op >> 23) & 1;
        let mut addr = if inc { base } else { base.wrapping_sub(8) };
        if higher {
            addr = addr.wrapping_add(4);
        }
        let lr = self.r[14];
        let spsr = self.spsr();
        if let Err(f) = self.st32a(bus, addr, lr) {
            return self.data_abort(bus, f);
        }
        if let Err(f) = self.st32a(bus, addr.wrapping_add(4), spsr) {
            return self.data_abort(bus, f);
        }
        if op & (1 << 21) != 0 {
            let nb = if inc {
                base.wrapping_add(8)
            } else {
                base.wrapping_sub(8)
            };
            self.set_reg_in_mode(m, 13, nb);
        }
    }

    // ---- coprocessor 15, 64-bit transfers ----

    fn cp15_64<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rt = ((op >> 12) & 15) as usize;
        let rt2 = ((op >> 16) & 15) as usize;
        let op1 = ((op >> 4) & 15) as u8;
        let crm = (op & 15) as u8;
        let priv_ = self.privileged();
        let core = self.core_id();
        if op & (1 << 20) != 0 {
            match bus.cp15_read64(core, op1, crm, priv_) {
                Some(v) => {
                    self.r[rt] = v as u32;
                    self.r[rt2] = (v >> 32) as u32;
                }
                None => self.undefined(op),
            }
        } else {
            let v = (self.r[rt2] as u64) << 32 | self.r[rt] as u64;
            if bus.cp15_write64(core, op1, crm, v, priv_) {
                self.flow = self.flow.max(flow::SYNC);
            } else {
                self.undefined(op);
            }
        }
    }
}
