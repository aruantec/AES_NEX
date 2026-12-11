//! Code generation for one block (see `jit/mod.rs` for the model).
//!
//! Every instruction either has an inline form here or calls `step`
//! (the interpreter's handler) with r15 set as the interpreter sets it.
//! ARM registers live in the core (`Arm11::r`), flags in its N / Z / C /
//! V bytes; nothing is cached in host registers across instructions, so
//! a helper call always sees the exact architectural state. VFP
//! arithmetic and transfers: `compile/vfp.rs`.

mod vfp;

use super::x64::{Alu, Asm, Cc, Label, Mem, R, Sh, m, mi};
use super::{
    ARGS, C_OFF, CTL_OFF, DIRTY_OFF, FPEXC_OFF, N_OFF, V_OFF, VFP_S_OFF, Z_OFF, link_index, reg,
};
use crate::cache::Inst;
use crate::decode::k;
use crate::{E_BIT, T_BIT};

pub(super) struct Ctx<'a> {
    /// Start address | Thumb.
    pub key: u32,
    pub insts: &'a [Inst],
    pub epilogue: u64,
    pub links: u64,
    /// Calls `step` with the core and bus as the first two arguments.
    pub step_thunk: u64,
    pub code_bits: u64,
    /// VFP data processing / transfers inline (else `step`).
    pub vfp: bool,
}

fn flag(off: i32) -> Mem {
    m(R::Rbx, off)
}

#[inline]
fn sext24(op: u32) -> u32 {
    ((op << 8) as i32 >> 6) as u32
}

struct Gen<'a, 'b> {
    a: &'a mut Asm,
    c: &'a Ctx<'b>,
    thumb: bool,
    /// Exits taken after a handler call: (label, instructions executed),
    /// emitted after the block's code.
    cold: Vec<(Label, u32)>,
}

impl Gen<'_, '_> {
    /// `dst` = ARM register `i` (r15 reads as `pcv`).
    fn load(&mut self, dst: R, i: u32, pcv: u32) {
        if i == 15 {
            self.a.mov_ri(dst, pcv as u64);
        } else {
            self.a.mov_rm(false, dst, reg(i as usize));
        }
    }

    fn store(&mut self, i: u32, src: R) {
        self.a.mov_mr(false, reg(i as usize), src);
    }

    /// Leave the generated code: `k` more instructions executed, r15
    /// already holds the resume address.
    fn exit(&mut self, k: u32) {
        if k != 0 {
            self.a.alu_ri(Alu::Add, true, R::Rbp, k as i32);
        }
        self.a.jmp_abs(self.c.epilogue);
    }

    /// Continue at `target` (state = `key & 1`) after `k` more executed
    /// instructions: straight into its code when it is compiled, fits the
    /// budget and no helper ran; else back to the dispatcher.
    fn exit_to(&mut self, k: u32, target: u32, key: u32) {
        if k != 0 {
            self.a.alu_ri(Alu::Add, true, R::Rbp, k as i32);
        }
        let back = self.a.label();
        self.a.alu8_mi(Alu::Cmp, m(R::Rbx, DIRTY_OFF), 0);
        self.a.jcc(Cc::Ne, back);
        let entry = self.c.links + (link_index(key) * 16) as u64;
        self.a.mov_ri(R::Rax, entry);
        self.a.alu_mi(Alu::Cmp, false, m(R::Rax, 0), key as i32);
        self.a.jcc(Cc::Ne, back);
        self.a.mov_rm(true, R::Rdx, m(R::Rax, 8));
        self.a.test_rr(true, R::Rdx, R::Rdx);
        self.a.jcc(Cc::E, back);
        self.a.mov_rm(false, R::Rcx, m(R::Rax, 4));
        self.a.alu_rr(Alu::Add, true, R::Rcx, R::Rbp);
        self.a.alu_rr(Alu::Cmp, true, R::Rcx, R::R15);
        self.a.jcc(Cc::A, back);
        self.a.jmp_r(R::Rdx);
        self.a.bind(back);
        self.a.mov_mi(false, reg(15), target as i32);
        self.a.jmp_abs(self.c.epilogue);
    }

    /// Jump to `skip` when condition `cond` fails.
    fn cond(&mut self, cond: u8, skip: Label) {
        let a = &mut *self.a;
        let test = |a: &mut Asm, off: i32| a.alu8_mi(Alu::Cmp, flag(off), 0);
        let nv = |a: &mut Asm| {
            a.movzx8_rm(R::Rax, flag(N_OFF));
            a.movzx8_rm(R::Rcx, flag(V_OFF));
            a.alu_rr(Alu::Cmp, false, R::Rax, R::Rcx);
        };
        match cond {
            0 | 1 => {
                test(a, Z_OFF);
                a.jcc(if cond == 0 { Cc::E } else { Cc::Ne }, skip);
            }
            2 | 3 => {
                test(a, C_OFF);
                a.jcc(if cond == 2 { Cc::E } else { Cc::Ne }, skip);
            }
            4 | 5 => {
                test(a, N_OFF);
                a.jcc(if cond == 4 { Cc::E } else { Cc::Ne }, skip);
            }
            6 | 7 => {
                test(a, V_OFF);
                a.jcc(if cond == 6 { Cc::E } else { Cc::Ne }, skip);
            }
            8 => {
                test(a, C_OFF);
                a.jcc(Cc::E, skip);
                test(a, Z_OFF);
                a.jcc(Cc::Ne, skip);
            }
            9 => {
                let pass = a.label();
                test(a, C_OFF);
                a.jcc(Cc::E, pass);
                test(a, Z_OFF);
                a.jcc(Cc::E, skip);
                a.bind(pass);
            }
            10 | 11 => {
                nv(a);
                a.jcc(if cond == 10 { Cc::Ne } else { Cc::E }, skip);
            }
            12 => {
                test(a, Z_OFF);
                a.jcc(Cc::Ne, skip);
                nv(a);
                a.jcc(Cc::Ne, skip);
            }
            13 => {
                let pass = a.label();
                test(a, Z_OFF);
                a.jcc(Cc::Ne, pass);
                nv(a);
                a.jcc(Cc::E, skip);
                a.bind(pass);
            }
            _ => {}
        }
    }

    /// The interpreter's handler for instruction `i` of the block.
    fn fallback(&mut self, i: u32, inst: Inst, pcv: u32) {
        let info = inst.kind as u64
            | (self.thumb as u64) << 8
            | (pure(inst.kind) as u64) << 9
            | (pcv as u64) << 32;
        self.a.mov_ri(ARGS[2], inst.op as u64);
        self.a.mov_ri(ARGS[3], info);
        self.a.call_rel(self.c.step_thunk);
        let out = self.a.label();
        self.a.test_rr(false, R::Rax, R::Rax);
        self.a.jcc(Cc::Ne, out);
        self.cold.push((out, i + 1));
    }

    /// N and Z from the x86 flags of a result.
    fn set_nz(&mut self) {
        self.a.setcc_m(Cc::S, flag(N_OFF));
        self.a.setcc_m(Cc::E, flag(Z_OFF));
    }

    /// C into the carry flag (`invert`: CF = !C, the borrow).
    fn carry_in(&mut self, invert: bool) {
        self.a.movzx8_rm(R::R8, flag(C_OFF));
        if invert {
            self.a.alu_ri(Alu::Cmp, false, R::R8, 1);
        } else {
            self.a.neg(false, R::R8);
        }
    }

    /// Data processing, shapes 0 (immediate) and 1 (register shifted by
    /// an immediate), Rd != 15. False = not handled.
    fn dp(&mut self, inst: Inst, pcv: u32) -> bool {
        let op = inst.op;
        let opc = (inst.kind & 15) as u32;
        let s = inst.kind & 16 != 0;
        let shape = inst.kind >> 5;
        let rn = (op >> 16) & 15;
        let rd = (op >> 12) & 15;
        let compare = (8..=11).contains(&opc);
        if rd == 15 && !compare {
            return false;
        }
        let logical = matches!(opc, 0 | 1 | 8 | 9 | 12 | 13 | 14 | 15);
        let need_c = s && logical;
        // Shifter carry: None = unchanged, Some(None) = in dl,
        // Some(Some(b)) = constant.
        let mut carry: Option<Option<bool>> = None;
        if shape == 2 {
            // Register shifted by register: rm reads PC + 12 here.
            if (op >> 8) & 15 == 15 {
                return false;
            }
            self.load(R::R11, op & 15, pcv.wrapping_add(4));
            self.a.movzx8_rm(R::Rcx, reg(((op >> 8) & 15) as usize));
            self.shift_by_reg((op >> 5) & 3, need_c);
            if need_c {
                carry = Some(None);
            }
            self.a.mov_rr(false, R::Rcx, R::R11);
            if !matches!(opc, 13 | 15) {
                self.load(R::Rax, rn, pcv.wrapping_add(4));
            }
        } else if shape == 0 {
            let rot = (op >> 7) & 30;
            let v = (op & 0xFF).rotate_right(rot);
            self.a.mov_ri(R::Rcx, v as u64);
            if need_c && rot != 0 {
                carry = Some(Some(v >> 31 != 0));
            }
        } else {
            let rm = op & 15;
            self.load(R::Rcx, rm, pcv);
            let amount = ((op >> 7) & 31) as u8;
            let kind = (op >> 5) & 3;
            let a = &mut *self.a;
            match (kind, amount) {
                (0, 0) => {}
                (0, n) => {
                    a.shift_ri(Sh::Shl, false, R::Rcx, n);
                    if need_c {
                        a.setcc(Cc::B, R::Rdx);
                        carry = Some(None);
                    }
                }
                (1, 0) | (2, 0) => {
                    if need_c {
                        a.mov_rr(false, R::Rdx, R::Rcx);
                        a.shift_ri(Sh::Shr, false, R::Rdx, 31);
                        carry = Some(None);
                    }
                    if kind == 1 {
                        a.alu_rr(Alu::Xor, false, R::Rcx, R::Rcx);
                    } else {
                        a.shift_ri(Sh::Sar, false, R::Rcx, 31);
                    }
                }
                (1, n) | (2, n) => {
                    let k = if kind == 1 { Sh::Shr } else { Sh::Sar };
                    a.shift_ri(k, false, R::Rcx, n);
                    if need_c {
                        a.setcc(Cc::B, R::Rdx);
                        carry = Some(None);
                    }
                }
                (_, 0) => {
                    // RRX.
                    a.movzx8_rm(R::Rdx, flag(C_OFF));
                    a.neg(false, R::Rdx);
                    a.shift_ri(Sh::Rcr, false, R::Rcx, 1);
                    if need_c {
                        a.setcc(Cc::B, R::Rdx);
                        carry = Some(None);
                    }
                }
                (_, n) => {
                    a.shift_ri(Sh::Ror, false, R::Rcx, n);
                    if need_c {
                        a.setcc(Cc::B, R::Rdx);
                        carry = Some(None);
                    }
                }
            }
        }
        if shape != 2 && !matches!(opc, 13 | 15) {
            self.load(R::Rax, rn, pcv);
        }
        let a = &mut *self.a;
        match opc {
            0 | 8 => a.alu_rr(Alu::And, false, R::Rax, R::Rcx),
            1 | 9 => a.alu_rr(Alu::Xor, false, R::Rax, R::Rcx),
            12 => a.alu_rr(Alu::Or, false, R::Rax, R::Rcx),
            13 => a.mov_rr(false, R::Rax, R::Rcx),
            14 => {
                a.not(false, R::Rcx);
                a.alu_rr(Alu::And, false, R::Rax, R::Rcx);
            }
            15 => {
                a.not(false, R::Rcx);
                a.mov_rr(false, R::Rax, R::Rcx);
            }
            2 | 10 => a.alu_rr(Alu::Sub, false, R::Rax, R::Rcx),
            3 => {
                a.alu_rr(Alu::Sub, false, R::Rcx, R::Rax);
                a.mov_rr(false, R::Rax, R::Rcx);
            }
            4 | 11 => a.alu_rr(Alu::Add, false, R::Rax, R::Rcx),
            5 => {
                self.carry_in(false);
                self.a.alu_rr(Alu::Adc, false, R::Rax, R::Rcx);
            }
            6 => {
                self.carry_in(true);
                self.a.alu_rr(Alu::Sbb, false, R::Rax, R::Rcx);
            }
            _ => {
                self.carry_in(true);
                self.a.alu_rr(Alu::Sbb, false, R::Rcx, R::Rax);
                self.a.mov_rr(false, R::Rax, R::Rcx);
            }
        }
        if s {
            if logical {
                self.a.test_rr(false, R::Rax, R::Rax);
                self.set_nz();
                match carry {
                    Some(Some(b)) => self.a.mov_mi8(flag(C_OFF), b as u8),
                    Some(None) => self.a.mov8_mr(flag(C_OFF), R::Rdx),
                    None => {}
                }
            } else {
                self.set_nz();
                let borrow = matches!(opc, 2 | 3 | 6 | 7 | 10);
                self.a
                    .setcc_m(if borrow { Cc::Ae } else { Cc::B }, flag(C_OFF));
                self.a.setcc_m(Cc::O, flag(V_OFF));
            }
        }
        if !compare {
            self.store(rd, R::Rax);
        }
        true
    }

    /// Loads / stores with an inline fast path (aligned, little-endian,
    /// fast-memory page, no code in the page for stores); anything else
    /// goes to the handler. `size` 1 / 2 / 4, `signed` for LDRSB / LDRSH.
    #[allow(clippy::too_many_arguments)]
    fn ldst(
        &mut self,
        i: u32,
        inst: Inst,
        pcv: u32,
        load: bool,
        size: u32,
        signed: bool,
        extra: bool,
    ) -> bool {
        let op = inst.op;
        let rn = (op >> 16) & 15;
        let rd = (op >> 12) & 15;
        if load && rd == 15 {
            return false;
        }
        // Offset into ecx.
        if extra {
            if op & (1 << 22) != 0 {
                self.a.mov_ri(R::Rcx, ((op >> 4) & 0xF0 | op & 0xF) as u64);
            } else {
                self.load(R::Rcx, op & 15, pcv);
            }
        } else if op & (1 << 25) == 0 {
            self.a.mov_ri(R::Rcx, (op & 0xFFF) as u64);
        } else {
            let amount = ((op >> 7) & 31) as u8;
            let kind = (op >> 5) & 3;
            self.load(R::Rcx, op & 15, pcv);
            let a = &mut *self.a;
            match (kind, amount) {
                (0, n) => {
                    if n != 0 {
                        a.shift_ri(Sh::Shl, false, R::Rcx, n);
                    }
                }
                (1, 0) => a.alu_rr(Alu::Xor, false, R::Rcx, R::Rcx),
                (1, n) => a.shift_ri(Sh::Shr, false, R::Rcx, n),
                (2, 0) => a.shift_ri(Sh::Sar, false, R::Rcx, 31),
                (2, n) => a.shift_ri(Sh::Sar, false, R::Rcx, n),
                (_, 0) => {
                    a.movzx8_rm(R::Rdx, flag(C_OFF));
                    a.neg(false, R::Rdx);
                    a.shift_ri(Sh::Rcr, false, R::Rcx, 1);
                }
                (_, n) => a.shift_ri(Sh::Ror, false, R::Rcx, n),
            }
        }
        self.load(R::Rax, rn, pcv);
        let up = op & (1 << 23) != 0;
        let pre = op & (1 << 24) != 0;
        let wb = (!pre || op & (1 << 21) != 0) && rn != 15;
        let a = &mut *self.a;
        // r8 = moved base, r9 = address.
        a.mov_rr(false, R::R8, R::Rax);
        a.alu_rr(if up { Alu::Add } else { Alu::Sub }, false, R::R8, R::Rcx);
        if pre {
            a.mov_rr(false, R::R9, R::R8);
        } else {
            a.mov_rr(false, R::R9, R::Rax);
        }
        self.access(
            i,
            inst,
            pcv,
            load,
            size,
            signed,
            rd,
            if wb { Some(rn) } else { None },
        );
        true
    }

    /// The access at r9 (address), with writeback of r8 to `wb`.
    #[allow(clippy::too_many_arguments)]
    fn access(
        &mut self,
        i: u32,
        inst: Inst,
        pcv: u32,
        load: bool,
        size: u32,
        signed: bool,
        rd: u32,
        wb: Option<u32>,
    ) {
        let slow = self.a.label();
        let done = self.a.label();
        let a = &mut *self.a;
        if size > 1 {
            a.test_ri(false, R::R9, size - 1);
            a.jcc(Cc::Ne, slow);
        }
        a.mov_rr(false, R::R10, R::R9);
        a.shift_ri(Sh::Shr, false, R::R10, 12);
        let table = if load { R::R13 } else { R::R14 };
        a.mov_rm(
            true,
            R::R11,
            Mem {
                base: table,
                index: Some((R::R10, 8)),
                disp: 0,
            },
        );
        a.test_rr(true, R::R11, R::R11);
        a.jcc(Cc::E, slow);
        if !load {
            a.mov_ri(R::Rax, self.c.code_bits);
            a.bt_mr(m(R::Rax, 0), R::R10);
            a.jcc(Cc::B, slow);
        }
        a.alu_ri(Alu::And, false, R::R9, 0xFFF);
        let at = mi(R::R11, R::R9, 0);
        if load {
            match (size, signed) {
                (1, false) => a.movzx8_rm(R::Rax, at),
                (1, true) => a.movsx8_rm32(R::Rax, at),
                (2, false) => a.movzx16_rm(R::Rax, at),
                (2, true) => a.movsx16_rm32(R::Rax, at),
                _ => a.mov_rm(false, R::Rax, at),
            }
        } else {
            self.load(R::Rcx, rd, pcv);
            let a = &mut *self.a;
            match size {
                1 => a.mov8_mr(at, R::Rcx),
                2 => a.mov16_mr(at, R::Rcx),
                _ => a.mov_mr(false, at, R::Rcx),
            }
        }
        if let Some(rn) = wb {
            self.store(rn, R::R8);
        }
        if load {
            self.store(rd, R::Rax);
        }
        self.a.jmp(done);
        self.a.bind(slow);
        self.fallback(i, inst, pcv);
        self.a.bind(done);
    }

    /// r11 shifted by cl (an amount 0..=255), kind 0 LSL .. 3 ROR, as
    /// the barrel shifter does; with `carry` the carry out goes to dl
    /// (C itself when the amount is 0).
    fn shift_by_reg(&mut self, kind: u32, carry: bool) {
        let a = &mut *self.a;
        let done = a.label();
        if carry {
            a.movzx8_rm(R::Rdx, flag(C_OFF));
        }
        a.test_rr(false, R::Rcx, R::Rcx);
        a.jcc(Cc::E, done);
        match kind {
            0 | 1 => {
                let big = a.label();
                a.alu_ri(Alu::Cmp, false, R::Rcx, 32);
                a.jcc(Cc::Ae, big);
                a.shift_rcl(if kind == 0 { Sh::Shl } else { Sh::Shr }, false, R::R11);
                if carry {
                    a.setcc(Cc::B, R::Rdx);
                }
                a.jmp(done);
                a.bind(big);
                if carry {
                    // 32: the last bit out (bit 0 / bit 31); more: 0.
                    // (The flags are still those of `cmp ecx, 32`.)
                    let eq = a.label();
                    let after = a.label();
                    a.jcc(Cc::E, eq);
                    a.alu_rr(Alu::Xor, false, R::Rdx, R::Rdx);
                    a.jmp(after);
                    a.bind(eq);
                    a.mov_rr(false, R::Rdx, R::R11);
                    if kind == 0 {
                        a.alu_ri(Alu::And, false, R::Rdx, 1);
                    } else {
                        a.shift_ri(Sh::Shr, false, R::Rdx, 31);
                    }
                    a.bind(after);
                }
                a.alu_rr(Alu::Xor, false, R::R11, R::R11);
            }
            2 => {
                let small = a.label();
                a.alu_ri(Alu::Cmp, false, R::Rcx, 32);
                a.jcc(Cc::B, small);
                a.mov_ri(R::Rcx, 31);
                a.shift_rcl(Sh::Sar, false, R::R11);
                if carry {
                    a.mov_rr(false, R::Rdx, R::R11);
                    a.alu_ri(Alu::And, false, R::Rdx, 1);
                }
                a.jmp(done);
                a.bind(small);
                a.shift_rcl(Sh::Sar, false, R::R11);
                if carry {
                    a.setcc(Cc::B, R::Rdx);
                }
            }
            _ => {
                let rot = a.label();
                a.alu_ri(Alu::And, false, R::Rcx, 31);
                a.jcc(Cc::Ne, rot);
                if carry {
                    a.mov_rr(false, R::Rdx, R::R11);
                    a.shift_ri(Sh::Shr, false, R::Rdx, 31);
                }
                a.jmp(done);
                a.bind(rot);
                a.shift_rcl(Sh::Ror, false, R::R11);
                if carry {
                    a.setcc(Cc::B, R::Rdx);
                }
            }
        }
        a.bind(done);
    }

    /// LDM / STM without the S bit, base not r15: one fast-memory page,
    /// word aligned, else the handler. Returns true when it ends the
    /// block (LDM with r15).
    fn ldm_stm(&mut self, i: u32, inst: Inst, pcv: u32, load: bool) -> Option<bool> {
        let op = inst.op;
        let rn = (op >> 16) & 15;
        let list = op & 0xFFFF;
        if op & (1 << 22) != 0 || rn == 15 || list == 0 {
            return None;
        }
        let count = list.count_ones() as i32;
        let (first, new) = match (op >> 23) & 3 {
            0 => (4 - 4 * count, -4 * count),
            1 => (0, 4 * count),
            2 => (-4 * count, -4 * count),
            _ => (4, 4 * count),
        };
        let with_pc = load && list & 0x8000 != 0;
        let slow = self.a.label();
        let done = self.a.label();
        let a = &mut *self.a;
        a.mov_rm(false, R::Rax, reg(rn as usize));
        a.lea(false, R::R9, m(R::Rax, first));
        a.lea(false, R::R8, m(R::Rax, new));
        a.test_ri(false, R::R9, 3);
        a.jcc(Cc::Ne, slow);
        a.mov_rr(false, R::R10, R::R9);
        a.alu_ri(Alu::And, false, R::R10, 0xFFF);
        a.alu_ri(Alu::Cmp, false, R::R10, 0x1000 - 4 * count);
        a.jcc(Cc::A, slow);
        a.mov_rr(false, R::R10, R::R9);
        a.shift_ri(Sh::Shr, false, R::R10, 12);
        let table = if load { R::R13 } else { R::R14 };
        a.mov_rm(
            true,
            R::R11,
            Mem {
                base: table,
                index: Some((R::R10, 8)),
                disp: 0,
            },
        );
        a.test_rr(true, R::R11, R::R11);
        a.jcc(Cc::E, slow);
        if !load {
            a.mov_ri(R::Rax, self.c.code_bits);
            a.bt_mr(m(R::Rax, 0), R::R10);
            a.jcc(Cc::B, slow);
        }
        a.alu_ri(Alu::And, false, R::R9, 0xFFF);
        a.alu_rr(Alu::Add, true, R::R11, R::R9);
        let mut k = 0;
        for r in 0..16u32 {
            if list >> r & 1 == 0 {
                continue;
            }
            let at = m(R::R11, 4 * k);
            k += 1;
            if load {
                self.a.mov_rm(false, R::Rax, at);
                if r != 15 {
                    self.store(r, R::Rax);
                }
            } else {
                self.load(R::Rcx, r, pcv);
                self.a.mov_mr(false, at, R::Rcx);
            }
        }
        let wb = op & (1 << 21) != 0 && !(load && list >> rn & 1 != 0);
        if wb {
            self.store(rn, R::R8);
        }
        if with_pc {
            // eax = the loaded PC: interworking branch.
            self.bx_rax();
            self.exit_dyn(i + 1);
        } else {
            self.a.jmp(done);
        }
        self.a.bind(slow);
        self.fallback(i, inst, pcv);
        if with_pc {
            // The handler branched (or aborted): the block ends.
            self.exit(i + 1);
        }
        self.a.bind(done);
        Some(with_pc)
    }

    /// Interworking branch to eax: T from bit 0, r15 = the aligned
    /// address; edx = the target's block key.
    fn bx_rax(&mut self) {
        let a = &mut *self.a;
        let arm = a.label();
        let st = a.label();
        a.test_ri(false, R::Rax, 1);
        a.jcc(Cc::E, arm);
        a.alu_mi(Alu::Or, false, m(R::Rbx, CTL_OFF), T_BIT as i32);
        a.alu_ri(Alu::And, false, R::Rax, !1);
        a.lea(false, R::Rdx, m(R::Rax, 1));
        a.jmp(st);
        a.bind(arm);
        a.alu_mi(Alu::And, false, m(R::Rbx, CTL_OFF), !T_BIT as i32);
        a.alu_ri(Alu::And, false, R::Rax, !3);
        a.mov_rr(false, R::Rdx, R::Rax);
        a.bind(st);
        a.mov_mr(false, reg(15), R::Rax);
    }

    /// Leave after `k` more instructions for the address in r15 (block
    /// key in edx), jumping into its code when possible.
    fn exit_dyn(&mut self, k: u32) {
        let a = &mut *self.a;
        if k != 0 {
            a.alu_ri(Alu::Add, true, R::Rbp, k as i32);
        }
        let back = a.label();
        a.alu8_mi(Alu::Cmp, m(R::Rbx, DIRTY_OFF), 0);
        a.jcc(Cc::Ne, back);
        a.mov_rr(false, R::Rcx, R::Rdx);
        a.shift_ri(Sh::Shr, false, R::Rcx, 1);
        a.mov_rr(false, R::R8, R::Rdx);
        a.shift_ri(Sh::Shr, false, R::R8, super::LINK_BITS as u8 + 1);
        a.alu_rr(Alu::Xor, false, R::Rcx, R::R8);
        a.alu_ri(Alu::And, false, R::Rcx, (super::LINK_SIZE - 1) as i32);
        a.shift_ri(Sh::Shl, false, R::Rcx, 4);
        a.mov_ri(R::R8, self.c.links);
        a.alu_rr(Alu::Add, true, R::R8, R::Rcx);
        a.alu_rm(Alu::Cmp, false, R::Rdx, m(R::R8, 0));
        a.jcc(Cc::Ne, back);
        a.mov_rm(true, R::Rcx, m(R::R8, 8));
        a.test_rr(true, R::Rcx, R::Rcx);
        a.jcc(Cc::E, back);
        a.mov_rm(false, R::R9, m(R::R8, 4));
        a.alu_rr(Alu::Add, true, R::R9, R::Rbp);
        a.alu_rr(Alu::Cmp, true, R::R9, R::R15);
        a.jcc(Cc::A, back);
        a.jmp_r(R::Rcx);
        a.bind(back);
        a.jmp_abs(self.c.epilogue);
    }

    /// VLDR / VSTR / VLDM / VSTM (little-endian words to / from
    /// consecutive s registers), fast-memory pages only.
    fn vfp_ls(&mut self, i: u32, inst: Inst, pcv: u32) -> bool {
        let op = inst.op;
        let dbl = (op >> 8) & 15 == 11;
        let p = op & (1 << 24) != 0;
        let u = op & (1 << 23) != 0;
        let w = op & (1 << 21) != 0;
        let load = op & (1 << 20) != 0;
        let rn = (op >> 16) & 15;
        let imm = op & 0xFF;
        let first = if dbl {
            if op & (1 << 22) != 0 {
                return false;
            }
            2 * ((op >> 12) & 15)
        } else {
            ((op >> 12) & 15) << 1 | (op >> 22) & 1
        };
        // (words, offset of the first word from the base, writeback)
        let (words, start, wb) = if p && !w {
            (
                if dbl { 2 } else { 1 },
                if u { 4 * imm as i32 } else { -4 * imm as i32 },
                None,
            )
        } else {
            if p == u || rn == 15 {
                return false;
            }
            let count = if dbl { imm / 2 } else { imm };
            let limit = if dbl { 16 } else { 32 };
            let regs = if dbl { first / 2 } else { first };
            if count == 0 || regs + count > limit {
                return false;
            }
            let span = 4 * imm as i32;
            let words = if dbl { 2 * count } else { count };
            (
                words,
                if u { 0 } else { -span },
                w.then_some(if u { span } else { -span }),
            )
        };
        let slow = self.a.label();
        let done = self.a.label();
        let a = &mut *self.a;
        a.test_mi(m(R::Rbx, FPEXC_OFF), 1 << 30);
        a.jcc(Cc::E, slow);
        if rn == 15 {
            a.mov_ri(R::Rax, (pcv & !3) as u64);
        } else {
            a.mov_rm(false, R::Rax, reg(rn as usize));
        }
        a.lea(false, R::R9, m(R::Rax, start));
        if let Some(d) = wb {
            a.lea(false, R::R8, m(R::Rax, d));
        }
        a.test_ri(false, R::R9, 3);
        a.jcc(Cc::Ne, slow);
        a.mov_rr(false, R::R10, R::R9);
        a.alu_ri(Alu::And, false, R::R10, 0xFFF);
        a.alu_ri(Alu::Cmp, false, R::R10, 0x1000 - 4 * words as i32);
        a.jcc(Cc::A, slow);
        a.mov_rr(false, R::R10, R::R9);
        a.shift_ri(Sh::Shr, false, R::R10, 12);
        a.mov_rm(
            true,
            R::R11,
            Mem {
                base: if load { R::R13 } else { R::R14 },
                index: Some((R::R10, 8)),
                disp: 0,
            },
        );
        a.test_rr(true, R::R11, R::R11);
        a.jcc(Cc::E, slow);
        if !load {
            a.mov_ri(R::Rax, self.c.code_bits);
            a.bt_mr(m(R::Rax, 0), R::R10);
            a.jcc(Cc::B, slow);
        }
        a.alu_ri(Alu::And, false, R::R9, 0xFFF);
        a.alu_rr(Alu::Add, true, R::R11, R::R9);
        for k in 0..words as i32 {
            let sr = m(R::Rbx, VFP_S_OFF + 4 * (first as i32 + k));
            let mm = m(R::R11, 4 * k);
            if load {
                a.mov_rm(false, R::Rax, mm);
                a.mov_mr(false, sr, R::Rax);
            } else {
                a.mov_rm(false, R::Rax, sr);
                a.mov_mr(false, mm, R::Rax);
            }
        }
        if wb.is_some() {
            self.store(rn, R::R8);
        }
        self.a.jmp(done);
        self.a.bind(slow);
        self.fallback(i, inst, pcv);
        self.a.bind(done);
        true
    }

    /// CLZ (Rd != 15).
    fn clz(&mut self, op: u32, pcv: u32) -> bool {
        let rd = (op >> 12) & 15;
        if rd == 15 {
            return false;
        }
        self.load(R::Rcx, op & 15, pcv);
        let a = &mut *self.a;
        let zero = a.label();
        let st = a.label();
        a.bsr_rr(R::Rax, R::Rcx);
        a.jcc(Cc::E, zero);
        a.alu_ri(Alu::Xor, false, R::Rax, 31);
        a.jmp(st);
        a.bind(zero);
        a.mov_ri(R::Rax, 32);
        a.bind(st);
        self.store(rd, R::Rax);
        true
    }

    /// MUL / MLA (no register is r15).
    fn mul(&mut self, op: u32) -> bool {
        let rd = (op >> 16) & 15;
        let rn = (op >> 12) & 15;
        let rs = (op >> 8) & 15;
        let rm = op & 15;
        let acc = op & (1 << 21) != 0;
        if rd == 15 || rs == 15 || rm == 15 || (acc && rn == 15) {
            return false;
        }
        self.load(R::Rax, rm, 0);
        self.load(R::Rcx, rs, 0);
        self.a.imul_rr(false, R::Rax, R::Rcx);
        if acc {
            self.a.alu_rm(Alu::Add, false, R::Rax, reg(rn as usize));
        }
        if op & (1 << 20) != 0 {
            self.a.test_rr(false, R::Rax, R::Rax);
            self.set_nz();
        }
        self.store(rd, R::Rax);
        true
    }

    /// UMULL / UMLAL / SMULL / SMLAL (no register is r15).
    fn mull(&mut self, op: u32) -> bool {
        let hi = (op >> 16) & 15;
        let lo = (op >> 12) & 15;
        let rs = (op >> 8) & 15;
        let rm = op & 15;
        if [hi, lo, rs, rm].contains(&15) {
            return false;
        }
        let a = &mut *self.a;
        if op & (1 << 22) != 0 {
            a.movsxd_rm(R::Rax, reg(rm as usize));
            a.movsxd_rm(R::Rcx, reg(rs as usize));
        } else {
            a.mov_rm(false, R::Rax, reg(rm as usize));
            a.mov_rm(false, R::Rcx, reg(rs as usize));
        }
        a.imul_rr(true, R::Rax, R::Rcx);
        if op & (1 << 21) != 0 {
            a.mov_rm(false, R::Rdx, reg(hi as usize));
            a.shift_ri(Sh::Shl, true, R::Rdx, 32);
            a.mov_rm(false, R::R8, reg(lo as usize));
            a.alu_rr(Alu::Or, true, R::Rdx, R::R8);
            a.alu_rr(Alu::Add, true, R::Rax, R::Rdx);
        }
        if op & (1 << 20) != 0 {
            a.test_rr(true, R::Rax, R::Rax);
            self.set_nz();
        }
        self.store(lo, R::Rax);
        self.a.shift_ri(Sh::Shr, true, R::Rax, 32);
        self.store(hi, R::Rax);
        true
    }

    /// Instruction `i`. Returns true when it always ends the block (the
    /// code after it is unreachable).
    fn inst(&mut self, i: u32, inst: Inst, addr: u32) -> bool {
        let (size, pc_off) = if self.thumb { (2, 4) } else { (4, 8) };
        let pcv = addr.wrapping_add(pc_off);
        let skip = self.a.label();
        let conditional = inst.cond != 14;
        if conditional {
            self.cond(inst.cond, skip);
        }
        let op = inst.op;
        let thumb_key = self.thumb as u32;
        let mut ends = false;
        let handled = match inst.kind {
            0..=95 => self.dp(inst, pcv),
            k::B | k::BL => {
                if inst.kind == k::BL {
                    self.a.mov_mi(false, reg(14), pcv.wrapping_sub(4) as i32);
                }
                let t = pcv.wrapping_add(sext24(op)) & !3;
                self.exit_to(i + 1, t, t | thumb_key);
                ends = true;
                true
            }
            k::BLX_IMM => {
                self.a.mov_mi(false, reg(14), pcv.wrapping_sub(4) as i32);
                let t = pcv.wrapping_add(sext24(op)).wrapping_add((op >> 23) & 2) & !1;
                self.a
                    .alu_mi(Alu::Or, false, m(R::Rbx, CTL_OFF), T_BIT as i32);
                self.exit_to(i + 1, t, t | 1);
                ends = true;
                true
            }
            k::T_BCOND | k::T_B => {
                let t = pcv.wrapping_add(op) & !1;
                self.exit_to(i + 1, t, t | 1);
                ends = true;
                true
            }
            k::T_BL_HI => {
                self.a.mov_mi(false, reg(14), pcv.wrapping_add(op) as i32);
                true
            }
            k::T_ADD_PC => {
                let v = (pcv & !3).wrapping_add(op & 0xFFFF);
                self.a.mov_mi(false, reg((op >> 16) as usize), v as i32);
                true
            }
            k::T_LDR_PC => {
                let addr = (pcv & !3).wrapping_add(op & 0xFFFF);
                self.a.mov_ri(R::R9, addr as u64);
                self.access(i, inst, pcv, true, 4, false, op >> 16, None);
                true
            }
            k::NOP => true,
            k::BX | k::BLX_REG => {
                let rm = op & 15;
                self.load(R::Rax, rm, pcv);
                if inst.kind == k::BLX_REG {
                    let lr = addr.wrapping_add(size) | thumb_key;
                    self.a.mov_mi(false, reg(14), lr as i32);
                }
                self.bx_rax();
                self.exit_dyn(i + 1);
                ends = true;
                true
            }
            k::T_BL_LO | k::T_BLX_LO => {
                self.a.mov_rm(false, R::Rax, reg(14));
                self.a.alu_ri(Alu::Add, false, R::Rax, op as i32);
                self.a
                    .mov_mi(false, reg(14), (pcv.wrapping_sub(2) | 1) as i32);
                if inst.kind == k::T_BL_LO {
                    self.a.alu_ri(Alu::And, false, R::Rax, !1);
                    self.a.lea(false, R::Rdx, m(R::Rax, 1));
                } else {
                    self.a.alu_ri(Alu::And, false, R::Rax, !3);
                    self.a
                        .alu_mi(Alu::And, false, m(R::Rbx, CTL_OFF), !T_BIT as i32);
                    self.a.mov_rr(false, R::Rdx, R::Rax);
                }
                self.a.mov_mr(false, reg(15), R::Rax);
                self.exit_dyn(i + 1);
                ends = true;
                true
            }
            k::LDM | k::STM => match self.ldm_stm(i, inst, pcv, inst.kind == k::LDM) {
                Some(e) => {
                    ends = e;
                    true
                }
                None => false,
            },
            k::MUL => self.mul(op),
            k::CLZ => self.clz(op, pcv),
            k::VFP_LS => self.vfp_ls(i, inst, pcv),
            k::VFP_DP if self.c.vfp => self.vfp_dp(i, inst, pcv),
            k::VFP_REG if self.c.vfp => self.vfp_reg(i, inst, pcv),
            k::VFP_MOV2 if self.c.vfp => self.vfp_mov2(i, inst, pcv),
            k::MULL => self.mull(op),
            k::LDR_IMM | k::LDR_REG => self.ldst(i, inst, pcv, true, 4, false, false),
            k::STR_IMM | k::STR_REG => self.ldst(i, inst, pcv, false, 4, false, false),
            k::LDRB_IMM | k::LDRB_REG => self.ldst(i, inst, pcv, true, 1, false, false),
            k::STRB_IMM | k::STRB_REG => self.ldst(i, inst, pcv, false, 1, false, false),
            k::LDRH => self.ldst(i, inst, pcv, true, 2, false, true),
            k::STRH => self.ldst(i, inst, pcv, false, 2, false, true),
            k::LDRSB => self.ldst(i, inst, pcv, true, 1, true, true),
            k::LDRSH => self.ldst(i, inst, pcv, true, 2, true, true),
            _ => false,
        };
        if !handled {
            self.fallback(i, inst, pcv);
        }
        self.a.bind(skip);
        let _ = size;
        ends && !conditional
    }
}

/// Handlers that never call the bus (see `step`).
fn pure(kind: u8) -> bool {
    matches!(
        kind,
        0..=k::BLX_IMM
            | k::MRS
            | k::MSR_REG
            | k::MSR_IMM
            | k::CLZ
            | k::QADDSUB
            | k::SMLAXY
            | k::MUL
            | k::MULL
            | k::UMAAL
            | k::VFP_DP
            | k::VFP_REG
            | k::VFP_MOV2
            | k::CPS
            | k::SETEND
            | k::NOP
            | k::PAR
            | k::PKH
            | k::EXTEND
            | k::SEL
            | k::SAT
            | k::SAT16
            | k::REV
            | k::SMLAD
            | k::SMLALD
            | k::SMMUL
            | k::USAD8
            | k::T_BCOND
            | k::T_B
            | k::T_BL_HI
            | k::T_BL_LO
            | k::T_BLX_LO
            | k::T_ADD_PC
    )
}

/// Emit the code of `c.insts` (starting at `c.key`).
pub(super) fn block(a: &mut Asm, c: &Ctx) {
    let thumb = c.key & 1 != 0;
    let start = c.key & !1;
    let n = c.insts.len() as u32;
    let size = if thumb { 2 } else { 4 };
    let mut g = Gen {
        a,
        c,
        thumb,
        cold: Vec::new(),
    };
    // Entry: big-endian data or too little budget -> the interpreter.
    let bail = g.a.label();
    let body = g.a.label();
    g.a.test_mi(m(R::Rbx, CTL_OFF), E_BIT);
    g.a.jcc(Cc::Ne, bail);
    g.a.lea(true, R::Rax, m(R::Rbp, n as i32));
    g.a.alu_rr(Alu::Cmp, true, R::Rax, R::R15);
    g.a.jcc(Cc::Be, body);
    g.a.bind(bail);
    g.a.mov_mi(false, reg(15), start as i32);
    g.a.jmp_abs(c.epilogue);
    g.a.bind(body);
    let mut addr = start;
    let mut ended = false;
    for (i, inst) in c.insts.iter().enumerate() {
        if g.inst(i as u32, *inst, addr) {
            ended = true;
            break;
        }
        addr = addr.wrapping_add(size);
    }
    if !ended {
        let end = start.wrapping_add(n * size);
        g.exit_to(n, end, end | thumb as u32);
    }
    for (l, k) in std::mem::take(&mut g.cold) {
        g.a.bind(l);
        g.exit(k);
    }
}
