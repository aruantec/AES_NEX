//! x86-64 machine code for the RSP block compiler: the handful of
//! integer and SSE forms it emits, encoded from the Intel/AMD manuals'
//! tables (REX prefix, ModRM, SIB, 32-bit displacements), plus forward
//! labels for jumps inside a block.

#[allow(dead_code)] // the full register file, not all used
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum R {
    Ax = 0,
    Cx = 1,
    Dx = 2,
    Bx = 3,
    Sp = 4,
    Bp = 5,
    Si = 6,
    Di = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

/// Condition codes (low nibble of Jcc / SETcc / CMOVcc).
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub enum Cc {
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

/// Integer ALU operations sharing the 0x01/0x03/0x81 encodings.
#[derive(Clone, Copy)]
pub enum Alu {
    Add = 0,
    Or = 1,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

/// Shift operations (/digit of 0xC1 / 0xD3).
#[derive(Clone, Copy)]
pub enum Sh {
    Rol = 0,
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

/// A memory operand: `[base + index + disp]` (no scaling).
#[derive(Clone, Copy)]
pub struct M {
    pub base: R,
    pub index: Option<R>,
    pub disp: i32,
}

pub fn at(base: R, disp: i32) -> M {
    M {
        base,
        index: None,
        disp,
    }
}

pub fn idx(base: R, index: R) -> M {
    M {
        base,
        index: Some(index),
        disp: 0,
    }
}

#[derive(Clone, Copy)]
pub struct Label(usize);

#[derive(Default)]
pub struct Asm {
    pub code: Vec<u8>,
    /// Bound offset per label.
    labels: Vec<Option<usize>>,
    /// (position of a rel32 field, label).
    fixups: Vec<(usize, usize)>,
}

impl Asm {
    fn b(&mut self, x: u8) {
        self.code.push(x);
    }

    fn d32(&mut self, x: i32) {
        self.code.extend_from_slice(&x.to_le_bytes());
    }

    /// REX prefix when needed (`force` for byte registers 4-7 and W).
    fn rex(&mut self, w: bool, reg: u8, index: u8, base: u8, force: bool) {
        let r = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (index >> 3) << 1 | (base >> 3);
        if r != 0x40 || force {
            self.b(r);
        }
    }

    /// ModRM (+SIB, +disp32) for a memory operand.
    fn modrm_m(&mut self, reg: u8, m: M) {
        let base = m.base as u8 & 7;
        match m.index {
            None if base == 4 => {
                self.b(0x80 | (reg & 7) << 3 | 4);
                self.b(0x24);
            }
            None => self.b(0x80 | (reg & 7) << 3 | base),
            Some(i) => {
                self.b(0x80 | (reg & 7) << 3 | 4);
                self.b((i as u8 & 7) << 3 | base);
            }
        }
        self.d32(m.disp);
    }

    fn modrm_r(&mut self, reg: u8, rm: u8) {
        self.b(0xC0 | (reg & 7) << 3 | (rm & 7));
    }

    /// `op reg, [m]` / `op [m], reg` with an optional 0x0F escape.
    #[allow(clippy::too_many_arguments)]
    fn rm(&mut self, w: bool, pre66: bool, esc: bool, op: u8, reg: u8, m: M, byte_reg: bool) {
        if pre66 {
            self.b(0x66);
        }
        let ix = m.index.map_or(0, |i| i as u8);
        self.rex(w, reg, ix, m.base as u8, byte_reg && reg >= 4);
        if esc {
            self.b(0x0F);
        }
        self.b(op);
        self.modrm_m(reg, m);
    }

    fn rr(&mut self, w: bool, esc: bool, op: u8, reg: u8, rm: u8) {
        self.rex(w, reg, 0, rm, false);
        if esc {
            self.b(0x0F);
        }
        self.b(op);
        self.modrm_r(reg, rm);
    }

    // --- moves -----------------------------------------------------------

    pub fn load32(&mut self, d: R, m: M) {
        self.rm(false, false, false, 0x8B, d as u8, m, false);
    }
    pub fn store32(&mut self, m: M, s: R) {
        self.rm(false, false, false, 0x89, s as u8, m, false);
    }
    pub fn store16(&mut self, m: M, s: R) {
        self.rm(false, true, false, 0x89, s as u8, m, false);
    }
    pub fn store8(&mut self, m: M, s: R) {
        self.rm(false, false, false, 0x88, s as u8, m, true);
    }
    pub fn store64(&mut self, m: M, s: R) {
        self.rm(true, false, false, 0x89, s as u8, m, false);
    }
    /// `cmp r64, [m]`
    pub fn cmp64_rm(&mut self, d: R, m: M) {
        self.rm(true, false, false, 0x3B, d as u8, m, false);
    }
    /// `add qword [m], imm32`
    pub fn add64_mem_imm(&mut self, m: M, v: i32) {
        self.rm(true, false, false, 0x81, 0, m, false);
        self.d32(v);
    }
    pub fn load64(&mut self, d: R, m: M) {
        self.rm(true, false, false, 0x8B, d as u8, m, false);
    }
    pub fn movzx8(&mut self, d: R, m: M) {
        self.rm(false, false, true, 0xB6, d as u8, m, false);
    }
    pub fn movsx8(&mut self, d: R, m: M) {
        self.rm(false, false, true, 0xBE, d as u8, m, false);
    }
    pub fn movzx16(&mut self, d: R, m: M) {
        self.rm(false, false, true, 0xB7, d as u8, m, false);
    }
    /// `mov dword [m], imm32`
    pub fn store32_imm(&mut self, m: M, v: u32) {
        self.rm(false, false, false, 0xC7, 0, m, false);
        self.d32(v as i32);
    }
    pub fn mov_rr(&mut self, d: R, s: R) {
        self.rr(false, false, 0x89, s as u8, d as u8);
    }
    pub fn mov_rr64(&mut self, d: R, s: R) {
        self.rr(true, false, 0x89, s as u8, d as u8);
    }
    pub fn mov_imm(&mut self, d: R, v: u32) {
        self.rex(false, 0, 0, d as u8, false);
        self.b(0xB8 | (d as u8 & 7));
        self.d32(v as i32);
    }
    pub fn mov_imm64(&mut self, d: R, v: u64) {
        self.rex(true, 0, 0, d as u8, false);
        self.b(0xB8 | (d as u8 & 7));
        self.code.extend_from_slice(&v.to_le_bytes());
    }
    /// 16-bit sign extension of a register into itself (`movsx r32, r16`).
    pub fn sext16(&mut self, d: R) {
        self.rr(false, true, 0xBF, d as u8, d as u8);
    }
    pub fn zext8(&mut self, d: R) {
        self.rex(false, d as u8, 0, d as u8, d as u8 >= 4);
        self.b(0x0F);
        self.b(0xB6);
        self.modrm_r(d as u8, d as u8);
    }

    // --- arithmetic --------------------------------------------------------

    pub fn alu_rm(&mut self, op: Alu, d: R, m: M) {
        self.rm(false, false, false, (op as u8) << 3 | 3, d as u8, m, false);
    }
    /// 64-bit `op r, [m]`.
    pub fn alu_rm64(&mut self, op: Alu, d: R, m: M) {
        self.rm(true, false, false, (op as u8) << 3 | 3, d as u8, m, false);
    }
    pub fn alu_rr64(&mut self, op: Alu, d: R, s: R) {
        self.rr(true, false, (op as u8) << 3 | 1, s as u8, d as u8);
    }
    pub fn alu_imm(&mut self, op: Alu, d: R, v: u32) {
        self.rex(false, 0, 0, d as u8, false);
        self.b(0x81);
        self.modrm_r(op as u8, d as u8);
        self.d32(v as i32);
    }
    pub fn alu_imm64(&mut self, op: Alu, d: R, v: i32) {
        self.rex(true, 0, 0, d as u8, false);
        self.b(0x81);
        self.modrm_r(op as u8, d as u8);
        self.d32(v);
    }
    pub fn not(&mut self, d: R) {
        self.rr(false, false, 0xF7, 2, d as u8);
    }
    pub fn test(&mut self, a: R, b: R) {
        self.rr(false, false, 0x85, b as u8, a as u8);
    }
    pub fn shift_imm(&mut self, op: Sh, d: R, n: u8) {
        self.rr(false, false, 0xC1, op as u8, d as u8);
        self.b(n);
    }
    /// Shift by CL.
    pub fn shift_cl(&mut self, op: Sh, d: R) {
        self.rr(false, false, 0xD3, op as u8, d as u8);
    }
    /// `rol r16, 8`: swap the two low bytes.
    pub fn swap16(&mut self, d: R) {
        self.b(0x66);
        self.rr(false, false, 0xC1, Sh::Rol as u8, d as u8);
        self.b(8);
    }
    pub fn bswap(&mut self, d: R) {
        self.rex(false, 0, 0, d as u8, false);
        self.b(0x0F);
        self.b(0xC8 | (d as u8 & 7));
    }
    pub fn setcc(&mut self, cc: Cc, d: R) {
        self.rex(false, 0, 0, d as u8, d as u8 >= 4);
        self.b(0x0F);
        self.b(0x90 | cc as u8);
        self.modrm_r(0, d as u8);
    }
    pub fn cmov(&mut self, cc: Cc, d: R, s: R) {
        self.rr(false, true, 0x40 | cc as u8, d as u8, s as u8);
    }

    // --- SSE (128-bit integer) ------------------------------------------

    /// `66 [REX] 0F op /r` with a register destination and memory source.
    pub fn sse_rm(&mut self, op: u8, x: u8, m: M) {
        self.rm(false, true, true, op, x, m, false);
    }
    /// `66 [REX] 0F op /r` register-register.
    pub fn sse_rr(&mut self, op: u8, d: u8, s: u8) {
        self.b(0x66);
        self.rr(false, true, op, d, s);
    }
    /// `movq xmm, [m]` (zero-extended)
    pub fn movq_load(&mut self, x: u8, m: M) {
        self.b(0xF3);
        self.rm(false, false, true, 0x7E, x, m, false);
    }
    /// `movq [m], xmm`
    pub fn movq_store(&mut self, m: M, x: u8) {
        self.sse_rm(0xD6, x, m);
    }
    /// `movd xmm, [m]`
    pub fn movd_load(&mut self, x: u8, m: M) {
        self.sse_rm(0x6E, x, m);
    }
    /// `movd [m], xmm`
    pub fn movd_store(&mut self, m: M, x: u8) {
        self.sse_rm(0x7E, x, m);
    }
    /// Lane shift by an immediate: `66 0F 71 /digit ib` (2 = psrlw,
    /// 4 = psraw, 6 = psllw).
    pub fn sse_shift16(&mut self, digit: u8, x: u8, n: u8) {
        self.sse_rr(0x71, digit, x);
        self.b(n);
    }
    /// Swap the bytes of each 16-bit lane of `x` (uses `tmp`).
    pub fn swap_lanes(&mut self, x: u8, tmp: u8) {
        self.sse_rr(0x6F, tmp, x); // movdqa tmp, x
        self.sse_shift16(6, x, 8);
        self.sse_shift16(2, tmp, 8);
        self.sse_rr(0xEB, x, tmp); // por x, tmp
    }
    /// `pshufd` (prefix 0x66) / `pshuflw` (0xF2) / `pshufhw` (0xF3)
    /// `d, s, imm`.
    pub fn pshuf(&mut self, prefix: u8, d: u8, s: u8, imm: u8) {
        self.b(prefix);
        self.rr(false, true, 0x70, d, s);
        self.b(imm);
    }
    /// `movdqu xmm, [m]`
    pub fn movdqu_load(&mut self, x: u8, m: M) {
        self.b(0xF3);
        self.rm(false, false, true, 0x6F, x, m, false);
    }
    /// `movdqu [m], xmm`
    pub fn movdqu_store(&mut self, m: M, x: u8) {
        self.b(0xF3);
        self.rm(false, false, true, 0x7F, x, m, false);
    }

    // --- control ---------------------------------------------------------

    pub fn push(&mut self, r: R) {
        self.rex(false, 0, 0, r as u8, false);
        self.b(0x50 | (r as u8 & 7));
    }
    pub fn pop(&mut self, r: R) {
        self.rex(false, 0, 0, r as u8, false);
        self.b(0x58 | (r as u8 & 7));
    }
    pub fn ret(&mut self) {
        self.b(0xC3);
    }
    /// `call r` (absolute address in a register).
    pub fn call_r(&mut self, r: R) {
        self.rex(false, 0, 0, r as u8, false);
        self.b(0xFF);
        self.modrm_r(2, r as u8);
    }

    /// `jmp r` (absolute address in a register).
    pub fn jmp_r(&mut self, r: R) {
        self.rex(false, 0, 0, r as u8, false);
        self.b(0xFF);
        self.modrm_r(4, r as u8);
    }
    /// `jmp qword [m]`
    pub fn jmp_m(&mut self, m: M) {
        self.rm(false, false, false, 0xFF, 4, m, false);
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }
    pub fn bind(&mut self, l: Label) {
        self.labels[l.0] = Some(self.code.len());
    }
    pub fn jcc(&mut self, cc: Cc, l: Label) {
        self.b(0x0F);
        self.b(0x80 | cc as u8);
        self.fixups.push((self.code.len(), l.0));
        self.d32(0);
    }
    pub fn jmp(&mut self, l: Label) {
        self.b(0xE9);
        self.fixups.push((self.code.len(), l.0));
        self.d32(0);
    }

    /// Resolve the label references; the code is then position independent.
    pub fn finish(mut self) -> Vec<u8> {
        for &(pos, l) in &self.fixups {
            let target = self.labels[l].expect("unbound label");
            let rel = target as i64 - (pos as i64 + 4);
            self.code[pos..pos + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        self.code
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodings_match_the_manual() {
        let mut a = Asm::default();
        a.load32(R::Ax, at(R::Bx, 0x10)); // mov eax, [rbx+0x10]
        a.store32(at(R::R12, -4), R::R9); // mov [r12-4], r9d
        a.movzx8(R::Cx, idx(R::R12, R::Ax)); // movzx ecx, byte [r12+rax]
        a.alu_imm(Alu::Cmp, R::Cx, 0xFFC); // cmp ecx, 0xFFC
        a.setcc(Cc::L, R::Si); // setl sil
        a.shift_cl(Sh::Sar, R::R10); // sar r10d, cl
        a.store8(at(R::Bx, 8), R::Si); // mov [rbx+8], sil
        a.bswap(R::R11); // bswap r11d
        assert_eq!(
            a.finish(),
            vec![
                0x8B, 0x83, 0x10, 0, 0, 0, //
                0x45, 0x89, 0x8C, 0x24, 0xFC, 0xFF, 0xFF, 0xFF, //
                0x41, 0x0F, 0xB6, 0x8C, 0x04, 0, 0, 0, 0, //
                0x81, 0xF9, 0xFC, 0x0F, 0, 0, //
                0x40, 0x0F, 0x9C, 0xC6, //
                0x41, 0xD3, 0xFA, //
                0x40, 0x88, 0xB3, 8, 0, 0, 0, //
                0x41, 0x0F, 0xCB,
            ]
        );
    }
}
