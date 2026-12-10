//! RSP unit tests: small microcode programs in IMEM, results checked
//! against hardware-measured values.

use super::*;
use crate::n64::mem::Rdram;
use crate::n64::rdp::Rdp;

// --- a tiny assembler -----------------------------------------------------

mod asm {
    pub fn i(op: u32, rs: u32, rt: u32, imm: i32) -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | (imm as u32 & 0xFFFF)
    }
    pub fn special(rs: u32, rt: u32, rd: u32, sa: u32, f: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | f
    }
    pub fn nop() -> u32 {
        0
    }
    pub fn brk() -> u32 {
        0x0D
    }
    pub fn ori(rt: u32, rs: u32, imm: u32) -> u32 {
        i(13, rs, rt, imm as i32)
    }
    pub fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
        i(9, rs, rt, imm)
    }
    pub fn lui(rt: u32, imm: u32) -> u32 {
        i(15, 0, rt, imm as i32)
    }
    pub fn lw(rt: u32, off: i32, base: u32) -> u32 {
        i(35, base, rt, off)
    }
    pub fn sw(rt: u32, off: i32, base: u32) -> u32 {
        i(43, base, rt, off)
    }
    pub fn beq(rs: u32, rt: u32, off: i32) -> u32 {
        i(4, rs, rt, off)
    }
    pub fn bne(rs: u32, rt: u32, off: i32) -> u32 {
        i(5, rs, rt, off)
    }
    pub fn mfc0(rt: u32, rd: u32) -> u32 {
        (16 << 26) | (rt << 16) | (rd << 11)
    }
    pub fn mtc0(rt: u32, rd: u32) -> u32 {
        (16 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
    }
    pub fn mfc2(rt: u32, vs: u32, e: u32) -> u32 {
        (18 << 26) | (rt << 16) | (vs << 11) | (e << 7)
    }
    pub fn mtc2(rt: u32, vs: u32, e: u32) -> u32 {
        (18 << 26) | (4 << 21) | (rt << 16) | (vs << 11) | (e << 7)
    }
    pub fn cfc2(rt: u32, r: u32) -> u32 {
        (18 << 26) | (2 << 21) | (rt << 16) | (r << 11)
    }
    pub fn ctc2(rt: u32, r: u32) -> u32 {
        (18 << 26) | (6 << 21) | (rt << 16) | (r << 11)
    }
    /// Vector op `funct vd, vs, vt[e]`.
    pub fn v(funct: u32, vd: u32, vs: u32, vt: u32, e: u32) -> u32 {
        (18 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
    }
    pub fn lwc2(sub: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
        (50 << 26) | (base << 21) | (vt << 16) | (sub << 11) | (e << 7) | (off as u32 & 0x7F)
    }
    pub fn swc2(sub: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
        (58 << 26) | (base << 21) | (vt << 16) | (sub << 11) | (e << 7) | (off as u32 & 0x7F)
    }
}

use asm::*;

const VMULF: u32 = 0x00;
const VMULU: u32 = 0x01;
const VRNDP: u32 = 0x02;
const VMULQ: u32 = 0x03;
const VMUDL: u32 = 0x04;
const VMUDM: u32 = 0x05;
const VMUDN: u32 = 0x06;
const VMUDH: u32 = 0x07;
const VMACF: u32 = 0x08;
const VMACU: u32 = 0x09;
const VRNDN: u32 = 0x0A;
const VMACQ: u32 = 0x0B;
const VMADL: u32 = 0x0C;
const VMADM: u32 = 0x0D;
const VMADN: u32 = 0x0E;
const VMADH: u32 = 0x0F;
const VSAR: u32 = 0x1D;

// element modifiers
const ALL: u32 = 0;
const Q1: u32 = 3;
const H0: u32 = 4;
const H1: u32 = 5;
const H2: u32 = 6;
const H3: u32 = 7;
const fn el(n: u32) -> u32 {
    8 + n
}

struct Machine {
    rsp: Rsp,
    rdram: Rdram,
    rdp: Rdp,
    intr: u32,
}

impl Machine {
    fn new() -> Self {
        Machine {
            rsp: Rsp::new(),
            rdram: Rdram::new(),
            rdp: Rdp::new(),
            intr: 0,
        }
    }

    fn with_program(words: &[u32]) -> Self {
        let mut m = Self::new();
        m.load_at(0, words);
        m
    }

    fn load_at(&mut self, at: usize, words: &[u32]) {
        for (k, w) in words.iter().enumerate() {
            let a = (at + k * 4) & 0xFFF;
            self.rsp.imem_mut()[a..a + 4].copy_from_slice(&w.to_be_bytes());
        }
    }

    fn ctx(&mut self) -> (&mut Rsp, RcpCtx<'_>) {
        (
            &mut self.rsp,
            RcpCtx {
                rdram: &mut self.rdram,
                rdp: &mut self.rdp,
                mi_intr: &mut self.intr,
            },
        )
    }

    fn write(&mut self, reg: u32, v: u32) {
        let (rsp, mut ctx) = self.ctx();
        rsp.write_reg(reg, v, &mut ctx);
    }

    fn read(&mut self, reg: u32) -> u32 {
        let (rsp, mut ctx) = self.ctx();
        rsp.read_reg(reg, &mut ctx)
    }

    fn start(&mut self, pc: u32) {
        self.rsp.set_pc(pc);
        self.write(4, 1); // clear halt
    }

    fn run(&mut self) {
        self.start(0);
        self.finish();
    }

    fn finish(&mut self) {
        let (rsp, mut ctx) = self.ctx();
        rsp.run_until_halt(10_000_000, &mut ctx);
        assert!(rsp.halted(), "RSP did not halt");
    }

    fn tick(&mut self, cycles: u32) {
        let (rsp, mut ctx) = self.ctx();
        rsp.run(cycles, &mut ctx);
    }

    fn set_v(&mut self, r: usize, v: [u16; 8]) {
        self.rsp.vu.regs[r] = v;
    }

    fn v(&self, r: usize) -> [u16; 8] {
        self.rsp.vu.regs[r]
    }

    fn acc(&self) -> ([u16; 8], [u16; 8], [u16; 8]) {
        (
            self.rsp.vu.acc_slice(32),
            self.rsp.vu.acc_slice(16),
            self.rsp.vu.acc_slice(0),
        )
    }
}

// --- multiply / accumulate -------------------------------------------------

const MUL_A: [u16; 8] = [
    0x0000, 0x0000, 0x0000, 0xE000, 0x8001, 0x8000, 0x7FFF, 0x8000,
];
const MUL_B: [u16; 8] = [
    0x0000, 0x0001, 0xFFFF, 0xFFFF, 0x8000, 0x7FFF, 0x7FFF, 0x8000,
];

struct MulCase {
    pre: Option<(u32, u32)>,
    op: u32,
    e: u32,
    a: [u16; 8],
    b: [u16; 8],
    res: [u16; 8],
    hi: [u16; 8],
    mid: [u16; 8],
    lo: [u16; 8],
}

/// vt = `a` (the element modifier applies to it), vs = `b`. Also run
/// the destructive forms where vd aliases vs or vt.
fn mul_case(c: &MulCase) {
    for form in 0..3 {
        let mut m = Machine::new();
        let (vd, vs, vt) = match form {
            0 => (2u32, 1u32, 0u32),
            1 => (6, 6, 0),
            _ => (7, 1, 7),
        };
        m.set_v(vt as usize, c.a);
        m.set_v(vs as usize, c.b);
        let mut prog = Vec::new();
        if let Some((op, e)) = c.pre {
            prog.push(v(op, 3, vs, vt, e));
        }
        prog.push(v(c.op, vd, vs, vt, c.e));
        prog.push(brk());
        m.load_at(0, &prog);
        m.run();
        assert_eq!(
            m.v(vd as usize),
            c.res,
            "result op {:#x} e {} form {form}",
            c.op,
            c.e
        );
        let (hi, mid, lo) = m.acc();
        assert_eq!(hi, c.hi, "acc hi op {:#x} e {}", c.op, c.e);
        assert_eq!(mid, c.mid, "acc mid op {:#x} e {}", c.op, c.e);
        assert_eq!(lo, c.lo, "acc lo op {:#x} e {}", c.op, c.e);
    }
}

#[test]
fn multiply_ops_match_hardware_vectors() {
    let pf = Some((VMULF, ALL));
    let mudn_a = [
        0x0000, 0x8000, 0xFFFF, 0x8000, 0x8001, 0x8000, 0x7FFF, 0x8000,
    ];
    let q_a = [
        0x0000, 0x0001, 0x7FFF, 0x7FFF, 0x8000, 0x8000, 0xFFFE, 0xFFFF,
    ];
    let q_b = [
        0x0000, 0x0001, 0x7FFF, 0xFFFF, 0x7FFF, 0x7FFF, 0x0001, 0x0001,
    ];
    #[rustfmt::skip]
    let cases = [
        MulCase { pre: None, op: VMULF, e: ALL, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0, 0x7fff, 0x8001, 0x7ffe, 0x7fff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0, 0],
            mid: [0, 0, 0, 0, 0x7fff, 0x8001, 0x7ffe, 0x8000],
            lo: [0x8000, 0x8000, 0x8000, 0xc000, 0x8000, 0x8000, 0x8002, 0x8000] },
        MulCase { pre: None, op: VMULF, e: H0, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0, 0x7fff, 0x8002, 0x8002, 0x7fff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0xffff, 0],
            mid: [0, 0, 0, 0, 0x7fff, 0x8002, 0x8002, 0x7fff],
            lo: [0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x7ffe, 0x7ffe, 0x8000] },
        MulCase { pre: None, op: VMULF, e: H1, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0, 0x7fff, 0x8001, 0x8001, 0x7fff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0xffff, 0],
            mid: [0, 0, 0, 0, 0x8000, 0x8001, 0x8001, 0x8000],
            lo: [0x8000; 8] },
        MulCase { pre: None, op: VMULU, e: ALL,
            a: [0x0000, 0x0000, 0x0010, 0xE000, 0x8001, 0x8000, 0x7FFF, 0x8000], b: MUL_B,
            res: [0, 0, 0, 0, 0x7fff, 0, 0x7ffe, 0xffff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0, 0],
            mid: [0, 0, 0, 0, 0x7fff, 0x8001, 0x7ffe, 0x8000],
            lo: [0x8000, 0x8000, 0x7fe0, 0xc000, 0x8000, 0x8000, 0x8002, 0x8000] },
        MulCase { pre: None, op: VMULQ, e: ALL, a: q_a, b: q_b,
            res: [0, 0, 0x7ff0, 0xc010, 0x8000, 0x8000, 0, 0],
            hi: [0, 0, 0x3fff, 0xffff, 0xc000, 0xc000, 0, 0],
            mid: [0, 1, 1, 0x8020, 0x801f, 0x801f, 0x1d, 0x1e],
            lo: [0; 8] },
        MulCase { pre: None, op: VMULQ, e: H1, a: q_a, b: q_b,
            res: [0, 0, 0x3ff0, 0, 0x8000, 0x8000, 0xc000, 0xc000],
            hi: [0, 0, 0, 0, 0xc000, 0xc000, 0xffff, 0xffff],
            mid: [0, 1, 0x7fff, 0x1e, 0x801f, 0x801f, 0x801f, 0x801f],
            lo: [0; 8] },
        MulCase { pre: pf, op: VMUDH, e: Q1, a: MUL_A, b: MUL_B,
            res: [0, 0, 0x2000, 0x2000, 0x7FFF, 0x8000, 0x8000, 0x7fff],
            hi: [0, 0, 0, 0, 0x4000, 0xc000, 0xc000, 0x4000],
            mid: [0, 0, 0x2000, 0x2000, 0, 0x8000, 0x8000, 0],
            lo: [0; 8] },
        MulCase { pre: pf, op: VMUDH, e: el(7), a: MUL_A, b: MUL_B,
            res: [0, 0x8000, 0x7fff, 0x7fff, 0x7fff, 0x8000, 0x8000, 0x7fff],
            hi: [0, 0xffff, 0, 0, 0x4000, 0xc000, 0xc000, 0x4000],
            mid: [0, 0x8000, 0x8000, 0x8000, 0, 0x8000, 0x8000, 0],
            lo: [0; 8] },
        MulCase { pre: pf, op: VMUDL, e: el(5), a: MUL_A, b: MUL_B,
            res: [0, 0, 0x7fff, 0x7fff, 0x4000, 0x3fff, 0x3fff, 0x4000],
            hi: [0; 8], mid: [0; 8],
            lo: [0, 0, 0x7fff, 0x7fff, 0x4000, 0x3fff, 0x3fff, 0x4000] },
        MulCase { pre: pf, op: VMUDM, e: ALL, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0xffff, 0xbfff, 0x3fff, 0x3fff, 0xc000],
            hi: [0, 0, 0, 0xffff, 0xffff, 0, 0, 0xffff],
            mid: [0, 0, 0, 0xffff, 0xbfff, 0x3fff, 0x3fff, 0xc000],
            lo: [0, 0, 0, 0x2000, 0x8000, 0x8000, 1, 0] },
        MulCase { pre: pf, op: VMUDM, e: el(7), a: MUL_A, b: MUL_B,
            res: [0, 0, 0xffff, 0xffff, 0xc000, 0x3fff, 0x3fff, 0xc000],
            hi: [0, 0, 0xffff, 0xffff, 0xffff, 0, 0, 0xffff],
            mid: [0, 0, 0xffff, 0xffff, 0xc000, 0x3fff, 0x3fff, 0xc000],
            lo: [0, 0x8000, 0x8000, 0x8000, 0, 0x8000, 0x8000, 0] },
        MulCase { pre: None, op: VMUDN, e: ALL, a: mudn_a, b: MUL_B,
            res: [0, 0x8000, 1, 0x8000, 0x8000, 0x8000, 1, 0],
            hi: [0, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0, 0xffff],
            mid: [0, 0xffff, 0xffff, 0x8000, 0xc000, 0xc000, 0x3fff, 0xc000],
            lo: [0, 0x8000, 1, 0x8000, 0x8000, 0x8000, 1, 0] },
        MulCase { pre: None, op: VMUDN, e: H2, a: mudn_a, b: MUL_B,
            res: [0, 0xffff, 1, 1, 0x8000, 1, 1, 0x8000],
            hi: [0, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0],
            mid: [0, 0xffff, 0xffff, 0xffff, 0x3fff, 0x3fff, 0x3fff, 0x3fff],
            lo: [0, 0xffff, 1, 1, 0x8000, 1, 1, 0x8000] },
        MulCase { pre: pf, op: VMACF, e: ALL, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0x1, 0x7fff, 0x8000, 0x7fff, 0x7fff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0, 1],
            mid: [0, 0, 0, 1, 0xfffe, 2, 0xfffc, 0],
            lo: [0x8000, 0x8000, 0x8000, 0, 0x8000, 0x8000, 0x8004, 0x8000] },
        MulCase { pre: pf, op: VMACF, e: el(5), a: MUL_A, b: MUL_B,
            res: [0, 0xffff, 1, 1, 0x7fff, 0x8000, 0xffff, 0x7fff],
            hi: [0, 0xffff, 0, 0, 0, 0xffff, 0xffff, 1],
            mid: [0, 0xffff, 1, 1, 0xffff, 2, 0xffff, 0],
            lo: [0x8000, 0x8000, 0x8000, 0xc000, 0x8000, 0x8000, 0x8002, 0x8000] },
        MulCase { pre: pf, op: VMACU, e: ALL, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 1, 0xffff, 0, 0xffff, 0xffff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0, 1],
            mid: [0, 0, 0, 1, 0xfffe, 2, 0xfffc, 0],
            lo: [0x8000, 0x8000, 0x8000, 0, 0x8000, 0x8000, 0x8004, 0x8000] },
        MulCase { pre: pf, op: VMACU, e: H0, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0, 0xffff, 0, 0, 0xffff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0, 0],
            mid: [0, 0, 0, 0, 0xfffe, 3, 0, 0xffff],
            lo: [0x8000, 0x8000, 0x8000, 0xc000, 0x8000, 0x7ffe, 0x8000, 0x8000] },
        MulCase { pre: pf, op: VMADH, e: ALL, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0x2000, 0x7fff, 0x8000, 0x7fff, 0x7fff],
            hi: [0, 0, 0, 0, 0x3fff, 0xc000, 0x3fff, 0x4000],
            mid: [0, 0, 0, 0x2000, 0xffff, 1, 0x7fff, 0x8000],
            lo: [0x8000, 0x8000, 0x8000, 0xc000, 0x8000, 0x8000, 0x8002, 0x8000] },
        MulCase { pre: pf, op: VMADH, e: H0, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0, 0x7FFF, 0x8000, 0x8000, 0x7fff],
            hi: [0, 0, 0, 0, 0x3FFF, 0xc000, 0xc001, 0x4000],
            mid: [0, 0, 0, 0, 0xffff, 0x8000, 0x7ffd, 0],
            lo: [0x8000, 0x8000, 0x8000, 0xc000, 0x8000, 0x8000, 0x8002, 0x8000] },
        MulCase { pre: pf, op: VMADL, e: ALL, a: MUL_A, b: MUL_B,
            res: [0x8000, 0x8000, 0x8000, 0x9fff, 0xc000, 0xbfff, 0xc001, 0xffff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0, 0],
            mid: [0, 0, 0, 1, 0x7fff, 0x8001, 0x7ffe, 0x8000],
            lo: [0x8000, 0x8000, 0x8000, 0x9fff, 0xc000, 0xbfff, 0xc001, 0xc000] },
        MulCase { pre: pf, op: VMADL, e: el(4), a: MUL_A, b: MUL_B,
            res: [0x8000, 0x8000, 0, 0x4000, 0xc000, 0xbfff, 0xc001, 0xffff],
            hi: [0, 0, 0, 0, 0, 0xffff, 0, 0],
            mid: [0, 0, 1, 1, 0x7fff, 0x8001, 0x7ffe, 0x8000],
            lo: [0x8000, 0x8000, 0, 0x4000, 0xc000, 0xbfff, 0xc001, 0xc000] },
        MulCase { pre: pf, op: VMADM, e: ALL, a: MUL_A, b: MUL_B,
            res: [0, 0, 0, 0xffff, 0x3fff, 0xc001, 0x7fff, 0x4000],
            hi: [0, 0, 0, 0xffff, 0, 0xffff, 0, 0],
            mid: [0, 0, 0, 0xffff, 0x3fff, 0xc001, 0xbffd, 0x4000],
            lo: [0x8000, 0x8000, 0x8000, 0xe000, 0, 0, 0x8003, 0x8000] },
        MulCase { pre: pf, op: VMADM, e: el(4), a: MUL_A, b: MUL_B,
            res: [0, 1, 0xffff, 0, 0x3fff, 0xc001, 0x7fff, 0x4000],
            hi: [0, 0, 0xffff, 0, 0, 0xffff, 0, 0],
            mid: [0, 1, 0xffff, 0, 0x3fff, 0xc001, 0xbffe, 0x4000],
            lo: [0x8000, 1, 0xffff, 0x3fff, 0, 0x7fff, 0x8001, 0] },
        MulCase { pre: pf, op: VMADN, e: ALL, a: mudn_a, b: MUL_B,
            res: [0x8000, 0, 0x8003, 0, 0, 0, 0xffff, 0x8000],
            hi: [0, 0xffff, 0xffff, 0xffff, 0, 0xffff, 0, 0],
            mid: [0, 0xffff, 0xffff, 0x8002, 0x4000, 0x4002, 0xbffd, 0x4000],
            lo: [0x8000, 0, 0x8003, 0, 0, 0, 0x8003, 0x8000] },
        MulCase { pre: Some((VMULF, H3)), op: VMADN, e: H3, a: mudn_a, b: MUL_B,
            res: [0x8000, 0, 0, 0, 0x8000, 0, 0, 0x8000],
            hi: [0, 0xffff, 0xffff, 0xffff, 0, 0xffff, 0xffff, 0],
            mid: [0, 0xffff, 0x8002, 0x8002, 0x4000, 0x4002, 0x4002, 0x4000],
            lo: [0x8000, 0, 0, 0, 0x8000, 0, 0, 0x8000] },
    ];
    for c in &cases {
        mul_case(c);
    }
}

#[test]
fn accumulator_wraps_at_48_bits() {
    // VMULF then three VMADH of 0x8000 * 0x8000 (lane 0) and
    // 0x7FFF * 0x8000 (lane 1).
    let mut m = Machine::with_program(&[
        v(VMULF, 2, 1, 0, ALL),
        v(VMADH, 2, 1, 0, ALL),
        v(VMADH, 2, 1, 0, ALL),
        v(VMADH, 2, 1, 0, ALL),
        brk(),
    ]);
    m.set_v(0, [0x8000, 0x7FFF, 0, 0, 0, 0, 0, 0]);
    m.set_v(1, [0x8000, 0x8000, 0, 0, 0, 0, 0, 0]);
    m.run();
    assert_eq!(m.v(2)[..2], [0x8000, 0x7FFF]);
    let (hi, mid, lo) = m.acc();
    assert_eq!(hi[..2], [0xC000, 0x4001]);
    assert_eq!(mid[..2], [0x8000, 0x0001]);
    assert_eq!(lo[..2], [0x8000, 0x8000]);
}

/// Accumulator preset used by the VRNDP/VRNDN vectors: VMUDH + VMADL of
/// two constant vectors.
fn rnd_case(op: u32, vs_reg: u32, res: [u16; 8], hi: [u16; 8], mid: [u16; 8], lo: [u16; 8]) {
    let mut m = Machine::with_program(&[
        v(VMUDH, 2, 11, 10, ALL),
        v(VMADL, 2, 11, 10, ALL),
        v(op, 2, vs_reg, 0, ALL),
        brk(),
    ]);
    m.set_v(
        10,
        [
            0x0000, 0x0001, 0x0001, 0x7FFF, 0xFFFF, 0x7FFF, 0x3FFF, 0x8000,
        ],
    );
    m.set_v(
        11,
        [
            0x0000, 0x0001, 0xFFFF, 0xFFFF, 0xFFFF, 0x7FFF, 0x7FFF, 0x7FFF,
        ],
    );
    m.set_v(
        0,
        [
            0x0000, 0x0001, 0x0002, 0x7FFF, 0xFFFF, 0x8000, 0x8001, 0x8002,
        ],
    );
    m.set_v(
        vs_reg as usize,
        [
            0x1234, 0x4567, 0x89AB, 0xCDEF, 0x0F0F, 0xF0F0, 0x5555, 0xAAAA,
        ],
    );
    m.run();
    assert_eq!(m.v(2), res, "op {op:#x} vs {vs_reg}");
    assert_eq!(m.acc(), (hi, mid, lo), "op {op:#x} vs {vs_reg}");
}

#[test]
#[rustfmt::skip]
fn vrndp_vrndn_round_by_sign() {
    rnd_case(VRNDP, 4,
        [0, 1, 0xFFFF, 0x8001, 1, 0x7FFF, 0x7fff, 0x8000],
        [0, 0, 0xffff, 0xffff, 0, 0x3fff, 0x1fff, 0xc000],
        [0, 1, 0xffff, 0x8001, 1, 0, 0x4000, 0x8000],
        [0, 1, 0, 0x7ffe, 0xfffd, 0xbfff, 0xa000, 0x3fff]);
    rnd_case(VRNDP, 5,
        [0, 2, 0xFFFF, 0x8001, 0, 0x7FFF, 0x7fff, 0x8000],
        [0, 0, 0xffff, 0xffff, 0, 0x3ffe, 0x1ffe, 0xc000],
        [0, 2, 0xffff, 0x8001, 0, 0x8001, 0xc002, 0x8000],
        [0, 0, 0, 0x7ffe, 0xfffe, 0x3fff, 0x1fff, 0x3fff]);
    rnd_case(VRNDN, 4,
        [0, 1, 0xFFFF, 0x8001, 1, 0x7FFF, 0x7fff, 0x8000],
        [0, 0, 0xffff, 0xffff, 0, 0x3fff, 0x1fff, 0xc000],
        [0, 1, 0xffff, 0x8001, 1, 1, 0x4001, 0x7fff],
        [0, 0, 2, 0xfffd, 0xfffe, 0x3fff, 0x1fff, 0xc001]);
    rnd_case(VRNDN, 5,
        [0, 1, 1, 0, 1, 0x7fff, 0x7fff, 0x8000],
        [0, 0, 0, 0, 0, 0x3fff, 0x1fff, 0xc000],
        [0, 1, 1, 0, 1, 1, 0x4001, 2],
        [0, 0, 0, 0x7ffe, 0xfffe, 0x3fff, 0x1fff, 0x3fff]);
}

#[test]
fn vmacq_oddifies_the_accumulator() {
    let mut m = Machine::with_program(&[v(VMACQ, 3, 1, 2, ALL), brk()]);
    // Accumulator bits 47..16 per lane.
    let inputs: [i64; 8] = [
        0x0000_0000,
        0x0000_001F,
        0x0000_0040,
        0x0000_0060,
        -0x40,
        -0x20,
        0x7FFF_FFC0,
        -0x8000_0000,
    ];
    for i in 0..8 {
        m.rsp.vu.set_acc(i, inputs[i] << 16);
    }
    m.run();
    let mid_top: Vec<i64> = (0..8).map(|i| m.rsp.vu.acc(i) >> 16).collect();
    // Bit 5 clear and |value| >= 64: one step of 32 toward zero.
    assert_eq!(
        mid_top,
        [
            0,
            0x1F,
            0x20,
            0x60,
            -0x20,
            -0x20,
            0x7FFF_FFA0,
            -0x8000_0000 + 0x20
        ]
    );
    assert_eq!(m.v(3), [0, 0, 0x10, 0x30, 0xFFF0, 0xFFF0, 0x7FF0, 0x8000]);
}

// --- add / logic / select -----------------------------------------------------

fn vop_run(op: u32, e: u32, vs: [u16; 8], vt: [u16; 8], vco: u16, vcc: u16, vce: u8) -> Machine {
    let mut m = Machine::with_program(&[v(op, 2, 1, 0, e), brk()]);
    m.set_v(1, vs);
    m.set_v(0, vt);
    m.rsp.vu.set_vco(vco);
    m.rsp.vu.set_vcc(vcc);
    m.rsp.vu.set_vce(vce);
    for i in 0..8 {
        m.rsp.vu.set_acc(i, 0x1234_5678_9ABC);
    }
    m.run();
    m
}

#[test]
fn vadd_vsub_saturate_and_use_carry() {
    let s = [0, 1, 0x7FFF, 0x8000, 0x7FFF, 0xFFFF, 0x8000, 5];
    let t = [0, 2, 0x7FFF, 0x8001, 0x0001, 0x8000, 0x0001, 3];
    let m = vop_run(0x10, ALL, s, t, 0xFF01, 0, 0);
    assert_eq!(m.v(2), [1, 3, 0x7FFF, 0x8000, 0x7FFF, 0x8000, 0x8001, 8]);
    assert_eq!(m.acc().2, [1, 3, 0xFFFE, 0x0001, 0x8000, 0x7FFF, 0x8001, 8]);
    assert_eq!(m.rsp.vu.vco(), 0);
    let m = vop_run(0x11, ALL, s, t, 0x0001, 0, 0);
    assert_eq!(
        m.v(2),
        [0xFFFF, 0xFFFF, 0, 0xFFFF, 0x7FFE, 0x7FFF, 0x8000, 2]
    );
    assert_eq!(m.acc().2[0], 0xFFFF);
    assert_eq!(m.acc().2[5], 0x7FFF);
    // The accumulator above the low lanes is untouched.
    assert_eq!(m.acc().1, [0x5678; 8]);
}

#[test]
fn vaddc_vsubc_vabs_flags() {
    let s = [
        0x0001, 0x7FFF, 0xF000, 0xF000, 0xFFFF, 0x8000, 0x0050, 0x0050,
    ];
    let t = [
        0x0001, 0x7FFF, 0x1000, 0xF001, 0xFFFF, 0xFFFF, 0x0050, 0x0051,
    ];
    let m = vop_run(0x14, ALL, s, t, 0xFFFF, 0, 0);
    assert_eq!(m.v(2), [2, 0xFFFE, 0, 0xE001, 0xFFFE, 0x7FFF, 0xA0, 0xA1]);
    assert_eq!(m.rsp.vu.vco(), 0b0011_1100);
    let m = vop_run(0x15, ALL, s, t, 0, 0, 0);
    assert_eq!(m.v(2), [0, 0, 0xE000, 0xFFFF, 0, 0x8001, 0, 0xFFFF]);
    // carry = borrow, high = not equal
    assert_eq!(m.rsp.vu.vco(), 0b1010_1100_1010_1000);
    let m = vop_run(
        0x13,
        ALL,
        [0x1234, 0x8765, 0, 0xFFFF, 0xFFFF, 1, 0x8000, 0x8000],
        [5, 5, 5, 5, 0x8000, 0x8000, 1, 0xFFFF],
        0,
        0,
        0,
    );
    assert_eq!(m.v(2), [5, 0xFFFB, 0, 0xFFFB, 0x7FFF, 0x8000, 0xFFFF, 1]);
    assert_eq!(m.acc().2[4], 0x8000);
}

#[test]
fn compares_select_and_set_vcc() {
    let s = [
        0x1234, 0x1234, 0x1234, 0xF234, 0xF234, 0xF234, 0xF234, 0x1234,
    ];
    let t = [
        0x1234, 0x1233, 0x1235, 0xF233, 0xF234, 0xF235, 0x1234, 0xF234,
    ];
    // VLT: lane 0 is equal; with VCO carry + ne set it counts as less.
    let m = vop_run(0x20, ALL, s, t, 0x0101, 0xFFFF, 0);
    assert_eq!(m.rsp.vu.vcc(), 0b0110_0101);
    assert_eq!(
        m.v(2),
        [
            0x1234, 0x1233, 0x1234, 0xF233, 0xF234, 0xF234, 0xF234, 0xF234
        ]
    );
    assert_eq!(m.rsp.vu.vco(), 0);
    // VEQ: lane 4 is equal but its ne bit is set.
    let m = vop_run(0x21, ALL, s, t, 0x1000, 0, 0);
    assert_eq!(m.rsp.vu.vcc(), 0b0000_0001);
    assert_eq!(m.v(2), t);
    let m = vop_run(0x22, ALL, s, t, 0x1000, 0, 0);
    assert_eq!(m.rsp.vu.vcc(), 0b1111_1110 | 0b0001_0000);
    assert_eq!(m.v(2), s);
    // VGE: lane 0 is equal with carry + ne -> not ge.
    let m = vop_run(0x23, ALL, s, t, 0x0101, 0, 0);
    assert_eq!(m.rsp.vu.vcc(), 0b1001_1010);
    // VMRG selects by VCC low and clears VCO.
    let m = vop_run(0x27, ALL, s, t, 0xFFFF, 0x00F0, 0);
    assert_eq!(m.v(2), [t[0], t[1], t[2], t[3], s[4], s[5], s[6], s[7]]);
    assert_eq!(m.rsp.vu.vco(), 0);
}

#[test]
fn clip_ops_vch_vcl_vcr() {
    let s = [
        0x8000, 0xFFFE, 0xFFFF, 0x0000, 0x0000, 0x0001, 0x7FFE, 0x7FFF,
    ];
    let t = [
        0x0000, 0x0001, 0x7FFE, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF, 0x0000,
    ];
    let m = vop_run(0x25, ALL, s, t, 0, 0, 0);
    // Lane by lane (vs = s, vt = t):
    // 0: signs differ, sum = -32768 -> le, -t = 0; ge = t<0 = 0; ne
    // 1: differ, sum = -1 -> le, vce, -t = 0xFFFF; ge = 0
    // 2: differ, sum > 0 -> vs; ge = 0; ne
    // 3: same sign, s-t < 0 -> vs; ne
    // 4: differ, sum = -32768 -> le, -t = 0x8000; ge = 1; ne
    // 5: differ, sum = -1 -> le, vce, -t = 2; ge = 1
    // 6: differ, sum = 0x7FFD > 0 -> vs; ge = 1; ne
    // 7: same, s-t > 0 -> ge, vt; ne
    assert_eq!(m.v(2), [0, 0xFFFF, 0xFFFF, 0, 0x8000, 0x0002, 0x7FFE, 0]);
    assert_eq!(m.rsp.vu.vcc(), (0b1111_0000 << 8) | 0b0011_0011);
    assert_eq!(m.rsp.vu.vce_bits(), 0b0010_0010);
    assert_eq!(m.rsp.vu.vco(), (0b1101_1101 << 8) | 0b0111_0111);

    // VCL: lane 0 sign path with VCE, lane 1 sign path without, lane 2
    // unsigned ge path, lane 3 keeps VCC high (ne set).
    let s = [0x0001, 0x0000, 0x8000, 0x1234, 0, 0, 0, 0];
    let t = [0xFFFF, 0x0000, 0x7FFF, 0x0001, 0, 0, 0, 0];
    let vco = 0b0000_0011 | (0b0000_1000 << 8);
    let vcc = 0b0000_1000 << 8;
    let m = vop_run(0x24, ALL, s, t, vco, vcc, 0b0000_0001);
    // 0: sum = 0 with carry, VCE -> le -> -t = 1
    // 1: sum = 0 without carry -> le -> -0 = 0
    // 2: 0x8000 >= 0x7FFF -> ge -> t
    // 3: keeps VCC high -> t
    assert_eq!(m.v(2)[..4], [0x0001, 0x0000, 0x7FFF, 0x0001]);
    assert_eq!(m.rsp.vu.vcc() & 0x0F0F, 0x0C03);
    assert_eq!((m.rsp.vu.vco(), m.rsp.vu.vce_bits()), (0, 0));

    // VCR: one's complement clip.
    let s = [0x0010, 0xFFF0, 0x0005, 0x0020, 0, 0, 0, 0];
    let t = [0xFFF8, 0x0008, 0x0008, 0x0008, 0, 0, 0, 0];
    let m = vop_run(0x26, ALL, s, t, 0xFFFF, 0, 0xFF);
    // 0: differ, sum = 8 -> vs; 1: differ, sum = -8 -> !t = 0xFFF7
    // 2: same, 5 - 8 < 0 -> vs; 3: same, ge -> t
    assert_eq!(m.v(2)[..4], [0x0010, 0xFFF7, 0x0005, 0x0008]);
    assert_eq!((m.rsp.vu.vco(), m.rsp.vu.vce_bits()), (0, 0));
}

#[test]
fn logical_ops_and_reserved_opcodes() {
    let s = [
        0x1111, 0x1245, 0x3333, 0x4444, 0xB0C5, 0x6666, 0x0000, 0xFFFF,
    ];
    let t = [
        0xFF0F, 0xEF20, 0x0000, 0xFFFF, 0x3312, 0x0000, 0xEFEF, 0xEFEF,
    ];
    let ops: [(u32, fn(u16, u16) -> u16); 6] = [
        (0x28, |a, b| a & b),
        (0x29, |a, b| !(a & b)),
        (0x2A, |a, b| a | b),
        (0x2B, |a, b| !(a | b)),
        (0x2C, |a, b| a ^ b),
        (0x2D, |a, b| !(a ^ b)),
    ];
    for (op, f) in ops {
        let m = vop_run(op, ALL, s, t, 0x1234, 0x5678, 0x9A);
        let want: Vec<u16> = (0..8).map(|i| f(s[i], t[i])).collect();
        assert_eq!(m.v(2).to_vec(), want);
        assert_eq!(m.acc().2.to_vec(), want);
        assert_eq!(m.rsp.vu.vco(), 0x1234);
    }
    // Encodings without a function: vd = 0, ACC low = vs + vt, flags kept.
    for op in [
        0x12u32, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1E, 0x1F, 0x2E, 0x2F, 0x38, 0x3E,
    ] {
        let m = vop_run(op, ALL, s, t, 0x1234, 0x5678, 0x9A);
        assert_eq!(m.v(2), [0; 8], "op {op:#x}");
        let want: Vec<u16> = (0..8).map(|i| s[i].wrapping_add(t[i])).collect();
        assert_eq!(m.acc().2.to_vec(), want, "op {op:#x}");
        assert_eq!(m.rsp.vu.vco(), 0x1234);
    }
    // VNOP / VNULL change nothing.
    for op in [0x37u32, 0x3F] {
        let m = vop_run(op, ALL, s, t, 0, 0, 0);
        assert_eq!(m.v(2), [0; 8]);
        assert_eq!(m.acc().2, [0x9ABC; 8]);
    }
}

#[test]
fn vsar_reads_accumulator_slices() {
    let mut m = Machine::with_program(&[
        v(VSAR, 2, 0, 0, 8),
        v(VSAR, 3, 0, 0, 9),
        v(VSAR, 4, 0, 0, 10),
        v(VSAR, 5, 0, 0, 0),
        brk(),
    ]);
    for i in 0..8 {
        m.rsp
            .vu
            .set_acc(i, ((0x8123_4567_89ABu64 as i64) << 16) >> 16);
    }
    m.set_v(5, [7; 8]);
    m.run();
    assert_eq!(m.v(2), [0x8123; 8]);
    assert_eq!(m.v(3), [0x4567; 8]);
    assert_eq!(m.v(4), [0x89AB; 8]);
    assert_eq!(m.v(5), [0; 8]);
}

#[test]
fn element_modifiers_select_lanes() {
    let t = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17];
    let pat: [(u32, [usize; 8]); 7] = [
        (0, [0, 1, 2, 3, 4, 5, 6, 7]),
        (1, [0, 1, 2, 3, 4, 5, 6, 7]),
        (2, [0, 0, 2, 2, 4, 4, 6, 6]),
        (3, [1, 1, 3, 3, 5, 5, 7, 7]),
        (4, [0, 0, 0, 0, 4, 4, 4, 4]),
        (7, [3, 3, 3, 3, 7, 7, 7, 7]),
        (13, [5; 8]),
    ];
    for (e, lanes) in pat {
        let m = vop_run(0x2A, e, [0; 8], t, 0, 0, 0);
        let want: Vec<u16> = lanes.iter().map(|&l| t[l]).collect();
        assert_eq!(m.v(2).to_vec(), want, "e {e}");
    }
}

// --- single-lane ops ----------------------------------------------------------

#[test]
fn vmov_uses_the_element_modified_source_lane() {
    let t = [
        0x0880, 0x0990, 0x0AA0, 0x0BB0, 0x0CC0, 0x0DD0, 0x0EE0, 0x0FF0,
    ];
    // e = 0q (2), destination lane 5: the 0q pattern maps lane 5 to 4.
    let mut m = Machine::with_program(&[v(0x33, 2, 5, 0, 2), brk()]);
    m.set_v(0, t);
    m.set_v(2, [0xAAAA; 8]);
    m.run();
    let mut want = [0xAAAA; 8];
    want[5] = 0x0CC0;
    assert_eq!(m.v(2), want);
    assert_eq!(m.acc().2, vector::select(&t, 2));
}

#[test]
fn reciprocals_through_the_divide_unit() {
    // VRCP of 2 (lane e&7 = 1) into lane 3; VRCPH fetches the high half.
    let mut m = Machine::with_program(&[v(0x30, 2, 3, 0, 9), v(0x32, 4, 0, 0, 9), brk()]);
    m.set_v(0, [0, 2, 0, 0, 0, 0, 0, 0]);
    m.run();
    assert_eq!(m.v(2)[3], 0xE000);
    assert_eq!(m.v(4)[0], 0x3FFF);

    // 32-bit input 0x0001_0000: VRCPH loads the high half, VRCPL takes
    // the low half -> 0x7FFF_C000 >> 16.
    let mut m = Machine::with_program(&[
        v(0x32, 2, 0, 0, 8), // DivIn = v0[0] = 0x0001
        v(0x31, 2, 1, 0, 9), // low half = v0[1]; result low -> lane 1
        v(0x32, 2, 2, 0, 8), // DivOut -> lane 2
        brk(),
    ]);
    m.set_v(0, [0x0001, 0x0000, 0, 0, 0, 0, 0, 0]);
    m.run();
    assert_eq!((m.v(2)[2], m.v(2)[1]), (0x0000, 0x7FFF));

    // VRSQ of 1 -> 0x7FFF_C000; of 4 -> half of that.
    let mut m = Machine::with_program(&[
        v(0x34, 2, 0, 0, 8),
        v(0x36, 2, 1, 0, 8),
        v(0x34, 3, 0, 0, 9),
        v(0x36, 3, 1, 0, 9),
        brk(),
    ]);
    m.set_v(0, [1, 4, 0, 0, 0, 0, 0, 0]);
    m.run();
    assert_eq!((m.v(2)[1], m.v(2)[0]), (0x7FFF, 0xC000));
    assert_eq!((m.v(3)[1], m.v(3)[0]), (0x3FFF, 0xE000));
    assert_eq!(divide::reciprocal(0), 0x7FFF_FFFF);
    assert_eq!(divide::inv_sqrt(-32768), 0xFFFF_0000);
}

// --- moves ----------------------------------------------------------------------

#[test]
fn mtc2_mfc2_cfc2_ctc2_edges() {
    let mut m = Machine::with_program(&[
        lui(1, 0x1234),
        ori(1, 1, 0xABCD),
        mtc2(1, 5, 15), // only byte 15 <- 0xAB
        mtc2(1, 6, 3),  // bytes 3, 4
        mfc2(2, 7, 15), // byte 15 + byte 0 (wraps)
        mfc2(3, 6, 3),
        lui(4, 0x1234),
        ori(4, 4, 0x8678),
        ctc2(4, 0),
        ctc2(4, 1),
        ctc2(4, 2),
        cfc2(5, 0),
        cfc2(6, 1),
        cfc2(7, 2),
        cfc2(8, 3),
        brk(),
    ]);
    m.set_v(5, [0x1111; 8]);
    m.set_v(7, [0x8001, 0, 0, 0, 0, 0, 0, 0x0080]);
    m.run();
    assert_eq!(m.v(5)[7], 0x11AB);
    assert_eq!(m.v(6)[1], 0x00AB);
    assert_eq!(m.v(6)[2], 0xCD00);
    assert_eq!(m.rsp.gpr[2], 0xFFFF_8080);
    assert_eq!(m.rsp.gpr[3], 0xFFFF_ABCD);
    assert_eq!(m.rsp.gpr[5], 0xFFFF_8678);
    assert_eq!(m.rsp.gpr[6], 0xFFFF_8678);
    assert_eq!(m.rsp.gpr[7], 0x78);
    assert_eq!(m.rsp.gpr[8], 0x78);
}

// --- vector loads / stores ---------------------------------------------------

fn dmem_ramp(m: &mut Machine) {
    for i in 0..4096 {
        m.rsp.dmem[i] = i as u8;
    }
}

fn bytes(m: &Machine, r: usize) -> [u8; 16] {
    let mut b = [0u8; 16];
    for i in 0..16 {
        b[i] = m.rsp.vu.byte(r, i);
    }
    b
}

#[test]
fn scalar_and_quad_loads_stop_at_register_end() {
    // LLV with e=13 loads only 3 bytes; LQV stops at the 16-byte
    // boundary and LRV fills the tail; LDV wraps at the end of DMEM.
    let mut m = Machine::with_program(&[
        ori(1, 0, 0x123),
        lwc2(2, 1, 13, 0, 1), // LLV v1[13]
        lwc2(4, 2, 0, 0, 1),  // LQV v2: 0x123..0x12F -> bytes 0..12
        lwc2(5, 2, 0, 1, 1),  // LRV v2: 0x130..0x132 -> bytes 13..15
        ori(3, 0, 0xFFC),
        lwc2(3, 3, 0, 0, 3), // LDV v3: 0xFFC..0x003
        brk(),
    ]);
    dmem_ramp(&mut m);
    m.run();
    let b1 = bytes(&m, 1);
    assert_eq!(&b1[13..], &[0x23, 0x24, 0x25]);
    assert_eq!(&b1[..13], &[0; 13]);
    let want: Vec<u8> = (0x23u8..0x33).collect();
    assert_eq!(bytes(&m, 2).to_vec(), want);
    assert_eq!(&bytes(&m, 3)[..8], &[0xFC, 0xFD, 0xFE, 0xFF, 0, 1, 2, 3]);
}

#[test]
fn packed_loads_rotate_in_the_aligned_window() {
    let mut m = Machine::with_program(&[
        ori(1, 0, 0x103),
        lwc2(6, 1, 0, 0, 1), // LPV
        lwc2(7, 2, 0, 0, 1), // LUV
        lwc2(8, 3, 0, 0, 1), // LHV
        lwc2(6, 4, 1, 0, 1), // LPV e=1
        brk(),
    ]);
    dmem_ramp(&mut m);
    m.run();
    let lpv: Vec<u16> = (0..8).map(|i| ((0x03 + i) as u16) << 8).collect();
    assert_eq!(m.v(1).to_vec(), lpv);
    let luv: Vec<u16> = (0..8).map(|i| ((0x03 + i) as u16) << 7).collect();
    assert_eq!(m.v(2).to_vec(), luv);
    let lhv: Vec<u16> = (0..8)
        .map(|i| (((0x03 + 2 * i) & 15) as u16) << 7)
        .collect();
    assert_eq!(m.v(3).to_vec(), lhv);
    // e = 1: bytes at (15 + i + 3) & 15 of the window at 0x100.
    let lpv1: Vec<u16> = (0..8).map(|i| (((18 + i) & 15) as u16) << 8).collect();
    assert_eq!(m.v(4).to_vec(), lpv1);
}

#[test]
fn transpose_load_store_round_trip() {
    // LTV scatters one lane into each of v8..v15; STV gathers it back.
    let mut m = Machine::with_program(&[
        ori(1, 0, 0x200),
        lwc2(11, 8, 0, 0, 1),
        ori(2, 0, 0x300),
        swc2(11, 8, 0, 0, 2),
        brk(),
    ]);
    dmem_ramp(&mut m);
    m.run();
    for i in 0..8 {
        let w = m.v(8 + i)[i];
        assert_eq!(w, (((2 * i) as u16) << 8) | (2 * i + 1) as u16);
    }
    let src = m.rsp.dmem[0x200..0x210].to_vec();
    assert_eq!(m.rsp.dmem[0x300..0x310].to_vec(), src);
    // e = 2 rotates the register sequence by one.
    let mut m = Machine::with_program(&[ori(1, 0, 0x200), lwc2(11, 16, 2, 0, 1), brk()]);
    dmem_ramp(&mut m);
    m.run();
    assert_eq!(m.v(17)[0], 0x0203);
    assert_eq!(m.v(16)[7], 0x0001);
}

#[test]
fn stores_wrap_inside_the_register() {
    let mut m = Machine::with_program(&[
        ori(1, 0, 0x400),
        swc2(2, 1, 15, 0, 1), // SLV e=15 -> bytes 15, 0, 1, 2
        ori(2, 0, 0x419),
        swc2(4, 1, 4, 0, 2), // SQV from 0x419: 7 bytes, elements 4..10
        ori(3, 0, 0x435),
        swc2(5, 1, 0, 0, 3), // SRV: 5 bytes to 0x430, elements 11..15
        ori(4, 0, 0x444),
        swc2(6, 1, 0, 0, 4), // SPV
        ori(5, 0, 0x452),
        swc2(10, 1, 0, 0, 5), // SWV
        brk(),
    ]);
    let mut b = [0u8; 16];
    for i in 0..16 {
        b[i] = 0xA0 + i as u8;
    }
    for i in 0..8 {
        m.rsp.vu.regs[1][i] = ((b[2 * i] as u16) << 8) | b[2 * i + 1] as u16;
    }
    m.run();
    assert_eq!(&m.rsp.dmem[0x400..0x404], &[0xAF, 0xA0, 0xA1, 0xA2]);
    let sqv: Vec<u8> = (4..11).map(|i| b[i]).collect();
    assert_eq!(m.rsp.dmem[0x419..0x420].to_vec(), sqv);
    let srv: Vec<u8> = (11..16).map(|i| b[i]).collect();
    assert_eq!(m.rsp.dmem[0x430..0x435].to_vec(), srv);
    let spv: Vec<u8> = (0..8).map(|i| b[2 * i]).collect();
    assert_eq!(m.rsp.dmem[0x444..0x44C].to_vec(), spv);
    // SWV at 0x452: 16 bytes rotated inside 0x450..0x45F.
    for i in 0..16 {
        assert_eq!(m.rsp.dmem[0x450 + ((2 + i) & 15)], b[i]);
    }
}

#[test]
fn fourth_byte_forms_sfv_lfv() {
    let mut m = Machine::with_program(&[
        ori(1, 0, 0x500),
        swc2(9, 1, 0, 0, 1), // SFV e=0 -> lanes 0..3 at +0, 4, 8, 12
        swc2(9, 1, 8, 1, 1), // SFV e=8 -> lanes 4..7 at 0x510..
        lwc2(9, 2, 0, 0, 1), // LFV e=0 back
        brk(),
    ]);
    m.set_v(
        1,
        [
            0x0100, 0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x0800,
        ],
    );
    m.run();
    let d = &m.rsp.dmem;
    assert_eq!(
        [d[0x500], d[0x504], d[0x508], d[0x50C]],
        [0x02, 0x04, 0x06, 0x08]
    );
    assert_eq!(d[0x510], 0x0A);
    assert_eq!(m.v(2)[..4], [0x0100, 0x0200, 0x0300, 0x0400]);
}

// --- scalar unit ------------------------------------------------------------------

#[test]
fn break_in_delay_slot_and_pc_after_break() {
    let mut m = Machine::with_program(&[nop(), brk()]);
    m.write(4, 1 << 8); // set INTBREAK
    m.run();
    assert_eq!(m.rsp.pc(), 8);
    assert_eq!(m.read(4) & 3, 3);
    assert_ne!(m.intr & crate::n64::mem::intr::SP, 0);
    m.write(4, 1 << 3); // clear intr
    assert_eq!(m.intr, 0);

    let mut m = Machine::with_program(&[beq(0, 0, 6), brk()]);
    m.run();
    assert_eq!(m.rsp.pc(), 0x1C);
    let mut m = Machine::with_program(&[bne(0, 0, 6), brk()]);
    m.run();
    assert_eq!(m.rsp.pc(), 0x8);
    assert_eq!(m.intr, 0, "no interrupt without INTBREAK");
}

#[test]
fn pc_wraps_and_jumps_mask_to_imem() {
    let mut m = Machine::new();
    m.load_at(0xFF8, &[addiu(1, 0, 5), addiu(2, 0, 6)]);
    m.load_at(0, &[addiu(3, 0, 7), brk()]);
    m.start(0xFF8);
    m.finish();
    assert_eq!(m.rsp.gpr[1..4], [5, 6, 7]);
    // JR ignores the high address bits; the delay slot runs.
    let mut m = Machine::with_program(&[
        lui(1, 0xF00F),
        ori(1, 1, 0x0018),
        special(1, 0, 0, 0, 8), // jr r1
        addiu(5, 0, 1),         // delay slot
        brk(),                  // skipped
        nop(),
        addiu(6, 0, 2), // 0x18
        brk(),
    ]);
    m.run();
    assert_eq!((m.rsp.gpr[5], m.rsp.gpr[6]), (1, 2));
    assert_eq!(m.rsp.pc(), 0x20);
}

#[test]
fn unaligned_scalar_access_and_dmem_wrap() {
    let mut m = Machine::with_program(&[
        lui(1, 0x1122),
        ori(1, 1, 0x3344),
        sw(1, 0xFFE, 0), // wraps: FFE FFF 000 001
        lw(2, 0xFFE, 0),
        lw(3, 0x1001, 0),    // high bits ignored
        i(33, 0, 4, 0xFFF),  // lh from 0xFFF: bytes FFF, 000
        i(36, 0, 5, 0x1000), // lbu 0x000
        brk(),
    ]);
    m.run();
    assert_eq!(&m.rsp.dmem[0xFFE..], &[0x11, 0x22]);
    assert_eq!(&m.rsp.dmem[..2], &[0x33, 0x44]);
    assert_eq!(m.rsp.gpr[2], 0x1122_3344);
    assert_eq!(m.rsp.gpr[3] >> 24, 0x44);
    assert_eq!(m.rsp.gpr[4], 0x2233);
    assert_eq!(m.rsp.gpr[5], 0x33);
}

#[test]
fn link_branches_and_r0() {
    let mut m = Machine::with_program(&[
        addiu(1, 0, -1),
        i(1, 1, 0x10, 2), // bltzal r1, +2 (taken) at 0x04
        nop(),
        addiu(2, 0, 9),   // skipped
        i(1, 0, 0x10, 2), // bltzal r0 at 0x10: not taken, still links
        nop(),
        addiu(0, 0, 5), // r0 stays 0
        brk(),
    ]);
    m.run();
    assert_eq!(m.rsp.gpr[2], 0);
    assert_eq!(m.rsp.gpr[31], 0x18);
    assert_eq!(m.rsp.gpr[0], 0);
}

#[test]
fn status_semaphore_and_self_halt() {
    let mut m = Machine::new();
    m.write(7, 0);
    assert_eq!(m.read(7), 0);
    assert_eq!(m.read(7), 1);
    // Signals: set 0 and 7; set + clear together keeps the state.
    m.write(4, (1 << 10) | (1 << 24));
    assert_eq!(m.read(4) & (0xFF << 7), (1 << 7) | (1 << 14));
    m.write(4, (1 << 9) | (1 << 10));
    assert_eq!(m.read(4) & (1 << 7), 1 << 7);
    m.write(4, 1 << 9);
    assert_eq!(m.read(4) & (1 << 7), 0);
    // The RSP halts itself through MTC0 SP_STATUS; the BREAK never runs.
    let mut m = Machine::with_program(&[ori(1, 0, 2), mtc0(1, 4), nop(), brk()]);
    m.run();
    assert_eq!(m.read(4), status::HALT);
    // The RSP reads its own registers through MFC0.
    let mut m = Machine::with_program(&[mtc0(0, 7), mfc0(2, 7), mfc0(3, 7), mfc0(4, 4), brk()]);
    m.write(4, 1 << 18); // set sig4
    m.run();
    assert_eq!((m.rsp.gpr[2], m.rsp.gpr[3]), (0, 1));
    assert_eq!(m.rsp.gpr[4], 1 << 11);
}

#[test]
fn single_step_runs_one_instruction() {
    let mut m = Machine::with_program(&[addiu(1, 0, 1), addiu(2, 0, 2), brk()]);
    m.write(4, 1 << 6); // set SSTEP
    m.rsp.set_pc(0);
    m.write(4, 1);
    m.tick(100);
    assert!(m.rsp.halted());
    assert_eq!((m.rsp.gpr[1], m.rsp.gpr[2], m.rsp.pc()), (1, 0, 4));
    m.write(4, 1);
    m.tick(100);
    assert_eq!((m.rsp.gpr[2], m.rsp.pc()), (2, 8));
}

// --- DMA -----------------------------------------------------------------------------

#[test]
fn dma_rows_count_skip_and_readback() {
    let mut m = Machine::new();
    for i in 0..0x400 {
        m.rdram.mem[0x1000 + i] = i as u8;
    }
    // 3 rows of 16 bytes, 16 bytes skipped between rows: RDRAM -> DMEM 0x80.
    m.write(0, 0x080);
    m.write(1, 0x1000);
    m.write(2, (16 << 20) | (2 << 12) | 15);
    assert_eq!(m.read(6), 1, "busy right after start");
    assert_eq!(m.read(4) & status::DMA_BUSY, status::DMA_BUSY);
    m.tick(1000);
    assert_eq!(m.read(6), 0);
    for r in 0..3 {
        for k in 0..16 {
            assert_eq!(m.rsp.dmem[0x80 + r * 16 + k], (r * 32 + k) as u8);
        }
    }
    assert_eq!(m.read(0), 0x0B0);
    // The skip is added between rows only (krom DMAAlignment-SP).
    assert_eq!(m.read(1), 0x1000 + 3 * 16 + 2 * 16);
    assert_eq!(m.read(2), (16 << 20) | 0xFF8);
    assert_eq!(m.read(3), (16 << 20) | 0xFF8);

    // IMEM -> RDRAM, wrapping at the end of IMEM, low address bits ignored.
    m.rsp.imem_mut()[0xFF8..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    m.rsp.imem_mut()[..8].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
    m.write(0, 0x1FF8);
    m.write(1, 0x2003);
    m.write(3, 15);
    m.tick(1000);
    assert_eq!(
        m.rdram.mem[0x2000..0x2010].to_vec(),
        (1..=16).collect::<Vec<u8>>()
    );
    assert_eq!(m.read(0), 0x1008);
}

#[test]
fn dma_queue_holds_one_pending_transfer() {
    let mut m = Machine::new();
    m.rdram.mem[0x100] = 0xAA;
    m.rdram.mem[0x200] = 0xBB;
    m.write(0, 0);
    m.write(1, 0x100);
    m.write(2, 0xFF8);
    m.write(0, 0x10);
    m.write(1, 0x200);
    m.write(2, 7);
    assert_eq!(m.read(5), 1, "second transfer is pending");
    m.write(0, 0x800);
    m.write(2, 7); // dropped while full
    assert_eq!(m.read(0), 0, "reads show the active transfer");
    m.tick(5000);
    assert_eq!((m.read(5), m.read(6)), (0, 0));
    assert_eq!(m.rsp.dmem[0x100 - 0x100], 0xAA);
    assert_eq!(m.rsp.dmem[0x10], 0xBB);
    assert_eq!(m.read(0), 0x18);
}

#[test]
fn rsp_waits_on_its_own_dma() {
    // Microcode starts a DMA and polls DMA_BUSY (COP0 6) until clear.
    let mut m = Machine::with_program(&[
        ori(1, 0, 0x300),
        mtc0(1, 0),
        ori(2, 0, 0x4000),
        mtc0(2, 1),
        ori(3, 0, 0x7F),
        mtc0(3, 2),
        mfc0(4, 6),
        bne(4, 0, -2),
        nop(),
        lw(5, 0x300, 0),
        brk(),
    ]);
    m.rdram.mem[0x4000..0x4004].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    m.run();
    assert_eq!(m.rsp.gpr[5], 0xDEAD_BEEF);
}

// --- timing ------------------------------------------------------------------------------

fn cycles_of(prog: &[u32]) -> u64 {
    let mut m = Machine::with_program(prog);
    m.rsp.set_pc(0);
    m.write(4, 1);
    m.tick(10_000);
    assert!(m.rsp.halted());
    // `run` pads the idle remainder; the issue clock holds the busy part.
    m.rsp.timing.last
}

#[test]
fn dual_issue_and_stalls() {
    let paired = cycles_of(&[
        addiu(1, 0, 1),
        v(0x28, 2, 3, 4, 0),
        addiu(2, 0, 1),
        v(0x28, 5, 3, 4, 0),
        brk(),
    ]);
    let single = cycles_of(&[
        addiu(1, 0, 1),
        addiu(2, 0, 1),
        addiu(3, 0, 1),
        addiu(4, 0, 1),
        brk(),
    ]);
    assert_eq!((paired, single), (3, 5));
    // A pair whose first op writes a register the second reads splits.
    let split = cycles_of(&[v(0x28, 2, 3, 4, 0), i(58, 0, 2, 0), brk()]);
    // vand @1, the store waits for v2 until @5, break @6.
    assert_eq!(split, 6);
    // A vector result read by the next vector op stalls 3 cycles.
    let dep = cycles_of(&[v(0x28, 2, 3, 4, 0), v(0x28, 5, 2, 4, 0), brk()]);
    let indep = cycles_of(&[v(0x28, 2, 3, 4, 0), v(0x28, 5, 3, 4, 0), brk()]);
    assert_eq!(dep - indep, 3);
    // Load-use stall: 2 cycles.
    let lu = cycles_of(&[lw(1, 0, 0), addiu(2, 1, 1), brk()]);
    let nolu = cycles_of(&[lw(1, 0, 0), addiu(2, 3, 1), brk()]);
    assert_eq!(lu - nolu, 2);
}

// --- savestates ----------------------------------------------------------------------------

#[test]
fn savestate_round_trip() {
    let mut m = Machine::with_program(&[addiu(1, 0, 3), v(0x14, 2, 1, 0, 0), brk()]);
    m.set_v(0, [0xFFFF; 8]);
    m.set_v(1, [2; 8]);
    m.run();
    let mut w = aruan_snap::Writer::new();
    m.rsp.save(&mut w);
    let mut other = Rsp::new();
    other.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(other.vu.regs, m.rsp.vu.regs);
    assert_eq!(other.vu.acc_slice(0), m.rsp.vu.acc_slice(0));
    assert_eq!(other.vu.acc_slice(32), m.rsp.vu.acc_slice(32));
    assert_eq!(other.vu.vco(), m.rsp.vu.vco());
    assert_eq!(other.gpr, m.rsp.gpr);
    assert_eq!(other.pc(), m.rsp.pc());
    assert_eq!(other.dmem[..], m.rsp.dmem[..]);
    let mut w2 = aruan_snap::Writer::new();
    other.save(&mut w2);
    assert_eq!(w.buf, w2.buf);
}

#[test]
fn imem_rewrites_invalidate_decoded_words() {
    let mut m = Machine::with_program(&[addiu(1, 0, 1), brk()]);
    m.run();
    assert_eq!(m.rsp.gpr[1], 1);
    m.load_at(0, &[addiu(1, 0, 2)]);
    m.run();
    assert_eq!(m.rsp.gpr[1], 2);
}

/// Best instructions/s over several short windows (the machine may be busy).
fn best_rate(m: &mut Machine) -> f64 {
    let mut best = 0.0f64;
    for _ in 0..8 {
        let t = std::time::Instant::now();
        let mut n = 0u64;
        while t.elapsed().as_secs_f64() < 0.25 {
            m.rsp.retired = 0;
            m.run();
            n += m.rsp.retired;
        }
        best = best.max(n as f64 / t.elapsed().as_secs_f64());
    }
    best
}

/// Throughput probe: `cargo test --release --lib rsp_throughput -- --ignored --nocapture`.
#[test]
#[ignore]
fn rsp_throughput() {
    // A typical inner loop: vector loads, multiply-accumulate chain,
    // stores, scalar address updates.
    let body = [
        ori(1, 0, 0x100),
        ori(2, 0, 4000),
        lwc2(4, 1, 0, 0, 1),
        v(VMUDL, 3, 1, 2, ALL),
        lwc2(4, 2, 0, 1, 1),
        v(VMADM, 3, 1, 2, H0),
        addiu(1, 1, 0),
        v(VMADN, 3, 1, 2, H1),
        addiu(2, 2, -1),
        v(VMADH, 4, 1, 2, el(3)),
        swc2(4, 3, 0, 2, 1),
        v(0x24, 5, 4, 3, ALL),
        i(7, 2, 0, -10),
        v(0x28, 6, 5, 4, ALL),
        brk(),
    ];
    let mut m = Machine::with_program(&body);
    let rate = best_rate(&mut m);
    println!(
        "RSP: {:.1} M instructions/s ({:.2}x a 62.5 MHz RSP issuing one per cycle)",
        rate / 1e6,
        rate / 62.5e6
    );
}

#[test]
#[ignore]
fn rsp_throughput_split() {
    let scalar = [
        ori(2, 0, 4000),
        addiu(3, 3, 1),
        addiu(4, 4, 1),
        addiu(5, 5, 1),
        addiu(6, 6, 1),
        addiu(7, 7, 1),
        addiu(2, 2, -1),
        i(7, 2, 0, -7),
        addiu(8, 8, 1),
        brk(),
    ];
    let vector = [
        ori(2, 0, 4000),
        v(VMUDL, 3, 1, 2, ALL),
        v(VMADM, 3, 1, 2, H0),
        v(VMADN, 3, 1, 2, H1),
        v(VMADH, 4, 1, 2, el(3)),
        v(0x24, 5, 4, 3, ALL),
        addiu(2, 2, -1),
        i(7, 2, 0, -7),
        v(0x28, 6, 5, 4, ALL),
        brk(),
    ];
    for (name, body) in [("scalar", &scalar[..]), ("vector", &vector[..])] {
        let mut m = Machine::with_program(body);
        println!("{name}: {:.1} M/s", best_rate(&mut m) / 1e6);
    }
}

#[test]
#[ignore]
fn vu_raw_cost() {
    let mut vu = VectorUnit::new();
    for (name, op) in [
        ("vmadh", v(VMADH, 3, 1, 2, ALL)),
        ("vmadn h1", v(VMADN, 3, 1, 2, H1)),
        ("vmulf", v(VMULF, 3, 1, 2, ALL)),
        ("vand", v(0x28, 3, 1, 2, ALL)),
        ("vch", v(0x25, 3, 1, 2, ALL)),
        ("vaddc", v(0x14, 3, 1, 2, ALL)),
    ] {
        let t = std::time::Instant::now();
        for _ in 0..20_000_000 {
            vu.execute(std::hint::black_box(op));
        }
        println!("{name}: {:.2} ns", t.elapsed().as_secs_f64() / 20e6 * 1e9);
    }
}

// --- block execution vs the interpreter -------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// A random but well-formed instruction: registers drawn from a small
/// set so results feed each other (and stall), every vector function,
/// load/store form and element, short branches, COP0 moves to the SP
/// registers (DMA into DMEM and IMEM, status, semaphore) and BREAK.
fn random_word(r: &mut Rng) -> u32 {
    let g = |r: &mut Rng| 1 + r.below(7);
    let vr = |r: &mut Rng| r.below(12);
    match r.below(100) {
        0..=11 => {
            const F: [u32; 17] = [
                0x00, 0x02, 0x03, 0x04, 0x06, 0x07, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
                0x2A, 0x2B, 0x01,
            ];
            let f = F[r.below(17) as usize];
            special(g(r), g(r), g(r), r.below(32), f)
        }
        12..=19 => {
            const OP: [u32; 8] = [8, 9, 10, 11, 12, 13, 14, 15];
            i(
                OP[r.below(8) as usize],
                g(r),
                g(r),
                r.next() as i32 & 0xFFFF,
            )
        }
        20..=27 => {
            const OP: [u32; 8] = [32, 33, 35, 36, 37, 40, 41, 43];
            i(OP[r.below(8) as usize], g(r), g(r), r.below(64) as i32 - 32)
        }
        28..=33 => {
            let off = r.below(9) as i32 - 3;
            match r.below(8) {
                0 => i(4, g(r), g(r), off),
                1 => i(5, g(r), g(r), off),
                2 => i(6, g(r), 0, off),
                3 => i(7, g(r), 0, off),
                4 => i(1, g(r), [0, 1, 16, 17][r.below(4) as usize], off),
                5 => (2 << 26) | r.below(1024),
                6 => (3 << 26) | r.below(1024),
                _ => special(g(r), 0, [0, 31][r.below(2) as usize], 0, 8 + r.below(2)),
            }
        }
        34..=63 => v(r.below(64), vr(r), vr(r), vr(r), r.below(16)),
        64..=71 => lwc2(
            r.below(12),
            vr(r),
            r.below(16),
            r.below(16) as i32 - 8,
            g(r),
        ),
        72..=78 => swc2(
            r.below(12),
            vr(r),
            r.below(16),
            r.below(16) as i32 - 8,
            g(r),
        ),
        79..=82 => match r.below(4) {
            0 => mfc2(g(r), vr(r), r.below(16)),
            1 => mtc2(g(r), vr(r), r.below(16)),
            2 => cfc2(g(r), r.below(4)),
            _ => ctc2(g(r), r.below(4)),
        },
        83..=86 => mfc0(g(r), r.below(8)),
        87..=89 => {
            // DMA setup: address latches, then a length (read or write).
            match r.below(3) {
                0 => mtc0(g(r), 0),
                1 => mtc0(g(r), 1),
                _ => mtc0(g(r), 2 + r.below(2)),
            }
        }
        90 => mtc0(g(r), [7, 4][(r.below(3) == 0) as usize]),
        91 => brk(),
        _ => nop(),
    }
}

/// Everything observable, with the cycle model's state as what can still
/// matter: ready times already passed are equivalent, whatever their
/// value (compiled code leaves those of earlier blocks unwritten).
fn machine_state(
    m: &Machine,
) -> (
    Vec<u8>,
    u64,
    [u64; 64],
    [u64; 64],
    u64,
    u64,
    timing::Lead,
    bool,
    bool,
) {
    let mut w = aruan_snap::Writer::new();
    m.rsp.save(&mut w);
    let t = &m.rsp.timing;
    let mut bytes = w.buf;
    bytes.extend_from_slice(&m.rdram.mem[..0x10000]);
    bytes.extend_from_slice(&m.intr.to_le_bytes());
    (
        bytes,
        m.rsp.retired,
        t.gready.map(|r| r.saturating_sub(t.last)),
        t.vready.map(|r| r.saturating_sub(t.last)),
        t.last,
        t.last.wrapping_sub(t.last_mem_load).min(3),
        t.prev,
        t.prev_can_lead,
        t.after_delay,
    )
}

fn differential_run(seed: u64, chunks: usize) {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut a = Machine::new();
    for k in 0..1024 {
        let w = random_word(&mut r);
        a.rsp.imem_mut()[k * 4..k * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    // Poll loops on the SP status / DMA registers (some with a test of
    // the read value), as microcode waits for its DMA.
    for _ in 0..24 {
        let at = r.below(1020) as usize;
        let t = 1 + r.below(7);
        let mut words = vec![mfc0(t, 4 + r.below(3))];
        if r.below(2) == 0 {
            words.push(i(12, t, t, [1, 4, 8, 0x0C][r.below(4) as usize]));
        }
        let back = -(words.len() as i32) - 1;
        words.push(if r.below(2) == 0 {
            bne(t, 0, back)
        } else {
            beq(t, 0, back)
        });
        words.push(nop());
        for (k, w) in words.iter().enumerate() {
            let x = ((at + k) % 1024) * 4;
            a.rsp.imem_mut()[x..x + 4].copy_from_slice(&w.to_be_bytes());
        }
    }
    for b in a.rsp.dmem.iter_mut() {
        *b = r.next() as u8;
    }
    for x in a.rdram.mem[..0x10000].iter_mut() {
        *x = r.next() as u8;
    }
    // Small register values keep DMA addresses inside the seeded RDRAM.
    for g in 1..32 {
        a.rsp.gpr[g] = r.next() & 0xFFF8;
    }
    for v in 0..32 {
        for l in 0..8 {
            a.rsp.vu.regs[v][l] = r.next() as u16;
        }
    }
    let mut b = Machine::new();
    b.rsp.dmem.copy_from_slice(&a.rsp.dmem[..]);
    b.rsp.imem_mut().copy_from_slice(&a.rsp.imem[..]);
    b.rdram.mem[..0x10000].copy_from_slice(&a.rdram.mem[..0x10000]);
    b.rsp.gpr = a.rsp.gpr;
    b.rsp.vu.regs = a.rsp.vu.regs;
    a.rsp.set_fast(false);
    b.rsp.set_fast(true);
    for m in [&mut a, &mut b] {
        m.start(0);
    }
    for c in 0..chunks {
        let span = if r.below(4) == 0 { 8 } else { 400 };
        let n = 1 + r.below(span);
        a.tick(n);
        b.tick(n);
        let (sa, sb) = (machine_state(&a), machine_state(&b));
        if sa != sb {
            let at = sa.0.iter().zip(sb.0.iter()).position(|(x, y)| x != y);
            panic!(
                "seed {seed} chunk {c} (ran {n}): block execution diverged, pc {:03X}/{:03X},                  first state byte {at:?} of {}, retired {}/{}, last {}/{}, now {}/{}",
                a.rsp.pc(),
                b.rsp.pc(),
                sa.0.len(),
                sa.1,
                sb.1,
                sa.4,
                sb.4,
                a.rsp.now,
                b.rsp.now
            );
        }
        // Restart after a halt, sometimes at a random PC (mid-block), and
        // sometimes rewrite IMEM from outside as the CPU does.
        if r.below(8) == 0 {
            let at = (r.below(1024) * 4) as usize;
            let w = random_word(&mut r).to_be_bytes();
            for m in [&mut a, &mut b] {
                m.rsp.imem_mut()[at..at + 4].copy_from_slice(&w);
            }
        }
        if a.rsp.halted() || r.below(16) == 0 {
            let pc = if r.below(2) == 0 {
                a.rsp.pc()
            } else {
                r.below(1024) * 4
            };
            for m in [&mut a, &mut b] {
                m.start(pc);
            }
        }
    }
}

#[test]
fn poll_loop_skips_whole_passes_exactly() {
    // Start a long DMA, then wait for it: `mfc0 r1, SP_DMA_BUSY; bnez`.
    let prog = [
        ori(2, 0, 0x100),
        mtc0(2, 0),
        mtc0(0, 1),
        ori(3, 0, 0xFFF),
        mtc0(3, 2),
        mfc0(1, 6),
        bne(1, 0, -2),
        nop(),
        addiu(4, 0, 7),
        brk(),
    ];
    let mut out = Vec::new();
    for fast in [false, true] {
        let mut m = Machine::with_program(&prog);
        m.rsp.set_fast(fast);
        m.start(0);
        m.tick(5000);
        assert!(m.rsp.halted());
        assert_eq!(m.rsp.gpr[4], 7);
        assert_eq!(
            m.rsp.skipped > 100,
            fast,
            "passes skipped: {}",
            m.rsp.skipped
        );
        out.push(machine_state(&m));
    }
    assert_eq!(out[0], out[1]);
}

#[test]
fn blocks_match_the_interpreter_on_random_programs() {
    let lo = std::env::var("SEED")
        .map(|s| s.parse().unwrap())
        .unwrap_or(1);
    let hi = std::env::var("SEED_HI")
        .map(|s| s.parse().unwrap())
        .unwrap_or(lo.max(600));
    for seed in lo..=hi {
        differential_run(seed, 200);
    }
}

#[test]
fn dma_logs_only_the_rdram_rows_it_writes() {
    let mut m = Machine::new();
    // DMEM -> RDRAM: 2 rows of 16 bytes 16 apart at 0x1000, then a queued
    // 8-byte write far away at 0x300000 and a read that writes nothing.
    m.write(0, 0x000);
    m.write(1, 0x1000);
    m.write(3, (16 << 20) | (1 << 12) | 15);
    m.write(0, 0x100);
    m.write(1, 0x30_0000);
    m.write(3, 7);
    m.tick(1000);
    m.write(0, 0x200);
    m.write(1, 0x20_0000);
    m.write(2, 0xFF);
    m.tick(1000);
    let mut log = Vec::new();
    m.rdram.take_dma_writes(&mut log);
    assert_eq!(log, vec![(0x1000, 16), (0x1020, 16), (0x30_0000, 8)]);
}

#[test]
fn nop_in_a_fresh_imem_slot_waits_for_nothing() {
    // A NOP never decoded before used to match the empty decode-cache
    // slot, whose register fields read as v0: it waited for v0's result
    // (and claimed it). vand v0 @1, the NOP pairs @1, break @2.
    for fast in [false, true] {
        let mut m = Machine::with_program(&[v(0x28, 0, 3, 4, 0), nop(), brk()]);
        m.rsp.set_fast(fast);
        m.start(0);
        m.tick(100);
        assert!(m.rsp.halted());
        assert_eq!(m.rsp.timing.last, 2, "fast {fast}");
    }
}

#[test]
fn single_step_set_by_the_program_halts_right_after_the_write() {
    // mtc0 SP_STATUS with "set single step": the RSP stops after that
    // instruction, also when it closes a block.
    for fast in [false, true] {
        let mut m = Machine::with_program(&[
            ori(1, 0, 0x40),
            addiu(4, 0, 4),
            mtc0(1, 4),
            addiu(2, 0, 1),
            addiu(3, 0, 1),
            brk(),
        ]);
        m.rsp.set_fast(fast);
        m.start(0);
        m.tick(100);
        assert!(m.rsp.halted(), "fast {fast}");
        assert_eq!((m.rsp.gpr[2], m.rsp.pc()), (0, 0x00C), "fast {fast}");
    }
}

#[test]
fn dma_read_and_queued_write_leave_shadows_between_them_alone() {
    // Conker's Bad Fur Day: an RSP DMA reads data far below the frame
    // buffers while the next one, queued, writes far above them. Their
    // union looked like a write over every frame buffer in between: the
    // upscaled shadows went stale each frame and showed native pixels.
    let mut m = Machine::new();
    m.rdp.set_upscale(2);
    // Draw a 32x8 frame buffer at 0x200000 (fill mode).
    let q = |v: u64| v << 2;
    let words = [
        0x3Fu64 << 56 | 2 << 51 | 31 << 32 | 0x20_0000,
        0x2D << 56 | q(32) << 12 | q(8),
        0x2F << 56 | 3 << 52,
        0x37 << 56 | 0xF801_F801,
        0x36 << 56 | q(31) << 44 | q(7) << 32,
    ];
    for (i, w) in words.iter().enumerate() {
        m.rdram.mem[0x8000 + i * 8..0x8008 + i * 8].copy_from_slice(&w.to_be_bytes());
    }
    let dmem = [0u8; 4096];
    m.rdp.write_reg(0, 0x8000, &mut m.rdram, &dmem, &mut m.intr);
    m.rdp.write_reg(
        1,
        0x8000 + 8 * words.len() as u32,
        &mut m.rdram,
        &dmem,
        &mut m.intr,
    );
    let seeded = m.rdp.hi_stats();
    // RDRAM 0x100000 -> DMEM, then DMEM -> RDRAM 0x300000 queued.
    m.write(0, 0x000);
    m.write(1, 0x10_0000);
    m.write(2, 0xFF8);
    m.write(0, 0x000);
    m.write(1, 0x30_0000);
    m.write(3, 0xFF8);
    m.tick(20_000);
    assert_eq!(m.read(6), 0, "both done");
    assert!(m.rdp.hi_view(0x20_0000, 32, false, 8, &m.rdram).is_some());
    assert_eq!(
        m.rdp.hi_stats().reseeded_px,
        seeded.reseeded_px,
        "the shadow at 0x200000 was marked stale"
    );
}
