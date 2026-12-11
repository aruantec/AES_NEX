//! PICA200 shader units (3dbrew "GPU/Shader Instruction Set").
//!
//! `ShaderSetup` holds what the command list uploads to one unit (code,
//! operand descriptors, float uniforms). Before running, the code is
//! decoded once into a `Program` (compact `Instr`s with swizzles, masks
//! and register indices resolved); programs are cached by a hash of the
//! code + descriptors, so a game re-uploading the same shader every
//! frame decodes it once. `run` interprets a `Program` on a `Unit`
//! (per-thread register file). A recompiler can key on `Program::hash`
//! and replace `run` without touching the rest of the pipeline.
//!
//! Register file layout (one array, so source fields index it directly):
//! `0..16` v0-v15, `16..32` r0-r15, `32..128` c0-c95, `128` the (1,1,1,1)
//! returned by out-of-range relative reads, `129..145` o0-o15.

use super::num::f24_round;
use std::collections::HashMap;

pub mod carry;
pub mod lanes;
use std::sync::Arc;

pub const CODE_WORDS: usize = 4096;
pub const OPDESC_WORDS: usize = 128;
pub const REG_ONES: usize = 128;
pub const REG_OUT: usize = 129;
pub const NUM_REGS: usize = 145;
/// Instructions one invocation may execute before it is stopped (a
/// runaway program must not hang the emulator).
pub const STEP_LIMIT: u32 = 1 << 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    Add,
    Dp3,
    Dp4,
    Dph,
    Dst,
    Ex2,
    Lg2,
    Litp,
    Mul,
    Sge,
    Slt,
    Flr,
    Max,
    Min,
    Rcp,
    Rsq,
    Mova,
    Mov,
    Break,
    Nop,
    End,
    Breakc,
    Call,
    Callc,
    Callu,
    Ifu,
    Ifc,
    Loop,
    Emit,
    SetEmit,
    Jmpc,
    Jmpu,
    Cmp,
    Mad,
}

/// One decoded instruction.
#[derive(Clone, Copy, Debug)]
pub struct Instr {
    pub op: Op,
    /// Destination register (unified index).
    pub dst: u8,
    /// Source registers (unified indices).
    pub src: [u8; 3],
    /// Address register selector (0 none, 1 a0.x, 2 a0.y, 3 aL).
    pub idx: u8,
    /// Which source the address register applies to.
    pub idx_src: u8,
    /// Destination mask: bit 0 = x .. bit 3 = w.
    pub mask: u8,
    /// Negation per source (bit k).
    pub neg: u8,
    /// Swizzles, component k selector in bits 2k..2k+1.
    pub swz: [u8; 3],
    /// Flow control: destination / instruction count.
    pub fdst: u16,
    pub num: u16,
    /// Condition (bits 0-1 op, bit 2 refy, bit 3 refx) or CMP operators
    /// (bits 0-2 x, 4-6 y) or SETEMIT (bits 0-1 vtxid, 2 winding,
    /// 3 primemit).
    pub cond: u8,
    /// Bool / int uniform id.
    pub uid: u8,
}

const NOP_INSTR: Instr = Instr {
    op: Op::Nop,
    dst: 0,
    src: [0; 3],
    idx: 0,
    idx_src: 0,
    mask: 0,
    neg: 0,
    swz: [0xE4; 3],
    fdst: 0,
    num: 0,
    cond: 0,
    uid: 0,
};

/// Decoded program.
pub struct Program {
    pub instrs: Vec<Instr>,
    pub hash: u64,
}

fn dst_reg(d: u32) -> u8 {
    let d = d & 0x1F;
    if d < 0x10 {
        (REG_OUT as u32 + d) as u8
    } else {
        d as u8
    }
}

/// Hardware selector (component 0 in bits 6-7) to ours (component 0 in
/// bits 0-1).
fn swizzle(sel: u32) -> u8 {
    let mut o = 0;
    for k in 0..4 {
        o |= ((sel >> (6 - 2 * k)) & 3) << (2 * k);
    }
    o as u8
}

fn mask(desc: u32) -> u8 {
    // Hardware: bit 3 = x, 2 = y, 1 = z, 0 = w.
    let m = desc & 0xF;
    ((m >> 3) & 1 | ((m >> 2) & 1) << 1 | ((m >> 1) & 1) << 2 | (m & 1) << 3) as u8
}

fn apply_desc(i: &mut Instr, desc: u32) {
    i.mask = mask(desc);
    i.neg = ((desc >> 4) & 1 | ((desc >> 13) & 1) << 1 | ((desc >> 22) & 1) << 2) as u8;
    i.swz = [
        swizzle((desc >> 5) & 0xFF),
        swizzle((desc >> 14) & 0xFF),
        swizzle((desc >> 23) & 0xFF),
    ];
}

/// Decodes one instruction word.
pub fn decode(w: u32, opdesc: &[u32]) -> Instr {
    let mut i = NOP_INSTR;
    let op6 = w >> 26;
    let desc = |n: u32| opdesc[(n as usize) & (OPDESC_WORDS - 1)];
    let fmt1 = |i: &mut Instr, op: Op, inverted: bool| {
        i.op = op;
        apply_desc(i, desc(w & 0x7F));
        i.dst = dst_reg(w >> 21);
        i.idx = ((w >> 19) & 3) as u8;
        if inverted {
            i.src = [((w >> 14) & 0x1F) as u8, ((w >> 7) & 0x7F) as u8, 0];
            i.idx_src = 1;
        } else {
            i.src = [((w >> 12) & 0x7F) as u8, ((w >> 7) & 0x1F) as u8, 0];
            i.idx_src = 0;
        }
    };
    let flow2 = |i: &mut Instr, op: Op| {
        i.op = op;
        i.num = (w & 0xFF) as u16;
        i.fdst = ((w >> 10) & 0xFFF) as u16;
        i.cond = (((w >> 22) & 3) | ((w >> 24) & 1) << 2 | ((w >> 25) & 1) << 3) as u8;
    };
    let flow3 = |i: &mut Instr, op: Op| {
        i.op = op;
        i.num = (w & 0xFF) as u16;
        i.fdst = ((w >> 10) & 0xFFF) as u16;
        i.uid = ((w >> 22) & 0xF) as u8;
    };
    match op6 {
        0x00 => fmt1(&mut i, Op::Add, false),
        0x01 => fmt1(&mut i, Op::Dp3, false),
        0x02 => fmt1(&mut i, Op::Dp4, false),
        0x03 => fmt1(&mut i, Op::Dph, false),
        0x04 => fmt1(&mut i, Op::Dst, false),
        0x05 => fmt1(&mut i, Op::Ex2, false),
        0x06 => fmt1(&mut i, Op::Lg2, false),
        0x07 => fmt1(&mut i, Op::Litp, false),
        0x08 => fmt1(&mut i, Op::Mul, false),
        0x09 => fmt1(&mut i, Op::Sge, false),
        0x0A => fmt1(&mut i, Op::Slt, false),
        0x0B => fmt1(&mut i, Op::Flr, false),
        0x0C => fmt1(&mut i, Op::Max, false),
        0x0D => fmt1(&mut i, Op::Min, false),
        0x0E => fmt1(&mut i, Op::Rcp, false),
        0x0F => fmt1(&mut i, Op::Rsq, false),
        0x12 => fmt1(&mut i, Op::Mova, false),
        0x13 => fmt1(&mut i, Op::Mov, false),
        0x18 => fmt1(&mut i, Op::Dph, true),
        0x19 => fmt1(&mut i, Op::Dst, true),
        0x1A => fmt1(&mut i, Op::Sge, true),
        0x1B => fmt1(&mut i, Op::Slt, true),
        0x20 => i.op = Op::Break,
        0x21 => i.op = Op::Nop,
        0x22 => i.op = Op::End,
        0x23 => flow2(&mut i, Op::Breakc),
        0x24 => flow2(&mut i, Op::Call),
        0x25 => flow2(&mut i, Op::Callc),
        0x26 => flow3(&mut i, Op::Callu),
        0x27 => flow3(&mut i, Op::Ifu),
        0x28 => flow2(&mut i, Op::Ifc),
        0x29 => flow3(&mut i, Op::Loop),
        0x2A => i.op = Op::Emit,
        0x2B => {
            i.op = Op::SetEmit;
            i.cond = (((w >> 24) & 3) | ((w >> 22) & 1) << 2 | ((w >> 23) & 1) << 3) as u8;
        }
        0x2C => flow2(&mut i, Op::Jmpc),
        0x2D => flow3(&mut i, Op::Jmpu),
        0x2E | 0x2F => {
            i.op = Op::Cmp;
            apply_desc(&mut i, desc(w & 0x7F));
            i.src = [((w >> 12) & 0x7F) as u8, ((w >> 7) & 0x1F) as u8, 0];
            i.idx = ((w >> 19) & 3) as u8;
            i.idx_src = 0;
            i.cond = (((w >> 24) & 7) | ((w >> 21) & 7) << 4) as u8;
        }
        0x30..=0x3F => {
            i.op = Op::Mad;
            apply_desc(&mut i, desc(w & 0x1F));
            i.dst = dst_reg(w >> 24);
            i.idx = ((w >> 22) & 3) as u8;
            if op6 >= 0x38 {
                i.src = [
                    ((w >> 17) & 0x1F) as u8,
                    ((w >> 10) & 0x7F) as u8,
                    ((w >> 5) & 0x1F) as u8,
                ];
                i.idx_src = 1;
            } else {
                i.src = [
                    ((w >> 17) & 0x1F) as u8,
                    ((w >> 12) & 0x1F) as u8,
                    ((w >> 5) & 0x7F) as u8,
                ];
                i.idx_src = 2;
            }
        }
        _ => {}
    }
    i
}

/// FNV-style 64-bit hash over words.
pub fn hash_words(h: u64, words: &[u32]) -> u64 {
    let mut h = h ^ 0xCBF2_9CE4_8422_2325;
    for &w in words {
        h = (h ^ w as u64).wrapping_mul(0x0000_0100_0000_01B3);
        h ^= h >> 29;
    }
    h
}

/// What the command list uploads to one shader unit.
pub struct ShaderSetup {
    pub code: Box<[u32; CODE_WORDS]>,
    pub opdesc: [u32; OPDESC_WORDS],
    pub uniforms: Box<[[f32; 4]; 96]>,
    code_index: usize,
    opdesc_index: usize,
    /// Highest code word written + 1.
    code_len: usize,
    uni_index: usize,
    uni_f32: bool,
    uni_buf: [u32; 4],
    uni_n: usize,
    program: Option<Arc<Program>>,
    cache: HashMap<u64, Arc<Program>>,
}

impl Default for ShaderSetup {
    fn default() -> Self {
        ShaderSetup {
            code: Box::new([0; CODE_WORDS]),
            opdesc: [0; OPDESC_WORDS],
            uniforms: Box::new([[0.0; 4]; 96]),
            code_index: 0,
            opdesc_index: 0,
            code_len: 0,
            uni_index: 0,
            uni_f32: false,
            uni_buf: [0; 4],
            uni_n: 0,
            program: None,
            cache: HashMap::new(),
        }
    }
}

impl ShaderSetup {
    pub fn set_code_index(&mut self, v: u32) {
        self.code_index = (v & 0xFFF) as usize;
    }

    pub fn push_code(&mut self, v: u32) {
        let i = self.code_index & (CODE_WORDS - 1);
        if self.code[i] != v {
            self.code[i] = v;
            self.program = None;
        }
        self.code_len = self.code_len.max(i + 1);
        self.code_index += 1;
    }

    pub fn set_opdesc_index(&mut self, v: u32) {
        self.opdesc_index = (v & 0xFFF) as usize;
    }

    pub fn push_opdesc(&mut self, v: u32) {
        let i = self.opdesc_index & (OPDESC_WORDS - 1);
        if self.opdesc[i] != v {
            self.opdesc[i] = v;
            self.program = None;
        }
        self.opdesc_index += 1;
    }

    pub fn set_uniform_index(&mut self, v: u32) {
        self.uni_index = (v & 0xFF) as usize;
        self.uni_f32 = v >> 31 != 0;
        self.uni_n = 0;
    }

    /// One word of the uniform FIFO: three words per register in
    /// float24 mode, four (w, z, y, x) in float32 mode.
    pub fn push_uniform(&mut self, v: u32) {
        self.uni_buf[self.uni_n] = v;
        self.uni_n += 1;
        let value = if self.uni_f32 {
            if self.uni_n < 4 {
                return;
            }
            let b = self.uni_buf;
            [b[3], b[2], b[1], b[0]].map(|x| f24_round(f32::from_bits(x)))
        } else {
            if self.uni_n < 3 {
                return;
            }
            super::num::unpack_f24x4([self.uni_buf[0], self.uni_buf[1], self.uni_buf[2]])
        };
        self.uni_n = 0;
        if self.uni_index < 96 {
            self.uniforms[self.uni_index] = value;
        }
        self.uni_index += 1;
    }

    pub fn save(&self, w: &mut aruan_snap::Writer) {
        w.u32s(&self.code[..]);
        w.u32s(&self.opdesc);
        let u: Vec<u32> = self
            .uniforms
            .iter()
            .flatten()
            .map(|f| f.to_bits())
            .collect();
        w.u32s(&u);
        for v in [
            self.code_index,
            self.opdesc_index,
            self.code_len,
            self.uni_index,
            self.uni_n,
        ] {
            w.u32(v as u32);
        }
        w.bool(self.uni_f32);
        w.u32s(&self.uni_buf);
    }

    pub fn load(&mut self, r: &mut aruan_snap::Reader) -> aruan_snap::Result<()> {
        let code = r.u32s()?;
        let n = code.len().min(CODE_WORDS);
        self.code[..n].copy_from_slice(&code[..n]);
        let od = r.u32s()?;
        let n = od.len().min(OPDESC_WORDS);
        self.opdesc[..n].copy_from_slice(&od[..n]);
        let u = r.u32s()?;
        for (i, b) in u.iter().enumerate().take(96 * 4) {
            self.uniforms[i / 4][i % 4] = f32::from_bits(*b);
        }
        self.code_index = r.u32()? as usize;
        self.opdesc_index = r.u32()? as usize;
        self.code_len = (r.u32()? as usize).min(CODE_WORDS);
        self.uni_index = r.u32()? as usize;
        self.uni_n = (r.u32()? as usize).min(3);
        self.uni_f32 = r.bool()?;
        let b = r.u32s()?;
        for (i, v) in b.iter().enumerate().take(4) {
            self.uni_buf[i] = *v;
        }
        self.program = None;
        Ok(())
    }

    /// The decoded program for the current code + descriptors.
    pub fn program(&mut self) -> Arc<Program> {
        if let Some(p) = &self.program {
            return p.clone();
        }
        let len = self.code_len.max(1);
        let h = hash_words(hash_words(len as u64, &self.code[..len]), &self.opdesc);
        let p = self
            .cache
            .entry(h)
            .or_insert_with(|| {
                let instrs = self.code[..len]
                    .iter()
                    .map(|&w| decode(w, &self.opdesc))
                    .collect();
                Arc::new(Program { instrs, hash: h })
            })
            .clone();
        if self.cache.len() > 256 {
            self.cache.clear();
        }
        self.program = Some(p.clone());
        p
    }
}

/// Uniforms besides the float registers.
#[derive(Clone, Copy, Default)]
pub struct IntUniforms {
    pub bools: u16,
    pub ints: [[u8; 4]; 4],
}

#[derive(Clone, Copy, Default)]
struct CallEntry {
    end: u16,
    ret: u16,
}

#[derive(Clone, Copy, Default)]
struct IfEntry {
    end: u16,
    target: u16,
}

#[derive(Clone, Copy, Default)]
struct LoopEntry {
    start: u16,
    end: u16,
    remaining: u16,
    inc: i32,
}

/// Fixed-depth stack whose overflow drops the oldest entry.
struct Stack<T: Copy + Default, const N: usize> {
    e: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> Stack<T, N> {
    fn new() -> Self {
        Stack {
            e: [T::default(); N],
            len: 0,
        }
    }
    fn push(&mut self, v: T) {
        if self.len == N {
            self.e.copy_within(1.., 0);
            self.len -= 1;
        }
        self.e[self.len] = v;
        self.len += 1;
    }
    fn top(&self) -> Option<T> {
        if self.len > 0 {
            Some(self.e[self.len - 1])
        } else {
            None
        }
    }
    fn top_mut(&mut self) -> Option<&mut T> {
        if self.len > 0 {
            Some(&mut self.e[self.len - 1])
        } else {
            None
        }
    }
    fn pop(&mut self) {
        self.len = self.len.saturating_sub(1);
    }
}

/// Geometry shader emission (SETEMIT state at the EMIT).
pub trait Emitter {
    fn emit(&mut self, out: &[[f32; 4]], vtxid: usize, winding: bool, primitive: bool);
}

/// One shader unit's registers.
pub struct Unit {
    pub regs: [[f32; 4]; NUM_REGS],
    pub a0: [i32; 2],
    pub al: i32,
    pub cmp: [bool; 2],
    emit_cfg: u8,
}

impl Default for Unit {
    fn default() -> Self {
        let mut regs = [[0.0; 4]; NUM_REGS];
        regs[REG_ONES] = [1.0; 4];
        Unit {
            regs,
            a0: [0; 2],
            al: 0,
            cmp: [false; 2],
            emit_cfg: 0,
        }
    }
}

/// PICA multiply: 0 * inf = 0 (NaN * 0 stays NaN).
#[inline(always)]
pub fn pmul(a: f32, b: f32) -> f32 {
    let p = a * b;
    if p.is_nan() && !a.is_nan() && !b.is_nan() {
        0.0
    } else {
        p
    }
}

#[inline(always)]
fn pmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn pmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn compare(op: u8, a: f32, b: f32) -> bool {
    match op & 7 {
        0 => a == b,
        1 => a != b,
        2 => a < b,
        3 => a <= b,
        4 => a > b,
        5 => a >= b,
        6 => a < b || a > b,
        _ => a <= b || a >= b,
    }
}

impl Unit {
    pub fn load_uniforms(&mut self, u: &[[f32; 4]; 96]) {
        self.regs[32..128].copy_from_slice(u);
    }

    pub fn outputs(&self) -> &[[f32; 4]] {
        &self.regs[REG_OUT..REG_OUT + 16]
    }

    #[inline(always)]
    fn src(&self, ins: &Instr, k: usize) -> [f32; 4] {
        let mut i = ins.src[k] as usize;
        if ins.idx != 0 && ins.idx_src as usize == k && i >= 32 {
            let mut off = match ins.idx {
                1 => self.a0[0],
                2 => self.a0[1],
                _ => self.al,
            };
            if !(-128..=127).contains(&off) {
                off = 0;
            }
            let c = ((i as i32 - 32) + off) & 0x7F;
            i = if c > 95 { REG_ONES } else { 32 + c as usize };
        }
        let v = self.regs[i];
        let s = ins.swz[k];
        let o = [
            v[(s & 3) as usize],
            v[(s >> 2 & 3) as usize],
            v[(s >> 4 & 3) as usize],
            v[(s >> 6 & 3) as usize],
        ];
        if ins.neg >> k & 1 != 0 {
            o.map(|x| -x)
        } else {
            o
        }
    }

    #[inline(always)]
    fn write(&mut self, ins: &Instr, v: [f32; 4], round: bool) {
        let d = &mut self.regs[ins.dst as usize];
        for c in 0..4 {
            if ins.mask >> c & 1 != 0 {
                d[c] = if round { f24_round(v[c]) } else { v[c] };
            }
        }
    }

    #[inline(always)]
    fn cond(&self, c: u8) -> bool {
        let x = self.cmp[0] == (c >> 3 & 1 != 0);
        let y = self.cmp[1] == (c >> 2 & 1 != 0);
        match c & 3 {
            0 => x || y,
            1 => x && y,
            2 => x,
            _ => y,
        }
    }

    /// Runs `prog` from `entry` until END (or the end of the code).
    pub fn run(
        &mut self,
        prog: &Program,
        entry: usize,
        u: &IntUniforms,
        mut emitter: Option<&mut dyn Emitter>,
    ) {
        let code = &prog.instrs[..];
        let mut calls: Stack<CallEntry, 4> = Stack::new();
        let mut ifs: Stack<IfEntry, 8> = Stack::new();
        let mut loops: Stack<LoopEntry, 4> = Stack::new();
        let mut pc = entry;
        let mut steps = 0u32;
        while pc < code.len() && steps < STEP_LIMIT {
            steps += 1;
            let ins = code[pc];
            let next = pc + 1;
            let mut jump: Option<usize> = None;
            match ins.op {
                Op::Add => {
                    let (a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    self.write(
                        &ins,
                        [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
                        true,
                    );
                }
                Op::Mul => {
                    let (a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    self.write(
                        &ins,
                        [
                            pmul(a[0], b[0]),
                            pmul(a[1], b[1]),
                            pmul(a[2], b[2]),
                            pmul(a[3], b[3]),
                        ],
                        true,
                    );
                }
                Op::Mad => {
                    let (a, b, c) = (self.src(&ins, 0), self.src(&ins, 1), self.src(&ins, 2));
                    let mut o = [0.0; 4];
                    for k in 0..4 {
                        o[k] = f24_round(pmul(a[k], b[k])) + c[k];
                    }
                    self.write(&ins, o, true);
                }
                Op::Dp3 | Op::Dp4 | Op::Dph => {
                    let (mut a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    if ins.op == Op::Dph {
                        a[3] = 1.0;
                    }
                    let n = if ins.op == Op::Dp3 { 3 } else { 4 };
                    let mut s = 0.0;
                    for k in 0..n {
                        s += pmul(a[k], b[k]);
                    }
                    self.write(&ins, [s; 4], true);
                }
                Op::Dst => {
                    let (a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    self.write(&ins, [1.0, pmul(a[1], b[1]), a[2], b[3]], true);
                }
                Op::Ex2 => {
                    let a = self.src(&ins, 0);
                    self.write(&ins, [super::num::pica_exp2(a[0]); 4], true);
                }
                Op::Lg2 => {
                    let a = self.src(&ins, 0);
                    self.write(&ins, [super::num::pica_log2(a[0]); 4], true);
                }
                Op::Rcp => {
                    let a = self.src(&ins, 0)[0];
                    let r = if a == 0.0 { f32::INFINITY } else { 1.0 / a };
                    self.write(&ins, [r; 4], true);
                }
                Op::Rsq => {
                    let a = self.src(&ins, 0)[0];
                    let r = if a == 0.0 {
                        f32::INFINITY
                    } else {
                        1.0 / a.sqrt()
                    };
                    self.write(&ins, [r; 4], true);
                }
                Op::Litp => {
                    let a = self.src(&ins, 0);
                    let y = a[1].clamp(-127.9961, 127.9961);
                    self.cmp = [a[0] >= 0.0, a[3] >= 0.0];
                    self.write(&ins, [pmax(a[0], 0.0), y, 0.0, pmax(a[3], 0.0)], true);
                }
                Op::Sge | Op::Slt => {
                    let (a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    let ge = ins.op == Op::Sge;
                    let f = |x: f32, y: f32| if (x >= y) == ge { 1.0 } else { 0.0 };
                    self.write(
                        &ins,
                        [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])],
                        false,
                    );
                }
                Op::Flr => {
                    let a = self.src(&ins, 0);
                    self.write(&ins, a.map(f32::floor), true);
                }
                Op::Max => {
                    let (a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    self.write(
                        &ins,
                        [
                            pmax(a[0], b[0]),
                            pmax(a[1], b[1]),
                            pmax(a[2], b[2]),
                            pmax(a[3], b[3]),
                        ],
                        false,
                    );
                }
                Op::Min => {
                    let (a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    self.write(
                        &ins,
                        [
                            pmin(a[0], b[0]),
                            pmin(a[1], b[1]),
                            pmin(a[2], b[2]),
                            pmin(a[3], b[3]),
                        ],
                        false,
                    );
                }
                Op::Mov => {
                    let a = self.src(&ins, 0);
                    self.write(&ins, a, false);
                }
                Op::Mova => {
                    let a = self.src(&ins, 0);
                    if ins.mask & 1 != 0 {
                        self.a0[0] = a[0] as i32;
                    }
                    if ins.mask & 2 != 0 {
                        self.a0[1] = a[1] as i32;
                    }
                }
                Op::Cmp => {
                    let (a, b) = (self.src(&ins, 0), self.src(&ins, 1));
                    self.cmp = [
                        compare(ins.cond, a[0], b[0]),
                        compare(ins.cond >> 4, a[1], b[1]),
                    ];
                }
                Op::Nop => {}
                Op::End => break,
                Op::Break | Op::Breakc => {
                    if ins.op == Op::Break || self.cond(ins.cond) {
                        if let Some(l) = loops.top() {
                            loops.pop();
                            jump = Some(l.end as usize);
                        }
                    }
                }
                Op::Call | Op::Callc | Op::Callu => {
                    let take = match ins.op {
                        Op::Call => true,
                        Op::Callc => self.cond(ins.cond),
                        _ => u.bools >> ins.uid & 1 != 0,
                    };
                    if take {
                        calls.push(CallEntry {
                            end: ins.fdst.wrapping_add(ins.num),
                            ret: next as u16,
                        });
                        jump = Some(ins.fdst as usize);
                    }
                }
                Op::Ifu | Op::Ifc => {
                    let take = if ins.op == Op::Ifu {
                        u.bools >> ins.uid & 1 != 0
                    } else {
                        self.cond(ins.cond)
                    };
                    if take {
                        ifs.push(IfEntry {
                            end: ins.fdst,
                            target: ins.fdst.wrapping_add(ins.num),
                        });
                    } else {
                        jump = Some(ins.fdst as usize);
                    }
                }
                Op::Loop => {
                    let i = u.ints[(ins.uid & 3) as usize];
                    self.al = i[1] as i32;
                    loops.push(LoopEntry {
                        start: next as u16,
                        end: ins.fdst.wrapping_add(1),
                        remaining: i[0] as u16 + 1,
                        inc: i[2] as i8 as i32,
                    });
                }
                Op::Jmpc => {
                    if self.cond(ins.cond) {
                        jump = Some(ins.fdst as usize);
                    }
                }
                Op::Jmpu => {
                    let b = u.bools >> ins.uid & 1 != 0;
                    if b != (ins.num & 1 != 0) {
                        jump = Some(ins.fdst as usize);
                    }
                }
                Op::SetEmit => self.emit_cfg = ins.cond,
                Op::Emit => {
                    if let Some(e) = emitter.as_deref_mut() {
                        let c = self.emit_cfg;
                        e.emit(
                            &self.regs[REG_OUT..REG_OUT + 16],
                            (c & 3) as usize,
                            c & 4 != 0,
                            c & 8 != 0,
                        );
                    }
                }
            }
            if calls.len | ifs.len | loops.len == 0 {
                pc = jump.unwrap_or(next);
                continue;
            }
            // Control-flow stacks see the incremented PC; priority LOOP >
            // IF > CALL > jump > next.
            let mut call_pc = None;
            let mut cpc = next as u16;
            while let Some(t) = calls.top() {
                if t.end != cpc {
                    break;
                }
                calls.pop();
                cpc = t.ret;
                call_pc = Some(cpc as usize);
            }
            let mut if_pc = None;
            if let Some(t) = ifs.top() {
                if t.end as usize == next {
                    ifs.pop();
                    if_pc = Some(t.target as usize);
                }
            }
            let mut loop_pc = None;
            let mut loop_done = false;
            if let Some(t) = loops.top_mut() {
                if t.end as usize == next {
                    self.al = self.al.wrapping_add(t.inc);
                    if t.remaining > 1 {
                        t.remaining -= 1;
                        loop_pc = Some(t.start as usize);
                    } else {
                        loop_done = true;
                    }
                }
            }
            if loop_done {
                loops.pop();
            }
            pc = loop_pc.or(if_pc).or(call_pc).or(jump).unwrap_or(next);
        }
    }
}

#[cfg(test)]
pub(crate) mod asm {
    //! Tiny encoder for tests.

    pub const fn sw(x: u32, y: u32, z: u32, w: u32) -> u32 {
        (x << 6) | (y << 4) | (z << 2) | w
    }
    pub const XYZW: u32 = sw(0, 1, 2, 3);

    /// Operand descriptor: mask (hardware order x=8), swizzles, negs.
    pub fn desc(mask: u32, s1: u32, n1: bool, s2: u32, n2: bool, s3: u32, n3: bool) -> u32 {
        mask | (n1 as u32) << 4
            | s1 << 5
            | (n2 as u32) << 13
            | s2 << 14
            | (n3 as u32) << 22
            | s3 << 23
    }
    pub fn plain() -> u32 {
        desc(0xF, XYZW, false, XYZW, false, XYZW, false)
    }
    pub fn f1(op: u32, dst: u32, src1: u32, src2: u32, idx: u32, d: u32) -> u32 {
        op << 26 | dst << 21 | idx << 19 | src1 << 12 | src2 << 7 | d
    }
    pub fn f1i(op: u32, dst: u32, src1: u32, src2: u32, idx: u32, d: u32) -> u32 {
        op << 26 | dst << 21 | idx << 19 | src1 << 14 | src2 << 7 | d
    }
    pub fn mad(dst: u32, s1: u32, s2: u32, s3: u32, d: u32) -> u32 {
        0x38 << 26 | dst << 24 | s1 << 17 | s2 << 10 | s3 << 5 | d
    }
    pub fn madi(dst: u32, s1: u32, s2: u32, s3: u32, d: u32) -> u32 {
        0x30 << 26 | dst << 24 | s1 << 17 | s2 << 12 | s3 << 5 | d
    }
    pub fn cmp(s1: u32, s2: u32, cx: u32, cy: u32, d: u32) -> u32 {
        0x2E << 26 | cx << 24 | cy << 21 | s1 << 12 | s2 << 7 | d
    }
    pub fn f2(op: u32, dst: u32, num: u32, condop: u32, refx: bool, refy: bool) -> u32 {
        op << 26 | (refx as u32) << 25 | (refy as u32) << 24 | condop << 22 | dst << 10 | num
    }
    pub fn f3(op: u32, dst: u32, num: u32, id: u32) -> u32 {
        op << 26 | id << 22 | dst << 10 | num
    }
    pub const END: u32 = 0x22 << 26;
    pub const NOP: u32 = 0x21 << 26;
}

#[cfg(test)]
mod tests {
    use super::asm::*;
    use super::*;

    const R0: u32 = 0x10;
    const C0: u32 = 0x20;
    const O0: u32 = 0;

    struct T {
        setup: ShaderSetup,
        unit: Unit,
        u: IntUniforms,
    }

    impl T {
        fn new(code: &[u32], descs: &[u32]) -> T {
            let mut setup = ShaderSetup::default();
            setup.set_code_index(0);
            for &w in code {
                setup.push_code(w);
            }
            setup.set_opdesc_index(0);
            for &d in descs {
                setup.push_opdesc(d);
            }
            T {
                setup,
                unit: Unit::default(),
                u: IntUniforms::default(),
            }
        }
        fn c(&mut self, i: usize, v: [f32; 4]) -> &mut Self {
            self.setup.uniforms[i] = v;
            self
        }
        fn v(&mut self, i: usize, v: [f32; 4]) -> &mut Self {
            self.unit.regs[i] = v;
            self
        }
        fn run(&mut self) -> [f32; 4] {
            let p = self.setup.program();
            self.unit.load_uniforms(&self.setup.uniforms);
            self.unit.run(&p, 0, &self.u, None);
            self.unit.regs[REG_OUT]
        }
    }

    fn binop(op: u32, a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        T::new(&[f1(op, O0, 0, 1, 0, 0), END], &[plain()])
            .v(0, a)
            .v(1, b)
            .run()
    }

    #[test]
    fn arithmetic_ops() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [0.5, -1.0, 2.0, 8.0];
        assert_eq!(binop(0x00, a, b), [1.5, 1.0, 5.0, 12.0], "ADD");
        assert_eq!(binop(0x01, a, b), [4.5; 4], "DP3");
        assert_eq!(binop(0x02, a, b), [36.5; 4], "DP4");
        assert_eq!(binop(0x03, a, b), [12.5; 4], "DPH");
        assert_eq!(binop(0x04, a, b), [1.0, -2.0, 3.0, 8.0], "DST");
        assert_eq!(binop(0x08, a, b), [0.5, -2.0, 6.0, 32.0], "MUL");
        assert_eq!(binop(0x09, a, b), [1.0, 1.0, 1.0, 0.0], "SGE");
        assert_eq!(binop(0x0A, a, b), [0.0, 0.0, 0.0, 1.0], "SLT");
        assert_eq!(binop(0x0C, a, b), [1.0, 2.0, 3.0, 8.0], "MAX");
        assert_eq!(binop(0x0D, a, b), [0.5, -1.0, 2.0, 4.0], "MIN");
        assert_eq!(binop(0x05, [3.0, 0.0, 0.0, 0.0], b), [8.0; 4], "EX2");
        assert_eq!(binop(0x06, [16.0, 0.0, 0.0, 0.0], b), [4.0; 4], "LG2");
        assert_eq!(
            binop(0x0B, [1.5, -1.5, 2.0, -0.25], b),
            [1.0, -2.0, 2.0, -1.0],
            "FLR"
        );
        assert_eq!(binop(0x0E, [4.0, 0.0, 0.0, 0.0], b), [0.25; 4], "RCP");
        assert_eq!(binop(0x0F, [4.0, 0.0, 0.0, 0.0], b), [0.5; 4], "RSQ");
        assert_eq!(binop(0x13, a, b), a, "MOV");
    }

    #[test]
    fn float24_edge_cases() {
        let inf = f32::INFINITY;
        let r = binop(0x08, [inf, 0.0, f32::NAN, 2.0], [0.0, inf, 0.0, 3.0]);
        assert_eq!(r[0], 0.0, "inf * 0 = 0");
        assert_eq!(r[1], 0.0, "0 * inf = 0");
        assert!(r[2].is_nan(), "NaN * 0 = NaN");
        assert_eq!(
            binop(0x02, [inf, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0])[0],
            3.0,
            "DP4 uses the PICA multiply"
        );
        assert_eq!(
            binop(0x0E, [-0.0, 0.0, 0.0, 0.0], [0.0; 4])[0],
            inf,
            "rcp(-0) = +inf"
        );
        assert_eq!(binop(0x0E, [inf, 0.0, 0.0, 0.0], [0.0; 4])[0], 0.0);
        assert!(binop(0x0F, [-2.0, 0.0, 0.0, 0.0], [0.0; 4])[0].is_nan());
        assert_eq!(
            binop(0x0F, [-0.0, 0.0, 0.0, 0.0], [0.0; 4])[0],
            inf,
            "rsq(-0) = +inf"
        );
        let m = binop(0x0C, [0.0, f32::NAN, 0.0, -inf], [f32::NAN, 0.0, inf, inf]);
        assert!(m[0].is_nan(), "max(0, NaN) = NaN");
        assert_eq!(m[1], 0.0, "max(NaN, 0) = 0");
        assert_eq!(m[2], inf);
        assert_eq!(m[3], inf);
        let m = binop(0x0D, [0.0, f32::NAN, 0.0, -inf], [f32::NAN, 0.0, -inf, inf]);
        assert!(m[0].is_nan(), "min(0, NaN) = NaN");
        assert_eq!(m[1], 0.0);
        assert_eq!(m[2], -inf);
        assert_eq!(m[3], -inf);
        // Output subnormals flush: 2^-62 * 0.5 = 0.
        let n = f32::from_bits((127 - 62) << 23);
        assert_eq!(binop(0x08, [n, 0.0, 0.0, 0.0], [0.5; 4])[0], 0.0);
        let s = binop(0x00, [inf, 0.0, 0.0, 0.0], [-inf, 0.0, 0.0, 0.0]);
        assert!(s[0].is_nan(), "+inf - +inf = NaN");
    }

    #[test]
    fn swizzle_negate_mask() {
        // MOV o0.xz, -r?.wzyx
        let d = desc(0b1010, sw(3, 2, 1, 0), true, XYZW, false, XYZW, false);
        let mut t = T::new(&[f1(0x13, O0, 0, 0, 0, 0), END], &[d]);
        t.unit.regs[REG_OUT] = [9.0; 4];
        let r = t.v(0, [1.0, 2.0, 3.0, 4.0]).run();
        assert_eq!(r, [-4.0, 9.0, -2.0, 9.0]);
    }

    #[test]
    fn mad_and_inverted_forms() {
        // MAD o0, v0, c0, v1 (src2 is the 7-bit one).
        let r = T::new(&[mad(O0, 0, C0, 1, 0), END], &[plain()])
            .v(0, [2.0; 4])
            .v(1, [1.0, 2.0, 3.0, 4.0])
            .c(0, [3.0; 4])
            .run();
        assert_eq!(r, [7.0, 8.0, 9.0, 10.0]);
        // MADI o0, v0, v1, c0 (src3 is the 7-bit one).
        let r = T::new(&[madi(O0, 0, 1, C0, 0), END], &[plain()])
            .v(0, [2.0; 4])
            .v(1, [5.0; 4])
            .c(0, [1.0, 2.0, 3.0, 4.0])
            .run();
        assert_eq!(r, [11.0, 12.0, 13.0, 14.0]);
        // SLTI o0, v0, c0: the constant goes in the 7-bit src2 field.
        let r = T::new(&[f1i(0x1B, O0, 0, C0, 0, 0), END], &[plain()])
            .v(0, [1.0, 5.0, 1.0, 5.0])
            .c(0, [2.0; 4])
            .run();
        assert_eq!(r, [1.0, 0.0, 1.0, 0.0]);
        // DPHI o0, v0, c0.
        let r = T::new(&[f1i(0x18, O0, 0, C0, 0, 0), END], &[plain()])
            .v(0, [1.0, 1.0, 1.0, 100.0])
            .c(0, [1.0, 2.0, 3.0, 4.0])
            .run();
        assert_eq!(r, [10.0; 4]);
    }

    #[test]
    fn litp_sets_flags() {
        let mut t = T::new(&[f1(0x07, O0, 0, 0, 0, 0), END], &[plain()]);
        let r = t.v(0, [-1.0, 200.0, 5.0, 2.0]).run();
        assert_eq!(r, [0.0, f24_round(127.9961), 0.0, 2.0]);
        assert_eq!(t.unit.cmp, [false, true]);
    }

    #[test]
    fn relative_addressing() {
        // MOVA a0.xy, v0 ; NOP ; MOV o0, c1[a0.y]
        let mova = f1(0x12, 0, 0, 0, 0, 0);
        let mov = f1(0x13, O0, C0 + 1, 0, 2, 0);
        let mut t = T::new(&[mova, NOP, mov, END], &[plain()]);
        t.c(1, [1.0; 4]).c(4, [4.0; 4]).v(0, [0.0, 3.0, 0.0, 0.0]);
        assert_eq!(t.run(), [4.0; 4]);
        assert_eq!(t.unit.a0, [0, 3]);
        // Index past c95 reads (1,1,1,1); temporaries ignore the offset.
        let mov = f1(0x13, O0, C0 + 95, 0, 1, 0);
        let mut t = T::new(&[mova, NOP, mov, END], &[plain()]);
        t.c(95, [7.0; 4]).v(0, [5.0, 0.0, 0.0, 0.0]);
        assert_eq!(t.run(), [1.0; 4]);
        let mov = f1(0x13, O0, R0, 0, 1, 0);
        let mut t = T::new(&[mova, NOP, mov, END], &[plain()]);
        t.v(0, [5.0, 0.0, 0.0, 0.0]).v(R0 as usize, [6.0; 4]);
        assert_eq!(t.run(), [6.0; 4]);
        // Offsets outside -128..127 are not applied.
        let mov = f1(0x13, O0, C0 + 2, 0, 1, 0);
        let mut t = T::new(&[mova, NOP, mov, END], &[plain()]);
        t.c(2, [2.0; 4]).v(0, [300.0, 0.0, 0.0, 0.0]);
        assert_eq!(t.run(), [2.0; 4]);
    }

    #[test]
    fn loop_with_int_uniform_and_al() {
        // r0 = 0; LOOP i0 { ADD r0, r0, c[aL] } ; MOV o0, r0
        // i0 = (3 -> 4 iterations, start 1, step 1): c1+c2+c3+c4.
        let code = [
            f1(0x13, R0, C0, 0, 0, 0),         // 0: MOV r0, c0 (zero)
            f3(0x29, 2, 0, 0),                 // 1: LOOP i0 until 2
            f1(0x00, R0, C0, R0 & 0x1F, 3, 0), // 2: ADD r0, c0[aL], r0
            f1(0x13, O0, R0, 0, 0, 0),         // 3: MOV o0, r0
            END,
        ];
        let mut t = T::new(&code, &[plain()]);
        for i in 1..=4 {
            t.c(i, [i as f32; 4]);
        }
        t.u.ints[0] = [3, 1, 1, 0];
        assert_eq!(t.run(), [10.0; 4]);
        assert_eq!(t.unit.al, 5);
    }

    #[test]
    fn break_leaves_the_loop() {
        // LOOP i0 (100 iterations) { ADD r0, r0, c1; CMP r0 >= c2; BREAKC x }
        let code = [
            f1(0x13, R0, C0, 0, 0, 0),
            f3(0x29, 4, 0, 0),
            f1(0x00, R0, C0 + 1, R0, 0, 0),
            cmp(R0, 0, 5, 5, 1), // cmp.x = r0 >= v0
            f2(0x23, 0, 0, 2, true, false),
            f1(0x13, O0, R0, 0, 0, 0),
            END,
        ];
        let mut t = T::new(&code, &[plain(), plain()]);
        t.c(1, [1.0; 4]).v(0, [5.0; 4]);
        t.u.ints[0] = [99, 0, 1, 0];
        assert_eq!(t.run(), [5.0; 4]);
    }

    #[test]
    fn calls_and_conditional_jumps() {
        // 0: CALL 4 (2 instrs) ; 1: MOV o0, r0 ; 2: END ; 3: NOP
        // 4: MOV r0, c0 ; 5: ADD r0, r0, c0 ; 6: END
        let code = [
            f2(0x24, 4, 2, 0, false, false),
            f1(0x13, O0, R0, 0, 0, 0),
            END,
            NOP,
            f1(0x13, R0, C0, 0, 0, 0),
            f1(0x00, R0, C0, R0, 0, 0),
            END,
        ];
        let mut t = T::new(&code, &[plain()]);
        t.c(0, [2.0; 4]);
        assert_eq!(t.run(), [4.0; 4]);

        // CALLU skipped when b0 is false; JMPU with inverted test.
        let code = [
            f1(0x13, O0, C0, 0, 0, 0),
            f3(0x26, 4, 1, 0), // CALLU b0 -> 4
            f3(0x2D, 5, 1, 1), // JMPU !b1 -> 5
            f1(0x13, O0, C0 + 2, 0, 0, 0),
            f1(0x13, O0, C0 + 1, 0, 0, 0),
            END,
        ];
        let mut t = T::new(&code, &[plain()]);
        t.c(0, [1.0; 4]).c(1, [2.0; 4]).c(2, [3.0; 4]);
        assert_eq!(t.run(), [1.0; 4], "b0 false: no call; b1 false: jump");
        let mut t = T::new(&code, &[plain()]);
        t.c(0, [1.0; 4]).c(1, [2.0; 4]).c(2, [3.0; 4]);
        t.u.bools = 0b11;
        // CALLU runs instr 4 (o0 = c1) then returns to 2; JMPU not taken
        // (b1 true, inverted); 3 sets o0 = c2, 4 sets o0 = c1.
        assert_eq!(t.run(), [2.0; 4]);

        // JMPC on cmp.y.
        let code = [
            cmp(0, 1, 0, 2, 0), // y: v0.y < v1.y
            f2(0x2C, 3, 0, 3, false, true),
            f1(0x13, O0, C0 + 1, 0, 0, 0),
            END,
        ];
        let mut t = T::new(&code, &[plain()]);
        t.c(1, [9.0; 4])
            .v(0, [0.0, 1.0, 0.0, 0.0])
            .v(1, [0.0, 2.0, 0.0, 0.0]);
        t.unit.regs[REG_OUT] = [5.0; 4];
        assert_eq!(t.run(), [5.0; 4], "jumped over the MOV");
    }

    #[test]
    fn if_else_blocks() {
        // IFU b0 (then: 1..3, else: 3..5)
        // 0: IFU b0, dst 3, num 2 ; 1: MOV o0,c0 ; 2: NOP ; 3: MOV o0,c1 ; 4: NOP ; 5: END
        let code = [
            f3(0x27, 3, 2, 0),
            f1(0x13, O0, C0, 0, 0, 0),
            NOP,
            f1(0x13, O0, C0 + 1, 0, 0, 0),
            NOP,
            END,
        ];
        let mut t = T::new(&code, &[plain()]);
        t.c(0, [1.0; 4]).c(1, [2.0; 4]);
        assert_eq!(t.run(), [2.0; 4], "else branch");
        let mut t = T::new(&code, &[plain()]);
        t.c(0, [1.0; 4]).c(1, [2.0; 4]);
        t.u.bools = 1;
        assert_eq!(t.run(), [1.0; 4], "then branch skips the else");
        // IFC on cmp: AND of both.
        let code = [
            cmp(0, 1, 0, 0, 0),
            f2(0x28, 3, 0, 1, true, true),
            f1(0x13, O0, C0, 0, 0, 0),
            END,
        ];
        let mut t = T::new(&code, &[plain()]);
        t.c(0, [1.0; 4]).v(0, [1.0; 4]).v(1, [1.0, 2.0, 0.0, 0.0]);
        t.unit.regs[REG_OUT] = [0.0; 4];
        assert_eq!(t.run(), [0.0; 4], "cmp.y false: skipped");
    }

    #[test]
    fn program_cache_reuses_decodes() {
        let mut s = ShaderSetup::default();
        s.set_code_index(0);
        s.push_code(END);
        let a = s.program();
        s.set_code_index(0);
        s.push_code(NOP);
        let b = s.program();
        assert!(!Arc::ptr_eq(&a, &b));
        s.set_code_index(0);
        s.push_code(END);
        assert!(Arc::ptr_eq(&a, &s.program()), "same code: cached decode");
    }

    #[test]
    fn uniform_upload_modes() {
        let mut s = ShaderSetup::default();
        s.set_uniform_index(3);
        for w in crate::n3ds::gpu::num::pack_f24x4([1.0, 2.0, 3.0, 4.0]) {
            s.push_uniform(w);
        }
        assert_eq!(s.uniforms[3], [1.0, 2.0, 3.0, 4.0]);
        s.set_uniform_index(0x8000_0005);
        for v in [4.0f32, 3.0, 2.0, 1.0] {
            s.push_uniform(v.to_bits());
        }
        assert_eq!(
            s.uniforms[5],
            [1.0, 2.0, 3.0, 4.0],
            "float32 words come w first"
        );
        // The index advanced: next register.
        for v in [8.0f32, 7.0, 6.0, 5.0] {
            s.push_uniform(v.to_bits());
        }
        assert_eq!(s.uniforms[6], [5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn geometry_emit() {
        struct E(Vec<(usize, bool, bool, f32)>);
        impl Emitter for E {
            fn emit(&mut self, out: &[[f32; 4]], v: usize, w: bool, p: bool) {
                self.0.push((v, w, p, out[0][0]));
            }
        }
        let setemit = |vtx: u32, wind: bool, prim: bool| {
            0x2B << 26 | vtx << 24 | (prim as u32) << 23 | (wind as u32) << 22
        };
        let code = [
            f1(0x13, O0, C0, 0, 0, 0),
            setemit(0, false, false),
            0x2A << 26,
            f1(0x13, O0, C0 + 1, 0, 0, 0),
            setemit(2, true, true),
            0x2A << 26,
            END,
        ];
        let mut t = T::new(&code, &[plain()]);
        t.c(0, [1.0; 4]).c(1, [2.0; 4]);
        let p = t.setup.program();
        t.unit.load_uniforms(&t.setup.uniforms);
        let mut e = E(vec![]);
        t.unit.run(&p, 0, &t.u, Some(&mut e));
        assert_eq!(e.0, vec![(0, false, false, 1.0), (2, true, true, 2.0)]);
    }
}
#[cfg(test)]
mod perf_probe {
    use super::asm::*;
    use super::*;
    #[test]
    #[ignore]
    fn shader_speed() {
        let mut s = ShaderSetup::default();
        s.set_code_index(0);
        let dp4 = |k: u32| f1(0x02, 0, 0x20 + k, 0, 0, k);
        let reps: usize = std::env::var("REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        for _ in 0..reps {
            for w in [
                dp4(0),
                dp4(1),
                dp4(2),
                dp4(3),
                f1(0x13, 1, 1, 0, 0, 4),
                f1(0x13, 2, 2, 0, 0, 4),
            ] {
                s.push_code(w);
            }
        }
        s.push_code(END);
        s.set_opdesc_index(0);
        for m in [8u32, 4, 2, 1, 0xF] {
            s.push_opdesc(desc(m, XYZW, false, XYZW, false, XYZW, false));
        }
        let p = s.program();
        let mut u = Unit::default();
        u.load_uniforms(&s.uniforms);
        let iu = IntUniforms::default();
        let n = 5_000_000;
        let t0 = std::time::Instant::now();
        let mut acc = 0.0;
        for i in 0..n {
            u.regs[0] = [i as f32, 1.0, 2.0, 1.0];
            u.run(&p, 0, &iu, None);
            acc += u.regs[REG_OUT][0];
        }
        println!(
            "{:.1} ns/vertex ({acc})",
            t0.elapsed().as_secs_f64() * 1e9 / n as f64
        );
        let mut l = lanes::Lanes::default();
        l.load_uniforms(&s.uniforms);
        let mut inp = [[[0.0f32; 4]; 16]; 4];
        let mut out = [[[0.0f32; 4]; 16]; 4];
        let t0 = std::time::Instant::now();
        for i in 0..n / 4 {
            for k in 0..4 {
                inp[k][0] = [(4 * i + k) as f32, 1.0, 2.0, 1.0];
            }
            assert!(l.run(&p, 0, &iu, &inp, &mut u, &mut out));
            acc += out[3][0][0];
        }
        println!(
            "lanes {:.1} ns/vertex ({acc})",
            t0.elapsed().as_secs_f64() * 1e9 / n as f64
        );
    }
}
