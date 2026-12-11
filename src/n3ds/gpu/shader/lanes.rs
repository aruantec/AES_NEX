//! Four vertices per shader invocation.
//!
//! `Lanes` runs a `Program` on four vertices at once: every register
//! component holds four lanes (one per vertex, an SSE register on
//! x86-64), so swizzles are free and the arithmetic is lane-parallel.
//! Results are exactly those of running `Unit::run` on the four vertices
//! one after the other with one `Unit`:
//!
//! - Control flow must be the same in all lanes. A condition that
//!   differs between lanes (CMP results) drops the run (`false`) and the
//!   caller runs the vertices one at a time instead.
//! - Registers carry over from one vertex to the next on a `Unit`. A
//!   temporary component, address register, loop counter or condition
//!   flag read before this invocation wrote it is the carried value in
//!   every lane only if the program never writes it at all; if it writes
//!   it later, each vertex would see its predecessor's value, so the run
//!   is dropped. Output components the program leaves alone keep the
//!   carried value.
//! - Each lane does the scalar interpreter's operations in the same order
//!   (same rounding, same PICA multiply, same EX2 / LG2 / floor).

use super::{
    CallEntry, IfEntry, Instr, IntUniforms, LoopEntry, NUM_REGS, Op, Program, REG_ONES, REG_OUT,
    STEP_LIMIT, Stack, Unit, compare,
};
use crate::n3ds::gpu::num::{pica_exp2, pica_log2};
use crate::n3ds::gpu::simd::F4;

/// A register of four vertices: components x, y, z, w.
type R = [F4; 4];

/// Registers a program reads (computed once per program).
#[derive(Clone, Copy, Default)]
struct Usage {
    hash: u64,
    /// Input registers read.
    inputs: u16,
    /// Temporaries read.
    temps: u16,
}

impl Usage {
    fn of(prog: &Program) -> Usage {
        let mut u = Usage {
            hash: prog.hash,
            ..Usage::default()
        };
        for ins in &prog.instrs {
            let nsrc = match ins.op {
                Op::Mad => 3,
                Op::Add
                | Op::Dp3
                | Op::Dp4
                | Op::Dph
                | Op::Dst
                | Op::Mul
                | Op::Sge
                | Op::Slt
                | Op::Max
                | Op::Min
                | Op::Cmp => 2,
                Op::Ex2 | Op::Lg2 | Op::Litp | Op::Flr | Op::Rcp | Op::Rsq | Op::Mova | Op::Mov => {
                    1
                }
                _ => 0,
            };
            for k in 0..nsrc {
                let s = ins.src[k] as usize;
                if s < 16 {
                    u.inputs |= 1 << s;
                } else if s < 32 {
                    u.temps |= 1 << (s - 16);
                }
            }
        }
        u
    }
}

/// Shader registers of four vertices.
pub struct Lanes {
    regs: Box<[R; NUM_REGS]>,
    a0: [[i32; 4]; 2],
    al: i32,
    /// Condition flags, bit l = lane l.
    cmp: [u8; 2],
    usage: Usage,
}

impl Default for Lanes {
    fn default() -> Self {
        let mut regs = Box::new([[F4::splat(0.0); 4]; NUM_REGS]);
        regs[REG_ONES] = [F4::splat(1.0); 4];
        Lanes {
            regs,
            a0: [[0; 4]; 2],
            al: 0,
            cmp: [0; 2],
            usage: Usage::default(),
        }
    }
}

/// Registers written so far by this invocation (component bits), and
/// those read before being written (carried values).
#[derive(Default)]
struct Written {
    temp: [u8; 16],
    out: [u8; 16],
    a0: [bool; 2],
    al: bool,
    cmp: bool,
    carried_temp: [u8; 16],
    carried_a0: [bool; 2],
    carried_al: bool,
    carried_cmp: bool,
}

impl Written {
    /// A carried value was read and later overwritten.
    fn conflict(&self) -> bool {
        (0..16).any(|t| self.carried_temp[t] & self.temp[t] != 0)
            || (self.carried_a0[0] && self.a0[0])
            || (self.carried_a0[1] && self.a0[1])
            || (self.carried_al && self.al)
            || (self.carried_cmp && self.cmp)
    }
}

/// Components of source `k` an instruction reads (bit per component of
/// the swizzled value).
#[inline(always)]
fn used(op: Op, k: usize, mask: u8) -> u8 {
    match op {
        Op::Dp3 => 0b0111,
        Op::Dp4 => 0b1111,
        Op::Dph => {
            if k == 0 {
                0b0111
            } else {
                0b1111
            }
        }
        Op::Dst => {
            if k == 0 {
                0b0110
            } else {
                0b1010
            }
        }
        Op::Ex2 | Op::Lg2 | Op::Rcp | Op::Rsq => 0b0001,
        Op::Litp => 0b1011,
        Op::Cmp => 0b0011,
        Op::Mova => mask & 3,
        _ => mask,
    }
}

impl Lanes {
    pub fn load_uniforms(&mut self, u: &[[f32; 4]; 96]) {
        for (k, c) in u.iter().enumerate() {
            self.regs[32 + k] = c.map(F4::splat);
        }
    }

    /// Runs four vertices. `inputs[l]` = lane l's input registers v0-v15;
    /// `carry` = the unit state before the first of them (updated to the
    /// state after the last one on success). Writes the output registers
    /// of each lane to `out`. Returns false (nothing changed) when the
    /// lanes cannot run together.
    pub fn run(
        &mut self,
        prog: &Program,
        entry: usize,
        u: &IntUniforms,
        inputs: &[[[f32; 4]; 16]; 4],
        carry: &mut Unit,
        out: &mut [[[f32; 4]; 16]; 4],
    ) -> bool {
        if self.usage.hash != prog.hash || self.usage.hash == 0 {
            self.usage = Usage::of(prog);
        }
        let us = self.usage;
        for r in 0..16 {
            if us.inputs >> r & 1 != 0 {
                self.regs[r] = F4::transpose([0, 1, 2, 3].map(|l| F4::from_array(inputs[l][r])));
            }
        }
        for t in 0..16 {
            if us.temps >> t & 1 != 0 {
                self.regs[16 + t] = carry.regs[16 + t].map(F4::splat);
            }
        }
        self.a0 = [[carry.a0[0]; 4], [carry.a0[1]; 4]];
        self.al = carry.al;
        self.cmp = [carry.cmp[0] as u8 * 15, carry.cmp[1] as u8 * 15];
        let mut wr = Written::default();
        if !self.exec(prog, entry, u, &mut wr) || wr.conflict() {
            return false;
        }
        // Outputs: written components per lane, the rest carried.
        for o in 0..16 {
            let w = wr.out[o];
            let cv = carry.regs[REG_OUT + o];
            if w == 0 {
                for l in 0..4 {
                    out[l][o] = cv;
                }
                continue;
            }
            let rows = F4::transpose(self.regs[REG_OUT + o]);
            for l in 0..4 {
                let v = rows[l].to_array();
                out[l][o] = std::array::from_fn(|c| if w >> c & 1 != 0 { v[c] } else { cv[c] });
            }
        }
        // The unit after the last vertex.
        carry.regs[..16].copy_from_slice(&inputs[3]);
        for t in 0..16 {
            let w = wr.temp[t];
            if w == 0 {
                continue;
            }
            for c in 0..4 {
                if w >> c & 1 != 0 {
                    carry.regs[16 + t][c] = self.regs[16 + t][c].to_array()[3];
                }
            }
        }
        for o in 0..16 {
            if wr.out[o] != 0 {
                carry.regs[REG_OUT + o] = out[3][o];
            }
        }
        for k in 0..2 {
            if wr.a0[k] {
                carry.a0[k] = self.a0[k][3];
            }
        }
        if wr.al {
            carry.al = self.al;
        }
        if wr.cmp {
            carry.cmp = [self.cmp[0] >> 3 & 1 != 0, self.cmp[1] >> 3 & 1 != 0];
        }
        true
    }

    /// Source `k` of `ins`, swizzled and negated.
    #[inline(always)]
    fn src(&self, ins: &Instr, k: usize, wr: &mut Written) -> R {
        let i = ins.src[k] as usize;
        let s = ins.swz[k];
        let sel = [
            (s & 3) as usize,
            (s >> 2 & 3) as usize,
            (s >> 4 & 3) as usize,
            (s >> 6 & 3) as usize,
        ];
        let mut v: R;
        if ins.idx != 0 && ins.idx_src as usize == k && i >= 32 {
            let offs: [i32; 4] = match ins.idx {
                1 => {
                    wr.carried_a0[0] |= !wr.a0[0];
                    self.a0[0]
                }
                2 => {
                    wr.carried_a0[1] |= !wr.a0[1];
                    self.a0[1]
                }
                _ => {
                    wr.carried_al |= !wr.al;
                    [self.al; 4]
                }
            };
            let reg = |off: i32| {
                let off = if (-128..=127).contains(&off) { off } else { 0 };
                let c = ((i as i32 - 32) + off) & 0x7F;
                if c > 95 { REG_ONES } else { 32 + c as usize }
            };
            let r = offs.map(reg);
            if r[0] == r[1] && r[0] == r[2] && r[0] == r[3] {
                let x = &self.regs[r[0]];
                v = [x[sel[0]], x[sel[1]], x[sel[2]], x[sel[3]]];
            } else {
                let rows = r.map(|q| self.regs[q].map(|f| f.to_array()));
                v = std::array::from_fn(|c| {
                    F4::from_array(std::array::from_fn(|l| rows[l][sel[c]][l]))
                });
            }
        } else {
            if (16..32).contains(&i) {
                let need = used(ins.op, k, ins.mask);
                let mut comps = 0u8;
                for c in 0..4 {
                    if need >> c & 1 != 0 {
                        comps |= 1 << sel[c];
                    }
                }
                wr.carried_temp[i - 16] |= comps & !wr.temp[i - 16];
            }
            let x = &self.regs[i];
            v = [x[sel[0]], x[sel[1]], x[sel[2]], x[sel[3]]];
        }
        if ins.neg >> k & 1 != 0 {
            v = v.map(F4::neg);
        }
        v
    }

    #[inline(always)]
    fn write(&mut self, ins: &Instr, v: R, round: bool, wr: &mut Written) {
        let d = ins.dst as usize;
        let m = ins.mask & 15;
        let r = &mut self.regs[d];
        for c in 0..4 {
            if m >> c & 1 != 0 {
                r[c] = if round { v[c].f24() } else { v[c] };
            }
        }
        if d >= REG_OUT {
            wr.out[d - REG_OUT] |= m;
        } else if (16..32).contains(&d) {
            wr.temp[d - 16] |= m;
        }
    }

    /// The condition of a flow instruction, None when the lanes differ.
    #[inline(always)]
    fn cond(&self, c: u8, wr: &mut Written) -> Option<bool> {
        wr.carried_cmp |= !wr.cmp;
        let x = if c >> 3 & 1 != 0 {
            self.cmp[0]
        } else {
            !self.cmp[0] & 15
        };
        let y = if c >> 2 & 1 != 0 {
            self.cmp[1]
        } else {
            !self.cmp[1] & 15
        };
        let r = match c & 3 {
            0 => x | y,
            1 => x & y,
            2 => x,
            _ => y,
        };
        match r {
            0 => Some(false),
            15 => Some(true),
            _ => None,
        }
    }

    fn exec(&mut self, prog: &Program, entry: usize, u: &IntUniforms, wr: &mut Written) -> bool {
        let code = &prog.instrs[..];
        let mut calls: Stack<CallEntry, 4> = Stack::new();
        let mut ifs: Stack<IfEntry, 8> = Stack::new();
        let mut loops: Stack<LoopEntry, 4> = Stack::new();
        let mut pc = entry;
        let mut steps = 0u32;
        macro_rules! cond {
            ($c:expr) => {
                match self.cond($c, wr) {
                    Some(v) => v,
                    None => return false,
                }
            };
        }
        while pc < code.len() {
            if steps >= STEP_LIMIT {
                return false;
            }
            steps += 1;
            let ins = code[pc];
            let next = pc + 1;
            let mut jump: Option<usize> = None;
            match ins.op {
                Op::Add => {
                    let (a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    let o = [0, 1, 2, 3].map(|c| a[c].add(b[c]));
                    self.write(&ins, o, true, wr);
                }
                Op::Mul => {
                    let (a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    let o = [0, 1, 2, 3].map(|c| a[c].pmul(b[c]));
                    self.write(&ins, o, true, wr);
                }
                Op::Mad => {
                    let a = self.src(&ins, 0, wr);
                    let b = self.src(&ins, 1, wr);
                    let c3 = self.src(&ins, 2, wr);
                    let o = [0, 1, 2, 3].map(|c| a[c].pmul(b[c]).f24().add(c3[c]));
                    self.write(&ins, o, true, wr);
                }
                Op::Dp3 | Op::Dp4 | Op::Dph => {
                    let (mut a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    if ins.op == Op::Dph {
                        a[3] = F4::splat(1.0);
                    }
                    let n = if ins.op == Op::Dp3 { 3 } else { 4 };
                    let mut s = F4::splat(0.0);
                    for k in 0..n {
                        s = s.add(a[k].pmul(b[k]));
                    }
                    self.write(&ins, [s; 4], true, wr);
                }
                Op::Dst => {
                    let (a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    self.write(
                        &ins,
                        [F4::splat(1.0), a[1].pmul(b[1]), a[2], b[3]],
                        true,
                        wr,
                    );
                }
                Op::Ex2 => {
                    let a = self.src(&ins, 0, wr);
                    self.write(&ins, [a[0].lanes(pica_exp2); 4], true, wr);
                }
                Op::Lg2 => {
                    let a = self.src(&ins, 0, wr);
                    self.write(&ins, [a[0].lanes(pica_log2); 4], true, wr);
                }
                Op::Rcp => {
                    let a = self.src(&ins, 0, wr);
                    self.write(&ins, [a[0].rcp(); 4], true, wr);
                }
                Op::Rsq => {
                    let a = self.src(&ins, 0, wr);
                    self.write(&ins, [a[0].rsq(); 4], true, wr);
                }
                Op::Litp => {
                    let a = self.src(&ins, 0, wr);
                    let y = a[1].clamp(-127.9961, 127.9961);
                    self.cmp = [a[0].ge_zero(), a[3].ge_zero()];
                    wr.cmp = true;
                    let z = F4::splat(0.0);
                    self.write(&ins, [a[0].pmax(z), y, z, a[3].pmax(z)], true, wr);
                }
                Op::Sge | Op::Slt => {
                    let (a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    let ge = ins.op == Op::Sge;
                    let o = [0, 1, 2, 3].map(|c| a[c].sge(b[c], ge));
                    self.write(&ins, o, false, wr);
                }
                Op::Flr => {
                    let a = self.src(&ins, 0, wr);
                    self.write(&ins, a.map(|v| v.lanes(f32::floor)), true, wr);
                }
                Op::Max => {
                    let (a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    let o = [0, 1, 2, 3].map(|c| a[c].pmax(b[c]));
                    self.write(&ins, o, false, wr);
                }
                Op::Min => {
                    let (a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    let o = [0, 1, 2, 3].map(|c| a[c].pmin(b[c]));
                    self.write(&ins, o, false, wr);
                }
                Op::Mov => {
                    let a = self.src(&ins, 0, wr);
                    self.write(&ins, a, false, wr);
                }
                Op::Mova => {
                    let a = self.src(&ins, 0, wr);
                    for k in 0..2 {
                        if ins.mask >> k & 1 != 0 {
                            self.a0[k] = a[k].to_array().map(|x| x as i32);
                            wr.a0[k] = true;
                        }
                    }
                }
                Op::Cmp => {
                    let (a, b) = (self.src(&ins, 0, wr), self.src(&ins, 1, wr));
                    let (ax, bx) = (a[0].to_array(), b[0].to_array());
                    let (ay, by) = (a[1].to_array(), b[1].to_array());
                    let mut m = [0u8; 2];
                    for l in 0..4 {
                        m[0] |= (compare(ins.cond, ax[l], bx[l]) as u8) << l;
                        m[1] |= (compare(ins.cond >> 4, ay[l], by[l]) as u8) << l;
                    }
                    self.cmp = m;
                    wr.cmp = true;
                }
                Op::Nop | Op::SetEmit | Op::Emit => {}
                Op::End => break,
                Op::Break | Op::Breakc => {
                    if ins.op == Op::Break || cond!(ins.cond) {
                        if let Some(l) = loops.top() {
                            loops.pop();
                            jump = Some(l.end as usize);
                        }
                    }
                }
                Op::Call | Op::Callc | Op::Callu => {
                    let take = match ins.op {
                        Op::Call => true,
                        Op::Callc => cond!(ins.cond),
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
                        cond!(ins.cond)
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
                    wr.al = true;
                    loops.push(LoopEntry {
                        start: next as u16,
                        end: ins.fdst.wrapping_add(1),
                        remaining: i[0] as u16 + 1,
                        inc: i[2] as i8 as i32,
                    });
                }
                Op::Jmpc => {
                    if cond!(ins.cond) {
                        jump = Some(ins.fdst as usize);
                    }
                }
                Op::Jmpu => {
                    let b = u.bools >> ins.uid & 1 != 0;
                    if b != (ins.num & 1 != 0) {
                        jump = Some(ins.fdst as usize);
                    }
                }
            }
            if calls.len | ifs.len | loops.len == 0 {
                pc = jump.unwrap_or(next);
                continue;
            }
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
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::asm::*;
    use super::super::{ShaderSetup, Unit};
    use super::*;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
        fn f(&mut self) -> f32 {
            [0.0, -0.0, 1.0, -1.0, 0.5, 2.0][self.below(6) as usize]
                * if self.below(3) == 0 {
                    1.0
                } else {
                    (self.below(2000) as f32 - 1000.0) / 300.0
                }
        }
    }

    /// A random program: arithmetic on inputs / temporaries / constants
    /// with random descriptors, address registers and relative reads,
    /// CMP-driven and uniform-driven IF blocks, loops, calls and jumps.
    fn program(r: &mut Rng) -> Vec<u32> {
        fn arith(r: &mut Rng) -> u32 {
            let dst = r.below(32);
            let d = r.below(32);
            let idx = if r.below(4) == 0 { r.below(4) } else { 0 };
            match r.below(10) {
                0 => mad(dst, r.below(32), r.below(128), r.below(32), d),
                1 => madi(dst, r.below(32), r.below(32), r.below(128), d),
                2 => f1i(
                    [0x18, 0x19, 0x1A, 0x1B][r.below(4) as usize],
                    dst,
                    r.below(32),
                    r.below(128),
                    idx,
                    d,
                ),
                _ => {
                    let ops = [
                        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
                        0x0C, 0x0D, 0x0E, 0x0F, 0x13, 0x13, 0x08, 0x00,
                    ];
                    let op = ops[r.below(ops.len() as u32) as usize];
                    f1(op, dst, r.below(128), r.below(32), idx, d)
                }
            }
        }
        let mut main: Vec<u32> = Vec::new();
        let mut subs: Vec<(usize, Vec<u32>)> = Vec::new();
        let n = 6 + r.below(10);
        for _ in 0..n {
            match r.below(9) {
                0 => {
                    // MOVA from a small-integer input / constant.
                    main.push(f1(0x12, 0, r.below(16), 0, 0, r.below(32)));
                }
                1 | 2 => {
                    // IF (CMP or uniform) with then / else blocks.
                    if r.below(2) == 0 {
                        main.push(cmp(
                            r.below(128),
                            r.below(32),
                            r.below(8),
                            r.below(8),
                            r.below(32),
                        ));
                    }
                    let (a, b) = (1 + r.below(3) as usize, r.below(3) as usize);
                    let p = main.len();
                    let dst = (p + 1 + a) as u32;
                    main.push(if r.below(2) == 0 {
                        f2(
                            0x28,
                            dst,
                            b as u32,
                            r.below(4),
                            r.below(2) == 0,
                            r.below(2) == 0,
                        )
                    } else {
                        f3(0x27, dst, b as u32, r.below(16))
                    });
                    for _ in 0..a + b {
                        main.push(arith(r));
                    }
                }
                3 => {
                    // LOOP over an integer uniform, reading through aL,
                    // sometimes leaving early.
                    let body = 1 + r.below(3) as usize;
                    let p = main.len();
                    main.push(f3(0x29, (p + body) as u32, 0, r.below(4)));
                    for k in 0..body {
                        if k + 1 == body && r.below(3) == 0 {
                            main.push(f2(0x23, 0, 0, r.below(4), r.below(2) == 0, false));
                        } else {
                            main.push(f1(
                                0x00,
                                0x10 + r.below(16),
                                0x20 + r.below(8),
                                r.below(32),
                                3,
                                r.below(32),
                            ));
                        }
                    }
                }
                4 => {
                    // A forward conditional jump.
                    let p = main.len();
                    let skip = 1 + r.below(2);
                    main.push(f2(
                        0x2C,
                        p as u32 + 1 + skip,
                        0,
                        r.below(4),
                        r.below(2) == 0,
                        r.below(2) == 0,
                    ));
                    for _ in 0..skip {
                        main.push(arith(r));
                    }
                }
                5 => {
                    // A call (plain, conditional or uniform).
                    let len = 1 + r.below(3) as usize;
                    let body: Vec<u32> = (0..len).map(|_| arith(r)).collect();
                    let call = match r.below(3) {
                        0 => f2(0x24, 0, len as u32, 0, false, false),
                        1 => f2(
                            0x25,
                            0,
                            len as u32,
                            r.below(4),
                            r.below(2) == 0,
                            r.below(2) == 0,
                        ),
                        _ => f3(0x26, 0, len as u32, r.below(16)),
                    };
                    subs.push((main.len(), body));
                    main.push(call);
                }
                _ => main.push(arith(r)),
            }
        }
        main.push(END);
        // Subroutines after END; patch the call targets.
        for (at, body) in subs {
            let start = main.len() as u32;
            main[at] |= start << 10;
            main.extend(body);
        }
        main
    }

    #[test]
    fn four_lanes_match_one_by_one() {
        let mut r = Rng(0x2545_F491);
        let mut together = 0;
        let mut alone = 0;
        for round in 0..1500 {
            let code = program(&mut r);
            let mut setup = ShaderSetup::default();
            setup.set_code_index(0);
            for &w in &code {
                setup.push_code(w);
            }
            setup.set_opdesc_index(0);
            for _ in 0..32 {
                let s = |r: &mut Rng| r.below(256);
                let d = desc(
                    1 + r.below(15),
                    s(&mut r),
                    r.below(2) == 0,
                    s(&mut r),
                    r.below(2) == 0,
                    s(&mut r),
                    r.below(2) == 0,
                );
                setup.push_opdesc(d);
            }
            for k in 0..96 {
                setup.uniforms[k] = [r.f(), r.f(), r.f(), r.f()];
            }
            let p = setup.program();
            let iu = IntUniforms {
                bools: r.next() as u16,
                ints: std::array::from_fn(|_| {
                    [
                        r.below(3) as u8,
                        r.below(12) as u8,
                        (r.below(5) as i8 - 2) as u8,
                        0,
                    ]
                }),
            };
            // Inputs: v0 small integers (MOVA), the rest random; some
            // rounds give every vertex the same values (uniform flow).
            let same = round % 3 == 0;
            let base: [[f32; 4]; 16] = std::array::from_fn(|_| [r.f(), r.f(), r.f(), r.f()]);
            let verts: Vec<[[f32; 4]; 16]> = (0..32)
                .map(|_| {
                    let mut v = base;
                    if !same {
                        for (k, reg) in v.iter_mut().enumerate() {
                            if r.below(2) == 0 {
                                *reg = [r.f(), r.f(), r.f(), r.f()];
                            }
                            if k == 0 {
                                *reg = reg.map(|x| (x as i32 % 6) as f32);
                            }
                        }
                    }
                    v
                })
                .collect();
            // One by one.
            let mut unit = Unit::default();
            unit.load_uniforms(&setup.uniforms);
            let mut want = Vec::new();
            for v in &verts {
                unit.regs[..16].copy_from_slice(v);
                unit.run(&p, 0, &iu, None);
                want.push(std::array::from_fn::<[f32; 4], 16, _>(|o| {
                    unit.outputs()[o]
                }));
            }
            // Four at a time, falling back like the drawing code.
            let mut unit = Unit::default();
            unit.load_uniforms(&setup.uniforms);
            let mut lanes = Lanes::default();
            lanes.load_uniforms(&setup.uniforms);
            let mut got = Vec::new();
            for g in verts.chunks(4) {
                let inputs: [[[f32; 4]; 16]; 4] = std::array::from_fn(|l| g[l]);
                let mut outs = [[[0.0; 4]; 16]; 4];
                if lanes.run(&p, 0, &iu, &inputs, &mut unit, &mut outs) {
                    together += 1;
                    got.extend_from_slice(&outs);
                } else {
                    alone += 1;
                    for v in g {
                        unit.regs[..16].copy_from_slice(v);
                        unit.run(&p, 0, &iu, None);
                        got.push(std::array::from_fn(|o| unit.outputs()[o]));
                    }
                }
            }
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                for o in 0..16 {
                    for c in 0..4 {
                        let (x, y) = (a[o][c], b[o][c]);
                        assert!(
                            x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
                            "round {round} vertex {i} o{o}.{c}: {x} vs {y}\n{code:08x?}"
                        );
                    }
                }
            }
        }
        // Both paths must actually be exercised.
        assert!(together > 1000 && alone > 1000, "{together} / {alone}");
    }
}
