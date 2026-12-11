//! Does a vertex program depend on what the previous vertex left in the
//! unit?
//!
//! A shader unit keeps its registers from one vertex to the next: a
//! temporary, address register, loop counter or condition flag read
//! before the program wrote it holds the previous vertex's value, and an
//! output component the program does not write keeps the previous one.
//! The software paths reproduce that (vertices of a draw run in order on
//! units started fresh per chunk); a path that runs every vertex on its
//! own fresh unit (the host-GPU vertex stage) gets the same results only
//! for programs where nothing carried can matter.
//!
//! `carry_free` decides that statically: a must-be-written analysis over
//! every path the control flow can take (jumps, IF / CALL / LOOP ends,
//! BREAK — over-approximated, so the answer is safe), with the boolean
//! uniforms of the draw deciding IFU / CALLU / JMPU. A component read
//! before every path wrote it is fine when the program never writes it
//! at all on a reachable path (then every vertex sees the same start
//! value); the same for an output component the draw uses at the end.

use super::{Instr, IntUniforms, Op, Program, REG_OUT};

/// Bits of the "special" registers.
const A0X: u8 = 1;
const A0Y: u8 = 2;
const AL: u8 = 4;
const CMPX: u8 = 8;
const CMPY: u8 = 16;

/// Register components: temporaries (bit 4r + c), outputs (bit 4o + c),
/// special registers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Set {
    t: u64,
    o: u64,
    s: u8,
}

impl Set {
    const NONE: Set = Set { t: 0, o: 0, s: 0 };

    fn and(self, b: Set) -> Set {
        Set {
            t: self.t & b.t,
            o: self.o & b.o,
            s: self.s & b.s,
        }
    }

    fn or(self, b: Set) -> Set {
        Set {
            t: self.t | b.t,
            o: self.o | b.o,
            s: self.s | b.s,
        }
    }

    /// Components in `self` but not in `b`.
    fn minus(self, b: Set) -> Set {
        Set {
            t: self.t & !b.t,
            o: self.o & !b.o,
            s: self.s & !b.s,
        }
    }

    fn is_empty(self) -> bool {
        self == Set::NONE
    }
}

/// Lanes of source `k` (before the swizzle; bit j = lane j) an
/// instruction uses.
fn lanes(ins: &Instr, k: usize) -> u8 {
    let m = ins.mask;
    match ins.op {
        Op::Add | Op::Mul | Op::Max | Op::Min | Op::Sge | Op::Slt if k < 2 => m,
        Op::Mad if k < 3 => m,
        Op::Mov | Op::Flr if k == 0 => m,
        Op::Dp3 if k < 2 && m != 0 => 0b0111,
        Op::Dp4 if k < 2 && m != 0 => 0b1111,
        Op::Dph if m != 0 => [0b0111, 0b1111, 0][k],
        Op::Dst => match k {
            0 => m & 0b0110,
            1 => m & 0b1010,
            _ => 0,
        },
        Op::Ex2 | Op::Lg2 | Op::Rcp | Op::Rsq if k == 0 && m != 0 => 1,
        // x and w set the flags whatever the mask.
        Op::Litp if k == 0 => 0b1001 | (m & 0b0010),
        Op::Mova if k == 0 => m & 0b0011,
        Op::Cmp if k < 2 => 0b0011,
        _ => 0,
    }
}

fn writes_dst(op: Op) -> bool {
    matches!(
        op,
        Op::Add
            | Op::Dp3
            | Op::Dp4
            | Op::Dph
            | Op::Dst
            | Op::Ex2
            | Op::Lg2
            | Op::Litp
            | Op::Mul
            | Op::Sge
            | Op::Slt
            | Op::Flr
            | Op::Max
            | Op::Min
            | Op::Rcp
            | Op::Rsq
            | Op::Mov
            | Op::Mad
    )
}

/// What an instruction reads (before its writes).
fn reads(ins: &Instr) -> Set {
    let mut r = Set::NONE;
    for k in 0..3 {
        let l = lanes(ins, k);
        if l == 0 {
            continue;
        }
        let s = ins.src[k] as usize;
        if (16..32).contains(&s) {
            for j in 0..4 {
                if l >> j & 1 != 0 {
                    let c = (ins.swz[k] >> (2 * j)) & 3;
                    r.t |= 1 << (4 * (s - 16) + c as usize);
                }
            }
        } else if s >= 32 && ins.idx != 0 && ins.idx_src as usize == k {
            r.s |= [0, A0X, A0Y, AL][ins.idx as usize & 3];
        }
    }
    if matches!(ins.op, Op::Breakc | Op::Callc | Op::Ifc | Op::Jmpc) {
        r.s |= match ins.cond & 3 {
            0 | 1 => CMPX | CMPY,
            2 => CMPX,
            _ => CMPY,
        };
    }
    r
}

/// What an instruction writes.
fn writes(ins: &Instr) -> Set {
    let mut w = Set::NONE;
    if writes_dst(ins.op) {
        let d = ins.dst as usize;
        let m = ins.mask as u64 & 15;
        if (16..32).contains(&d) {
            w.t |= m << (4 * (d - 16));
        } else if (REG_OUT..REG_OUT + 16).contains(&d) {
            w.o |= m << (4 * (d - REG_OUT));
        }
    }
    match ins.op {
        Op::Mova => w.s |= ins.mask & (A0X | A0Y),
        Op::Cmp | Op::Litp => w.s |= CMPX | CMPY,
        Op::Loop => w.s |= AL,
        _ => {}
    }
    w
}

/// The control-flow position of a unit: PC and its CALL / IF / LOOP
/// stacks (loop counts are known: they come from the int uniforms).
#[derive(Clone, PartialEq, Eq, Hash)]
struct Pos {
    pc: u16,
    calls: Vec<(u16, u16)>,
    ifs: Vec<(u16, u16)>,
    /// (start, end, remaining).
    loops: Vec<(u16, u16, u16)>,
}

fn push<T>(v: &mut Vec<T>, cap: usize, x: T) {
    if v.len() == cap {
        v.remove(0);
    }
    v.push(x);
}

/// Where `Unit::run` goes from `at` after `ins`, `taken` deciding a
/// flag-dependent branch (None: the run ends).
fn step(at: &Pos, ins: &Instr, iu: &IntUniforms, taken: bool) -> Option<Pos> {
    let mut p = at.clone();
    let next = at.pc + 1;
    let bool_of = |id: u8| iu.bools >> (id & 15) & 1 != 0;
    let mut jump: Option<u16> = None;
    match ins.op {
        Op::End => return None,
        Op::Break | Op::Breakc => {
            if ins.op == Op::Break || taken {
                if let Some(l) = p.loops.pop() {
                    jump = Some(l.1);
                }
            }
        }
        Op::Call | Op::Callc | Op::Callu => {
            let take = match ins.op {
                Op::Call => true,
                Op::Callc => taken,
                _ => bool_of(ins.uid),
            };
            if take {
                push(&mut p.calls, 4, (ins.fdst.wrapping_add(ins.num), next));
                jump = Some(ins.fdst);
            }
        }
        Op::Ifu | Op::Ifc => {
            let take = if ins.op == Op::Ifu {
                bool_of(ins.uid)
            } else {
                taken
            };
            if take {
                push(&mut p.ifs, 8, (ins.fdst, ins.fdst.wrapping_add(ins.num)));
            } else {
                jump = Some(ins.fdst);
            }
        }
        Op::Loop => {
            let i = iu.ints[(ins.uid & 3) as usize];
            push(
                &mut p.loops,
                4,
                (next, ins.fdst.wrapping_add(1), i[0] as u16 + 1),
            );
        }
        Op::Jmpc if taken => jump = Some(ins.fdst),
        Op::Jmpu if bool_of(ins.uid) != (ins.num & 1 != 0) => jump = Some(ins.fdst),
        _ => {}
    }
    if p.calls.is_empty() && p.ifs.is_empty() && p.loops.is_empty() {
        p.pc = jump.unwrap_or(next);
        return Some(p);
    }
    let mut call_pc = None;
    let mut cpc = next;
    while let Some(&(end, ret)) = p.calls.last() {
        if end != cpc {
            break;
        }
        p.calls.pop();
        cpc = ret;
        call_pc = Some(cpc);
    }
    let mut if_pc = None;
    if let Some(&(end, target)) = p.ifs.last() {
        if end == next {
            p.ifs.pop();
            if_pc = Some(target);
        }
    }
    let mut loop_pc = None;
    if let Some(l) = p.loops.last_mut() {
        if l.1 == next {
            if l.2 > 1 {
                l.2 -= 1;
                loop_pc = Some(l.0);
            } else {
                p.loops.pop();
            }
        }
    }
    p.pc = loop_pc.or(if_pc).or(call_pc).or(jump).unwrap_or(next);
    Some(p)
}

/// Most control-flow positions explored before giving up (false).
const MAX_POSITIONS: usize = 20_000;

/// True when running `prog` from `entry` on a fresh unit per vertex
/// gives the same `outs` components (bit 4 * register + component of
/// o0-o15) as running the vertices one after another on one unit.
///
/// The paths are those of `Unit::run` itself: every position (PC and
/// control-flow stacks) the run can reach, with the int / bool uniforms
/// known and both ways of each flag-dependent branch.
pub fn carry_free(prog: &Program, entry: usize, iu: &IntUniforms, outs: u64) -> bool {
    let code = &prog.instrs;
    let n = code.len();
    if entry >= n {
        return true;
    }
    let flagged = |op: Op| matches!(op, Op::Breakc | Op::Callc | Op::Ifc | Op::Jmpc);
    // Components written on every path to each position.
    let mut inn: std::collections::HashMap<Pos, Set> = std::collections::HashMap::new();
    let start = Pos {
        pc: entry as u16,
        calls: Vec::new(),
        ifs: Vec::new(),
        loops: Vec::new(),
    };
    inn.insert(start.clone(), Set::NONE);
    let mut work = vec![start];
    // (state at an exit).
    let mut exits: Vec<Set> = Vec::new();
    while let Some(at) = work.pop() {
        let d = inn[&at];
        let ins = &code[at.pc as usize];
        let out = d.or(writes(ins));
        let ways: &[bool] = if flagged(ins.op) {
            &[false, true]
        } else {
            &[false]
        };
        for &t in ways {
            match step(&at, ins, iu, t) {
                Some(nx) if (nx.pc as usize) < n => {
                    let new = match inn.get(&nx) {
                        Some(&e) => e.and(out),
                        None => out,
                    };
                    if inn.get(&nx) != Some(&new) {
                        if inn.len() >= MAX_POSITIONS {
                            return false;
                        }
                        inn.insert(nx.clone(), new);
                        work.push(nx);
                    }
                }
                _ => exits.push(out),
            }
        }
    }
    // Every component a reachable instruction can write.
    let written = inn
        .keys()
        .fold(Set::NONE, |a, p| a.or(writes(&code[p.pc as usize])));
    for (p, &d) in &inn {
        // A read of something a path may not have written yet, which the
        // program writes somewhere: the previous vertex's value.
        if !reads(&code[p.pc as usize]).minus(d).and(written).is_empty() {
            return false;
        }
    }
    let outs = Set {
        t: 0,
        o: outs,
        s: 0,
    };
    exits.iter().all(|&e| outs.minus(e).and(written).is_empty())
}

#[cfg(test)]
mod tests {
    use super::super::asm::*;
    use super::super::*;
    use super::carry_free;

    const R0: u32 = 0x10;
    const C0: u32 = 0x20;

    fn prog(code: &[u32], descs: &[u32]) -> Arc<Program> {
        let mut s = ShaderSetup::default();
        s.set_code_index(0);
        for &w in code {
            s.push_code(w);
        }
        s.set_opdesc_index(0);
        for &d in descs {
            s.push_opdesc(d);
        }
        s.program()
    }

    const ALL_O0: u64 = 0xF;

    fn iu(bools: u16) -> IntUniforms {
        IntUniforms {
            bools,
            ints: [[0; 4]; 4],
        }
    }

    #[test]
    fn straight_line_programs() {
        // MOV r0, v0 ; MOV o0, r0 : free.
        let p = prog(
            &[f1(0x13, R0, 0, 0, 0, 0), f1(0x13, 0, R0, 0, 0, 0), END],
            &[plain()],
        );
        assert!(carry_free(&p, 0, &iu(0), ALL_O0));
        // MOV o0, r0 ; MOV r0, v0 : r0 read before written, written later.
        let p = prog(
            &[f1(0x13, 0, R0, 0, 0, 0), f1(0x13, R0, 0, 0, 0, 0), END],
            &[plain()],
        );
        assert!(!carry_free(&p, 0, &iu(0), ALL_O0));
        // MOV o0, r1 with r1 never written: every vertex reads 0.
        let p = prog(&[f1(0x13, 0, R0 + 1, 0, 0, 0), END], &[plain()]);
        assert!(carry_free(&p, 0, &iu(0), ALL_O0));
        // o0.x written only: a mapped o0.y is never written (fine), but
        // the program writing o0.y on another path is not.
        let px = desc(0x8, XYZW, false, XYZW, false, XYZW, false);
        let p = prog(&[f1(0x13, 0, 0, 0, 0, 0), END], &[px]);
        assert!(carry_free(&p, 0, &iu(0), ALL_O0));
    }

    #[test]
    fn conditional_writes_and_flags() {
        // IFU b0 { MOV o0, v0 } ; END : o0 written only when b0.
        let code = [f3(0x27, 2, 0, 0), f1(0x13, 0, 0, 0, 0, 0), END];
        let p = prog(&code, &[plain()]);
        assert!(carry_free(&p, 0, &iu(1), ALL_O0), "b0 set: always written");
        assert!(
            carry_free(&p, 0, &iu(0), ALL_O0),
            "b0 clear: o0 never written"
        );
        // IFC on cmp without a CMP first: flags carried.
        let code = [
            f2(0x28, 2, 0, 2, true, false),
            f1(0x13, 0, 0, 0, 0, 0),
            f1(0x13, 0, C0, 0, 0, 0),
            END,
        ];
        let p = prog(&code, &[plain()]);
        assert!(
            carry_free(&p, 0, &iu(0), ALL_O0),
            "flags never written: constant"
        );
        let mut with_cmp = code.to_vec();
        with_cmp.insert(3, cmp(0, 0, 0, 0, 0));
        // The CMP comes after the IFC (and the IFC target moved by one is
        // still inside): flags read before written, written later.
        let p = prog(&with_cmp, &[plain()]);
        assert!(!carry_free(&p, 0, &iu(0), ALL_O0));
        // CMP first: fine; the IFC writes o0 on one path only, the MOV
        // after it on every path.
        let mut first = vec![cmp(0, 0, 0, 0, 0)];
        first.extend(code.iter().map(|&w| {
            if w >> 26 == 0x28 {
                f2(0x28, 3, 0, 2, true, false)
            } else {
                w
            }
        }));
        let p = prog(&first, &[plain()]);
        assert!(carry_free(&p, 0, &iu(0), ALL_O0));
    }

    #[test]
    fn loops_and_address_registers() {
        // r0 = c0 ; LOOP i0 { ADD r0, r0, c[aL] } ; MOV o0, r0
        let code = [
            f1(0x13, R0, C0, 0, 0, 0),
            f3(0x29, 2, 0, 0),
            f1(0x00, R0, C0, R0 & 0x1F, 3, 0),
            f1(0x13, 0, R0, 0, 0, 0),
            END,
        ];
        let p = prog(&code, &[plain()]);
        assert!(carry_free(&p, 0, &iu(0), ALL_O0));
        // Without the initial MOV, r0 accumulates across vertices.
        let p = prog(&code[1..], &[plain()]);
        // (fdst now points one further; still inside the program)
        assert!(!carry_free(&p, 0, &iu(0), ALL_O0));
        // c[a0.x] before any MOVA, MOVA later: carried address.
        let code = [f1(0x13, 0, C0, 0, 1, 0), f1(0x12, 0, 0, 0, 0, 0), END];
        let p = prog(&code, &[plain()]);
        assert!(!carry_free(&p, 0, &iu(0), ALL_O0));
    }

    /// Random programs: whenever the analysis says "free", running
    /// vertices one after another on one unit and each on a fresh unit
    /// must give the same outputs.
    #[test]
    fn free_programs_do_not_depend_on_the_previous_vertex() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut free, mut checked) = (0, 0);
        for round in 0..3000 {
            let len = 3 + (rnd() % 14) as usize;
            let mut code = Vec::new();
            for i in 0..len {
                let r = rnd();
                let reg = |x: u64| 0x10 + (x % 4) as u32;
                let src = |x: u64| match x % 4 {
                    0 => (x >> 2) as u32 % 2,
                    1 => 0x20 + (x >> 2) as u32 % 4,
                    _ => reg(x >> 2),
                };
                let dst = |x: u64| {
                    if x % 3 == 0 {
                        (x >> 2) as u32 % 2
                    } else {
                        reg(x >> 2)
                    }
                };
                let d = (r >> 40) as u32 % 3;
                let w = match r % 10 {
                    0..=3 => f1(
                        [0x00, 0x08, 0x02, 0x0C, 0x13][(r >> 4) as usize % 5],
                        dst(r >> 8),
                        src(r >> 16),
                        src(r >> 24) & 0x1F,
                        0,
                        d,
                    ),
                    4 => cmp(src(r >> 8), src(r >> 16) & 0x1F, 2, 5, d),
                    5 => {
                        let t = i as u32 + 1 + (r >> 8) as u32 % 3;
                        f2(0x28, t.min(len as u32), (r >> 12) as u32 % 2, 2, true, true)
                    }
                    6 => {
                        let t = i as u32 + 1 + (r >> 8) as u32 % 3;
                        f2(
                            0x2C,
                            t.min(len as u32),
                            0,
                            (r >> 12) as u32 % 4,
                            true,
                            false,
                        )
                    }
                    7 => f1(0x12, 0, src(r >> 8), 0, 0, d),
                    8 => f1(
                        0x13,
                        dst(r >> 8),
                        0x20 + (r >> 16) as u32 % 4,
                        0,
                        1 + (r >> 20) as u32 % 2,
                        d,
                    ),
                    _ => f1(0x13, dst(r >> 8), src(r >> 16), 0, 0, d),
                };
                code.push(w);
            }
            code.push(END);
            let descs = [
                plain(),
                desc(0x9, sw(1, 0, 3, 2), false, XYZW, true, XYZW, false),
                desc(
                    0x6,
                    sw(3, 3, 0, 1),
                    true,
                    sw(2, 1, 0, 3),
                    false,
                    XYZW,
                    false,
                ),
            ];
            let p = prog(&code, &descs);
            if !carry_free(&p, 0, &iu(0), 0xFF) {
                continue;
            }
            free += 1;
            let uni: Box<[[f32; 4]; 96]> = Box::new(std::array::from_fn(|i| {
                std::array::from_fn(|c| (i * 4 + c) as f32 * 0.25 - 3.0)
            }));
            let iu = IntUniforms::default();
            let mut seq = Unit::default();
            seq.load_uniforms(&uni);
            for v in 0..6 {
                let input = |u: &mut Unit| {
                    u.regs[0] = [v as f32, 1.0 - v as f32, 0.5, 2.0];
                    u.regs[1] = [-(v as f32), 3.0, v as f32 * 0.5, -1.0];
                };
                input(&mut seq);
                seq.run(&p, 0, &iu, None);
                let mut fresh = Unit::default();
                fresh.load_uniforms(&uni);
                input(&mut fresh);
                fresh.run(&p, 0, &iu, None);
                for o in 0..2 {
                    let (a, b) = (seq.outputs()[o], fresh.outputs()[o]);
                    let same = a
                        .iter()
                        .zip(b)
                        .all(|(x, y)| x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan());
                    assert!(
                        same,
                        "round {round} vertex {v} o{o}: {a:?} vs {b:?}\n{code:08x?}"
                    );
                }
                checked += 1;
            }
        }
        assert!(free > 300 && checked > 0, "{free} free programs");
    }
}
