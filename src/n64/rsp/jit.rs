//! Block compiler: each variant of a block (`block.rs`: the block plus
//! one cycle-model memo) becomes x86-64 code that runs the instructions
//! back to back and then jumps straight into the next variant when a
//! link for the PC it ends at exists. Scalar ALU ops, branches, DMEM
//! loads/stores, the whole-lane vector loads/stores and the common vector
//! operations (multiplies, add/subtract, logic, merge, VSAR; SSE2) are
//! emitted inline; the rest calls the handlers the block interpreter uses.
//!
//! Cycles: a variant's issue cycles are constants. Each variant first
//! checks its budget (`Memo::budget`) against `JitIo::limit` (the end of
//! the run window or the next DMA event, whichever is first), so compiled
//! code never runs past a point where the interpreter would stop or
//! complete a DMA row. COP0 moves see the cycle count of their issue
//! (stored before them); after a COP0 write the limit is refreshed and the
//! run ends if the RSP halted or single-steps; BREAK ends it. The model's
//! ready times are stored after each variant, so the cycle model's state
//! is exact whenever control returns.
//!
//! Registers: rbx = Rsp, r12 = DMEM, r13 = RSP cycle (`now`), r14 =
//! context, r15 = branch result, rbp = last variant finished; rdx = the
//! vector unit inside vector code.

use super::block::{Handler, Link, Memo, handler};
use super::timing::Timing;
use super::vector::VectorUnit;
use super::x64::*;
use super::{JitIo, Rsp};
use aruan_vr4300::ExecMem;
use std::mem::offset_of;

/// `enter(rsp, ctx, body, now)`.
pub type Enter = unsafe extern "C" fn(*mut Rsp, *mut std::ffi::c_void, u64, u64);

const CODE_SIZE: usize = 16 << 20;

#[cfg(windows)]
const ARGS: [R; 4] = [R::Cx, R::Dx, R::R8, R::R9];
#[cfg(not(windows))]
const ARGS: [R; 4] = [R::Di, R::Si, R::Dx, R::Cx];
/// Stack reserved below the saved registers: keeps calls 16-byte
/// aligned (and holds the Windows home area for four arguments). On
/// Windows xmm6-15 belong to the caller: they are saved above it.
#[cfg(windows)]
const FRAME: i32 = 40;
#[cfg(not(windows))]
const FRAME: i32 = 8;
#[cfg(windows)]
const XMM_SAVE: i32 = 160;
#[cfg(not(windows))]
const XMM_SAVE: i32 = 0;

const GPR: i32 = offset_of!(Rsp, gpr) as i32;
const DMEM_PTR: i32 = offset_of!(Rsp, dmem) as i32;
const NOW: i32 = offset_of!(Rsp, now) as i32;
const RETIRED: i32 = offset_of!(Rsp, retired) as i32;
const IO: i32 = offset_of!(Rsp, jit_io) as i32;
const IO_LIMIT: i32 = IO + offset_of!(JitIo, limit) as i32;
const IO_GEN: i32 = IO + offset_of!(JitIo, link_gen) as i32;
const IO_NOW: i32 = IO + offset_of!(JitIo, now) as i32;
const IO_VAR: i32 = IO + offset_of!(JitIo, var) as i32;
const IO_PC: i32 = IO + offset_of!(JitIo, pc) as i32;
const IO_OFFSET: i32 = IO + offset_of!(JitIo, offset) as i32;
const TIMING: i32 = offset_of!(Rsp, timing) as i32;
const GREADY: i32 = TIMING + offset_of!(Timing, gready) as i32;
const VREADY: i32 = TIMING + offset_of!(Timing, vready) as i32;
const VU_PTR: i32 = offset_of!(Rsp, vu) as i32;
const VREGS: i32 = offset_of!(VectorUnit, regs) as i32;
const ACC_LO: i32 = offset_of!(VectorUnit, acc_lo) as i32;
const ACC_MD: i32 = offset_of!(VectorUnit, acc_md) as i32;
const ACC_HI: i32 = offset_of!(VectorUnit, acc_hi) as i32;
const VCO_LO: i32 = offset_of!(VectorUnit, vco_lo) as i32;
const VCO_HI: i32 = offset_of!(VectorUnit, vco_hi) as i32;
const VCC_LO: i32 = offset_of!(VectorUnit, vcc_lo) as i32;
const MEM_LOAD: i32 = TIMING + offset_of!(Timing, last_mem_load) as i32;
const LINKS: i32 = offset_of!(Memo, links) as i32;
const LINK_SIZE: i32 = std::mem::size_of::<Link>() as i32;
const L_GEN: i32 = offset_of!(Link, generation) as i32;
const L_BODY: i32 = offset_of!(Link, body) as i32;
const L_PC: i32 = offset_of!(Link, pc) as i32;

const SAVED: [R; 6] = [R::Bx, R::Bp, R::R12, R::R13, R::R14, R::R15];

fn g(r: u32) -> M {
    at(R::Bx, GPR + 4 * (r & 31) as i32)
}

fn dm(i: R) -> M {
    idx(R::R12, i)
}

extern "C" fn ld16(r: &mut Rsp, a: u32) -> u32 {
    r.ld16(a)
}

extern "C" fn ld32(r: &mut Rsp, a: u32) -> u32 {
    r.ld32(a)
}

extern "C" fn st16(r: &mut Rsp, a: u32, v: u32) {
    r.st16(a, v)
}

extern "C" fn st32(r: &mut Rsp, a: u32, v: u32) {
    r.st32(a, v)
}

fn addr<T>(f: T) -> u64
where
    T: Copy,
{
    // SAFETY: only used with function pointers (pointer-sized).
    unsafe { std::mem::transmute_copy::<T, usize>(&f) as u64 }
}

pub struct Jit {
    mem: ExecMem,
    used: usize,
    /// Start of the generated variants (after the entry/exit stubs).
    stubs_end: usize,
    pub enter: Enter,
    exit: u64,
}

impl Jit {
    pub fn new() -> Option<Jit> {
        let mut mem = ExecMem::new(CODE_SIZE)?;
        // enter(rsp, ctx, body, now): save, set up, jump to the body.
        let mut a = Asm::default();
        for r in SAVED {
            a.push(r);
        }
        a.alu_imm64(Alu::Sub, R::Sp, FRAME + XMM_SAVE);
        for k in 0..XMM_SAVE / 16 {
            a.movdqu_store(at(R::Sp, FRAME + 16 * k), 6 + k as u8);
        }
        a.mov_rr64(R::Bx, ARGS[0]);
        a.mov_rr64(R::R14, ARGS[1]);
        a.mov_rr64(R::R13, ARGS[3]);
        a.load64(R::R12, at(R::Bx, DMEM_PTR));
        a.mov_imm(R::Bp, 0);
        a.jmp_r(ARGS[2]);
        let exit_off = a.code.len();
        // exit (eax = next PC): report and return.
        a.store64(at(R::Bx, IO_NOW), R::R13);
        a.store64(at(R::Bx, IO_VAR), R::Bp);
        a.store32(at(R::Bx, IO_PC), R::Ax);
        for k in 0..XMM_SAVE / 16 {
            a.movdqu_load(6 + k as u8, at(R::Sp, FRAME + 16 * k));
        }
        a.alu_imm64(Alu::Add, R::Sp, FRAME + XMM_SAVE);
        for r in SAVED.iter().rev() {
            a.pop(*r);
        }
        a.ret();
        let code = a.finish();
        mem.write(0, &code);
        let base = mem.base();
        let stubs_end = code.len().next_multiple_of(64);
        Some(Jit {
            mem,
            used: stubs_end,
            stubs_end,
            // SAFETY: the stub just written follows the `Enter` contract.
            enter: unsafe { std::mem::transmute::<u64, Enter>(base) },
            exit: base + exit_off as u64,
        })
    }

    /// Forget all variants (every memo with code must be dropped too).
    pub fn reset(&mut self) {
        self.used = self.stubs_end;
    }

    /// Compile a variant: `words` at `pc` issuing at cycles `at` after
    /// entry, all inside `budget` (see `Memo::budget`); `end` = what
    /// follows it; `var` = its memo; `writes` = the ready times it leaves
    /// (scalar, vector, last DMEM load), relative to its entry; `guards`
    /// = the key checks of its guarded entry. Returns (guarded entry,
    /// plain entry); None: out of code space.
    #[allow(clippy::too_many_arguments)]
    pub fn body(
        &mut self,
        pc: u32,
        words: &[u32],
        at: &[u32],
        budget: u32,
        end: End,
        var: u64,
        writes: Writes,
        guards: &[Guard],
    ) -> Option<(u64, u64)> {
        let (code, body) = assemble(pc, words, at, budget, end, var, writes, guards, self.exit);
        if self.used + code.len() > self.mem.size() {
            return None;
        }
        self.mem.write(self.used, &code);
        let entry = self.mem.base() + self.used as u64;
        self.used = (self.used + code.len()).next_multiple_of(16);
        Some((entry, entry + body as u64))
    }
}

/// What a variant does after its last instruction.
#[derive(Clone, Copy, PartialEq)]
pub enum End {
    /// Follow a link if there is one.
    Link,
    /// A COP0 write ran: refresh the limit (a DMA may have started) and
    /// return if the RSP halted or single-steps; else follow a link.
    Recheck,
    /// BREAK: return.
    Stop,
}

/// After a COP0 write: the new limit; nonzero = return to the caller.
extern "C" fn recheck(r: &mut Rsp) -> u32 {
    r.jit_io.limit = r.jit_io.end.min(r.dma.next_event());
    (r.status & (super::status::HALT | super::status::SSTEP) != 0) as u32
}

/// Frame slot for the `recheck` verdict.
const SLOT: i32 = FRAME - 8;

/// A check of the guarded entry: register `r` (vector if `vector`) is
/// `expected` cycles from ready at entry, or (`expected` = 0) at most
/// `slack` — the block's memo key for that register.
#[derive(Clone, Copy)]
pub struct Guard {
    pub vector: bool,
    pub r: u8,
    pub slack: u8,
    pub expected: u8,
}

pub type Writes<'a> = (&'a [(u8, u32)], &'a [(u8, u32)], Option<u32>);

#[allow(clippy::too_many_arguments)]
fn assemble(
    pc0: u32,
    words: &[u32],
    at_: &[u32],
    budget: u32,
    end: End,
    var: u64,
    writes: Writes,
    guards: &[Guard],
    exit: u64,
) -> (Vec<u8>, usize) {
    let mut a = Asm::default();
    let not_run = a.label();
    // Guarded entry (from links whose source can't vouch for this memo):
    // the key's register distances, from the stored ready times.
    a.mov_rr64(R::Cx, R::R13);
    a.alu_rm64(Alu::Sub, R::Cx, at(R::Bx, IO_OFFSET));
    for g in guards {
        let base = if g.vector { VREADY } else { GREADY };
        a.load64(R::Ax, at(R::Bx, base + 8 * g.r as i32));
        a.alu_rr64(Alu::Sub, R::Ax, R::Cx);
        if g.expected == 0 {
            a.alu_imm64(Alu::Cmp, R::Ax, g.slack as i32);
            a.jcc(Cc::G, not_run);
        } else {
            a.alu_imm64(Alu::Cmp, R::Ax, g.expected as i32);
            a.jcc(Cc::Ne, not_run);
        }
    }
    let body = a.code.len();
    // Everything must happen before the limit.
    a.mov_rr64(R::Ax, R::R13);
    a.alu_imm64(Alu::Add, R::Ax, budget as i32);
    a.cmp64_rm(R::Ax, at(R::Bx, IO_LIMIT));
    a.jcc(Cc::Ae, not_run);
    let n = words.len();
    let mut branched = false;
    for (k, &w) in words.iter().enumerate() {
        let pc = (pc0 + 4 * k as u32) & 0xFFC;
        if w >> 26 == 16 {
            // A COP0 move sees the cycle count of its issue.
            a.mov_rr64(R::Ax, R::R13);
            a.alu_imm64(Alu::Add, R::Ax, at_[k] as i32);
            a.store64(at(R::Bx, NOW), R::Ax);
        }
        branched |= instruction(&mut a, w, pc);
    }
    if end == End::Recheck {
        a.mov_rr64(ARGS[0], R::Bx);
        a.mov_imm64(R::Ax, addr(recheck as extern "C" fn(&mut Rsp) -> u32));
        a.call_r(R::Ax);
        a.store32(at(R::Sp, SLOT), R::Ax);
    }
    if branched {
        a.mov_rr(R::Ax, R::R15);
    } else {
        a.mov_imm(R::Ax, (pc0 + 4 * n as u32) & 0xFFC);
    }
    // The model's state after the block: its ready times, from the
    // entry `last` (= now - offset).
    a.mov_rr64(R::Cx, R::R13);
    a.alu_rm64(Alu::Sub, R::Cx, at(R::Bx, IO_OFFSET));
    let (gw, vw, ml) = writes;
    let put = |a: &mut Asm, m: M, off: u32| {
        a.mov_rr64(R::Dx, R::Cx);
        a.alu_imm64(Alu::Add, R::Dx, off as i32);
        a.store64(m, R::Dx);
    };
    for &(r, off) in gw {
        put(&mut a, at(R::Bx, GREADY + 8 * r as i32), off);
    }
    for &(r, off) in vw {
        put(&mut a, at(R::Bx, VREADY + 8 * r as i32), off);
    }
    if let Some(off) = ml {
        put(&mut a, at(R::Bx, MEM_LOAD), off);
    }
    a.mov_imm64(R::Bp, var);
    a.add64_mem_imm(at(R::Bx, RETIRED), n as i32);
    a.alu_imm64(Alu::Add, R::R13, at_[n - 1] as i32);
    if end != End::Stop {
        let stop = a.label();
        if end == End::Recheck {
            a.load32(R::Cx, at(R::Sp, SLOT));
            a.test(R::Cx, R::Cx);
            a.jcc(Cc::Ne, stop);
        }
        for s in 0..2 {
            let next = a.label();
            let l = LINKS + s * LINK_SIZE;
            a.alu_rm(Alu::Cmp, R::Ax, at(R::Bp, l + L_PC));
            a.jcc(Cc::Ne, next);
            a.load64(R::Cx, at(R::Bp, l + L_GEN));
            a.cmp64_rm(R::Cx, at(R::Bx, IO_GEN));
            a.jcc(Cc::Ne, next);
            a.jmp_m(at(R::Bp, l + L_BODY));
            a.bind(next);
        }
        a.bind(stop);
    }
    a.mov_imm64(R::Cx, exit);
    a.jmp_r(R::Cx);
    a.bind(not_run);
    a.mov_imm(R::Ax, pc0);
    a.mov_imm64(R::Cx, exit);
    a.jmp_r(R::Cx);
    (a.finish(), body)
}

/// Call `f(rsp, w, pc, ctx)`.
fn call_handler(a: &mut Asm, f: Handler, w: u32, pc: u32) {
    a.mov_rr64(ARGS[0], R::Bx);
    a.mov_imm(ARGS[1], w);
    a.mov_imm(ARGS[2], pc);
    a.mov_rr64(ARGS[3], R::R14);
    a.mov_imm64(R::Ax, addr(f));
    a.call_r(R::Ax);
}

/// Call `f(rsp, ecx[, eax])`; the result (if any) lands in eax.
fn call_mem(a: &mut Asm, f: u64, with_value: bool) {
    if with_value {
        a.mov_rr(ARGS[2], R::Ax);
    }
    a.mov_rr(ARGS[1], R::Cx);
    a.mov_rr64(ARGS[0], R::Bx);
    a.mov_imm64(R::Ax, f);
    a.call_r(R::Ax);
}

/// `rd = rs <op> rt` style: eax = gpr[x], op with gpr[y], store.
fn alu3(a: &mut Asm, op: Alu, d: u32, x: u32, y: u32, invert: bool) {
    if d == 0 {
        return;
    }
    a.load32(R::Ax, g(x));
    a.alu_rm(op, R::Ax, g(y));
    if invert {
        a.not(R::Ax);
    }
    a.store32(g(d), R::Ax);
}

/// Set gpr[d] to the comparison `gpr[x] cc rhs`.
fn set_cc(a: &mut Asm, cc: Cc, d: u32, x: u32, rhs: Result<u32, u32>) {
    if d == 0 {
        return;
    }
    a.load32(R::Ax, g(x));
    match rhs {
        Ok(imm) => a.alu_imm(Alu::Cmp, R::Ax, imm),
        Err(reg) => a.alu_rm(Alu::Cmp, R::Ax, g(reg)),
    }
    a.setcc(cc, R::Cx);
    a.zext8(R::Cx);
    a.store32(g(d), R::Cx);
}

/// r15 = taken ? target : fall-through, flags already set.
fn pick(a: &mut Asm, cc: Cc, target: u32, fall: u32) {
    a.mov_imm(R::R15, fall);
    a.mov_imm(R::Cx, target & 0xFFC);
    a.cmov(cc, R::R15, R::Cx);
}

/// Effective DMEM address of a scalar load/store into ecx.
fn ea(a: &mut Asm, rs: u32, imm: u32) {
    a.load32(R::Cx, g(rs));
    a.alu_imm(Alu::Add, R::Cx, imm);
    a.alu_imm(Alu::And, R::Cx, 0xFFF);
}

/// Emit one instruction; true if it decides the next PC (a branch).
fn instruction(a: &mut Asm, w: u32, pc: u32) -> bool {
    let rs = (w >> 21) & 31;
    let rt = (w >> 16) & 31;
    let rd = (w >> 11) & 31;
    let sa = ((w >> 6) & 31) as u8;
    let imm = w as u16 as i16 as i32 as u32;
    let link = (pc + 8) & 0xFFC;
    let fall = link;
    let btarget = pc.wrapping_add(4).wrapping_add(imm << 2);
    match w >> 26 {
        0 => match w & 63 {
            f @ (0x00 | 0x02 | 0x03) => {
                if rd != 0 {
                    a.load32(R::Ax, g(rt));
                    let op = [Sh::Shl, Sh::Shl, Sh::Shr, Sh::Sar][f as usize];
                    a.shift_imm(op, R::Ax, sa);
                    a.store32(g(rd), R::Ax);
                }
            }
            f @ (0x04 | 0x06 | 0x07) => {
                if rd != 0 {
                    a.load32(R::Ax, g(rt));
                    a.load32(R::Cx, g(rs));
                    let op = [Sh::Shl, Sh::Shl, Sh::Shr, Sh::Sar][(f - 4) as usize];
                    a.shift_cl(op, R::Ax);
                    a.store32(g(rd), R::Ax);
                }
            }
            f @ (0x08 | 0x09) => {
                a.load32(R::R15, g(rs));
                a.alu_imm(Alu::And, R::R15, 0xFFC);
                if f == 0x09 && rd != 0 {
                    a.store32_imm(g(rd), link);
                }
                return true;
            }
            0x0D => call_handler(a, handler(w), w, pc),
            0x20 | 0x21 => alu3(a, Alu::Add, rd, rs, rt, false),
            0x22 | 0x23 => alu3(a, Alu::Sub, rd, rs, rt, false),
            0x24 => alu3(a, Alu::And, rd, rs, rt, false),
            0x25 => alu3(a, Alu::Or, rd, rs, rt, false),
            0x26 => alu3(a, Alu::Xor, rd, rs, rt, false),
            0x27 => alu3(a, Alu::Or, rd, rs, rt, true),
            0x2A => set_cc(a, Cc::L, rd, rs, Err(rt)),
            0x2B => set_cc(a, Cc::B, rd, rs, Err(rt)),
            _ => {}
        },
        1 => {
            if rt & 0x0E != 0 {
                a.mov_imm(R::R15, fall);
                return true;
            }
            a.load32(R::Ax, g(rs));
            a.test(R::Ax, R::Ax);
            let cc = if rt & 1 == 0 { Cc::S } else { Cc::Ns };
            pick(a, cc, btarget, fall);
            if rt & 0x10 != 0 {
                a.store32_imm(g(31), link);
            }
            return true;
        }
        2 | 3 => {
            a.mov_imm(R::R15, (w << 2) & 0xFFC);
            if w >> 26 == 3 {
                a.store32_imm(g(31), link);
            }
            return true;
        }
        4 | 5 => {
            a.load32(R::Ax, g(rs));
            a.alu_rm(Alu::Cmp, R::Ax, g(rt));
            pick(a, if w >> 26 == 4 { Cc::E } else { Cc::Ne }, btarget, fall);
            return true;
        }
        6 | 7 => {
            a.load32(R::Ax, g(rs));
            a.test(R::Ax, R::Ax);
            pick(a, if w >> 26 == 6 { Cc::Le } else { Cc::G }, btarget, fall);
            return true;
        }
        8 | 9 => {
            if rt != 0 {
                a.load32(R::Ax, g(rs));
                a.alu_imm(Alu::Add, R::Ax, imm);
                a.store32(g(rt), R::Ax);
            }
        }
        10 => set_cc(a, Cc::L, rt, rs, Ok(imm)),
        11 => set_cc(a, Cc::B, rt, rs, Ok(imm)),
        op @ (12..=14) => {
            if rt != 0 {
                a.load32(R::Ax, g(rs));
                let alu = [Alu::And, Alu::Or, Alu::Xor][(op - 12) as usize];
                a.alu_imm(alu, R::Ax, w & 0xFFFF);
                a.store32(g(rt), R::Ax);
            }
        }
        15 => {
            if rt != 0 {
                a.store32_imm(g(rt), w << 16);
            }
        }
        16 => {
            if rs == 0 || rs == 4 {
                call_handler(a, handler(w), w, pc);
            }
        }
        18 => {
            if w & (1 << 25) == 0 || !vector_op(a, w) {
                call_handler(a, handler(w), w, pc);
            }
        }
        50 | 58 => vector_memory(a, w, pc),
        op @ (32 | 36) => {
            if rt != 0 {
                ea(a, rs, imm);
                if op == 32 {
                    a.movsx8(R::Ax, dm(R::Cx));
                } else {
                    a.movzx8(R::Ax, dm(R::Cx));
                }
                a.store32(g(rt), R::Ax);
            }
        }
        op @ (33 | 37) => {
            if rt != 0 {
                ea(a, rs, imm);
                let (slow, done) = (a.label(), a.label());
                a.alu_imm(Alu::Cmp, R::Cx, 0xFFF);
                a.jcc(Cc::E, slow);
                a.movzx16(R::Ax, dm(R::Cx));
                a.swap16(R::Ax);
                a.jmp(done);
                a.bind(slow);
                call_mem(a, addr(ld16 as extern "C" fn(&mut Rsp, u32) -> u32), false);
                a.bind(done);
                if op == 33 {
                    a.sext16(R::Ax);
                }
                a.store32(g(rt), R::Ax);
            }
        }
        35 | 39 => {
            if rt != 0 {
                ea(a, rs, imm);
                let (slow, done) = (a.label(), a.label());
                a.alu_imm(Alu::Cmp, R::Cx, 0xFFC);
                a.jcc(Cc::A, slow);
                a.load32(R::Ax, dm(R::Cx));
                a.bswap(R::Ax);
                a.jmp(done);
                a.bind(slow);
                call_mem(a, addr(ld32 as extern "C" fn(&mut Rsp, u32) -> u32), false);
                a.bind(done);
                a.store32(g(rt), R::Ax);
            }
        }
        40 => {
            ea(a, rs, imm);
            a.load32(R::Ax, g(rt));
            a.store8(dm(R::Cx), R::Ax);
        }
        41 => {
            ea(a, rs, imm);
            a.load32(R::Ax, g(rt));
            let (slow, done) = (a.label(), a.label());
            a.alu_imm(Alu::Cmp, R::Cx, 0xFFF);
            a.jcc(Cc::E, slow);
            a.swap16(R::Ax);
            a.store16(dm(R::Cx), R::Ax);
            a.jmp(done);
            a.bind(slow);
            call_mem(a, addr(st16 as extern "C" fn(&mut Rsp, u32, u32)), true);
            a.bind(done);
        }
        43 => {
            ea(a, rs, imm);
            a.load32(R::Ax, g(rt));
            let (slow, done) = (a.label(), a.label());
            a.alu_imm(Alu::Cmp, R::Cx, 0xFFC);
            a.jcc(Cc::A, slow);
            a.bswap(R::Ax);
            a.store32(dm(R::Cx), R::Ax);
            a.jmp(done);
            a.bind(slow);
            call_mem(a, addr(st32 as extern "C" fn(&mut Rsp, u32, u32)), true);
            a.bind(done);
        }
        _ => {}
    }
    false
}

/// LWC2 / SWC2. The whole-lane forms (LSV/LLV/LDV/LQV and the stores)
/// with an even element are done inline when the access neither wraps
/// DMEM nor (LQV/SQV) leaves its 16-byte line; everything else goes to
/// the handler.
fn vector_memory(a: &mut Asm, w: u32, pc: u32) {
    let sub = (w >> 11) & 31;
    let vt = ((w >> 16) & 31) as i32;
    let e = ((w >> 7) & 15) as i32;
    let size = match sub {
        1 => 2,
        2 => 4,
        3 => 8,
        4 => 16,
        _ => 0,
    };
    if size == 0 || e & 1 != 0 || e + size > 16 {
        call_handler(a, handler(w), w, pc);
        return;
    }
    let off = ((((w & 0x7F) as i32) << 25) >> 25) << sub;
    let (slow, done) = (a.label(), a.label());
    ea(a, (w >> 21) & 31, off as u32);
    if size == 16 {
        a.mov_rr(R::Ax, R::Cx);
        a.alu_imm(Alu::And, R::Ax, 15);
        a.jcc(Cc::Ne, slow);
    } else {
        a.alu_imm(Alu::Cmp, R::Cx, 0x1000 - size as u32);
        a.jcc(Cc::A, slow);
    }
    a.load64(R::Dx, at(R::Bx, VU_PTR));
    let reg = at(R::Dx, VREGS + 16 * vt + e);
    let mem = dm(R::Cx);
    if w >> 26 == 50 {
        match size {
            2 => {
                a.movzx16(R::Ax, mem);
                a.swap16(R::Ax);
                a.store16(reg, R::Ax);
            }
            4 => {
                a.movd_load(0, mem);
                a.swap_lanes(0, 1);
                a.movd_store(reg, 0);
            }
            8 => {
                a.movq_load(0, mem);
                a.swap_lanes(0, 1);
                a.movq_store(reg, 0);
            }
            _ => {
                a.movdqu_load(0, mem);
                a.swap_lanes(0, 1);
                a.movdqu_store(reg, 0);
            }
        }
    } else {
        match size {
            2 => {
                a.movzx16(R::Ax, reg);
                a.swap16(R::Ax);
                a.store16(mem, R::Ax);
            }
            4 => {
                a.movd_load(0, reg);
                a.swap_lanes(0, 1);
                a.movd_store(mem, 0);
            }
            8 => {
                a.movq_load(0, reg);
                a.swap_lanes(0, 1);
                a.movq_store(mem, 0);
            }
            _ => {
                a.movdqu_load(0, reg);
                a.swap_lanes(0, 1);
                a.movdqu_store(mem, 0);
            }
        }
    }
    a.jmp(done);
    a.bind(slow);
    call_handler(a, handler(w), w, pc);
    a.bind(done);
}

// --- vector unit ------------------------------------------------------------
//
// The common COP2 vector operations as SSE2, operation for operation the
// sequences of `vector.rs` / `simd.rs` (lanes in host order: lane i of a
// register is element i). rdx = the VectorUnit.

mod sse {
    pub const PADDW: u8 = 0xFD;
    pub const PSUBW: u8 = 0xF9;
    pub const PADDD: u8 = 0xFE;
    pub const PSUBD: u8 = 0xFA;
    pub const PMULLW: u8 = 0xD5;
    pub const PMULHW: u8 = 0xE5;
    pub const PMULHUW: u8 = 0xE4;
    pub const PAND: u8 = 0xDB;
    pub const PANDN: u8 = 0xDF;
    pub const POR: u8 = 0xEB;
    pub const PXOR: u8 = 0xEF;
    pub const PCMPEQW: u8 = 0x75;
    pub const PCMPGTW: u8 = 0x65;
    pub const PUNPCKLWD: u8 = 0x61;
    pub const PUNPCKHWD: u8 = 0x69;
    pub const PACKSSDW: u8 = 0x6B;
    pub const MOVDQA: u8 = 0x6F;
}

/// Emitter for 128-bit lane operations on xmm registers.
struct V<'a>(&'a mut Asm);

impl V<'_> {
    fn op(&mut self, op: u8, d: u8, s: u8) {
        self.0.sse_rr(op, d, s);
    }
    fn mov(&mut self, d: u8, s: u8) {
        if d != s {
            self.op(sse::MOVDQA, d, s);
        }
    }
    fn sra15(&mut self, x: u8) {
        self.0.sse_shift16(4, x, 15);
    }
    fn srl15(&mut self, x: u8) {
        self.0.sse_shift16(2, x, 15);
    }
    fn shl1(&mut self, x: u8) {
        self.0.sse_shift16(6, x, 1);
    }
    fn zero(&mut self, x: u8) {
        self.op(sse::PXOR, x, x);
    }
    fn ones(&mut self, x: u8) {
        self.op(sse::PCMPEQW, x, x);
    }
    fn load(&mut self, x: u8, disp: i32) {
        self.0.movdqu_load(x, at(R::Dx, disp));
    }
    fn store(&mut self, disp: i32, x: u8) {
        self.0.movdqu_store(at(R::Dx, disp), x);
    }
    /// Element modifier `e` applied to `x` in place (`simd::select`).
    fn select(&mut self, x: u8, e: u32) {
        let lohi = |v: &mut Self, imm: u8| {
            v.0.pshuf(0xF2, x, x, imm);
            v.0.pshuf(0xF3, x, x, imm);
        };
        match e & 15 {
            0 | 1 => {}
            2 => lohi(self, 0xA0),
            3 => lohi(self, 0xF5),
            4 => lohi(self, 0x00),
            5 => lohi(self, 0x55),
            6 => lohi(self, 0xAA),
            7 => lohi(self, 0xFF),
            e @ 8..=11 => {
                self.0
                    .pshuf(0xF2, x, x, [0x00, 0x55, 0xAA, 0xFF][(e - 8) as usize]);
                self.0.pshuf(0x66, x, x, 0x00);
            }
            e => {
                self.0
                    .pshuf(0xF3, x, x, [0x00, 0x55, 0xAA, 0xFF][(e - 12) as usize]);
                self.0.pshuf(0x66, x, x, 0xAA);
            }
        }
    }
    /// d = unsigned (d < s), using `k` = splat(0x8000) and scratch `t`.
    fn ltu(&mut self, d: u8, s: u8, k: u8, t: u8) {
        // gt(s ^ k, d ^ k)
        self.mov(t, s);
        self.op(sse::PXOR, t, k);
        self.op(sse::PXOR, d, k);
        self.op(sse::PCMPGTW, t, d);
        self.mov(d, t);
    }
}

// Register plan for the multiplies.
const XA: u8 = 0;
const XB: u8 = 1;
const X0: u8 = 2; // product / addend slices
const X1: u8 = 3;
const X2: u8 = 4;
const XL: u8 = 5; // accumulator slices
const XM: u8 = 6;
const XH: u8 = 7;
const XK: u8 = 8; // splat(0x8000)
const XONES: u8 = 9;
const T1: u8 = 10;
const T2: u8 = 11;
const T3: u8 = 12;
const T4: u8 = 13;

/// acc (XL, XM, XH) += addend (X0, X1, X2), 48-bit (`vector::add48`).
fn add48(v: &mut V) {
    // lo = acc.0 + add.0; c0 = ltu(lo, add.0)
    v.op(sse::PADDW, XL, X0);
    v.mov(T1, XL);
    v.ltu(T1, X0, XK, T4);
    // t = acc.1 + add.1; c1a = ltu(t, add.1)
    v.op(sse::PADDW, XM, X1);
    v.mov(T2, XM);
    v.ltu(T2, X1, XK, T4);
    // c1b = c0 & eq(t, 0xFFFF)
    v.mov(T3, XM);
    v.op(sse::PCMPEQW, T3, XONES);
    v.op(sse::PAND, T3, T1);
    // md = t - c0 (c0 is a mask: subtracting -1 adds... it is 0 or -1)
    v.op(sse::PSUBW, XM, T1);
    // hi = acc.2 + add.2 - (c1a | c1b)
    v.op(sse::PADDW, XH, X2);
    v.op(sse::POR, T2, T3);
    v.op(sse::PSUBW, XH, T2);
}

/// Signed clamp of bits 47..16 into `d` (`out_mid`).
fn out_mid(v: &mut V, d: u8) {
    v.mov(d, XM);
    v.op(sse::PUNPCKLWD, d, XH);
    v.mov(T4, XM);
    v.op(sse::PUNPCKHWD, T4, XH);
    v.op(sse::PACKSSDW, d, T4);
}

/// `out_low` into `d`.
fn out_low(v: &mut V, d: u8) {
    // fits = eq(hi, sra15(md))
    v.mov(T1, XM);
    v.sra15(T1);
    v.op(sse::PCMPEQW, T1, XH);
    // not(sra15(hi))
    v.mov(T2, XH);
    v.sra15(T2);
    v.op(sse::PXOR, T2, XONES);
    // blend(fits, lo, T2)
    v.mov(d, T1);
    v.op(sse::PAND, d, XL);
    v.op(sse::PANDN, T1, T2);
    v.op(sse::POR, d, T1);
}

/// `out_unsigned` into `d`.
fn out_unsigned(v: &mut V, d: u8) {
    // fits = andn(sra15(md), eq(hi, 0))
    v.mov(T1, XM);
    v.sra15(T1);
    v.zero(T2);
    v.op(sse::PCMPEQW, T2, XH);
    v.op(sse::PANDN, T1, T2);
    // blend(fits, md, 0xFFFF) = (fits & md) | !fits
    v.mov(T3, T1);
    v.op(sse::PAND, T3, XM);
    v.op(sse::PXOR, T1, XONES);
    v.op(sse::POR, T3, T1);
    // andn(sra15(hi), ...)
    v.mov(d, XH);
    v.sra15(d);
    v.op(sse::PANDN, d, T3);
}

/// Emit COP2 vector op `w` inline; false: not one of the inline forms.
fn vector_op(a: &mut Asm, w: u32) -> bool {
    let f = w & 63;
    let vd = ((w >> 6) & 31) as i32;
    let vs = ((w >> 11) & 31) as i32;
    let vt = ((w >> 16) & 31) as i32;
    let e = (w >> 21) & 15;
    let reg = |r: i32| VREGS + 16 * r;
    let inline =
        matches!(f, 0x00 | 0x01 | 0x04..=0x09 | 0x0C..=0x0F | 0x10 | 0x11 | 0x1D | 0x27..=0x2D);
    if !inline {
        return false;
    }
    a.load64(R::Dx, at(R::Bx, VU_PTR));
    let mut v = V(a);
    if f == 0x1D {
        // VSAR: an accumulator slice (or zero).
        match e {
            8..=10 => {
                v.load(XA, [ACC_HI, ACC_MD, ACC_LO][(e - 8) as usize]);
            }
            _ => v.zero(XA),
        }
        v.store(reg(vd), XA);
        return true;
    }
    v.load(XA, reg(vs));
    v.load(XB, reg(vt));
    v.select(XB, e);
    match f {
        0x00..=0x0F => {
            let accumulate = f & 8 != 0;
            v.ones(XONES);
            v.mov(XK, XONES);
            v.0.sse_shift16(6, XK, 15);
            if accumulate {
                v.load(XL, ACC_LO);
                v.load(XM, ACC_MD);
                v.load(XH, ACC_HI);
            }
            match f & 7 {
                0 | 1 => {
                    // plo, phi; add = (shl1(plo), shl1(phi) | srl15(plo), sra15(phi))
                    v.mov(X0, XA);
                    v.op(sse::PMULLW, X0, XB);
                    v.mov(X2, XA);
                    v.op(sse::PMULHW, X2, XB);
                    v.mov(X1, X2);
                    v.shl1(X1);
                    v.mov(T1, X0);
                    v.srl15(T1);
                    v.op(sse::POR, X1, T1);
                    v.shl1(X0);
                    v.sra15(X2);
                    if !accumulate {
                        // Fresh product plus the rounding constant.
                        v.mov(XL, X0);
                        v.mov(XM, X1);
                        v.mov(XH, X2);
                        v.mov(X0, XK);
                        v.zero(X1);
                        v.zero(X2);
                    }
                    add48(&mut v);
                }
                4 => {
                    v.mov(X0, XA);
                    v.op(sse::PMULHUW, X0, XB);
                    if accumulate {
                        v.zero(X1);
                        v.zero(X2);
                        add48(&mut v);
                    } else {
                        v.mov(XL, X0);
                        v.zero(XM);
                        v.zero(XH);
                    }
                }
                5 | 6 => {
                    // phi = mulhiu(a, b) - (sra15(signed one) & other)
                    v.mov(X1, XA);
                    v.op(sse::PMULHUW, X1, XB);
                    let (sgn, other) = if f & 7 == 5 { (XA, XB) } else { (XB, XA) };
                    v.mov(T1, sgn);
                    v.sra15(T1);
                    v.op(sse::PAND, T1, other);
                    v.op(sse::PSUBW, X1, T1);
                    v.mov(X0, XA);
                    v.op(sse::PMULLW, X0, XB);
                    v.mov(X2, X1);
                    v.sra15(X2);
                    if accumulate {
                        add48(&mut v);
                    } else {
                        v.mov(XL, X0);
                        v.mov(XM, X1);
                        v.mov(XH, X2);
                    }
                }
                _ => {
                    // 7: (0, mullo, mulhi)
                    v.zero(X0);
                    v.mov(X1, XA);
                    v.op(sse::PMULLW, X1, XB);
                    v.mov(X2, XA);
                    v.op(sse::PMULHW, X2, XB);
                    if accumulate {
                        add48(&mut v);
                    } else {
                        v.mov(XL, X0);
                        v.mov(XM, X1);
                        v.mov(XH, X2);
                    }
                }
            }
            v.store(ACC_LO, XL);
            v.store(ACC_MD, XM);
            v.store(ACC_HI, XH);
            // (X0 is free again; the out_* scratch registers are T1-T4.)
            match f & 7 {
                1 => out_unsigned(&mut v, X0),
                4 | 6 => out_low(&mut v, X0),
                _ => out_mid(&mut v, X0),
            }
            v.store(reg(vd), X0);
        }
        0x10 | 0x11 => {
            // VADD / VSUB with the carry in VCO low: saturated in 32 bits.
            v.load(T1, VCO_LO);
            v.srl15(T1);
            // acc_lo = a +- b +- c (wrapping)
            v.mov(XL, XA);
            let (w16, w32) = if f == 0x10 {
                (sse::PADDW, sse::PADDD)
            } else {
                (sse::PSUBW, sse::PSUBD)
            };
            v.op(w16, XL, XB);
            v.op(w16, XL, T1);
            // Sign-extended 32-bit halves.
            v.mov(X0, XA);
            v.sra15(X0);
            v.mov(X1, XA);
            v.op(sse::PUNPCKLWD, X1, X0); // a lo
            v.mov(X2, XA);
            v.op(sse::PUNPCKHWD, X2, X0); // a hi
            v.mov(X0, XB);
            v.sra15(X0);
            v.mov(T2, XB);
            v.op(sse::PUNPCKLWD, T2, X0); // b lo
            v.mov(T3, XB);
            v.op(sse::PUNPCKHWD, T3, X0); // b hi
            v.op(w32, X1, T2);
            v.op(w32, X2, T3);
            v.zero(X0);
            v.mov(T2, T1);
            v.op(sse::PUNPCKLWD, T2, X0); // c lo
            v.op(sse::PUNPCKHWD, T1, X0); // c hi
            v.op(w32, X1, T2);
            v.op(w32, X2, T1);
            v.op(sse::PACKSSDW, X1, X2);
            v.store(ACC_LO, XL);
            v.store(reg(vd), X1);
            v.zero(X0);
            v.store(VCO_LO, X0);
            v.store(VCO_HI, X0);
        }
        0x27 => {
            // VMRG: VCC low picks vs, else vt; VCO cleared.
            v.load(T1, VCC_LO);
            v.mov(X0, XA);
            v.op(sse::PAND, X0, T1);
            v.op(sse::PANDN, T1, XB);
            v.op(sse::POR, X0, T1);
            v.store(ACC_LO, X0);
            v.store(reg(vd), X0);
            v.zero(X1);
            v.store(VCO_LO, X1);
            v.store(VCO_HI, X1);
        }
        _ => {
            // 0x28-0x2D: VAND VNAND VOR VNOR VXOR VNXOR.
            let op = [
                sse::PAND,
                sse::PAND,
                sse::POR,
                sse::POR,
                sse::PXOR,
                sse::PXOR,
            ][(f - 0x28) as usize];
            v.op(op, XA, XB);
            if f & 1 != 0 {
                v.ones(T1);
                v.op(sse::PXOR, XA, T1);
            }
            v.store(ACC_LO, XA);
            v.store(reg(vd), XA);
        }
    }
    true
}
