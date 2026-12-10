//! Block translation: one run of MIPS instructions (up to a branch and
//! its delay slot, a COP0 write, the end of the 4 KiB page or a length
//! cap) becomes one piece of x86-64 code.
//!
//! Register use inside generated code: rbx = the CPU, rbp = the JIT
//! context, r15 = the RAM base; rax/rcx/rdx are scratch; nine more host
//! registers cache MIPS GPRs for the length of a block. The cache is
//! write-through (every result also goes to the CPU's register file),
//! so the CPU state in memory is always current and exits need no
//! write-back.
//!
//! Everything the code cannot do inline (unaligned or mapped accesses,
//! I/O, exceptions, COP0, rare instructions, FPU edge cases) calls the
//! interpreter for that one instruction through a per-site descriptor
//! (`Desc`): the helper brings the cycle count up to the instruction,
//! runs it, and either hands back to the code or settles the block's
//! accounting and returns the reason to leave.
//!
//! Cycle accounting follows the interpreter exactly: every instruction
//! costs its fixed PClocks (the static part is summed at compile time
//! and added at exits); the helper adds the dynamic part (stalls,
//! exception entry, FPU latencies). A block only starts when it fits
//! before the deadline (end of the run or the cycle before Count meets
//! Compare); after the helper ran an instruction it leaves the block
//! early when dynamic cycles pushed it over.

use super::x64::{Alu, Asm, Cc, Label, Mem, R, Sh, m, mi};
use super::{layout as L, mode};

pub(super) const ST_CONT: u32 = 0;
pub(super) const ST_PCSET: u32 = 1;
pub(super) const ST_AFTER: u32 = 2;
pub(super) const ST_AFTER_IO: u32 = 3;
pub(super) const ST_PANIC: u32 = 4;

pub(super) const R_NORMAL: u32 = 0;
pub(super) const R_IO: u32 = 1;
pub(super) const R_LOOP: u32 = 2;
pub(super) const R_PANIC: u32 = 3;
/// A self-loop reached a fixed point (`Compiler::self_loop_back`).
pub(super) const R_IDLE: u32 = 4;

/// Longest block (instructions).
pub(super) const MAX_INSTRS: usize = 96;

/// Host registers that cache GPRs; callee-saved ones first (they
/// survive helper calls).
const POOL: [R; 9] = [
    R::R12,
    R::R13,
    R::R14,
    R::Rsi,
    R::Rdi,
    R::R8,
    R::R9,
    R::R10,
    R::R11,
];

fn volatile(h: R) -> bool {
    !matches!(h, R::R12 | R::R13 | R::R14)
}

pub(super) struct Cfg {
    pub mode: u8,
    pub epilogue: u64,
    /// Global stub: `eax - 1` is the reason, leave.
    pub exit_dec: u64,
    pub helper: u64,
    pub loop_span: u64,
    /// Block length cap (debugging: 1 = one instruction per block).
    pub max_instrs: usize,
}

pub(super) struct SiteOut {
    /// Offset of the exit jump's rel32.
    pub rel: usize,
    /// Offset of the stub it jumps to while unlinked.
    pub stub: usize,
    /// Offset of the site-number immediate in the stub.
    pub imm: usize,
    pub target: u64,
}

/// Where execution goes after an instruction.
#[derive(Clone, Copy, Debug)]
pub(super) enum NextPc {
    Static(u64),
    /// Delay slot of a conditional branch: the decision is in
    /// `ctx.cond`.
    Cond {
        taken: u64,
        fall: u64,
    },
    /// Delay slot of JR/JALR: the target is in `ctx.jtarget`.
    Jt,
}

/// What the helper needs to run one instruction for the code.
#[derive(Clone, Copy, Debug)]
pub(super) struct Desc {
    pub w: u32,
    pub ds: bool,
    /// Always leave the block after it (it may change the mode).
    pub ender: bool,
    pub cur: u64,
    pub next: NextPc,
    /// (cycles, instructions) of the instructions before it the code has
    /// not added to the CPU yet.
    pub pend: (u64, u64),
    /// Its static cost, of which the helper adds `xtra` itself.
    pub cost: u64,
    pub xtra: u64,
    /// Static cycles from its start to the end of the block.
    pub rest: u64,
}

pub(super) struct Out {
    pub code: Vec<u8>,
    pub ext: Vec<(usize, u64)>,
    pub sites: Vec<SiteOut>,
    pub descs: Vec<Desc>,
    /// (offset of an imm32, local descriptor number).
    pub desc_fix: Vec<(usize, u32)>,
    pub cost: u64,
    pub ninstr: u64,
}

#[derive(Clone, Copy)]
struct Ins {
    w: u32,
    va: u64,
    ds: bool,
    next: NextPc,
}

#[derive(Clone, Copy)]
enum Op {
    Zero,
    R(R),
}

enum Stub {
    /// Slow path: run the instruction in the interpreter, reload what
    /// the call clobbered, rejoin.
    Slow {
        at: Label,
        join: Label,
        reload: Vec<(u8, R)>,
        desc: u32,
    },
    /// Unlinked exit to a static target.
    Link { at: Label, target: u64, site: usize },
    /// Loop-landing yield.
    Yield { at: Label, target: u64 },
    /// Branch-likely not taken: account, chain past the delay slot.
    Skip {
        at: Label,
        through: (u64, u64),
        flushed: (u64, u64),
        target: u64,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BrKind {
    Beq,
    Bne,
    Blez,
    Bgtz,
    Bltz,
    Bgez,
    Bc1f,
    Bc1t,
    Jump(u64),
    Jr,
}

#[derive(Clone, Copy, Debug)]
struct Br {
    kind: BrKind,
    likely: bool,
    /// Register receiving the return address.
    link: Option<usize>,
    rs: usize,
    rt: usize,
}

enum Class {
    Plain,
    /// Ends the block after it (COP0 writes, TLB, ERET).
    Ender,
    Branch(Br),
}

fn rs_(w: u32) -> usize {
    ((w >> 21) & 31) as usize
}
fn rt_(w: u32) -> usize {
    ((w >> 16) & 31) as usize
}
fn rd_(w: u32) -> usize {
    ((w >> 11) & 31) as usize
}
fn sa_(w: u32) -> u8 {
    ((w >> 6) & 31) as u8
}
fn simm(w: u32) -> i64 {
    w as i16 as i64
}

fn classify(w: u32, va: u64, md: u8) -> Class {
    let br = |kind, likely, link| {
        Class::Branch(Br {
            kind,
            likely,
            link,
            rs: rs_(w),
            rt: rt_(w),
        })
    };
    match w >> 26 {
        0x00 => match w & 0x3F {
            0x08 => br(BrKind::Jr, false, None),
            0x09 => br(BrKind::Jr, false, Some(rd_(w))),
            _ => Class::Plain,
        },
        0x01 => match rt_(w) {
            0x00 => br(BrKind::Bltz, false, None),
            0x01 => br(BrKind::Bgez, false, None),
            0x02 => br(BrKind::Bltz, true, None),
            0x03 => br(BrKind::Bgez, true, None),
            0x10 => br(BrKind::Bltz, false, Some(31)),
            0x11 => br(BrKind::Bgez, false, Some(31)),
            0x12 => br(BrKind::Bltz, true, Some(31)),
            0x13 => br(BrKind::Bgez, true, Some(31)),
            _ => Class::Plain,
        },
        0x02 | 0x03 => {
            let target = (va.wrapping_add(4) & !0x0FFF_FFFF) | ((w as u64 & 0x03FF_FFFF) << 2);
            br(BrKind::Jump(target), false, (w >> 26 == 3).then_some(31))
        }
        0x04 => br(BrKind::Beq, false, None),
        0x05 => br(BrKind::Bne, false, None),
        0x06 => br(BrKind::Blez, false, None),
        0x07 => br(BrKind::Bgtz, false, None),
        0x14 => br(BrKind::Beq, true, None),
        0x15 => br(BrKind::Bne, true, None),
        0x16 => br(BrKind::Blez, true, None),
        0x17 => br(BrKind::Bgtz, true, None),
        0x10 => match rs_(w) {
            0x00 | 0x01 => Class::Plain,
            _ => Class::Ender,
        },
        0x11 if md & mode::CU1 != 0 && rs_(w) == 0x08 => match rt_(w) & 3 {
            0 => br(BrKind::Bc1f, false, None),
            1 => br(BrKind::Bc1t, false, None),
            2 => br(BrKind::Bc1f, true, None),
            _ => br(BrKind::Bc1t, true, None),
        },
        _ => Class::Plain,
    }
}

struct Alloc {
    map: [Option<R>; 32],
    owner: [Option<u8>; 16],
    used: [u32; 16],
    tick: u32,
    locked: u32,
}

struct Compiler {
    a: Asm,
    al: Alloc,
    stubs: Vec<Stub>,
    site_out: Vec<SiteOut>,
    descs: Vec<Desc>,
    desc_fix: Vec<(usize, u32)>,
    md: u8,
    fast: bool,
    epilogue: u64,
    exit_dec: u64,
    helper: u64,
    loop_span: u64,
    block_va: u64,
    /// A pure self-loop: the loop head and the GPRs one pass writes.
    self_loop: Option<(Label, u32)>,
    total: u64,
    /// Static (cycles, instructions) of the instructions before the
    /// current one, and how much of it the code has added to the CPU.
    done: (u64, u64),
    flushed: (u64, u64),
}

fn gpr(r: usize) -> Mem {
    m(R::Rbx, L::GPR + 8 * r as i32)
}

impl Compiler {
    // ---- register cache ------------------------------------------------

    fn touch(&mut self, h: R) {
        self.al.tick += 1;
        self.al.used[h as usize] = self.al.tick;
        self.al.locked |= 1 << h as u32;
    }

    fn unmap(&mut self, h: R) {
        if let Some(r) = self.al.owner[h as usize].take() {
            self.al.map[r as usize] = None;
        }
    }

    fn grab(&mut self) -> R {
        if let Some(&h) = POOL.iter().find(|&&h| self.al.owner[h as usize].is_none()) {
            return h;
        }
        let h = *POOL
            .iter()
            .filter(|&&h| self.al.locked & (1 << h as u32) == 0)
            .min_by_key(|&&h| self.al.used[h as usize])
            .expect("register pool exhausted");
        self.unmap(h);
        h
    }

    fn src(&mut self, r: usize) -> Op {
        if r == 0 {
            return Op::Zero;
        }
        if let Some(h) = self.al.map[r] {
            self.touch(h);
            return Op::R(h);
        }
        let h = self.grab();
        self.a.mov_rm(true, h, gpr(r));
        self.al.map[r] = Some(h);
        self.al.owner[h as usize] = Some(r as u8);
        self.touch(h);
        Op::R(h)
    }

    /// GPR `r` = rax (cached and written through).
    fn put(&mut self, r: usize) {
        if r == 0 {
            return;
        }
        let h = match self.al.map[r] {
            Some(h) => h,
            None => {
                let h = self.grab();
                self.al.map[r] = Some(h);
                self.al.owner[h as usize] = Some(r as u8);
                h
            }
        };
        self.touch(h);
        self.a.mov_rr(true, h, R::Rax);
        self.a.mov_mr(true, gpr(r), R::Rax);
    }

    fn mapping(&self) -> Vec<(u8, R)> {
        (1..32)
            .filter_map(|r| self.al.map[r].map(|h| (r as u8, h)))
            .collect()
    }

    fn drop_all(&mut self) {
        for &h in &POOL {
            self.unmap(h);
        }
    }

    fn drop_volatile(&mut self) {
        for &h in POOL.iter().filter(|&&h| volatile(h)) {
            self.unmap(h);
        }
    }

    fn load64(&mut self, dst: R, op: Op) {
        match op {
            Op::Zero => self.a.mov_ri(dst, 0),
            Op::R(h) => self.a.mov_rr(true, dst, h),
        }
    }

    fn load32(&mut self, dst: R, op: Op) {
        match op {
            Op::Zero => self.a.mov_ri(dst, 0),
            Op::R(h) => self.a.mov_rr(false, dst, h),
        }
    }

    // ---- cycle accounting ----------------------------------------------

    fn emit_add_counts(a: &mut Asm, from: (u64, u64), to: (u64, u64)) {
        let dc = to.0 - from.0;
        let di = to.1 - from.1;
        if dc > 0 {
            a.alu_mi(Alu::Add, true, m(R::Rbx, L::CYCLES), dc as i32);
        }
        if di > 0 {
            a.alu_mi(Alu::Add, true, m(R::Rbx, L::INSTRET), di as i32);
        }
    }

    fn flush_to(&mut self, to: (u64, u64)) {
        Self::emit_add_counts(&mut self.a, self.flushed, to);
        self.flushed = to;
    }

    // ---- exits -----------------------------------------------------------

    fn set_pc_static(a: &mut Asm, v: u64) {
        if v as i64 >= i32::MIN as i64 && v as i64 <= i32::MAX as i64 {
            a.mov_mi(true, m(R::Rbx, L::PC), v as i32);
        } else {
            a.mov_ri(R::Rax, v);
            a.mov_mr(true, m(R::Rbx, L::PC), R::Rax);
        }
    }

    fn exit(&mut self, reason: u32) {
        self.a.mov_ri(R::Rax, reason as u64);
        self.a.jmp_abs(self.epilogue);
    }

    /// Jump to the block at `target` (linked later by the dispatcher).
    /// Counts must be flushed.
    fn chain(&mut self, target: u64, land: bool) {
        if let Some((top, written)) = self.self_loop.filter(|_| target == self.block_va) {
            self.self_loop_back(top, written, land);
            return;
        }
        if land {
            let y = self.a.label();
            self.a.alu_mi(Alu::Sub, false, m(R::Rbp, L::LAND), 1);
            self.a.jcc(Cc::E, y);
            self.stubs.push(Stub::Yield { at: y, target });
        }
        let stub = self.a.label();
        let rel = self.a.pos() + 1;
        self.a.jmp(stub);
        let site = self.site_out.len();
        self.site_out.push(SiteOut {
            rel,
            stub: 0,
            imm: 0,
            target,
        });
        self.stubs.push(Stub::Link {
            at: stub,
            target,
            site,
        });
    }

    /// Self-loops. A block that jumps back to its own start and only
    /// computes on GPRs and loads RAM is at a fixed point once a pass
    /// leaves the registers it writes as the previous pass left them:
    /// memory cannot change under it before the run's deadline (no
    /// stores; other units only act between runs; device loads leave
    /// the block), so every later pass repeats this one. The pass
    /// before is kept in `ctx.idle_regs` (valid only while
    /// `ctx.idle_va` names this block, which a fresh entry clears);
    /// at a fixed point the code leaves with `R_IDLE` and the dispatcher
    /// accounts whole passes up to the deadline at once.
    fn self_loop_back(&mut self, top: Label, written: u32, land: bool) {
        let save = self.a.label();
        let va = self.block_va;
        let va_imm = va as i64 >= i32::MIN as i64 && va as i64 <= i32::MAX as i64;
        if va_imm {
            self.a
                .alu_mi(Alu::Cmp, true, m(R::Rbp, L::IDLE_VA), va as i32);
        } else {
            self.a.mov_ri(R::Rax, va);
            self.a.alu_rm(Alu::Cmp, true, R::Rax, m(R::Rbp, L::IDLE_VA));
        }
        self.a.jcc(Cc::Ne, save);
        let regs: Vec<usize> = (1..32).filter(|&r| written & (1 << r) != 0).collect();
        for &r in &regs {
            self.a.mov_rm(true, R::Rax, gpr(r));
            self.a.alu_rm(
                Alu::Cmp,
                true,
                R::Rax,
                m(R::Rbp, L::IDLE_REGS + 8 * r as i32),
            );
            self.a.jcc(Cc::Ne, save);
        }
        Self::set_pc_static(&mut self.a, va);
        self.exit(R_IDLE);
        self.a.bind(save);
        for &r in &regs {
            self.a.mov_rm(true, R::Rax, gpr(r));
            self.a
                .mov_mr(true, m(R::Rbp, L::IDLE_REGS + 8 * r as i32), R::Rax);
        }
        if va_imm {
            self.a.mov_mi(true, m(R::Rbp, L::IDLE_VA), va as i32);
        } else {
            self.a.mov_ri(R::Rax, va);
            self.a.mov_mr(true, m(R::Rbp, L::IDLE_VA), R::Rax);
        }
        if land {
            let y = self.a.label();
            self.a.alu_mi(Alu::Sub, false, m(R::Rbp, L::LAND), 1);
            self.a.jcc(Cc::E, y);
            self.stubs.push(Stub::Yield { at: y, target: va });
        }
        self.a.jmp(top);
    }

    fn is_land(&self, from_ds: u64, target: u64) -> bool {
        self.loop_span > 0 && target < from_ds && from_ds - target <= self.loop_span
    }

    // ---- helper calls ----------------------------------------------------

    /// Descriptor for the instruction being compiled (whose static cost
    /// is `cost`, `xtra` of it added by the interpreter itself).
    fn desc(&mut self, ins: &Ins, cost: u64, xtra: u64, ender: bool) -> u32 {
        self.descs.push(Desc {
            w: ins.w,
            ds: ins.ds,
            ender,
            cur: ins.va,
            next: ins.next,
            pend: (self.done.0 - self.flushed.0, self.done.1 - self.flushed.1),
            cost,
            xtra,
            rest: self.total - self.done.0,
        });
        self.descs.len() as u32 - 1
    }

    /// Call the helper for descriptor `d`; leave if it says so.
    fn call_helper(&mut self, d: u32) {
        self.a.mov_rr(true, R::Rdi, R::Rbp);
        // mov esi, imm32 (the descriptor's global number, patched).
        self.a.mov_ri(R::Rsi, 0x7FFF_FFFF);
        self.desc_fix.push((self.a.pos() - 4, d));
        self.a.call_abs(self.helper);
        self.a.test_rr(false, R::Rax, R::Rax);
        self.a.jcc_abs(Cc::Ne, self.exit_dec);
    }

    /// Interpret the instruction in place.
    fn fallback(&mut self, ins: &Ins, ender: bool) {
        let d = self.desc(ins, 1, 0, ender);
        self.call_helper(d);
        // It may have written any GPR.
        self.drop_all();
    }

    /// A COP1 operation in the interpreter (no GPRs involved).
    fn fpu_call(&mut self, ins: &Ins) {
        let d = self.desc(ins, 1, 0, false);
        self.call_helper(d);
        self.drop_volatile();
    }

    /// A conditional jump to the slow path of the current instruction.
    fn slow_label(&mut self) -> Label {
        self.a.label()
    }

    /// Complete the slow path once the fast path is emitted: the
    /// instruction writes the GPRs in `writes`.
    fn slow_done(&mut self, at: Label, ins: &Ins, cost: u64, xtra: u64, writes: u32) {
        let join = self.a.label();
        self.a.bind(join);
        let reload = self
            .mapping()
            .into_iter()
            .filter(|&(r, h)| volatile(h) || writes & (1 << r) != 0)
            .collect();
        let desc = self.desc(ins, cost, xtra, false);
        self.stubs.push(Stub::Slow {
            at,
            join,
            reload,
            desc,
        });
    }

    // ---- memory ----------------------------------------------------------

    /// ecx = RAM offset of the access, or a jump to `slow` when it is
    /// not plain, aligned RAM outside the RDP's footprint (and, for a
    /// store, not on a page holding compiled code).
    fn ram_addr(&mut self, base: Op, imm: i64, width: u32, store: bool, slow: Label) {
        match base {
            Op::Zero => self.a.mov_ri(R::Rax, imm as u32 as u64),
            Op::R(h) => self.a.lea(false, R::Rax, m(h, imm as i32)),
        }
        self.a.mov_rr(false, R::Rcx, R::Rax);
        self.a
            .alu_ri(Alu::And, false, R::Rcx, 0xDFFF_FFFFu32 as i32);
        self.a
            .alu_ri(Alu::Add, false, R::Rcx, 0x8000_0000u32 as i32);
        self.a
            .alu_rm(Alu::Cmp, false, R::Rcx, m(R::Rbp, L::FAST_LEN));
        self.a.jcc(Cc::Ae, slow);
        if width > 1 {
            self.a.test_ri(false, R::Rcx, width - 1);
            self.a.jcc(Cc::Ne, slow);
        }
        let (lo, span) = if store {
            (L::WG_LO, L::WG_SPAN)
        } else {
            (L::RG_LO, L::RG_SPAN)
        };
        self.a.mov_rr(false, R::Rdx, R::Rcx);
        self.a.alu_rm(Alu::Sub, false, R::Rdx, m(R::Rbp, lo));
        self.a.alu_rm(Alu::Cmp, false, R::Rdx, m(R::Rbp, span));
        self.a.jcc(Cc::B, slow);
        if store {
            self.a.mov_rr(false, R::Rdx, R::Rcx);
            self.a.shift_ri(Sh::Shr, false, R::Rdx, super::CHUNK_SHIFT);
            self.a.alu8_mi(Alu::Cmp, mi(R::Rbp, R::Rdx, L::PAGES), 0);
            self.a.jcc(Cc::Ne, slow);
        }
    }

    fn fpr32_off(&self, n: usize) -> i32 {
        if self.md & mode::FR != 0 || n & 1 == 0 {
            L::FPR + 8 * n as i32
        } else {
            L::FPR + 8 * (n & !1) as i32 + 4
        }
    }

    fn fpr64_off(&self, n: usize) -> i32 {
        if self.md & mode::FR != 0 {
            L::FPR + 8 * n as i32
        } else {
            L::FPR + 8 * (n & !1) as i32
        }
    }

    fn load(&mut self, ins: &Ins, op: u32, cost: u64) {
        let w = ins.w;
        let width = match op {
            0x20 | 0x24 => 1,
            0x21 | 0x25 => 2,
            0x23 | 0x27 | 0x31 => 4,
            _ => 8,
        };
        let base = self.src(rs_(w));
        let slow = self.slow_label();
        self.ram_addr(base, simm(w), width, false, slow);
        let at = mi(R::R15, R::Rcx, 0);
        match op {
            0x20 => self.a.movsx8_rm(R::Rax, at),
            0x24 => self.a.movzx8_rm(R::Rax, at),
            0x21 | 0x25 => {
                self.a.movzx16_rm(R::Rax, at);
                self.a.swap16(R::Rax);
                if op == 0x21 {
                    self.a.movsx16_rr(R::Rax, R::Rax);
                } else {
                    self.a.movzx16_rr(R::Rax, R::Rax);
                }
            }
            0x23 => {
                self.a.mov_rm(false, R::Rax, at);
                self.a.bswap(false, R::Rax);
                self.a.movsxd(R::Rax, R::Rax);
            }
            0x27 | 0x31 => {
                self.a.mov_rm(false, R::Rax, at);
                self.a.bswap(false, R::Rax);
            }
            _ => {
                self.a.mov_rm(true, R::Rax, at);
                self.a.bswap(true, R::Rax);
            }
        }
        let writes = match op {
            0x31 => {
                let o = self.fpr32_off(rt_(w));
                self.a.mov_mr(false, m(R::Rbx, o), R::Rax);
                0
            }
            0x35 => {
                let o = self.fpr64_off(rt_(w));
                self.a.mov_mr(true, m(R::Rbx, o), R::Rax);
                0
            }
            _ => {
                self.put(rt_(w));
                1 << rt_(w)
            }
        };
        self.slow_done(slow, ins, cost, 0, writes);
    }

    fn store(&mut self, ins: &Ins, op: u32, cost: u64) {
        let w = ins.w;
        let width = match op {
            0x28 => 1,
            0x29 => 2,
            0x2B | 0x39 => 4,
            _ => 8,
        };
        let base = self.src(rs_(w));
        let val = match op {
            0x39 | 0x3D => Op::Zero,
            _ => self.src(rt_(w)),
        };
        let slow = self.slow_label();
        self.ram_addr(base, simm(w), width, true, slow);
        let at = mi(R::R15, R::Rcx, 0);
        match op {
            0x39 => {
                let o = self.fpr32_off(rt_(w));
                self.a.mov_rm(false, R::Rax, m(R::Rbx, o));
            }
            0x3D => {
                let o = self.fpr64_off(rt_(w));
                self.a.mov_rm(true, R::Rax, m(R::Rbx, o));
            }
            0x3F => self.load64(R::Rax, val),
            _ => self.load32(R::Rax, val),
        }
        match op {
            0x28 => self.a.mov8_mr(at, R::Rax),
            0x29 => {
                self.a.swap16(R::Rax);
                self.a.mov16_mr(at, R::Rax);
            }
            0x2B | 0x39 => {
                self.a.bswap(false, R::Rax);
                self.a.mov_mr(false, at, R::Rax);
            }
            _ => {
                self.a.bswap(true, R::Rax);
                self.a.mov_mr(true, at, R::Rax);
            }
        }
        self.slow_done(slow, ins, cost, 0, 0);
    }

    // ---- integer ops -------------------------------------------------------

    /// rax = s OP t (64-bit or 32-bit), with a jump to `slow` on overflow
    /// when `trap`. Returns whether that jump was emitted.
    fn arith(&mut self, op: Alu, w64: bool, s: Op, t: Op, trap: bool, slow: Label) -> bool {
        if w64 {
            self.load64(R::Rax, s);
        } else {
            self.load32(R::Rax, s);
        }
        match t {
            Op::Zero => false,
            Op::R(h) => {
                self.a.alu_rr(op, w64, R::Rax, h);
                if trap {
                    self.a.jcc(Cc::O, slow);
                }
                trap
            }
        }
    }

    fn special(&mut self, ins: &Ins, cost: u64) -> bool {
        let w = ins.w;
        let (rs, rt, rd, sa) = (rs_(w), rt_(w), rd_(w), sa_(w));
        let ops64 = self.md & mode::OPS64 != 0;
        let f = w & 0x3F;
        let need64 = matches!(f, 0x14 | 0x16 | 0x17 | 0x1C..=0x1F | 0x2C..=0x2F | 0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F);
        if need64 && !ops64 {
            return false;
        }
        // Results that go nowhere (no trap possible): nothing to do.
        let pure_rd = matches!(
            f,
            0x00 | 0x02
                | 0x03
                | 0x04
                | 0x06
                | 0x07
                | 0x10
                | 0x12
                | 0x14
                | 0x16
                | 0x17
                | 0x21
                | 0x23..=0x27
                | 0x2A
                | 0x2B
                | 0x2D
                | 0x2F
                | 0x38
                | 0x3A..=0x3C
                | 0x3E
                | 0x3F
        );
        if pure_rd && rd == 0 {
            return true;
        }
        match f {
            0x00 | 0x02 => {
                let t = self.src(rt);
                self.load32(R::Rax, t);
                if sa != 0 {
                    self.a
                        .shift_ri(if f == 0 { Sh::Shl } else { Sh::Shr }, false, R::Rax, sa);
                }
                self.a.movsxd(R::Rax, R::Rax);
                self.put(rd);
            }
            0x03 => {
                let t = self.src(rt);
                self.load64(R::Rax, t);
                if sa != 0 {
                    self.a.shift_ri(Sh::Sar, true, R::Rax, sa);
                }
                self.a.movsxd(R::Rax, R::Rax);
                self.put(rd);
            }
            0x04 | 0x06 | 0x07 => {
                let s = self.src(rs);
                let t = self.src(rt);
                self.load32(R::Rcx, s);
                if f == 0x07 {
                    self.load64(R::Rax, t);
                    self.a.alu_ri(Alu::And, false, R::Rcx, 31);
                    self.a.shift_rcl(Sh::Sar, true, R::Rax);
                } else {
                    self.load32(R::Rax, t);
                    self.a
                        .shift_rcl(if f == 0x04 { Sh::Shl } else { Sh::Shr }, false, R::Rax);
                }
                self.a.movsxd(R::Rax, R::Rax);
                self.put(rd);
            }
            0x0F => {}
            0x10 | 0x12 => {
                let off = if f == 0x10 { L::HI } else { L::LO };
                self.a.mov_rm(true, R::Rax, m(R::Rbx, off));
                self.put(rd);
            }
            0x11 | 0x13 => {
                let off = if f == 0x11 { L::HI } else { L::LO };
                match self.src(rs) {
                    Op::Zero => self.a.mov_mi(true, m(R::Rbx, off), 0),
                    Op::R(h) => self.a.mov_mr(true, m(R::Rbx, off), h),
                }
            }
            0x14 | 0x16 | 0x17 => {
                let s = self.src(rs);
                let t = self.src(rt);
                self.load32(R::Rcx, s);
                self.load64(R::Rax, t);
                let k = match f {
                    0x14 => Sh::Shl,
                    0x16 => Sh::Shr,
                    _ => Sh::Sar,
                };
                self.a.shift_rcl(k, true, R::Rax);
                self.put(rd);
            }
            0x18 | 0x19 => {
                let s = self.src(rs);
                let t = self.src(rt);
                self.load32(R::Rax, s);
                self.load32(R::Rcx, t);
                if f == 0x18 {
                    self.a.movsxd(R::Rax, R::Rax);
                    self.a.movsxd(R::Rcx, R::Rcx);
                }
                self.a.imul_rr(true, R::Rax, R::Rcx);
                self.a.movsxd(R::Rcx, R::Rax);
                self.a.mov_mr(true, m(R::Rbx, L::LO), R::Rcx);
                self.a.shift_ri(Sh::Shr, true, R::Rax, 32);
                self.a.movsxd(R::Rax, R::Rax);
                self.a.mov_mr(true, m(R::Rbx, L::HI), R::Rax);
            }
            0x1A | 0x1B => {
                let s = self.src(rs);
                let t = self.src(rt);
                let zero = self.a.label();
                let done = self.a.label();
                self.load32(R::Rax, s);
                self.load32(R::Rcx, t);
                if f == 0x1A {
                    self.a.movsxd(R::Rax, R::Rax);
                    self.a.movsxd(R::Rcx, R::Rcx);
                }
                self.a.test_rr(true, R::Rcx, R::Rcx);
                self.a.jcc(Cc::E, zero);
                if f == 0x1A {
                    // 64-bit division of 32-bit values cannot overflow.
                    self.a.cqo(true);
                    self.a.f7(7, true, R::Rcx);
                } else {
                    self.a.mov_ri(R::Rdx, 0);
                    self.a.f7(6, false, R::Rcx);
                }
                self.a.movsxd(R::Rax, R::Rax);
                self.a.movsxd(R::Rdx, R::Rdx);
                self.a.mov_mr(true, m(R::Rbx, L::LO), R::Rax);
                self.a.mov_mr(true, m(R::Rbx, L::HI), R::Rdx);
                self.a.jmp(done);
                self.a.bind(zero);
                // Divide by zero: LO = -1 (1 for a negative signed
                // dividend), HI = the dividend.
                self.a.movsxd(R::Rdx, R::Rax);
                self.a.mov_mr(true, m(R::Rbx, L::HI), R::Rdx);
                if f == 0x1A {
                    self.a.mov_rr(true, R::Rcx, R::Rdx);
                    self.a.shift_ri(Sh::Sar, true, R::Rcx, 63);
                    self.a.lea(
                        true,
                        R::Rcx,
                        Mem {
                            base: R::Rcx,
                            index: Some((R::Rcx, 1)),
                            disp: 1,
                        },
                    );
                    self.a.neg(true, R::Rcx);
                } else {
                    self.a.mov_ri(R::Rcx, u64::MAX);
                }
                self.a.mov_mr(true, m(R::Rbx, L::LO), R::Rcx);
                self.a.bind(done);
            }
            0x1C | 0x1D => {
                let s = self.src(rs);
                let t = self.src(rt);
                self.load64(R::Rax, s);
                self.load64(R::Rcx, t);
                self.a.f7(if f == 0x1C { 5 } else { 4 }, true, R::Rcx);
                self.a.mov_mr(true, m(R::Rbx, L::LO), R::Rax);
                self.a.mov_mr(true, m(R::Rbx, L::HI), R::Rdx);
            }
            0x1E | 0x1F => {
                let s = self.src(rs);
                let t = self.src(rt);
                let zero = self.a.label();
                let done = self.a.label();
                let store = self.a.label();
                self.load64(R::Rax, s);
                self.load64(R::Rcx, t);
                self.a.test_rr(true, R::Rcx, R::Rcx);
                self.a.jcc(Cc::E, zero);
                if f == 0x1E {
                    let normal = self.a.label();
                    self.a.alu_ri(Alu::Cmp, true, R::Rcx, -1);
                    self.a.jcc(Cc::Ne, normal);
                    // n / -1 = -n (wrapping), remainder 0: no #DE.
                    self.a.neg(true, R::Rax);
                    self.a.mov_ri(R::Rdx, 0);
                    self.a.jmp(store);
                    self.a.bind(normal);
                    self.a.cqo(true);
                    self.a.f7(7, true, R::Rcx);
                } else {
                    self.a.mov_ri(R::Rdx, 0);
                    self.a.f7(6, true, R::Rcx);
                }
                self.a.bind(store);
                self.a.mov_mr(true, m(R::Rbx, L::LO), R::Rax);
                self.a.mov_mr(true, m(R::Rbx, L::HI), R::Rdx);
                self.a.jmp(done);
                self.a.bind(zero);
                self.a.mov_mr(true, m(R::Rbx, L::HI), R::Rax);
                if f == 0x1E {
                    self.a.mov_rr(true, R::Rcx, R::Rax);
                    self.a.shift_ri(Sh::Sar, true, R::Rcx, 63);
                    self.a.lea(
                        true,
                        R::Rcx,
                        Mem {
                            base: R::Rcx,
                            index: Some((R::Rcx, 1)),
                            disp: 1,
                        },
                    );
                    self.a.neg(true, R::Rcx);
                } else {
                    self.a.mov_ri(R::Rcx, u64::MAX);
                }
                self.a.mov_mr(true, m(R::Rbx, L::LO), R::Rcx);
                self.a.bind(done);
            }
            0x20..=0x23 | 0x2C..=0x2F => {
                let s = self.src(rs);
                let t = self.src(rt);
                let w64 = f >= 0x2C;
                let op = if f & 2 == 0 { Alu::Add } else { Alu::Sub };
                let slow = self.slow_label();
                let trapped = self.arith(op, w64, s, t, f & 1 == 0, slow);
                if !w64 {
                    self.a.movsxd(R::Rax, R::Rax);
                }
                self.put(rd);
                if trapped {
                    self.slow_done(slow, ins, cost, 0, 1 << rd);
                }
            }
            0x24..=0x27 => {
                let s = self.src(rs);
                let t = self.src(rt);
                let op = match f {
                    0x24 => Alu::And,
                    0x26 => Alu::Xor,
                    _ => Alu::Or,
                };
                self.load64(R::Rax, s);
                match t {
                    Op::R(h) => self.a.alu_rr(op, true, R::Rax, h),
                    Op::Zero => {
                        if op == Alu::And {
                            self.a.mov_ri(R::Rax, 0);
                        }
                    }
                }
                if f == 0x27 {
                    self.a.not(true, R::Rax);
                }
                self.put(rd);
            }
            0x2A | 0x2B => {
                let s = self.src(rs);
                let t = self.src(rt);
                self.load64(R::Rcx, s);
                self.a.mov_ri(R::Rax, 0);
                match t {
                    Op::R(h) => self.a.alu_rr(Alu::Cmp, true, R::Rcx, h),
                    Op::Zero => self.a.alu_ri(Alu::Cmp, true, R::Rcx, 0),
                }
                self.a.setcc(if f == 0x2A { Cc::L } else { Cc::B }, R::Rax);
                self.put(rd);
            }
            0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F => {
                let t = self.src(rt);
                self.load64(R::Rax, t);
                let n = if f >= 0x3C { sa + 32 } else { sa };
                let k = match f & 3 {
                    0 => Sh::Shl,
                    2 => Sh::Shr,
                    _ => Sh::Sar,
                };
                if n != 0 {
                    self.a.shift_ri(k, true, R::Rax, n);
                }
                self.put(rd);
            }
            _ => return false,
        }
        true
    }

    /// Opcode-level instructions done inline; false = interpret.
    fn native(&mut self, ins: &Ins, cost: u64) -> bool {
        let w = ins.w;
        let op = w >> 26;
        let (rs, rt) = (rs_(w), rt_(w));
        let ops64 = self.md & mode::OPS64 != 0;
        let cu1 = self.md & mode::CU1 != 0;
        match op {
            0x00 => return self.special(ins, cost),
            0x08 | 0x09 | 0x18 | 0x19 => {
                let wide = op >= 0x18;
                if wide && !ops64 {
                    return false;
                }
                let trap = op & 1 == 0;
                if rt == 0 && !trap {
                    return true;
                }
                let s = self.src(rs);
                if wide {
                    self.load64(R::Rax, s);
                } else {
                    self.load32(R::Rax, s);
                }
                let imm = simm(w) as i32;
                let slow = self.slow_label();
                let mut trapped = false;
                if imm != 0 {
                    self.a.alu_ri(Alu::Add, wide, R::Rax, imm);
                    if trap {
                        self.a.jcc(Cc::O, slow);
                        trapped = true;
                    }
                }
                if !wide {
                    self.a.movsxd(R::Rax, R::Rax);
                }
                self.put(rt);
                if trapped {
                    self.slow_done(slow, ins, cost, 0, 1 << rt);
                }
            }
            0x0A | 0x0B => {
                if rt == 0 {
                    return true;
                }
                let s = self.src(rs);
                self.load64(R::Rcx, s);
                self.a.mov_ri(R::Rax, 0);
                self.a.alu_ri(Alu::Cmp, true, R::Rcx, simm(w) as i32);
                self.a.setcc(if op == 0x0A { Cc::L } else { Cc::B }, R::Rax);
                self.put(rt);
            }
            0x0C..=0x0E => {
                if rt == 0 {
                    return true;
                }
                let s = self.src(rs);
                self.load64(R::Rax, s);
                let imm = (w & 0xFFFF) as i32;
                let k = match op {
                    0x0C => Alu::And,
                    0x0D => Alu::Or,
                    _ => Alu::Xor,
                };
                if imm != 0 || k == Alu::And {
                    self.a.alu_ri(k, true, R::Rax, imm);
                }
                self.put(rt);
            }
            0x0F => {
                if rt != 0 {
                    self.a.mov_ri(R::Rax, (w << 16) as i32 as i64 as u64);
                    self.put(rt);
                }
            }
            0x11 if cu1 => match rs {
                0x00 | 0x01 => {
                    let fs = rd_(w);
                    if rt == 0 {
                        return true;
                    }
                    if rs == 0 {
                        let o = self.fpr32_off(fs);
                        self.a.movsxd_rm(R::Rax, m(R::Rbx, o));
                    } else {
                        let o = self.fpr64_off(fs);
                        self.a.mov_rm(true, R::Rax, m(R::Rbx, o));
                    }
                    self.put(rt);
                }
                0x02 => {
                    if rt == 0 {
                        return true;
                    }
                    match rd_(w) {
                        31 => self.a.movsxd_rm(R::Rax, m(R::Rbx, L::FCR31)),
                        0 => self.a.mov_ri(R::Rax, crate::fpu::FCR0 as u64),
                        _ => self.a.mov_ri(R::Rax, 0),
                    }
                    self.put(rt);
                }
                0x04 | 0x05 => {
                    let fs = rd_(w);
                    let t = self.src(rt);
                    if rs == 0x04 {
                        let o = self.fpr32_off(fs);
                        self.load32(R::Rax, t);
                        self.a.mov_mr(false, m(R::Rbx, o), R::Rax);
                    } else {
                        let o = self.fpr64_off(fs);
                        self.load64(R::Rax, t);
                        self.a.mov_mr(true, m(R::Rbx, o), R::Rax);
                    }
                }
                0x06 => {
                    if rd_(w) != 31 {
                        return true;
                    }
                    // FCR31 = v; a cause bit that is enabled (or E) traps
                    // right away: leave that to the interpreter.
                    let t = self.src(rt);
                    let slow = self.slow_label();
                    self.load32(R::Rax, t);
                    self.a.alu_ri(Alu::And, false, R::Rax, 0x0183_FFFF);
                    // (cause >> 5) & (enables | E-always), bits 7..12.
                    self.a.mov_rr(false, R::Rcx, R::Rax);
                    self.a.shift_ri(Sh::Shr, false, R::Rcx, 5);
                    self.a.mov_rr(false, R::Rdx, R::Rax);
                    self.a.alu_ri(Alu::Or, false, R::Rdx, 1 << 12);
                    self.a.alu_rr(Alu::And, false, R::Rcx, R::Rdx);
                    self.a.test_ri(false, R::Rcx, 0x3F << 7);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_mr(false, m(R::Rbx, L::FCR31), R::Rax);
                    self.slow_done(slow, ins, cost, 0, 0);
                }
                0x10 | 0x11 | 0x14 | 0x15 => match fp_extra(w) {
                    Some(x) => self.fp_fast(ins, cost, x),
                    None => self.fpu_call(ins),
                },
                _ => return false,
            },
            0x2F if self.fast => {
                // CACHE: only timing here (no cache contents); hit
                // operations translate, which cannot fault in KSEG0/1.
                if rt as u32 >> 2 >= 4 {
                    let base = self.src(rs);
                    let slow = self.slow_label();
                    match base {
                        Op::Zero => self.a.mov_ri(R::Rax, simm(w) as u32 as u64),
                        Op::R(h) => self.a.lea(false, R::Rax, m(h, simm(w) as i32)),
                    }
                    self.a.shift_ri(Sh::Shr, false, R::Rax, 30);
                    self.a.alu_ri(Alu::Cmp, false, R::Rax, 2);
                    self.a.jcc(Cc::Ne, slow);
                    self.slow_done(slow, ins, cost, cost - 1, 0);
                }
            }
            0x20 | 0x21 | 0x23 | 0x24 | 0x25 | 0x27 if self.fast => self.load(ins, op, cost),
            0x37 if self.fast && ops64 => self.load(ins, op, cost),
            0x31 | 0x35 if self.fast && cu1 => self.load(ins, op, cost),
            0x28 | 0x29 | 0x2B if self.fast => self.store(ins, op, cost),
            0x3F if self.fast && ops64 => self.store(ins, op, cost),
            0x39 | 0x3D if self.fast && cu1 => self.store(ins, op, cost),
            _ => return false,
        }
        true
    }

    fn cost_of(&self, w: u32) -> u64 {
        // Fixed multiply/divide stalls of the inline forms, the most an
        // inline FPU operation can take (zero operands give some back)
        // and the CACHE burst. The helper adds them itself when it runs
        // an instruction.
        match w >> 26 {
            0 => {
                let ops64 = self.md & mode::OPS64 != 0;
                match w & 0x3F {
                    0x18 | 0x19 => 1 + 3,
                    0x1A | 0x1B => 1 + 35,
                    0x1C | 0x1D if ops64 => 1 + 6,
                    0x1E | 0x1F if ops64 => 1 + 67,
                    _ => 1,
                }
            }
            0x11 if self.md & mode::CU1 != 0 && matches!(rs_(w), 0x10 | 0x11 | 0x14 | 0x15) => {
                1 + fp_extra(w).unwrap_or(0)
            }
            0x2F if self.fast => 1 + (rt_(w) & 3 != 0) as u64,
            _ => 1,
        }
    }

    fn one(&mut self, ins: &Ins) {
        self.al.locked = 0;
        let cost = self.cost_of(ins.w);
        if !self.native(ins, cost) {
            debug_assert_eq!(cost, 1);
            self.fallback(ins, false);
        }
        self.done.0 += cost;
        self.done.1 += 1;
    }

    // ---- COP1 inline -----------------------------------------------------

    /// Jump to `slow` unless the operand at `off` is zero or normal
    /// (no denormal, infinity or NaN). Uses rdx.
    fn fp_check(&mut self, dbl: bool, off: i32, slow: Label) {
        let ok = self.a.label();
        self.a.mov_rm(dbl, R::Rdx, m(R::Rbx, off));
        self.a.shift_ri(Sh::Shl, dbl, R::Rdx, 1);
        self.a.jcc(Cc::E, ok);
        self.a
            .shift_ri(Sh::Shr, dbl, R::Rdx, if dbl { 53 } else { 24 });
        self.a.alu_ri(Alu::Sub, false, R::Rdx, 1);
        self.a
            .alu_ri(Alu::Cmp, false, R::Rdx, if dbl { 0x7FD } else { 0xFD });
        self.a.jcc(Cc::A, slow);
        self.a.bind(ok);
    }

    /// Same for the value in xmm0 (an operation's result), also
    /// excluding the smallest normal exponent: the soft-float decides
    /// tininess before rounding, the host after.
    fn fp_check_x0(&mut self, dbl: bool, slow: Label) {
        let ok = self.a.label();
        self.a.movd_rx(dbl, R::Rdx, 0);
        self.a.shift_ri(Sh::Shl, dbl, R::Rdx, 1);
        self.a.jcc(Cc::E, ok);
        self.a
            .shift_ri(Sh::Shr, dbl, R::Rdx, if dbl { 53 } else { 24 });
        self.a.alu_ri(Alu::Sub, false, R::Rdx, 2);
        self.a
            .alu_ri(Alu::Cmp, false, R::Rdx, if dbl { 0x7FC } else { 0xFC });
        self.a.jcc(Cc::A, slow);
        self.a.bind(ok);
    }

    /// The flags of the host operation just done (MXCSR into ecx): any
    /// but inexact, or inexact with its trap enabled, goes slow.
    fn fp_flags_check(&mut self, slow: Label) {
        let exact = self.a.label();
        self.a.stmxcsr(m(R::Rbp, L::MXCSR_OUT));
        self.a.mov_rm(false, R::Rcx, m(R::Rbp, L::MXCSR_OUT));
        self.a.test_ri(false, R::Rcx, 0x1F);
        self.a.jcc(Cc::Ne, slow);
        self.a.test_ri(false, R::Rcx, 0x20);
        self.a.jcc(Cc::E, exact);
        self.a.test_mi(m(R::Rbx, L::FCR31), 0x80);
        self.a.jcc(Cc::Ne, slow);
        self.a.bind(exact);
    }

    /// FCR31: cause = I when the host flagged inexact (ecx bit 5, with
    /// `inexact`), else none; the I flag accumulates.
    fn fp_commit_cause(&mut self, inexact: bool) {
        self.a.mov_rm(false, R::Rax, m(R::Rbx, L::FCR31));
        self.a.alu_ri(Alu::And, false, R::Rax, !(0x3F << 12));
        if inexact {
            self.a.alu_ri(Alu::And, false, R::Rcx, 0x20);
            self.a.shift_ri(Sh::Shr, false, R::Rcx, 5);
            self.a.mov_rr(false, R::Rdx, R::Rcx);
            self.a.shift_ri(Sh::Shl, false, R::Rcx, 12);
            self.a.shift_ri(Sh::Shl, false, R::Rdx, 2);
            self.a.alu_rr(Alu::Or, false, R::Rax, R::Rcx);
            self.a.alu_rr(Alu::Or, false, R::Rax, R::Rdx);
        }
        self.a.mov_mr(false, m(R::Rbx, L::FCR31), R::Rax);
    }

    /// Give back the latency of a multiply/divide/sqrt with a zero
    /// operand (it finishes at once).
    fn fp_trivial_refund(&mut self, dbl: bool, offs: &[i32], extra: u64) {
        if extra == 0 {
            return;
        }
        let refund = self.a.label();
        let done = self.a.label();
        for &o in offs {
            self.a.mov_rm(dbl, R::Rdx, m(R::Rbx, o));
            self.a.shift_ri(Sh::Shl, dbl, R::Rdx, 1);
            self.a.jcc(Cc::E, refund);
        }
        self.a.jmp(done);
        self.a.bind(refund);
        self.a
            .alu_mi(Alu::Sub, true, m(R::Rbx, L::CYCLES), extra as i32);
        self.a.bind(done);
    }

    /// COP1 S/D/W operations on the host's SSE unit, when the result is
    /// provably the soft-float one: round-to-nearest (or an explicit
    /// truncation), zero or normal operands and results, no flag but
    /// inexact. Anything else runs the interpreter. Results are stored
    /// only after the last way out.
    fn fp_fast(&mut self, ins: &Ins, cost: u64, extra: u64) {
        let w = ins.w;
        let fmt = (w >> 21) & 31;
        let f = w & 0x3F;
        let (ft, fs, fd) = (rt_(w), rd_(w), ((w >> 6) & 31) as usize);
        let dbl = fmt == 0x11;
        let off = |c: &Self, n: usize, d: bool| if d { c.fpr64_off(n) } else { c.fpr32_off(n) };
        let slow = self.slow_label();
        let (os, ot, od) = (off(self, fs, dbl), off(self, ft, dbl), off(self, fd, dbl));
        match (fmt, f) {
            (0x10 | 0x11, 0x00..=0x04) => {
                self.a.test_mi(m(R::Rbx, L::FCR31), 3);
                self.a.jcc(Cc::Ne, slow);
                self.fp_check(dbl, os, slow);
                if f != 0x04 {
                    self.fp_check(dbl, ot, slow);
                }
                self.a.ldmxcsr(m(R::Rbp, L::MXCSR));
                if f == 0x04 {
                    self.a.arith_xm(dbl, 0x51, 0, m(R::Rbx, os));
                } else {
                    self.a.movs_xm(dbl, 0, m(R::Rbx, os));
                    let opc = [0x58, 0x5C, 0x59, 0x5E][f as usize];
                    self.a.arith_xm(dbl, opc, 0, m(R::Rbx, ot));
                }
                self.fp_flags_check(slow);
                self.fp_check_x0(dbl, slow);
                if f >= 0x02 {
                    let ops = if f == 0x04 { vec![os] } else { vec![os, ot] };
                    self.fp_trivial_refund(dbl, &ops, extra);
                }
                self.fp_commit_cause(true);
                self.a.movs_mx(dbl, m(R::Rbx, od), 0);
            }
            (0x10 | 0x11, 0x05 | 0x07) => {
                self.fp_check(dbl, os, slow);
                self.a.mov_rm(dbl, R::Rax, m(R::Rbx, os));
                let bit = if dbl { 63 } else { 31 };
                self.a.mov_ri(R::Rcx, 1u64 << bit);
                if f == 0x05 {
                    self.a.not(dbl, R::Rcx);
                    self.a.alu_rr(Alu::And, dbl, R::Rax, R::Rcx);
                } else {
                    self.a.alu_rr(Alu::Xor, dbl, R::Rax, R::Rcx);
                }
                self.a.mov_mr(dbl, m(R::Rbx, od), R::Rax);
                self.fp_commit_cause(false);
            }
            (0x10 | 0x11, 0x06) => {
                self.a.mov_rm(dbl, R::Rax, m(R::Rbx, os));
                self.a.mov_mr(dbl, m(R::Rbx, od), R::Rax);
            }
            (0x10, 0x21) => {
                // CVT.D.S: exact.
                self.fp_check(false, os, slow);
                self.a.arith_xm(false, 0x5A, 0, m(R::Rbx, os));
                let od = self.fpr64_off(fd);
                self.a.movs_mx(true, m(R::Rbx, od), 0);
                self.fp_commit_cause(false);
            }
            (0x11, 0x20) => {
                // CVT.S.D: rounds.
                self.a.test_mi(m(R::Rbx, L::FCR31), 3);
                self.a.jcc(Cc::Ne, slow);
                self.fp_check(true, os, slow);
                self.a.ldmxcsr(m(R::Rbp, L::MXCSR));
                self.a.arith_xm(true, 0x5A, 0, m(R::Rbx, os));
                self.fp_flags_check(slow);
                self.fp_check_x0(false, slow);
                self.fp_commit_cause(true);
                let od = self.fpr32_off(fd);
                self.a.movs_mx(false, m(R::Rbx, od), 0);
            }
            (0x10 | 0x11, 0x0C | 0x0D | 0x24) => {
                // ROUND.W / TRUNC.W / CVT.W (FCR31 nearest or toward
                // zero): to a 32-bit integer.
                self.fp_check(dbl, os, slow);
                let near = self.a.label();
                let conv = self.a.label();
                if f == 0x24 {
                    self.a.mov_rm(false, R::Rax, m(R::Rbx, L::FCR31));
                    self.a.alu_ri(Alu::And, false, R::Rax, 3);
                    self.a.jcc(Cc::E, near);
                    self.a.alu_ri(Alu::Cmp, false, R::Rax, 1);
                    self.a.jcc(Cc::Ne, slow);
                }
                self.a.movs_xm(dbl, 0, m(R::Rbx, os));
                self.a.ldmxcsr(m(R::Rbp, L::MXCSR));
                if f != 0x0C {
                    // Toward zero (TRUNC, or CVT under mode 1).
                    self.a.cvt_x_int(dbl, false, true, R::Rax, 0);
                    if f == 0x24 {
                        self.a.jmp(conv);
                    }
                }
                if f != 0x0D {
                    self.a.bind(near);
                    if f == 0x24 {
                        self.a.movs_xm(dbl, 0, m(R::Rbx, os));
                        self.a.ldmxcsr(m(R::Rbp, L::MXCSR));
                    }
                    self.a.cvt_x_int(dbl, false, false, R::Rax, 0);
                }
                self.a.bind(conv);
                // eax survives the flag check.
                self.fp_flags_check(slow);
                let od = self.fpr32_off(fd);
                self.a.mov_mr(false, m(R::Rbx, od), R::Rax);
                self.fp_commit_cause(true);
            }
            (0x14, 0x20 | 0x21) => {
                // CVT.S.W / CVT.D.W.
                let os = self.fpr32_off(fs);
                let to_d = f == 0x21;
                if !to_d {
                    self.a.test_mi(m(R::Rbx, L::FCR31), 3);
                    self.a.jcc(Cc::Ne, slow);
                }
                self.a.ldmxcsr(m(R::Rbp, L::MXCSR));
                self.a.cvt_int_x(to_d, false, 0, m(R::Rbx, os));
                self.fp_flags_check(slow);
                // A zero source converts without occupying the unit.
                let done = self.a.label();
                self.a.alu_mi(Alu::Cmp, false, m(R::Rbx, os), 0);
                self.a.jcc(Cc::Ne, done);
                self.a
                    .alu_mi(Alu::Sub, true, m(R::Rbx, L::CYCLES), extra as i32);
                self.a.bind(done);
                self.fp_commit_cause(true);
                let od = if to_d {
                    self.fpr64_off(fd)
                } else {
                    self.fpr32_off(fd)
                };
                self.a.movs_mx(to_d, m(R::Rbx, od), 0);
            }
            (0x10 | 0x11, 0x30..=0x3F) => {
                // C.cond: ordered operands raise nothing.
                self.fp_check(dbl, os, slow);
                self.fp_check(dbl, ot, slow);
                self.a.movs_xm(dbl, 0, m(R::Rbx, os));
                self.a.mov_ri(R::Rcx, 0);
                self.a.ucomi_xm(dbl, 0, m(R::Rbx, ot));
                match f & 6 {
                    0 => {}
                    2 => self.a.setcc(Cc::E, R::Rcx),
                    4 => self.a.setcc(Cc::B, R::Rcx),
                    _ => self.a.setcc(Cc::Be, R::Rcx),
                }
                self.a.shift_ri(Sh::Shl, false, R::Rcx, 23);
                self.a.mov_rm(false, R::Rax, m(R::Rbx, L::FCR31));
                self.a
                    .alu_ri(Alu::And, false, R::Rax, !((0x3F << 12) | (1 << 23)));
                self.a.alu_rr(Alu::Or, false, R::Rax, R::Rcx);
                self.a.mov_mr(false, m(R::Rbx, L::FCR31), R::Rax);
            }
            _ => unreachable!("fp_extra and fp_fast disagree"),
        }
        self.slow_done(slow, ins, cost, extra, 0);
    }

    // ---- branches --------------------------------------------------------

    /// Emit the comparison: Ok(cc) = taken when cc holds, Err(taken) =
    /// a constant outcome.
    fn cond(&mut self, b: &Br) -> Result<Cc, bool> {
        let s = self.src(b.rs);
        match b.kind {
            BrKind::Beq | BrKind::Bne => {
                let t = self.src(b.rt);
                let eq = b.kind == BrKind::Beq;
                match (s, t) {
                    (Op::Zero, Op::Zero) => return Err(eq),
                    (Op::R(a), Op::R(c)) if a == c => return Err(eq),
                    (Op::R(a), Op::Zero) | (Op::Zero, Op::R(a)) => self.a.test_rr(true, a, a),
                    (Op::R(a), Op::R(c)) => self.a.alu_rr(Alu::Cmp, true, a, c),
                }
                Ok(if eq { Cc::E } else { Cc::Ne })
            }
            BrKind::Blez | BrKind::Bgtz | BrKind::Bltz | BrKind::Bgez => {
                let Op::R(a) = s else {
                    return Err(matches!(b.kind, BrKind::Blez | BrKind::Bgez));
                };
                self.a.test_rr(true, a, a);
                Ok(match b.kind {
                    BrKind::Blez => Cc::Le,
                    BrKind::Bgtz => Cc::G,
                    BrKind::Bltz => Cc::L,
                    _ => Cc::Ge,
                })
            }
            BrKind::Bc1f | BrKind::Bc1t => {
                self.a.test_mi(m(R::Rbx, L::FCR31), 1 << 23);
                Ok(if b.kind == BrKind::Bc1f {
                    Cc::E
                } else {
                    Cc::Ne
                })
            }
            BrKind::Jump(_) | BrKind::Jr => Err(true),
        }
    }

    fn link(&mut self, b: &Br, bva: u64) {
        if let Some(r) = b.link {
            if r != 0 {
                self.a.mov_ri(R::Rax, bva.wrapping_add(8));
                self.put(r);
            }
        }
    }

    /// JR / JALR: the target is read before the delay slot runs.
    fn branch_reg(&mut self, b: Br, bva: u64, ds_w: u32) {
        self.al.locked = 0;
        let s = self.src(b.rs);
        self.load64(R::Rax, s);
        self.a.mov_mr(true, m(R::Rbp, L::JTARGET), R::Rax);
        self.link(&b, bva);
        self.done.0 += 1;
        self.done.1 += 1;
        self.one(&Ins {
            w: ds_w,
            va: bva.wrapping_add(4),
            ds: true,
            next: NextPc::Jt,
        });
        self.flush_to(self.done);
        self.indirect_exit();
    }

    fn branch_static(&mut self, b: Br, bva: u64, target: u64, ds_w: u32) {
        self.al.locked = 0;
        let dva = bva.wrapping_add(4);
        let fall = bva.wrapping_add(8);
        let land_taken = self.is_land(dva, target);
        if !b.likely && ds_w == 0 && b.link.is_none() {
            // Nothing runs between the decision and the jump: account
            // first so the flags survive to the jcc.
            self.done.0 += 2;
            self.done.1 += 2;
            self.flush_to(self.done);
            match self.cond(&b) {
                Err(t) => self.chain(if t { target } else { fall }, t && land_taken),
                Ok(cc) => {
                    let taken = self.a.label();
                    self.a.jcc(cc, taken);
                    self.chain(fall, false);
                    self.a.bind(taken);
                    self.chain(target, land_taken);
                }
            }
            return;
        }
        let c = self.cond(&b);
        let ds = |next| Ins {
            w: ds_w,
            va: dva,
            ds: true,
            next,
        };
        match c {
            Err(true) => {
                self.link(&b, bva);
                self.done.0 += 1;
                self.done.1 += 1;
                self.one(&ds(NextPc::Static(target)));
                self.flush_to(self.done);
                self.chain(target, land_taken);
            }
            Err(false) => {
                self.link(&b, bva);
                self.done.0 += 1;
                self.done.1 += 1;
                if !b.likely {
                    self.one(&ds(NextPc::Static(fall)));
                }
                self.flush_to(self.done);
                self.chain(fall, false);
            }
            Ok(cc) if b.likely => {
                let skip = self.a.label();
                if b.link.is_some() {
                    // The link register is written either way; keep the
                    // decision across that write.
                    self.a.setcc_m(cc, m(R::Rbp, L::COND));
                    self.link(&b, bva);
                    self.a.alu8_mi(Alu::Cmp, m(R::Rbp, L::COND), 0);
                    self.a.jcc(Cc::E, skip);
                } else {
                    self.a.jcc(inv(cc), skip);
                }
                self.done.0 += 1;
                self.done.1 += 1;
                self.stubs.push(Stub::Skip {
                    at: skip,
                    through: self.done,
                    flushed: self.flushed,
                    target: fall,
                });
                self.one(&ds(NextPc::Static(target)));
                self.flush_to(self.done);
                self.chain(target, land_taken);
            }
            Ok(cc) => {
                let taken = self.a.label();
                self.a.setcc_m(cc, m(R::Rbp, L::COND));
                self.link(&b, bva);
                self.done.0 += 1;
                self.done.1 += 1;
                self.one(&ds(NextPc::Cond {
                    taken: target,
                    fall,
                }));
                self.flush_to(self.done);
                self.a.alu8_mi(Alu::Cmp, m(R::Rbp, L::COND), 0);
                self.a.jcc(Cc::Ne, taken);
                self.chain(fall, false);
                self.a.bind(taken);
                self.chain(target, land_taken);
            }
        }
    }

    /// Leave through the target in `ctx.jtarget`: straight into its
    /// block when the jump table knows it.
    fn indirect_exit(&mut self) {
        let miss = self.a.label();
        self.a.mov_rm(true, R::Rax, m(R::Rbp, L::JTARGET));
        self.a.mov_mr(true, m(R::Rbx, L::PC), R::Rax);
        self.a.mov_rr(false, R::Rcx, R::Rax);
        self.a.shift_ri(Sh::Shr, false, R::Rcx, 2);
        self.a
            .alu_ri(Alu::And, false, R::Rcx, (super::TABLE_SIZE - 1) as i32);
        self.a.shift_ri(Sh::Shl, false, R::Rcx, 4);
        self.a.alu_rm(Alu::Add, true, R::Rcx, m(R::Rbp, L::TABLE));
        self.a.alu_rm(Alu::Cmp, true, R::Rax, m(R::Rcx, 0));
        self.a.jcc(Cc::Ne, miss);
        self.a.jmp_m(m(R::Rcx, 8));
        self.a.bind(miss);
        self.exit(R_NORMAL);
    }

    // ---- stubs -----------------------------------------------------------

    fn emit_stubs(&mut self) {
        while let Some(s) = self.stubs.pop() {
            match s {
                Stub::Slow {
                    at,
                    join,
                    reload,
                    desc,
                } => {
                    self.a.bind(at);
                    self.call_helper(desc);
                    for &(r, h) in &reload {
                        self.a.mov_rm(true, h, gpr(r as usize));
                    }
                    self.a.jmp(join);
                }
                Stub::Link { at, target, site } => {
                    self.a.bind(at);
                    let stub_pos = self.a.pos();
                    Self::set_pc_static(&mut self.a, target);
                    // mov dword [rbp+EXIT_SITE], imm32 (patched on placement)
                    self.a.mov_mi(false, m(R::Rbp, L::EXIT_SITE), 0);
                    let imm = self.a.pos() - 4;
                    self.exit(R_NORMAL);
                    self.site_out[site].stub = stub_pos;
                    self.site_out[site].imm = imm;
                }
                Stub::Yield { at, target } => {
                    self.a.bind(at);
                    Self::set_pc_static(&mut self.a, target);
                    self.exit(R_LOOP);
                }
                Stub::Skip {
                    at,
                    through,
                    flushed,
                    target,
                } => {
                    self.a.bind(at);
                    Self::emit_add_counts(&mut self.a, flushed, through);
                    self.chain(target, false);
                }
            }
        }
    }
}

fn inv(cc: Cc) -> Cc {
    match cc {
        Cc::E => Cc::Ne,
        Cc::Ne => Cc::E,
        Cc::L => Cc::Ge,
        Cc::Ge => Cc::L,
        Cc::Le => Cc::G,
        Cc::G => Cc::Le,
        Cc::B => Cc::Ae,
        Cc::Ae => Cc::B,
        Cc::A => Cc::Be,
        Cc::Be => Cc::A,
        Cc::S => Cc::Ns,
        Cc::Ns => Cc::S,
        Cc::O => panic!("no inverse needed"),
    }
}

/// Compile the block at `va`; `words` are the instructions from there to
/// the end of the page (at most `MAX_INSTRS + 1`). None = the first
/// instruction must be interpreted (a branch whose delay slot is another
/// branch or sits on the next page).
pub(super) fn compile(words: &[u32], va: u64, cfg: &Cfg) -> Option<Out> {
    // Form the block.
    enum Item {
        Plain(u32),
        Ender(u32),
        Branch(Br, u32, u32),
    }
    let mut items = Vec::new();
    let mut i = 0;
    let mut end_va = va;
    while i < words.len() && items.len() < cfg.max_instrs.min(MAX_INSTRS) {
        let w = words[i];
        let cur = va.wrapping_add(4 * i as u64);
        match classify(w, cur, cfg.mode) {
            Class::Plain => {
                items.push(Item::Plain(w));
                i += 1;
                end_va = cur.wrapping_add(4);
            }
            Class::Ender => {
                items.push(Item::Ender(w));
                end_va = cur.wrapping_add(4);
                break;
            }
            Class::Branch(b) => {
                let ok = i + 1 < words.len()
                    && matches!(
                        classify(words[i + 1], cur.wrapping_add(4), cfg.mode),
                        Class::Plain
                    );
                if !ok {
                    break;
                }
                items.push(Item::Branch(b, w, words[i + 1]));
                end_va = cur.wrapping_add(8);
                break;
            }
        }
    }
    if items.is_empty() {
        return None;
    }
    let mut c = Compiler {
        a: Asm::new(),
        al: Alloc {
            map: [None; 32],
            owner: [None; 16],
            used: [0; 16],
            tick: 0,
            locked: 0,
        },
        stubs: Vec::new(),
        site_out: Vec::new(),
        descs: Vec::new(),
        desc_fix: Vec::new(),
        md: cfg.mode,
        fast: cfg.mode & mode::FAST != 0,
        epilogue: cfg.epilogue,
        exit_dec: cfg.exit_dec,
        helper: cfg.helper,
        loop_span: cfg.loop_span,
        block_va: va,
        self_loop: None,
        total: 0,
        done: (0, 0),
        flushed: (0, 0),
    };
    // Static cost of the whole block (the not-taken likely path is
    // shorter: the estimate is an upper bound).
    for it in &items {
        c.total += match *it {
            Item::Plain(w) | Item::Ender(w) => c.cost_of(w),
            Item::Branch(_, _, d) => 1 + c.cost_of(d),
        };
    }
    let ninstr = items
        .iter()
        .map(|it| if matches!(it, Item::Branch(..)) { 2 } else { 1 })
        .sum::<u64>();
    // A pure self-loop (see `self_loop_back`)?
    if let Some(Item::Branch(b, w, _)) = items.last() {
        let target = match b.kind {
            BrKind::Jump(t) => Some(t),
            BrKind::Beq
            | BrKind::Bne
            | BrKind::Blez
            | BrKind::Bgtz
            | BrKind::Bltz
            | BrKind::Bgez => {
                let bva = va.wrapping_add(4 * (items.len() as u64 - 1));
                Some(bva.wrapping_add(4).wrapping_add((simm(*w) << 2) as u64))
            }
            _ => None,
        };
        let mut written = b.link.map_or(0, |r| 1u32 << r) & !1;
        let mut pure = target == Some(va);
        for it in &items {
            let ws = match *it {
                Item::Plain(x) => pure_writes(x, cfg.mode),
                Item::Branch(_, _, ds) => pure_writes(ds, cfg.mode),
                Item::Ender(_) => None,
            };
            match ws {
                Some(m) => written |= m,
                None => pure = false,
            }
        }
        if pure {
            c.self_loop = Some((c.a.label(), written));
        }
    }
    // Prologue: enter only if the block fits before the deadline. A
    // self-loop's passes start after the fresh-entry part.
    if let Some((top, _)) = c.self_loop {
        c.a.mov_mi(true, m(R::Rbp, L::IDLE_VA), 1);
        c.a.bind(top);
    }
    let late = c.a.label();
    c.a.mov_rm(true, R::Rax, m(R::Rbx, L::CYCLES));
    c.a.alu_ri(Alu::Add, true, R::Rax, c.total as i32);
    c.a.alu_rm(Alu::Cmp, true, R::Rax, m(R::Rbp, L::DEADLINE));
    c.a.jcc(Cc::A, late);

    let mut cur = va;
    let mut ended = false;
    for it in &items {
        match *it {
            Item::Plain(w) => {
                c.one(&Ins {
                    w,
                    va: cur,
                    ds: false,
                    next: NextPc::Static(cur.wrapping_add(4)),
                });
                cur = cur.wrapping_add(4);
            }
            Item::Ender(w) => {
                // The helper runs it and always leaves (pc = next).
                let ins = Ins {
                    w,
                    va: cur,
                    ds: false,
                    next: NextPc::Static(cur.wrapping_add(4)),
                };
                c.al.locked = 0;
                c.fallback(&ins, true);
                ended = true;
            }
            Item::Branch(b, w, d) => {
                match b.kind {
                    BrKind::Jr => c.branch_reg(b, cur, d),
                    BrKind::Jump(t) => c.branch_static(b, cur, t, d),
                    _ => {
                        let t = cur.wrapping_add(4).wrapping_add((simm(w) << 2) as u64);
                        c.branch_static(b, cur, t, d)
                    }
                }
                ended = true;
            }
        }
    }
    if !ended {
        c.flush_to(c.done);
        c.chain(end_va, false);
    }
    // Prologue failure: leave with the PC at the block.
    c.a.bind(late);
    Compiler::set_pc_static(&mut c.a, va);
    c.exit(R_NORMAL);
    c.emit_stubs();
    let ext = c.a.finish();
    Some(Out {
        code: c.a.buf,
        ext,
        sites: c.site_out,
        descs: c.descs,
        desc_fix: c.desc_fix,
        cost: c.total,
        ninstr,
    })
}

/// Latency the inline COP1 path charges at most (None: no inline path;
/// the interpreter runs it).
fn fp_extra(w: u32) -> Option<u64> {
    let fmt = (w >> 21) & 31;
    let f = w & 0x3F;
    match fmt {
        0x10 | 0x11 => {
            let d = fmt == 0x11;
            Some(match f {
                0x00 | 0x01 => 1,
                0x02 => {
                    if d {
                        6
                    } else {
                        3
                    }
                }
                0x03 | 0x04 => {
                    if d {
                        56
                    } else {
                        27
                    }
                }
                0x05..=0x07 => 0,
                0x0C | 0x0D | 0x24 => 3,
                0x20 if d => 0,
                0x21 if !d => 0,
                0x30..=0x3F => 0,
                _ => return None,
            })
        }
        0x14 => matches!(f, 0x20 | 0x21).then_some(3),
        _ => None,
    }
}

/// GPRs an instruction writes when it is pure for self-loop purposes:
/// register arithmetic and inline RAM loads only (no stores, HI/LO,
/// COP0/COP1 or interpreter work). None = not pure.
fn pure_writes(w: u32, md: u8) -> Option<u32> {
    let bit = |r: usize| if r == 0 { 0 } else { 1u32 << r };
    let ops64 = md & mode::OPS64 != 0;
    let fast = md & mode::FAST != 0;
    match w >> 26 {
        0x00 => match w & 0x3F {
            0x00 | 0x02 | 0x03 | 0x04 | 0x06 | 0x07 | 0x10 | 0x12 | 0x20..=0x27 | 0x2A | 0x2B => {
                Some(bit(rd_(w)))
            }
            0x0F => Some(0),
            0x14 | 0x16 | 0x17 | 0x2C..=0x2F | 0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F if ops64 => {
                Some(bit(rd_(w)))
            }
            _ => None,
        },
        0x08..=0x0F => Some(bit(rt_(w))),
        0x18 | 0x19 if ops64 => Some(bit(rt_(w))),
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 | 0x27 if fast => Some(bit(rt_(w))),
        0x37 if fast && ops64 => Some(bit(rt_(w))),
        _ => None,
    }
}
