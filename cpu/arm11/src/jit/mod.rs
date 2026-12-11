//! Recompiler: decoded blocks (`cache.rs`) become x86-64 code that runs
//! their instructions back to back and jumps straight into the next
//! block when it is compiled too.
//!
//! The results are the interpreter's, instruction for instruction:
//! - a block runs from the dispatcher (`Arm11::run`) only when it fits
//!   in the remaining budget, and a jump into the next block checks the
//!   same, so `Run::executed` and every exit point are unchanged;
//! - data processing, branches, multiplies, the common loads / stores
//!   (with a fast-memory fast path) and LDM / STM are emitted inline;
//!   everything else, and every access the fast path does not cover
//!   (unaligned, big-endian data, pages without a fast-memory entry,
//!   stores into pages holding code), calls the interpreter's own
//!   handler for that one instruction (`step`);
//! - interrupts are sampled between blocks by the dispatcher. Their
//!   inputs can only change in a bus hook, i.e. inside a helper call, so
//!   a block that called a helper (`Arm11::jit_dirty`) always returns to
//!   the dispatcher instead of jumping on;
//! - invalidation is the cache's: blocks it drops (stores into code
//!   pages, `invalidate_range` / `invalidate_all`, CP15 cache
//!   maintenance) are reported through `Cache::take_dropped`, and their
//!   link entries cleared before generated code runs again.
//!
//! Registers while generated code runs: rbx = the core, r12 = the bus,
//! r13 / r14 = the fast-memory read / write tables, r15 = the budget,
//! rbp = instructions executed since entry.
//!
//! MXCSR: the entry stub saves the host's and loads `MXCSR_NEAREST`
//! (round to nearest, every exception masked, no flush / denormals-are-
//! zero); the epilogue restores the host's. VFP arithmetic switches to
//! the FPSCR's rounding mode only around its own SSE instructions, so
//! helpers always run with the plain setting.

mod compile;
mod exec_mem;
mod x64;

use crate::cache::Inst;
use crate::{Arm11, Bus, flow};
use exec_mem::ExecMem;
use std::mem::offset_of;
use x64::{Alu, Asm, R, m};

const CODE_SIZE: usize = 64 << 20;
/// Room kept free for one block (64 instructions, worst case).
const BLOCK_ROOM: usize = 64 * 1024;
pub(crate) const LINK_BITS: u32 = 16;
pub(crate) const LINK_SIZE: usize = 1 << LINK_BITS;

#[cfg(windows)]
pub(crate) const ARGS: [R; 4] = [R::Rcx, R::Rdx, R::R8, R::R9];
#[cfg(not(windows))]
pub(crate) const ARGS: [R; 4] = [R::Rdi, R::Rsi, R::Rdx, R::Rcx];
/// Below the saved registers: the Windows home area for four arguments,
/// and 16-byte alignment at every call.
const FRAME: i32 = 40;
/// Frame slots behind the home area: the host's MXCSR, and the MXCSR
/// generated code runs with (`MXCSR_NEAREST`).
pub(crate) const HOST_MXCSR: i32 = 32;
pub(crate) const PLAIN_MXCSR: i32 = 36;
/// Round to nearest, all exceptions masked, FTZ / DAZ off.
pub(crate) const MXCSR_NEAREST: u32 = 0x1F80;
/// The MXCSR for each FPSCR.RMode (RN, RP, RM, RZ -> x86 RC 0, 2, 1, 3).
pub(crate) static GUEST_MXCSR: [u32; 4] = [0x1F80, 0x5F80, 0x3F80, 0x7F80];
const SAVED: [R; 8] = [
    R::Rbx,
    R::Rbp,
    R::Rdi,
    R::Rsi,
    R::R12,
    R::R13,
    R::R14,
    R::R15,
];

/// Link table entry: the block at `key` has `len` instructions and its
/// code at `code`. Generated code reads it to jump between blocks.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Link {
    pub key: u32,
    pub len: u32,
    pub code: u64,
}

#[inline(always)]
pub(crate) fn link_index(key: u32) -> usize {
    ((key >> 1) ^ (key >> (LINK_BITS + 1))) as usize & (LINK_SIZE - 1)
}

/// `enter(cpu, bus, budget, code) -> executed`.
type Enter = unsafe extern "C" fn(*mut Arm11, *mut u8, u64, u64) -> u64;

/// Statistics (tests, tuning).
#[derive(Clone, Copy, Debug, Default)]
pub struct JitStats {
    pub blocks: u64,
    /// Bytes of code generated (all flushes included).
    pub bytes: u64,
    pub flushes: u64,
    pub entries: u64,
}

pub(crate) struct Jit {
    mem: ExecMem,
    /// Next free byte of `mem`.
    top: usize,
    enter: u64,
    /// Common exit: restores the host registers, returns rbp.
    pub epilogue: u64,
    pub links: Box<[Link]>,
    /// The `step` helper the code was compiled for (a core can be run
    /// with different bus types; code is per bus type).
    pub step: u64,
    /// Thunk calling `step` (0 = not written since the last flush).
    thunk: u64,
    /// Scratch assembler.
    asm: Asm,
    pub stats: JitStats,
}

pub(crate) const R_OFF: i32 = offset_of!(Arm11, r) as i32;
pub(crate) const N_OFF: i32 = offset_of!(Arm11, n) as i32;
pub(crate) const Z_OFF: i32 = offset_of!(Arm11, z) as i32;
pub(crate) const C_OFF: i32 = offset_of!(Arm11, c) as i32;
pub(crate) const V_OFF: i32 = offset_of!(Arm11, v) as i32;
pub(crate) const CTL_OFF: i32 = offset_of!(Arm11, ctl) as i32;
pub(crate) const DIRTY_OFF: i32 = offset_of!(Arm11, jit_dirty) as i32;
pub(crate) const VFP_S_OFF: i32 = (offset_of!(Arm11, vfp) + offset_of!(crate::vfp::Vfp, s)) as i32;
pub(crate) const FPEXC_OFF: i32 =
    (offset_of!(Arm11, vfp) + offset_of!(crate::vfp::Vfp, fpexc)) as i32;
pub(crate) const FPSCR_OFF: i32 =
    (offset_of!(Arm11, vfp) + offset_of!(crate::vfp::Vfp, fpscr)) as i32;
const FM_OFF: i32 = offset_of!(Arm11, fm) as i32;
const FM_READ: i32 = FM_OFF + offset_of!(crate::mem::FastPtrs, read) as i32;
const FM_WRITE: i32 = FM_OFF + offset_of!(crate::mem::FastPtrs, write) as i32;

/// Register `i`'s slot in the core.
pub(crate) fn reg(i: usize) -> x64::Mem {
    m(R::Rbx, R_OFF + 4 * i as i32)
}

impl Jit {
    pub fn new() -> Option<Box<Jit>> {
        let mem = ExecMem::new(CODE_SIZE)?;
        let mut j = Box::new(Jit {
            mem,
            top: 0,
            enter: 0,
            epilogue: 0,
            links: vec![Link::default(); LINK_SIZE].into_boxed_slice(),
            step: 0,
            thunk: 0,
            asm: Asm::new(),
            stats: JitStats::default(),
        });
        j.write_stubs();
        Some(j)
    }

    fn write_stubs(&mut self) {
        let mut a = Asm::new();
        // enter(cpu, bus, budget, code)
        for r in SAVED {
            a.push(r);
        }
        a.alu_ri(Alu::Sub, true, R::Rsp, FRAME);
        a.stmxcsr(m(R::Rsp, HOST_MXCSR));
        a.mov_mi(false, m(R::Rsp, PLAIN_MXCSR), MXCSR_NEAREST as i32);
        a.ldmxcsr(m(R::Rsp, PLAIN_MXCSR));
        a.mov_rr(true, R::Rbx, ARGS[0]);
        a.mov_rr(true, R::R12, ARGS[1]);
        a.mov_rr(true, R::R15, ARGS[2]);
        a.mov_rr(true, R::Rax, ARGS[3]);
        a.alu_rr(Alu::Xor, false, R::Rbp, R::Rbp);
        a.mov_rm(true, R::R13, m(R::Rbx, FM_READ));
        a.mov_rm(true, R::R14, m(R::Rbx, FM_WRITE));
        a.jmp_r(R::Rax);
        let epi = a.pos();
        a.mov_rr(true, R::Rax, R::Rbp);
        a.ldmxcsr(m(R::Rsp, HOST_MXCSR));
        a.alu_ri(Alu::Add, true, R::Rsp, FRAME);
        for r in SAVED.iter().rev() {
            a.pop(*r);
        }
        a.ret();
        a.finish();
        self.mem.write(0, &a.buf);
        self.enter = self.mem.base();
        self.epilogue = self.mem.base() + epi as u64;
        self.top = a.buf.len().next_multiple_of(16);
        self.links.fill(Link::default());
        self.thunk = 0;
    }

    /// Drop all code.
    pub fn flush(&mut self) {
        self.stats.flushes += 1;
        self.top = 0;
        self.write_stubs();
    }

    /// The cache dropped these blocks: unlink them.
    pub fn dropped(&mut self, all: bool, keys: &[u32]) {
        if all {
            // Code memory is reclaimed only by `flush` (callers flush when
            // it runs low); the links must go now.
            self.links.fill(Link::default());
            return;
        }
        for &k in keys {
            let l = &mut self.links[link_index(k)];
            if l.key == k && l.code != 0 {
                *l = Link::default();
            }
        }
    }

    /// Room for another block?
    pub fn has_room(&self) -> bool {
        self.top + BLOCK_ROOM <= self.mem.size()
    }

    /// Compile a block; returns its entry address.
    pub fn compile(&mut self, cpu: &Arm11, key: u32, insts: &[Inst], step: u64) -> u64 {
        if self.thunk == 0 || self.step != step {
            // thunk: arguments 0 / 1 = core, bus; tail-call `step`.
            let mut t = Asm::new();
            t.mov_rr(true, ARGS[0], R::Rbx);
            t.mov_rr(true, ARGS[1], R::R12);
            t.mov_ri(R::Rax, step);
            t.jmp_r(R::Rax);
            t.finish();
            self.mem.write(self.top, &t.buf);
            self.thunk = self.mem.base() + self.top as u64;
            self.top = (self.top + t.buf.len()).next_multiple_of(16);
            self.step = step;
        }
        let mut a = std::mem::replace(&mut self.asm, Asm::new());
        a.buf.clear();
        let start = self.mem.base() + self.top as u64;
        compile::block(
            &mut a,
            &compile::Ctx {
                key,
                insts,
                epilogue: self.epilogue,
                links: self.links.as_ptr() as u64,
                step_thunk: self.thunk,
                code_bits: cpu.cache.code_bits_ptr() as u64,
                vfp: cpu.jit_vfp,
            },
        );
        let ext = a.finish();
        for (at, target) in ext {
            let rel = target as i64 - (start as i64 + at as i64 + 4);
            a.buf[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        assert!(self.top + a.buf.len() <= self.mem.size(), "code memory");
        self.mem.write(self.top, &a.buf);
        self.top = (self.top + a.buf.len()).next_multiple_of(16);
        self.stats.bytes += a.buf.len() as u64;
        self.asm = a;
        self.links[link_index(key)] = Link {
            key,
            len: insts.len() as u32,
            code: start,
        };
        self.stats.blocks += 1;
        start
    }

    /// (Re)publish a block's link entry (another block hashing to the same
    /// entry may have replaced it).
    #[inline(always)]
    pub fn publish(&mut self, key: u32, len: usize, code: u64) {
        let l = &mut self.links[link_index(key)];
        if l.key != key || l.code != code {
            *l = Link {
                key,
                len: len as u32,
                code,
            };
        }
    }

    /// Run generated code from `code` (a block entry).
    ///
    /// # Safety
    /// `bus` must be the `B` the code was compiled for (`step`).
    pub unsafe fn enter(&mut self, cpu: *mut Arm11, bus: *mut u8, budget: u64, code: u64) -> u64 {
        self.stats.entries += 1;
        // SAFETY: `enter` is the stub written by `write_stubs`.
        let f: Enter = unsafe { std::mem::transmute(self.enter) };
        unsafe { f(cpu, bus, budget, code) }
    }
}

/// Execute one instruction with the interpreter. `info` = kind | thumb
/// << 8 | pure << 9 | r15 value << 32 (pure: the handler never calls the
/// bus, so it cannot change interrupt inputs or queue invalidations). Returns 1 when the block must end (r15 then
/// holds where to continue; `flow` is EXIT for leaving `run`), else 0.
pub(crate) unsafe extern "C" fn step<B: Bus>(
    cpu: *mut Arm11,
    bus: *mut u8,
    op: u32,
    info: u64,
) -> u32 {
    // SAFETY: called by generated code with the pointers `run` passed.
    let (cpu, bus) = unsafe { (&mut *cpu, &mut *(bus as *mut B)) };
    let kind = info as u8;
    let thumb = info >> 8 & 1 != 0;
    let pc = (info >> 32) as u32;
    if info >> 9 & 1 == 0 {
        cpu.jit_dirty = true;
    }
    cpu.r[15] = pc;
    cpu.exec(bus, Inst { op, kind, cond: 14 });
    match cpu.flow {
        flow::NONE => 0,
        flow::SYNC => {
            cpu.r[15] = if thumb {
                pc.wrapping_sub(2)
            } else {
                pc.wrapping_sub(4)
            };
            cpu.flow = flow::NONE;
            1
        }
        flow::BRANCH => {
            cpu.flow = flow::NONE;
            1
        }
        _ => 1,
    }
}
