//! ARM11 MPCore (ARMv6K) CPU core with the VFPv2 floating-point unit.
//!
//! Written from the ARM Architecture Reference Manual (ARMv6 edition
//! and the ARMv7-A/R edition's descriptions of ARMv6K behaviour), the
//! ARM11 MPCore and VFP11 technical reference manuals, and 3dbrew.org.
//!
//! # Execution model
//!
//! One [`Arm11`] is one core. [`Arm11::run`] executes up to a budget of
//! instructions and returns a [`Run`] whose [`Exit`] says why it stopped.
//! Several cores sharing one machine are run round-robin by the system:
//! each core is its own `Arm11` and gets a time slice; all of them use
//! the same [`Bus`] (every hook receives the calling core's id).
//!
//! Instructions are decoded once into per-address *blocks* (straight-line
//! runs of up to 64 decoded instructions inside one 4 KiB page) and
//! executed from the block cache, so the steady state performs neither
//! instruction fetches nor decoding. The cache is the seam for a later
//! recompiler: a block is keyed by its start address and state (ARM /
//! Thumb), and the same invalidation calls apply.
//!
//! Code-cache coherency:
//! - stores made by this core into a page holding cached code drop that
//!   page's blocks (self-modifying code works without help);
//! - CP15 instruction-cache maintenance (`c7, c5, x`, `c7, c7, x`)
//!   executed by the guest drops the affected blocks;
//! - the system calls [`Arm11::invalidate_range`] /
//!   [`Arm11::invalidate_all`] when code memory changes behind the
//!   core's back (DMA, another core, a loader, a high-level kernel).
//!
//! # Memory
//!
//! All addresses passed to the bus are *virtual*: translation is the
//! system's job. Accesses reach the bus naturally aligned (unaligned
//! ARMv6 accesses are split into bytes by the CPU; 64-bit accesses are
//! word aligned). For speed the system can hand the CPU a [`FastMem`]
//! page table: one host pointer per 4 KiB page for reads and one for
//! writes. Pages present there never go through the [`Bus`]; absent
//! pages (null entries) do — MMIO, unmapped memory, write-tracked pages.
//!
//! Data endianness follows CPSR.E (BE-8: instructions are always
//! little-endian, data accesses are byte-swapped when E = 1).
//!
//! Alignment follows the CP15 control register's U and A bits, mirrored
//! into the core with [`Arm11::set_control`] (a guest `MCR` to
//! `c1, c0, 0` accepted by the bus updates them too). The default is the
//! 3DS setting: U = 1 (unaligned LDR / STR / LDRH / STRH allowed), A = 0.
//!
//! # System hooks and exceptions
//!
//! SVC, undefined instructions, BKPT and aborts are either *trapped*
//! (reported as an [`Exit`], the default — what a high-level kernel
//! wants) or *taken* (the architectural exception through the vectors —
//! what a low-level kernel wants), chosen per kind with
//! [`Arm11::set_traps`]. A trapped SVC first goes through [`Bus::svc`]:
//! when the system handles it there, execution continues without leaving
//! `run` — the cheapest path for frequent calls.
//!
//! IRQ / FIQ are taken through the vectors when the inputs are high and
//! the CPSR mask bits clear; they are sampled between blocks (and every
//! instruction that changes the mask bits ends its block).
//!
//! CP15 accesses go to [`Bus::cp15_read`] / [`Bus::cp15_write`] except
//! the thread-ID registers (`c13, c0, 2..4`, kept in the core — read on
//! every IPC call by 3DS software) and the cache / barrier operations
//! (`c7`, handled by the core: instruction-cache invalidation drops
//! cached blocks, `c7, c0, 4` waits for an interrupt).
//!
//! # Floating point
//!
//! VFPv2 single and double precision including short vectors
//! (FPSCR.LEN / STRIDE), flush-to-zero and default-NaN modes and all four
//! rounding modes. Results and cumulative flags follow the
//! architecture's IEEE 754 model (what VFP11 together with its support
//! code produces). Exception trap enables are stored but never trap.

mod arm;
mod cache;
mod decode;
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
mod jit;
mod media;
mod mem;
mod vfp;

#[cfg(test)]
mod tests;

pub use mem::FastMem;

/// The recompiler exists on this target (x86-64 Windows / Linux).
pub const JIT_SUPPORTED: bool = cfg!(all(
    target_arch = "x86_64",
    any(windows, target_os = "linux")
));

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
pub use jit::JitStats;

use aruan_snap::{Reader, Writer};
use cache::{Cache, Inst};

/// A memory fault reported by the system's MMU (or an alignment fault
/// raised by the core itself).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// Faulting virtual address.
    pub addr: u32,
    /// Fault status (ARMv6 FSR bits [10, 3:0] as a 5-bit value): see
    /// [`fsr`].
    pub status: u8,
    /// The access was a write.
    pub write: bool,
}

/// Fault status values (ARMv6 VMSA).
pub mod fsr {
    pub const ALIGNMENT: u8 = 0b00001;
    pub const DEBUG: u8 = 0b00010;
    pub const TRANSLATION_SECTION: u8 = 0b00101;
    pub const TRANSLATION_PAGE: u8 = 0b00111;
    pub const EXTERNAL: u8 = 0b01000;
    pub const DOMAIN_SECTION: u8 = 0b01001;
    pub const DOMAIN_PAGE: u8 = 0b01011;
    pub const PERMISSION_SECTION: u8 = 0b01101;
    pub const PERMISSION_PAGE: u8 = 0b01111;
}

impl Fault {
    pub fn alignment(addr: u32, write: bool) -> Self {
        Fault {
            addr,
            status: fsr::ALIGNMENT,
            write,
        }
    }
    pub fn translation(addr: u32, write: bool) -> Self {
        Fault {
            addr,
            status: fsr::TRANSLATION_PAGE,
            write,
        }
    }
}

/// A CP15 register selector (`MRC/MCR p15, op1, Rt, CRn, CRm, op2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Cp15 {
    pub crn: u8,
    pub op1: u8,
    pub crm: u8,
    pub op2: u8,
}

/// What [`Bus::svc`] did with a supervisor call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvcAction {
    /// Handled; continue at r15 (normally the instruction after the SVC).
    Done,
    /// Leave `run` with [`Exit::Svc`]; the caller services it.
    Exit,
    /// Take the architectural SVC exception (vector 0x08).
    Exception,
}

/// The system side of a core: memory, coprocessor 15, monitors, hooks.
///
/// Memory methods receive naturally aligned virtual addresses and work
/// in memory (little-endian) order; the core applies CPSR.E itself. An
/// `Err` aborts the instruction (data or prefetch abort, trapped or
/// taken per [`Arm11::set_traps`]). Accesses to pages present in the
/// core's [`FastMem`] table never reach these methods.
pub trait Bus {
    fn read8(&mut self, core: usize, addr: u32) -> Result<u8, Fault>;
    fn read16(&mut self, core: usize, addr: u32) -> Result<u16, Fault>;
    fn read32(&mut self, core: usize, addr: u32) -> Result<u32, Fault>;
    fn write8(&mut self, core: usize, addr: u32, value: u8) -> Result<(), Fault>;
    fn write16(&mut self, core: usize, addr: u32, value: u16) -> Result<(), Fault>;
    fn write32(&mut self, core: usize, addr: u32, value: u32) -> Result<(), Fault>;

    /// Single-copy-atomic doubleword (LDREXD / STREXD), word aligned,
    /// the low word at the lower address.
    fn read64(&mut self, core: usize, addr: u32) -> Result<u64, Fault> {
        let lo = self.read32(core, addr)? as u64;
        let hi = self.read32(core, addr.wrapping_add(4))? as u64;
        Ok(hi << 32 | lo)
    }
    fn write64(&mut self, core: usize, addr: u32, value: u64) -> Result<(), Fault> {
        self.write32(core, addr, value as u32)?;
        self.write32(core, addr.wrapping_add(4), (value >> 32) as u32)
    }

    /// Instruction fetch of the aligned word at `addr` (only when a block
    /// is decoded, not per executed instruction).
    fn fetch32(&mut self, core: usize, addr: u32) -> Result<u32, Fault> {
        self.read32(core, addr)
    }

    /// `MRC p15`. `None` = undefined instruction. `privileged` = the core
    /// is not in user mode.
    fn cp15_read(&mut self, core: usize, reg: Cp15, privileged: bool) -> Option<u32> {
        let _ = (core, reg, privileged);
        None
    }
    /// `MCR p15`. `false` = undefined instruction.
    fn cp15_write(&mut self, core: usize, reg: Cp15, value: u32, privileged: bool) -> bool {
        let _ = (core, reg, value, privileged);
        false
    }
    /// `MRRC p15, op1, Rt, Rt2, CRm` (low word to Rt). `None` = undefined.
    fn cp15_read64(&mut self, core: usize, op1: u8, crm: u8, privileged: bool) -> Option<u64> {
        let _ = (core, op1, crm, privileged);
        None
    }
    /// `MCRR p15`. `false` = undefined.
    fn cp15_write64(
        &mut self,
        core: usize,
        op1: u8,
        crm: u8,
        value: u64,
        privileged: bool,
    ) -> bool {
        let _ = (core, op1, crm, value, privileged);
        false
    }

    /// A trapped SVC: `imm` is the comment field (ARM: 24 bits, Thumb:
    /// 8), `regs` the current mode's r0..r15 with r15 = the instruction
    /// after the SVC (writing it redirects execution). If the call
    /// changes code memory, return [`SvcAction::Exit`] and invalidate
    /// the core's code cache before resuming.
    fn svc(&mut self, core: usize, imm: u32, regs: &mut [u32; 16]) -> SvcAction {
        let _ = (core, imm, regs);
        SvcAction::Exit
    }

    /// Global exclusive monitor: LDREX marked `addr` (`size` bytes).
    fn exclusive_load(&mut self, core: usize, addr: u32, size: u32) {
        let _ = (core, addr, size);
    }
    /// Global exclusive monitor: may this core's STREX to `addr` store?
    /// Asked only when the core's local monitor passed. A system running
    /// cores in slices with fast memory can clear other cores' marks on
    /// the stores it observes, or compare memory with the value LDREX
    /// returned.
    fn exclusive_store(&mut self, core: usize, addr: u32, size: u32) -> bool {
        let _ = (core, addr, size);
        true
    }
    /// CLREX.
    fn clear_exclusive(&mut self, core: usize) {
        let _ = core;
    }

    /// SEV: signal an event to the other cores ([`Arm11::signal_event`]);
    /// the issuing core's own event register is set by the core.
    fn sev(&mut self, core: usize) {
        let _ = core;
    }

    /// Interrupt inputs (level), sampled between blocks.
    fn irq(&mut self, core: usize) -> bool {
        let _ = core;
        false
    }
    fn fiq(&mut self, core: usize) -> bool {
        let _ = core;
        false
    }

    /// An abort is about to be taken through the vectors (not trapped):
    /// the place to set the DFSR / IFSR / FAR of the system's CP15.
    fn abort(&mut self, core: usize, fault: &Fault, prefetch: bool) {
        let _ = (core, fault, prefetch);
    }
}

/// Why [`Arm11::run`] returned. Unless noted, `pc()` is the next
/// instruction to execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    /// The instruction budget is used up.
    Budget,
    /// Trapped SVC ([`Bus::svc`] returned [`SvcAction::Exit`]): `pc()` is
    /// past the SVC; service it and `run` again.
    Svc(u32),
    /// WFI (or `MCR p15, 0, Rt, c7, c0, 4`): `pc()` is past it.
    Wfi,
    /// WFE with the event register clear: `pc()` is past it.
    Wfe,
    /// Trapped BKPT: `pc()` is the BKPT itself.
    Breakpoint(u16),
    /// Trapped undefined instruction (VFP instructions while FPEXC.EN is
    /// clear included): `pc()` is the instruction, the value its encoding
    /// (Thumb: the halfword).
    Undefined(u32),
    /// Trapped prefetch abort: `pc()` is the address that failed.
    PrefetchAbort(Fault),
    /// Trapped data abort: `pc()` is the faulting instruction, registers
    /// as before it (memory may be partly written by a block store).
    DataAbort(Fault),
}

/// Result of an [`Arm11::run`] slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub exit: Exit,
    /// Instructions executed (condition-failed ones included).
    pub executed: u64,
}

/// Exception kinds for [`Arm11::set_traps`].
pub mod trap {
    pub const SVC: u8 = 1;
    pub const UNDEFINED: u8 = 2;
    pub const PREFETCH_ABORT: u8 = 4;
    pub const DATA_ABORT: u8 = 8;
    pub const BREAKPOINT: u8 = 16;
    pub const ALL: u8 = 31;
}

/// CPSR / SPSR mode field values.
pub mod mode {
    pub const USER: u32 = 0x10;
    pub const FIQ: u32 = 0x11;
    pub const IRQ: u32 = 0x12;
    pub const SUPERVISOR: u32 = 0x13;
    pub const ABORT: u32 = 0x17;
    pub const UNDEFINED: u32 = 0x1B;
    pub const SYSTEM: u32 = 0x1F;
}

/// Exception vector offsets.
pub mod vector {
    pub const RESET: u32 = 0x00;
    pub const UNDEFINED: u32 = 0x04;
    pub const SVC: u32 = 0x08;
    pub const PREFETCH_ABORT: u32 = 0x0C;
    pub const DATA_ABORT: u32 = 0x10;
    pub const IRQ: u32 = 0x18;
    pub const FIQ: u32 = 0x1C;
}

/// Exceptions for [`Arm11::take_exception`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exception {
    Undefined,
    Svc,
    PrefetchAbort,
    DataAbort,
    Irq,
    Fiq,
}

pub(crate) const T_BIT: u32 = 1 << 5;
pub(crate) const F_BIT: u32 = 1 << 6;
pub(crate) const I_BIT: u32 = 1 << 7;
pub(crate) const A_BIT: u32 = 1 << 8;
pub(crate) const E_BIT: u32 = 1 << 9;

/// Control flow after an instruction.
pub(crate) mod flow {
    /// Continue with the next instruction of the block.
    pub const NONE: u8 = 0;
    /// r15 holds the address of the next instruction (branch taken).
    pub const BRANCH: u8 = 1;
    /// Leave the block, continue at the next sequential instruction
    /// (state changed: interrupt masks, code invalidated, ...).
    pub const SYNC: u8 = 2;
    /// Leave `run`: `exit` is set, r15 holds the resume address.
    pub const EXIT: u8 = 3;
}

/// Register bank of a mode: 0 user/system, 1 FIQ, 2 IRQ, 3 supervisor,
/// 4 abort, 5 undefined.
#[inline]
pub(crate) fn bank_of(m: u32) -> usize {
    match m & 0x1F {
        mode::FIQ => 1,
        mode::IRQ => 2,
        mode::SUPERVISOR => 3,
        mode::ABORT => 4,
        mode::UNDEFINED => 5,
        _ => 0,
    }
}

#[inline]
pub(crate) fn valid_mode(m: u32) -> bool {
    matches!(
        m & 0x1F,
        mode::USER
            | mode::FIQ
            | mode::IRQ
            | mode::SUPERVISOR
            | mode::ABORT
            | mode::UNDEFINED
            | mode::SYSTEM
    )
}

/// FPSID of the ARM11 MPCore's VFP11 (VFPv2, part 0x20, rev 4).
pub const FPSID: u32 = 0x4101_20B4;

/// One ARM11 core.
pub struct Arm11 {
    /// Registers of the current mode. Outside `run` r15 is the address of
    /// the next instruction; while an instruction executes it is the
    /// architectural PC (instruction + 8, Thumb + 4).
    pub(crate) r: [u32; 16],
    /// r13/r14 of every bank while that bank is not active.
    banked: [[u32; 2]; 6],
    /// r8..r12 of FIQ mode while another mode runs.
    fiq_hi: [u32; 5],
    /// r8..r12 of the other modes while FIQ mode runs.
    usr_hi: [u32; 5],
    /// Saved PSR per bank (index 0 unused).
    spsr: [u32; 6],
    pub(crate) n: bool,
    pub(crate) z: bool,
    pub(crate) c: bool,
    pub(crate) v: bool,
    pub(crate) q: bool,
    /// CPSR.GE[3:0].
    pub(crate) ge: u32,
    /// CPSR bits 0..9: mode, T, F, I, A, E.
    pub(crate) ctl: u32,

    pub(crate) flow: u8,
    pub(crate) exit: Exit,
    core: usize,
    traps: u8,

    // Mirrored CP15 c1 control bits.
    pub(crate) unaligned: bool,
    pub(crate) strict_align: bool,
    high_vectors: bool,
    exc_big_endian: bool,

    /// CP15 c13 thread ID registers: user RW, user RO, privileged.
    tls: [u32; 3],

    /// Local exclusive monitor: tagged address and size, when open.
    pub(crate) excl: Option<(u32, u32)>,
    /// ARMv6K event register (WFE / SEV).
    event: bool,

    pub(crate) vfp: vfp::Vfp,

    pub(crate) fm: mem::FastPtrs,
    pub(crate) cache: Cache,

    /// Recompiler (created on first use) and whether `run` uses it.
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    jit: Option<Box<jit::Jit>>,
    jit_on: bool,
    /// VFP arithmetic / transfers compiled inline (`ARM11_JIT_VFP=0`: through
    /// the interpreter's handlers, for A/B comparisons).
    jit_vfp: bool,
    /// Set by every helper generated code calls (see `jit`).
    pub(crate) jit_dirty: bool,
}

// The raw page-table pointers point into the `Arc<FastMem>` the core
// holds (atomics, shareable); host page pointers are covered by the
// `set_fastmem` contract.
unsafe impl Send for Arm11 {}

impl Arm11 {
    /// A core in its reset state (supervisor mode, ARM, interrupts and
    /// imprecise aborts masked, PC = reset vector).
    pub fn new(core_id: usize) -> Self {
        let mut cpu = Arm11 {
            r: [0; 16],
            banked: [[0; 2]; 6],
            fiq_hi: [0; 5],
            usr_hi: [0; 5],
            spsr: [0; 6],
            n: false,
            z: false,
            c: false,
            v: false,
            q: false,
            ge: 0,
            ctl: 0,
            flow: flow::NONE,
            exit: Exit::Budget,
            core: core_id,
            traps: trap::ALL,
            unaligned: true,
            strict_align: false,
            high_vectors: false,
            exc_big_endian: false,
            tls: [0; 3],
            excl: None,
            event: false,
            vfp: vfp::Vfp::new(),
            fm: mem::FastPtrs::empty(),
            cache: Cache::new(),
            #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
            jit: None,
            jit_on: JIT_SUPPORTED && std::env::var_os("ARM11_JIT").is_none_or(|v| v != "0"),
            jit_vfp: std::env::var_os("ARM11_JIT_VFP").is_none_or(|v| v != "0"),
            jit_dirty: false,
        };
        cpu.reset();
        cpu
    }

    /// Architectural reset: registers cleared, supervisor mode, PC at the
    /// reset vector. Configuration (traps, fast memory, control bits) is
    /// kept; the code cache is dropped.
    pub fn reset(&mut self) {
        self.r = [0; 16];
        self.banked = [[0; 2]; 6];
        self.fiq_hi = [0; 5];
        self.usr_hi = [0; 5];
        self.spsr = [0; 6];
        self.n = false;
        self.z = false;
        self.c = false;
        self.v = false;
        self.q = false;
        self.ge = 0;
        self.ctl = mode::SUPERVISOR | I_BIT | F_BIT | A_BIT;
        if self.exc_big_endian {
            self.ctl |= E_BIT;
        }
        self.r[15] = self.vector_base();
        self.flow = flow::NONE;
        self.excl = None;
        self.event = false;
        self.tls = [0; 3];
        self.vfp = vfp::Vfp::new();
        self.cache.invalidate_all();
    }

    pub fn core_id(&self) -> usize {
        self.core
    }

    /// Which exceptions are reported as [`Exit`]s instead of being taken
    /// (bit set = trapped, see [`trap`]). Default: all.
    pub fn set_traps(&mut self, mask: u8) {
        self.traps = mask;
    }

    pub fn traps(&self) -> u8 {
        self.traps
    }

    /// Mirror the CP15 control register (c1, c0, 0): A (bit 1), V (bit
    /// 13, high vectors), U (bit 22), EE (bit 25).
    pub fn set_control(&mut self, c1: u32) {
        self.strict_align = c1 & (1 << 1) != 0;
        self.high_vectors = c1 & (1 << 13) != 0;
        self.unaligned = c1 & (1 << 22) != 0;
        self.exc_big_endian = c1 & (1 << 25) != 0;
    }

    /// Install a fast-memory page table (one table can serve all cores
    /// of a system).
    ///
    /// # Safety
    /// Every non-null entry of the table must point to 4096 bytes of
    /// host memory that stay valid (and, for write entries, writable)
    /// while the entry is present and this core may run.
    pub unsafe fn set_fastmem(&mut self, table: std::sync::Arc<FastMem>) {
        self.fm = mem::FastPtrs::new(table);
    }

    /// Remove the fast-memory table (every access goes through the bus).
    pub fn clear_fastmem(&mut self) {
        self.fm = mem::FastPtrs::empty();
    }

    /// Drop cached code overlapping `[addr, addr + len)`.
    pub fn invalidate_range(&mut self, addr: u32, len: u32) {
        self.cache.invalidate_range(addr, len);
    }

    /// Drop the whole code cache.
    pub fn invalidate_all(&mut self) {
        self.cache.invalidate_all();
    }

    /// Run blocks through the recompiler (default on where supported;
    /// `ARM11_JIT=0` in the environment turns the default off).
    /// Results are the interpreter's either way.
    pub fn set_jit(&mut self, on: bool) {
        self.jit_on = on && JIT_SUPPORTED;
    }

    pub fn jit_enabled(&self) -> bool {
        self.jit_on
    }

    /// Recompiler counters (None before its first use).
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    pub fn jit_stats(&self) -> Option<JitStats> {
        self.jit.as_ref().map(|j| j.stats)
    }

    /// Detect stores into cached code pages (default on). Off saves a
    /// bitmap test per store; the system then invalidates after code
    /// changes itself.
    pub fn set_smc_detection(&mut self, on: bool) {
        self.cache.smc = on;
    }

    // ---- register access ----

    /// Address of the next instruction.
    pub fn pc(&self) -> u32 {
        self.r[15]
    }

    /// Jump to `addr` in the current state (ARM: bits 1:0 ignored,
    /// Thumb: bit 0 ignored).
    pub fn set_pc(&mut self, addr: u32) {
        self.r[15] = if self.thumb() { addr & !1 } else { addr & !3 };
    }

    /// Jump with interworking: bit 0 selects Thumb.
    pub fn branch_exchange(&mut self, addr: u32) {
        if addr & 1 != 0 {
            self.ctl |= T_BIT;
            self.r[15] = addr & !1;
        } else {
            self.ctl &= !T_BIT;
            self.r[15] = addr & !3;
        }
    }

    /// Register `i` (0..=15) of the current mode; r15 = `pc()`.
    pub fn reg(&self, i: usize) -> u32 {
        self.r[i]
    }

    /// Set register `i` of the current mode (r15: like `set_pc`).
    pub fn set_reg(&mut self, i: usize, v: u32) {
        if i == 15 {
            self.set_pc(v);
        } else {
            self.r[i] = v;
        }
    }

    /// r0..r15 of the current mode.
    pub fn regs(&self) -> &[u32; 16] {
        &self.r
    }

    /// r0..r15 of the current mode, mutable (an r15 written here must be
    /// aligned for the current state).
    pub fn regs_mut(&mut self) -> &mut [u32; 16] {
        &mut self.r
    }

    pub fn cpsr(&self) -> u32 {
        (self.n as u32) << 31
            | (self.z as u32) << 30
            | (self.c as u32) << 29
            | (self.v as u32) << 28
            | (self.q as u32) << 27
            | self.ge << 16
            | self.ctl
    }

    /// Write the whole CPSR (mode switch with register banking). An
    /// invalid mode field keeps the current mode.
    pub fn set_cpsr(&mut self, v: u32) {
        self.write_cpsr_all(v);
    }

    /// SPSR of the current mode (user/system have none: 0).
    pub fn spsr(&self) -> u32 {
        self.spsr[bank_of(self.ctl)]
    }

    pub fn set_spsr(&mut self, v: u32) {
        let b = bank_of(self.ctl);
        if b != 0 {
            self.spsr[b] = v;
        }
    }

    pub fn mode(&self) -> u32 {
        self.ctl & 0x1F
    }

    pub fn thumb(&self) -> bool {
        self.ctl & T_BIT != 0
    }

    /// Register `i` (0..=14) as seen in mode `m` (banked copies included).
    pub fn reg_in_mode(&self, m: u32, i: usize) -> u32 {
        let cur = bank_of(self.ctl);
        let want = bank_of(m);
        match i {
            8..=12 if (cur == 1) != (want == 1) => {
                if want == 1 {
                    self.fiq_hi[i - 8]
                } else {
                    self.usr_hi[i - 8]
                }
            }
            13 | 14 if cur != want => self.banked[want][i - 13],
            _ => self.r[i],
        }
    }

    /// Set register `i` (0..=14) of mode `m`.
    pub fn set_reg_in_mode(&mut self, m: u32, i: usize, v: u32) {
        let cur = bank_of(self.ctl);
        let want = bank_of(m);
        match i {
            8..=12 if (cur == 1) != (want == 1) => {
                if want == 1 {
                    self.fiq_hi[i - 8] = v
                } else {
                    self.usr_hi[i - 8] = v
                }
            }
            13 | 14 if cur != want => self.banked[want][i - 13] = v,
            15 => {}
            _ => self.r[i] = v,
        }
    }

    /// SPSR of mode `m` (0 for user/system).
    pub fn spsr_of(&self, m: u32) -> u32 {
        self.spsr[bank_of(m)]
    }

    pub fn set_spsr_of(&mut self, m: u32, v: u32) {
        let b = bank_of(m);
        if b != 0 {
            self.spsr[b] = v;
        }
    }

    /// CP15 c13 thread ID registers: 0 = TPIDRURW (c13,c0,2),
    /// 1 = TPIDRURO (c13,c0,3, the 3DS thread-local-storage pointer),
    /// 2 = TPIDRPRW (c13,c0,4).
    pub fn tls(&self, i: usize) -> u32 {
        self.tls[i]
    }

    pub fn set_tls(&mut self, i: usize, v: u32) {
        self.tls[i] = v;
    }

    /// Single-precision VFP register `i` (0..32) as raw bits.
    pub fn vfp_s(&self, i: usize) -> u32 {
        self.vfp.s[i]
    }

    pub fn set_vfp_s(&mut self, i: usize, v: u32) {
        self.vfp.s[i] = v;
    }

    /// Double-precision VFP register `i` (0..16) as raw bits.
    pub fn vfp_d(&self, i: usize) -> u64 {
        self.vfp.d(i)
    }

    pub fn set_vfp_d(&mut self, i: usize, v: u64) {
        self.vfp.set_d(i, v);
    }

    pub fn fpscr(&self) -> u32 {
        self.vfp.fpscr
    }

    pub fn set_fpscr(&mut self, v: u32) {
        self.vfp.fpscr = v & vfp::FPSCR_MASK;
    }

    pub fn fpexc(&self) -> u32 {
        self.vfp.fpexc
    }

    /// FPEXC (bit 30 EN enables the VFP; enabled after `new`).
    pub fn set_fpexc(&mut self, v: u32) {
        self.vfp.fpexc = v;
    }

    /// Set the ARMv6K event register (another core executed SEV).
    pub fn signal_event(&mut self) {
        self.event = true;
    }

    /// Clear the local exclusive monitor (context switches).
    pub fn clear_exclusive(&mut self) {
        self.excl = None;
    }

    /// Take an exception through the vectors from outside `run` — e.g.
    /// after a trapped exit the system decides to deliver it after all,
    /// or an external abort. `at` is the instruction the exception
    /// relates to: the instruction after an SVC / undefined instruction,
    /// the faulting instruction for aborts, the next instruction for
    /// interrupts. LR is derived from it as the architecture defines.
    pub fn take_exception(&mut self, kind: Exception, at: u32) {
        let (vec, m, lr) = match kind {
            Exception::Undefined => (vector::UNDEFINED, mode::UNDEFINED, at),
            Exception::Svc => (vector::SVC, mode::SUPERVISOR, at),
            Exception::PrefetchAbort => (vector::PREFETCH_ABORT, mode::ABORT, at.wrapping_add(4)),
            Exception::DataAbort => (vector::DATA_ABORT, mode::ABORT, at.wrapping_add(8)),
            Exception::Irq => (vector::IRQ, mode::IRQ, at.wrapping_add(4)),
            Exception::Fiq => (vector::FIQ, mode::FIQ, at.wrapping_add(4)),
        };
        self.enter(vec, m, lr);
        self.flow = flow::NONE;
    }

    // ---- execution ----

    /// Execute up to `budget` instructions.
    pub fn run<B: Bus>(&mut self, bus: &mut B, budget: u64) -> Run {
        let mut done: u64 = 0;
        loop {
            if done >= budget {
                return Run {
                    exit: Exit::Budget,
                    executed: done,
                };
            }
            self.cache.apply_pending();
            #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
            if self.cache.has_dropped() {
                let (all, keys) = self.cache.take_dropped();
                if let Some(j) = self.jit.as_mut() {
                    j.dropped(all, &keys);
                }
            }
            // Interrupts, sampled between blocks.
            if self.ctl & F_BIT == 0 && bus.fiq(self.core) {
                let ret = self.r[15];
                self.enter(vector::FIQ, mode::FIQ, ret.wrapping_add(4));
                self.flow = flow::NONE;
                continue;
            }
            if self.ctl & I_BIT == 0 && bus.irq(self.core) {
                let ret = self.r[15];
                self.enter(vector::IRQ, mode::IRQ, ret.wrapping_add(4));
                self.flow = flow::NONE;
                continue;
            }
            let thumb = self.ctl & T_BIT != 0;
            let start = self.r[15];
            let slot = match self.cache.lookup(start | thumb as u32) {
                Some(s) => s,
                None => match self.build(bus, start, thumb) {
                    Some(s) => s,
                    None => {
                        // The first instruction could not be fetched; the
                        // abort counts as one step of the budget.
                        let f = self.flow;
                        self.flow = flow::NONE;
                        if f == flow::EXIT {
                            return Run {
                                exit: self.exit,
                                executed: done,
                            };
                        }
                        done += 1;
                        continue;
                    }
                },
            };
            #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
            if self.jit_on {
                if let Some(n) = self.jit_block(bus, slot, budget - done) {
                    done += n;
                    if self.flow == flow::EXIT {
                        self.flow = flow::NONE;
                        return Run {
                            exit: self.exit,
                            executed: done,
                        };
                    }
                    continue;
                }
            }
            let (ptr, len) = self.cache.block(slot);
            let n = len.min((budget - done).min(usize::MAX as u64) as usize);
            let (size, pc_off) = if thumb { (2u32, 4u32) } else { (4, 8) };
            let mut addr = start;
            let mut i = 0;
            loop {
                // SAFETY: `ptr` points to the block's `len` (>= n)
                // instructions; blocks are only freed by `apply_pending`
                // above, never while one executes.
                let inst: Inst = unsafe { *ptr.add(i) };
                i += 1;
                self.r[15] = addr.wrapping_add(pc_off);
                if inst.cond == 14 || self.cond(inst.cond as u32) {
                    self.exec(bus, inst);
                    if self.flow != flow::NONE {
                        done += i as u64;
                        let f = self.flow;
                        self.flow = flow::NONE;
                        match f {
                            flow::BRANCH => {}
                            flow::SYNC => self.r[15] = addr.wrapping_add(size),
                            _ => {
                                return Run {
                                    exit: self.exit,
                                    executed: done,
                                };
                            }
                        }
                        break;
                    }
                }
                addr = addr.wrapping_add(size);
                if i == n {
                    done += n as u64;
                    self.r[15] = addr;
                    break;
                }
            }
        }
    }

    /// Run cached block `slot` (and whatever it links to) as generated
    /// code, compiling it first if needed. None = the interpreter must run
    /// it (big-endian data, too little budget, code memory just flushed).
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    fn jit_block<B: Bus>(&mut self, bus: &mut B, slot: usize, left: u64) -> Option<u64> {
        let (key, len) = self.cache.key_len(slot);
        if len as u64 > left || self.ctl & E_BIT != 0 {
            return None;
        }
        let step = jit::step::<B> as *const () as u64;
        let mut j = match self.jit.take() {
            Some(j) => j,
            None => match jit::Jit::new() {
                Some(mut j) => {
                    j.step = step;
                    j
                }
                None => {
                    self.jit_on = false;
                    return None;
                }
            },
        };
        let mut code = self.cache.code(slot);
        if j.step != step || (code == 0 && !j.has_room()) {
            // Another bus type, or code memory full: start over.
            j.flush();
            j.step = step;
            self.cache.invalidate_all();
            self.jit = Some(j);
            return None;
        }
        if code == 0 {
            let (ptr, n) = self.cache.block(slot);
            // SAFETY: the block's instructions, alive until the next
            // `apply_pending`.
            let insts = unsafe { std::slice::from_raw_parts(ptr, n) };
            code = j.compile(self, key, insts, step);
            self.cache.set_code(slot, code);
        } else {
            j.publish(key, len, code);
        }
        self.jit_dirty = false;
        let cpu: *mut Arm11 = self;
        // SAFETY: the code was compiled for `B` (checked above).
        let n = unsafe { j.enter(cpu, bus as *mut B as *mut u8, left, code) };
        self.jit = Some(j);
        (n != 0).then_some(n)
    }

    /// Decode a block at `pc` into the cache. `None` when the first
    /// instruction cannot be fetched (the prefetch abort was taken or
    /// trapped; `flow` says which).
    #[cold]
    #[inline(never)]
    fn build<B: Bus>(&mut self, bus: &mut B, pc: u32, thumb: bool) -> Option<usize> {
        const MAX: usize = 64;
        let mut insts: Vec<Inst> = Vec::with_capacity(16);
        let mut addr = pc;
        let page = pc >> 12;
        while insts.len() < MAX && addr >> 12 == page {
            let word = match self.fetch_word(bus, addr & !3) {
                Ok(w) => w,
                Err(f) => {
                    if insts.is_empty() {
                        self.prefetch_abort(bus, f, pc);
                        return None;
                    }
                    break;
                }
            };
            let (inst, end) = if thumb {
                let half = if addr & 2 != 0 {
                    word >> 16
                } else {
                    word & 0xFFFF
                };
                addr = addr.wrapping_add(2);
                decode::thumb(half)
            } else {
                addr = addr.wrapping_add(4);
                decode::arm(word)
            };
            insts.push(inst);
            if end {
                break;
            }
        }
        Some(self.cache.insert(pc | thumb as u32, insts))
    }

    // ---- shared internals ----

    #[inline(always)]
    pub(crate) fn cond(&self, c: u32) -> bool {
        match c {
            0x0 => self.z,
            0x1 => !self.z,
            0x2 => self.c,
            0x3 => !self.c,
            0x4 => self.n,
            0x5 => !self.n,
            0x6 => self.v,
            0x7 => !self.v,
            0x8 => self.c && !self.z,
            0x9 => !self.c || self.z,
            0xA => self.n == self.v,
            0xB => self.n != self.v,
            0xC => !self.z && self.n == self.v,
            0xD => self.z || self.n != self.v,
            _ => true,
        }
    }

    #[inline(always)]
    pub(crate) fn set_nz(&mut self, v: u32) {
        self.n = (v as i32) < 0;
        self.z = v == 0;
    }

    #[inline(always)]
    pub(crate) fn set_nzcv(&mut self, v: u32) {
        self.n = v & 0x8000_0000 != 0;
        self.z = v & 0x4000_0000 != 0;
        self.c = v & 0x2000_0000 != 0;
        self.v = v & 0x1000_0000 != 0;
    }

    #[inline(always)]
    pub(crate) fn privileged(&self) -> bool {
        self.ctl & 0x1F != mode::USER
    }

    /// Address of the instruction after the executing one.
    #[inline(always)]
    pub(crate) fn next_pc(&self) -> u32 {
        if self.ctl & T_BIT != 0 {
            self.r[15].wrapping_sub(2)
        } else {
            self.r[15].wrapping_sub(4)
        }
    }

    /// Address of the executing instruction.
    #[inline(always)]
    pub(crate) fn this_pc(&self) -> u32 {
        if self.ctl & T_BIT != 0 {
            self.r[15].wrapping_sub(4)
        } else {
            self.r[15].wrapping_sub(8)
        }
    }

    /// Branch without a state change (BranchWritePC).
    #[inline(always)]
    pub(crate) fn branch(&mut self, addr: u32) {
        self.r[15] = if self.ctl & T_BIT != 0 {
            addr & !1
        } else {
            addr & !3
        };
        self.flow = flow::BRANCH;
    }

    /// Branch with interworking (BXWritePC / LoadWritePC).
    #[inline(always)]
    pub(crate) fn branch_x(&mut self, addr: u32) {
        if addr & 1 != 0 {
            self.ctl |= T_BIT;
            self.r[15] = addr & !1;
        } else {
            self.ctl &= !T_BIT;
            self.r[15] = addr & !3;
        }
        self.flow = flow::BRANCH;
    }

    /// Switch the register file to mode `m` (bank swap + mode field).
    pub(crate) fn switch_mode(&mut self, m: u32) {
        let old = bank_of(self.ctl);
        let new = bank_of(m);
        if old != new {
            self.banked[old] = [self.r[13], self.r[14]];
            [self.r[13], self.r[14]] = self.banked[new];
            if old == 1 {
                self.fiq_hi.copy_from_slice(&self.r[8..13]);
                self.r[8..13].copy_from_slice(&self.usr_hi);
            } else if new == 1 {
                self.usr_hi.copy_from_slice(&self.r[8..13]);
                self.r[8..13].copy_from_slice(&self.fiq_hi);
            }
        }
        self.ctl = (self.ctl & !0x1F) | (m & 0x1F);
    }

    /// Full CPSR write (flags, GE, control, mode).
    pub(crate) fn write_cpsr_all(&mut self, v: u32) {
        self.set_nzcv(v);
        self.q = v & (1 << 27) != 0;
        self.ge = (v >> 16) & 0xF;
        if valid_mode(v) {
            self.switch_mode(v & 0x1F);
        }
        self.ctl = (v & 0x3E0) | (self.ctl & 0x1F);
    }

    /// CPSR write by MSR / exception return: `mask` = field bytes (bit 0
    /// control .. bit 3 flags); `exc_return` also writes T.
    pub(crate) fn write_cpsr_masked(&mut self, v: u32, mask: u32, exc_return: bool) {
        let priv_ = self.privileged();
        if mask & 8 != 0 {
            self.set_nzcv(v);
            self.q = v & (1 << 27) != 0;
        }
        if mask & 4 != 0 {
            self.ge = (v >> 16) & 0xF;
        }
        if mask & 2 != 0 {
            self.ctl = (self.ctl & !E_BIT) | (v & E_BIT);
            if priv_ {
                self.ctl = (self.ctl & !A_BIT) | (v & A_BIT);
            }
        }
        if mask & 1 != 0 && priv_ {
            self.ctl = (self.ctl & !(I_BIT | F_BIT)) | (v & (I_BIT | F_BIT));
            if exc_return {
                self.ctl = (self.ctl & !T_BIT) | (v & T_BIT);
            }
            if valid_mode(v) {
                self.switch_mode(v & 0x1F);
            }
        }
    }

    pub(crate) fn vector_base(&self) -> u32 {
        if self.high_vectors { 0xFFFF_0000 } else { 0 }
    }

    /// Exception entry: SPSR_m = CPSR, mode m, LR = `lr`, ARM state, I
    /// set (F too for FIQ / reset, A for everything but undefined / SVC),
    /// E = EE.
    pub(crate) fn enter(&mut self, vec: u32, m: u32, lr: u32) {
        let old = self.cpsr();
        self.switch_mode(m);
        self.spsr[bank_of(m)] = old;
        self.r[14] = lr;
        let mut ctl = (self.ctl & !(T_BIT | E_BIT)) | I_BIT;
        if m == mode::FIQ || vec == vector::RESET {
            ctl |= F_BIT;
        }
        if vec != vector::UNDEFINED && vec != vector::SVC {
            ctl |= A_BIT;
        }
        if self.exc_big_endian {
            ctl |= E_BIT;
        }
        self.ctl = ctl;
        self.r[15] = self.vector_base() + vec;
        self.flow = flow::BRANCH;
    }

    #[inline(always)]
    pub(crate) fn trapped(&self, t: u8) -> bool {
        self.traps & t != 0
    }

    /// Leave `run` with `exit`, resuming at `resume`.
    #[cold]
    pub(crate) fn exit_with(&mut self, exit: Exit, resume: u32) {
        self.exit = exit;
        self.r[15] = resume;
        self.flow = flow::EXIT;
    }

    /// Undefined instruction `op` (the encoding as fetched).
    #[cold]
    pub(crate) fn undefined(&mut self, op: u32) {
        let here = self.this_pc();
        if self.trapped(trap::UNDEFINED) {
            self.exit_with(Exit::Undefined(op), here);
        } else {
            let lr = self.next_pc();
            self.enter(vector::UNDEFINED, mode::UNDEFINED, lr);
        }
    }

    /// Data abort raised by the executing instruction.
    #[cold]
    pub(crate) fn data_abort<B: Bus>(&mut self, bus: &mut B, f: Fault) {
        let here = self.this_pc();
        if self.trapped(trap::DATA_ABORT) {
            self.exit_with(Exit::DataAbort(f), here);
        } else {
            bus.abort(self.core, &f, false);
            self.enter(vector::DATA_ABORT, mode::ABORT, here.wrapping_add(8));
        }
    }

    #[cold]
    fn prefetch_abort<B: Bus>(&mut self, bus: &mut B, f: Fault, pc: u32) {
        if self.trapped(trap::PREFETCH_ABORT) {
            self.exit_with(Exit::PrefetchAbort(f), pc);
        } else {
            bus.abort(self.core, &f, true);
            self.enter(vector::PREFETCH_ABORT, mode::ABORT, pc.wrapping_add(4));
        }
    }

    /// SVC with comment field `imm`.
    pub(crate) fn svc<B: Bus>(&mut self, bus: &mut B, imm: u32) {
        let next = self.next_pc();
        if !self.trapped(trap::SVC) {
            self.enter(vector::SVC, mode::SUPERVISOR, next);
            return;
        }
        self.r[15] = next;
        match bus.svc(self.core, imm, &mut self.r) {
            SvcAction::Done => {
                let t = self.r[15];
                self.branch(t);
            }
            SvcAction::Exit => {
                let t = self.r[15];
                self.exit_with(Exit::Svc(imm), t);
            }
            SvcAction::Exception => {
                self.enter(vector::SVC, mode::SUPERVISOR, next);
            }
        }
    }

    /// BKPT: a prefetch abort (debug event) in ARMv6.
    pub(crate) fn bkpt(&mut self, imm: u32) {
        let here = self.this_pc();
        if self.trapped(trap::BREAKPOINT) {
            self.exit_with(Exit::Breakpoint(imm as u16), here);
        } else {
            self.enter(vector::PREFETCH_ABORT, mode::ABORT, here.wrapping_add(4));
        }
    }

    /// Hints: 0 NOP, 1 YIELD, 2 WFE, 3 WFI, 4 SEV.
    pub(crate) fn hint<B: Bus>(&mut self, bus: &mut B, h: u32) {
        match h {
            2 => {
                if self.event {
                    self.event = false;
                } else {
                    let next = self.next_pc();
                    self.exit_with(Exit::Wfe, next);
                }
            }
            3 => {
                let next = self.next_pc();
                self.exit_with(Exit::Wfi, next);
            }
            4 => {
                self.event = true;
                bus.sev(self.core);
            }
            _ => {}
        }
    }

    /// MRC / MCR p15 with Rt = `rt`. False = undefined.
    pub(crate) fn cp15_access<B: Bus>(
        &mut self,
        bus: &mut B,
        reg: Cp15,
        rt: usize,
        read: bool,
    ) -> bool {
        let priv_ = self.privileged();
        match (reg.crn, reg.op1, reg.crm, reg.op2) {
            (13, 0, 0, 2..=4) => {
                let i = (reg.op2 - 2) as usize;
                if read {
                    if i == 2 && !priv_ {
                        return false;
                    }
                    let v = self.tls[i];
                    self.write_rt(rt, v);
                } else {
                    if i != 0 && !priv_ {
                        return false;
                    }
                    self.tls[i] = self.r[rt];
                }
                true
            }
            (7, 0, crm, op2) if !read => {
                // Cache maintenance and barriers; only the barriers and
                // the prefetch flush are allowed in user mode.
                let user_ok = matches!((crm, op2), (5, 4) | (10, 4) | (10, 5));
                if !priv_ && !user_ok {
                    return false;
                }
                match (crm, op2) {
                    (0, 4) => {
                        let next = self.next_pc();
                        self.exit_with(Exit::Wfi, next);
                    }
                    (5, 0) | (7, 0) | (5, 2) | (7, 2) => {
                        self.cache.invalidate_all();
                        self.flow = self.flow.max(flow::SYNC);
                    }
                    (5, 1) | (7, 1) => {
                        let a = self.r[rt];
                        self.cache.invalidate_range(a & !31, 32);
                        self.flow = self.flow.max(flow::SYNC);
                    }
                    _ => {}
                }
                true
            }
            _ => {
                if read {
                    match bus.cp15_read(self.core, reg, priv_) {
                        Some(v) => {
                            self.write_rt(rt, v);
                            true
                        }
                        None => false,
                    }
                } else {
                    let v = self.r[rt];
                    if !bus.cp15_write(self.core, reg, v, priv_) {
                        return false;
                    }
                    if (reg.crn, reg.op1, reg.crm, reg.op2) == (1, 0, 0, 0) {
                        self.set_control(v);
                    }
                    // A CP15 write may remap memory: end the block.
                    self.flow = self.flow.max(flow::SYNC);
                    true
                }
            }
        }
    }

    /// Coprocessor read into Rt; Rt = 15 sets N, Z, C, V from bits 31..28.
    #[inline]
    pub(crate) fn write_rt(&mut self, rt: usize, v: u32) {
        if rt == 15 {
            self.set_nzcv(v);
        } else {
            self.r[rt] = v;
        }
    }

    // ---- savestates ----

    pub fn save(&self, w: &mut Writer) {
        w.u8(1); // layout version
        w.u32s(&self.r);
        for b in &self.banked {
            w.u32(b[0]);
            w.u32(b[1]);
        }
        w.u32s(&self.fiq_hi);
        w.u32s(&self.usr_hi);
        w.u32s(&self.spsr);
        w.u32(self.cpsr());
        w.u8(self.traps);
        w.bool(self.unaligned);
        w.bool(self.strict_align);
        w.bool(self.high_vectors);
        w.bool(self.exc_big_endian);
        w.u32s(&self.tls);
        w.bool(self.excl.is_some());
        let (a, s) = self.excl.unwrap_or((0, 0));
        w.u32(a);
        w.u32(s);
        w.bool(self.event);
        w.u32s(&self.vfp.s);
        w.u32(self.vfp.fpscr);
        w.u32(self.vfp.fpexc);
        w.bool(self.cache.smc);
    }

    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        if r.u8()? != 1 {
            return Err("unsupported ARM11 state version".into());
        }
        read_u32s(r, &mut self.r)?;
        for b in self.banked.iter_mut() {
            b[0] = r.u32()?;
            b[1] = r.u32()?;
        }
        read_u32s(r, &mut self.fiq_hi)?;
        read_u32s(r, &mut self.usr_hi)?;
        read_u32s(r, &mut self.spsr)?;
        // Raw restore: the registers are already those of the saved mode.
        let cpsr = r.u32()?;
        self.set_nzcv(cpsr);
        self.q = cpsr & (1 << 27) != 0;
        self.ge = (cpsr >> 16) & 0xF;
        self.ctl = cpsr & 0x3FF;
        self.traps = r.u8()?;
        self.unaligned = r.bool()?;
        self.strict_align = r.bool()?;
        self.high_vectors = r.bool()?;
        self.exc_big_endian = r.bool()?;
        read_u32s(r, &mut self.tls)?;
        let open = r.bool()?;
        let a = r.u32()?;
        let s = r.u32()?;
        self.excl = open.then_some((a, s));
        self.event = r.bool()?;
        read_u32s(r, &mut self.vfp.s)?;
        self.vfp.fpscr = r.u32()?;
        self.vfp.fpexc = r.u32()?;
        self.cache.smc = r.bool()?;
        self.flow = flow::NONE;
        self.cache.invalidate_all();
        Ok(())
    }
}

fn read_u32s(r: &mut Reader, dst: &mut [u32]) -> aruan_snap::Result<()> {
    let v = r.u32s()?;
    if v.len() != dst.len() {
        return Err("savestate size mismatch".into());
    }
    dst.copy_from_slice(&v);
    Ok(())
}
