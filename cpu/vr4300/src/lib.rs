//! NEC VR4300 CPU core (the Nintendo 64's main processor): MIPS III
//! integer unit, COP0 (TLB, exceptions, Count/Compare) and COP1 (FPU).
//!
//! The interpreter executes one instruction per [`Vr4300::step`] and
//! returns the PClock cycles it cost. Branch delay slots, likely
//! branches, every exception with its documented vector rules, 32/64-bit
//! addressing modes and the TLB are modelled; the caches are not (CACHE
//! decodes, translates and costs cycles only).

mod cop0;
mod disasm;
mod exec;
mod fpu;
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
mod jit;
#[cfg(not(all(target_arch = "x86_64", any(windows, target_os = "linux"))))]
#[path = "jit/none.rs"]
mod jit;
mod mmu;
pub mod softfp;

pub use disasm::disasm;
pub use jit::{JitExit, JitStats};
/// W^X executable memory, shared with other recompilers in the crate family.
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
pub use jit::ExecMem;

/// A direct view of the system's RAM for the recompiler (see
/// [`Bus::fast_ram`]).
#[derive(Clone, Copy, Debug)]
pub struct FastRam {
    /// RAM byte 0 (big-endian contents); valid until the bus is next
    /// borrowed by its owner.
    pub base: *mut u8,
    /// RAM covers physical `0..len` (a multiple of 8).
    pub len: u32,
    /// `[lo, hi)`: loads there must go through the bus (another unit
    /// may be writing them).
    pub read_guard: (u32, u32),
    /// `[lo, hi)`: stores there must go through the bus.
    pub write_guard: (u32, u32),
    /// Physical address bits the bus decodes (higher bits alias).
    pub addr_mask: u32,
    /// The system watches every access: none may bypass the bus, and
    /// every short backward jump is reported (`JitExit::Loop`).
    pub observe: bool,
}

/// The system side of the CPU. Addresses are PHYSICAL (the CPU does the
/// virtual-to-physical translation); values are big-endian as the bus
/// sees them. 8- and 16-bit loads use `read32` with the access's own
/// (unaligned) address — the bus returns the aligned word, but may
/// answer differently by lane (the PI does) — and extract the lane;
/// partial stores use `write32` / `write64` with a byte-lane mask
/// (bits set = bytes written), so registers see a single access.
pub trait Bus {
    /// Instruction fetch (word-aligned).
    fn fetch(&mut self, paddr: u32) -> u32;
    fn read32(&mut self, paddr: u32) -> u32;
    fn read64(&mut self, paddr: u32) -> u64;
    fn write32(&mut self, paddr: u32, value: u32, mask: u32);
    fn write64(&mut self, paddr: u32, value: u64, mask: u64);

    // Recompiler support ([`Vr4300::run_jit`]); every method is optional.

    /// RAM the recompiled code may load from and store to directly.
    /// None: no direct access (everything goes through the methods
    /// above, and nothing is compiled).
    fn fast_ram(&mut self) -> Option<FastRam> {
        None
    }

    /// The CPU ran `cycles` more PClocks (stalls included) since the
    /// last call; called before every access the recompiler makes
    /// through the bus, so device timing sees the exact time.
    fn advance(&mut self, _cycles: u64) {}

    /// PClocks the last access stalled the CPU; resets the count.
    fn take_stall(&mut self) -> u32 {
        0
    }

    /// RAM ranges `(start, length)` other units wrote since the last
    /// call, appended to `out` (and forgotten). Lets compiled code be
    /// dropped when DMA overwrites it.
    fn take_written(&mut self, _out: &mut Vec<(u32, u32)>) {}
}

/// Exception causes (ExcCode values in Cause bits 6:2).
pub mod exc {
    pub const INT: u32 = 0;
    pub const MOD: u32 = 1;
    pub const TLBL: u32 = 2;
    pub const TLBS: u32 = 3;
    pub const ADEL: u32 = 4;
    pub const ADES: u32 = 5;
    pub const IBE: u32 = 6;
    pub const DBE: u32 = 7;
    pub const SYS: u32 = 8;
    pub const BP: u32 = 9;
    pub const RI: u32 = 10;
    pub const CPU: u32 = 11;
    pub const OV: u32 = 12;
    pub const TR: u32 = 13;
    pub const FPE: u32 = 15;
    pub const WATCH: u32 = 23;
}

/// COP0 Status bits.
pub mod status {
    pub const IE: u32 = 1 << 0;
    pub const EXL: u32 = 1 << 1;
    pub const ERL: u32 = 1 << 2;
    pub const KSU_SHIFT: u32 = 3;
    pub const UX: u32 = 1 << 5;
    pub const SX: u32 = 1 << 6;
    pub const KX: u32 = 1 << 7;
    pub const SR: u32 = 1 << 20;
    pub const TS: u32 = 1 << 21;
    pub const BEV: u32 = 1 << 22;
    pub const FR: u32 = 1 << 26;
    pub const CU0: u32 = 1 << 28;
    pub const CU1: u32 = 1 << 29;
    pub const CU2: u32 = 1 << 30;
    pub const CU3: u32 = 1 << 31;
}

/// COP0 register numbers.
pub mod reg {
    pub const INDEX: u32 = 0;
    pub const RANDOM: u32 = 1;
    pub const ENTRYLO0: u32 = 2;
    pub const ENTRYLO1: u32 = 3;
    pub const CONTEXT: u32 = 4;
    pub const PAGEMASK: u32 = 5;
    pub const WIRED: u32 = 6;
    pub const BADVADDR: u32 = 8;
    pub const COUNT: u32 = 9;
    pub const ENTRYHI: u32 = 10;
    pub const COMPARE: u32 = 11;
    pub const STATUS: u32 = 12;
    pub const CAUSE: u32 = 13;
    pub const EPC: u32 = 14;
    pub const PRID: u32 = 15;
    pub const CONFIG: u32 = 16;
    pub const LLADDR: u32 = 17;
    pub const WATCHLO: u32 = 18;
    pub const WATCHHI: u32 = 19;
    pub const XCONTEXT: u32 = 20;
    pub const PARITY: u32 = 26;
    pub const CACHEERR: u32 = 27;
    pub const TAGLO: u32 = 28;
    pub const TAGHI: u32 = 29;
    pub const ERROREPC: u32 = 30;
}

/// Reset/NMI vector.
pub const RESET_VECTOR: u64 = 0xFFFF_FFFF_BFC0_0000;

/// One exception, raised while executing an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exc {
    Interrupt,
    /// TLB refill (no matching entry): `xtlb` picks the 64-bit vector.
    TlbMiss {
        va: u64,
        store: bool,
        xtlb: bool,
    },
    /// Matching entry with V clear.
    TlbInvalid {
        va: u64,
        store: bool,
    },
    /// Store to a valid page with D clear.
    TlbMod {
        va: u64,
    },
    AddrErr {
        va: u64,
        store: bool,
    },
    Syscall,
    Break,
    Reserved,
    Unusable(u32),
    Overflow,
    Trap,
    Fpe,
    Watch,
}

/// One TLB entry, with the comparison fields precomputed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TlbEntry {
    /// PageMask as written (bits 24:13).
    pub mask: u32,
    /// EntryHi as stored: R, VPN2 (above the mask), ASID.
    pub hi: u64,
    /// EntryLo0/1 without G.
    pub lo: [u64; 2],
    pub global: bool,
    // Derived.
    pub cmp: u64,
    pub vpn: u64,
    pub select: u64,
}

impl TlbEntry {
    pub(crate) fn derive(&mut self) {
        self.cmp = 0xC000_00FF_FFFF_E000 & !(self.mask as u64);
        self.vpn = self.hi & self.cmp;
        self.select = ((self.mask as u64) >> 1) + 0x1000;
    }
}

/// See [`Vr4300::loop_snapshot`].
#[derive(Clone, PartialEq, Eq)]
pub struct LoopSnapshot {
    gpr: [u64; 32],
    fpr: [u64; 32],
    words: [u64; 16],
    regs: [u32; 16],
    flags: [bool; 4],
}

/// Micro-TLB slot: one 4 KiB virtual page -> physical base.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Micro {
    pub tag: u64,
    pub epoch: u32,
    pub pbase: u32,
}

pub(crate) const MICRO_SLOTS: usize = 64;

/// The CPU state.
pub struct Vr4300 {
    pub gpr: [u64; 32],
    /// Address of the next instruction to execute.
    pub pc: u64,
    /// Address of the one after it (a taken branch's target while `pc`
    /// is its delay slot).
    pub next_pc: u64,
    /// The instruction at `pc` sits in a branch delay slot.
    pub delay_slot: bool,
    pub hi: u64,
    pub lo: u64,
    pub llbit: bool,

    // COP0.
    pub(crate) index: u32,
    /// Random restarts at 31 at this retired-instruction count.
    pub(crate) random_mark: u64,
    pub(crate) entrylo0: u64,
    pub(crate) entrylo1: u64,
    pub(crate) context: u64,
    pub(crate) pagemask: u32,
    pub(crate) wired: u32,
    pub(crate) badvaddr: u64,
    /// Count = count_base + (cycles - count_mark) / 2.
    pub(crate) count_base: u32,
    pub(crate) count_mark: u64,
    /// Cycle at which Count next equals Compare.
    next_timer: u64,
    pub(crate) entryhi: u64,
    pub(crate) compare: u32,
    pub(crate) status: u32,
    /// BD, CE, ExcCode and the software interrupt bits IP1:0.
    pub(crate) cause: u32,
    pub(crate) epc: u64,
    pub(crate) config: u32,
    pub(crate) lladdr: u32,
    pub(crate) watchlo: u32,
    pub(crate) watchhi: u32,
    pub(crate) xcontext: u64,
    pub(crate) parity: u32,
    pub(crate) taglo: u32,
    pub(crate) errorepc: u64,
    /// Last value moved to COP0 (unused registers read it back).
    pub(crate) latch: u64,
    pub(crate) tlb: [TlbEntry; 32],

    /// External interrupt lines IP2..IP7 as bits 0..5.
    ext_ip: u8,
    /// Count == Compare happened (IP7).
    pub(crate) timer_ip: bool,
    /// Instructions retired (drives Random).
    pub instret: u64,

    // COP1.
    pub fpr: [u64; 32],
    pub fcr31: u32,
    /// The value a COP2 move leaves behind (no COP2 unit is fitted).
    pub(crate) cop2_latch: u64,

    /// Total PClocks executed.
    pub cycles: u64,

    // Derived from Status (refreshed by `mode_changed`).
    /// 0 kernel, 1 supervisor, 2 user.
    pub(crate) ring: u8,
    pub(crate) addr64: bool,
    /// Status.ERL as last derived (it unmaps kuseg).
    erl: bool,
    pub(crate) ops64: bool,
    pub(crate) fr: bool,
    pub(crate) irq: bool,
    pub(crate) watch_on: bool,
    /// Extra cycles accumulated by the current instruction.
    pub(crate) extra: u32,
    pub(crate) epoch: u32,
    pub(crate) micro_r: [Micro; MICRO_SLOTS],
    pub(crate) micro_w: [Micro; MICRO_SLOTS],

    /// The recompiler's code cache (created on first use).
    jit: Option<Box<jit::Jit>>,
    jit_on: bool,
}

impl Default for Vr4300 {
    fn default() -> Self {
        Self::new()
    }
}

impl Vr4300 {
    pub fn new() -> Self {
        let mut cpu = Vr4300 {
            gpr: [0; 32],
            pc: 0,
            next_pc: 0,
            delay_slot: false,
            hi: 0,
            lo: 0,
            llbit: false,
            index: 0,
            random_mark: 0,
            entrylo0: 0,
            entrylo1: 0,
            context: 0,
            pagemask: 0,
            wired: 0,
            badvaddr: 0,
            count_base: 0,
            count_mark: 0,
            next_timer: 0,
            entryhi: 0,
            compare: 0,
            status: 0,
            cause: 0,
            epc: 0,
            config: 0,
            lladdr: 0,
            watchlo: 0,
            watchhi: 0,
            xcontext: 0,
            parity: 0,
            taglo: 0,
            errorepc: 0,
            latch: 0,
            tlb: [TlbEntry::default(); 32],
            ext_ip: 0,
            timer_ip: false,
            instret: 0,
            fpr: [0; 32],
            fcr31: 0,
            cop2_latch: 0,
            cycles: 0,
            ring: 0,
            addr64: false,
            erl: false,
            ops64: true,
            fr: false,
            irq: false,
            watch_on: false,
            extra: 0,
            epoch: 1,
            micro_r: [Micro::default(); MICRO_SLOTS],
            micro_w: [Micro::default(); MICRO_SLOTS],
            jit: None,
            jit_on: JIT_SUPPORTED && std::env::var_os("VR4300_JIT").is_none_or(|v| v != "0"),
        };
        for e in cpu.tlb.iter_mut() {
            e.derive();
        }
        cpu.reset();
        cpu
    }

    /// Cold reset (power-on / Reset pin).
    pub fn reset(&mut self) {
        self.status = status::ERL | status::BEV;
        self.config = 0x7006_E463;
        self.random_mark = self.instret;
        self.wired = 0;
        // Power-on values read back on hardware: CE = 3, and the
        // exception PCs all ones.
        self.cause = 3 << 28;
        self.epc = u64::MAX;
        self.errorepc = u64::MAX;
        self.llbit = false;
        self.fcr31 = 0;
        self.pc = RESET_VECTOR;
        self.next_pc = RESET_VECTOR + 4;
        self.delay_slot = false;
        self.timer_ip = false;
        self.retime();
        self.watchlo = 0;
        self.watch_on = false;
        self.flush_micro();
        self.mode_changed();
        self.jit_flush();
    }

    /// Drop all recompiled code (memory may have changed behind the
    /// CPU's back: reset, savestate load).
    pub fn jit_flush(&mut self) {
        if let Some(j) = self.jit.as_mut() {
            j.flush();
        }
    }

    /// Run [`Vr4300::run_jit`] through the recompiler (default: on where
    /// supported — x86-64 Windows/Linux — unless the environment sets
    /// `VR4300_JIT=0`) or through the interpreter.
    pub fn set_jit(&mut self, on: bool) {
        self.jit_on = on && JIT_SUPPORTED;
        if !self.jit_on {
            self.jit = None;
        }
    }

    pub fn jit_enabled(&self) -> bool {
        self.jit_on
    }

    /// Debugging: cap recompiled blocks at `n` instructions (a branch
    /// keeps its delay slot) and drop the cache.
    #[doc(hidden)]
    pub fn set_jit_block_limit(&mut self, n: usize) {
        if self.jit.is_none() {
            self.jit = jit::Jit::new();
        }
        if let Some(j) = self.jit.as_mut() {
            j.max_instrs = n.max(1);
            j.flush();
        }
    }

    pub fn jit_stats(&self) -> JitStats {
        self.jit.as_ref().map(|j| j.stats).unwrap_or_default()
    }

    /// Execute for `budget` PClocks (the last instruction may run past
    /// it, exactly as with [`Vr4300::step`] in a loop) and return early
    /// when a store reaches a device or — with `loop_span` nonzero — a
    /// taken branch jumps back at most `loop_span` bytes. The bus is told
    /// the time through [`Bus::advance`] and stalls are taken with
    /// [`Bus::take_stall`]; results are identical to stepping.
    pub fn run_jit<B: Bus>(&mut self, bus: &mut B, budget: u64, loop_span: u64) -> JitExit {
        if !self.jit_on {
            return self.run_stepping(bus, budget);
        }
        let mut j = match self.jit.take().or_else(jit::Jit::new) {
            Some(j) => j,
            None => {
                self.jit_on = false;
                return self.run_stepping(bus, budget);
            }
        };
        let r = j.run(self, bus, budget, loop_span);
        j.stats.runs += 1;
        let p = j.take_panic();
        self.jit = Some(j);
        if let Some(p) = p {
            std::panic::resume_unwind(p);
        }
        r
    }

    /// `run_jit` without the recompiler.
    fn run_stepping<B: Bus>(&mut self, bus: &mut B, budget: u64) -> JitExit {
        let end = self.cycles.saturating_add(budget);
        let ram = bus.fast_ram().map_or(0, |f| f.len);
        let mut t = StoreWatch {
            bus,
            ram,
            io: false,
        };
        while self.cycles < end {
            let c0 = self.cycles;
            self.step(&mut t);
            let s = t.bus.take_stall();
            if s != 0 {
                self.stall(s);
            }
            t.bus.advance(self.cycles - c0);
            if std::mem::take(&mut t.io) {
                return JitExit::Io;
            }
        }
        JitExit::Budget
    }

    /// Soft reset / NMI (the console's reset button): ErrorEPC holds the
    /// interrupted PC, ERL/BEV/SR are set and execution restarts at the
    /// reset vector.
    pub fn nmi(&mut self) {
        self.errorepc = if self.delay_slot {
            self.pc.wrapping_sub(4)
        } else {
            self.pc
        };
        self.status = (self.status & !status::TS) | status::ERL | status::BEV | status::SR;
        self.pc = RESET_VECTOR;
        self.next_pc = RESET_VECTOR + 4;
        self.delay_slot = false;
        self.mode_changed();
        self.jit_flush();
    }

    /// External interrupt lines IP2..IP7 as bits 0..5 (the RCP's MI
    /// line is IP2, the cartridge IP3, pre-NMI IP4).
    pub fn set_ip(&mut self, ip: u8) {
        self.ext_ip = ip & 0x3F;
        self.update_irq();
    }

    /// Current Cause.IP7:0.
    pub(crate) fn ip_bits(&self) -> u32 {
        ((self.cause >> 8) & 3) | ((self.ext_ip as u32) << 2) | ((self.timer_ip as u32) << 7)
    }

    pub(crate) fn update_irq(&mut self) {
        let enabled = self.status & (status::IE | status::EXL | status::ERL) == status::IE;
        self.irq = enabled && (self.ip_bits() & (self.status >> 8) & 0xFF) != 0;
    }

    /// Refresh everything derived from Status (operating mode, address
    /// width, FR) and drop cached translations if the mode moved.
    pub(crate) fn mode_changed(&mut self) {
        let s = self.status;
        let ring = if s & (status::EXL | status::ERL) != 0 {
            0
        } else {
            match (s >> status::KSU_SHIFT) & 3 {
                0 => 0,
                1 => 1,
                _ => 2,
            }
        };
        let addr64 = match ring {
            0 => s & status::KX != 0,
            1 => s & status::SX != 0,
            _ => s & status::UX != 0,
        };
        let erl = s & status::ERL != 0;
        if ring != self.ring || addr64 != self.addr64 || erl != self.erl {
            self.flush_micro();
        }
        self.erl = erl;
        self.ring = ring;
        self.addr64 = addr64;
        self.ops64 = ring == 0 || addr64;
        self.fr = s & status::FR != 0;
        self.update_irq();
    }

    /// Current Count (it ticks every other PClock).
    #[inline]
    pub(crate) fn count(&self) -> u32 {
        self.count_base
            .wrapping_add(((self.cycles - self.count_mark) >> 1) as u32)
    }

    pub(crate) fn set_count(&mut self, v: u32) {
        self.count_base = v;
        self.count_mark = self.cycles;
        self.retime();
    }

    /// Recompute when Count next reaches Compare.
    pub(crate) fn retime(&mut self) {
        let ticks = (self.cycles - self.count_mark) >> 1;
        let now = self.count_base.wrapping_add(ticks as u32);
        let d = match self.compare.wrapping_sub(now) {
            0 => 1u64 << 32,
            d => d as u64,
        };
        self.next_timer = self.count_mark + 2 * (ticks + d);
    }

    /// Current Random: counts down from 31 to Wired once per retired
    /// instruction, then wraps to 31 (through the 6-bit range when Wired
    /// is above 31).
    pub(crate) fn random(&self) -> u32 {
        let n = self.instret.wrapping_sub(self.random_mark);
        let wired = self.wired as u64;
        if wired <= 31 {
            (31 - n % (32 - wired)) as u32
        } else {
            let i = n % (32 + 64 - wired);
            if i <= 31 {
                (31 - i) as u32
            } else {
                (63 - (i - 32)) as u32
            }
        }
    }

    #[inline]
    fn timer_check(&mut self) {
        if self.cycles >= self.next_timer {
            self.timer_ip = true;
            self.next_timer += 1 << 33;
            self.update_irq();
        }
    }

    /// Account for extra PClocks spent outside instruction execution
    /// (bus stalls the system models): Count keeps running.
    pub fn stall(&mut self, cycles: u32) {
        self.cycles += cycles as u64;
        self.timer_check();
    }

    /// Execute one instruction (or take a pending interrupt). Returns
    /// the PClocks consumed.
    #[inline]
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        self.extra = 0;
        let cur = self.pc;
        let in_ds = self.delay_slot;
        let r = if self.irq {
            Err(Exc::Interrupt)
        } else {
            self.exec_one(bus, cur)
        };
        if let Err(e) = r {
            self.raise(e, cur, in_ds);
        }
        self.gpr[0] = 0;
        self.instret += 1;
        let c = 1 + self.extra;
        self.cycles += c as u64;
        self.timer_check();
        c
    }

    /// Everything an instruction can change apart from time (Count and
    /// the PClock total) and the retired-instruction count. Two equal
    /// snapshots taken at the same PC mean the code in between left the
    /// CPU exactly as it found it (see [`Vr4300::skip`]).
    pub fn loop_snapshot(&self) -> LoopSnapshot {
        LoopSnapshot {
            gpr: self.gpr,
            fpr: self.fpr,
            words: [
                self.pc,
                self.next_pc,
                self.hi,
                self.lo,
                self.entrylo0,
                self.entrylo1,
                self.context,
                self.badvaddr,
                self.entryhi,
                self.epc,
                self.xcontext,
                self.errorepc,
                self.latch,
                self.cop2_latch,
                self.random_mark,
                self.count_mark,
            ],
            regs: [
                self.index,
                self.pagemask,
                self.wired,
                self.count_base,
                self.compare,
                self.status,
                self.cause,
                self.config,
                self.lladdr,
                self.watchlo,
                self.watchhi,
                self.parity,
                self.taglo,
                self.fcr31,
                self.epoch,
                self.ext_ip as u32,
            ],
            flags: [self.delay_slot, self.llbit, self.timer_ip, self.irq],
        }
    }

    /// PClocks until Count reaches Compare (the timer interrupt).
    pub fn cycles_to_timer(&self) -> u64 {
        self.next_timer.saturating_sub(self.cycles)
    }

    /// Account for `cycles` PClocks and `instrs` retired instructions of
    /// code that provably repeats without changing any state (an idle
    /// loop): the effect of executing it. The caller keeps the span
    /// short of the timer interrupt (`cycles_to_timer`).
    pub fn skip(&mut self, cycles: u64, instrs: u64) {
        debug_assert!(cycles < self.cycles_to_timer());
        self.cycles += cycles;
        self.instret += instrs;
    }

    /// Execute instructions until at least `cycles` PClocks elapsed;
    /// returns the PClocks actually consumed.
    pub fn run<B: Bus>(&mut self, bus: &mut B, cycles: u32) -> u32 {
        let mut done = 0u32;
        while done < cycles {
            done += self.step(bus);
        }
        done
    }

    #[inline(always)]
    fn exec_one<B: Bus>(&mut self, bus: &mut B, cur: u64) -> Result<(), Exc> {
        if cur & 3 != 0 {
            return Err(Exc::AddrErr {
                va: cur,
                store: false,
            });
        }
        let pa = self.translate(cur, mmu::Access::Fetch)?;
        let word = bus.fetch(pa);
        self.pc = self.next_pc;
        self.next_pc = self.pc.wrapping_add(4);
        self.delay_slot = false;
        self.execute(bus, word, cur)
    }

    /// Exception entry.
    pub(crate) fn raise(&mut self, e: Exc, cur: u64, in_ds: bool) {
        let mut refill_off = None;
        let mut ce = None;
        let code = match e {
            Exc::Interrupt => exc::INT,
            Exc::TlbMiss { va, store, xtlb } => {
                self.tlb_fault_regs(va);
                refill_off = Some(if xtlb { 0x080 } else { 0x000 });
                if store { exc::TLBS } else { exc::TLBL }
            }
            Exc::TlbInvalid { va, store } => {
                self.tlb_fault_regs(va);
                if store { exc::TLBS } else { exc::TLBL }
            }
            Exc::TlbMod { va } => {
                self.tlb_fault_regs(va);
                exc::MOD
            }
            Exc::AddrErr { va, store } => {
                self.badvaddr = va;
                if store { exc::ADES } else { exc::ADEL }
            }
            Exc::Syscall => exc::SYS,
            Exc::Break => exc::BP,
            Exc::Reserved => exc::RI,
            Exc::Unusable(n) => {
                ce = Some(n);
                exc::CPU
            }
            Exc::Overflow => exc::OV,
            Exc::Trap => exc::TR,
            Exc::Fpe => exc::FPE,
            Exc::Watch => exc::WATCH,
        };
        let exl = self.status & status::EXL != 0;
        let off = if exl {
            0x180
        } else {
            self.epc = if in_ds { cur.wrapping_sub(4) } else { cur };
            if in_ds {
                self.cause |= 1 << 31;
            } else {
                self.cause &= !(1 << 31);
            }
            refill_off.unwrap_or(0x180)
        };
        self.cause = (self.cause & !0x7C) | (code << 2);
        // CE only loads on Coprocessor Unusable; other exceptions leave
        // it alone (hardware-verified boot values show it stays put).
        if let Some(n) = ce {
            self.cause = (self.cause & !(3 << 28)) | (n << 28);
        }
        self.status |= status::EXL;
        let base = if self.status & status::BEV != 0 {
            0xFFFF_FFFF_BFC0_0200
        } else {
            0xFFFF_FFFF_8000_0000
        };
        self.pc = base + off;
        self.next_pc = self.pc + 4;
        self.delay_slot = false;
        self.extra += 2;
        self.mode_changed();
    }

    /// BadVAddr, Context, XContext and EntryHi on a TLB exception.
    fn tlb_fault_regs(&mut self, va: u64) {
        self.badvaddr = va;
        let vpn2_32 = (va >> 13) & 0x7_FFFF;
        self.context = (self.context & !0x7F_FFF0) | (vpn2_32 << 4);
        let vpn2_64 = (va >> 13) & 0x7FF_FFFF;
        let r = va >> 62;
        self.xcontext = (self.xcontext & !0x1_FFFF_FFF0) | (r << 31) | (vpn2_64 << 4);
        self.entryhi = (va & 0xC000_00FF_FFFF_E000) | (self.entryhi & 0xFF);
        self.flush_micro();
    }

    /// FPR access honoring Status.FR: with FR clear the 32 single
    /// registers are the halves of 16 even doubles.
    #[inline]
    pub fn fpr32(&self, n: usize) -> u32 {
        if self.fr || n & 1 == 0 {
            self.fpr[n] as u32
        } else {
            (self.fpr[n & !1] >> 32) as u32
        }
    }

    #[inline]
    pub fn set_fpr32(&mut self, n: usize, v: u32) {
        if self.fr || n & 1 == 0 {
            self.fpr[n] = (self.fpr[n] & !0xFFFF_FFFF) | v as u64;
        } else {
            let r = &mut self.fpr[n & !1];
            *r = (*r & 0xFFFF_FFFF) | ((v as u64) << 32);
        }
    }

    #[inline]
    pub fn fpr64(&self, n: usize) -> u64 {
        if self.fr {
            self.fpr[n]
        } else {
            self.fpr[n & !1]
        }
    }

    #[inline]
    pub fn set_fpr64(&mut self, n: usize, v: u64) {
        if self.fr {
            self.fpr[n] = v;
        } else {
            self.fpr[n & !1] = v;
        }
    }

    /// Savestate.
    pub fn save(&self, w: &mut aruan_snap::Writer) {
        w.u32(2); // layout version
        for &r in &self.gpr {
            w.u64(r);
        }
        w.u64(self.pc);
        w.u64(self.next_pc);
        w.bool(self.delay_slot);
        w.u64(self.hi);
        w.u64(self.lo);
        w.bool(self.llbit);
        w.u32(self.index);
        w.u32(self.random());
        w.u64(self.entrylo0);
        w.u64(self.entrylo1);
        w.u64(self.context);
        w.u32(self.pagemask);
        w.u32(self.wired);
        w.u64(self.badvaddr);
        w.u32(self.count());
        w.u64(self.entryhi);
        w.u32(self.compare);
        w.u32(self.status);
        w.u32(self.cause);
        w.u64(self.epc);
        w.u32(self.config);
        w.u32(self.lladdr);
        w.u32(self.watchlo);
        w.u32(self.watchhi);
        w.u64(self.xcontext);
        w.u32(self.parity);
        w.u32(self.taglo);
        w.u64(self.errorepc);
        w.u64(self.latch);
        for e in &self.tlb {
            w.u32(e.mask);
            w.u64(e.hi);
            w.u64(e.lo[0]);
            w.u64(e.lo[1]);
            w.bool(e.global);
        }
        w.u8(self.ext_ip);
        w.bool(self.timer_ip);
        w.u64(self.instret);
        for &r in &self.fpr {
            w.u64(r);
        }
        w.u32(self.fcr31);
        w.u64(self.cop2_latch);
        w.u64(self.cycles);
    }

    pub fn load(&mut self, r: &mut aruan_snap::Reader) -> aruan_snap::Result<()> {
        let ver = r.u32()?;
        if ver != 2 {
            return Err(format!("unsupported VR4300 state version {ver}"));
        }
        for g in self.gpr.iter_mut() {
            *g = r.u64()?;
        }
        self.pc = r.u64()?;
        self.next_pc = r.u64()?;
        self.delay_slot = r.bool()?;
        self.hi = r.u64()?;
        self.lo = r.u64()?;
        self.llbit = r.bool()?;
        self.index = r.u32()?;
        let random = r.u32()?;
        self.entrylo0 = r.u64()?;
        self.entrylo1 = r.u64()?;
        self.context = r.u64()?;
        self.pagemask = r.u32()?;
        self.wired = r.u32()?;
        self.badvaddr = r.u64()?;
        let count = r.u32()?;
        self.entryhi = r.u64()?;
        self.compare = r.u32()?;
        self.status = r.u32()?;
        self.cause = r.u32()?;
        self.epc = r.u64()?;
        self.config = r.u32()?;
        self.lladdr = r.u32()?;
        self.watchlo = r.u32()?;
        self.watchhi = r.u32()?;
        self.xcontext = r.u64()?;
        self.parity = r.u32()?;
        self.taglo = r.u32()?;
        self.errorepc = r.u64()?;
        self.latch = r.u64()?;
        for e in self.tlb.iter_mut() {
            e.mask = r.u32()?;
            e.hi = r.u64()?;
            e.lo[0] = r.u64()?;
            e.lo[1] = r.u64()?;
            e.global = r.bool()?;
            e.derive();
        }
        self.ext_ip = r.u8()?;
        self.timer_ip = r.bool()?;
        self.instret = r.u64()?;
        for f in self.fpr.iter_mut() {
            *f = r.u64()?;
        }
        self.fcr31 = r.u32()?;
        self.cop2_latch = r.u64()?;
        self.cycles = r.u64()?;
        self.watch_on = self.watchlo & 3 != 0;
        self.count_base = count;
        self.count_mark = self.cycles;
        self.retime();
        // Resume Random's countdown where it was.
        self.random_mark = self.instret;
        while self.random() != random && self.instret.wrapping_sub(self.random_mark) < 96 {
            self.random_mark = self.random_mark.wrapping_sub(1);
        }
        self.flush_micro();
        self.mode_changed();
        self.jit_flush();
        Ok(())
    }
}

const JIT_SUPPORTED: bool = cfg!(all(target_arch = "x86_64", any(windows, target_os = "linux")));

/// Flags stores outside RAM (for `run_stepping`).
struct StoreWatch<'a, B: Bus> {
    bus: &'a mut B,
    ram: u32,
    io: bool,
}

impl<B: Bus> Bus for StoreWatch<'_, B> {
    fn fetch(&mut self, pa: u32) -> u32 {
        self.bus.fetch(pa)
    }
    fn read32(&mut self, pa: u32) -> u32 {
        self.bus.read32(pa)
    }
    fn read64(&mut self, pa: u32) -> u64 {
        self.bus.read64(pa)
    }
    fn write32(&mut self, pa: u32, v: u32, mask: u32) {
        self.io |= pa >= self.ram;
        self.bus.write32(pa, v, mask)
    }
    fn write64(&mut self, pa: u32, v: u64, mask: u64) {
        self.io |= pa >= self.ram;
        self.bus.write64(pa, v, mask)
    }
}
