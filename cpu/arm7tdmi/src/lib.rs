//! ARM7TDMI (ARMv4T) interpreter: ARM and Thumb instruction sets, the
//! seven processor modes with their banked registers, IRQ / FIQ / SWI /
//! undefined / abort exceptions. Memory timing is the bus's business:
//! every access says whether it is sequential, internal cycles go
//! through `Bus::idle`.
//!
//! Pipeline model: the two instructions behind the one being executed
//! are held in `pipe`, and r15 is the address of the NEXT fetch — so a
//! read of r15 inside an instruction yields the architectural value
//! (ARM: instruction + 8, Thumb: + 4) without any adjustment. Each
//! instruction performs exactly one code fetch at its start (the
//! prefetch), then its data / internal cycles; a write to r15 refills
//! the pipeline (one non-sequential and one sequential fetch). The
//! sequential flag of the next code fetch follows the bus activity of
//! the previous cycle: a data write leaves the address bus elsewhere
//! (next fetch N), an internal cycle lets the fetch address be set up
//! ahead (next fetch S).

mod arm;
mod thumb;

use aruan_snap::{Reader, Writer};

/// The system side of the CPU.
pub trait Bus {
    /// Data reads. `addr` is the address the instruction computed; the
    /// bus ignores the low bits a 16/32-bit access doesn't use, except on
    /// an 8-bit bus (Game Pak SRAM: the addressed byte). The CPU does the
    /// ARM rotation / sign rules for misaligned addresses itself. Block
    /// transfers and SWP pass aligned addresses.
    fn read8(&mut self, addr: u32, seq: bool) -> u8;
    fn read16(&mut self, addr: u32, seq: bool) -> u16;
    fn read32(&mut self, addr: u32, seq: bool) -> u32;
    /// Data writes, `addr` as for reads (an 8-bit bus stores the byte the
    /// full address selects from the value: 16-bit data sits in both
    /// halves of the 32-bit bus).
    fn write8(&mut self, addr: u32, value: u8, seq: bool);
    fn write16(&mut self, addr: u32, value: u16, seq: bool);
    fn write32(&mut self, addr: u32, value: u32, seq: bool);
    /// Instruction fetches (Thumb / ARM), aligned.
    fn fetch16(&mut self, addr: u32, seq: bool) -> u16;
    fn fetch32(&mut self, addr: u32, seq: bool) -> u32;
    /// Internal (I) cycles.
    fn idle(&mut self, cycles: u32);
    /// Level of the IRQ input.
    fn irq(&self) -> bool;
    /// A SWI about to be taken: `n` is the comment field's function
    /// number (Thumb: the 8-bit immediate; ARM: bits 16..23 of the
    /// 24-bit field), `r` = r0..r3 of the calling mode. A system with a
    /// high-level BIOS runs the function here.
    fn swi(&mut self, n: u8, r: &mut [u32; 4]) -> Swi {
        let _ = (n, r);
        Swi::Exception
    }
}

/// What the CPU does with a SWI after `Bus::swi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Swi {
    /// Enter the SWI exception (vector 0x08, supervisor mode).
    Exception,
    /// Handled: continue after the SWI instruction with the new r0..r3.
    Done,
    /// Not finished (waiting for an interrupt): execute the same SWI
    /// instruction again next time, with the new r0..r3.
    Repeat,
    /// Restart at `pc` in ARM state, system mode, stacks as after boot
    /// (`Arm7::skip_bios`).
    Reset(u32),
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

/// Exception vectors.
pub mod vector {
    pub const RESET: u32 = 0x00;
    pub const UNDEFINED: u32 = 0x04;
    pub const SWI: u32 = 0x08;
    pub const PREFETCH_ABORT: u32 = 0x0C;
    pub const DATA_ABORT: u32 = 0x10;
    pub const IRQ: u32 = 0x18;
    pub const FIQ: u32 = 0x1C;
}

const T_BIT: u32 = 0x20;
const F_BIT: u32 = 0x40;
const I_BIT: u32 = 0x80;

/// Register bank of a mode: 0 user/system, 1 FIQ, 2 IRQ, 3 supervisor,
/// 4 abort, 5 undefined. Unassigned mode numbers use the user bank.
#[inline]
fn bank_of(m: u32) -> usize {
    match m & 0x1F {
        mode::FIQ => 1,
        mode::IRQ => 2,
        mode::SUPERVISOR => 3,
        mode::ABORT => 4,
        mode::UNDEFINED => 5,
        _ => 0,
    }
}

#[derive(Clone, Debug)]
pub struct Arm7 {
    /// Registers of the current mode; r15 = address of the next fetch.
    r: [u32; 16],
    /// r13/r14 of every bank while that bank is not active.
    banked: [[u32; 2]; 6],
    /// r8..r12 of FIQ mode while another mode runs.
    fiq_hi: [u32; 5],
    /// r8..r12 of the non-FIQ modes while FIQ mode runs.
    usr_hi: [u32; 5],
    /// Saved PSR per bank (index 0 unused: user/system have none).
    spsr: [u32; 6],
    n: bool,
    z: bool,
    c: bool,
    v: bool,
    /// CPSR bits 0..7: mode, T, F, I.
    ctl: u32,
    /// The two prefetched instructions (decode, fetch stages).
    pipe: [u32; 2],
    /// The pipeline is empty: the next step refills it from r15, which
    /// then holds the address of the next instruction.
    empty: bool,
    /// The next code fetch is sequential.
    seq: bool,
    /// Set when the current instruction wrote r15 (pipeline refilled).
    jumped: bool,
}

impl Default for Arm7 {
    fn default() -> Self {
        Self::new()
    }
}

impl Arm7 {
    pub fn new() -> Self {
        let mut cpu = Arm7 {
            r: [0; 16],
            banked: [[0; 2]; 6],
            fiq_hi: [0; 5],
            usr_hi: [0; 5],
            spsr: [0; 6],
            n: false,
            z: false,
            c: false,
            v: false,
            ctl: 0,
            pipe: [0; 2],
            empty: true,
            seq: false,
            jumped: false,
        };
        cpu.reset();
        cpu
    }

    /// Power-on state: ARM, supervisor mode, IRQ/FIQ disabled, PC 0.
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
        self.ctl = mode::SUPERVISOR | I_BIT | F_BIT;
        self.pipe = [0; 2];
        self.empty = true;
        self.seq = false;
        self.jumped = false;
    }

    /// The state the GBA BIOS leaves when it starts a game: system mode,
    /// ARM state, IRQ/FIQ enabled, SP_svc 0x03007FE0, SP_irq 0x03007FA0,
    /// SP_usr/sys 0x03007F00, other registers 0, PC = `pc`.
    pub fn skip_bios(&mut self, pc: u32) {
        self.reset();
        self.ctl = mode::SYSTEM;
        self.banked[3][0] = 0x0300_7FE0;
        self.banked[2][0] = 0x0300_7FA0;
        self.r[13] = 0x0300_7F00;
        self.r[15] = pc;
        self.empty = true;
    }

    /// Execute one instruction, or enter the IRQ exception first when the
    /// IRQ input is active and CPSR.I is clear.
    #[inline]
    pub fn step<B: Bus>(&mut self, bus: &mut B) {
        if self.empty {
            let pc = self.r[15];
            self.refill(bus, pc);
        }
        self.jumped = false;
        let thumb = self.ctl & T_BIT != 0;
        if self.ctl & I_BIT == 0 && bus.irq() {
            // The instruction in the execute stage is replaced by the
            // exception entry; its prefetch still happens.
            let next = self.r[15];
            if thumb {
                bus.fetch16(next, self.seq);
            } else {
                bus.fetch32(next, self.seq);
            }
            // LR = address of the next instruction + 4 (SUBS PC, LR, #4
            // returns to it).
            let lr = if thumb { next } else { next.wrapping_sub(4) };
            self.exception(bus, vector::IRQ, mode::IRQ, lr);
            return;
        }
        let op = self.pipe[0];
        self.pipe[0] = self.pipe[1];
        let at = self.r[15];
        if thumb {
            self.pipe[1] = bus.fetch16(at, self.seq) as u32;
            self.seq = true;
            self.exec_thumb(bus, op);
            if !self.jumped {
                self.r[15] = self.r[15].wrapping_add(2);
            }
        } else {
            self.pipe[1] = bus.fetch32(at, self.seq);
            self.seq = true;
            self.exec_arm(bus, op);
            if !self.jumped {
                self.r[15] = self.r[15].wrapping_add(4);
            }
        }
    }

    /// Address of the next instruction to execute.
    pub fn pc(&self) -> u32 {
        if self.empty {
            self.r[15]
        } else if self.ctl & T_BIT != 0 {
            self.r[15].wrapping_sub(4)
        } else {
            self.r[15].wrapping_sub(8)
        }
    }

    /// Register `i` (0..=15) of the current mode; r15 = `pc()`.
    pub fn reg(&self, i: usize) -> u32 {
        if i == 15 { self.pc() } else { self.r[i] }
    }

    /// Set register `i` of the current mode; writing r15 jumps there
    /// (the pipeline refills on the next step).
    pub fn set_reg(&mut self, i: usize, v: u32) {
        if i == 15 {
            self.r[15] = v;
            self.empty = true;
        } else {
            self.r[i] = v;
        }
    }

    pub fn cpsr(&self) -> u32 {
        (self.n as u32) << 31
            | (self.z as u32) << 30
            | (self.c as u32) << 29
            | (self.v as u32) << 28
            | self.ctl
    }

    /// Write the whole CPSR (mode switch included). Changing the T bit
    /// takes effect at the next pipeline refill (set r15 too).
    pub fn set_cpsr(&mut self, v: u32) {
        self.write_cpsr(v);
    }

    /// SPSR of the current mode (user/system have none: the CPSR).
    pub fn spsr(&self) -> u32 {
        match bank_of(self.ctl) {
            0 => self.cpsr(),
            b => self.spsr[b],
        }
    }

    /// Current mode field (CPSR bits 0..4).
    pub fn mode(&self) -> u32 {
        self.ctl & 0x1F
    }

    pub fn thumb(&self) -> bool {
        self.ctl & T_BIT != 0
    }

    /// Register `i` as seen in mode `m` (banked copies included).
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
            _ => self.reg(i),
        }
    }

    pub fn save(&self, w: &mut Writer) {
        for &x in &self.r {
            w.u32(x);
        }
        for b in &self.banked {
            w.u32(b[0]);
            w.u32(b[1]);
        }
        for &x in &self.fiq_hi {
            w.u32(x);
        }
        for &x in &self.usr_hi {
            w.u32(x);
        }
        for &x in &self.spsr {
            w.u32(x);
        }
        w.u32(self.cpsr());
        w.u32(self.pipe[0]);
        w.u32(self.pipe[1]);
        w.bool(self.empty);
        w.bool(self.seq);
    }

    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        for x in self.r.iter_mut() {
            *x = r.u32()?;
        }
        for b in self.banked.iter_mut() {
            b[0] = r.u32()?;
            b[1] = r.u32()?;
        }
        for x in self.fiq_hi.iter_mut() {
            *x = r.u32()?;
        }
        for x in self.usr_hi.iter_mut() {
            *x = r.u32()?;
        }
        for x in self.spsr.iter_mut() {
            *x = r.u32()?;
        }
        // Raw restore: the registers above are already those of the
        // saved mode, so no bank switch here.
        let cpsr = r.u32()?;
        self.set_flags(cpsr);
        self.ctl = cpsr & 0xFF;
        self.pipe[0] = r.u32()?;
        self.pipe[1] = r.u32()?;
        self.empty = r.bool()?;
        self.seq = r.bool()?;
        self.jumped = false;
        Ok(())
    }

    // ---- internals shared by the ARM and Thumb executors ----

    #[inline]
    fn set_flags(&mut self, v: u32) {
        self.n = v & 0x8000_0000 != 0;
        self.z = v & 0x4000_0000 != 0;
        self.c = v & 0x2000_0000 != 0;
        self.v = v & 0x1000_0000 != 0;
    }

    #[inline]
    fn set_nz(&mut self, v: u32) {
        self.n = (v as i32) < 0;
        self.z = v == 0;
    }

    /// Switch the register file to mode `m` (bank swap + mode field).
    fn switch_mode(&mut self, m: u32) {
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

    /// Full CPSR write: flags, control bits, mode switch.
    fn write_cpsr(&mut self, v: u32) {
        self.set_flags(v);
        self.switch_mode(v & 0x1F);
        self.ctl = v & 0xFF;
    }

    /// Restore CPSR from the current mode's SPSR (no-op in user/system).
    fn restore_cpsr(&mut self) {
        let b = bank_of(self.ctl);
        if b != 0 {
            let s = self.spsr[b];
            self.write_cpsr(s);
        }
    }

    /// r8..r14 of user mode, for the S-bit block transfers.
    fn user_reg(&self, i: usize) -> u32 {
        let b = bank_of(self.ctl);
        match i {
            8..=12 if b == 1 => self.usr_hi[i - 8],
            13 | 14 if b != 0 => self.banked[0][i - 13],
            _ => self.r[i],
        }
    }

    fn set_user_reg(&mut self, i: usize, v: u32) {
        let b = bank_of(self.ctl);
        match i {
            8..=12 if b == 1 => self.usr_hi[i - 8] = v,
            13 | 14 if b != 0 => self.banked[0][i - 13] = v,
            _ => self.r[i] = v,
        }
    }

    /// Fill the pipeline from `addr` (aligned for the current state):
    /// one non-sequential and one sequential fetch.
    #[inline]
    fn refill<B: Bus>(&mut self, bus: &mut B, addr: u32) {
        if self.ctl & T_BIT != 0 {
            let a = addr & !1;
            self.pipe[0] = bus.fetch16(a, false) as u32;
            self.pipe[1] = bus.fetch16(a.wrapping_add(2), true) as u32;
            self.r[15] = a.wrapping_add(4);
        } else {
            let a = addr & !3;
            self.pipe[0] = bus.fetch32(a, false);
            self.pipe[1] = bus.fetch32(a.wrapping_add(4), true);
            self.r[15] = a.wrapping_add(8);
        }
        self.seq = true;
        self.empty = false;
    }

    /// Write r15 from an instruction: refill at the new address.
    #[inline]
    fn jump<B: Bus>(&mut self, bus: &mut B, addr: u32) {
        self.refill(bus, addr);
        self.jumped = true;
    }

    /// Exception entry: save CPSR into the target mode's SPSR, switch
    /// mode, LR = `lr`, ARM state, IRQ disabled (FIQ too for FIQ and
    /// reset), jump to the vector.
    fn exception<B: Bus>(&mut self, bus: &mut B, vec: u32, m: u32, lr: u32) {
        let old = self.cpsr();
        self.switch_mode(m);
        self.spsr[bank_of(m)] = old;
        self.r[14] = lr;
        self.ctl = (self.ctl & !T_BIT) | I_BIT;
        if m == mode::FIQ || vec == vector::RESET {
            self.ctl |= F_BIT;
        }
        self.jump(bus, vec);
    }

    /// Enter the FIQ exception if CPSR.F is clear (the GBA has no FIQ
    /// source; provided for completeness). Call between steps.
    pub fn fiq<B: Bus>(&mut self, bus: &mut B) {
        if self.ctl & F_BIT != 0 {
            return;
        }
        if self.empty {
            let pc = self.r[15];
            self.refill(bus, pc);
        }
        let lr = if self.thumb() {
            self.r[15]
        } else {
            self.r[15].wrapping_sub(4)
        };
        self.exception(bus, vector::FIQ, mode::FIQ, lr);
    }

    /// Undefined instruction: LR = the following instruction.
    fn undefined<B: Bus>(&mut self, bus: &mut B) {
        let lr = self.next_after_current();
        self.exception(bus, vector::UNDEFINED, mode::UNDEFINED, lr);
    }

    /// Address of the instruction after the executing one.
    #[inline]
    fn next_after_current(&self) -> u32 {
        if self.thumb() {
            self.r[15].wrapping_sub(2)
        } else {
            self.r[15].wrapping_sub(4)
        }
    }

    /// SWI with function number `n`; `op` is the instruction itself (for
    /// `Swi::Repeat`).
    fn software_interrupt<B: Bus>(&mut self, bus: &mut B, n: u8, op: u32) {
        let mut regs = [self.r[0], self.r[1], self.r[2], self.r[3]];
        match bus.swi(n, &mut regs) {
            Swi::Exception => {
                let lr = self.next_after_current();
                self.exception(bus, vector::SWI, mode::SUPERVISOR, lr);
            }
            Swi::Done => self.r[..4].copy_from_slice(&regs),
            Swi::Repeat => {
                self.r[..4].copy_from_slice(&regs);
                // Put the SWI back into the execute slot; r15 stays, so
                // the next step re-executes it (the prefetched word is
                // dropped and fetched again).
                self.pipe[1] = self.pipe[0];
                self.pipe[0] = op;
                self.jumped = true;
            }
            Swi::Reset(pc) => {
                self.skip_bios(pc);
                self.r[..4].copy_from_slice(&regs);
                self.jumped = true;
            }
        }
    }

    // ---- ALU helpers ----

    #[inline]
    fn cond(&self, c: u32) -> bool {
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
            0xE => true,
            _ => false,
        }
    }

    /// a + b + carry, flags when `set`.
    #[inline]
    fn adc(&mut self, a: u32, b: u32, carry: bool, set: bool) -> u32 {
        let wide = a as u64 + b as u64 + carry as u64;
        let r = wide as u32;
        if set {
            self.set_nz(r);
            self.c = wide > 0xFFFF_FFFF;
            self.v = (!(a ^ b) & (a ^ r)) >> 31 != 0;
        }
        r
    }

    /// a - b - !carry (carry = no borrow), flags when `set`.
    #[inline]
    fn sbc(&mut self, a: u32, b: u32, carry: bool, set: bool) -> u32 {
        self.adc(a, !b, carry, set)
    }

    // ---- data access helpers (misaligned rules applied here) ----

    /// LDR: aligned word read, rotated by the low address bits.
    #[inline]
    fn load32<B: Bus>(bus: &mut B, addr: u32, seq: bool) -> u32 {
        bus.read32(addr, seq).rotate_right((addr & 3) * 8)
    }

    /// LDRH: aligned halfword; an odd address rotates it by 8.
    #[inline]
    fn load16<B: Bus>(bus: &mut B, addr: u32) -> u32 {
        (bus.read16(addr, false) as u32).rotate_right((addr & 1) * 8)
    }

    /// LDRSH: sign-extended halfword; an odd address loads the signed
    /// byte instead.
    #[inline]
    fn load16s<B: Bus>(bus: &mut B, addr: u32) -> u32 {
        if addr & 1 != 0 {
            bus.read8(addr, false) as i8 as i32 as u32
        } else {
            bus.read16(addr, false) as i16 as i32 as u32
        }
    }

    #[inline]
    fn load8s<B: Bus>(bus: &mut B, addr: u32) -> u32 {
        bus.read8(addr, false) as i8 as i32 as u32
    }

    /// LDM / STM core shared by both instruction sets. `list` is the
    /// 16-bit register list (empty = r15 with a 0x40-byte span), `pre` /
    /// `up` the addressing mode, `user` = S bit.
    #[allow(clippy::too_many_arguments)]
    fn block<B: Bus>(
        &mut self,
        bus: &mut B,
        rn: usize,
        list: u32,
        pre: bool,
        up: bool,
        wb: bool,
        load: bool,
        user: bool,
    ) {
        let base = self.r[rn];
        let (list, span) = if list == 0 {
            (0x8000, 0x40)
        } else {
            (list, list.count_ones() * 4)
        };
        let (mut addr, new_base) = match (pre, up) {
            (false, true) => (base, base.wrapping_add(span)),
            (true, true) => (base.wrapping_add(4), base.wrapping_add(span)),
            (false, false) => (
                base.wrapping_sub(span).wrapping_add(4),
                base.wrapping_sub(span),
            ),
            (true, false) => (base.wrapping_sub(span), base.wrapping_sub(span)),
        };
        let mut bits = list;
        let mut seq = false;
        if load {
            // ARMv4: a base register in the list takes the loaded value
            // (the writeback is dropped).
            if wb && list & (1 << rn) == 0 {
                self.r[rn] = new_base;
            }
            let with_pc = list & 0x8000 != 0;
            let user_bank = user && !with_pc;
            let mut pc = 0;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let v = bus.read32(addr & !3, seq);
                seq = true;
                addr = addr.wrapping_add(4);
                if i == 15 {
                    pc = v;
                } else if user_bank {
                    self.set_user_reg(i, v);
                } else {
                    self.r[i] = v;
                }
            }
            bus.idle(1);
            if with_pc {
                if user {
                    self.restore_cpsr();
                }
                self.jump(bus, pc);
            }
        } else {
            let first = list.trailing_zeros() as usize;
            let pc_store = self.r[15].wrapping_add(if self.thumb() { 2 } else { 4 });
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                // A base stored after the first slot shows the written
                // back value.
                let v = if i == 15 {
                    pc_store
                } else if i == rn && wb && i != first {
                    new_base
                } else if user {
                    self.user_reg(i)
                } else {
                    self.r[i]
                };
                bus.write32(addr & !3, v, seq);
                seq = true;
                addr = addr.wrapping_add(4);
            }
            if wb {
                self.r[rn] = new_base;
            }
            self.seq = false;
        }
    }
}

/// Barrel shifter, shift amount from an instruction immediate (0..31,
/// with the LSR #32 / ASR #32 / RRX encodings of amount 0). Returns
/// (value, carry out).
#[inline]
fn shift_imm(kind: u32, amount: u32, v: u32, c: bool) -> (u32, bool) {
    match kind {
        0 => {
            if amount == 0 {
                (v, c)
            } else {
                (v << amount, (v >> (32 - amount)) & 1 != 0)
            }
        }
        1 => {
            if amount == 0 {
                (0, v >> 31 != 0)
            } else {
                (v >> amount, (v >> (amount - 1)) & 1 != 0)
            }
        }
        2 => {
            if amount == 0 {
                (((v as i32) >> 31) as u32, v >> 31 != 0)
            } else {
                (((v as i32) >> amount) as u32, (v >> (amount - 1)) & 1 != 0)
            }
        }
        _ => {
            if amount == 0 {
                ((c as u32) << 31 | v >> 1, v & 1 != 0)
            } else {
                (v.rotate_right(amount), (v >> (amount - 1)) & 1 != 0)
            }
        }
    }
}

/// Barrel shifter, amount from a register's low byte (0..255).
#[inline]
fn shift_reg(kind: u32, amount: u32, v: u32, c: bool) -> (u32, bool) {
    if amount == 0 {
        return (v, c);
    }
    match kind {
        0 => match amount {
            1..=31 => (v << amount, (v >> (32 - amount)) & 1 != 0),
            32 => (0, v & 1 != 0),
            _ => (0, false),
        },
        1 => match amount {
            1..=31 => (v >> amount, (v >> (amount - 1)) & 1 != 0),
            32 => (0, v >> 31 != 0),
            _ => (0, false),
        },
        2 => {
            if amount < 32 {
                (((v as i32) >> amount) as u32, (v >> (amount - 1)) & 1 != 0)
            } else {
                (((v as i32) >> 31) as u32, v >> 31 != 0)
            }
        }
        _ => {
            let r = amount & 31;
            if r == 0 {
                (v, v >> 31 != 0)
            } else {
                (v.rotate_right(r), (v >> (r - 1)) & 1 != 0)
            }
        }
    }
}

/// Internal cycles of the multiplier array for operand `v`: it stops
/// after the 8-bit stage where the remaining upper bits are all zero
/// (or, for `signed`, all one).
#[inline]
fn mul_cycles(v: u32, signed: bool) -> u32 {
    let x = if signed && (v as i32) < 0 { !v } else { v };
    if x >> 8 == 0 {
        1
    } else if x >> 16 == 0 {
        2
    } else if x >> 24 == 0 {
        3
    } else {
        4
    }
}

#[cfg(test)]
mod tests;
