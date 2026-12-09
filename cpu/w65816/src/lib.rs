//! WDC 65C816 core (the Ricoh 5A22's CPU), stepped one bus cycle at a
//! time.
//!
//! Every `Bus::read` / `Bus::write` / `Bus::idle` is one CPU cycle, in
//! the order the chip issues them: the direct-page penalty cycle when
//! D's low byte is non-zero, index-crossing cycles, the second byte of
//! 16-bit operands, the internal operation of read-modify-write (a
//! second write of the unmodified value in emulation mode), stack and
//! vector accesses. The bus decides each cycle's length.
//!
//! Interrupts are polled like the 6502: the NMI input is edge detected
//! every cycle, IRQ is a level, and the decision is made from what was
//! seen before an instruction's last cycle.

use aruan_snap::{Reader, Result, Writer};

pub mod flag {
    pub const C: u8 = 0x01;
    pub const Z: u8 = 0x02;
    pub const I: u8 = 0x04;
    pub const D: u8 = 0x08;
    /// Native mode: 8-bit index registers.
    pub const X: u8 = 0x10;
    /// Native mode: 8-bit accumulator / memory.
    pub const M: u8 = 0x20;
    pub const V: u8 = 0x40;
    pub const N: u8 = 0x80;
    /// Emulation mode: break flag (pushed copy only).
    pub const B: u8 = 0x10;
}

/// Interrupt vectors (bank 0).
pub mod vector {
    pub const COP_N: u16 = 0xFFE4;
    pub const BRK_N: u16 = 0xFFE6;
    pub const ABORT_N: u16 = 0xFFE8;
    pub const NMI_N: u16 = 0xFFEA;
    pub const IRQ_N: u16 = 0xFFEE;
    pub const COP_E: u16 = 0xFFF4;
    pub const ABORT_E: u16 = 0xFFF8;
    pub const NMI_E: u16 = 0xFFFA;
    pub const RESET: u16 = 0xFFFC;
    pub const IRQ_E: u16 = 0xFFFE;
}

/// The CPU's view of the system. Each call is one bus cycle.
pub trait Bus {
    /// One memory cycle at 24-bit `addr` (bank << 16 | offset). The bus
    /// decides the cycle's length.
    fn read(&mut self, addr: u32) -> u8;
    fn write(&mut self, addr: u32, value: u8);
    /// One internal-operation cycle (no bus access).
    fn idle(&mut self);
    /// Line levels sampled after each cycle (NMI is edge-detected by
    /// the core, IRQ is a level).
    fn nmi_line(&self) -> bool;
    fn irq_line(&self) -> bool;
}

/// An effective address. `dp` marks bank-0 direct-page/stack accesses
/// whose second byte wraps within the bank instead of carrying.
#[derive(Clone, Copy)]
struct Ea {
    addr: u32,
    dp: bool,
}

impl Ea {
    fn long(addr: u32) -> Self {
        Self {
            addr: addr & 0xFF_FFFF,
            dp: false,
        }
    }
    fn bank0(addr: u16) -> Self {
        Self {
            addr: addr as u32,
            dp: true,
        }
    }
    fn next(self) -> u32 {
        if self.dp {
            (self.addr as u16).wrapping_add(1) as u32
        } else {
            (self.addr + 1) & 0xFF_FFFF
        }
    }
}

/// Operand addressing for the regular opcode groups.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Am {
    Imm,
    Dp,
    DpX,
    DpY,
    Abs,
    AbsX,
    AbsY,
    Long,
    LongX,
    Ind,
    IndX,
    IndY,
    IndL,
    IndLY,
    Sr,
    SrY,
}

type Alu = fn(&mut Cpu, u16, bool) -> u16;

#[derive(Clone, Debug)]
pub struct Cpu {
    /// Accumulator (C). In 8-bit mode the high byte is B.
    pub a: u16,
    pub x: u16,
    pub y: u16,
    pub s: u16,
    /// Direct page register.
    pub d: u16,
    /// Data bank.
    pub db: u8,
    /// Program bank.
    pub pb: u8,
    pub pc: u16,
    pub p: u8,
    /// Emulation mode (6502 compatibility).
    pub e: bool,
    /// Halted by STP until reset.
    pub stopped: bool,
    /// Halted by WAI until an interrupt line is asserted.
    pub waiting: bool,
    /// Cycles executed since power-on.
    pub cycles: u64,
    nmi_level: bool,
    nmi_edge: bool,
    nmi_edge_prev: bool,
    irq_now: bool,
    irq_prev: bool,
    take_nmi: bool,
    take_irq: bool,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Self {
        Self {
            a: 0,
            x: 0,
            y: 0,
            s: 0x01FF,
            d: 0,
            db: 0,
            pb: 0,
            pc: 0,
            p: flag::M | flag::X | flag::I,
            e: true,
            stopped: false,
            waiting: false,
            cycles: 0,
            nmi_level: false,
            nmi_edge: false,
            nmi_edge_prev: false,
            irq_now: false,
            irq_prev: false,
            take_nmi: false,
            take_irq: false,
        }
    }

    /// Reset: emulation mode, D = 0, DB = PB = 0, 8-bit registers, I
    /// set, decimal cleared, S in page 1, PC from 0xFFFC. Three
    /// suppressed stack cycles precede the vector fetch.
    pub fn reset<B: Bus>(&mut self, bus: &mut B) {
        self.stopped = false;
        self.waiting = false;
        self.e = true;
        self.d = 0;
        self.db = 0;
        self.pb = 0;
        self.p = (self.p | flag::M | flag::X | flag::I) & !flag::D;
        self.x &= 0xFF;
        self.y &= 0xFF;
        self.s = 0x0100 | (self.s & 0xFF);
        self.io(bus);
        self.io(bus);
        for _ in 0..3 {
            let s = self.s;
            self.read(bus, s as u32);
            self.s = 0x0100 | (s.wrapping_sub(1) & 0xFF);
        }
        let lo = self.read(bus, vector::RESET as u32);
        let hi = self.read(bus, vector::RESET as u32 + 1);
        self.pc = u16::from_le_bytes([lo, hi]);
        self.nmi_edge = false;
        self.nmi_edge_prev = false;
        self.irq_prev = false;
        self.take_nmi = false;
        self.take_irq = false;
    }

    /// Run one instruction (or an interrupt sequence, or one cycle of
    /// a WAI/STP halt). Block moves run one byte per call. Returns the
    /// cycles it took.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        let start = self.cycles;
        if self.stopped {
            self.io(bus);
            return 1;
        }
        if self.waiting {
            self.io(bus);
            // Any asserted line ends the wait, even an IRQ masked by I
            // (which then just resumes execution).
            if self.nmi_edge || bus.irq_line() {
                self.waiting = false;
                self.take_nmi = self.nmi_edge;
                self.take_irq = self.irq_now;
            }
            return (self.cycles - start) as u32;
        }
        if self.take_nmi || self.take_irq {
            self.hw_interrupt(bus);
        } else {
            self.execute(bus);
            self.poll();
        }
        (self.cycles - start) as u32
    }

    // ---- bus cycles + interrupt sampling ----

    fn sample<B: Bus>(&mut self, bus: &B) {
        let nmi = bus.nmi_line();
        self.nmi_edge_prev = self.nmi_edge;
        if nmi && !self.nmi_level {
            self.nmi_edge = true;
        }
        self.nmi_level = nmi;
        self.irq_prev = self.irq_now;
        self.irq_now = bus.irq_line() && self.p & flag::I == 0;
    }

    #[inline]
    fn read<B: Bus>(&mut self, bus: &mut B, addr: u32) -> u8 {
        let v = bus.read(addr);
        self.cycles += 1;
        self.sample(bus);
        v
    }

    #[inline]
    fn write<B: Bus>(&mut self, bus: &mut B, addr: u32, v: u8) {
        bus.write(addr, v);
        self.cycles += 1;
        self.sample(bus);
    }

    #[inline]
    fn io<B: Bus>(&mut self, bus: &mut B) {
        bus.idle();
        self.cycles += 1;
        self.sample(bus);
    }

    /// The decision made at an instruction's end, from the state seen
    /// before its final cycle.
    fn poll(&mut self) {
        self.take_nmi = self.nmi_edge_prev;
        self.take_irq = self.irq_prev;
    }

    fn fetch<B: Bus>(&mut self, bus: &mut B) -> u8 {
        let pc = self.pc;
        self.pc = pc.wrapping_add(1);
        self.read(bus, (self.pb as u32) << 16 | pc as u32)
    }

    fn fetch16<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let lo = self.fetch(bus);
        let hi = self.fetch(bus);
        u16::from_le_bytes([lo, hi])
    }

    // ---- width / flags ----

    #[inline]
    fn m16(&self) -> bool {
        self.p & flag::M == 0
    }

    #[inline]
    fn x16(&self) -> bool {
        self.p & flag::X == 0
    }

    fn set(&mut self, f: u8, on: bool) {
        if on {
            self.p |= f;
        } else {
            self.p &= !f;
        }
    }

    fn nz(&mut self, v: u16, wide: bool) {
        let (zero, neg) = if wide {
            (v == 0, v & 0x8000 != 0)
        } else {
            (v & 0xFF == 0, v & 0x80 != 0)
        };
        self.p = (self.p & !(flag::N | flag::Z))
            | if neg { flag::N } else { 0 }
            | if zero { flag::Z } else { 0 };
    }

    /// Write P, applying the mode's forced bits: emulation keeps M and
    /// X set; 8-bit index mode clears the index high bytes.
    fn set_p(&mut self, v: u8) {
        self.p = if self.e { v | flag::M | flag::X } else { v };
        if self.p & flag::X != 0 {
            self.x &= 0xFF;
            self.y &= 0xFF;
        }
    }

    fn set_a(&mut self, v: u16) {
        if self.m16() {
            self.a = v;
        } else {
            self.a = (self.a & 0xFF00) | (v & 0xFF);
        }
    }

    fn set_e(&mut self, e: bool) {
        self.e = e;
        if e {
            self.p |= flag::M | flag::X;
            self.x &= 0xFF;
            self.y &= 0xFF;
            self.s = 0x0100 | (self.s & 0xFF);
        }
    }

    // ---- stack ----

    /// Push in the original 6502 style: in emulation mode S stays in
    /// page 1.
    fn push<B: Bus>(&mut self, bus: &mut B, v: u8) {
        let s = if self.e {
            0x0100 | (self.s & 0xFF)
        } else {
            self.s
        };
        self.write(bus, s as u32, v);
        self.s = if self.e {
            0x0100 | (s.wrapping_sub(1) & 0xFF)
        } else {
            s.wrapping_sub(1)
        };
    }

    fn pull<B: Bus>(&mut self, bus: &mut B) -> u8 {
        self.s = if self.e {
            0x0100 | (self.s.wrapping_add(1) & 0xFF)
        } else {
            self.s.wrapping_add(1)
        };
        let s = self.s;
        self.read(bus, s as u32)
    }

    /// Push for the 65C816-only instructions: the address is the full
    /// 16-bit S, which may leave page 1 in emulation mode; S is put back
    /// into page 1 when the instruction ends (`fix_s`).
    fn push_n<B: Bus>(&mut self, bus: &mut B, v: u8) {
        let s = self.s;
        self.write(bus, s as u32, v);
        self.s = s.wrapping_sub(1);
    }

    fn pull_n<B: Bus>(&mut self, bus: &mut B) -> u8 {
        self.s = self.s.wrapping_add(1);
        let s = self.s;
        self.read(bus, s as u32)
    }

    fn fix_s(&mut self) {
        if self.e {
            self.s = 0x0100 | (self.s & 0xFF);
        }
    }

    // ---- interrupts ----

    /// Pushes and vector fetch shared by BRK, COP, IRQ and NMI.
    fn enter<B: Bus>(&mut self, bus: &mut B, vec: u16, p: u8) {
        if !self.e {
            let pb = self.pb;
            self.push(bus, pb);
        }
        let pc = self.pc;
        self.push(bus, (pc >> 8) as u8);
        self.push(bus, pc as u8);
        self.push(bus, p);
        self.p = (self.p | flag::I) & !flag::D;
        self.pb = 0;
        let lo = self.read(bus, vec as u32);
        let hi = self.read(bus, vec as u32 + 1);
        self.pc = u16::from_le_bytes([lo, hi]);
    }

    fn hw_interrupt<B: Bus>(&mut self, bus: &mut B) {
        // The opcode fetch happens and is discarded; PC is not advanced.
        let at = (self.pb as u32) << 16 | self.pc as u32;
        self.read(bus, at);
        self.io(bus);
        let nmi = self.take_nmi;
        if nmi {
            self.nmi_edge = false;
        }
        let vec = match (nmi, self.e) {
            (true, false) => vector::NMI_N,
            (true, true) => vector::NMI_E,
            (false, false) => vector::IRQ_N,
            (false, true) => vector::IRQ_E,
        };
        // Emulation mode pushes P with the break bit clear.
        let p = if self.e { self.p & !flag::B } else { self.p };
        self.enter(bus, vec, p);
        // The handler's first instruction runs before another
        // interrupt is taken.
        self.take_nmi = false;
        self.take_irq = false;
        self.nmi_edge_prev = false;
        self.irq_prev = false;
    }

    fn software_interrupt<B: Bus>(&mut self, bus: &mut B, cop: bool) {
        self.fetch(bus); // signature byte
        let vec = match (cop, self.e) {
            (true, false) => vector::COP_N,
            (true, true) => vector::COP_E,
            (false, false) => vector::BRK_N,
            (false, true) => vector::IRQ_E,
        };
        let p = if self.e { self.p | flag::B } else { self.p };
        self.enter(bus, vec, p);
    }

    // ---- addressing ----

    /// Fetch a direct-page offset, with the extra cycle when DL != 0.
    fn dp_offset<B: Bus>(&mut self, bus: &mut B) -> u8 {
        let o = self.fetch(bus);
        if self.d & 0xFF != 0 {
            self.io(bus);
        }
        o
    }

    /// Direct-page address `offset` (already indexed, may exceed 8
    /// bits). In emulation mode with DL = 0 the 6502 zero-page wrap
    /// applies.
    fn dp_addr(&self, offset: u16) -> u16 {
        if self.e && self.d & 0xFF == 0 {
            self.d | (offset & 0xFF)
        } else {
            self.d.wrapping_add(offset)
        }
    }

    /// Read a 16-bit pointer from direct page at `offset`.
    fn dp_ptr<B: Bus>(&mut self, bus: &mut B, offset: u16) -> u16 {
        let a0 = self.dp_addr(offset);
        let a1 = self.dp_addr(offset.wrapping_add(1));
        let lo = self.read(bus, a0 as u32);
        let hi = self.read(bus, a1 as u32);
        u16::from_le_bytes([lo, hi])
    }

    /// Index `base` by `i`; the extra cycle happens on a page crossing,
    /// always for 16-bit index registers, and always when `always`.
    fn indexed<B: Bus>(&mut self, bus: &mut B, base: u32, i: u16, always: bool) -> Ea {
        let ea = (base + i as u32) & 0xFF_FFFF;
        if always || self.x16() || (base ^ ea) & 0xFF_FF00 != 0 {
            self.io(bus);
        }
        Ea::long(ea)
    }

    fn data_bank(&self) -> u32 {
        (self.db as u32) << 16
    }

    /// Address-phase cycles for `am`; `write` forces the index cycle.
    fn ea<B: Bus>(&mut self, bus: &mut B, am: Am, write: bool) -> Ea {
        match am {
            Am::Imm => unreachable!(),
            Am::Dp => {
                let o = self.dp_offset(bus);
                Ea::bank0(self.d.wrapping_add(o as u16))
            }
            Am::DpX | Am::DpY => {
                let o = self.dp_offset(bus);
                self.io(bus);
                let i = if am == Am::DpX { self.x } else { self.y };
                Ea::bank0(self.dp_addr((o as u16).wrapping_add(i)))
            }
            Am::Abs => {
                let a = self.fetch16(bus);
                Ea::long(self.data_bank() | a as u32)
            }
            Am::AbsX | Am::AbsY => {
                let a = self.fetch16(bus);
                let i = if am == Am::AbsX { self.x } else { self.y };
                let base = self.data_bank() | a as u32;
                self.indexed(bus, base, i, write)
            }
            Am::Long | Am::LongX => {
                let a = self.fetch16(bus);
                let b = self.fetch(bus);
                let base = (b as u32) << 16 | a as u32;
                let i = if am == Am::LongX { self.x as u32 } else { 0 };
                Ea::long(base + i)
            }
            Am::Ind => {
                let o = self.dp_offset(bus);
                let p = self.dp_ptr(bus, o as u16);
                Ea::long(self.data_bank() | p as u32)
            }
            Am::IndX => {
                let o = self.dp_offset(bus);
                self.io(bus);
                let off = (o as u16).wrapping_add(self.x);
                let p = if self.e && self.d & 0xFF != 0 {
                    // Emulation mode, DL != 0: the pointer's low byte comes
                    // from D + d + X unwrapped, but the +1 for its high
                    // byte wraps within that page.
                    let a0 = self.d.wrapping_add(off);
                    let a1 = (a0 & 0xFF00) | (a0.wrapping_add(1) & 0xFF);
                    let lo = self.read(bus, a0 as u32);
                    let hi = self.read(bus, a1 as u32);
                    u16::from_le_bytes([lo, hi])
                } else {
                    self.dp_ptr(bus, off)
                };
                Ea::long(self.data_bank() | p as u32)
            }
            Am::IndY => {
                let o = self.dp_offset(bus);
                let p = self.dp_ptr(bus, o as u16);
                let base = self.data_bank() | p as u32;
                let y = self.y;
                self.indexed(bus, base, y, write)
            }
            Am::IndL | Am::IndLY => {
                let o = self.dp_offset(bus) as u16;
                // Long pointers are new to the 65C816: no page wrap.
                let a = self.d.wrapping_add(o);
                let lo = self.read(bus, a as u32);
                let hi = self.read(bus, a.wrapping_add(1) as u32);
                let bank = self.read(bus, a.wrapping_add(2) as u32);
                let base = (bank as u32) << 16 | u16::from_le_bytes([lo, hi]) as u32;
                let i = if am == Am::IndLY { self.y as u32 } else { 0 };
                Ea::long(base + i)
            }
            Am::Sr => {
                let o = self.fetch(bus);
                self.io(bus);
                Ea::bank0(self.s.wrapping_add(o as u16))
            }
            Am::SrY => {
                let o = self.fetch(bus);
                self.io(bus);
                let a = self.s.wrapping_add(o as u16);
                let lo = self.read(bus, a as u32);
                let hi = self.read(bus, a.wrapping_add(1) as u32);
                self.io(bus);
                let base = self.data_bank() | u16::from_le_bytes([lo, hi]) as u32;
                Ea::long(base + self.y as u32)
            }
        }
    }

    /// Read an operand of `wide` width (immediate included).
    fn operand<B: Bus>(&mut self, bus: &mut B, am: Am, wide: bool) -> u16 {
        if am == Am::Imm {
            let lo = self.fetch(bus) as u16;
            return if wide {
                lo | (self.fetch(bus) as u16) << 8
            } else {
                lo
            };
        }
        let ea = self.ea(bus, am, false);
        self.fetch_ea(bus, ea, wide)
    }

    fn fetch_ea<B: Bus>(&mut self, bus: &mut B, ea: Ea, wide: bool) -> u16 {
        let lo = self.read(bus, ea.addr) as u16;
        if wide {
            lo | (self.read(bus, ea.next()) as u16) << 8
        } else {
            lo
        }
    }

    fn store<B: Bus>(&mut self, bus: &mut B, ea: Ea, v: u16, wide: bool) {
        self.write(bus, ea.addr, v as u8);
        if wide {
            self.write(bus, ea.next(), (v >> 8) as u8);
        }
    }

    /// Read-modify-write: read, internal cycle (emulation mode writes
    /// the unmodified value back instead), then write high before low.
    fn rmw<B: Bus>(&mut self, bus: &mut B, am: Am, f: Alu) {
        let wide = self.m16();
        let ea = self.ea(bus, am, true);
        let v = self.fetch_ea(bus, ea, wide);
        if self.e {
            self.write(bus, ea.addr, v as u8);
        } else {
            self.io(bus);
        }
        let r = f(self, v, wide);
        if wide {
            self.write(bus, ea.next(), (r >> 8) as u8);
        }
        self.write(bus, ea.addr, r as u8);
    }

    // ---- ALU ----

    /// Binary or BCD add of `v` (already complemented for subtract).
    fn add(&mut self, v: u16, sub: bool) {
        let wide = self.m16();
        let (mask, sign) = if wide {
            (0xFFFFu32, 0x8000u32)
        } else {
            (0xFF, 0x80)
        };
        let a = self.a as u32 & mask;
        let v = v as u32 & mask;
        let c = (self.p & flag::C) as u32;
        let r;
        if self.p & flag::D != 0 {
            let digits = if wide { 4 } else { 2 };
            let mut carry = c;
            let mut out = 0u32;
            let mut pre = 0u32;
            for i in 0..digits {
                let sh = i * 4;
                let mut s = (a >> sh & 0xF) + (v >> sh & 0xF) + carry;
                // Overflow reflects the sum before the top digit's
                // decimal adjust.
                pre = out | s << sh;
                if sub {
                    carry = (s > 0xF) as u32;
                    if carry == 0 {
                        s = s.wrapping_sub(6);
                    }
                } else {
                    if s > 9 {
                        s += 6;
                    }
                    carry = (s > 0xF) as u32;
                }
                out |= (s & 0xF) << sh;
            }
            self.set(flag::V, !(a ^ v) & (a ^ pre) & sign != 0);
            self.set(flag::C, carry != 0);
            r = out;
        } else {
            let s = a + v + c;
            self.set(flag::V, !(a ^ v) & (a ^ s) & sign != 0);
            self.set(flag::C, s > mask);
            r = s & mask;
        }
        self.set_a(r as u16);
        self.nz(r as u16, wide);
    }

    fn compare(&mut self, r: u16, v: u16, wide: bool) {
        let (r, v) = if wide { (r, v) } else { (r & 0xFF, v & 0xFF) };
        self.set(flag::C, r >= v);
        self.nz(r.wrapping_sub(v), wide);
    }

    fn bit(&mut self, v: u16, imm: bool) {
        let wide = self.m16();
        let (z, n, o) = if wide {
            (self.a & v == 0, v & 0x8000 != 0, v & 0x4000 != 0)
        } else {
            (self.a & v & 0xFF == 0, v & 0x80 != 0, v & 0x40 != 0)
        };
        self.set(flag::Z, z);
        // Immediate BIT only affects Z.
        if !imm {
            self.set(flag::N, n);
            self.set(flag::V, o);
        }
    }

    fn top(wide: bool) -> u16 {
        if wide { 0x8000 } else { 0x80 }
    }

    fn op_asl(&mut self, v: u16, wide: bool) -> u16 {
        self.set(flag::C, v & Self::top(wide) != 0);
        let r = v << 1;
        self.nz(r, wide);
        r
    }

    fn op_lsr(&mut self, v: u16, wide: bool) -> u16 {
        let v = if wide { v } else { v & 0xFF };
        self.set(flag::C, v & 1 != 0);
        let r = v >> 1;
        self.nz(r, wide);
        r
    }

    fn op_rol(&mut self, v: u16, wide: bool) -> u16 {
        let c = (self.p & flag::C) as u16;
        self.set(flag::C, v & Self::top(wide) != 0);
        let r = v << 1 | c;
        self.nz(r, wide);
        r
    }

    fn op_ror(&mut self, v: u16, wide: bool) -> u16 {
        let v = if wide { v } else { v & 0xFF };
        let c = (self.p & flag::C) as u16;
        self.set(flag::C, v & 1 != 0);
        let r = v >> 1 | c * Self::top(wide);
        self.nz(r, wide);
        r
    }

    fn op_inc(&mut self, v: u16, wide: bool) -> u16 {
        let r = v.wrapping_add(1);
        self.nz(r, wide);
        r
    }

    fn op_dec(&mut self, v: u16, wide: bool) -> u16 {
        let r = v.wrapping_sub(1);
        self.nz(r, wide);
        r
    }

    fn op_tsb(&mut self, v: u16, wide: bool) -> u16 {
        let a = if wide { self.a } else { self.a & 0xFF };
        self.set(flag::Z, v & a == 0);
        v | a
    }

    fn op_trb(&mut self, v: u16, wide: bool) -> u16 {
        let a = if wide { self.a } else { self.a & 0xFF };
        self.set(flag::Z, v & a == 0);
        v & !a
    }

    /// Accumulator-mode shift/inc/dec: opcode + internal cycle.
    fn acc_op<B: Bus>(&mut self, bus: &mut B, f: Alu) {
        self.io(bus);
        let wide = self.m16();
        let r = f(self, self.a, wide);
        self.set_a(r);
    }

    fn set_index(&mut self, v: u16) -> u16 {
        let wide = self.x16();
        let r = if wide { v } else { v & 0xFF };
        self.nz(r, wide);
        r
    }

    fn branch<B: Bus>(&mut self, bus: &mut B, cond: bool) {
        let off = self.fetch(bus) as i8;
        if cond {
            let old = self.pc;
            let new = old.wrapping_add(off as u16);
            self.io(bus);
            if self.e && (old ^ new) & 0xFF00 != 0 {
                self.io(bus);
            }
            self.pc = new;
        }
    }

    /// The regular-group operand mode of opcodes `xxxxxx01`, `xxxxxx11`
    /// and `xxx10010`.
    fn group1_mode(op: u8) -> Am {
        match op & 0x1F {
            0x01 => Am::IndX,
            0x03 => Am::Sr,
            0x05 => Am::Dp,
            0x07 => Am::IndL,
            0x09 => Am::Imm,
            0x0D => Am::Abs,
            0x0F => Am::Long,
            0x11 => Am::IndY,
            0x12 => Am::Ind,
            0x13 => Am::SrY,
            0x15 => Am::DpX,
            0x17 => Am::IndLY,
            0x19 => Am::AbsY,
            0x1D => Am::AbsX,
            _ => Am::LongX,
        }
    }

    fn execute<B: Bus>(&mut self, bus: &mut B) {
        let op = self.fetch(bus);
        match op {
            // ---- regular accumulator group (BIT #imm excluded) ----
            _ if op != 0x89 && (op & 0x01 == 0x01 && op & 0x0F != 0x0B || op & 0x1F == 0x12) => {
                let am = Self::group1_mode(op);
                let wide = self.m16();
                match op >> 5 {
                    4 => {
                        // STA
                        let ea = self.ea(bus, am, true);
                        let a = self.a;
                        self.store(bus, ea, a, wide);
                    }
                    k => {
                        let v = self.operand(bus, am, wide);
                        match k {
                            0 => {
                                let r = self.a | v;
                                self.set_a(r);
                                self.nz(r, wide);
                            }
                            1 => {
                                let r = self.a & v;
                                self.set_a(r);
                                self.nz(r, wide);
                            }
                            2 => {
                                let r = self.a ^ v;
                                self.set_a(r);
                                self.nz(r, wide);
                            }
                            3 => self.add(v, false),
                            5 => {
                                self.set_a(v);
                                self.nz(v, wide);
                            }
                            6 => self.compare(self.a, v, wide),
                            _ => self.add(!v, true),
                        }
                    }
                }
            }

            // ---- read-modify-write ----
            0x06 => self.rmw(bus, Am::Dp, Self::op_asl),
            0x0E => self.rmw(bus, Am::Abs, Self::op_asl),
            0x16 => self.rmw(bus, Am::DpX, Self::op_asl),
            0x1E => self.rmw(bus, Am::AbsX, Self::op_asl),
            0x0A => self.acc_op(bus, Self::op_asl),
            0x26 => self.rmw(bus, Am::Dp, Self::op_rol),
            0x2E => self.rmw(bus, Am::Abs, Self::op_rol),
            0x36 => self.rmw(bus, Am::DpX, Self::op_rol),
            0x3E => self.rmw(bus, Am::AbsX, Self::op_rol),
            0x2A => self.acc_op(bus, Self::op_rol),
            0x46 => self.rmw(bus, Am::Dp, Self::op_lsr),
            0x4E => self.rmw(bus, Am::Abs, Self::op_lsr),
            0x56 => self.rmw(bus, Am::DpX, Self::op_lsr),
            0x5E => self.rmw(bus, Am::AbsX, Self::op_lsr),
            0x4A => self.acc_op(bus, Self::op_lsr),
            0x66 => self.rmw(bus, Am::Dp, Self::op_ror),
            0x6E => self.rmw(bus, Am::Abs, Self::op_ror),
            0x76 => self.rmw(bus, Am::DpX, Self::op_ror),
            0x7E => self.rmw(bus, Am::AbsX, Self::op_ror),
            0x6A => self.acc_op(bus, Self::op_ror),
            0xE6 => self.rmw(bus, Am::Dp, Self::op_inc),
            0xEE => self.rmw(bus, Am::Abs, Self::op_inc),
            0xF6 => self.rmw(bus, Am::DpX, Self::op_inc),
            0xFE => self.rmw(bus, Am::AbsX, Self::op_inc),
            0x1A => self.acc_op(bus, Self::op_inc),
            0xC6 => self.rmw(bus, Am::Dp, Self::op_dec),
            0xCE => self.rmw(bus, Am::Abs, Self::op_dec),
            0xD6 => self.rmw(bus, Am::DpX, Self::op_dec),
            0xDE => self.rmw(bus, Am::AbsX, Self::op_dec),
            0x3A => self.acc_op(bus, Self::op_dec),
            0x04 => self.rmw(bus, Am::Dp, Self::op_tsb),
            0x0C => self.rmw(bus, Am::Abs, Self::op_tsb),
            0x14 => self.rmw(bus, Am::Dp, Self::op_trb),
            0x1C => self.rmw(bus, Am::Abs, Self::op_trb),

            // ---- index loads / stores / compares ----
            0xA2 | 0xA6 | 0xAE | 0xB6 | 0xBE => {
                let am = match op {
                    0xA2 => Am::Imm,
                    0xA6 => Am::Dp,
                    0xAE => Am::Abs,
                    0xB6 => Am::DpY,
                    _ => Am::AbsY,
                };
                let v = self.operand(bus, am, self.x16());
                self.x = self.set_index(v);
            }
            0xA0 | 0xA4 | 0xAC | 0xB4 | 0xBC => {
                let am = match op {
                    0xA0 => Am::Imm,
                    0xA4 => Am::Dp,
                    0xAC => Am::Abs,
                    0xB4 => Am::DpX,
                    _ => Am::AbsX,
                };
                let v = self.operand(bus, am, self.x16());
                self.y = self.set_index(v);
            }
            0x86 | 0x8E | 0x96 => {
                let am = match op {
                    0x86 => Am::Dp,
                    0x8E => Am::Abs,
                    _ => Am::DpY,
                };
                let ea = self.ea(bus, am, true);
                let (v, w) = (self.x, self.x16());
                self.store(bus, ea, v, w);
            }
            0x84 | 0x8C | 0x94 => {
                let am = match op {
                    0x84 => Am::Dp,
                    0x8C => Am::Abs,
                    _ => Am::DpX,
                };
                let ea = self.ea(bus, am, true);
                let (v, w) = (self.y, self.x16());
                self.store(bus, ea, v, w);
            }
            0x64 | 0x74 | 0x9C | 0x9E => {
                let am = match op {
                    0x64 => Am::Dp,
                    0x74 => Am::DpX,
                    0x9C => Am::Abs,
                    _ => Am::AbsX,
                };
                let ea = self.ea(bus, am, true);
                let w = self.m16();
                self.store(bus, ea, 0, w);
            }
            0xE0 | 0xE4 | 0xEC | 0xC0 | 0xC4 | 0xCC => {
                let am = match op & 0x0F {
                    0x00 => Am::Imm,
                    0x04 => Am::Dp,
                    _ => Am::Abs,
                };
                let w = self.x16();
                let v = self.operand(bus, am, w);
                let r = if op >= 0xE0 { self.x } else { self.y };
                self.compare(r, v, w);
            }
            0x24 | 0x2C | 0x34 | 0x3C | 0x89 => {
                let am = match op {
                    0x24 => Am::Dp,
                    0x2C => Am::Abs,
                    0x34 => Am::DpX,
                    0x3C => Am::AbsX,
                    _ => Am::Imm,
                };
                let v = self.operand(bus, am, self.m16());
                self.bit(v, op == 0x89);
            }

            // ---- branches / jumps ----
            0x10 => self.branch(bus, self.p & flag::N == 0),
            0x30 => self.branch(bus, self.p & flag::N != 0),
            0x50 => self.branch(bus, self.p & flag::V == 0),
            0x70 => self.branch(bus, self.p & flag::V != 0),
            0x90 => self.branch(bus, self.p & flag::C == 0),
            0xB0 => self.branch(bus, self.p & flag::C != 0),
            0xD0 => self.branch(bus, self.p & flag::Z == 0),
            0xF0 => self.branch(bus, self.p & flag::Z != 0),
            0x80 => self.branch(bus, true),
            0x82 => {
                // BRL
                let off = self.fetch16(bus);
                self.io(bus);
                self.pc = self.pc.wrapping_add(off);
            }
            0x4C => self.pc = self.fetch16(bus),
            0x5C => {
                let a = self.fetch16(bus);
                self.pb = self.fetch(bus);
                self.pc = a;
            }
            0x6C => {
                let a = self.fetch16(bus);
                let lo = self.read(bus, a as u32);
                let hi = self.read(bus, a.wrapping_add(1) as u32);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x7C => {
                let a = self.fetch16(bus).wrapping_add(self.x);
                self.io(bus);
                let bank = (self.pb as u32) << 16;
                let lo = self.read(bus, bank | a as u32);
                let hi = self.read(bus, bank | a.wrapping_add(1) as u32);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0xDC => {
                let a = self.fetch16(bus);
                let lo = self.read(bus, a as u32);
                let hi = self.read(bus, a.wrapping_add(1) as u32);
                self.pb = self.read(bus, a.wrapping_add(2) as u32);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x20 => {
                let a = self.fetch16(bus);
                self.io(bus);
                let ret = self.pc.wrapping_sub(1);
                self.push(bus, (ret >> 8) as u8);
                self.push(bus, ret as u8);
                self.pc = a;
            }
            0xFC => {
                // JSR (a,X): the return address is pushed between the
                // two operand bytes.
                let lo = self.fetch(bus);
                let ret = self.pc;
                self.push_n(bus, (ret >> 8) as u8);
                self.push_n(bus, ret as u8);
                let hi = self.fetch(bus);
                self.io(bus);
                let a = u16::from_le_bytes([lo, hi]).wrapping_add(self.x);
                let bank = (self.pb as u32) << 16;
                let lo = self.read(bus, bank | a as u32);
                let hi = self.read(bus, bank | a.wrapping_add(1) as u32);
                self.pc = u16::from_le_bytes([lo, hi]);
                self.fix_s();
            }
            0x22 => {
                // JSL
                let a = self.fetch16(bus);
                let pb = self.pb;
                self.push_n(bus, pb);
                self.io(bus);
                let bank = self.fetch(bus);
                let ret = self.pc.wrapping_sub(1);
                self.push_n(bus, (ret >> 8) as u8);
                self.push_n(bus, ret as u8);
                self.pb = bank;
                self.pc = a;
                self.fix_s();
            }
            0x60 => {
                self.io(bus);
                self.io(bus);
                let lo = self.pull(bus);
                let hi = self.pull(bus);
                self.io(bus);
                self.pc = u16::from_le_bytes([lo, hi]).wrapping_add(1);
            }
            0x6B => {
                self.io(bus);
                self.io(bus);
                let lo = self.pull_n(bus);
                let hi = self.pull_n(bus);
                self.pb = self.pull_n(bus);
                self.pc = u16::from_le_bytes([lo, hi]).wrapping_add(1);
                self.fix_s();
            }
            0x40 => {
                self.io(bus);
                self.io(bus);
                let p = self.pull(bus);
                self.set_p(p);
                let lo = self.pull(bus);
                let hi = self.pull(bus);
                self.pc = u16::from_le_bytes([lo, hi]);
                if !self.e {
                    self.pb = self.pull(bus);
                }
            }
            0x00 => self.software_interrupt(bus, false),
            0x02 => self.software_interrupt(bus, true),

            // ---- stack ----
            0x48 => {
                self.io(bus);
                let (a, w) = (self.a, self.m16());
                self.push_reg(bus, a, w);
            }
            0xDA => {
                self.io(bus);
                let (v, w) = (self.x, self.x16());
                self.push_reg(bus, v, w);
            }
            0x5A => {
                self.io(bus);
                let (v, w) = (self.y, self.x16());
                self.push_reg(bus, v, w);
            }
            0x08 => {
                self.io(bus);
                let p = self.p;
                self.push(bus, p);
            }
            0x8B => {
                self.io(bus);
                let v = self.db;
                self.push(bus, v);
            }
            0x4B => {
                self.io(bus);
                let v = self.pb;
                self.push(bus, v);
            }
            0x0B => {
                self.io(bus);
                let d = self.d;
                self.push_n(bus, (d >> 8) as u8);
                self.push_n(bus, d as u8);
                self.fix_s();
            }
            0x68 => {
                self.io(bus);
                self.io(bus);
                let w = self.m16();
                let v = self.pull_reg(bus, w);
                self.set_a(v);
                self.nz(v, w);
            }
            0xFA => {
                self.io(bus);
                self.io(bus);
                let w = self.x16();
                let v = self.pull_reg(bus, w);
                self.x = self.set_index(v);
            }
            0x7A => {
                self.io(bus);
                self.io(bus);
                let w = self.x16();
                let v = self.pull_reg(bus, w);
                self.y = self.set_index(v);
            }
            0x28 => {
                self.io(bus);
                self.io(bus);
                let p = self.pull(bus);
                self.set_p(p);
            }
            0xAB => {
                self.io(bus);
                self.io(bus);
                let v = self.pull_n(bus);
                self.db = v;
                self.nz(v as u16, false);
                self.fix_s();
            }
            0x2B => {
                self.io(bus);
                self.io(bus);
                let lo = self.pull_n(bus);
                let hi = self.pull_n(bus);
                self.d = u16::from_le_bytes([lo, hi]);
                self.nz(self.d, true);
                self.fix_s();
            }
            0xF4 => {
                let v = self.fetch16(bus);
                self.push_n(bus, (v >> 8) as u8);
                self.push_n(bus, v as u8);
                self.fix_s();
            }
            0xD4 => {
                let o = self.dp_offset(bus) as u16;
                let a = self.d.wrapping_add(o);
                let lo = self.read(bus, a as u32);
                let hi = self.read(bus, a.wrapping_add(1) as u32);
                self.push_n(bus, hi);
                self.push_n(bus, lo);
                self.fix_s();
            }
            0x62 => {
                let off = self.fetch16(bus);
                self.io(bus);
                let v = self.pc.wrapping_add(off);
                self.push_n(bus, (v >> 8) as u8);
                self.push_n(bus, v as u8);
                self.fix_s();
            }

            // ---- block moves: one byte per execution ----
            0x54 | 0x44 => {
                let dst = self.fetch(bus);
                let src = self.fetch(bus);
                self.db = dst;
                let v = self.read(bus, (src as u32) << 16 | self.x as u32);
                self.write(bus, (dst as u32) << 16 | self.y as u32, v);
                self.io(bus);
                self.io(bus);
                let step: u16 = if op == 0x54 { 1 } else { 0xFFFF };
                let mask = if self.x16() { 0xFFFF } else { 0xFF };
                self.x = self.x.wrapping_add(step) & mask;
                self.y = self.y.wrapping_add(step) & mask;
                self.a = self.a.wrapping_sub(1);
                if self.a != 0xFFFF {
                    self.pc = self.pc.wrapping_sub(3);
                }
            }

            // ---- flags / mode ----
            0x18 => self.flag_op(bus, flag::C, false),
            0x38 => self.flag_op(bus, flag::C, true),
            0x58 => self.flag_op(bus, flag::I, false),
            0x78 => self.flag_op(bus, flag::I, true),
            0xB8 => self.flag_op(bus, flag::V, false),
            0xD8 => self.flag_op(bus, flag::D, false),
            0xF8 => self.flag_op(bus, flag::D, true),
            0xC2 | 0xE2 => {
                let m = self.fetch(bus);
                self.io(bus);
                let p = if op == 0xC2 { self.p & !m } else { self.p | m };
                self.set_p(p);
            }
            0xFB => {
                self.io(bus);
                let c = self.p & flag::C != 0;
                let e = self.e;
                self.set(flag::C, e);
                self.set_e(c);
            }

            // ---- transfers ----
            0xAA => {
                self.io(bus);
                self.x = self.set_index(self.a);
            }
            0xA8 => {
                self.io(bus);
                self.y = self.set_index(self.a);
            }
            0x8A => {
                self.io(bus);
                let v = self.x;
                self.set_a(v);
                self.nz(v, self.m16());
            }
            0x98 => {
                self.io(bus);
                let v = self.y;
                self.set_a(v);
                self.nz(v, self.m16());
            }
            0x9B => {
                self.io(bus);
                self.y = self.set_index(self.x);
            }
            0xBB => {
                self.io(bus);
                self.x = self.set_index(self.y);
            }
            0xBA => {
                self.io(bus);
                self.x = self.set_index(self.s);
            }
            0x9A => {
                self.io(bus);
                self.s = if self.e {
                    0x0100 | (self.x & 0xFF)
                } else {
                    self.x
                };
            }
            0x1B => {
                self.io(bus);
                self.s = if self.e {
                    0x0100 | (self.a & 0xFF)
                } else {
                    self.a
                };
            }
            0x3B => {
                self.io(bus);
                self.a = self.s;
                self.nz(self.a, true);
            }
            0x5B => {
                self.io(bus);
                self.d = self.a;
                self.nz(self.d, true);
            }
            0x7B => {
                self.io(bus);
                self.a = self.d;
                self.nz(self.a, true);
            }
            0xEB => {
                self.io(bus);
                self.io(bus);
                self.a = self.a.rotate_left(8);
                self.nz(self.a, false);
            }

            // ---- index inc/dec ----
            0xE8 => {
                self.io(bus);
                self.x = self.set_index(self.x.wrapping_add(1));
            }
            0xC8 => {
                self.io(bus);
                self.y = self.set_index(self.y.wrapping_add(1));
            }
            0xCA => {
                self.io(bus);
                self.x = self.set_index(self.x.wrapping_sub(1));
            }
            0x88 => {
                self.io(bus);
                self.y = self.set_index(self.y.wrapping_sub(1));
            }

            // ---- misc ----
            0xEA => self.io(bus),
            0x42 => {
                // WDM: reserved two-byte no-op; the operand byte is
                // skipped with an internal cycle, not read.
                self.pc = self.pc.wrapping_add(1);
                self.io(bus);
            }
            0xCB => {
                self.io(bus);
                self.io(bus);
                self.waiting = true;
            }
            0xDB => {
                self.io(bus);
                self.io(bus);
                self.stopped = true;
            }
            _ => unreachable!("opcode {op:02X}"),
        }
    }

    fn flag_op<B: Bus>(&mut self, bus: &mut B, f: u8, on: bool) {
        self.io(bus);
        self.set(f, on);
    }

    fn push_reg<B: Bus>(&mut self, bus: &mut B, v: u16, wide: bool) {
        if wide {
            self.push(bus, (v >> 8) as u8);
        }
        self.push(bus, v as u8);
    }

    fn pull_reg<B: Bus>(&mut self, bus: &mut B, wide: bool) -> u16 {
        let lo = self.pull(bus) as u16;
        if wide {
            lo | (self.pull(bus) as u16) << 8
        } else {
            lo
        }
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [self.a, self.x, self.y, self.s, self.d, self.pc] {
            w.u16(v);
        }
        for v in [self.db, self.pb, self.p] {
            w.u8(v);
        }
        w.u64(self.cycles);
        for b in [
            self.e,
            self.stopped,
            self.waiting,
            self.nmi_level,
            self.nmi_edge,
            self.nmi_edge_prev,
            self.irq_now,
            self.irq_prev,
            self.take_nmi,
            self.take_irq,
        ] {
            w.bool(b);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.a = r.u16()?;
        self.x = r.u16()?;
        self.y = r.u16()?;
        self.s = r.u16()?;
        self.d = r.u16()?;
        self.pc = r.u16()?;
        self.db = r.u8()?;
        self.pb = r.u8()?;
        self.p = r.u8()?;
        self.cycles = r.u64()?;
        self.e = r.bool()?;
        self.stopped = r.bool()?;
        self.waiting = r.bool()?;
        self.nmi_level = r.bool()?;
        self.nmi_edge = r.bool()?;
        self.nmi_edge_prev = r.bool()?;
        self.irq_now = r.bool()?;
        self.irq_prev = r.bool()?;
        self.take_nmi = r.bool()?;
        self.take_irq = r.bool()?;
        Ok(())
    }
}
