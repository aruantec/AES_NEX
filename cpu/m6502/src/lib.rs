//! MOS 6502 core, stepped one bus cycle at a time.
//!
//! Every `Bus::read` / `Bus::write` is exactly one CPU cycle, so the
//! core issues the same access pattern the chip does — dummy reads on
//! page crossings and implied operands, the double write of
//! read-modify-write instructions, the stack reads of RTS/RTI — and the
//! host advances its other chips from inside those calls.
//!
//! Interrupts follow the chip's polling: the NMI input is edge
//! detected every cycle, IRQ is a level, and the decision to take one
//! is made from what was seen before the last cycle of an instruction.
//! The Ricoh 2A03 is this core with decimal mode wired off.

use aruan_snap::{Reader, Result, Writer};

pub mod flag {
    pub const C: u8 = 0x01;
    pub const Z: u8 = 0x02;
    pub const I: u8 = 0x04;
    pub const D: u8 = 0x08;
    pub const B: u8 = 0x10;
    pub const U: u8 = 0x20;
    pub const V: u8 = 0x40;
    pub const N: u8 = 0x80;
}

/// The CPU's view of the system. Each call is one bus cycle.
pub trait Bus {
    fn read(&mut self, addr: u16) -> u8;
    fn write(&mut self, addr: u16, value: u8);
    /// Level of the (active) NMI input after the current cycle.
    fn nmi_line(&self) -> bool;
    /// Level of the (active) IRQ input after the current cycle.
    fn irq_line(&self) -> bool;
}

#[derive(Clone, Debug)]
pub struct Cpu {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub s: u8,
    pub p: u8,
    pub pc: u16,
    /// Binary-coded decimal ADC/SBC (off on the 2A03).
    pub decimal: bool,
    /// Halted by a JAM opcode until reset.
    pub jammed: bool,
    /// Cycles executed since power-on.
    pub cycles: u64,
    nmi_seen: bool,
    nmi_edge: bool,
    nmi_edge_prev: bool,
    irq_now: bool,
    irq_prev: bool,
    /// An interrupt was decided at the end of the last instruction.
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
            s: 0,
            p: flag::I | flag::U,
            pc: 0,
            decimal: true,
            jammed: false,
            cycles: 0,
            nmi_seen: false,
            nmi_edge: false,
            nmi_edge_prev: false,
            irq_now: false,
            irq_prev: false,
            take_nmi: false,
            take_irq: false,
        }
    }

    /// The reset sequence: three suppressed stack pushes (S drops by
    /// 3), I set, PC from 0xFFFC. Registers otherwise keep their values,
    /// as on the chip.
    pub fn reset<B: Bus>(&mut self, bus: &mut B) {
        self.jammed = false;
        self.take_nmi = false;
        self.take_irq = false;
        self.nmi_edge = false;
        self.nmi_edge_prev = false;
        let pc = self.pc;
        self.read(bus, pc);
        self.read(bus, pc);
        for _ in 0..3 {
            let s = self.s;
            self.read(bus, 0x100 | s as u16);
            self.s = s.wrapping_sub(1);
        }
        self.p |= flag::I;
        let lo = self.read(bus, 0xFFFC);
        let hi = self.read(bus, 0xFFFD);
        self.pc = u16::from_le_bytes([lo, hi]);
        self.take_nmi = false;
        self.take_irq = false;
    }

    /// Run one instruction (or an interrupt sequence). Returns the
    /// cycles it took.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        let start = self.cycles;
        if self.jammed {
            // The bus keeps running; the CPU is stuck re-reading.
            self.read(bus, 0xFFFF);
            return 1;
        }
        if self.take_nmi || self.take_irq {
            self.interrupt(bus, false);
        } else {
            self.execute(bus);
        }
        (self.cycles - start) as u32
    }

    // ---- bus cycle + interrupt sampling ----

    fn sample<B: Bus>(&mut self, bus: &B) {
        let nmi = bus.nmi_line();
        self.nmi_edge_prev = self.nmi_edge;
        if nmi && !self.nmi_seen {
            self.nmi_edge = true;
        }
        self.nmi_seen = nmi;
        self.irq_prev = self.irq_now;
        self.irq_now = bus.irq_line() && self.p & flag::I == 0;
    }

    #[inline]
    fn read<B: Bus>(&mut self, bus: &mut B, addr: u16) -> u8 {
        let v = bus.read(addr);
        self.cycles += 1;
        self.sample(bus);
        v
    }

    #[inline]
    fn write<B: Bus>(&mut self, bus: &mut B, addr: u16, v: u8) {
        bus.write(addr, v);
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
        self.read(bus, pc)
    }

    fn fetch16<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let lo = self.fetch(bus);
        let hi = self.fetch(bus);
        u16::from_le_bytes([lo, hi])
    }

    fn push<B: Bus>(&mut self, bus: &mut B, v: u8) {
        let s = self.s;
        self.write(bus, 0x100 | s as u16, v);
        self.s = s.wrapping_sub(1);
    }

    fn pull<B: Bus>(&mut self, bus: &mut B) -> u8 {
        self.s = self.s.wrapping_add(1);
        let s = self.s;
        self.read(bus, 0x100 | s as u16)
    }

    fn nz(&mut self, v: u8) {
        self.p = (self.p & !(flag::N | flag::Z)) | (v & flag::N) | if v == 0 { flag::Z } else { 0 };
    }

    fn set(&mut self, f: u8, on: bool) {
        if on {
            self.p |= f;
        } else {
            self.p &= !f;
        }
    }

    /// BRK, IRQ and NMI share one sequence. The vector is chosen after
    /// the pushes, so an NMI edge seen by then takes over a BRK or IRQ.
    fn interrupt<B: Bus>(&mut self, bus: &mut B, brk: bool) {
        let pc = self.pc;
        if brk {
            self.fetch(bus); // padding byte
        } else {
            self.read(bus, pc);
            self.read(bus, pc);
        }
        let ret = self.pc;
        self.push(bus, (ret >> 8) as u8);
        self.push(bus, ret as u8);
        let b = if brk { flag::B } else { 0 };
        let p = self.p | flag::U | b;
        self.push(bus, p);
        // The vector is decided from an edge seen before the P push's
        // own cycle.
        let nmi = self.nmi_edge_prev;
        if nmi {
            self.nmi_edge = false;
        }
        let vector = if nmi { 0xFFFA } else { 0xFFFE };
        self.p |= flag::I;
        let lo = self.read(bus, vector);
        let hi = self.read(bus, vector + 1);
        self.pc = u16::from_le_bytes([lo, hi]);
        // The handler's first instruction always runs before another
        // interrupt is taken.
        self.take_nmi = false;
        self.take_irq = false;
        self.nmi_edge_prev = false;
        self.irq_prev = false;
    }

    // ---- addressing ----

    fn zp<B: Bus>(&mut self, bus: &mut B) -> u16 {
        self.fetch(bus) as u16
    }

    fn zp_idx<B: Bus>(&mut self, bus: &mut B, i: u8) -> u16 {
        let base = self.fetch(bus);
        self.read(bus, base as u16);
        base.wrapping_add(i) as u16
    }

    fn abs<B: Bus>(&mut self, bus: &mut B) -> u16 {
        self.fetch16(bus)
    }

    /// Indexed absolute. Reads only pay the extra (dummy) cycle on a
    /// page crossing; writes and read-modify-writes always do.
    fn abs_idx<B: Bus>(&mut self, bus: &mut B, i: u8, always: bool) -> u16 {
        let base = self.fetch16(bus);
        self.index(bus, base, i, always)
    }

    fn index<B: Bus>(&mut self, bus: &mut B, base: u16, i: u8, always: bool) -> u16 {
        let addr = base.wrapping_add(i as u16);
        let crossed = (base ^ addr) & 0xFF00 != 0;
        if crossed || always {
            self.read(bus, (base & 0xFF00) | (addr & 0x00FF));
        }
        addr
    }

    fn ind_x<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let z = self.fetch(bus);
        self.read(bus, z as u16);
        let z = z.wrapping_add(self.x);
        let lo = self.read(bus, z as u16);
        let hi = self.read(bus, z.wrapping_add(1) as u16);
        u16::from_le_bytes([lo, hi])
    }

    fn ind_y<B: Bus>(&mut self, bus: &mut B, always: bool) -> u16 {
        let z = self.fetch(bus);
        let lo = self.read(bus, z as u16);
        let hi = self.read(bus, z.wrapping_add(1) as u16);
        let y = self.y;
        self.index(bus, u16::from_le_bytes([lo, hi]), y, always)
    }

    /// Operand address for the read-type opcode column layout.
    /// `mode`: 0 (zp,x), 1 zp, 2 imm, 3 abs, 4 (zp),y, 5 zp,x, 6 abs,y,
    /// 7 abs,x — the bbb field of the opcode. `yreg` swaps x for y in
    /// the zp,x / abs,x slots (LDX/STX/LAX/SAX).
    fn operand<B: Bus>(&mut self, bus: &mut B, mode: u8, yreg: bool, store: bool) -> u16 {
        let ix = if yreg { self.y } else { self.x };
        match mode {
            0 => self.ind_x(bus),
            1 => self.zp(bus),
            2 => {
                let pc = self.pc;
                self.pc = pc.wrapping_add(1);
                pc
            }
            3 => self.abs(bus),
            4 => self.ind_y(bus, store),
            5 => self.zp_idx(bus, ix),
            6 => {
                let y = self.y;
                self.abs_idx(bus, y, store)
            }
            _ => self.abs_idx(bus, ix, store),
        }
    }

    // ---- ALU ----

    fn adc(&mut self, v: u8) {
        let c = (self.p & flag::C) as u16;
        let a = self.a as u16;
        let bin = a + v as u16 + c;
        if self.decimal && self.p & flag::D != 0 {
            let mut lo = (a & 0x0F) + (v as u16 & 0x0F) + c;
            if lo > 9 {
                lo += 6;
            }
            let mut r = (a & 0xF0) + (v as u16 & 0xF0) + if lo > 0x0F { 0x10 } else { 0 } + (lo & 0x0F);
            self.set(flag::Z, bin & 0xFF == 0);
            self.set(flag::N, r & 0x80 != 0);
            self.set(flag::V, (!(a ^ v as u16) & (a ^ r) & 0x80) != 0);
            if r > 0x9F {
                r += 0x60;
            }
            self.set(flag::C, r > 0xFF);
            self.a = r as u8;
            return;
        }
        self.set(flag::C, bin > 0xFF);
        self.set(flag::V, (!(a ^ v as u16) & (a ^ bin) & 0x80) != 0);
        self.a = bin as u8;
        self.nz(self.a);
    }

    fn sbc(&mut self, v: u8) {
        if self.decimal && self.p & flag::D != 0 {
            let c = 1 - (self.p & flag::C) as i16;
            let a = self.a as i16;
            let bin = (self.a as u16).wrapping_sub(v as u16).wrapping_sub(c as u16);
            let mut lo = (a & 0x0F) - (v as i16 & 0x0F) - c;
            let mut hi = (a >> 4) - (v as i16 >> 4);
            if lo < 0 {
                lo -= 6;
                hi -= 1;
            }
            if hi < 0 {
                hi -= 6;
            }
            self.set(flag::C, bin < 0x100);
            self.set(flag::V, ((self.a ^ v) & (self.a ^ bin as u8) & 0x80) != 0);
            self.nz(bin as u8);
            self.a = ((hi << 4) | (lo & 0x0F)) as u8;
            return;
        }
        self.adc(!v);
    }

    fn cmp(&mut self, r: u8, v: u8) {
        let d = r.wrapping_sub(v);
        self.set(flag::C, r >= v);
        self.nz(d);
    }

    fn asl(&mut self, v: u8) -> u8 {
        self.set(flag::C, v & 0x80 != 0);
        let r = v << 1;
        self.nz(r);
        r
    }

    fn lsr(&mut self, v: u8) -> u8 {
        self.set(flag::C, v & 1 != 0);
        let r = v >> 1;
        self.nz(r);
        r
    }

    fn rol(&mut self, v: u8) -> u8 {
        let c = self.p & flag::C;
        self.set(flag::C, v & 0x80 != 0);
        let r = (v << 1) | c;
        self.nz(r);
        r
    }

    fn ror(&mut self, v: u8) -> u8 {
        let c = self.p & flag::C;
        self.set(flag::C, v & 1 != 0);
        let r = (v >> 1) | (c << 7);
        self.nz(r);
        r
    }

    fn bit(&mut self, v: u8) {
        self.set(flag::Z, self.a & v == 0);
        self.p = (self.p & !(flag::N | flag::V)) | (v & (flag::N | flag::V));
    }

    // ---- instruction groups ----

    fn rmw<B: Bus>(&mut self, bus: &mut B, addr: u16, f: fn(&mut Self, u8) -> u8) {
        let v = self.read(bus, addr);
        self.write(bus, addr, v);
        let r = f(self, v);
        self.write(bus, addr, r);
    }

    fn branch<B: Bus>(&mut self, bus: &mut B, cond: bool) {
        let off = self.fetch(bus) as i8;
        if !cond {
            return;
        }
        let pc = self.pc;
        // A taken branch that stays on its page does not poll during
        // its extra cycle: the decision stays the one made before it.
        let (nmi, irq) = (self.nmi_edge_prev, self.irq_prev);
        self.read(bus, pc);
        let target = pc.wrapping_add(off as i16 as u16);
        if (target ^ pc) & 0xFF00 != 0 {
            self.read(bus, (pc & 0xFF00) | (target & 0xFF));
        } else {
            self.nmi_edge_prev = nmi;
            self.irq_prev = irq;
        }
        self.pc = target;
    }

    /// SHA/SHX/SHY/TAS: store `v & (high byte of the base + 1)`; when the
    /// index crosses a page the high address byte is replaced by the
    /// stored value.
    fn sh_store<B: Bus>(&mut self, bus: &mut B, base: u16, i: u8, v: u8) {
        let addr = base.wrapping_add(i as u16);
        self.read(bus, (base & 0xFF00) | (addr & 0xFF));
        let hi = ((base >> 8) as u8).wrapping_add(1);
        let val = v & hi;
        let addr = if (base ^ addr) & 0xFF00 != 0 { (addr & 0x00FF) | ((val as u16) << 8) } else { addr };
        self.write(bus, addr, val);
    }

    fn execute<B: Bus>(&mut self, bus: &mut B) {
        let op = self.fetch(bus);
        match op {
            // --- control flow / implied ---
            0x00 => {
                self.interrupt(bus, true);
                return;
            }
            0x20 => {
                let lo = self.fetch(bus);
                let s = self.s;
                self.read(bus, 0x100 | s as u16);
                let pc = self.pc;
                self.push(bus, (pc >> 8) as u8);
                self.push(bus, pc as u8);
                let hi = self.fetch(bus);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x40 => {
                let pc = self.pc;
                self.read(bus, pc);
                let s = self.s;
                self.read(bus, 0x100 | s as u16);
                let p = self.pull(bus);
                self.p = (p & !flag::B) | flag::U;
                let lo = self.pull(bus);
                let hi = self.pull(bus);
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x60 => {
                let pc = self.pc;
                self.read(bus, pc);
                let s = self.s;
                self.read(bus, 0x100 | s as u16);
                let lo = self.pull(bus);
                let hi = self.pull(bus);
                self.pc = u16::from_le_bytes([lo, hi]);
                let pc = self.pc;
                self.read(bus, pc);
                self.pc = pc.wrapping_add(1);
            }
            0x4C => self.pc = self.fetch16(bus),
            0x6C => {
                let ptr = self.fetch16(bus);
                let lo = self.read(bus, ptr);
                // The pointer's high byte comes from the same page.
                let hi = self.read(bus, (ptr & 0xFF00) | (ptr.wrapping_add(1) & 0xFF));
                self.pc = u16::from_le_bytes([lo, hi]);
            }
            0x08 | 0x48 => {
                let pc = self.pc;
                self.read(bus, pc);
                let v = if op == 0x08 { self.p | flag::B | flag::U } else { self.a };
                self.push(bus, v);
            }
            0x28 | 0x68 => {
                let pc = self.pc;
                self.read(bus, pc);
                let s = self.s;
                self.read(bus, 0x100 | s as u16);
                let v = self.pull(bus);
                if op == 0x28 {
                    self.p = (v & !flag::B) | flag::U;
                } else {
                    self.a = v;
                    self.nz(v);
                }
            }
            0x10 => self.branch(bus, self.p & flag::N == 0),
            0x30 => self.branch(bus, self.p & flag::N != 0),
            0x50 => self.branch(bus, self.p & flag::V == 0),
            0x70 => self.branch(bus, self.p & flag::V != 0),
            0x90 => self.branch(bus, self.p & flag::C == 0),
            0xB0 => self.branch(bus, self.p & flag::C != 0),
            0xD0 => self.branch(bus, self.p & flag::Z == 0),
            0xF0 => self.branch(bus, self.p & flag::Z != 0),
            // Implied one-byte ops: a dummy read of the next byte.
            0x18 | 0x38 | 0x58 | 0x78 | 0xB8 | 0xD8 | 0xF8 | 0xAA | 0xA8 | 0x8A | 0x98 | 0xBA | 0x9A | 0xE8
            | 0xC8 | 0xCA | 0x88 | 0xEA | 0x1A | 0x3A | 0x5A | 0x7A | 0xDA | 0xFA | 0x0A | 0x2A | 0x4A
            | 0x6A => {
                let pc = self.pc;
                self.read(bus, pc);
                match op {
                    0x18 => self.p &= !flag::C,
                    0x38 => self.p |= flag::C,
                    0x58 => self.p &= !flag::I,
                    0x78 => self.p |= flag::I,
                    0xB8 => self.p &= !flag::V,
                    0xD8 => self.p &= !flag::D,
                    0xF8 => self.p |= flag::D,
                    0xAA => {
                        self.x = self.a;
                        self.nz(self.x)
                    }
                    0xA8 => {
                        self.y = self.a;
                        self.nz(self.y)
                    }
                    0x8A => {
                        self.a = self.x;
                        self.nz(self.a)
                    }
                    0x98 => {
                        self.a = self.y;
                        self.nz(self.a)
                    }
                    0xBA => {
                        self.x = self.s;
                        self.nz(self.x)
                    }
                    0x9A => self.s = self.x,
                    0xE8 => {
                        self.x = self.x.wrapping_add(1);
                        self.nz(self.x)
                    }
                    0xC8 => {
                        self.y = self.y.wrapping_add(1);
                        self.nz(self.y)
                    }
                    0xCA => {
                        self.x = self.x.wrapping_sub(1);
                        self.nz(self.x)
                    }
                    0x88 => {
                        self.y = self.y.wrapping_sub(1);
                        self.nz(self.y)
                    }
                    0x0A => self.a = self.asl(self.a),
                    0x2A => self.a = self.rol(self.a),
                    0x4A => self.a = self.lsr(self.a),
                    0x6A => self.a = self.ror(self.a),
                    _ => {} // NOPs
                }
            }
            // JAM: the CPU locks up.
            0x02 | 0x12 | 0x22 | 0x32 | 0x42 | 0x52 | 0x62 | 0x72 | 0x92 | 0xB2 | 0xD2 | 0xF2 => {
                self.jammed = true;
            }
            // Unofficial NOPs with operands (they still read them).
            0x80 | 0x82 | 0x89 | 0xC2 | 0xE2 => {
                self.fetch(bus);
            }
            0x04 | 0x44 | 0x64 => {
                let a = self.zp(bus);
                self.read(bus, a);
            }
            0x14 | 0x34 | 0x54 | 0x74 | 0xD4 | 0xF4 => {
                let x = self.x;
                let a = self.zp_idx(bus, x);
                self.read(bus, a);
            }
            0x0C => {
                let a = self.abs(bus);
                self.read(bus, a);
            }
            0x1C | 0x3C | 0x5C | 0x7C | 0xDC | 0xFC => {
                let x = self.x;
                let a = self.abs_idx(bus, x, false);
                self.read(bus, a);
            }
            // --- loads / stores with irregular layouts ---
            0xA0 | 0xA4 | 0xAC | 0xB4 | 0xBC => {
                let a = match op {
                    0xA0 => self.operand(bus, 2, false, false),
                    0xA4 => self.zp(bus),
                    0xAC => self.abs(bus),
                    0xB4 => {
                        let x = self.x;
                        self.zp_idx(bus, x)
                    }
                    _ => {
                        let x = self.x;
                        self.abs_idx(bus, x, false)
                    }
                };
                self.y = self.read(bus, a);
                self.nz(self.y);
            }
            0xA2 | 0xA6 | 0xAE | 0xB6 | 0xBE => {
                let a = match op {
                    0xA2 => self.operand(bus, 2, false, false),
                    0xA6 => self.zp(bus),
                    0xAE => self.abs(bus),
                    0xB6 => {
                        let y = self.y;
                        self.zp_idx(bus, y)
                    }
                    _ => {
                        let y = self.y;
                        self.abs_idx(bus, y, false)
                    }
                };
                self.x = self.read(bus, a);
                self.nz(self.x);
            }
            0x84 | 0x8C | 0x94 => {
                let a = match op {
                    0x84 => self.zp(bus),
                    0x8C => self.abs(bus),
                    _ => {
                        let x = self.x;
                        self.zp_idx(bus, x)
                    }
                };
                let y = self.y;
                self.write(bus, a, y);
            }
            0x86 | 0x8E | 0x96 => {
                let a = match op {
                    0x86 => self.zp(bus),
                    0x8E => self.abs(bus),
                    _ => {
                        let y = self.y;
                        self.zp_idx(bus, y)
                    }
                };
                let x = self.x;
                self.write(bus, a, x);
            }
            0x24 | 0x2C => {
                let a = if op == 0x24 { self.zp(bus) } else { self.abs(bus) };
                let v = self.read(bus, a);
                self.bit(v);
            }
            0xC0 | 0xC4 | 0xCC | 0xE0 | 0xE4 | 0xEC => {
                let a = match op & 0x0F {
                    0x00 => self.operand(bus, 2, false, false),
                    0x04 => self.zp(bus),
                    _ => self.abs(bus),
                };
                let v = self.read(bus, a);
                let r = if op < 0xE0 { self.y } else { self.x };
                self.cmp(r, v);
            }
            // --- unofficial immediates ---
            0x0B | 0x2B => {
                let v = self.fetch(bus);
                self.a &= v;
                self.nz(self.a);
                self.set(flag::C, self.a & 0x80 != 0);
            }
            0x4B => {
                let v = self.fetch(bus);
                let a = self.a & v;
                self.a = self.lsr(a);
            }
            0x6B => {
                let v = self.fetch(bus);
                let a = self.a & v;
                let c = self.p & flag::C;
                self.a = (a >> 1) | (c << 7);
                self.nz(self.a);
                self.set(flag::C, self.a & 0x40 != 0);
                self.set(flag::V, ((self.a >> 6) ^ (self.a >> 5)) & 1 != 0);
            }
            0x8B => {
                // ANE: unstable; the common "magic" constant is 0xEE..0xFF.
                let v = self.fetch(bus);
                self.a = (self.a | 0xEE) & self.x & v;
                self.nz(self.a);
            }
            0xAB => {
                // LXA: on the 2A03 the unstable OR term is all ones.
                let v = self.fetch(bus);
                self.a = (self.a | 0xFF) & v;
                self.x = self.a;
                self.nz(self.a);
            }
            0xCB => {
                let v = self.fetch(bus);
                let ax = self.a & self.x;
                self.set(flag::C, ax >= v);
                self.x = ax.wrapping_sub(v);
                self.nz(self.x);
            }
            0xEB => {
                let v = self.fetch(bus);
                self.sbc(v);
            }
            // --- unofficial stores / loads with odd behaviour ---
            0x93 => {
                let z = self.fetch(bus);
                let lo = self.read(bus, z as u16);
                let hi = self.read(bus, z.wrapping_add(1) as u16);
                let (y, v) = (self.y, self.a & self.x);
                self.sh_store(bus, u16::from_le_bytes([lo, hi]), y, v);
            }
            0x9F => {
                let base = self.fetch16(bus);
                let (y, v) = (self.y, self.a & self.x);
                self.sh_store(bus, base, y, v);
            }
            0x9C => {
                let base = self.fetch16(bus);
                let (x, v) = (self.x, self.y);
                self.sh_store(bus, base, x, v);
            }
            0x9E => {
                let base = self.fetch16(bus);
                let (y, v) = (self.y, self.x);
                self.sh_store(bus, base, y, v);
            }
            0x9B => {
                let base = self.fetch16(bus);
                self.s = self.a & self.x;
                let (y, v) = (self.y, self.s);
                self.sh_store(bus, base, y, v);
            }
            0xBB => {
                let y = self.y;
                let a = self.abs_idx(bus, y, false);
                let v = self.read(bus, a) & self.s;
                self.a = v;
                self.x = v;
                self.s = v;
                self.nz(v);
            }
            _ => self.group(bus, op),
        }
        self.poll();
    }

    /// The regular blocks: cc = 01 (ORA..SBC), cc = 10 (shifts, inc,
    /// dec, ldx/stx), cc = 11 (the unofficial combined ops).
    fn group<B: Bus>(&mut self, bus: &mut B, op: u8) {
        let aaa = op >> 5;
        let mode = (op >> 2) & 7;
        match op & 3 {
            1 => {
                if aaa == 4 {
                    // STA (no immediate form: 0x89 handled as NOP).
                    let a = self.operand(bus, mode, false, true);
                    let v = self.a;
                    self.write(bus, a, v);
                    return;
                }
                let a = self.operand(bus, mode, false, false);
                let v = self.read(bus, a);
                match aaa {
                    0 => {
                        self.a |= v;
                        self.nz(self.a)
                    }
                    1 => {
                        self.a &= v;
                        self.nz(self.a)
                    }
                    2 => {
                        self.a ^= v;
                        self.nz(self.a)
                    }
                    3 => self.adc(v),
                    5 => {
                        self.a = v;
                        self.nz(v)
                    }
                    6 => {
                        let a = self.a;
                        self.cmp(a, v)
                    }
                    _ => self.sbc(v),
                }
            }
            2 => {
                // Shifts and INC/DEC on memory (accumulator / implied
                // forms were handled above). Mode 6 = abs,x here.
                let m = if mode == 7 { 7 } else { mode };
                let a = self.operand(bus, m, false, true);
                let f: fn(&mut Self, u8) -> u8 = match aaa {
                    0 => Self::asl,
                    1 => Self::rol,
                    2 => Self::lsr,
                    3 => Self::ror,
                    6 => |c, v| {
                        let r = v.wrapping_sub(1);
                        c.nz(r);
                        r
                    },
                    _ => |c, v| {
                        let r = v.wrapping_add(1);
                        c.nz(r);
                        r
                    },
                };
                self.rmw(bus, a, f);
            }
            _ => {
                // cc = 11: LAX / SAX and the RMW + ALU pairs.
                match aaa {
                    4 => {
                        let a = self.operand(bus, mode, mode == 5, true);
                        let v = self.a & self.x;
                        self.write(bus, a, v);
                    }
                    5 => {
                        let m = if mode == 7 { 6 } else { mode };
                        let a = self.operand(bus, m, mode == 5, false);
                        let v = self.read(bus, a);
                        self.a = v;
                        self.x = v;
                        self.nz(v);
                    }
                    _ => {
                        let a = self.operand(bus, mode, false, true);
                        let f: fn(&mut Self, u8) -> u8 = match aaa {
                            0 => |c, v| {
                                let r = c.asl(v);
                                c.a |= r;
                                c.nz(c.a);
                                r
                            },
                            1 => |c, v| {
                                let r = c.rol(v);
                                c.a &= r;
                                c.nz(c.a);
                                r
                            },
                            2 => |c, v| {
                                let r = c.lsr(v);
                                c.a ^= r;
                                c.nz(c.a);
                                r
                            },
                            3 => |c, v| {
                                let r = c.ror(v);
                                c.adc(r);
                                r
                            },
                            6 => |c, v| {
                                let r = v.wrapping_sub(1);
                                let a = c.a;
                                c.cmp(a, r);
                                r
                            },
                            _ => |c, v| {
                                let r = v.wrapping_add(1);
                                c.sbc(r);
                                r
                            },
                        };
                        self.rmw(bus, a, f);
                    }
                }
            }
        }
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [self.a, self.x, self.y, self.s, self.p] {
            w.u8(v);
        }
        w.u16(self.pc);
        w.u64(self.cycles);
        for b in [
            self.jammed,
            self.nmi_seen,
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
        self.a = r.u8()?;
        self.x = r.u8()?;
        self.y = r.u8()?;
        self.s = r.u8()?;
        self.p = r.u8()?;
        self.pc = r.u16()?;
        self.cycles = r.u64()?;
        self.jammed = r.bool()?;
        self.nmi_seen = r.bool()?;
        self.nmi_edge = r.bool()?;
        self.nmi_edge_prev = r.bool()?;
        self.irq_now = r.bool()?;
        self.irq_prev = r.bool()?;
        self.take_nmi = r.bool()?;
        self.take_irq = r.bool()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ram {
        mem: Vec<u8>,
        log: Vec<(bool, u16)>,
    }

    impl Bus for Ram {
        fn read(&mut self, a: u16) -> u8 {
            self.log.push((false, a));
            self.mem[a as usize]
        }
        fn write(&mut self, a: u16, v: u8) {
            self.log.push((true, a));
            self.mem[a as usize] = v;
        }
        fn nmi_line(&self) -> bool {
            false
        }
        fn irq_line(&self) -> bool {
            false
        }
    }

    fn run(prog: &[u8], steps: usize) -> (Cpu, Ram) {
        let mut ram = Ram { mem: vec![0; 0x10000], log: Vec::new() };
        ram.mem[0x8000..0x8000 + prog.len()].copy_from_slice(prog);
        ram.mem[0xFFFC] = 0x00;
        ram.mem[0xFFFD] = 0x80;
        let mut c = Cpu::new();
        c.decimal = false;
        c.reset(&mut ram);
        ram.log.clear();
        for _ in 0..steps {
            c.step(&mut ram);
        }
        (c, ram)
    }

    /// Cycle counts of the cases where the access pattern matters.
    #[test]
    fn cycle_counts_follow_the_access_pattern() {
        // LDA abs,X without and with a page crossing: 4 / 5.
        let (c, _) = run(&[0xA2, 0x01, 0xBD, 0x00, 0x20], 2);
        assert_eq!(c.cycles - 7, 2 + 4);
        let (c, _) = run(&[0xA2, 0x01, 0xBD, 0xFF, 0x20], 2);
        assert_eq!(c.cycles - 7, 2 + 5);
        // STA abs,X always 5, INC abs,X 7 with the double write.
        let (c, r) = run(&[0x9D, 0x00, 0x20, 0xFE, 0x00, 0x20], 2);
        assert_eq!(c.cycles - 7, 5 + 7);
        let writes: Vec<_> = r.log.iter().filter(|e| e.0).map(|e| e.1).collect();
        assert_eq!(writes, vec![0x2000, 0x2000, 0x2000]);
        // Taken branch on / across a page: 3 / 4.
        let (c, _) = run(&[0x18, 0x90, 0x00], 2);
        assert_eq!(c.cycles - 7, 2 + 3);
    }

    #[test]
    fn jmp_indirect_wraps_within_the_page() {
        let mut prog = vec![0x6C, 0xFF, 0x80];
        prog.resize(0x100, 0);
        prog[0xFF] = 0x34;
        prog[0x00] = 0x6C; // high byte read from 0x8000 (the opcode)
        let (c, _) = run(&prog, 1);
        assert_eq!(c.pc, 0x6C34);
    }

    #[test]
    fn decimal_mode_is_optional() {
        // SED; CLC; LDA #$09; ADC #$01 → 0x10 in BCD, 0x0A binary.
        let prog = [0xF8, 0x18, 0xA9, 0x09, 0x69, 0x01];
        let (c, _) = run(&prog, 4);
        assert_eq!(c.a, 0x0A);
        let mut ram = Ram { mem: vec![0; 0x10000], log: Vec::new() };
        ram.mem[0x8000..0x8006].copy_from_slice(&prog);
        ram.mem[0xFFFD] = 0x80;
        let mut c = Cpu::new();
        c.reset(&mut ram);
        for _ in 0..4 {
            c.step(&mut ram);
        }
        assert_eq!(c.a, 0x10);
    }
}
