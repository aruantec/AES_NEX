//! Sony SPC700 core, stepped one bus cycle at a time.
//!
//! Every `Bus::read`, `Bus::write` and `Bus::idle` is one CPU cycle, so
//! the core issues the chip's real access pattern — the dummy operand
//! read of one-byte instructions, the read-before-write of stores, the
//! internal cycles of MUL/DIV/branches — and the host clocks its timers
//! and DSP from inside those calls.
//!
//! The SNES sound CPU has no interrupt sources wired, so the core only
//! models the software side (BRK/RETI, the I flag as plain state).

use aruan_snap::{Reader, Result, Writer};

pub mod flag {
    pub const C: u8 = 0x01;
    pub const Z: u8 = 0x02;
    pub const I: u8 = 0x04;
    pub const H: u8 = 0x08;
    pub const B: u8 = 0x10;
    /// Direct page at $0100 instead of $0000.
    pub const P: u8 = 0x20;
    pub const V: u8 = 0x40;
    pub const N: u8 = 0x80;
}

/// The CPU's view of the system. Each call is one CPU cycle.
pub trait Bus {
    fn read(&mut self, addr: u16) -> u8;
    fn write(&mut self, addr: u16, v: u8);
    /// An internal cycle with no bus access.
    fn idle(&mut self);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Alu {
    Or,
    And,
    Eor,
    Cmp,
    Adc,
    Sbc,
}

#[derive(Clone, Copy)]
enum Shift {
    Asl,
    Rol,
    Lsr,
    Ror,
    Dec,
    Inc,
}

/// Opcode rows (high nibble pairs) of the regular ALU / shift blocks.
const ALU_ROWS: [Alu; 6] = [Alu::Or, Alu::And, Alu::Eor, Alu::Cmp, Alu::Adc, Alu::Sbc];
const SHIFT_ROWS: [Shift; 6] = [
    Shift::Asl,
    Shift::Rol,
    Shift::Lsr,
    Shift::Ror,
    Shift::Dec,
    Shift::Inc,
];

#[derive(Clone, Debug)]
pub struct Cpu {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    pub psw: u8,
    pub pc: u16,
    /// Parked by SLEEP or STOP until reset.
    pub halted: bool,
    /// Cycles executed since power-on.
    pub cycles: u64,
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
            sp: 0xEF,
            psw: 0x02,
            pc: 0xFFC0,
            halted: false,
            cycles: 0,
        }
    }

    /// Reset line: PSW cleared (direct page 0), PC from $FFFE.
    pub fn reset<B: Bus>(&mut self, bus: &mut B) {
        self.halted = false;
        self.psw = 0;
        let lo = self.rd(bus, 0xFFFE);
        let hi = self.rd(bus, 0xFFFF);
        self.pc = u16::from_le_bytes([lo, hi]);
    }

    /// Run one instruction (or one parked step). Returns its cycles.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        let start = self.cycles;
        if self.halted {
            // The clock keeps running with the core parked.
            self.dummy(bus);
            self.io(bus);
        } else {
            let op = self.fetch(bus);
            self.exec(bus, op);
        }
        (self.cycles - start) as u32
    }

    // ---- bus cycles ----

    #[inline]
    fn rd<B: Bus>(&mut self, bus: &mut B, a: u16) -> u8 {
        self.cycles += 1;
        bus.read(a)
    }

    #[inline]
    fn wr<B: Bus>(&mut self, bus: &mut B, a: u16, v: u8) {
        self.cycles += 1;
        bus.write(a, v)
    }

    #[inline]
    fn io<B: Bus>(&mut self, bus: &mut B) {
        self.cycles += 1;
        bus.idle()
    }

    fn fetch<B: Bus>(&mut self, bus: &mut B) -> u8 {
        let pc = self.pc;
        self.pc = pc.wrapping_add(1);
        self.rd(bus, pc)
    }

    fn fetch16<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let lo = self.fetch(bus);
        let hi = self.fetch(bus);
        u16::from_le_bytes([lo, hi])
    }

    /// The operand-byte read of a one-byte instruction (PC not advanced).
    fn dummy<B: Bus>(&mut self, bus: &mut B) {
        let pc = self.pc;
        self.rd(bus, pc);
    }

    fn dp(&self, off: u8) -> u16 {
        if self.psw & flag::P != 0 {
            0x100 | off as u16
        } else {
            off as u16
        }
    }

    fn push<B: Bus>(&mut self, bus: &mut B, v: u8) {
        let s = self.sp;
        self.wr(bus, 0x100 | s as u16, v);
        self.sp = s.wrapping_sub(1);
    }

    fn pull<B: Bus>(&mut self, bus: &mut B) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        let s = self.sp;
        self.rd(bus, 0x100 | s as u16)
    }

    // ---- flags ----

    fn set(&mut self, f: u8, on: bool) {
        if on {
            self.psw |= f;
        } else {
            self.psw &= !f;
        }
    }

    fn nz(&mut self, v: u8) {
        self.set(flag::N, v & 0x80 != 0);
        self.set(flag::Z, v == 0);
    }

    fn nz16(&mut self, v: u16) {
        self.set(flag::N, v & 0x8000 != 0);
        self.set(flag::Z, v == 0);
    }

    fn carry(&self) -> bool {
        self.psw & flag::C != 0
    }

    pub fn ya(&self) -> u16 {
        u16::from_le_bytes([self.a, self.y])
    }

    fn set_ya(&mut self, v: u16) {
        self.a = v as u8;
        self.y = (v >> 8) as u8;
    }

    // ---- arithmetic ----

    fn add(&mut self, l: u8, r: u8) -> u8 {
        let c = self.carry() as u16;
        let sum = l as u16 + r as u16 + c;
        let out = sum as u8;
        self.set(flag::C, sum > 0xFF);
        self.set(flag::H, (l & 15) as u16 + (r & 15) as u16 + c > 15);
        self.set(flag::V, !(l ^ r) & (l ^ out) & 0x80 != 0);
        self.nz(out);
        out
    }

    fn compare(&mut self, l: u8, r: u8) {
        self.set(flag::C, l >= r);
        self.nz(l.wrapping_sub(r));
    }

    /// `l op r`; returns the new left value (unchanged for CMP).
    fn alu(&mut self, op: Alu, l: u8, r: u8) -> u8 {
        let out = match op {
            Alu::Or => l | r,
            Alu::And => l & r,
            Alu::Eor => l ^ r,
            Alu::Cmp => {
                self.compare(l, r);
                return l;
            }
            Alu::Adc => return self.add(l, r),
            Alu::Sbc => return self.add(l, !r),
        };
        self.nz(out);
        out
    }

    fn shift(&mut self, op: Shift, v: u8) -> u8 {
        let out = match op {
            Shift::Asl => {
                self.set(flag::C, v & 0x80 != 0);
                v << 1
            }
            Shift::Rol => {
                let c = self.carry() as u8;
                self.set(flag::C, v & 0x80 != 0);
                v << 1 | c
            }
            Shift::Lsr => {
                self.set(flag::C, v & 1 != 0);
                v >> 1
            }
            Shift::Ror => {
                let c = (self.carry() as u8) << 7;
                self.set(flag::C, v & 1 != 0);
                v >> 1 | c
            }
            Shift::Dec => v.wrapping_sub(1),
            Shift::Inc => v.wrapping_add(1),
        };
        self.nz(out);
        out
    }

    /// 16-bit add as two chained 8-bit adds (H from bit 11).
    fn add16(&mut self, l: u16, r: u16, carry_in: bool) -> u16 {
        let c = carry_in as u32;
        let sum = l as u32 + r as u32 + c;
        let out = sum as u16;
        self.set(flag::C, sum > 0xFFFF);
        self.set(flag::H, (l & 0xFFF) as u32 + (r & 0xFFF) as u32 + c > 0xFFF);
        self.set(flag::V, !(l ^ r) & (l ^ out) & 0x8000 != 0);
        self.nz16(out);
        out
    }

    /// YA / X -> A quotient, Y remainder. Quotients past 8 bits follow
    /// the divider's 9-bit shift-subtract behavior.
    fn divide(&mut self) {
        let ya = self.ya() as u32;
        let x = self.x as u32;
        self.set(flag::H, (self.y & 15) >= (self.x & 15));
        self.set(flag::V, self.y as u32 >= x);
        if (self.y as u32) < x << 1 {
            self.a = (ya / x) as u8;
            self.y = (ya % x) as u8;
        } else {
            let rest = ya - (x << 9);
            let d = 256 - x;
            self.a = (255 - rest / d) as u8;
            self.y = (x + rest % d) as u8;
        }
        self.nz(self.a);
    }

    // ---- effective addresses ----

    fn ea_dp<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let o = self.fetch(bus);
        self.dp(o)
    }

    fn ea_dp_idx<B: Bus>(&mut self, bus: &mut B, i: u8) -> u16 {
        let o = self.fetch(bus);
        self.io(bus);
        self.dp(o.wrapping_add(i))
    }

    fn ea_abs_idx<B: Bus>(&mut self, bus: &mut B, i: u8) -> u16 {
        let a = self.fetch16(bus);
        self.io(bus);
        a.wrapping_add(i as u16)
    }

    /// Little-endian pointer from the direct page (high byte wraps in-page).
    fn ptr<B: Bus>(&mut self, bus: &mut B, o: u8) -> u16 {
        let lo = self.dp(o);
        let lo = self.rd(bus, lo);
        let hi = self.dp(o.wrapping_add(1));
        let hi = self.rd(bus, hi);
        u16::from_le_bytes([lo, hi])
    }

    /// [dp+X]
    fn ea_ind_x<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let o = self.fetch(bus);
        self.io(bus);
        self.ptr(bus, o.wrapping_add(self.x))
    }

    /// [dp]+Y as a read operand: the internal cycle precedes the pointer.
    fn ea_ind_y_read<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let o = self.fetch(bus);
        self.io(bus);
        self.ptr(bus, o).wrapping_add(self.y as u16)
    }

    /// [dp]+Y as a store target: pointer first, then the internal cycle.
    fn ea_ind_y_write<B: Bus>(&mut self, bus: &mut B) -> u16 {
        let o = self.fetch(bus);
        let p = self.ptr(bus, o);
        self.io(bus);
        p.wrapping_add(self.y as u16)
    }

    /// Operand address of the A-column group (low nibble 4..7): dp, abs,
    /// (X), [dp+X] on even rows; dp+X, abs+X, abs+Y, [dp]+Y on odd rows.
    fn ea_group<B: Bus>(&mut self, bus: &mut B, op: u8) -> u16 {
        match (op & 0x10 != 0, op & 0x0F) {
            (false, 4) => self.ea_dp(bus),
            (false, 5) => self.fetch16(bus),
            (false, 6) => {
                self.dummy(bus);
                self.dp(self.x)
            }
            (false, _) => self.ea_ind_x(bus),
            (true, 4) => self.ea_dp_idx(bus, self.x),
            (true, 5) => self.ea_abs_idx(bus, self.x),
            (true, 6) => self.ea_abs_idx(bus, self.y),
            (true, _) => self.ea_ind_y_read(bus),
        }
    }

    /// 13-bit address + bit number of the absolute bit instructions.
    fn mem_bit<B: Bus>(&mut self, bus: &mut B) -> (u16, u8) {
        let v = self.fetch16(bus);
        (v & 0x1FFF, (v >> 13) as u8)
    }

    fn branch<B: Bus>(&mut self, bus: &mut B, take: bool) {
        let rel = self.fetch(bus) as i8;
        if take {
            self.io(bus);
            self.io(bus);
            self.pc = self.pc.wrapping_add(rel as u16);
        }
    }

    fn push_pc<B: Bus>(&mut self, bus: &mut B) {
        let pc = self.pc;
        self.push(bus, (pc >> 8) as u8);
        self.push(bus, pc as u8);
    }

    /// Last cycle of the two-operand memory ALU forms: CMP spends an
    /// internal cycle, the rest write the result back.
    fn mem_alu_tail<B: Bus>(&mut self, bus: &mut B, op: Alu, a: u16, d: u8, s: u8) {
        let r = self.alu(op, d, s);
        if op == Alu::Cmp {
            self.io(bus);
        } else {
            self.wr(bus, a, r);
        }
    }

    // ---- the decoder ----

    fn exec<B: Bus>(&mut self, bus: &mut B, op: u8) {
        let row = (op >> 5) as usize; // high-nibble pair
        let lo = op & 0x0F;
        let odd = op & 0x10 != 0;

        // Regular blocks.
        match lo {
            0x0 if odd => {
                // BPL BMI BVC BVS BCC BCS BNE BEQ
                let f = [flag::N, flag::V, flag::C, flag::Z][row >> 1];
                let take = (self.psw & f != 0) == (row & 1 != 0);
                return self.branch(bus, take);
            }
            0x1 => {
                // TCALL n
                self.dummy(bus);
                self.io(bus);
                self.push_pc(bus);
                self.io(bus);
                let v = 0xFFDE - 2 * (op >> 4) as u16;
                let l = self.rd(bus, v);
                let h = self.rd(bus, v + 1);
                self.pc = u16::from_le_bytes([l, h]);
                return;
            }
            0x2 => {
                // SET1 / CLR1 dp.bit
                let a = self.ea_dp(bus);
                let v = self.rd(bus, a);
                let m = 1u8 << (op >> 5);
                return self.wr(bus, a, if odd { v & !m } else { v | m });
            }
            0x3 => {
                // BBS / BBC dp.bit, rel
                let a = self.ea_dp(bus);
                let v = self.rd(bus, a);
                self.io(bus);
                let set = v >> (op >> 5) & 1 != 0;
                return self.branch(bus, set != odd);
            }
            0x4..=0x7 if row < 6 => {
                let a = self.ea_group(bus, op);
                let v = self.rd(bus, a);
                self.a = self.alu(ALU_ROWS[row], self.a, v);
                return;
            }
            0x8 if row < 6 && !odd => {
                let v = self.fetch(bus);
                self.a = self.alu(ALU_ROWS[row], self.a, v);
                return;
            }
            0x8 if row < 6 => {
                // op dp, #imm
                let imm = self.fetch(bus);
                let a = self.ea_dp(bus);
                let d = self.rd(bus, a);
                return self.mem_alu_tail(bus, ALU_ROWS[row], a, d, imm);
            }
            0x9 if row < 6 && !odd => {
                // op dp(dst), dp(src) — source operand first
                let s = self.ea_dp(bus);
                let s = self.rd(bus, s);
                let a = self.ea_dp(bus);
                let d = self.rd(bus, a);
                return self.mem_alu_tail(bus, ALU_ROWS[row], a, d, s);
            }
            0x9 if row < 6 => {
                // op (X), (Y)
                self.dummy(bus);
                let s = self.dp(self.y);
                let s = self.rd(bus, s);
                let a = self.dp(self.x);
                let d = self.rd(bus, a);
                return self.mem_alu_tail(bus, ALU_ROWS[row], a, d, s);
            }
            0xB | 0xC if row < 6 && !(lo == 0xC && odd) => {
                // ASL/ROL/LSR/ROR/DEC/INC on dp, dp+X, abs
                let a = match (lo, odd) {
                    (0xB, false) => self.ea_dp(bus),
                    (0xB, true) => self.ea_dp_idx(bus, self.x),
                    _ => self.fetch16(bus),
                };
                let v = self.rd(bus, a);
                let r = self.shift(SHIFT_ROWS[row], v);
                return self.wr(bus, a, r);
            }
            _ => {}
        }

        match op {
            0x00 => self.dummy(bus),
            0x20 | 0x40 | 0x60 | 0x80 | 0xE0 => {
                self.dummy(bus);
                match op {
                    0x20 => self.psw &= !flag::P,
                    0x40 => self.psw |= flag::P,
                    0x60 => self.psw &= !flag::C,
                    0x80 => self.psw |= flag::C,
                    _ => self.psw &= !(flag::V | flag::H),
                }
            }
            0xA0 | 0xC0 | 0xED => {
                self.dummy(bus);
                self.io(bus);
                match op {
                    0xA0 => self.psw |= flag::I,
                    0xC0 => self.psw &= !flag::I,
                    _ => self.psw ^= flag::C,
                }
            }

            // ---- MOV mem, A ----
            0xC4..=0xC7 | 0xD4..=0xD6 => {
                let a = self.ea_group(bus, op);
                self.rd(bus, a);
                let v = self.a;
                self.wr(bus, a, v);
            }
            0xD7 => {
                let a = self.ea_ind_y_write(bus);
                self.rd(bus, a);
                let v = self.a;
                self.wr(bus, a, v);
            }
            // ---- MOV A, mem ----
            0xE4..=0xE7 | 0xF4..=0xF7 => {
                let a = self.ea_group(bus, op);
                self.a = self.rd(bus, a);
                self.nz(self.a);
            }
            0xE8 => {
                self.a = self.fetch(bus);
                self.nz(self.a);
            }
            0xCD => {
                self.x = self.fetch(bus);
                self.nz(self.x);
            }
            0x8D => {
                self.y = self.fetch(bus);
                self.nz(self.y);
            }

            // ---- MOV X/Y loads ----
            0xF8 | 0xF9 | 0xE9 | 0xEB | 0xFB | 0xEC => {
                let a = match op {
                    0xF8 | 0xEB => self.ea_dp(bus),
                    0xF9 => self.ea_dp_idx(bus, self.y),
                    0xFB => self.ea_dp_idx(bus, self.x),
                    _ => self.fetch16(bus),
                };
                let v = self.rd(bus, a);
                if matches!(op, 0xF8 | 0xF9 | 0xE9) {
                    self.x = v;
                } else {
                    self.y = v;
                }
                self.nz(v);
            }
            // ---- MOV X/Y stores ----
            0xD8 | 0xD9 | 0xC9 | 0xCB | 0xDB | 0xCC => {
                let a = match op {
                    0xD8 | 0xCB => self.ea_dp(bus),
                    0xD9 => self.ea_dp_idx(bus, self.y),
                    0xDB => self.ea_dp_idx(bus, self.x),
                    _ => self.fetch16(bus),
                };
                self.rd(bus, a);
                let v = if matches!(op, 0xD8 | 0xD9 | 0xC9) {
                    self.x
                } else {
                    self.y
                };
                self.wr(bus, a, v);
            }
            0xAF => {
                // MOV (X)+, A
                self.dummy(bus);
                self.io(bus);
                let a = self.dp(self.x);
                let v = self.a;
                self.wr(bus, a, v);
                self.x = self.x.wrapping_add(1);
            }
            0xBF => {
                // MOV A, (X)+
                self.dummy(bus);
                let a = self.dp(self.x);
                self.a = self.rd(bus, a);
                self.io(bus);
                self.x = self.x.wrapping_add(1);
                self.nz(self.a);
            }
            0x8F => {
                // MOV dp, #imm
                let v = self.fetch(bus);
                let a = self.ea_dp(bus);
                self.rd(bus, a);
                self.wr(bus, a, v);
            }
            0xFA => {
                // MOV dp, dp (no read of the destination)
                let s = self.ea_dp(bus);
                let v = self.rd(bus, s);
                let d = self.ea_dp(bus);
                self.wr(bus, d, v);
            }

            // ---- register transfers ----
            0x5D | 0x7D | 0xDD | 0xFD | 0x9D | 0xBD => {
                self.dummy(bus);
                let v = match op {
                    0x5D | 0xFD => self.a,
                    0x7D | 0xBD => self.x,
                    0xDD => self.y,
                    _ => self.sp,
                };
                match op {
                    0x5D | 0x9D => self.x = v,
                    0x7D | 0xDD => self.a = v,
                    0xFD => self.y = v,
                    _ => {
                        // MOV SP, X leaves the flags alone.
                        self.sp = v;
                        return;
                    }
                }
                self.nz(v);
            }

            // ---- compares on X / Y ----
            0xC8 | 0xAD => {
                let v = self.fetch(bus);
                let r = if op == 0xC8 { self.x } else { self.y };
                self.compare(r, v);
            }
            0x3E | 0x1E | 0x7E | 0x5E => {
                let a = if op & 0x20 != 0 {
                    self.ea_dp(bus)
                } else {
                    self.fetch16(bus)
                };
                let v = self.rd(bus, a);
                let r = if op < 0x40 { self.x } else { self.y };
                self.compare(r, v);
            }

            // ---- register read-modify-write ----
            0x1C | 0x3C | 0x5C | 0x7C | 0x9C | 0xBC => {
                self.dummy(bus);
                self.a = self.shift(SHIFT_ROWS[row], self.a);
            }
            0x1D | 0x3D => {
                self.dummy(bus);
                let s = if op == 0x1D { Shift::Dec } else { Shift::Inc };
                self.x = self.shift(s, self.x);
            }
            0xDC | 0xFC => {
                self.dummy(bus);
                let s = if op == 0xDC { Shift::Dec } else { Shift::Inc };
                self.y = self.shift(s, self.y);
            }

            // ---- 16-bit ----
            0x1A | 0x3A => {
                // DECW / INCW dp: low byte written before the high is read
                let o = self.fetch(bus);
                let la = self.dp(o);
                let l = self.rd(bus, la);
                let step = if op == 0x1A { 0xFFFFu16 } else { 1 };
                self.wr(bus, la, l.wrapping_add(step as u8));
                let ha = self.dp(o.wrapping_add(1));
                let h = self.rd(bus, ha);
                let w = u16::from_le_bytes([l, h]).wrapping_add(step);
                self.wr(bus, ha, (w >> 8) as u8);
                self.nz16(w);
            }
            0x5A | 0x7A | 0x9A | 0xBA => {
                // CMPW / ADDW / SUBW / MOVW YA, dp
                let o = self.fetch(bus);
                let la = self.dp(o);
                let l = self.rd(bus, la);
                if op != 0x5A {
                    self.io(bus);
                }
                let ha = self.dp(o.wrapping_add(1));
                let h = self.rd(bus, ha);
                let w = u16::from_le_bytes([l, h]);
                let ya = self.ya();
                match op {
                    0x5A => {
                        self.set(flag::C, ya >= w);
                        self.nz16(ya.wrapping_sub(w));
                    }
                    0x7A => {
                        let r = self.add16(ya, w, false);
                        self.set_ya(r);
                    }
                    0x9A => {
                        let r = self.add16(ya, !w, true);
                        self.set_ya(r);
                    }
                    _ => {
                        self.set_ya(w);
                        self.nz16(w);
                    }
                }
            }
            0xDA => {
                // MOVW dp, YA
                let o = self.fetch(bus);
                let la = self.dp(o);
                self.rd(bus, la);
                let a = self.a;
                self.wr(bus, la, a);
                let ha = self.dp(o.wrapping_add(1));
                let y = self.y;
                self.wr(bus, ha, y);
            }

            // ---- multiply / divide / decimal ----
            0xCF => {
                self.dummy(bus);
                for _ in 0..7 {
                    self.io(bus);
                }
                let p = self.y as u16 * self.a as u16;
                self.set_ya(p);
                self.nz(self.y);
            }
            0x9E => {
                self.dummy(bus);
                for _ in 0..10 {
                    self.io(bus);
                }
                self.divide();
            }
            0xDF => {
                // DAA
                self.dummy(bus);
                self.io(bus);
                if self.carry() || self.a > 0x99 {
                    self.a = self.a.wrapping_add(0x60);
                    self.psw |= flag::C;
                }
                if self.psw & flag::H != 0 || self.a & 15 > 9 {
                    self.a = self.a.wrapping_add(6);
                }
                self.nz(self.a);
            }
            0xBE => {
                // DAS
                self.dummy(bus);
                self.io(bus);
                if !self.carry() || self.a > 0x99 {
                    self.a = self.a.wrapping_sub(0x60);
                    self.psw &= !flag::C;
                }
                if self.psw & flag::H == 0 || self.a & 15 > 9 {
                    self.a = self.a.wrapping_sub(6);
                }
                self.nz(self.a);
            }
            0x9F => {
                // XCN
                self.dummy(bus);
                for _ in 0..3 {
                    self.io(bus);
                }
                self.a = self.a.rotate_left(4);
                self.nz(self.a);
            }

            // ---- branches and loops ----
            0x2F => {
                let rel = self.fetch(bus) as i8;
                self.io(bus);
                self.io(bus);
                self.pc = self.pc.wrapping_add(rel as u16);
            }
            0x2E | 0xDE => {
                // CBNE dp / dp+X
                let a = if op == 0x2E {
                    self.ea_dp(bus)
                } else {
                    self.ea_dp_idx(bus, self.x)
                };
                let v = self.rd(bus, a);
                self.io(bus);
                let take = self.a != v;
                self.branch(bus, take);
            }
            0x6E => {
                // DBNZ dp
                let a = self.ea_dp(bus);
                let v = self.rd(bus, a).wrapping_sub(1);
                self.wr(bus, a, v);
                self.branch(bus, v != 0);
            }
            0xFE => {
                // DBNZ Y
                self.dummy(bus);
                self.io(bus);
                self.y = self.y.wrapping_sub(1);
                let take = self.y != 0;
                self.branch(bus, take);
            }

            // ---- jumps, calls, stack ----
            0x5F => self.pc = self.fetch16(bus),
            0x1F => {
                let a = self.ea_abs_idx(bus, self.x);
                let l = self.rd(bus, a);
                let h = self.rd(bus, a.wrapping_add(1));
                self.pc = u16::from_le_bytes([l, h]);
            }
            0x3F => {
                let t = self.fetch16(bus);
                self.io(bus);
                self.push_pc(bus);
                self.io(bus);
                self.io(bus);
                self.pc = t;
            }
            0x4F => {
                let n = self.fetch(bus);
                self.io(bus);
                self.push_pc(bus);
                self.io(bus);
                self.pc = 0xFF00 | n as u16;
            }
            0x0F => {
                // BRK
                self.dummy(bus);
                self.push_pc(bus);
                let p = self.psw;
                self.push(bus, p);
                self.io(bus);
                let l = self.rd(bus, 0xFFDE);
                let h = self.rd(bus, 0xFFDF);
                self.pc = u16::from_le_bytes([l, h]);
                self.psw = (self.psw | flag::B) & !flag::I;
            }
            0x6F | 0x7F => {
                // RET / RETI
                self.dummy(bus);
                self.io(bus);
                if op == 0x7F {
                    self.psw = self.pull(bus);
                }
                let l = self.pull(bus);
                let h = self.pull(bus);
                self.pc = u16::from_le_bytes([l, h]);
            }
            0x0D | 0x2D | 0x4D | 0x6D => {
                self.dummy(bus);
                let v = [self.psw, self.a, self.x, self.y][(op >> 5) as usize];
                self.push(bus, v);
                self.io(bus);
            }
            0x8E | 0xAE | 0xCE | 0xEE => {
                self.dummy(bus);
                self.io(bus);
                let v = self.pull(bus);
                match op {
                    0x8E => self.psw = v,
                    0xAE => self.a = v,
                    0xCE => self.x = v,
                    _ => self.y = v,
                }
            }

            // ---- absolute bit operations ----
            0x0A | 0x2A | 0x4A | 0x6A | 0x8A | 0xAA => {
                let (a, b) = self.mem_bit(bus);
                let bit = self.rd(bus, a) >> b & 1 != 0;
                let c = self.carry();
                let r = match op {
                    0x0A => c | bit,
                    0x2A => c | !bit,
                    0x4A => c & bit,
                    0x6A => c & !bit,
                    0x8A => c ^ bit,
                    _ => bit,
                };
                if matches!(op, 0x0A | 0x2A | 0x8A) {
                    self.io(bus);
                }
                self.set(flag::C, r);
            }
            0xCA => {
                // MOV1 m.b, C
                let (a, b) = self.mem_bit(bus);
                let v = self.rd(bus, a);
                self.io(bus);
                let v = (v & !(1 << b)) | (self.carry() as u8) << b;
                self.wr(bus, a, v);
            }
            0xEA => {
                // NOT1 m.b
                let (a, b) = self.mem_bit(bus);
                let v = self.rd(bus, a);
                self.wr(bus, a, v ^ 1 << b);
            }
            0x0E | 0x4E => {
                // TSET1 / TCLR1 abs: flags as CMP A, mem (N Z only)
                let a = self.fetch16(bus);
                let v = self.rd(bus, a);
                self.rd(bus, a);
                self.nz(self.a.wrapping_sub(v));
                let r = if op == 0x0E { v | self.a } else { v & !self.a };
                self.wr(bus, a, r);
            }

            0xEF | 0xFF => {
                // SLEEP / STOP
                self.dummy(bus);
                self.io(bus);
                self.halted = true;
            }
            _ => unreachable!("opcode {op:02X} not decoded"),
        }
    }

    // ---- savestates ----

    pub fn save(&self, w: &mut Writer) {
        for v in [self.a, self.x, self.y, self.sp, self.psw] {
            w.u8(v);
        }
        w.u16(self.pc);
        w.bool(self.halted);
        w.u64(self.cycles);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.a = r.u8()?;
        self.x = r.u8()?;
        self.y = r.u8()?;
        self.sp = r.u8()?;
        self.psw = r.u8()?;
        self.pc = r.u16()?;
        self.halted = r.bool()?;
        self.cycles = r.u64()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ram(Vec<u8>);
    impl Bus for Ram {
        fn read(&mut self, a: u16) -> u8 {
            self.0[a as usize]
        }
        fn write(&mut self, a: u16, v: u8) {
            self.0[a as usize] = v;
        }
        fn idle(&mut self) {}
    }

    #[test]
    fn mul_div_and_savestate() {
        let mut m = Ram(vec![0; 0x10000]);
        // MOV A,#$20 ; MOV Y,#$03 ; MUL YA ; MOV X,#$07 ; DIV YA,X
        m.0[0x200..0x209].copy_from_slice(&[0xE8, 0x20, 0x8D, 0x03, 0xCF, 0xCD, 0x07, 0x9E, 0x00]);
        let mut c = Cpu::new();
        c.pc = 0x200;
        for _ in 0..3 {
            c.step(&mut m);
        }
        assert_eq!(c.ya(), 0x60);
        c.step(&mut m);
        assert_eq!(c.step(&mut m), 12);
        assert_eq!((c.a, c.y), (0x60 / 7, 0x60 % 7));
        let mut w = Writer::new();
        c.save(&mut w);
        let mut d = Cpu::new();
        d.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!((d.a, d.y, d.pc, d.cycles), (c.a, c.y, c.pc, c.cycles));
    }
}
