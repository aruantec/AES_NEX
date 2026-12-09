//! Instruction decode and execution.
//!
//! Pipeline: `pipe` holds the byte at R15 - 1. A step executes it and
//! prefetches the next byte, so during execution R15 is the address of
//! the following byte. An instruction that writes R15 still lets the
//! already-fetched byte run (the delay slot) before fetching resumes.

use super::{CFGR_FAST_MUL, Gsu};

impl Gsu {
    pub(crate) fn step(&mut self) {
        let op = self.pipe;
        self.jumped = false;
        self.pipe = self.fetch();
        self.exec(op);
        if !self.jumped {
            self.r[15] = self.r[15].wrapping_add(1);
        }
    }

    /// An immediate operand byte from the instruction stream.
    fn imm(&mut self) -> u8 {
        let v = self.pipe;
        self.r[15] = self.r[15].wrapping_add(1);
        self.pipe = self.fetch();
        v
    }

    fn imm16(&mut self) -> u16 {
        let lo = self.imm();
        let hi = self.imm();
        u16::from_le_bytes([lo, hi])
    }

    pub(crate) fn set_r(&mut self, n: u8, v: u16) {
        self.r[n as usize] = v;
        match n {
            14 => self.rom_reload(),
            15 => self.jumped = true,
            _ => {}
        }
    }

    fn sreg(&self) -> u16 {
        self.r[self.src as usize]
    }

    fn set_dreg(&mut self, v: u16) {
        self.set_r(self.dst, v);
    }

    fn zs(&mut self, v: u16) {
        self.z = v == 0;
        self.s = v & 0x8000 != 0;
    }

    /// Clears the prefix state after a non-prefix instruction.
    fn done(&mut self) {
        self.alt = 0;
        self.b = false;
        self.src = 0;
        self.dst = 0;
    }

    /// Result to Dreg with Z/S, then prefixes cleared.
    fn result(&mut self, v: u16) {
        self.zs(v);
        self.set_dreg(v);
        self.done();
    }

    fn add(&mut self, a: u16, b: u16, c: bool) {
        let sum = a as u32 + b as u32 + c as u32;
        let r = sum as u16;
        self.cy = sum > 0xFFFF;
        self.ov = (!(a ^ b) & (a ^ r)) & 0x8000 != 0;
        self.result(r);
    }

    /// a - b - borrow; returns the difference with all flags set.
    fn sub_flags(&mut self, a: u16, b: u16, borrow: bool) -> u16 {
        let d = a as i32 - b as i32 - borrow as i32;
        let r = d as u16;
        self.cy = d >= 0;
        self.ov = ((a ^ b) & (a ^ r)) & 0x8000 != 0;
        self.zs(r);
        r
    }

    /// Multiplier time beyond the opcode cycle.
    fn mul_wait(&mut self, slow: u64) {
        if self.cfgr & CFGR_FAST_MUL == 0 {
            self.tick(slow);
        }
    }

    /// COLOR / GETC source through POR's high-nibble and freeze bits.
    pub(crate) fn color_in(&self, v: u8) -> u8 {
        let mut c = v;
        if self.por & 0x04 != 0 {
            c = (self.colr & 0xF0) | (c >> 4);
        }
        if self.por & 0x08 != 0 {
            c = (self.colr & 0xF0) | (c & 0x0F);
        }
        c
    }

    fn branch(&mut self, take: bool) {
        let e = self.imm() as i8;
        if take {
            let t = self.r[15].wrapping_add(e as u16);
            self.set_r(15, t);
        }
    }

    pub(crate) fn exec(&mut self, op: u8) {
        let n = op & 15;
        let alt = self.alt;
        match op {
            0x00 => {
                self.stop();
                self.done();
            }
            0x01 => self.done(),
            0x02 => {
                let base = self.r[15] & 0xFFF0;
                if base != self.cbr {
                    self.cbr = base;
                    self.cache_valid = 0;
                }
                self.done();
            }
            0x03 => {
                let v = self.sreg();
                self.cy = v & 1 != 0;
                self.result(v >> 1);
            }
            0x04 => {
                let v = self.sreg();
                let r = (v << 1) | self.cy as u16;
                self.cy = v & 0x8000 != 0;
                self.result(r);
            }
            0x05 => self.branch(true),
            0x06 => self.branch(self.s == self.ov),
            0x07 => self.branch(self.s != self.ov),
            0x08 => self.branch(!self.z),
            0x09 => self.branch(self.z),
            0x0A => self.branch(!self.s),
            0x0B => self.branch(self.s),
            0x0C => self.branch(!self.cy),
            0x0D => self.branch(self.cy),
            0x0E => self.branch(!self.ov),
            0x0F => self.branch(self.ov),
            // TO / MOVE
            0x10..=0x1F => {
                if self.b {
                    let v = self.sreg();
                    self.set_r(n, v);
                    self.done();
                } else {
                    self.dst = n;
                }
            }
            // WITH
            0x20..=0x2F => {
                self.src = n;
                self.dst = n;
                self.b = true;
            }
            // STW / STB (Rn)
            0x30..=0x3B => {
                let a = self.r[n as usize];
                let v = self.sreg();
                if alt & 1 != 0 {
                    self.ram_addr = a;
                    self.ram_write(a, v as u8);
                } else {
                    self.ram_write_word(a, v);
                }
                self.done();
            }
            0x3C => {
                let c = self.r[12].wrapping_sub(1);
                self.r[12] = c;
                self.zs(c);
                if c != 0 {
                    let t = self.r[13];
                    self.set_r(15, t);
                }
                self.done();
            }
            0x3D => self.alt = 1,
            0x3E => self.alt = 2,
            0x3F => self.alt = 3,
            // LDW / LDB (Rn)
            0x40..=0x4B => {
                let a = self.r[n as usize];
                let v = if alt & 1 != 0 {
                    self.ram_addr = a;
                    self.ram_read(a) as u16
                } else {
                    self.ram_read_word(a)
                };
                self.set_dreg(v);
                self.done();
            }
            0x4C => {
                if alt & 1 != 0 {
                    let c = self.rpix();
                    self.result(c as u16);
                } else {
                    self.plot();
                    self.done();
                }
            }
            0x4D => {
                let v = self.sreg().rotate_left(8);
                self.result(v);
            }
            0x4E => {
                if alt & 1 != 0 {
                    self.por = self.sreg() as u8 & 0x1F;
                } else {
                    self.colr = self.color_in(self.sreg() as u8);
                }
                self.done();
            }
            0x4F => {
                let v = !self.sreg();
                self.result(v);
            }
            // ADD / ADC / ADD # / ADC #
            0x50..=0x5F => {
                let b = if alt & 2 != 0 {
                    n as u16
                } else {
                    self.r[n as usize]
                };
                let c = alt & 1 != 0 && self.cy;
                self.add(self.sreg(), b, c);
            }
            // SUB / SBC / SUB # / CMP
            0x60..=0x6F => {
                let a = self.sreg();
                match alt {
                    0 => {
                        let r = self.sub_flags(a, self.r[n as usize], false);
                        self.set_dreg(r);
                    }
                    1 => {
                        let r = self.sub_flags(a, self.r[n as usize], !self.cy);
                        self.set_dreg(r);
                    }
                    2 => {
                        let r = self.sub_flags(a, n as u16, false);
                        self.set_dreg(r);
                    }
                    _ => {
                        self.sub_flags(a, self.r[n as usize], false);
                    }
                }
                self.done();
            }
            0x70 => {
                let r = (self.r[7] & 0xFF00) | (self.r[8] >> 8);
                self.s = r & 0x8080 != 0;
                self.ov = r & 0xC0C0 != 0;
                self.cy = r & 0xE0E0 != 0;
                self.z = r & 0xF0F0 != 0;
                self.set_dreg(r);
                self.done();
            }
            // AND / BIC / AND # / BIC #
            0x71..=0x7F => {
                let b = if alt & 2 != 0 {
                    n as u16
                } else {
                    self.r[n as usize]
                };
                let b = if alt & 1 != 0 { !b } else { b };
                let v = self.sreg() & b;
                self.result(v);
            }
            // MULT / UMULT / MULT # / UMULT #
            0x80..=0x8F => {
                let b = if alt & 2 != 0 {
                    n as u16
                } else {
                    self.r[n as usize]
                };
                let a = self.sreg();
                let v = if alt & 1 != 0 {
                    (a & 0xFF) * (b & 0xFF)
                } else {
                    ((a as u8 as i8 as i16) * (b as u8 as i8 as i16)) as u16
                };
                self.mul_wait(1);
                self.result(v);
            }
            0x90 => {
                let (a, v) = (self.ram_addr, self.sreg());
                self.ram_write_word(a, v);
                self.done();
            }
            0x91..=0x94 => {
                self.r[11] = self.r[15].wrapping_add(n as u16);
                self.done();
            }
            0x95 => {
                let v = self.sreg() as u8 as i8 as i16 as u16;
                self.result(v);
            }
            0x96 => {
                let v = self.sreg();
                self.cy = v & 1 != 0;
                let r = if alt & 1 != 0 && v == 0xFFFF {
                    0
                } else {
                    ((v as i16) >> 1) as u16
                };
                self.result(r);
            }
            0x97 => {
                let v = self.sreg();
                let r = (v >> 1) | (self.cy as u16) << 15;
                self.cy = v & 1 != 0;
                self.result(r);
            }
            // JMP / LJMP Rn
            0x98..=0x9D => {
                if alt & 1 != 0 {
                    self.pbr = self.r[n as usize] as u8 & 0x7F;
                    let t = self.sreg();
                    self.set_r(15, t);
                    self.cbr = t & 0xFFF0;
                    self.cache_valid = 0;
                } else {
                    let t = self.r[n as usize];
                    self.set_r(15, t);
                }
                self.done();
            }
            0x9E => {
                let v = self.sreg() & 0xFF;
                self.z = v == 0;
                self.s = v & 0x80 != 0;
                self.set_dreg(v);
                self.done();
            }
            // FMULT / LMULT
            0x9F => {
                let p = (self.sreg() as i16 as i32) * (self.r[6] as i16 as i32);
                if alt & 1 != 0 {
                    self.r[4] = p as u16;
                }
                self.cy = p & 0x8000 != 0;
                self.mul_wait(4);
                self.result((p >> 16) as u16);
            }
            // IBT / LMS / SMS
            0xA0..=0xAF => {
                let k = self.imm();
                match alt {
                    0 => self.set_r(n, k as i8 as u16),
                    2 => {
                        let v = self.r[n as usize];
                        self.ram_write_word((k as u16) << 1, v);
                    }
                    _ => {
                        let v = self.ram_read_word((k as u16) << 1);
                        self.set_r(n, v);
                    }
                }
                self.done();
            }
            // FROM / MOVES
            0xB0..=0xBF => {
                if self.b {
                    let v = self.r[n as usize];
                    self.ov = v & 0x80 != 0;
                    self.result(v);
                } else {
                    self.src = n;
                }
            }
            0xC0 => {
                let v = self.sreg() >> 8;
                self.z = v == 0;
                self.s = v & 0x80 != 0;
                self.set_dreg(v);
                self.done();
            }
            // OR / XOR / OR # / XOR #
            0xC1..=0xCF => {
                let b = if alt & 2 != 0 {
                    n as u16
                } else {
                    self.r[n as usize]
                };
                let v = if alt & 1 != 0 {
                    self.sreg() ^ b
                } else {
                    self.sreg() | b
                };
                self.result(v);
            }
            0xD0..=0xDE => {
                let v = self.r[n as usize].wrapping_add(1);
                self.zs(v);
                self.set_r(n, v);
                self.done();
            }
            0xDF => {
                match alt {
                    2 => self.rambr = self.sreg() as u8 & 1,
                    3 => self.rombr = self.sreg() as u8 & 0x7F,
                    _ => {
                        let c = self.rom_take();
                        self.colr = self.color_in(c);
                    }
                }
                self.done();
            }
            0xE0..=0xEE => {
                let v = self.r[n as usize].wrapping_sub(1);
                self.zs(v);
                self.set_r(n, v);
                self.done();
            }
            // GETB / GETBH / GETBL / GETBS
            0xEF => {
                let c = self.rom_take() as u16;
                let s = self.sreg();
                let v = match alt {
                    0 => c,
                    1 => (s & 0x00FF) | c << 8,
                    2 => (s & 0xFF00) | c,
                    _ => c as u8 as i8 as u16,
                };
                self.set_dreg(v);
                self.done();
            }
            // IWT / LM / SM
            0xF0..=0xFF => {
                let k = self.imm16();
                match alt {
                    0 => self.set_r(n, k),
                    2 => {
                        let v = self.r[n as usize];
                        self.ram_write_word(k, v);
                    }
                    _ => {
                        let v = self.ram_read_word(k);
                        self.set_r(n, v);
                    }
                }
                self.done();
            }
        }
    }
}
