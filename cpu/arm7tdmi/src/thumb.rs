//! Thumb (16-bit) instruction set.

use crate::{Arm7, Bus, T_BIT, mul_cycles, shift_imm, shift_reg};

impl Arm7 {
    pub(crate) fn exec_thumb<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let lo3 = |s: u32| ((op >> s) & 7) as usize;
        match op >> 11 {
            // Move shifted register (LSL / LSR / ASR #imm5).
            0b00000..=0b00010 => {
                let (v, c) = shift_imm(op >> 11, (op >> 6) & 31, self.r[lo3(3)], self.c);
                self.set_nz(v);
                self.c = c;
                self.r[lo3(0)] = v;
            }
            // ADD / SUB register or imm3.
            0b00011 => {
                let a = self.r[lo3(3)];
                let b = if op & (1 << 10) != 0 {
                    (op >> 6) & 7
                } else {
                    self.r[lo3(6)]
                };
                let v = if op & (1 << 9) != 0 {
                    self.sbc(a, b, true, true)
                } else {
                    self.adc(a, b, false, true)
                };
                self.r[lo3(0)] = v;
            }
            // MOV / CMP / ADD / SUB imm8.
            0b00100..=0b00111 => {
                let rd = lo3(8);
                let imm = op & 0xFF;
                match (op >> 11) & 3 {
                    0 => {
                        self.set_nz(imm);
                        self.r[rd] = imm;
                    }
                    1 => {
                        self.sbc(self.r[rd], imm, true, true);
                    }
                    2 => self.r[rd] = self.adc(self.r[rd], imm, false, true),
                    _ => self.r[rd] = self.sbc(self.r[rd], imm, true, true),
                }
            }
            0b01000 => {
                if op & (1 << 10) == 0 {
                    self.thumb_alu(bus, op);
                } else {
                    self.thumb_hi(bus, op);
                }
            }
            // LDR Rd, [PC, #imm8*4] (PC word aligned).
            0b01001 => {
                let addr = (self.r[15] & !2).wrapping_add((op & 0xFF) << 2);
                let v = Self::load32(bus, addr, false);
                bus.idle(1);
                self.r[lo3(8)] = v;
            }
            // Load / store with register offset, sign-extended forms.
            0b01010 | 0b01011 => {
                let addr = self.r[lo3(3)].wrapping_add(self.r[lo3(6)]);
                let rd = lo3(0);
                match (op >> 9) & 7 {
                    0b000 => self.t_store32(bus, addr, rd),
                    0b010 => self.t_store8(bus, addr, rd),
                    0b100 => self.t_load(bus, rd, |b| Self::load32(b, addr, false)),
                    0b110 => self.t_load(bus, rd, |b| b.read8(addr, false) as u32),
                    0b001 => self.t_store16(bus, addr, rd),
                    0b011 => self.t_load(bus, rd, |b| Self::load8s(b, addr)),
                    0b101 => self.t_load(bus, rd, |b| Self::load16(b, addr)),
                    _ => self.t_load(bus, rd, |b| Self::load16s(b, addr)),
                }
            }
            // Load / store with imm5 offset.
            0b01100 => {
                let addr = self.r[lo3(3)].wrapping_add(((op >> 6) & 31) << 2);
                self.t_store32(bus, addr, lo3(0));
            }
            0b01101 => {
                let addr = self.r[lo3(3)].wrapping_add(((op >> 6) & 31) << 2);
                self.t_load(bus, lo3(0), |b| Self::load32(b, addr, false));
            }
            0b01110 => {
                let addr = self.r[lo3(3)].wrapping_add((op >> 6) & 31);
                self.t_store8(bus, addr, lo3(0));
            }
            0b01111 => {
                let addr = self.r[lo3(3)].wrapping_add((op >> 6) & 31);
                self.t_load(bus, lo3(0), |b| b.read8(addr, false) as u32);
            }
            0b10000 => {
                let addr = self.r[lo3(3)].wrapping_add(((op >> 6) & 31) << 1);
                self.t_store16(bus, addr, lo3(0));
            }
            0b10001 => {
                let addr = self.r[lo3(3)].wrapping_add(((op >> 6) & 31) << 1);
                self.t_load(bus, lo3(0), |b| Self::load16(b, addr));
            }
            // SP-relative load / store.
            0b10010 => {
                let addr = self.r[13].wrapping_add((op & 0xFF) << 2);
                self.t_store32(bus, addr, lo3(8));
            }
            0b10011 => {
                let addr = self.r[13].wrapping_add((op & 0xFF) << 2);
                self.t_load(bus, lo3(8), |b| Self::load32(b, addr, false));
            }
            // ADD Rd, PC / SP, #imm8*4.
            0b10100 => self.r[lo3(8)] = (self.r[15] & !2).wrapping_add((op & 0xFF) << 2),
            0b10101 => self.r[lo3(8)] = self.r[13].wrapping_add((op & 0xFF) << 2),
            0b10110 | 0b10111 => match (op >> 8) & 0xF {
                // ADD SP, #+-imm7*4.
                0x0 => {
                    let imm = (op & 0x7F) << 2;
                    self.r[13] = if op & 0x80 != 0 {
                        self.r[13].wrapping_sub(imm)
                    } else {
                        self.r[13].wrapping_add(imm)
                    };
                }
                // PUSH {rlist, LR} = STMDB SP!.
                0x4 | 0x5 => {
                    let list = (op & 0xFF) | ((op & 0x100) << 6);
                    self.block(bus, 13, list, true, false, true, false, false);
                }
                // POP {rlist, PC} = LDMIA SP!.
                0xC | 0xD => {
                    let list = (op & 0xFF) | ((op & 0x100) << 7);
                    self.block(bus, 13, list, false, true, true, true, false);
                }
                _ => self.undefined(bus),
            },
            // STMIA / LDMIA Rb!.
            0b11000 | 0b11001 => {
                let load = op & (1 << 11) != 0;
                self.block(bus, lo3(8), op & 0xFF, false, true, true, load, false);
            }
            // Conditional branch, SWI.
            0b11010 | 0b11011 => {
                let cond = (op >> 8) & 15;
                match cond {
                    0xF => self.software_interrupt(bus, op as u8, op),
                    0xE => self.undefined(bus),
                    _ => {
                        if self.cond(cond) {
                            let offset = ((op as u8 as i8 as i32) << 1) as u32;
                            let target = self.r[15].wrapping_add(offset);
                            self.jump(bus, target);
                        }
                    }
                }
            }
            // B #imm11.
            0b11100 => {
                let offset = (((op << 21) as i32) >> 20) as u32;
                let target = self.r[15].wrapping_add(offset);
                self.jump(bus, target);
            }
            // BL prefix: LR = PC + (imm11 << 12).
            0b11110 => {
                let offset = (((op << 21) as i32) >> 9) as u32;
                self.r[14] = self.r[15].wrapping_add(offset);
            }
            // BL suffix: PC = LR + (imm11 << 1), LR = next | 1.
            0b11111 => {
                let target = self.r[14].wrapping_add((op & 0x7FF) << 1);
                self.r[14] = self.r[15].wrapping_sub(2) | 1;
                self.jump(bus, target);
            }
            _ => self.undefined(bus),
        }
    }

    /// Format 4: ALU operations on low registers.
    fn thumb_alu<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rd = (op & 7) as usize;
        let rs = ((op >> 3) & 7) as usize;
        let a = self.r[rd];
        let b = self.r[rs];
        let res = match (op >> 6) & 15 {
            0x0 => a & b,
            0x1 => a ^ b,
            0x2..=0x4 | 0x7 => {
                bus.idle(1);
                let kind = match (op >> 6) & 15 {
                    0x2 => 0,
                    0x3 => 1,
                    0x4 => 2,
                    _ => 3,
                };
                let (v, c) = shift_reg(kind, b & 0xFF, a, self.c);
                self.c = c;
                v
            }
            0x5 => {
                let c = self.c;
                self.adc(a, b, c, true)
            }
            0x6 => {
                let c = self.c;
                self.sbc(a, b, c, true)
            }
            0x8 => {
                self.set_nz(a & b);
                return;
            }
            0x9 => self.sbc(0, b, true, true),
            0xA => {
                self.sbc(a, b, true, true);
                return;
            }
            0xB => {
                self.adc(a, b, false, true);
                return;
            }
            0xC => a | b,
            0xD => {
                // Rd = Rs * Rd; the multiplier operand is the old Rd.
                bus.idle(mul_cycles(a, true));
                a.wrapping_mul(b)
            }
            0xE => a & !b,
            _ => !b,
        };
        self.set_nz(res);
        self.r[rd] = res;
    }

    /// Format 5: ADD / CMP / MOV with high registers, BX.
    fn thumb_hi<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rd = ((op & 7) | ((op >> 4) & 8)) as usize;
        let rs = ((op >> 3) & 15) as usize;
        let b = self.r[rs];
        match (op >> 8) & 3 {
            0 => {
                let v = self.r[rd].wrapping_add(b);
                self.write_hi(bus, rd, v);
            }
            1 => {
                self.sbc(self.r[rd], b, true, true);
            }
            2 => self.write_hi(bus, rd, b),
            _ => {
                if b & 1 != 0 {
                    self.ctl |= T_BIT;
                } else {
                    self.ctl &= !T_BIT;
                }
                self.jump(bus, b);
            }
        }
    }

    #[inline]
    fn write_hi<B: Bus>(&mut self, bus: &mut B, rd: usize, v: u32) {
        if rd == 15 {
            self.jump(bus, v);
        } else {
            self.r[rd] = v;
        }
    }

    /// Thumb load: 1S + 1N + 1I.
    #[inline]
    fn t_load<B: Bus>(&mut self, bus: &mut B, rd: usize, f: impl FnOnce(&mut B) -> u32) {
        let v = f(bus);
        bus.idle(1);
        self.r[rd] = v;
    }

    #[inline]
    fn t_store32<B: Bus>(&mut self, bus: &mut B, addr: u32, rd: usize) {
        bus.write32(addr, self.r[rd], false);
        self.seq = false;
    }

    #[inline]
    fn t_store16<B: Bus>(&mut self, bus: &mut B, addr: u32, rd: usize) {
        bus.write16(addr, self.r[rd] as u16, false);
        self.seq = false;
    }

    #[inline]
    fn t_store8<B: Bus>(&mut self, bus: &mut B, addr: u32, rd: usize) {
        bus.write8(addr, self.r[rd] as u8, false);
        self.seq = false;
    }
}
