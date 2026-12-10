//! ARM (32-bit) instruction set.

use crate::{Arm7, Bus, T_BIT, bank_of, mode, mul_cycles, shift_imm, shift_reg};

impl Arm7 {
    pub(crate) fn exec_arm<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let cond = op >> 28;
        if cond != 0xE && !self.cond(cond) {
            return;
        }
        match (op >> 25) & 7 {
            0 => {
                if op & 0x0FFF_FFF0 == 0x012F_FF10 {
                    self.arm_bx(bus, op);
                } else if op & 0x90 == 0x90 {
                    if op & 0x60 == 0 {
                        if op & 0x0FC0_0000 == 0 {
                            self.arm_mul(bus, op);
                        } else if op & 0x0F80_0000 == 0x0080_0000 {
                            self.arm_mull(bus, op);
                        } else if op & 0x0FB0_0FF0 == 0x0100_0090 {
                            self.arm_swap(bus, op);
                        } else {
                            self.undefined(bus);
                        }
                    } else {
                        self.arm_halfword(bus, op);
                    }
                } else {
                    self.arm_data(bus, op);
                }
            }
            1 => self.arm_data(bus, op),
            2 => self.arm_single(bus, op),
            3 => {
                if op & 0x10 != 0 {
                    self.undefined(bus);
                } else {
                    self.arm_single(bus, op);
                }
            }
            4 => self.arm_block(bus, op),
            5 => {
                let offset = ((op << 8) as i32 >> 6) as u32;
                if op & (1 << 24) != 0 {
                    self.r[14] = self.r[15].wrapping_sub(4);
                }
                let target = self.r[15].wrapping_add(offset);
                self.jump(bus, target);
            }
            6 => self.undefined(bus),
            _ => {
                if op & (1 << 24) != 0 {
                    self.software_interrupt(bus, (op >> 16) as u8, op);
                } else {
                    self.undefined(bus);
                }
            }
        }
    }

    fn arm_bx<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let target = self.r[(op & 15) as usize];
        if target & 1 != 0 {
            self.ctl |= T_BIT;
        } else {
            self.ctl &= !T_BIT;
        }
        self.jump(bus, target);
    }

    /// Data processing and PSR transfer (TST..CMN without S).
    fn arm_data<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let opc = (op >> 21) & 15;
        let set = op & (1 << 20) != 0;
        if !set && opc & 0b1100 == 0b1000 {
            self.arm_psr(op);
            return;
        }
        let rn = ((op >> 16) & 15) as usize;
        let rd = ((op >> 12) & 15) as usize;
        let (b, sc, a);
        if op & (1 << 25) != 0 {
            let rot = ((op >> 8) & 15) * 2;
            b = (op & 0xFF).rotate_right(rot);
            sc = if rot == 0 { self.c } else { b >> 31 != 0 };
            a = self.r[rn];
        } else if op & 0x10 != 0 {
            // Shift by register: one extra internal cycle, during which
            // r15 has advanced another word.
            bus.idle(1);
            let amount = self.r[((op >> 8) & 15) as usize] & 0xFF;
            let rm = (op & 15) as usize;
            let mv = if rm == 15 {
                self.r[15].wrapping_add(4)
            } else {
                self.r[rm]
            };
            (b, sc) = shift_reg((op >> 5) & 3, amount, mv, self.c);
            a = if rn == 15 {
                self.r[15].wrapping_add(4)
            } else {
                self.r[rn]
            };
        } else {
            (b, sc) = shift_imm(
                (op >> 5) & 3,
                (op >> 7) & 31,
                self.r[(op & 15) as usize],
                self.c,
            );
            a = self.r[rn];
        }
        // Flags from the result are pointless when Rd = r15 with S (the
        // CPSR comes back from the SPSR).
        let logic_flags = set;
        let res = match opc {
            0x0 => a & b,
            0x1 => a ^ b,
            0x2 => self.sbc(a, b, true, set),
            0x3 => self.sbc(b, a, true, set),
            0x4 => self.adc(a, b, false, set),
            0x5 => {
                let c = self.c;
                self.adc(a, b, c, set)
            }
            0x6 => {
                let c = self.c;
                self.sbc(a, b, c, set)
            }
            0x7 => {
                let c = self.c;
                self.sbc(b, a, c, set)
            }
            0x8..=0xB => {
                match opc {
                    0x8 => {
                        self.set_nz(a & b);
                        self.c = sc;
                    }
                    0x9 => {
                        self.set_nz(a ^ b);
                        self.c = sc;
                    }
                    0xA => {
                        self.sbc(a, b, true, true);
                    }
                    _ => {
                        self.adc(a, b, false, true);
                    }
                }
                // Rd = r15 (the old "P" forms): CPSR = SPSR, without a
                // pipeline flush.
                if rd == 15 {
                    self.restore_cpsr();
                }
                return;
            }
            0xC => a | b,
            0xD => b,
            0xE => a & !b,
            _ => !b,
        };
        if logic_flags && matches!(opc, 0x0 | 0x1 | 0xC | 0xD | 0xE | 0xF) {
            self.set_nz(res);
            self.c = sc;
        }
        if rd == 15 {
            if set {
                self.restore_cpsr();
            }
            self.jump(bus, res);
        } else {
            self.r[rd] = res;
        }
    }

    /// MRS / MSR.
    fn arm_psr(&mut self, op: u32) {
        let use_spsr = op & (1 << 22) != 0;
        let bank = bank_of(self.ctl);
        if op & (1 << 21) == 0 {
            let v = if use_spsr && bank != 0 {
                self.spsr[bank]
            } else {
                self.cpsr()
            };
            self.r[((op >> 12) & 15) as usize] = v;
            return;
        }
        let v = if op & (1 << 25) != 0 {
            (op & 0xFF).rotate_right(((op >> 8) & 15) * 2)
        } else {
            self.r[(op & 15) as usize]
        };
        let mut mask = 0u32;
        if op & (1 << 19) != 0 {
            mask |= 0xFF00_0000;
        }
        if op & (1 << 18) != 0 {
            mask |= 0x00FF_0000;
        }
        if op & (1 << 17) != 0 {
            mask |= 0x0000_FF00;
        }
        if op & (1 << 16) != 0 {
            mask |= 0x0000_00FF;
        }
        if use_spsr {
            if bank != 0 {
                self.spsr[bank] = (self.spsr[bank] & !mask) | (v & mask);
            }
        } else {
            if self.ctl & 0x1F == mode::USER {
                mask &= 0xFF00_0000;
            }
            // Only the flags and the control byte exist; the T bit is not
            // writable through MSR.
            mask &= 0xF000_00DF;
            let new = (self.cpsr() & !mask) | (v & mask);
            self.write_cpsr(new);
        }
    }

    /// MUL / MLA: 1S + mI (+1I accumulate).
    fn arm_mul<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rd = ((op >> 16) & 15) as usize;
        let rs = self.r[((op >> 8) & 15) as usize];
        let rm = self.r[(op & 15) as usize];
        let mut res = rm.wrapping_mul(rs);
        let mut cycles = mul_cycles(rs, true);
        if op & (1 << 21) != 0 {
            res = res.wrapping_add(self.r[((op >> 12) & 15) as usize]);
            cycles += 1;
        }
        bus.idle(cycles);
        if op & (1 << 20) != 0 {
            self.set_nz(res);
        }
        self.r[rd] = res;
    }

    /// UMULL / UMLAL / SMULL / SMLAL: 1S + (m+1)I (+1I accumulate).
    fn arm_mull<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let hi = ((op >> 16) & 15) as usize;
        let lo = ((op >> 12) & 15) as usize;
        let rs = self.r[((op >> 8) & 15) as usize];
        let rm = self.r[(op & 15) as usize];
        let signed = op & (1 << 22) != 0;
        let mut res = if signed {
            (rm as i32 as i64).wrapping_mul(rs as i32 as i64) as u64
        } else {
            rm as u64 * rs as u64
        };
        let mut cycles = mul_cycles(rs, signed) + 1;
        if op & (1 << 21) != 0 {
            res = res.wrapping_add((self.r[hi] as u64) << 32 | self.r[lo] as u64);
            cycles += 1;
        }
        bus.idle(cycles);
        if op & (1 << 20) != 0 {
            self.n = (res as i64) < 0;
            self.z = res == 0;
        }
        self.r[lo] = res as u32;
        self.r[hi] = (res >> 32) as u32;
    }

    /// SWP / SWPB: 1S + 2N + 1I.
    fn arm_swap<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let addr = self.r[((op >> 16) & 15) as usize];
        let rd = ((op >> 12) & 15) as usize;
        let src = self.r[(op & 15) as usize];
        let v = if op & (1 << 22) != 0 {
            let v = bus.read8(addr, false) as u32;
            bus.write8(addr, src as u8, false);
            v
        } else {
            let v = Self::load32(bus, addr, false);
            bus.write32(addr & !3, src, false);
            v
        };
        bus.idle(1);
        if rd == 15 {
            self.jump(bus, v);
        } else {
            self.r[rd] = v;
        }
    }

    /// LDR / STR / LDRB / STRB (T variants behave the same here).
    fn arm_single<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let pre = op & (1 << 24) != 0;
        let up = op & (1 << 23) != 0;
        let byte = op & (1 << 22) != 0;
        let wb = op & (1 << 21) != 0;
        let load = op & (1 << 20) != 0;
        let rn = ((op >> 16) & 15) as usize;
        let rd = ((op >> 12) & 15) as usize;
        let offset = if op & (1 << 25) == 0 {
            op & 0xFFF
        } else {
            shift_imm(
                (op >> 5) & 3,
                (op >> 7) & 31,
                self.r[(op & 15) as usize],
                self.c,
            )
            .0
        };
        let base = self.r[rn];
        let moved = if up {
            base.wrapping_add(offset)
        } else {
            base.wrapping_sub(offset)
        };
        let addr = if pre { moved } else { base };
        let writeback = (!pre || wb) && rn != 15;
        if load {
            let v = if byte {
                bus.read8(addr, false) as u32
            } else {
                Self::load32(bus, addr, false)
            };
            if writeback {
                self.r[rn] = moved;
            }
            bus.idle(1);
            if rd == 15 {
                self.jump(bus, v);
            } else {
                self.r[rd] = v;
            }
        } else {
            let v = if rd == 15 {
                self.r[15].wrapping_add(4)
            } else {
                self.r[rd]
            };
            if byte {
                bus.write8(addr, v as u8, false);
            } else {
                bus.write32(addr, v, false);
            }
            if writeback {
                self.r[rn] = moved;
            }
            self.seq = false;
        }
    }

    /// LDRH / STRH / LDRSB / LDRSH.
    fn arm_halfword<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let pre = op & (1 << 24) != 0;
        let up = op & (1 << 23) != 0;
        let wb = op & (1 << 21) != 0;
        let load = op & (1 << 20) != 0;
        let rn = ((op >> 16) & 15) as usize;
        let rd = ((op >> 12) & 15) as usize;
        let kind = (op >> 5) & 3;
        let offset = if op & (1 << 22) != 0 {
            ((op >> 4) & 0xF0) | (op & 0xF)
        } else {
            self.r[(op & 15) as usize]
        };
        let base = self.r[rn];
        let moved = if up {
            base.wrapping_add(offset)
        } else {
            base.wrapping_sub(offset)
        };
        let addr = if pre { moved } else { base };
        let writeback = (!pre || wb) && rn != 15;
        if load {
            let v = match kind {
                1 => Self::load16(bus, addr),
                2 => Self::load8s(bus, addr),
                _ => Self::load16s(bus, addr),
            };
            if writeback {
                self.r[rn] = moved;
            }
            bus.idle(1);
            if rd == 15 {
                self.jump(bus, v);
            } else {
                self.r[rd] = v;
            }
        } else if kind == 1 {
            let v = if rd == 15 {
                self.r[15].wrapping_add(4)
            } else {
                self.r[rd]
            };
            bus.write16(addr, v as u16, false);
            if writeback {
                self.r[rn] = moved;
            }
            self.seq = false;
        }
        // Store forms with S/H = 1x are doubleword transfers of later
        // architectures; ARMv4 does nothing useful with them.
    }

    /// LDM / STM.
    fn arm_block<B: Bus>(&mut self, bus: &mut B, op: u32) {
        let rn = ((op >> 16) & 15) as usize;
        self.block(
            bus,
            rn,
            op & 0xFFFF,
            op & (1 << 24) != 0,
            op & (1 << 23) != 0,
            op & (1 << 21) != 0,
            op & (1 << 20) != 0,
            op & (1 << 22) != 0,
        );
    }
}
