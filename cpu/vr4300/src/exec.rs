//! The integer pipeline: decode and execute one instruction.

use crate::mmu::Access;
use crate::{Bus, Exc, Vr4300, status};

#[inline(always)]
fn rs(w: u32) -> usize {
    ((w >> 21) & 31) as usize
}
#[inline(always)]
fn rt(w: u32) -> usize {
    ((w >> 16) & 31) as usize
}
#[inline(always)]
fn rd(w: u32) -> usize {
    ((w >> 11) & 31) as usize
}
#[inline(always)]
fn sa(w: u32) -> u32 {
    (w >> 6) & 31
}
#[inline(always)]
fn simm(w: u32) -> u64 {
    w as i16 as i64 as u64
}
#[inline(always)]
pub(crate) fn sx32(v: u32) -> u64 {
    v as i32 as i64 as u64
}

/// Pipeline stall of the multiply/divide unit: the documented result
/// latency (5 / 8 / 37 / 69) minus the two stages that overlap with the
/// following instructions (matches hardware loop timings).
const MULT_EXTRA: u32 = 3;
const DMULT_EXTRA: u32 = 6;
const DIV_EXTRA: u32 = 35;
const DDIV_EXTRA: u32 = 67;

impl Vr4300 {
    #[inline(always)]
    pub(crate) fn branch(&mut self, taken: bool, target: u64) {
        self.delay_slot = true;
        if taken {
            self.next_pc = target;
        }
    }

    /// Branch-likely: the delay slot only runs when the branch is taken.
    #[inline(always)]
    pub(crate) fn branch_likely(&mut self, taken: bool, target: u64) {
        if taken {
            self.delay_slot = true;
            self.next_pc = target;
        } else {
            self.pc = self.next_pc;
            self.next_pc = self.pc.wrapping_add(4);
        }
    }

    #[inline(always)]
    fn ea(&self, w: u32) -> u64 {
        self.gpr[rs(w)].wrapping_add(simm(w))
    }

    /// Data translation plus the watchpoint check.
    #[inline(always)]
    pub(crate) fn dxlat(&mut self, va: u64, acc: Access) -> Result<u32, Exc> {
        let pa = self.translate(va, acc)?;
        if self.watch_on {
            self.watch_check(pa, acc)?;
        }
        Ok(pa)
    }

    #[cold]
    fn watch_check(&self, pa: u32, acc: Access) -> Result<(), Exc> {
        let want = if acc == Access::Store { 1 } else { 2 };
        let target = ((self.watchhi as u64 & 0xF) << 32) | (self.watchlo & !7) as u64;
        if self.watchlo & want != 0 && (pa as u64 & !7) == target && self.status & status::EXL == 0
        {
            return Err(Exc::Watch);
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn load32<B: Bus>(&mut self, bus: &mut B, va: u64) -> Result<u32, Exc> {
        if va & 3 != 0 {
            return Err(Exc::AddrErr { va, store: false });
        }
        let pa = self.dxlat(va, Access::Load)?;
        Ok(bus.read32(pa))
    }

    #[inline(always)]
    pub(crate) fn load64<B: Bus>(&mut self, bus: &mut B, va: u64) -> Result<u64, Exc> {
        if va & 7 != 0 {
            return Err(Exc::AddrErr { va, store: false });
        }
        let pa = self.dxlat(va, Access::Load)?;
        Ok(bus.read64(pa))
    }

    #[inline(always)]
    pub(crate) fn store32<B: Bus>(&mut self, bus: &mut B, va: u64, v: u32) -> Result<(), Exc> {
        if va & 3 != 0 {
            return Err(Exc::AddrErr { va, store: true });
        }
        let pa = self.dxlat(va, Access::Store)?;
        bus.write32(pa, v, !0);
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn store64<B: Bus>(&mut self, bus: &mut B, va: u64, v: u64) -> Result<(), Exc> {
        if va & 7 != 0 {
            return Err(Exc::AddrErr { va, store: true });
        }
        let pa = self.dxlat(va, Access::Store)?;
        bus.write64(pa, v, !0);
        Ok(())
    }

    #[inline(always)]
    fn need64(&self) -> Result<(), Exc> {
        if self.ops64 {
            Ok(())
        } else {
            Err(Exc::Reserved)
        }
    }

    #[inline(always)]
    pub(crate) fn execute<B: Bus>(&mut self, bus: &mut B, w: u32, cur: u64) -> Result<(), Exc> {
        let g = |s: &Self, i: usize| s.gpr[i];
        match w >> 26 {
            0x00 => return self.special(w, cur),
            0x01 => return self.regimm(w, cur),
            0x02 | 0x03 => {
                if w >> 26 == 0x03 {
                    self.gpr[31] = cur.wrapping_add(8);
                }
                let target = (cur.wrapping_add(4) & !0x0FFF_FFFF) | ((w as u64 & 0x03FF_FFFF) << 2);
                self.branch(true, target);
            }
            0x04 => self.branch(g(self, rs(w)) == g(self, rt(w)), self.btarget(w, cur)),
            0x05 => self.branch(g(self, rs(w)) != g(self, rt(w)), self.btarget(w, cur)),
            0x06 => self.branch(g(self, rs(w)) as i64 <= 0, self.btarget(w, cur)),
            0x07 => self.branch(g(self, rs(w)) as i64 > 0, self.btarget(w, cur)),
            0x08 => {
                let r = (g(self, rs(w)) as i32)
                    .checked_add(w as i16 as i32)
                    .ok_or(Exc::Overflow)?;
                self.gpr[rt(w)] = r as i64 as u64;
            }
            0x09 => self.gpr[rt(w)] = sx32((g(self, rs(w)) as u32).wrapping_add(simm(w) as u32)),
            0x0A => self.gpr[rt(w)] = ((g(self, rs(w)) as i64) < simm(w) as i64) as u64,
            0x0B => self.gpr[rt(w)] = (g(self, rs(w)) < simm(w)) as u64,
            0x0C => self.gpr[rt(w)] = g(self, rs(w)) & (w as u64 & 0xFFFF),
            0x0D => self.gpr[rt(w)] = g(self, rs(w)) | (w as u64 & 0xFFFF),
            0x0E => self.gpr[rt(w)] = g(self, rs(w)) ^ (w as u64 & 0xFFFF),
            0x0F => self.gpr[rt(w)] = sx32(w << 16),
            0x10 => return self.cop0(w),
            0x11 => {
                if self.status & status::CU1 == 0 {
                    return Err(Exc::Unusable(1));
                }
                return self.cop1(w, cur);
            }
            0x12 => return self.cop2(w),
            0x13 => {
                return Err(if self.status & status::CU3 == 0 {
                    Exc::Unusable(3)
                } else {
                    Exc::Reserved
                });
            }
            0x14 => self.branch_likely(g(self, rs(w)) == g(self, rt(w)), self.btarget(w, cur)),
            0x15 => self.branch_likely(g(self, rs(w)) != g(self, rt(w)), self.btarget(w, cur)),
            0x16 => self.branch_likely(g(self, rs(w)) as i64 <= 0, self.btarget(w, cur)),
            0x17 => self.branch_likely(g(self, rs(w)) as i64 > 0, self.btarget(w, cur)),
            0x18 => {
                self.need64()?;
                let r = (g(self, rs(w)) as i64)
                    .checked_add(simm(w) as i64)
                    .ok_or(Exc::Overflow)?;
                self.gpr[rt(w)] = r as u64;
            }
            0x19 => {
                self.need64()?;
                self.gpr[rt(w)] = g(self, rs(w)).wrapping_add(simm(w));
            }
            0x1A | 0x1B => {
                self.need64()?;
                let va = self.ea(w);
                let pa = self.dxlat(va, Access::Load)?;
                let d = bus.read64(pa & !7);
                let k = (va & 7) as u32 * 8;
                let r = g(self, rt(w));
                self.gpr[rt(w)] = if w >> 26 == 0x1A {
                    // LDL: the loaded bytes fill the register from the top.
                    let keep = if k == 0 { 0 } else { (1u64 << k) - 1 };
                    (r & keep) | (d << k)
                } else {
                    // LDR: from the bottom.
                    let sh = 56 - k;
                    let keep = if sh == 0 { 0 } else { !(u64::MAX >> sh) };
                    (r & keep) | (d >> sh)
                };
            }
            0x20 => {
                let va = self.ea(w);
                let pa = self.dxlat(va, Access::Load)?;
                let v = bus.read32(pa) >> ((3 - (pa & 3)) * 8);
                self.gpr[rt(w)] = v as i8 as i64 as u64;
            }
            0x24 => {
                let va = self.ea(w);
                let pa = self.dxlat(va, Access::Load)?;
                let v = bus.read32(pa) >> ((3 - (pa & 3)) * 8);
                self.gpr[rt(w)] = v as u8 as u64;
            }
            0x21 | 0x25 => {
                let va = self.ea(w);
                if va & 1 != 0 {
                    return Err(Exc::AddrErr { va, store: false });
                }
                let pa = self.dxlat(va, Access::Load)?;
                let v = (bus.read32(pa) >> ((2 - (pa & 2)) * 8)) as u16;
                self.gpr[rt(w)] = if w >> 26 == 0x21 {
                    v as i16 as i64 as u64
                } else {
                    v as u64
                };
            }
            0x22 | 0x26 => {
                let va = self.ea(w);
                let pa = self.dxlat(va, Access::Load)?;
                let d = bus.read32(pa & !3);
                let k = (va & 3) as u32 * 8;
                let r = g(self, rt(w)) as u32;
                let v = if w >> 26 == 0x22 {
                    let keep = if k == 0 { 0 } else { (1u32 << k) - 1 };
                    (r & keep) | (d << k)
                } else {
                    let sh = 24 - k;
                    let keep = if sh == 0 { 0 } else { !(u32::MAX >> sh) };
                    (r & keep) | (d >> sh)
                };
                self.gpr[rt(w)] = sx32(v);
            }
            0x23 => {
                let va = self.ea(w);
                self.gpr[rt(w)] = sx32(self.load32(bus, va)?);
            }
            0x27 => {
                let va = self.ea(w);
                self.gpr[rt(w)] = self.load32(bus, va)? as u64;
            }
            0x28 => {
                let va = self.ea(w);
                let pa = self.dxlat(va, Access::Store)?;
                let sh = (3 - (pa & 3)) * 8;
                bus.write32(pa & !3, (g(self, rt(w)) as u32 & 0xFF) << sh, 0xFF << sh);
            }
            0x29 => {
                let va = self.ea(w);
                if va & 1 != 0 {
                    return Err(Exc::AddrErr { va, store: true });
                }
                let pa = self.dxlat(va, Access::Store)?;
                let sh = (2 - (pa & 2)) * 8;
                bus.write32(
                    pa & !3,
                    (g(self, rt(w)) as u32 & 0xFFFF) << sh,
                    0xFFFF << sh,
                );
            }
            0x2A | 0x2E => {
                let va = self.ea(w);
                let pa = self.dxlat(va, Access::Store)?;
                let k = (va & 3) as u32 * 8;
                let v = g(self, rt(w)) as u32;
                if w >> 26 == 0x2A {
                    bus.write32(pa & !3, v >> k, u32::MAX >> k);
                } else {
                    let sh = 24 - k;
                    bus.write32(pa & !3, v << sh, u32::MAX << sh);
                }
            }
            0x2B => {
                let va = self.ea(w);
                let v = g(self, rt(w)) as u32;
                self.store32(bus, va, v)?;
            }
            0x2C | 0x2D => {
                self.need64()?;
                let va = self.ea(w);
                let pa = self.dxlat(va, Access::Store)?;
                let k = (va & 7) as u32 * 8;
                let v = g(self, rt(w));
                if w >> 26 == 0x2C {
                    bus.write64(pa & !7, v >> k, u64::MAX >> k);
                } else {
                    let sh = 56 - k;
                    bus.write64(pa & !7, v << sh, u64::MAX << sh);
                }
            }
            0x2F => {
                // CACHE: no cache contents are modelled; hit operations
                // still translate (and can fault).
                if !self.cop0_usable() {
                    return Err(Exc::Unusable(0));
                }
                let op = rt(w) as u32;
                if op >> 2 >= 4 {
                    let va = self.ea(w);
                    self.translate(va, Access::Load)?;
                }
                // Writebacks and fills of a line take a burst.
                self.extra += if op & 3 == 0 { 0 } else { 1 };
            }
            0x30 => {
                let va = self.ea(w);
                if va & 3 != 0 {
                    return Err(Exc::AddrErr { va, store: false });
                }
                let pa = self.dxlat(va, Access::Load)?;
                self.gpr[rt(w)] = sx32(bus.read32(pa));
                self.llbit = true;
                self.lladdr = pa >> 4;
            }
            0x34 => {
                self.need64()?;
                let va = self.ea(w);
                if va & 7 != 0 {
                    return Err(Exc::AddrErr { va, store: false });
                }
                let pa = self.dxlat(va, Access::Load)?;
                self.gpr[rt(w)] = bus.read64(pa);
                self.llbit = true;
                self.lladdr = pa >> 4;
            }
            0x37 => {
                self.need64()?;
                let va = self.ea(w);
                self.gpr[rt(w)] = self.load64(bus, va)?;
            }
            0x38 => {
                let va = self.ea(w);
                if va & 3 != 0 {
                    return Err(Exc::AddrErr { va, store: true });
                }
                let pa = self.dxlat(va, Access::Store)?;
                if self.llbit {
                    bus.write32(pa, g(self, rt(w)) as u32, !0);
                }
                self.gpr[rt(w)] = self.llbit as u64;
            }
            0x3C => {
                self.need64()?;
                let va = self.ea(w);
                if va & 7 != 0 {
                    return Err(Exc::AddrErr { va, store: true });
                }
                let pa = self.dxlat(va, Access::Store)?;
                if self.llbit {
                    bus.write64(pa, g(self, rt(w)), !0);
                }
                self.gpr[rt(w)] = self.llbit as u64;
            }
            0x3F => {
                self.need64()?;
                let va = self.ea(w);
                let v = g(self, rt(w));
                self.store64(bus, va, v)?;
            }
            0x31 | 0x35 | 0x39 | 0x3D => {
                if self.status & status::CU1 == 0 {
                    return Err(Exc::Unusable(1));
                }
                let va = self.ea(w);
                let ft = rt(w);
                match w >> 26 {
                    0x31 => {
                        let v = self.load32(bus, va)?;
                        self.set_fpr32(ft, v);
                    }
                    0x35 => {
                        let v = self.load64(bus, va)?;
                        self.set_fpr64(ft, v);
                    }
                    0x39 => {
                        let v = self.fpr32(ft);
                        self.store32(bus, va, v)?;
                    }
                    _ => {
                        let v = self.fpr64(ft);
                        self.store64(bus, va, v)?;
                    }
                }
            }
            0x32 | 0x36 | 0x3A | 0x3E => {
                return Err(if self.status & status::CU2 == 0 {
                    Exc::Unusable(2)
                } else {
                    Exc::Reserved
                });
            }
            _ => return Err(Exc::Reserved),
        }
        Ok(())
    }

    #[inline(always)]
    fn btarget(&self, w: u32, cur: u64) -> u64 {
        cur.wrapping_add(4).wrapping_add(simm(w) << 2)
    }

    #[inline(always)]
    fn special(&mut self, w: u32, cur: u64) -> Result<(), Exc> {
        let s = self.gpr[rs(w)];
        let t = self.gpr[rt(w)];
        let d = rd(w);
        match w & 0x3F {
            0x00 => self.gpr[d] = sx32((t as u32) << sa(w)),
            0x02 => self.gpr[d] = sx32((t as u32) >> sa(w)),
            0x03 => self.gpr[d] = sx32(((t as i64) >> sa(w)) as u32),
            0x04 => self.gpr[d] = sx32((t as u32) << (s & 31)),
            0x06 => self.gpr[d] = sx32((t as u32) >> (s & 31)),
            0x07 => self.gpr[d] = sx32(((t as i64) >> (s & 31)) as u32),
            0x08 => self.branch(true, s),
            0x09 => {
                self.gpr[d] = cur.wrapping_add(8);
                self.branch(true, s);
            }
            0x0C => return Err(Exc::Syscall),
            0x0D => return Err(Exc::Break),
            0x0F => {}
            0x10 => self.gpr[d] = self.hi,
            0x11 => self.hi = s,
            0x12 => self.gpr[d] = self.lo,
            0x13 => self.lo = s,
            0x14 => {
                self.need64()?;
                self.gpr[d] = t << (s & 63);
            }
            0x16 => {
                self.need64()?;
                self.gpr[d] = t >> (s & 63);
            }
            0x17 => {
                self.need64()?;
                self.gpr[d] = ((t as i64) >> (s & 63)) as u64;
            }
            0x18 => {
                let p = (s as i32 as i64) * (t as i32 as i64);
                self.lo = sx32(p as u32);
                self.hi = sx32((p >> 32) as u32);
                self.extra += MULT_EXTRA;
            }
            0x19 => {
                let p = (s as u32 as u64) * (t as u32 as u64);
                self.lo = sx32(p as u32);
                self.hi = sx32((p >> 32) as u32);
                self.extra += MULT_EXTRA;
            }
            0x1A => {
                let (n, q) = (s as i32, t as i32);
                if q == 0 {
                    self.lo = if n >= 0 { u64::MAX } else { 1 };
                    self.hi = sx32(n as u32);
                } else {
                    self.lo = sx32(n.wrapping_div(q) as u32);
                    self.hi = sx32(n.wrapping_rem(q) as u32);
                }
                self.extra += DIV_EXTRA;
            }
            0x1B => {
                let (n, q) = (s as u32, t as u32);
                if q == 0 {
                    self.lo = u64::MAX;
                    self.hi = sx32(n);
                } else {
                    self.lo = sx32(n / q);
                    self.hi = sx32(n % q);
                }
                self.extra += DIV_EXTRA;
            }
            0x1C => {
                self.need64()?;
                let p = (s as i64 as i128) * (t as i64 as i128);
                self.lo = p as u64;
                self.hi = (p >> 64) as u64;
                self.extra += DMULT_EXTRA;
            }
            0x1D => {
                self.need64()?;
                let p = (s as u128) * (t as u128);
                self.lo = p as u64;
                self.hi = (p >> 64) as u64;
                self.extra += DMULT_EXTRA;
            }
            0x1E => {
                self.need64()?;
                let (n, q) = (s as i64, t as i64);
                if q == 0 {
                    self.lo = if n >= 0 { u64::MAX } else { 1 };
                    self.hi = n as u64;
                } else {
                    self.lo = n.wrapping_div(q) as u64;
                    self.hi = n.wrapping_rem(q) as u64;
                }
                self.extra += DDIV_EXTRA;
            }
            0x1F => {
                self.need64()?;
                if t == 0 {
                    self.lo = u64::MAX;
                    self.hi = s;
                } else {
                    self.lo = s / t;
                    self.hi = s % t;
                }
                self.extra += DDIV_EXTRA;
            }
            0x20 => {
                let r = (s as i32).checked_add(t as i32).ok_or(Exc::Overflow)?;
                self.gpr[d] = r as i64 as u64;
            }
            0x21 => self.gpr[d] = sx32((s as u32).wrapping_add(t as u32)),
            0x22 => {
                let r = (s as i32).checked_sub(t as i32).ok_or(Exc::Overflow)?;
                self.gpr[d] = r as i64 as u64;
            }
            0x23 => self.gpr[d] = sx32((s as u32).wrapping_sub(t as u32)),
            0x24 => self.gpr[d] = s & t,
            0x25 => self.gpr[d] = s | t,
            0x26 => self.gpr[d] = s ^ t,
            0x27 => self.gpr[d] = !(s | t),
            0x2A => self.gpr[d] = ((s as i64) < (t as i64)) as u64,
            0x2B => self.gpr[d] = (s < t) as u64,
            0x2C => {
                self.need64()?;
                self.gpr[d] = (s as i64).checked_add(t as i64).ok_or(Exc::Overflow)? as u64;
            }
            0x2D => {
                self.need64()?;
                self.gpr[d] = s.wrapping_add(t);
            }
            0x2E => {
                self.need64()?;
                self.gpr[d] = (s as i64).checked_sub(t as i64).ok_or(Exc::Overflow)? as u64;
            }
            0x2F => {
                self.need64()?;
                self.gpr[d] = s.wrapping_sub(t);
            }
            0x30 => trap((s as i64) >= (t as i64))?,
            0x31 => trap(s >= t)?,
            0x32 => trap((s as i64) < (t as i64))?,
            0x33 => trap(s < t)?,
            0x34 => trap(s == t)?,
            0x36 => trap(s != t)?,
            0x38 => {
                self.need64()?;
                self.gpr[d] = t << sa(w);
            }
            0x3A => {
                self.need64()?;
                self.gpr[d] = t >> sa(w);
            }
            0x3B => {
                self.need64()?;
                self.gpr[d] = ((t as i64) >> sa(w)) as u64;
            }
            0x3C => {
                self.need64()?;
                self.gpr[d] = t << (sa(w) + 32);
            }
            0x3E => {
                self.need64()?;
                self.gpr[d] = t >> (sa(w) + 32);
            }
            0x3F => {
                self.need64()?;
                self.gpr[d] = ((t as i64) >> (sa(w) + 32)) as u64;
            }
            _ => return Err(Exc::Reserved),
        }
        Ok(())
    }

    #[inline(always)]
    fn regimm(&mut self, w: u32, cur: u64) -> Result<(), Exc> {
        let s = self.gpr[rs(w)];
        let imm = simm(w);
        let target = self.btarget(w, cur);
        match rt(w) {
            0x00 => self.branch((s as i64) < 0, target),
            0x01 => self.branch((s as i64) >= 0, target),
            0x02 => self.branch_likely((s as i64) < 0, target),
            0x03 => self.branch_likely((s as i64) >= 0, target),
            0x08 => trap((s as i64) >= imm as i64)?,
            0x09 => trap(s >= imm)?,
            0x0A => trap((s as i64) < imm as i64)?,
            0x0B => trap(s < imm)?,
            0x0C => trap(s == imm)?,
            0x0E => trap(s != imm)?,
            0x10 | 0x11 | 0x12 | 0x13 => {
                let taken = if rt(w) & 1 == 0 {
                    (s as i64) < 0
                } else {
                    (s as i64) >= 0
                };
                self.gpr[31] = cur.wrapping_add(8);
                if rt(w) & 2 == 0 {
                    self.branch(taken, target);
                } else {
                    self.branch_likely(taken, target);
                }
            }
            _ => return Err(Exc::Reserved),
        }
        Ok(())
    }

    fn cop0(&mut self, w: u32) -> Result<(), Exc> {
        if !self.cop0_usable() {
            return Err(Exc::Unusable(0));
        }
        let t = rt(w);
        let n = rd(w) as u32;
        match rs(w) {
            0x00 => self.gpr[t] = sx32(self.cop0_read(n) as u32),
            0x01 => {
                self.need64()?;
                self.gpr[t] = self.cop0_read(n);
            }
            0x04 => self.cop0_write(n, sx32(self.gpr[t] as u32)),
            0x05 => {
                self.need64()?;
                self.cop0_write(n, self.gpr[t]);
            }
            0x10..=0x1F => match w & 0x3F {
                0x01 => self.tlbr(),
                0x02 => self.tlb_write(self.index as usize & 31),
                0x06 => self.tlb_write(self.random() as usize & 31),
                0x08 => self.tlbp(),
                0x18 => {
                    if self.status & status::ERL != 0 {
                        self.pc = self.errorepc;
                        self.status &= !status::ERL;
                    } else {
                        self.pc = self.epc;
                        self.status &= !status::EXL;
                    }
                    self.next_pc = self.pc.wrapping_add(4);
                    self.delay_slot = false;
                    self.llbit = false;
                    self.mode_changed();
                }
                _ => return Err(Exc::Reserved),
            },
            _ => return Err(Exc::Reserved),
        }
        Ok(())
    }

    /// No COP2 is fitted: with CU2 set, moves go through a latch.
    fn cop2(&mut self, w: u32) -> Result<(), Exc> {
        if self.status & status::CU2 == 0 {
            return Err(Exc::Unusable(2));
        }
        let t = rt(w);
        match rs(w) {
            0x00 | 0x02 => self.gpr[t] = sx32(self.cop2_latch as u32),
            0x01 => {
                self.need64()?;
                self.gpr[t] = self.cop2_latch;
            }
            0x04 | 0x05 | 0x06 => self.cop2_latch = self.gpr[t],
            _ => return Err(Exc::Reserved),
        }
        Ok(())
    }
}

#[inline(always)]
fn trap(cond: bool) -> Result<(), Exc> {
    if cond { Err(Exc::Trap) } else { Ok(()) }
}
