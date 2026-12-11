//! ARMv6 media instructions: parallel add / subtract with the GE flags,
//! SEL, packing, extension, saturation, byte reversal, the dual 16-bit
//! and most-significant-word multiplies, USAD8.

use crate::Arm11;

#[inline(always)]
fn rd(op: u32) -> usize {
    ((op >> 12) & 15) as usize
}
#[inline(always)]
fn rn(op: u32) -> usize {
    ((op >> 16) & 15) as usize
}
#[inline(always)]
fn rm(op: u32) -> usize {
    (op & 15) as usize
}

/// Signed saturation of `v` to `bits` bits (1..=32): (value, clipped).
#[inline]
pub(crate) fn ssat(v: i64, bits: u32) -> (i64, bool) {
    let max = (1i64 << (bits - 1)) - 1;
    let min = -(1i64 << (bits - 1));
    if v > max {
        (max, true)
    } else if v < min {
        (min, true)
    } else {
        (v, false)
    }
}

/// Unsigned saturation of `v` to `bits` bits (0..=31): (value, clipped).
#[inline]
pub(crate) fn usat(v: i64, bits: u32) -> (i64, bool) {
    let max = (1i64 << bits) - 1;
    if v > max {
        (max, true)
    } else if v < 0 {
        (0, true)
    } else {
        (v, false)
    }
}

impl Arm11 {
    /// S/Q/SH/U/UQ/UH ADD16, ASX, SAX, SUB16, ADD8, SUB8.
    pub(crate) fn parallel(&mut self, op: u32) {
        let a = self.r[rn(op)];
        let b = self.r[rm(op)];
        let prefix = (op >> 20) & 7;
        let signed = prefix & 4 == 0;
        let kind = prefix & 3; // 1 plain (GE), 2 saturating, 3 halving
        let op2 = (op >> 5) & 7;
        let mut res = 0u32;
        let mut ge = 0u32;
        if op2 == 4 || op2 == 7 {
            // Byte lanes.
            for i in 0..4 {
                let sh = 8 * i;
                let (x, y) = if signed {
                    ((a >> sh) as u8 as i8 as i32, (b >> sh) as u8 as i8 as i32)
                } else {
                    ((a >> sh) as u8 as i32, (b >> sh) as u8 as i32)
                };
                let r = if op2 == 4 { x + y } else { x - y };
                let (lane, g) = lane_result(r, signed, kind, 8, op2 == 4);
                res |= (lane & 0xFF) << sh;
                ge |= (g as u32) << i;
            }
        } else {
            let half = |v: u32, hi: bool| -> i32 {
                let h = if hi { v >> 16 } else { v } as u16;
                if signed { h as i16 as i32 } else { h as i32 }
            };
            // (lo result, hi result, lo is add, hi is add)
            let (lo, hi, lo_add, hi_add) = match op2 {
                0 => (
                    half(a, false) + half(b, false),
                    half(a, true) + half(b, true),
                    true,
                    true,
                ),
                1 => (
                    half(a, false) - half(b, true),
                    half(a, true) + half(b, false),
                    false,
                    true,
                ),
                2 => (
                    half(a, false) + half(b, true),
                    half(a, true) - half(b, false),
                    true,
                    false,
                ),
                _ => (
                    half(a, false) - half(b, false),
                    half(a, true) - half(b, true),
                    false,
                    false,
                ),
            };
            let (l, gl) = lane_result(lo, signed, kind, 16, lo_add);
            let (h, gh) = lane_result(hi, signed, kind, 16, hi_add);
            res = (l & 0xFFFF) | (h & 0xFFFF) << 16;
            ge = if gl { 3 } else { 0 } | if gh { 12 } else { 0 };
        }
        self.r[rd(op)] = res;
        if kind == 1 {
            self.ge = ge;
        }
    }

    pub(crate) fn sel(&mut self, op: u32) {
        let a = self.r[rn(op)];
        let b = self.r[rm(op)];
        let mut mask = 0u32;
        for i in 0..4 {
            if self.ge & (1 << i) != 0 {
                mask |= 0xFF << (8 * i);
            }
        }
        self.r[rd(op)] = (a & mask) | (b & !mask);
    }

    /// PKHBT / PKHTB.
    pub(crate) fn pkh(&mut self, op: u32) {
        let a = self.r[rn(op)];
        let b = self.r[rm(op)];
        let imm = (op >> 7) & 31;
        self.r[rd(op)] = if op & (1 << 6) != 0 {
            let sh = if imm == 0 { 31 } else { imm };
            let t = ((b as i32) >> sh) as u32;
            (a & 0xFFFF_0000) | (t & 0xFFFF)
        } else {
            (a & 0xFFFF) | ((b << imm) & 0xFFFF_0000)
        };
    }

    /// SXTAB16 / SXTAB / SXTAH / UXTAB16 / UXTAB / UXTAH (Rn = 15: no
    /// accumulate).
    pub(crate) fn extend(&mut self, op: u32) {
        let v = self.r[rm(op)].rotate_right(((op >> 10) & 3) * 8);
        let n = rn(op);
        let acc = if n == 15 { 0 } else { self.r[n] };
        let r = match (op >> 20) & 7 {
            0 => {
                let lo = (acc as u16).wrapping_add(v as u8 as i8 as i16 as u16);
                let hi = ((acc >> 16) as u16).wrapping_add((v >> 16) as u8 as i8 as i16 as u16);
                lo as u32 | (hi as u32) << 16
            }
            2 => acc.wrapping_add(v as u8 as i8 as i32 as u32),
            3 => acc.wrapping_add(v as u16 as i16 as i32 as u32),
            4 => {
                let lo = (acc as u16).wrapping_add(v as u8 as u16);
                let hi = ((acc >> 16) as u16).wrapping_add((v >> 16) as u8 as u16);
                lo as u32 | (hi as u32) << 16
            }
            6 => acc.wrapping_add(v as u8 as u32),
            _ => acc.wrapping_add(v as u16 as u32),
        };
        self.r[rd(op)] = r;
    }

    /// SSAT / USAT with an optional shift.
    pub(crate) fn sat(&mut self, op: u32) {
        let v = self.r[rm(op)];
        let imm = (op >> 7) & 31;
        let shifted = if op & (1 << 6) != 0 {
            ((v as i32) >> if imm == 0 { 31 } else { imm }) as i64
        } else {
            (v << imm) as i32 as i64
        };
        let field = (op >> 16) & 31;
        let (r, clip) = if op & (1 << 22) != 0 {
            usat(shifted, field)
        } else {
            ssat(shifted, field + 1)
        };
        self.q |= clip;
        self.r[rd(op)] = r as u32;
    }

    /// SSAT16 / USAT16.
    pub(crate) fn sat16(&mut self, op: u32) {
        let v = self.r[rm(op)];
        let field = (op >> 16) & 15;
        let unsigned = op & (1 << 22) != 0;
        let mut out = 0u32;
        for i in 0..2 {
            let h = (v >> (16 * i)) as u16 as i16 as i64;
            let (r, clip) = if unsigned {
                usat(h, field)
            } else {
                ssat(h, field + 1)
            };
            self.q |= clip;
            out |= (r as u32 & 0xFFFF) << (16 * i);
        }
        self.r[rd(op)] = out;
    }

    /// REV / REV16 / REVSH.
    pub(crate) fn rev(&mut self, op: u32) {
        let v = self.r[rm(op)];
        self.r[rd(op)] = match ((op >> 22) & 1, (op >> 7) & 1) {
            (0, 0) => v.swap_bytes(),
            (0, _) => ((v & 0x00FF_00FF) << 8) | ((v >> 8) & 0x00FF_00FF),
            _ => (v as u16).swap_bytes() as i16 as i32 as u32,
        };
    }

    /// SMLAD / SMUAD / SMLSD / SMUSD.
    pub(crate) fn smlad(&mut self, op: u32) {
        let d = rn(op); // Rd lives in bits 19:16 here
        let a_reg = rd(op); // Ra in bits 15:12
        let n = self.r[rm(op)];
        let mut m = self.r[((op >> 8) & 15) as usize];
        if op & (1 << 5) != 0 {
            m = m.rotate_right(16);
        }
        let p1 = (n as i16 as i64) * (m as i16 as i64);
        let p2 = ((n >> 16) as i16 as i64) * ((m >> 16) as i16 as i64);
        let mut r = if op & (1 << 6) != 0 { p1 - p2 } else { p1 + p2 };
        if a_reg != 15 {
            r += self.r[a_reg] as i32 as i64;
        }
        if r != r as i32 as i64 {
            self.q = true;
        }
        self.r[d] = r as u32;
    }

    /// SMLALD / SMLSLD.
    pub(crate) fn smlald(&mut self, op: u32) {
        let hi = rn(op);
        let lo = rd(op);
        let n = self.r[rm(op)];
        let mut m = self.r[((op >> 8) & 15) as usize];
        if op & (1 << 5) != 0 {
            m = m.rotate_right(16);
        }
        let p1 = (n as i16 as i64) * (m as i16 as i64);
        let p2 = ((n >> 16) as i16 as i64) * ((m >> 16) as i16 as i64);
        let p = if op & (1 << 6) != 0 { p1 - p2 } else { p1 + p2 };
        let acc = ((self.r[hi] as u64) << 32 | self.r[lo] as u64) as i64;
        let r = acc.wrapping_add(p) as u64;
        self.r[lo] = r as u32;
        self.r[hi] = (r >> 32) as u32;
    }

    /// SMMLA / SMMUL / SMMLS (R bit 5 rounds).
    pub(crate) fn smmul(&mut self, op: u32) {
        let d = rn(op);
        let a_reg = rd(op);
        let n = self.r[rm(op)] as i32 as i64;
        let m = self.r[((op >> 8) & 15) as usize] as i32 as i64;
        let prod = n * m;
        let sub = op & (1 << 6) != 0;
        let acc = if a_reg == 15 && !sub {
            0i64
        } else {
            (self.r[a_reg] as i32 as i64) << 32
        };
        let mut r = if sub {
            acc.wrapping_sub(prod)
        } else {
            acc.wrapping_add(prod)
        };
        if op & (1 << 5) != 0 {
            r = r.wrapping_add(0x8000_0000);
        }
        self.r[d] = (r >> 32) as u32;
    }

    /// USAD8 / USADA8.
    pub(crate) fn usad8(&mut self, op: u32) {
        let d = rn(op);
        let a_reg = rd(op);
        let n = self.r[rm(op)];
        let m = self.r[((op >> 8) & 15) as usize];
        let mut sum = 0u32;
        for i in 0..4 {
            let x = (n >> (8 * i)) as u8 as i32;
            let y = (m >> (8 * i)) as u8 as i32;
            sum += (x - y).unsigned_abs();
        }
        if a_reg != 15 {
            sum = sum.wrapping_add(self.r[a_reg]);
        }
        self.r[d] = sum;
    }
}

/// One lane of a parallel operation: `kind` 1 = modular (GE computed),
/// 2 = saturating, 3 = halving. Returns (lane bits, GE).
#[inline(always)]
fn lane_result(r: i32, signed: bool, kind: u32, bits: u32, add: bool) -> (u32, bool) {
    match kind {
        1 => {
            let ge = if signed {
                r >= 0
            } else if add {
                r >= 1 << bits
            } else {
                r >= 0
            };
            (r as u32, ge)
        }
        2 => {
            let v = if signed {
                ssat(r as i64, bits).0
            } else {
                usat(r as i64, bits).0
            };
            (v as u32, false)
        }
        _ => ((r >> 1) as u32, false),
    }
}
