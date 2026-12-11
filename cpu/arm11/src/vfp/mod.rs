//! VFPv2 (coprocessors 10 and 11): register file, FPSCR / FPEXC, data
//! processing with short vectors, register transfers, loads / stores.

pub(crate) mod fast;
pub(crate) mod soft;

use crate::{Arm11, Bus, Fault};
use soft::{F32, F64, Fmt};

/// Writable FPSCR bits: NZCV, DN, FZ, RMode, STRIDE, LEN, trap enables,
/// cumulative flags.
pub(crate) const FPSCR_MASK: u32 = 0xF3F7_9F9F;
const FPEXC_EN: u32 = 1 << 30;
const MVFR0: u32 = 0x1111_1111;
const MVFR1: u32 = 0x0000_0000;

#[derive(Clone)]
pub(crate) struct Vfp {
    /// s0..s31; d<i> = s<2i> (low word) : s<2i+1> (high word).
    pub s: [u32; 32],
    pub fpscr: u32,
    pub fpexc: u32,
}

impl Vfp {
    pub fn new() -> Self {
        Vfp {
            s: [0; 32],
            fpscr: 0,
            fpexc: FPEXC_EN,
        }
    }

    #[inline(always)]
    pub fn d(&self, i: usize) -> u64 {
        (self.s[2 * i + 1] as u64) << 32 | self.s[2 * i] as u64
    }

    #[inline(always)]
    pub fn set_d(&mut self, i: usize, v: u64) {
        self.s[2 * i] = v as u32;
        self.s[2 * i + 1] = (v >> 32) as u32;
    }

    #[inline(always)]
    fn get(&self, dbl: bool, i: usize) -> u64 {
        if dbl { self.d(i) } else { self.s[i] as u64 }
    }

    #[inline(always)]
    fn set(&mut self, dbl: bool, i: usize, v: u64) {
        if dbl {
            self.set_d(i, v)
        } else {
            self.s[i] = v as u32
        }
    }
}

#[inline(always)]
fn fmt(dbl: bool) -> Fmt {
    if dbl { F64 } else { F32 }
}

/// Single register number from a 4-bit field and its extra bit.
#[inline(always)]
fn sreg(op: u32, field: u32, bit: u32) -> usize {
    ((((op >> field) & 15) << 1) | ((op >> bit) & 1)) as usize
}

/// Double register number (VFPv2: 16 registers, the extra bit must be 0).
#[inline(always)]
fn dreg(op: u32, field: u32, bit: u32) -> Option<usize> {
    if (op >> bit) & 1 != 0 {
        None
    } else {
        Some(((op >> field) & 15) as usize)
    }
}

impl Arm11 {
    #[inline(always)]
    fn vfp_enabled(&self) -> bool {
        self.vfp.fpexc & FPEXC_EN != 0
    }

    // ---- arithmetic with the FPSCR (fast path, then reference) ----

    fn fp_add(&mut self, dbl: bool, a: u64, b: u64, sub: bool) -> u64 {
        let f = &mut self.vfp.fpscr;
        if dbl {
            fast::add64(a, b, sub, f).unwrap_or_else(|| soft::add(F64, a, b, sub, f))
        } else {
            match fast::add32(a as u32, b as u32, sub, f) {
                Some(v) => v as u64,
                None => soft::add(F32, a, b, sub, f),
            }
        }
    }

    fn fp_mul(&mut self, dbl: bool, a: u64, b: u64) -> u64 {
        let f = &mut self.vfp.fpscr;
        if dbl {
            fast::mul64(a, b, f).unwrap_or_else(|| soft::mul(F64, a, b, f))
        } else {
            match fast::mul32(a as u32, b as u32, f) {
                Some(v) => v as u64,
                None => soft::mul(F32, a, b, f),
            }
        }
    }

    fn fp_div(&mut self, dbl: bool, a: u64, b: u64) -> u64 {
        let f = &mut self.vfp.fpscr;
        if dbl {
            fast::div64(a, b, f).unwrap_or_else(|| soft::div(F64, a, b, f))
        } else {
            match fast::div32(a as u32, b as u32, f) {
                Some(v) => v as u64,
                None => soft::div(F32, a, b, f),
            }
        }
    }

    fn fp_sqrt(&mut self, dbl: bool, a: u64) -> u64 {
        let f = &mut self.vfp.fpscr;
        if dbl {
            fast::sqrt64(a, f).unwrap_or_else(|| soft::sqrt(F64, a, f))
        } else {
            match fast::sqrt32(a as u32, f) {
                Some(v) => v as u64,
                None => soft::sqrt(F32, a, f),
            }
        }
    }

    /// One element of a dyadic operation: `opc` = p:q:r:s.
    fn fp_dyadic(&mut self, dbl: bool, opc: u32, d: usize, n: usize, m: usize) {
        let neg = fmt(dbl).sign_bit();
        let a = self.vfp.get(dbl, n);
        let b = self.vfp.get(dbl, m);
        let r = match opc {
            0..=3 => {
                let prod = self.fp_mul(dbl, a, b);
                let acc = self.vfp.get(dbl, d);
                match opc {
                    0 => self.fp_add(dbl, acc, prod, false),             // VMLA
                    1 => self.fp_add(dbl, acc, prod ^ neg, false),       // VMLS
                    2 => self.fp_add(dbl, acc ^ neg, prod, false),       // VNMLS
                    _ => self.fp_add(dbl, acc ^ neg, prod ^ neg, false), // VNMLA
                }
            }
            4 => self.fp_mul(dbl, a, b),
            5 => self.fp_mul(dbl, a, b) ^ neg,
            6 => self.fp_add(dbl, a, b, false),
            7 => self.fp_add(dbl, a, b, true),
            _ => self.fp_div(dbl, a, b),
        };
        self.vfp.set(dbl, d, r);
    }

    /// One element of a monadic operation: 0 VMOV, 1 VABS, 2 VNEG,
    /// 3 VSQRT.
    fn fp_monadic(&mut self, dbl: bool, kind: u32, d: usize, m: usize) {
        let sign = fmt(dbl).sign_bit();
        let a = self.vfp.get(dbl, m);
        let r = match kind {
            0 => a,
            1 => a & !sign,
            2 => a ^ sign,
            _ => self.fp_sqrt(dbl, a),
        };
        self.vfp.set(dbl, d, r);
    }

    /// Vector shape for destination `d`: (iterations, stride, bank size).
    fn vfp_shape(&self, dbl: bool, d: usize) -> (usize, usize, usize) {
        let bank = if dbl { 4 } else { 8 };
        let len = ((self.vfp.fpscr >> 16) & 7) as usize + 1;
        let stride = if (self.vfp.fpscr >> 20) & 3 == 3 {
            2
        } else {
            1
        };
        if len == 1 || d < bank {
            (1, stride, bank)
        } else {
            (len, stride, bank)
        }
    }

    // ---- CDP: data processing ----

    pub(crate) fn vfp_dp(&mut self, op: u32) {
        if !self.vfp_enabled() {
            return self.undefined(op);
        }
        let dbl = op & 0x100 != 0;
        let opc = ((op >> 20) & 8) | ((op >> 19) & 4) | ((op >> 19) & 2) | ((op >> 6) & 1);
        if opc == 15 {
            return self.vfp_ext(op, dbl);
        }
        if opc > 8 {
            return self.undefined(op);
        }
        let regs = if dbl {
            match (dreg(op, 12, 22), dreg(op, 16, 7), dreg(op, 0, 5)) {
                (Some(d), Some(n), Some(m)) => (d, n, m),
                _ => return self.undefined(op),
            }
        } else {
            (sreg(op, 12, 22), sreg(op, 16, 7), sreg(op, 0, 5))
        };
        let (mut d, mut n, mut m) = regs;
        let (iters, stride, bank) = self.vfp_shape(dbl, d);
        let m_scalar = m < bank;
        let step = |x: usize| (x & !(bank - 1)) | ((x + stride) & (bank - 1));
        for _ in 0..iters {
            self.fp_dyadic(dbl, opc, d, n, m);
            d = step(d);
            n = step(n);
            if !m_scalar {
                m = step(m);
            }
        }
    }

    /// The extension opcodes (p:q:r:s = 1111).
    fn vfp_ext(&mut self, op: u32, dbl: bool) {
        let opc2 = (op >> 16) & 15;
        let nbit = (op >> 7) & 1;
        match opc2 {
            0 | 1 => {
                let (d, m) = if dbl {
                    match (dreg(op, 12, 22), dreg(op, 0, 5)) {
                        (Some(d), Some(m)) => (d, m),
                        _ => return self.undefined(op),
                    }
                } else {
                    (sreg(op, 12, 22), sreg(op, 0, 5))
                };
                let kind = opc2 * 2 + nbit;
                let (mut d, mut m) = (d, m);
                let (iters, stride, bank) = self.vfp_shape(dbl, d);
                let m_scalar = m < bank;
                let step = |x: usize| (x & !(bank - 1)) | ((x + stride) & (bank - 1));
                for _ in 0..iters {
                    self.fp_monadic(dbl, kind, d, m);
                    d = step(d);
                    if !m_scalar {
                        m = step(m);
                    }
                }
            }
            4 | 5 => {
                let (d, m) = if dbl {
                    match (dreg(op, 12, 22), dreg(op, 0, 5)) {
                        (Some(d), Some(m)) => (d, m),
                        _ => return self.undefined(op),
                    }
                } else {
                    (sreg(op, 12, 22), sreg(op, 0, 5))
                };
                let a = self.vfp.get(dbl, d);
                let b = if opc2 == 5 { 0 } else { self.vfp.get(dbl, m) };
                let nzcv = soft::compare(fmt(dbl), a, b, nbit != 0, &mut self.vfp.fpscr);
                self.vfp.fpscr = (self.vfp.fpscr & 0x0FFF_FFFF) | nzcv << 28;
            }
            7 if nbit == 1 => {
                if dbl {
                    // VCVT.F32.F64 Sd, Dm
                    let Some(m) = dreg(op, 0, 5) else {
                        return self.undefined(op);
                    };
                    let d = sreg(op, 12, 22);
                    let v = soft::convert(F64, F32, self.vfp.d(m), &mut self.vfp.fpscr);
                    self.vfp.s[d] = v as u32;
                } else {
                    // VCVT.F64.F32 Dd, Sm
                    let Some(d) = dreg(op, 12, 22) else {
                        return self.undefined(op);
                    };
                    let m = sreg(op, 0, 5);
                    let v = soft::convert(F32, F64, self.vfp.s[m] as u64, &mut self.vfp.fpscr);
                    self.vfp.set_d(d, v);
                }
            }
            8 => {
                let m = sreg(op, 0, 5);
                let v = soft::from_int(fmt(dbl), self.vfp.s[m], nbit != 0, &mut self.vfp.fpscr);
                if dbl {
                    let Some(d) = dreg(op, 12, 22) else {
                        return self.undefined(op);
                    };
                    self.vfp.set_d(d, v);
                } else {
                    self.vfp.s[sreg(op, 12, 22)] = v as u32;
                }
            }
            12 | 13 => {
                let d = sreg(op, 12, 22);
                let a = if dbl {
                    let Some(m) = dreg(op, 0, 5) else {
                        return self.undefined(op);
                    };
                    self.vfp.d(m)
                } else {
                    self.vfp.s[sreg(op, 0, 5)] as u64
                };
                let mode = if nbit != 0 {
                    soft::RZ
                } else {
                    soft::rmode(self.vfp.fpscr)
                };
                let v = soft::to_int(fmt(dbl), a, opc2 == 13, mode, &mut self.vfp.fpscr);
                self.vfp.s[d] = v;
            }
            _ => self.undefined(op),
        }
    }

    // ---- MRC / MCR: core <-> VFP ----

    pub(crate) fn vfp_reg(&mut self, op: u32) {
        let cp = (op >> 8) & 15;
        let opc1 = (op >> 21) & 7;
        let load = op & (1 << 20) != 0;
        let rt = ((op >> 12) & 15) as usize;
        if cp == 10 && opc1 == 7 {
            return self.vmrs_vmsr(op, load, rt);
        }
        if !self.vfp_enabled() {
            return self.undefined(op);
        }
        match (cp, opc1) {
            (10, 0) => {
                let n = sreg(op, 16, 7);
                if load {
                    self.r[rt] = self.vfp.s[n];
                } else {
                    self.vfp.s[n] = self.r[rt];
                }
            }
            (11, 0) | (11, 1) => {
                let Some(n) = dreg(op, 16, 7) else {
                    return self.undefined(op);
                };
                let i = 2 * n + opc1 as usize;
                if load {
                    self.r[rt] = self.vfp.s[i];
                } else {
                    self.vfp.s[i] = self.r[rt];
                }
            }
            _ => self.undefined(op),
        }
    }

    fn vmrs_vmsr(&mut self, op: u32, load: bool, rt: usize) {
        let reg = (op >> 16) & 15;
        let enabled = self.vfp_enabled();
        let priv_ = self.privileged();
        // Only FPSCR is reachable from user mode; FPSCR needs the unit
        // enabled, the others are available to privileged code always.
        let allowed = if reg == 1 { enabled } else { priv_ };
        if !allowed {
            return self.undefined(op);
        }
        if load {
            let v = match reg {
                0 => crate::FPSID,
                1 => self.vfp.fpscr,
                6 => MVFR1,
                7 => MVFR0,
                8 => self.vfp.fpexc,
                9 | 10 => 0,
                _ => return self.undefined(op),
            };
            if rt == 15 {
                if reg != 1 {
                    return self.undefined(op);
                }
                self.set_nzcv(v);
            } else {
                self.r[rt] = v;
            }
        } else {
            let v = self.r[rt];
            match reg {
                0 => {}
                1 => self.vfp.fpscr = v & FPSCR_MASK,
                8 => self.vfp.fpexc = v,
                9 | 10 => {}
                _ => self.undefined(op),
            }
        }
    }

    // ---- MCRR / MRRC: two core registers <-> VFP ----

    pub(crate) fn vfp_mov2(&mut self, op: u32) {
        if !self.vfp_enabled() {
            return self.undefined(op);
        }
        let rt = ((op >> 12) & 15) as usize;
        let rt2 = ((op >> 16) & 15) as usize;
        let load = op & (1 << 20) != 0;
        let i = if (op >> 8) & 15 == 10 {
            let m = sreg(op, 0, 5);
            if m == 31 {
                return self.undefined(op);
            }
            m
        } else {
            let Some(m) = dreg(op, 0, 5) else {
                return self.undefined(op);
            };
            2 * m
        };
        if load {
            if rt == 15 || rt2 == 15 || rt == rt2 {
                return self.undefined(op);
            }
            self.r[rt] = self.vfp.s[i];
            self.r[rt2] = self.vfp.s[i + 1];
        } else {
            self.vfp.s[i] = self.r[rt];
            self.vfp.s[i + 1] = self.r[rt2];
        }
    }

    // ---- LDC / STC: VLDR, VSTR, VLDM, VSTM ----

    pub(crate) fn vfp_ls<B: Bus>(&mut self, bus: &mut B, op: u32) {
        if !self.vfp_enabled() {
            return self.undefined(op);
        }
        let dbl = (op >> 8) & 15 == 11;
        let p = op & (1 << 24) != 0;
        let u = op & (1 << 23) != 0;
        let w = op & (1 << 21) != 0;
        let load = op & (1 << 20) != 0;
        let rn = ((op >> 16) & 15) as usize;
        let imm = op & 0xFF;
        let first = if dbl {
            match dreg(op, 12, 22) {
                Some(d) => d,
                None => return self.undefined(op),
            }
        } else {
            sreg(op, 12, 22)
        };
        if p && !w {
            // VLDR / VSTR
            let base = if rn == 15 {
                self.r[15] & !3
            } else {
                self.r[rn]
            };
            let addr = if u {
                base.wrapping_add(imm * 4)
            } else {
                base.wrapping_sub(imm * 4)
            };
            let r = if load {
                self.vfp_load(bus, dbl, first, addr)
            } else {
                self.vfp_store(bus, dbl, first, addr)
            };
            if let Err(f) = r {
                self.data_abort(bus, f);
            }
            return;
        }
        // VLDM / VSTM: increment-after or decrement-before only.
        if p == u || (p && !w) {
            return self.undefined(op);
        }
        let count = if dbl { imm / 2 } else { imm } as usize;
        let limit = if dbl { 16 } else { 32 };
        if count == 0 || first + count > limit || (w && rn == 15) {
            return self.undefined(op);
        }
        let base = self.r[rn];
        let span = imm * 4;
        let mut addr = if u { base } else { base.wrapping_sub(span) };
        for i in 0..count {
            let r = if load {
                self.vfp_load(bus, dbl, first + i, addr)
            } else {
                self.vfp_store(bus, dbl, first + i, addr)
            };
            if let Err(f) = r {
                return self.data_abort(bus, f);
            }
            addr = addr.wrapping_add(if dbl { 8 } else { 4 });
        }
        if w {
            self.r[rn] = if u {
                base.wrapping_add(span)
            } else {
                base.wrapping_sub(span)
            };
        }
    }

    fn vfp_load<B: Bus>(
        &mut self,
        bus: &mut B,
        dbl: bool,
        reg: usize,
        addr: u32,
    ) -> Result<(), Fault> {
        if dbl {
            let w0 = self.ld32a(bus, addr)?;
            let w1 = self.ld32a(bus, addr.wrapping_add(4))?;
            // Big-endian data puts the high word first.
            let v = if self.ctl & crate::E_BIT != 0 {
                (w0 as u64) << 32 | w1 as u64
            } else {
                (w1 as u64) << 32 | w0 as u64
            };
            self.vfp.set_d(reg, v);
        } else {
            self.vfp.s[reg] = self.ld32a(bus, addr)?;
        }
        Ok(())
    }

    fn vfp_store<B: Bus>(
        &mut self,
        bus: &mut B,
        dbl: bool,
        reg: usize,
        addr: u32,
    ) -> Result<(), Fault> {
        if dbl {
            let v = self.vfp.d(reg);
            let (w0, w1) = if self.ctl & crate::E_BIT != 0 {
                ((v >> 32) as u32, v as u32)
            } else {
                (v as u32, (v >> 32) as u32)
            };
            self.st32a(bus, addr, w0)?;
            self.st32a(bus, addr.wrapping_add(4), w1)
        } else {
            let v = self.vfp.s[reg];
            self.st32a(bus, addr, v)
        }
    }
}
