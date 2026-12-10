//! Vector unit (COP2): 32 x 128-bit registers of eight 16-bit lanes, a
//! 48-bit accumulator per lane, the VCO / VCC / VCE flag registers and
//! the divide unit.
//!
//! Lane 0 is the most significant halfword of a register (bytes 0-1 in
//! big-endian order). The accumulator is kept as three 16-bit slices
//! (high = bits 47..32, mid = 31..16, low = 15..0) and the flags as lane
//! masks, so every operation maps onto 16-bit SIMD lanes (`simd.rs`).

use super::divide::{self, DivUnit};
use super::simd::{self as s, V};

pub use super::simd::Lanes;

/// Element (broadcast) modifier applied to a register value.
pub fn select(v: &Lanes, e: u32) -> Lanes {
    s::st(s::select(s::ld(v), e))
}

pub struct VectorUnit {
    pub regs: [Lanes; 32],
    pub acc_hi: Lanes,
    pub acc_md: Lanes,
    pub acc_lo: Lanes,
    /// VCO low byte (carry) and high byte (not equal), as lane masks.
    pub vco_lo: Lanes,
    pub vco_hi: Lanes,
    /// VCC low byte (compare) and high byte (clip).
    pub vcc_lo: Lanes,
    pub vcc_hi: Lanes,
    pub vce: Lanes,
    pub div: DivUnit,
}

/// Host byte offset of big-endian byte `b` of a register (lane `b / 2`,
/// high byte first).
#[inline(always)]
fn bix(b: usize) -> usize {
    if cfg!(target_endian = "little") {
        (b & 15) ^ 1
    } else {
        b & 15
    }
}

fn bits(m: &Lanes) -> u16 {
    let mut v = 0;
    for i in 0..8 {
        v |= ((m[i] != 0) as u16) << i;
    }
    v
}

fn masks(v: u16) -> Lanes {
    let mut m = [0u16; 8];
    for i in 0..8 {
        m[i] = if v & (1 << i) != 0 { 0xFFFF } else { 0 };
    }
    m
}

/// acc + addend, both split into (lo, md, hi) 16-bit slices.
#[inline(always)]
fn add48(acc: (V, V, V), add: (V, V, V)) -> (V, V, V) {
    let lo = s::add(acc.0, add.0);
    let c0 = s::ltu(lo, add.0);
    let t = s::add(acc.1, add.1);
    let c1a = s::ltu(t, add.1);
    let md = s::sub(t, c0);
    let c1b = s::and(c0, s::eq(t, s::splat(0xFFFF)));
    let hi = s::sub(s::add(acc.2, add.2), s::or(c1a, c1b));
    (lo, md, hi)
}

/// Signed clamp of bits 47..16.
#[inline(always)]
fn out_mid(acc: (V, V, V)) -> V {
    s::pack_sat(acc.1, acc.2)
}

/// Bits 15..0 when bits 47..16 fit a signed halfword, else 0 (negative) /
/// 0xFFFF (VMUDL/VMUDN/VMADL/VMADN).
#[inline(always)]
fn out_low(acc: (V, V, V)) -> V {
    let (lo, md, hi) = acc;
    let fits = s::eq(hi, s::sra15(md));
    s::blend(fits, lo, s::not(s::sra15(hi)))
}

/// Negative -> 0, bits 47..16 above 0x7FFF -> 0xFFFF (VMULU/VMACU).
#[inline(always)]
fn out_unsigned(acc: (V, V, V)) -> V {
    let (_, md, hi) = acc;
    let fits = s::andn(s::sra15(md), s::eq(hi, s::zero()));
    s::andn(s::sra15(hi), s::blend(fits, md, s::splat(0xFFFF)))
}

/// Signed clamp of bits 47..17, low nibble cleared (VMULQ/VMACQ).
#[inline(always)]
fn out_quarter(acc: (V, V, V)) -> V {
    s::and(s::pack_sat_shr1(acc.1, acc.2), s::splat(0xFFF0))
}

impl VectorUnit {
    pub fn new() -> Self {
        VectorUnit {
            regs: [[0; 8]; 32],
            acc_hi: [0; 8],
            acc_md: [0; 8],
            acc_lo: [0; 8],
            vco_lo: [0; 8],
            vco_hi: [0; 8],
            vcc_lo: [0; 8],
            vcc_hi: [0; 8],
            vce: [0; 8],
            div: DivUnit::default(),
        }
    }

    // --- byte view (loads / stores / MTC2 / MFC2) ---------------------

    /// Register `r` as its 16 big-endian bytes, addressed through `bix`.
    #[inline(always)]
    fn reg_bytes(&self, r: usize) -> &[u8; 16] {
        // SAFETY: [u16; 8] and [u8; 16] have the same size, and u8 has no
        // alignment requirement.
        unsafe { &*(self.regs[r & 31].as_ptr() as *const [u8; 16]) }
    }

    #[inline(always)]
    fn reg_bytes_mut(&mut self, r: usize) -> &mut [u8; 16] {
        // SAFETY: as in `reg_bytes`.
        unsafe { &mut *(self.regs[r & 31].as_mut_ptr() as *mut [u8; 16]) }
    }

    #[inline(always)]
    pub fn byte(&self, r: usize, b: usize) -> u8 {
        self.reg_bytes(r)[bix(b)]
    }

    #[inline(always)]
    pub fn set_byte(&mut self, r: usize, b: usize, v: u8) {
        self.reg_bytes_mut(r)[bix(b)] = v;
    }

    // --- control registers --------------------------------------------

    pub fn vco(&self) -> u16 {
        bits(&self.vco_lo) | (bits(&self.vco_hi) << 8)
    }
    pub fn vcc(&self) -> u16 {
        bits(&self.vcc_lo) | (bits(&self.vcc_hi) << 8)
    }
    pub fn vce_bits(&self) -> u8 {
        bits(&self.vce) as u8
    }
    pub fn set_vco(&mut self, v: u16) {
        self.vco_lo = masks(v);
        self.vco_hi = masks(v >> 8);
    }
    pub fn set_vcc(&mut self, v: u16) {
        self.vcc_lo = masks(v);
        self.vcc_hi = masks(v >> 8);
    }
    pub fn set_vce(&mut self, v: u8) {
        self.vce = masks(v as u16);
    }

    /// CFC2: VCO / VCC sign-extended, VCE zero-extended.
    pub fn read_control(&self, r: u32) -> u32 {
        match r & 3 {
            0 => self.vco() as i16 as i32 as u32,
            1 => self.vcc() as i16 as i32 as u32,
            _ => self.vce_bits() as u32,
        }
    }

    pub fn write_control(&mut self, r: u32, v: u32) {
        match r & 3 {
            0 => self.set_vco(v as u16),
            1 => self.set_vcc(v as u16),
            _ => self.set_vce(v as u8),
        }
    }

    // --- accumulator ----------------------------------------------------

    /// Accumulator lane `i` as a sign-extended 48-bit value.
    pub fn acc(&self, i: usize) -> i64 {
        ((self.acc_hi[i] as i16 as i64) << 32)
            | ((self.acc_md[i] as i64) << 16)
            | self.acc_lo[i] as i64
    }

    pub fn set_acc(&mut self, i: usize, v: i64) {
        self.acc_hi[i] = (v >> 32) as u16;
        self.acc_md[i] = (v >> 16) as u16;
        self.acc_lo[i] = v as u16;
    }

    /// One 16-bit slice of every lane: shift 32 = high, 16 = mid, 0 = low.
    pub fn acc_slice(&self, shift: u32) -> Lanes {
        match shift {
            32 => self.acc_hi,
            16 => self.acc_md,
            _ => self.acc_lo,
        }
    }

    #[inline(always)]
    fn acc_v(&self) -> (V, V, V) {
        (
            s::ld(&self.acc_lo),
            s::ld(&self.acc_md),
            s::ld(&self.acc_hi),
        )
    }

    #[inline(always)]
    fn set_acc_v(&mut self, a: (V, V, V)) {
        self.acc_lo = s::st(a.0);
        self.acc_md = s::st(a.1);
        self.acc_hi = s::st(a.2);
    }

    #[inline(always)]
    fn operands(&self, vs: usize, vt: usize, e: u32) -> (V, V) {
        (s::ld(&self.regs[vs]), s::select(s::ld(&self.regs[vt]), e))
    }

    /// Store a result that also goes to the accumulator's low slice.
    #[inline(always)]
    fn put_lo(&mut self, vd: usize, r: V) {
        let r = s::st(r);
        self.acc_lo = r;
        self.regs[vd] = r;
    }

    #[inline(always)]
    fn clear_vco(&mut self) {
        self.vco_lo = [0; 8];
        self.vco_hi = [0; 8];
    }

    // --- execution ----------------------------------------------------

    /// Execute a COP2 vector instruction (bit 25 set).
    pub fn execute(&mut self, op: u32) {
        self.exec_with(op & 0x3F, op);
    }

    /// `execute` with the function field passed separately (the block
    /// handlers fix it at compile time).
    #[inline(always)]
    pub fn exec_with(&mut self, funct: u32, op: u32) {
        self.exec_with_e(funct, (op >> 21) & 15, op);
    }

    /// `exec_with` with the element field passed separately as well.
    #[inline(always)]
    pub fn exec_with_e(&mut self, funct: u32, e: u32, op: u32) {
        let vd = ((op >> 6) & 31) as usize;
        let vs = ((op >> 11) & 31) as usize;
        let vt = ((op >> 16) & 31) as usize;
        match funct {
            0x00..=0x0F => self.multiply(funct, vd, vs, vt, e),
            0x10 | 0x11 => {
                let (a, b) = self.operands(vs, vt, e);
                let c = s::srl15(s::ld(&self.vco_lo));
                let (r, lo) = if funct == 0x10 {
                    (s::add3_sat(a, b, c), s::add(s::add(a, b), c))
                } else {
                    (s::sub3_sat(a, b, c), s::sub(s::sub(a, b), c))
                };
                self.acc_lo = s::st(lo);
                self.regs[vd] = s::st(r);
                self.clear_vco();
            }
            0x13 => self.vabs(vd, vs, vt, e),
            0x14 => {
                let (a, b) = self.operands(vs, vt, e);
                let r = s::add(a, b);
                self.vco_lo = s::st(s::ltu(r, a));
                self.vco_hi = [0; 8];
                self.put_lo(vd, r);
            }
            0x15 => {
                let (a, b) = self.operands(vs, vt, e);
                self.vco_lo = s::st(s::ltu(a, b));
                self.vco_hi = s::st(s::not(s::eq(a, b)));
                self.put_lo(vd, s::sub(a, b));
            }
            0x1D => {
                self.regs[vd] = match e {
                    8 => self.acc_hi,
                    9 => self.acc_md,
                    10 => self.acc_lo,
                    _ => [0; 8],
                };
            }
            0x20..=0x23 => self.compare(funct, vd, vs, vt, e),
            0x24 => self.vcl(vd, vs, vt, e),
            0x25 => self.vch(vd, vs, vt, e),
            0x26 => self.vcr(vd, vs, vt, e),
            0x27 => {
                let (a, b) = self.operands(vs, vt, e);
                let r = s::blend(s::ld(&self.vcc_lo), a, b);
                self.put_lo(vd, r);
                self.clear_vco();
            }
            0x28..=0x2D => {
                let (a, b) = self.operands(vs, vt, e);
                let r = match funct {
                    0x28 => s::and(a, b),
                    0x29 => s::not(s::and(a, b)),
                    0x2A => s::or(a, b),
                    0x2B => s::not(s::or(a, b)),
                    0x2C => s::xor(a, b),
                    _ => s::not(s::xor(a, b)),
                };
                self.put_lo(vd, r);
            }
            0x30..=0x36 => self.single_lane(funct, vd, vs, vt, e),
            0x37 | 0x3F => {}
            // Opcodes without a function (VSUT, VADDB.., VSUM, 0x1E/0x1F,
            // 0x2E/0x2F, 0x38-0x3E): the adder still runs into the
            // accumulator's low slice and the destination is cleared.
            _ => {
                let (a, b) = self.operands(vs, vt, e);
                self.acc_lo = s::st(s::add(a, b));
                self.regs[vd] = [0; 8];
            }
        }
    }

    #[inline(always)]
    fn multiply(&mut self, funct: u32, vd: usize, vs: usize, vt: usize, e: u32) {
        let (a, b) = self.operands(vs, vt, e);
        let z = s::zero();
        let accumulate = funct & 8 != 0;
        let out = match funct & 7 {
            // VMULF / VMULU / VMACF / VMACU: signed fraction product * 2.
            0 | 1 => {
                let plo = s::mullo(a, b);
                let phi = s::mulhi(a, b);
                let add = (
                    s::shl1(plo),
                    s::or(s::shl1(phi), s::srl15(plo)),
                    s::sra15(phi),
                );
                let acc = if accumulate {
                    add48(self.acc_v(), add)
                } else {
                    // Fresh product plus the rounding constant.
                    add48(add, (s::splat(0x8000), z, z))
                };
                self.set_acc_v(acc);
                if funct & 1 == 0 {
                    out_mid(acc)
                } else {
                    out_unsigned(acc)
                }
            }
            // VMUDL / VMADL: unsigned x unsigned, high half into the low slice.
            4 => {
                let add = (s::mulhiu(a, b), z, z);
                let acc = if accumulate {
                    add48(self.acc_v(), add)
                } else {
                    add
                };
                self.set_acc_v(acc);
                out_low(acc)
            }
            // VMUDM / VMADM: signed vs x unsigned vt.
            5 => {
                let phi = s::sub(s::mulhiu(a, b), s::and(s::sra15(a), b));
                let add = (s::mullo(a, b), phi, s::sra15(phi));
                let acc = if accumulate {
                    add48(self.acc_v(), add)
                } else {
                    add
                };
                self.set_acc_v(acc);
                out_mid(acc)
            }
            // VMUDN / VMADN: unsigned vs x signed vt.
            6 => {
                let phi = s::sub(s::mulhiu(a, b), s::and(s::sra15(b), a));
                let add = (s::mullo(a, b), phi, s::sra15(phi));
                let acc = if accumulate {
                    add48(self.acc_v(), add)
                } else {
                    add
                };
                self.set_acc_v(acc);
                out_low(acc)
            }
            // VMUDH / VMADH: signed x signed into bits 47..16.
            7 => {
                let add = (z, s::mullo(a, b), s::mulhi(a, b));
                let acc = if accumulate {
                    add48(self.acc_v(), add)
                } else {
                    add
                };
                self.set_acc_v(acc);
                out_mid(acc)
            }
            // VMULQ: integer product, rounded toward zero by +31 when
            // negative, result in 4.11 with the low nibble cleared.
            3 if !accumulate => {
                let plo = s::mullo(a, b);
                let phi = s::mulhi(a, b);
                let md = s::add(plo, s::and(s::sra15(phi), s::splat(31)));
                let hi = s::sub(phi, s::ltu(md, plo));
                let acc = (z, md, hi);
                self.set_acc_v(acc);
                out_quarter(acc)
            }
            // VRNDP / VRNDN: add vt (shifted by 16 when vs is odd) when the
            // accumulator is non-negative / negative.
            2 => {
                let t = s::st(b);
                let shift = if vs & 1 != 0 { 16 } else { 0 };
                for i in 0..8 {
                    let acc = self.acc(i);
                    if (acc < 0) == accumulate {
                        self.set_acc(i, acc + ((t[i] as i16 as i64) << shift));
                    }
                }
                out_mid(self.acc_v())
            }
            // VMACQ: oddify bits 47..16 (MPEG IDCT rounding); no product.
            _ => {
                for i in 0..8 {
                    let mut acc = self.acc(i);
                    if (acc >> 16) & 0x20 == 0 {
                        let upper = acc >> 22;
                        if upper < 0 {
                            acc += 0x20 << 16;
                        } else if upper > 0 {
                            acc -= 0x20 << 16;
                        }
                    }
                    self.set_acc(i, acc);
                }
                out_quarter(self.acc_v())
            }
        };
        self.regs[vd] = s::st(out);
    }

    #[inline(always)]
    fn vabs(&mut self, vd: usize, vs: usize, vt: usize, e: u32) {
        let (a, b) = self.operands(vs, vt, e);
        let z = s::zero();
        let neg = s::sra15(a);
        let is_zero = s::eq(a, z);
        let r = s::andn(is_zero, s::blend(neg, s::subs(z, b), b));
        let lo = s::andn(is_zero, s::blend(neg, s::sub(z, b), b));
        self.acc_lo = s::st(lo);
        self.regs[vd] = s::st(r);
    }

    /// VLT / VEQ / VNE / VGE.
    #[inline(always)]
    fn compare(&mut self, funct: u32, vd: usize, vs: usize, vt: usize, e: u32) {
        let (a, b) = self.operands(vs, vt, e);
        let eq = s::eq(a, b);
        let ne = s::ld(&self.vco_hi);
        let co = s::ld(&self.vco_lo);
        let c = match funct {
            0x20 => s::or(s::gt(b, a), s::and(eq, s::and(ne, co))),
            0x21 => s::andn(ne, eq),
            0x22 => s::or(s::not(eq), ne),
            _ => s::or(s::gt(a, b), s::andn(s::and(ne, co), eq)),
        };
        self.vcc_lo = s::st(c);
        self.vcc_hi = [0; 8];
        self.put_lo(vd, s::blend(c, a, b));
        self.clear_vco();
    }

    #[inline(always)]
    fn vcl(&mut self, vd: usize, vs: usize, vt: usize, e: u32) {
        let (a, b) = self.operands(vs, vt, e);
        let z = s::zero();
        let co = s::ld(&self.vco_lo);
        let ne = s::ld(&self.vco_hi);
        let ce = s::ld(&self.vce);
        // Lanes with VCO low set: compare the sum against zero.
        let sum = s::add(a, b);
        let carry = s::ltu(sum, a);
        let zero = s::eq(sum, z);
        let le_new = s::or(s::andn(carry, zero), s::and(ce, s::or(zero, s::not(carry))));
        // Other lanes: unsigned a >= b.
        let ge_new = s::not(s::ltu(a, b));
        let update = s::not(ne);
        let le = s::blend(s::and(co, update), le_new, s::ld(&self.vcc_lo));
        let ge = s::blend(s::andn(co, update), ge_new, s::ld(&self.vcc_hi));
        let r = s::blend(co, s::blend(le, s::sub(z, b), a), s::blend(ge, b, a));
        self.vcc_lo = s::st(le);
        self.vcc_hi = s::st(ge);
        self.put_lo(vd, r);
        self.clear_vco();
        self.vce = [0; 8];
    }

    #[inline(always)]
    fn vch(&mut self, vd: usize, vs: usize, vt: usize, e: u32) {
        let (a, b) = self.operands(vs, vt, e);
        let z = s::zero();
        let ones = s::splat(0xFFFF);
        let sign = s::sra15(s::xor(a, b));
        let bneg = s::sra15(b);
        // Signs differ: the sum is exact in 16 bits; same sign: the difference.
        let sum = s::add(a, b);
        let diff = s::sub(a, b);
        let le = s::blend(sign, s::gt(s::splat(1), sum), bneg);
        let ge = s::blend(sign, bneg, s::not(s::gt(z, diff)));
        let sum_m1 = s::eq(sum, ones);
        let ne = s::blend(
            sign,
            s::not(s::or(s::eq(sum, z), sum_m1)),
            s::not(s::eq(diff, z)),
        );
        let r = s::blend(sign, s::blend(le, s::sub(z, b), a), s::blend(ge, b, a));
        self.vcc_lo = s::st(le);
        self.vcc_hi = s::st(ge);
        self.vco_lo = s::st(sign);
        self.vco_hi = s::st(ne);
        self.vce = s::st(s::and(sign, sum_m1));
        self.put_lo(vd, r);
    }

    #[inline(always)]
    fn vcr(&mut self, vd: usize, vs: usize, vt: usize, e: u32) {
        let (a, b) = self.operands(vs, vt, e);
        let z = s::zero();
        let sign = s::sra15(s::xor(a, b));
        let bneg = s::sra15(b);
        let le = s::blend(sign, s::gt(z, s::add(a, b)), bneg);
        let ge = s::blend(sign, bneg, s::not(s::gt(z, s::sub(a, b))));
        let r = s::blend(sign, s::blend(le, s::not(b), a), s::blend(ge, b, a));
        self.vcc_lo = s::st(le);
        self.vcc_hi = s::st(ge);
        self.put_lo(vd, r);
        self.clear_vco();
        self.vce = [0; 8];
    }

    /// VRCP* / VRSQ* / VMOV: one lane in, one lane out. The `vs` field is
    /// the destination lane; the accumulator's low slice receives vt with
    /// the element modifier applied.
    #[inline(always)]
    fn single_lane(&mut self, funct: u32, vd: usize, de: usize, vt: usize, e: u32) {
        let de = de & 7;
        let tsel = select(&self.regs[vt], e);
        let input = self.regs[vt][(e & 7) as usize];
        let result = match funct {
            0x33 => tsel[de],
            0x30 | 0x34 => {
                let r = if funct == 0x30 {
                    divide::reciprocal(input as i16 as i32)
                } else {
                    divide::inv_sqrt(input as i16 as i32)
                };
                self.div.in_loaded = false;
                self.div.div_out = (r >> 16) as u16;
                r as u16
            }
            0x31 | 0x35 => {
                let x = if self.div.in_loaded {
                    (((self.div.div_in as u32) << 16) | input as u32) as i32
                } else {
                    input as i16 as i32
                };
                let r = if funct == 0x31 {
                    divide::reciprocal(x)
                } else {
                    divide::inv_sqrt(x)
                };
                self.div.in_loaded = false;
                self.div.div_out = (r >> 16) as u16;
                r as u16
            }
            _ => {
                // VRCPH / VRSQH
                self.div.div_in = input;
                self.div.in_loaded = true;
                self.div.div_out
            }
        };
        self.acc_lo = tsel;
        self.regs[vd][de] = result;
    }
}

impl Default for VectorUnit {
    fn default() -> Self {
        Self::new()
    }
}
