//! COP1: moves, branches and the S/D/W/L operations, with FCR31
//! cause/flag/enable handling.

use crate::exec::sx32;
use crate::softfp::{self, DBL, Env, FE, Fmt, SGL};
use crate::{Exc, Vr4300};

/// FCR0: implementation 0x0A, revision 0x00.
pub const FCR0: u32 = 0x0000_0A00;
/// FCR31 bits software can write.
const FCR31_MASK: u32 = 0x0183_FFFF;
const COND: u32 = 1 << 23;

/// Operand the multiply/divide/sqrt array skips: zero, infinity, NaN
/// (denormals trap before it matters).
#[inline]
fn trivial(bits: u64, f: Fmt) -> bool {
    softfp::class(bits, f) != softfp::Class::Normal
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum F {
    S,
    D,
    W,
    L,
}

impl Vr4300 {
    #[inline]
    fn fget(&self, f: F, n: usize) -> u64 {
        match f {
            F::S | F::W => self.fpr32(n) as u64,
            F::D | F::L => self.fpr64(n),
        }
    }

    #[inline]
    fn fset(&mut self, f: F, n: usize, v: u64) {
        match f {
            F::S | F::W => self.set_fpr32(n, v as u32),
            F::D | F::L => self.set_fpr64(n, v),
        }
    }

    /// Record an operation's cause bits; trap on E or an enabled
    /// condition (the destination is then left alone), otherwise
    /// accumulate the flags. Returns the value to write.
    fn fp_commit(&mut self, mut cause: u32, res: Option<u64>) -> Result<u64, Exc> {
        if res.is_none() {
            cause |= FE;
        }
        self.fcr31 = (self.fcr31 & !(0x3F << 12)) | (cause << 12);
        let enables = (self.fcr31 >> 7) & 0x1F;
        if cause & FE != 0 || cause & enables != 0 {
            return Err(Exc::Fpe);
        }
        self.fcr31 |= (cause & 0x1F) << 2;
        Ok(res.unwrap_or(0))
    }

    pub(crate) fn cop1(&mut self, w: u32, cur: u64) -> Result<(), Exc> {
        let ft = ((w >> 16) & 31) as usize;
        let fs = ((w >> 11) & 31) as usize;
        let fd = ((w >> 6) & 31) as usize;
        match (w >> 21) & 31 {
            0x00 => self.gpr[ft] = sx32(self.fpr32(fs)),
            0x01 => self.gpr[ft] = self.fpr64(fs),
            0x02 => {
                self.gpr[ft] = sx32(match fs {
                    0 => FCR0,
                    31 => self.fcr31,
                    _ => 0,
                })
            }
            0x04 => self.set_fpr32(fs, self.gpr[ft] as u32),
            0x05 => self.set_fpr64(fs, self.gpr[ft]),
            0x06 => {
                if fs == 31 {
                    self.fcr31 = self.gpr[ft] as u32 & FCR31_MASK;
                    let cause = (self.fcr31 >> 12) & 0x3F;
                    let enables = ((self.fcr31 >> 7) & 0x1F) | FE;
                    if cause & enables != 0 {
                        return Err(Exc::Fpe);
                    }
                }
            }
            0x08 => {
                let c = self.fcr31 & COND != 0;
                let target = cur
                    .wrapping_add(4)
                    .wrapping_add((w as i16 as i64 as u64) << 2);
                match ft & 3 {
                    0 => self.branch(!c, target),
                    1 => self.branch(c, target),
                    2 => self.branch_likely(!c, target),
                    _ => self.branch_likely(c, target),
                }
            }
            0x10 => return self.fp_op(F::S, w, fs, ft, fd),
            0x11 => return self.fp_op(F::D, w, fs, ft, fd),
            0x14 => return self.fp_op(F::W, w, fs, ft, fd),
            0x15 => return self.fp_op(F::L, w, fs, ft, fd),
            _ => return Err(Exc::Reserved),
        }
        Ok(())
    }

    fn fp_op(&mut self, f: F, w: u32, fs: usize, ft: usize, fd: usize) -> Result<(), Exc> {
        let funct = w & 0x3F;
        let env = Env::from_fcr31(self.fcr31);
        let mut cause = 0;
        let a = self.fget(f, fs);
        let fmt: Fmt = if f == F::D { DBL } else { SGL };
        if matches!(f, F::W | F::L) {
            // Integer sources: only CVT.S and CVT.D exist.
            let v = if f == F::W {
                a as u32 as i32 as i64
            } else {
                a as i64
            };
            let long = f == F::L;
            let (to, res) = match funct {
                0x20 => (F::S, softfp::from_int(v, long, SGL, env, &mut cause)),
                0x21 => (F::D, softfp::from_int(v, long, DBL, env, &mut cause)),
                _ => (F::S, None),
            };
            // A zero source converts without occupying the unit.
            if v != 0 {
                self.extra += 3;
            }
            let r = self.fp_commit(cause, res)?;
            self.fset(to, fd, r);
            return Ok(());
        }
        let dbl = f == F::D;
        match funct {
            0x00..=0x03 => {
                let b = self.fget(f, ft);
                let res = match funct {
                    0 => softfp::add(a, b, fmt, env, &mut cause),
                    1 => softfp::sub(a, b, fmt, env, &mut cause),
                    2 => softfp::mul(a, b, fmt, env, &mut cause),
                    _ => softfp::div(a, b, fmt, env, &mut cause),
                };
                self.extra += match (funct, dbl) {
                    (0 | 1, _) => 1,
                    // Zero/infinite/NaN operands finish at once.
                    _ if trivial(a, fmt) || trivial(b, fmt) => 0,
                    (2, false) => 3,
                    (2, true) => 6,
                    (_, false) => 27,
                    (_, true) => 56,
                };
                let r = self.fp_commit(cause, res)?;
                self.fset(f, fd, r);
            }
            0x04 => {
                let res = softfp::sqrt(a, fmt, env, &mut cause);
                self.extra += match () {
                    _ if trivial(a, fmt) => 0,
                    _ if dbl => 56,
                    _ => 27,
                };
                let r = self.fp_commit(cause, res)?;
                self.fset(f, fd, r);
            }
            0x05 | 0x07 => {
                let res = if funct == 5 {
                    softfp::abs(a, fmt, &mut cause)
                } else {
                    softfp::neg(a, fmt, &mut cause)
                };
                let r = self.fp_commit(cause, res)?;
                self.fset(f, fd, r);
            }
            0x06 => self.fset(f, fd, a),
            0x08..=0x0F | 0x24 | 0x25 => {
                let long = matches!(funct, 0x08..=0x0B | 0x25);
                let rm = match funct {
                    0x24 | 0x25 => env.rm,
                    // ROUND, TRUNC, CEIL, FLOOR = modes 0..3.
                    _ => funct & 3,
                };
                let res = softfp::to_int(a, fmt, rm, long, &mut cause);
                self.extra += 3;
                let r = self.fp_commit(cause, res.map(|v| v as u64))?;
                self.fset(if long { F::L } else { F::W }, fd, r);
            }
            0x20 if dbl => {
                let res = softfp::convert(a, DBL, SGL, env, &mut cause);
                let r = self.fp_commit(cause, res)?;
                self.fset(F::S, fd, r);
            }
            0x21 if !dbl => {
                let res = softfp::convert(a, SGL, DBL, env, &mut cause);
                let r = self.fp_commit(cause, res)?;
                self.fset(F::D, fd, r);
            }
            0x30..=0x3F => {
                let b = self.fget(f, ft);
                let c = softfp::compare(a, b, fmt, funct & 15, &mut cause);
                self.fp_commit(cause, Some(0))?;
                if c {
                    self.fcr31 |= COND;
                } else {
                    self.fcr31 &= !COND;
                }
            }
            _ => {
                self.fp_commit(0, None)?;
            }
        }
        Ok(())
    }
}
