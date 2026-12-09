//! The SA-1 arithmetic unit: signed 16x16 multiply, signed / unsigned
//! divide, and the 40-bit multiply-accumulate. Results are ready long
//! before the CPU can read them (5-6 cycles), so they land at once.

use aruan_snap::{Reader, Result, Writer};

const MASK40: u64 = (1 << 40) - 1;

#[derive(Clone, Debug, Default)]
pub struct Math {
    pub mcnt: u8,
    pub a: u16,
    pub b: u16,
    /// MR, 40 bits two's complement.
    pub result: u64,
    pub overflow: bool,
}

fn sext40(v: u64) -> i64 {
    ((v << 24) as i64) >> 24
}

impl Math {
    pub fn set_mode(&mut self, v: u8) {
        self.mcnt = v & 3;
        // Selecting the accumulate mode clears the sum.
        if v & 2 != 0 {
            self.result = 0;
            self.overflow = false;
        }
    }

    /// MB high byte written: run the selected operation.
    pub fn start(&mut self) {
        let a = self.a as i16 as i64;
        if self.mcnt & 2 != 0 {
            let sum = sext40(self.result) + a * self.b as i16 as i64;
            if !(-(1i64 << 39)..(1i64 << 39)).contains(&sum) {
                self.overflow = true;
            }
            self.result = sum as u64 & MASK40;
            self.b = 0;
        } else if self.mcnt & 1 != 0 {
            let (q, r) = if self.b == 0 {
                (0, 0)
            } else {
                let d = self.b as i64;
                (a.div_euclid(d), a.rem_euclid(d))
            };
            self.result = (r as u16 as u64) << 16 | q as u16 as u64;
            self.a = 0;
            self.b = 0;
        } else {
            self.result = (a * self.b as i16 as i64) as u64 & MASK40;
            self.b = 0;
        }
    }

    pub fn byte(&self, i: u32) -> u8 {
        (self.result >> (8 * i)) as u8
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.mcnt);
        w.u16(self.a);
        w.u16(self.b);
        w.u64(self.result);
        w.bool(self.overflow);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.mcnt = r.u8()? & 3;
        self.a = r.u16()?;
        self.b = r.u16()?;
        self.result = r.u64()? & MASK40;
        self.overflow = r.bool()?;
        Ok(())
    }
}
