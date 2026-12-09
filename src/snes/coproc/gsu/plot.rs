//! Plot unit: PLOT gathers pixels of one 8-pixel character row in the
//! primary cache; moving to another row (or filling all eight) hands
//! it to the secondary cache, which writes the row's bitplanes into
//! RAM (reading back the planes first when some pixels are unset).
//! RPIX flushes both and reads a pixel back.

use super::{Gsu, PixelRow};

impl Gsu {
    /// Bits per pixel from SCMR.MD.
    pub(crate) fn bpp(&self) -> usize {
        match self.scmr & 3 {
            0 => 2,
            3 => 8,
            _ => 4,
        }
    }

    /// RAM offset of the character row holding pixel (x, y), plane 0.
    pub(crate) fn row_addr(&self, x: u8, y: u8) -> usize {
        let (x, y) = (x as usize, y as usize);
        let height = (self.scmr >> 2 & 1) | (self.scmr >> 4 & 2);
        let ch = if self.por & 0x10 != 0 || height == 3 {
            // 256x256 as four 16x16-character OBJ quadrants.
            (y & 0x80) << 2 | (x & 0x80) << 1 | (y & 0x78) << 1 | (x & 0x78) >> 3
        } else {
            let rows = [16, 20, 24][height as usize];
            (x >> 3) * rows + (y >> 3)
        };
        self.scbr as usize * 1024 + ch * self.bpp() * 8 + (y & 7) * 2
    }

    /// Byte offset of bitplane `p` within a character row.
    fn plane(p: usize) -> usize {
        (p >> 1) * 16 + (p & 1)
    }

    pub(crate) fn plot(&mut self) {
        let (x, y) = (self.r[1] as u8, self.r[2] as u8);
        let bpp = self.bpp();
        let mut c = self.colr;
        if self.por & 0x02 != 0 && bpp != 8 {
            if (x ^ y) & 1 != 0 {
                c >>= 4;
            }
            c &= 0x0F;
        }
        let clear = match bpp {
            2 => c & 3 == 0,
            4 => c & 0x0F == 0,
            _ => {
                if self.por & 0x08 != 0 {
                    c & 0x0F == 0
                } else {
                    c == 0
                }
            }
        };
        if self.por & 0x01 != 0 || !clear {
            let p = &self.primary;
            if p.mask != 0 && (p.x != x & 0xF8 || p.y != y) {
                self.flush_primary();
            }
            let p = &mut self.primary;
            p.x = x & 0xF8;
            p.y = y;
            p.px[(x & 7) as usize] = c;
            p.mask |= 0x80 >> (x & 7);
            if p.mask == 0xFF {
                self.flush_primary();
            }
        }
        self.r[1] = self.r[1].wrapping_add(1);
        self.tick(1);
    }

    fn flush_primary(&mut self) {
        if self.primary.mask == 0 {
            return;
        }
        self.secondary = self.primary;
        self.primary.mask = 0;
        self.write_secondary();
    }

    fn write_secondary(&mut self) {
        let row = self.secondary;
        if row.mask == 0 {
            return;
        }
        let base = self.row_addr(row.x, row.y);
        let len = self.ram.len();
        for p in 0..self.bpp() {
            let mut bits = 0u8;
            for (i, &c) in row.px.iter().enumerate() {
                bits |= (c >> p & 1) << (7 - i);
            }
            let a = (base + Self::plane(p)) % len;
            let v = if row.mask == 0xFF {
                bits
            } else {
                self.clock += self.mem_clocks();
                (self.ram[a] & !row.mask) | (bits & row.mask)
            };
            self.clock += self.mem_clocks();
            self.ram[a] = v;
        }
        self.secondary = PixelRow::default();
    }

    /// Write out any gathered pixels.
    pub(crate) fn plot_flush(&mut self) {
        self.flush_primary();
        self.write_secondary();
    }

    pub(crate) fn rpix(&mut self) -> u8 {
        self.plot_flush();
        let (x, y) = (self.r[1] as u8, self.r[2] as u8);
        let base = self.row_addr(x, y);
        let len = self.ram.len();
        let mut c = 0u8;
        for p in 0..self.bpp() {
            self.clock += self.mem_clocks();
            c |= (self.ram[(base + Self::plane(p)) % len] >> (7 - (x & 7)) & 1) << p;
        }
        c
    }
}
