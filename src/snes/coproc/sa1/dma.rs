//! SA-1 DMA: plain copies between ROM, BW-RAM and I-RAM, and the two
//! character conversions that turn pixels into SNES bitplane tiles in
//! an I-RAM buffer of two tiles.
//!
//! Type 1 reads a packed bitmap from BW-RAM while the S-CPU's own DMA
//! pulls "BW-RAM": each byte it reads is the matching byte of the
//! converted tile stream. Type 2 converts one 8-pixel row every time
//! the SA-1 fills a half of the bitmap register file.

use super::{CartMem, Hw, irq};

/// DCNT bits.
const ENABLE: u8 = 0x80;
const CHAR: u8 = 0x20;
const TYPE1: u8 = 0x10;

impl Hw {
    /// Bits per pixel of the conversion (CDMA bits 0-1).
    fn char_bpp(&self) -> usize {
        match self.cdma & 3 {
            1 => 4,
            2 => 2,
            _ => 8,
        }
    }

    pub(super) fn set_dcnt(&mut self, v: u8) {
        self.dcnt = v;
        if v & ENABLE == 0 || v & CHAR == 0 {
            self.cc2_row = 0;
            self.cc2_tile = 0;
        }
    }

    /// CDMA, SDA and DDA: written by either CPU.
    pub(super) fn shared_write(&mut self, r: u16, v: u8, mem: &mut CartMem) {
        match r {
            0x2231 => {
                self.cdma = v & 0x1F;
                if v & 0x80 != 0 {
                    self.cc1_on = false;
                }
            }
            0x2232 => self.sda = self.sda & 0xFF_FF00 | v as u32,
            0x2233 => self.sda = self.sda & 0xFF_00FF | (v as u32) << 8,
            0x2234 => self.sda = self.sda & 0x00_FFFF | (v as u32) << 16,
            0x2235 => self.dda = self.dda & 0xFF_FF00 | v as u32,
            0x2236 => {
                self.dda = self.dda & 0xFF_00FF | (v as u32) << 8;
                if self.dcnt & CHAR != 0 {
                    self.char_start();
                } else if self.dcnt & ENABLE != 0 && self.dcnt & 4 == 0 {
                    self.copy(mem);
                }
            }
            0x2237 => {
                self.dda = self.dda & 0x00_FFFF | (v as u32) << 16;
                if self.dcnt & (ENABLE | CHAR) == ENABLE && self.dcnt & 4 != 0 {
                    self.copy(mem);
                }
            }
            _ => {}
        }
    }

    fn char_start(&mut self) {
        if self.dcnt & TYPE1 != 0 {
            self.cc1_on = true;
            self.cc1_tile = u32::MAX;
            // The first tile is ready for the S-CPU's DMA.
            self.s_flags |= irq::CHAR;
        } else {
            self.cc2_row = 0;
            self.cc2_tile = 0;
        }
    }

    /// Normal DMA. The SA-1 CPU waits it out.
    fn copy(&mut self, mem: &mut CartMem) {
        let src = self.dcnt & 3;
        let to_bw = self.dcnt & 4 != 0;
        // ROM -> I-RAM / BW-RAM, BW-RAM -> I-RAM, I-RAM -> BW-RAM.
        if src == 3 || (src == 1 && to_bw) || (src == 2 && !to_bw) {
            return;
        }
        let n = self.dtc as usize;
        let rom = self.rom_offset(self.sda);
        for i in 0..n {
            let v = match src {
                0 => self.rom_byte(rom + i, mem),
                1 => self.bw_read((self.sda as usize & 0x3_FFFF) + i, mem),
                _ => self.iram[(self.sda as usize + i) & 0x7FF],
            };
            if to_bw {
                self.bw_store((self.dda as usize & 0x3_FFFF) + i, v, mem);
            } else {
                self.iram[(self.dda as usize + i) & 0x7FF] = v;
            }
        }
        // ROM -> I-RAM moves a byte per cycle, the rest every other one.
        let per = if src == 0 && !to_bw { 1 } else { 2 };
        self.clock += (n * per) as u64 * super::CYCLE;
        self.c_flags |= irq::DMA;
    }

    /// One converted row of 8 pixels into tile `tile` of the I-RAM
    /// buffer (planes in pairs, 16 bytes per pair).
    fn put_row(&mut self, tile: usize, row: usize, px: &[u8; 8]) {
        let bpp = self.char_bpp();
        let base = self.dda as usize + tile * 8 * bpp;
        for p in 0..bpp {
            let mut b = 0u8;
            for (x, &c) in px.iter().enumerate() {
                b |= (c >> p & 1) << (7 - x);
            }
            self.iram[(base + (p / 2) * 16 + row * 2 + (p & 1)) & 0x7FF] = b;
        }
    }

    /// Type 1: the S-CPU read BW-RAM offset `off`. Bytes from SDA on
    /// are the converted tile stream.
    pub(super) fn cc1_read(&mut self, off: usize, mem: &mut CartMem) -> Option<u8> {
        let len = self.bw_len(mem);
        let start = self.sda as usize % len;
        let off = off % len;
        if off < start {
            return None;
        }
        let bpp = self.char_bpp();
        let per_tile = 8 * bpp;
        let i = off - start;
        let tile = (i / per_tile) as u32;
        if tile != self.cc1_tile {
            self.cc1_convert(tile, mem);
            self.cc1_tile = tile;
        }
        Some(self.iram[(self.dda as usize + (tile as usize & 1) * per_tile + i % per_tile) & 0x7FF])
    }

    /// Convert bitmap tile `tile` (row-major, `chars` tiles per row) of
    /// the packed pixels at SDA.
    fn cc1_convert(&mut self, tile: u32, mem: &mut CartMem) {
        let bpp = self.char_bpp();
        let chars = 1usize << ((self.cdma >> 2) & 7).min(5);
        let (cx, cy) = (tile as usize % chars, tile as usize / chars);
        let line = chars * bpp;
        let mask = ((1u16 << bpp) - 1) as u8;
        for y in 0..8 {
            let row = self.sda as usize + (cy * 8 + y) * line + cx * bpp;
            let mut px = [0u8; 8];
            for (x, p) in px.iter_mut().enumerate() {
                let bit = x * bpp;
                *p = self.bw_read(row + bit / 8, mem) >> (bit % 8) & mask;
            }
            self.put_row(tile as usize & 1, y, &px);
        }
    }

    /// Type 2: a bitmap register write. Filling a half (bytes 7 / 15)
    /// converts that row.
    pub(super) fn brf_write(&mut self, i: usize, v: u8) {
        self.brf[i] = v;
        if i & 7 != 7 || self.dcnt & (ENABLE | CHAR | TYPE1) != ENABLE | CHAR {
            return;
        }
        let mask = ((1u16 << self.char_bpp()) - 1) as u8;
        let mut px = [0u8; 8];
        for (x, p) in px.iter_mut().enumerate() {
            *p = self.brf[(i & 8) + x] & mask;
        }
        self.put_row(self.cc2_tile as usize & 1, self.cc2_row as usize, &px);
        self.cc2_row += 1;
        if self.cc2_row == 8 {
            self.cc2_row = 0;
            self.cc2_tile ^= 1;
        }
    }
}
