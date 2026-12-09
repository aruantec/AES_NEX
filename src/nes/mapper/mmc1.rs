//! MMC1 (SxROM): a 5-bit serial port into four registers.

use super::{board_common, Board, Fetch, Mapper};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

pub struct Mmc1 {
    b: Board,
    shift: u8,
    count: u8,
    control: u8,
    chr0: u8,
    chr1: u8,
    prg: u8,
    /// CPU cycle counter, and the cycle of the last serial write: the
    /// chip ignores a write on the cycle right after another (the
    /// double write of read-modify-write instructions).
    cycle: u64,
    last_write: u64,
    /// MMC1A (mapper 155): no WRAM disable bit.
    mmc1a: bool,
}

impl Mmc1 {
    pub fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            shift: 0,
            count: 0,
            control: 0x0C,
            chr0: 0,
            chr1: 0,
            prg: 0,
            cycle: 0,
            last_write: u64::MAX - 1,
            mmc1a: c.mapper == 155,
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        b.mirroring = match self.control & 3 {
            0 => Mirroring::SingleA,
            1 => Mirroring::SingleB,
            2 => Mirroring::Vertical,
            _ => Mirroring::Horizontal,
        };
        // SUROM / SXROM: CHR register bit 4 picks the 256 KiB PRG half.
        let outer = if b.prg.len() > 0x40000 { ((self.chr0 >> 4) & 1) as i32 * 16 } else { 0 };
        let bank = (self.prg & 0x0F) as i32;
        match (self.control >> 2) & 3 {
            0 | 1 => b.set_prg(0, 32, (outer | bank) >> 1),
            2 => {
                b.set_prg(0, 16, outer);
                b.set_prg(2, 16, outer | bank);
            }
            _ => {
                b.set_prg(0, 16, outer | bank);
                b.set_prg(2, 16, outer | 15);
            }
        }
        if self.control & 0x10 != 0 {
            b.set_chr(0, 4, self.chr0 as i32);
            b.set_chr(4, 4, self.chr1 as i32);
        } else {
            b.set_chr(0, 8, (self.chr0 >> 1) as i32);
        }
        b.wram_on = self.mmc1a || self.prg & 0x10 == 0;
    }

    /// WRAM bank for SOROM (16 KiB) / SXROM (32 KiB) boards.
    fn wram_addr(&self, addr: u16) -> usize {
        let bank = match self.b.wram.len() {
            0x8000 => ((self.chr0 >> 2) & 3) as usize,
            0x4000 => ((self.chr0 >> 3) & 1) as usize,
            _ => 0,
        };
        (bank * 0x2000 + (addr as usize & 0x1FFF)) % self.b.wram.len().max(1)
    }
}

impl Mapper for Mmc1 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF if self.b.wram_on && !self.b.wram.is_empty() => Some(self.b.wram[self.wram_addr(addr)]),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x6000..=0x7FFF => {
                if self.b.wram_on && !self.b.wram.is_empty() {
                    let i = self.wram_addr(addr);
                    self.b.wram[i] = v;
                }
            }
            0x8000..=0xFFFF => {
                let back_to_back = self.cycle == self.last_write.wrapping_add(1);
                self.last_write = self.cycle;
                if back_to_back {
                    return;
                }
                if v & 0x80 != 0 {
                    self.shift = 0;
                    self.count = 0;
                    self.control |= 0x0C;
                    self.apply();
                    return;
                }
                self.shift |= (v & 1) << self.count;
                self.count += 1;
                if self.count == 5 {
                    let r = self.shift;
                    match (addr >> 13) & 3 {
                        0 => self.control = r,
                        1 => self.chr0 = r,
                        2 => self.chr1 = r,
                        _ => self.prg = r,
                    }
                    self.shift = 0;
                    self.count = 0;
                    self.apply();
                }
            }
            _ => {}
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn cpu_clock(&mut self) {
        self.cycle += 1;
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        for v in [self.shift, self.count, self.control, self.chr0, self.chr1, self.prg] {
            w.u8(v);
        }
        w.u64(self.cycle);
        w.u64(self.last_write);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.shift = r.u8()?;
        self.count = r.u8()?;
        self.control = r.u8()?;
        self.chr0 = r.u8()?;
        self.chr1 = r.u8()?;
        self.prg = r.u8()?;
        self.cycle = r.u64()?;
        self.last_write = r.u64()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!("MMC1 control {:02X} chr {:02X}/{:02X} prg {:02X}", self.control, self.chr0, self.chr1, self.prg)
    }
}
