//! MMC2 (PxROM, mapper 9) and MMC4 (FxROM, mapper 10): PRG banking
//! plus two CHR latches that flip 4 KiB banks when the PPU reads the
//! pattern rows of tiles $FD / $FE.

use super::{board_common, Board, Fetch, Mapper};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

pub struct Mmc2 {
    b: Board,
    /// MMC4: 16 KiB PRG banks and range-wide latch triggers on both
    /// halves.
    mmc4: bool,
    prg: u8,
    /// CHR banks: [half][latch state], state 0 = $FD, 1 = $FE.
    chr: [[u8; 2]; 2],
    latch: [u8; 2],
    mirror: u8,
}

impl Mmc2 {
    pub fn new(c: &Cart) -> Box<dyn Mapper> {
        Box::new(Self::build(c))
    }

    fn build(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            mmc4: c.mapper == 10,
            prg: 0,
            chr: [[0; 2]; 2],
            latch: [1, 1],
            mirror: if c.mirroring == Mirroring::Horizontal { 1 } else { 0 },
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        if self.mmc4 {
            b.set_prg(0, 16, (self.prg & 0x0F) as i32);
            b.set_prg(2, 16, -1);
        } else {
            b.set_prg(0, 8, (self.prg & 0x0F) as i32);
            b.set_prg(1, 8, -3);
            b.set_prg(2, 8, -2);
            b.set_prg(3, 8, -1);
        }
        for half in 0..2 {
            let bank = self.chr[half][self.latch[half] as usize & 1] & 0x1F;
            b.set_chr(half * 4, 4, bank as i32);
        }
        if b.mirroring != Mirroring::FourScreen {
            b.mirroring = if self.mirror & 1 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
        }
    }

    /// New latch state for a pattern read at `addr`, if it is one of
    /// the trigger rows. MMC2's left latch reacts to a single address
    /// each; everything else to the whole 8-byte upper plane row.
    fn trigger(&self, addr: u16) -> Option<(usize, u8)> {
        let half = (addr >> 12) as usize & 1;
        let a = addr & 0x0FFF;
        let exact = half == 0 && !self.mmc4;
        let hit = |base: u16| if exact { a == base } else { (base..=base + 7).contains(&a) };
        if hit(0x0FD8) {
            Some((half, 0))
        } else if hit(0x0FE8) {
            Some((half, 1))
        } else {
            None
        }
    }
}

impl Mapper for Mmc2 {
    board_common!();

    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x6000..=0x7FFF => self.b.read_wram(addr),
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x6000..=0x7FFF => self.b.write_wram(addr, v),
            0xA000..=0xAFFF => self.prg = v,
            0xB000..=0xBFFF => self.chr[0][0] = v,
            0xC000..=0xCFFF => self.chr[0][1] = v,
            0xD000..=0xDFFF => self.chr[1][0] = v,
            0xE000..=0xEFFF => self.chr[1][1] = v,
            0xF000..=0xFFFF => self.mirror = v,
            _ => return,
        }
        self.apply();
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        let v = self.b.ppu_read(addr, ciram);
        // The read itself still sees the old bank; the flip follows.
        if addr < 0x2000 {
            if let Some((half, state)) = self.trigger(addr) {
                if self.latch[half] != state {
                    self.latch[half] = state;
                    self.apply();
                }
            }
        }
        v
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram);
    }

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        for v in [self.prg, self.chr[0][0], self.chr[0][1], self.chr[1][0], self.chr[1][1], self.latch[0], self.latch[1], self.mirror] {
            w.u8(v);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.prg = r.u8()?;
        self.chr = [[r.u8()?, r.u8()?], [r.u8()?, r.u8()?]];
        self.latch = [r.u8()? & 1, r.u8()? & 1];
        self.mirror = r.u8()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "{} prg {:02X} chr {:02X?} latch {:?} mirror {}",
            if self.mmc4 { "MMC4" } else { "MMC2" },
            self.prg,
            self.chr,
            self.latch,
            self.mirror & 1
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nes::cart::image;

    /// 128 KiB PRG tagged per 8 KiB bank, 128 KiB CHR tagged per 4 KiB.
    fn board(mapper: u16) -> Mmc2 {
        let mut img = image(mapper, 8, 16, 0);
        for b in 0..16 {
            img[16 + b * 0x2000] = b as u8;
        }
        let chr = 16 + 8 * 0x4000;
        for b in 0..32 {
            img[chr + b * 0x1000] = b as u8;
        }
        Mmc2::build(&Cart::parse(&img, "x.nes").unwrap())
    }

    #[test]
    fn mmc2_prg_layout() {
        let mut m = board(9);
        m.cpu_write(0xA000, 5);
        assert_eq!([0x8000, 0xA000, 0xC000, 0xE000].map(|a| m.cpu_peek(a).unwrap()), [5, 13, 14, 15]);
        let mut m = board(10);
        m.cpu_write(0xA000, 3);
        assert_eq!([0x8000, 0xA000, 0xC000, 0xE000].map(|a| m.cpu_peek(a).unwrap()), [6, 7, 14, 15]);
        m.cpu_write(0x6000, 0x5A);
        assert_eq!(m.cpu_peek(0x6000), Some(0x5A));
    }

    fn set_banks(m: &mut Mmc2) {
        m.cpu_write(0xB000, 1); // left, $FD
        m.cpu_write(0xC000, 2); // left, $FE
        m.cpu_write(0xD000, 3); // right, $FD
        m.cpu_write(0xE000, 4); // right, $FE
    }

    #[test]
    fn mmc2_latches_switch_after_the_fetch() {
        let mut m = board(9);
        let ciram = [0u8; 0x800];
        set_banks(&mut m);
        // Power-up state: $FE banks.
        assert_eq!(m.ppu_read(0x0000, Fetch::Bg, &ciram), 2);
        assert_eq!(m.ppu_read(0x1000, Fetch::Bg, &ciram), 4);
        // Left latch: only the exact address triggers on MMC2.
        m.ppu_read(0x0FD9, Fetch::Bg, &ciram);
        assert_eq!(m.ppu_read(0x0000, Fetch::Bg, &ciram), 2);
        // The triggering read still uses the old bank.
        m.ppu_read(0x0FD8, Fetch::Bg, &ciram);
        assert_eq!(m.ppu_read(0x0000, Fetch::Bg, &ciram), 1);
        m.ppu_read(0x0FE8, Fetch::Bg, &ciram);
        assert_eq!(m.ppu_read(0x0000, Fetch::Bg, &ciram), 2);
        // Right latch: the whole row.
        m.ppu_read(0x1FDF, Fetch::Sprite, &ciram);
        assert_eq!(m.ppu_read(0x1000, Fetch::Bg, &ciram), 3);
        m.ppu_read(0x1FEC, Fetch::Sprite, &ciram);
        assert_eq!(m.ppu_read(0x1000, Fetch::Bg, &ciram), 4);
        m.ppu_read(0x1FF0, Fetch::Sprite, &ciram);
        assert_eq!(m.ppu_read(0x1000, Fetch::Bg, &ciram), 4);
    }

    #[test]
    fn mmc4_left_latch_takes_the_row() {
        let mut m = board(10);
        let ciram = [0u8; 0x800];
        set_banks(&mut m);
        m.ppu_read(0x0FDC, Fetch::Bg, &ciram);
        assert_eq!(m.ppu_read(0x0000, Fetch::Bg, &ciram), 1);
    }

    #[test]
    fn mmc2_mirroring_and_save_load() {
        let mut m = board(9);
        let ciram = [0u8; 0x800];
        set_banks(&mut m);
        m.cpu_write(0xF000, 1);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        m.cpu_write(0xA000, 7);
        m.ppu_read(0x0FD8, Fetch::Bg, &ciram);
        let mut w = Writer::new();
        m.save(&mut w);
        let mut n = board(9);
        n.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(n.cpu_peek(0x8000), Some(7));
        assert_eq!(n.ppu_read(0x0000, Fetch::Bg, &ciram), 1);
        assert_eq!(n.ppu_read(0x1000, Fetch::Bg, &ciram), 4);
        assert_eq!(n.b.mirroring, Mirroring::Horizontal);
    }
}
