//! Cartridge boards. `Board` holds the memories and the bank windows
//! most boards share; each mapper adds its registers on top.

use super::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

mod discrete;
mod konami;
mod misc;
mod mmc1;
mod mmc2;
mod mmc3;
mod mmc5;
mod namco;
mod sunsoft;

/// What the PPU is fetching — some boards switch banks on it (MMC5's
/// 8x16 sprites and ExRAM attributes) or watch for it (MMC2 latches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fetch {
    /// Nametable byte of the background.
    Name,
    /// Attribute byte of the background.
    Attr,
    /// Background pattern byte.
    Bg,
    /// Sprite pattern byte.
    Sprite,
    /// A CPU access through PPUDATA, or a dummy fetch.
    Other,
}

pub trait Mapper: Send {
    /// CPU read of 0x4020-0xFFFF; `None` leaves the open bus.
    fn cpu_read(&mut self, addr: u16) -> Option<u8>;
    /// Side-effect-free read for debug views.
    fn cpu_peek(&self, addr: u16) -> Option<u8>;
    fn cpu_write(&mut self, addr: u16, v: u8);
    /// PPU read of 0x0000-0x3EFF (pattern and nametables).
    fn ppu_read(&mut self, addr: u16, kind: Fetch, ciram: &[u8; 0x800]) -> u8;
    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]);
    /// The PPU drove `addr` onto its address bus (every fetch, and
    /// PPUADDR / PPUDATA updates): A12 watchers count here.
    fn ppu_addr(&mut self, _addr: u16) {}
    /// One CPU (M2) cycle has passed.
    fn cpu_clock(&mut self) {}
    /// Scanline start, with rendering on or off — for boards that
    /// detect the frame the way MMC5 does.
    fn scanline(&mut self, _line: i32, _rendering: bool) {}
    fn irq(&self) -> bool {
        false
    }
    /// Expansion audio output for this CPU cycle, in the APU's 0..1
    /// mixer scale.
    fn audio(&mut self) -> f32 {
        0.0
    }
    fn reset(&mut self) {}
    /// Battery-backed memory, if the cartridge has a battery.
    fn battery(&self) -> Option<Vec<u8>>;
    fn set_battery(&mut self, data: &[u8]);
    fn save(&self, w: &mut Writer);
    fn load(&mut self, r: &mut Reader) -> Result<()>;
    /// Short description for debug reports.
    fn describe(&self) -> String;
}

/// Memories and bank windows. PRG is mapped in four 8 KiB slots at
/// 0x8000, CHR in eight 1 KiB slots; banks index from the start, or
/// from the end when negative.
#[derive(Clone)]
pub struct Board {
    pub prg: Vec<u8>,
    pub chr: Vec<u8>,
    pub chr_ram: bool,
    pub wram: Vec<u8>,
    pub battery: bool,
    pub mirroring: Mirroring,
    /// The extra 2 KiB of four-screen boards.
    pub vram: Vec<u8>,
    pub prg_map: [usize; 4],
    pub chr_map: [usize; 8],
    pub wram_on: bool,
    pub wram_writable: bool,
    pub submapper: u8,
}

impl Board {
    pub fn new(c: &Cart) -> Self {
        let mut b = Self {
            prg: c.prg.clone(),
            chr: c.chr.clone(),
            chr_ram: c.chr_ram,
            wram: vec![0; c.prg_ram],
            battery: c.battery,
            mirroring: c.mirroring,
            vram: vec![0; 0x800],
            prg_map: [0; 4],
            chr_map: [0; 8],
            wram_on: true,
            wram_writable: true,
            submapper: c.submapper,
        };
        if let Some(t) = &c.trainer {
            if b.wram.len() >= 0x2000 {
                b.wram[0x1000..0x1200].copy_from_slice(t);
            }
        }
        b.set_prg(0, 32, 0);
        b.set_chr(0, 8, 0);
        // Many boards boot with the last 16 KiB fixed at 0xC000.
        if b.prg.len() < 0x8000 {
            b.set_prg(0, 16, 0);
            b.set_prg(2, 16, 0);
        }
        b
    }

    fn bank(len: usize, size: usize, bank: i32) -> usize {
        let count = (len / size).max(1) as i32;
        let n = bank.rem_euclid(count) as usize;
        n * size
    }

    /// Map `kb` KiB of PRG (8, 16 or 32) at 8 KiB slot `slot`.
    pub fn set_prg(&mut self, slot: usize, kb: usize, bank: i32) {
        let size = kb * 1024;
        let base = Self::bank(self.prg.len(), size, bank);
        for i in 0..kb / 8 {
            if slot + i < 4 {
                self.prg_map[slot + i] = (base + i * 0x2000) % self.prg.len().max(1);
            }
        }
    }

    /// Map `kb` KiB of CHR (1, 2, 4 or 8) at 1 KiB slot `slot`.
    pub fn set_chr(&mut self, slot: usize, kb: usize, bank: i32) {
        let size = kb * 1024;
        let base = Self::bank(self.chr.len(), size, bank);
        for i in 0..kb {
            if slot + i < 8 {
                self.chr_map[slot + i] = (base + i * 0x400) % self.chr.len().max(1);
            }
        }
    }

    #[inline]
    pub fn read_prg(&self, addr: u16) -> u8 {
        let slot = ((addr - 0x8000) >> 13) as usize;
        self.prg[self.prg_map[slot] + (addr as usize & 0x1FFF)]
    }

    pub fn read_wram(&self, addr: u16) -> Option<u8> {
        if !self.wram_on || self.wram.is_empty() {
            return None;
        }
        Some(self.wram[(addr as usize - 0x6000) % self.wram.len()])
    }

    pub fn write_wram(&mut self, addr: u16, v: u8) {
        if self.wram_on && self.wram_writable && !self.wram.is_empty() {
            let n = self.wram.len();
            self.wram[(addr as usize - 0x6000) % n] = v;
        }
    }

    #[inline]
    pub fn read_chr(&self, addr: u16) -> u8 {
        let slot = (addr >> 10) as usize & 7;
        self.chr[self.chr_map[slot] + (addr as usize & 0x3FF)]
    }

    pub fn write_chr(&mut self, addr: u16, v: u8) {
        if self.chr_ram {
            let slot = (addr >> 10) as usize & 7;
            let i = self.chr_map[slot] + (addr as usize & 0x3FF);
            self.chr[i] = v;
        }
    }

    /// Nametable 0-3 for `addr`, under the current mirroring.
    pub fn table(&self, addr: u16) -> usize {
        let t = ((addr >> 10) & 3) as usize;
        match self.mirroring {
            Mirroring::Horizontal => t >> 1,
            Mirroring::Vertical => t & 1,
            Mirroring::SingleA => 0,
            Mirroring::SingleB => 1,
            Mirroring::FourScreen => t,
        }
    }

    pub fn read_nt(&self, addr: u16, ciram: &[u8; 0x800]) -> u8 {
        let t = self.table(addr);
        let o = addr as usize & 0x3FF;
        if t < 2 { ciram[t * 0x400 + o] } else { self.vram[(t - 2) * 0x400 + o] }
    }

    pub fn write_nt(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        let t = self.table(addr);
        let o = addr as usize & 0x3FF;
        if t < 2 {
            ciram[t * 0x400 + o] = v;
        } else {
            self.vram[(t - 2) * 0x400 + o] = v;
        }
    }

    /// The usual PPU side: CHR below 0x2000, nametables above.
    pub fn ppu_read(&self, addr: u16, ciram: &[u8; 0x800]) -> u8 {
        if addr < 0x2000 { self.read_chr(addr) } else { self.read_nt(addr, ciram) }
    }

    pub fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        if addr < 0x2000 {
            self.write_chr(addr, v);
        } else {
            self.write_nt(addr, v, ciram);
        }
    }

    pub fn battery(&self) -> Option<Vec<u8>> {
        (self.battery && !self.wram.is_empty()).then(|| self.wram.clone())
    }

    pub fn set_battery(&mut self, data: &[u8]) {
        let n = data.len().min(self.wram.len());
        self.wram[..n].copy_from_slice(&data[..n]);
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.wram);
        w.bytes(if self.chr_ram { &self.chr } else { &[] });
        w.bytes(&self.vram);
        w.u8(mirror_code(self.mirroring));
        for &m in &self.prg_map {
            w.u32(m as u32);
        }
        for &m in &self.chr_map {
            w.u32(m as u32);
        }
        w.bool(self.wram_on);
        w.bool(self.wram_writable);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.wram)?;
        let chr = r.bytes()?;
        if self.chr_ram {
            if chr.len() != self.chr.len() {
                return Err("savestate size mismatch".into());
            }
            self.chr = chr;
        }
        r.bytes_into(&mut self.vram)?;
        self.mirroring = mirror_from(r.u8()?);
        for m in self.prg_map.iter_mut() {
            *m = (r.u32()? as usize).min(self.prg.len().saturating_sub(0x2000));
        }
        for m in self.chr_map.iter_mut() {
            *m = (r.u32()? as usize).min(self.chr.len().saturating_sub(0x400));
        }
        self.wram_on = r.bool()?;
        self.wram_writable = r.bool()?;
        Ok(())
    }
}

pub fn mirror_code(m: Mirroring) -> u8 {
    match m {
        Mirroring::Horizontal => 0,
        Mirroring::Vertical => 1,
        Mirroring::SingleA => 2,
        Mirroring::SingleB => 3,
        Mirroring::FourScreen => 4,
    }
}

pub fn mirror_from(v: u8) -> Mirroring {
    match v {
        1 => Mirroring::Vertical,
        2 => Mirroring::SingleA,
        3 => Mirroring::SingleB,
        4 => Mirroring::FourScreen,
        _ => Mirroring::Horizontal,
    }
}

/// Generates the trait items every `Board`-based mapper delegates.
macro_rules! board_common {
    () => {
        fn battery(&self) -> Option<Vec<u8>> {
            self.b.battery()
        }
        fn set_battery(&mut self, data: &[u8]) {
            self.b.set_battery(data)
        }
    };
}
pub(crate) use board_common;

/// Build the board for a cartridge.
pub fn create(c: &Cart) -> Result<Box<dyn Mapper>> {
    let id = c.mapper;
    if let Some(m) = discrete::create(id, c) {
        return Ok(m);
    }
    let m: Box<dyn Mapper> = match id {
        1 | 155 => Box::new(mmc1::Mmc1::new(c)),
        4 | 118 | 119 | 206 | 76 | 88 | 95 | 154 | 64 | 158 => Box::new(mmc3::Mmc3::new(c)),
        5 => mmc5::Mmc5::new(c),
        9 | 10 => mmc2::Mmc2::new(c),
        21 | 22 | 23 | 25 | 24 | 26 | 73 | 75 | 85 => konami::create(c),
        19 | 210 => namco::Namco163::new(c),
        67 | 68 | 69 => sunsoft::create(c),
        _ => match misc::create(id, c) {
            Some(m) => m,
            None => return Err(format!("mapper {id} is not supported yet")),
        },
    };
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_banks_count_from_the_end() {
        let mut img = super::super::cart::image(2, 8, 1, 0);
        for b in 0..8 {
            img[16 + b * 0x4000] = b as u8;
        }
        let c = Cart::parse(&img, "x.nes").unwrap();
        let mut b = Board::new(&c);
        b.set_prg(2, 16, -1);
        assert_eq!(b.read_prg(0xC000), 7);
        b.set_prg(0, 16, 9); // wraps: 9 mod 8
        assert_eq!(b.read_prg(0x8000), 1);
    }
}
