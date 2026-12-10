//! Game Pak backup memory: SRAM/FRAM (32 KiB, 8-bit bus), Flash (64 or
//! 128 KiB, command driven) and serial EEPROM (512 bytes or 8 KiB, bit
//! by bit through DMA3). Behaviour from GBATEK's "GBA Cart Backup"
//! chapters.

use aruan_snap::{Reader, Writer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    None,
    Sram,
    Flash64,
    Flash128,
    /// EEPROM with its address width (6 bits: 512 bytes, 14: 8 KiB);
    /// None until the first DMA tells.
    Eeprom(Option<u8>),
}

impl Kind {
    pub fn size(self) -> usize {
        match self {
            Kind::None => 0,
            Kind::Sram => 0x8000,
            Kind::Flash64 => 0x10000,
            Kind::Flash128 => 0x20000,
            Kind::Eeprom(Some(6)) => 0x200,
            Kind::Eeprom(_) => 0x2000,
        }
    }
}

/// Flash command state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fl {
    Ready,
    Unlock1,
    Unlock2,
    /// After 80h: waiting for the second unlock pair and the erase
    /// command.
    Erase,
    Erase1,
    Erase2,
    Write,
    Bank,
}

/// EEPROM serial state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ee {
    Idle,
    /// Collecting a request (command bits, address, data, stop bit).
    Request,
    /// Shifting out 4 dummy bits + 64 data bits.
    Read,
}

pub struct Backup {
    pub kind: Kind,
    pub mem: Vec<u8>,
    /// Changed since `take_dirty`.
    pub dirty: bool,
    fl: Fl,
    id_mode: bool,
    bank: usize,
    ee: Ee,
    bits: u128,
    nbits: u32,
    out: u64,
    out_left: u32,
}

/// Flash chip IDs (manufacturer, device) from GBATEK's table: SST 64K,
/// Sanyo 128K.
const FLASH64_ID: (u8, u8) = (0xBF, 0xD4);
const FLASH128_ID: (u8, u8) = (0x62, 0x13);

impl Backup {
    pub fn new(kind: Kind) -> Backup {
        Backup {
            kind,
            mem: vec![0xFF; kind.size()],
            dirty: false,
            fl: Fl::Ready,
            id_mode: false,
            bank: 0,
            ee: Ee::Idle,
            bits: 0,
            nbits: 0,
            out: 0,
            out_left: 0,
        }
    }

    /// Replace the contents (a save file). A Flash/SRAM file of another
    /// size is taken as far as it goes; an EEPROM file decides the size.
    pub fn set(&mut self, data: &[u8]) {
        if let Kind::Eeprom(_) = self.kind {
            let bits = if data.len() <= 0x200 { 6 } else { 14 };
            self.kind = Kind::Eeprom(Some(bits));
            self.mem = vec![0xFF; self.kind.size()];
        }
        let n = data.len().min(self.mem.len());
        self.mem[..n].copy_from_slice(&data[..n]);
    }

    /// 8-bit read in the SRAM area (0E000000h, mirrored).
    pub fn read8(&self, addr: u32) -> u8 {
        match self.kind {
            Kind::Sram => self.mem[(addr & 0x7FFF) as usize],
            Kind::Flash64 | Kind::Flash128 => {
                let a = (addr & 0xFFFF) as usize;
                if self.id_mode && a < 2 {
                    let id = if self.kind == Kind::Flash64 { FLASH64_ID } else { FLASH128_ID };
                    return if a == 0 { id.0 } else { id.1 };
                }
                self.mem[(self.bank << 16 | a) % self.mem.len()]
            }
            _ => 0xFF,
        }
    }

    /// 8-bit write in the SRAM area.
    pub fn write8(&mut self, addr: u32, v: u8) {
        match self.kind {
            Kind::Sram => {
                self.mem[(addr & 0x7FFF) as usize] = v;
                self.dirty = true;
            }
            Kind::Flash64 | Kind::Flash128 => self.flash_write(addr & 0xFFFF, v),
            _ => {}
        }
    }

    fn flash_write(&mut self, a: u32, v: u8) {
        self.fl = match (self.fl, a, v) {
            (Fl::Write, _, _) => {
                let i = (self.bank << 16 | a as usize) % self.mem.len();
                // Programming only clears bits of an erased cell.
                self.mem[i] &= v;
                self.dirty = true;
                Fl::Ready
            }
            (Fl::Bank, 0, _) => {
                if self.kind == Kind::Flash128 {
                    self.bank = (v & 1) as usize;
                }
                Fl::Ready
            }
            (Fl::Ready, 0x5555, 0xAA) => Fl::Unlock1,
            (Fl::Unlock1, 0x2AAA, 0x55) => Fl::Unlock2,
            (Fl::Erase, 0x5555, 0xAA) => Fl::Erase1,
            (Fl::Erase1, 0x2AAA, 0x55) => Fl::Erase2,
            (Fl::Erase2, 0x5555, 0x10) => {
                self.mem.fill(0xFF);
                self.dirty = true;
                Fl::Ready
            }
            (Fl::Erase2, _, 0x30) => {
                let base = (self.bank << 16 | (a & 0xF000) as usize) % self.mem.len();
                self.mem[base..base + 0x1000].fill(0xFF);
                self.dirty = true;
                Fl::Ready
            }
            (Fl::Unlock2, 0x5555, c) => match c {
                0x90 => {
                    self.id_mode = true;
                    Fl::Ready
                }
                0xF0 => {
                    self.id_mode = false;
                    Fl::Ready
                }
                0x80 => Fl::Erase,
                0xA0 => Fl::Write,
                0xB0 => Fl::Bank,
                _ => Fl::Ready,
            },
            // A lone F0h ends ID mode / resets the chip.
            (_, _, 0xF0) => {
                self.id_mode = false;
                Fl::Ready
            }
            _ => Fl::Ready,
        };
    }

    /// EEPROM: the bus learns the size from the first DMA's length
    /// (a read request is 9 or 17 bits, a write request 73 or 81).
    pub fn eeprom_dma(&mut self, units: u32) {
        if let Kind::Eeprom(None) = self.kind {
            let bits = match units {
                9 | 73 => 6,
                17 | 81 => 14,
                _ => return,
            };
            self.kind = Kind::Eeprom(Some(bits));
            self.mem = vec![0xFF; self.kind.size()];
        }
    }

    fn ee_addr_bits(&self) -> u32 {
        match self.kind {
            Kind::Eeprom(Some(b)) => b as u32,
            _ => 14,
        }
    }

    /// EEPROM serial read (bit 0 of a 16-bit read).
    pub fn eeprom_read(&mut self) -> u16 {
        if self.ee == Ee::Read {
            self.out_left -= 1;
            let bit = if self.out_left >= 64 { 0 } else { (self.out >> self.out_left) & 1 };
            if self.out_left == 0 {
                self.ee = Ee::Idle;
            }
            return bit as u16;
        }
        // Idle / done writing: ready.
        1
    }

    /// EEPROM serial write (bit 0 of a 16-bit write).
    pub fn eeprom_write(&mut self, v: u16) {
        if self.ee == Ee::Read {
            // A new request aborts an unread result.
            self.ee = Ee::Idle;
        }
        if self.ee == Ee::Idle {
            self.ee = Ee::Request;
            self.bits = 0;
            self.nbits = 0;
        }
        self.bits = self.bits << 1 | (v & 1) as u128;
        self.nbits += 1;
        let ab = self.ee_addr_bits();
        if self.nbits == 2 + ab + 1 && cmd_at(self.bits, self.nbits, 2) == 0b11 {
            // Read request complete (the trailing 0 bit included).
            let addr = ((self.bits >> 1) as u32 & ((1 << ab) - 1)) as usize;
            let base = (addr * 8) % self.mem.len().max(8);
            let mut q = 0u64;
            for i in 0..8 {
                q = q << 8 | *self.mem.get(base + i).unwrap_or(&0xFF) as u64;
            }
            self.out = q;
            self.out_left = 68;
            self.ee = Ee::Read;
        } else if self.nbits == 2 + ab + 64 + 1 && cmd_at(self.bits, self.nbits, 2) == 0b10 {
            let data = (self.bits >> 1) as u64;
            let addr = ((self.bits >> 65) as u32 & ((1 << ab) - 1)) as usize;
            let base = (addr * 8) % self.mem.len().max(8);
            for i in 0..8 {
                if let Some(b) = self.mem.get_mut(base + i) {
                    *b = (data >> (56 - 8 * i)) as u8;
                }
            }
            self.dirty = true;
            self.ee = Ee::Idle;
        } else if self.nbits > 2 + ab + 64 + 1 {
            // Garbage: start over.
            self.ee = Ee::Idle;
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(match self.kind {
            Kind::None => 0,
            Kind::Sram => 1,
            Kind::Flash64 => 2,
            Kind::Flash128 => 3,
            Kind::Eeprom(None) => 4,
            Kind::Eeprom(Some(6)) => 5,
            Kind::Eeprom(Some(_)) => 6,
        });
        w.bytes(&self.mem);
        w.u8(self.fl as u8);
        w.bool(self.id_mode);
        w.u8(self.bank as u8);
        w.u8(self.ee as u8);
        w.u64(self.bits as u64);
        w.u64((self.bits >> 64) as u64);
        w.u32(self.nbits);
        w.u64(self.out);
        w.u32(self.out_left);
    }

    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        self.kind = match r.u8()? {
            0 => Kind::None,
            1 => Kind::Sram,
            2 => Kind::Flash64,
            3 => Kind::Flash128,
            4 => Kind::Eeprom(None),
            5 => Kind::Eeprom(Some(6)),
            _ => Kind::Eeprom(Some(14)),
        };
        self.mem = r.bytes()?;
        self.fl = match r.u8()? {
            1 => Fl::Unlock1,
            2 => Fl::Unlock2,
            3 => Fl::Erase,
            4 => Fl::Erase1,
            5 => Fl::Erase2,
            6 => Fl::Write,
            7 => Fl::Bank,
            _ => Fl::Ready,
        };
        self.id_mode = r.bool()?;
        self.bank = r.u8()? as usize;
        self.ee = match r.u8()? {
            1 => Ee::Request,
            2 => Ee::Read,
            _ => Ee::Idle,
        };
        let lo = r.u64()? as u128;
        let hi = r.u64()? as u128;
        self.bits = hi << 64 | lo;
        self.nbits = r.u32()?;
        self.out = r.u64()?;
        self.out_left = r.u32()?;
        Ok(())
    }
}

/// The first `n` bits received of a `count`-bit stream (oldest first).
fn cmd_at(bits: u128, count: u32, n: u32) -> u32 {
    (bits >> (count - n)) as u32 & ((1 << n) - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send(b: &mut Backup, v: u64, n: u32) {
        for i in (0..n).rev() {
            b.eeprom_write(((v >> i) & 1) as u16);
        }
    }

    #[test]
    fn eeprom_write_then_read_8k() {
        let mut b = Backup::new(Kind::Eeprom(None));
        b.eeprom_dma(81);
        assert_eq!(b.kind, Kind::Eeprom(Some(14)));
        // Write request: 10, address 5 (14 bits), data, stop bit.
        send(&mut b, 0b10, 2);
        send(&mut b, 5, 14);
        send(&mut b, 0x0123_4567_89AB_CDEF, 64);
        send(&mut b, 0, 1);
        assert_eq!(&b.mem[40..48], &[0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]);
        assert_eq!(b.eeprom_read(), 1, "ready");
        send(&mut b, 0b11, 2);
        send(&mut b, 5, 14);
        send(&mut b, 0, 1);
        let mut v = 0u64;
        for i in 0..68 {
            let bit = b.eeprom_read() as u64;
            if i < 4 {
                assert_eq!(bit, 0);
            } else {
                v = v << 1 | bit;
            }
        }
        assert_eq!(v, 0x0123_4567_89AB_CDEF);
    }

    #[test]
    fn eeprom_512_uses_6_address_bits() {
        let mut b = Backup::new(Kind::Eeprom(None));
        b.eeprom_dma(9);
        assert_eq!(b.mem.len(), 0x200);
        send(&mut b, 0b10, 2);
        send(&mut b, 63, 6);
        send(&mut b, u64::MAX - 1, 64);
        send(&mut b, 0, 1);
        assert_eq!(b.mem[0x1FF], 0xFE);
    }

    fn cmd(b: &mut Backup, c: u8) {
        b.write8(0x0E00_5555, 0xAA);
        b.write8(0x0E00_2AAA, 0x55);
        b.write8(0x0E00_5555, c);
    }

    #[test]
    fn flash_id_erase_write_bank() {
        let mut b = Backup::new(Kind::Flash128);
        cmd(&mut b, 0x90);
        assert_eq!((b.read8(0x0E00_0000), b.read8(0x0E00_0001)), FLASH128_ID);
        cmd(&mut b, 0xF0);
        assert_eq!(b.read8(0x0E00_0000), 0xFF);
        cmd(&mut b, 0xA0);
        b.write8(0x0E00_1234, 0x5A);
        assert_eq!(b.read8(0x0E00_1234), 0x5A);
        // Bank 1 is a different 64K.
        cmd(&mut b, 0xB0);
        b.write8(0x0E00_0000, 1);
        assert_eq!(b.read8(0x0E00_1234), 0xFF);
        cmd(&mut b, 0xB0);
        b.write8(0x0E00_0000, 0);
        // Sector erase.
        cmd(&mut b, 0x80);
        b.write8(0x0E00_5555, 0xAA);
        b.write8(0x0E00_2AAA, 0x55);
        b.write8(0x0E00_1000, 0x30);
        assert_eq!(b.read8(0x0E00_1234), 0xFF);
    }

    #[test]
    fn sram_is_byte_wide() {
        let mut b = Backup::new(Kind::Sram);
        b.write8(0x0E00_8001, 7);
        assert_eq!(b.read8(0x0E00_0001), 7, "32K mirrors");
    }
}
