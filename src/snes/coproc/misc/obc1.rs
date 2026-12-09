//! OBC1 (Metal Combat): an OAM-shaped window over the 8 KiB SRAM at
//! $6000-$7FFF in banks 00-3F/80-BF. $7FF5 bit 0 picks the 220h-byte
//! table at $7C00 (0) or $7800 (1), $7FF6 the OBJ index; $7FF0-$7FF3
//! reach the OBJ's four bytes, $7FF4 its 2-bit field in the high table.

use super::super::{CartMem, Coprocessor};
use aruan_snap::{Reader, Result, Writer};

const SIZE: usize = 0x2000;

pub struct Obc1 {
    /// Used when the header declares no (or too little) SRAM.
    own: Vec<u8>,
}

impl Obc1 {
    pub fn new() -> Obc1 {
        Obc1 { own: vec![0; SIZE] }
    }

    fn ram<'a>(&'a mut self, mem: &'a mut CartMem) -> &'a mut [u8] {
        if mem.sram.len() >= SIZE {
            &mut mem.sram[..SIZE]
        } else {
            &mut self.own
        }
    }
}

fn window(addr: u32) -> Option<usize> {
    let bank = (addr >> 16) as u8 & 0x7F;
    let a = addr as u16;
    (bank < 0x40 && (0x6000..0x8000).contains(&a)).then(|| a as usize - 0x6000)
}

/// Base of the OBJ table and the current index.
fn slot(ram: &[u8]) -> (usize, usize) {
    let base = if ram[0x1FF5] & 1 != 0 { 0x1800 } else { 0x1C00 };
    (base, (ram[0x1FF6] & 0x7F) as usize)
}

impl Coprocessor for Obc1 {
    fn read(&mut self, addr: u32, mem: &mut CartMem) -> Option<u8> {
        let o = window(addr)?;
        let ram = self.ram(mem);
        let (base, i) = slot(ram);
        Some(match o {
            0x1FF0..=0x1FF3 => ram[base + i * 4 + (o & 3)],
            0x1FF4 => ram[base + 0x200 + i / 4],
            _ => ram[o],
        })
    }

    fn write(&mut self, addr: u32, v: u8, mem: &mut CartMem) -> bool {
        let Some(o) = window(addr) else {
            return false;
        };
        let ram = self.ram(mem);
        let (base, i) = slot(ram);
        match o {
            0x1FF0..=0x1FF3 => ram[base + i * 4 + (o & 3)] = v,
            0x1FF4 => {
                let at = base + 0x200 + i / 4;
                let sh = (i & 3) * 2;
                ram[at] = (ram[at] & !(3 << sh)) | (v & 3) << sh;
            }
            _ => ram[o] = v,
        }
        true
    }

    fn catch_up(&mut self, _master: u64, _mem: &mut CartMem) {}

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.own);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.own)
    }

    fn describe(&self) -> String {
        "OBC1".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oam_window() {
        let mut o = Obc1::new();
        let mut sram = vec![0u8; SIZE];
        let mut mem = CartMem {
            rom: &[],
            sram: &mut sram,
        };
        // Table at $7C00, OBJ 5.
        o.write(0x7FF5, 0, &mut mem);
        o.write(0x7FF6, 5, &mut mem);
        for (k, v) in [0x11, 0x22, 0x33, 0x44].into_iter().enumerate() {
            assert!(o.write(0x7FF0 + k as u32, v, &mut mem));
        }
        o.write(0x7FF4, 0x02, &mut mem);
        // OBJ 6 shares the high-table byte; its field is bits 4-5.
        o.write(0x7FF6, 6, &mut mem);
        o.write(0x7FF4, 0x03, &mut mem);
        assert_eq!(o.read(0x807FF1, &mut mem), Some(0));
        o.write(0x7FF6, 5, &mut mem);
        assert_eq!(o.read(0x7FF2, &mut mem), Some(0x33));
        assert_eq!(o.read(0x7FF4, &mut mem), Some(0x02 << 2 | 0x03 << 4));
        assert_eq!(&mem.sram[0x1C14..0x1C18], &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(mem.sram[0x1E01], 0x38);
        // Plain SRAM elsewhere, and the $7800 table.
        assert!(o.write(0x6123, 0x5A, &mut mem));
        assert_eq!(o.read(0x3F6123, &mut mem), Some(0x5A));
        o.write(0x7FF5, 1, &mut mem);
        o.write(0x7FF0, 0x77, &mut mem);
        assert_eq!(mem.sram[0x1814], 0x77);
        assert_eq!(o.read(0x406000, &mut mem), None);
    }

    #[test]
    fn save_and_load() {
        let mut o = Obc1::new();
        let mut sram = vec![];
        let mut mem = CartMem {
            rom: &[],
            sram: &mut sram,
        };
        o.write(0x6000, 9, &mut mem);
        let mut w = Writer::new();
        o.save(&mut w);
        let mut p = Obc1::new();
        p.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(p.read(0x6000, &mut mem), Some(9));
    }
}
