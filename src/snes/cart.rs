//! SNES cartridges: header detection (LoROM / HiROM / ExHiROM), the
//! memory map they imply, battery RAM, and coprocessor identification.

use std::io::Read;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Map {
    LoRom,
    HiRom,
    ExHiRom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chip {
    None,
    Dsp,
    SuperFx,
    Obc1,
    Sa1,
    Sdd1,
    Srtc,
    Spc7110,
    St01x,
    Cx4,
    Other(u8),
}

#[derive(Clone, Debug)]
pub struct Cart {
    pub rom: Vec<u8>,
    pub map: Map,
    pub title: String,
    /// Battery / work RAM on the cartridge (bytes; 0 = none).
    pub sram: usize,
    pub battery: bool,
    pub pal: bool,
    pub fast_rom: bool,
    pub chip: Chip,
}

/// Where the 32-byte header (title at +0) sits for each map.
fn header_at(map: Map) -> usize {
    match map {
        Map::LoRom => 0x7FC0,
        Map::HiRom => 0xFFC0,
        Map::ExHiRom => 0x40FFC0,
    }
}

/// How much a header at `base` looks like the real one.
fn score(rom: &[u8], map: Map) -> i32 {
    let base = header_at(map);
    if rom.len() < base + 0x40 {
        return i32::MIN;
    }
    let h = &rom[base..base + 0x40];
    let mut s = 0;
    let mode = h[0x15];
    let mode_ok = match map {
        Map::LoRom => mode & 0x0F == 0x00 || mode & 0x0F == 0x02 || mode & 0x0F == 0x03,
        Map::HiRom => mode & 0x0F == 0x01 || mode & 0x0F == 0x0A,
        Map::ExHiRom => mode & 0x0F == 0x05,
    };
    if mode_ok && mode & 0xE0 == 0x20 {
        s += 4;
    }
    let sum = u16::from_le_bytes([h[0x1E], h[0x1F]]);
    let cpl = u16::from_le_bytes([h[0x1C], h[0x1D]]);
    if sum ^ cpl == 0xFFFF {
        s += 4;
    }
    let reset = u16::from_le_bytes([h[0x3C], h[0x3D]]);
    if reset >= 0x8000 {
        s += 2;
        // The first instruction: SEI / CLC / XCE / SEP / REP / JMP / JML / STZ / LDA are typical.
        let first = match map {
            Map::LoRom => rom.get((reset & 0x7FFF) as usize).copied(),
            Map::HiRom => rom.get(reset as usize).copied(),
            Map::ExHiRom => rom.get(0x400000 + reset as usize).copied(),
        };
        if matches!(first, Some(0x78 | 0x18 | 0xFB | 0xE2 | 0xC2 | 0x4C | 0x5C | 0x9C | 0xA9 | 0x20 | 0x22 | 0xAD | 0x8D | 0xA2 | 0x9A)) {
            s += 3;
        }
    } else {
        s -= 4;
    }
    if (0x07..=0x0D).contains(&h[0x17]) {
        s += 1;
    }
    if h[0x18] <= 0x08 {
        s += 1;
    }
    let printable = h[..21].iter().filter(|&&c| (0x20..0x7F).contains(&c)).count();
    if printable >= 18 {
        s += 2;
    }
    s
}

/// The cartridge's coprocessor from the header's cart-type byte.
fn chip_of(kind: u8, h: &[u8]) -> Chip {
    if kind < 0x03 {
        return Chip::None;
    }
    match kind >> 4 {
        0x0 => Chip::Dsp,
        0x1 => Chip::SuperFx,
        0x2 => Chip::Obc1,
        0x3 => Chip::Sa1,
        0x4 => Chip::Sdd1,
        0x5 => Chip::Srtc,
        // Custom chips: the expansion header's sub-type byte says which.
        0xF => match h.get(0x0F).copied().unwrap_or(0) {
            0x00 => Chip::Spc7110,
            0x01 => Chip::St01x,
            0x10 => Chip::Cx4,
            // 0x02 = ST018 (an ARM board) and anything unknown.
            other => Chip::Other(other),
        },
        _ => Chip::Other(kind),
    }
}

impl Cart {
    pub fn parse(data: &[u8], name: &str) -> Result<Cart, String> {
        // A 512-byte copier header in front of the image.
        let rom: Vec<u8> = if data.len() % 1024 == 512 { data[512..].to_vec() } else { data.to_vec() };
        if rom.len() < 0x8000 {
            return Err("image too small for a SNES cartridge".into());
        }
        let map = [Map::LoRom, Map::HiRom, Map::ExHiRom]
            .into_iter()
            .max_by_key(|&m| score(&rom, m))
            .unwrap();
        if score(&rom, map) == i32::MIN {
            return Err("no SNES header found".into());
        }
        let base = header_at(map);
        let h = &rom[base..base + 0x40];
        let title: String = h[..21].iter().map(|&c| if (0x20..0x7F).contains(&c) { c as char } else { ' ' }).collect();
        let kind = h[0x16];
        let ram = h[0x18];
        // The expansion header (16 bytes before) carries the custom
        // chip's sub-type for 0xFx types.
        let ext = &rom[base - 0x10..base];
        let chip = chip_of(kind, ext);
        let sram = if ram == 0 || ram > 0x0A { 0 } else { 1024usize << ram };
        let battery = matches!(kind & 0x0F, 0x02 | 0x05 | 0x06 | 0x09 | 0x0A);
        let region = h[0x19];
        // Header region codes 0x02-0x0C are PAL countries; a missing /
        // bogus code falls back to the dump name's region tag.
        let n = name.to_lowercase();
        let pal = match region {
            0x00 | 0x01 | 0x0D => false,
            0x02..=0x0C => true,
            _ => n.contains("(e)") || n.contains("(europe)"),
        };
        let fast_rom = h[0x15] & 0x10 != 0;
        Ok(Cart {
            rom,
            map,
            title: title.trim().to_string(),
            // Some carts with RAM leave the size byte at 0 for chips
            // with their own RAM; plain carts trust it.
            sram,
            battery: battery || sram > 0 && kind & 0x0F == 0x02,
            pal,
            fast_rom,
            chip,
        })
    }

    /// Load a `.sfc` / `.smc` file, or the first one inside a `.zip`.
    pub fn load(path: &Path) -> Result<Cart, String> {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.starts_with(b"PK") {
            let mut z = zip::ZipArchive::new(std::io::Cursor::new(&data)).map_err(|e| e.to_string())?;
            for i in 0..z.len() {
                let mut f = z.by_index(i).map_err(|e| e.to_string())?;
                let inner = f.name().map_err(|e| e.to_string())?.to_string();
                let l = inner.to_lowercase();
                if !(l.ends_with(".sfc") || l.ends_with(".smc") || l.ends_with(".swc") || l.ends_with(".fig")) {
                    continue;
                }
                let mut buf = Vec::new();
                f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
                return Cart::parse(&buf, &inner);
            }
            return Err("no SNES image in the archive".into());
        }
        Cart::parse(&data, &name)
    }

    /// Offset of `bank:addr` in the ROM, if ROM is mapped there
    /// (mirrored for sizes that aren't a power of two).
    pub fn rom_offset(&self, bank: u8, addr: u16) -> Option<usize> {
        let off = match self.map {
            Map::LoRom => {
                if bank & 0xFE == 0x7E {
                    return None;
                }
                let lo_bank = bank & 0x7F;
                if addr >= 0x8000 || ((0x40..0x70).contains(&lo_bank) && addr < 0x8000) {
                    ((lo_bank as usize) << 15) | (addr as usize & 0x7FFF)
                } else {
                    return None;
                }
            }
            Map::HiRom => {
                if bank & 0xFE == 0x7E {
                    return None;
                }
                if bank & 0x40 != 0 || addr >= 0x8000 {
                    (((bank & 0x3F) as usize) << 16) | addr as usize
                } else {
                    return None;
                }
            }
            Map::ExHiRom => {
                if bank & 0xFE == 0x7E {
                    return None;
                }
                let upper = bank & 0x80 == 0;
                if bank & 0x40 != 0 || addr >= 0x8000 {
                    (if upper { 0x40_0000 } else { 0 }) | (((bank & 0x3F) as usize) << 16) | addr as usize
                } else {
                    return None;
                }
            }
        };
        Some(mirror(off, self.rom.len()))
    }

    /// Offset of `bank:addr` in cartridge RAM, if mapped there.
    pub fn sram_offset(&self, bank: u8, addr: u16) -> Option<usize> {
        if self.sram == 0 {
            return None;
        }
        let off = match self.map {
            Map::LoRom => {
                let b = bank & 0x7F;
                if (0x70..0x7E).contains(&b) && addr < 0x8000 {
                    (((b - 0x70) as usize) << 15) | addr as usize
                } else {
                    return None;
                }
            }
            Map::HiRom | Map::ExHiRom => {
                let b = bank & 0x7F;
                if (0x20..0x40).contains(&b) && (0x6000..0x8000).contains(&addr) {
                    (((b - 0x20) as usize) << 13) | (addr as usize - 0x6000)
                } else {
                    return None;
                }
            }
        };
        Some(off % self.sram)
    }
}

/// Map an offset past the end of a non-power-of-two ROM back into it:
/// the image is the largest power of two below its size plus a
/// remainder that repeats to fill the next power of two.
pub fn mirror(off: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let mut off = off % len.next_power_of_two();
    let mut base = 0usize;
    let mut len = len;
    loop {
        if off < len {
            return base + off;
        }
        let p = 1usize << (usize::BITS - 1 - len.leading_zeros());
        if p == len {
            return base + (off % len);
        }
        // The power-of-two part is followed by the remainder.
        if off < p {
            return base + off;
        }
        off -= p;
        base += p;
        len -= p;
        let span = len.next_power_of_two();
        off %= span;
    }
}

#[cfg(test)]
pub(crate) fn test_image(map: Map, size: usize, kind: u8, ram: u8) -> Vec<u8> {
    let mut rom = vec![0u8; size];
    let base = header_at(map);
    rom[base..base + 21].copy_from_slice(b"TEST CART            ");
    rom[base + 0x15] = 0x20 | match map {
        Map::LoRom => 0x00,
        Map::HiRom => 0x01,
        Map::ExHiRom => 0x05,
    };
    rom[base + 0x16] = kind;
    rom[base + 0x17] = 0x09;
    rom[base + 0x18] = ram;
    rom[base + 0x19] = 0x01;
    rom[base + 0x1C..base + 0x1E].copy_from_slice(&0x0000u16.to_le_bytes());
    rom[base + 0x1E..base + 0x20].copy_from_slice(&0xFFFFu16.to_le_bytes());
    rom[base + 0x3C..base + 0x3E].copy_from_slice(&0x8000u16.to_le_bytes());
    let reset_off = match map {
        Map::LoRom => 0,
        Map::HiRom => 0x8000,
        Map::ExHiRom => 0x408000,
    };
    rom[reset_off] = 0x78; // SEI
    rom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_maps_and_fields() {
        let c = Cart::parse(&test_image(Map::LoRom, 0x10_0000, 0x02, 0x03), "x (U).sfc").unwrap();
        assert_eq!((c.map, c.sram, c.battery, c.chip), (Map::LoRom, 8 * 1024, true, Chip::None));
        assert_eq!(c.title, "TEST CART");
        let c = Cart::parse(&test_image(Map::HiRom, 0x20_0000, 0x00, 0x00), "x.sfc").unwrap();
        assert_eq!((c.map, c.sram), (Map::HiRom, 0));
        let c = Cart::parse(&test_image(Map::ExHiRom, 0x60_0000, 0x00, 0x00), "x.sfc").unwrap();
        assert_eq!(c.map, Map::ExHiRom);
        // A copier header in front is skipped.
        let mut img = vec![0u8; 512];
        img.extend(test_image(Map::LoRom, 0x8_0000, 0x00, 0x00));
        assert_eq!(Cart::parse(&img, "x.smc").unwrap().rom.len(), 0x8_0000);
        // Coprocessors are named.
        assert_eq!(Cart::parse(&test_image(Map::LoRom, 0x10_0000, 0x13, 0x05), "x.sfc").unwrap().chip, Chip::SuperFx);
        assert_eq!(Cart::parse(&test_image(Map::LoRom, 0x10_0000, 0x03, 0x00), "x.sfc").unwrap().chip, Chip::Dsp);
        // Custom chips by the expansion header's sub-type (16 bytes
        // before the header, offset 0x0F): ST010/ST011 used to be taken
        // for SPC7110.
        for (sub, chip) in [(0x00, Chip::Spc7110), (0x01, Chip::St01x), (0x10, Chip::Cx4), (0x02, Chip::Other(0x02))] {
            let mut img = test_image(Map::LoRom, 0x10_0000, 0xF5, 0x03);
            img[0x7FC0 - 0x10 + 0x0F] = sub;
            assert_eq!(Cart::parse(&img, "x.sfc").unwrap().chip, chip, "sub-type {sub:#x}");
        }
    }

    #[test]
    fn rom_and_sram_mapping() {
        let mut img = test_image(Map::LoRom, 0x10_0000, 0x02, 0x03);
        img[0x8000] = 0xAB; // LoROM bank 1, $8000
        let c = Cart::parse(&img, "x.sfc").unwrap();
        assert_eq!(c.rom_offset(0x01, 0x8000), Some(0x8000));
        assert_eq!(c.rom_offset(0x81, 0x8000), Some(0x8000));
        assert_eq!(c.rom_offset(0x01, 0x7FFF), None);
        assert_eq!(c.sram_offset(0x70, 0x0010), Some(0x10));
        assert_eq!(c.sram_offset(0x70, 0x2010), Some(0x10), "8 KiB mirrors");
        let c = Cart::parse(&test_image(Map::HiRom, 0x20_0000, 0x02, 0x03), "x.sfc").unwrap();
        assert_eq!(c.rom_offset(0xC1, 0x1234), Some(0x1_1234));
        assert_eq!(c.rom_offset(0x01, 0x9234), Some(0x1_9234));
        assert_eq!(c.sram_offset(0x20, 0x6000), Some(0));
        assert_eq!(c.sram_offset(0xA0, 0x7FFF), Some(0x1FFF));
    }

    /// Banks $FE/$FF are ROM; only $7E/$7F belong to WRAM. A mask that
    /// matched both pairs left Chrono Trigger's code at $FF:F9C4 unmapped
    /// (it hit a BRK and hung at boot).
    #[test]
    fn top_banks_are_rom() {
        let c = Cart::parse(&test_image(Map::HiRom, 0x40_0000, 0x00, 0x00), "x.sfc").unwrap();
        assert_eq!(c.rom_offset(0xFF, 0xF9C4), Some(0x3F_F9C4));
        assert_eq!(c.rom_offset(0xFE, 0x0000), Some(0x3E_0000));
        assert_eq!(c.rom_offset(0x7E, 0x0000), None);
        let c = Cart::parse(&test_image(Map::LoRom, 0x40_0000, 0x00, 0x00), "x.sfc").unwrap();
        assert_eq!(c.rom_offset(0xFF, 0x8000), Some(0x3F_8000));
        assert_eq!(c.rom_offset(0x7F, 0x8000), None);
    }

    /// A 3 MiB image: 2 MiB, then the last 1 MiB mirrored to fill 4.
    #[test]
    fn non_power_of_two_mirroring() {
        let len = 3 << 20;
        assert_eq!(mirror(0x10_0000, len), 0x10_0000);
        assert_eq!(mirror(0x20_0000, len), 0x20_0000);
        assert_eq!(mirror(0x30_0000, len), 0x20_0000);
        assert_eq!(mirror(0x40_0000, len), 0);
    }
}
