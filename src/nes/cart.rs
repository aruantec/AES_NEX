//! Cartridge images: iNES and NES 2.0 headers, plain files or zips.

use std::io::Read;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Ntsc,
    Pal,
    Dendy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mirroring {
    Horizontal,
    Vertical,
    /// Every nametable is CIRAM page 0 / page 1.
    SingleA,
    SingleB,
    /// The board carries 2 KiB of extra VRAM: four distinct tables.
    FourScreen,
}

#[derive(Clone, Debug)]
pub struct Cart {
    pub mapper: u16,
    pub submapper: u8,
    pub prg: Vec<u8>,
    pub chr: Vec<u8>,
    /// CHR is RAM (`chr` holds its initial, zeroed contents).
    pub chr_ram: bool,
    /// Work RAM at 0x6000 (volatile + battery-backed, combined).
    pub prg_ram: usize,
    pub battery: bool,
    pub mirroring: Mirroring,
    pub region: Region,
    pub trainer: Option<Vec<u8>>,
    pub nes2: bool,
    /// Vs. System / PlayChoice header flags (console type).
    pub console: u8,
}

impl Cart {
    /// Parse an iNES / NES 2.0 image. `name` (the file name) only
    /// breaks the tie on region for plain iNES images.
    pub fn parse(data: &[u8], name: &str) -> Result<Cart, String> {
        if data.len() < 16 || &data[0..4] != b"NES\x1A" {
            return Err("not an iNES image".into());
        }
        let h = &data[..16];
        let nes2 = h[7] & 0x0C == 0x08;
        // Old dumpers wrote text ("DiskDude!") into bytes 7-15; such a
        // header's byte 7 is garbage.
        let dirty = !nes2 && h[12..16].iter().any(|&b| b != 0);
        let mut mapper = (h[6] >> 4) as u16;
        if !dirty {
            mapper |= (h[7] & 0xF0) as u16;
        }
        let mut submapper = 0;
        let size = |lsb: u8, msb: u8, unit: usize| -> usize {
            if msb == 0x0F {
                // Exponent-multiplier form: 2^E * (M*2+1).
                let e = (lsb >> 2) as u32;
                let m = (lsb & 3) as usize;
                (1usize << e.min(40)) * (m * 2 + 1)
            } else {
                (((msb as usize) << 8) | lsb as usize) * unit
            }
        };
        let (prg_len, chr_len) = if nes2 {
            mapper |= ((h[8] & 0x0F) as u16) << 8;
            submapper = h[8] >> 4;
            (size(h[4], h[9] & 0x0F, 0x4000), size(h[5], h[9] >> 4, 0x2000))
        } else {
            (h[4] as usize * 0x4000, h[5] as usize * 0x2000)
        };
        let trainer_len = if h[6] & 4 != 0 { 512 } else { 0 };
        let body = &data[16..];
        if body.len() < trainer_len + prg_len {
            return Err(format!("image truncated: PRG wants {prg_len} bytes"));
        }
        let trainer = (trainer_len > 0).then(|| body[..512].to_vec());
        let prg = body[trainer_len..trainer_len + prg_len].to_vec();
        if prg.is_empty() {
            return Err("image has no PRG ROM".into());
        }
        let chr_start = trainer_len + prg_len;
        // A short CHR section keeps what is there (a few bad dumps).
        let chr_have = body.len().saturating_sub(chr_start).min(chr_len);
        let mut chr = body[chr_start..chr_start + chr_have].to_vec();
        let shift = |n: u8| if n == 0 { 0 } else { 64usize << n };
        let chr_ram = chr.is_empty();
        if chr_ram {
            let ram = if nes2 { shift(h[11] & 0x0F) + shift(h[11] >> 4) } else { 0 };
            chr = vec![0; if ram == 0 { 0x2000 } else { ram }];
        } else if chr.len() < chr_len {
            chr.resize(chr_len, 0);
        }
        let prg_ram = if nes2 {
            shift(h[10] & 0x0F) + shift(h[10] >> 4)
        } else {
            (h[8] as usize).max(1) * 0x2000
        };
        let mirroring = if h[6] & 8 != 0 {
            Mirroring::FourScreen
        } else if h[6] & 1 != 0 {
            Mirroring::Vertical
        } else {
            Mirroring::Horizontal
        };
        let region = if nes2 {
            match h[12] & 3 {
                1 => Region::Pal,
                3 => Region::Dendy,
                _ => Region::Ntsc,
            }
        } else {
            region_from_name(name)
        };
        Ok(Cart {
            mapper,
            submapper,
            prg,
            chr,
            chr_ram,
            // Plain iNES images often omit WRAM; most boards that can
            // have it do, and test programs report through it.
            prg_ram: if nes2 { prg_ram } else { prg_ram.max(0x2000) },
            battery: h[6] & 2 != 0,
            mirroring,
            region,
            trainer,
            nes2,
            console: h[7] & 3,
        })
    }

    /// Load a `.nes` file, or the first `.nes` inside a `.zip`.
    pub fn load(path: &Path) -> Result<Cart, String> {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.starts_with(b"PK") {
            let mut z = zip::ZipArchive::new(std::io::Cursor::new(&data)).map_err(|e| e.to_string())?;
            for i in 0..z.len() {
                let mut f = z.by_index(i).map_err(|e| e.to_string())?;
                let inner = f.name().map_err(|e| e.to_string())?.to_string();
                if !inner.to_lowercase().ends_with(".nes") {
                    continue;
                }
                let mut buf = Vec::new();
                f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
                return Cart::parse(&buf, &inner);
            }
            return Err("no .nes file in the archive".into());
        }
        Cart::parse(&data, &name)
    }
}

/// Region tags in dump names: "(E)", "(Europe)", "(PAL)" etc.
fn region_from_name(name: &str) -> Region {
    let n = name.to_lowercase();
    let pal = ["(e)", "(europe)", "(pal)", "(g)", "(germany)", "(f)", "(france)", "(i)", "(italy)", "(s)", "(spain)", "(sw)", "(sweden)", "(a)", "(australia)", "(uk)"];
    if pal.iter().any(|t| n.contains(t)) && !n.contains("(u)") && !n.contains("(usa)") {
        Region::Pal
    } else {
        Region::Ntsc
    }
}

#[cfg(test)]
pub(crate) fn image(mapper: u16, prg_16k: usize, chr_8k: usize, flags6: u8) -> Vec<u8> {
    let mut v = vec![0u8; 16];
    v[..4].copy_from_slice(b"NES\x1A");
    v[4] = prg_16k as u8;
    v[5] = chr_8k as u8;
    v[6] = flags6 | ((mapper as u8 & 0x0F) << 4);
    v[7] = mapper as u8 & 0xF0;
    v.resize(16 + prg_16k * 0x4000 + chr_8k * 0x2000, 0);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ines_header_fields() {
        let mut img = image(4, 2, 1, 0x03);
        let c = Cart::parse(&img, "Game (U).nes").unwrap();
        assert_eq!((c.mapper, c.prg.len(), c.chr.len()), (4, 0x8000, 0x2000));
        assert!(c.battery && !c.chr_ram);
        assert_eq!(c.mirroring, Mirroring::Vertical);
        assert_eq!(Cart::parse(&img, "Game (E).nes").unwrap().region, Region::Pal);
        // "DiskDude!" junk in bytes 7-15: byte 7's mapper nibble is ignored.
        img[7] = b'D';
        img[12..16].copy_from_slice(b"Dude");
        assert_eq!(Cart::parse(&img, "x.nes").unwrap().mapper, 4);
    }

    #[test]
    fn nes2_header_fields() {
        let mut img = image(1, 2, 0, 0x02);
        img[7] |= 0x08;
        img[8] = 0x15; // mapper bits 8-11 = 5, submapper 1
        img[10] = 0x70; // 8 KiB battery RAM
        img[11] = 0x09; // 32 KiB CHR RAM
        img[12] = 1;
        let c = Cart::parse(&img, "x.nes").unwrap();
        assert_eq!((c.mapper, c.submapper), (0x501, 1));
        assert_eq!((c.prg_ram, c.chr.len(), c.chr_ram), (0x2000, 0x8000, true));
        assert_eq!(c.region, Region::Pal);
    }
}
