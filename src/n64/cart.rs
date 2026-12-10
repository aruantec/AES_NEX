//! Cartridge images: byte-order detection (.z64 / .v64 / .n64), zip
//! archives, the header (title, game code, region, boot address) and
//! the CIC chip, identified from the IPL3 boot code the chip pairs with.

use super::save::SaveType;
use std::io::Read;
use std::path::Path;

/// Video standard the console runs at (from the region code).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tv {
    Pal = 0,
    Ntsc = 1,
    Mpal = 2,
}

/// The CIC lockout chip. Each variant pairs with one IPL3 and hands a
/// different seed to the boot code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cic {
    Nus6101,
    Nus6102,
    Nus7102,
    Nus6103,
    Nus6105,
    Nus6106,
    Nus8303,
}

impl Cic {
    /// The IPL3 seed the PIF reads from the CIC at power-on.
    pub fn seed(self) -> u8 {
        match self {
            Cic::Nus6101 | Cic::Nus6102 | Cic::Nus7102 => 0x3F,
            Cic::Nus6103 => 0x78,
            Cic::Nus6105 => 0x91,
            Cic::Nus6106 => 0x85,
            Cic::Nus8303 => 0xDD,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Cic::Nus6101 => "6101",
            Cic::Nus6102 => "6102/7101",
            Cic::Nus7102 => "7102",
            Cic::Nus6103 => "6103/7103",
            Cic::Nus6105 => "6105/7105",
            Cic::Nus6106 => "6106/7106",
            Cic::Nus8303 => "8303",
        }
    }

    /// Identify the chip from the IPL3 bytes (ROM 0x40..0x1000): every
    /// variant's boot code is fixed, so its CRC-32 names it. The NTSC
    /// and PAL chips of a pair share their IPL3; the region decides
    /// which one the console actually has, and the seeds are equal.
    pub fn detect(ipl3: &[u8]) -> Cic {
        match crc32(ipl3) {
            0x90BB_6CB5 => Cic::Nus6102,
            0x6170_A4A1 => Cic::Nus6101,
            0x0B05_0EE0 => Cic::Nus6103,
            0x98BC_2C86 => Cic::Nus6105,
            0xACC8_580A => Cic::Nus6106,
            // Homebrew boot code built to the 6102's checksum is the
            // usual case for anything unrecognised.
            _ => Cic::Nus6102,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Cart {
    /// The image in big-endian (.z64) order.
    pub rom: Vec<u8>,
    pub title: String,
    /// Header game code (0x3B..0x3F): category, two-letter id, region.
    pub game_code: [u8; 4],
    pub version: u8,
    pub tv: Tv,
    pub cic: Cic,
    pub save: SaveType,
    /// Header word 0: the PI domain 1 timing the boot code applies.
    pub pi_config: u32,
    pub boot_address: u32,
}

impl Cart {
    pub fn load(path: &Path) -> Result<Cart, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.starts_with(b"PK\x03\x04") {
            let (name, img) = unzip(&data)?;
            return Cart::parse(img, &name);
        }
        Cart::parse(data, &path.to_string_lossy())
    }

    /// Parse an image in any of the three byte orders.
    pub fn parse(mut rom: Vec<u8>, name: &str) -> Result<Cart, String> {
        if rom.len() < 0x1000 {
            return Err(format!("{name}: too small for an N64 image"));
        }
        to_big_endian(&mut rom)?;
        // Pad to a whole word so 32-bit reads never run off the end.
        while rom.len() % 4 != 0 {
            rom.push(0);
        }
        let h = &rom[..0x40];
        let title: String = h[0x20..0x34]
            .iter()
            .map(|&c| {
                if (0x20..0x7F).contains(&c) {
                    c as char
                } else {
                    ' '
                }
            })
            .collect::<String>()
            .trim()
            .to_string();
        let game_code = [h[0x3B], h[0x3C], h[0x3D], h[0x3E]];
        let tv = tv_for_region(game_code[3]);
        let cic = Cic::detect(&rom[0x40..0x1000]);
        Ok(Cart {
            title,
            game_code,
            version: h[0x3F],
            tv,
            cic,
            save: SaveType::for_game(&game_code),
            pi_config: be32(h, 0),
            boot_address: be32(h, 8),
            rom,
        })
    }

    /// The two-letter game id plus region, e.g. "SME" (Super Mario 64 USA).
    pub fn id(&self) -> String {
        self.game_code[1..].iter().map(|&c| c as char).collect()
    }
}

/// Region code (header 0x3E) → video standard. Brazilian carts run
/// PAL-M (MPAL); the European codes run PAL.
pub fn tv_for_region(code: u8) -> Tv {
    match code {
        b'D' | b'F' | b'H' | b'I' | b'L' | b'P' | b'S' | b'U' | b'W' | b'X' | b'Y' => Tv::Pal,
        b'B' => Tv::Mpal,
        _ => Tv::Ntsc,
    }
}

/// Every image starts with the PI configuration word 0x80371240 (and
/// homebrew with 0x80 at least); its byte order names the dump format.
fn to_big_endian(rom: &mut [u8]) -> Result<(), String> {
    match rom[0] {
        0x80 => {}
        0x37 => {
            for p in rom.chunks_exact_mut(2) {
                p.swap(0, 1);
            }
        }
        0x40 => {
            for w in rom.chunks_exact_mut(4) {
                w.reverse();
            }
        }
        b => return Err(format!("unknown N64 image byte order (first byte {b:02X})")),
    }
    Ok(())
}

fn unzip(data: &[u8]) -> Result<(String, Vec<u8>), String> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(data)).map_err(|e| e.to_string())?;
    let mut pick = None;
    for i in 0..z.len() {
        let f = z.by_index(i).map_err(|e| e.to_string())?;
        let n = f.name().map_err(|e| e.to_string())?.to_ascii_lowercase();
        if n.ends_with(".z64") || n.ends_with(".v64") || n.ends_with(".n64") || n.ends_with(".rom")
        {
            pick = Some(i);
            break;
        }
    }
    let i = pick.ok_or("no N64 image in the archive")?;
    let mut f = z.by_index(i).map_err(|e| e.to_string())?;
    let name = f.name().map_err(|e| e.to_string())?.to_string();
    let mut v = Vec::with_capacity(f.size() as usize);
    f.read_to_end(&mut v).map_err(|e| e.to_string())?;
    Ok((name, v))
}

pub(crate) fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// CRC-32 (IEEE, reflected).
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// A minimal image for unit tests: header + `ipl3`-free boot code.
#[cfg(test)]
pub(crate) fn test_image(size: usize) -> Vec<u8> {
    let mut v = vec![0u8; size.max(0x101000)];
    v[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
    v[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
    v[0x20..0x24].copy_from_slice(b"TEST");
    v[0x3B..0x3F].copy_from_slice(b"NTSE");
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_orders_normalise() {
        let z = test_image(0x101000);
        let mut v = z.clone();
        for p in v.chunks_exact_mut(2) {
            p.swap(0, 1);
        }
        let mut n = z.clone();
        for w in n.chunks_exact_mut(4) {
            w.reverse();
        }
        for img in [z.clone(), v, n] {
            let c = Cart::parse(img, "t").unwrap();
            assert_eq!(c.rom, z);
            assert_eq!(c.title, "TEST");
            assert_eq!(&c.game_code, b"NTSE");
            assert_eq!(c.tv, Tv::Ntsc);
        }
    }

    #[test]
    fn regions() {
        assert_eq!(tv_for_region(b'P'), Tv::Pal);
        assert_eq!(tv_for_region(b'E'), Tv::Ntsc);
        assert_eq!(tv_for_region(b'J'), Tv::Ntsc);
        assert_eq!(tv_for_region(b'B'), Tv::Mpal);
    }

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
