//! Game Pak: ROM image, header, the backup chip it carries (found from
//! the library ID strings games keep in their ROM) and the GPIO port
//! (real-time clock).

use std::io::Read;
use std::path::Path;

use super::rtc::Rtc;
use super::save::{Backup, Kind};

pub struct Cart {
    pub rom: Vec<u8>,
    pub title: String,
    pub code: String,
    pub backup: Backup,
    /// GPIO real-time clock (games built with the RTC library).
    pub rtc: Option<Rtc>,
}

/// Header fields (GBATEK "GBA Cartridge Header").
pub fn header_title(rom: &[u8]) -> (String, String) {
    let text = |r: std::ops::Range<usize>| {
        rom.get(r)
            .map(|b| {
                b.iter()
                    .take_while(|&&c| c != 0)
                    .map(|&c| if c.is_ascii_graphic() || c == b' ' { c as char } else { '?' })
                    .collect::<String>()
                    .trim()
                    .to_string()
            })
            .unwrap_or_default()
    };
    (text(0xA0..0xAC), text(0xAC..0xB0))
}

/// Backup type from the ID strings ("EEPROM_V", "SRAM_V", "FLASH_V",
/// "FLASH512_V", "FLASH1M_V"), stored word-aligned in the ROM.
pub fn detect_backup(rom: &[u8]) -> Kind {
    let ids: [(&[u8], Kind); 6] = [
        (b"EEPROM_V", Kind::Eeprom(None)),
        (b"SRAM_F_V", Kind::Sram),
        (b"SRAM_V", Kind::Sram),
        (b"FLASH1M_V", Kind::Flash128),
        (b"FLASH512_V", Kind::Flash64),
        (b"FLASH_V", Kind::Flash64),
    ];
    for off in (0..rom.len().saturating_sub(12)).step_by(4) {
        let w = &rom[off..];
        if !matches!(w[0], b'E' | b'S' | b'F') {
            continue;
        }
        for (id, kind) in &ids {
            if w.starts_with(id) {
                return *kind;
            }
        }
    }
    Kind::None
}

/// Games linked with the RTC library carry "SIIRTC_V".
pub fn has_rtc(rom: &[u8]) -> bool {
    rom.chunks(4).enumerate().any(|(i, c)| c[0] == b'S' && rom[i * 4..].starts_with(b"SIIRTC_V"))
}

impl Cart {
    /// A ROM image (.gba / .agb / .bin), or a .zip holding one.
    pub fn load(path: &Path) -> Result<Cart, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let rom = if bytes.starts_with(b"PK\x03\x04") {
            from_zip(&bytes)?
        } else {
            bytes
        };
        Cart::new(rom)
    }

    pub fn new(rom: Vec<u8>) -> Result<Cart, String> {
        if rom.len() < 0xC0 {
            return Err("not a GBA ROM: smaller than its header".into());
        }
        if rom[0xB2] != 0x96 {
            return Err("not a GBA ROM: header fixed value 96h missing".into());
        }
        if rom.len() > 32 << 20 {
            return Err("GBA ROMs are at most 32 MiB".into());
        }
        let (title, code) = header_title(&rom);
        let kind = detect_backup(&rom);
        let rtc = has_rtc(&rom).then(Rtc::new);
        Ok(Cart {
            backup: Backup::new(kind),
            rom,
            title,
            code,
            rtc,
        })
    }

    /// 16-bit ROM read at a byte offset within the 32 MiB window. Past the
    /// end of the image the bus floats: the address lines read back
    /// (address / 2).
    #[inline]
    pub fn read16(&self, off: u32) -> u16 {
        let o = (off & 0x01FF_FFFE) as usize;
        match self.rom.get(o..o + 2) {
            Some(b) => u16::from_le_bytes([b[0], b[1]]),
            None => (o >> 1) as u16,
        }
    }

    /// EEPROM lives in the top of the WS2 area: all of 0D000000h-0DFFFFFFh
    /// for ROMs up to 16 MiB, only 0DFFFF00h up for 32 MiB ones.
    pub fn eeprom_at(&self, addr: u32) -> bool {
        matches!(self.backup.kind, Kind::Eeprom(_))
            && (addr >> 24) & 0xF == 0xD
            && (self.rom.len() <= 16 << 20 || addr & 0x00FF_FF00 == 0x00FF_FF00)
    }
}

fn from_zip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| format!("zip: {e}"))?;
    let mut pick = None;
    for i in 0..z.len() {
        let f = z.by_index(i).map_err(|e| format!("zip: {e}"))?;
        let name = f.name().map_err(|e| format!("zip: {e}"))?.to_ascii_lowercase();
        if name.ends_with(".gba") || name.ends_with(".agb") || name.ends_with(".bin") {
            pick = Some(i);
            if name.ends_with(".gba") {
                break;
            }
        }
    }
    let i = pick.ok_or("no .gba file in the zip")?;
    let mut f = z.by_index(i).map_err(|e| format!("zip: {e}"))?;
    let mut out = Vec::new();
    f.read_to_end(&mut out).map_err(|e| format!("zip: {e}"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn image(extra: &[u8]) -> Vec<u8> {
        let mut rom = vec![0u8; 0x400];
        rom[0xA0..0xA6].copy_from_slice(b"TITLE1");
        rom[0xAC..0xB0].copy_from_slice(b"ATST");
        rom[0xB2] = 0x96;
        rom[0x200..0x200 + extra.len()].copy_from_slice(extra);
        rom
    }

    #[test]
    fn backup_ids_pick_the_chip() {
        assert_eq!(detect_backup(&image(b"SRAM_V113")), Kind::Sram);
        assert_eq!(detect_backup(&image(b"FLASH1M_V103")), Kind::Flash128);
        assert_eq!(detect_backup(&image(b"FLASH512_V131")), Kind::Flash64);
        assert_eq!(detect_backup(&image(b"FLASH_V126")), Kind::Flash64);
        assert_eq!(detect_backup(&image(b"EEPROM_V124")), Kind::Eeprom(None));
        assert_eq!(detect_backup(&image(b"")), Kind::None);
    }

    #[test]
    fn header_and_open_bus_past_the_image() {
        let c = Cart::new(image(b"SIIRTC_V001")).unwrap();
        assert_eq!((c.title.as_str(), c.code.as_str()), ("TITLE1", "ATST"));
        assert!(c.rtc.is_some());
        assert_eq!(c.read16(0x10_0000), 0x8_0000u32 as u16);
        assert!(Cart::new(vec![0; 0x400]).is_err());
    }
}
