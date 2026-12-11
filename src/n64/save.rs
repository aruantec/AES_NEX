//! Cartridge and controller save memories: serial EEPROM (4/16 Kbit,
//! on the joybus), battery SRAM and FlashRAM (both on PI domain 2), and
//! the Controller Pak (32 KiB per controller).

use aruan_snap::{Reader, Result as SnapResult, Writer};

/// The cartridge's own save chip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SaveType {
    None,
    Eeprom4k,
    Eeprom16k,
    /// 256 Kbit battery SRAM.
    Sram,
    /// 768 Kbit SRAM (three 256 Kbit banks).
    Sram3,
    /// 1 Mbit FlashRAM.
    Flash,
    /// Unknown game: a 16 Kbit EEPROM answers on the joybus and domain
    /// 2 behaves as SRAM until the game writes a FlashRAM command.
    Auto,
}

impl SaveType {
    /// The save chip by header game code (category, id, region). The
    /// table holds what each cartridge board carries; region variants
    /// share the chip, so the region letter is ignored.
    pub fn for_game(code: &[u8; 4]) -> SaveType {
        let id = [code[1], code[2]];
        match &id {
            // Super Mario 64, Mario Kart 64, Wave Race 64, Star Fox 64,
            // GoldenEye 007, Banjo-Kazooie, Diddy Kong Racing, Kirby 64,
            // Killer Instinct Gold.
            b"SM" | b"KT" | b"WR" | b"FX" | b"GE" | b"BK" | b"DY" | b"K4" | b"KI" => {
                SaveType::Eeprom4k
            }
            // Banjo-Tooie, Conker's Bad Fur Day, Donkey Kong 64, Mario
            // Party 3, Perfect Dark.
            b"B7" | b"FU" | b"DO" | b"MV" | b"PD" => SaveType::Eeprom16k,
            // Ocarina of Time, F-Zero X, Resident Evil 2, Super Smash Bros.
            b"ZL" | b"FZ" | b"RE" | b"AL" => SaveType::Sram,
            // Majora's Mask, Pokemon Stadium 2, Pokemon Stadium, Paper
            // Mario, Pokemon Snap.
            b"ZS" | b"P3" | b"P2" | b"MQ" | b"PF" => SaveType::Flash,
            // Mortal Kombat 4, Turok: Controller Pak only.
            b"M4" | b"TU" => SaveType::None,
            _ => SaveType::Auto,
        }
    }

    pub fn eeprom_size(self) -> usize {
        match self {
            SaveType::Eeprom4k => 512,
            SaveType::Eeprom16k | SaveType::Auto => 2048,
            _ => 0,
        }
    }

    /// Size of the save memory in the `nvram` blob.
    pub fn size(self) -> usize {
        match self {
            SaveType::None => 0,
            SaveType::Eeprom4k => 512,
            SaveType::Eeprom16k => 2048,
            SaveType::Sram => 0x8000,
            SaveType::Sram3 => 0x18000,
            SaveType::Flash => 0x20000,
            // EEPROM 16K + a 1 Mbit area that serves as SRAM or Flash.
            SaveType::Auto => 2048 + 0x20000,
        }
    }

    pub fn parse(s: &str) -> Option<SaveType> {
        Some(match s.to_ascii_lowercase().as_str() {
            "none" => SaveType::None,
            "eeprom4k" | "eep4k" | "4k" => SaveType::Eeprom4k,
            "eeprom16k" | "eep16k" | "16k" => SaveType::Eeprom16k,
            "sram" => SaveType::Sram,
            "sram3" | "sram768k" => SaveType::Sram3,
            "flash" | "flashram" => SaveType::Flash,
            "auto" => SaveType::Auto,
            _ => return None,
        })
    }
}

/// FlashRAM operating mode (selected by commands at 0x0801_0000).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FlashMode {
    Read,
    Status,
    Erase,
    Write,
}

/// Silicon id the status/identify read returns (MX29L1100-class part).
const FLASH_ID: [u32; 2] = [0x1111_8001, 0x00C2_001E];
const FLASH_PAGE: usize = 128;
const FLASH_SECTOR: usize = 0x4000;

/// SRAM / FlashRAM on PI domain 2, plus the joybus EEPROM.
pub struct SaveMem {
    pub kind: SaveType,
    pub eeprom: Vec<u8>,
    /// SRAM bytes, or the FlashRAM array.
    pub sram: Vec<u8>,
    /// `Auto` turned into FlashRAM after a command write.
    pub flash_seen: bool,
    mode: FlashMode,
    status: u32,
    offset: usize,
    page_buf: [u8; FLASH_PAGE],
    pub dirty: bool,
}

impl SaveMem {
    pub fn new(kind: SaveType) -> SaveMem {
        let dom2 = match kind {
            SaveType::Sram => 0x8000,
            SaveType::Sram3 => 0x18000,
            SaveType::Flash | SaveType::Auto => 0x20000,
            _ => 0,
        };
        SaveMem {
            kind,
            eeprom: vec![0xFF; kind.eeprom_size()],
            sram: vec![0xFF; dom2],
            flash_seen: false,
            mode: FlashMode::Read,
            status: 0,
            offset: 0,
            page_buf: [0xFF; FLASH_PAGE],
            dirty: false,
        }
    }

    fn is_flash(&self) -> bool {
        self.kind == SaveType::Flash || (self.kind == SaveType::Auto && self.flash_seen)
    }

    /// Domain 2 is populated at all.
    pub fn has_dom2(&self) -> bool {
        !self.sram.is_empty()
    }

    /// Byte offset into `sram` of a domain 2 address (SRAM banks sit
    /// 256 KiB apart; a 32 KiB part mirrors inside its bank).
    fn sram_offset(&self, addr: u32) -> usize {
        let a = (addr & 0x000F_FFFF) as usize;
        match self.kind {
            SaveType::Sram3 => ((a >> 18) % 3) * 0x8000 + (a & 0x7FFF),
            _ => a & 0x7FFF,
        }
    }

    /// CPU (PI I/O) 32-bit read in domain 2.
    pub fn read32(&mut self, addr: u32) -> u32 {
        if self.is_flash() {
            return match self.mode {
                FlashMode::Status => {
                    if addr & 4 == 0 {
                        self.status
                    } else {
                        FLASH_ID[1]
                    }
                }
                _ => self.status,
            };
        }
        if self.sram.is_empty() {
            return 0xFFFF_FFFF;
        }
        let o = self.sram_offset(addr & !3);
        u32::from_be_bytes([
            self.sram[o],
            self.sram[o + 1],
            self.sram[o + 2],
            self.sram[o + 3],
        ])
    }

    /// CPU (PI I/O) 32-bit write in domain 2.
    pub fn write32(&mut self, addr: u32, v: u32) {
        let reg = addr & 0x0001_FFFF;
        if reg >= 0x0001_0000 && matches!(self.kind, SaveType::Flash | SaveType::Auto) {
            self.flash_seen = true;
            self.flash_command(v);
            return;
        }
        if self.is_flash() || self.sram.is_empty() {
            return;
        }
        let o = self.sram_offset(addr & !3);
        self.sram[o..o + 4].copy_from_slice(&v.to_be_bytes());
        self.dirty = true;
    }

    fn flash_command(&mut self, v: u32) {
        match v >> 24 {
            // Select a sector for erasing (argument = page number).
            0x4B => {
                self.mode = FlashMode::Erase;
                self.offset = ((v & 0xFFFF) as usize * FLASH_PAGE) & !(FLASH_SECTOR - 1);
            }
            // Erase the whole chip.
            0x3C => {
                self.mode = FlashMode::Erase;
                self.offset = usize::MAX;
            }
            // Erase mode confirm.
            0x78 => {
                self.mode = FlashMode::Erase;
                self.status = (self.status & !0xFF) | 0x08;
            }
            // Program the page buffer to page `arg`.
            0xA5 => {
                self.mode = FlashMode::Write;
                self.offset = (v & 0xFFFF) as usize * FLASH_PAGE;
                self.status = (self.status & !0xFF) | 0x04;
            }
            // Load the page buffer (DMA writes go to it).
            0xB4 => {
                self.mode = FlashMode::Write;
                self.page_buf = [0xFF; FLASH_PAGE];
            }
            // Execute the pending erase / program.
            0xD2 => {
                match self.mode {
                    FlashMode::Erase => {
                        if self.offset == usize::MAX {
                            self.sram.fill(0xFF);
                        } else if self.offset < self.sram.len() {
                            let end = (self.offset + FLASH_SECTOR).min(self.sram.len());
                            self.sram[self.offset..end].fill(0xFF);
                        }
                        self.status = (self.status & !0xFF) | 0x08;
                    }
                    FlashMode::Write => {
                        if self.offset + FLASH_PAGE <= self.sram.len() {
                            self.sram[self.offset..self.offset + FLASH_PAGE]
                                .copy_from_slice(&self.page_buf);
                        }
                        self.status = (self.status & !0xFF) | 0x04;
                    }
                    _ => {}
                }
                self.dirty = true;
            }
            // Status / identify mode.
            0xE1 => {
                self.mode = FlashMode::Status;
                self.status = FLASH_ID[0];
            }
            // Read array mode.
            0xF0 => {
                self.mode = FlashMode::Read;
                self.status = 0;
            }
            _ => {}
        }
    }

    /// PI DMA from domain 2 to RDRAM: one byte at `addr` (cart side).
    pub fn dma_read(&mut self, addr: u32, out: &mut [u8]) {
        if self.is_flash() {
            match self.mode {
                FlashMode::Status => {
                    let id = [FLASH_ID[0].to_be_bytes(), FLASH_ID[1].to_be_bytes()].concat();
                    for (i, b) in out.iter_mut().enumerate() {
                        *b = id[i % 8];
                    }
                }
                _ => {
                    // The array is word-addressed on the bus: PI offsets
                    // are half the byte offset.
                    let base = ((addr & 0xFFFF) as usize) * 2;
                    for (i, b) in out.iter_mut().enumerate() {
                        *b = *self.sram.get(base + i).unwrap_or(&0xFF);
                    }
                }
            }
            return;
        }
        if self.sram.is_empty() {
            out.fill(0xFF);
            return;
        }
        for (i, b) in out.iter_mut().enumerate() {
            let o = self.sram_offset(addr + i as u32);
            *b = self.sram[o];
        }
    }

    /// PI DMA from RDRAM to domain 2.
    pub fn dma_write(&mut self, addr: u32, data: &[u8]) {
        if self.is_flash() {
            if self.mode == FlashMode::Write {
                for (i, &b) in data.iter().enumerate().take(FLASH_PAGE) {
                    self.page_buf[i] = b;
                }
            }
            return;
        }
        if self.sram.is_empty() {
            return;
        }
        for (i, &b) in data.iter().enumerate() {
            let o = self.sram_offset(addr + i as u32);
            self.sram[o] = b;
        }
        self.dirty = true;
    }

    /// Joybus EEPROM: identifier for the info command.
    pub fn eeprom_ident(&self) -> Option<[u8; 3]> {
        match self.eeprom.len() {
            512 => Some([0x00, 0x80, 0x00]),
            2048 => Some([0x00, 0xC0, 0x00]),
            _ => None,
        }
    }

    pub fn eeprom_read(&self, block: u8, out: &mut [u8]) {
        if self.eeprom.is_empty() {
            return;
        }
        let blocks = self.eeprom.len() / 8;
        let o = (block as usize % blocks) * 8;
        out[..8].copy_from_slice(&self.eeprom[o..o + 8]);
    }

    pub fn eeprom_write(&mut self, block: u8, data: &[u8]) {
        if self.eeprom.is_empty() {
            return;
        }
        let blocks = self.eeprom.len() / 8;
        let o = (block as usize % blocks) * 8;
        self.eeprom[o..o + 8].copy_from_slice(&data[..8]);
        self.dirty = true;
    }

    /// The save chip's bytes as the `nvram` blob stores them.
    pub fn blob(&self) -> Vec<u8> {
        match self.kind {
            SaveType::None => Vec::new(),
            SaveType::Eeprom4k | SaveType::Eeprom16k => self.eeprom.clone(),
            SaveType::Sram | SaveType::Sram3 | SaveType::Flash => self.sram.clone(),
            SaveType::Auto => [self.eeprom.as_slice(), self.sram.as_slice()].concat(),
        }
    }

    pub fn set_blob(&mut self, data: &[u8]) {
        match self.kind {
            SaveType::None => {}
            SaveType::Eeprom4k | SaveType::Eeprom16k => copy_in(&mut self.eeprom, data),
            SaveType::Sram | SaveType::Sram3 | SaveType::Flash => copy_in(&mut self.sram, data),
            SaveType::Auto => {
                let n = self.eeprom.len().min(data.len());
                copy_in(&mut self.eeprom, &data[..n]);
                copy_in(&mut self.sram, &data[n..]);
            }
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.eeprom);
        w.bytes(&self.sram);
        w.bool(self.flash_seen);
        w.u8(self.mode as u8);
        w.u32(self.status);
        w.u64(self.offset as u64);
        w.bytes(&self.page_buf);
    }

    pub fn load(&mut self, r: &mut Reader) -> SnapResult<()> {
        r.bytes_into(&mut self.eeprom)?;
        r.bytes_into(&mut self.sram)?;
        self.flash_seen = r.bool()?;
        self.mode = match r.u8()? {
            1 => FlashMode::Status,
            2 => FlashMode::Erase,
            3 => FlashMode::Write,
            _ => FlashMode::Read,
        };
        self.status = r.u32()?;
        self.offset = r.u64()? as usize;
        r.bytes_into(&mut self.page_buf)?;
        Ok(())
    }
}

fn copy_in(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    dst[..n].copy_from_slice(&src[..n]);
}

/// Size of one Controller Pak.
pub const MEMPAK_SIZE: usize = 0x8000;

/// A freshly formatted Controller Pak: the id sector (with its two
/// checksum words, four copies) and both copies of the page index with
/// every data page free.
pub fn blank_mempak() -> Vec<u8> {
    let mut m = vec![0u8; MEMPAK_SIZE];
    let mut id = [0u8; 32];
    // Serial / format stamp (arbitrary), then device id 0x0001, one
    // bank, version 0.
    for (i, b) in id[..24].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(0x1D) ^ 0x5A;
    }
    id[24..28].copy_from_slice(&[0x00, 0x01, 0x01, 0x00]);
    let sum: u16 = id[..28].chunks(2).fold(0u16, |s, w| {
        s.wrapping_add(u16::from_be_bytes([w[0], w[1]]))
    });
    id[28..30].copy_from_slice(&sum.to_be_bytes());
    id[30..32].copy_from_slice(&0xFFF2u16.wrapping_sub(sum).to_be_bytes());
    for at in [0x20, 0x60, 0x80, 0xC0] {
        m[at..at + 32].copy_from_slice(&id);
    }
    for page in [1usize, 2] {
        let p = &mut m[page * 256..page * 256 + 256];
        for e in 5..128 {
            p[e * 2] = 0x00;
            p[e * 2 + 1] = 0x03;
        }
        let sum = p[10..].iter().fold(0u8, |s, &b| s.wrapping_add(b));
        p[1] = sum;
    }
    m
}

/// A Controller Pak holds notes: its note table (pages 3-4, 16 entries
/// of 32 bytes) has an entry. A blank or freshly formatted pak's table
/// is all zeros.
pub fn mempak_in_use(pak: &[u8]) -> bool {
    pak.get(0x300..0x500).is_some_and(|t| t.chunks(32).any(|e| e.iter().any(|&b| b != 0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mempak_in_use_reads_the_note_table() {
        let mut m = blank_mempak();
        assert!(!mempak_in_use(&m));
        // A note: game code + publisher in entry 2.
        m[0x340..0x344].copy_from_slice(b"NKTE");
        assert!(mempak_in_use(&m));
    }

    #[test]
    fn blank_mempak_checksums() {
        let m = blank_mempak();
        // Index checksum of an empty pak.
        assert_eq!(m[0x101], 0x71);
        assert_eq!(m[0x201], 0x71);
        let a = u16::from_be_bytes([m[0x3C], m[0x3D]]);
        let b = u16::from_be_bytes([m[0x3E], m[0x3F]]);
        assert_eq!(a.wrapping_add(b), 0xFFF2);
    }

    #[test]
    fn flash_program_and_erase() {
        let mut s = SaveMem::new(SaveType::Flash);
        s.write32(0x0801_0000, 0xE100_0000);
        assert_eq!(s.read32(0x0800_0000), FLASH_ID[0]);
        // Program page 3.
        s.write32(0x0801_0000, 0xB400_0000);
        s.dma_write(0x0800_0000, &[0x12; 128]);
        s.write32(0x0801_0000, 0xA500_0003);
        s.write32(0x0801_0000, 0xD200_0000);
        s.write32(0x0801_0000, 0xF000_0000);
        let mut out = [0u8; 4];
        s.dma_read(0x0800_0000 + 3 * 64, &mut out);
        assert_eq!(out, [0x12; 4]);
        // Erase its sector.
        s.write32(0x0801_0000, 0x4B00_0000);
        s.write32(0x0801_0000, 0x7800_0000);
        s.write32(0x0801_0000, 0xD200_0000);
        s.write32(0x0801_0000, 0xF000_0000);
        s.dma_read(0x0800_0000 + 3 * 64, &mut out);
        assert_eq!(out, [0xFF; 4]);
    }

    #[test]
    fn auto_turns_into_flash_on_a_command() {
        let mut s = SaveMem::new(SaveType::Auto);
        s.write32(0x0800_0000, 0xAABB_CCDD);
        assert_eq!(s.read32(0x0800_0000), 0xAABB_CCDD);
        s.write32(0x0801_0000, 0xE100_0000);
        assert_eq!(s.read32(0x0800_0000), FLASH_ID[0]);
    }

    #[test]
    fn local_game_table() {
        assert_eq!(SaveType::for_game(b"NSME"), SaveType::Eeprom4k);
        assert_eq!(SaveType::for_game(b"NDOE"), SaveType::Eeprom16k);
        assert_eq!(SaveType::for_game(b"CZLE"), SaveType::Sram);
        assert_eq!(SaveType::for_game(b"NZSE"), SaveType::Flash);
        assert_eq!(SaveType::for_game(b"NXXE"), SaveType::Auto);
    }
}
