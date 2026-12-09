//! SPC7110: HiROM mapper for a 1 MiB program ROM plus a banked data ROM,
//! with a data decompressor, a direct data-ROM read port, a 16/32-bit
//! multiply/divide unit, and (Far East of Eden Zero) an RTC-4513.
//!
//! Map (banks 00-3F/80-BF):
//! - $4800-$4842: registers.
//! - $6000-$7FFF: 8 KiB SRAM while $4830 bit 7 is set.
//! - $8000-$FFFF: program ROM, upper halves of its 64 KiB banks.
//!
//! Banks C0-CF hold the program ROM, D0-DF / E0-EF / F0-FF the 1 MiB data
//! ROM blocks picked by $4831-$4833; 40-7D mirror C0-FD, except bank 50,
//! which streams the decompressor's output like $4800.

mod decomp;
mod rtc;

use super::{CartMem, Coprocessor};
use crate::snes::cart::{Cart, mirror};
use aruan_snap::{Reader, Result, Writer};
use decomp::Decomp;
use rtc::Rtc;

const PROGRAM: usize = 0x10_0000;

pub fn create(cart: &Cart) -> std::result::Result<Box<dyn Coprocessor>, String> {
    if cart.rom.len() <= PROGRAM {
        return Err("SPC7110: ROM has no data area".into());
    }
    // Cart type $F9 = ROM + custom chip + RAM + battery + RTC.
    let rtc = cart.rom.get(0xFFD6) == Some(&0xF9);
    let rate = if cart.pal { 21_281_370 } else { 21_477_272 };
    let mut chip = Spc7110::new(rtc.then(|| Rtc::new(rate)));
    if let Some(r) = chip.rtc.as_mut() {
        let (y, mo, d, wd, h, mi, s) = host_time();
        r.set_time(y, mo, d, wd, h, mi, s);
    }
    Ok(Box::new(chip))
}

/// Host UTC time as (year % 100, month, day, weekday 0 = Monday, h, m, s).
fn host_time() -> (u8, u8, u8, u8, u8, u8, u8) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    civil(t)
}

fn civil(t: u64) -> (u8, u8, u8, u8, u8, u8, u8) {
    let days = t / 86400;
    let secs = t % 86400;
    // 1970-01-01 was a Thursday (3 with Monday = 0).
    let wd = ((days + 3) % 7) as u8;
    let (mut y, mut left) = (1970u64, days);
    loop {
        let len = if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) {
            366
        } else {
            365
        };
        if left < len {
            break;
        }
        left -= len;
        y += 1;
    }
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let mut m = 1u8;
    for len in [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ] {
        if left < len {
            break;
        }
        left -= len;
        m += 1;
    }
    (
        (y % 100) as u8,
        m,
        left as u8 + 1,
        wd,
        (secs / 3600) as u8,
        (secs / 60 % 60) as u8,
        (secs % 60) as u8,
    )
}

pub struct Spc7110 {
    // Decompression unit ($4801-$480C).
    dir_base: u32,
    dir_index: u8,
    skip: u16,
    r4807: u8,
    r4808: u8,
    length: u16,
    dmode: u8,
    status: u8,
    dec: Option<Decomp>,
    // Direct data-ROM port ($4811-$4818).
    base: u32,
    offset: u16,
    step: u16,
    pmode: u8,
    // Multiply/divide ($4820-$482E).
    alu: [u8; 14],
    signed: bool,
    // Mapping ($4830-$4834).
    sram_on: u8,
    banks: [u8; 3],
    r4834: u8,
    rtc: Option<Rtc>,
    last: u64,
}

impl Spc7110 {
    fn new(rtc: Option<Rtc>) -> Self {
        Spc7110 {
            dir_base: 0,
            dir_index: 0,
            skip: 0,
            r4807: 0,
            r4808: 0,
            length: 0,
            dmode: 0,
            status: 0,
            dec: None,
            base: 0,
            offset: 0,
            step: 0,
            pmode: 0,
            alu: [0; 14],
            signed: false,
            sram_on: 0,
            banks: [0, 1, 2],
            r4834: 0,
            rtc,
            last: 0,
        }
    }

    /// Data-ROM byte at `off` (24-bit, from the start of the data area).
    fn data(rom: &[u8], off: u32) -> u8 {
        rom[PROGRAM + mirror(off as usize & 0xFF_FFFF, rom.len() - PROGRAM)]
    }

    fn program(rom: &[u8], bank: u8, a: u16) -> u8 {
        rom[mirror(
            ((bank as usize & 0x0F) << 16) | a as usize,
            rom.len().min(PROGRAM),
        )]
    }

    // ---- decompressor ----

    fn start(&mut self, rom: &[u8]) {
        let entry = self.dir_base.wrapping_add(self.dir_index as u32 * 4);
        let mode = Self::data(rom, entry);
        let ptr = (Self::data(rom, entry + 1) as u32) << 16
            | (Self::data(rom, entry + 2) as u32) << 8
            | Self::data(rom, entry + 3) as u32;
        let mut d = Decomp::new(mode, ptr, Self::data(rom, ptr));
        // Mode bit 1: the offset counts output bytes to discard first.
        if self.dmode & 2 != 0 {
            let data = |a: u32| Self::data(rom, a);
            for _ in 0..self.skip {
                d.byte(&data);
            }
        }
        self.dec = Some(d);
        self.status = 0x80;
    }

    fn stream(&mut self, rom: &[u8]) -> u8 {
        let Some(d) = self.dec.as_mut() else {
            return 0;
        };
        d.byte(&|a| Self::data(rom, a))
    }

    // ---- direct data-ROM port ----

    fn step_value(&self) -> u32 {
        if self.pmode & 1 == 0 {
            1
        } else if self.pmode & 4 != 0 {
            self.step as i16 as i32 as u32
        } else {
            self.step as u32
        }
    }

    fn offset_value(&self) -> u32 {
        if self.pmode & 8 != 0 {
            self.offset as i16 as i32 as u32
        } else {
            self.offset as u32
        }
    }

    fn add_base(&mut self, v: u32) {
        self.base = self.base.wrapping_add(v) & 0xFF_FFFF;
    }

    fn port_read(&mut self, rom: &[u8]) -> u8 {
        let at = if self.pmode & 2 != 0 {
            self.base.wrapping_add(self.offset_value())
        } else {
            self.base
        };
        let v = Self::data(rom, at);
        let inc = self.step_value();
        if self.pmode & 0x10 != 0 {
            self.offset = self.offset.wrapping_add(inc as u16);
        } else {
            self.add_base(inc);
        }
        v
    }

    fn port_read_offset(&mut self, rom: &[u8]) -> u8 {
        let v = Self::data(rom, self.base.wrapping_add(self.offset_value()));
        if self.pmode >> 5 & 3 == 3 {
            self.add_base(self.offset_value());
        }
        v
    }

    // ---- multiply / divide ----

    fn alu_u16(&self, i: usize) -> u16 {
        u16::from_le_bytes([self.alu[i], self.alu[i + 1]])
    }

    fn multiply(&mut self) {
        let (a, b) = (self.alu_u16(0), self.alu_u16(4));
        let r = if self.signed {
            (a as i16 as i32).wrapping_mul(b as i16 as i32) as u32
        } else {
            a as u32 * b as u32
        };
        self.alu[8..12].copy_from_slice(&r.to_le_bytes());
    }

    fn divide(&mut self) {
        let n = u32::from_le_bytes(self.alu[0..4].try_into().unwrap());
        let d = self.alu_u16(6);
        let (q, r) = if d == 0 {
            (0, n as u16)
        } else if self.signed {
            let (n, d) = (n as i32, d as i16 as i32);
            (n.wrapping_div(d) as u32, n.wrapping_rem(d) as u16)
        } else {
            (n / d as u32, (n % d as u32) as u16)
        };
        self.alu[8..12].copy_from_slice(&q.to_le_bytes());
        self.alu[12..14].copy_from_slice(&r.to_le_bytes());
    }

    // ---- registers ----

    fn reg_read(&mut self, a: u16, rom: &[u8]) -> u8 {
        match a {
            0x4800 => {
                self.length = self.length.wrapping_sub(1);
                self.stream(rom)
            }
            0x4801..=0x4803 => (self.dir_base >> (8 * (a - 0x4801))) as u8,
            0x4804 => self.dir_index,
            0x4805 => self.skip as u8,
            0x4806 => (self.skip >> 8) as u8,
            0x4807 => self.r4807,
            0x4808 => self.r4808,
            0x4809 => self.length as u8,
            0x480A => (self.length >> 8) as u8,
            0x480B => self.dmode,
            0x480C => self.status,
            0x4810 => self.port_read(rom),
            0x4811..=0x4813 => (self.base >> (8 * (a - 0x4811))) as u8,
            0x4814 => self.offset as u8,
            0x4815 => (self.offset >> 8) as u8,
            0x4816 => self.step as u8,
            0x4817 => (self.step >> 8) as u8,
            0x4818 => self.pmode,
            0x481A => self.port_read_offset(rom),
            0x4820..=0x482D => self.alu[(a - 0x4820) as usize],
            0x482E => self.signed as u8,
            0x482F => 0, // never busy
            0x4830 => self.sram_on,
            0x4831..=0x4833 => self.banks[(a - 0x4831) as usize],
            0x4834 => self.r4834,
            0x4840 => self.rtc.as_ref().map_or(0, |r| r.ce() as u8),
            0x4841 => self.rtc.as_mut().map_or(0, |r| r.read()),
            0x4842 => self.rtc.as_ref().map_or(0, |_| 0x80),
            _ => 0,
        }
    }

    fn reg_write(&mut self, a: u16, v: u8, rom: &[u8]) {
        match a {
            0x4801..=0x4803 => {
                let sh = 8 * (a - 0x4801) as u32;
                self.dir_base = self.dir_base & !(0xFF << sh) | (v as u32) << sh;
            }
            0x4804 => self.dir_index = v,
            0x4805 => self.skip = self.skip & 0xFF00 | v as u16,
            0x4806 => {
                self.skip = self.skip & 0x00FF | (v as u16) << 8;
                self.status = 0;
                self.start(rom);
            }
            0x4807 => self.r4807 = v,
            0x4808 => self.r4808 = v,
            0x4809 => self.length = self.length & 0xFF00 | v as u16,
            0x480A => self.length = self.length & 0x00FF | (v as u16) << 8,
            0x480B => self.dmode = v,
            0x4811..=0x4813 => {
                let sh = 8 * (a - 0x4811) as u32;
                self.base = self.base & !(0xFF << sh) | (v as u32) << sh;
            }
            0x4814 => {
                self.offset = self.offset & 0xFF00 | v as u16;
                // Action 1: add the 8-bit offset to the pointer.
                if self.pmode >> 5 & 3 == 1 {
                    let o = if self.pmode & 8 != 0 {
                        v as i8 as i32 as u32
                    } else {
                        v as u32
                    };
                    self.add_base(o);
                }
            }
            0x4815 => {
                self.offset = self.offset & 0x00FF | (v as u16) << 8;
                // Action 2: add the 16-bit offset.
                if self.pmode >> 5 & 3 == 2 {
                    self.add_base(self.offset_value());
                }
            }
            0x4816 => self.step = self.step & 0xFF00 | v as u16,
            0x4817 => self.step = self.step & 0x00FF | (v as u16) << 8,
            0x4818 => self.pmode = v & 0x7F,
            0x4820..=0x482D => {
                self.alu[(a - 0x4820) as usize] = v;
                match a {
                    0x4825 => self.multiply(),
                    0x4827 => self.divide(),
                    _ => {}
                }
            }
            0x482E => self.signed = v & 1 != 0,
            0x4830 => self.sram_on = v,
            0x4831..=0x4833 => self.banks[(a - 0x4831) as usize] = v,
            0x4834 => self.r4834 = v,
            0x4840 => {
                if let Some(r) = self.rtc.as_mut() {
                    r.select(v & 1 != 0);
                }
            }
            0x4841 => {
                if let Some(r) = self.rtc.as_mut() {
                    r.write(v);
                }
            }
            _ => {}
        }
    }
}

impl Coprocessor for Spc7110 {
    fn read(&mut self, addr: u32, mem: &mut CartMem) -> Option<u8> {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank & 0x40 == 0 {
            return match a {
                0x4800..=0x4842 => Some(self.reg_read(a, mem.rom)),
                0x6000..=0x7FFF => Some(if self.sram_on & 0x80 != 0 && !mem.sram.is_empty() {
                    mem.sram[(a as usize - 0x6000) % mem.sram.len()]
                } else {
                    0
                }),
                0x8000..=0xFFFF => Some(Self::program(mem.rom, bank, a)),
                _ => None,
            };
        }
        if bank == 0x50 {
            return Some(self.stream(mem.rom));
        }
        let hb = bank | 0x80;
        Some(if hb < 0xD0 {
            Self::program(mem.rom, hb, a)
        } else {
            let block = self.banks[(hb >> 4) as usize - 0xD] as u32 & 7;
            Self::data(mem.rom, block << 20 | ((hb as u32 & 0xF) << 16) | a as u32)
        })
    }

    fn write(&mut self, addr: u32, v: u8, mem: &mut CartMem) -> bool {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank & 0x40 != 0 {
            return true; // ROM
        }
        match a {
            0x4800..=0x4842 => self.reg_write(a, v, mem.rom),
            0x6000..=0x7FFF => {
                if self.sram_on & 0x80 != 0 && !mem.sram.is_empty() {
                    let n = mem.sram.len();
                    mem.sram[(a as usize - 0x6000) % n] = v;
                }
            }
            0x8000..=0xFFFF => {}
            _ => return false,
        }
        true
    }

    fn catch_up(&mut self, master: u64, _mem: &mut CartMem) {
        let dt = master.saturating_sub(self.last);
        self.last = master;
        if let Some(r) = self.rtc.as_mut() {
            r.advance(dt);
        }
    }

    fn reset(&mut self) {
        let rtc = self.rtc.take();
        let last = self.last;
        *self = Spc7110::new(rtc);
        self.last = last;
    }

    /// The RTC's registers and the host time they were saved at.
    fn battery(&self) -> Option<Vec<u8>> {
        let r = self.rtc.as_ref()?;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let mut v = r.regs.to_vec();
        v.extend_from_slice(&now.to_le_bytes());
        Some(v)
    }

    fn set_battery(&mut self, data: &[u8]) {
        let Some(r) = self.rtc.as_mut() else {
            return;
        };
        if data.len() < 24 {
            return;
        }
        r.regs.copy_from_slice(&data[..16]);
        let then = u64::from_le_bytes(data[16..24].try_into().unwrap());
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        // Catch up the time spent switched off (bounded to a year).
        for _ in 0..now.saturating_sub(then).min(366 * 86400) {
            r.tick();
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u32(self.dir_base);
        w.u8(self.dir_index);
        w.u16(self.skip);
        w.u8(self.r4807);
        w.u8(self.r4808);
        w.u16(self.length);
        w.u8(self.dmode);
        w.u8(self.status);
        w.bool(self.dec.is_some());
        if let Some(d) = &self.dec {
            d.save(w);
        }
        w.u32(self.base);
        w.u16(self.offset);
        w.u16(self.step);
        w.u8(self.pmode);
        w.bytes(&self.alu);
        w.bool(self.signed);
        w.u8(self.sram_on);
        w.bytes(&self.banks);
        w.u8(self.r4834);
        w.u64(self.last);
        w.bool(self.rtc.is_some());
        if let Some(r) = &self.rtc {
            r.save(w);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.dir_base = r.u32()?;
        self.dir_index = r.u8()?;
        self.skip = r.u16()?;
        self.r4807 = r.u8()?;
        self.r4808 = r.u8()?;
        self.length = r.u16()?;
        self.dmode = r.u8()?;
        self.status = r.u8()?;
        self.dec = if r.bool()? {
            Some(Decomp::load(r)?)
        } else {
            None
        };
        self.base = r.u32()?;
        self.offset = r.u16()?;
        self.step = r.u16()?;
        self.pmode = r.u8()?;
        r.bytes_into(&mut self.alu)?;
        self.signed = r.bool()?;
        self.sram_on = r.u8()?;
        r.bytes_into(&mut self.banks)?;
        self.r4834 = r.u8()?;
        self.last = r.u64()?;
        let has = r.bool()?;
        match (has, self.rtc.as_mut()) {
            (true, Some(rtc)) => rtc.load(r)?,
            (false, None) => {}
            _ => return Err("SPC7110: RTC presence differs from the savestate".into()),
        }
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "SPC7110 banks={:02X?} sram={:02X} dir={:06X}+{:02X} dmode={:02X} port={:06X}+{:04X} pmode={:02X}{}",
            self.banks,
            self.sram_on,
            self.dir_base,
            self.dir_index,
            self.dmode,
            self.base,
            self.offset,
            self.pmode,
            if self.rtc.is_some() { " +RTC" } else { "" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1 MiB program ROM + 2 MiB data ROM with an addressable pattern.
    fn rom() -> Vec<u8> {
        (0..0x30_0000usize)
            .map(|i| (i ^ i >> 8 ^ i >> 16) as u8)
            .collect()
    }

    fn data_at(rom: &[u8], off: usize) -> u8 {
        rom[PROGRAM + off]
    }

    fn rd(c: &mut Spc7110, rom: &[u8], sram: &mut [u8], addr: u32) -> u8 {
        c.read(addr, &mut CartMem { rom, sram }).unwrap()
    }

    fn wr(c: &mut Spc7110, rom: &[u8], sram: &mut [u8], addr: u32, v: u8) {
        assert!(c.write(addr, v, &mut CartMem { rom, sram }));
    }

    #[test]
    fn memory_map_and_bank_registers() {
        let rom = rom();
        let mut sram = vec![0u8; 0x2000];
        let mut c = Spc7110::new(None);
        assert_eq!(rd(&mut c, &rom, &mut sram, 0xC1_2345), rom[0x1_2345]);
        assert_eq!(rd(&mut c, &rom, &mut sram, 0x41_2345), rom[0x1_2345]);
        assert_eq!(rd(&mut c, &rom, &mut sram, 0x0F_8000), rom[0xF_8000]);
        assert_eq!(rd(&mut c, &rom, &mut sram, 0xD0_0010), data_at(&rom, 0x10));
        assert_eq!(
            rd(&mut c, &rom, &mut sram, 0xE3_0000),
            data_at(&rom, 0x13_0000)
        );
        // F0-FF default to block 2 of a 2 MiB data ROM: mirrors block 0.
        assert_eq!(rd(&mut c, &rom, &mut sram, 0xF0_0001), data_at(&rom, 1));
        wr(&mut c, &rom, &mut sram, 0x4831, 1);
        assert_eq!(
            rd(&mut c, &rom, &mut sram, 0xD0_0010),
            data_at(&rom, 0x10_0010)
        );
        // SRAM is gated by $4830 bit 7.
        wr(&mut c, &rom, &mut sram, 0x00_6000, 0x55);
        assert_eq!(sram[0], 0);
        wr(&mut c, &rom, &mut sram, 0x4830, 0x80);
        wr(&mut c, &rom, &mut sram, 0x30_6001, 0x55);
        assert_eq!(rd(&mut c, &rom, &mut sram, 0x80_6001), 0x55);
    }

    #[test]
    fn multiply_and_divide() {
        let rom = rom();
        let mut s = [];
        let mut c = Spc7110::new(None);
        let mut set = |c: &mut Spc7110, at: u16, bytes: &[u8]| {
            for (i, &b) in bytes.iter().enumerate() {
                wr(c, &rom, &mut s, 0x4820 + at as u32 + i as u32, b);
            }
        };
        set(&mut c, 0, &[0x34, 0x12]);
        set(&mut c, 4, &[0x78, 0x56]);
        assert_eq!(
            u32::from_le_bytes(c.alu[8..12].try_into().unwrap()),
            0x1234 * 0x5678
        );
        c.signed = true;
        set(&mut c, 0, &[0xFE, 0xFF]); // -2
        set(&mut c, 4, &[0x03, 0x00]);
        assert_eq!(
            u32::from_le_bytes(c.alu[8..12].try_into().unwrap()) as i32,
            -6
        );
        // -100 / 7 = -14 r -2.
        set(&mut c, 0, &(-100i32).to_le_bytes());
        set(&mut c, 6, &[7, 0]);
        assert_eq!(
            u32::from_le_bytes(c.alu[8..12].try_into().unwrap()) as i32,
            -14
        );
        assert_eq!(c.alu_u16(12) as i16, -2);
        c.signed = false;
        set(&mut c, 0, &100_000u32.to_le_bytes());
        set(&mut c, 6, &[7, 0]);
        assert_eq!(u32::from_le_bytes(c.alu[8..12].try_into().unwrap()), 14285);
        assert_eq!(c.alu_u16(12), 5);
        // Division by zero: quotient 0, remainder = dividend low half.
        set(&mut c, 0, &0x1234_5678u32.to_le_bytes());
        set(&mut c, 6, &[0, 0]);
        assert_eq!(u32::from_le_bytes(c.alu[8..12].try_into().unwrap()), 0);
        assert_eq!(c.alu_u16(12), 0x5678);
    }

    #[test]
    fn direct_port_modes() {
        let rom = rom();
        let mut s = [];
        let mut c = Spc7110::new(None);
        let base = 0x01_2340u32;
        for (i, b) in base.to_le_bytes()[..3].iter().enumerate() {
            wr(&mut c, &rom, &mut s, 0x4811 + i as u32, *b);
        }
        // Mode 0: read base, step +1.
        assert_eq!(rd(&mut c, &rom, &mut s, 0x4810), data_at(&rom, 0x1_2340));
        assert_eq!(rd(&mut c, &rom, &mut s, 0x4810), data_at(&rom, 0x1_2341));
        assert_eq!(c.base, 0x1_2342);
        // Step value, sign-extended: -2.
        wr(&mut c, &rom, &mut s, 0x4816, 0xFE);
        wr(&mut c, &rom, &mut s, 0x4817, 0xFF);
        wr(&mut c, &rom, &mut s, 0x4818, 0x05);
        rd(&mut c, &rom, &mut s, 0x4810);
        assert_eq!(c.base, 0x1_2340);
        // Offset read, step applied to the offset (+3, zero-extended).
        wr(&mut c, &rom, &mut s, 0x4816, 3);
        wr(&mut c, &rom, &mut s, 0x4817, 0);
        wr(&mut c, &rom, &mut s, 0x4818, 0x13);
        wr(&mut c, &rom, &mut s, 0x4814, 0x10);
        wr(&mut c, &rom, &mut s, 0x4815, 0x00);
        assert_eq!(rd(&mut c, &rom, &mut s, 0x4810), data_at(&rom, 0x1_2350));
        assert_eq!((c.base, c.offset), (0x1_2340, 0x13));
        // $481A reads base+offset; action 3 then adds the offset.
        wr(&mut c, &rom, &mut s, 0x4818, 0x60);
        assert_eq!(rd(&mut c, &rom, &mut s, 0x481A), data_at(&rom, 0x1_2353));
        assert_eq!(c.base, 0x1_2353);
        // Action 1: 8-bit signed add on the $4814 write.
        wr(&mut c, &rom, &mut s, 0x4818, 0x28);
        wr(&mut c, &rom, &mut s, 0x4814, 0xFD);
        assert_eq!(c.base, 0x1_2350);
        // Action 2: 16-bit add on the $4815 write.
        wr(&mut c, &rom, &mut s, 0x4818, 0x40);
        wr(&mut c, &rom, &mut s, 0x4814, 0x00);
        wr(&mut c, &rom, &mut s, 0x4815, 0x01);
        assert_eq!(c.base, 0x1_2450);
    }

    /// The documented mode-0 example as a directory entry in a data ROM.
    #[test]
    fn decompression_through_the_ports() {
        let plain = b"Test123.ABCDABCDAAAAAAAAaaaabbbbccccdddd7654321076543210.Test123";
        let packed = [
            0x68u8, 0x91, 0x36, 0x15, 0xF8, 0xBF, 0x42, 0x35, 0x2F, 0x67, 0x3D, 0xB7, 0xAA, 0x05,
            0xB4, 0xF7, 0x70, 0x7A, 0x26, 0x20, 0xEA, 0x58, 0x2C, 0x09, 0x61, 0x00, 0xC5, 0x00,
            0x8C, 0x6F, 0xFF, 0xD1, 0x42, 0x9D, 0xEE, 0x7F, 0x72, 0x87, 0xDF, 0xD6, 0x5F, 0x92,
            0x65, 0x00, 0x00,
        ];
        let mut rom = vec![0u8; 0x20_0000];
        // Directory at data 0x1000, entry 2 -> mode 0, stream at 0x02_3456.
        rom[PROGRAM + 0x1008..PROGRAM + 0x100C].copy_from_slice(&[0x00, 0x02, 0x34, 0x56]);
        rom[PROGRAM + 0x2_3456..PROGRAM + 0x2_3456 + packed.len()].copy_from_slice(&packed);
        let mut s = [];
        let mut c = Spc7110::new(None);
        for (a, v) in [
            (0x4801, 0x00),
            (0x4802, 0x10),
            (0x4803, 0x00),
            (0x4804, 2),
            (0x4809, 64),
            (0x480A, 0),
            (0x4805, 0),
            (0x4806, 0),
        ] {
            wr(&mut c, &rom, &mut s, a, v);
        }
        assert_eq!(rd(&mut c, &rom, &mut s, 0x480C) & 0x80, 0x80);
        let mut out: Vec<u8> = (0..32).map(|_| rd(&mut c, &rom, &mut s, 0x4800)).collect();
        out.extend((0..32).map(|i| rd(&mut c, &rom, &mut s, 0x50_0000 + i)));
        assert_eq!(&out[..], &plain[..]);
        assert_eq!(c.length, 32, "only $4800 reads count down");
        // Mode bit 1 + offset: skip the first 8 bytes.
        wr(&mut c, &rom, &mut s, 0x480B, 2);
        wr(&mut c, &rom, &mut s, 0x4805, 8);
        wr(&mut c, &rom, &mut s, 0x4806, 0);
        assert_eq!(rd(&mut c, &rom, &mut s, 0x4800), b'A');
    }

    #[test]
    fn rtc_ports_and_state_round_trip() {
        let rom = rom();
        let mut s = [];
        let mut c = Spc7110::new(Some(Rtc::new(1000)));
        c.rtc.as_mut().unwrap().set_time(95, 12, 31, 6, 23, 59, 58);
        wr(&mut c, &rom, &mut s, 0x4840, 1);
        wr(&mut c, &rom, &mut s, 0x4841, 0xC);
        wr(&mut c, &rom, &mut s, 0x4841, 0x0);
        assert_eq!(rd(&mut c, &rom, &mut s, 0x4842), 0x80);
        assert_eq!(rd(&mut c, &rom, &mut s, 0x4841), 8);
        assert_eq!(rd(&mut c, &rom, &mut s, 0x4841), 5);
        wr(&mut c, &rom, &mut s, 0x4840, 0);
        c.catch_up(
            1000,
            &mut CartMem {
                rom: &rom,
                sram: &mut s,
            },
        );
        assert_eq!(c.rtc.as_ref().unwrap().regs[0], 9);
        // Savestate round trip mid-decompression.
        let mut w = Writer::new();
        wr(&mut c, &rom, &mut s, 0x4831, 1);
        c.dec = Some(Decomp::new(1, 0x10, 0x4B));
        c.save(&mut w);
        let mut d = Spc7110::new(Some(Rtc::new(1000)));
        d.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(
            (d.banks, d.rtc.as_ref().unwrap().regs, d.last),
            (c.banks, c.rtc.as_ref().unwrap().regs, 1000)
        );
        assert!(d.dec.is_some());
        assert!(Spc7110::new(None).load(&mut Reader::new(&w.buf)).is_err());
    }

    #[test]
    fn host_time_conversion() {
        // 2024-02-29 12:34:56 UTC, a Thursday.
        assert_eq!(civil(1_709_210_096), (24, 2, 29, 3, 12, 34, 56));
        assert_eq!(civil(0), (70, 1, 1, 3, 0, 0, 0));
    }
}
