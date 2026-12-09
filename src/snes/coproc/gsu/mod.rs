//! Super FX (Mario chip / GSU-1 / GSU-2): a 16-bit RISC coprocessor
//! with sixteen registers, a 512-byte instruction cache, a one-byte
//! ROM read buffer and a plot unit that draws pixels straight into
//! cartridge RAM as SNES bitplane characters.
//!
//! The S-CPU sees the register file at $3000-$30FF and the cache at
//! $3100-$32FF; ROM is LoROM in banks $00-$3F and linear 64 KiB banks
//! in $40-$5F; work RAM sits in $70-$71 (first 8 KiB mirrored at
//! $6000-$7FFF). While the chip runs and owns ROM (SCMR.RON) the S-CPU
//! reads fixed vector-like bytes instead of ROM; while it owns RAM
//! (SCMR.RAN) S-CPU RAM accesses are dropped.

mod exec;
mod plot;
#[cfg(test)]
mod tests;

use super::{CartMem, Coprocessor};
use crate::snes::cart::{Cart, mirror};
use aruan_snap::{Reader, Result, Writer};

/// SFR bits.
pub mod sfr {
    pub const Z: u16 = 0x0002;
    pub const CY: u16 = 0x0004;
    pub const S: u16 = 0x0008;
    pub const OV: u16 = 0x0010;
    pub const G: u16 = 0x0020;
    pub const R: u16 = 0x0040;
    pub const ALT1: u16 = 0x0100;
    pub const ALT2: u16 = 0x0200;
    pub const IL: u16 = 0x0400;
    pub const IH: u16 = 0x0800;
    pub const B: u16 = 0x1000;
    pub const IRQ: u16 = 0x8000;
}

/// SCMR bits.
const SCMR_RAN: u8 = 0x08;
const SCMR_RON: u8 = 0x10;
/// CFGR bits.
const CFGR_IRQ_MASK: u8 = 0x80;
const CFGR_FAST_MUL: u8 = 0x20;

/// Bytes the S-CPU reads from ROM while the GSU owns it, by address
/// bits 0-3: the native vectors land on $0100 (BRK/ABORT/...),
/// $0104 (COP), $0108 (NMI) and $010C (IRQ) in WRAM.
const ROM_LOCKOUT: [u8; 16] = [
    0x00, 0x01, 0x00, 0x01, 0x04, 0x01, 0x00, 0x01, 0x00, 0x01, 0x08, 0x01, 0x00, 0x01, 0x0C, 0x01,
];

/// One 8-pixel row segment of the plot unit.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct PixelRow {
    pub x: u8,
    pub y: u8,
    pub px: [u8; 8],
    /// Written pixels, bit 7 = leftmost.
    pub mask: u8,
}

pub struct Gsu {
    rom: Vec<u8>,
    ram: Vec<u8>,
    battery: bool,

    pub(crate) r: [u16; 16],
    // SFR
    pub(crate) z: bool,
    pub(crate) cy: bool,
    pub(crate) s: bool,
    pub(crate) ov: bool,
    pub(crate) go: bool,
    pub(crate) irq: bool,
    /// ALT1 = bit 0, ALT2 = bit 1.
    pub(crate) alt: u8,
    /// WITH seen: the next TO / FROM is a MOVE / MOVES.
    pub(crate) b: bool,
    pub(crate) src: u8,
    pub(crate) dst: u8,

    pub(crate) pbr: u8,
    pub(crate) rombr: u8,
    pub(crate) rambr: u8,
    pub(crate) cbr: u16,
    pub(crate) scbr: u8,
    pub(crate) scmr: u8,
    pub(crate) colr: u8,
    pub(crate) por: u8,
    pub(crate) cfgr: u8,
    pub(crate) clsr: u8,
    pub(crate) bramr: u8,
    vcr: u8,

    /// Prefetched opcode byte (the one at R15 - 1).
    pub(crate) pipe: u8,
    /// The executing instruction wrote R15 (a jump: the prefetched
    /// byte still runs, then fetching resumes at the new R15).
    pub(crate) jumped: bool,

    pub(crate) cache: [u8; 512],
    /// Valid bit per 16-byte line.
    pub(crate) cache_valid: u32,

    /// ROM buffer: the byte at ROMBR:R14, ready at `rom_ready`.
    pub(crate) rom_buf: u8,
    pub(crate) rom_ready: u64,
    /// Last RAM word address (SBK target).
    pub(crate) ram_addr: u16,

    pub(crate) primary: PixelRow,
    pub(crate) secondary: PixelRow,

    /// GSU time in S-CPU master clocks.
    pub(crate) clock: u64,
}

pub fn create(cart: &Cart) -> std::result::Result<Box<dyn Coprocessor>, String> {
    Ok(Box::new(Gsu::from_cart(cart)))
}

impl Gsu {
    pub fn from_cart(cart: &Cart) -> Gsu {
        let rom = &cart.rom;
        // Expansion header (maker code $33): RAM size at $FFBD.
        let ext_ram = (rom.len() > 0x7FDA && rom[0x7FDA] == 0x33 && (1..=7).contains(&rom[0x7FBD]))
            .then(|| 1024usize << rom[0x7FBD]);
        let ram = ext_ram.unwrap_or(if cart.sram >= 0x8000 {
            cart.sram.min(0x20000)
        } else {
            0x8000
        });
        // The 16 Mbit boards (Yoshi's Island, Doom, ...) carry the GSU-2.
        let vcr = if rom.len() > 0x10_0000 { 4 } else { 1 };
        Gsu::new(rom.clone(), ram, vcr, cart.battery)
    }

    pub fn new(rom: Vec<u8>, ram_size: usize, vcr: u8, battery: bool) -> Gsu {
        Gsu {
            rom,
            ram: vec![0; ram_size.max(1)],
            battery,
            r: [0; 16],
            z: false,
            cy: false,
            s: false,
            ov: false,
            go: false,
            irq: false,
            alt: 0,
            b: false,
            src: 0,
            dst: 0,
            pbr: 0,
            rombr: 0,
            rambr: 0,
            cbr: 0,
            scbr: 0,
            scmr: 0,
            colr: 0,
            por: 0,
            cfgr: 0,
            clsr: 0,
            bramr: 0,
            vcr,
            pipe: 0x01,
            jumped: false,
            cache: [0; 512],
            cache_valid: 0,
            rom_buf: 0,
            rom_ready: 0,
            ram_addr: 0,
            primary: PixelRow::default(),
            secondary: PixelRow::default(),
            clock: 0,
        }
    }

    pub(crate) fn sfr(&self) -> u16 {
        let mut v = 0;
        for (f, bit) in [
            (self.z, sfr::Z),
            (self.cy, sfr::CY),
            (self.s, sfr::S),
            (self.ov, sfr::OV),
            (self.go, sfr::G),
            (self.rom_ready > self.clock, sfr::R),
            (self.alt & 1 != 0, sfr::ALT1),
            (self.alt & 2 != 0, sfr::ALT2),
            (self.b, sfr::B),
            (self.irq, sfr::IRQ),
        ] {
            if f {
                v |= bit;
            }
        }
        v
    }

    fn set_sfr(&mut self, v: u16) {
        self.z = v & sfr::Z != 0;
        self.cy = v & sfr::CY != 0;
        self.s = v & sfr::S != 0;
        self.ov = v & sfr::OV != 0;
        self.alt = ((v & sfr::ALT1 != 0) as u8) | ((v & sfr::ALT2 != 0) as u8) << 1;
        self.b = v & sfr::B != 0;
        self.irq = v & sfr::IRQ != 0;
    }

    /// S-CPU write of the GO bit.
    fn set_go(&mut self, go: bool) {
        if !go {
            // Clearing GO stops the GSU and drops the cache.
            self.go = false;
            self.cbr = 0;
            self.cache_valid = 0;
        } else if !self.go {
            self.start();
        }
    }

    /// GSU clock: 21.477 MHz with CLSR set, else half that.
    pub(crate) fn tick(&mut self, cycles: u64) {
        self.clock += if self.clsr & 1 != 0 {
            cycles
        } else {
            cycles * 2
        };
    }

    /// Master clocks of one ROM / RAM access.
    pub(crate) fn mem_clocks(&self) -> u64 {
        if self.clsr & 1 != 0 { 5 } else { 6 }
    }

    pub(crate) fn rom_byte(&self, bank: u8, addr: u16) -> u8 {
        let off = if bank & 0x40 == 0 {
            ((bank as usize & 0x3F) << 15) | (addr as usize & 0x7FFF)
        } else {
            ((bank as usize & 0x1F) << 16) | addr as usize
        };
        self.rom
            .get(mirror(off, self.rom.len()))
            .copied()
            .unwrap_or(0)
    }

    pub(crate) fn ram_index(&self, bank: u8, addr: u16) -> usize {
        (((bank as usize & 1) << 16) | addr as usize) % self.ram.len()
    }

    /// A GSU bus read: ROM in $00-$5F, RAM in $70-$71.
    pub(crate) fn bus_read(&self, bank: u8, addr: u16) -> u8 {
        let bank = bank & 0x7F;
        if bank < 0x60 {
            self.rom_byte(bank, addr)
        } else {
            self.ram[self.ram_index(bank, addr)]
        }
    }

    pub(crate) fn ram_read(&mut self, addr: u16) -> u8 {
        self.clock += self.mem_clocks();
        self.ram[self.ram_index(self.rambr, addr)]
    }

    pub(crate) fn ram_write(&mut self, addr: u16, v: u8) {
        self.clock += self.mem_clocks();
        let i = self.ram_index(self.rambr, addr);
        self.ram[i] = v;
    }

    /// Words: the high byte lives at the address with bit 0 flipped.
    pub(crate) fn ram_read_word(&mut self, addr: u16) -> u16 {
        self.ram_addr = addr;
        let lo = self.ram_read(addr);
        let hi = self.ram_read(addr ^ 1);
        u16::from_le_bytes([lo, hi])
    }

    pub(crate) fn ram_write_word(&mut self, addr: u16, v: u16) {
        self.ram_addr = addr;
        self.ram_write(addr, v as u8);
        self.ram_write(addr ^ 1, (v >> 8) as u8);
    }

    /// R14 changed: the ROM buffer reloads from ROMBR:R14.
    pub(crate) fn rom_reload(&mut self) {
        self.rom_buf = self.bus_read(self.rombr, self.r[14]);
        self.rom_ready = self.clock + self.mem_clocks();
    }

    /// The ROM buffer's byte, waiting for a pending read.
    pub(crate) fn rom_take(&mut self) -> u8 {
        if self.rom_ready > self.clock {
            self.clock = self.rom_ready;
        }
        self.rom_buf
    }

    /// Fetch the opcode byte at PBR:R15, through the cache when R15 is
    /// inside the 512-byte window at CBR.
    pub(crate) fn fetch(&mut self) -> u8 {
        let a = self.r[15];
        let d = a.wrapping_sub(self.cbr);
        if d < 0x200 {
            let line = (d >> 4) as u32;
            if self.cache_valid & (1 << line) == 0 {
                let base = self.cbr.wrapping_add((line as u16) << 4);
                for i in 0..16u16 {
                    self.cache[(line as usize) * 16 + i as usize] =
                        self.bus_read(self.pbr, base.wrapping_add(i));
                }
                self.clock += 16 * self.mem_clocks();
                self.cache_valid |= 1 << line;
            }
            self.tick(1);
            self.cache[d as usize]
        } else {
            self.clock += self.mem_clocks();
            self.bus_read(self.pbr, a)
        }
    }

    /// The next opcode fetch can proceed: it hits a valid cache line,
    /// or the GSU owns the bus it reads (SCMR.RON for ROM, RAN for RAM).
    fn fetch_ready(&self) -> bool {
        let d = self.r[15].wrapping_sub(self.cbr);
        if d < 0x200 && self.cache_valid & (1 << (d >> 4)) != 0 {
            return true;
        }
        let own = if self.pbr & 0x7F < 0x60 {
            SCMR_RON
        } else {
            SCMR_RAN
        };
        self.scmr & own != 0
    }

    /// GO: fill the pipeline from PBR:R15 and run.
    fn start(&mut self) {
        self.go = true;
        self.jumped = false;
        self.pipe = self.fetch();
        self.r[15] = self.r[15].wrapping_add(1);
    }

    pub(crate) fn stop(&mut self) {
        self.go = false;
        self.irq = true;
        self.plot_flush();
    }

    /// Run until `master` (or STOP).
    pub fn run_to(&mut self, master: u64) {
        while self.go && self.clock < master {
            if !self.fetch_ready() {
                // Waiting for the S-CPU to hand the bus back.
                self.clock = master;
                return;
            }
            self.step();
        }
        if !self.go && self.clock < master {
            self.clock = master;
        }
    }

    fn reg_read(&mut self, a: u16) -> Option<u8> {
        Some(match a {
            0x3000..=0x301F => {
                let r = self.r[(a as usize >> 1) & 15];
                if a & 1 == 0 { r as u8 } else { (r >> 8) as u8 }
            }
            0x3030 => self.sfr() as u8,
            0x3031 => {
                let v = (self.sfr() >> 8) as u8;
                self.irq = false;
                v
            }
            0x3033 => self.bramr,
            0x3034 => self.pbr,
            0x3036 => self.rombr,
            0x3037 => self.cfgr,
            0x3038 => self.scbr,
            0x3039 => self.clsr,
            0x303A => self.scmr,
            0x303B => self.vcr,
            0x303C => self.rambr,
            0x303E => self.cbr as u8,
            0x303F => (self.cbr >> 8) as u8,
            0x3100..=0x32FF => self.cache[(a - 0x3100) as usize],
            _ if a <= 0x30FF => 0,
            _ => return None,
        })
    }

    fn reg_write(&mut self, a: u16, v: u8) -> bool {
        match a {
            0x3000..=0x301F => {
                let n = (a as usize >> 1) & 15;
                if a & 1 == 0 {
                    self.r[n] = (self.r[n] & 0xFF00) | v as u16;
                } else {
                    self.r[n] = (self.r[n] & 0x00FF) | (v as u16) << 8;
                    if n == 14 {
                        self.rom_reload();
                    }
                    if n == 15 {
                        self.start();
                    }
                }
            }
            0x3030 => {
                self.set_sfr((self.sfr() & 0xFF00) | v as u16);
                self.set_go(v as u16 & sfr::G != 0);
            }
            0x3031 => self.set_sfr((self.sfr() & 0x00FF) | (v as u16) << 8),
            0x3033 => self.bramr = v & 1,
            0x3034 => self.pbr = v & 0x7F,
            0x3037 => self.cfgr = v,
            0x3038 => self.scbr = v,
            0x3039 => self.clsr = v & 1,
            0x303A => self.scmr = v,
            0x3100..=0x32FF => {
                let i = (a - 0x3100) as usize;
                self.cache[i] = v;
                if i & 15 == 15 {
                    self.cache_valid |= 1 << (i >> 4);
                }
            }
            _ if a <= 0x30FF => {}
            _ => return false,
        }
        true
    }

    fn rom_locked(&self) -> bool {
        self.go && self.scmr & SCMR_RON != 0
    }

    fn ram_locked(&self) -> bool {
        self.go && self.scmr & SCMR_RAN != 0
    }

    /// Where an S-CPU address lands.
    fn decode(addr: u32) -> Target {
        let bank = (addr >> 16) as u8 & 0x7F;
        let a = addr as u16;
        match bank {
            0x00..=0x3F => match a {
                0x3000..=0x32FF => Target::Reg(a),
                0x6000..=0x7FFF => Target::Ram(0, a & 0x1FFF),
                0x8000..=0xFFFF => Target::Rom(bank, a),
                _ => Target::None,
            },
            0x40..=0x5F => Target::Rom(bank, a),
            0x70 | 0x71 => Target::Ram(bank, a),
            _ => Target::None,
        }
    }

    pub fn ram(&self) -> &[u8] {
        &self.ram
    }
}

enum Target {
    Reg(u16),
    Rom(u8, u16),
    Ram(u8, u16),
    None,
}

impl Coprocessor for Gsu {
    fn read(&mut self, addr: u32, _mem: &mut CartMem) -> Option<u8> {
        match Gsu::decode(addr) {
            Target::Reg(a) => self.reg_read(a),
            Target::Rom(bank, a) => Some(if self.rom_locked() {
                ROM_LOCKOUT[a as usize & 15]
            } else {
                self.rom_byte(bank, a)
            }),
            Target::Ram(bank, a) => Some(if self.ram_locked() {
                0
            } else {
                self.ram[self.ram_index(bank, a)]
            }),
            Target::None => None,
        }
    }

    fn write(&mut self, addr: u32, v: u8, _mem: &mut CartMem) -> bool {
        match Gsu::decode(addr) {
            Target::Reg(a) => self.reg_write(a, v),
            Target::Rom(..) => true,
            Target::Ram(bank, a) => {
                if !self.ram_locked() {
                    let i = self.ram_index(bank, a);
                    self.ram[i] = v;
                }
                true
            }
            Target::None => false,
        }
    }

    fn catch_up(&mut self, master: u64, _mem: &mut CartMem) {
        self.run_to(master);
    }

    fn irq(&self) -> bool {
        self.irq && self.cfgr & CFGR_IRQ_MASK == 0
    }

    fn reset(&mut self) {
        let clock = self.clock;
        let mut fresh = Gsu::new(std::mem::take(&mut self.rom), 0, self.vcr, self.battery);
        fresh.ram = std::mem::take(&mut self.ram);
        fresh.clock = clock;
        *self = fresh;
    }

    fn battery(&self) -> Option<Vec<u8>> {
        self.battery.then(|| self.ram.clone())
    }

    fn set_battery(&mut self, data: &[u8]) {
        if self.battery {
            let n = data.len().min(self.ram.len());
            self.ram[..n].copy_from_slice(&data[..n]);
        }
    }

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.ram);
        w.u16s(&self.r);
        for f in [
            self.z,
            self.cy,
            self.s,
            self.ov,
            self.go,
            self.irq,
            self.b,
            self.jumped,
        ] {
            w.bool(f);
        }
        for v in [
            self.alt,
            self.src,
            self.dst,
            self.pbr,
            self.rombr,
            self.rambr,
            self.scbr,
            self.scmr,
            self.colr,
            self.por,
            self.cfgr,
            self.clsr,
            self.bramr,
            self.pipe,
            self.rom_buf,
        ] {
            w.u8(v);
        }
        w.u16(self.cbr);
        w.u16(self.ram_addr);
        w.bytes(&self.cache);
        w.u32(self.cache_valid);
        w.u64(self.rom_ready);
        w.u64(self.clock);
        for p in [&self.primary, &self.secondary] {
            w.u8(p.x);
            w.u8(p.y);
            w.u8(p.mask);
            w.bytes(&p.px);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.ram)?;
        r.u16s_into(&mut self.r)?;
        for f in [
            &mut self.z,
            &mut self.cy,
            &mut self.s,
            &mut self.ov,
            &mut self.go,
            &mut self.irq,
            &mut self.b,
            &mut self.jumped,
        ] {
            *f = r.bool()?;
        }
        for v in [
            &mut self.alt,
            &mut self.src,
            &mut self.dst,
            &mut self.pbr,
            &mut self.rombr,
            &mut self.rambr,
            &mut self.scbr,
            &mut self.scmr,
            &mut self.colr,
            &mut self.por,
            &mut self.cfgr,
            &mut self.clsr,
            &mut self.bramr,
            &mut self.pipe,
            &mut self.rom_buf,
        ] {
            *v = r.u8()?;
        }
        self.alt &= 3;
        self.src &= 15;
        self.dst &= 15;
        self.cbr = r.u16()?;
        self.ram_addr = r.u16()?;
        r.bytes_into(&mut self.cache)?;
        self.cache_valid = r.u32()?;
        self.rom_ready = r.u64()?;
        self.clock = r.u64()?;
        for p in [&mut self.primary, &mut self.secondary] {
            p.x = r.u8()?;
            p.y = r.u8()?;
            p.mask = r.u8()?;
            r.bytes_into(&mut p.px)?;
        }
        Ok(())
    }

    fn describe(&self) -> String {
        let regs: Vec<String> = self
            .r
            .iter()
            .enumerate()
            .map(|(i, v)| format!("r{i} {v:04X}"))
            .collect();
        format!(
            "GSU v{} {} ram {}K sfr {:04X} pbr {:02X} rombr {:02X} rambr {:02X} cbr {:04X} scbr {:02X} scmr {:02X} por {:02X} colr {:02X} cfgr {:02X} clsr {}\n{}",
            self.vcr,
            if self.go { "running" } else { "stopped" },
            self.ram.len() / 1024,
            self.sfr(),
            self.pbr,
            self.rombr,
            self.rambr,
            self.cbr,
            self.scbr,
            self.scmr,
            self.por,
            self.colr,
            self.cfgr,
            self.clsr,
            regs.join(" ")
        )
    }
}
