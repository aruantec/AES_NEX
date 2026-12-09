//! SA-1: a second 65C816 at 10.74 MHz on the cartridge, with 2 KiB of
//! on-chip I-RAM, the Super MMC (four switchable 1 MiB ROM blocks),
//! BW-RAM (the cartridge's battery RAM, also seen as a 2/4-bit pixel
//! buffer), an H/V timer, a multiply / divide / accumulate unit, a
//! variable-length bit reader and a DMA unit that also converts
//! bitmaps into SNES tiles.
//!
//! The chip's CPU runs ahead lazily: every S-CPU access to the chip
//! first brings it up to the S-CPU's master clock. One SA-1 cycle is two
//! master clocks; BW-RAM cycles take two of those, and a ROM / BW-RAM
//! access waits while the S-CPU holds the same chip.

mod dma;
mod math;
mod timer;

#[cfg(test)]
mod tests;

use super::{CartMem, Coprocessor};
use crate::snes::cart::{Cart, mirror};
use aruan_65816::Cpu;
use aruan_snap::{Reader, Result, Writer};
use math::Math;
use timer::Timer;

/// Master clocks per SA-1 cycle.
const CYCLE: u64 = 2;
/// How long one S-CPU cartridge access keeps ROM / BW-RAM busy.
const SNES_HOLD: u64 = 8;
const VERSION: u8 = 0x23;

/// BW-RAM when the header names none.
const FALLBACK_BWRAM: usize = 0x2000;

/// What an address selects, from either CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    Iram(usize),
    Reg(u16),
    /// BW-RAM byte offset (not yet wrapped to the RAM size).
    Bw(usize),
    /// Pixel index in the 2/4-bit bitmap view of BW-RAM.
    Pixel(usize),
    Rom(usize),
    Open,
}

/// Interrupt flag bits.
mod irq {
    /// SFR / CFR: IRQ from the other CPU.
    pub const CPU: u8 = 0x80;
    /// SFR: character conversion DMA ready.
    pub const CHAR: u8 = 0x20;
    /// CFR: timer.
    pub const TIMER: u8 = 0x40;
    /// CFR: DMA finished.
    pub const DMA: u8 = 0x20;
    /// CFR: NMI from the S-CPU.
    pub const NMI: u8 = 0x10;
}

/// Everything but the CPU core, so the core can borrow it as its bus.
pub struct Hw {
    /// SA-1 position in master clocks; `timer_at` is where the timer is.
    clock: u64,
    timer_at: u64,
    /// The S-CPU's clock at its last access, and until when that
    /// access keeps ROM / BW-RAM.
    snes_at: u64,
    rom_busy: u64,
    bw_busy: u64,
    iram: Vec<u8>,
    /// BW-RAM kept here when the cartridge declares none.
    own_bw: Vec<u8>,
    /// Last value on the SA-1 data bus.
    open: u8,

    ccnt: u8,
    /// Reset line released since the last check.
    reset_edge: bool,
    sie: u8,
    /// SFR bits 7 / 5.
    s_flags: u8,
    scnt: u8,
    cie: u8,
    /// CFR bits 7-4.
    c_flags: u8,
    crv: u16,
    cnv: u16,
    civ: u16,
    snv: u16,
    siv: u16,

    mmc: [u8; 4],
    bmaps: u8,
    bmap: u8,
    sbwe: u8,
    cbwe: u8,
    bwpa: u8,
    siwp: u8,
    ciwp: u8,
    bbf: u8,

    timer: Timer,
    math: Math,

    vbd: u8,
    vda: u32,
    /// Bits consumed past VDA.
    vbit: u32,

    dcnt: u8,
    cdma: u8,
    sda: u32,
    dda: u32,
    dtc: u16,
    brf: [u8; 16],
    /// Type 1 conversion is serving S-CPU reads of BW-RAM.
    cc1_on: bool,
    /// Tile currently converted into the I-RAM buffer (type 1).
    cc1_tile: u32,
    /// Type 2: completed rows of the current tile, and tiles done.
    cc2_row: u8,
    cc2_tile: u8,
}

pub struct Sa1 {
    cpu: Cpu,
    hw: Hw,
}

pub fn create(cart: &Cart) -> std::result::Result<Box<dyn Coprocessor>, String> {
    Ok(Box::new(Sa1::new(cart)))
}

impl Sa1 {
    pub fn new(cart: &Cart) -> Self {
        let mut hw = Hw {
            clock: 0,
            timer_at: 0,
            snes_at: 0,
            rom_busy: 0,
            bw_busy: 0,
            iram: vec![0; 0x800],
            own_bw: if cart.sram == 0 { vec![0; FALLBACK_BWRAM] } else { Vec::new() },
            open: 0,
            ccnt: 0,
            reset_edge: false,
            sie: 0,
            s_flags: 0,
            scnt: 0,
            cie: 0,
            c_flags: 0,
            crv: 0,
            cnv: 0,
            civ: 0,
            snv: 0,
            siv: 0,
            mmc: [0; 4],
            bmaps: 0,
            bmap: 0,
            sbwe: 0,
            cbwe: 0,
            bwpa: 0,
            siwp: 0,
            ciwp: 0,
            bbf: 0,
            timer: Timer::new(cart.pal),
            math: Math::default(),
            vbd: 0,
            vda: 0,
            vbit: 0,
            dcnt: 0,
            cdma: 0,
            sda: 0,
            dda: 0,
            dtc: 0,
            brf: [0; 16],
            cc1_on: false,
            cc1_tile: u32::MAX,
            cc2_row: 0,
            cc2_tile: 0,
        };
        hw.power_regs();
        Self { cpu: Cpu::new(), hw }
    }

    fn run(&mut self, master: u64, mem: &mut CartMem) {
        let hw = &mut self.hw;
        while hw.clock < master {
            let halted = hw.ccnt & 0x60 != 0 || self.cpu.stopped;
            let idle = self.cpu.waiting && hw.c_flags & hw.cie & 0xF0 == 0;
            if halted || idle {
                // Nothing runs until the S-CPU or the timer changes it.
                let mut to = master;
                if !halted && hw.cie & irq::TIMER != 0 {
                    hw.sync_timer();
                    if let Some(d) = hw.timer.master_until_match() {
                        to = to.min(hw.clock + d);
                    }
                }
                hw.clock = to.max(hw.clock + 1);
                hw.sync_timer();
                continue;
            }
            let mut bus = Sa1Bus { hw: &mut *hw, mem: &mut *mem };
            self.cpu.step(&mut bus);
            hw.sync_timer();
        }
    }

    fn reset_cpu(&mut self, mem: &mut CartMem) {
        let mut bus = Sa1Bus { hw: &mut self.hw, mem };
        self.cpu.reset(&mut bus);
    }
}

/// The SA-1 core's view of the cartridge.
struct Sa1Bus<'a, 'b> {
    hw: &'a mut Hw,
    mem: &'a mut CartMem<'b>,
}

impl aruan_65816::Bus for Sa1Bus<'_, '_> {
    fn read(&mut self, addr: u32) -> u8 {
        self.hw.sa1_read(addr, self.mem)
    }

    fn write(&mut self, addr: u32, v: u8) {
        self.hw.sa1_write(addr, v, self.mem);
    }

    fn idle(&mut self) {
        self.hw.clock += CYCLE;
    }

    fn nmi_line(&self) -> bool {
        self.hw.c_flags & self.hw.cie & irq::NMI != 0
    }

    fn irq_line(&self) -> bool {
        self.hw.c_flags & self.hw.cie & (irq::CPU | irq::TIMER | irq::DMA) != 0
    }
}

/// BW-RAM: the cartridge's RAM, or the chip's own stand-in.
fn bw_mem<'x>(own: &'x mut [u8], mem: &'x mut CartMem) -> &'x mut [u8] {
    if own.is_empty() { &mut *mem.sram } else { own }
}

impl Hw {
    /// Register values after power-on / reset.
    fn power_regs(&mut self) {
        self.ccnt = 0x20;
        self.reset_edge = false;
        self.sie = 0;
        self.s_flags = 0;
        self.scnt = 0;
        self.cie = 0;
        self.c_flags = 0;
        self.mmc = [0, 1, 2, 3];
        self.bmaps = 0;
        self.bmap = 0;
        self.sbwe = 0;
        self.cbwe = 0;
        self.bwpa = 0xFF;
        self.siwp = 0;
        self.ciwp = 0;
        self.bbf = 0;
        self.timer.tmc = 0;
        self.math.set_mode(0);
        self.dcnt = 0;
        self.cdma = 0;
        self.cc1_on = false;
        self.cc1_tile = u32::MAX;
        self.cc2_row = 0;
        self.cc2_tile = 0;
    }

    fn sync_timer(&mut self) {
        if self.clock > self.timer_at {
            let n = self.clock - self.timer_at;
            self.timer_at = self.clock;
            if self.timer.advance(n) && self.cie & irq::TIMER != 0 {
                self.c_flags |= irq::TIMER;
            }
        }
    }

    // ---- mapping ----

    /// Super MMC: ROM offset of a LoROM (00-3F/80-BF:8000+) or HiROM
    /// (C0-FF) address.
    fn rom_offset(&self, addr: u32) -> usize {
        let bank = (addr >> 16) as u8;
        let a = addr as usize & 0xFFFF;
        if bank >= 0xC0 {
            let block = (self.mmc[(bank as usize >> 4) & 3] & 7) as usize;
            block << 20 | ((bank & 0x0F) as usize) << 16 | a
        } else {
            let slot = ((bank >> 5) & 1 | (bank >> 6) & 2) as usize;
            let r = self.mmc[slot];
            let block = if r & 0x80 != 0 { (r & 7) as usize } else { slot };
            block << 20 | ((bank & 0x1F) as usize) << 15 | (a & 0x7FFF)
        }
    }

    fn snes_target(&self, addr: u32) -> Target {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank & 0x40 == 0 {
            match a {
                0x2200..=0x23FF => Target::Reg(a),
                0x3000..=0x37FF => Target::Iram(a as usize - 0x3000),
                0x6000..=0x7FFF => Target::Bw(((self.bmaps & 0x1F) as usize) << 13 | (a as usize & 0x1FFF)),
                0x8000..=0xFFFF => Target::Rom(self.rom_offset(addr)),
                _ => Target::Open,
            }
        } else if bank >= 0xC0 {
            Target::Rom(self.rom_offset(addr))
        } else if bank & 0xF0 == 0x40 {
            Target::Bw(((bank & 3) as usize) << 16 | a as usize)
        } else {
            Target::Open
        }
    }

    fn sa1_target(&self, addr: u32) -> Target {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank & 0x40 == 0 {
            match a {
                0x0000..=0x07FF => Target::Iram(a as usize),
                0x6000..=0x7FFF if self.bmap & 0x80 != 0 => Target::Pixel(((self.bmap & 0x7F) as usize) << 13 | (a as usize & 0x1FFF)),
                0x6000..=0x7FFF => Target::Bw(((self.bmap & 0x1F) as usize) << 13 | (a as usize & 0x1FFF)),
                _ => self.snes_target(addr),
            }
        } else if bank & 0xF0 == 0x60 {
            Target::Pixel(((bank & 0x0F) as usize) << 16 | a as usize)
        } else {
            self.snes_target(addr)
        }
    }

    /// An access to a chip the S-CPU may hold: one wait cycle while it
    /// does.
    fn cost(&self, base: u64, busy_until: u64) -> u64 {
        if self.clock < busy_until { base + CYCLE } else { base }
    }

    fn rom_byte(&self, off: usize, mem: &CartMem) -> u8 {
        if mem.rom.is_empty() { 0 } else { mem.rom[mirror(off, mem.rom.len())] }
    }

    fn bw_len(&self, mem: &CartMem) -> usize {
        if self.own_bw.is_empty() { mem.sram.len() } else { self.own_bw.len() }
    }

    fn bw_read(&mut self, off: usize, mem: &mut CartMem) -> u8 {
        let m = bw_mem(&mut self.own_bw, mem);
        let n = m.len();
        m[off % n]
    }

    fn bw_store(&mut self, off: usize, v: u8, mem: &mut CartMem) {
        let m = bw_mem(&mut self.own_bw, mem);
        let n = m.len();
        m[off % n] = v;
    }

    /// The protected area (BWPA) only takes writes while a CPU's
    /// write-enable is set.
    fn bw_writable(&self, off: usize, mem: &CartMem) -> bool {
        let off = off % self.bw_len(mem);
        (self.sbwe | self.cbwe) & 0x80 != 0 || off >= 0x100usize << (self.bwpa & 0x0F)
    }

    /// Bits per pixel of the bitmap view, and the BW-RAM byte + shift
    /// holding pixel `p` (the low bits hold the leftmost pixel).
    fn pixel_at(&self, p: usize) -> (u32, usize, u32) {
        if self.bbf & 0x80 != 0 { (2, p >> 2, (p as u32 & 3) * 2) } else { (4, p >> 1, (p as u32 & 1) * 4) }
    }

    // ---- S-CPU side ----

    fn snes_read(&mut self, addr: u32, mem: &mut CartMem) -> Option<u8> {
        // Vector fetches can be redirected to SNV / SIV.
        if addr & 0xFF_FFFE == 0x00_FFEA && self.scnt & 0x10 != 0 {
            return Some((self.snv >> ((addr & 1) * 8)) as u8);
        }
        if addr & 0xFF_FFFE == 0x00_FFEE && self.scnt & 0x40 != 0 {
            return Some((self.siv >> ((addr & 1) * 8)) as u8);
        }
        match self.snes_target(addr) {
            Target::Iram(o) => Some(self.iram[o]),
            Target::Reg(r) => self.snes_reg_read(r),
            Target::Bw(o) => {
                self.bw_busy = self.snes_at + SNES_HOLD;
                if self.cc1_on {
                    if let Some(v) = self.cc1_read(o, mem) {
                        return Some(v);
                    }
                }
                Some(self.bw_read(o, mem))
            }
            Target::Rom(o) => {
                self.rom_busy = self.snes_at + SNES_HOLD;
                Some(self.rom_byte(o, mem))
            }
            Target::Pixel(_) | Target::Open => None,
        }
    }

    fn snes_write(&mut self, addr: u32, v: u8, mem: &mut CartMem) -> bool {
        match self.snes_target(addr) {
            Target::Iram(o) => {
                if self.siwp >> (o >> 8) & 1 != 0 {
                    self.iram[o] = v;
                }
                true
            }
            Target::Reg(r) => {
                self.snes_reg_write(r, v, mem);
                true
            }
            Target::Bw(o) => {
                self.bw_busy = self.snes_at + SNES_HOLD;
                if self.bw_writable(o, mem) {
                    self.bw_store(o, v, mem);
                }
                true
            }
            Target::Rom(_) => {
                self.rom_busy = self.snes_at + SNES_HOLD;
                true
            }
            Target::Pixel(_) | Target::Open => false,
        }
    }

    fn snes_reg_read(&mut self, r: u16) -> Option<u8> {
        match r {
            0x2300 => Some(self.s_flags | self.scnt & 0x5F),
            0x230E => Some(VERSION),
            _ => None,
        }
    }

    fn snes_reg_write(&mut self, r: u16, v: u8, mem: &mut CartMem) {
        match r {
            0x2200 => {
                if self.ccnt & 0x20 != 0 && v & 0x20 == 0 {
                    self.reset_edge = true;
                }
                self.ccnt = v;
                if v & 0x80 != 0 {
                    self.c_flags |= irq::CPU;
                }
                if v & 0x10 != 0 {
                    self.c_flags |= irq::NMI;
                }
            }
            0x2201 => self.sie = v & 0xA0,
            0x2202 => self.s_flags &= !(v & 0xA0),
            0x2203 => self.crv = self.crv & 0xFF00 | v as u16,
            0x2204 => self.crv = self.crv & 0x00FF | (v as u16) << 8,
            0x2205 => self.cnv = self.cnv & 0xFF00 | v as u16,
            0x2206 => self.cnv = self.cnv & 0x00FF | (v as u16) << 8,
            0x2207 => self.civ = self.civ & 0xFF00 | v as u16,
            0x2208 => self.civ = self.civ & 0x00FF | (v as u16) << 8,
            0x2220..=0x2223 => self.mmc[r as usize - 0x2220] = v & 0x87,
            0x2224 => self.bmaps = v & 0x1F,
            0x2226 => self.sbwe = v & 0x80,
            0x2228 => self.bwpa = v & 0x0F,
            0x2229 => self.siwp = v,
            0x2231..=0x2237 => self.shared_write(r, v, mem),
            _ => {}
        }
    }

    // ---- SA-1 side ----

    /// SA-1 CPU read: one cycle, two on BW-RAM, plus any wait for the
    /// S-CPU holding the same chip.
    fn sa1_read(&mut self, addr: u32, mem: &mut CartMem) -> u8 {
        // Reset / NMI / IRQ vectors always come from CRV / CNV / CIV.
        let vec = match addr & 0xFF_FFFE {
            0x00_FFFC => Some(self.crv),
            0x00_FFEA => Some(self.cnv),
            0x00_FFEE => Some(self.civ),
            _ => None,
        };
        if let Some(w) = vec {
            self.clock += CYCLE;
            self.open = (w >> ((addr & 1) * 8)) as u8;
            return self.open;
        }
        let v = match self.sa1_target(addr) {
            Target::Iram(o) => {
                self.clock += CYCLE;
                self.iram[o]
            }
            Target::Reg(r) => {
                self.clock += CYCLE;
                self.sa1_reg_read(r, mem)
            }
            Target::Rom(o) => {
                self.clock += self.cost(CYCLE, self.rom_busy);
                self.rom_byte(o, mem)
            }
            Target::Bw(o) => {
                self.clock += self.cost(2 * CYCLE, self.bw_busy);
                self.bw_read(o, mem)
            }
            Target::Pixel(p) => {
                self.clock += self.cost(2 * CYCLE, self.bw_busy);
                let (bits, byte, shift) = self.pixel_at(p);
                (self.bw_read(byte, mem) >> shift) & ((1u8 << bits) - 1)
            }
            Target::Open => {
                self.clock += CYCLE;
                self.open
            }
        };
        self.open = v;
        v
    }

    fn sa1_write(&mut self, addr: u32, v: u8, mem: &mut CartMem) {
        self.open = v;
        match self.sa1_target(addr) {
            Target::Iram(o) => {
                self.clock += CYCLE;
                if self.ciwp >> (o >> 8) & 1 != 0 {
                    self.iram[o] = v;
                }
            }
            Target::Reg(r) => {
                self.clock += CYCLE;
                self.sa1_reg_write(r, v, mem);
            }
            Target::Rom(_) => self.clock += self.cost(CYCLE, self.rom_busy),
            Target::Bw(o) => {
                self.clock += self.cost(2 * CYCLE, self.bw_busy);
                if self.bw_writable(o, mem) {
                    self.bw_store(o, v, mem);
                }
            }
            Target::Pixel(p) => {
                self.clock += self.cost(2 * CYCLE, self.bw_busy);
                let (bits, byte, shift) = self.pixel_at(p);
                if self.bw_writable(byte, mem) {
                    let mask = ((1u8 << bits) - 1) << shift;
                    let old = self.bw_read(byte, mem);
                    self.bw_store(byte, old & !mask | (v << shift) & mask, mem);
                }
            }
            Target::Open => self.clock += CYCLE,
        }
    }

    fn sa1_reg_read(&mut self, r: u16, mem: &mut CartMem) -> u8 {
        match r {
            0x2301 => self.c_flags | self.ccnt & 0x0F,
            0x2302 => {
                self.sync_timer();
                self.timer.latch();
                self.timer.latched().0 as u8
            }
            0x2303 => (self.timer.latched().0 >> 8) as u8,
            0x2304 => self.timer.latched().1 as u8,
            0x2305 => (self.timer.latched().1 >> 8) as u8,
            0x2306..=0x230A => self.math.byte(r as u32 - 0x2306),
            0x230B => (self.math.overflow as u8) << 7,
            0x230C => self.vdp(mem) as u8,
            0x230D => {
                let v = (self.vdp(mem) >> 8) as u8;
                if self.vbd & 0x80 != 0 {
                    self.vstep();
                }
                v
            }
            0x230E => VERSION,
            _ => self.open,
        }
    }

    fn sa1_reg_write(&mut self, r: u16, v: u8, mem: &mut CartMem) {
        match r {
            0x2209 => {
                self.scnt = v & 0x5F;
                if v & 0x80 != 0 {
                    self.s_flags |= irq::CPU;
                }
            }
            0x220A => self.cie = v & 0xF0,
            0x220B => self.c_flags &= !(v & 0xF0),
            0x220C => self.snv = self.snv & 0xFF00 | v as u16,
            0x220D => self.snv = self.snv & 0x00FF | (v as u16) << 8,
            0x220E => self.siv = self.siv & 0xFF00 | v as u16,
            0x220F => self.siv = self.siv & 0x00FF | (v as u16) << 8,
            0x2210..=0x2215 => {
                self.sync_timer();
                let t = &mut self.timer;
                match r {
                    0x2210 => t.tmc = v & 0x83,
                    0x2211 => t.restart(),
                    0x2212 => t.hcmp = t.hcmp & 0x100 | v as u16,
                    0x2213 => t.hcmp = t.hcmp & 0xFF | (v as u16 & 1) << 8,
                    0x2214 => t.vcmp = t.vcmp & 0x100 | v as u16,
                    _ => t.vcmp = t.vcmp & 0xFF | (v as u16 & 1) << 8,
                }
            }
            0x2225 => self.bmap = v,
            0x2227 => self.cbwe = v & 0x80,
            0x222A => self.ciwp = v,
            0x2230 => self.set_dcnt(v),
            0x2231..=0x2237 => self.shared_write(r, v, mem),
            0x2238 => self.dtc = self.dtc & 0xFF00 | v as u16,
            0x2239 => self.dtc = self.dtc & 0x00FF | (v as u16) << 8,
            0x223F => self.bbf = v & 0x80,
            0x2240..=0x224F => self.brf_write(r as usize - 0x2240, v),
            0x2250 => self.math.set_mode(v),
            0x2251 => self.math.a = self.math.a & 0xFF00 | v as u16,
            0x2252 => self.math.a = self.math.a & 0x00FF | (v as u16) << 8,
            0x2253 => self.math.b = self.math.b & 0xFF00 | v as u16,
            0x2254 => {
                self.math.b = self.math.b & 0x00FF | (v as u16) << 8;
                self.math.start();
            }
            0x2258 => {
                self.vbd = v & 0x8F;
                // Fixed mode: each VBD write steps past the field.
                if v & 0x80 == 0 {
                    self.vstep();
                }
            }
            0x2259 => self.vda = self.vda & 0xFF_FF00 | v as u32,
            0x225A => self.vda = self.vda & 0xFF_00FF | (v as u32) << 8,
            0x225B => {
                self.vda = self.vda & 0x00_FFFF | (v as u32) << 16;
                self.vbit = 0;
            }
            _ => {}
        }
    }

    // ---- variable-length bit reads ----

    /// The 16 bits starting at the current bit (first bit in bit 0).
    fn vdp(&self, mem: &CartMem) -> u16 {
        let base = self.rom_offset(self.vda) + (self.vbit >> 3) as usize;
        let raw = (0..3).fold(0u32, |acc, i| acc | (self.rom_byte(base + i, mem) as u32) << (8 * i));
        (raw >> (self.vbit & 7)) as u16
    }

    fn vstep(&mut self) {
        let len = match self.vbd & 0x0F {
            0 => 16,
            n => n as u32,
        };
        self.vbit = self.vbit.wrapping_add(len);
    }

    // ---- save state ----

    fn save(&self, w: &mut Writer) {
        for v in [self.clock, self.timer_at, self.snes_at, self.rom_busy, self.bw_busy] {
            w.u64(v);
        }
        w.bytes(&self.iram);
        w.bytes(&self.own_bw);
        for v in [
            self.open,
            self.ccnt,
            self.sie,
            self.s_flags,
            self.scnt,
            self.cie,
            self.c_flags,
            self.bmaps,
            self.bmap,
            self.sbwe,
            self.cbwe,
            self.bwpa,
            self.siwp,
            self.ciwp,
            self.bbf,
            self.vbd,
            self.dcnt,
            self.cdma,
            self.cc2_row,
            self.cc2_tile,
        ] {
            w.u8(v);
        }
        w.bool(self.reset_edge);
        for v in [self.crv, self.cnv, self.civ, self.snv, self.siv, self.dtc] {
            w.u16(v);
        }
        for v in self.mmc {
            w.u8(v);
        }
        self.timer.save(w);
        self.math.save(w);
        for v in [self.vda, self.vbit, self.sda, self.dda, self.cc1_tile] {
            w.u32(v);
        }
        w.bytes(&self.brf);
        w.bool(self.cc1_on);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.clock = r.u64()?;
        self.timer_at = r.u64()?;
        self.snes_at = r.u64()?;
        self.rom_busy = r.u64()?;
        self.bw_busy = r.u64()?;
        r.bytes_into(&mut self.iram)?;
        r.bytes_into(&mut self.own_bw)?;
        let mut b = [0u8; 20];
        for x in b.iter_mut() {
            *x = r.u8()?;
        }
        [
            self.open,
            self.ccnt,
            self.sie,
            self.s_flags,
            self.scnt,
            self.cie,
            self.c_flags,
            self.bmaps,
            self.bmap,
            self.sbwe,
            self.cbwe,
            self.bwpa,
            self.siwp,
            self.ciwp,
            self.bbf,
            self.vbd,
            self.dcnt,
            self.cdma,
            self.cc2_row,
            self.cc2_tile,
        ] = b;
        self.reset_edge = r.bool()?;
        let mut h = [0u16; 6];
        for x in h.iter_mut() {
            *x = r.u16()?;
        }
        [self.crv, self.cnv, self.civ, self.snv, self.siv, self.dtc] = h;
        for x in self.mmc.iter_mut() {
            *x = r.u8()?;
        }
        self.timer.load(r)?;
        self.math.load(r)?;
        let mut q = [0u32; 5];
        for x in q.iter_mut() {
            *x = r.u32()?;
        }
        [self.vda, self.vbit, self.sda, self.dda, self.cc1_tile] = q;
        r.bytes_into(&mut self.brf)?;
        self.cc1_on = r.bool()?;
        Ok(())
    }
}

impl Coprocessor for Sa1 {
    fn read(&mut self, addr: u32, mem: &mut CartMem) -> Option<u8> {
        self.hw.snes_read(addr, mem)
    }

    fn write(&mut self, addr: u32, v: u8, mem: &mut CartMem) -> bool {
        let took = self.hw.snes_write(addr, v, mem);
        if std::mem::take(&mut self.hw.reset_edge) {
            self.reset_cpu(mem);
        }
        took
    }

    fn catch_up(&mut self, master: u64, mem: &mut CartMem) {
        self.hw.snes_at = master;
        self.run(master, mem);
    }

    fn irq(&self) -> bool {
        self.hw.s_flags & self.hw.sie & (irq::CPU | irq::CHAR) != 0
    }

    fn reset(&mut self) {
        self.hw.power_regs();
    }

    fn save(&self, w: &mut Writer) {
        self.cpu.save(w);
        self.hw.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.cpu.load(r)?;
        self.hw.load(r)
    }

    fn describe(&self) -> String {
        let c = &self.cpu;
        let h = &self.hw;
        format!(
            "SA-1 pc {:02X}:{:04X} a {:04X} x {:04X} y {:04X} s {:04X} p {:02X}{}{}\nccnt {:02X} scnt {:02X} sie {:02X} sfr {:02X} cie {:02X} cfr {:02X} mmc {:02X} {:02X} {:02X} {:02X} bmaps {:02X} bmap {:02X} dcnt {:02X} cdma {:02X} tmc {:02X}",
            c.pb,
            c.pc,
            c.a,
            c.x,
            c.y,
            c.s,
            c.p,
            if c.waiting { " wai" } else { "" },
            if c.stopped { " stp" } else { "" },
            h.ccnt,
            h.scnt,
            h.sie,
            h.s_flags | h.scnt & 0x5F,
            h.cie,
            h.c_flags | h.ccnt & 0x0F,
            h.mmc[0],
            h.mmc[1],
            h.mmc[2],
            h.mmc[3],
            h.bmaps,
            h.bmap,
            h.dcnt,
            h.cdma,
            h.timer.tmc,
        )
    }
}
