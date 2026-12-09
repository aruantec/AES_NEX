//! Super Nintendo Entertainment System / Super Famicom.
//!
//! One master clock (21.477 MHz NTSC, 21.281 MHz PAL) drives the
//! machine: each CPU bus cycle costs 6, 8 or 12 master clocks by the
//! region it touches, a scanline is 1364 clocks, and the scanline's
//! events (PPU line start/end, HDMA, the DRAM refresh stall, V-blank,
//! the H/V timer IRQ, auto-joypad) fire at their master-clock positions
//! as the CPU's cycles advance the clock. The APU runs on its own
//! crystal and is caught up whenever the CPU touches its ports.

pub mod apu;
pub mod cart;
pub mod coproc;
mod dma;
pub mod ppu;

use apu::Apu;
use aruan_65816::Cpu;
use aruan_snap::{Reader, Writer};
use cart::Cart;
use coproc::{CartMem, Coprocessor, Firmware};
use dma::{Channel, PATTERN};
use ppu::Ppu;
use std::path::Path;

/// Output sample rate of `take_audio` (interleaved stereo).
pub const AUDIO_HZ: u32 = 48_000;
/// The DSP's native rate.
const DSP_HZ: f64 = 32_000.0;

/// Controller buttons, as the 16-bit JOYn registers hold them.
pub mod button {
    pub const B: u16 = 0x8000;
    pub const Y: u16 = 0x4000;
    pub const SELECT: u16 = 0x2000;
    pub const START: u16 = 0x1000;
    pub const UP: u16 = 0x0800;
    pub const DOWN: u16 = 0x0400;
    pub const LEFT: u16 = 0x0200;
    pub const RIGHT: u16 = 0x0100;
    pub const A: u16 = 0x0080;
    pub const X: u16 = 0x0040;
    pub const L: u16 = 0x0020;
    pub const R: u16 = 0x0010;
}

/// Pressed buttons per controller (`button::*`, active high).
#[derive(Clone, Copy, Default, Debug)]
pub struct Inputs {
    pub p1: u16,
    pub p2: u16,
}

const STATE_MAGIC: &[u8; 8] = b"AXSNES01";

/// Master clocks per scanline, and positions within it.
const LINE: u32 = 1364;
const HDMA_INIT_AT: u32 = 12;
const REFRESH_AT: u32 = 538;
const REFRESH_LEN: u32 = 40;
const END_LINE_AT: u32 = 1096;
const HDMA_AT: u32 = 1104;
const JOYPAD_AT: u32 = 130;
/// Auto-joypad read duration (the busy flag in HVBJOY).
const JOYPAD_LEN: u64 = 4224;

/// Where a 4 KiB page of the CPU's address space goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Page {
    Rom(u32),
    Sram,
    Wram(u32),
    Io,
    Open,
}

pub struct Bus {
    pub cart: Cart,
    /// The cartridge's coprocessor, offered cartridge-space accesses first.
    pub coproc: Option<Box<dyn Coprocessor>>,
    pages: Vec<Page>,
    wram: Vec<u8>,
    sram: Vec<u8>,
    pub ppu: Ppu,
    pub apu: Apu,
    pal: bool,
    /// Master clocks since power-on, position in the line, line, frame.
    pub clock: u64,
    pub h: u32,
    pub line: u16,
    field: bool,
    frames: u64,
    pub frame_done: bool,
    /// CPU registers $4200-$420D.
    pub nmitimen: u8,
    wrio: u8,
    wrmpya: u8,
    wrdiv: u16,
    htime: u16,
    vtime: u16,
    memsel: bool,
    rddiv: u16,
    rdmpy: u16,
    nmi_flag: bool,
    irq_flag: bool,
    vblank: bool,
    joy_busy_until: u64,
    joy: [u16; 4],
    pads: [u16; 2],
    serial: [u16; 2],
    strobe: bool,
    /// CPU data bus: what an undriven read returns.
    pub mdr: u8,
    wram_addr: u32,
    dma: [Channel; 8],
    hdma_en: u8,
    hdma_do: u8,
    hdma_live: u8,
    /// 32 kHz → 48 kHz resampler.
    rs_pos: f64,
    rs_prev: (i16, i16),
    out: Vec<i16>,
}

impl Bus {
    fn build_pages(cart: &Cart) -> Vec<Page> {
        let mut pages = vec![Page::Open; 4096];
        for bank in 0..=255u8 {
            for p in 0..16u16 {
                let addr = p << 12;
                let i = (bank as usize) << 4 | p as usize;
                pages[i] = if bank & 0xFE == 0x7E {
                    Page::Wram(((bank as u32 & 1) << 16) | addr as u32)
                } else if bank & 0x40 == 0 && addr < 0x2000 {
                    Page::Wram(addr as u32)
                } else if bank & 0x40 == 0 && (0x2000..0x6000).contains(&addr) {
                    Page::Io
                } else if cart.sram_offset(bank, addr).is_some() {
                    Page::Sram
                } else if let Some(o) = cart.rom_offset(bank, addr) {
                    Page::Rom(o as u32)
                } else {
                    Page::Open
                };
            }
        }
        pages
    }

    fn page(&self, addr: u32) -> Page {
        self.pages[(addr >> 12) as usize & 0xFFF]
    }

    /// Master clocks of a CPU memory cycle at `addr`.
    fn speed(&self, addr: u32) -> u32 {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        let fast = bank & 0x80 != 0 && self.memsel;
        if bank & 0x40 == 0 {
            match a {
                0x0000..=0x1FFF => 8,
                0x2000..=0x3FFF => 6,
                0x4000..=0x41FF => 12,
                0x4200..=0x5FFF => 6,
                0x6000..=0x7FFF => 8,
                _ => {
                    if fast {
                        6
                    } else {
                        8
                    }
                }
            }
        } else if fast {
            6
        } else {
            8
        }
    }

    fn visible(&self) -> u16 {
        self.ppu.visible_lines()
    }

    fn total_lines(&self) -> u16 {
        let base = if self.pal { 312 } else { 262 };
        base + (self.ppu.interlace() && !self.field) as u16
    }

    fn line_len(&self) -> u32 {
        // NTSC, non-interlaced: line 240 of every other frame is 4
        // clocks short.
        if !self.pal && !self.ppu.interlace() && self.field && self.line == 240 { LINE - 4 } else { LINE }
    }

    fn hdma_line(&self) -> bool {
        self.line <= self.visible()
    }

    fn htime_at(&self) -> Option<u32> {
        (self.htime <= 339).then(|| self.htime as u32 * 4 + 14)
    }

    /// The next scheduled event in this line after `h`.
    fn next_event(&self) -> u32 {
        let h = self.h;
        let mut next = self.line_len();
        let mut consider = |p: u32| {
            if p > h && p < next {
                next = p;
            }
        };
        if self.line == 0 {
            consider(HDMA_INIT_AT);
        }
        consider(REFRESH_AT);
        if (1..=self.visible()).contains(&self.line) {
            consider(END_LINE_AT);
        }
        if self.hdma_line() {
            consider(HDMA_AT);
        }
        if self.line == self.visible() + 1 {
            consider(JOYPAD_AT);
        }
        match (self.nmitimen >> 4) & 3 {
            1 | 3 => {
                if let Some(p) = self.htime_at() {
                    consider(p);
                }
            }
            2 => consider(10),
            _ => {}
        }
        next
    }

    fn fire(&mut self) -> u32 {
        let h = self.h;
        let mut stall = 0;
        if h == self.line_len() {
            self.new_line();
            return 0;
        }
        if h == HDMA_INIT_AT && self.line == 0 {
            self.hdma_init();
        }
        if h == REFRESH_AT {
            stall += REFRESH_LEN;
        }
        if h == END_LINE_AT && (1..=self.visible()).contains(&self.line) {
            self.ppu.end_line(self.line);
        }
        if h == HDMA_AT && self.hdma_line() {
            self.hdma_run();
        }
        if h == JOYPAD_AT && self.line == self.visible() + 1 && self.nmitimen & 1 != 0 {
            self.auto_joypad();
        }
        let hit = match (self.nmitimen >> 4) & 3 {
            1 => self.htime_at() == Some(h),
            2 => h == 10 && self.line == self.vtime,
            3 => self.htime_at() == Some(h) && self.line == self.vtime,
            _ => false,
        };
        if hit {
            self.irq_flag = true;
        }
        stall
    }

    fn new_line(&mut self) {
        self.h = 0;
        self.line += 1;
        if self.line >= self.total_lines() {
            self.line = 0;
            self.field = !self.field;
            self.vblank = false;
            self.nmi_flag = false;
        }
        self.ppu.start_line(self.line);
        if self.line == self.visible() + 1 {
            self.vblank = true;
            self.nmi_flag = true;
            self.ppu.start_vblank();
            self.frame_done = true;
            self.frames += 1;
        }
        // Keep the APU near the CPU so its output stays smooth.
        if self.line % 16 == 0 {
            self.apu.catch_up(self.clock);
        }
        self.chip_catch_up();
    }

    /// Advance the machine by `n` master clocks, firing scanline events.
    fn advance(&mut self, mut n: u32) {
        while n > 0 {
            let next = self.next_event();
            let step = n.min(next - self.h);
            self.h += step;
            self.clock += step as u64;
            n -= step;
            if self.h == next {
                n += self.fire();
            }
        }
    }

    // ---- memory ----

    /// Addresses a coprocessor may claim: cartridge space and the I/O
    /// gaps the base system leaves ($2200-$3FFF, $4400-$5FFF).
    fn chip_space(addr: u32) -> bool {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank & 0x40 != 0 {
            return bank & 0xFE != 0x7E;
        }
        a >= 0x6000 || (0x2200..0x4000).contains(&a) || (0x4400..0x6000).contains(&a)
    }

    fn chip_read(&mut self, addr: u32) -> Option<u8> {
        let chip = self.coproc.as_mut()?;
        if !Self::chip_space(addr) {
            return None;
        }
        let mut mem = CartMem { rom: &self.cart.rom, sram: &mut self.sram };
        chip.catch_up(self.clock, &mut mem);
        chip.read(addr, &mut mem)
    }

    fn chip_write(&mut self, addr: u32, v: u8) -> bool {
        let Some(chip) = self.coproc.as_mut() else {
            return false;
        };
        if !Self::chip_space(addr) {
            return false;
        }
        let mut mem = CartMem { rom: &self.cart.rom, sram: &mut self.sram };
        chip.catch_up(self.clock, &mut mem);
        chip.write(addr, v, &mut mem)
    }

    fn chip_catch_up(&mut self) {
        if let Some(chip) = self.coproc.as_mut() {
            let mut mem = CartMem { rom: &self.cart.rom, sram: &mut self.sram };
            chip.catch_up(self.clock, &mut mem);
        }
    }

    /// A-bus read without timing (CPU and DMA share it).
    fn mem_read(&mut self, addr: u32) -> u8 {
        if let Some(v) = self.chip_read(addr) {
            return v;
        }
        match self.page(addr) {
            Page::Rom(o) => self.cart.rom[o as usize + (addr as usize & 0xFFF)],
            Page::Wram(o) => self.wram[o as usize + (addr as usize & 0xFFF)],
            Page::Sram => {
                let o = self.cart.sram_offset((addr >> 16) as u8, addr as u16).unwrap_or(0);
                self.sram[o]
            }
            Page::Io => self.io_read(addr as u16),
            Page::Open => self.mdr,
        }
    }

    fn mem_write(&mut self, addr: u32, v: u8) {
        if self.chip_write(addr, v) {
            return;
        }
        match self.page(addr) {
            Page::Wram(o) => self.wram[o as usize + (addr as usize & 0xFFF)] = v,
            Page::Sram => {
                let o = self.cart.sram_offset((addr >> 16) as u8, addr as u16).unwrap_or(0);
                self.sram[o] = v;
            }
            Page::Io => self.io_write(addr as u16, v),
            Page::Rom(_) | Page::Open => {}
        }
    }

    fn dot(&self) -> u16 {
        (self.h / 4).min(339) as u16
    }

    fn b_read(&mut self, reg: u8) -> u8 {
        match reg {
            // SLHV latches the counters only while WRIO bit 7 is set.
            0x37 if self.wrio & 0x80 == 0 => self.mdr,
            0x00..=0x3F => {
                let (dot, line, mdr) = (self.dot(), self.line, self.mdr);
                self.ppu.read(reg, dot, line, mdr)
            }
            0x40..=0x7F => {
                self.apu.catch_up(self.clock);
                self.apu.cpu_read(reg & 3)
            }
            0x80 => {
                let v = self.wram[self.wram_addr as usize];
                self.wram_addr = (self.wram_addr + 1) & 0x1FFFF;
                v
            }
            _ => self.mdr,
        }
    }

    fn b_write(&mut self, reg: u8, v: u8) {
        match reg {
            0x00..=0x3F => {
                let (dot, line) = (self.dot(), self.line);
                self.ppu.write(reg, v, dot, line);
            }
            0x40..=0x7F => {
                self.apu.catch_up(self.clock);
                self.apu.cpu_write(reg & 3, v);
            }
            0x80 => {
                self.wram[self.wram_addr as usize] = v;
                self.wram_addr = (self.wram_addr + 1) & 0x1FFFF;
            }
            0x81 => self.wram_addr = (self.wram_addr & 0x1FF00) | v as u32,
            0x82 => self.wram_addr = (self.wram_addr & 0x100FF) | (v as u32) << 8,
            0x83 => self.wram_addr = (self.wram_addr & 0x0FFFF) | ((v as u32 & 1) << 16),
            _ => {}
        }
    }

    fn io_read(&mut self, a: u16) -> u8 {
        match a {
            0x2100..=0x21FF => self.b_read(a as u8),
            0x4016 => {
                let bit = self.serial_bit(0);
                (self.mdr & 0xFC) | bit
            }
            0x4017 => {
                let bit = self.serial_bit(1);
                (self.mdr & 0xE0) | 0x1C | bit
            }
            0x4210 => {
                let v = (self.nmi_flag as u8) << 7 | (self.mdr & 0x70) | 0x02;
                self.nmi_flag = false;
                v
            }
            0x4211 => {
                let v = (self.irq_flag as u8) << 7 | (self.mdr & 0x7F);
                self.irq_flag = false;
                v
            }
            0x4212 => {
                let hblank = self.h < 4 || self.h >= 274 * 4;
                (self.vblank as u8) << 7 | (hblank as u8) << 6 | (self.mdr & 0x3E) | (self.clock < self.joy_busy_until) as u8
            }
            0x4213 => self.wrio,
            0x4214 => self.rddiv as u8,
            0x4215 => (self.rddiv >> 8) as u8,
            0x4216 => self.rdmpy as u8,
            0x4217 => (self.rdmpy >> 8) as u8,
            0x4218..=0x421F => {
                let i = ((a - 0x4218) / 2) as usize;
                let w = self.joy[i];
                if a & 1 == 0 { w as u8 } else { (w >> 8) as u8 }
            }
            0x4300..=0x437F => {
                let ch = ((a >> 4) & 7) as usize;
                self.dma[ch].read(a as u8)
            }
            _ => self.mdr,
        }
    }

    fn io_write(&mut self, a: u16, v: u8) {
        match a {
            0x2100..=0x21FF => self.b_write(a as u8, v),
            0x4016 => {
                let s = v & 1 != 0;
                if s || self.strobe {
                    self.serial = self.pads;
                }
                self.strobe = s;
            }
            0x4200 => {
                self.nmitimen = v;
                if v & 0x30 == 0 {
                    self.irq_flag = false;
                }
            }
            0x4201 => {
                // A falling edge of bit 7 latches the PPU's counters.
                if self.wrio & 0x80 != 0 && v & 0x80 == 0 {
                    let (dot, line) = (self.dot(), self.line);
                    self.ppu.latch_counters(dot, line);
                }
                self.wrio = v;
            }
            0x4202 => self.wrmpya = v,
            0x4203 => {
                self.rdmpy = self.wrmpya as u16 * v as u16;
                self.rddiv = v as u16;
            }
            0x4204 => self.wrdiv = (self.wrdiv & 0xFF00) | v as u16,
            0x4205 => self.wrdiv = (self.wrdiv & 0x00FF) | (v as u16) << 8,
            0x4206 => {
                if v == 0 {
                    self.rddiv = 0xFFFF;
                    self.rdmpy = self.wrdiv;
                } else {
                    self.rddiv = self.wrdiv / v as u16;
                    self.rdmpy = self.wrdiv % v as u16;
                }
            }
            0x4207 => self.htime = (self.htime & 0x100) | v as u16,
            0x4208 => self.htime = (self.htime & 0xFF) | ((v as u16 & 1) << 8),
            0x4209 => self.vtime = (self.vtime & 0x100) | v as u16,
            0x420A => self.vtime = (self.vtime & 0xFF) | ((v as u16 & 1) << 8),
            0x420B => self.gdma(v),
            0x420C => self.hdma_en = v,
            0x420D => self.memsel = v & 1 != 0,
            0x4300..=0x437F => {
                let ch = ((a >> 4) & 7) as usize;
                self.dma[ch].write(a as u8, v);
            }
            _ => {}
        }
    }

    fn serial_bit(&mut self, i: usize) -> u8 {
        if self.strobe {
            return (self.pads[i] >> 15) as u8;
        }
        let b = (self.serial[i] >> 15) as u8;
        // Pads shift in 1s once the 16 bits are out.
        self.serial[i] = (self.serial[i] << 1) | 1;
        b
    }

    fn auto_joypad(&mut self) {
        self.joy = [self.pads[0], self.pads[1], 0, 0];
        self.serial = [0xFFFF; 2];
        self.joy_busy_until = self.clock + JOYPAD_LEN;
    }

    // ---- DMA ----

    /// The B-bus and the DMA registers can't be reached through the
    /// A-bus side of a transfer.
    fn a_bus_blocked(addr: u32) -> bool {
        let a = addr as u16;
        (addr >> 16) as u8 & 0x40 == 0 && ((0x2100..0x2200).contains(&a) || (0x4300..0x4380).contains(&a) || a == 0x420B || a == 0x420C)
    }

    fn dma_a_read(&mut self, addr: u32) -> u8 {
        if Self::a_bus_blocked(addr) {
            return self.mdr;
        }
        self.mem_read(addr)
    }

    /// A general-DMA source read: a coprocessor may stand in for the
    /// cartridge (S-DD1 decompression).
    fn dma_source(&mut self, ch: usize, addr: u32) -> u8 {
        if let Some(chip) = self.coproc.as_mut() {
            let mut mem = CartMem { rom: &self.cart.rom, sram: &mut self.sram };
            if let Some(v) = chip.dma_read(ch, addr, &mut mem) {
                return v;
            }
        }
        self.dma_a_read(addr)
    }

    fn dma_a_write(&mut self, addr: u32, v: u8) {
        if !Self::a_bus_blocked(addr) {
            self.mem_write(addr, v);
        }
    }

    fn transfer_byte(&mut self, ch: usize, a_addr: u32, b_reg: u8) {
        if self.dma[ch].to_a() {
            let v = self.b_read(b_reg);
            self.dma_a_write(a_addr, v);
        } else {
            let v = self.dma_source(ch, a_addr);
            // WRAM can't be both ends of a transfer.
            if b_reg == 0x80 && matches!(self.page(a_addr), Page::Wram(_)) {
                return;
            }
            self.b_write(b_reg, v);
        }
    }

    /// General-purpose DMA, started by a write to MDMAEN: channels in
    /// order, 8 master clocks per byte plus per-channel overhead.
    fn gdma(&mut self, mask: u8) {
        if mask == 0 {
            return;
        }
        if let Some(chip) = self.coproc.as_mut() {
            chip.dma_start(mask);
        }
        let align = (8 - (self.clock % 8) as u32) % 8;
        self.advance(align + 8);
        for ch in 0..8 {
            // HDMA owns a channel it has enabled; a general DMA there
            // doesn't run.
            if mask & (1 << ch) == 0 || self.hdma_en & (1 << ch) != 0 {
                continue;
            }
            self.advance(8);
            let pattern = PATTERN[self.dma[ch].mode()];
            let mut i = 0usize;
            loop {
                let c = self.dma[ch];
                let b = c.bbad.wrapping_add(pattern[i % pattern.len()]);
                let a = (c.a1b as u32) << 16 | c.a1t as u32;
                self.transfer_byte(ch, a, b);
                self.advance(8);
                let c = &mut self.dma[ch];
                c.a1t = c.a1t.wrapping_add(c.step() as u16);
                c.das = c.das.wrapping_sub(1);
                i += 1;
                if c.das == 0 {
                    break;
                }
            }
        }
    }

    fn hdma_init(&mut self) {
        self.hdma_do = 0;
        self.hdma_live = 0;
        if self.hdma_en == 0 {
            return;
        }
        self.advance(18);
        for ch in 0..8 {
            if self.hdma_en & (1 << ch) == 0 {
                continue;
            }
            self.dma[ch].a2a = self.dma[ch].a1t;
            self.hdma_load(ch);
        }
    }

    /// Read the next table entry: line counter, and the indirect
    /// address for indirect channels.
    fn hdma_load(&mut self, ch: usize) {
        let c = self.dma[ch];
        let ntrl = self.dma_a_read((c.a1b as u32) << 16 | c.a2a as u32);
        self.advance(8);
        let c = &mut self.dma[ch];
        c.ntrl = ntrl;
        c.a2a = c.a2a.wrapping_add(1);
        if c.indirect() {
            let (bank, a2a) = (c.a1b, c.a2a);
            let lo = self.dma_a_read((bank as u32) << 16 | a2a as u32);
            let hi = self.dma_a_read((bank as u32) << 16 | a2a.wrapping_add(1) as u32);
            self.advance(16);
            let c = &mut self.dma[ch];
            c.das = u16::from_le_bytes([lo, hi]);
            c.a2a = c.a2a.wrapping_add(2);
        }
        if self.dma[ch].ntrl == 0 {
            self.hdma_live &= !(1 << ch);
            self.hdma_do &= !(1 << ch);
        } else {
            self.hdma_live |= 1 << ch;
            self.hdma_do |= 1 << ch;
        }
    }

    fn hdma_run(&mut self) {
        let live = self.hdma_live & self.hdma_en;
        if live == 0 {
            return;
        }
        self.advance(18);
        for ch in 0..8 {
            if live & (1 << ch) == 0 {
                continue;
            }
            self.advance(8);
            if self.hdma_do & (1 << ch) != 0 {
                let pattern = PATTERN[self.dma[ch].mode()];
                for &off in pattern {
                    let c = self.dma[ch];
                    let b = c.bbad.wrapping_add(off);
                    if c.indirect() {
                        let a = (c.dasb as u32) << 16 | c.das as u32;
                        self.transfer_byte(ch, a, b);
                        self.dma[ch].das = self.dma[ch].das.wrapping_add(1);
                    } else {
                        let a = (c.a1b as u32) << 16 | c.a2a as u32;
                        self.transfer_byte(ch, a, b);
                        self.dma[ch].a2a = self.dma[ch].a2a.wrapping_add(1);
                    }
                    self.advance(8);
                }
            }
            let c = &mut self.dma[ch];
            c.ntrl = c.ntrl.wrapping_sub(1);
            if c.ntrl & 0x7F == 0 {
                self.hdma_load(ch);
            } else if c.ntrl & 0x80 != 0 {
                self.hdma_do |= 1 << ch;
            } else {
                self.hdma_do &= !(1 << ch);
            }
        }
    }

    /// Pull the APU's 32 kHz output and resample it to `AUDIO_HZ`.
    fn pump_audio(&mut self) {
        self.apu.catch_up(self.clock);
        let input = self.apu.take_samples();
        let step = DSP_HZ / AUDIO_HZ as f64;
        for pair in input.chunks_exact(2) {
            let cur = (pair[0], pair[1]);
            while self.rs_pos < 1.0 {
                let t = self.rs_pos;
                let mix = |a: i16, b: i16| (a as f64 + (b as f64 - a as f64) * t) as i16;
                self.out.push(mix(self.rs_prev.0, cur.0));
                self.out.push(mix(self.rs_prev.1, cur.1));
                self.rs_pos += step;
            }
            self.rs_pos -= 1.0;
            self.rs_prev = cur;
        }
    }
}

impl aruan_65816::Bus for Bus {
    fn read(&mut self, addr: u32) -> u8 {
        let t = self.speed(addr);
        self.advance(t);
        let v = self.mem_read(addr);
        self.mdr = v;
        v
    }

    fn write(&mut self, addr: u32, v: u8) {
        let t = self.speed(addr);
        self.advance(t);
        self.mdr = v;
        self.mem_write(addr, v);
    }

    fn idle(&mut self) {
        self.advance(6);
    }

    fn nmi_line(&self) -> bool {
        self.nmi_flag && self.nmitimen & 0x80 != 0
    }

    fn irq_line(&self) -> bool {
        self.irq_flag || self.coproc.as_ref().is_some_and(|c| c.irq())
    }
}

pub struct Snes {
    pub cpu: Cpu,
    pub bus: Bus,
    rom_hash: u64,
}

impl Snes {
    pub fn load(path: &Path) -> Result<Snes, String> {
        Snes::new(Cart::load(path)?)
    }

    pub fn new(cart: Cart) -> Result<Snes, String> {
        Snes::with_firmware(cart, &Firmware::new())
    }

    /// Load with firmware images for chips that need them (by file
    /// name, e.g. "dsp1b.rom") — see `coproc::Firmware`.
    pub fn load_with_firmware(path: &Path, fw: &Firmware) -> Result<Snes, String> {
        Snes::with_firmware(Cart::load(path)?, fw)
    }

    pub fn with_firmware(cart: Cart, fw: &Firmware) -> Result<Snes, String> {
        let coproc = coproc::create(&cart, fw)?;
        let pal = cart.pal;
        let mut apu = Apu::new();
        apu.set_master_hz(if pal { 21_281_370.0 } else { 21_477_272.0 });
        let bus = Bus {
            coproc,
            pages: Bus::build_pages(&cart),
            wram: vec![0; 0x20000],
            sram: vec![0xFF; cart.sram.max(1)],
            ppu: Ppu::new(pal),
            apu,
            pal,
            clock: 0,
            h: 0,
            line: 0,
            field: false,
            frames: 0,
            frame_done: false,
            nmitimen: 0,
            wrio: 0xFF,
            wrmpya: 0xFF,
            wrdiv: 0xFFFF,
            htime: 0x1FF,
            vtime: 0x1FF,
            memsel: false,
            rddiv: 0,
            rdmpy: 0,
            nmi_flag: false,
            irq_flag: false,
            vblank: false,
            joy_busy_until: 0,
            joy: [0; 4],
            pads: [0; 2],
            serial: [0; 2],
            strobe: false,
            mdr: 0,
            wram_addr: 0,
            dma: [Channel { ctrl: 0xFF, bbad: 0xFF, a1t: 0xFFFF, a1b: 0xFF, das: 0xFFFF, dasb: 0xFF, a2a: 0xFFFF, ntrl: 0xFF, unused: 0xFF }; 8],
            hdma_en: 0,
            hdma_do: 0,
            hdma_live: 0,
            rs_pos: 0.0,
            rs_prev: (0, 0),
            out: Vec::new(),
            cart,
        };
        let rom_hash = fnv(&bus.cart.rom);
        let mut s = Snes { cpu: Cpu::new(), bus, rom_hash };
        s.cpu.reset(&mut s.bus);
        Ok(s)
    }

    pub fn reset(&mut self) {
        self.bus.ppu.reset();
        self.bus.apu.reset();
        if let Some(c) = self.bus.coproc.as_mut() {
            c.reset();
        }
        self.bus.nmitimen = 0;
        self.bus.hdma_en = 0;
        self.bus.memsel = false;
        self.cpu.reset(&mut self.bus);
    }

    pub fn pal(&self) -> bool {
        self.bus.pal
    }

    /// Frames per second of the console's video.
    pub fn refresh_rate(&self) -> f64 {
        if self.bus.pal { 21_281_370.0 / (1364.0 * 312.0) } else { 21_477_272.0 / (1364.0 * 262.0 - 2.0) }
    }

    pub fn set_inputs(&mut self, i: Inputs) {
        let clean = |mut p: u16| {
            if p & 0x0C00 == 0x0C00 {
                p &= !0x0C00;
            }
            if p & 0x0300 == 0x0300 {
                p &= !0x0300;
            }
            p
        };
        self.bus.pads = [clean(i.p1), clean(i.p2)];
    }

    /// Run until the start of the next V-blank.
    pub fn run_frame(&mut self) {
        self.bus.frame_done = false;
        // Bounded: a stopped CPU still lets the clock run (`idle`).
        let limit = self.bus.clock + 2 * 1364 * 315;
        while !self.bus.frame_done && self.bus.clock < limit {
            self.cpu.step(&mut self.bus);
        }
        self.bus.pump_audio();
    }

    /// The finished picture: 0x00RRGGBB, (pixels, width, height).
    pub fn framebuffer(&self) -> (&[u32], usize, usize) {
        self.bus.ppu.frame()
    }

    /// Interleaved stereo i16 at `AUDIO_HZ` since the last call.
    pub fn take_audio(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.bus.out)
    }

    pub fn frame_count(&self) -> u64 {
        self.bus.frames
    }

    /// Battery RAM: the cartridge's, followed by any the coprocessor
    /// keeps itself.
    pub fn nvram(&self) -> Option<Vec<u8>> {
        let mut v = if self.bus.cart.battery && self.bus.cart.sram > 0 { self.bus.sram.clone() } else { Vec::new() };
        if let Some(extra) = self.bus.coproc.as_ref().and_then(|c| c.battery()) {
            v.extend(extra);
        }
        (!v.is_empty()).then_some(v)
    }

    pub fn set_nvram(&mut self, data: &[u8]) {
        let cart = if self.bus.cart.battery && self.bus.cart.sram > 0 { self.bus.sram.len().min(data.len()) } else { 0 };
        self.bus.sram[..cart].copy_from_slice(&data[..cart]);
        if let Some(c) = self.bus.coproc.as_mut() {
            c.set_battery(&data[cart..]);
        }
    }

    /// CPU-space read without side effects on I/O (debug, tests).
    pub fn peek(&self, addr: u32) -> u8 {
        match self.bus.page(addr) {
            Page::Rom(o) => self.bus.cart.rom[o as usize + (addr as usize & 0xFFF)],
            Page::Wram(o) => self.bus.wram[o as usize + (addr as usize & 0xFFF)],
            Page::Sram => {
                let o = self.bus.cart.sram_offset((addr >> 16) as u8, addr as u16).unwrap_or(0);
                self.bus.sram[o]
            }
            _ => self.bus.mdr,
        }
    }

    pub fn save_state(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.buf.extend_from_slice(STATE_MAGIC);
        w.u64(self.rom_hash);
        self.cpu.save(&mut w);
        let b = &self.bus;
        w.bytes(&b.wram);
        w.bytes(&b.sram);
        b.ppu.save(&mut w);
        b.apu.save(&mut w);
        w.u64(b.clock);
        w.u32(b.h);
        w.u16(b.line);
        w.bool(b.field);
        w.u64(b.frames);
        for v in [b.nmitimen, b.wrio, b.wrmpya, b.mdr, b.hdma_en, b.hdma_do, b.hdma_live] {
            w.u8(v);
        }
        for v in [b.wrdiv, b.htime, b.vtime, b.rddiv, b.rdmpy] {
            w.u16(v);
        }
        for f in [b.memsel, b.nmi_flag, b.irq_flag, b.vblank, b.strobe] {
            w.bool(f);
        }
        w.u64(b.joy_busy_until);
        w.u16s(&b.joy);
        w.u16s(&b.serial);
        w.u32(b.wram_addr);
        for c in &b.dma {
            c.save(&mut w);
        }
        if let Some(c) = &b.coproc {
            c.save(&mut w);
        }
        w.buf
    }

    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 16 || &data[..8] != STATE_MAGIC {
            return Err("not a SNES savestate".into());
        }
        let mut r = Reader::new(&data[8..]);
        if r.u64()? != self.rom_hash {
            return Err("savestate is from another game".into());
        }
        let backup = self.save_state();
        let res = self.load_inner(&mut r);
        if res.is_err() {
            let mut r = Reader::new(&backup[16..]);
            let _ = self.load_inner(&mut r);
        }
        res
    }

    fn load_inner(&mut self, r: &mut Reader) -> Result<(), String> {
        self.cpu.load(r)?;
        let b = &mut self.bus;
        r.bytes_into(&mut b.wram)?;
        r.bytes_into(&mut b.sram)?;
        b.ppu.load(r)?;
        b.apu.load(r)?;
        b.clock = r.u64()?;
        b.h = r.u32()?;
        b.line = r.u16()?;
        b.field = r.bool()?;
        b.frames = r.u64()?;
        b.nmitimen = r.u8()?;
        b.wrio = r.u8()?;
        b.wrmpya = r.u8()?;
        b.mdr = r.u8()?;
        b.hdma_en = r.u8()?;
        b.hdma_do = r.u8()?;
        b.hdma_live = r.u8()?;
        b.wrdiv = r.u16()?;
        b.htime = r.u16()?;
        b.vtime = r.u16()?;
        b.rddiv = r.u16()?;
        b.rdmpy = r.u16()?;
        b.memsel = r.bool()?;
        b.nmi_flag = r.bool()?;
        b.irq_flag = r.bool()?;
        b.vblank = r.bool()?;
        b.strobe = r.bool()?;
        b.joy_busy_until = r.u64()?;
        r.u16s_into(&mut b.joy)?;
        r.u16s_into(&mut b.serial)?;
        b.wram_addr = r.u32()? & 0x1FFFF;
        for c in b.dma.iter_mut() {
            c.load(r)?;
        }
        if let Some(c) = b.coproc.as_mut() {
            c.load(r)?;
        }
        b.out.clear();
        Ok(())
    }

    pub fn debug_report(&self) -> String {
        let c = &self.cpu;
        let b = &self.bus;
        let mut s = format!(
            "SNES \"{}\" {:?} {} sram {} chip {:?}\nCPU pc {:02X}:{:04X} a {:04X} x {:04X} y {:04X} s {:04X} d {:04X} db {:02X} p {:02X} e {}\nline {} h {} frame {} nmitimen {:02X} htime {} vtime {} nmi {} irq {} memsel {}\nhdma en {:02X} live {:02X}\n",
            b.cart.title,
            b.cart.map,
            if b.pal { "PAL" } else { "NTSC" },
            b.cart.sram,
            b.cart.chip,
            c.pb,
            c.pc,
            c.a,
            c.x,
            c.y,
            c.s,
            c.d,
            c.db,
            c.p,
            c.e,
            b.line,
            b.h,
            b.frames,
            b.nmitimen,
            b.htime,
            b.vtime,
            b.nmi_flag,
            b.irq_flag,
            b.memsel,
            b.hdma_en,
            b.hdma_live
        );
        for (i, ch) in b.dma.iter().enumerate() {
            s.push_str(&format!(
                "dma{i}: ctrl {:02X} bbad {:02X} a {:02X}:{:04X} das {:02X}:{:04X} a2a {:04X} ntrl {:02X}\n",
                ch.ctrl, ch.bbad, ch.a1b, ch.a1t, ch.dasb, ch.das, ch.a2a, ch.ntrl
            ));
        }
        if let Some(c) = &b.coproc {
            s.push_str(&c.describe());
            s.push('\n');
        }
        s.push_str(&b.ppu.debug_report());
        s.push('\n');
        s.push_str(&b.apu.debug_report());
        s
    }

    pub fn debug_views(&mut self) -> Vec<(&'static str, usize, usize, Vec<u32>)> {
        self.bus.ppu.debug_views()
    }
}

/// FNV-1a: ties savestates to the game they came from.
fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> Snes {
        let img = cart::test_image(cart::Map::LoRom, 0x8_0000, 0x00, 0x00);
        Snes::new(Cart::parse(&img, "t.sfc").unwrap()).unwrap()
    }

    /// HDMA owns its channels: a general DMA started on a channel with
    /// HDMA enabled doesn't transfer (24 of PeterLemon's GSU plot demos
    /// start $420B=#3 while channel 1 runs a blanking HDMA — the 64 KiB
    /// transfer into INIDISP wrecked the picture).
    #[test]
    fn gdma_skips_hdma_channels() {
        let mut s = machine();
        let b = &mut s.bus;
        b.dma[1] = Channel { ctrl: 0x00, bbad: 0x00, a1t: 0x0000, a1b: 0x7E, das: 0x0000, dasb: 0, a2a: 0, ntrl: 0, unused: 0 };
        b.hdma_en = 0x02;
        let before = b.clock;
        b.io_write(0x420B, 0x02);
        assert!(b.clock - before < 1000, "a 64 KiB transfer ran ({} clocks)", b.clock - before);
        // Without HDMA the same channel transfers its full count.
        b.hdma_en = 0;
        b.dma[1].das = 0x0010;
        let before = b.clock;
        b.io_write(0x420B, 0x02);
        assert!(b.clock - before >= 16 * 8);
    }
}
