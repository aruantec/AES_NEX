//! MMC5 (ExROM): four PRG windows mixing ROM and RAM, two CHR bank
//! sets (sprites / 8x16 background), 1 KiB ExRAM usable as a third
//! nametable, extended attributes or plain RAM, a fill-mode
//! nametable, a vertical split, a scanline IRQ, an 8x8 multiplier and
//! two extra pulse channels plus a PCM DAC.
//!
//! The chip watches PPUCTRL / PPUMASK on the CPU bus: the system bus
//! forwards writes to 0x2000-0x2007 to `cpu_write` after the PPU has
//! handled them, and only 0x2000 (8x16 sprites) and 0x2001 (rendering
//! enable) are looked at here.

use super::{Fetch, Mapper};
use crate::nes::cart::Cart;
use aruan_snap::{Reader, Result, Writer};

/// Envelope / length clock: the chip has no frame sequencer, just a
/// fixed divider of roughly 240 Hz.
const FRAME_DIVIDER: u32 = 7457;

const LENGTHS: [u8; 32] = [
    10, 254, 20, 2, 40, 4, 80, 6, 160, 8, 60, 10, 14, 12, 26, 14, 12, 16, 24, 18, 48, 20, 96, 22, 192, 24, 72, 26, 16, 28, 32, 30,
];

/// One MMC5 pulse: a 2A03 pulse without the sweep unit (and without
/// the low-period mute).
#[derive(Clone, Default)]
struct Pulse {
    duty: u8,
    halt: bool,
    constant: bool,
    volume: u8,
    period: u16,
    timer: u16,
    step: u8,
    length: u8,
    enabled: bool,
    env_start: bool,
    env_divider: u8,
    env_level: u8,
}

impl Pulse {
    fn write(&mut self, reg: u16, v: u8) {
        match reg & 3 {
            0 => {
                self.duty = v >> 6;
                self.halt = v & 0x20 != 0;
                self.constant = v & 0x10 != 0;
                self.volume = v & 0x0F;
            }
            1 => {} // no sweep unit
            2 => self.period = (self.period & 0x700) | v as u16,
            _ => {
                self.period = (self.period & 0xFF) | ((v as u16 & 7) << 8);
                if self.enabled {
                    self.length = LENGTHS[(v >> 3) as usize];
                }
                self.step = 0;
                self.env_start = true;
            }
        }
    }

    /// Every other CPU cycle, like the APU's pulse timers.
    fn tick(&mut self) {
        if self.timer == 0 {
            self.timer = self.period;
            self.step = (self.step + 1) & 7;
        } else {
            self.timer -= 1;
        }
    }

    fn quarter(&mut self) {
        if self.env_start {
            self.env_start = false;
            self.env_level = 15;
            self.env_divider = self.volume;
        } else if self.env_divider == 0 {
            self.env_divider = self.volume;
            if self.env_level > 0 {
                self.env_level -= 1;
            } else if self.halt {
                self.env_level = 15;
            }
        } else {
            self.env_divider -= 1;
        }
        if !self.halt && self.length > 0 {
            self.length -= 1;
        }
    }

    fn output(&self) -> u8 {
        // High steps per 8: 12.5%, 25%, 50%, 75%.
        let high = [1, 2, 4, 6][self.duty as usize];
        if self.length == 0 || self.step >= high {
            return 0;
        }
        if self.constant { self.volume } else { self.env_level }
    }

    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.length = 0;
        }
    }

    fn save(&self, w: &mut Writer) {
        for v in [self.duty, self.volume, self.step, self.length, self.env_divider, self.env_level] {
            w.u8(v);
        }
        for f in [self.halt, self.constant, self.enabled, self.env_start] {
            w.bool(f);
        }
        w.u16(self.period);
        w.u16(self.timer);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.duty = r.u8()? & 3;
        self.volume = r.u8()? & 0x0F;
        self.step = r.u8()? & 7;
        self.length = r.u8()?;
        self.env_divider = r.u8()?;
        self.env_level = r.u8()? & 0x0F;
        self.halt = r.bool()?;
        self.constant = r.bool()?;
        self.enabled = r.bool()?;
        self.env_start = r.bool()?;
        self.period = r.u16()? & 0x7FF;
        self.timer = r.u16()? & 0x7FF;
        Ok(())
    }
}

/// Where an 8 KiB CPU window points.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Window {
    Rom(usize),
    Ram(usize),
    /// RAM bank on a chip select with nothing behind it.
    Open,
}

pub struct Mmc5 {
    prg: Vec<u8>,
    chr: Vec<u8>,
    chr_ram: bool,
    wram: Vec<u8>,
    battery: bool,
    exram: Vec<u8>,

    prg_mode: u8,
    chr_mode: u8,
    protect: [u8; 2],
    exram_mode: u8,
    nt_map: u8,
    fill_tile: u8,
    fill_attr: u8,
    /// 0x5113-0x5117.
    prg_regs: [u8; 5],
    /// 0x5120-0x512B, each with the 0x5130 bits it was written under.
    chr_regs: [u16; 12],
    chr_upper: u8,
    /// The last CHR register written was in the background set.
    last_bg_set: bool,

    /// Resolved windows: 0x6000, 0x8000, 0xA000, 0xC000, 0xE000.
    windows: [Window; 5],
    /// Resolved 1 KiB CHR offsets: sprite set and background set.
    chr_a: [usize; 8],
    chr_b: [usize; 8],

    split_ctrl: u8,
    split_scroll: u8,
    split_bank: u8,

    irq_compare: u8,
    irq_enabled: bool,
    irq_pending: bool,
    in_frame: bool,
    counter: u8,

    mul_a: u8,
    mul_b: u8,

    /// PPU state snooped from 0x2000 / 0x2001.
    tall_sprites: bool,
    render_on: bool,

    /// Fetch tracking within the current scanline.
    line: i32,
    bg_fetches: u8,
    sprite_fetches: u8,
    /// The tile in flight: its ExRAM attribute byte, and the split
    /// position when it lies in the split region.
    tile_ext: u8,
    tile_split: bool,
    split_row: u8,
    split_col: u8,
    split_fine: u8,

    pulses: [Pulse; 2],
    pulse_phase: bool,
    frame_count: u32,
    pcm: u8,
    pcm_read_mode: bool,
    pcm_irq_enabled: bool,
    pcm_irq: bool,
}

impl Mmc5 {
    pub fn new(c: &Cart) -> Box<dyn Mapper> {
        Box::new(Self::build(c))
    }

    fn build(c: &Cart) -> Self {
        // A plain iNES header cannot say how much RAM the board has;
        // 64 KiB covers every ExROM variant.
        let wram = if c.nes2 { c.prg_ram } else { 0x10000 };
        let mut m = Self {
            prg: c.prg.clone(),
            chr: c.chr.clone(),
            chr_ram: c.chr_ram,
            wram: vec![0; wram],
            battery: c.battery,
            exram: vec![0; 0x400],
            prg_mode: 3,
            chr_mode: 0,
            protect: [0; 2],
            exram_mode: 0,
            nt_map: 0,
            fill_tile: 0,
            fill_attr: 0,
            prg_regs: [0, 0xFF, 0xFF, 0xFF, 0xFF],
            chr_regs: [0; 12],
            chr_upper: 0,
            last_bg_set: false,
            windows: [Window::Open; 5],
            chr_a: [0; 8],
            chr_b: [0; 8],
            split_ctrl: 0,
            split_scroll: 0,
            split_bank: 0,
            irq_compare: 0,
            irq_enabled: false,
            irq_pending: false,
            in_frame: false,
            counter: 0,
            mul_a: 0xFF,
            mul_b: 0xFF,
            tall_sprites: false,
            render_on: false,
            line: 0,
            bg_fetches: 0,
            sprite_fetches: 0,
            tile_ext: 0,
            tile_split: false,
            split_row: 0,
            split_col: 0,
            split_fine: 0,
            pulses: [Pulse::default(), Pulse::default()],
            pulse_phase: false,
            frame_count: 0,
            pcm: 0,
            pcm_read_mode: false,
            pcm_irq_enabled: false,
            pcm_irq: false,
        };
        m.map_prg();
        m.map_chr();
        m
    }

    /// Offset of an 8 KiB RAM bank. Bit 2 is the chip select; bits 0-1
    /// page within a chip. Boards carry 8 KiB (one chip), 16 KiB (two
    /// 8 KiB chips), 32 KiB (one chip) or 64 KiB (two 32 KiB chips).
    fn ram_window(&self, bank: u8) -> Window {
        let bank = bank as usize & 7;
        let chip = bank >> 2;
        match self.wram.len() {
            0 => Window::Open,
            0x2000 => if chip == 0 { Window::Ram(0) } else { Window::Open },
            0x4000 => Window::Ram(chip * 0x2000),
            0x8000 => if chip == 0 { Window::Ram((bank & 3) * 0x2000) } else { Window::Open },
            n => Window::Ram((bank * 0x2000) % n),
        }
    }

    fn rom_window(&self, bank: u8) -> Window {
        let count = (self.prg.len() / 0x2000).max(1);
        Window::Rom((bank as usize & 0x7F) % count * 0x2000)
    }

    /// Window for register `v` (bit 7 = ROM) at 8 KiB sub-bank `sub`
    /// of a window `size` 8 KiB banks wide.
    fn window(&self, v: u8, size: u8, sub: u8, force_rom: bool) -> Window {
        let bank = (v & 0x7F & !(size - 1)) | sub;
        if force_rom || v & 0x80 != 0 { self.rom_window(bank) } else { self.ram_window(bank) }
    }

    fn map_prg(&mut self) {
        let r = self.prg_regs;
        self.windows[0] = self.ram_window(r[0]);
        let w = match self.prg_mode & 3 {
            0 => [0, 1, 2, 3].map(|i| self.window(r[4], 4, i, true)),
            1 => [
                self.window(r[2], 2, 0, false),
                self.window(r[2], 2, 1, false),
                self.window(r[4], 2, 0, true),
                self.window(r[4], 2, 1, true),
            ],
            2 => [
                self.window(r[2], 2, 0, false),
                self.window(r[2], 2, 1, false),
                self.window(r[3], 1, 0, false),
                self.window(r[4], 1, 0, true),
            ],
            _ => [
                self.window(r[1], 1, 0, false),
                self.window(r[2], 1, 0, false),
                self.window(r[3], 1, 0, false),
                self.window(r[4], 1, 0, true),
            ],
        };
        self.windows[1..].copy_from_slice(&w);
    }

    fn chr_offset(&self, bank: usize, kb: usize, sub: usize) -> usize {
        let len = self.chr.len().max(0x400);
        (bank * kb * 0x400 + sub * 0x400) % len
    }

    fn map_chr(&mut self) {
        let r = self.chr_regs.map(|v| v as usize);
        for s in 0..8 {
            let (a, b) = match self.chr_mode & 3 {
                0 => (self.chr_offset(r[7], 8, s), self.chr_offset(r[11], 8, s)),
                1 => (self.chr_offset(r[3 + (s / 4) * 4], 4, s & 3), self.chr_offset(r[11], 4, s & 3)),
                2 => (self.chr_offset(r[1 + (s / 2) * 2], 2, s & 1), self.chr_offset(r[9 + ((s / 2) & 1) * 2], 2, s & 1)),
                _ => (self.chr_offset(r[s], 1, 0), self.chr_offset(r[8 + (s & 3)], 1, 0)),
            };
            self.chr_a[s] = a;
            self.chr_b[s] = b;
        }
    }

    fn ram_writable(&self) -> bool {
        self.protect[0] & 3 == 2 && self.protect[1] & 3 == 1
    }

    fn read_window(&self, w: Window, addr: u16) -> Option<u8> {
        let o = addr as usize & 0x1FFF;
        match w {
            Window::Rom(base) => Some(self.prg[(base + o) % self.prg.len()]),
            Window::Ram(base) => Some(self.wram[base + o]),
            Window::Open => None,
        }
    }

    fn write_window(&mut self, w: Window, addr: u16, v: u8) {
        if let Window::Ram(base) = w {
            if self.ram_writable() {
                self.wram[base + (addr as usize & 0x1FFF)] = v;
            }
        }
    }

    /// 8x16 sprites with rendering on split the CHR sets.
    fn split_sets(&self) -> bool {
        self.tall_sprites && self.render_on
    }

    fn read_set(&self, set: &[usize; 8], addr: u16) -> u8 {
        let i = set[(addr >> 10) as usize & 7] + (addr as usize & 0x3FF);
        self.chr[i % self.chr.len()]
    }

    fn pattern(&self, addr: u16, kind: Fetch) -> u8 {
        match kind {
            Fetch::Bg if self.tile_split => {
                let a = (addr as usize & 0x0FF8) | self.split_fine as usize;
                self.chr[(self.split_bank as usize * 0x1000 + a) % self.chr.len()]
            }
            Fetch::Bg if self.exram_mode == 1 => {
                // 4 KiB bank from ExRAM bits 0-5, 0x5130 on top, live.
                let bank = ((self.chr_upper as usize & 3) << 6) | (self.tile_ext as usize & 0x3F);
                self.chr[(bank * 0x1000 + (addr as usize & 0x0FFF)) % self.chr.len()]
            }
            Fetch::Bg | Fetch::Name | Fetch::Attr if self.split_sets() => self.read_set(&self.chr_b, addr),
            Fetch::Other if self.last_bg_set => self.read_set(&self.chr_b, addr),
            _ => self.read_set(&self.chr_a, addr),
        }
    }

    fn nt_read(&self, addr: u16, ciram: &[u8; 0x800]) -> u8 {
        let t = (addr >> 10) & 3;
        let o = addr as usize & 0x3FF;
        match (self.nt_map >> (t * 2)) & 3 {
            0 => ciram[o],
            1 => ciram[0x400 + o],
            2 => if self.exram_mode < 2 { self.exram[o] } else { 0 },
            _ => if o >= 0x3C0 { (self.fill_attr & 3) * 0x55 } else { self.fill_tile },
        }
    }

    /// Vertical position inside the split region for screen line `line`.
    fn split_y(&self, line: i32) -> u8 {
        let start = self.split_scroll as i32;
        let line = line.max(0);
        if start < 240 { ((start + line) % 240) as u8 } else { ((start + line) % 256) as u8 }
    }

    /// A background nametable fetch: work out which screen column it
    /// is for and whether it falls in the split region. The PPU
    /// fetches columns 2-33 during dots 1-256 (two Bg pattern bytes
    /// each), then after the 16 sprite pattern fetches it prefetches
    /// columns 0-1 of the next line. Nametable fetches between the
    /// two (the sprite phase's garbage reads) are ignored.
    fn start_tile(&mut self, addr: u16) -> Option<u8> {
        let (col, line) = if self.bg_fetches < 64 {
            (self.bg_fetches / 2 + 2, self.line)
        } else if self.sprite_fetches >= 16 && self.bg_fetches < 68 {
            ((self.bg_fetches - 64) / 2, self.line + 1)
        } else {
            self.tile_split = false;
            return None;
        };
        let ctrl = self.split_ctrl;
        let threshold = ctrl & 0x1F;
        let inside = if ctrl & 0x40 != 0 { col >= threshold } else { col < threshold };
        self.tile_split = ctrl & 0x80 != 0 && self.exram_mode < 2 && self.in_frame && inside;
        if self.tile_split {
            let y = self.split_y(line);
            self.split_row = y / 8;
            self.split_col = col & 31;
            self.split_fine = y & 7;
            return Some(self.exram[self.split_row as usize * 32 + self.split_col as usize]);
        }
        if self.exram_mode == 1 {
            self.tile_ext = self.exram[addr as usize & 0x3FF];
        }
        None
    }

    fn clock_audio(&mut self) {
        self.pulse_phase = !self.pulse_phase;
        if self.pulse_phase {
            for p in self.pulses.iter_mut() {
                p.tick();
            }
        }
        self.frame_count += 1;
        if self.frame_count >= FRAME_DIVIDER {
            self.frame_count = 0;
            for p in self.pulses.iter_mut() {
                p.quarter();
            }
        }
    }

    fn pcm_value(&mut self, v: u8) {
        if v == 0 {
            // A zero byte leaves the DAC alone and raises the IRQ.
            self.pcm_irq = true;
        } else {
            self.pcm = v;
        }
    }

    fn write_reg(&mut self, addr: u16, v: u8) {
        match addr {
            0x5000..=0x5007 => self.pulses[((addr >> 2) & 1) as usize].write(addr, v),
            0x5010 => {
                self.pcm_read_mode = v & 1 != 0;
                self.pcm_irq_enabled = v & 0x80 != 0;
            }
            0x5011 => {
                if !self.pcm_read_mode {
                    self.pcm_value(v);
                }
            }
            0x5015 => {
                self.pulses[0].set_enabled(v & 1 != 0);
                self.pulses[1].set_enabled(v & 2 != 0);
            }
            0x5100 => {
                self.prg_mode = v & 3;
                self.map_prg();
            }
            0x5101 => {
                self.chr_mode = v & 3;
                self.map_chr();
            }
            0x5102 => self.protect[0] = v,
            0x5103 => self.protect[1] = v,
            0x5104 => self.exram_mode = v & 3,
            0x5105 => self.nt_map = v,
            0x5106 => self.fill_tile = v,
            0x5107 => self.fill_attr = v & 3,
            0x5113..=0x5117 => {
                self.prg_regs[(addr - 0x5113) as usize] = v;
                self.map_prg();
            }
            0x5120..=0x512B => {
                let i = (addr - 0x5120) as usize;
                self.chr_regs[i] = ((self.chr_upper as u16 & 3) << 8) | v as u16;
                self.last_bg_set = i >= 8;
                self.map_chr();
            }
            0x5130 => self.chr_upper = v & 3,
            0x5200 => self.split_ctrl = v,
            0x5201 => self.split_scroll = v,
            0x5202 => self.split_bank = v,
            0x5203 => self.irq_compare = v,
            0x5204 => self.irq_enabled = v & 0x80 != 0,
            0x5205 => self.mul_a = v,
            0x5206 => self.mul_b = v,
            0x5C00..=0x5FFF => {
                let i = addr as usize & 0x3FF;
                match self.exram_mode {
                    // Nametable modes: written only while rendering,
                    // otherwise a zero lands.
                    0 | 1 => self.exram[i] = if self.in_frame { v } else { 0 },
                    2 => self.exram[i] = v,
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn peek_reg(&self, addr: u16) -> Option<u8> {
        let product = self.mul_a as u16 * self.mul_b as u16;
        match addr {
            0x5010 => Some(if self.pcm_irq && self.pcm_irq_enabled { 0x80 } else { 0 }),
            0x5015 => Some((self.pulses[0].length > 0) as u8 | ((self.pulses[1].length > 0) as u8) << 1),
            0x5204 => Some(((self.irq_pending as u8) << 7) | ((self.in_frame as u8) << 6)),
            0x5205 => Some(product as u8),
            0x5206 => Some((product >> 8) as u8),
            0x5C00..=0x5FFF if self.exram_mode >= 2 => Some(self.exram[addr as usize & 0x3FF]),
            _ => None,
        }
    }
}

impl Mapper for Mmc5 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        let v = self.cpu_peek(addr);
        match addr {
            0x5010 => self.pcm_irq = false,
            0x5204 => self.irq_pending = false,
            0x8000..=0xBFFF if self.pcm_read_mode => {
                if let Some(b) = v {
                    self.pcm_value(b);
                }
            }
            // Fetching the NMI vector ends the frame.
            0xFFFA | 0xFFFB => self.in_frame = false,
            _ => {}
        }
        v
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x5000..=0x5FFF => self.peek_reg(addr),
            0x6000..=0xFFFF => self.read_window(self.windows[((addr - 0x6000) >> 13) as usize], addr),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            // Snooped PPU registers (forwarded by the bus).
            0x2000 => self.tall_sprites = v & 0x20 != 0,
            0x2001 => {
                self.render_on = v & 0x18 != 0;
                if !self.render_on {
                    self.in_frame = false;
                }
            }
            0x5000..=0x5FFF => self.write_reg(addr, v),
            0x6000..=0xFFFF => {
                let w = self.windows[((addr - 0x6000) >> 13) as usize];
                self.write_window(w, addr, v);
            }
            _ => {}
        }
    }

    fn ppu_read(&mut self, addr: u16, kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        let addr = addr & 0x3FFF;
        if addr < 0x2000 {
            let v = self.pattern(addr, kind);
            match kind {
                Fetch::Bg => self.bg_fetches = self.bg_fetches.saturating_add(1),
                Fetch::Sprite => self.sprite_fetches = self.sprite_fetches.saturating_add(1),
                _ => {}
            }
            return v;
        }
        match kind {
            Fetch::Name => {
                if let Some(v) = self.start_tile(addr) {
                    return v;
                }
            }
            Fetch::Attr if self.tile_split => {
                let (row, col) = (self.split_row as usize, self.split_col as usize);
                let a = self.exram[0x3C0 + (row / 4) * 8 + col / 4];
                let shift = ((row & 2) << 1) | (col & 2);
                // The PPU picks its quadrant from its own scroll, so
                // the palette goes into all four.
                return ((a >> shift) & 3) * 0x55;
            }
            Fetch::Attr if self.exram_mode == 1 => return (self.tile_ext >> 6) * 0x55,
            _ => {}
        }
        self.nt_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        let addr = addr & 0x3FFF;
        if addr < 0x2000 {
            if self.chr_ram {
                let set = if self.last_bg_set { self.chr_b } else { self.chr_a };
                let n = self.chr.len();
                self.chr[(set[(addr >> 10) as usize & 7] + (addr as usize & 0x3FF)) % n] = v;
            }
            return;
        }
        let t = (addr >> 10) & 3;
        let o = addr as usize & 0x3FF;
        match (self.nt_map >> (t * 2)) & 3 {
            0 => ciram[o] = v,
            1 => ciram[0x400 + o] = v,
            2 if self.exram_mode < 2 => self.exram[o] = v,
            _ => {}
        }
    }

    /// The chip spots each scanline by its nametable fetch pattern;
    /// the PPU's line notification stands in for that. The first line
    /// seen with rendering on enters the frame with the counter at 0,
    /// each later one counts up and compares against 0x5203.
    fn scanline(&mut self, line: i32, rendering: bool) {
        self.line = line;
        self.bg_fetches = 0;
        self.sprite_fetches = 0;
        self.tile_split = false;
        if !rendering {
            self.in_frame = false;
            return;
        }
        if (0..240).contains(&line) {
            if !self.in_frame {
                self.in_frame = true;
                self.counter = 0;
            } else {
                self.counter = self.counter.wrapping_add(1);
                if self.counter == self.irq_compare && self.irq_compare != 0 {
                    self.irq_pending = true;
                }
            }
        } else if line >= 240 {
            self.in_frame = false;
        }
    }

    fn cpu_clock(&mut self) {
        self.clock_audio();
    }

    fn irq(&self) -> bool {
        (self.irq_enabled && self.irq_pending) || (self.pcm_irq_enabled && self.pcm_irq)
    }

    fn audio(&mut self) -> f32 {
        let p = (self.pulses[0].output() + self.pulses[1].output()) as f32;
        let pulse = if p == 0.0 { 0.0 } else { 95.88 / (8128.0 / p + 100.0) };
        let pcm = if self.pcm == 0 { 0.0 } else { 159.79 / (22638.0 / self.pcm as f32 + 100.0) };
        pulse + pcm
    }

    fn battery(&self) -> Option<Vec<u8>> {
        (self.battery && !self.wram.is_empty()).then(|| self.wram.clone())
    }

    fn set_battery(&mut self, data: &[u8]) {
        let n = data.len().min(self.wram.len());
        self.wram[..n].copy_from_slice(&data[..n]);
    }

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.wram);
        w.bytes(&self.exram);
        w.bytes(if self.chr_ram { &self.chr } else { &[] });
        for v in [
            self.prg_mode,
            self.chr_mode,
            self.protect[0],
            self.protect[1],
            self.exram_mode,
            self.nt_map,
            self.fill_tile,
            self.fill_attr,
            self.chr_upper,
            self.split_ctrl,
            self.split_scroll,
            self.split_bank,
            self.irq_compare,
            self.counter,
            self.mul_a,
            self.mul_b,
            self.bg_fetches,
            self.sprite_fetches,
            self.tile_ext,
            self.split_row,
            self.split_col,
            self.split_fine,
            self.pcm,
        ] {
            w.u8(v);
        }
        w.bytes(&self.prg_regs);
        w.u16s(&self.chr_regs);
        for f in [
            self.last_bg_set,
            self.irq_enabled,
            self.irq_pending,
            self.in_frame,
            self.tall_sprites,
            self.render_on,
            self.tile_split,
            self.pulse_phase,
            self.pcm_read_mode,
            self.pcm_irq_enabled,
            self.pcm_irq,
        ] {
            w.bool(f);
        }
        w.i32(self.line);
        w.u32(self.frame_count);
        for p in &self.pulses {
            p.save(w);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.wram)?;
        r.bytes_into(&mut self.exram)?;
        let chr = r.bytes()?;
        if self.chr_ram {
            if chr.len() != self.chr.len() {
                return Err("savestate size mismatch".into());
            }
            self.chr = chr;
        }
        self.prg_mode = r.u8()? & 3;
        self.chr_mode = r.u8()? & 3;
        self.protect = [r.u8()?, r.u8()?];
        self.exram_mode = r.u8()? & 3;
        self.nt_map = r.u8()?;
        self.fill_tile = r.u8()?;
        self.fill_attr = r.u8()? & 3;
        self.chr_upper = r.u8()? & 3;
        self.split_ctrl = r.u8()?;
        self.split_scroll = r.u8()?;
        self.split_bank = r.u8()?;
        self.irq_compare = r.u8()?;
        self.counter = r.u8()?;
        self.mul_a = r.u8()?;
        self.mul_b = r.u8()?;
        self.bg_fetches = r.u8()?;
        self.sprite_fetches = r.u8()?;
        self.tile_ext = r.u8()?;
        self.split_row = r.u8()? & 31;
        self.split_col = r.u8()? & 31;
        self.split_fine = r.u8()? & 7;
        self.pcm = r.u8()?;
        r.bytes_into(&mut self.prg_regs)?;
        r.u16s_into(&mut self.chr_regs)?;
        self.last_bg_set = r.bool()?;
        self.irq_enabled = r.bool()?;
        self.irq_pending = r.bool()?;
        self.in_frame = r.bool()?;
        self.tall_sprites = r.bool()?;
        self.render_on = r.bool()?;
        self.tile_split = r.bool()?;
        self.pulse_phase = r.bool()?;
        self.pcm_read_mode = r.bool()?;
        self.pcm_irq_enabled = r.bool()?;
        self.pcm_irq = r.bool()?;
        self.line = r.i32()?;
        self.frame_count = r.u32()? % FRAME_DIVIDER;
        for p in self.pulses.iter_mut() {
            p.load(r)?;
        }
        self.map_prg();
        self.map_chr();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "MMC5 prg mode {} {:02X?} chr mode {} exram mode {} nt {:02X} split {:02X} irq cmp {} ctr {} en {} pend {} in-frame {} wram {}K",
            self.prg_mode,
            self.prg_regs,
            self.chr_mode,
            self.exram_mode,
            self.nt_map,
            self.split_ctrl,
            self.irq_compare,
            self.counter,
            self.irq_enabled,
            self.irq_pending,
            self.in_frame,
            self.wram.len() / 1024
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nes::cart::image;

    /// 128 KiB PRG with each 8 KiB bank tagged by its number, 64 KiB
    /// CHR with each 1 KiB bank tagged likewise.
    fn board() -> Mmc5 {
        let mut img = image(5, 8, 8, 0x02);
        for b in 0..16 {
            img[16 + b * 0x2000] = b as u8;
        }
        let chr = 16 + 8 * 0x4000;
        for b in 0..64 {
            img[chr + b * 0x400] = b as u8;
        }
        Mmc5::build(&Cart::parse(&img, "x.nes").unwrap())
    }

    #[test]
    fn mmc5_multiplier() {
        let mut m = board();
        assert_eq!((m.cpu_read(0x5205), m.cpu_read(0x5206)), (Some(0x01), Some(0xFE)));
        m.cpu_write(0x5205, 200);
        m.cpu_write(0x5206, 123);
        let p = 200u16 * 123;
        assert_eq!(m.cpu_read(0x5205), Some(p as u8));
        assert_eq!(m.cpu_read(0x5206), Some((p >> 8) as u8));
    }

    #[test]
    fn mmc5_scanline_irq_compare_and_ack() {
        let mut m = board();
        m.cpu_write(0x5203, 10);
        m.cpu_write(0x5204, 0x80);
        m.scanline(-1, true);
        for line in 0..10 {
            m.scanline(line, true);
            assert!(!m.irq(), "early IRQ at line {line}");
        }
        assert_eq!(m.cpu_peek(0x5204), Some(0x40));
        m.scanline(10, true);
        assert!(m.irq());
        assert_eq!(m.cpu_read(0x5204), Some(0xC0));
        assert!(!m.irq());
        assert_eq!(m.cpu_read(0x5204), Some(0x40));
        for line in 11..240 {
            m.scanline(line, true);
        }
        m.scanline(240, true);
        assert_eq!(m.cpu_read(0x5204), Some(0x00));
        // Pending without the enable bit holds the line low.
        m.cpu_write(0x5204, 0);
        for line in 0..=10 {
            m.scanline(line, true);
        }
        assert!(!m.irq());
        assert_eq!(m.cpu_read(0x5204), Some(0xC0));
        // Rendering off ends the frame.
        m.scanline(11, false);
        assert_eq!(m.cpu_peek(0x5204), Some(0x00));
    }

    #[test]
    fn mmc5_prg_modes() {
        let mut m = board();
        // Power-up: mode 3, last bank everywhere above 0x8000.
        assert_eq!(m.cpu_peek(0xE000), Some(15));
        m.cpu_write(0x5100, 0);
        m.cpu_write(0x5117, 0x85);
        assert_eq!([0x8000, 0xA000, 0xC000, 0xE000].map(|a| m.cpu_peek(a).unwrap()), [4, 5, 6, 7]);
        m.cpu_write(0x5100, 1);
        m.cpu_write(0x5115, 0x83);
        m.cpu_write(0x5117, 0x8F);
        assert_eq!([0x8000, 0xA000, 0xC000, 0xE000].map(|a| m.cpu_peek(a).unwrap()), [2, 3, 14, 15]);
        m.cpu_write(0x5100, 2);
        m.cpu_write(0x5116, 0x89);
        assert_eq!([0x8000, 0xA000, 0xC000, 0xE000].map(|a| m.cpu_peek(a).unwrap()), [2, 3, 9, 15]);
        m.cpu_write(0x5100, 3);
        m.cpu_write(0x5114, 0x81);
        m.cpu_write(0x5115, 0x8A);
        assert_eq!([0x8000, 0xA000, 0xC000, 0xE000].map(|a| m.cpu_peek(a).unwrap()), [1, 10, 9, 15]);
        // RAM in a ROM window, behind the write protection.
        m.cpu_write(0x5115, 0x02);
        m.cpu_write(0xA000, 0x55);
        assert_eq!(m.cpu_peek(0xA000), Some(0));
        m.cpu_write(0x5102, 2);
        m.cpu_write(0x5103, 1);
        m.cpu_write(0xA000, 0x55);
        assert_eq!(m.cpu_peek(0xA000), Some(0x55));
        m.cpu_write(0x5113, 2);
        assert_eq!(m.cpu_peek(0x6000), Some(0x55));
        // ROM ignores writes.
        m.cpu_write(0x8000, 0x77);
        assert_eq!(m.cpu_peek(0x8000), Some(1));
    }

    #[test]
    fn mmc5_ram_chip_layouts() {
        let mut img = image(5, 8, 8, 0x02);
        img[7] |= 0x08; // NES 2.0
        img[10] = 0x70; // 8 KiB
        let m = Mmc5::build(&Cart::parse(&img, "x.nes").unwrap());
        assert_eq!(m.ram_window(3), Window::Ram(0));
        assert_eq!(m.ram_window(4), Window::Open);
        img[10] = 0x77; // 8 + 8 KiB
        let m = Mmc5::build(&Cart::parse(&img, "x.nes").unwrap());
        assert_eq!((m.ram_window(1), m.ram_window(5)), (Window::Ram(0), Window::Ram(0x2000)));
    }

    #[test]
    fn mmc5_chr_sets_and_8x16() {
        let mut m = board();
        let ciram = [0u8; 0x800];
        m.cpu_write(0x5101, 3);
        for i in 0..8 {
            m.cpu_write(0x5120 + i, 10 + i as u8);
        }
        for i in 0..4 {
            m.cpu_write(0x5128 + i, 40 + i as u8);
        }
        // 8x8: the sprite set serves the background too.
        assert_eq!(m.ppu_read(0x0400, Fetch::Bg, &ciram), 11);
        m.cpu_write(0x2000, 0x20);
        m.cpu_write(0x2001, 0x18);
        assert_eq!(m.ppu_read(0x0400, Fetch::Bg, &ciram), 41);
        assert_eq!(m.ppu_read(0x1400, Fetch::Bg, &ciram), 41);
        assert_eq!(m.ppu_read(0x1400, Fetch::Sprite, &ciram), 15);
        // PPUDATA uses the set written last.
        assert_eq!(m.ppu_read(0x0000, Fetch::Other, &ciram), 40);
        // Upper bits latch at write time.
        m.cpu_write(0x5130, 1);
        m.cpu_write(0x5120, 2);
        m.cpu_write(0x5130, 0);
        assert_eq!(m.ppu_read(0x0000, Fetch::Sprite, &ciram), (0x102 % 64) as u8);
    }

    #[test]
    fn mmc5_nametable_mapping_and_exram() {
        let mut m = board();
        let mut ciram = [0u8; 0x800];
        ciram[5] = 0xA1;
        ciram[0x405] = 0xB2;
        // Tables: CIRAM A, CIRAM B, ExRAM, fill.
        m.cpu_write(0x5105, 0b11_10_01_00);
        m.cpu_write(0x5106, 0x33);
        m.cpu_write(0x5107, 2);
        m.cpu_write(0x5104, 2);
        m.cpu_write(0x5C05, 0xC3);
        assert_eq!(m.cpu_peek(0x5C05), Some(0xC3));
        // ExRAM in CPU mode is no nametable.
        assert_eq!(m.ppu_read(0x2805, Fetch::Other, &ciram), 0);
        m.cpu_write(0x5104, 0);
        assert_eq!(m.cpu_peek(0x5C05), None);
        assert_eq!(m.ppu_read(0x2005, Fetch::Other, &ciram), 0xA1);
        assert_eq!(m.ppu_read(0x2405, Fetch::Other, &ciram), 0xB2);
        assert_eq!(m.ppu_read(0x2805, Fetch::Other, &ciram), 0xC3);
        assert_eq!(m.ppu_read(0x2C05, Fetch::Other, &ciram), 0x33);
        assert_eq!(m.ppu_read(0x2FC5, Fetch::Other, &ciram), 0xAA);
        // PPU writes reach ExRAM through the mapping.
        m.ppu_write(0x2810, 0x44, &mut ciram);
        assert_eq!(m.exram[0x10], 0x44);
        // Nametable mode: CPU writes outside rendering store zero.
        m.cpu_write(0x5C10, 0x99);
        assert_eq!(m.exram[0x10], 0);
        m.scanline(0, true);
        m.cpu_write(0x5C10, 0x99);
        assert_eq!(m.exram[0x10], 0x99);
    }

    #[test]
    fn mmc5_extended_attributes() {
        let mut m = board();
        let ciram = [0u8; 0x800];
        m.cpu_write(0x5104, 2);
        m.cpu_write(0x5C21, 0x80 | 3); // palette 2, 4 KiB bank 3
        m.cpu_write(0x5104, 1);
        m.scanline(5, true);
        m.ppu_read(0x2021, Fetch::Name, &ciram);
        assert_eq!(m.ppu_read(0x23C8, Fetch::Attr, &ciram), 0xAA);
        assert_eq!(m.ppu_read(0x0000, Fetch::Bg, &ciram), 12);
        assert_eq!(m.ppu_read(0x0400, Fetch::Bg, &ciram), 13);
    }

    #[test]
    fn mmc5_split_region_reads_exram() {
        let mut m = board();
        let ciram = [0u8; 0x800];
        m.cpu_write(0x5104, 2);
        m.cpu_write(0x5C00 + 2 * 32 + 3, 0x5A); // row 2, column 3
        m.cpu_write(0x5104, 0);
        m.cpu_write(0x5200, 0x80 | 4); // left of column 4
        m.cpu_write(0x5201, 0);
        m.cpu_write(0x5202, 2);
        m.scanline(16, true); // split y 16: row 2, fine 0
        // Column 2, then column 3 after one tile's pattern pair.
        m.ppu_read(0x2000, Fetch::Name, &ciram);
        m.ppu_read(0x0000, Fetch::Bg, &ciram);
        m.ppu_read(0x0008, Fetch::Bg, &ciram);
        assert_eq!(m.ppu_read(0x2001, Fetch::Name, &ciram), 0x5A);
        assert_eq!(m.ppu_read(0x0000, Fetch::Bg, &ciram), 8);
        m.ppu_read(0x0008, Fetch::Bg, &ciram);
        // Column 4 is outside.
        assert_eq!(m.ppu_read(0x2002, Fetch::Name, &ciram), 0);
    }

    #[test]
    fn mmc5_pulse_audio() {
        let mut m = board();
        assert_eq!(m.audio(), 0.0);
        m.cpu_write(0x5015, 1);
        m.cpu_write(0x5000, 0xBF); // 50%, constant volume 15
        m.cpu_write(0x5002, 0x20);
        m.cpu_write(0x5003, 0x08);
        assert_eq!(m.cpu_read(0x5015), Some(1));
        let mut peak = 0.0f32;
        for _ in 0..2000 {
            m.cpu_clock();
            peak = peak.max(m.audio());
        }
        assert!(peak > 0.1 && peak < 0.2, "{peak}");
        m.cpu_write(0x5011, 0x80);
        assert!(m.audio() > 0.0);
    }

    #[test]
    fn mmc5_save_load_round_trip() {
        let mut m = board();
        m.cpu_write(0x5100, 2);
        m.cpu_write(0x5115, 0x84);
        m.cpu_write(0x5101, 1);
        m.cpu_write(0x5127, 7);
        m.cpu_write(0x5102, 2);
        m.cpu_write(0x5103, 1);
        m.cpu_write(0x5113, 1);
        m.cpu_write(0x6123, 0x42);
        m.cpu_write(0x5203, 33);
        m.cpu_write(0x5204, 0x80);
        m.cpu_write(0x5104, 2);
        m.cpu_write(0x5C07, 0x99);
        let mut w = Writer::new();
        m.save(&mut w);
        let mut n = board();
        n.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(n.cpu_peek(0x8000), Some(4));
        assert_eq!(n.cpu_peek(0x6123), Some(0x42));
        assert_eq!(n.cpu_peek(0x5C07), Some(0x99));
        assert_eq!(n.irq_compare, 33);
        assert_eq!(n.chr_a, m.chr_a);
        let mut w2 = Writer::new();
        n.save(&mut w2);
        assert_eq!(w.buf, w2.buf);
        assert!(n.battery().is_some());
    }
}
