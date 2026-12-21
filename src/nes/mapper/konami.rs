//! Konami VRC family: VRC2/VRC4 (21, 22, 23, 25), VRC6 (24, 26) with
//! its pulse/sawtooth audio, VRC3 (73), VRC1 (75) and VRC7 (85) with
//! its two-operator FM synthesizer.

use super::{Board, Fetch, Mapper, board_common};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

pub fn create(c: &Cart) -> Box<dyn Mapper> {
    match c.mapper {
        24 | 26 => Box::new(Vrc6::new(c)),
        73 => Box::new(Vrc3::new(c)),
        75 => Box::new(Vrc1::new(c)),
        85 => Box::new(Vrc7::new(c)),
        _ => Box::new(Vrc24::new(c)),
    }
}

/// Mirroring from the two-bit VRC nametable field: vertical,
/// horizontal, one-screen lower, one-screen upper.
fn vrc_mirroring(v: u8) -> Mirroring {
    match v & 3 {
        0 => Mirroring::Vertical,
        1 => Mirroring::Horizontal,
        2 => Mirroring::SingleA,
        _ => Mirroring::SingleB,
    }
}

fn set_mirroring(b: &mut Board, m: Mirroring) {
    if b.mirroring != Mirroring::FourScreen {
        b.mirroring = m;
    }
}

// ---------------------------------------------------------------------
// The IRQ counter shared by VRC4, VRC6 and VRC7.

/// 8-bit up-counter reloaded from a latch on overflow. In scanline
/// mode a prescaler divides M2 by 113 2/3 (341 PPU dots / 3).
#[derive(Clone, Default)]
struct VrcIrq {
    latch: u8,
    counter: u8,
    prescaler: i16,
    enabled: bool,
    /// The "A" bit: what an acknowledge copies into `enabled`.
    enable_after_ack: bool,
    cycle_mode: bool,
    line: bool,
}

impl VrcIrq {
    fn control(&mut self, v: u8) {
        self.enable_after_ack = v & 1 != 0;
        self.enabled = v & 2 != 0;
        self.cycle_mode = v & 4 != 0;
        self.line = false;
        self.prescaler = 341;
        if self.enabled {
            self.counter = self.latch;
        }
    }

    fn acknowledge(&mut self) {
        self.line = false;
        self.enabled = self.enable_after_ack;
    }

    fn clock(&mut self) {
        if !self.enabled {
            return;
        }
        if self.cycle_mode {
            self.tick();
        } else {
            self.prescaler -= 3;
            if self.prescaler <= 0 {
                self.prescaler += 341;
                self.tick();
            }
        }
    }

    fn tick(&mut self) {
        if self.counter == 0xFF {
            self.counter = self.latch;
            self.line = true;
        } else {
            self.counter += 1;
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u8(self.latch);
        w.u8(self.counter);
        w.u16(self.prescaler as u16);
        for f in [self.enabled, self.enable_after_ack, self.cycle_mode, self.line] {
            w.bool(f);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.latch = r.u8()?;
        self.counter = r.u8()?;
        self.prescaler = (r.u16()? as i16).clamp(-2, 341);
        self.enabled = r.bool()?;
        self.enable_after_ack = r.bool()?;
        self.cycle_mode = r.bool()?;
        self.line = r.bool()?;
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "irq latch {:02X} counter {:02X} en {} cyc {} line {}",
            self.latch, self.counter, self.enabled, self.cycle_mode, self.line
        )
    }
}

// ---------------------------------------------------------------------
// VRC2 / VRC4

/// VRC2/VRC4. The chip's two register-select pins sit on different CPU
/// address lines per board; `sel` holds the address bits that drive
/// select bit 0 and bit 1. Without a submapper, both of a mapper
/// number's wirings are decoded at once (their address pairs never
/// overlap).
pub struct Vrc24 {
    b: Board,
    vrc2: bool,
    /// iNES image of 23/25: VRC2 or VRC4 is unknown. Behave as VRC4,
    /// but read VRC2-style mirroring writes (e.g. $FF) as VRC2.
    unsure: bool,
    sel: [u16; 2],
    /// VRC2a ignores the lowest CHR bank bit.
    chr_shift: u8,
    prg: [u8; 2],
    swap: bool,
    mirror: u8,
    chr: [u16; 8],
    irq: VrcIrq,
    /// VRC2's one-bit Microwire latch at 0x6000 (boards without RAM).
    wire: u8,
}

impl Vrc24 {
    pub fn new(c: &Cart) -> Self {
        let (vrc2, unsure, sel) = match (c.mapper, c.submapper) {
            (21, 1) => (false, false, [0x02, 0x04]),
            (21, 2) => (false, false, [0x40, 0x80]),
            (21, _) => (false, false, [0x42, 0x84]),
            (22, _) => (true, false, [0x02, 0x01]),
            (23, 1) => (false, false, [0x01, 0x02]),
            (23, 2) => (false, false, [0x04, 0x08]),
            (23, 3) => (true, false, [0x01, 0x02]),
            (23, _) => (false, true, [0x05, 0x0A]),
            (25, 1) => (false, false, [0x02, 0x01]),
            (25, 2) => (false, false, [0x08, 0x04]),
            (25, 3) => (true, false, [0x02, 0x01]),
            (_, _) => (false, true, [0x0A, 0x05]),
        };
        let mut m = Self {
            b: Board::new(c),
            vrc2,
            unsure,
            sel,
            chr_shift: (c.mapper == 22) as u8,
            prg: [0, 1],
            swap: false,
            mirror: if c.mirroring == Mirroring::Horizontal { 1 } else { 0 },
            chr: [0, 1, 2, 3, 4, 5, 6, 7],
            irq: VrcIrq::default(),
            wire: 0,
        };
        m.apply();
        m
    }

    /// Register index 0-3 within a 4 KiB page.
    fn reg(&self, addr: u16) -> u8 {
        (addr & self.sel[0] != 0) as u8 | (((addr & self.sel[1] != 0) as u8) << 1)
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        let p0 = self.prg[0] as i32;
        if self.swap && !self.vrc2 {
            b.set_prg(0, 8, -2);
            b.set_prg(2, 8, p0);
        } else {
            b.set_prg(0, 8, p0);
            b.set_prg(2, 8, -2);
        }
        b.set_prg(1, 8, self.prg[1] as i32);
        b.set_prg(3, 8, -1);
        for (slot, &bank) in self.chr.iter().enumerate() {
            b.set_chr(slot, 1, (bank >> self.chr_shift) as i32);
        }
        set_mirroring(b, vrc_mirroring(self.mirror));
    }

    fn write_reg(&mut self, addr: u16, v: u8) {
        let reg = self.reg(addr);
        match addr & 0xF000 {
            0x8000 => self.prg[0] = v & 0x1F,
            0x9000 => {
                if self.vrc2 || (self.unsure && v & 0xFC != 0) {
                    // VRC2 decodes only bit 0: vertical / horizontal.
                    self.mirror = v & 1;
                } else if reg < 2 {
                    self.mirror = v & 3;
                } else if reg == 2 {
                    self.swap = v & 2 != 0;
                }
            }
            0xA000 => self.prg[1] = v & 0x1F,
            0xB000..=0xEFFF => {
                let i = (((addr >> 12) - 0xB) * 2 + (reg >> 1) as u16) as usize;
                let hi_mask = if self.vrc2 { 0x0F } else { 0x1F };
                let c = &mut self.chr[i];
                if reg & 1 == 0 {
                    *c = (*c & !0x0F) | (v & 0x0F) as u16;
                } else {
                    *c = (*c & 0x0F) | (((v & hi_mask) as u16) << 4);
                }
            }
            _ if !self.vrc2 => match reg {
                0 => self.irq.latch = (self.irq.latch & 0xF0) | (v & 0x0F),
                1 => self.irq.latch = (self.irq.latch & 0x0F) | (v << 4),
                2 => self.irq.control(v),
                _ => self.irq.acknowledge(),
            },
            _ => {}
        }
        self.apply();
    }
}

impl Mapper for Vrc24 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF if !self.b.wram.is_empty() => self.b.read_wram(addr),
            // Bit 0 reads the latch back; the rest is open bus.
            0x6000..=0x6FFF if self.vrc2 => Some(0x60 | self.wire),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x8000..=0xFFFF => self.write_reg(addr, v),
            0x6000..=0x7FFF if !self.b.wram.is_empty() => self.b.write_wram(addr, v),
            0x6000..=0x6FFF if self.vrc2 => self.wire = v & 1,
            _ => {}
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn cpu_clock(&mut self) {
        if !self.vrc2 {
            self.irq.clock();
        }
    }

    fn irq(&self) -> bool {
        self.irq.line
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.prg);
        w.bool(self.swap);
        w.u8(self.mirror);
        w.u16s(&self.chr);
        w.u8(self.wire);
        self.irq.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.prg)?;
        self.swap = r.bool()?;
        self.mirror = r.u8()? & 3;
        r.u16s_into(&mut self.chr)?;
        self.wire = r.u8()? & 1;
        self.irq.load(r)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "{} prg {:02X?} swap {} mirror {} chr {:03X?} {}",
            if self.vrc2 { "VRC2" } else { "VRC4" },
            self.prg,
            self.swap,
            self.mirror,
            self.chr,
            self.irq.describe()
        )
    }
}

// ---------------------------------------------------------------------
// VRC6 audio

/// Pulse: 4-bit volume, 8 duty settings over a 16-step sequence, or a
/// constant level in "digitized" mode.
#[derive(Clone, Default)]
struct Vrc6Pulse {
    ctrl: u8,
    period: u16,
    enabled: bool,
    divider: u16,
    step: u8,
}

impl Vrc6Pulse {
    fn write(&mut self, reg: u8, v: u8) {
        match reg {
            0 => self.ctrl = v,
            1 => self.period = (self.period & 0xF00) | v as u16,
            _ => {
                self.period = (self.period & 0x0FF) | (((v & 0x0F) as u16) << 8);
                self.enabled = v & 0x80 != 0;
                if !self.enabled {
                    // Disabling parks the sequencer at its start.
                    self.step = 15;
                }
            }
        }
    }

    fn clock(&mut self, shift: u8) {
        if !self.enabled {
            return;
        }
        if self.divider == 0 {
            self.divider = self.period >> shift;
            self.step = self.step.wrapping_sub(1) & 15;
        } else {
            self.divider -= 1;
        }
    }

    fn output(&self) -> u8 {
        let vol = self.ctrl & 0x0F;
        if !self.enabled {
            0
        } else if self.ctrl & 0x80 != 0 || self.step <= (self.ctrl >> 4) & 7 {
            vol
        } else {
            0
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u8(self.ctrl);
        w.u16(self.period);
        w.bool(self.enabled);
        w.u16(self.divider);
        w.u8(self.step);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.ctrl = r.u8()?;
        self.period = r.u16()? & 0xFFF;
        self.enabled = r.bool()?;
        self.divider = r.u16()? & 0xFFF;
        self.step = r.u8()? & 15;
        Ok(())
    }
}

/// Sawtooth: an 8-bit accumulator gains `rate` on every other divider
/// clock (six times), then clears on the 14th clock; the top five bits
/// are the output.
#[derive(Clone, Default)]
struct Vrc6Saw {
    rate: u8,
    period: u16,
    enabled: bool,
    divider: u16,
    step: u8,
    acc: u8,
}

impl Vrc6Saw {
    fn write(&mut self, reg: u8, v: u8) {
        match reg {
            0 => self.rate = v & 0x3F,
            1 => self.period = (self.period & 0xF00) | v as u16,
            _ => {
                self.period = (self.period & 0x0FF) | (((v & 0x0F) as u16) << 8);
                self.enabled = v & 0x80 != 0;
                if !self.enabled {
                    self.acc = 0;
                    self.step = 0;
                }
            }
        }
    }

    fn clock(&mut self, shift: u8) {
        if !self.enabled {
            return;
        }
        if self.divider == 0 {
            self.divider = self.period >> shift;
            self.step += 1;
            if self.step >= 14 {
                self.step = 0;
                self.acc = 0;
            } else if self.step & 1 == 0 {
                self.acc = self.acc.wrapping_add(self.rate);
            }
        } else {
            self.divider -= 1;
        }
    }

    fn output(&self) -> u8 {
        if self.enabled { self.acc >> 3 } else { 0 }
    }

    fn save(&self, w: &mut Writer) {
        w.u8(self.rate);
        w.u16(self.period);
        w.bool(self.enabled);
        w.u16(self.divider);
        w.u8(self.step);
        w.u8(self.acc);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.rate = r.u8()? & 0x3F;
        self.period = r.u16()? & 0xFFF;
        self.enabled = r.bool()?;
        self.divider = r.u16()? & 0xFFF;
        self.step = r.u8()? % 14;
        self.acc = r.u8()?;
        Ok(())
    }
}

/// One step of the linear 6-bit VRC6 DAC: a pulse at volume 15 lands
/// near a full-volume 2A03 pulse.
const VRC6_LEVEL: f32 = 0.008;

// ---------------------------------------------------------------------
// VRC6

/// VRC6: 16 KiB + 8 KiB PRG windows, eight 1 KiB CHR registers
/// arranged by the $B003 banking mode, the VRC IRQ and three extra
/// sound channels.
pub struct Vrc6 {
    b: Board,
    /// VRC6b (26) swaps the A0/A1 register-select lines.
    swapped: bool,
    prg16: u8,
    prg8: u8,
    chr: [u8; 8],
    /// $B003: bit 7 WRAM enable, 5 A10 pass-through, 3-2 mirroring,
    /// 1-0 PPU banking mode.
    ppu_mode: u8,
    irq: VrcIrq,
    pulse: [Vrc6Pulse; 2],
    saw: Vrc6Saw,
    /// $9003: bit 0 halts all channels, bits 1/2 shift periods by 4/8.
    freq_ctrl: u8,
}

impl Vrc6 {
    pub fn new(c: &Cart) -> Self {
        let parked = Vrc6Pulse { step: 15, ..Default::default() };
        let mut m = Self {
            b: Board::new(c),
            swapped: c.mapper == 26,
            prg16: 0,
            prg8: 2,
            chr: [0, 1, 2, 3, 4, 5, 6, 7],
            ppu_mode: 0xA0 | if c.mirroring == Mirroring::Horizontal { 0x04 } else { 0 },
            irq: VrcIrq::default(),
            pulse: [parked.clone(), parked],
            saw: Vrc6Saw::default(),
            freq_ctrl: 0,
        };
        m.apply();
        m
    }

    fn reg(&self, addr: u16) -> u8 {
        let r = (addr & 3) as u8;
        if self.swapped { ((r & 1) << 1) | (r >> 1) } else { r }
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        b.set_prg(0, 16, self.prg16 as i32);
        b.set_prg(2, 8, self.prg8 as i32);
        b.set_prg(3, 8, -1);
        let r = self.chr;
        // With bit 5 set a 2 KiB window passes PPU A10 through as the
        // bank's low bit; clear, both halves show the register's bank.
        let pass = self.ppu_mode & 0x20 != 0;
        let pair = |reg: u8, half: usize| -> i32 { if pass { ((reg & !1) | half as u8) as i32 } else { reg as i32 } };
        let mut banks = [0i32; 8];
        for (i, bank) in banks.iter_mut().enumerate() {
            *bank = match self.ppu_mode & 3 {
                0 => r[i] as i32,
                1 => pair(r[i >> 1], i & 1),
                _ if i < 4 => r[i] as i32,
                _ => pair(r[4 + ((i - 4) >> 1)], i & 1),
            };
        }
        for (slot, &bank) in banks.iter().enumerate() {
            b.set_chr(slot, 1, bank);
        }
        // Nametables from CIRAM with the mode-0 mirroring field, the
        // only arrangement the released games use.
        set_mirroring(b, vrc_mirroring(self.ppu_mode >> 2));
        b.wram_on = self.ppu_mode & 0x80 != 0;
    }

    fn shift(&self) -> u8 {
        if self.freq_ctrl & 4 != 0 {
            8
        } else if self.freq_ctrl & 2 != 0 {
            4
        } else {
            0
        }
    }
}

impl Mapper for Vrc6 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF => self.b.read_wram(addr),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if addr < 0x8000 {
            if addr >= 0x6000 {
                self.b.write_wram(addr, v);
            }
            return;
        }
        let reg = self.reg(addr);
        match addr & 0xF000 {
            0x8000 => self.prg16 = v & 0x0F,
            0x9000 if reg == 3 => self.freq_ctrl = v & 7,
            0x9000 => self.pulse[0].write(reg, v),
            0xA000 if reg < 3 => self.pulse[1].write(reg, v),
            0xB000 if reg == 3 => self.ppu_mode = v,
            0xB000 => self.saw.write(reg, v),
            0xC000 => self.prg8 = v & 0x1F,
            0xD000 => self.chr[reg as usize] = v,
            0xE000 => self.chr[4 + reg as usize] = v,
            0xF000 => match reg {
                0 => self.irq.latch = v,
                1 => self.irq.control(v),
                2 => self.irq.acknowledge(),
                _ => {}
            },
            _ => {}
        }
        self.apply();
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn cpu_clock(&mut self) {
        self.irq.clock();
        if self.freq_ctrl & 1 == 0 {
            let s = self.shift();
            self.pulse[0].clock(s);
            self.pulse[1].clock(s);
            self.saw.clock(s);
        }
    }

    fn irq(&self) -> bool {
        self.irq.line
    }

    fn audio(&mut self) -> f32 {
        let sum = self.pulse[0].output() + self.pulse[1].output() + self.saw.output();
        sum as f32 * VRC6_LEVEL
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.u8(self.prg16);
        w.u8(self.prg8);
        w.bytes(&self.chr);
        w.u8(self.ppu_mode);
        self.irq.save(w);
        self.pulse[0].save(w);
        self.pulse[1].save(w);
        self.saw.save(w);
        w.u8(self.freq_ctrl);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.prg16 = r.u8()? & 0x0F;
        self.prg8 = r.u8()? & 0x1F;
        r.bytes_into(&mut self.chr)?;
        self.ppu_mode = r.u8()?;
        self.irq.load(r)?;
        self.pulse[0].load(r)?;
        self.pulse[1].load(r)?;
        self.saw.load(r)?;
        self.freq_ctrl = r.u8()? & 7;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "VRC6{} prg {:X}/{:02X} chr {:02X?} ppu {:02X} freq {:X} {}",
            if self.swapped { "b" } else { "a" },
            self.prg16,
            self.prg8,
            self.chr,
            self.ppu_mode,
            self.freq_ctrl,
            self.irq.describe()
        )
    }
}

// ---------------------------------------------------------------------
// VRC3

/// VRC3: one 16 KiB PRG bank, 8 KiB CHR RAM, and a CPU-cycle IRQ
/// counter that runs 16 bits wide or on its low byte only.
pub struct Vrc3 {
    b: Board,
    prg: u8,
    latch: u16,
    counter: u16,
    enabled: bool,
    enable_after_ack: bool,
    byte_mode: bool,
    line: bool,
}

impl Vrc3 {
    pub fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            prg: 0,
            latch: 0,
            counter: 0,
            enabled: false,
            enable_after_ack: false,
            byte_mode: false,
            line: false,
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        self.b.set_prg(0, 16, self.prg as i32);
        self.b.set_prg(2, 16, -1);
    }
}

impl Mapper for Vrc3 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF => self.b.read_wram(addr),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        let nib = (v & 0x0F) as u16;
        match addr & 0xF000 {
            0x6000 | 0x7000 => self.b.write_wram(addr, v),
            a @ 0x8000..=0xB000 => {
                // Four writes fill the 16-bit latch a nibble at a time.
                let sh = (a - 0x8000) >> 10;
                self.latch = (self.latch & !(0x0F << sh)) | (nib << sh);
            }
            0xC000 => {
                self.enable_after_ack = v & 1 != 0;
                self.enabled = v & 2 != 0;
                self.byte_mode = v & 4 != 0;
                self.line = false;
                if self.enabled {
                    self.counter = self.latch;
                }
            }
            0xD000 => {
                self.line = false;
                self.enabled = self.enable_after_ack;
            }
            0xF000 => {
                self.prg = v & 7;
                self.apply();
            }
            _ => {}
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn cpu_clock(&mut self) {
        if !self.enabled {
            return;
        }
        if self.byte_mode {
            // Only the low byte counts; its overflow reloads it alone.
            if self.counter & 0xFF == 0xFF {
                self.counter = (self.counter & 0xFF00) | (self.latch & 0xFF);
                self.line = true;
            } else {
                self.counter += 1;
            }
        } else if self.counter == 0xFFFF {
            self.counter = self.latch;
            self.line = true;
        } else {
            self.counter += 1;
        }
    }

    fn irq(&self) -> bool {
        self.line
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.u8(self.prg);
        w.u16(self.latch);
        w.u16(self.counter);
        for f in [self.enabled, self.enable_after_ack, self.byte_mode, self.line] {
            w.bool(f);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.prg = r.u8()? & 7;
        self.latch = r.u16()?;
        self.counter = r.u16()?;
        self.enabled = r.bool()?;
        self.enable_after_ack = r.bool()?;
        self.byte_mode = r.bool()?;
        self.line = r.bool()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "VRC3 prg {} irq latch {:04X} counter {:04X} en {} 8bit {} line {}",
            self.prg, self.latch, self.counter, self.enabled, self.byte_mode, self.line
        )
    }
}

// ---------------------------------------------------------------------
// VRC1

/// VRC1: three 8 KiB PRG windows, two 4 KiB CHR windows whose top bank
/// bits live in the mirroring register.
pub struct Vrc1 {
    b: Board,
    prg: [u8; 3],
    chr: [u8; 2],
    /// $9000: bit 0 mirroring, bits 1/2 the CHR banks' bit 4.
    ctrl: u8,
}

impl Vrc1 {
    pub fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            prg: [0, 1, 2],
            chr: [0, 1],
            ctrl: if c.mirroring == Mirroring::Horizontal { 1 } else { 0 },
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        for i in 0..3 {
            b.set_prg(i, 8, self.prg[i] as i32);
        }
        b.set_prg(3, 8, -1);
        for i in 0..2 {
            let hi = (self.ctrl >> (1 + i)) & 1;
            b.set_chr(i * 4, 4, (self.chr[i] | (hi << 4)) as i32);
        }
        set_mirroring(b, if self.ctrl & 1 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical });
    }
}

impl Mapper for Vrc1 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        (addr >= 0x8000).then(|| self.b.read_prg(addr))
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr & 0xF000 {
            0x8000 => self.prg[0] = v & 0x0F,
            0x9000 => self.ctrl = v & 7,
            0xA000 => self.prg[1] = v & 0x0F,
            0xC000 => self.prg[2] = v & 0x0F,
            0xE000 => self.chr[0] = v & 0x0F,
            0xF000 => self.chr[1] = v & 0x0F,
            _ => return,
        }
        self.apply();
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.prg);
        w.bytes(&self.chr);
        w.u8(self.ctrl);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.prg)?;
        r.bytes_into(&mut self.chr)?;
        self.ctrl = r.u8()? & 7;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!("VRC1 prg {:X?} chr {:X?} ctrl {:X}", self.prg, self.chr, self.ctrl)
    }
}

// ---------------------------------------------------------------------
// VRC7 FM sound

/// Original VRC7 approximations. The envelope family shapes the note,
/// the frequency ratio sets its harmonics and the modulator level sets
/// brightness. Compile to the same register format as user instrument 0.
enum Articulation {
    Bow,
    Pluck,
    Wind,
    Strike,
    Bass,
}

const fn voice(style: Articulation, ratio: (u8, u8), attenuation: u8, feedback: u8) -> [u8; 8] {
    use Articulation::*;
    const HOLD: u8 = 1 << 5;
    const VIBRATO: u8 = 1 << 6;
    const HALF_WAVE: u8 = 1 << 3;
    // Each envelope has attack, decay, sustain attenuation and release.
    let (mod_mode, carrier_mode, wave, m, c) = match style {
        Bow => (HOLD, HOLD | VIBRATO, 0, [11, 6, 3, 6], [8, 4, 1, 7]),
        Pluck => (0, 0, HALF_WAVE, [15, 9, 6, 6], [14, 7, 3, 5]),
        Wind => (HOLD, HOLD, 0, [9, 6, 2, 6], [7, 5, 1, 7]),
        Strike => (0, 0, 0, [14, 8, 4, 6], [12, 6, 3, 4]),
        Bass => (0, HOLD, HALF_WAVE, [14, 8, 5, 6], [13, 6, 2, 8]),
    };
    [
        mod_mode | ratio.0, carrier_mode | ratio.1, attenuation, wave | feedback,
        m[0] << 4 | m[1], c[0] << 4 | c[1], m[2] << 4 | m[3], c[2] << 4 | c[3],
    ]
}

const FM_VOICES: [[u8; 8]; 15] = {
    use Articulation::*;
    [
        voice(Bow, (3, 1), 8, 3),
        voice(Pluck, (3, 1), 19, 3),
        voice(Pluck, (1, 1), 9, 2),
        voice(Wind, (1, 1), 14, 4),
        voice(Wind, (2, 1), 28, 2),
        voice(Pluck, (2, 1), 7, 4),
        voice(Bow, (1, 1), 27, 4),
        voice(Wind, (3, 1), 33, 2),
        voice(Strike, (5, 1), 36, 1),
        voice(Pluck, (5, 1), 16, 3),
        voice(Strike, (7, 1), 34, 0),
        voice(Bow, (1, 3), 16, 3),
        voice(Pluck, (1, 2), 20, 2),
        voice(Bass, (1, 3), 14, 4),
        voice(Bass, (1, 2), 12, 3),
    ]
};

/// The highest multiplier codes come in pairs.
fn fm_multiplier(code: u8) -> f64 {
    match code {
        0 => 0.5,
        10 | 11 => 10.0,
        12 | 13 => 12.0,
        14 | 15 => 15.0,
        _ => code as f64,
    }
}

/// Each nonzero feedback step doubles the phase deviation in cycles.
const FM_FEEDBACK: [f64; 8] = {
    let mut gain = [0.0; 8];
    let mut i = 1;
    while i < 8 {
        gain[i] = (1 << i) as f64 / 64.0;
        i += 1;
    }
    gain
};

/// Key scaling rises 6 dB per octave, rounded up to 0.75 dB steps.
/// ceil(log2(band^8)) counts those steps using only integer arithmetic.
const FM_KSL: [f64; 16] = {
    let mut db = [0.0; 16];
    let mut band = 1;
    while band < 16 {
        let steps = (band as u64).pow(8).next_power_of_two().ilog2();
        db[band] = 18.0 + 0.75 * steps as f64;
        band += 1;
    }
    db
};

/// One synthesizer sample every 36 M2 cycles (3.58 MHz / 72).
const FM_DIVIDER: u8 = 36;
const FM_RATE: f64 = 49716.0;
/// Attenuation treated as silence.
const FM_SILENT: f64 = 96.0;
/// Peak phase deviation from a full-scale modulator, in cycles.
const FM_MOD_DEPTH: f64 = 2.0;
/// Output of one channel at full level, in the APU mixer scale.
const FM_LEVEL: f64 = 0.07;

const EG_ATTACK: u8 = 0;
const EG_DECAY: u8 = 1;
const EG_SUSTAIN: u8 = 2;
const EG_RELEASE: u8 = 3;
const EG_OFF: u8 = 4;

#[derive(Clone, Copy)]
struct FmOp {
    /// Phase as a fraction of a cycle (the full u32 range is one).
    phase: u32,
    /// Envelope attenuation in dB.
    env: f64,
    stage: u8,
}

impl Default for FmOp {
    fn default() -> Self {
        Self { phase: 0, env: FM_SILENT, stage: EG_OFF }
    }
}

#[derive(Clone, Copy, Default)]
struct FmChannel {
    fnum: u16,
    block: u8,
    key: bool,
    sustain: bool,
    inst: u8,
    vol: u8,
    /// Modulator, carrier.
    ops: [FmOp; 2],
    /// Last two modulator outputs, for self-feedback.
    fb: [f64; 2],
}

/// Two-operator FM: per channel a modulator feeding a carrier, each
/// with phase, ADSR envelope, level, key scaling, tremolo and vibrato.
#[derive(Clone)]
struct Fm {
    custom: [u8; 8],
    ch: [FmChannel; 6],
    select: u8,
    /// $E000 bit 6: held in reset — silent, writes ignored.
    reset: bool,
    divider: u8,
    am_phase: f64,
    vib_phase: f64,
    out: f64,
    /// Per effective rate (0-63): attack multiplier per sample and
    /// decay dB per sample. Derived, never saved.
    attack: [f64; 64],
    decay: [f64; 64],
}

impl Fm {
    fn new() -> Self {
        let mut attack = [1.0; 64];
        let mut decay = [0.0; 64];
        for r in 4..64 {
            // The slowest rate (4) takes ~2.8 s to attack and ~39 s to
            // fall 96 dB; every 4 rate steps halve the time.
            let speed = 2f64.powf((r as f64 - 4.0) / 4.0);
            let attack_samples = (2.826 / speed * FM_RATE).max(1.0);
            attack[r] = (0.1f64 / FM_SILENT).powf(1.0 / attack_samples);
            decay[r] = FM_SILENT / (39.28 / speed * FM_RATE);
        }
        for a in attack.iter_mut().skip(60) {
            *a = 0.0;
        }
        Self {
            custom: [0; 8],
            ch: [FmChannel::default(); 6],
            select: 0,
            reset: false,
            divider: 0,
            am_phase: 0.0,
            vib_phase: 0.0,
            out: 0.0,
            attack,
            decay,
        }
    }

    fn patch(&self, inst: u8) -> [u8; 8] {
        if inst == 0 { self.custom } else { FM_VOICES[inst as usize - 1] }
    }

    fn set_reset(&mut self, on: bool) {
        if on {
            // Clears the registers and the tremolo, not the vibrato.
            self.custom = [0; 8];
            self.ch = [FmChannel::default(); 6];
            self.am_phase = 0.0;
            self.out = 0.0;
        }
        self.reset = on;
    }

    fn write(&mut self, v: u8) {
        if self.reset {
            return;
        }
        let reg = self.select;
        let i = (reg & 0x0F) as usize;
        match reg {
            0x00..=0x07 => self.custom[reg as usize] = v,
            0x10..=0x15 => self.ch[i].fnum = (self.ch[i].fnum & 0x100) | v as u16,
            0x20..=0x25 => {
                let mod_holds = self.patch(self.ch[i].inst)[0] & 0x20 != 0;
                let c = &mut self.ch[i];
                c.fnum = (c.fnum & 0xFF) | (((v & 1) as u16) << 8);
                c.block = (v >> 1) & 7;
                c.sustain = v & 0x20 != 0;
                let key = v & 0x10 != 0;
                if key && !c.key {
                    for op in c.ops.iter_mut() {
                        op.stage = EG_ATTACK;
                        op.phase = 0;
                    }
                    c.fb = [0.0; 2];
                } else if !key && c.key {
                    // A sustained modulator keeps ringing; the carrier
                    // always releases.
                    if !mod_holds && c.ops[0].stage != EG_OFF {
                        c.ops[0].stage = EG_RELEASE;
                    }
                    if c.ops[1].stage != EG_OFF {
                        c.ops[1].stage = EG_RELEASE;
                    }
                }
                c.key = key;
            }
            0x30..=0x35 => {
                self.ch[i].inst = v >> 4;
                self.ch[i].vol = v & 0x0F;
            }
            _ => {}
        }
    }

    fn clock(&mut self) {
        self.divider += 1;
        if self.divider < FM_DIVIDER {
            return;
        }
        self.divider = 0;
        if self.reset {
            self.out = 0.0;
            return;
        }
        // Tremolo ~3.7 Hz, 4.8 dB deep; vibrato ~6.4 Hz, +-7 cents.
        self.am_phase = (self.am_phase + 3.7 / FM_RATE).fract();
        self.vib_phase = (self.vib_phase + 6.4 / FM_RATE).fract();
        let am_db = (1.0 - (std::f64::consts::TAU * self.am_phase).cos()) * 2.4;
        let vib = 1.0 + 0.00405 * (std::f64::consts::TAU * self.vib_phase).sin();
        let mut sum = 0.0;
        for i in 0..6 {
            sum += self.channel(i, am_db, vib);
        }
        self.out = sum * FM_LEVEL;
    }

    /// Advance channel `i` one sample and return its carrier output.
    fn channel(&mut self, i: usize, am_db: f64, vib: f64) -> f64 {
        let p = self.patch(self.ch[i].inst);
        let (attack, decay) = (&self.attack, &self.decay);
        let c = &mut self.ch[i];
        let mut levels = [0.0f64; 2];
        for o in 0..2 {
            let flags = p[o];
            // Envelope rates rise with pitch: per octave, or per
            // quarter of the range when key-rate scaling is off.
            let mut rks = ((c.block << 1) | (c.fnum >> 8) as u8) as usize;
            if flags & 0x10 == 0 {
                rks >>= 2;
            }
            let eff = |r: u8| if r == 0 { 0 } else { (r as usize * 4 + rks).min(63) };
            let ar = p[4 + o] >> 4;
            let dr = p[4 + o] & 0x0F;
            let sl = (p[6 + o] >> 4) as f64 * 3.0;
            let rr = p[6 + o] & 0x0F;
            let held = flags & 0x20 != 0;
            let sustain = c.sustain;
            let op = &mut c.ops[o];
            match op.stage {
                EG_ATTACK => {
                    op.env *= attack[eff(ar)];
                    if op.env < 0.1 {
                        op.env = 0.0;
                        op.stage = EG_DECAY;
                    }
                }
                EG_DECAY => {
                    op.env += decay[eff(dr)];
                    if op.env >= sl {
                        op.env = sl;
                        op.stage = EG_SUSTAIN;
                    }
                }
                EG_SUSTAIN => {
                    // Percussive tones keep falling at the release rate.
                    if !held {
                        op.env += decay[eff(rr)];
                    }
                }
                EG_RELEASE => {
                    let r = if sustain { 5 } else { rr };
                    op.env += decay[eff(r)];
                }
                _ => op.env = FM_SILENT,
            }
            if op.env >= FM_SILENT {
                op.env = FM_SILENT;
                op.stage = EG_OFF;
            }
            let ksl_base = (FM_KSL[(c.fnum >> 5) as usize & 15] - 6.0 * (7 - c.block) as f64).max(0.0);
            let ksl = match p[2 + o] >> 6 {
                0 => 0.0,
                1 => ksl_base / 4.0,
                2 => ksl_base / 2.0,
                _ => ksl_base,
            };
            let level = if o == 0 { (p[2] & 0x3F) as f64 * 0.75 } else { c.vol as f64 * 3.0 };
            let tremolo = if flags & 0x80 != 0 { am_db } else { 0.0 };
            levels[o] = c.ops[o].env + ksl + level + tremolo;
            let step = ((c.fnum as u32) << c.block) as f64 * fm_multiplier(flags & 0x0F);
            let step = if flags & 0x40 != 0 { step * vib } else { step };
            // fnum << block / 2^19 cycles per sample, in u32 phase units.
            c.ops[o].phase = c.ops[o].phase.wrapping_add((step * 8192.0) as u64 as u32);
        }
        let wave = |x: f64, half: bool| {
            let s = (std::f64::consts::TAU * x).sin();
            if half && s < 0.0 { 0.0 } else { s }
        };
        let amp = |db: f64| if db >= FM_SILENT { 0.0 } else { 10f64.powf(-db / 20.0) };
        let cycles = |ph: u32| ph as f64 / 4294967296.0;
        let fb = FM_FEEDBACK[(p[3] & 7) as usize] * (c.fb[0] + c.fb[1]) * 0.5;
        let m = wave(cycles(c.ops[0].phase) + fb, p[3] & 0x08 != 0) * amp(levels[0]);
        c.fb = [c.fb[1], m];
        wave(cycles(c.ops[1].phase) + m * FM_MOD_DEPTH, p[3] & 0x10 != 0) * amp(levels[1])
    }

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.custom);
        for c in &self.ch {
            w.u16(c.fnum);
            w.u8(c.block);
            w.bool(c.key);
            w.bool(c.sustain);
            w.u8(c.inst);
            w.u8(c.vol);
            for op in &c.ops {
                w.u32(op.phase);
                w.f64(op.env);
                w.u8(op.stage);
            }
            w.f64(c.fb[0]);
            w.f64(c.fb[1]);
        }
        w.u8(self.select);
        w.bool(self.reset);
        w.u8(self.divider);
        w.f64(self.am_phase);
        w.f64(self.vib_phase);
        w.f64(self.out);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.custom)?;
        for c in self.ch.iter_mut() {
            c.fnum = r.u16()? & 0x1FF;
            c.block = r.u8()? & 7;
            c.key = r.bool()?;
            c.sustain = r.bool()?;
            c.inst = r.u8()? & 0x0F;
            c.vol = r.u8()? & 0x0F;
            for op in c.ops.iter_mut() {
                op.phase = r.u32()?;
                op.env = r.f64()?.clamp(0.0, FM_SILENT);
                op.stage = r.u8()?.min(EG_OFF);
            }
            c.fb = [r.f64()?, r.f64()?];
        }
        self.select = r.u8()?;
        self.reset = r.bool()?;
        self.divider = r.u8()? % FM_DIVIDER;
        self.am_phase = r.f64()?.fract();
        self.vib_phase = r.f64()?.fract();
        self.out = r.f64()?;
        Ok(())
    }
}

// ---------------------------------------------------------------------
// VRC7

/// VRC7: three 8 KiB PRG windows, eight 1 KiB CHR banks, the VRC IRQ
/// and the FM synthesizer. VRC7a (Lagrange Point) selects the second
/// register of each pair with A4, VRC7b with A3.
pub struct Vrc7 {
    b: Board,
    sel: u16,
    prg: [u8; 3],
    chr: [u8; 8],
    /// $E000: bit 7 WRAM enable, 6 sound reset, 1-0 mirroring.
    ctrl: u8,
    irq: VrcIrq,
    fm: Fm,
}

impl Vrc7 {
    pub fn new(c: &Cart) -> Self {
        let sel = match c.submapper {
            1 => 0x08,
            2 => 0x10,
            _ => 0x18,
        };
        let mut m = Self {
            b: Board::new(c),
            sel,
            prg: [0, 1, 2],
            chr: [0, 1, 2, 3, 4, 5, 6, 7],
            ctrl: 0x80 | if c.mirroring == Mirroring::Horizontal { 1 } else { 0 },
            irq: VrcIrq::default(),
            fm: Fm::new(),
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        for i in 0..3 {
            b.set_prg(i, 8, self.prg[i] as i32);
        }
        b.set_prg(3, 8, -1);
        for (slot, &bank) in self.chr.iter().enumerate() {
            b.set_chr(slot, 1, bank as i32);
        }
        set_mirroring(b, vrc_mirroring(self.ctrl));
        b.wram_on = self.ctrl & 0x80 != 0;
    }
}

impl Mapper for Vrc7 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF => self.b.read_wram(addr),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if addr < 0x8000 {
            if addr >= 0x6000 {
                self.b.write_wram(addr, v);
            }
            return;
        }
        let hi = addr & self.sel != 0;
        match (addr & 0xF000, hi) {
            (0x8000, false) => self.prg[0] = v & 0x3F,
            (0x8000, true) => self.prg[1] = v & 0x3F,
            // The sound port decodes A4/A5 on every board.
            (0x9000, _) if addr & 0x30 == 0x30 => self.fm.write(v),
            (0x9000, _) if addr & 0x30 == 0x10 => {
                if !self.fm.reset {
                    self.fm.select = v;
                }
            }
            (0x9000, false) => self.prg[2] = v & 0x3F,
            (a @ 0xA000..=0xD000, h) => self.chr[(((a >> 12) - 0xA) * 2 + h as u16) as usize] = v,
            (0xE000, false) => {
                self.ctrl = v;
                self.fm.set_reset(v & 0x40 != 0);
            }
            (0xE000, true) => self.irq.latch = v,
            (0xF000, false) => self.irq.control(v),
            (0xF000, true) => self.irq.acknowledge(),
            _ => return,
        }
        self.apply();
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn cpu_clock(&mut self) {
        self.irq.clock();
        self.fm.clock();
    }

    fn irq(&self) -> bool {
        self.irq.line
    }

    fn audio(&mut self) -> f32 {
        self.fm.out as f32
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.prg);
        w.bytes(&self.chr);
        w.u8(self.ctrl);
        self.irq.save(w);
        self.fm.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.prg)?;
        r.bytes_into(&mut self.chr)?;
        self.ctrl = r.u8()?;
        self.irq.load(r)?;
        self.fm.load(r)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!("VRC7 prg {:02X?} chr {:02X?} ctrl {:02X} {}", self.prg, self.chr, self.ctrl, self.irq.describe())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nes::cart::image;

    /// A cart whose every 1 KiB of PRG and CHR starts with its index.
    /// `sub` makes it NES 2.0 with that submapper and 8 KiB of WRAM.
    fn cart(mapper: u16, sub: Option<u8>, prg_16k: usize, chr_8k: usize) -> Cart {
        let mut img = image(mapper, prg_16k, chr_8k, 0);
        if let Some(s) = sub {
            img[7] |= 0x08;
            img[8] = s << 4;
            img[10] = 0x07;
        }
        for k in 0..prg_16k * 16 {
            img[16 + k * 0x400] = k as u8;
        }
        let chr0 = 16 + prg_16k * 0x4000;
        for k in 0..chr_8k * 8 {
            img[chr0 + k * 0x400] = k as u8;
        }
        Cart::parse(&img, "x.nes").unwrap()
    }

    fn chr_bank(m: &mut dyn Mapper, slot: u16) -> u8 {
        m.ppu_read(slot * 0x400, Fetch::Other, &[0; 0x800])
    }

    fn prg_bank8(m: &mut dyn Mapper, addr: u16) -> u8 {
        m.cpu_read(addr).unwrap() / 8
    }

    fn cycles_to_irq(m: &mut dyn Mapper, limit: u32) -> Option<u32> {
        (1..=limit).find(|_| {
            m.cpu_clock();
            m.irq()
        })
    }

    #[test]
    fn vrc24_register_wiring_per_variant() {
        // (mapper, submapper, address offsets of registers 1, 2, 3)
        let cases: &[(u16, Option<u8>, [u16; 3])] = &[
            (21, Some(1), [0x002, 0x004, 0x006]),
            (21, Some(2), [0x040, 0x080, 0x0C0]),
            (21, None, [0x002, 0x004, 0x006]),
            (21, None, [0x040, 0x080, 0x0C0]),
            (22, None, [0x002, 0x001, 0x003]),
            (23, Some(1), [0x001, 0x002, 0x003]),
            (23, Some(2), [0x004, 0x008, 0x00C]),
            (23, Some(3), [0x001, 0x002, 0x003]),
            (23, None, [0x001, 0x002, 0x003]),
            (23, None, [0x004, 0x008, 0x00C]),
            (25, Some(1), [0x002, 0x001, 0x003]),
            (25, Some(2), [0x008, 0x004, 0x00C]),
            (25, Some(3), [0x002, 0x001, 0x003]),
            (25, None, [0x002, 0x001, 0x003]),
            (25, None, [0x008, 0x004, 0x00C]),
        ];
        for &(mapper, sub, offs) in cases {
            let m = Vrc24::new(&cart(mapper, sub, 16, 32));
            assert_eq!(m.reg(0xB000), 0, "mapper {mapper} sub {sub:?}");
            for (i, &o) in offs.iter().enumerate() {
                assert_eq!(m.reg(0xB000 + o), i as u8 + 1, "mapper {mapper} sub {sub:?} offset {o:03X}");
            }
            // End to end: CHR slot 1 (low/high at registers 2/3) = bank $25.
            let mut m: Box<dyn Mapper> = Box::new(m);
            m.cpu_write(0xB000 + offs[1], 0x05);
            m.cpu_write(0xB000 + offs[2], 0x02);
            let want = if mapper == 22 { 0x12 } else { 0x25 };
            assert_eq!(chr_bank(m.as_mut(), 1), want, "mapper {mapper} sub {sub:?}");
        }
    }

    #[test]
    fn vrc4_prg_swap_and_mirroring() {
        let mut m = Vrc24::new(&cart(21, Some(1), 16, 32));
        m.cpu_write(0x8000, 5);
        m.cpu_write(0xA000, 7);
        assert_eq!(prg_bank8(&mut m, 0x8000), 5);
        assert_eq!(prg_bank8(&mut m, 0xA000), 7);
        assert_eq!(prg_bank8(&mut m, 0xC000), 30);
        assert_eq!(prg_bank8(&mut m, 0xE000), 31);
        m.cpu_write(0x9004, 0x02);
        assert_eq!(prg_bank8(&mut m, 0x8000), 30);
        assert_eq!(prg_bank8(&mut m, 0xC000), 5);
        m.cpu_write(0x9000, 3);
        assert_eq!(m.b.mirroring, Mirroring::SingleB);
        m.cpu_write(0x9000, 1);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        // Unknown VRC2/VRC4 image: a VRC2-style $FF write means horizontal.
        let mut m = Vrc24::new(&cart(23, None, 16, 32));
        m.cpu_write(0x9000, 0xFF);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        m.cpu_write(0x9000, 0x02);
        assert_eq!(m.b.mirroring, Mirroring::SingleA);
        // VRC2: one bit, and no PRG swap.
        let mut m = Vrc24::new(&cart(23, Some(3), 16, 32));
        m.cpu_write(0x9000, 0x02);
        assert_eq!(m.b.mirroring, Mirroring::Vertical);
        m.cpu_write(0x9002, 0x03);
        m.cpu_write(0x8000, 4);
        assert_eq!(prg_bank8(&mut m, 0x8000), 4);
        assert_eq!(prg_bank8(&mut m, 0xC000), 30);
    }

    #[test]
    fn vrc2_latch_reads_back_bit0_without_ram() {
        let mut img = image(23, 8, 16, 0);
        img[7] |= 0x08;
        img[8] = 3 << 4; // VRC2b, no work RAM
        let c = Cart::parse(&img, "x.nes").unwrap();
        let mut m = Vrc24::new(&c);
        m.cpu_write(0x6000, 0xFF);
        assert_eq!(m.cpu_read(0x6000).unwrap() & 1, 1);
        m.cpu_write(0x6123, 0xFE);
        assert_eq!(m.cpu_read(0x6000).unwrap() & 1, 0);
        assert_eq!(m.cpu_read(0x7000), None);
    }

    #[test]
    fn vrc4_scanline_irq_fires_after_n_lines() {
        let mut m = Vrc24::new(&cart(21, Some(1), 16, 32));
        for n in [1u32, 10, 200] {
            let latch = (256 - n) as u8;
            m.cpu_write(0xF000, latch & 0x0F);
            m.cpu_write(0xF002, latch >> 4);
            m.cpu_write(0xF004, 0x02);
            // The k-th prescaler clock lands on cycle ceil(341 k / 3).
            assert_eq!(cycles_to_irq(&mut m, 30000), Some((341 * n).div_ceil(3)), "{n} lines");
            // Acknowledge with A=0 stops counting.
            m.cpu_write(0xF006, 0);
            assert!(!m.irq());
            assert_eq!(cycles_to_irq(&mut m, 1000), None);
        }
        // Cycle mode: two cycles from latch $FE.
        m.cpu_write(0xF000, 0x0E);
        m.cpu_write(0xF002, 0x0F);
        m.cpu_write(0xF004, 0x06);
        assert_eq!(cycles_to_irq(&mut m, 10), Some(2));
        // VRC2 has no IRQ at all.
        let mut m = Vrc24::new(&cart(22, None, 16, 32));
        m.cpu_write(0xF000, 0x0F);
        m.cpu_write(0xF001, 0x0F);
        m.cpu_write(0xF003, 0x06);
        assert_eq!(cycles_to_irq(&mut m, 1000), None);
    }

    #[test]
    fn irq_ack_reenables_from_a_bit() {
        let mut irq = VrcIrq { latch: 0xFF, ..Default::default() };
        irq.control(0x07);
        irq.clock();
        assert!(irq.line);
        irq.acknowledge();
        assert!(!irq.line && irq.enabled);
        irq.clock();
        assert!(irq.line);
    }

    #[test]
    fn vrc6_banking_and_wiring() {
        for mapper in [24u16, 26] {
            let mut m = Vrc6::new(&cart(mapper, None, 16, 32));
            let (r1, r2, r3) = if mapper == 24 { (1, 2, 3) } else { (2, 1, 3) };
            m.cpu_write(0x8000, 3);
            m.cpu_write(0xC000 + r2, 9);
            assert_eq!(prg_bank8(&mut m, 0x8000), 6);
            assert_eq!(prg_bank8(&mut m, 0xA000), 7);
            assert_eq!(prg_bank8(&mut m, 0xC000), 9);
            assert_eq!(prg_bank8(&mut m, 0xE000), 31);
            m.cpu_write(0xD000 + r1, 0x21);
            m.cpu_write(0xE000 + r3, 0x37);
            assert_eq!(chr_bank(&mut m, 1), 0x21);
            assert_eq!(chr_bank(&mut m, 7), 0x37);
            m.cpu_write(0xB000 + r3, 0xA8);
            assert_eq!(m.b.mirroring, Mirroring::SingleA);
            assert!(m.b.wram_on);
            m.cpu_write(0xB000 + r3, 0x24);
            assert_eq!(m.b.mirroring, Mirroring::Horizontal);
            assert!(!m.b.wram_on);
            m.cpu_write(0xF000, 0xFE);
            m.cpu_write(0xF000 + r1, 0x06);
            assert_eq!(cycles_to_irq(&mut m, 10), Some(2));
            m.cpu_write(0xF000 + r2, 0);
            assert!(!m.irq());
        }
    }

    #[test]
    fn vrc6_pulse_period_and_duty() {
        let mut m = Vrc6::new(&cart(24, None, 16, 32));
        m.cpu_write(0x9000, 0x3F); // duty 3 (4/16), volume 15
        m.cpu_write(0x9001, 9); // period 9: 10 cycles per step
        m.cpu_write(0x9002, 0x80);
        let mut wave = Vec::new();
        for _ in 0..320 {
            m.cpu_clock();
            wave.push(m.audio());
        }
        let high = wave.iter().filter(|&&s| s > 0.0).count();
        assert_eq!(high, 2 * 40, "4 of 16 steps high, 10 cycles each");
        // One full period is 16 * 10 cycles.
        assert_eq!(&wave[..160], &wave[160..]);
        let peak = wave.iter().cloned().fold(0.0, f32::max);
        assert!((peak - 15.0 * VRC6_LEVEL).abs() < 1e-6);
        // 16x frequency scaling: period 9 >> 4 = 0, one cycle per step.
        m.cpu_write(0x9003, 0x02);
        for _ in 0..10 {
            m.cpu_clock(); // drain the divider's old count
        }
        let mut high = 0;
        for _ in 0..16 {
            m.cpu_clock();
            high += (m.audio() > 0.0) as u32;
        }
        assert_eq!(high, 4);
        // Halt freezes the sequencer.
        m.cpu_write(0x9003, 0x01);
        let held = m.pulse[0].step;
        for _ in 0..100 {
            m.cpu_clock();
        }
        assert_eq!(m.pulse[0].step, held);
        m.cpu_write(0x9003, 0x00);
        // Mode bit: constant volume.
        m.cpu_write(0x9000, 0x88);
        m.cpu_clock();
        assert!((m.audio() - 8.0 * VRC6_LEVEL).abs() < 1e-6);
        // Disable silences.
        m.cpu_write(0x9002, 0x00);
        m.cpu_clock();
        assert_eq!(m.audio(), 0.0);
    }

    #[test]
    fn vrc6_saw_steps_and_resets() {
        let mut m = Vrc6::new(&cart(24, None, 16, 32));
        m.cpu_write(0xB000, 0x20); // rate 32
        m.cpu_write(0xB001, 0); // a divider clock every cycle
        m.cpu_write(0xB002, 0x80);
        let mut seq = Vec::new();
        for _ in 0..14 {
            m.cpu_clock();
            seq.push(m.saw.output());
        }
        assert_eq!(seq, [0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 0]);
    }

    #[test]
    fn vrc3_counter_modes() {
        let mut m = Vrc3::new(&cart(73, None, 8, 0));
        // Latch $FFF0: 16 cycles to overflow.
        for (a, v) in [(0x8000u16, 0x0u8), (0x9000, 0xF), (0xA000, 0xF), (0xB000, 0xF)] {
            m.cpu_write(a, v);
        }
        m.cpu_write(0xC000, 0x02);
        assert_eq!(cycles_to_irq(&mut m, 100), Some(16));
        // 8-bit mode: the high byte never moves.
        m.cpu_write(0x8000, 0x0E);
        m.cpu_write(0x9000, 0x0F);
        m.cpu_write(0xA000, 0x02);
        m.cpu_write(0xB000, 0x01);
        m.cpu_write(0xC000, 0x06);
        assert_eq!(cycles_to_irq(&mut m, 100), Some(2));
        assert_eq!(m.counter, 0x12FE);
        m.cpu_write(0xD000, 0);
        assert!(!m.irq());
        m.cpu_write(0xF000, 3);
        assert_eq!(m.cpu_read(0x8000).unwrap(), 3 * 16);
        assert_eq!(m.cpu_read(0xC000).unwrap(), 7 * 16);
    }

    #[test]
    fn vrc1_chr_high_bits_and_mirroring() {
        let mut m = Vrc1::new(&cart(75, None, 8, 16));
        m.cpu_write(0xE000, 0x03);
        m.cpu_write(0xF000, 0x05);
        m.cpu_write(0x9000, 0x05); // horizontal, CHR window 1 bit 4
        assert_eq!(chr_bank(&mut m, 0), 3 * 4);
        assert_eq!(chr_bank(&mut m, 4), 0x15 * 4);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        m.cpu_write(0xC000, 4);
        assert_eq!(prg_bank8(&mut m, 0xC000), 4);
        assert_eq!(prg_bank8(&mut m, 0xE000), 15);
    }

    #[test]
    fn vrc7_voices_sound_and_release() {
        let mut fm = Fm::new();
        for r in 0..8 {
            fm.select = r;
            fm.write(r + 1);
        }
        assert_eq!(fm.patch(0), [1, 2, 3, 4, 5, 6, 7, 8]);
        for inst in 1..=15 {
            let mut fm = Fm::new();
            for (reg, value) in [(0x30, inst << 4), (0x10, 0x80), (0x20, 0x18)] {
                fm.select = reg;
                fm.write(value);
            }
            let mut peak = 0.0f64;
            for _ in 0..6000 {
                let sample = fm.channel(0, 0.0, 1.0);
                assert!(sample.is_finite() && sample.abs() <= 1.0);
                peak = peak.max(sample.abs());
            }
            assert!(peak > 0.1, "silent preset {inst}");
            fm.write(0x08);
            for _ in 0..(FM_RATE as usize * 6) {
                if fm.ch[0].ops[1].stage == EG_OFF {
                    break;
                }
                fm.channel(0, 0.0, 1.0);
            }
            assert_eq!(fm.ch[0].ops[1].stage, EG_OFF, "stuck preset {inst}");
        }
    }

    #[test]
    fn vrc7_banking_irq_and_sound() {
        for (sub, hi) in [(Some(1u8), 0x08u16), (Some(2), 0x10), (None, 0x08), (None, 0x10)] {
            let mut m = Vrc7::new(&cart(85, sub, 16, 32));
            m.cpu_write(0x8000, 4);
            m.cpu_write(0x8000 + hi, 5);
            m.cpu_write(0x9000, 6);
            assert_eq!(prg_bank8(&mut m, 0x8000), 4);
            assert_eq!(prg_bank8(&mut m, 0xA000), 5);
            assert_eq!(prg_bank8(&mut m, 0xC000), 6);
            m.cpu_write(0xD000 + hi, 0x33);
            assert_eq!(chr_bank(&mut m, 7), 0x33);
            m.cpu_write(0xE000, 0x82);
            assert_eq!(m.b.mirroring, Mirroring::SingleA);
            m.cpu_write(0xE000 + hi, 0xFF);
            m.cpu_write(0xF000, 0x06);
            assert_eq!(cycles_to_irq(&mut m, 10), Some(1));
            m.cpu_write(0xF000 + hi, 0);
            assert!(!m.irq());
        }
        let mut m = Vrc7::new(&cart(85, Some(2), 16, 32));
        let reg = |m: &mut Vrc7, r: u8, v: u8| {
            m.cpu_write(0x9010, r);
            m.cpu_write(0x9030, v);
        };
        reg(&mut m, 0x30, 0x40); // flute, loudest
        reg(&mut m, 0x10, 0x80);
        reg(&mut m, 0x20, 0x18); // key on, octave 4
        let mut peak = 0.0f32;
        for _ in 0..36 * 2000 {
            m.cpu_clock();
            peak = peak.max(m.audio().abs());
        }
        assert!(peak > 0.01 && peak <= FM_LEVEL as f32 * 1.01, "peak {peak}");
        // Reset silences and ignores writes.
        m.cpu_write(0xE000, 0xC0);
        reg(&mut m, 0x20, 0x18);
        for _ in 0..72 {
            m.cpu_clock();
        }
        assert_eq!(m.audio(), 0.0);
    }

    fn round_trip(make: &dyn Fn() -> Box<dyn Mapper>, poke: &dyn Fn(&mut dyn Mapper)) {
        let mut a = make();
        poke(a.as_mut());
        for _ in 0..1000 {
            a.cpu_clock();
        }
        let mut w = Writer::new();
        a.save(&mut w);
        let mut b = make();
        b.load(&mut Reader::new(&w.buf)).unwrap();
        let mut w2 = Writer::new();
        b.save(&mut w2);
        assert_eq!(w.buf, w2.buf);
        assert_eq!(a.describe(), b.describe());
        // Both continue identically.
        for _ in 0..3000 {
            a.cpu_clock();
            b.cpu_clock();
            assert_eq!(a.audio(), b.audio());
            assert_eq!(a.irq(), b.irq());
        }
        assert_eq!(a.cpu_read(0x8000), b.cpu_read(0x8000));
        assert_eq!(chr_bank(a.as_mut(), 3), chr_bank(b.as_mut(), 3));
    }

    #[test]
    fn save_load_round_trips() {
        round_trip(&|| create(&cart(25, None, 16, 32)), &|m: &mut dyn Mapper| {
            m.cpu_write(0x8000, 3);
            m.cpu_write(0xB00A, 0x07);
            m.cpu_write(0xF000, 0x0C);
            m.cpu_write(0xF002, 0x0F);
            m.cpu_write(0xF001, 0x03);
            m.cpu_write(0x6000, 0x55);
        });
        round_trip(&|| create(&cart(24, None, 16, 32)), &|m: &mut dyn Mapper| {
            m.cpu_write(0xB003, 0xA4);
            m.cpu_write(0xD003, 0x11);
            m.cpu_write(0x9000, 0x5A);
            m.cpu_write(0x9001, 0x40);
            m.cpu_write(0x9002, 0x81);
            m.cpu_write(0xA000, 0x97);
            m.cpu_write(0xA002, 0x80);
            m.cpu_write(0xB000, 0x15);
            m.cpu_write(0xB001, 0x20);
            m.cpu_write(0xB002, 0x80);
            m.cpu_write(0xF000, 0xF0);
            m.cpu_write(0xF001, 0x03);
        });
        round_trip(&|| create(&cart(73, None, 8, 0)), &|m: &mut dyn Mapper| {
            m.cpu_write(0xF000, 2);
            m.cpu_write(0xB000, 0x0F);
            m.cpu_write(0xC000, 0x03);
        });
        round_trip(&|| create(&cart(75, None, 8, 16)), &|m: &mut dyn Mapper| {
            m.cpu_write(0x9000, 6);
            m.cpu_write(0xF000, 9);
        });
        round_trip(&|| create(&cart(85, None, 16, 32)), &|m: &mut dyn Mapper| {
            m.cpu_write(0xB000, 0x21);
            m.cpu_write(0xE010, 0xC0);
            m.cpu_write(0xF000, 0x07);
            let regs = [(0x00u8, 0x21u8), (0x01, 0x21), (0x02, 0x10), (0x04, 0xF2), (0x05, 0xF2), (0x30, 0x00), (0x31, 0x40), (0x10, 0xA0), (0x11, 0x60), (0x20, 0x16), (0x21, 0x34)];
            for (r, v) in regs {
                m.cpu_write(0x9010, r);
                m.cpu_write(0x9030, v);
            }
        });
    }
}
