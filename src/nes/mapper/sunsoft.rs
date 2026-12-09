//! Sunsoft ASICs: Sunsoft-3 (67), Sunsoft-4 (68) and the FME-7 /
//! 5A / 5B family (69), whose 5B variant adds a three-voice PSG.

use super::{Board, Fetch, Mapper, board_common};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

pub fn create(c: &Cart) -> Box<dyn Mapper> {
    match c.mapper {
        67 => Box::new(Sunsoft3::new(c)),
        68 => Box::new(Sunsoft4::new(c)),
        _ => Box::new(Fme7::new(c)),
    }
}

/// The two-bit mirroring field all three chips share.
fn mirror_vh(v: u8) -> Mirroring {
    match v & 3 {
        0 => Mirroring::Vertical,
        1 => Mirroring::Horizontal,
        2 => Mirroring::SingleA,
        _ => Mirroring::SingleB,
    }
}

// ---------------------------------------------------------------- Sunsoft-3

/// Sunsoft-3: 16 KiB PRG, four 2 KiB CHR banks and a 16-bit down
/// counter that pauses itself when it wraps.
pub struct Sunsoft3 {
    b: Board,
    chr: [u8; 4],
    prg: u8,
    mirror: u8,
    counter: u16,
    /// Next $C800 write is the low byte.
    low_next: bool,
    counting: bool,
    irq: bool,
}

impl Sunsoft3 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            chr: [0; 4],
            prg: 0,
            mirror: if c.mirroring == Mirroring::Horizontal {
                1
            } else {
                0
            },
            counter: 0,
            low_next: false,
            counting: false,
            irq: false,
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        for i in 0..4 {
            b.set_chr(i * 2, 2, self.chr[i] as i32);
        }
        b.set_prg(0, 16, self.prg as i32);
        b.set_prg(2, 16, -1);
        b.mirroring = mirror_vh(self.mirror);
    }
}

impl Mapper for Sunsoft3 {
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
        match addr {
            0x6000..=0x7FFF => self.b.write_wram(addr, v),
            // A11 clear: interrupt acknowledge.
            0x8000..=0xFFFF if addr & 0x0800 == 0 => self.irq = false,
            0x8000..=0xFFFF => {
                match addr & 0xF000 {
                    0x8000 | 0x9000 | 0xA000 | 0xB000 => {
                        self.chr[((addr - 0x8000) >> 12) as usize] = v
                    }
                    0xC000 => {
                        // High byte first, then low.
                        if self.low_next {
                            self.counter = (self.counter & 0xFF00) | v as u16;
                        } else {
                            self.counter = (self.counter & 0x00FF) | (v as u16) << 8;
                        }
                        self.low_next = !self.low_next;
                    }
                    0xD000 => {
                        self.counting = v & 0x10 != 0;
                        self.low_next = false;
                    }
                    0xE000 => self.mirror = v,
                    _ => self.prg = v,
                }
                self.apply();
            }
            _ => {}
        }
    }

    fn cpu_clock(&mut self) {
        if self.counting {
            self.counter = self.counter.wrapping_sub(1);
            if self.counter == 0xFFFF {
                self.irq = true;
                self.counting = false;
            }
        }
    }

    fn irq(&self) -> bool {
        self.irq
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
        w.bytes(&self.chr);
        w.u8(self.prg);
        w.u8(self.mirror);
        w.u16(self.counter);
        for f in [self.low_next, self.counting, self.irq] {
            w.bool(f);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.chr)?;
        self.prg = r.u8()?;
        self.mirror = r.u8()?;
        self.counter = r.u16()?;
        self.low_next = r.bool()?;
        self.counting = r.bool()?;
        self.irq = r.bool()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Sunsoft-3 prg {:02X} chr {:02X?} irq counter {:04X} on {} line {}",
            self.prg, self.chr, self.counter, self.counting, self.irq
        )
    }
}

// ---------------------------------------------------------------- Sunsoft-4

/// Sunsoft-4: 16 KiB PRG + WRAM enable, 2 KiB CHR banks, and
/// nametables that can come from the last 128 KiB of CHR ROM.
pub struct Sunsoft4 {
    b: Board,
    chr: [u8; 4],
    nt: [u8; 2],
    ctrl: u8,
    /// Bits 0-3: PRG bank, bit 4: WRAM enable.
    prg: u8,
}

impl Sunsoft4 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            chr: [0; 4],
            nt: [0x80; 2],
            ctrl: if c.mirroring == Mirroring::Horizontal {
                1
            } else {
                0
            },
            prg: 0x10,
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        for i in 0..4 {
            b.set_chr(i * 2, 2, self.chr[i] as i32);
        }
        b.set_prg(0, 16, (self.prg & 0x0F) as i32);
        b.set_prg(2, 16, -1);
        b.wram_on = self.prg & 0x10 != 0;
        b.mirroring = mirror_vh(self.ctrl);
    }

    /// CHR-ROM offset backing nametable `addr`, when ROM nametables are on.
    fn rom_nt(&self, addr: u16) -> Option<usize> {
        if self.ctrl & 0x10 == 0 || self.b.chr.is_empty() {
            return None;
        }
        let t = self.b.table(addr) & 1;
        // D7 is forced high: banks come from the last 128 KiB.
        let bank = (self.nt[t] | 0x80) as usize;
        Some((bank * 0x400) % self.b.chr.len() + (addr as usize & 0x3FF))
    }
}

impl Mapper for Sunsoft4 {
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
        match addr {
            0x6000..=0x7FFF => self.b.write_wram(addr, v),
            0x8000..=0xFFFF => {
                match addr & 0xF000 {
                    0x8000 | 0x9000 | 0xA000 | 0xB000 => {
                        self.chr[((addr - 0x8000) >> 12) as usize] = v
                    }
                    0xC000 => self.nt[0] = v,
                    0xD000 => self.nt[1] = v,
                    0xE000 => self.ctrl = v,
                    _ => self.prg = v,
                }
                self.apply();
            }
            _ => {}
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        if addr >= 0x2000 {
            if let Some(i) = self.rom_nt(addr) {
                return self.b.chr[i];
            }
        }
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        if addr >= 0x2000 && self.rom_nt(addr).is_some() {
            return;
        }
        self.b.ppu_write(addr, v, ciram)
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.chr);
        w.bytes(&self.nt);
        w.u8(self.ctrl);
        w.u8(self.prg);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.chr)?;
        r.bytes_into(&mut self.nt)?;
        self.ctrl = r.u8()?;
        self.prg = r.u8()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Sunsoft-4 prg {:02X} chr {:02X?} nt {:02X?} ctrl {:02X}",
            self.prg, self.chr, self.nt, self.ctrl
        )
    }
}

// ---------------------------------------------------------------- FME-7 / 5B

/// Sunsoft 5B sound: a YM2149-style PSG clocked by M2. Every timer
/// runs off a /16 prescaler; tone outputs toggle once per period
/// (frequency = M2 / (32 * period)), the 17-bit noise LFSR steps every
/// second period, and the 32-step envelope advances once per period.
struct Psg {
    regs: [u8; 16],
    select: u8,
    prescale: u8,
    tone_count: [u16; 3],
    tone_high: [bool; 3],
    noise_count: u8,
    noise_half: bool,
    lfsr: u32,
    env_count: u16,
    env_step: u8,
    env_rising: bool,
    env_holding: bool,
    levels: [f32; 32],
}

/// Peak of one channel at full volume — about one 2A03 pulse.
const PSG_PEAK: f32 = 0.15;

impl Psg {
    fn new() -> Self {
        // 5-bit DAC, ~1.5 dB per step; codes 0 and 1 are silent.
        let mut levels = [0f32; 32];
        for (i, l) in levels.iter_mut().enumerate().skip(2) {
            *l = PSG_PEAK * 10f32.powf((i as f32 - 31.0) * 1.5 / 20.0);
        }
        Self {
            regs: [0; 16],
            select: 0,
            prescale: 0,
            tone_count: [0; 3],
            tone_high: [false; 3],
            noise_count: 0,
            noise_half: false,
            lfsr: 1,
            env_count: 0,
            env_step: 0,
            env_rising: false,
            env_holding: false,
            levels,
        }
    }

    fn write(&mut self, v: u8) {
        // A select value with the high nibble set locks out writes.
        if self.select & 0xF0 != 0 {
            return;
        }
        let r = (self.select & 0x0F) as usize;
        self.regs[r] = v;
        if r == 0x0D {
            self.env_step = 0;
            self.env_count = 0;
            self.env_rising = v & 4 != 0;
            self.env_holding = false;
        }
    }

    fn env_level(&self) -> u8 {
        if self.env_rising {
            self.env_step
        } else {
            31 - self.env_step
        }
    }

    fn step_envelope(&mut self) {
        if self.env_holding {
            return;
        }
        if self.env_step < 31 {
            self.env_step += 1;
            return;
        }
        let shape = self.regs[0x0D];
        let (cont, alt, hold) = (shape & 8 != 0, shape & 2 != 0, shape & 1 != 0);
        if !cont {
            // One ramp, then silence.
            self.env_holding = true;
            self.env_rising = false;
        } else if hold {
            self.env_holding = true;
            if alt {
                self.env_rising = !self.env_rising;
            }
        } else {
            self.env_step = 0;
            if alt {
                self.env_rising = !self.env_rising;
            }
        }
    }

    fn clock(&mut self) {
        self.prescale += 1;
        if self.prescale < 16 {
            return;
        }
        self.prescale = 0;
        for ch in 0..3 {
            // Period 0 behaves as 1.
            let period =
                (self.regs[ch * 2] as u16 | ((self.regs[ch * 2 + 1] as u16 & 0x0F) << 8)).max(1);
            self.tone_count[ch] += 1;
            if self.tone_count[ch] >= period {
                self.tone_count[ch] = 0;
                self.tone_high[ch] = !self.tone_high[ch];
            }
        }
        let np = (self.regs[6] & 0x1F).max(1);
        self.noise_count += 1;
        if self.noise_count >= np {
            self.noise_count = 0;
            self.noise_half = !self.noise_half;
            if self.noise_half {
                // 17 bits, taps 16 and 13.
                let bit = (self.lfsr ^ (self.lfsr >> 3)) & 1;
                self.lfsr = (self.lfsr >> 1) | (bit << 16);
            }
        }
        let ep = (self.regs[0x0B] as u16 | (self.regs[0x0C] as u16) << 8).max(1);
        self.env_count += 1;
        if self.env_count >= ep {
            self.env_count = 0;
            self.step_envelope();
        }
    }

    fn output(&self) -> f32 {
        let mix = self.regs[7];
        let noise = self.lfsr & 1 != 0;
        let mut out = 0.0;
        for ch in 0..3 {
            // Mixer bits disable; a disabled source reads as "high", so
            // a channel with both off outputs its volume level.
            let tone_ok = self.tone_high[ch] || mix & (1 << ch) != 0;
            let noise_ok = noise || mix & (8 << ch) != 0;
            if !(tone_ok && noise_ok) {
                continue;
            }
            let vol = self.regs[8 + ch];
            let code = if vol & 0x10 != 0 {
                self.env_level()
            } else if vol & 0x0F == 0 {
                0
            } else {
                (vol & 0x0F) * 2 + 1
            };
            out += self.levels[code as usize];
        }
        out
    }

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.regs);
        w.u8(self.select);
        w.u8(self.prescale);
        w.u16s(&self.tone_count);
        for f in self.tone_high {
            w.bool(f);
        }
        w.u8(self.noise_count);
        w.bool(self.noise_half);
        w.u32(self.lfsr);
        w.u16(self.env_count);
        w.u8(self.env_step);
        w.bool(self.env_rising);
        w.bool(self.env_holding);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.regs)?;
        self.select = r.u8()?;
        self.prescale = r.u8()? & 0x0F;
        r.u16s_into(&mut self.tone_count)?;
        for f in self.tone_high.iter_mut() {
            *f = r.bool()?;
        }
        self.noise_count = r.u8()?;
        self.noise_half = r.bool()?;
        self.lfsr = r.u32()? & 0x1FFFF;
        if self.lfsr == 0 {
            self.lfsr = 1;
        }
        self.env_count = r.u16()?;
        self.env_step = r.u8()? & 31;
        self.env_rising = r.bool()?;
        self.env_holding = r.bool()?;
        Ok(())
    }
}

/// FME-7 / 5A / 5B: command + parameter ports into 16 registers.
pub struct Fme7 {
    b: Board,
    cmd: u8,
    regs: [u8; 16],
    counter: u16,
    irq: bool,
    psg: Psg,
}

impl Fme7 {
    fn new(c: &Cart) -> Self {
        let mut regs = [0u8; 16];
        regs[12] = if c.mirroring == Mirroring::Horizontal {
            1
        } else {
            0
        };
        let mut m = Self {
            b: Board::new(c),
            cmd: 0,
            regs,
            counter: 0,
            irq: false,
            psg: Psg::new(),
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        for i in 0..8 {
            b.set_chr(i, 1, self.regs[i] as i32);
        }
        for i in 0..3 {
            b.set_prg(i, 8, (self.regs[9 + i] & 0x3F) as i32);
        }
        b.set_prg(3, 8, -1);
        b.mirroring = mirror_vh(self.regs[12]);
    }

    /// What the $6000 window holds: (is RAM, offset), or open bus.
    fn low_window(&self, addr: u16) -> Option<(bool, usize)> {
        let r = self.regs[8];
        let bank = (r & 0x3F) as i32;
        if r & 0x40 == 0 {
            let base = Board::bank(self.b.prg.len(), 0x2000, bank);
            return Some((false, base + (addr as usize & 0x1FFF)));
        }
        if r & 0x80 == 0 || self.b.wram.is_empty() {
            return None;
        }
        let i = (bank as usize * 0x2000 + (addr as usize & 0x1FFF)) % self.b.wram.len();
        Some((true, i))
    }
}

impl Mapper for Fme7 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF => match self.low_window(addr)? {
                (true, i) => Some(self.b.wram[i]),
                (false, i) => Some(self.b.prg[i]),
            },
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x6000..=0x7FFF => {
                if let Some((true, i)) = self.low_window(addr) {
                    self.b.wram[i] = v;
                }
            }
            0x8000..=0x9FFF => self.cmd = v & 0x0F,
            0xA000..=0xBFFF => {
                let c = self.cmd as usize;
                match c {
                    0x0D => {
                        // Bit 0: IRQ enable, bit 7: counter enable; acks.
                        self.regs[c] = v;
                        self.irq = false;
                    }
                    0x0E => self.counter = (self.counter & 0xFF00) | v as u16,
                    0x0F => self.counter = (self.counter & 0x00FF) | (v as u16) << 8,
                    _ => {
                        self.regs[c] = v;
                        self.apply();
                    }
                }
            }
            0xC000..=0xDFFF => self.psg.select = v,
            0xE000..=0xFFFF => self.psg.write(v),
            _ => {}
        }
    }

    fn cpu_clock(&mut self) {
        let ctrl = self.regs[0x0D];
        if ctrl & 0x80 != 0 {
            self.counter = self.counter.wrapping_sub(1);
            if self.counter == 0xFFFF && ctrl & 1 != 0 {
                self.irq = true;
            }
        }
        self.psg.clock();
    }

    fn irq(&self) -> bool {
        self.irq
    }

    fn audio(&mut self) -> f32 {
        self.psg.output()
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
        w.u8(self.cmd);
        w.bytes(&self.regs);
        w.u16(self.counter);
        w.bool(self.irq);
        self.psg.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.cmd = r.u8()? & 0x0F;
        r.bytes_into(&mut self.regs)?;
        self.counter = r.u16()?;
        self.irq = r.bool()?;
        self.psg.load(r)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "FME-7 cmd {:X} regs {:02X?} irq counter {:04X} line {}",
            self.cmd, self.regs, self.counter, self.irq
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nes::cart::image;

    /// A cart whose every 8 KiB PRG bank and 1 KiB CHR bank starts
    /// with its own index.
    fn cart(mapper: u16, prg_16k: usize, chr_8k: usize, flags6: u8) -> Cart {
        let mut img = image(mapper, prg_16k, chr_8k, flags6);
        for b in 0..prg_16k * 2 {
            img[16 + b * 0x2000] = b as u8;
        }
        let chr = 16 + prg_16k * 0x4000;
        for b in 0..chr_8k * 8 {
            img[chr + b * 0x400] = b as u8;
        }
        Cart::parse(&img, "t.nes").unwrap()
    }

    fn chr0(m: &mut dyn Mapper, slot: u16) -> u8 {
        m.ppu_read(slot * 0x400, Fetch::Other, &[0; 0x800])
    }

    fn round_trip(m: &dyn Mapper, fresh: &mut dyn Mapper) {
        let mut w = Writer::new();
        m.save(&mut w);
        fresh.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(m.describe(), fresh.describe());
        let mut w2 = Writer::new();
        fresh.save(&mut w2);
        assert_eq!(w.buf, w2.buf);
    }

    #[test]
    fn sunsoft3_banks_and_irq() {
        let c = cart(67, 8, 16, 0);
        let mut m = Sunsoft3::new(&c);
        m.cpu_write(0xF800, 3);
        assert_eq!(m.cpu_peek(0x8000), Some(6));
        assert_eq!(m.cpu_peek(0xE000), Some(15));
        m.cpu_write(0x9800, 5);
        assert_eq!(chr0(&mut m, 2), 10);
        m.cpu_write(0xE800, 1);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        // Counter = 0x0002 (high then low), then enable.
        m.cpu_write(0xC800, 0x00);
        m.cpu_write(0xC800, 0x02);
        m.cpu_write(0xD800, 0x10);
        for _ in 0..2 {
            m.cpu_clock();
        }
        assert!(!m.irq());
        m.cpu_clock();
        assert!(m.irq());
        // Paused after the wrap.
        m.cpu_clock();
        assert_eq!(m.counter, 0xFFFF);
        // $D800 does not acknowledge; $8000 does.
        m.cpu_write(0xD800, 0);
        assert!(m.irq());
        m.cpu_write(0x8000, 0);
        assert!(!m.irq());
        let mut fresh = Sunsoft3::new(&c);
        round_trip(&m, &mut fresh);
    }

    #[test]
    fn sunsoft4_rom_nametables() {
        let c = cart(68, 8, 32, 0);
        let mut m = Sunsoft4::new(&c);
        m.cpu_write(0xF000, 0x02);
        assert_eq!(m.cpu_peek(0x8000), Some(4));
        assert!(m.cpu_peek(0x6000).is_none());
        m.cpu_write(0xF000, 0x12);
        assert!(m.cpu_peek(0x6000).is_some());
        m.cpu_write(0xA000, 7);
        assert_eq!(chr0(&mut m, 4), 14);
        // Vertical, ROM nametables: $2400 shows $D000's bank | 0x80.
        m.cpu_write(0xC000, 0x01);
        m.cpu_write(0xD000, 0x02);
        m.cpu_write(0xE000, 0x10);
        let ci = [0u8; 0x800];
        assert_eq!(m.ppu_read(0x2000, Fetch::Name, &ci), 0x81);
        assert_eq!(m.ppu_read(0x2400, Fetch::Name, &ci), 0x82);
        assert_eq!(m.ppu_read(0x2800, Fetch::Name, &ci), 0x81);
        let mut fresh = Sunsoft4::new(&c);
        round_trip(&m, &mut fresh);
    }

    #[test]
    fn fme7_banks_window_and_irq() {
        let c = cart(69, 16, 16, 0x02);
        let mut m = Fme7::new(&c);
        let cmd = |m: &mut Fme7, c: u8, v: u8| {
            m.cpu_write(0x8000, c);
            m.cpu_write(0xA000, v);
        };
        cmd(&mut m, 9, 5);
        cmd(&mut m, 0xB, 7);
        assert_eq!(m.cpu_peek(0x8000), Some(5));
        assert_eq!(m.cpu_peek(0xC000), Some(7));
        assert_eq!(m.cpu_peek(0xE000), Some(31));
        cmd(&mut m, 3, 9);
        assert_eq!(chr0(&mut m, 3), 9);
        // $6000: ROM bank, then disabled RAM (open bus), then RAM.
        cmd(&mut m, 8, 2);
        assert_eq!(m.cpu_peek(0x6000), Some(2));
        cmd(&mut m, 8, 0x40);
        assert_eq!(m.cpu_peek(0x6000), None);
        cmd(&mut m, 8, 0xC0);
        m.cpu_write(0x6123, 0x5A);
        assert_eq!(m.cpu_peek(0x6123), Some(0x5A));
        // IRQ: counter 3 fires on the 0 -> FFFF wrap, 4 cycles later.
        cmd(&mut m, 0xE, 3);
        cmd(&mut m, 0xF, 0);
        cmd(&mut m, 0xD, 0x81);
        for _ in 0..3 {
            m.cpu_clock();
        }
        assert!(!m.irq());
        m.cpu_clock();
        assert!(m.irq());
        cmd(&mut m, 0xD, 0x80);
        assert!(!m.irq());
        // The counter keeps running with IRQs off; no line.
        for _ in 0..0x10000 {
            m.cpu_clock();
        }
        assert!(!m.irq());
        let mut fresh = Fme7::new(&c);
        round_trip(&m, &mut fresh);
    }

    #[test]
    fn psg_tone_and_silence() {
        let c = cart(69, 2, 1, 0);
        let mut m = Fme7::new(&c);
        // Nothing written: silent (plain FME-7 games).
        for _ in 0..1000 {
            m.cpu_clock();
            assert_eq!(m.audio(), 0.0);
        }
        let reg = |m: &mut Fme7, r: u8, v: u8| {
            m.cpu_write(0xC000, r);
            m.cpu_write(0xE000, v);
        };
        m.psg.prescale = 0;
        reg(&mut m, 0, 4); // channel A period 4: toggles every 64 cycles
        reg(&mut m, 7, 0x3E); // tone A only
        reg(&mut m, 8, 0x0F);
        m.psg.tone_count[0] = 0;
        m.psg.tone_high[0] = false;
        let mut highs = 0;
        let mut edges = 0;
        let mut last = m.audio();
        for _ in 0..64 * 8 {
            m.cpu_clock();
            let a = m.audio();
            if a > 0.0 {
                highs += 1;
            }
            if a != last {
                edges += 1;
            }
            last = a;
            assert!(a <= PSG_PEAK + 1e-6);
        }
        assert_eq!(edges, 8);
        assert_eq!(highs, 64 * 4);
        // A locked select ignores data writes.
        m.cpu_write(0xC000, 0x18);
        m.cpu_write(0xE000, 0);
        assert_eq!(m.psg.regs[8], 0x0F);
    }

    #[test]
    fn psg_envelope_shapes() {
        let mut p = Psg::new();
        let reg = |p: &mut Psg, r: u8, v: u8| {
            p.select = r;
            p.write(v);
        };
        reg(&mut p, 0x0B, 1);
        // Shape 0x0B: falling ramp, then held high.
        reg(&mut p, 0x0D, 0x0B);
        assert_eq!(p.env_level(), 31);
        for _ in 0..16 * 31 {
            p.clock();
        }
        assert_eq!(p.env_level(), 0);
        for _ in 0..16 * 4 {
            p.clock();
        }
        assert_eq!(p.env_level(), 31);
        // Shape 0x04: rising ramp, then silence.
        reg(&mut p, 0x0D, 0x04);
        for _ in 0..16 * 31 {
            p.clock();
        }
        assert_eq!(p.env_level(), 31);
        for _ in 0..16 * 4 {
            p.clock();
        }
        assert_eq!(p.env_level(), 0);
    }
}
