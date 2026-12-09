//! Namco 163 (mapper 19) with its wavetable sound, and the simpler
//! Namco 175 / 340 (mapper 210).

use super::{Board, Fetch, Mapper};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Chip {
    N163,
    N175,
    N340,
}

pub struct Namco163;

impl Namco163 {
    pub fn new(c: &Cart) -> Box<dyn Mapper> {
        let chip = match (c.mapper, c.submapper) {
            (210, 1) => Chip::N175,
            (210, 2) => Chip::N340,
            // No submapper: the battery-backed games are the 175s.
            (210, _) if c.battery => Chip::N175,
            (210, _) => Chip::N340,
            _ => Chip::N163,
        };
        Box::new(Namco::new(c, chip))
    }
}

/// Peak of one N163 voice at full volume and amplitude (about one
/// 2A03 pulse); the multiplexed mix averages the active voices.
const VOICE_PEAK: f32 = 0.18;

struct Namco {
    b: Board,
    chip: Chip,
    chr: [u8; 8],
    /// Nametable selects ($C000-$DFFF): >= 0xE0 is CIRAM, else CHR ROM.
    nt: [u8; 4],
    prg: [u8; 3],
    /// $E800 bits 6/7: pattern halves that ignore CIRAM selects.
    chr_ram_off: u8,
    /// $E000 bit 6 (N163) / mirroring bits 6-7 (340).
    e000: u8,
    /// $F800: WRAM write protect + sound RAM address / auto-increment.
    f800: u8,
    sound_ram: [u8; 128],
    irq_counter: u16,
    irq_enabled: bool,
    irq: bool,
    /// CPU cycles toward the next voice update (15 per voice).
    voice_tick: u8,
    voice: u8,
    voice_out: [i16; 8],
}

impl Namco {
    fn new(c: &Cart, chip: Chip) -> Self {
        let mut m = Self {
            b: Board::new(c),
            chip,
            chr: [0, 1, 2, 3, 4, 5, 6, 7],
            nt: match c.mirroring {
                Mirroring::Horizontal => [0xE0, 0xE0, 0xE1, 0xE1],
                _ => [0xE0, 0xE1, 0xE0, 0xE1],
            },
            prg: [0, 1, 2],
            chr_ram_off: 0,
            e000: match (chip, c.mirroring) {
                (Chip::N340, Mirroring::Horizontal) => 0xC0,
                (Chip::N340, _) => 0x40,
                _ => 0,
            },
            f800: 0,
            sound_ram: [0; 128],
            irq_counter: 0,
            irq_enabled: false,
            irq: false,
            voice_tick: 0,
            voice: 7,
            voice_out: [0; 8],
        };
        // The 175's RAM starts disabled.
        m.b.wram_on = chip != Chip::N175;
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        for i in 0..3 {
            b.set_prg(i, 8, (self.prg[i] & 0x3F) as i32);
        }
        b.set_prg(3, 8, -1);
        for i in 0..8 {
            b.set_chr(i, 1, self.chr[i] as i32);
        }
        if self.chip == Chip::N340 {
            b.mirroring = match self.e000 >> 6 {
                0 => Mirroring::SingleA,
                1 => Mirroring::Vertical,
                2 => Mirroring::SingleB,
                _ => Mirroring::Horizontal,
            };
        }
    }

    /// CIRAM page a pattern slot points at (N163 only).
    fn chr_ciram(&self, slot: usize) -> Option<usize> {
        let bank = self.chr[slot];
        let off = self.chr_ram_off & (1 << (slot >> 2)) != 0;
        (self.chip == Chip::N163 && bank >= 0xE0 && !off).then_some((bank & 1) as usize)
    }

    /// Where a nametable fetch lands: CIRAM page or CHR offset.
    fn nt_target(&self, addr: u16) -> std::result::Result<usize, usize> {
        let t = ((addr >> 10) & 3) as usize;
        let bank = self.nt[t];
        if bank >= 0xE0 || self.b.chr.is_empty() {
            Ok((bank & 1) as usize)
        } else {
            Err((bank as usize * 0x400) % self.b.chr.len() + (addr as usize & 0x3FF))
        }
    }

    fn port_addr(&self) -> usize {
        (self.f800 & 0x7F) as usize
    }

    fn port_step(&mut self) {
        if self.f800 & 0x80 != 0 {
            self.f800 = (self.f800 & 0x80) | (self.f800.wrapping_add(1) & 0x7F);
        }
    }

    fn voices(&self) -> usize {
        ((self.sound_ram[0x7F] >> 4) & 7) as usize + 1
    }

    /// Advance one voice: phase += freq modulo the wave length, then
    /// look up its 4-bit sample (two per byte, low nibble first).
    fn update_voice(&mut self, ch: usize) {
        let r = &mut self.sound_ram;
        let base = 0x40 + ch * 8;
        let freq = r[base] as u32 | (r[base + 2] as u32) << 8 | ((r[base + 4] & 3) as u32) << 16;
        let mut phase = r[base + 1] as u32 | (r[base + 3] as u32) << 8 | (r[base + 5] as u32) << 16;
        let len = 256 - (r[base + 4] & 0xFC) as u32;
        phase = (phase + freq) % (len << 16);
        r[base + 1] = phase as u8;
        r[base + 3] = (phase >> 8) as u8;
        r[base + 5] = (phase >> 16) as u8;
        let idx = ((phase >> 16) + r[base + 6] as u32) as usize & 0xFF;
        let sample = (r[idx >> 1] >> ((idx & 1) * 4)) & 0x0F;
        let vol = (r[base + 7] & 0x0F) as i16;
        self.voice_out[ch] = (sample as i16 - 8) * vol;
    }

    fn wram_writable(&self, addr: u16) -> bool {
        if self.chip != Chip::N163 {
            return true;
        }
        // Writes need the 0100 key in the high nibble and the 2 KiB
        // page's protect bit clear.
        let page = ((addr - 0x6000) >> 11) as u8;
        self.f800 & 0xF0 == 0x40 && self.f800 & (1 << page) == 0
    }
}

impl Mapper for Namco {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        if self.chip == Chip::N163 && (0x4800..=0x4FFF).contains(&addr) {
            let v = self.sound_ram[self.port_addr()];
            self.port_step();
            return Some(v);
        }
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF => self.b.read_wram(addr),
            _ if self.chip != Chip::N163 => None,
            0x4800..=0x4FFF => Some(self.sound_ram[self.port_addr()]),
            0x5000..=0x57FF => Some(self.irq_counter as u8),
            0x5800..=0x5FFF => {
                Some(((self.irq_counter >> 8) as u8 & 0x7F) | (self.irq_enabled as u8) << 7)
            }
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        let n163 = self.chip == Chip::N163;
        match addr {
            0x4800..=0x4FFF if n163 => {
                self.sound_ram[self.port_addr()] = v;
                self.port_step();
            }
            0x5000..=0x57FF if n163 => {
                self.irq_counter = (self.irq_counter & 0x7F00) | v as u16;
                self.irq = false;
            }
            0x5800..=0x5FFF if n163 => {
                self.irq_counter = (self.irq_counter & 0x00FF) | ((v & 0x7F) as u16) << 8;
                self.irq_enabled = v & 0x80 != 0;
                self.irq = false;
            }
            0x6000..=0x7FFF => {
                if self.wram_writable(addr) {
                    self.b.write_wram(addr, v);
                }
            }
            0x8000..=0xBFFF => {
                self.chr[((addr - 0x8000) >> 11) as usize] = v;
                self.apply();
            }
            0xC000..=0xDFFF => {
                if n163 {
                    self.nt[((addr - 0xC000) >> 11) as usize] = v;
                } else if self.chip == Chip::N175 && addr < 0xC800 {
                    self.b.wram_on = v & 1 != 0;
                }
            }
            0xE000..=0xE7FF => {
                self.prg[0] = v & 0x3F;
                self.e000 = v;
                self.apply();
            }
            0xE800..=0xEFFF => {
                self.prg[1] = v & 0x3F;
                if n163 {
                    self.chr_ram_off = v >> 6;
                }
                self.apply();
            }
            0xF000..=0xF7FF => {
                self.prg[2] = v & 0x3F;
                self.apply();
            }
            0xF800..=0xFFFF if n163 => self.f800 = v,
            _ => {}
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        if addr < 0x2000 {
            if let Some(p) = self.chr_ciram((addr >> 10) as usize) {
                return ciram[p * 0x400 + (addr as usize & 0x3FF)];
            }
            return self.b.read_chr(addr);
        }
        if self.chip != Chip::N163 {
            return self.b.read_nt(addr, ciram);
        }
        match self.nt_target(addr) {
            Ok(p) => ciram[p * 0x400 + (addr as usize & 0x3FF)],
            Err(i) => self.b.chr[i],
        }
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        if addr < 0x2000 {
            if let Some(p) = self.chr_ciram((addr >> 10) as usize) {
                ciram[p * 0x400 + (addr as usize & 0x3FF)] = v;
            } else {
                self.b.write_chr(addr, v);
            }
            return;
        }
        if self.chip != Chip::N163 {
            self.b.write_nt(addr, v, ciram);
            return;
        }
        match self.nt_target(addr) {
            Ok(p) => ciram[p * 0x400 + (addr as usize & 0x3FF)] = v,
            Err(i) => {
                if self.b.chr_ram {
                    self.b.chr[i] = v;
                }
            }
        }
    }

    fn cpu_clock(&mut self) {
        if self.chip != Chip::N163 {
            return;
        }
        // 15-bit up counter; it stops (and holds /IRQ) at 0x7FFF.
        if self.irq_enabled && self.irq_counter < 0x7FFF {
            self.irq_counter += 1;
            if self.irq_counter == 0x7FFF {
                self.irq = true;
            }
        }
        // One voice every 15 cycles, from voice 8 downward.
        self.voice_tick += 1;
        if self.voice_tick >= 15 {
            self.voice_tick = 0;
            let first = 8 - self.voices();
            if (self.voice as usize) < first {
                self.voice = 7;
            }
            let ch = self.voice as usize;
            self.update_voice(ch);
            self.voice = if ch <= first { 7 } else { ch as u8 - 1 };
        }
    }

    fn irq(&self) -> bool {
        self.irq
    }

    fn audio(&mut self) -> f32 {
        if self.chip != Chip::N163 || self.e000 & 0x40 != 0 {
            return 0.0;
        }
        // The chip time-multiplexes its DAC; averaged over the cycle
        // that is the mean of the active voices.
        let n = self.voices();
        let sum: i32 = self.voice_out[8 - n..].iter().map(|&v| v as i32).sum();
        sum as f32 / n as f32 * (VOICE_PEAK / 120.0)
    }

    fn battery(&self) -> Option<Vec<u8>> {
        if !self.b.battery {
            return None;
        }
        let mut v = self.b.wram.clone();
        if self.chip == Chip::N163 {
            v.extend_from_slice(&self.sound_ram);
        }
        (!v.is_empty()).then_some(v)
    }

    fn set_battery(&mut self, data: &[u8]) {
        self.b.set_battery(data);
        if self.chip == Chip::N163 {
            let rest = data.get(self.b.wram.len()..).unwrap_or(&[]);
            let n = rest.len().min(128);
            self.sound_ram[..n].copy_from_slice(&rest[..n]);
        }
    }

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.chr);
        w.bytes(&self.nt);
        w.bytes(&self.prg);
        for v in [
            self.chr_ram_off,
            self.e000,
            self.f800,
            self.voice_tick,
            self.voice,
        ] {
            w.u8(v);
        }
        w.bytes(&self.sound_ram);
        w.u16(self.irq_counter);
        w.bool(self.irq_enabled);
        w.bool(self.irq);
        w.u16s(&self.voice_out.map(|v| v as u16));
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.chr)?;
        r.bytes_into(&mut self.nt)?;
        r.bytes_into(&mut self.prg)?;
        self.chr_ram_off = r.u8()?;
        self.e000 = r.u8()?;
        self.f800 = r.u8()?;
        self.voice_tick = r.u8()?.min(14);
        self.voice = r.u8()? & 7;
        r.bytes_into(&mut self.sound_ram)?;
        self.irq_counter = r.u16()? & 0x7FFF;
        self.irq_enabled = r.bool()?;
        self.irq = r.bool()?;
        let mut out = [0u16; 8];
        r.u16s_into(&mut out)?;
        self.voice_out = out.map(|v| v as i16);
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Namco {:?} prg {:02X?} chr {:02X?} nt {:02X?} irq {:04X} en {} line {} voices {}",
            self.chip,
            self.prg,
            self.chr,
            self.nt,
            self.irq_counter,
            self.irq_enabled,
            self.irq,
            self.voices()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nes::cart::image;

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
    fn n163_banks_and_ciram_selects() {
        let c = cart(19, 8, 16, 0);
        let mut m = Namco::new(&c, Chip::N163);
        m.cpu_write(0xE000, 3);
        m.cpu_write(0xE800, 4);
        m.cpu_write(0xF000, 5);
        assert_eq!(m.cpu_peek(0x8000), Some(3));
        assert_eq!(m.cpu_peek(0xA000), Some(4));
        assert_eq!(m.cpu_peek(0xC000), Some(5));
        assert_eq!(m.cpu_peek(0xE000), Some(15));
        let mut ci = [0u8; 0x800];
        ci[0x400] = 0x77;
        // CHR slot 1 -> ROM bank 9, slot 2 -> CIRAM page 1.
        m.cpu_write(0x8800, 9);
        m.cpu_write(0x9000, 0xE1);
        assert_eq!(m.ppu_read(0x0400, Fetch::Bg, &ci), 9);
        assert_eq!(m.ppu_read(0x0800, Fetch::Bg, &ci), 0x77);
        // $E800 bit 6 turns CIRAM selects off for the low half.
        m.cpu_write(0xE800, 0x44);
        assert_eq!(m.ppu_read(0x0800, Fetch::Bg, &ci), 0xE1 % 128);
        // Nametable from CHR ROM, then from CIRAM page 1.
        m.cpu_write(0xC800, 0x20);
        assert_eq!(m.ppu_read(0x2400, Fetch::Name, &ci), 0x20);
        m.cpu_write(0xC800, 0xE1);
        assert_eq!(m.ppu_read(0x2400, Fetch::Name, &ci), 0x77);
        m.ppu_write(0x2401, 0x12, &mut ci);
        assert_eq!(ci[0x401], 0x12);
    }

    #[test]
    fn n163_irq_and_sound_port() {
        let c = cart(19, 8, 16, 0x02);
        let mut m = Namco::new(&c, Chip::N163);
        m.cpu_write(0x5000, 0xFD);
        m.cpu_write(0x5800, 0xFF); // 0x7FFD, enabled
        assert_eq!(m.cpu_peek(0x5800), Some(0xFF));
        m.cpu_clock();
        assert!(!m.irq());
        m.cpu_clock();
        assert!(m.irq());
        // Holds at 0x7FFF.
        m.cpu_clock();
        assert_eq!(m.irq_counter, 0x7FFF);
        m.cpu_write(0x5000, 0);
        assert!(!m.irq());
        // Sound RAM port with auto-increment.
        m.cpu_write(0xF800, 0x80 | 0x10);
        for v in [1, 2, 3] {
            m.cpu_write(0x4800, v);
        }
        m.cpu_write(0xF800, 0x80 | 0x10);
        assert_eq!(m.cpu_read(0x4800), Some(1));
        assert_eq!(m.cpu_read(0x4800), Some(2));
        assert_eq!(m.f800 & 0x7F, 0x12);
        // WRAM: locked until the $F800 key.
        m.cpu_write(0x6000, 0xAA);
        assert_eq!(m.cpu_peek(0x6000), Some(0));
        m.cpu_write(0xF800, 0x40);
        m.cpu_write(0x6000, 0xAA);
        assert_eq!(m.cpu_peek(0x6000), Some(0xAA));
        // Battery = WRAM + sound RAM.
        let bat = m.battery().unwrap();
        assert_eq!(bat.len(), m.b.wram.len() + 128);
        let mut other = Namco::new(&c, Chip::N163);
        other.set_battery(&bat);
        assert_eq!(other.sound_ram[0x10..0x13], [1, 2, 3]);
        let mut fresh = Namco::new(&c, Chip::N163);
        round_trip(&m, &mut fresh);
    }

    #[test]
    fn n163_voice_output() {
        let c = cart(19, 8, 16, 0);
        let mut m = Namco::new(&c, Chip::N163);
        m.cpu_write(0xE000, 0); // sound on
        // Wave: 16 samples of 0xF at address 0; one voice (channel 8).
        for i in 0..8 {
            m.sound_ram[i] = 0xFF;
        }
        m.sound_ram[0x7C] = 256u32.wrapping_sub(16) as u8; // length 16
        m.sound_ram[0x7E] = 0; // wave address
        m.sound_ram[0x7F] = 0x0F; // 1 voice, volume 15
        m.sound_ram[0x78] = 0x00;
        m.sound_ram[0x7A] = 0x01; // freq 0x100
        for _ in 0..15 {
            m.cpu_clock();
        }
        let a = m.audio();
        assert!((a - VOICE_PEAK * 105.0 / 120.0).abs() < 1e-4, "{a}");
        // Phase advanced by the frequency once.
        assert_eq!(m.sound_ram[0x7B], 0x01);
        m.cpu_write(0xE000, 0x40);
        assert_eq!(m.audio(), 0.0);
    }

    #[test]
    fn n175_and_n340() {
        let c = cart(210, 8, 16, 0x02);
        let mut m = Namco163::new(&c);
        assert!(m.describe().contains("N175"));
        assert_eq!(m.cpu_peek(0x6000), None);
        m.cpu_write(0xC000, 1);
        m.cpu_write(0x6000, 0x42);
        assert_eq!(m.cpu_peek(0x6000), Some(0x42));
        let c = cart(210, 8, 16, 0);
        let mut n = Namco::new(&c, Chip::N340);
        n.cpu_write(0xE000, 0x80 | 2);
        assert_eq!(n.b.mirroring, Mirroring::SingleB);
        assert_eq!(n.cpu_peek(0x8000), Some(2));
        n.cpu_write(0xE000, 0x40);
        assert_eq!(n.b.mirroring, Mirroring::Vertical);
        // No N163 extras on the 340.
        assert_eq!(n.cpu_peek(0x5000), None);
        let mut fresh = Namco::new(&c, Chip::N340);
        round_trip(&n, &mut fresh);
    }
}
