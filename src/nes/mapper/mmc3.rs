//! MMC3 (TxROM) and the boards built around the same bank file:
//! TxSROM (118), TQROM (119), MMC6, Namco 108 family (206, 76, 88,
//! 95, 154) and Tengen RAMBO-1 (64, 158).

use super::{Board, Fetch, Mapper};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Mmc3,
    Mmc6,
    TxSrom,
    Tqrom,
    Namco108,
    Namco3446,
    Namco3433,
    Namco3425,
    Namco3453,
    Rambo1,
    Rambo1Nt,
}

pub struct Mmc3 {
    b: Board,
    v: Variant,
    select: u8,
    r: [u8; 16],
    mirror: u8,
    ram_protect: u8,
    irq_latch: u8,
    irq_counter: u8,
    irq_reload: bool,
    irq_enabled: bool,
    irq_line: bool,
    /// MMC3A ("old") counter: no IRQ when a zero latch is reloaded
    /// over and over.
    old_irq: bool,
    a12: bool,
    a12_low: u32,
    /// TQROM's 8 KiB of CHR RAM beside the CHR ROM.
    chr_ram: Vec<u8>,
    chr_ram_slot: [bool; 8],
    /// MMC6's 1 KiB of internal RAM.
    mmc6_ram: Vec<u8>,
    /// RAMBO-1: CPU-cycle IRQ mode and its prescaler, plus the short
    /// delay between the counter reaching zero and /IRQ.
    cycle_mode: bool,
    prescaler: u8,
    irq_delay: u8,
    /// Namco 3453 one-screen select.
    single: u8,
}

impl Mmc3 {
    pub fn new(c: &Cart) -> Self {
        let v = match c.mapper {
            4 if c.submapper == 1 => Variant::Mmc6,
            118 => Variant::TxSrom,
            119 => Variant::Tqrom,
            206 => Variant::Namco108,
            76 => Variant::Namco3446,
            88 => Variant::Namco3433,
            95 => Variant::Namco3425,
            154 => Variant::Namco3453,
            64 => Variant::Rambo1,
            158 => Variant::Rambo1Nt,
            _ => Variant::Mmc3,
        };
        let mut m = Self {
            b: Board::new(c),
            v,
            select: 0,
            r: [0, 2, 4, 5, 6, 7, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            mirror: 0,
            ram_protect: 0x80,
            irq_latch: 0,
            irq_counter: 0,
            irq_reload: false,
            irq_enabled: false,
            irq_line: false,
            old_irq: c.mapper == 4 && c.submapper == 4,
            a12: false,
            a12_low: 0,
            chr_ram: vec![0; if v == Variant::Tqrom { 0x2000 } else { 0 }],
            chr_ram_slot: [false; 8],
            mmc6_ram: vec![0; if v == Variant::Mmc6 { 0x400 } else { 0 }],
            cycle_mode: false,
            prescaler: 0,
            irq_delay: 0,
            single: 0,
        };
        if matches!(v, Variant::Mmc3 | Variant::Mmc6 | Variant::Tqrom | Variant::TxSrom | Variant::Rambo1 | Variant::Rambo1Nt) {
            // Mirroring is the board's until the game writes it.
            m.mirror = if c.mirroring == Mirroring::Horizontal { 1 } else { 0 };
        }
        m.apply();
        m
    }

    fn namco(&self) -> bool {
        matches!(self.v, Variant::Namco108 | Variant::Namco3446 | Variant::Namco3433 | Variant::Namco3425 | Variant::Namco3453)
    }

    fn rambo(&self) -> bool {
        matches!(self.v, Variant::Rambo1 | Variant::Rambo1Nt)
    }

    fn apply(&mut self) {
        let r = self.r;
        let namco = self.namco();
        let rambo = self.rambo();
        let prg_mode = !namco && self.select & 0x40 != 0;
        let inv = !namco && self.select & 0x80 != 0;
        let b = &mut self.b;
        if rambo {
            if prg_mode {
                b.set_prg(0, 8, r[15] as i32);
                b.set_prg(1, 8, r[6] as i32);
                b.set_prg(2, 8, r[7] as i32);
            } else {
                b.set_prg(0, 8, r[6] as i32);
                b.set_prg(1, 8, r[7] as i32);
                b.set_prg(2, 8, r[15] as i32);
            }
            b.set_prg(3, 8, -1);
        } else {
            let fixed = -2;
            if prg_mode {
                b.set_prg(0, 8, fixed);
                b.set_prg(2, 8, r[6] as i32);
            } else {
                b.set_prg(0, 8, r[6] as i32);
                b.set_prg(2, 8, fixed);
            }
            b.set_prg(1, 8, r[7] as i32);
            b.set_prg(3, 8, -1);
        }
        // CHR: two 2 KiB + four 1 KiB windows, halves swapped by `inv`.
        let (lo, hi) = if inv { (4, 0) } else { (0, 4) };
        let mut banks = [0i32; 8];
        let full_1k = rambo && self.select & 0x20 != 0;
        if self.v == Variant::Namco3446 {
            // 2 KiB banks from R2-R5 across the whole pattern space.
            for i in 0..4 {
                let k = r[2 + i] as i32 * 2;
                banks[i * 2] = k;
                banks[i * 2 + 1] = k + 1;
            }
        } else {
            if full_1k {
                banks[lo] = r[0] as i32;
                banks[lo + 1] = r[8] as i32;
                banks[lo + 2] = r[1] as i32;
                banks[lo + 3] = r[9] as i32;
            } else {
                banks[lo] = (r[0] & 0xFE) as i32;
                banks[lo + 1] = (r[0] | 1) as i32;
                banks[lo + 2] = (r[1] & 0xFE) as i32;
                banks[lo + 3] = (r[1] | 1) as i32;
            }
            for i in 0..4 {
                banks[hi + i] = r[2 + i] as i32;
            }
            if matches!(self.v, Variant::Namco3433 | Variant::Namco3453) {
                for (i, bk) in banks.iter_mut().enumerate() {
                    *bk = if i < 4 { *bk & 0x3F } else { *bk | 0x40 };
                }
            }
            if namco && !matches!(self.v, Variant::Namco3433 | Variant::Namco3453) {
                for bk in banks.iter_mut() {
                    *bk &= 0x3F;
                }
            }
        }
        for (slot, &bank) in banks.iter().enumerate() {
            if self.v == Variant::Tqrom && bank & 0x40 != 0 {
                self.chr_ram_slot[slot] = true;
                b.chr_map[slot] = (bank as usize & 7) * 0x400;
            } else {
                if self.v == Variant::Tqrom {
                    self.chr_ram_slot[slot] = false;
                }
                b.set_chr(slot, 1, bank);
            }
        }
        if b.mirroring != Mirroring::FourScreen {
            match self.v {
                Variant::Namco108 | Variant::Namco3446 | Variant::Namco3433 | Variant::Namco3425 | Variant::TxSrom
                | Variant::Rambo1Nt => {}
                Variant::Namco3453 => {
                    b.mirroring = if self.single & 0x40 != 0 { Mirroring::SingleB } else { Mirroring::SingleA };
                }
                _ => b.mirroring = if self.mirror & 1 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical },
            }
        }
    }

    /// Nametable page for boards that wire CIRAM A10 to a CHR bank bit.
    fn nt_page(&self, addr: u16) -> Option<usize> {
        let t = ((addr >> 10) & 3) as usize;
        match self.v {
            Variant::TxSrom | Variant::Rambo1Nt => {
                let inv = self.select & 0x80 != 0;
                let bank = if inv { self.r[2 + t] } else { self.r[t >> 1] };
                Some(((bank >> 7) & 1) as usize)
            }
            Variant::Namco3425 => Some(((self.r[t >> 1] >> 5) & 1) as usize),
            _ => None,
        }
    }

    fn clock_counter(&mut self) {
        let before = self.irq_counter;
        let reloaded = self.irq_reload;
        if self.irq_counter == 0 || self.irq_reload {
            self.irq_counter = self.irq_latch;
            if self.rambo() && reloaded && self.irq_latch != 0 {
                self.irq_counter = self.irq_latch.wrapping_add(1);
            }
        } else {
            self.irq_counter -= 1;
        }
        self.irq_reload = false;
        let fire = if self.old_irq { self.irq_counter == 0 && (before != 0 || reloaded) } else { self.irq_counter == 0 };
        if fire && self.irq_enabled {
            if self.rambo() {
                self.irq_delay = 4;
            } else {
                self.irq_line = true;
            }
        }
    }
}

impl Mapper for Mmc3 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x7000..=0x7FFF if self.v == Variant::Mmc6 => {
                // Two 512-byte halves, each with its own read enable.
                let half = (addr >> 9) & 1;
                let p = self.ram_protect;
                let readable = if half == 0 { p & 0x20 != 0 } else { p & 0x80 != 0 };
                if self.select & 0x20 == 0 || (p & 0xA0) == 0 {
                    return None;
                }
                readable.then(|| self.mmc6_ram[addr as usize & 0x3FF]).or(Some(0))
            }
            0x6000..=0x7FFF if self.v != Variant::Mmc6 && !self.namco() => {
                if self.ram_protect & 0x80 == 0 && !self.rambo() {
                    return None;
                }
                self.b.read_wram(addr)
            }
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x6000..=0x7FFF => {
                if self.v == Variant::Mmc6 {
                    if addr >= 0x7000 && self.select & 0x20 != 0 {
                        let half = (addr >> 9) & 1;
                        let w = if half == 0 { self.ram_protect & 0x30 == 0x30 } else { self.ram_protect & 0xC0 == 0xC0 };
                        if w {
                            self.mmc6_ram[addr as usize & 0x3FF] = v;
                        }
                    }
                } else if !self.namco() && (self.rambo() || self.ram_protect & 0xC0 == 0x80) {
                    self.b.write_wram(addr, v);
                }
            }
            0x8000..=0xFFFF => {
                if self.namco() {
                    if addr >= 0xA000 {
                        return;
                    }
                    if addr & 1 == 0 {
                        self.select = v & 7;
                        self.single = v;
                    } else {
                        let i = (self.select & 7) as usize;
                        self.r[i] = v;
                    }
                    if self.v == Variant::Namco3453 {
                        self.single = v;
                    }
                    self.apply();
                    return;
                }
                match (addr & 0xE001, self.rambo()) {
                    (0x8000, _) => self.select = v,
                    (0x8001, rambo) => {
                        let i = (self.select & if rambo { 0x0F } else { 7 }) as usize;
                        self.r[i] = v;
                    }
                    (0xA000, _) => self.mirror = v,
                    (0xA001, _) => self.ram_protect = v,
                    (0xC000, _) => self.irq_latch = v,
                    (0xC001, rambo) => {
                        if rambo {
                            self.cycle_mode = v & 1 != 0;
                            self.prescaler = 0;
                        }
                        self.irq_counter = 0;
                        self.irq_reload = true;
                    }
                    (0xE000, _) => {
                        self.irq_enabled = false;
                        self.irq_line = false;
                        self.irq_delay = 0;
                    }
                    _ => self.irq_enabled = true,
                }
                self.apply();
            }
            _ => {}
        }
    }

    fn ppu_addr(&mut self, addr: u16) {
        let a12 = addr & 0x1000 != 0;
        if a12 && !self.a12 {
            // The counter only sees a rising edge after A12 has been
            // low for more than three M2 cycles: the ~9-dot gap between
            // a line's last background prefetch and the next line's
            // first pattern fetch (BG at $1000) must not count.
            if self.a12_low > 3 && !(self.rambo() && self.cycle_mode) && !self.namco() {
                self.clock_counter();
            }
        }
        if a12 {
            self.a12_low = 0;
        }
        self.a12 = a12;
    }

    fn cpu_clock(&mut self) {
        if !self.a12 {
            self.a12_low = self.a12_low.saturating_add(1);
        }
        if self.rambo() {
            if self.cycle_mode {
                self.prescaler = self.prescaler.wrapping_add(1);
                if self.prescaler & 3 == 0 {
                    self.clock_counter();
                }
            }
            if self.irq_delay > 0 {
                self.irq_delay -= 1;
                if self.irq_delay == 0 {
                    self.irq_line = true;
                }
            }
        }
    }

    fn irq(&self) -> bool {
        self.irq_line
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        if addr < 0x2000 {
            let slot = (addr >> 10) as usize;
            if self.v == Variant::Tqrom && self.chr_ram_slot[slot] {
                return self.chr_ram[self.b.chr_map[slot] + (addr as usize & 0x3FF)];
            }
            return self.b.read_chr(addr);
        }
        if let Some(p) = self.nt_page(addr) {
            return ciram[p * 0x400 + (addr as usize & 0x3FF)];
        }
        self.b.read_nt(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        if addr < 0x2000 {
            let slot = (addr >> 10) as usize;
            if self.v == Variant::Tqrom && self.chr_ram_slot[slot] {
                self.chr_ram[self.b.chr_map[slot] + (addr as usize & 0x3FF)] = v;
                return;
            }
            self.b.write_chr(addr, v);
            return;
        }
        if let Some(p) = self.nt_page(addr) {
            ciram[p * 0x400 + (addr as usize & 0x3FF)] = v;
            return;
        }
        self.b.write_nt(addr, v, ciram);
    }

    fn battery(&self) -> Option<Vec<u8>> {
        if self.v == Variant::Mmc6 {
            return self.b.battery.then(|| self.mmc6_ram.clone());
        }
        self.b.battery()
    }

    fn set_battery(&mut self, data: &[u8]) {
        if self.v == Variant::Mmc6 {
            let n = data.len().min(self.mmc6_ram.len());
            self.mmc6_ram[..n].copy_from_slice(&data[..n]);
        } else {
            self.b.set_battery(data);
        }
    }

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.u8(self.select);
        w.bytes(&self.r);
        for v in [self.mirror, self.ram_protect, self.irq_latch, self.irq_counter, self.prescaler, self.irq_delay, self.single] {
            w.u8(v);
        }
        for f in [self.irq_reload, self.irq_enabled, self.irq_line, self.a12, self.cycle_mode] {
            w.bool(f);
        }
        w.u32(self.a12_low);
        w.bytes(&self.chr_ram);
        w.bytes(&self.mmc6_ram);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.select = r.u8()?;
        r.bytes_into(&mut self.r)?;
        self.mirror = r.u8()?;
        self.ram_protect = r.u8()?;
        self.irq_latch = r.u8()?;
        self.irq_counter = r.u8()?;
        self.prescaler = r.u8()?;
        self.irq_delay = r.u8()?;
        self.single = r.u8()?;
        self.irq_reload = r.bool()?;
        self.irq_enabled = r.bool()?;
        self.irq_line = r.bool()?;
        self.a12 = r.bool()?;
        self.cycle_mode = r.bool()?;
        self.a12_low = r.u32()?;
        r.bytes_into(&mut self.chr_ram)?;
        r.bytes_into(&mut self.mmc6_ram)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "{:?} select {:02X} R {:02X?} irq latch {} counter {} en {} line {}",
            self.v, self.select, &self.r[..8], self.irq_latch, self.irq_counter, self.irq_enabled, self.irq_line
        )
    }
}
