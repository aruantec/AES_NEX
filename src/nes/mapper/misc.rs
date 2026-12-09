//! Assorted ASIC boards: Bandai FCG / LZ93D50 (16, 153, 159), Jaleco
//! SS88006 (18), Irem G-101 (32), H3001 (65) and the Napoleon Senki
//! board (77), Taito TC0190 / TC0690 (33, 48), X1-005 (80, 207) and
//! X1-017 (82), plus the small boards 57, 91 and 189.

use super::{Board, Fetch, Mapper, board_common};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

pub fn create(id: u16, c: &Cart) -> Option<Box<dyn Mapper>> {
    let m: Box<dyn Mapper> = match id {
        16 | 153 | 159 => Box::new(Fcg::new(c)),
        18 => Box::new(Ss88006::new(c)),
        32 => Box::new(G101::new(c)),
        65 => Box::new(H3001::new(c)),
        77 => Box::new(Irem77::new(c)),
        33 | 48 => Box::new(Taito::new(c)),
        80 | 207 => Box::new(X1005::new(c)),
        82 => Box::new(X1017::new(c)),
        91 => Box::new(Jy91::new(c)),
        189 => Box::new(Mapper189::new(c)),
        57 => Box::new(Mapper57::new(c)),
        _ => return None,
    };
    Some(m)
}

/// 0 = A10 (vertical mirroring), 1 = A11 (horizontal), then one-screen.
fn mirror_va(v: u8) -> Mirroring {
    match v & 3 {
        0 => Mirroring::Vertical,
        1 => Mirroring::Horizontal,
        2 => Mirroring::SingleA,
        _ => Mirroring::SingleB,
    }
}

/// Plain CPU-side reads shared by most boards here.
fn prg_or_wram(b: &Board, addr: u16) -> Option<u8> {
    match addr {
        0x8000..=0xFFFF => Some(b.read_prg(addr)),
        0x6000..=0x7FFF => b.read_wram(addr),
        _ => None,
    }
}

// ------------------------------------------------------------ A12 counter

/// MMC3-style scanline counter: clocked by PPU A12 rising edges that
/// follow at least three M2 cycles of A12 low. `delay` holds /IRQ back
/// a few CPU cycles after the counter hits zero (TC0690 fires late).
#[derive(Default)]
struct A12Counter {
    latch: u8,
    counter: u8,
    reload: bool,
    enabled: bool,
    line: bool,
    a12: bool,
    low: u32,
    delay: u8,
    pending: u8,
}

impl A12Counter {
    fn ppu_addr(&mut self, addr: u16) {
        let high = addr & 0x1000 != 0;
        if high && !self.a12 && self.low >= 3 {
            self.clock();
        }
        if high {
            self.low = 0;
        }
        self.a12 = high;
    }

    fn cpu_clock(&mut self) {
        if !self.a12 {
            self.low = self.low.saturating_add(1);
        }
        if self.pending > 0 {
            self.pending -= 1;
            if self.pending == 0 {
                self.line = true;
            }
        }
    }

    fn clock(&mut self) {
        if self.counter == 0 || self.reload {
            self.counter = self.latch;
            self.reload = false;
        } else {
            self.counter -= 1;
        }
        if self.counter == 0 && self.enabled {
            if self.delay == 0 {
                self.line = true;
            } else {
                self.pending = self.delay;
            }
        }
    }

    fn disable(&mut self) {
        self.enabled = false;
        self.line = false;
        self.pending = 0;
    }

    fn save(&self, w: &mut Writer) {
        for v in [self.latch, self.counter, self.pending] {
            w.u8(v);
        }
        for f in [self.reload, self.enabled, self.line, self.a12] {
            w.bool(f);
        }
        w.u32(self.low);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.latch = r.u8()?;
        self.counter = r.u8()?;
        self.pending = r.u8()?;
        self.reload = r.bool()?;
        self.enabled = r.bool()?;
        self.line = r.bool()?;
        self.a12 = r.bool()?;
        self.low = r.u32()?;
        Ok(())
    }
}

// ------------------------------------------------------------ I2C EEPROM

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Idle,
    /// 24C02: device select byte (1010 xxx R/W).
    Device,
    /// Word address (X24C01: 7-bit address + R/W in one byte).
    Address,
    Write,
    Read,
}

/// Serial EEPROM on SCL/SDA. 24C02: 256 bytes, device byte then word
/// address, MSB first. X24C01: 128 bytes, the first byte after start
/// carries the address and R/W, bits LSB first. Bits are sampled on
/// SCL rising, the chip drives SDA after SCL falls; start / stop are
/// SDA edges while SCL is high.
struct Eeprom {
    mem: Vec<u8>,
    x24c01: bool,
    phase: Phase,
    next: Phase,
    scl: bool,
    sda: bool,
    out: bool,
    /// SCL rises in the current byte frame: 8 data + 1 acknowledge.
    bits: u8,
    shift: u8,
    addr: u8,
    master_ack: bool,
}

impl Eeprom {
    fn new(x24c01: bool) -> Self {
        Self {
            mem: vec![0xFF; if x24c01 { 128 } else { 256 }],
            x24c01,
            phase: Phase::Idle,
            next: Phase::Idle,
            scl: false,
            sda: false,
            out: true,
            bits: 0,
            shift: 0,
            addr: 0,
            master_ack: false,
        }
    }

    fn mask(&self) -> u8 {
        (self.mem.len() - 1) as u8
    }

    fn bit(&self, k: u8) -> bool {
        let s = if self.x24c01 { k } else { 7 - k };
        (self.shift >> s) & 1 != 0
    }

    fn set(&mut self, scl: bool, sda: bool) {
        if self.scl && scl && sda != self.sda {
            if sda {
                // Stop.
                self.phase = Phase::Idle;
            } else {
                // (Repeated) start.
                self.phase = if self.x24c01 {
                    Phase::Address
                } else {
                    Phase::Device
                };
            }
            self.bits = 0;
            self.out = true;
        } else if !self.scl && scl {
            self.sda = sda;
            self.rise();
        } else if self.scl && !scl {
            self.sda = sda;
            self.fall();
        }
        self.scl = scl;
        self.sda = sda;
    }

    fn rise(&mut self) {
        match self.phase {
            Phase::Idle => {}
            Phase::Read => {
                self.bits = (self.bits + 1).min(9);
                if self.bits == 9 {
                    self.master_ack = !self.sda;
                }
            }
            _ => {
                if self.bits < 8 {
                    let b = self.sda as u8;
                    self.shift = if self.x24c01 {
                        (self.shift >> 1) | b << 7
                    } else {
                        (self.shift << 1) | b
                    };
                }
                self.bits = (self.bits + 1).min(9);
            }
        }
    }

    fn fall(&mut self) {
        match self.phase {
            Phase::Idle => {}
            Phase::Read => {
                if self.bits < 8 {
                    self.out = self.bit(self.bits);
                } else if self.bits == 8 {
                    self.out = true;
                } else if self.master_ack {
                    self.addr = self.addr.wrapping_add(1) & self.mask();
                    self.begin_read();
                } else {
                    self.phase = Phase::Idle;
                    self.out = true;
                    self.bits = 0;
                }
            }
            _ => {
                if self.bits == 8 {
                    let ack = self.take_byte();
                    self.out = !ack;
                } else if self.bits == 9 {
                    self.out = true;
                    self.bits = 0;
                    self.phase = self.next;
                    if self.phase == Phase::Read {
                        self.begin_read();
                    }
                }
            }
        }
    }

    fn begin_read(&mut self) {
        self.shift = self.mem[(self.addr & self.mask()) as usize];
        self.bits = 0;
        self.out = self.bit(0);
    }

    /// A received byte; returns whether the chip acknowledges it.
    fn take_byte(&mut self) -> bool {
        let v = self.shift;
        match (self.phase, self.x24c01) {
            (Phase::Device, _) => {
                if v & 0xF0 != 0xA0 {
                    self.next = Phase::Idle;
                    return false;
                }
                self.next = if v & 1 != 0 {
                    Phase::Read
                } else {
                    Phase::Address
                };
            }
            (Phase::Address, false) => {
                self.addr = v;
                self.next = Phase::Write;
            }
            (Phase::Address, true) => {
                self.addr = v & 0x7F;
                self.next = if v & 0x80 != 0 {
                    Phase::Read
                } else {
                    Phase::Write
                };
            }
            (Phase::Write, _) => {
                let i = (self.addr & self.mask()) as usize;
                self.mem[i] = v;
                // Page writes wrap inside the page (4 / 8 bytes).
                let page = if self.x24c01 { 3 } else { 7 };
                self.addr = (self.addr & !page) | (self.addr.wrapping_add(1) & page);
                self.next = Phase::Write;
            }
            _ => return false,
        }
        true
    }

    fn phase_code(p: Phase) -> u8 {
        match p {
            Phase::Idle => 0,
            Phase::Device => 1,
            Phase::Address => 2,
            Phase::Write => 3,
            Phase::Read => 4,
        }
    }

    fn phase_from(v: u8) -> Phase {
        match v {
            1 => Phase::Device,
            2 => Phase::Address,
            3 => Phase::Write,
            4 => Phase::Read,
            _ => Phase::Idle,
        }
    }

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.mem);
        w.u8(Self::phase_code(self.phase));
        w.u8(Self::phase_code(self.next));
        for f in [self.scl, self.sda, self.out, self.master_ack] {
            w.bool(f);
        }
        for v in [self.bits, self.shift, self.addr] {
            w.u8(v);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.mem)?;
        self.phase = Self::phase_from(r.u8()?);
        self.next = Self::phase_from(r.u8()?);
        self.scl = r.bool()?;
        self.sda = r.bool()?;
        self.out = r.bool()?;
        self.master_ack = r.bool()?;
        self.bits = r.u8()?.min(9);
        self.shift = r.u8()?;
        self.addr = r.u8()?;
        Ok(())
    }
}

// ------------------------------------------------------------ Bandai FCG

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FcgKind {
    /// FCG-1/2: registers at $6000, counter written directly.
    Fcg,
    /// LZ93D50: registers at $8000, counter loaded from a latch.
    Lz93d50,
    /// Plain iNES 16: decode both ranges; writes set latch and counter.
    Either,
    /// Mapper 153: LZ93D50 + 8 KiB WRAM + 512 KiB PRG outer bank.
    Wram,
}

pub struct Fcg {
    b: Board,
    kind: FcgKind,
    chr: [u8; 8],
    prg: u8,
    outer: u8,
    mirror: u8,
    counting: bool,
    counter: u16,
    latch: u16,
    irq: bool,
    eeprom: Option<Eeprom>,
}

impl Fcg {
    fn new(c: &Cart) -> Self {
        let kind = match (c.mapper, c.submapper) {
            (153, _) => FcgKind::Wram,
            (159, _) | (16, 5) | (16, 1) => FcgKind::Lz93d50,
            (16, 4) => FcgKind::Fcg,
            _ => FcgKind::Either,
        };
        // EEPROM size: from the NES 2.0 NVRAM size when given.
        let eeprom = match (c.mapper, c.submapper) {
            (153, _) | (16, 4) => None,
            (159, _) | (16, 1) => Some(Eeprom::new(true)),
            _ if c.nes2 => match c.prg_ram {
                128 => Some(Eeprom::new(true)),
                256 => Some(Eeprom::new(false)),
                _ => None,
            },
            _ => c.battery.then(|| Eeprom::new(false)),
        };
        let mut m = Self {
            b: Board::new(c),
            kind,
            chr: [0; 8],
            prg: 0,
            outer: 0,
            mirror: if c.mirroring == Mirroring::Horizontal {
                1
            } else {
                0
            },
            counting: false,
            counter: 0,
            latch: 0,
            irq: false,
            eeprom,
        };
        if kind == FcgKind::Wram {
            m.b.wram_on = false;
        }
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        let base = self.outer as i32 * 16;
        b.set_prg(0, 16, base | (self.prg & 0x0F) as i32);
        b.set_prg(2, 16, base | 0x0F);
        if self.kind != FcgKind::Wram {
            for i in 0..8 {
                b.set_chr(i, 1, self.chr[i] as i32);
            }
        }
        b.mirroring = mirror_va(self.mirror);
    }

    fn reg(&mut self, r: u16, v: u8) {
        let latched = self.kind != FcgKind::Fcg;
        let direct = matches!(self.kind, FcgKind::Fcg | FcgKind::Either);
        match r {
            0..=7 => {
                self.chr[r as usize] = v;
                if self.kind == FcgKind::Wram && r < 4 {
                    self.outer = v & 1;
                }
            }
            8 => self.prg = v,
            9 => self.mirror = v,
            0x0A => {
                self.counting = v & 1 != 0;
                self.irq = false;
                if latched {
                    self.counter = self.latch;
                }
                if self.counting && self.counter == 0 {
                    self.irq = true;
                }
            }
            0x0B | 0x0C => {
                let shift = if r == 0x0B { 0 } else { 8 };
                let set = |x: u16| (x & !(0xFF << shift)) | (v as u16) << shift;
                if latched {
                    self.latch = set(self.latch);
                }
                if direct {
                    self.counter = set(self.counter);
                }
            }
            0x0D => {
                if self.kind == FcgKind::Wram {
                    self.b.wram_on = v & 0x20 != 0;
                } else if let Some(e) = self.eeprom.as_mut() {
                    e.set(v & 0x20 != 0, v & 0x40 != 0);
                }
            }
            _ => {}
        }
        self.apply();
    }
}

impl Mapper for Fcg {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF if self.kind == FcgKind::Wram => self.b.read_wram(addr),
            // EEPROM data on D4; the rest is open bus.
            0x6000..=0x7FFF => self.eeprom.as_ref().map(|e| (e.out as u8) << 4),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x6000..=0x7FFF => match self.kind {
                FcgKind::Fcg | FcgKind::Either => self.reg(addr & 0x0F, v),
                FcgKind::Wram => self.b.write_wram(addr, v),
                FcgKind::Lz93d50 => {}
            },
            0x8000..=0xFFFF if self.kind != FcgKind::Fcg => self.reg(addr & 0x0F, v),
            _ => {}
        }
    }

    fn cpu_clock(&mut self) {
        if self.counting {
            self.counter = self.counter.wrapping_sub(1);
            if self.counter == 0 {
                self.irq = true;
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

    fn battery(&self) -> Option<Vec<u8>> {
        match (&self.eeprom, self.kind) {
            (Some(e), _) => Some(e.mem.clone()),
            (None, FcgKind::Wram) => self.b.battery(),
            _ => None,
        }
    }

    fn set_battery(&mut self, data: &[u8]) {
        match self.eeprom.as_mut() {
            Some(e) => {
                let n = data.len().min(e.mem.len());
                e.mem[..n].copy_from_slice(&data[..n]);
            }
            None => self.b.set_battery(data),
        }
    }

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.chr);
        for v in [self.prg, self.outer, self.mirror] {
            w.u8(v);
        }
        w.bool(self.counting);
        w.u16(self.counter);
        w.u16(self.latch);
        w.bool(self.irq);
        if let Some(e) = &self.eeprom {
            e.save(w);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.chr)?;
        self.prg = r.u8()?;
        self.outer = r.u8()? & 1;
        self.mirror = r.u8()?;
        self.counting = r.bool()?;
        self.counter = r.u16()?;
        self.latch = r.u16()?;
        self.irq = r.bool()?;
        if let Some(e) = self.eeprom.as_mut() {
            e.load(r)?;
        }
        let wram_on = self.b.wram_on;
        self.apply();
        self.b.wram_on = wram_on;
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Bandai {:?} prg {:02X}/{} chr {:02X?} irq {:04X} latch {:04X} on {} line {} eeprom {}",
            self.kind,
            self.prg,
            self.outer,
            self.chr,
            self.counter,
            self.latch,
            self.counting,
            self.irq,
            self.eeprom.as_ref().map_or(0, |e| e.mem.len())
        )
    }
}

// ------------------------------------------------------------ Jaleco SS88006

/// Jaleco SS88006: every bank register is written as two nibbles; the
/// IRQ counter can be 4, 8, 12 or 16 bits wide.
pub struct Ss88006 {
    b: Board,
    prg: [u8; 3],
    chr: [u8; 8],
    reload: u16,
    counter: u16,
    ctrl: u8,
    mirror: u8,
    ram_ctrl: u8,
    irq: bool,
}

impl Ss88006 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            prg: [0, 1, 0xFE],
            chr: [0; 8],
            reload: 0,
            counter: 0,
            ctrl: 0,
            mirror: if c.mirroring == Mirroring::Vertical {
                1
            } else {
                0
            },
            ram_ctrl: 3,
            irq: false,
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
        for i in 0..8 {
            b.set_chr(i, 1, self.chr[i] as i32);
        }
        b.mirroring = match self.mirror & 3 {
            0 => Mirroring::Horizontal,
            1 => Mirroring::Vertical,
            2 => Mirroring::SingleA,
            _ => Mirroring::SingleB,
        };
        b.wram_on = self.ram_ctrl & 1 != 0;
        b.wram_writable = self.ram_ctrl & 2 != 0;
    }

    /// Active counter bits: bit 3 = 4-bit, else bit 2 = 8-bit, else
    /// bit 1 = 12-bit, else 16-bit.
    fn mask(&self) -> u16 {
        if self.ctrl & 8 != 0 {
            0x000F
        } else if self.ctrl & 4 != 0 {
            0x00FF
        } else if self.ctrl & 2 != 0 {
            0x0FFF
        } else {
            0xFFFF
        }
    }
}

fn set_nibble(reg: &mut u8, high: bool, v: u8) {
    *reg = if high {
        (*reg & 0x0F) | (v & 0x0F) << 4
    } else {
        (*reg & 0xF0) | (v & 0x0F)
    };
}

impl Mapper for Ss88006 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        prg_or_wram(&self.b, addr)
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if addr < 0x8000 {
            if addr >= 0x6000 {
                self.b.write_wram(addr, v);
            }
            return;
        }
        let a = addr & 0xF003;
        let high = a & 1 != 0;
        match a {
            0x8000..=0x8003 => set_nibble(&mut self.prg[((a >> 1) & 1) as usize], high, v),
            0x9000 | 0x9001 => set_nibble(&mut self.prg[2], high, v),
            0x9002 => self.ram_ctrl = v,
            0xA000..=0xD003 => {
                let i = (((a >> 12) - 0xA) * 2 + ((a >> 1) & 1)) as usize;
                set_nibble(&mut self.chr[i], high, v);
            }
            0xE000..=0xE003 => {
                let s = (a & 3) * 4;
                self.reload = (self.reload & !(0xF << s)) | ((v & 0x0F) as u16) << s;
            }
            0xF000 => {
                self.counter = self.reload;
                self.irq = false;
            }
            0xF001 => {
                self.ctrl = v;
                self.irq = false;
            }
            0xF002 => self.mirror = v,
            // 0xF003: the uPD7756 speech chip — not emulated.
            _ => {}
        }
        self.apply();
    }

    fn cpu_clock(&mut self) {
        if self.ctrl & 1 == 0 {
            return;
        }
        // Only the active low bits count; the rest keep their value.
        let mask = self.mask();
        let low = self.counter & mask;
        if low == 0 {
            self.irq = true;
        }
        self.counter = (self.counter & !mask) | (low.wrapping_sub(1) & mask);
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
        w.bytes(&self.prg);
        w.bytes(&self.chr);
        w.u16(self.reload);
        w.u16(self.counter);
        for v in [self.ctrl, self.mirror, self.ram_ctrl] {
            w.u8(v);
        }
        w.bool(self.irq);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.prg)?;
        r.bytes_into(&mut self.chr)?;
        self.reload = r.u16()?;
        self.counter = r.u16()?;
        self.ctrl = r.u8()?;
        self.mirror = r.u8()?;
        self.ram_ctrl = r.u8()?;
        self.irq = r.bool()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "SS88006 prg {:02X?} chr {:02X?} irq {:04X}/{:04X} ctrl {:X} line {}",
            self.prg, self.chr, self.counter, self.reload, self.ctrl, self.irq
        )
    }
}

// ------------------------------------------------------------ Irem G-101

/// Irem G-101: two switchable 8 KiB PRG banks with a swappable layout,
/// eight 1 KiB CHR banks. Submapper 1 (Major League) is one-screen.
pub struct G101 {
    b: Board,
    prg: [u8; 2],
    ctl: u8,
    chr: [u8; 8],
    one_screen: bool,
}

impl G101 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            prg: [0, 1],
            ctl: if c.mirroring == Mirroring::Horizontal {
                1
            } else {
                0
            },
            chr: [0; 8],
            one_screen: c.submapper == 1,
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        if self.ctl & 2 != 0 {
            b.set_prg(0, 8, -2);
            b.set_prg(2, 8, self.prg[0] as i32);
        } else {
            b.set_prg(0, 8, self.prg[0] as i32);
            b.set_prg(2, 8, -2);
        }
        b.set_prg(1, 8, self.prg[1] as i32);
        b.set_prg(3, 8, -1);
        for i in 0..8 {
            b.set_chr(i, 1, self.chr[i] as i32);
        }
        b.mirroring = if self.one_screen {
            Mirroring::SingleA
        } else if self.ctl & 1 != 0 {
            Mirroring::Horizontal
        } else {
            Mirroring::Vertical
        };
    }
}

impl Mapper for G101 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        prg_or_wram(&self.b, addr)
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr & 0xF000 {
            0x6000 | 0x7000 => self.b.write_wram(addr, v),
            0x8000 => self.prg[0] = v & 0x1F,
            0x9000 => self.ctl = v,
            0xA000 => self.prg[1] = v & 0x1F,
            0xB000 => self.chr[(addr & 7) as usize] = v,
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
        w.u8(self.ctl);
        w.bytes(&self.chr);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.prg)?;
        self.ctl = r.u8()?;
        r.bytes_into(&mut self.chr)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Irem G-101 prg {:02X?} ctl {:02X} chr {:02X?}",
            self.prg, self.ctl, self.chr
        )
    }
}

// ------------------------------------------------------------ Irem H3001

/// Irem H3001: G-101-like banking plus a 16-bit CPU-cycle down counter
/// that stops at zero.
pub struct H3001 {
    b: Board,
    prg: [u8; 2],
    layout: u8,
    mirror: u8,
    chr: [u8; 8],
    reload: u16,
    counter: u16,
    enabled: bool,
    irq: bool,
}

impl H3001 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            prg: [0, 1],
            layout: 0,
            mirror: if c.mirroring == Mirroring::Horizontal {
                0x80
            } else {
                0
            },
            chr: [0; 8],
            reload: 0,
            counter: 0,
            enabled: false,
            irq: false,
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        // $9000 bit 7 swaps the $8000 / $C000 windows.
        let (lo, hi) = if self.layout & 0x80 != 0 {
            (2, 0)
        } else {
            (0, 2)
        };
        b.set_prg(lo, 8, self.prg[0] as i32);
        b.set_prg(hi, 8, -2);
        b.set_prg(1, 8, self.prg[1] as i32);
        b.set_prg(3, 8, -1);
        for i in 0..8 {
            b.set_chr(i, 1, self.chr[i] as i32);
        }
        b.mirroring = match self.mirror >> 6 {
            0 => Mirroring::Vertical,
            2 => Mirroring::Horizontal,
            _ => Mirroring::SingleA,
        };
    }
}

impl Mapper for H3001 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        prg_or_wram(&self.b, addr)
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x6000..=0x7FFF => {
                self.b.write_wram(addr, v);
                return;
            }
            0x8000..=0x8FFF => self.prg[0] = v,
            0xA000..=0xAFFF => self.prg[1] = v,
            0xB000..=0xBFFF => self.chr[(addr & 7) as usize] = v,
            0x9000..=0x9FFF => match addr & 7 {
                0 => self.layout = v,
                1 => self.mirror = v,
                3 => {
                    self.enabled = v & 0x80 != 0;
                    self.irq = false;
                }
                4 => {
                    self.counter = self.reload;
                    self.irq = false;
                }
                5 => self.reload = (self.reload & 0x00FF) | (v as u16) << 8,
                6 => self.reload = (self.reload & 0xFF00) | v as u16,
                _ => {}
            },
            _ => return,
        }
        self.apply();
    }

    fn cpu_clock(&mut self) {
        if self.enabled && self.counter > 0 {
            self.counter -= 1;
            if self.counter == 0 {
                self.irq = true;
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
        w.bytes(&self.prg);
        w.u8(self.layout);
        w.u8(self.mirror);
        w.bytes(&self.chr);
        w.u16(self.reload);
        w.u16(self.counter);
        w.bool(self.enabled);
        w.bool(self.irq);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.prg)?;
        self.layout = r.u8()?;
        self.mirror = r.u8()?;
        r.bytes_into(&mut self.chr)?;
        self.reload = r.u16()?;
        self.counter = r.u16()?;
        self.enabled = r.bool()?;
        self.irq = r.bool()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Irem H3001 prg {:02X?} chr {:02X?} irq {:04X}/{:04X} en {} line {}",
            self.prg, self.chr, self.counter, self.reload, self.enabled, self.irq
        )
    }
}

// ------------------------------------------------------------ Irem 77

/// Napoleon Senki: 32 KiB PRG + a 2 KiB CHR-ROM window at PPU $0000;
/// 8 KiB of board RAM fills $0800-$27FF (CHR RAM, then two nametables)
/// and CIRAM provides the other two at $2800-$2FFF.
pub struct Irem77 {
    b: Board,
    reg: u8,
    vram: Vec<u8>,
}

impl Irem77 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            reg: 0,
            vram: vec![0; 0x2000],
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        self.b.set_prg(0, 32, (self.reg & 0x0F) as i32);
        self.b.set_chr(0, 2, (self.reg >> 4) as i32);
        self.b.mirroring = Mirroring::FourScreen;
    }
}

impl Mapper for Irem77 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        (addr >= 0x8000).then(|| self.b.read_prg(addr))
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if addr >= 0x8000 {
            // Bus conflicts: the ROM drives the bus too.
            self.reg = v & self.b.read_prg(addr);
            self.apply();
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        let a = if addr >= 0x3000 { addr - 0x1000 } else { addr };
        match a {
            0x0000..=0x07FF => self.b.read_chr(a),
            0x0800..=0x27FF => self.vram[a as usize - 0x800],
            _ => ciram[a as usize & 0x7FF],
        }
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        let a = if addr >= 0x3000 { addr - 0x1000 } else { addr };
        match a {
            0x0000..=0x07FF => {}
            0x0800..=0x27FF => self.vram[a as usize - 0x800] = v,
            _ => ciram[a as usize & 0x7FF] = v,
        }
    }

    fn battery(&self) -> Option<Vec<u8>> {
        None
    }

    fn set_battery(&mut self, _data: &[u8]) {}

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.u8(self.reg);
        w.bytes(&self.vram);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.reg = r.u8()?;
        r.bytes_into(&mut self.vram)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!("Irem 77 reg {:02X}", self.reg)
    }
}

// ------------------------------------------------------------ Taito TC0190 / TC0690

/// TC0190 (33) and TC0690 (48): two switchable 8 KiB PRG banks, 2 KiB +
/// 1 KiB CHR banks. The TC0690 moves mirroring to $E000 and adds an
/// MMC3-like scanline counter with an inverted latch and a late /IRQ.
pub struct Taito {
    b: Board,
    tc0690: bool,
    prg: [u8; 2],
    chr: [u8; 6],
    mirror: bool,
    irq: A12Counter,
}

impl Taito {
    fn new(c: &Cart) -> Self {
        let tc0690 = c.mapper == 48;
        let mut m = Self {
            b: Board::new(c),
            tc0690,
            prg: [0, 1],
            chr: [0; 6],
            mirror: c.mirroring == Mirroring::Horizontal,
            irq: A12Counter {
                delay: if tc0690 { 4 } else { 0 },
                ..Default::default()
            },
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        b.set_prg(0, 8, self.prg[0] as i32);
        b.set_prg(1, 8, self.prg[1] as i32);
        b.set_prg(2, 8, -2);
        b.set_prg(3, 8, -1);
        b.set_chr(0, 2, self.chr[0] as i32);
        b.set_chr(2, 2, self.chr[1] as i32);
        for i in 0..4 {
            b.set_chr(4 + i, 1, self.chr[2 + i] as i32);
        }
        b.mirroring = if self.mirror {
            Mirroring::Horizontal
        } else {
            Mirroring::Vertical
        };
    }
}

impl Mapper for Taito {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        prg_or_wram(&self.b, addr)
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if addr < 0x8000 {
            if addr >= 0x6000 {
                self.b.write_wram(addr, v);
            }
            return;
        }
        match addr & 0xE003 {
            0x8000 => {
                self.prg[0] = v & 0x3F;
                if !self.tc0690 {
                    self.mirror = v & 0x40 != 0;
                }
            }
            0x8001 => self.prg[1] = v & 0x3F,
            0x8002 => self.chr[0] = v,
            0x8003 => self.chr[1] = v,
            a @ 0xA000..=0xA003 => self.chr[2 + (a & 3) as usize] = v,
            0xC000 if self.tc0690 => self.irq.latch = v ^ 0xFF,
            0xC001 if self.tc0690 => {
                self.irq.counter = 0;
                self.irq.reload = true;
            }
            0xC002 if self.tc0690 => self.irq.enabled = true,
            0xC003 if self.tc0690 => self.irq.disable(),
            0xE000 if self.tc0690 => self.mirror = v & 0x40 != 0,
            _ => return,
        }
        self.apply();
    }

    fn ppu_addr(&mut self, addr: u16) {
        if self.tc0690 {
            self.irq.ppu_addr(addr);
        }
    }

    fn cpu_clock(&mut self) {
        if self.tc0690 {
            self.irq.cpu_clock();
        }
    }

    fn irq(&self) -> bool {
        self.irq.line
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
        w.bool(self.mirror);
        self.irq.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.prg)?;
        r.bytes_into(&mut self.chr)?;
        self.mirror = r.bool()?;
        self.irq.load(r)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Taito {} prg {:02X?} chr {:02X?} irq latch {} counter {} en {} line {}",
            if self.tc0690 { "TC0690" } else { "TC0190" },
            self.prg,
            self.chr,
            self.irq.latch,
            self.irq.counter,
            self.irq.enabled,
            self.irq.line
        )
    }
}

// ------------------------------------------------------------ Taito X1-005

/// Taito X1-005: registers at $7EF0-$7EFF (A7 ignored, so also
/// $7E70), 128 bytes of internal RAM at $7F00 (mirrored once) unlocked
/// by $A3. Mapper 207 drives CIRAM A10 from the 2 KiB CHR bank bit 7.
pub struct X1005 {
    b: Board,
    alt_nt: bool,
    chr: [u8; 6],
    mirror: u8,
    ram_key: u8,
    prg: [u8; 3],
    ram: [u8; 128],
}

impl X1005 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            alt_nt: c.mapper == 207,
            chr: [0, 2, 4, 5, 6, 7],
            mirror: if c.mirroring == Mirroring::Vertical {
                1
            } else {
                0
            },
            ram_key: 0,
            prg: [0, 1, 0xFE],
            ram: [0; 128],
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
        let m = if self.alt_nt { 0x7F } else { 0xFF };
        b.set_chr(0, 2, ((self.chr[0] & m) >> 1) as i32);
        b.set_chr(2, 2, ((self.chr[1] & m) >> 1) as i32);
        for i in 0..4 {
            b.set_chr(4 + i, 1, self.chr[2 + i] as i32);
        }
        if !self.alt_nt {
            b.mirroring = if self.mirror & 1 != 0 {
                Mirroring::Vertical
            } else {
                Mirroring::Horizontal
            };
        }
    }

    fn ram_on(&self) -> bool {
        self.ram_key == 0xA3
    }

    /// Mapper 207: CIRAM page for a nametable.
    fn nt_page(&self, addr: u16) -> usize {
        let t = ((addr >> 10) & 3) as usize;
        (self.chr[t >> 1] >> 7) as usize
    }
}

impl Mapper for X1005 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x7F00..=0x7FFF if self.ram_on() => Some(self.ram[addr as usize & 0x7F]),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if (0x7F00..=0x7FFF).contains(&addr) {
            if self.ram_on() {
                self.ram[addr as usize & 0x7F] = v;
            }
            return;
        }
        if addr & 0xFF70 != 0x7E70 {
            return;
        }
        match addr & 0x0F {
            r @ 0..=5 => self.chr[r as usize] = v,
            6 => self.mirror = v,
            8 | 9 => self.ram_key = v,
            0x0A | 0x0B => self.prg[0] = v,
            0x0C | 0x0D => self.prg[1] = v,
            0x0E | 0x0F => self.prg[2] = v,
            _ => return,
        }
        self.apply();
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        if addr >= 0x2000 && self.alt_nt {
            return ciram[self.nt_page(addr) * 0x400 + (addr as usize & 0x3FF)];
        }
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        if addr >= 0x2000 && self.alt_nt {
            ciram[self.nt_page(addr) * 0x400 + (addr as usize & 0x3FF)] = v;
            return;
        }
        self.b.ppu_write(addr, v, ciram)
    }

    fn battery(&self) -> Option<Vec<u8>> {
        self.b.battery.then(|| self.ram.to_vec())
    }

    fn set_battery(&mut self, data: &[u8]) {
        let n = data.len().min(128);
        self.ram[..n].copy_from_slice(&data[..n]);
    }

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.chr);
        w.u8(self.mirror);
        w.u8(self.ram_key);
        w.bytes(&self.prg);
        w.bytes(&self.ram);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.chr)?;
        self.mirror = r.u8()?;
        self.ram_key = r.u8()?;
        r.bytes_into(&mut self.prg)?;
        r.bytes_into(&mut self.ram)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Taito X1-005{} prg {:02X?} chr {:02X?} ram {}",
            if self.alt_nt { " (207)" } else { "" },
            self.prg,
            self.chr,
            self.ram_on()
        )
    }
}

// ------------------------------------------------------------ Taito X1-017

/// Taito X1-017: 2 KiB + 1 KiB CHR banks with an A12 inversion bit,
/// three PRG banks (bits 2-5), and 5 KiB of RAM in three regions each
/// unlocked by its own key value.
pub struct X1017 {
    b: Board,
    chr: [u8; 6],
    ctrl: u8,
    keys: [u8; 3],
    prg: [u8; 3],
    ram: Vec<u8>,
}

/// (start, end, key) of the three RAM regions.
const X1017_RAM: [(u16, u16, u8); 3] = [
    (0x6000, 0x67FF, 0xCA),
    (0x6800, 0x6FFF, 0x69),
    (0x7000, 0x73FF, 0x84),
];

impl X1017 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            chr: [0, 2, 4, 5, 6, 7],
            ctrl: if c.mirroring == Mirroring::Vertical {
                1
            } else {
                0
            },
            keys: [0; 3],
            prg: [0, 4, 8],
            ram: vec![0; 0x1400],
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        for i in 0..3 {
            b.set_prg(i, 8, (self.prg[i] >> 2) as i32);
        }
        b.set_prg(3, 8, -1);
        let (two, one) = if self.ctrl & 2 != 0 { (4, 0) } else { (0, 4) };
        b.set_chr(two, 2, (self.chr[0] >> 1) as i32);
        b.set_chr(two + 2, 2, (self.chr[1] >> 1) as i32);
        for i in 0..4 {
            b.set_chr(one + i, 1, self.chr[2 + i] as i32);
        }
        b.mirroring = if self.ctrl & 1 != 0 {
            Mirroring::Vertical
        } else {
            Mirroring::Horizontal
        };
    }

    fn ram_index(&self, addr: u16) -> Option<usize> {
        X1017_RAM
            .iter()
            .zip(self.keys)
            .find(|((lo, hi, key), k)| (*lo..=*hi).contains(&addr) && *k == *key)
            .map(|_| (addr - 0x6000) as usize)
    }
}

impl Mapper for X1017 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            _ => self.ram_index(addr).map(|i| self.ram[i]),
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if let Some(i) = self.ram_index(addr) {
            self.ram[i] = v;
            return;
        }
        match addr {
            0x7EF0..=0x7EF5 => self.chr[(addr & 0x0F) as usize] = v,
            0x7EF6 => self.ctrl = v & 3,
            0x7EF7..=0x7EF9 => self.keys[(addr - 0x7EF7) as usize] = v,
            0x7EFA..=0x7EFC => self.prg[(addr - 0x7EFA) as usize] = v,
            // $7EFD-$7EFF: an IRQ counter no known game relies on.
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

    fn battery(&self) -> Option<Vec<u8>> {
        self.b.battery.then(|| self.ram.clone())
    }

    fn set_battery(&mut self, data: &[u8]) {
        let n = data.len().min(self.ram.len());
        self.ram[..n].copy_from_slice(&data[..n]);
    }

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.chr);
        w.u8(self.ctrl);
        w.bytes(&self.keys);
        w.bytes(&self.prg);
        w.bytes(&self.ram);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.chr)?;
        self.ctrl = r.u8()? & 3;
        r.bytes_into(&mut self.keys)?;
        r.bytes_into(&mut self.prg)?;
        r.bytes_into(&mut self.ram)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Taito X1-017 prg {:02X?} chr {:02X?} ctrl {:X} keys {:02X?}",
            self.prg, self.chr, self.ctrl, self.keys
        )
    }
}

// ------------------------------------------------------------ Mapper 91

/// J.Y.-style mapper 91: 2 KiB CHR and 8 KiB PRG registers at
/// $6000-$7FFF. Submapper 0 raises /IRQ after 64 unfiltered PPU A12
/// rises (8 scanlines); submapper 1 counts M2 down by 5 every fourth
/// cycle and adds a mirroring select.
pub struct Jy91 {
    b: Board,
    m2_counter: bool,
    chr: [u8; 4],
    prg: [u8; 2],
    enabled: bool,
    counter: u16,
    prescale: u8,
    a12: bool,
    irq: bool,
}

impl Jy91 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            m2_counter: c.submapper == 1,
            chr: [0; 4],
            prg: [0, 1],
            enabled: false,
            counter: 0,
            prescale: 0,
            a12: false,
            irq: false,
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        b.set_prg(0, 8, self.prg[0] as i32);
        b.set_prg(1, 8, self.prg[1] as i32);
        b.set_prg(2, 8, -2);
        b.set_prg(3, 8, -1);
        for i in 0..4 {
            b.set_chr(i * 2, 2, self.chr[i] as i32);
        }
    }
}

impl Mapper for Jy91 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        (addr >= 0x8000).then(|| self.b.read_prg(addr))
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if !(0x6000..=0x7FFF).contains(&addr) {
            return;
        }
        let a = addr & if self.m2_counter { 0xF007 } else { 0xF003 };
        let sub1 = self.m2_counter;
        match a {
            0x6000..=0x6003 => self.chr[(a & 3) as usize] = v,
            0x6004 if sub1 => self.b.mirroring = Mirroring::Horizontal,
            0x6005 if sub1 => self.b.mirroring = Mirroring::Vertical,
            0x6006 if sub1 => self.counter = (self.counter & 0xFF00) | v as u16,
            0x6007 if sub1 => self.counter = (self.counter & 0x00FF) | (v as u16) << 8,
            0x7000 | 0x7001 => self.prg[(a & 1) as usize] = v,
            0x7002 | 0x7006 if (a == 0x7006) == sub1 => {
                self.enabled = false;
                self.irq = false;
            }
            0x7003 | 0x7007 if (a == 0x7007) == sub1 => {
                self.enabled = true;
                if !sub1 {
                    self.counter = 0;
                }
                self.prescale = 0;
            }
            _ => return,
        }
        self.apply();
    }

    fn ppu_addr(&mut self, addr: u16) {
        let high = addr & 0x1000 != 0;
        if high && !self.a12 && self.enabled && !self.m2_counter {
            self.counter += 1;
            if self.counter >= 64 {
                self.irq = true;
                self.enabled = false;
            }
        }
        self.a12 = high;
    }

    fn cpu_clock(&mut self) {
        if !(self.m2_counter && self.enabled) {
            return;
        }
        self.prescale = (self.prescale + 1) & 3;
        if self.prescale == 0 {
            let (next, under) = self.counter.overflowing_sub(5);
            self.counter = next;
            if under {
                self.irq = true;
                self.enabled = false;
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

    fn battery(&self) -> Option<Vec<u8>> {
        None
    }

    fn set_battery(&mut self, _data: &[u8]) {}

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.chr);
        w.bytes(&self.prg);
        w.u16(self.counter);
        w.u8(self.prescale);
        for f in [self.enabled, self.a12, self.irq] {
            w.bool(f);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.chr)?;
        r.bytes_into(&mut self.prg)?;
        self.counter = r.u16()?;
        self.prescale = r.u8()? & 3;
        self.enabled = r.bool()?;
        self.a12 = r.bool()?;
        self.irq = r.bool()?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "mapper 91 prg {:02X?} chr {:02X?} irq {} en {} line {}",
            self.prg, self.chr, self.counter, self.enabled, self.irq
        )
    }
}

// ------------------------------------------------------------ Mapper 189

/// Mapper 189: an MMC3 whose PRG registers are ignored — a latch at
/// $4120-$7FFF selects a 32 KiB bank (both nibbles ORed). CHR,
/// mirroring and the scanline counter are the MMC3's.
pub struct Mapper189 {
    b: Board,
    select: u8,
    r: [u8; 8],
    mirror: u8,
    outer: u8,
    irq: A12Counter,
}

impl Mapper189 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            select: 0,
            r: [0, 2, 4, 5, 6, 7, 0, 1],
            mirror: if c.mirroring == Mirroring::Horizontal {
                1
            } else {
                0
            },
            outer: 0,
            irq: A12Counter::default(),
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let b = &mut self.b;
        b.set_prg(0, 32, ((self.outer | self.outer >> 4) & 0x0F) as i32);
        let r = self.r;
        let (lo, hi) = if self.select & 0x80 != 0 {
            (4, 0)
        } else {
            (0, 4)
        };
        b.set_chr(lo, 2, (r[0] >> 1) as i32);
        b.set_chr(lo + 2, 2, (r[1] >> 1) as i32);
        for i in 0..4 {
            b.set_chr(hi + i, 1, r[2 + i] as i32);
        }
        if b.mirroring != Mirroring::FourScreen {
            b.mirroring = if self.mirror & 1 != 0 {
                Mirroring::Horizontal
            } else {
                Mirroring::Vertical
            };
        }
    }
}

impl Mapper for Mapper189 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        (addr >= 0x8000).then(|| self.b.read_prg(addr))
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x4120..=0x7FFF => self.outer = v,
            0x8000..=0xFFFF => match addr & 0xE001 {
                0x8000 => self.select = v,
                0x8001 => self.r[(self.select & 7) as usize] = v,
                0xA000 => self.mirror = v,
                0xC000 => self.irq.latch = v,
                0xC001 => {
                    self.irq.counter = 0;
                    self.irq.reload = true;
                }
                0xE000 => self.irq.disable(),
                0xE001 => self.irq.enabled = true,
                _ => return,
            },
            _ => return,
        }
        self.apply();
    }

    fn ppu_addr(&mut self, addr: u16) {
        self.irq.ppu_addr(addr);
    }

    fn cpu_clock(&mut self) {
        self.irq.cpu_clock();
    }

    fn irq(&self) -> bool {
        self.irq.line
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn battery(&self) -> Option<Vec<u8>> {
        None
    }

    fn set_battery(&mut self, _data: &[u8]) {}

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.u8(self.select);
        w.bytes(&self.r);
        w.u8(self.mirror);
        w.u8(self.outer);
        self.irq.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        self.select = r.u8()?;
        r.bytes_into(&mut self.r)?;
        self.mirror = r.u8()?;
        self.outer = r.u8()?;
        self.irq.load(r)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "mapper 189 outer {:02X} select {:02X} R {:02X?} irq latch {} counter {} en {}",
            self.outer, self.select, self.r, self.irq.latch, self.irq.counter, self.irq.enabled
        )
    }
}

// ------------------------------------------------------------ Mapper 57

/// Mapper 57 multicarts: two registers picked by A11. CHR is either a
/// CNROM-style bank (bits from both) or NROM-style; PRG is 16 KiB
/// mirrored or 32 KiB.
pub struct Mapper57 {
    b: Board,
    regs: [u8; 2],
}

impl Mapper57 {
    fn new(c: &Cart) -> Self {
        let mut m = Self {
            b: Board::new(c),
            regs: [0; 2],
        };
        m.apply();
        m
    }

    fn apply(&mut self) {
        let [a, p] = self.regs;
        let low = if a & 0x80 != 0 { p & 3 } else { a & 3 };
        let chr = (a & 0x40) >> 3 | (p & 4) | low;
        self.b.set_chr(0, 8, chr as i32);
        let bank = (p >> 5) as i32;
        if p & 0x10 != 0 {
            self.b.set_prg(0, 32, bank >> 1);
        } else {
            self.b.set_prg(0, 16, bank);
            self.b.set_prg(2, 16, bank);
        }
        self.b.mirroring = if p & 8 != 0 {
            Mirroring::Horizontal
        } else {
            Mirroring::Vertical
        };
    }
}

impl Mapper for Mapper57 {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        prg_or_wram(&self.b, addr)
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        if addr >= 0x8000 {
            self.regs[((addr >> 11) & 1) as usize] = v;
            self.apply();
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn reset(&mut self) {
        self.regs = [0; 2];
        self.apply();
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.regs);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.regs)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!("mapper 57 regs {:02X?}", self.regs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nes::cart::image;

    /// A cart whose every 8 KiB PRG bank and 1 KiB CHR bank starts
    /// with its own index.
    fn cart_with(mapper: u16, prg_16k: usize, chr_8k: usize, flags6: u8, sub: u8) -> Cart {
        let mut img = image(mapper, prg_16k, chr_8k, flags6);
        for b in 0..prg_16k * 2 {
            img[16 + b * 0x2000] = b as u8;
        }
        let chr = 16 + prg_16k * 0x4000;
        for b in 0..chr_8k * 8 {
            img[chr + b * 0x400] = b as u8;
        }
        if sub != 0 {
            // NES 2.0 header for the submapper; 8 KiB (battery) RAM.
            img[7] |= 0x08;
            img[8] = sub << 4;
            img[10] = if flags6 & 2 != 0 { 0x70 } else { 0x07 };
        }
        Cart::parse(&img, "t.nes").unwrap()
    }

    fn cart(mapper: u16, prg_16k: usize, chr_8k: usize, flags6: u8) -> Cart {
        cart_with(mapper, prg_16k, chr_8k, flags6, 0)
    }

    fn chr(m: &mut dyn Mapper, slot: u16) -> u8 {
        m.ppu_read(slot * 0x400, Fetch::Other, &[0; 0x800])
    }

    fn round_trip(m: &dyn Mapper, c: &Cart) {
        let mut w = Writer::new();
        m.save(&mut w);
        let mut fresh = create(c.mapper, c).unwrap();
        fresh.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(m.describe(), fresh.describe());
        let mut w2 = Writer::new();
        fresh.save(&mut w2);
        assert_eq!(w.buf, w2.buf);
        for a in [0x6000, 0x7F00, 0x8000, 0xA000, 0xC000, 0xE000] {
            assert_eq!(m.cpu_peek(a), fresh.cpu_peek(a), "{a:04X}");
        }
    }

    // ---- Bandai

    #[test]
    fn lz93d50_latched_counter() {
        let c = cart_with(16, 16, 16, 0, 5);
        let mut m = Fcg::new(&c);
        m.cpu_write(0x8008, 3);
        assert_eq!(m.cpu_peek(0x8000), Some(6));
        assert_eq!(m.cpu_peek(0xC000), Some(30));
        m.cpu_write(0x8005, 0x21);
        assert_eq!(chr(&mut m, 5), 0x21);
        m.cpu_write(0x8009, 1);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        // $6000 registers are ignored on the LZ93D50.
        m.cpu_write(0x6008, 0);
        assert_eq!(m.cpu_peek(0x8000), Some(6));
        // Latch 3; the counter only takes it on the $800A write.
        m.cpu_write(0x800B, 3);
        m.cpu_write(0x800C, 0);
        assert_eq!(m.counter, 0);
        m.cpu_write(0x800A, 1);
        assert_eq!(m.counter, 3);
        m.cpu_clock();
        m.cpu_clock();
        assert!(!m.irq());
        m.cpu_clock();
        assert!(m.irq());
        m.cpu_write(0x800A, 0);
        assert!(!m.irq());
        round_trip(&m, &c);
    }

    #[test]
    fn fcg_direct_counter() {
        let c = cart_with(16, 16, 16, 0, 4);
        let mut m = Fcg::new(&c);
        m.cpu_write(0x600B, 2);
        m.cpu_write(0x600C, 0);
        assert_eq!(m.counter, 2);
        m.cpu_write(0x8008, 5); // no registers up here
        assert_eq!(m.cpu_peek(0x8000), Some(0));
        m.cpu_write(0x600A, 1);
        m.cpu_clock();
        assert!(!m.irq());
        m.cpu_clock();
        assert!(m.irq());
        // Enabling while zero raises /IRQ at once.
        m.cpu_write(0x600A, 0);
        m.counter = 0;
        m.cpu_write(0x600A, 1);
        assert!(m.irq());
        assert!(m.cpu_peek(0x6000).is_none());
        round_trip(&m, &c);
    }

    #[test]
    fn bandai_153_outer_bank_and_wram() {
        let c = cart(153, 32, 0, 0x02);
        let mut m = Fcg::new(&c);
        assert_eq!(m.cpu_peek(0x6000), None);
        m.cpu_write(0x800D, 0x20);
        m.cpu_write(0x6000, 0x99);
        assert_eq!(m.cpu_peek(0x6000), Some(0x99));
        m.cpu_write(0x8008, 2);
        m.cpu_write(0x8000, 1);
        assert_eq!(m.cpu_peek(0x8000), Some(32 + 4));
        assert_eq!(m.cpu_peek(0xC000), Some(62));
        assert_eq!(m.battery().unwrap().len(), 0x2000);
        round_trip(&m, &c);
    }

    /// Drives the $800D lines.
    fn line(m: &mut Fcg, scl: bool, sda: bool) {
        m.cpu_write(0x800D, 0x80 | (scl as u8) << 5 | (sda as u8) << 6);
    }

    fn sda_in(m: &Fcg) -> bool {
        m.cpu_peek(0x6000).unwrap() & 0x10 != 0
    }

    fn start(m: &mut Fcg) {
        line(m, false, true);
        line(m, true, true);
        line(m, true, false);
        line(m, false, false);
    }

    fn stop(m: &mut Fcg) {
        line(m, false, false);
        line(m, true, false);
        line(m, true, true);
    }

    fn clock_bit(m: &mut Fcg, b: bool) -> bool {
        line(m, false, b);
        line(m, true, b);
        let s = sda_in(m);
        line(m, false, b);
        s
    }

    /// Send a byte; returns the chip's acknowledge.
    fn send(m: &mut Fcg, v: u8, lsb_first: bool) -> bool {
        for k in 0..8 {
            let bit = if lsb_first {
                v >> k & 1
            } else {
                v >> (7 - k) & 1
            };
            clock_bit(m, bit != 0);
        }
        !clock_bit(m, true)
    }

    fn recv(m: &mut Fcg, lsb_first: bool, ack: bool) -> u8 {
        let mut v = 0u8;
        for k in 0..8 {
            let b = clock_bit(m, true) as u8;
            v |= if lsb_first { b << k } else { b << (7 - k) };
        }
        clock_bit(m, !ack);
        v
    }

    #[test]
    fn eeprom_24c02_write_and_random_read() {
        let c = cart(16, 16, 16, 0x02);
        let mut m = Fcg::new(&c);
        assert_eq!(m.kind, FcgKind::Either);
        assert_eq!(m.battery().unwrap().len(), 256);
        start(&mut m);
        assert!(send(&mut m, 0xA0, false));
        assert!(send(&mut m, 0x10, false));
        assert!(send(&mut m, 0x12, false));
        assert!(send(&mut m, 0x34, false));
        stop(&mut m);
        assert_eq!(m.battery().unwrap()[0x10..0x12], [0x12, 0x34]);
        // Random read: dummy write of the address, repeated start.
        start(&mut m);
        assert!(send(&mut m, 0xA0, false));
        assert!(send(&mut m, 0x10, false));
        start(&mut m);
        assert!(send(&mut m, 0xA1, false));
        assert_eq!(recv(&mut m, false, true), 0x12);
        assert_eq!(recv(&mut m, false, false), 0x34);
        stop(&mut m);
        // Wrong device code: no acknowledge.
        start(&mut m);
        assert!(!send(&mut m, 0x50, false));
        stop(&mut m);
        round_trip(&m, &c);
        let mut other = Fcg::new(&c);
        other.set_battery(&m.battery().unwrap());
        assert_eq!(other.battery(), m.battery());
    }

    #[test]
    fn eeprom_x24c01_lsb_first() {
        let c = cart(159, 16, 16, 0x02);
        let mut m = Fcg::new(&c);
        assert_eq!(m.battery().unwrap().len(), 128);
        start(&mut m);
        assert!(send(&mut m, 0x05, true)); // address 5, write
        assert!(send(&mut m, 0xC3, true));
        stop(&mut m);
        assert_eq!(m.battery().unwrap()[5], 0xC3);
        start(&mut m);
        assert!(send(&mut m, 0x85, true)); // address 5, read
        assert_eq!(recv(&mut m, true, false), 0xC3);
        stop(&mut m);
        round_trip(&m, &c);
    }

    // ---- Jaleco

    #[test]
    fn ss88006_nibbles_and_narrow_counter() {
        let c = cart(18, 16, 16, 0);
        let mut m = Ss88006::new(&c);
        m.cpu_write(0x8000, 0x5);
        m.cpu_write(0x8001, 0x1);
        assert_eq!(m.cpu_peek(0x8000), Some(0x15));
        m.cpu_write(0x9000, 0x3);
        m.cpu_write(0x9001, 0x0);
        assert_eq!(m.cpu_peek(0xC000), Some(3));
        m.cpu_write(0xB002, 0x4);
        m.cpu_write(0xB003, 0x2);
        assert_eq!(chr(&mut m, 3), 0x24);
        m.cpu_write(0xF002, 2);
        assert_eq!(m.b.mirroring, Mirroring::SingleA);
        // RAM disabled / read-only.
        m.cpu_write(0x9002, 1);
        m.cpu_write(0x6000, 7);
        assert_eq!(m.cpu_peek(0x6000), Some(0));
        m.cpu_write(0x9002, 0);
        assert_eq!(m.cpu_peek(0x6000), None);
        m.cpu_write(0x9002, 3);
        // 4-bit counter: $1232 -> $1231 -> $1230 -> $123F (IRQ).
        for (i, n) in [2u8, 3, 2, 1].iter().enumerate() {
            m.cpu_write(0xE000 + i as u16, *n);
        }
        m.cpu_write(0xF000, 0);
        m.cpu_write(0xF001, 0x09);
        m.cpu_clock();
        m.cpu_clock();
        assert_eq!(m.counter, 0x1230);
        assert!(!m.irq());
        m.cpu_clock();
        assert_eq!(m.counter, 0x123F);
        assert!(m.irq());
        m.cpu_write(0xF000, 0);
        assert!(!m.irq());
        // 16-bit mode.
        m.cpu_write(0xF001, 0x01);
        assert_eq!(m.mask(), 0xFFFF);
        round_trip(&m, &c);
    }

    // ---- Irem

    #[test]
    fn g101_prg_layout() {
        let c = cart(32, 16, 16, 0);
        let mut m = G101::new(&c);
        m.cpu_write(0x8000, 4);
        m.cpu_write(0xA000, 5);
        assert_eq!(m.cpu_peek(0x8000), Some(4));
        assert_eq!(m.cpu_peek(0xA000), Some(5));
        assert_eq!(m.cpu_peek(0xC000), Some(30));
        m.cpu_write(0x9000, 3);
        assert_eq!(m.cpu_peek(0x8000), Some(30));
        assert_eq!(m.cpu_peek(0xC000), Some(4));
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        m.cpu_write(0xB006, 0x33);
        assert_eq!(chr(&mut m, 6), 0x33);
        round_trip(&m, &c);
        let c = cart_with(32, 16, 16, 0, 1);
        let mut m = G101::new(&c);
        m.cpu_write(0x9000, 1);
        assert_eq!(m.b.mirroring, Mirroring::SingleA);
    }

    #[test]
    fn h3001_counter_stops_at_zero() {
        let c = cart(65, 16, 16, 0);
        let mut m = H3001::new(&c);
        m.cpu_write(0x8000, 6);
        assert_eq!(m.cpu_peek(0x8000), Some(6));
        assert_eq!(m.cpu_peek(0xC000), Some(30));
        m.cpu_write(0x9000, 0x80);
        assert_eq!(m.cpu_peek(0xC000), Some(6));
        m.cpu_write(0x9001, 0x80);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        m.cpu_write(0xB003, 9);
        assert_eq!(chr(&mut m, 3), 9);
        m.cpu_write(0x9005, 0);
        m.cpu_write(0x9006, 3);
        m.cpu_write(0x9004, 0);
        m.cpu_write(0x9003, 0x80);
        m.cpu_clock();
        m.cpu_clock();
        assert!(!m.irq());
        m.cpu_clock();
        assert!(m.irq());
        m.cpu_clock();
        assert_eq!(m.counter, 0);
        m.cpu_write(0x9003, 0x80);
        assert!(!m.irq());
        // Stopped: no further IRQ.
        m.cpu_clock();
        assert!(!m.irq());
        round_trip(&m, &c);
    }

    #[test]
    fn irem77_ppu_map() {
        let c = cart(77, 8, 2, 0);
        let mut m = Irem77::new(&c);
        m.cpu_write(0x8000, 0x31); // bus conflict: ROM byte is 0
        assert_eq!(m.reg, 0);
        m.cpu_write(0x8001, 0x31);
        assert_eq!(m.reg, 0);
        // Give the write an all-ones ROM byte to land on.
        m.b.prg[1] = 0xFF;
        m.cpu_write(0x8001, 0x21);
        assert_eq!(m.cpu_peek(0x8000), Some(4));
        assert_eq!(chr(&mut m, 0), 4);
        let mut ci = [0u8; 0x800];
        m.ppu_write(0x0800, 0x11, &mut ci);
        m.ppu_write(0x2400, 0x22, &mut ci);
        m.ppu_write(0x2C00, 0x33, &mut ci);
        assert_eq!(m.ppu_read(0x0800, Fetch::Bg, &ci), 0x11);
        assert_eq!(m.ppu_read(0x2400, Fetch::Name, &ci), 0x22);
        assert_eq!(ci[0x400], 0x33);
        assert_eq!(m.ppu_read(0x3400, Fetch::Other, &ci), 0x22);
        round_trip(&m, &c);
    }

    // ---- Taito

    /// One scanline's worth of A12: low for a while, then a rise.
    fn scanline(m: &mut dyn Mapper) {
        m.ppu_addr(0x0000);
        for _ in 0..10 {
            m.cpu_clock();
        }
        m.ppu_addr(0x1000);
        // A quick second rise is filtered out.
        m.ppu_addr(0x0000);
        m.cpu_clock();
        m.ppu_addr(0x1000);
    }

    #[test]
    fn tc0190_banks() {
        let c = cart(33, 16, 16, 0);
        let mut m = Taito::new(&c);
        m.cpu_write(0x8000, 0x45);
        assert_eq!(m.cpu_peek(0x8000), Some(5));
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        m.cpu_write(0x8003, 3);
        assert_eq!(chr(&mut m, 2), 6);
        m.cpu_write(0xA001, 0x17);
        assert_eq!(chr(&mut m, 5), 0x17);
        // No IRQ hardware on the TC0190.
        m.cpu_write(0xC000, 0xFE);
        m.cpu_write(0xC002, 0);
        for _ in 0..4 {
            scanline(&mut m);
        }
        assert!(!m.irq());
        round_trip(&m, &c);
    }

    #[test]
    fn tc0690_scanline_irq_with_delay() {
        let c = cart(48, 16, 16, 0);
        let mut m = Taito::new(&c);
        // Bit 6 of $8000 is not mirroring on the TC0690.
        m.cpu_write(0xE000, 0x00);
        m.cpu_write(0x8000, 0x45);
        assert_eq!(m.b.mirroring, Mirroring::Vertical);
        m.cpu_write(0xE000, 0x40);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        m.cpu_write(0xC000, 0xFD); // inverted: latch 2
        m.cpu_write(0xC001, 0);
        m.cpu_write(0xC002, 0);
        scanline(&mut m); // reload -> 2
        scanline(&mut m); // 1
        assert!(!m.irq());
        scanline(&mut m); // 0: /IRQ after the delay
        assert!(!m.irq());
        for _ in 0..4 {
            m.cpu_clock();
        }
        assert!(m.irq());
        m.cpu_write(0xC003, 0);
        assert!(!m.irq());
        round_trip(&m, &c);
    }

    #[test]
    fn x1005_ram_and_207_nametables() {
        let c = cart(80, 16, 16, 0x02);
        let mut m = X1005::new(&c);
        m.cpu_write(0x7EFA, 3);
        m.cpu_write(0x7E7C, 4); // A7 ignored
        assert_eq!(m.cpu_peek(0x8000), Some(3));
        assert_eq!(m.cpu_peek(0xA000), Some(4));
        m.cpu_write(0x7EF1, 0x06);
        assert_eq!(chr(&mut m, 2), 6);
        m.cpu_write(0x7EF6, 1);
        assert_eq!(m.b.mirroring, Mirroring::Vertical);
        m.cpu_write(0x7F05, 0x44);
        assert_eq!(m.cpu_peek(0x7F05), None);
        m.cpu_write(0x7EF8, 0xA3);
        m.cpu_write(0x7F05, 0x44);
        assert_eq!(m.cpu_peek(0x7F85), Some(0x44));
        assert_eq!(m.battery().unwrap()[5], 0x44);
        round_trip(&m, &c);

        let c = cart(207, 16, 16, 0);
        let mut m = X1005::new(&c);
        let mut ci = [0u8; 0x800];
        ci[0x400] = 0x55;
        m.cpu_write(0x7EF0, 0x80);
        m.cpu_write(0x7EF1, 0x00);
        assert_eq!(m.ppu_read(0x2000, Fetch::Name, &ci), 0x55);
        assert_eq!(m.ppu_read(0x2400, Fetch::Name, &ci), 0x55);
        assert_eq!(m.ppu_read(0x2800, Fetch::Name, &ci), 0);
        // Bit 7 doesn't reach the CHR bank.
        assert_eq!(chr(&mut m, 0), 0);
    }

    #[test]
    fn x1017_inversion_and_ram_keys() {
        let c = cart(82, 8, 16, 0x02);
        let mut m = X1017::new(&c);
        m.cpu_write(0x7EFA, 3 << 2);
        assert_eq!(m.cpu_peek(0x8000), Some(3));
        m.cpu_write(0x7EF0, 4);
        m.cpu_write(0x7EF2, 9);
        assert_eq!(chr(&mut m, 0), 4);
        assert_eq!(chr(&mut m, 4), 9);
        m.cpu_write(0x7EF6, 2);
        assert_eq!(chr(&mut m, 4), 4);
        assert_eq!(chr(&mut m, 0), 9);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        assert_eq!(m.cpu_peek(0x6800), None);
        m.cpu_write(0x7EF8, 0x69);
        m.cpu_write(0x6800, 0x12);
        assert_eq!(m.cpu_peek(0x6800), Some(0x12));
        assert_eq!(m.cpu_peek(0x6000), None);
        assert_eq!(m.battery().unwrap()[0x800], 0x12);
        round_trip(&m, &c);
    }

    // ---- Small boards

    #[test]
    fn mapper91_counts_64_a12_rises() {
        let c = cart(91, 16, 16, 0);
        let mut m = Jy91::new(&c);
        m.cpu_write(0x7000, 7);
        assert_eq!(m.cpu_peek(0x8000), Some(7));
        assert_eq!(m.cpu_peek(0xC000), Some(30));
        m.cpu_write(0x6002, 3);
        assert_eq!(chr(&mut m, 4), 6);
        m.cpu_write(0x7003, 0);
        for _ in 0..63 {
            m.ppu_addr(0x0000);
            m.ppu_addr(0x1000);
        }
        assert!(!m.irq());
        m.ppu_addr(0x0000);
        m.ppu_addr(0x1000);
        assert!(m.irq());
        m.cpu_write(0x7002, 0);
        assert!(!m.irq());
        round_trip(&m, &c);

        let c = cart_with(91, 16, 16, 0, 1);
        let mut m = Jy91::new(&c);
        m.cpu_write(0x6006, 10);
        m.cpu_write(0x6007, 0);
        m.cpu_write(0x7007, 0);
        for _ in 0..8 {
            m.cpu_clock();
        }
        assert!(!m.irq()); // 10 - 5 - 5 = 0
        for _ in 0..4 {
            m.cpu_clock();
        }
        assert!(m.irq());
        m.cpu_write(0x6004, 0);
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
    }

    #[test]
    fn mapper189_prg_latch_and_mmc3_side() {
        let c = cart(189, 16, 16, 0);
        let mut m = Mapper189::new(&c);
        m.cpu_write(0x4120, 0x20);
        assert_eq!(m.cpu_peek(0x8000), Some(8));
        m.cpu_write(0x6000, 0x03);
        assert_eq!(m.cpu_peek(0xE000), Some(15));
        m.cpu_write(0x8000, 2);
        m.cpu_write(0x8001, 0x11);
        assert_eq!(chr(&mut m, 4), 0x11);
        m.cpu_write(0x8000, 0x80);
        assert_eq!(chr(&mut m, 0), 0x11);
        m.cpu_write(0xC000, 1);
        m.cpu_write(0xC001, 0);
        m.cpu_write(0xE001, 0);
        scanline(&mut m);
        assert!(!m.irq());
        scanline(&mut m);
        assert!(m.irq());
        m.cpu_write(0xE000, 0);
        assert!(!m.irq());
        round_trip(&m, &c);
    }

    #[test]
    fn mapper57_modes() {
        let c = cart(57, 8, 16, 0);
        let mut m = Mapper57::new(&c);
        // 16 KiB bank 2 at both halves.
        m.cpu_write(0x8800, 0x40);
        assert_eq!(m.cpu_peek(0x8000), Some(4));
        assert_eq!(m.cpu_peek(0xC000), Some(4));
        // 32 KiB mode: bank 6 >> 1 = 3.
        m.cpu_write(0x8800, 0xD8);
        assert_eq!(m.cpu_peek(0x8000), Some(12));
        assert_eq!(m.cpu_peek(0xC000), Some(14));
        assert_eq!(m.b.mirroring, Mirroring::Horizontal);
        // CNROM-style CHR: H=1, B=0, AA=2 -> bank 10.
        m.cpu_write(0x8000, 0x42);
        assert_eq!(chr(&mut m, 0), 80);
        // NROM-style: bb from $8800 (= 0).
        m.cpu_write(0x8000, 0xC2);
        assert_eq!(chr(&mut m, 0), 64);
        round_trip(&m, &c);
        m.reset();
        assert_eq!(m.regs, [0, 0]);
    }

    #[test]
    fn unsupported_ids_return_none() {
        let c = cart(45, 2, 1, 0);
        assert!(create(45, &c).is_none());
        assert!(create(90, &c).is_none());
    }
}
