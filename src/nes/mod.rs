//! Nintendo Entertainment System / Famicom.
//!
//! Everything runs from one master clock: a CPU cycle is 12 master
//! clocks on NTSC (16 PAL, 15 Dendy) and a PPU dot 4 (5), so the
//! PPU-per-CPU ratio — 3, or 3.2 on PAL — falls out exactly. Each CPU
//! bus access advances the clock; the PPU catches up to the access
//! point first, so register reads and writes see the PPU where the chip
//! would.

pub mod apu;
pub mod cart;
pub mod mapper;
pub mod palette;
pub mod ppu;

use apu::{Apu, Output};
use aruan_6502::Cpu;
use aruan_snap::{Reader, Writer};
use cart::{Cart, Region};
use mapper::{Fetch, Mapper};
use ppu::{Ppu, HEIGHT, WIDTH};
use std::path::Path;

pub use ppu::{HEIGHT as SCREEN_HEIGHT, WIDTH as SCREEN_WIDTH};

/// Output sample rate of `take_audio` (interleaved stereo).
pub const AUDIO_HZ: u32 = 48_000;

/// Controller buttons, in the order the pad shifts them out.
pub mod button {
    pub const A: u8 = 0x01;
    pub const B: u8 = 0x02;
    pub const SELECT: u8 = 0x04;
    pub const START: u8 = 0x08;
    pub const UP: u8 = 0x10;
    pub const DOWN: u8 = 0x20;
    pub const LEFT: u8 = 0x40;
    pub const RIGHT: u8 = 0x80;
}

/// Pressed buttons per controller (`button::*` bits, active high).
#[derive(Clone, Copy, Default, Debug)]
pub struct Inputs {
    pub p1: u8,
    pub p2: u8,
}

const STATE_MAGIC: &[u8; 8] = b"AXNESST2";

/// Where in a CPU cycle (in master clocks) reads and writes reach the
/// bus; the PPU is caught up to that point first.
const READ_AT: u64 = 8;
const WRITE_AT: u64 = 7;

pub struct Bus {
    ram: [u8; 0x800],
    pub ppu: Ppu,
    pub apu: Apu,
    pub mapper: Box<dyn Mapper>,
    region: Region,
    cpu_div: u64,
    ppu_div: u64,
    master: u64,
    ppu_clock: u64,
    /// CPU cycles since power-on.
    pub cycles: u64,
    open_bus: u8,
    /// Address read on the previous cycle (None after a write).
    last_read: Option<u16>,
    pads: [u8; 2],
    shift: [u8; 2],
    strobe: bool,
    /// Page of a pending OAM DMA ($4014 write).
    oam_dma: Option<u8>,
    out: Output,
    /// MMC5 watches PPUCTRL / PPUMASK writes.
    snoop_ppu: bool,
}

impl Bus {
    fn catch_up(&mut self) {
        while self.ppu_clock + self.ppu_div <= self.master {
            self.ppu_clock += self.ppu_div;
            self.ppu.tick(self.mapper.as_mut());
        }
    }

    /// The APU and the cartridge step at the start of the cycle, so a
    /// register read sees the state of the cycle it happens in.
    fn begin(&mut self, at: u64) {
        self.apu.clock();
        self.master += at;
        self.catch_up();
    }

    fn end(&mut self, at: u64) {
        self.master += self.cpu_div - at;
        self.catch_up();
        self.cycles += 1;
        self.mapper.cpu_clock();
        let s = self.apu.sample() + self.mapper.audio();
        self.out.push(s);
    }

    fn cycle_read(&mut self, addr: u16) -> u8 {
        self.begin(READ_AT);
        let v = self.io_read(addr);
        self.end(READ_AT);
        self.last_read = Some(addr);
        v
    }

    fn cycle_write(&mut self, addr: u16, v: u8) {
        self.begin(WRITE_AT);
        self.io_write(addr, v);
        self.end(WRITE_AT);
        self.last_read = None;
    }

    fn io_read(&mut self, addr: u16) -> u8 {
        let v = match addr {
            0x0000..=0x1FFF => self.ram[addr as usize & 0x7FF],
            // PPUDATA read again on the very next cycle: the PPU is still
            // busy with the first and ignores it (the bus keeps its value).
            0x2000..=0x3FFF if addr & 7 == 7 && self.last_read.is_some_and(|a| a & 0xE007 == 0x2007) => self.open_bus,
            0x2000..=0x3FFF => self.ppu.read(addr, self.mapper.as_mut()),
            // The status read does not drive bit 5 (and leaves the bus).
            0x4015 => return self.apu.read_status() | (self.open_bus & 0x20),
            0x4016 | 0x4017 => {
                let i = (addr & 1) as usize;
                // The pad shifts when its read enable goes inactive: reads
                // of the port on back-to-back cycles (a DMA halting a
                // read) clock it only once.
                let repeat = self.last_read == Some(addr);
                let bit = if self.strobe {
                    self.pads[i] & 1
                } else {
                    let b = self.shift[i] & 1;
                    if !repeat {
                        // Official pads shift in 1s once the 8 buttons are out.
                        self.shift[i] = (self.shift[i] >> 1) | 0x80;
                    }
                    b
                };
                (self.open_bus & 0xE0) | bit
            }
            0x4000..=0x401F => self.open_bus,
            _ => self.mapper.cpu_read(addr).unwrap_or(self.open_bus),
        };
        self.open_bus = v;
        v
    }

    fn io_write(&mut self, addr: u16, v: u8) {
        self.open_bus = v;
        match addr {
            0x0000..=0x1FFF => self.ram[addr as usize & 0x7FF] = v,
            0x2000..=0x3FFF => {
                self.ppu.write(addr, v, self.mapper.as_mut());
                if self.snoop_ppu {
                    self.mapper.cpu_write(0x2000 | (addr & 7), v);
                }
            }
            0x4014 => self.oam_dma = Some(v),
            0x4016 => {
                let s = v & 1 != 0;
                if s || self.strobe {
                    self.shift = self.pads;
                }
                self.strobe = s;
            }
            0x4000..=0x4013 | 0x4015 | 0x4017 => self.apu.write(addr, v),
            0x4018..=0x401F => {}
            _ => self.mapper.cpu_write(addr, v),
        }
    }

    /// DMA steals the CPU on its next read cycle: a halt cycle (the
    /// CPU's read, repeated), then the transfers on get (even) cycles
    /// and OAM writes on put (odd) cycles, with dummy reads of the
    /// CPU's address whenever nothing can run.
    fn run_dma(&mut self, cpu_addr: u16) {
        // The DMC needs one more cycle after the halt before its get.
        let mut dmc_wait = self.apu.dmc_request as u8;
        self.cycle_read(cpu_addr);
        let mut oam_i = 0u16;
        let mut oam_val: Option<u8> = None;
        loop {
            let dmc = self.apu.dmc_request;
            let oam = self.oam_dma;
            if !dmc && oam.is_none() {
                break;
            }
            let get = self.cycles & 1 == 1;
            if get {
                if dmc && dmc_wait == 0 {
                    let a = self.apu.dmc_addr();
                    let v = self.cycle_read(a);
                    self.apu.dmc_deliver(v);
                } else if let (Some(page), None) = (oam, oam_val) {
                    let v = self.cycle_read((page as u16) << 8 | oam_i);
                    oam_val = Some(v);
                } else {
                    self.cycle_read(cpu_addr);
                }
            } else if let (Some(_), Some(v)) = (oam, oam_val) {
                self.cycle_write(0x2004, v);
                oam_val = None;
                oam_i += 1;
                if oam_i == 256 {
                    self.oam_dma = None;
                }
            } else {
                self.cycle_read(cpu_addr);
            }
            dmc_wait = dmc_wait.saturating_sub(1);
        }
    }
}

impl aruan_6502::Bus for Bus {
    fn read(&mut self, addr: u16) -> u8 {
        if self.oam_dma.is_some() || self.apu.dmc_request {
            self.run_dma(addr);
        }
        self.cycle_read(addr)
    }

    fn write(&mut self, addr: u16, v: u8) {
        self.cycle_write(addr, v);
    }

    fn nmi_line(&self) -> bool {
        self.ppu.nmi()
    }

    fn irq_line(&self) -> bool {
        self.apu.irq() || self.mapper.irq()
    }
}

pub struct Nes {
    pub cpu: Cpu,
    pub bus: Bus,
    pub cart_mapper: u16,
    palette: Vec<u32>,
    frame: Vec<u32>,
    frames: u64,
    prg_hash: u64,
}

impl Nes {
    pub fn load(path: &Path) -> Result<Nes, String> {
        Nes::new(Cart::load(path)?)
    }

    pub fn new(cart: Cart) -> Result<Nes, String> {
        let mapper = mapper::create(&cart)?;
        let region = cart.region;
        let (cpu_div, ppu_div, master_hz) = match region {
            Region::Ntsc => (12, 4, 21_477_272.0),
            Region::Pal => (16, 5, 26_601_712.0),
            Region::Dendy => (15, 5, 26_601_712.0),
        };
        let bus = Bus {
            ram: [0; 0x800],
            ppu: Ppu::new(region),
            apu: Apu::new(region),
            mapper,
            region,
            cpu_div,
            ppu_div,
            master: 0,
            ppu_clock: 0,
            cycles: 0,
            open_bus: 0,
            last_read: None,
            pads: [0; 2],
            shift: [0; 2],
            strobe: false,
            oam_dma: None,
            out: Output::new(master_hz / cpu_div as f64, AUDIO_HZ as f64),
            snoop_ppu: cart.mapper == 5,
        };
        let mut cpu = Cpu::new();
        cpu.decimal = false;
        let mut n = Nes {
            cpu,
            bus,
            cart_mapper: cart.mapper,
            palette: palette::generate(region != Region::Ntsc),
            frame: vec![0; WIDTH * HEIGHT],
            frames: 0,
            prg_hash: fnv(&cart.prg),
        };
        n.cpu.reset(&mut n.bus);
        Ok(n)
    }

    /// The console's reset button.
    pub fn reset(&mut self) {
        self.bus.ppu.reset();
        self.bus.apu.reset();
        self.bus.mapper.reset();
        self.bus.oam_dma = None;
        self.cpu.reset(&mut self.bus);
    }

    pub fn region(&self) -> Region {
        self.bus.region
    }

    /// Frames per second of the console's video.
    pub fn refresh_rate(&self) -> f64 {
        match self.bus.region {
            // 262 lines of 341 dots, one dot short every other frame.
            Region::Ntsc => 21_477_272.0 / 4.0 / (341.0 * 262.0 - 0.5),
            Region::Pal => 26_601_712.0 / 5.0 / (341.0 * 312.0),
            Region::Dendy => 26_601_712.0 / 5.0 / (341.0 * 312.0),
        }
    }

    pub fn set_inputs(&mut self, i: Inputs) {
        // A pad can't press opposite directions at once.
        let clean = |mut p: u8| {
            if p & 0x30 == 0x30 {
                p &= !0x30;
            }
            if p & 0xC0 == 0xC0 {
                p &= !0xC0;
            }
            p
        };
        self.bus.pads = [clean(i.p1), clean(i.p2)];
        if self.bus.strobe {
            self.bus.shift = self.bus.pads;
        }
    }

    /// Run until the PPU reaches the start of the next vblank.
    pub fn run_frame(&mut self) {
        self.bus.ppu.frame_done = false;
        // Bounded in case the PPU never reaches vblank (it always does;
        // a jammed CPU still runs the bus).
        let limit = self.bus.cycles + 200_000;
        while !self.bus.ppu.frame_done && self.bus.cycles < limit {
            self.cpu.step(&mut self.bus);
        }
        self.frames += 1;
        self.convert();
    }

    fn convert(&mut self) {
        for (o, &p) in self.frame.iter_mut().zip(self.bus.ppu.frame_buf.iter()) {
            *o = self.palette[p as usize & 0x1FF];
        }
    }

    /// 256x240, 0x00RRGGBB.
    pub fn framebuffer(&self) -> &[u32] {
        &self.frame
    }

    /// The frame as palette indices | emphasis << 6 (for NTSC filters).
    pub fn raw_frame(&self) -> &[u16] {
        &self.bus.ppu.frame_buf
    }

    /// Interleaved stereo i16 at `AUDIO_HZ` since the last call.
    pub fn take_audio(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.bus.out.samples)
    }

    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    /// Battery-backed RAM, if the cartridge keeps one.
    pub fn nvram(&self) -> Option<Vec<u8>> {
        self.bus.mapper.battery()
    }

    pub fn set_nvram(&mut self, data: &[u8]) {
        self.bus.mapper.set_battery(data);
    }

    /// CPU-space read without side effects (debuggers, test harnesses).
    pub fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.bus.ram[addr as usize & 0x7FF],
            0x2000..=0x3FFF => self.bus.ppu.peek(addr),
            0x4015 => self.bus.apu.peek_status(),
            0x4000..=0x401F => self.bus.open_bus,
            _ => self.bus.mapper.cpu_peek(addr).unwrap_or(self.bus.open_bus),
        }
    }

    pub fn save_state(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.buf.extend_from_slice(STATE_MAGIC);
        w.u64(self.prg_hash);
        self.cpu.save(&mut w);
        let b = &self.bus;
        w.bytes(&b.ram);
        b.ppu.save(&mut w);
        b.apu.save(&mut w);
        b.mapper.save(&mut w);
        w.u64(b.master);
        w.u64(b.ppu_clock);
        w.u64(b.cycles);
        w.u8(b.open_bus);
        w.bytes(&b.shift);
        w.bool(b.strobe);
        w.bool(b.oam_dma.is_some());
        w.u8(b.oam_dma.unwrap_or(0));
        w.u64(self.frames);
        w.buf
    }

    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 16 || &data[..8] != STATE_MAGIC {
            return Err("not a NES savestate".into());
        }
        let mut r = Reader::new(&data[8..]);
        if r.u64()? != self.prg_hash {
            return Err("savestate is from another game".into());
        }
        // A truncated or corrupt state must not leave a half-loaded
        // machine: restore the current one if parsing fails.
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
        r.bytes_into(&mut b.ram)?;
        b.ppu.load(r)?;
        b.apu.load(r)?;
        b.mapper.load(r)?;
        b.master = r.u64()?;
        b.ppu_clock = r.u64()?;
        b.cycles = r.u64()?;
        b.open_bus = r.u8()?;
        r.bytes_into(&mut b.shift)?;
        b.strobe = r.bool()?;
        let dma = r.bool()?;
        let page = r.u8()?;
        b.oam_dma = dma.then_some(page);
        self.frames = r.u64()?;
        self.convert();
        Ok(())
    }

    /// Text summary of the machine for debug dumps.
    pub fn debug_report(&self) -> String {
        let c = &self.cpu;
        let mut s = format!(
            "NES mapper {} region {:?} frame {}\nCPU pc {:04X} a {:02X} x {:02X} y {:02X} s {:02X} p {:02X} cycles {}{}\n{}\n{}\n{}\n",
            self.cart_mapper,
            self.bus.region,
            self.frames,
            c.pc,
            c.a,
            c.x,
            c.y,
            c.s,
            c.p,
            c.cycles,
            if c.jammed { " JAMMED" } else { "" },
            self.bus.ppu.status_line(),
            self.bus.apu.status_line(),
            self.bus.mapper.describe()
        );
        s.push_str("code at pc:");
        for i in 0..16u16 {
            s.push_str(&format!(" {:02X}", self.peek(c.pc.wrapping_add(i))));
        }
        s.push_str("\npalette:");
        for (i, p) in self.bus.ppu.palette.iter().enumerate() {
            if i % 16 == 0 {
                s.push_str("\n ");
            }
            s.push_str(&format!(" {:02X}", p));
        }
        s.push_str("\nsprites (y tile attr x):\n");
        for i in 0..64 {
            let o = &self.bus.ppu.oam[i * 4..i * 4 + 4];
            s.push_str(&format!(" {:02}:{:02X} {:02X} {:02X} {:02X}", i, o[0], o[1], o[2], o[3]));
            if i % 8 == 7 {
                s.push('\n');
            }
        }
        s
    }

    /// Debug pictures: ("nametables", 512x480), ("patterns", 256x128),
    /// ("sprites", 256x240). PPU-bus reads can have mapper side effects
    /// (latches), so the mapper state is saved and restored around them.
    pub fn debug_views(&mut self) -> Vec<(&'static str, usize, usize, Vec<u32>)> {
        let mut snap = Writer::new();
        self.bus.mapper.save(&mut snap);
        let ppu = &self.bus.ppu;
        let pal = &self.palette;
        let pals = ppu.palette;
        let colour = |i: u8| pal[(pals[i as usize] & 0x3F) as usize];
        let ciram = ppu.ciram;
        let ctrl = ppu.ctrl;
        let oam = ppu.oam;
        let m = self.bus.mapper.as_mut();
        let mut rd = |a: u16| m.ppu_read(a, Fetch::Other, &ciram);
        let bg_table = (ctrl as u16 & 0x10) << 8;

        let mut nt = vec![0u32; 512 * 480];
        for table in 0..4u16 {
            let base = 0x2000 + table * 0x400;
            let (ox, oy) = ((table as usize & 1) * 256, (table as usize >> 1) * 240);
            for ty in 0..30u16 {
                for tx in 0..32u16 {
                    let tile = rd(base + ty * 32 + tx) as u16;
                    let at = rd(base + 0x3C0 + (ty / 4) * 8 + tx / 4);
                    let shift = ((ty & 2) << 1) | (tx & 2);
                    let p = (at >> shift) & 3;
                    for row in 0..8u16 {
                        let lo = rd(bg_table | tile << 4 | row);
                        let hi = rd(bg_table | tile << 4 | row | 8);
                        for col in 0..8 {
                            let bit = 7 - col;
                            let c = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
                            let idx = if c == 0 { 0 } else { p << 2 | c };
                            nt[(oy + ty as usize * 8 + row as usize) * 512 + ox + tx as usize * 8 + col] = colour(idx);
                        }
                    }
                }
            }
        }

        let mut pt = vec![0u32; 256 * 128];
        for half in 0..2u16 {
            for tile in 0..256u16 {
                for row in 0..8u16 {
                    let a = half << 12 | tile << 4 | row;
                    let (lo, hi) = (rd(a), rd(a | 8));
                    for col in 0..8 {
                        let bit = 7 - col;
                        let c = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
                        let x = half as usize * 128 + (tile as usize % 16) * 8 + col;
                        let y = (tile as usize / 16) * 8 + row as usize;
                        pt[y * 256 + x] = colour(c);
                    }
                }
            }
        }

        let mut sp = vec![0u32; WIDTH * HEIGHT];
        let tall = ctrl & 0x20 != 0;
        for i in (0..64).rev() {
            let (y, tile, attr, x) = (oam[i * 4] as usize + 1, oam[i * 4 + 1] as u16, oam[i * 4 + 2], oam[i * 4 + 3] as usize);
            let h = if tall { 16 } else { 8 };
            for row in 0..h {
                let r = if attr & 0x80 != 0 { h - 1 - row } else { row } as u16;
                let a = if tall {
                    ((tile & 1) << 12) | (((tile & 0xFE) + r / 8) << 4) | (r & 7)
                } else {
                    ((ctrl as u16 & 8) << 9) | tile << 4 | r
                };
                let (lo, hi) = (rd(a), rd(a | 8));
                for col in 0..8usize {
                    let bit = if attr & 0x40 != 0 { col } else { 7 - col };
                    let c = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
                    let (px, py) = (x + col, y + row);
                    if c != 0 && px < WIDTH && py < HEIGHT {
                        sp[py * WIDTH + px] = colour(0x10 | (attr & 3) << 2 | c);
                    }
                }
            }
        }

        let mut r = Reader::new(&snap.buf);
        let _ = self.bus.mapper.load(&mut r);
        vec![("nametables", 512, 480, nt), ("patterns", 256, 128, pt), ("sprites", WIDTH, HEIGHT, sp)]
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

    /// A tiny NROM image: reset vector → an endless loop.
    fn idle_cart() -> Cart {
        let mut img = cart::image(0, 2, 1, 0);
        let prg = 16;
        img[prg] = 0x4C; // JMP $8000
        img[prg + 1] = 0x00;
        img[prg + 2] = 0x80;
        img[prg + 0x7FFC] = 0x00;
        img[prg + 0x7FFD] = 0x80;
        Cart::parse(&img, "idle.nes").unwrap()
    }

    /// A savestate carries the picture on screen when it was taken: a
    /// load shows that frame, not whatever was drawn last before it.
    #[test]
    fn savestate_restores_the_saved_frame() {
        let mut n = Nes::new(idle_cart()).unwrap();
        n.run_frame();
        n.bus.ppu.frame_buf.iter_mut().enumerate().for_each(|(i, p)| *p = (i % 64) as u16);
        n.convert();
        let saved_frame = n.framebuffer().to_vec();
        let state = n.save_state();
        n.bus.ppu.frame_buf.fill(0x30);
        n.convert();
        assert_ne!(n.framebuffer(), &saved_frame[..]);
        n.load_state(&state).unwrap();
        assert_eq!(n.framebuffer(), &saved_frame[..]);
        assert!(n.raw_frame().iter().enumerate().all(|(i, &p)| p == (i % 64) as u16));
    }

    #[test]
    fn savestate_rejects_other_games_and_garbage() {
        let mut n = Nes::new(idle_cart()).unwrap();
        n.run_frame();
        let state = n.save_state();
        assert!(n.load_state(&state[..state.len() / 2]).is_err());
        assert!(n.load_state(b"junk").is_err());
        let mut other = state.clone();
        other[8] ^= 1; // the game identity
        assert!(n.load_state(&other).is_err());
        n.load_state(&state).unwrap();
    }
}
