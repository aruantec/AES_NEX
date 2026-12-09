//! Sound module: SPC700 + 64 KiB ARAM + S-DSP + three timers + the four
//! S-CPU communication ports + the boot program.
//!
//! Clocking: the SPC700 runs at 1.024 MHz (24.576 MHz crystal / 24);
//! every CPU bus cycle advances the timers, and every 32nd cycle the DSP
//! produces one 32 kHz stereo sample. `catch_up` converts the S-CPU
//! master clock to SPC700 cycles from an absolute origin, so long runs
//! never accumulate rounding drift.

mod dsp;
mod ipl;
#[cfg(test)]
mod tests;

use aruan_snap::{Reader, Result, Writer};
use aruan_spc700::{Bus, Cpu};
use dsp::Dsp;

/// SPC700 clock.
pub const SPC_HZ: f64 = 1_024_000.0;
/// NTSC S-CPU master clock (21.47727 MHz).
pub const NTSC_MASTER_HZ: f64 = 21_477_272.727;

/// One timer: the stage-1 tick (8 kHz / 64 kHz) feeds an 8-bit divider
/// compared against TnDIV; each match bumps the 4-bit output counter.
#[derive(Clone, Copy, Default)]
struct Timer {
    target: u8,
    divider: u8,
    out: u8,
    enabled: bool,
}

impl Timer {
    fn clock(&mut self) {
        if !self.enabled {
            return;
        }
        self.divider = self.divider.wrapping_add(1);
        if self.divider == self.target {
            self.divider = 0;
            self.out = (self.out + 1) & 15;
        }
    }
}

/// Everything on the SPC700's bus.
struct Board {
    ram: Box<[u8; 0x10000]>,
    dsp: Dsp,
    /// SPC700 cycles since power-on.
    cycles: u64,
    test: u8,
    control: u8,
    dsp_addr: u8,
    /// Latches written by the S-CPU (read at $F4-$F7).
    from_cpu: [u8; 4],
    /// Latches written by the SPC700 (read at $2140-$2143).
    to_cpu: [u8; 4],
    aux: [u8; 2],
    timers: [Timer; 3],
}

impl Board {
    fn new() -> Self {
        // Power-on ARAM pattern: 32 x $00, 32 x $FF.
        let mut ram = Box::new([0u8; 0x10000]);
        for (i, b) in ram.iter_mut().enumerate() {
            *b = if i & 32 != 0 { 0xFF } else { 0x00 };
        }
        Self {
            ram,
            dsp: Dsp::new(),
            cycles: 0,
            test: 0x0A,
            control: 0xB0,
            dsp_addr: 0,
            from_cpu: [0; 4],
            to_cpu: [0; 4],
            aux: [0xFF; 2],
            timers: [Timer::default(); 3],
        }
    }

    fn reset(&mut self) {
        self.test = 0x0A;
        self.write_control(0xB0);
        self.from_cpu = [0; 4];
        self.to_cpu = [0; 4];
        self.dsp.reset();
    }

    /// One SPC700 cycle of the rest of the chip set.
    #[inline]
    fn tick(&mut self) {
        self.cycles += 1;
        let c = self.cycles;
        // Timers step at T1 / T17 of the DSP's 32-cycle frame.
        if c & 15 == 1 && self.test & 0x09 == 0x08 {
            self.timers[2].clock();
            if c & 127 == 1 {
                self.timers[0].clock();
                self.timers[1].clock();
            }
        }
        if c & 31 == 0 {
            self.dsp.sample(&mut self.ram[..]);
        }
    }

    fn write_control(&mut self, v: u8) {
        for (i, t) in self.timers.iter_mut().enumerate() {
            let on = v >> i & 1 != 0;
            if on != t.enabled {
                // Starting or stopping restarts the divider and output.
                t.divider = 0;
                t.out = 0;
            }
            t.enabled = on;
        }
        if v & 0x10 != 0 {
            self.from_cpu[0] = 0;
            self.from_cpu[1] = 0;
        }
        if v & 0x20 != 0 {
            self.from_cpu[2] = 0;
            self.from_cpu[3] = 0;
        }
        self.control = v;
    }

    fn read_io(&mut self, a: u16) -> u8 {
        match a {
            0xF2 => self.dsp_addr,
            0xF3 => self.dsp.read(self.dsp_addr),
            0xF4..=0xF7 => self.from_cpu[(a & 3) as usize],
            0xF8 | 0xF9 => self.aux[(a & 1) as usize],
            0xFD..=0xFF => {
                let t = &mut self.timers[(a - 0xFD) as usize];
                let v = t.out;
                t.out = 0;
                v
            }
            // TEST, CONTROL and the timer targets are write-only.
            _ => 0,
        }
    }

    fn write_io(&mut self, a: u16, v: u8) {
        match a {
            0xF0 => self.test = v,
            0xF1 => self.write_control(v),
            0xF2 => self.dsp_addr = v,
            0xF3 => self.dsp.write(self.dsp_addr, v),
            0xF4..=0xF7 => self.to_cpu[(a & 3) as usize] = v,
            0xF8 | 0xF9 => self.aux[(a & 1) as usize] = v,
            0xFA..=0xFC => self.timers[(a - 0xFA) as usize].target = v,
            _ => {}
        }
    }
}

impl Bus for Board {
    fn read(&mut self, a: u16) -> u8 {
        self.tick();
        match a {
            0xF0..=0xFF => self.read_io(a),
            0xFFC0.. if self.control & 0x80 != 0 => ipl::BOOT[(a - 0xFFC0) as usize],
            _ => self.ram[a as usize],
        }
    }

    fn write(&mut self, a: u16, v: u8) {
        self.tick();
        if (0xF0..=0xFF).contains(&a) {
            self.write_io(a, v);
        }
        // Writes always reach RAM (also under the I/O page and boot ROM).
        if self.test & 0x02 != 0 {
            self.ram[a as usize] = v;
        }
    }

    fn idle(&mut self) {
        self.tick();
    }
}

pub struct Apu {
    cpu: Cpu,
    board: Board,
    master_hz: f64,
    /// Master clock / SPC700 cycle pair the conversion counts from.
    master_origin: u64,
    cycle_origin: u64,
    last_master: u64,
}

impl Default for Apu {
    fn default() -> Self {
        Self::new()
    }
}

impl Apu {
    /// Power-on state.
    pub fn new() -> Self {
        let mut a = Self {
            cpu: Cpu::new(),
            board: Board::new(),
            master_hz: NTSC_MASTER_HZ,
            master_origin: 0,
            cycle_origin: 0,
            last_master: 0,
        };
        a.reset();
        a
    }

    /// Reset line: CONTROL = $B0 (boot program mapped), DSP soft reset,
    /// ports cleared, the SPC700 restarts at the reset vector.
    pub fn reset(&mut self) {
        self.board.reset();
        self.cpu.reset(&mut self.board);
        self.cpu.sp = 0xEF;
    }

    /// S-CPU master clock rate (NTSC by default; PAL is 21.28137 MHz).
    pub fn set_master_hz(&mut self, hz: f64) {
        self.master_origin = self.last_master;
        self.cycle_origin = self.board.cycles;
        self.master_hz = hz;
    }

    /// Run the APU up to the instant of S-CPU master clock `master`.
    pub fn catch_up(&mut self, master: u64) {
        if master < self.master_origin {
            // Clock restarted underneath us: re-anchor.
            self.master_origin = master;
            self.cycle_origin = self.board.cycles;
        }
        self.last_master = master;
        let span = (master - self.master_origin) as f64;
        let target = self.cycle_origin + (span * SPC_HZ / self.master_hz) as u64;
        while self.board.cycles < target {
            self.cpu.step(&mut self.board);
        }
    }

    /// S-CPU read of $2140-$2143 (port = address & 3).
    pub fn cpu_read(&mut self, port: u8) -> u8 {
        self.board.to_cpu[(port & 3) as usize]
    }

    /// S-CPU write of $2140-$2143.
    pub fn cpu_write(&mut self, port: u8, v: u8) {
        self.board.from_cpu[(port & 3) as usize] = v;
    }

    /// Interleaved stereo 32 kHz samples produced since the last call.
    pub fn take_samples(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.board.dsp.out)
    }

    pub fn save(&self, w: &mut Writer) {
        self.cpu.save(w);
        let b = &self.board;
        w.bytes(&b.ram[..]);
        w.u64(b.cycles);
        for v in [b.test, b.control, b.dsp_addr] {
            w.u8(v);
        }
        w.bytes(&b.from_cpu);
        w.bytes(&b.to_cpu);
        w.bytes(&b.aux);
        for t in &b.timers {
            w.u8(t.target);
            w.u8(t.divider);
            w.u8(t.out);
            w.bool(t.enabled);
        }
        b.dsp.save(w);
        w.f64(self.master_hz);
        w.u64(self.master_origin);
        w.u64(self.cycle_origin);
        w.u64(self.last_master);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.cpu.load(r)?;
        let b = &mut self.board;
        r.bytes_into(&mut b.ram[..])?;
        b.cycles = r.u64()?;
        b.test = r.u8()?;
        b.control = r.u8()?;
        b.dsp_addr = r.u8()?;
        r.bytes_into(&mut b.from_cpu)?;
        r.bytes_into(&mut b.to_cpu)?;
        r.bytes_into(&mut b.aux)?;
        for t in &mut b.timers {
            t.target = r.u8()?;
            t.divider = r.u8()?;
            t.out = r.u8()?;
            t.enabled = r.bool()?;
        }
        b.dsp.load(r)?;
        self.master_hz = r.f64()?;
        self.master_origin = r.u64()?;
        self.cycle_origin = r.u64()?;
        self.last_master = r.u64()?;
        Ok(())
    }

    pub fn debug_report(&self) -> String {
        let c = &self.cpu;
        let b = &self.board;
        let mut s = format!(
            "APU pc {:04X} a {:02X} x {:02X} y {:02X} sp {:02X} psw {:02X} cycles {}{}\n",
            c.pc,
            c.a,
            c.x,
            c.y,
            c.sp,
            c.psw,
            b.cycles,
            if c.halted { " HALTED" } else { "" }
        );
        s += &format!(
            "ports in {:02X?} out {:02X?} control {:02X} test {:02X} dspaddr {:02X}\n",
            b.from_cpu, b.to_cpu, b.control, b.test, b.dsp_addr
        );
        for (i, t) in b.timers.iter().enumerate() {
            s += &format!(
                "timer{i} {} div {:02X}/{:02X} out {:X}\n",
                if t.enabled { "on " } else { "off" },
                t.divider,
                t.target,
                t.out
            );
        }
        let d = &b.dsp;
        s += &format!(
            "DSP samples {} FLG {:02X} MVOL {:02X}/{:02X} EVOL {:02X}/{:02X} EFB {:02X} EON {:02X} NON {:02X} PMON {:02X} DIR {:02X} ESA {:02X} EDL {:02X} ENDX {:02X}\n",
            d.samples,
            d.regs[0x6C],
            d.regs[0x0C],
            d.regs[0x1C],
            d.regs[0x2C],
            d.regs[0x3C],
            d.regs[0x0D],
            d.regs[0x4D],
            d.regs[0x3D],
            d.regs[0x2D],
            d.regs[0x5D],
            d.regs[0x6D],
            d.regs[0x7D],
            d.read(0x7C)
        );
        for (i, v) in d.voices.iter().enumerate() {
            let r = &d.regs[i << 4..i << 4 | 8];
            s += &format!(
                "v{i} vol {:02X}/{:02X} pitch {:04X} srcn {:02X} adsr {:02X}{:02X} gain {:02X} {:?} env {:03X} out {}\n",
                r[0],
                r[1],
                u16::from_le_bytes([r[2], r[3]]) & 0x3FFF,
                r[4],
                r[5],
                r[6],
                r[7],
                v.phase,
                v.env,
                v.out
            );
        }
        s
    }

    /// Load an .spc snapshot: SPC700 registers, 64 KiB ARAM, the DSP
    /// register file and the I/O state implied by the $F0-$FF bytes.
    pub fn load_spc(&mut self, data: &[u8]) -> std::result::Result<(), String> {
        const MAGIC: &[u8] = b"SNES-SPC700 Sound File Data";
        if data.len() < 0x10180 || !data.starts_with(MAGIC) {
            return Err("not an SPC snapshot".into());
        }
        let c = &mut self.cpu;
        c.pc = u16::from_le_bytes([data[0x25], data[0x26]]);
        c.a = data[0x27];
        c.x = data[0x28];
        c.y = data[0x29];
        c.psw = data[0x2A];
        c.sp = data[0x2B];
        c.halted = false;
        let b = &mut self.board;
        b.ram.copy_from_slice(&data[0x100..0x10100]);
        let mut regs = [0u8; 128];
        regs.copy_from_slice(&data[0x10100..0x10180]);
        b.dsp.reset();
        b.dsp.set_regs(&regs);
        let io: [u8; 16] = b.ram[0xF0..0x100].try_into().unwrap();
        b.test = 0x0A;
        for (i, t) in b.timers.iter_mut().enumerate() {
            t.target = io[0xA + i];
            t.divider = 0;
            t.enabled = false;
        }
        b.write_control(io[1] & 0x87);
        for (i, t) in b.timers.iter_mut().enumerate() {
            t.out = io[0xD + i] & 15;
        }
        b.dsp_addr = io[2];
        b.from_cpu.copy_from_slice(&io[4..8]);
        b.to_cpu.copy_from_slice(&io[4..8]);
        b.aux.copy_from_slice(&io[8..10]);
        // RAM hidden under the boot ROM, when the dump carries it.
        if io[1] & 0x80 != 0 && data.len() >= 0x10200 {
            b.ram[0xFFC0..].copy_from_slice(&data[0x101C0..0x10200]);
        }
        Ok(())
    }
}
