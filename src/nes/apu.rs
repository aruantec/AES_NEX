//! 2A03 sound: two pulses, triangle, noise, DMC and the frame counter,
//! clocked once per CPU cycle. `sample()` is the nonlinear DAC mix in a
//! 0..~1 range; the host filters and resamples it.

use super::cart::Region;
use aruan_snap::{Reader, Result, Writer};

/// The 2A03 and MMC5 share the five-bit length encoding. Odd codes
/// count in pairs (zero wraps to 254). Even codes select one of two
/// duration scales with three additional durations at the end of each.
pub(super) fn length_reload(code: u8) -> u8 {
    let code = code & 31;
    if code & 1 != 0 {
        return if code == 1 { 254 } else { code - 1 };
    }
    let base = if code < 16 { 10 } else { 12 };
    match (code >> 1) & 7 {
        n @ 0..=4 => base << n,
        5 => 6 * base,
        6 => base + 4,
        _ => 3 * base - 4,
    }
}

const DUTY: [u8; 4] = [0b0000_0010, 0b0000_0110, 0b0001_1110, 0b1111_1001];
const NOISE_NTSC: [u16; 16] = [4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068];
const NOISE_PAL: [u16; 16] = [4, 8, 14, 30, 60, 88, 118, 148, 188, 236, 354, 472, 708, 944, 1890, 3778];
const DMC_NTSC: [u16; 16] = [428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54];
const DMC_PAL: [u16; 16] = [398, 354, 316, 298, 276, 236, 210, 198, 176, 148, 132, 118, 98, 78, 66, 50];

#[derive(Clone, Default)]
struct Envelope {
    start: bool,
    divider: u8,
    decay: u8,
    period: u8,
    constant: bool,
    looping: bool,
}

impl Envelope {
    fn clock(&mut self) {
        if self.start {
            self.start = false;
            self.decay = 15;
            self.divider = self.period;
        } else if self.divider == 0 {
            self.divider = self.period;
            if self.decay > 0 {
                self.decay -= 1;
            } else if self.looping {
                self.decay = 15;
            }
        } else {
            self.divider -= 1;
        }
    }

    fn volume(&self) -> u8 {
        if self.constant { self.period } else { self.decay }
    }

    fn save(&self, w: &mut Writer) {
        w.bool(self.start);
        w.u8(self.divider);
        w.u8(self.decay);
        w.u8(self.period);
        w.bool(self.constant);
        w.bool(self.looping);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.start = r.bool()?;
        self.divider = r.u8()?;
        self.decay = r.u8()?;
        self.period = r.u8()?;
        self.constant = r.bool()?;
        self.looping = r.bool()?;
        Ok(())
    }
}

/// A length counter with the write/clock race: halt and reload written
/// on the cycle the frame counter clocks it take effect after the clock
/// (and a reload is dropped if the clock found the counter non-zero).
#[derive(Clone, Default)]
struct Length {
    count: u8,
    halt: bool,
    enabled: bool,
    new_halt: Option<bool>,
    reload: Option<u8>,
    clocked_nonzero: bool,
}

impl Length {
    fn clock(&mut self) {
        self.clocked_nonzero = self.count > 0;
        if self.count > 0 && !self.halt {
            self.count -= 1;
        }
    }

    fn settle(&mut self) {
        if let Some(v) = self.reload.take() {
            if self.enabled && !(self.clocked_nonzero) {
                self.count = v;
            }
        }
        if let Some(h) = self.new_halt.take() {
            self.halt = h;
        }
        self.clocked_nonzero = false;
    }

    fn write_len(&mut self, index: u8) {
        if self.enabled {
            self.reload = Some(length_reload(index));
        }
    }

    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.count = 0;
            self.reload = None;
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u8(self.count);
        w.bool(self.halt);
        w.bool(self.enabled);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.count = r.u8()?;
        self.halt = r.bool()?;
        self.enabled = r.bool()?;
        self.new_halt = None;
        self.reload = None;
        Ok(())
    }
}

#[derive(Clone, Default)]
struct Pulse {
    second: bool,
    duty: u8,
    step: u8,
    period: u16,
    timer: u16,
    env: Envelope,
    len: Length,
    sweep_on: bool,
    sweep_period: u8,
    sweep_negate: bool,
    sweep_shift: u8,
    sweep_div: u8,
    sweep_reload: bool,
}

impl Pulse {
    fn target(&self) -> u16 {
        let change = self.period >> self.sweep_shift;
        if self.sweep_negate {
            // Pulse 1 negates with one's complement.
            self.period.wrapping_sub(change).wrapping_sub(if self.second { 0 } else { 1 })
        } else {
            self.period + change
        }
    }

    fn muted(&self) -> bool {
        self.period < 8 || (!self.sweep_negate && self.target() > 0x7FF)
    }

    fn write(&mut self, reg: u16, v: u8) {
        match reg & 3 {
            0 => {
                self.duty = v >> 6;
                self.len.new_halt = Some(v & 0x20 != 0);
                self.env.looping = v & 0x20 != 0;
                self.env.constant = v & 0x10 != 0;
                self.env.period = v & 0x0F;
            }
            1 => {
                self.sweep_on = v & 0x80 != 0;
                self.sweep_period = (v >> 4) & 7;
                self.sweep_negate = v & 0x08 != 0;
                self.sweep_shift = v & 7;
                self.sweep_reload = true;
            }
            2 => self.period = (self.period & 0x700) | v as u16,
            _ => {
                self.period = (self.period & 0xFF) | ((v as u16 & 7) << 8);
                self.len.write_len(v >> 3);
                self.step = 0;
                self.env.start = true;
            }
        }
    }

    /// Every other CPU cycle.
    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.period;
            self.step = (self.step + 7) & 7;
        } else {
            self.timer -= 1;
        }
    }

    fn clock_sweep(&mut self) {
        if self.sweep_div == 0 && self.sweep_on && self.sweep_shift > 0 && !self.muted() {
            self.period = self.target() & 0x7FF;
        }
        if self.sweep_div == 0 || self.sweep_reload {
            self.sweep_div = self.sweep_period;
            self.sweep_reload = false;
        } else {
            self.sweep_div -= 1;
        }
    }

    fn output(&self) -> u8 {
        if self.len.count == 0 || self.muted() || DUTY[self.duty as usize] >> self.step & 1 == 0 {
            0
        } else {
            self.env.volume()
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u8(self.duty);
        w.u8(self.step);
        w.u16(self.period);
        w.u16(self.timer);
        self.env.save(w);
        self.len.save(w);
        w.bool(self.sweep_on);
        w.u8(self.sweep_period);
        w.bool(self.sweep_negate);
        w.u8(self.sweep_shift);
        w.u8(self.sweep_div);
        w.bool(self.sweep_reload);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.duty = r.u8()?;
        self.step = r.u8()?;
        self.period = r.u16()?;
        self.timer = r.u16()?;
        self.env.load(r)?;
        self.len.load(r)?;
        self.sweep_on = r.bool()?;
        self.sweep_period = r.u8()?;
        self.sweep_negate = r.bool()?;
        self.sweep_shift = r.u8()?;
        self.sweep_div = r.u8()?;
        self.sweep_reload = r.bool()?;
        Ok(())
    }
}

#[derive(Clone, Default)]
struct Triangle {
    period: u16,
    timer: u16,
    step: u8,
    len: Length,
    linear: u8,
    linear_load: u8,
    linear_reload: bool,
    control: bool,
}

impl Triangle {
    fn write(&mut self, reg: u16, v: u8) {
        match reg & 3 {
            0 => {
                self.control = v & 0x80 != 0;
                self.len.new_halt = Some(v & 0x80 != 0);
                self.linear_load = v & 0x7F;
            }
            2 => self.period = (self.period & 0x700) | v as u16,
            3 => {
                self.period = (self.period & 0xFF) | ((v as u16 & 7) << 8);
                self.len.write_len(v >> 3);
                self.linear_reload = true;
            }
            _ => {}
        }
    }

    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.period;
            if self.linear > 0 && self.len.count > 0 {
                self.step = (self.step + 1) & 31;
            }
        } else {
            self.timer -= 1;
        }
    }

    fn clock_linear(&mut self) {
        if self.linear_reload {
            self.linear = self.linear_load;
        } else if self.linear > 0 {
            self.linear -= 1;
        }
        if !self.control {
            self.linear_reload = false;
        }
    }

    fn output(&self) -> u8 {
        if self.step < 16 { 15 - self.step } else { self.step - 16 }
    }

    fn save(&self, w: &mut Writer) {
        w.u16(self.period);
        w.u16(self.timer);
        w.u8(self.step);
        self.len.save(w);
        w.u8(self.linear);
        w.u8(self.linear_load);
        w.bool(self.linear_reload);
        w.bool(self.control);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.period = r.u16()?;
        self.timer = r.u16()?;
        self.step = r.u8()?;
        self.len.load(r)?;
        self.linear = r.u8()?;
        self.linear_load = r.u8()?;
        self.linear_reload = r.bool()?;
        self.control = r.bool()?;
        Ok(())
    }
}

#[derive(Clone)]
struct Noise {
    period: u16,
    timer: u16,
    lfsr: u16,
    short: bool,
    env: Envelope,
    len: Length,
}

impl Noise {
    fn write(&mut self, reg: u16, v: u8, table: &[u16; 16]) {
        match reg & 3 {
            0 => {
                self.len.new_halt = Some(v & 0x20 != 0);
                self.env.looping = v & 0x20 != 0;
                self.env.constant = v & 0x10 != 0;
                self.env.period = v & 0x0F;
            }
            2 => {
                self.short = v & 0x80 != 0;
                self.period = table[v as usize & 0x0F];
            }
            3 => {
                self.len.write_len(v >> 3);
                self.env.start = true;
            }
            _ => {}
        }
    }

    /// Every CPU cycle; the period table is in CPU cycles.
    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.period.saturating_sub(1);
            let tap = if self.short { 6 } else { 1 };
            let fb = (self.lfsr ^ (self.lfsr >> tap)) & 1;
            self.lfsr = (self.lfsr >> 1) | (fb << 14);
        } else {
            self.timer -= 1;
        }
    }

    fn output(&self) -> u8 {
        if self.len.count == 0 || self.lfsr & 1 != 0 { 0 } else { self.env.volume() }
    }

    fn save(&self, w: &mut Writer) {
        w.u16(self.period);
        w.u16(self.timer);
        w.u16(self.lfsr);
        w.bool(self.short);
        self.env.save(w);
        self.len.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.period = r.u16()?;
        self.timer = r.u16()?;
        self.lfsr = r.u16()?;
        self.short = r.bool()?;
        self.env.load(r)?;
        self.len.load(r)
    }
}

#[derive(Clone, Default)]
struct Dmc {
    irq_on: bool,
    looping: bool,
    rate: u16,
    timer: u16,
    level: u8,
    start: u16,
    length: u16,
    addr: u16,
    remaining: u16,
    buffer: Option<u8>,
    shift: u8,
    bits: u8,
    silent: bool,
    irq: bool,
}

impl Dmc {
    fn restart(&mut self) {
        self.addr = self.start;
        self.remaining = self.length;
    }

    /// The output unit, once per APU cycle (every other CPU cycle; the
    /// rate table is in CPU cycles). This ties DMC fetch requests to
    /// one phase of the DMA get/put alternation, as on the chip.
    fn clock_timer(&mut self) {
        if self.timer > 0 {
            self.timer -= 1;
            return;
        }
        self.timer = (self.rate / 2).saturating_sub(1);
        if !self.silent {
            if self.shift & 1 != 0 {
                if self.level <= 125 {
                    self.level += 2;
                }
            } else if self.level >= 2 {
                self.level -= 2;
            }
        }
        self.shift >>= 1;
        if self.bits > 0 {
            self.bits -= 1;
        }
        if self.bits == 0 {
            self.bits = 8;
            match self.buffer.take() {
                Some(b) => {
                    self.silent = false;
                    self.shift = b;
                }
                None => self.silent = true,
            }
        }
    }

    fn needs_fetch(&self) -> bool {
        self.buffer.is_none() && self.remaining > 0
    }

    fn deliver(&mut self, v: u8) {
        self.buffer = Some(v);
        self.addr = if self.addr == 0xFFFF { 0x8000 } else { self.addr + 1 };
        self.remaining -= 1;
        if self.remaining == 0 {
            if self.looping {
                self.restart();
            } else if self.irq_on {
                self.irq = true;
            }
        }
    }

    fn save(&self, w: &mut Writer) {
        w.bool(self.irq_on);
        w.bool(self.looping);
        w.u16(self.rate);
        w.u16(self.timer);
        w.u8(self.level);
        w.u16(self.start);
        w.u16(self.length);
        w.u16(self.addr);
        w.u16(self.remaining);
        w.bool(self.buffer.is_some());
        w.u8(self.buffer.unwrap_or(0));
        w.u8(self.shift);
        w.u8(self.bits);
        w.bool(self.silent);
        w.bool(self.irq);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.irq_on = r.bool()?;
        self.looping = r.bool()?;
        self.rate = r.u16()?;
        self.timer = r.u16()?;
        self.level = r.u8()?;
        self.start = r.u16()?;
        self.length = r.u16()?;
        self.addr = r.u16()?;
        self.remaining = r.u16()?;
        let has = r.bool()?;
        let b = r.u8()?;
        self.buffer = has.then_some(b);
        self.shift = r.u8()?;
        self.bits = r.u8()?;
        self.silent = r.bool()?;
        self.irq = r.bool()?;
        Ok(())
    }
}

pub struct Apu {
    region: Region,
    p1: Pulse,
    p2: Pulse,
    tri: Triangle,
    noise: Noise,
    dmc: Dmc,
    /// Frame counter: 5-step mode, IRQ inhibit, CPU cycles since its
    /// last reset, and a pending reset from a $4017 write.
    five_step: bool,
    irq_inhibit: bool,
    frame_irq: bool,
    fc_cycle: u32,
    fc_reset: u8,
    cycle: u64,
    /// The DMC wants a byte (the bus performs the DMA).
    pub dmc_request: bool,
    /// Debug: register writes (cycle, address, value) while `Some`.
    pub trace: Option<Vec<(u64, u16, u8)>>,
    pulse_table: [f32; 31],
    tnd_table: [f32; 203],
}

impl Apu {
    pub fn new(region: Region) -> Self {
        let mut pulse_table = [0f32; 31];
        for (i, p) in pulse_table.iter_mut().enumerate().skip(1) {
            *p = 95.52 / (8128.0 / i as f32 + 100.0);
        }
        let mut tnd_table = [0f32; 203];
        for (i, t) in tnd_table.iter_mut().enumerate().skip(1) {
            *t = 163.67 / (24329.0 / i as f32 + 100.0);
        }
        let mut a = Self {
            region,
            p1: Pulse::default(),
            p2: Pulse { second: true, ..Pulse::default() },
            tri: Triangle::default(),
            noise: Noise { period: 4, timer: 0, lfsr: 1, short: false, env: Envelope::default(), len: Length::default() },
            dmc: Dmc { rate: 428, bits: 8, silent: true, start: 0xC000, length: 1, ..Dmc::default() },
            five_step: false,
            irq_inhibit: false,
            frame_irq: false,
            fc_cycle: 0,
            fc_reset: 0,
            cycle: 0,
            dmc_request: false,
            trace: None,
            pulse_table,
            tnd_table,
        };
        a.dmc.rate = a.dmc_table()[0];
        a
    }

    fn noise_table(&self) -> &'static [u16; 16] {
        if self.region == Region::Ntsc { &NOISE_NTSC } else { &NOISE_PAL }
    }

    fn dmc_table(&self) -> &'static [u16; 16] {
        if self.region == Region::Ntsc { &DMC_NTSC } else { &DMC_PAL }
    }

    /// Frame-sequencer step positions (CPU cycles after a reset).
    fn steps(&self) -> [u32; 5] {
        if self.region == Region::Ntsc { [7457, 14913, 22371, 29829, 37281] } else { [8313, 16627, 24939, 33253, 41565] }
    }

    /// Reset (as opposed to power): channels silenced, frame counter
    /// restarted in its last mode.
    /// The last $4017 value is rewritten at once — the same point
    /// relative to the reset vector as the power-on $00 write.
    pub fn reset(&mut self) {
        self.write(0x4015, 0);
        self.frame_irq = false;
        self.fc_reset = 0;
        self.fc_cycle = 0;
        if self.five_step {
            self.quarter();
            self.half();
        }
    }

    pub fn irq(&self) -> bool {
        self.frame_irq || self.dmc.irq
    }

    pub fn dmc_addr(&self) -> u16 {
        self.dmc.addr
    }

    pub fn dmc_deliver(&mut self, v: u8) {
        self.dmc.deliver(v);
        self.dmc_request = false;
    }

    pub fn write(&mut self, addr: u16, v: u8) {
        if let Some(t) = self.trace.as_mut() {
            t.push((self.cycle, addr, v));
        }
        match addr {
            0x4000..=0x4003 => self.p1.write(addr, v),
            0x4004..=0x4007 => self.p2.write(addr, v),
            0x4008..=0x400B => self.tri.write(addr, v),
            0x400C..=0x400F => {
                let t = self.noise_table();
                self.noise.write(addr, v, t)
            }
            0x4010 => {
                self.dmc.irq_on = v & 0x80 != 0;
                self.dmc.looping = v & 0x40 != 0;
                self.dmc.rate = self.dmc_table()[v as usize & 0x0F];
                if !self.dmc.irq_on {
                    self.dmc.irq = false;
                }
            }
            0x4011 => self.dmc.level = v & 0x7F,
            0x4012 => self.dmc.start = 0xC000 | ((v as u16) << 6),
            0x4013 => self.dmc.length = ((v as u16) << 4) | 1,
            0x4015 => {
                self.p1.len.set_enabled(v & 1 != 0);
                self.p2.len.set_enabled(v & 2 != 0);
                self.tri.len.set_enabled(v & 4 != 0);
                self.noise.len.set_enabled(v & 8 != 0);
                self.dmc.irq = false;
                if v & 0x10 == 0 {
                    self.dmc.remaining = 0;
                } else if self.dmc.remaining == 0 {
                    self.dmc.restart();
                }
                self.dmc_request = self.dmc.needs_fetch();
            }
            0x4017 => {
                self.five_step = v & 0x80 != 0;
                self.irq_inhibit = v & 0x40 != 0;
                if self.irq_inhibit {
                    self.frame_irq = false;
                }
                // Takes effect 3 or 4 cycles later, by APU-cycle parity.
                self.fc_reset = if self.cycle & 1 == 0 { 4 } else { 3 };
            }
            _ => {}
        }
    }

    /// $4015 read. Clears the frame IRQ flag.
    pub fn read_status(&mut self) -> u8 {
        let v = self.peek_status();
        self.frame_irq = false;
        v
    }

    pub fn peek_status(&self) -> u8 {
        (self.p1.len.count > 0) as u8
            | ((self.p2.len.count > 0) as u8) << 1
            | ((self.tri.len.count > 0) as u8) << 2
            | ((self.noise.len.count > 0) as u8) << 3
            | ((self.dmc.remaining > 0) as u8) << 4
            | (self.frame_irq as u8) << 6
            | (self.dmc.irq as u8) << 7
    }

    fn quarter(&mut self) {
        self.p1.env.clock();
        self.p2.env.clock();
        self.noise.env.clock();
        self.tri.clock_linear();
    }

    fn half(&mut self) {
        self.p1.len.clock();
        self.p2.len.clock();
        self.tri.len.clock();
        self.noise.len.clock();
        self.p1.clock_sweep();
        self.p2.clock_sweep();
    }

    /// One CPU cycle.
    pub fn clock(&mut self) {
        self.cycle += 1;
        let s = self.steps();
        self.fc_cycle += 1;
        let c = self.fc_cycle;
        if self.five_step {
            if c == s[0] || c == s[2] {
                self.quarter();
            } else if c == s[1] || c == s[4] {
                self.quarter();
                self.half();
            }
            if c > s[4] {
                self.fc_cycle = 0;
            }
        } else {
            if c == s[0] || c == s[2] {
                self.quarter();
            } else if c == s[1] || c == s[3] {
                self.quarter();
                self.half();
            }
            if (s[3] - 1..=s[3] + 1).contains(&c) && !self.irq_inhibit {
                self.frame_irq = true;
            }
            if c > s[3] {
                self.fc_cycle = 0;
            }
        }
        if self.fc_reset > 0 {
            self.fc_reset -= 1;
            if self.fc_reset == 0 {
                self.fc_cycle = 0;
                if self.five_step {
                    self.quarter();
                    self.half();
                }
            }
        }
        for len in [&mut self.p1.len, &mut self.p2.len, &mut self.tri.len, &mut self.noise.len] {
            len.settle();
        }

        if self.cycle & 1 == 0 {
            self.p1.clock_timer();
            self.p2.clock_timer();
            self.dmc.clock_timer();
        }
        self.tri.clock_timer();
        self.noise.clock_timer();
        if self.dmc.needs_fetch() {
            self.dmc_request = true;
        }
    }

    /// The mixed output of this cycle (0..~1).
    pub fn sample(&self) -> f32 {
        let p = self.p1.output() as usize + self.p2.output() as usize;
        let t = self.tri.output() as usize * 3 + self.noise.output() as usize * 2 + self.dmc.level as usize;
        self.pulse_table[p] + self.tnd_table[t.min(202)]
    }

    pub fn save(&self, w: &mut Writer) {
        self.p1.save(w);
        self.p2.save(w);
        self.tri.save(w);
        self.noise.save(w);
        self.dmc.save(w);
        w.bool(self.five_step);
        w.bool(self.irq_inhibit);
        w.bool(self.frame_irq);
        w.u32(self.fc_cycle);
        w.u8(self.fc_reset);
        w.u64(self.cycle);
        w.bool(self.dmc_request);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.p1.load(r)?;
        self.p2.load(r)?;
        self.tri.load(r)?;
        self.noise.load(r)?;
        self.dmc.load(r)?;
        self.five_step = r.bool()?;
        self.irq_inhibit = r.bool()?;
        self.frame_irq = r.bool()?;
        self.fc_cycle = r.u32()?;
        self.fc_reset = r.u8()?;
        self.cycle = r.u64()?;
        self.dmc_request = r.bool()?;
        Ok(())
    }

    pub fn status_line(&self) -> String {
        format!(
            "APU status {:02X} frame {} step5 {} inhibit {} dmc addr {:04X} left {} level {}",
            self.peek_status(),
            self.fc_cycle,
            self.five_step,
            self.irq_inhibit,
            self.dmc.addr,
            self.dmc.remaining,
            self.dmc.level
        )
    }
}

/// DC-blocking and low-pass stages of the console's output path, run at
/// the CPU rate, then a box-averaging resampler to the host rate.
pub struct Output {
    hp90: (f32, f32, f32),
    hp440: (f32, f32, f32),
    lp: (f32, f32),
    acc: f64,
    n: u32,
    phase: f64,
    step: f64,
    pub samples: Vec<i16>,
}

impl Output {
    pub fn new(cpu_hz: f64, out_hz: f64) -> Self {
        let hp = |fc: f64| ((1.0 / (1.0 + 2.0 * std::f64::consts::PI * fc / cpu_hz)) as f32, 0.0, 0.0);
        let k = 2.0 * std::f64::consts::PI * 14000.0 / cpu_hz;
        Self {
            hp90: hp(90.0),
            hp440: hp(440.0),
            lp: ((k / (1.0 + k)) as f32, 0.0),
            acc: 0.0,
            n: 0,
            phase: 0.0,
            step: out_hz / cpu_hz,
            samples: Vec::new(),
        }
    }

    fn high_pass(s: &mut (f32, f32, f32), x: f32) -> f32 {
        let y = s.0 * (s.2 + x - s.1);
        s.1 = x;
        s.2 = y;
        y
    }

    pub fn push(&mut self, x: f32) {
        let y = Self::high_pass(&mut self.hp90, x);
        let y = Self::high_pass(&mut self.hp440, y);
        self.lp.1 += self.lp.0 * (y - self.lp.1);
        self.acc += self.lp.1 as f64;
        self.n += 1;
        self.phase += self.step;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            let v = (self.acc / self.n as f64 * 1.6).clamp(-1.0, 1.0);
            let s = (v * 32767.0) as i16;
            self.samples.push(s);
            self.samples.push(s);
            self.acc = 0.0;
            self.n = 0;
        }
    }
}
