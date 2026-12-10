//! GBA sound: the four tone/wave/noise channels, the two direct-sound
//! FIFOs (DMA sound A / B, clocked by timer 0 or 1 overflows), the mixer
//! (SOUNDCNT_H / SOUNDBIAS) and the output resampled to `AUDIO_HZ`.
//!
//! Model:
//! - The PSG channels advance in batches of CPU cycles (`advance`): each
//!   channel keeps a countdown to its next waveform step and a batch only
//!   costs a division, except the noise LFSR which is clocked per step.
//! - The 512 Hz frame sequencer (every 32768 cycles) clocks length (256
//!   Hz), sweep (128 Hz) and envelope (64 Hz).
//! - The mixer output is a 10-bit value (0..=0x3FF, bias included) that
//!   the hardware turns into PWM: SOUNDBIAS bits 14-15 pick 9..6 bits of
//!   amplitude at 32768 << n Hz. It is evaluated once per PWM sample
//!   period (`512 >> n` cycles), quantized to the selected resolution and
//!   held until the next one — so the PSG aliasing of the low rates is
//!   the console's, not ours.
//! - That staircase is converted to 48 kHz with band-limited steps: every
//!   level change adds a windowed-sinc impulse (Blackman, 32 taps, 64
//!   sub-sample phases) to a small ring, the ring is integrated on the
//!   way out, and a ~5 Hz DC blocker stands in for the output capacitor.

use aruan_snap::{Reader, Writer};
use std::sync::OnceLock;

/// Output rate, interleaved stereo i16.
pub const AUDIO_HZ: u32 = 48_000;

/// CPU clock the `run` cycle counts are in (2^24 Hz).
pub const CPU_HZ: u32 = 16_777_216;

/// CPU cycles per frame-sequencer step (512 Hz).
const SEQ_CYCLES: u32 = CPU_HZ / 512;

/// Output-sample time per CPU cycle, 32-bit fraction (exact: 2^24 Hz).
const OUT_PER_CYCLE: u64 = ((AUDIO_HZ as u64) << 32) / CPU_HZ as u64;

const TAPS: usize = 32;
const PHASES: usize = 64;
const RING: usize = 64;

/// 10-bit output level that maps to zero in the i16 stream.
const MID: i32 = 0x200;

/// i16 per 10-bit unit: a full ±0x200 swing reaches 75% of full scale.
const GAIN: f32 = 32767.0 * 0.75 / 512.0;

/// DC blocker pole (~5 Hz at 48 kHz).
const DC_POLE: f32 = 0.99935;

/// Duty patterns, one bit per step (12.5%, 25%, 50%, 75%).
const DUTY: [u8; 4] = [0b0000_0001, 0b1000_0001, 0b1000_0111, 0b0111_1110];

/// Register bytes kept: 0x60..=0x8F.
const REG_BASE: u32 = 0x60;
const REG_LEN: usize = 0x30;

/// Readable bits of each halfword register at 0x60..=0x8A.
fn read_mask(off: u32) -> Option<u16> {
    Some(match off {
        0x60 => 0x007F,
        0x62 | 0x68 => 0xFFC0,
        0x64 | 0x6C | 0x74 => 0x4000,
        0x70 => 0x00E0,
        0x72 => 0xE000,
        0x78 => 0xFF00,
        0x7C => 0x40FF,
        0x80 => 0xFF77,
        0x82 => 0x770F,
        0x88 => 0xC3FE,
        // Unused halves next to the registers: read as zero.
        0x66 | 0x6A | 0x6E | 0x76 | 0x7A | 0x7E | 0x86 | 0x8A => 0,
        _ => return None,
    })
}

/// Band-limited step table: row `p` holds, per output sample, how much
/// of a unit step starting `p / PHASES` of a sample into the first slot
/// lands in that sample — the per-sample increments of the integrated
/// Blackman-windowed sinc (cutoff 0.45 of the output rate). Rows sum to
/// one, so integrating them gives back the exact level.
fn kernel() -> &'static [[f32; TAPS]; PHASES] {
    static K: OnceLock<Box<[[f32; TAPS]; PHASES]>> = OnceLock::new();
    K.get_or_init(|| {
        use std::f64::consts::PI;
        let fc = 0.45f64;
        let half = (TAPS / 2) as f64;
        let impulse = |x: f64| {
            if x.abs() >= half {
                return 0.0;
            }
            let s = if x == 0.0 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * x).sin() / (PI * x)
            };
            let a = PI * x / half;
            s * (0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos())
        };
        // Running integral on a fine grid over [-half, half] (Simpson).
        const RES: usize = 256;
        let n = TAPS * RES;
        let d = 1.0 / RES as f64;
        let mut integral = vec![0f64; n + 1];
        for j in 0..n {
            let x = -half + j as f64 * d;
            let area = (impulse(x) + 4.0 * impulse(x + d / 2.0) + impulse(x + d)) * d / 6.0;
            integral[j + 1] = integral[j] + area;
        }
        let at = |x: f64| {
            let g = ((x + half) * RES as f64).clamp(0.0, n as f64);
            let j = (g as usize).min(n - 1);
            let f = g - j as f64;
            integral[j] * (1.0 - f) + integral[j + 1] * f
        };
        let mut k = Box::new([[0f32; TAPS]; PHASES]);
        for (p, row) in k.iter_mut().enumerate() {
            let frac = p as f64 / PHASES as f64;
            let mut tmp = [0f64; TAPS];
            for (i, t) in tmp.iter_mut().enumerate() {
                let x = i as f64 - frac - half + 1.0;
                *t = at(x) - at(x - 1.0);
            }
            let sum: f64 = tmp.iter().sum();
            for (o, t) in row.iter_mut().zip(tmp) {
                *o = (t / sum) as f32;
            }
        }
        k
    })
}

/// Advance a countdown `timer` (1..=period) by `n` cycles; returns the
/// number of times it expired.
#[inline]
fn tick_timer(timer: &mut u32, period: u32, n: u32) -> u32 {
    if n < *timer {
        *timer -= n;
        return 0;
    }
    let over = n - *timer;
    *timer = period - over % period;
    over / period + 1
}

#[derive(Clone, Default)]
struct Envelope {
    start: u8,
    up: bool,
    period: u8,
    vol: u8,
    timer: u8,
}

impl Envelope {
    fn set(&mut self, v: u8) {
        self.start = v >> 4;
        self.up = v & 8 != 0;
        self.period = v & 7;
    }

    /// The channel's DAC is powered while the envelope could be audible.
    fn dac(&self) -> bool {
        self.start != 0 || self.up
    }

    fn restart(&mut self) {
        self.vol = self.start;
        self.timer = if self.period == 0 { 8 } else { self.period };
    }

    fn clock(&mut self) {
        if self.period == 0 {
            return;
        }
        self.timer = self.timer.saturating_sub(1);
        if self.timer == 0 {
            self.timer = self.period;
            if self.up && self.vol < 15 {
                self.vol += 1;
            } else if !self.up && self.vol > 0 {
                self.vol -= 1;
            }
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u8(self.start);
        w.bool(self.up);
        w.u8(self.period);
        w.u8(self.vol);
        w.u8(self.timer);
    }

    fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        self.start = r.u8()? & 15;
        self.up = r.bool()?;
        self.period = r.u8()? & 7;
        self.vol = r.u8()? & 15;
        self.timer = r.u8()?;
        Ok(())
    }
}

/// Channels 1 and 2 (channel 2 never touches the sweep fields).
#[derive(Clone, Default)]
struct Square {
    on: bool,
    duty: u8,
    step: u8,
    timer: u32,
    freq: u16,
    len: u16,
    len_on: bool,
    env: Envelope,
    sw_period: u8,
    sw_down: bool,
    sw_shift: u8,
    sw_timer: u8,
    sw_on: bool,
    shadow: u16,
    /// A subtracting sweep calculation ran since the last restart.
    sw_subtracted: bool,
}

impl Square {
    fn period(&self) -> u32 {
        (2048 - self.freq as u32) * 16
    }

    fn advance(&mut self, n: u32) {
        if self.on {
            let p = self.period();
            let k = tick_timer(&mut self.timer, p, n);
            self.step = ((self.step as u32 + k) & 7) as u8;
        }
    }

    /// Signed output in quarter units (±60).
    fn out(&self) -> i32 {
        if !self.on {
            return 0;
        }
        let v = self.env.vol as i32 * 4;
        if (DUTY[self.duty as usize] >> self.step) & 1 != 0 {
            v
        } else {
            -v
        }
    }

    /// Next sweep frequency from the shadow register; an addition past
    /// 2047 silences the channel.
    fn sweep_target(&mut self) -> u16 {
        let d = self.shadow >> self.sw_shift;
        if self.sw_down {
            self.sw_subtracted = true;
            self.shadow - d
        } else {
            let f = self.shadow + d;
            if f > 2047 {
                self.on = false;
            }
            f
        }
    }

    fn restart(&mut self, sweep: bool) {
        self.on = self.env.dac();
        if self.len == 0 {
            self.len = 64;
        }
        self.timer = self.period();
        self.env.restart();
        if sweep {
            self.shadow = self.freq;
            self.sw_timer = if self.sw_period == 0 {
                8
            } else {
                self.sw_period
            };
            self.sw_on = self.sw_period != 0 || self.sw_shift != 0;
            self.sw_subtracted = false;
            if self.sw_shift != 0 {
                self.sweep_target();
            }
        }
    }

    fn clock_sweep(&mut self) {
        self.sw_timer = self.sw_timer.saturating_sub(1);
        if self.sw_timer != 0 {
            return;
        }
        self.sw_timer = if self.sw_period == 0 {
            8
        } else {
            self.sw_period
        };
        if !self.sw_on || self.sw_period == 0 {
            return;
        }
        let f = self.sweep_target();
        if f <= 2047 && self.sw_shift != 0 {
            self.shadow = f;
            self.freq = f;
            self.sweep_target();
        }
    }

    fn clock_len(&mut self) {
        if self.len_on && self.len > 0 {
            self.len -= 1;
            if self.len == 0 {
                self.on = false;
            }
        }
    }

    fn save(&self, w: &mut Writer) {
        w.bool(self.on);
        w.u8(self.duty);
        w.u8(self.step);
        w.u32(self.timer);
        w.u16(self.freq);
        w.u16(self.len);
        w.bool(self.len_on);
        self.env.save(w);
        w.u8(self.sw_period);
        w.bool(self.sw_down);
        w.u8(self.sw_shift);
        w.u8(self.sw_timer);
        w.bool(self.sw_on);
        w.u16(self.shadow);
        w.bool(self.sw_subtracted);
    }

    fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        self.on = r.bool()?;
        self.duty = r.u8()? & 3;
        self.step = r.u8()? & 7;
        let timer = r.u32()?;
        self.freq = r.u16()? & 0x7FF;
        self.timer = timer.clamp(1, self.period());
        self.len = r.u16()?.min(64);
        self.len_on = r.bool()?;
        self.env.load(r)?;
        self.sw_period = r.u8()? & 7;
        self.sw_down = r.bool()?;
        self.sw_shift = r.u8()? & 7;
        self.sw_timer = r.u8()?;
        self.sw_on = r.bool()?;
        self.shadow = r.u16()? & 0x7FF;
        self.sw_subtracted = r.bool()?;
        Ok(())
    }
}

/// Channel 3: 4-bit samples from wave RAM, one or two 32-sample banks.
#[derive(Clone, Default)]
struct Wave {
    on: bool,
    dac: bool,
    two_banks: bool,
    bank: u8,
    pos: u8,
    timer: u32,
    rate: u16,
    len: u16,
    len_on: bool,
    vol: u8,
    force75: bool,
    ram: [[u8; 16]; 2],
}

impl Wave {
    fn period(&self) -> u32 {
        (2048 - self.rate as u32) * 8
    }

    fn advance(&mut self, n: u32) {
        if self.on {
            let p = self.period();
            let k = tick_timer(&mut self.timer, p, n);
            let size = if self.two_banks { 64 } else { 32 };
            self.pos = ((self.pos as u32 + k) % size) as u8;
        }
    }

    /// Current 4-bit sample: playback starts in the selected bank and,
    /// in two-bank mode, continues into the other one. Each byte holds
    /// two samples, upper nibble first.
    fn sample(&self) -> u8 {
        let bank = (self.bank as usize + (self.pos as usize >> 5)) & 1;
        let i = (self.pos & 31) as usize;
        let b = self.ram[bank][i >> 1];
        if i & 1 == 0 { b >> 4 } else { b & 15 }
    }

    /// Signed output in quarter units (±60): 0 / 100 / 50 / 25 %, or 75 %
    /// when forced.
    fn out(&self) -> i32 {
        if !self.on {
            return 0;
        }
        let k = if self.force75 {
            3
        } else {
            [0, 4, 2, 1][self.vol as usize]
        };
        (2 * self.sample() as i32 - 15) * k
    }

    fn restart(&mut self) {
        self.on = self.dac;
        if self.len == 0 {
            self.len = 256;
        }
        self.pos = 0;
        self.timer = self.period();
    }

    fn clock_len(&mut self) {
        if self.len_on && self.len > 0 {
            self.len -= 1;
            if self.len == 0 {
                self.on = false;
            }
        }
    }

    fn save(&self, w: &mut Writer) {
        w.bool(self.on);
        w.bool(self.dac);
        w.bool(self.two_banks);
        w.u8(self.bank);
        w.u8(self.pos);
        w.u32(self.timer);
        w.u16(self.rate);
        w.u16(self.len);
        w.bool(self.len_on);
        w.u8(self.vol);
        w.bool(self.force75);
        w.bytes(&self.ram[0]);
        w.bytes(&self.ram[1]);
    }

    fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        self.on = r.bool()?;
        self.dac = r.bool()?;
        self.two_banks = r.bool()?;
        self.bank = r.u8()? & 1;
        self.pos = r.u8()? & 63;
        let timer = r.u32()?;
        self.rate = r.u16()? & 0x7FF;
        self.timer = timer.clamp(1, self.period());
        self.len = r.u16()?.min(256);
        self.len_on = r.bool()?;
        self.vol = r.u8()? & 3;
        self.force75 = r.bool()?;
        r.bytes_into(&mut self.ram[0])?;
        r.bytes_into(&mut self.ram[1])?;
        Ok(())
    }
}

/// One LFSR clock: shift right, on carry XOR the tap constant (0x60 for
/// the 7-bit mode, 0x6000 for 15 bits). Returns the new register and
/// whether the output is high (the carry).
#[inline]
fn lfsr_step(x: u16, narrow: bool) -> (u16, bool) {
    let carry = x & 1 != 0;
    let mut x = x >> 1;
    if carry {
        x ^= if narrow { 0x60 } else { 0x6000 };
    }
    (x, carry)
}

/// Channel 4: LFSR noise.
#[derive(Clone, Default)]
struct Noise {
    on: bool,
    high: bool,
    lfsr: u16,
    narrow: bool,
    ratio: u8,
    shift: u8,
    timer: u32,
    len: u16,
    len_on: bool,
    env: Envelope,
}

impl Noise {
    /// Cycles per LFSR clock: 524288 Hz / r / 2^(s+1), r = 0 as 0.5.
    fn period(&self) -> u32 {
        let r = if self.ratio == 0 {
            32
        } else {
            64 * self.ratio as u32
        };
        r << self.shift
    }

    fn advance(&mut self, n: u32) {
        // Shift clock 14 and 15 are prohibited: the LFSR stops.
        if !self.on || self.shift >= 14 {
            return;
        }
        let p = self.period();
        // `run` hands out at most 512 cycles: <= 16 clocks here.
        for _ in 0..tick_timer(&mut self.timer, p, n) {
            let (x, h) = lfsr_step(self.lfsr, self.narrow);
            self.lfsr = x;
            self.high = h;
        }
    }

    fn out(&self) -> i32 {
        if !self.on {
            return 0;
        }
        let v = self.env.vol as i32 * 4;
        if self.high { v } else { -v }
    }

    fn restart(&mut self) {
        self.on = self.env.dac();
        if self.len == 0 {
            self.len = 64;
        }
        self.lfsr = if self.narrow { 0x40 } else { 0x4000 };
        self.high = false;
        self.timer = self.period();
        self.env.restart();
    }

    fn clock_len(&mut self) {
        if self.len_on && self.len > 0 {
            self.len -= 1;
            if self.len == 0 {
                self.on = false;
            }
        }
    }

    fn save(&self, w: &mut Writer) {
        w.bool(self.on);
        w.bool(self.high);
        w.u16(self.lfsr);
        w.bool(self.narrow);
        w.u8(self.ratio);
        w.u8(self.shift);
        w.u32(self.timer);
        w.u16(self.len);
        w.bool(self.len_on);
        self.env.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        self.on = r.bool()?;
        self.high = r.bool()?;
        self.lfsr = r.u16()? & 0x7FFF;
        self.narrow = r.bool()?;
        self.ratio = r.u8()? & 7;
        self.shift = r.u8()? & 15;
        self.timer = r.u32()?.clamp(1, self.period());
        self.len = r.u16()?.min(64);
        self.len_on = r.bool()?;
        self.env.load(r)
    }
}

/// Direct-sound FIFO: 32 signed 8-bit samples.
#[derive(Clone, Default)]
struct Fifo {
    buf: [u8; 32],
    head: u8,
    len: u8,
    /// Sample currently on the output.
    sample: i8,
}

impl Fifo {
    fn push(&mut self, v: u8) {
        // A push into a full FIFO is dropped.
        if self.len < 32 {
            self.buf[((self.head + self.len) & 31) as usize] = v;
            self.len += 1;
        }
    }

    /// Next sample to the output; an empty FIFO keeps the last one.
    fn pop(&mut self) {
        if self.len > 0 {
            self.sample = self.buf[self.head as usize] as i8;
            self.head = (self.head + 1) & 31;
            self.len -= 1;
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.sample = 0;
    }

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.buf);
        w.u8(self.head);
        w.u8(self.len);
        w.u8(self.sample as u8);
    }

    fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        r.bytes_into(&mut self.buf)?;
        self.head = r.u8()? & 31;
        self.len = r.u8()?.min(32);
        self.sample = r.u8()? as i8;
        Ok(())
    }
}

/// Staircase -> 48 kHz with band-limited steps, then a DC blocker.
#[derive(Clone)]
struct Synth {
    kernel: &'static [[f32; TAPS]; PHASES],
    /// Time since the ring head's sample, in output samples << 32.
    time: u64,
    head: usize,
    ring: [[f32; RING]; 2],
    integ: [f32; 2],
    /// Last level fed in, centered (10-bit level - MID).
    level: [i32; 2],
    dc_in: [f32; 2],
    dc_out: [f32; 2],
}

impl Synth {
    fn new() -> Synth {
        Synth {
            kernel: kernel(),
            time: 0,
            head: 0,
            ring: [[0.0; RING]; 2],
            integ: [0.0; 2],
            level: [0; 2],
            dc_in: [0.0; 2],
            dc_out: [0.0; 2],
        }
    }

    /// Set the output level of both sides at the current time.
    fn set(&mut self, lv: [i32; 2]) {
        let at = (self.time >> 32) as usize;
        let phase = ((self.time >> (32 - 6)) as usize) & (PHASES - 1);
        let k = &self.kernel[phase];
        for (side, &v) in lv.iter().enumerate() {
            let d = v - self.level[side];
            if d == 0 {
                continue;
            }
            self.level[side] = v;
            let d = d as f32;
            let ring = &mut self.ring[side];
            for (i, &c) in k.iter().enumerate() {
                ring[(self.head + at + i) & (RING - 1)] += d * c;
            }
        }
    }

    /// Move time forward; every output sample no later step can reach
    /// any more is integrated and emitted.
    fn advance(&mut self, cycles: u32, out: &mut Vec<i16>) {
        self.time += cycles as u64 * OUT_PER_CYCLE;
        while self.time >= 1 << 32 {
            self.time -= 1 << 32;
            for side in 0..2 {
                let slot = &mut self.ring[side][self.head];
                self.integ[side] += *slot;
                *slot = 0.0;
                let x = self.integ[side];
                let y = x - self.dc_in[side] + DC_POLE * self.dc_out[side];
                self.dc_in[side] = x;
                self.dc_out[side] = y;
                out.push((y * GAIN).round().clamp(-32768.0, 32767.0) as i16);
            }
            self.head = (self.head + 1) & (RING - 1);
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u64(self.time);
        w.u32(self.head as u32);
        for side in 0..2 {
            for f in &self.ring[side] {
                w.u32(f.to_bits());
            }
            w.u32(self.integ[side].to_bits());
            w.i32(self.level[side]);
            w.u32(self.dc_in[side].to_bits());
            w.u32(self.dc_out[side].to_bits());
        }
    }

    fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        self.time = r.u64()?.min(1 << 32);
        self.head = r.u32()? as usize & (RING - 1);
        for side in 0..2 {
            for f in self.ring[side].iter_mut() {
                *f = f32::from_bits(r.u32()?);
            }
            self.integ[side] = f32::from_bits(r.u32()?);
            self.level[side] = r.i32()?;
            self.dc_in[side] = f32::from_bits(r.u32()?);
            self.dc_out[side] = f32::from_bits(r.u32()?);
        }
        Ok(())
    }
}

pub struct Apu {
    /// Raw register bytes 0x60..=0x8F as written (reads apply masks).
    reg: [u8; REG_LEN],
    master: bool,
    sq: [Square; 2],
    wave: Wave,
    noise: Noise,
    fifo: [Fifo; 2],
    seq_step: u8,
    seq_left: u32,
    /// Cycles to the next PWM sample point.
    pwm_left: u32,
    synth: Synth,
    out: Vec<i16>,
}

impl Default for Apu {
    fn default() -> Self {
        Self::new()
    }
}

impl Apu {
    pub fn new() -> Apu {
        let mut apu = Apu {
            reg: [0; REG_LEN],
            master: false,
            sq: Default::default(),
            wave: Wave::default(),
            noise: Noise::default(),
            fifo: Default::default(),
            seq_step: 0,
            seq_left: SEQ_CYCLES,
            pwm_left: 512,
            synth: Synth::new(),
            out: Vec::new(),
        };
        // SOUNDBIAS at the midpoint (level 0x100 in bits 1-9), the value
        // the boot code leaves there.
        apu.reg[(0x89 - REG_BASE) as usize] = 0x02;
        apu
    }

    fn reg16(&self, off: u32) -> u16 {
        let i = (off - REG_BASE) as usize;
        self.reg[i] as u16 | (self.reg[i + 1] as u16) << 8
    }

    /// Halfword read of sound register `off` (address - 0x0400_0000,
    /// even, 0x60..=0xAE). None: write-only / unused (the bus answers).
    pub fn read16(&self, off: u32) -> Option<u16> {
        match off {
            0x84 => {
                let mut v = (self.master as u16) << 7;
                v |= self.sq[0].on as u16;
                v |= (self.sq[1].on as u16) << 1;
                v |= (self.wave.on as u16) << 2;
                v |= (self.noise.on as u16) << 3;
                Some(v)
            }
            0x90..=0x9F => {
                // The CPU sees the bank that is NOT selected for playback.
                let bank = &self.wave.ram[(self.wave.bank ^ 1) as usize];
                let i = (off & 0xE) as usize;
                Some(bank[i] as u16 | (bank[i + 1] as u16) << 8)
            }
            0x60..=0x8A => read_mask(off).map(|m| self.reg16(off) & m),
            _ => None,
        }
    }

    /// Byte write to sound register `off` (0x60..=0xAF). Wider CPU writes
    /// arrive as bytes in ascending address order; a byte written to
    /// FIFO A (0xA0..=0xA3) or B (0xA4..=0xA7) is pushed to that FIFO.
    pub fn write8(&mut self, off: u32, v: u8) {
        match off {
            0x60..=0x81 => {
                // PSG registers are locked while the master enable is off.
                if self.master {
                    self.reg[(off - REG_BASE) as usize] = v;
                    self.write_psg(off, v);
                }
            }
            0x82 => self.reg[0x22] = v,
            0x83 => {
                if v & 0x08 != 0 {
                    self.fifo[0].reset();
                }
                if v & 0x80 != 0 {
                    self.fifo[1].reset();
                }
                self.reg[0x23] = v & 0x77;
            }
            0x84 => {
                let on = v & 0x80 != 0;
                if on && !self.master {
                    self.seq_step = 0;
                    self.seq_left = SEQ_CYCLES;
                } else if !on && self.master {
                    self.power_off();
                }
                self.master = on;
                self.reg[0x24] = v & 0x80;
            }
            0x88 | 0x89 => self.reg[(off - REG_BASE) as usize] = v,
            0x90..=0x9F => {
                let bank = (self.wave.bank ^ 1) as usize;
                self.wave.ram[bank][(off & 0xF) as usize] = v;
            }
            0xA0..=0xA3 => self.fifo[0].push(v),
            0xA4..=0xA7 => self.fifo[1].push(v),
            _ => {}
        }
    }

    /// Master enable off: every PSG register 0x60..=0x81 reads zero again
    /// and the channels stop. Wave RAM is kept.
    fn power_off(&mut self) {
        self.reg[..0x22].fill(0);
        let ram = self.wave.ram;
        self.sq = Default::default();
        self.wave = Wave {
            ram,
            ..Wave::default()
        };
        self.noise = Noise::default();
    }

    fn write_psg(&mut self, off: u32, v: u8) {
        match off {
            0x60 => {
                let s = &mut self.sq[0];
                s.sw_shift = v & 7;
                let down = v & 8 != 0;
                // Leaving subtract mode after a subtracting calculation
                // silences the channel.
                if s.sw_down && !down && s.sw_subtracted {
                    s.on = false;
                }
                s.sw_down = down;
                s.sw_period = (v >> 4) & 7;
            }
            0x62 | 0x68 => {
                let s = &mut self.sq[(off == 0x68) as usize];
                s.len = 64 - (v & 63) as u16;
                s.duty = v >> 6;
            }
            0x63 | 0x69 => {
                let s = &mut self.sq[(off == 0x69) as usize];
                s.env.set(v);
                if !s.env.dac() {
                    s.on = false;
                }
            }
            0x64 | 0x6C => {
                let s = &mut self.sq[(off == 0x6C) as usize];
                s.freq = (s.freq & 0x700) | v as u16;
            }
            0x65 | 0x6D => {
                let ch = (off == 0x6D) as usize;
                let s = &mut self.sq[ch];
                s.freq = (s.freq & 0xFF) | ((v & 7) as u16) << 8;
                s.len_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    s.restart(ch == 0);
                }
            }
            0x70 => {
                let w = &mut self.wave;
                w.two_banks = v & 0x20 != 0;
                w.bank = (v >> 6) & 1;
                w.dac = v & 0x80 != 0;
                if !w.dac {
                    w.on = false;
                }
            }
            0x72 => self.wave.len = 256 - v as u16,
            0x73 => {
                self.wave.vol = (v >> 5) & 3;
                self.wave.force75 = v & 0x80 != 0;
            }
            0x74 => self.wave.rate = (self.wave.rate & 0x700) | v as u16,
            0x75 => {
                let w = &mut self.wave;
                w.rate = (w.rate & 0xFF) | ((v & 7) as u16) << 8;
                w.len_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    w.restart();
                }
            }
            0x78 => self.noise.len = 64 - (v & 63) as u16,
            0x79 => {
                self.noise.env.set(v);
                if !self.noise.env.dac() {
                    self.noise.on = false;
                }
            }
            0x7C => {
                self.noise.ratio = v & 7;
                self.noise.narrow = v & 8 != 0;
                self.noise.shift = v >> 4;
            }
            0x7D => {
                self.noise.len_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    self.noise.restart();
                }
            }
            _ => {}
        }
    }

    /// Timer `timer` (0..=3) overflowed. Returns the FIFOs that now ask
    /// for a DMA refill: bit 0 = A, bit 1 = B.
    pub fn timer_overflow(&mut self, timer: usize) -> u8 {
        if !self.master || timer > 1 {
            return 0;
        }
        let cnt = self.reg16(0x82);
        let mut want = 0;
        for (i, f) in self.fifo.iter_mut().enumerate() {
            let sel = (cnt >> (10 + 4 * i)) & 1;
            if sel as usize == timer {
                f.pop();
                // Refill once only 4 words (16 bytes) or fewer are left.
                if f.len <= 16 {
                    want |= 1 << i;
                }
            }
        }
        want
    }

    /// Advance by `cycles` CPU cycles.
    pub fn run(&mut self, cycles: u32) {
        let mut left = cycles;
        while left > 0 {
            let n = left.min(self.seq_left).min(self.pwm_left);
            if self.master {
                self.sq[0].advance(n);
                self.sq[1].advance(n);
                self.wave.advance(n);
                self.noise.advance(n);
            }
            self.synth.advance(n, &mut self.out);
            left -= n;
            self.seq_left -= n;
            if self.seq_left == 0 {
                self.seq_left = SEQ_CYCLES;
                if self.master {
                    self.sequencer_step();
                }
            }
            self.pwm_left -= n;
            if self.pwm_left == 0 {
                let res = self.reg[0x29] >> 6;
                self.pwm_left = 512 >> res;
                let lv = self.levels();
                self.synth.set([lv[0] - MID, lv[1] - MID]);
            }
        }
    }

    fn sequencer_step(&mut self) {
        let step = self.seq_step;
        self.seq_step = (step + 1) & 7;
        if step & 1 == 0 {
            self.sq[0].clock_len();
            self.sq[1].clock_len();
            self.wave.clock_len();
            self.noise.clock_len();
        }
        if step == 2 || step == 6 {
            self.sq[0].clock_sweep();
        }
        if step == 7 {
            self.sq[0].env.clock();
            self.sq[1].env.clock();
            self.noise.env.clock();
        }
    }

    /// Mixer output [left, right] as the 10-bit PWM level (bias included,
    /// clamped to 0..=0x3FF, quantized to the SOUNDBIAS resolution).
    fn levels(&self) -> [i32; 2] {
        let bias = self.reg16(0x88);
        let mut lv = [(bias & 0x3FE) as i32; 2];
        if self.master {
            let ch = [
                self.sq[0].out(),
                self.sq[1].out(),
                self.wave.out(),
                self.noise.out(),
            ];
            let cl = self.reg16(0x80);
            let ch_ = self.reg16(0x82);
            // Quarter units -> 10-bit units, then 25% / 50% / 100%
            // (3 is prohibited; it is taken as 100%).
            let psg_shift = match ch_ & 3 {
                0 => 4,
                1 => 3,
                _ => 2,
            };
            let gain = |bit: u16| if ch_ & bit != 0 { 4 } else { 2 };
            let a = self.fifo[0].sample as i32 * gain(4);
            let b = self.fifo[1].sample as i32 * gain(8);
            for (side, l) in lv.iter_mut().enumerate() {
                // side 0 = left, 1 = right
                let (vol, en, a_bit, b_bit) = if side == 0 {
                    ((cl >> 4) & 7, (cl >> 12) & 15, 0x200, 0x2000)
                } else {
                    (cl & 7, (cl >> 8) & 15, 0x100, 0x1000)
                };
                let mut s = 0;
                for (i, &c) in ch.iter().enumerate() {
                    if en >> i & 1 != 0 {
                        s += c;
                    }
                }
                *l += (s * (vol as i32 + 1)) >> psg_shift;
                if ch_ & a_bit != 0 {
                    *l += a;
                }
                if ch_ & b_bit != 0 {
                    *l += b;
                }
            }
        }
        let drop = 1 + (bias >> 14) as i32;
        lv.map(|l| (l.clamp(0, 0x3FF) >> drop) << drop)
    }

    /// Move the samples produced so far (interleaved L/R) to `out`.
    pub fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.out);
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(1); // layout version
        w.bytes(&self.reg);
        w.bool(self.master);
        self.sq[0].save(w);
        self.sq[1].save(w);
        self.wave.save(w);
        self.noise.save(w);
        self.fifo[0].save(w);
        self.fifo[1].save(w);
        w.u8(self.seq_step);
        w.u32(self.seq_left);
        w.u32(self.pwm_left);
        self.synth.save(w);
    }

    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        if r.u8()? != 1 {
            return Err("unsupported GBA sound state".into());
        }
        r.bytes_into(&mut self.reg)?;
        self.master = r.bool()?;
        self.sq[0].load(r)?;
        self.sq[1].load(r)?;
        self.wave.load(r)?;
        self.noise.load(r)?;
        self.fifo[0].load(r)?;
        self.fifo[1].load(r)?;
        self.seq_step = r.u8()? & 7;
        self.seq_left = r.u32()?.clamp(1, SEQ_CYCLES);
        self.pwm_left = r.u32()?.clamp(1, 512);
        self.synth.load(r)?;
        self.out.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w16(a: &mut Apu, off: u32, v: u16) {
        a.write8(off, v as u8);
        a.write8(off + 1, (v >> 8) as u8);
    }

    /// Master on, all four PSG channels to both sides at full volume.
    fn powered() -> Apu {
        let mut a = Apu::new();
        a.write8(0x84, 0x80);
        w16(&mut a, 0x80, 0xFF77);
        w16(&mut a, 0x82, 0x0002);
        a
    }

    fn left(samples: &[i16]) -> Vec<i16> {
        samples.chunks(2).map(|c| c[0]).collect()
    }

    fn run_take(a: &mut Apu, cycles: u32) -> Vec<i16> {
        let mut rest = cycles;
        while rest > 0 {
            let n = rest.min(997);
            a.run(n);
            rest -= n;
        }
        let mut v = Vec::new();
        a.take_audio(&mut v);
        v
    }

    /// Rising crossings of the midpoint (with hysteresis) and the share
    /// of samples above it.
    fn analyze(x: &[i16]) -> (usize, f64) {
        let lo = *x.iter().min().unwrap() as f64;
        let hi = *x.iter().max().unwrap() as f64;
        let mid = (lo + hi) / 2.0;
        let hyst = (hi - lo) / 4.0;
        let mut high = x[0] as f64 > mid;
        let mut rises = 0;
        for &s in x {
            let s = s as f64;
            if !high && s > mid + hyst {
                high = true;
                rises += 1;
            } else if high && s < mid - hyst {
                high = false;
            }
        }
        let above = x.iter().filter(|&&s| s as f64 > mid).count();
        (rises, above as f64 / x.len() as f64)
    }

    fn start_square2(a: &mut Apu, duty: u8, freq: u16) {
        a.write8(0x68, duty << 6);
        a.write8(0x69, 0xF0);
        w16(a, 0x6C, 0x8000 | freq);
    }

    #[test]
    fn register_read_masks() {
        let mut a = Apu::new();
        a.write8(0x84, 0x80);
        for off in 0x60..=0x8B {
            if off != 0x84 && off != 0x85 {
                a.write8(off, 0xFF);
            }
        }
        let expect = [
            (0x60, 0x007F),
            (0x62, 0xFFC0),
            (0x64, 0x4000),
            (0x66, 0),
            (0x68, 0xFFC0),
            (0x6A, 0),
            (0x6C, 0x4000),
            (0x6E, 0),
            (0x70, 0x00E0),
            (0x72, 0xE000),
            (0x74, 0x4000),
            (0x76, 0),
            (0x78, 0xFF00),
            (0x7A, 0),
            (0x7C, 0x40FF),
            (0x7E, 0),
            (0x80, 0xFF77),
            (0x82, 0x770F),
            (0x86, 0),
            (0x88, 0xC3FE),
            (0x8A, 0),
        ];
        for (off, m) in expect {
            assert_eq!(a.read16(off), Some(m), "read {off:#x}");
        }
        assert_eq!(a.read16(0x84).unwrap() & 0xFFF0, 0x0080);
        for off in [0x8C, 0x8E, 0xA0, 0xA2, 0xA4, 0xA6, 0xA8, 0xAE] {
            assert_eq!(a.read16(off), None, "read {off:#x}");
        }
        assert_eq!(Apu::new().read16(0x88), Some(0x0200));
    }

    #[test]
    fn status_bits_follow_channels() {
        let mut a = powered();
        assert_eq!(a.read16(0x84), Some(0x80));
        start_square2(&mut a, 2, 1000);
        assert_eq!(a.read16(0x84), Some(0x82));
        a.write8(0x79, 0xF0);
        a.write8(0x7D, 0x80);
        assert_eq!(a.read16(0x84), Some(0x8A));
        // DAC off (volume 0, decreasing) silences channel 2.
        a.write8(0x69, 0x00);
        assert_eq!(a.read16(0x84), Some(0x88));
        // Writes to the status bits do nothing.
        a.write8(0x84, 0x8F);
        assert_eq!(a.read16(0x84), Some(0x88));
    }

    #[test]
    fn square_frequency_and_duty_from_output() {
        for (freq, hz) in [(1792u16, 512usize), (2016, 4096)] {
            for duty in 0..4u8 {
                let mut a = powered();
                start_square2(&mut a, duty, freq);
                run_take(&mut a, CPU_HZ / 4); // let the DC blocker settle
                let s = left(&run_take(&mut a, CPU_HZ / 2));
                let (rises, share) = analyze(&s);
                assert!(
                    (rises as isize - hz as isize / 2).abs() <= 1,
                    "{hz} Hz: {rises}"
                );
                let want = [0.125, 0.25, 0.5, 0.75][duty as usize];
                assert!((share - want).abs() < 0.03, "{hz} Hz duty {duty}: {share}");
            }
        }
    }

    #[test]
    fn ultrasonic_tone_is_filtered() {
        // 131 kHz square at the 262 kHz PWM rate: nothing audible may
        // come out of the resampler.
        let mut a = powered();
        w16(&mut a, 0x88, 0xC200);
        start_square2(&mut a, 2, 2047);
        run_take(&mut a, CPU_HZ / 4);
        let s = left(&run_take(&mut a, CPU_HZ / 8));
        let peak = s.iter().map(|&v| (v as i32).abs()).max().unwrap();
        assert!(peak < 300, "ultrasonic tone leaked: {peak}");
    }

    #[test]
    fn envelope_steps() {
        let mut a = powered();
        a.write8(0x68, 0x80);
        a.write8(0x69, 0xF1); // volume 15, decrease, 1/64 s
        w16(&mut a, 0x6C, 0x8000 | 1000);
        assert_eq!(a.sq[1].env.vol, 15);
        a.run(8 * SEQ_CYCLES);
        assert_eq!(a.sq[1].env.vol, 14);
        a.run(8 * SEQ_CYCLES * 3);
        assert_eq!(a.sq[1].env.vol, 11);
        // Period 3, increasing from 2.
        a.write8(0x69, 0x2B);
        w16(&mut a, 0x6C, 0x8000 | 1000);
        a.run(8 * SEQ_CYCLES * 3);
        assert_eq!(a.sq[1].env.vol, 3);
        a.run(8 * SEQ_CYCLES * 3 * 20);
        assert_eq!(a.sq[1].env.vol, 15);
        // Period 0: no change.
        a.write8(0x69, 0x70);
        w16(&mut a, 0x6C, 0x8000 | 1000);
        a.run(8 * SEQ_CYCLES * 4);
        assert_eq!(a.sq[1].env.vol, 7);
    }

    #[test]
    fn length_counter_expires() {
        let mut a = powered();
        a.write8(0x68, 60); // 4 length clocks
        a.write8(0x69, 0xF0);
        w16(&mut a, 0x6C, 0xC000 | 1000);
        a.run(6 * SEQ_CYCLES); // steps 0, 2, 4 -> 3 clocks
        assert!(a.sq[1].on);
        a.run(2 * SEQ_CYCLES); // step 6
        assert!(!a.sq[1].on);
        assert_eq!(a.read16(0x84).unwrap() & 2, 0);
        // Without the length enable the channel keeps playing.
        a.write8(0x68, 63);
        w16(&mut a, 0x6C, 0x8000 | 1000);
        a.run(64 * SEQ_CYCLES);
        assert!(a.sq[1].on);
        // Wave length: 256 - n.
        a.write8(0x70, 0x80);
        a.write8(0x72, 254);
        w16(&mut a, 0x74, 0xC000 | 1000);
        a.run(2 * SEQ_CYCLES);
        assert!(a.wave.on);
        a.run(2 * SEQ_CYCLES);
        assert!(!a.wave.on);
        // Noise: same 64 - n as the squares.
        a.write8(0x78, 63);
        a.write8(0x79, 0xF0);
        a.write8(0x7D, 0xC0);
        assert!(a.noise.on);
        a.run(2 * SEQ_CYCLES);
        assert!(!a.noise.on);
    }

    #[test]
    fn sweep_up_down_and_overflow() {
        let mut a = powered();
        a.write8(0x60, 0x12); // period 1, add, shift 2
        a.write8(0x63, 0xF0);
        w16(&mut a, 0x64, 0x8000 | 512);
        a.run(3 * SEQ_CYCLES); // steps 0..=2: one sweep clock
        assert_eq!(a.sq[0].freq, 640);
        a.run(4 * SEQ_CYCLES); // step 6
        assert_eq!(a.sq[0].freq, 800);
        assert!(a.sq[0].on);

        // Overflow found already by the restart calculation.
        a.write8(0x60, 0x11);
        w16(&mut a, 0x64, 0x8000 | 1500);
        assert!(!a.sq[0].on);

        // Overflow found by the second calculation after an update.
        a.write8(0x60, 0x11);
        w16(&mut a, 0x64, 0x8000 | 1000);
        assert!(a.sq[0].on);
        a.run(8 * SEQ_CYCLES);
        assert_eq!(a.sq[0].freq, 1500);
        assert!(!a.sq[0].on);

        // Subtract.
        a.write8(0x60, 0x19);
        w16(&mut a, 0x64, 0x8000 | 1024);
        assert!(a.sq[0].on);
        a.run(8 * SEQ_CYCLES);
        assert_eq!(a.sq[0].freq, 256);
        assert!(a.sq[0].on);
        // Back to add mode after a subtraction: channel off.
        a.write8(0x60, 0x11);
        assert!(!a.sq[0].on);

        // Shift 0 never changes the frequency.
        a.write8(0x60, 0x10);
        w16(&mut a, 0x64, 0x8000 | 700);
        a.run(16 * SEQ_CYCLES);
        assert_eq!(a.sq[0].freq, 700);
        assert!(a.sq[0].on);
    }

    #[test]
    fn wave_playback_and_banks() {
        let mut a = powered();
        // Bank 1 selected -> the CPU writes bank 0: samples 0, 1, .., 15.
        a.write8(0x70, 0x40);
        for i in 0..16u32 {
            a.write8(0x90 + i, ((((2 * i) % 16) << 4) | ((2 * i + 1) % 16)) as u8);
        }
        // Bank 0 selected -> the CPU writes bank 1: samples 15, 14, .., 0.
        a.write8(0x70, 0x00);
        for i in 0..16u32 {
            a.write8(
                0x90 + i,
                (((15 - (2 * i) % 16) << 4) | (15 - (2 * i + 1) % 16)) as u8,
            );
        }
        assert_eq!(a.wave.ram[0][0], 0x01);
        assert_eq!(a.wave.ram[1][0], 0xFE);
        assert_eq!(a.read16(0x90), Some(u16::from_le_bytes([0xFE, 0xDC])));

        // One bank (bank 0), 8 cycles per sample.
        a.write8(0x70, 0x80);
        a.write8(0x73, 0x20);
        w16(&mut a, 0x74, 0x8000 | 2047);
        let mut got = Vec::new();
        for _ in 0..40 {
            got.push(a.wave.sample());
            a.run(8);
        }
        let want: Vec<u8> = (0..40).map(|i| (i % 16) as u8).collect();
        assert_eq!(got, want);

        // Two banks starting at bank 1: bank 1, then bank 0, then wrap.
        a.write8(0x70, 0xE0);
        w16(&mut a, 0x74, 0x8000 | 2047);
        let mut got = Vec::new();
        for _ in 0..64 {
            got.push(a.wave.sample());
            a.run(8);
        }
        let mut want: Vec<u8> = (0..32).map(|i| (15 - i % 16) as u8).collect();
        want.extend((0..32).map(|i| (i % 16) as u8));
        assert_eq!(got, want);
        assert_eq!(a.wave.sample(), 15, "wraps to the start bank");
        // The CPU now addresses bank 0.
        assert_eq!(a.read16(0x90), Some(u16::from_le_bytes([0x01, 0x23])));

        // Sample rate: 2097152 / (2048 - n) Hz -> (2048 - n) * 8 cycles.
        w16(&mut a, 0x74, 0x8000 | 2000);
        a.run(48 * 8 * 5 - 1);
        assert_eq!(a.wave.pos, 4);
        a.run(1);
        assert_eq!(a.wave.pos, 5);
    }

    #[test]
    fn wave_volume_codes() {
        let mut a = powered();
        a.write8(0x70, 0x40);
        for i in 0..16 {
            a.write8(0x90 + i, 0xFF);
        }
        a.write8(0x70, 0x80);
        w16(&mut a, 0x74, 0x8000 | 1);
        for (code, want) in [
            (0x00u8, 0),
            (0x20, 60),
            (0x40, 30),
            (0x60, 15),
            (0x80, 45),
            (0xA0, 45),
        ] {
            a.write8(0x73, code);
            assert_eq!(a.wave.out(), want, "code {code:#x}");
        }
        // DAC off stops the channel.
        a.write8(0x70, 0x00);
        assert!(!a.wave.on);
    }

    #[test]
    fn noise_lfsr_sequences() {
        for (narrow, start, cycle) in [(true, 0x40u16, 127usize), (false, 0x4000, 32767)] {
            let mut x = start;
            let mut highs = 0;
            for i in 1..=cycle {
                let (n, h) = lfsr_step(x, narrow);
                x = n;
                highs += h as usize;
                if i < cycle {
                    assert_ne!(x, start, "early repeat at {i}");
                }
            }
            assert_eq!(x, start);
            // A maximal-length sequence is high on 2^(n-1) of its steps.
            assert_eq!(highs, cycle.div_ceil(2));
        }
        // From 0x40 the first carry comes when bit 6 reaches bit 0.
        let mut x = 0x40;
        let mut bits = Vec::new();
        for _ in 0..8 {
            let (n, h) = lfsr_step(x, true);
            x = n;
            bits.push(h);
        }
        assert_eq!(
            bits,
            [false, false, false, false, false, false, true, false]
        );
        assert_eq!(x, 0x30);
    }

    #[test]
    fn noise_channel_clock_rate() {
        let mut a = powered();
        a.write8(0x79, 0xF0);
        // r = 1, 7-bit, s = 2: 524288 / 1 / 8 = 65536 Hz -> 256 cycles.
        a.write8(0x7C, 0x29);
        a.write8(0x7D, 0x80);
        assert_eq!(a.noise.lfsr, 0x40);
        let mut x = 0x40;
        for _ in 0..10 {
            x = lfsr_step(x, true).0;
        }
        a.run(256 * 10);
        assert_eq!(a.noise.lfsr, x);
        // r = 0 counts as 0.5: 32 << s cycles.
        a.write8(0x7C, 0x00);
        a.write8(0x7D, 0x80);
        assert_eq!(a.noise.lfsr, 0x4000);
        let mut x = 0x4000;
        for _ in 0..100 {
            x = lfsr_step(x, false).0;
        }
        a.run(32 * 100);
        assert_eq!(a.noise.lfsr, x);
        // Shift 14/15: frozen.
        a.write8(0x7C, 0xE0);
        a.write8(0x7D, 0x80);
        a.run(100_000);
        assert_eq!(a.noise.lfsr, 0x4000);
    }

    #[test]
    fn fifo_push_pop_and_refill_threshold() {
        let mut a = powered();
        // A on timer 0, B on timer 1.
        w16(&mut a, 0x82, 0x4000 | 0x0002);
        for i in 0..32u32 {
            a.write8(0xA0 + (i & 3), i as u8);
        }
        a.write8(0xA0, 0x7F); // full: dropped
        assert_eq!(a.fifo[0].len, 32);
        let mut first_request = None;
        for i in 0..20 {
            let m = a.timer_overflow(0);
            assert_eq!(a.fifo[0].sample, i as i8);
            if m & 1 != 0 && first_request.is_none() {
                first_request = Some(i);
            }
            assert_eq!(m & 2, 0, "B is on timer 1");
        }
        // The 16th pop leaves 16 bytes (4 words): refill.
        assert_eq!(first_request, Some(15));
        // Timer 1 drives B only; an empty B keeps asking.
        assert_eq!(a.timer_overflow(1), 2);
        assert_eq!(a.timer_overflow(2), 0);
        // An empty FIFO holds its last sample.
        let mut b = powered();
        b.write8(0xA4, 0x90);
        w16(&mut b, 0x82, 0x4000);
        b.timer_overflow(1);
        b.timer_overflow(1);
        assert_eq!(b.fifo[1].sample, 0x90u8 as i8);
        // Master off: no pops, no requests.
        b.write8(0x84, 0);
        b.write8(0xA4, 0x10);
        assert_eq!(b.timer_overflow(1), 0);
        assert_eq!(b.fifo[1].sample, 0x90u8 as i8);
    }

    #[test]
    fn fifo_reset_bits() {
        let mut a = powered();
        for i in 0..8 {
            a.write8(0xA0 + (i & 3), 5);
            a.write8(0xA4 + (i & 3), 6);
        }
        a.timer_overflow(0);
        a.write8(0x83, 0x08); // reset A
        assert_eq!(a.fifo[0].len, 0);
        assert_eq!(a.fifo[0].sample, 0);
        assert_eq!(a.fifo[1].len, 7);
        a.write8(0x83, 0x80); // reset B
        assert_eq!(a.fifo[1].len, 0);
        assert_eq!(a.read16(0x82).unwrap() & 0x8800, 0);
    }

    #[test]
    fn master_off_clears_and_locks_psg() {
        let mut a = powered();
        a.write8(0x70, 0x40);
        a.write8(0x90, 0xAB);
        start_square2(&mut a, 2, 1000);
        a.write8(0x60, 0x77);
        w16(&mut a, 0x82, 0x0F0F);
        a.write8(0x84, 0x00);
        for off in (0x60..=0x80).step_by(2) {
            assert_eq!(a.read16(off).unwrap_or(0), 0, "{off:#x}");
        }
        assert_eq!(a.read16(0x84), Some(0));
        assert!(!a.sq[1].on);
        // Locked while off.
        a.write8(0x62, 0xC0);
        a.write8(0x80, 0x77);
        assert_eq!(a.read16(0x62), Some(0));
        assert_eq!(a.read16(0x80), Some(0));
        // SOUNDCNT_H and SOUNDBIAS stay accessible; wave RAM survives.
        assert_eq!(a.read16(0x82), Some(0x070F));
        w16(&mut a, 0x88, 0x4100);
        assert_eq!(a.read16(0x88), Some(0x4100));
        assert_eq!(a.wave.ram[0][0], 0xAB);
        // Silent mixer: the bias only.
        assert_eq!(a.levels(), [0x100, 0x100]);
        // Back on: writable again.
        a.write8(0x84, 0x80);
        a.write8(0x62, 0xC0);
        assert_eq!(a.read16(0x62), Some(0xC0));
    }

    #[test]
    fn mixing_levels_and_routing() {
        let mut a = powered();
        // FIFO A = 64 to the left at 100%, B = -32 to the right at 50%.
        w16(&mut a, 0x80, 0);
        w16(&mut a, 0x82, 0x1204 | 0x0002);
        a.write8(0xA0, 64);
        a.write8(0xA4, (-32i8) as u8);
        a.timer_overflow(0);
        assert_eq!(a.levels(), [0x200 + 256, 0x200 - 64]);
        // A to both sides at 50%.
        w16(&mut a, 0x82, 0x0300);
        assert_eq!(a.levels(), [0x200 + 128, 0x200 + 128]);
        // Clamped to 0..=0x3FF.
        w16(&mut a, 0x82, 0x0304);
        w16(&mut a, 0x88, 0x0380);
        assert_eq!(a.levels(), [0x3FE, 0x3FE]);

        // PSG: channel 2 at volume 15 is +/-15 units per channel, x8 by
        // the master volume = 120 at 100%.
        let mut a = powered();
        start_square2(&mut a, 3, 1000);
        let mag = |a: &Apu| (a.levels()[0] - 0x200).abs();
        for (ratio, want) in [(2u16, 120), (1, 60), (0, 30)] {
            w16(&mut a, 0x82, ratio);
            assert_eq!(mag(&a), want, "ratio {ratio}");
        }
        // Master volume 3 -> x4.
        w16(&mut a, 0x82, 2);
        w16(&mut a, 0x80, 0xFF33);
        assert_eq!(mag(&a), 60);
        // Channel 2 routed right only.
        w16(&mut a, 0x80, 0x0277);
        let lv = a.levels();
        assert_eq!(lv[0], 0x200);
        assert_eq!((lv[1] - 0x200).abs(), 120);

        // The resolution setting quantizes the level.
        let mut a = powered();
        w16(&mut a, 0x80, 0);
        w16(&mut a, 0x82, 0x0304);
        a.write8(0xA0, 3);
        a.timer_overflow(0);
        assert_eq!(a.levels()[0], 0x20C);
        w16(&mut a, 0x88, 0xC200); // 6 bits: steps of 16
        assert_eq!(a.levels()[0], 0x200);
    }

    #[test]
    fn fifo_sample_reaches_the_output() {
        let mut a = powered();
        w16(&mut a, 0x80, 0);
        w16(&mut a, 0x82, 0x0304);
        a.write8(0xA0, 100);
        a.timer_overflow(0);
        let s = left(&run_take(&mut a, 16384));
        // A step of +400 units (the DC blocker's sag is tiny over a few
        // samples); band-limited, so the overshoot stays at Gibbs size.
        let want = 400.0 * GAIN;
        let settled = s[30..40].iter().map(|&v| v as f32).sum::<f32>() / 10.0;
        assert!((settled - want).abs() < want * 0.02, "{settled} vs {want}");
        let peak = *s.iter().max().unwrap() as f32;
        assert!(peak < want * 1.1, "{peak} vs {want}");
        assert!(
            s[..10].iter().all(|&v| (v as f32).abs() < want * 0.01),
            "{:?}",
            &s[..10]
        );
    }

    #[test]
    fn output_rate_is_48k() {
        let mut a = powered();
        start_square2(&mut a, 2, 1500);
        let mut total = 0usize;
        let mut buf = Vec::new();
        let mut rest = CPU_HZ;
        let mut n = 1u32;
        while rest > 0 {
            n = (n * 7919 + 13) % 4001 + 1;
            let c = n.min(rest);
            a.run(c);
            rest -= c;
            a.take_audio(&mut buf);
            total += buf.len();
            buf.clear();
        }
        assert_eq!(total % 2, 0);
        assert!((total as i64 / 2 - AUDIO_HZ as i64).abs() <= 1, "{total}");
    }

    #[test]
    fn output_level_has_headroom() {
        // Everything at maximum: four PSG channels and both FIFOs.
        let mut a = powered();
        w16(&mut a, 0x82, 0x330E);
        for i in 0..32 {
            a.write8(0xA0 + (i & 3), 127);
            a.write8(0xA4 + (i & 3), 127);
        }
        a.timer_overflow(0);
        start_square2(&mut a, 2, 1792);
        let s = run_take(&mut a, CPU_HZ / 10);
        assert!(s.iter().all(|&v| v > -32768 && v < 32767));
    }

    #[test]
    fn save_load_round_trip() {
        let mut a = powered();
        a.write8(0x60, 0x12);
        a.write8(0x63, 0xF3);
        w16(&mut a, 0x64, 0x8000 | 800);
        start_square2(&mut a, 1, 1700);
        a.write8(0x70, 0x40);
        for i in 0..16 {
            a.write8(0x90 + i, (i * 37) as u8);
        }
        a.write8(0x70, 0xA0);
        a.write8(0x73, 0x20);
        w16(&mut a, 0x74, 0x8000 | 1900);
        a.write8(0x79, 0xA2);
        a.write8(0x7C, 0x1B);
        a.write8(0x7D, 0x80);
        w16(&mut a, 0x82, 0x3B0E);
        for i in 0..20u32 {
            a.write8(0xA0 + (i & 3), (i * 11) as u8);
        }
        a.run(123_457);
        a.timer_overflow(0);
        let mut w = Writer::new();
        a.save(&mut w);
        let mut b = Apu::new();
        b.load(&mut Reader::new(&w.buf)).unwrap();
        let mut drained = Vec::new();
        a.take_audio(&mut drained);
        let mut w2 = Writer::new();
        b.save(&mut w2);
        assert_eq!(w.buf, w2.buf);
        let oa = run_take(&mut a, 300_000);
        let ob = run_take(&mut b, 300_000);
        assert_eq!(oa, ob);
        assert!(oa.iter().any(|&v| v != 0));
        assert_eq!(a.timer_overflow(0), b.timer_overflow(0));
        assert!(Apu::new().load(&mut Reader::new(&w.buf[..10])).is_err());
    }
}
