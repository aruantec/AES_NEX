//! S-DSP: eight BRR voices with Gaussian interpolation, ADSR/GAIN
//! envelopes, the noise generator, pitch modulation, the echo unit
//! (ring buffer in ARAM + 8-tap FIR) and the stereo mixer. Runs one
//! complete 32 kHz output sample per call; register writes land in the
//! register file immediately and are picked up at the next sample.
//!
//! Sample domain: decoded BRR samples, interpolator output and voice
//! output are 15-bit signed values; mixer sums are 16-bit.

use aruan_snap::{Reader, Result, Writer};

/// Interpolation kernel, 512 entries (published hardware table).
#[rustfmt::skip]
const GAUSS: [i32; 512] = [
    0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000,
    0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x002, 0x002, 0x002, 0x002, 0x002,
    0x002, 0x002, 0x003, 0x003, 0x003, 0x003, 0x003, 0x004, 0x004, 0x004, 0x004, 0x004, 0x005, 0x005, 0x005, 0x005,
    0x006, 0x006, 0x006, 0x006, 0x007, 0x007, 0x007, 0x008, 0x008, 0x008, 0x009, 0x009, 0x009, 0x00A, 0x00A, 0x00A,
    0x00B, 0x00B, 0x00B, 0x00C, 0x00C, 0x00D, 0x00D, 0x00E, 0x00E, 0x00F, 0x00F, 0x00F, 0x010, 0x010, 0x011, 0x011,
    0x012, 0x013, 0x013, 0x014, 0x014, 0x015, 0x015, 0x016, 0x017, 0x017, 0x018, 0x018, 0x019, 0x01A, 0x01B, 0x01B,
    0x01C, 0x01D, 0x01D, 0x01E, 0x01F, 0x020, 0x020, 0x021, 0x022, 0x023, 0x024, 0x024, 0x025, 0x026, 0x027, 0x028,
    0x029, 0x02A, 0x02B, 0x02C, 0x02D, 0x02E, 0x02F, 0x030, 0x031, 0x032, 0x033, 0x034, 0x035, 0x036, 0x037, 0x038,
    0x03A, 0x03B, 0x03C, 0x03D, 0x03E, 0x040, 0x041, 0x042, 0x043, 0x045, 0x046, 0x047, 0x049, 0x04A, 0x04C, 0x04D,
    0x04E, 0x050, 0x051, 0x053, 0x054, 0x056, 0x057, 0x059, 0x05A, 0x05C, 0x05E, 0x05F, 0x061, 0x063, 0x064, 0x066,
    0x068, 0x06A, 0x06B, 0x06D, 0x06F, 0x071, 0x073, 0x075, 0x076, 0x078, 0x07A, 0x07C, 0x07E, 0x080, 0x082, 0x084,
    0x086, 0x089, 0x08B, 0x08D, 0x08F, 0x091, 0x093, 0x096, 0x098, 0x09A, 0x09C, 0x09F, 0x0A1, 0x0A3, 0x0A6, 0x0A8,
    0x0AB, 0x0AD, 0x0AF, 0x0B2, 0x0B4, 0x0B7, 0x0BA, 0x0BC, 0x0BF, 0x0C1, 0x0C4, 0x0C7, 0x0C9, 0x0CC, 0x0CF, 0x0D2,
    0x0D4, 0x0D7, 0x0DA, 0x0DD, 0x0E0, 0x0E3, 0x0E6, 0x0E9, 0x0EC, 0x0EF, 0x0F2, 0x0F5, 0x0F8, 0x0FB, 0x0FE, 0x101,
    0x104, 0x107, 0x10B, 0x10E, 0x111, 0x114, 0x118, 0x11B, 0x11E, 0x122, 0x125, 0x129, 0x12C, 0x130, 0x133, 0x137,
    0x13A, 0x13E, 0x141, 0x145, 0x148, 0x14C, 0x150, 0x153, 0x157, 0x15B, 0x15F, 0x162, 0x166, 0x16A, 0x16E, 0x172,
    0x176, 0x17A, 0x17D, 0x181, 0x185, 0x189, 0x18D, 0x191, 0x195, 0x19A, 0x19E, 0x1A2, 0x1A6, 0x1AA, 0x1AE, 0x1B2,
    0x1B7, 0x1BB, 0x1BF, 0x1C3, 0x1C8, 0x1CC, 0x1D0, 0x1D5, 0x1D9, 0x1DD, 0x1E2, 0x1E6, 0x1EB, 0x1EF, 0x1F3, 0x1F8,
    0x1FC, 0x201, 0x205, 0x20A, 0x20F, 0x213, 0x218, 0x21C, 0x221, 0x226, 0x22A, 0x22F, 0x233, 0x238, 0x23D, 0x241,
    0x246, 0x24B, 0x250, 0x254, 0x259, 0x25E, 0x263, 0x267, 0x26C, 0x271, 0x276, 0x27B, 0x280, 0x284, 0x289, 0x28E,
    0x293, 0x298, 0x29D, 0x2A2, 0x2A6, 0x2AB, 0x2B0, 0x2B5, 0x2BA, 0x2BF, 0x2C4, 0x2C9, 0x2CE, 0x2D3, 0x2D8, 0x2DC,
    0x2E1, 0x2E6, 0x2EB, 0x2F0, 0x2F5, 0x2FA, 0x2FF, 0x304, 0x309, 0x30E, 0x313, 0x318, 0x31D, 0x322, 0x326, 0x32B,
    0x330, 0x335, 0x33A, 0x33F, 0x344, 0x349, 0x34E, 0x353, 0x357, 0x35C, 0x361, 0x366, 0x36B, 0x370, 0x374, 0x379,
    0x37E, 0x383, 0x388, 0x38C, 0x391, 0x396, 0x39B, 0x39F, 0x3A4, 0x3A9, 0x3AD, 0x3B2, 0x3B7, 0x3BB, 0x3C0, 0x3C5,
    0x3C9, 0x3CE, 0x3D2, 0x3D7, 0x3DC, 0x3E0, 0x3E5, 0x3E9, 0x3ED, 0x3F2, 0x3F6, 0x3FB, 0x3FF, 0x403, 0x408, 0x40C,
    0x410, 0x415, 0x419, 0x41D, 0x421, 0x425, 0x42A, 0x42E, 0x432, 0x436, 0x43A, 0x43E, 0x442, 0x446, 0x44A, 0x44E,
    0x452, 0x455, 0x459, 0x45D, 0x461, 0x465, 0x468, 0x46C, 0x470, 0x473, 0x477, 0x47A, 0x47E, 0x481, 0x485, 0x488,
    0x48C, 0x48F, 0x492, 0x496, 0x499, 0x49C, 0x49F, 0x4A2, 0x4A6, 0x4A9, 0x4AC, 0x4AF, 0x4B2, 0x4B5, 0x4B7, 0x4BA,
    0x4BD, 0x4C0, 0x4C3, 0x4C5, 0x4C8, 0x4CB, 0x4CD, 0x4D0, 0x4D2, 0x4D5, 0x4D7, 0x4D9, 0x4DC, 0x4DE, 0x4E0, 0x4E3,
    0x4E5, 0x4E7, 0x4E9, 0x4EB, 0x4ED, 0x4EF, 0x4F1, 0x4F3, 0x4F5, 0x4F6, 0x4F8, 0x4FA, 0x4FB, 0x4FD, 0x4FF, 0x500,
    0x502, 0x503, 0x504, 0x506, 0x507, 0x508, 0x50A, 0x50B, 0x50C, 0x50D, 0x50E, 0x50F, 0x510, 0x511, 0x511, 0x512,
    0x513, 0x514, 0x514, 0x515, 0x516, 0x516, 0x517, 0x517, 0x517, 0x518, 0x518, 0x518, 0x518, 0x518, 0x519, 0x519,
];

/// Samples between envelope/noise steps for each 5-bit rate (0 = never).
const RATE_PERIOD: [u32; 32] = [
    0, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32,
    24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1,
];

/// The global rate counter wraps at the least common multiple of all
/// periods; the three period families (1, 3, 5 << n) fire at fixed
/// offsets from each other.
const RATE_WRAP: u32 = 0x7800;

fn rate_offset(rate: usize) -> u32 {
    match rate % 3 {
        1 => 0,
        2 => 1040,
        _ => 536,
    }
}

// Global register indices.
const MVOLL: usize = 0x0C;
const MVOLR: usize = 0x1C;
const EVOLL: usize = 0x2C;
const EVOLR: usize = 0x3C;
const KON: usize = 0x4C;
const KOFF: usize = 0x5C;
const FLG: usize = 0x6C;
const ENDX: usize = 0x7C;
const EFB: usize = 0x0D;
const PMON: usize = 0x2D;
const NON: usize = 0x3D;
const EON: usize = 0x4D;
const DIR: usize = 0x5D;
const ESA: usize = 0x6D;
const EDL: usize = 0x7D;

// Per-voice register offsets.
const V_VOLL: usize = 0;
const V_PITCHL: usize = 2;
const V_PITCHH: usize = 3;
const V_SRCN: usize = 4;
const V_ADSR1: usize = 5;
const V_ADSR2: usize = 6;
const V_GAIN: usize = 7;
const V_ENVX: usize = 8;
const V_OUTX: usize = 9;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Phase {
    Attack,
    Decay,
    Sustain,
    #[default]
    Release,
}

impl Phase {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Phase::Attack,
            1 => Phase::Decay,
            2 => Phase::Sustain,
            _ => Phase::Release,
        }
    }
}

#[derive(Clone, Default)]
pub struct Voice {
    /// Decoded 15-bit samples; `head` is the oldest (next to overwrite).
    ring: [i16; 12],
    head: usize,
    /// Pitch counter: bits 13-12 pick the sample inside the 4-sample
    /// window, bits 11-4 the interpolation phase.
    counter: u16,
    /// Current BRR block and next data byte (1..=8) inside it.
    block: u16,
    byte: u8,
    header: u8,
    /// Samples left of the key-on startup delay.
    start_delay: u8,
    pub phase: Phase,
    /// 11-bit envelope level.
    pub env: i32,
    /// Last 15-bit output (after envelope), feeds PMON of the next voice.
    pub out: i32,
}

/// Fixed-point BRR filters on the two previous 15-bit samples, then
/// the 16-bit clamp and 15-bit wrap of the decoder.
pub fn brr_decode(nibble: u8, header: u8, p1: i32, p2: i32) -> i16 {
    let n = ((nibble << 4) as i8 >> 4) as i32;
    let shift = header >> 4;
    let mut s = if shift <= 12 {
        (n << shift) >> 1
    } else {
        ((n >> 3) << 12) >> 1
    };
    s += match header >> 2 & 3 {
        0 => 0,
        1 => p1 + (-p1 >> 4),
        2 => (p1 << 1) + ((-3 * p1) >> 5) - p2 + (p2 >> 4),
        _ => (p1 << 1) + ((-13 * p1) >> 6) - p2 + ((3 * p2) >> 4),
    };
    let s = s.clamp(-0x8000, 0x7FFF);
    ((s << 1) as i16) >> 1
}

fn clamp16(v: i32) -> i32 {
    v.clamp(-0x8000, 0x7FFF)
}

pub struct Dsp {
    pub regs: [u8; 128],
    pub voices: [Voice; 8],
    /// Key-on bits written since the last poll.
    kon_latch: u8,
    /// KON/KOFF are polled on every second sample.
    poll_phase: bool,
    endx: u8,
    rate_ctr: u32,
    /// 15-bit noise LFSR.
    noise: u16,
    echo_pos: u32,
    echo_len: u32,
    fir: [[i32; 8]; 2],
    fir_pos: usize,
    /// Interleaved stereo output not yet taken.
    pub out: Vec<i16>,
    pub samples: u64,
}

impl Dsp {
    pub fn new() -> Self {
        let mut d = Self {
            regs: [0; 128],
            voices: Default::default(),
            kon_latch: 0,
            poll_phase: false,
            endx: 0,
            rate_ctr: 0,
            noise: 0x4000,
            echo_pos: 0,
            echo_len: 0,
            fir: [[0; 8]; 2],
            fir_pos: 0,
            out: Vec::new(),
            samples: 0,
        };
        d.reset();
        d
    }

    /// Reset line: FLG = soft reset + mute + echo writes off, voices silent.
    pub fn reset(&mut self) {
        self.regs[FLG] = 0xE0;
        self.kon_latch = 0;
        self.endx = 0xFF;
        self.noise = 0x4000;
        self.rate_ctr = 0;
        self.echo_pos = 0;
        for v in &mut self.voices {
            v.phase = Phase::Release;
            v.env = 0;
            v.out = 0;
            v.start_delay = 0;
        }
        for i in 0..8 {
            self.regs[i << 4 | V_ENVX] = 0;
            self.regs[i << 4 | V_OUTX] = 0;
        }
    }

    pub fn read(&self, addr: u8) -> u8 {
        let a = (addr & 0x7F) as usize;
        if a == ENDX { self.endx } else { self.regs[a] }
    }

    pub fn write(&mut self, addr: u8, v: u8) {
        if addr >= 0x80 {
            return;
        }
        let a = addr as usize;
        self.regs[a] = v;
        match a {
            KON => self.kon_latch = v,
            ENDX => {
                self.endx = 0;
                self.regs[ENDX] = 0;
            }
            _ => {}
        }
    }

    /// Re-seed the register file (snapshot load): voices start silent.
    pub fn set_regs(&mut self, regs: &[u8; 128]) {
        self.regs = *regs;
        self.endx = regs[ENDX];
        self.kon_latch = 0;
        for v in &mut self.voices {
            *v = Voice::default();
        }
    }

    fn fires(&self, rate: usize) -> bool {
        let p = RATE_PERIOD[rate];
        p != 0 && (self.rate_ctr + rate_offset(rate)) % p == 0
    }

    fn vreg(&self, v: usize, r: usize) -> u8 {
        self.regs[v << 4 | r]
    }

    fn dir_entry(&self, ram: &[u8], v: usize, second: bool) -> u16 {
        let base = (self.regs[DIR] as u16) << 8;
        let a = base
            .wrapping_add((self.vreg(v, V_SRCN) as u16) << 2)
            .wrapping_add(if second { 2 } else { 0 });
        u16::from_le_bytes([ram[a as usize], ram[a.wrapping_add(1) as usize]])
    }

    fn key_on(&mut self, ram: &[u8], v: usize) {
        let start = self.dir_entry(ram, v, false);
        let vc = &mut self.voices[v];
        vc.block = start;
        vc.byte = 1;
        vc.counter = 0;
        vc.head = 0;
        vc.start_delay = 5;
        vc.env = 0;
        vc.phase = Phase::Attack;
        self.endx &= !(1 << v);
    }

    /// Decode the next four samples of a voice into its ring.
    fn decode_group(&mut self, ram: &[u8], v: usize) {
        if self.voices[v].byte == 1 {
            let h = ram[self.voices[v].block as usize];
            self.voices[v].header = h;
            if h & 1 != 0 {
                // END is flagged as soon as the block starts decoding.
                self.endx |= 1 << v;
            }
        }
        let loop_addr = self.dir_entry(ram, v, true);
        let vc = &mut self.voices[v];
        let a = vc.block.wrapping_add(vc.byte as u16);
        let bytes = [ram[a as usize], ram[a.wrapping_add(1) as usize]];
        for b in bytes {
            for nib in [b >> 4, b & 15] {
                let p1 = vc.ring[(vc.head + 11) % 12] as i32;
                let p2 = vc.ring[(vc.head + 10) % 12] as i32;
                vc.ring[vc.head] = brr_decode(nib, vc.header, p1, p2);
                vc.head = (vc.head + 1) % 12;
            }
        }
        vc.byte += 2;
        if vc.byte > 8 {
            vc.byte = 1;
            if vc.header & 1 != 0 {
                vc.block = loop_addr;
                if vc.header & 2 == 0 {
                    vc.phase = Phase::Release;
                    vc.env = 0;
                }
            } else {
                vc.block = vc.block.wrapping_add(9);
            }
        }
    }

    fn interpolate(vc: &Voice) -> i32 {
        let base = vc.head + (vc.counter >> 12) as usize;
        let s = |k: usize| vc.ring[(base + k) % 12] as i32;
        let i = (vc.counter >> 4 & 0xFF) as usize;
        let mut o = (GAUSS[255 - i] * s(0)) >> 10;
        o += (GAUSS[511 - i] * s(1)) >> 10;
        o += (GAUSS[256 + i] * s(2)) >> 10;
        o = o as i16 as i32;
        o += (GAUSS[i] * s(3)) >> 10;
        clamp16(o) >> 1
    }

    fn envelope(&mut self, v: usize) {
        let adsr1 = self.vreg(v, V_ADSR1);
        let adsr2 = self.vreg(v, V_ADSR2);
        let gain = self.vreg(v, V_GAIN);
        let (phase, env) = (self.voices[v].phase, self.voices[v].env);
        if phase == Phase::Release {
            self.voices[v].env = (env - 8).max(0);
            return;
        }
        let exp_down = env - (((env - 1) >> 8) + 1);
        let (rate, next, boundary) = if adsr1 & 0x80 != 0 {
            let (rate, next) = match phase {
                Phase::Attack => {
                    let r = (adsr1 & 15) as usize * 2 + 1;
                    (r, env + if r == 31 { 1024 } else { 32 })
                }
                Phase::Decay => ((adsr1 >> 4 & 7) as usize * 2 + 16, exp_down),
                _ => ((adsr2 & 31) as usize, exp_down),
            };
            (rate, next, adsr2 >> 5)
        } else if gain & 0x80 == 0 {
            // Direct gain: fixed level, applied every sample.
            self.voices[v].env = (gain & 0x7F) as i32 * 16;
            return;
        } else {
            let next = match gain >> 5 & 3 {
                0 => env - 32,
                1 => exp_down,
                2 => env + 32,
                _ => env + if env < 0x600 { 32 } else { 8 },
            };
            // Phase tracking reads its boundary from GAIN here.
            ((gain & 31) as usize, next, gain >> 5)
        };
        if !self.fires(rate) {
            return;
        }
        let vc = &mut self.voices[v];
        match vc.phase {
            Phase::Attack if next >= 0x7E0 => vc.phase = Phase::Decay,
            Phase::Decay if (next >> 8) <= boundary as i32 => vc.phase = Phase::Sustain,
            _ => {}
        }
        vc.env = next.clamp(0, 0x7FF);
    }

    /// Produce one output sample. `ram` is the 64 KiB ARAM.
    pub fn sample(&mut self, ram: &mut [u8]) {
        self.samples += 1;
        self.rate_ctr = if self.rate_ctr == 0 {
            RATE_WRAP - 1
        } else {
            self.rate_ctr - 1
        };
        let flg = self.regs[FLG];
        if self.fires((flg & 31) as usize) {
            let n = self.noise;
            self.noise = (n >> 1) | ((n ^ n >> 1) & 1) << 14;
        }

        self.poll_phase = !self.poll_phase;
        if self.poll_phase {
            let koff = self.regs[KOFF];
            let kon = self.kon_latch;
            self.kon_latch = 0;
            for v in 0..8 {
                if koff >> v & 1 != 0 {
                    self.voices[v].phase = Phase::Release;
                }
                if kon >> v & 1 != 0 {
                    self.key_on(ram, v);
                }
            }
        }
        if flg & 0x80 != 0 {
            for vc in &mut self.voices {
                vc.phase = Phase::Release;
                vc.env = 0;
            }
        }

        let (pmon, non, eon) = (self.regs[PMON], self.regs[NON], self.regs[EON]);
        let noise_level = ((self.noise << 1) as i16 >> 1) as i32;
        let (mut dry, mut wet) = ([0i32; 2], [0i32; 2]);
        let mut prev_out = 0;
        for v in 0..8 {
            if self.voices[v].start_delay > 0 {
                // Startup: the decoder fills the ring, nothing is output.
                if self.voices[v].start_delay <= 3 {
                    self.decode_group(ram, v);
                }
                let vc = &mut self.voices[v];
                vc.start_delay -= 1;
                vc.out = 0;
            } else {
                let vc = &self.voices[v];
                let s = if non >> v & 1 != 0 {
                    noise_level
                } else {
                    Self::interpolate(vc)
                };
                let out = (s * vc.env) >> 11;
                self.voices[v].out = out;
                self.envelope(v);

                let mut step = u16::from_le_bytes([self.vreg(v, V_PITCHL), self.vreg(v, V_PITCHH)])
                    as i32
                    & 0x3FFF;
                if v > 0 && pmon >> v & 1 != 0 {
                    step = ((step * ((prev_out >> 4) + 0x400)) >> 10).clamp(0, 0x3FFF);
                }
                let c = self.voices[v].counter as i32 + step;
                if c >= 0x4000 {
                    self.voices[v].counter = (c - 0x4000) as u16;
                    self.decode_group(ram, v);
                } else {
                    self.voices[v].counter = c as u16;
                }
            }
            let out = self.voices[v].out;
            prev_out = out;
            for ch in 0..2 {
                let vol = self.vreg(v, V_VOLL + ch) as i8 as i32;
                let x = (out * vol) >> 6;
                dry[ch] = clamp16(dry[ch] + x);
                if eon >> v & 1 != 0 {
                    wet[ch] = clamp16(wet[ch] + x);
                }
            }
            self.regs[v << 4 | V_ENVX] = (self.voices[v].env >> 4) as u8;
            self.regs[v << 4 | V_OUTX] = (out >> 7) as u8;
        }
        self.regs[ENDX] = self.endx;

        // ---- echo ----
        if self.echo_pos == 0 {
            let edl = (self.regs[EDL] & 15) as u32;
            self.echo_len = if edl == 0 { 4 } else { edl << 11 };
        }
        let addr = ((self.regs[ESA] as u32) << 8).wrapping_add(self.echo_pos) as u16;
        self.fir_pos = (self.fir_pos + 1) & 7;
        let mut fir_out = [0i32; 2];
        for ch in 0..2 {
            let a = addr.wrapping_add(2 * ch as u16);
            let raw = i16::from_le_bytes([ram[a as usize], ram[a.wrapping_add(1) as usize]]);
            self.fir[ch][self.fir_pos] = (raw >> 1) as i32;
            let mut sum = 0i32;
            for tap in 0..7 {
                let h = self.fir[ch][(self.fir_pos + 1 + tap) & 7];
                sum += (h * self.regs[tap << 4 | 0x0F] as i8 as i32) >> 6;
            }
            sum = sum as i16 as i32;
            sum += (self.fir[ch][self.fir_pos] * self.regs[0x7F] as i8 as i32) >> 6;
            fir_out[ch] = clamp16(sum);
        }
        let efb = self.regs[EFB] as i8 as i32;
        for ch in 0..2 {
            let e = clamp16(wet[ch] + ((fir_out[ch] * efb) >> 7)) & !1;
            if flg & 0x20 == 0 {
                let a = addr.wrapping_add(2 * ch as u16);
                let b = (e as i16).to_le_bytes();
                ram[a as usize] = b[0];
                ram[a.wrapping_add(1) as usize] = b[1];
            }
        }
        self.echo_pos += 4;
        if self.echo_pos >= self.echo_len {
            self.echo_pos = 0;
        }

        // ---- main output ----
        let mvol = [self.regs[MVOLL] as i8 as i32, self.regs[MVOLR] as i8 as i32];
        let evol = [self.regs[EVOLL] as i8 as i32, self.regs[EVOLR] as i8 as i32];
        for ch in 0..2 {
            let m = clamp16((dry[ch] * mvol[ch]) >> 7);
            let m = clamp16(m + ((fir_out[ch] * evol[ch]) >> 7));
            self.out.push(if flg & 0x40 != 0 { 0 } else { m as i16 });
        }
        // Nobody draining: keep the newest second or so.
        if self.out.len() > 1 << 18 {
            self.out.drain(..1 << 17);
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.regs);
        for v in &self.voices {
            w.u16s(&v.ring.map(|s| s as u16));
            w.u8(v.head as u8);
            w.u16(v.counter);
            w.u16(v.block);
            w.u8(v.byte);
            w.u8(v.header);
            w.u8(v.start_delay);
            w.u8(v.phase as u8);
            w.i32(v.env);
            w.i32(v.out);
        }
        w.u8(self.kon_latch);
        w.bool(self.poll_phase);
        w.u8(self.endx);
        w.u32(self.rate_ctr);
        w.u16(self.noise);
        w.u32(self.echo_pos);
        w.u32(self.echo_len);
        for ch in &self.fir {
            w.i32s(ch);
        }
        w.u8(self.fir_pos as u8);
        w.u64(self.samples);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.regs)?;
        for v in &mut self.voices {
            let mut ring = [0u16; 12];
            r.u16s_into(&mut ring)?;
            v.ring = ring.map(|s| s as i16);
            v.head = r.u8()? as usize % 12;
            v.counter = r.u16()?;
            v.block = r.u16()?;
            v.byte = r.u8()?;
            v.header = r.u8()?;
            v.start_delay = r.u8()?;
            v.phase = Phase::from_u8(r.u8()?);
            v.env = r.i32()?;
            v.out = r.i32()?;
        }
        self.kon_latch = r.u8()?;
        self.poll_phase = r.bool()?;
        self.endx = r.u8()?;
        self.rate_ctr = r.u32()? % RATE_WRAP;
        self.noise = r.u16()?;
        self.echo_pos = r.u32()?;
        self.echo_len = r.u32()?;
        for ch in &mut self.fir {
            let v = r.i32s()?;
            if v.len() != 8 {
                return Err("savestate size mismatch".into());
            }
            ch.copy_from_slice(&v);
        }
        self.fir_pos = r.u8()? as usize & 7;
        self.samples = r.u64()?;
        Ok(())
    }
}
