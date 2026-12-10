//! Audio Interface: the two-entry DMA queue, the DAC rate, and the
//! resampler from the DAC's rate to the 48 kHz output.

use aruan_snap::{Reader, Result as SnapResult, Writer};

/// Output rate of `take_audio` (interleaved stereo i16).
pub const AUDIO_HZ: u32 = 48_000;

#[derive(Clone, Copy, Default, Debug)]
pub struct Buffer {
    pub addr: u32,
    pub len: u32,
}

pub struct Ai {
    pub dram_addr: u32,
    pub len_reg: u32,
    pub enabled: bool,
    pub dacrate: u32,
    pub bitrate: u32,
    /// [playing, queued].
    pub fifo: [Buffer; 2],
    pub count: usize,
    /// When the playing buffer started and how long it lasts (CPU cycles).
    pub start: u64,
    pub length: u64,
    /// Carry bug: the next buffer starts 0x2000 on.
    pub carry: bool,
    // Resampler: source samples waiting, read position (fraction).
    src: Vec<(i16, i16)>,
    pos: f64,
    last: (i16, i16),
    pub out: Vec<i16>,
}

impl Ai {
    pub fn new() -> Ai {
        Ai {
            dram_addr: 0,
            len_reg: 0,
            enabled: false,
            dacrate: 0,
            bitrate: 0,
            fifo: [Buffer::default(); 2],
            count: 0,
            start: 0,
            length: 0,
            carry: false,
            src: Vec::new(),
            pos: 0.0,
            last: (0, 0),
            out: Vec::new(),
        }
    }

    pub fn status(&self) -> u32 {
        let full = self.count >= 2;
        let mut s = 0u32;
        if full {
            s |= 0x8000_0001;
        }
        if self.count > 0 {
            s |= 0x4000_0000;
        }
        if self.enabled {
            s |= 0x0200_0000;
        }
        s | 0x0110_0000
    }

    /// Remaining bytes of the playing buffer at `now`.
    pub fn remaining(&self, now: u64) -> u32 {
        if self.count == 0 || self.length == 0 {
            return 0;
        }
        let done = now.saturating_sub(self.start).min(self.length);
        let left = self.fifo[0].len as u64 * (self.length - done) / self.length;
        (left as u32) & !7
    }

    /// Queue samples for output: `samples` at `rate` Hz.
    pub fn push_samples(&mut self, data: &[u8], rate: f64) {
        let step = rate / AUDIO_HZ as f64;
        for s in data.chunks_exact(4) {
            self.src.push((
                i16::from_be_bytes([s[0], s[1]]),
                i16::from_be_bytes([s[2], s[3]]),
            ));
        }
        // Linear interpolation between consecutive source samples;
        // `last` carries the previous buffer's final sample over.
        while self.pos < self.src.len() as f64 {
            let i = self.pos.floor() as usize;
            let f = self.pos - i as f64;
            let a = if i == 0 { self.last } else { self.src[i - 1] };
            let b = self.src[i];
            let l = a.0 as f64 + (b.0 as f64 - a.0 as f64) * f;
            let r = a.1 as f64 + (b.1 as f64 - a.1 as f64) * f;
            self.out.push(l as i16);
            self.out.push(r as i16);
            self.pos += step;
        }
        self.pos -= self.src.len() as f64;
        if let Some(&l) = self.src.last() {
            self.last = l;
        }
        self.src.clear();
        // Cap the backlog if nobody drains it.
        if self.out.len() > AUDIO_HZ as usize * 4 {
            let cut = self.out.len() - AUDIO_HZ as usize * 2;
            self.out.drain(..cut & !1);
        }
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [self.dram_addr, self.len_reg, self.dacrate, self.bitrate] {
            w.u32(v);
        }
        w.bool(self.enabled);
        for b in &self.fifo {
            w.u32(b.addr);
            w.u32(b.len);
        }
        w.u8(self.count as u8);
        w.u64(self.start);
        w.u64(self.length);
        w.bool(self.carry);
        w.f64(self.pos);
        w.u16(self.last.0 as u16);
        w.u16(self.last.1 as u16);
    }

    pub fn load(&mut self, r: &mut Reader) -> SnapResult<()> {
        self.dram_addr = r.u32()?;
        self.len_reg = r.u32()?;
        self.dacrate = r.u32()?;
        self.bitrate = r.u32()?;
        self.enabled = r.bool()?;
        for b in self.fifo.iter_mut() {
            b.addr = r.u32()?;
            b.len = r.u32()?;
        }
        self.count = (r.u8()? as usize).min(2);
        self.start = r.u64()?;
        self.length = r.u64()?;
        self.carry = r.bool()?;
        self.pos = r.f64()?;
        self.last = (r.u16()? as i16, r.u16()? as i16);
        self.src.clear();
        self.out.clear();
        Ok(())
    }
}

impl Default for Ai {
    fn default() -> Self {
        Self::new()
    }
}
