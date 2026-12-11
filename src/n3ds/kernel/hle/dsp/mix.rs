//! The audio DSP's frame processing in HLE (3dbrew "DSP Memory Region").
//!
//! Every audio frame (160 samples at 32728 Hz) the application fills one
//! of two shared regions with the changes it wants (each input
//! configuration carries dirty flags naming the fields it rewrote) and
//! bumps that region's frame count. The DSP applies the changes to its own
//! per-source state, clears the dirty flags, plays the 24 sources through
//! their buffer queues, mixes them and reports back in the input status
//! structures and the output samples.
//!
//! Layout facts (bytes, inside a region):
//! - 32-bit integers are stored as two halfwords, HIGH half first (the
//!   DSP is a 16-bit machine); f32 values are plain little-endian.
//! - Region 0 sits at physical 0x1FF50000, region 1 at 0x1FF70000.
//!
//! Dirty flag bits (worked out from what games write together with which
//! fields; the documentation does not list them):
//! - 0: is-active; 1, 2, 6: rate / interpolation; 3: buffer queue (the
//!   bitmap at +74 names the slots); 7, 8: filters; 9, 10, 11: gains of
//!   mix 0, 1, 2; 13: reset (games send it with is-active 0 to stop a
//!   voice); 18: ADPCM coefficients; 5, 12, 14, 20: start — sync count,
//!   format, play position and the embedded buffer (always sent together).

use crate::n3ds::mem::PhysMem;

pub const SOURCES: usize = 24;
/// Samples per audio frame.
pub const FRAME: usize = 160;
/// The DSP's output rate.
pub const RATE: u32 = 32728;

/// Physical offsets (from `DSP_BASE`) of the two regions.
pub const REGION0: u32 = 0x5_0000;
pub const REGION1: u32 = 0x7_0000;
/// Where region 1 sits if a title takes the pipe's address table at its
/// word (0xC000 -> byte 0x18000 + 0x40000).
const REGION1_ALT: u32 = 0x5_8000;

/// Byte offsets of the structures inside a region.
pub const CONFIGS: u32 = 0x0010;
pub const STATUS: u32 = 0x1210;
pub const COEFS: u32 = 0x1330;
pub const OUTPUT: u32 = 0x1A70;
const CONFIG_SIZE: u32 = 192;
const STATUS_SIZE: u32 = 12;

const D_ACTIVE: u32 = 1 << 0;
const D_RATE: u32 = 1 << 1 | 1 << 2 | 1 << 6;
const D_QUEUE: u32 = 1 << 3;
const D_FILTER: u32 = 1 << 7 | 1 << 8;
const D_GAIN: [u32; 3] = [1 << 9, 1 << 10, 1 << 11];
const D_RESET: u32 = 1 << 13;
const D_COEFS: u32 = 1 << 18;
const D_START: u32 = 1 << 5 | 1 << 12 | 1 << 14 | 1 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Codec {
    Pcm8,
    #[default]
    Pcm16,
    Adpcm,
}

/// ADPCM decoder state: predictor/scale byte and the last two samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdpcmState {
    pub ps: u8,
    pub y1: i16,
    pub y2: i16,
}

/// One buffer of samples in guest memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Buffer {
    /// Physical address.
    pub addr: u32,
    /// Length in samples (sample frames for stereo).
    pub len: u32,
    pub id: u16,
    pub looping: bool,
    /// ADPCM context to load when the buffer (re)starts.
    pub adpcm: Option<AdpcmState>,
}

/// Decode one DSP-ADPCM sample (BCWAV "DSP ADPCM"): 8-byte frames of a
/// predictor/scale header and 14 4-bit samples, high nibble first.
/// `coefs` are 8 pairs of s5.11 prediction coefficients.
pub fn adpcm_sample(nibble: u8, st: &mut AdpcmState, coefs: &[i16; 16]) -> i16 {
    let n = ((nibble << 4) as i8 >> 4) as i32;
    let scale = 1i32 << (st.ps & 0xF);
    let p = ((st.ps >> 4) & 7) as usize;
    let (c1, c2) = (coefs[p * 2] as i32, coefs[p * 2 + 1] as i32);
    let v = ((n * scale) << 11) + 1024 + c1 * st.y1 as i32 + c2 * st.y2 as i32;
    let s = (v >> 11).clamp(-32768, 32767) as i16;
    st.y2 = st.y1;
    st.y1 = s;
    s
}

/// A whole ADPCM block (consecutive 8-byte frames) to samples.
pub fn decode_adpcm(
    data: &[u8],
    samples: usize,
    st: &mut AdpcmState,
    coefs: &[i16; 16],
) -> Vec<i16> {
    (0..samples)
        .map(|i| {
            let frame = i / 14 * 8;
            st.ps = data[frame];
            let k = i % 14;
            let b = data[frame + 1 + k / 2];
            let nib = if k & 1 == 0 { b >> 4 } else { b & 0xF };
            adpcm_sample(nib, st, coefs)
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Source {
    pub active: bool,
    pub sync: u16,
    pub stereo: bool,
    pub codec: Codec,
    /// Input samples per output sample.
    pub rate: f32,
    /// 0 polyphase, 1 linear, 2 none (polyphase is done as linear).
    pub interp: u8,
    /// Gains per mix (0 main, 1 and 2 aux) for front-left, front-right,
    /// back-left, back-right.
    pub gains: [[f32; 4]; 3],
    pub coefs: [i16; 16],
    filter_on: u16,
    simple: [i16; 2],
    biquad: [i16; 5],
    pub cur: Option<Buffer>,
    /// Next sample to read in `cur`.
    pub pos: u32,
    pub queue: Vec<Buffer>,
    adpcm: AdpcmState,
    frac: f32,
    /// Resampler history per channel: previous and current input sample.
    hist: [[i32; 2]; 2],
    /// Filter state per channel: simple y1, biquad x1 x2 y1 y2.
    fstate: [[i32; 5]; 2],
    /// The buffer status changed during the last frame: a queued buffer
    /// started, or the last one ran out.
    pub new_buffer: bool,
    /// Id of the last buffer that played to its end (0 = none yet).
    pub finished_id: u16,
}

impl Default for Source {
    fn default() -> Self {
        Source {
            active: false,
            sync: 0,
            stereo: false,
            codec: Codec::Pcm16,
            rate: 1.0,
            interp: 0,
            gains: [[0.0; 4]; 3],
            coefs: [0; 16],
            filter_on: 0,
            simple: [0; 2],
            biquad: [0; 5],
            cur: None,
            pos: 0,
            queue: Vec::new(),
            adpcm: AdpcmState::default(),
            frac: 0.0,
            hist: [[0; 2]; 2],
            fstate: [[0; 5]; 2],
            new_buffer: false,
            finished_id: 0,
        }
    }
}

impl Source {
    /// Playing: active with a buffer left.
    pub fn playing(&self) -> bool {
        self.active && self.cur.is_some()
    }

    /// Drop every buffer and the resampler / filter history.
    pub fn reset(&mut self) {
        self.cur = None;
        self.queue.clear();
        self.finished_id = 0;
        self.pos = 0;
        self.frac = 0.0;
        self.hist = [[0; 2]; 2];
        self.fstate = [[0; 5]; 2];
    }

    /// Start `b` from sample `pos`, dropping whatever was queued.
    pub fn start(&mut self, b: Buffer, pos: u32) {
        self.reset();
        if b.len == 0 {
            return;
        }
        if let Some(a) = b.adpcm {
            self.adpcm = a;
        }
        self.cur = Some(b);
        self.pos = pos.min(b.len);
    }

    /// Queue `b` behind the current buffer (in buffer id order).
    pub fn enqueue(&mut self, b: Buffer) {
        if b.len == 0 {
            return;
        }
        if self.cur.is_none() && self.queue.is_empty() {
            self.begin(b);
            self.new_buffer = false;
            return;
        }
        let base = self.cur.map_or(b.id, |c| c.id);
        let key = |x: &Buffer| x.id.wrapping_sub(base);
        let at = self
            .queue
            .iter()
            .position(|q| key(q) > key(&b))
            .unwrap_or(self.queue.len());
        self.queue.insert(at, b);
    }

    fn begin(&mut self, b: Buffer) {
        if let Some(a) = b.adpcm {
            self.adpcm = a;
        }
        self.cur = Some(b);
        self.pos = 0;
        self.new_buffer = true;
    }

    /// The next input sample (left, right), moving through loops and the
    /// queue; None once every buffer has played.
    fn fetch(&mut self, phys: &PhysMem) -> Option<(i32, i32)> {
        loop {
            let b = self.cur?;
            if self.pos < b.len {
                let s = self.read(phys, &b);
                self.pos += 1;
                return Some(s);
            }
            if b.looping {
                self.pos = 0;
                if let Some(a) = b.adpcm {
                    self.adpcm = a;
                }
                continue;
            }
            self.finished_id = b.id;
            if self.queue.is_empty() {
                // Running dry is reported like a buffer change (current id
                // 0): the application learns the last buffer is done.
                self.cur = None;
                self.new_buffer = true;
                return None;
            }
            let next = self.queue.remove(0);
            self.begin(next);
        }
    }

    fn read(&mut self, phys: &PhysMem, b: &Buffer) -> (i32, i32) {
        let i = self.pos;
        let ch = if self.stereo && self.codec != Codec::Adpcm {
            2
        } else {
            1
        };
        match self.codec {
            Codec::Pcm8 => {
                let a = b.addr.wrapping_add(i * ch);
                let l = (phys.read8(a) as i8 as i32) << 8;
                let r = if ch == 2 {
                    (phys.read8(a + 1) as i8 as i32) << 8
                } else {
                    l
                };
                (l, r)
            }
            Codec::Pcm16 => {
                let a = b.addr.wrapping_add(i * 2 * ch);
                let l = phys.read16(a) as i16 as i32;
                let r = if ch == 2 {
                    phys.read16(a + 2) as i16 as i32
                } else {
                    l
                };
                (l, r)
            }
            Codec::Adpcm => {
                let frame = b.addr.wrapping_add(i / 14 * 8);
                let k = i % 14;
                self.adpcm.ps = phys.read8(frame);
                let byte = phys.read8(frame + 1 + k / 2);
                let nib = if k & 1 == 0 { byte >> 4 } else { byte & 0xF };
                let s = adpcm_sample(nib, &mut self.adpcm, &self.coefs) as i32;
                (s, s)
            }
        }
    }

    fn filter(&mut self, ch: usize, x: i32) -> i32 {
        let st = &mut self.fstate[ch];
        let mut y = x;
        if self.filter_on & 1 != 0 {
            let [b0, a1] = self.simple.map(|v| v as i64);
            let v = ((b0 * y as i64 + a1 * st[0] as i64) >> 15).clamp(-32768, 32767) as i32;
            st[0] = v;
            y = v;
        }
        if self.filter_on & 2 != 0 {
            let [a2, a1, b2, b1, b0] = self.biquad.map(|v| v as i64);
            let v = (b0 * y as i64
                + b1 * st[1] as i64
                + b2 * st[2] as i64
                + a1 * st[3] as i64
                + a2 * st[4] as i64)
                >> 14;
            let v = v.clamp(-32768, 32767) as i32;
            st[2] = st[1];
            st[1] = y;
            st[4] = st[3];
            st[3] = v;
            y = v;
        }
        y
    }

    /// Render one frame into the quadraphonic main mix.
    pub fn render(&mut self, phys: &PhysMem, mix: &mut [[f32; 4]; FRAME]) {
        if !self.playing() {
            return;
        }
        let g = self.gains[0];
        let step = if self.rate.is_finite() {
            self.rate.clamp(0.0, 64.0)
        } else {
            1.0
        };
        for out in mix.iter_mut() {
            let (l, r) = match self.interp {
                2 => (self.hist[0][1], self.hist[1][1]),
                _ => {
                    let f = self.frac;
                    let lerp = |h: [i32; 2]| h[0] as f32 + (h[1] - h[0]) as f32 * f;
                    (lerp(self.hist[0]) as i32, lerp(self.hist[1]) as i32)
                }
            };
            let l = self.filter(0, l) as f32;
            let r = if self.stereo {
                self.filter(1, r) as f32
            } else {
                l
            };
            out[0] += l * g[0];
            out[1] += r * g[1];
            out[2] += l * g[2];
            out[3] += r * g[3];
            self.frac += step;
            while self.frac >= 1.0 {
                self.frac -= 1.0;
                let (nl, nr) = self.fetch(phys).unwrap_or((0, 0));
                self.hist[0] = [self.hist[0][1], nl];
                self.hist[1] = [self.hist[1][1], nr];
            }
            if self.cur.is_none() {
                break;
            }
        }
    }
}

/// The DSP's mixing state.
pub struct Mixer {
    pub sources: Vec<Source>,
    /// Frames mixed.
    pub frames: u64,
}

impl Default for Mixer {
    fn default() -> Self {
        Mixer {
            sources: vec![Source::default(); SOURCES],
            frames: 0,
        }
    }
}

fn h16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

/// A 32-bit DSP value: high halfword first.
fn h32(b: &[u8], o: usize) -> u32 {
    (h16(b, o) as u32) << 16 | h16(b, o + 2) as u32
}

fn f32le(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn adpcm_at(b: &[u8], o: usize) -> AdpcmState {
    AdpcmState {
        ps: b[o],
        y1: h16(b, o + 2) as i16,
        y2: h16(b, o + 4) as i16,
    }
}

impl Mixer {
    /// The two regions' physical offsets in DSP RAM.
    fn regions(dsp: &[u8]) -> [u32; 2] {
        let count = |r: u32| h16(dsp, r as usize);
        let r1 = if count(REGION1) == 0 && count(REGION1_ALT) != 0 {
            REGION1_ALT
        } else {
            REGION1
        };
        [REGION0, r1]
    }

    /// One audio frame: apply both regions' pending changes (older first),
    /// mix, write the status and output structures into both regions.
    /// Returns the stereo output.
    pub fn frame(&mut self, phys: &mut PhysMem) -> [[i16; 2]; FRAME] {
        let regions = Self::regions(&phys.dsp);
        let counts = regions.map(|r| h16(&phys.dsp, r as usize));
        let order = if (counts[1].wrapping_sub(counts[0]) as i16) > 0 {
            [0, 1]
        } else {
            [1, 0]
        };
        for s in &mut self.sources {
            s.new_buffer = false;
        }
        for i in order {
            self.apply_region(phys, regions[i]);
        }
        let mut quad = [[0f32; 4]; FRAME];
        for s in &mut self.sources {
            s.render(phys, &mut quad);
        }
        let mut out = [[0i16; 2]; FRAME];
        for (o, q) in out.iter_mut().zip(&quad) {
            o[0] = (q[0] + q[2]).clamp(-32768.0, 32767.0) as i16;
            o[1] = (q[1] + q[3]).clamp(-32768.0, 32767.0) as i16;
        }
        for r in regions {
            self.write_back(phys, r, &out);
        }
        self.frames += 1;
        out
    }

    fn apply_region(&mut self, phys: &mut PhysMem, region: u32) {
        for (i, s) in self.sources.iter_mut().enumerate() {
            let off = (region + CONFIGS + i as u32 * CONFIG_SIZE) as usize;
            let cfg: [u8; CONFIG_SIZE as usize] = phys.dsp[off..off + CONFIG_SIZE as usize]
                .try_into()
                .unwrap();
            let dirty = h32(&cfg, 0);
            if dirty == 0 {
                continue;
            }
            if dirty & D_RESET != 0 {
                s.reset();
            }
            if dirty & D_COEFS != 0 {
                let c = (region + COEFS + i as u32 * 32) as usize;
                for (k, v) in s.coefs.iter_mut().enumerate() {
                    *v = h16(&phys.dsp, c + k * 2) as i16;
                }
            }
            if dirty & D_RATE != 0 {
                s.rate = f32le(&cfg, 52);
                s.interp = cfg[56];
            }
            if dirty & D_FILTER != 0 {
                s.filter_on = h16(&cfg, 58);
                s.simple = [h16(&cfg, 60) as i16, h16(&cfg, 62) as i16];
                for k in 0..5 {
                    s.biquad[k] = h16(&cfg, 64 + k * 2) as i16;
                }
            }
            for (m, bit) in D_GAIN.iter().enumerate() {
                if dirty & bit != 0 {
                    for c in 0..4 {
                        s.gains[m][c] = f32le(&cfg, 4 + m * 16 + c * 4);
                    }
                }
            }
            if dirty & D_START != 0 {
                s.sync = h16(&cfg, 162);
                let fmt = h16(&cfg, 180);
                s.stereo = fmt & 3 == 2;
                s.codec = match (fmt >> 2) & 3 {
                    0 => Codec::Pcm8,
                    2 => Codec::Adpcm,
                    _ => Codec::Pcm16,
                };
                let flags = h16(&cfg, 188);
                let b = Buffer {
                    addr: h32(&cfg, 172),
                    len: h32(&cfg, 176),
                    id: h16(&cfg, 190),
                    looping: flags & 2 != 0,
                    adpcm: (flags & 1 != 0).then(|| adpcm_at(&cfg, 182)),
                };
                if b.adpcm.is_none() && s.codec == Codec::Adpcm {
                    s.adpcm = AdpcmState::default();
                }
                s.start(b, h32(&cfg, 164));
            }
            if dirty & D_QUEUE != 0 {
                let bm = h16(&cfg, 74);
                for k in 0..4 {
                    if bm & (1 << k) == 0 {
                        continue;
                    }
                    let o = 76 + k * 20;
                    s.enqueue(Buffer {
                        addr: h32(&cfg, o),
                        len: h32(&cfg, o + 4),
                        id: h16(&cfg, o + 16),
                        looping: cfg[o + 15] != 0,
                        adpcm: (cfg[o + 14] != 0).then(|| adpcm_at(&cfg, o + 8)),
                    });
                }
            }
            if dirty & D_ACTIVE != 0 {
                s.active = h16(&cfg, 160) != 0;
            }
            // Consumed: the application only ORs in what it changes next.
            phys.dsp[off..off + 4].fill(0);
            phys.dsp[off + 74..off + 76].fill(0);
        }
    }

    fn write_back(&self, phys: &mut PhysMem, region: u32, out: &[[i16; 2]; FRAME]) {
        let dsp = &mut phys.dsp;
        for (i, s) in self.sources.iter().enumerate() {
            let o = (region + STATUS + i as u32 * STATUS_SIZE) as usize;
            let st = &mut dsp[o..o + STATUS_SIZE as usize];
            st[0] = s.playing() as u8;
            st[1] = s.new_buffer as u8;
            st[2..4].copy_from_slice(&s.sync.to_le_bytes());
            st[4..6].copy_from_slice(&((s.pos >> 16) as u16).to_le_bytes());
            st[6..8].copy_from_slice(&(s.pos as u16).to_le_bytes());
            st[8..10].copy_from_slice(&s.cur.map_or(0, |b| b.id).to_le_bytes());
            st[10..12].copy_from_slice(&s.finished_id.to_le_bytes());
        }
        let o = (region + OUTPUT) as usize;
        for (k, s) in out.iter().enumerate() {
            dsp[o + k * 2..o + k * 2 + 2].copy_from_slice(&s[0].to_le_bytes());
            let r = o + 320 + k * 2;
            dsp[r..r + 2].copy_from_slice(&s[1].to_le_bytes());
        }
    }
}

// ---- savestates ----

use aruan_snap::{Reader, Result as SnapResult, Writer};

fn save_adpcm(w: &mut Writer, a: &AdpcmState) {
    w.u8(a.ps);
    w.u16(a.y1 as u16);
    w.u16(a.y2 as u16);
}

fn load_adpcm(r: &mut Reader) -> SnapResult<AdpcmState> {
    Ok(AdpcmState {
        ps: r.u8()?,
        y1: r.u16()? as i16,
        y2: r.u16()? as i16,
    })
}

fn save_buffer(w: &mut Writer, b: &Buffer) {
    w.u32(b.addr);
    w.u32(b.len);
    w.u16(b.id);
    w.bool(b.looping);
    w.bool(b.adpcm.is_some());
    save_adpcm(w, &b.adpcm.unwrap_or_default());
}

fn load_buffer(r: &mut Reader) -> SnapResult<Buffer> {
    let addr = r.u32()?;
    let len = r.u32()?;
    let id = r.u16()?;
    let looping = r.bool()?;
    let some = r.bool()?;
    let a = load_adpcm(r)?;
    Ok(Buffer {
        addr,
        len,
        id,
        looping,
        adpcm: some.then_some(a),
    })
}

fn i16s(r: &mut Reader, dst: &mut [i16]) -> SnapResult<()> {
    let v = r.u16s()?;
    if v.len() != dst.len() {
        return Err("savestate size mismatch".into());
    }
    for (d, s) in dst.iter_mut().zip(v) {
        *d = s as i16;
    }
    Ok(())
}

impl Source {
    fn save(&self, w: &mut Writer) {
        w.bool(self.active);
        w.u16(self.sync);
        w.bool(self.stereo);
        w.u8(self.codec as u8);
        w.u32(self.rate.to_bits());
        w.u8(self.interp);
        for g in self.gains.iter().flatten() {
            w.u32(g.to_bits());
        }
        w.u16s(&self.coefs.map(|c| c as u16));
        w.u16(self.filter_on);
        w.u16s(&self.simple.map(|c| c as u16));
        w.u16s(&self.biquad.map(|c| c as u16));
        w.bool(self.cur.is_some());
        save_buffer(w, &self.cur.unwrap_or_default());
        w.u32(self.pos);
        w.u32(self.queue.len() as u32);
        for b in &self.queue {
            save_buffer(w, b);
        }
        save_adpcm(w, &self.adpcm);
        w.u32(self.frac.to_bits());
        for h in self.hist.iter().flatten() {
            w.i32(*h);
        }
        for f in self.fstate.iter().flatten() {
            w.i32(*f);
        }
        w.bool(self.new_buffer);
    }

    fn load(r: &mut Reader) -> SnapResult<Source> {
        let mut s = Source {
            active: r.bool()?,
            sync: r.u16()?,
            stereo: r.bool()?,
            codec: match r.u8()? {
                0 => Codec::Pcm8,
                1 => Codec::Pcm16,
                2 => Codec::Adpcm,
                _ => return Err("savestate: bad sample format".into()),
            },
            rate: f32::from_bits(r.u32()?),
            interp: r.u8()?,
            ..Source::default()
        };
        for g in s.gains.iter_mut().flatten() {
            *g = f32::from_bits(r.u32()?);
        }
        i16s(r, &mut s.coefs)?;
        s.filter_on = r.u16()?;
        i16s(r, &mut s.simple)?;
        i16s(r, &mut s.biquad)?;
        let some = r.bool()?;
        let cur = load_buffer(r)?;
        s.cur = some.then_some(cur);
        s.pos = r.u32()?;
        let n = r.u32()? as usize;
        if n > r.remaining() / 16 {
            return Err("savestate truncated".into());
        }
        s.queue = (0..n).map(|_| load_buffer(r)).collect::<SnapResult<_>>()?;
        s.adpcm = load_adpcm(r)?;
        s.frac = f32::from_bits(r.u32()?);
        for h in s.hist.iter_mut().flatten() {
            *h = r.i32()?;
        }
        for f in s.fstate.iter_mut().flatten() {
            *f = r.i32()?;
        }
        s.new_buffer = r.bool()?;
        Ok(s)
    }
}

impl Mixer {
    pub fn save(&self, w: &mut Writer) {
        w.u64(self.frames);
        w.u32(self.sources.len() as u32);
        for s in &self.sources {
            s.save(w);
        }
        // Appended later (states without it load with 0s).
        let ids: Vec<u16> = self.sources.iter().map(|s| s.finished_id).collect();
        w.u16s(&ids);
    }

    pub fn load(&mut self, r: &mut Reader) -> SnapResult<()> {
        self.frames = r.u64()?;
        let n = r.u32()? as usize;
        if n != SOURCES {
            return Err("savestate: bad DSP source count".into());
        }
        self.sources = (0..n).map(|_| Source::load(r)).collect::<SnapResult<_>>()?;
        if r.remaining() > 0 {
            let ids = r.u16s()?;
            if ids.len() != SOURCES {
                return Err("savestate: bad DSP source count".into());
            }
            for (s, id) in self.sources.iter_mut().zip(ids) {
                s.finished_id = id;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-encode one ADPCM frame: header + 14 nibbles.
    fn frame(ps: u8, nibbles: [i8; 14]) -> [u8; 8] {
        let mut f = [0u8; 8];
        f[0] = ps;
        for (i, n) in nibbles.iter().enumerate() {
            let v = (*n as u8) & 0xF;
            f[1 + i / 2] |= if i & 1 == 0 { v << 4 } else { v };
        }
        f
    }

    #[test]
    fn adpcm_scale_and_prediction() {
        // Predictor 0 = (c1 1.0, c2 0.0) in s5.11: each sample adds the
        // nibble << scale to the previous one.
        let mut coefs = [0i16; 16];
        coefs[0] = 2048;
        // Predictor 1 = (2.0, -1.0): linear extrapolation.
        coefs[2] = 4096;
        coefs[3] = -2048;
        let data = frame(0x02, [1, 1, 1, -1, -8, 7, 0, 0, 0, 0, 0, 0, 0, 0]);
        let mut st = AdpcmState::default();
        let s = decode_adpcm(&data, 14, &mut st, &coefs);
        assert_eq!(&s[..7], &[4, 8, 12, 8, -24, 4, 4]);
        // Extrapolate from (y2, y1) = (4, 8): 12, 16, ... plus nibble.
        let data = frame(0x10, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let mut st = AdpcmState {
            ps: 0,
            y1: 8,
            y2: 4,
        };
        let s = decode_adpcm(&data, 4, &mut st, &coefs);
        assert_eq!(s, vec![12, 16, 21, 26]);
        assert_eq!((st.y1, st.y2), (26, 21));
    }

    #[test]
    fn adpcm_clamps_and_crosses_frames() {
        let mut coefs = [0i16; 16];
        coefs[0] = 2048;
        let mut data = frame(0x0C, [7; 14]).to_vec();
        data.extend(frame(0x00, [-1; 14]));
        let mut st = AdpcmState::default();
        let s = decode_adpcm(&data, 28, &mut st, &coefs);
        assert_eq!(s[0], 28672);
        assert_eq!(s[1], 32767);
        assert_eq!(s[13], 32767);
        // The second frame's header (scale 1) takes over.
        assert_eq!(s[14], 32766);
        assert_eq!(s[27], 32767 - 14);
    }

    fn phys() -> PhysMem {
        PhysMem::new(false)
    }

    const FC: u32 = 0x2000_0000;

    fn put_pcm16(p: &mut PhysMem, addr: u32, v: &[i16]) {
        for (i, s) in v.iter().enumerate() {
            p.write16(addr + i as u32 * 2, *s as u16);
        }
    }

    fn unity(s: &mut Source) {
        s.active = true;
        s.gains[0] = [1.0, 1.0, 0.0, 0.0];
        s.interp = 2;
    }

    #[test]
    fn queue_plays_in_order_then_stops() {
        let mut p = phys();
        put_pcm16(&mut p, FC, &[100; 100]);
        put_pcm16(&mut p, FC + 0x1000, &[200; 100]);
        let mut s = Source::default();
        unity(&mut s);
        s.start(
            Buffer {
                addr: FC,
                len: 100,
                id: 1,
                ..Default::default()
            },
            0,
        );
        s.enqueue(Buffer {
            addr: FC + 0x1000,
            len: 100,
            id: 2,
            ..Default::default()
        });
        let mut mix = [[0f32; 4]; FRAME];
        s.render(&p, &mut mix);
        // Two samples of delay, then buffer 1, then buffer 2.
        assert_eq!(mix[0][0], 0.0);
        assert_eq!(mix[1][0], 100.0);
        assert_eq!(mix[100][0], 100.0);
        assert_eq!(mix[101][0], 200.0);
        assert!(s.new_buffer);
        assert_eq!(s.cur.unwrap().id, 2);
        let mut mix = [[0f32; 4]; FRAME];
        s.render(&p, &mut mix);
        assert_eq!(mix[0][0], 200.0);
        assert!(!s.playing(), "both buffers played out");
    }

    #[test]
    fn looping_buffer_restarts_with_its_adpcm_context() {
        let mut p = phys();
        // One frame: predictor 0 (1.0) scale 0, nibbles +1: y1 + 1 each.
        let f = frame(0x00, [1; 14]);
        p.slice_mut(FC, 8).unwrap().copy_from_slice(&f);
        let mut s = Source::default();
        unity(&mut s);
        s.codec = Codec::Adpcm;
        s.coefs[0] = 2048;
        let ctx = AdpcmState {
            ps: 0,
            y1: 1000,
            y2: 0,
        };
        s.start(
            Buffer {
                addr: FC,
                len: 14,
                id: 7,
                looping: true,
                adpcm: Some(ctx),
            },
            0,
        );
        let mut mix = [[0f32; 4]; FRAME];
        s.render(&p, &mut mix);
        // Samples 1001..1014, then the loop reloads y1 = 1000.
        assert_eq!(mix[1][0], 1001.0);
        assert_eq!(mix[14][0], 1014.0);
        assert_eq!(mix[15][0], 1001.0);
        assert!(s.playing());
        assert!(!s.new_buffer, "a loop is not a new buffer");
    }

    #[test]
    fn rate_halves_consumption() {
        let mut p = phys();
        let ramp: Vec<i16> = (0..200).map(|i| i * 10).collect();
        put_pcm16(&mut p, FC, &ramp);
        let mut s = Source::default();
        unity(&mut s);
        s.interp = 1;
        s.rate = 0.5;
        s.start(
            Buffer {
                addr: FC,
                len: 200,
                id: 1,
                ..Default::default()
            },
            0,
        );
        let mut mix = [[0f32; 4]; FRAME];
        s.render(&p, &mut mix);
        assert_eq!(s.pos, 80, "half a sample per output sample");
        // Linear interpolation lands between input samples.
        let d = mix[41][0] - mix[40][0];
        assert!((d - 5.0).abs() < 0.01, "{d}");
    }

    /// The shared-memory protocol: a start written into region 1 with the
    /// documented field offsets plays, clears its dirty flags and shows
    /// up in the status of both regions.
    #[test]
    fn region_start_updates_status() {
        let mut p = phys();
        let samples: Vec<i16> = vec![1000; 400];
        put_pcm16(&mut p, FC, &samples);
        let r = REGION1 as usize;
        let c = r + CONFIGS as usize + 3 * CONFIG_SIZE as usize;
        let put16 =
            |p: &mut PhysMem, o: usize, v: u16| p.dsp[o..o + 2].copy_from_slice(&v.to_le_bytes());
        let put32 = |p: &mut PhysMem, o: usize, v: u32| {
            p.dsp[o..o + 2].copy_from_slice(&((v >> 16) as u16).to_le_bytes());
            p.dsp[o + 2..o + 4].copy_from_slice(&(v as u16).to_le_bytes());
        };
        put16(&mut p, REGION0 as usize, 4);
        put16(&mut p, r, 5);
        put32(&mut p, c, D_ACTIVE | D_RATE | D_START | 1 << 9);
        p.dsp[c + 4..c + 8].copy_from_slice(&0.5f32.to_le_bytes());
        p.dsp[c + 8..c + 12].copy_from_slice(&0.5f32.to_le_bytes());
        p.dsp[c + 52..c + 56].copy_from_slice(&1.0f32.to_le_bytes());
        put16(&mut p, c + 160, 1);
        put16(&mut p, c + 162, 2);
        put32(&mut p, c + 172, FC);
        put32(&mut p, c + 176, 400);
        put16(&mut p, c + 180, 1 | 1 << 2);
        put16(&mut p, c + 190, 9);
        let mut m = Mixer::default();
        let out = m.frame(&mut p);
        assert_eq!(h32(&p.dsp, c), 0, "dirty flags consumed");
        assert_eq!(out[10], [500, 500]);
        for reg in [REGION0, REGION1] {
            let st = (reg + STATUS + 3 * STATUS_SIZE) as usize;
            assert_eq!(p.dsp[st], 1);
            assert_eq!(h16(&p.dsp, st + 2), 2, "sync count echoed");
            assert_eq!(h32(&p.dsp, st + 4), 160);
            assert_eq!(h16(&p.dsp, st + 8), 9);
            let o = (reg + OUTPUT) as usize;
            assert_eq!(h16(&p.dsp, o + 20) as i16, 500);
        }
        // Nothing new: the frame continues without restarting.
        m.frame(&mut p);
        let st = (REGION1 + STATUS + 3 * STATUS_SIZE) as usize;
        assert_eq!(h32(&p.dsp, st + 4), 320);
        // Reset + inactive stops it.
        put32(&mut p, c, D_ACTIVE | D_RESET);
        put16(&mut p, c + 160, 0);
        put16(&mut p, r, 7);
        m.frame(&mut p);
        assert_eq!(p.dsp[st], 0);
    }

    /// When the last queued buffer plays out, the status reports it like a
    /// buffer change: dirty byte set, current id 0, finished id (+10) = the
    /// buffer that ended. Applications mark their last buffer done only
    /// from that (Kirby: Planet Robobot's opening movie waited forever for
    /// its last audio buffer and the game stayed black).
    #[test]
    fn running_dry_reports_the_finished_buffer() {
        let mut p = phys();
        put_pcm16(&mut p, FC, &[1000; 200]);
        put_pcm16(&mut p, FC + 0x1000, &[1000; 200]);
        let r = REGION0 as usize;
        let c = r + CONFIGS as usize;
        let put16 =
            |p: &mut PhysMem, o: usize, v: u16| p.dsp[o..o + 2].copy_from_slice(&v.to_le_bytes());
        let put32 = |p: &mut PhysMem, o: usize, v: u32| {
            p.dsp[o..o + 2].copy_from_slice(&((v >> 16) as u16).to_le_bytes());
            p.dsp[o + 2..o + 4].copy_from_slice(&(v as u16).to_le_bytes());
        };
        put16(&mut p, r, 1);
        put32(&mut p, c, D_ACTIVE | D_RATE | D_START | D_QUEUE);
        p.dsp[c + 52..c + 56].copy_from_slice(&1.0f32.to_le_bytes());
        put16(&mut p, c + 160, 1);
        put16(&mut p, c + 162, 4);
        put32(&mut p, c + 172, FC);
        put32(&mut p, c + 176, 200);
        put16(&mut p, c + 180, 1 | 1 << 2);
        put16(&mut p, c + 190, 9);
        // Queue slot 0: buffer 10, 200 samples.
        put16(&mut p, c + 74, 1);
        put32(&mut p, c + 76, FC + 0x1000);
        put32(&mut p, c + 80, 200);
        put16(&mut p, c + 92, 10);
        let mut m = Mixer::default();
        let st = (REGION0 + STATUS) as usize;
        let status = |p: &PhysMem| {
            (
                p.dsp[st],
                p.dsp[st + 1],
                h16(&p.dsp, st + 8),
                h16(&p.dsp, st + 10),
            )
        };
        m.frame(&mut p);
        assert_eq!(status(&p), (1, 0, 9, 0), "first buffer playing");
        m.frame(&mut p);
        assert_eq!(status(&p), (1, 1, 10, 9), "buffer 10 began, 9 ended");
        m.frame(&mut p);
        assert_eq!(status(&p), (0, 1, 0, 10), "ran dry: 10 ended, none current");
        m.frame(&mut p);
        assert_eq!(status(&p), (0, 0, 0, 10), "reported once");
        // The finished id survives a savestate.
        let mut w = Writer::new();
        m.save(&mut w);
        let mut n = Mixer::default();
        n.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(n.sources[0].finished_id, 10);
    }
}
