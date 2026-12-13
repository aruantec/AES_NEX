//! Upscaled shadow rendering.
//!
//! The native picture in RDRAM stays exactly what the RDP draws (games
//! read frame buffers and Z back). Next to it, every colour image the
//! RDP draws into gets a shadow surface `n` times wider and taller, in
//! the same pixel format, and every primitive is drawn a second time
//! into the shadows: the edge walker runs over the scaled edges (same
//! slopes, positions times `n`), attributes step per shadow pixel (their
//! X / Y derivatives divided by `n`), Z goes to the shadow of the Z
//! image, coverage is sampled at shadow resolution, and textures are
//! sampled at the finer coordinates (bilinear magnification when the
//! game filters; copy-mode rectangles stay nearest, so sprites stay
//! sharp). The VI scans the shadow out instead of RDRAM when its origin
//! lies in one.
//!
//! Who decides what: the interface side (`Hi`, on the emulation thread)
//! tracks the registers that place images, assigns shadow slots, seeds a
//! new or stale shadow with the native pixels (scaled up), and marks
//! shadows stale when anything else writes their native bytes (CPU,
//! DMA, or the RDP drawing through another image that overlaps them).
//! The drawing side (`Engine`, a raster of its own with the same state
//! as the native one) runs those decisions in order — in line, or on its
//! own thread from entries queued next to the native batches. Shadows
//! never feed back into emulated state, so only the VI ever waits for
//! them.

use super::pool::Pool;
use super::raster::{Raster, fill_pixel};
use super::state::{Image, Modes, Scissor, cycle, size};
use super::tex::{axis, wrap};
use super::tmem::Texels;
use super::walk::{Attr, Walk};
use super::{Target, Vram};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;

/// Shadow surfaces kept at once.
pub const SLOTS: usize = 16;
/// No surface.
pub const NONE: u8 = 0xFF;
/// Largest shadow side, in pixels.
const MAX_SIDE: u32 = 8192;
/// VI fields a shadow may go undrawn and unshown before it is dropped.
const STALE_FIELDS: u64 = 240;

const RDRAM_MASK: u32 = 0x7F_FFFF;

/// Bytes per pixel of a colour image size (0: not shadowed).
pub fn bpp(size: u8) -> u32 {
    match size {
        size::B8 => 1,
        size::B16 => 2,
        size::B32 => 4,
        _ => 0,
    }
}

/// One shadow: native image `addr` / `width` / `size`, `rows` native
/// rows, stored `n` times larger in both directions.
#[derive(Default)]
pub struct Surface {
    pub addr: u32,
    pub width: u32,
    pub size: u8,
    pub rows: u32,
    pub n: u32,
    pub mem: Vec<u8>,
    /// Hidden bits, one byte per halfword of `mem` (16-bit coverage, Z).
    pub hidden: Vec<u8>,
    /// The host-GPU form instead of `mem` / `hidden` (read back from the
    /// GPU, one word per shadow pixel): 16-bit pixels with their two
    /// hidden bits at 17:16, 32-bit pixels as the big-endian word, 8-bit
    /// ones in the low byte.
    pub words: Vec<u32>,
}

impl Surface {
    /// Width in shadow pixels.
    pub fn hi_width(&self) -> u32 {
        self.width * self.n
    }

    /// Height in shadow pixels.
    pub fn hi_rows(&self) -> u32 {
        self.rows * self.n
    }

    /// Colour and 3-bit coverage of shadow pixel (x, y), in range.
    #[inline]
    pub fn rgb_cvg(&self, x: u32, y: u32) -> ([u8; 3], u8) {
        let i = (y * self.hi_width() + x) as usize;
        if !self.words.is_empty() {
            let mut o = [0u32];
            self.decode_span(i, &mut o, true);
            let p = o[0];
            let c = [(p >> 16) as u8, (p >> 8) as u8, p as u8];
            let w = self.words[i];
            let cvg = match self.size {
                size::B16 => (((w & 1) as u8) << 2) | (w >> 16) as u8 & 3,
                size::B32 => (w as u8) >> 5,
                _ => 7,
            };
            return (c, cvg);
        }
        let e = |v: u16| -> u8 {
            let v = (v & 31) as u8;
            (v << 3) | (v >> 2)
        };
        match self.size {
            size::B16 => {
                let a = i * 2;
                let p = u16::from_be_bytes([self.mem[a], self.mem[a + 1]]);
                let cvg = (((p & 1) as u8) << 2) | (self.hidden[i] & 3);
                ([e(p >> 11), e(p >> 6), e(p >> 1)], cvg)
            }
            size::B32 => {
                let a = i * 4;
                let m = &self.mem[a..a + 4];
                ([m[0], m[1], m[2]], m[3] >> 5)
            }
            _ => {
                let v = self.mem[i];
                ([v, v, v], 7)
            }
        }
    }

    /// Shadow row `y` from column `x0` on, packed 0x00RRGGBB (bit 24:
    /// full coverage, when `cvg`); black past the shadow's end. Like the
    /// VI's reads of RDRAM, a picture line that runs past the end of an
    /// image row goes on at the start of the next one (an origin that
    /// is not at the start of a row staggers the picture that way).
    pub fn decode_row(&self, x0: usize, y: usize, out: &mut [u32], cvg: bool) {
        let (w, h) = (self.hi_width() as usize, self.hi_rows() as usize);
        let n = self.n.max(1) as usize;
        let (mut x, mut y, mut at) = (x0, y, 0);
        if w > 0 {
            // Whole native rows within the offset.
            y += x / w * n;
            x %= w;
        }
        while at < out.len() {
            if y >= h || w == 0 {
                out[at..].fill(0);
                return;
            }
            let k = (out.len() - at).min(w - x);
            self.decode_span(y * w + x, &mut out[at..at + k], cvg);
            at += k;
            x = 0;
            y += n;
        }
    }

    /// Shadow pixel (x, y) as stored: (16- / 32- / 8-bit value, its two
    /// hidden bits).
    pub fn raw(&self, x: u32, y: u32) -> (u32, u8) {
        let i = (y * self.hi_width() + x) as usize;
        if !self.words.is_empty() {
            let w = self.words[i];
            return match self.size {
                size::B16 => (w & 0xFFFF, (w >> 16) as u8 & 3),
                size::B32 => (w, 0),
                _ => (w & 0xFF, 0),
            };
        }
        match self.size {
            size::B16 => (
                u16::from_be_bytes([self.mem[i * 2], self.mem[i * 2 + 1]]) as u32,
                self.hidden[i] & 3,
            ),
            size::B32 => (
                u32::from_be_bytes([
                    self.mem[i * 4],
                    self.mem[i * 4 + 1],
                    self.mem[i * 4 + 2],
                    self.mem[i * 4 + 3],
                ]),
                0,
            ),
            _ => (self.mem[i] as u32, 0),
        }
    }

    /// Pixels `base..` of the shadow (as a flat array) into `out`.
    fn decode_span(&self, base: usize, out: &mut [u32], cvg: bool) {
        let n = out.len();
        let e = |v: u32| -> u32 {
            let v = v & 31;
            (v << 3) | (v >> 2)
        };
        if !self.words.is_empty() {
            let px = &self.words[base..base + n];
            match self.size {
                size::B16 => {
                    for (o, &w) in out.iter_mut().zip(px) {
                        let full = cvg && w & 1 != 0 && w >> 16 & 3 == 3;
                        *o = e(w >> 11) << 16 | e(w >> 6) << 8 | e(w >> 1) | (full as u32) << 24;
                    }
                }
                size::B32 => {
                    for (o, &w) in out.iter_mut().zip(px) {
                        let full = cvg && (w as u8) >> 5 == 7;
                        *o = w >> 8 | (full as u32) << 24;
                    }
                }
                _ => {
                    for (o, &w) in out.iter_mut().zip(px) {
                        *o = (w & 0xFF) * 0x01_0101 | (cvg as u32) << 24;
                    }
                }
            }
            return;
        }
        match self.size {
            size::B16 => {
                let px = &self.mem[base * 2..(base + n) * 2];
                let hid = &self.hidden[base..base + n];
                for ((o, p), &hb) in out.iter_mut().zip(px.chunks_exact(2)).zip(hid) {
                    let p = u16::from_be_bytes([p[0], p[1]]) as u32;
                    let full = cvg && p & 1 != 0 && hb & 3 == 3;
                    *o = e(p >> 11) << 16 | e(p >> 6) << 8 | e(p >> 1) | (full as u32) << 24;
                }
            }
            size::B32 => {
                let px = &self.mem[base * 4..(base + n) * 4];
                for (o, p) in out.iter_mut().zip(px.chunks_exact(4)) {
                    let full = cvg && p[3] >> 5 == 7;
                    *o = (p[0] as u32) << 16
                        | (p[1] as u32) << 8
                        | p[2] as u32
                        | (full as u32) << 24;
                }
            }
            _ => {
                for (o, &v) in out.iter_mut().zip(&self.mem[base..base + n]) {
                    *o = (v as u32) * 0x01_0101 | (cvg as u32) << 24;
                }
            }
        }
    }

    fn reset(&mut self, addr: u32, width: u32, size: u8, rows: u32, n: u32) {
        *self = Surface {
            addr,
            width,
            size,
            rows: 0,
            n,
            mem: Vec::new(),
            hidden: Vec::new(),
            words: Vec::new(),
        };
        self.grow(rows);
    }

    /// At least `rows` native rows (new ones blank).
    fn grow(&mut self, rows: u32) {
        if rows <= self.rows {
            return;
        }
        self.rows = rows;
        let len = (self.hi_width() * self.hi_rows() * bpp(self.size)) as usize;
        self.mem.resize(len, 0);
        self.hidden.resize(len.div_ceil(2), 0);
    }
}

/// What the drawing side and the VI share.
pub struct Shared {
    pub slots: Vec<Mutex<Surface>>,
    /// Jobs of the queued SCAN entries, in order.
    pub(super) scans: Mutex<std::collections::VecDeque<ScanJob>>,
    /// The host-GPU drawing side hit a device error: the shadows stopped
    /// changing and the owner should go back to the software renderer.
    pub(super) failed: std::sync::atomic::AtomicBool,
    done: AtomicU64,
    /// Time the drawing thread spent drawing (ns).
    pub busy_ns: AtomicU64,
    lock: Mutex<()>,
    wake: Condvar,
}

impl Shared {
    fn new() -> Arc<Shared> {
        Arc::new(Shared {
            slots: (0..SLOTS).map(|_| Mutex::new(Surface::default())).collect(),
            scans: Mutex::new(std::collections::VecDeque::new()),
            failed: std::sync::atomic::AtomicBool::new(false),
            done: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        })
    }

    pub(super) fn wait_for(&self, seq: u64) {
        for _ in 0..200 {
            if self.done.load(Ordering::Acquire) >= seq {
                return;
            }
            std::hint::spin_loop();
        }
        let mut g = self.lock.lock().unwrap();
        while self.done.load(Ordering::Acquire) < seq {
            g = self.wake.wait(g).unwrap();
        }
    }
}

/// A colour shadow and its Z shadow as a drawing target.
struct HiFb<'a> {
    c: &'a mut [u8],
    ch: &'a mut [u8],
    z: &'a mut [u8],
    zh: &'a mut [u8],
}

impl Target for HiFb<'_> {
    const HI: bool = true;
    const MASK: u32 = u32::MAX;
    #[inline(always)]
    fn color(&mut self) -> (&mut [u8], &mut [u8]) {
        (&mut *self.c, &mut *self.ch)
    }
    #[inline(always)]
    fn depth(&mut self) -> (&mut [u8], &mut [u8]) {
        (&mut *self.z, &mut *self.zh)
    }
    fn parts(&mut self) -> [(usize, usize); 4] {
        let p = |s: &mut [u8]| (s.as_mut_ptr() as usize, s.len());
        [p(self.c), p(self.ch), p(self.z), p(self.zh)]
    }
    unsafe fn from_parts(p: [(usize, usize); 4]) -> Self {
        // SAFETY: the caller's contract.
        let s = |(a, l): (usize, usize)| unsafe { std::slice::from_raw_parts_mut(a as *mut u8, l) };
        HiFb {
            c: s(p[0]),
            ch: s(p[1]),
            z: s(p[2]),
            zh: s(p[3]),
        }
    }
}

/// `w` with every position times `n` and every per-pixel / per-line
/// derivative divided by `n`, describing the same planes on the finer
/// grid. The attribute origin moves to the top of the scaled YH's
/// sub-line (it starts at the top of the native YH's scanline).
pub fn scale_walk(w: &Walk, n: i32) -> Walk {
    let n64 = n as i64;
    let ystart = (w.yh & !3) as i64;
    let yh = w.yh as i64 * n64;
    // Quarter lines of the fine grid between the two origins, and the
    // native scanlines that makes.
    let dq = (yh & !3) - ystart * n64;
    let den = 4 * n64;
    let at = |x: i32, d: i32| x as i64 + d as i64 * dq / den;
    let sat = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    let mut o = *w;
    o.yh = sat(yh);
    o.ym = sat(w.ym as i64 * n64);
    o.yl = sat(w.yl as i64 * n64);
    o.xh = sat(at(w.xh, w.dxhdy) * n64);
    o.xm = sat(at(w.xm, w.dxmdy) * n64);
    o.xl = sat(w.xl as i64 * n64);
    let lane = |b: i32, de: i32| b.wrapping_add((de as i64 * dq / den) as i32);
    let b = &w.base;
    let de = &w.de;
    o.base = Attr {
        r: lane(b.r, de.r),
        g: lane(b.g, de.g),
        b: lane(b.b, de.b),
        a: lane(b.a, de.a),
        s: lane(b.s, de.s),
        t: lane(b.t, de.t),
        w: lane(b.w, de.w),
        z: lane(b.z, de.z),
    };
    let div = |a: &Attr| Attr {
        r: a.r / n,
        g: a.g / n,
        b: a.b / n,
        a: a.a / n,
        s: a.s / n,
        t: a.t / n,
        w: a.w / n,
        z: a.z / n,
    };
    o.dx = div(&w.dx);
    o.de = div(&w.de);
    o.dy = div(&w.dy);
    o
}

/// Entry kinds of the queue to the drawing thread (first word, bits
/// 63:56).
pub(super) mod entry {
    /// A command: (len << 16 | color slot << 8 | Z slot), then `len`
    /// words as the native batch holds them (loads with their bytes).
    pub const CMD: u64 = 1;
    /// (size << 8 | slot), addr << 32 | width, rows.
    pub const BIND: u64 = 2;
    /// slot, image byte offset, mem bytes << 32 | hidden bytes, then
    /// both, padded.
    pub const SEED: u64 = 3;
    /// slot.
    pub const DROP: u64 = 4;
    /// step << 8 | slot, x0 << 32 | y0: run the next queued `ScanJob`
    /// on it.
    pub const SCAN: u64 = 5;
}

/// Work on a finished shadow run by the drawing side in queue order
/// (after every entry queued before it, before any queued after): the
/// VI's scan-out, with the band pool to spread it over.
pub type ScanJob = Box<dyn FnOnce(&View, Option<&Arc<Pool>>, Option<&mut dyn HiScan>) + Send>;

/// Everything the upscaled scan-out of a field needs besides the shadow
/// (vi.rs `scan_out_hi`, which builds it).
#[derive(Clone, Copy, Debug, Default)]
pub struct ScanSpec {
    /// Picture size.
    pub ow: u32,
    pub oh: u32,
    /// Shadow area decoded (fine pixels).
    pub hc: u32,
    pub hr: u32,
    pub n: u32,
    pub dither: bool,
    pub resample: bool,
    pub gamma: bool,
    pub interlaced: bool,
    pub field: u32,
    pub h_ref: i32,
    pub h_start: i32,
    pub h_end: i32,
    pub v_ref: i32,
    pub v_start: i32,
    pub v_end: i32,
    pub x_off: i32,
    pub x_scale: i32,
    pub y_off: i32,
    pub y_scale: i32,
}

/// A drawing side that keeps its shadows elsewhere (the host GPU): it
/// scans them out itself, or makes the `Surface` current for a CPU
/// reader.
pub trait HiScan {
    #[cfg(feature = "host-gpu")]
    fn take_direct(&mut self) -> Option<crate::present::Frame> { None }
    /// The picture of `spec` from the shadow `view` names, `ow` x `oh`
    /// words into `out` (rows of the other field of an interlaced
    /// picture undefined). False: it can't (the CPU scan-out runs on the
    /// `Surface` after `read_back`).
    fn scan(&mut self, view: &View, spec: &ScanSpec, out: &mut Vec<u32>) -> bool;
    /// Make `view`'s `Surface` hold the shadow.
    fn read_back(&mut self, view: &View);
}

/// Rows of a shadow per band stripe.
pub(super) const STRIPE: u32 = 16;

/// A locked shadow as the bands draw into it: its buffers and shape.
#[derive(Clone, Copy)]
struct SurfView {
    /// Native image address.
    addr: u32,
    mem: (usize, usize),
    hidden: (usize, usize),
    width: u32,
    rows: u32,
    n: u32,
    size: u8,
}

impl SurfView {
    fn of(s: &mut Surface) -> SurfView {
        SurfView {
            addr: s.addr,
            mem: (s.mem.as_mut_ptr() as usize, s.mem.len()),
            hidden: (s.hidden.as_mut_ptr() as usize, s.hidden.len()),
            width: s.width,
            rows: s.rows,
            n: s.n,
            size: s.size,
        }
    }

    fn hi_width(&self) -> u32 {
        self.width * self.n
    }

    fn hi_rows(&self) -> u32 {
        self.rows * self.n
    }
}

/// One step for the bands.
enum Op<'a> {
    /// A command for shadow `cs` (Z shadow `zs`); loads read `tex`
    /// (bytes, RDRAM address of the first).
    Cmd {
        cs: u8,
        zs: u8,
        words: &'a [u64],
        tex: Option<(&'a [u8], u32)>,
    },
    /// Native pixels from image byte `off` on (`seed_rows`).
    Seed {
        slot: u8,
        off: u32,
        mem: &'a [u8],
        hid: &'a [u8],
    },
}

/// The drawing side. Shadows are cut into stripes of `STRIPE` rows
/// dealt round-robin to bands; every band runs every command with a
/// raster of its own (same state) and draws only into its own stripes,
/// so even small primitives spread over the helper threads and no two
/// bands touch the same bytes.
pub struct Engine {
    bands: Vec<Mutex<Raster>>,
    pool: Option<Arc<Pool>>,
    n: u32,
    shared: Arc<Shared>,
    /// Z target for draws whose Z image has no usable shadow.
    scratch: (Vec<u8>, Vec<u8>),
}

impl Engine {
    fn new(native: &Raster, n: u32, shared: Arc<Shared>, helpers: usize) -> Engine {
        let k = helpers + 1;
        let bands = (0..k)
            .map(|b| {
                let mut r = native.clone_state();
                r.hi_n = n;
                r.hi_stripe = (b as u32, k as u32);
                Mutex::new(r)
            })
            .collect();
        Engine {
            bands,
            pool: (helpers > 0).then(|| Arc::new(Pool::new(helpers))),
            n,
            shared,
            scratch: (Vec::new(), Vec::new()),
        }
    }

    /// Texture bindings point into shadow buffers: a shadow that
    /// changes shape (reallocated) or goes away drops them all.
    fn unbind_fb(&mut self, slot: usize) {
        for b in &self.bands {
            for f in b.lock().unwrap().fb.iter_mut() {
                if f.is_some_and(|f| f.slot as usize == slot) {
                    *f = None;
                }
            }
        }
    }

    fn bind(&mut self, slot: usize, addr: u32, width: u32, sz: u8, rows: u32) {
        self.unbind_fb(slot);
        let mut s = self.shared.slots[slot].lock().unwrap();
        if s.addr == addr && s.width == width && s.size == sz && s.n == self.n && !s.mem.is_empty()
        {
            s.grow(rows);
        } else {
            s.reset(addr, width, sz, rows, self.n);
        }
    }

    fn drop_slot(&mut self, slot: usize) {
        self.unbind_fb(slot);
        *self.shared.slots[slot].lock().unwrap() = Surface::default();
    }

    /// Run one command: state commands as they are, drawing commands
    /// into shadow `cs` (with Z shadow `zs`); loads read `tex`.
    pub fn command(&mut self, cs: u8, zs: u8, cmd: &[u64], tex: Option<&Texels>) {
        let tex = tex.map(|t| (t.mem, t.base));
        self.run_ops(&[Op::Cmd {
            cs,
            zs,
            words: cmd,
            tex,
        }]);
    }

    fn seed(&mut self, slot: usize, off: u32, mem: &[u8], hid: &[u8]) {
        self.run_ops(&[Op::Seed {
            slot: slot as u8,
            off,
            mem,
            hid,
        }]);
    }

    /// Run `ops` on every band (the shadows they name locked meanwhile).
    fn run_ops(&mut self, ops: &[Op]) {
        let mut used = [false; SLOTS];
        for op in ops {
            match *op {
                Op::Cmd { cs, zs, .. } => {
                    for s in [cs, zs] {
                        if (s as usize) < SLOTS {
                            used[s as usize] = true;
                        }
                    }
                }
                Op::Seed { slot, .. } => used[slot as usize] = true,
            }
        }
        let shared = self.shared.clone();
        let mut guards: Vec<_> = (0..SLOTS)
            .filter(|&i| used[i])
            .map(|i| (i, shared.slots[i].lock().unwrap()))
            .collect();
        let mut views = [None; SLOTS];
        let mut most = 0;
        for (i, g) in guards.iter_mut() {
            if !g.mem.is_empty() {
                let v = SurfView::of(g);
                most = most.max((v.hi_width() * v.hi_rows()) as usize * 2);
                views[*i] = Some(v);
            }
        }
        let s = &mut self.scratch;
        if s.0.len() < most {
            s.0.resize(most, 0xFF);
            s.1.resize(most / 2, 0xFF);
        }
        let scratch = SurfView {
            addr: 0,
            mem: (s.0.as_mut_ptr() as usize, s.0.len()),
            hidden: (s.1.as_mut_ptr() as usize, s.1.len()),
            width: 0,
            rows: 0,
            n: self.n,
            size: size::B16,
        };
        let bands = &self.bands;
        let task = |b: usize| {
            let mut r = bands[b].lock().unwrap();
            for op in ops {
                band_op(&mut r, op, &views, scratch);
            }
        };
        match &self.pool {
            Some(p) if bands.len() > 1 => p.run(bands.len(), &task),
            _ => (0..bands.len()).for_each(task),
        }
        drop(guards);
    }

    /// Run the entries of queued batches, in order.
    fn run_batches(&mut self, batches: &[Vec<u64>]) {
        let mut ops = Vec::new();
        // Shadows a queued load reads as a texture: drawing into one of
        // them waits until every band is done with the ops before (bands
        // draw stripes on their own schedules); so does a load from a
        // shadow the pending ops draw into. A load from an image nothing
        // pending writes runs on: Majora's Mask copies a frame buffer
        // into another in 48 strips per frame, and a wait at every strip
        // left one band working at a time (its intro ran at 1.3x real
        // time at 2x).
        let mut reading = 0u32;
        let mut written = 0u32;
        for batch in batches {
            let mut i = 0;
            while i < batch.len() {
                let w0 = batch[i];
                let slot = (w0 & 0xFF) as usize;
                match w0 >> 56 {
                    entry::CMD => {
                        let len = (w0 >> 16 & 0xFFFF_FFFF) as usize;
                        let (cs, zs) = ((w0 >> 8) as u8, w0 as u8);
                        let words = &batch[i + 1..i + 1 + len];
                        let id = (words[0] >> 56) as u8 & 0x3F;
                        let bit = |s: u8| if (s as usize) < SLOTS { 1u32 << s } else { 0 };
                        if super::worker::is_load(id) {
                            if bit(cs) & written != 0 {
                                // Everything drawn into it so far must be in it.
                                self.run_ops(&ops);
                                ops.clear();
                                (reading, written) = (0, 0);
                            }
                            reading |= bit(cs);
                        } else if matches!(id, 0x08..=0x0F | 0x24 | 0x25 | 0x36) {
                            if (bit(cs) | bit(zs)) & reading != 0 {
                                self.run_ops(&ops);
                                ops.clear();
                                (reading, written) = (0, 0);
                            }
                            written |= bit(cs) | bit(zs);
                        }

                        if super::worker::is_load(id) {
                            let head = words[1];
                            let bytes_len = head as u32 as usize;
                            let data = &words[2..2 + bytes_len.div_ceil(8)];
                            // SAFETY: plain u64s viewed as their bytes.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes_len)
                            };
                            ops.push(Op::Cmd {
                                cs,
                                zs,
                                words: &words[..1],
                                tex: Some((bytes, (head >> 32) as u32)),
                            });
                        } else {
                            ops.push(Op::Cmd {
                                cs,
                                zs,
                                words,
                                tex: None,
                            });
                        }
                        i += 1 + len;
                    }
                    entry::SEED => {
                        if slot < SLOTS && reading & 1 << slot != 0 {
                            self.run_ops(&ops);
                            ops.clear();
                            (reading, written) = (0, 0);
                        }
                        if slot < SLOTS {
                            written |= 1 << slot;
                        }
                        let off = batch[i + 1] as u32;
                        let (ml, hl) =
                            ((batch[i + 2] >> 32) as usize, batch[i + 2] as u32 as usize);
                        let (mw, hwds) = (ml.div_ceil(8), hl.div_ceil(8));
                        let words = &batch[i + 3..i + 3 + mw + hwds];
                        // SAFETY: plain u64s viewed as their bytes.
                        let (mem, hid) = unsafe {
                            (
                                std::slice::from_raw_parts(words.as_ptr() as *const u8, ml),
                                std::slice::from_raw_parts(words[mw..].as_ptr() as *const u8, hl),
                            )
                        };
                        ops.push(Op::Seed {
                            slot: slot as u8,
                            off,
                            mem,
                            hid,
                        });
                        i += 3 + mw + hwds;
                    }
                    kind => {
                        // Shadows change shape: the bands finish first.
                        self.run_ops(&ops);
                        ops.clear();
                        (reading, written) = (0, 0);
                        if kind == entry::SCAN {
                            let (x0, y0) = ((batch[i + 1] >> 32) as u32, batch[i + 1] as u32);
                            let job = self.shared.scans.lock().unwrap().pop_front();
                            if let Some(job) = job {
                                let view = View {
                                    shared: self.shared.clone(),
                                    slot,
                                    x0,
                                    y0,
                                    step: (w0 >> 8) as u32 & 0xFF,
                                };
                                job(&view, self.pool.as_ref(), None);
                            }
                            i += 2;
                        } else if kind == entry::BIND {
                            let (addr, width) = ((batch[i + 1] >> 32) as u32, batch[i + 1] as u32);
                            self.bind(slot, addr, width, (w0 >> 8) as u8, batch[i + 2] as u32);
                            i += 3;
                        } else {
                            self.drop_slot(slot);
                            i += 1;
                        }
                    }
                }
            }
        }
        self.run_ops(&ops);
    }
}

/// The drawing side: the software bands (`Engine`) or the host GPU
/// (`gpu::GpuEngine`), behind the same entries.
pub(super) enum Drawer {
    Cpu(Engine),
    Gpu(super::gpu::GpuEngine),
}

impl Drawer {
    fn command(&mut self, cs: u8, zs: u8, cmd: &[u64], tex: Option<&Texels>) {
        match self {
            Drawer::Cpu(e) => e.command(cs, zs, cmd, tex),
            Drawer::Gpu(g) => g.command(cs, zs, cmd, tex),
        }
    }

    fn seed(&mut self, slot: usize, off: u32, mem: &[u8], hid: &[u8]) {
        match self {
            Drawer::Cpu(e) => e.seed(slot, off, mem, hid),
            Drawer::Gpu(g) => g.seed(slot, off, mem, hid),
        }
    }

    fn bind(&mut self, slot: usize, addr: u32, width: u32, sz: u8, rows: u32) {
        match self {
            Drawer::Cpu(e) => e.bind(slot, addr, width, sz, rows),
            Drawer::Gpu(g) => g.bind(slot, addr, width, sz, rows),
        }
    }

    fn drop_slot(&mut self, slot: usize) {
        match self {
            Drawer::Cpu(e) => e.drop_slot(slot),
            Drawer::Gpu(g) => g.drop_slot(slot),
        }
    }

    fn run_batches(&mut self, batches: &[Vec<u64>]) {
        match self {
            Drawer::Cpu(e) => e.run_batches(batches),
            Drawer::Gpu(g) => g.run_batches(batches),
        }
    }

    /// Run `job` on the shadow `view` names now (in line).
    fn scan(&mut self, view: &View, job: ScanJob) {
        match self {
            Drawer::Cpu(e) => job(view, e.pool.as_ref(), None),
            Drawer::Gpu(g) => g.scan(view, job),
        }
    }
}

/// One band's share of `op`.
fn band_op(r: &mut Raster, op: &Op, views: &[Option<SurfView>; SLOTS], scratch: SurfView) {
    match *op {
        Op::Seed {
            slot,
            off,
            mem,
            hid,
        } => {
            if let Some(v) = views[slot as usize] {
                seed_rows(r, &v, off, mem, hid);
            }
        }
        Op::Cmd { cs, zs, words, tex } => {
            let id = (words[0] >> 56) as u8 & 0x3F;
            match id {
                0x08..=0x0F | 0x24 | 0x25 | 0x36 => {
                    let c = views.get(cs as usize).copied().flatten();
                    if let Some(c) = c {
                        let z = (zs != cs).then(|| views.get(zs as usize).copied().flatten());
                        draw(r, id, words, c, z.flatten(), scratch);
                    }
                }
                _ => {
                    let mut none = Vram {
                        mem: &mut [],
                        hidden: &mut [],
                    };
                    let t = tex.map(|(mem, base)| Texels { mem, base });
                    r.execute_with(words, &mut none, t.as_ref());
                    if matches!(id, 0x30 | 0x33 | 0x34) {
                        bind_fb(r, words[0], cs, views.get(cs as usize).copied().flatten());
                    }
                }
            }
        }
    }
}

/// After a texture load on a band: TMEM rows it overwrote lose their
/// frame-buffer binding; a Load Tile from a shadow (`v`) of the same
/// format and width binds its rows to it (`FbTex`).
fn bind_fb(r: &mut Raster, w0: u64, slot: u8, v: Option<SurfView>) {
    let tile = r.tiles[(w0 >> 24) as usize & 7];
    let id = (w0 >> 56) as u8 & 0x3F;
    // Any load drops bindings of the TMEM it may have written (64-bit
    // words; Load Tile writes its rows, the others: assume the rest).
    let start = tile.tmem as u32;
    let words = if id == 0x34 {
        tile.line as u32 * (((tile.th >> 2) as u32).saturating_sub((tile.tl >> 2) as u32) + 1)
    } else {
        512
    };
    for b in r.fb.iter_mut() {
        if let Some(f) = b {
            let (lo, hi) = (f.tmem as u32, f.tmem as u32 + f.line as u32 * f.h);
            if lo < start + words.max(1) && start < hi.max(lo + 1) {
                *b = None;
            }
        }
    }
    let Some(v) = v else {
        return;
    };
    let img = r.tex_image;
    let b = bpp(v.size);
    if id != 0x34 || img.size != v.size || img.width != v.width || b == 0 {
        return;
    }
    // The loaded rectangle (Load Tile rounds its bounds down to texels).
    let (s0, t0) = ((tile.sl >> 2) as u32, (tile.tl >> 2) as u32);
    let (s1, t1) = ((tile.sh >> 2) as u32, (tile.th >> 2) as u32);
    if s1 < s0 || t1 < t0 {
        return;
    }
    let off = (img.addr & RDRAM_MASK).wrapping_sub(v.addr) / b;
    let (ox, oy) = (off % v.width, off / v.width);
    let fb = super::tex::FbTex {
        slot,
        tmem: tile.tmem,
        line: tile.line,
        size: v.size,
        mem: v.mem,
        width: v.width,
        n: v.n,
        x0: ox + s0,
        y0: oy + t0,
        w: s1 - s0 + 1,
        h: t1 - t0 + 1,
    };
    if fb.y0 + fb.h > v.rows {
        return;
    }
    if let Some(slot) = r.fb.iter_mut().find(|b| b.is_none()) {
        *slot = Some(fb);
    } else {
        r.fb[0] = Some(fb);
    }
}

/// Native pixels from image byte `off` on (`mem`: whole pixels;
/// `hid`: their hidden bytes, one per halfword, may be empty), each
/// repeated over its n x n block, into the band's rows of `v`.
fn seed_rows(r: &Raster, v: &SurfView, off: u32, mem: &[u8], hid: &[u8]) {
    let b = bpp(v.size) as usize;
    let (w, n) = (v.width as usize, v.n as usize);
    if w == 0 || b == 0 {
        return;
    }
    // SAFETY: the shadow is locked by `run_ops`; this band writes only
    // its own rows.
    let (dm, dh) = unsafe {
        (
            std::slice::from_raw_parts_mut(v.mem.0 as *mut u8, v.mem.1),
            std::slice::from_raw_parts_mut(v.hidden.0 as *mut u8, v.hidden.1),
        )
    };
    let hw = w * n;
    let per = b / 2;
    let first = off as usize / b;
    let count = mem.len() / b;
    let mut k = 0;
    // A run of pixels within one native row at a time.
    while k < count {
        let p = first + k;
        let (row, x0) = (p / w, p % w);
        if row >= v.rows as usize {
            break;
        }
        let len = (w - x0).min(count - k);
        let src = &mem[k * b..(k + len) * b];
        let hsrc = hid.get(k * per..(k + len) * per).filter(|_| per > 0);
        for sub in 0..n {
            let hy = row * n + sub;
            if !r.hi_owns(hy as i32) {
                continue;
            }
            let line = &mut dm[hy * hw * b..(hy + 1) * hw * b];
            for (x, px) in src.chunks_exact(b).enumerate() {
                let fx = (x0 + x) * n;
                for j in 0..n {
                    line[(fx + j) * b..(fx + j + 1) * b].copy_from_slice(px);
                }
            }
            if let Some(hsrc) = hsrc {
                let hline = &mut dh[hy * hw * per..(hy + 1) * hw * per];
                for x in 0..len {
                    let fx = (x0 + x) * n;
                    for j in 0..n {
                        for q in 0..per {
                            hline[(fx + j) * per + q] = hsrc[x * per + q];
                        }
                    }
                }
            }
        }
        k += len;
    }
}

/// A drawing command into colour shadow `c` (Z shadow `z`), this band's
/// rows.
fn draw(r: &mut Raster, id: u8, cmd: &[u64], c: SurfView, z: Option<SurfView>, scratch: SurfView) {
    let n = c.n as i32;
    let (hw, mut hr) = (c.hi_width(), c.hi_rows());
    let m = r.modes;
    let uses_z = (m.cycle == cycle::ONE || m.cycle == cycle::TWO) && (m.z_compare || m.z_update);
    let z = z.filter(|z| uses_z && z.width == c.width && z.size == size::B16 && z.n == c.n);
    if let Some(z) = z {
        // Only rows both shadows hold.
        hr = hr.min(z.hi_rows());
    }
    let zv = match z {
        Some(z) => Some(z),
        None if uses_z => Some(scratch),
        None => None,
    };
    let none = (0usize, 0usize);
    // SAFETY: the shadows are locked by `run_ops`; bands draw disjoint
    // rows (`Raster::hi_owns`), colour and Z are distinct buffers.
    let mut fb = unsafe {
        HiFb::from_parts([
            c.mem,
            c.hidden,
            zv.map_or(none, |z| z.mem),
            zv.map_or(none, |z| z.hidden),
        ])
    };
    let saved = (r.color_image, r.z_image, r.scissor);
    let sc = r.scissor;
    // Native bounds of fill / copy rectangles (native scissor).
    let w0 = cmd[0];
    let bounds = r.inclusive_bounds(
        (w0 >> 12) as i32 & 0xFFF,
        w0 as i32 & 0xFFF,
        (w0 >> 44) as i32 & 0xFFF,
        (w0 >> 32) as i32 & 0xFFF,
    );
    r.color_image = Image {
        addr: 0,
        width: hw,
        ..saved.0
    };
    r.z_image = 0;
    r.scissor = Scissor {
        xh: sc.xh * n,
        yh: sc.yh * n,
        xl: (sc.xl * n).min(hw as i32 * 4),
        yl: (sc.yl * n).min(hr as i32 * 4),
        ..sc
    };
    let lim = (hw as i32 - 1, hr as i32 - 1);
    match id {
        0x08..=0x0F => {
            let w = scale_walk(&Raster::triangle_walk(id, cmd), n);
            r.walk(&w, &mut fb);
        }
        0x24 | 0x25 => match m.cycle {
            cycle::COPY => copy_rect(r, &mut fb, cmd, id == 0x25, bounds, n, lim),
            cycle::FILL => fill_area(r, &mut fb, bounds, n, lim),
            _ => {
                let mut w = Raster::tex_rect_walk(cmd, id == 0x25);
                w.clamped = true;
                w.clamp_st = rect_st_range(cmd, id == 0x25);
                let w = scale_walk(&w, n);
                r.walk(&w, &mut fb);
            }
        },
        _ => match m.cycle {
            cycle::FILL | cycle::COPY => fill_area(r, &mut fb, bounds, n, lim),
            _ => {
                let w = scale_walk(&Raster::fill_rect_walk(cmd[0]), n);
                r.walk(&w, &mut fb);
            }
        },
    }
    (r.color_image, r.z_image, r.scissor) = saved;
}

/// S / T range (s10.5) a native 1/2-cycle texture rectangle samples:
/// [s min, s max, t min, t max].
pub(super) fn rect_st_range(cmd: &[u64], flip: bool) -> [i32; 4] {
    let [xh, yh, xl, yl, _, s, t, dsdx, dtdy] = Raster::tex_rect_fields(cmd);
    // Pixels from the origin's column / row to the last one covered.
    let cols = ((xl + 3) >> 2) - (xh >> 2) - 1;
    let rows = ((yl + 3) >> 2) - (yh >> 2) - 1;
    let (ds, dt) = if flip {
        (dsdx * rows.max(0), dtdy * cols.max(0))
    } else {
        (dsdx * cols.max(0), dtdy * rows.max(0))
    };
    let (s1, t1) = (s + (ds >> 5), t + (dt >> 5));
    [s.min(s1), s.max(s1), t.min(t1), t.max(t1)]
}

/// The band's rows `y0..=y1` of a shadow (interlaced scissor applied
/// by native line).
fn band_rows(r: &Raster, y0: i32, y1: i32, n: i32) -> impl Iterator<Item = i32> + '_ {
    (y0..=y1).filter(move |&y| r.hi_owns(y) && r.line_kept(y / n))
}

/// Fill-mode rectangle into a shadow: native bounds `b` (inclusive)
/// scaled, the fill pattern lane following the native column.
fn fill_area(r: &Raster, fb: &mut HiFb, b: Option<(i32, i32, i32, i32)>, n: i32, lim: (i32, i32)) {
    let Some((x0, x1, y0, y1)) = b else {
        return;
    };
    let img = r.color_image;
    let fill = r.fill;
    for hy in band_rows(r, y0 * n, ((y1 + 1) * n - 1).min(lim.1), n) {
        let row = (hy as u32).wrapping_mul(img.width);
        for hx in x0 * n..=((x1 + 1) * n - 1).min(lim.0) {
            fill_pixel(fb, &img, row + hx as u32, (hx / n) as u32, fill);
        }
    }
}

/// Copy-mode texture rectangle into a shadow: each shadow pixel takes
/// the texel under its own (finer) position, nearest, as copy mode does.
fn copy_rect(
    r: &Raster,
    fb: &mut HiFb,
    cmd: &[u64],
    flip: bool,
    b: Option<(i32, i32, i32, i32)>,
    n: i32,
    lim: (i32, i32),
) {
    let Some((x0, x1, y0, y1)) = b else {
        return;
    };
    let [xh, yh, _, _, tile, s, t, dsdx, dtdy] = Raster::tex_rect_fields(cmd);
    let m: Modes = r.modes;
    let tl = r.tiles[tile as usize];
    let img = r.color_image;
    let (n64, s64, t64) = (n as i64, s as i64, t as i64);
    let (dsdx, dtdy) = (dsdx as i64, dtdy as i64);
    let (cm, ch) = fb.color();
    for hy in band_rows(r, y0 * n, ((y1 + 1) * n - 1).min(lim.1), n) {
        let dy = (hy - (yh >> 2) * n) as i64;
        for hx in x0 * n..=((x1 + 1) * n - 1).min(lim.0) {
            let dx = (hx - (xh >> 2) * n) as i64;
            let (ss, tt) = if flip {
                (
                    s64 + (dsdx * dy).div_euclid(32 * n64),
                    t64 + (dtdy * dx).div_euclid(128 * n64),
                )
            } else {
                (
                    s64 + (dsdx * dx).div_euclid(128 * n64),
                    t64 + (dtdy * dy).div_euclid(32 * n64),
                )
            };
            let (si, _) = axis(ss as i32, tl.shift_s, tl.sl, tl.sh, tl.cs || tl.mask_s == 0);
            let (ti, _) = axis(tt as i32, tl.shift_t, tl.tl, tl.th, tl.ct || tl.mask_t == 0);
            let (si, ti) = (wrap(si, tl.mask_s, tl.ms), wrap(ti, tl.mask_t, tl.mt));
            let idx = (hy as u32 * img.width + hx as u32) as usize;
            match img.size {
                size::B16 => {
                    let raw = r.tmem.raw16(&tl, si, ti, m.tlut);
                    if m.alpha_compare && raw & 1 == 0 {
                        continue;
                    }
                    cm[idx * 2] = (raw >> 8) as u8;
                    cm[idx * 2 + 1] = raw as u8;
                    ch[idx] = if raw & 1 != 0 { 3 } else { 0 };
                }
                size::B8 => {
                    cm[idx] = (r.tmem.raw16(&tl, si, ti, m.tlut) >> 8) as u8;
                }
                size::B32 => {
                    let tlut = m.tlut.then_some(m.tlut_ia);
                    let c = r.tmem.texel(&tl, si, ti, tlut, 0);
                    if m.alpha_compare && c.a == 0 {
                        continue;
                    }
                    cm[idx * 4..idx * 4 + 4].copy_from_slice(&c.to_word().to_be_bytes());
                }
                _ => {}
            }
        }
    }
}

/// The interface side's record of a shadow.
#[derive(Clone, Copy)]
struct Meta {
    addr: u32,
    width: u32,
    size: u8,
    rows: u32,
    /// Last queue batch holding an entry for it.
    last: u64,
    /// VI field count when last drawn or shown.
    used: u64,
    /// Image bytes written by someone other than its own drawing since
    /// they were last seeded.
    dirty: Spans,
}

/// A few byte ranges `[lo, hi)` (image-relative, whole pixels). Only
/// the pixels another unit wrote go back to native resolution: a CPU
/// printing text into a frame buffer, or a DMA filling part of it, must
/// not turn whole rows of the upscaled picture into native pixels.
#[derive(Clone, Copy, Default)]
struct Spans {
    n: usize,
    s: [(u32, u32); 8],
}

impl Spans {
    fn add(&mut self, lo: u32, hi: u32) {
        // Touching or overlapping ones merge.
        let (mut lo, mut hi) = (lo, hi);
        let mut k = 0;
        while k < self.n {
            let (a, b) = self.s[k];
            if lo <= b && a <= hi {
                lo = lo.min(a);
                hi = hi.max(b);
                self.n -= 1;
                self.s[k] = self.s[self.n];
            } else {
                k += 1;
            }
        }
        if self.n == self.s.len() {
            // Full: fold it into the nearest one.
            let gap = |&(a, b): &(u32, u32)| {
                if hi < a { a - hi } else { lo.saturating_sub(b) }
            };
            let k = (0..self.n).min_by_key(|&k| gap(&self.s[k])).unwrap_or(0);
            let (a, b) = self.s[k];
            self.s[k] = (a.min(lo), b.max(hi));
            return;
        }
        self.s[self.n] = (lo, hi);
        self.n += 1;
    }

    fn take(&mut self) -> Spans {
        std::mem::take(self)
    }

    fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.s[..self.n].iter().copied()
    }
}

impl Meta {
    fn row_bytes(&self) -> u32 {
        self.width * bpp(self.size)
    }

    fn end(&self) -> u32 {
        self.addr + self.rows * self.row_bytes()
    }

    fn mark(&mut self, lo: u32, hi: u32) {
        let (a, e) = (self.addr, self.end());
        if hi <= a || lo >= e {
            return;
        }
        let b = bpp(self.size).max(1);
        let lo = (lo.max(a) - a) / b * b;
        let hi = (hi.min(e) - a).div_ceil(b) * b;
        self.dirty.add(lo, hi);
    }
}

/// The drawing thread.
struct Thread {
    tx: Option<mpsc::Sender<Vec<u64>>>,
    back: mpsc::Receiver<Vec<u64>>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for Thread {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// A shadow the VI can scan out: the surface in `shared.slots[slot]`,
/// the picture starting at native pixel (x0, y0) of it.
pub struct View {
    pub shared: Arc<Shared>,
    pub slot: usize,
    pub x0: u32,
    pub y0: u32,
    /// Image rows per picture row: 2 when the VI reads every other row
    /// of the image (interlaced 480-line modes scan each field with
    /// VI_WIDTH twice the image width).
    pub step: u32,
}

impl View {
    /// Fine (shadow) row of fine picture row `r` at scale `n`.
    pub fn fine_row(&self, r: usize, n: usize) -> usize {
        let (row, sub) = (r / n, r % n);
        (self.y0 as usize + row * self.step.max(1) as usize) * n + sub
    }
}

/// The interface side (see the module notes).
pub struct Hi {
    pub n: u32,
    shared: Arc<Shared>,
    metas: [Option<Meta>; SLOTS],
    color: Image,
    z: u32,
    scissor: Scissor,
    modes: Modes,
    /// VI fields seen.
    field: u64,
    /// In line: the drawing side itself.
    engine: Option<Box<Drawer>>,
    thread: Option<Thread>,
    batch: Vec<u64>,
    sent: u64,
    /// Slots of the command being handled (`prepare` -> `emit`).
    slots: (u8, u8),
    /// Texture image address (for `stats.fb_loads`).
    tex: u32,
    /// The drawing side is the host GPU.
    gpu: bool,
    pub stats: HiStats,
}

/// What the shadows went through (diagnostics: a picture that is only
/// native resolution shows up here).
#[derive(Clone, Copy, Default, Debug)]
pub struct HiStats {
    /// Native rows copied into new / grown shadows, and pixels another
    /// unit wrote (CPU, DMA) put back to native.
    pub seeded_rows: u64,
    pub reseeded_px: u64,
    /// Texture loads reading a shadowed frame buffer (they read the
    /// native pixels).
    pub fb_loads: u64,
}

/// RDRAM as the interface reads it for seeds: data and hidden bytes.
pub struct Native<'a> {
    pub mem: &'a [u8],
    pub hidden: &'a [u8],
}

impl Hi {
    /// Shadows at `n` times the native size, starting from `native`'s
    /// state; drawn on a thread of their own when `threaded`, with
    /// `helpers` band threads besides it.
    pub fn new(
        native: &Raster,
        n: u32,
        threaded: bool,
        helpers: usize,
        gpu: Option<Arc<super::gpu::Core>>,
    ) -> Hi {
        let shared = Shared::new();
        let mut hi = Hi {
            n,
            shared: shared.clone(),
            metas: [None; SLOTS],
            color: native.color_image,
            z: native.z_image,
            scissor: native.scissor,
            modes: native.modes,
            field: 0,
            engine: None,
            thread: None,
            batch: Vec::new(),
            sent: 0,
            slots: (NONE, NONE),
            tex: 0,
            gpu: gpu.is_some(),
            stats: HiStats::default(),
        };
        let make = |shared: Arc<Shared>, helpers: usize| match gpu {
            Some(core) => Drawer::Gpu(super::gpu::GpuEngine::new(core, native, n, shared, helpers)),
            None => Drawer::Cpu(Engine::new(native, n, shared, helpers)),
        };
        if !threaded {
            hi.engine = Some(Box::new(make(shared, 0)));
            return hi;
        }
        let mut engine = make(shared.clone(), helpers);
        let (tx, rx) = mpsc::channel::<Vec<u64>>();
        let (back_tx, back) = mpsc::channel::<Vec<u64>>();
        let handle = std::thread::Builder::new()
            .name("n64-rdp-hires".into())
            .spawn(move || {
                let _helper = crate::n64::threads::helper_started();
                let mut got = Vec::new();
                while let Ok(b) = rx.recv() {
                    // Everything queued by now, in one go (fewer hand-offs
                    // to the bands).
                    got.push(b);
                    while let Ok(b) = rx.try_recv() {
                        got.push(b);
                    }
                    let t0 = std::time::Instant::now();
                    engine.run_batches(&got);
                    shared
                        .busy_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    let count = got.len() as u64;
                    for mut b in got.drain(..) {
                        b.clear();
                        let _ = back_tx.send(b);
                    }
                    {
                        let _g = shared.lock.lock().unwrap();
                        shared.done.fetch_add(count, Ordering::Release);
                    }
                    shared.wake.notify_all();
                }
            })
            .expect("RDP upscale thread");
        hi.thread = Some(Thread {
            tx: Some(tx),
            back,
            handle: Some(handle),
        });
        hi
    }

    /// The host-GPU drawing side failed (device error): switch back to
    /// the software renderer.
    pub fn failed(&self) -> bool {
        self.shared.failed.load(Ordering::Relaxed)
    }

    /// Time the drawing thread spent drawing (ns).
    pub fn busy_ns(&self) -> u64 {
        self.shared.busy_ns.load(Ordering::Relaxed)
    }

    /// `[lo, hi)`: RDRAM holding shadowed pixels (writes there by other
    /// units go to `wrote`); lo > hi when none.
    pub fn watch(&self) -> (u32, u32) {
        self.metas
            .iter()
            .flatten()
            .fold((u32::MAX, 0), |(lo, hi), m| {
                (lo.min(m.addr), hi.max(m.end()))
            })
    }

    /// Something other than the RDP wrote `[lo, hi)`.
    pub fn wrote(&mut self, lo: u32, hi: u32) {
        for m in self.metas.iter_mut().flatten() {
            m.mark(lo, hi);
        }
    }

    fn put(&mut self, words: &[u64]) {
        self.batch.extend_from_slice(words);
    }

    /// Queue the native pixels of rows `r0..r1` of shadow `slot`.
    fn seed(&mut self, slot: usize, r0: u32, r1: u32, rd: &Native) {
        let m = self.metas[slot].expect("seeded shadow exists");
        let r1 = r1.min(m.rows);
        if r1 <= r0 {
            return;
        }
        self.stats.seeded_rows += (r1 - r0) as u64;
        let rb = m.row_bytes();
        self.seed_bytes(slot, r0 * rb, r1 * rb, rd);
    }

    /// Queue the native pixels of image bytes `off..end` of `slot`.
    fn seed_bytes(&mut self, slot: usize, off: u32, end: u32, rd: &Native) {
        let m = self.metas[slot].expect("seeded shadow exists");
        let end = end.min(m.rows * m.row_bytes());
        if end <= off {
            return;
        }
        let lo = (m.addr + off) as usize;
        let len = (end - off) as usize;
        if lo + len > rd.mem.len() {
            return;
        }
        let mem = &rd.mem[lo..lo + len];
        let hid: &[u8] = if m.size == size::B32 || m.size == size::B16 {
            &rd.hidden[lo / 2..(lo + len) / 2]
        } else {
            &[]
        };
        if let Some(e) = self.engine.as_mut() {
            e.seed(slot, off, mem, hid);
            return;
        }
        let mut w = vec![
            entry::SEED << 56 | slot as u64,
            off as u64,
            (mem.len() as u64) << 32 | hid.len() as u64,
        ];
        for bytes in [mem, hid] {
            for c in bytes.chunks(8) {
                let mut word = [0u8; 8];
                word[..c.len()].copy_from_slice(c);
                w.push(u64::from_ne_bytes(word));
            }
        }
        self.put(&w);
        self.touch(slot);
    }

    fn touch(&mut self, slot: usize) {
        let seq = self.sent + 1;
        let field = self.field;
        if let Some(m) = self.metas[slot].as_mut() {
            m.last = seq;
            m.used = field;
        }
    }

    fn bind_entry(&mut self, slot: usize) {
        let m = self.metas[slot].expect("bound shadow exists");
        if let Some(e) = self.engine.as_mut() {
            e.bind(slot, m.addr, m.width, m.size, m.rows);
        } else {
            self.put(&[
                entry::BIND << 56 | (m.size as u64) << 8 | slot as u64,
                (m.addr as u64) << 32 | m.width as u64,
                m.rows as u64,
            ]);
        }
    }

    fn drop_entry(&mut self, slot: usize) {
        self.metas[slot] = None;
        if let Some(e) = self.engine.as_mut() {
            e.drop_slot(slot);
        } else {
            self.put(&[entry::DROP << 56 | slot as u64]);
        }
    }

    /// The shadow of image (`addr`, `width`, `size`) with at least
    /// `rows` rows, made (and seeded) or grown as needed; None when the
    /// image can't have one. `fetch` makes native bytes current and
    /// returns them.
    fn surface<'r>(
        &mut self,
        addr: u32,
        width: u32,
        sz: u8,
        rows: u32,
        keep: Option<usize>,
        fetch: &mut dyn FnMut(u32, u32) -> Native<'r>,
    ) -> Option<usize> {
        let addr = addr & RDRAM_MASK;
        let b = bpp(sz);
        if b == 0
            || width == 0
            || width * self.n > MAX_SIDE
            || rows * self.n > MAX_SIDE
            || addr + rows * width * b > RDRAM_MASK + 1
        {
            return None;
        }
        let found = self
            .metas
            .iter()
            .position(|m| m.is_some_and(|m| m.addr == addr));
        let slot = match found {
            Some(i) if self.metas[i].is_some_and(|m| m.width == width && m.size == sz) => {
                let m = self.metas[i].unwrap();
                if m.rows < rows {
                    self.metas[i].as_mut().unwrap().rows = rows;
                    self.bind_entry(i);
                    let rd = fetch(m.end(), m.addr + rows * m.row_bytes());
                    self.seed(i, m.rows, rows, &rd);
                }
                i
            }
            other => {
                let i = other.unwrap_or_else(|| {
                    self.metas
                        .iter()
                        .position(|m| m.is_none())
                        .unwrap_or_else(|| {
                            // Full: the one unused longest.
                            (0..SLOTS)
                                .filter(|&i| Some(i) != keep)
                                .min_by_key(|&i| self.metas[i].map_or(0, |m| m.used))
                                .unwrap()
                        })
                });
                let m = Meta {
                    addr,
                    width,
                    size: sz,
                    rows,
                    last: 0,
                    used: self.field,
                    dirty: Spans::default(),
                };
                self.metas[i] = Some(m);
                self.bind_entry(i);
                let rd = fetch(addr, m.end());
                self.seed(i, 0, rows, &rd);
                i
            }
        };
        self.reseed(slot, fetch);
        Some(slot)
    }

    /// Replace the stale rows of `slot` with the native ones.
    fn reseed<'r>(&mut self, slot: usize, fetch: &mut dyn FnMut(u32, u32) -> Native<'r>) {
        let Some(m) = self.metas[slot] else {
            return;
        };
        let spans = self.metas[slot].as_mut().unwrap().dirty.take();
        for (lo, hi) in spans.iter() {
            self.stats.reseeded_px += ((hi - lo) / bpp(m.size).max(1)) as u64;
            let rd = fetch(m.addr + lo, m.addr + hi);
            self.seed_bytes(slot, lo, hi, &rd);
        }
    }

    /// Before a command reaches the native rasterizer: follow the image
    /// registers, and for a drawing command pick (make, seed) the
    /// shadows it draws into.
    pub fn prepare<'r>(&mut self, cmd: &[u64], fetch: &mut dyn FnMut(u32, u32) -> Native<'r>) {
        let w0 = cmd[0];
        let id = (w0 >> 56) as u8 & 0x3F;
        let f = |sh: u32| (w0 >> sh) as i32 & 0xFFF;
        self.slots = (NONE, NONE);
        let (y0, y1) = match id {
            0x08..=0x0F => {
                let sext14 = |v: u64| ((v << 50) as i64 >> 50) as i32;
                let (yh, yl) = (sext14(w0), sext14(w0 >> 32));
                (
                    yh.max(self.scissor.yh) >> 2,
                    (yl.min(self.scissor.yl) - 1) >> 2,
                )
            }
            0x24 | 0x25 | 0x36 => (
                f(0).max(self.scissor.yh) >> 2,
                (f(32) >> 2).min((self.scissor.yl - 1) >> 2),
            ),
            0x2D => {
                self.scissor = Scissor {
                    xh: f(44),
                    yh: f(32),
                    xl: f(12),
                    yl: f(0),
                    field: false,
                    odd: false,
                };
                return;
            }
            0x2F => {
                self.modes = Modes::decode(w0);
                return;
            }
            0x3E => {
                self.z = w0 as u32 & 0x03FF_FFFF;
                return;
            }
            0x3F => {
                self.color.set(w0);
                return;
            }
            0x3D => {
                self.tex = w0 as u32 & RDRAM_MASK;
                return;
            }
            0x30 | 0x33 | 0x34 => {
                let t = self.tex;
                if let Some(i) = self
                    .metas
                    .iter()
                    .position(|m| m.is_some_and(|m| t >= m.addr && t < m.end()))
                {
                    self.stats.fb_loads += 1;
                    // Load Tile from a shadowed frame buffer: the drawing
                    // side reads its texels from the shadow (current:
                    // rows others wrote re-seeded first).
                    if id == 0x34 {
                        self.reseed(i, fetch);
                        self.slots = (i as u8, NONE);
                    }
                }
                return;
            }
            _ => return,
        };
        let y0 = y0.max(0) as u32;
        if (y1 as i64) < y0 as i64 {
            return;
        }
        let rows = y1 as u32 + 1;
        let c = self.color;
        let m = self.modes;
        let uses_z =
            (m.cycle == cycle::ONE || m.cycle == cycle::TWO) && (m.z_compare || m.z_update);
        let cs = self.surface(c.addr, c.width, c.size, rows, None, fetch);
        let zs = if uses_z && cs.is_some() {
            self.surface(self.z, c.width, size::B16, rows, cs, fetch)
        } else {
            None
        };
        // What this draws natively: other shadows over those bytes
        // are stale there.
        let b = bpp(c.size);
        let (cs8, zs8) = (cs.map_or(NONE, |s| s as u8), zs.map_or(NONE, |s| s as u8));
        // (Empty spans: lo == hi.)
        let mut spans = [(0u32, 0u32); 2];
        if b != 0 {
            let base = c.addr & RDRAM_MASK;
            spans[0] = (base + y0 * c.width * b, base + rows * c.width * b);
        }
        if uses_z && m.z_update {
            let base = self.z & RDRAM_MASK;
            spans[1] = (base + y0 * c.width * 2, base + rows * c.width * 2);
        }
        for (i, meta) in self.metas.iter_mut().enumerate() {
            if let Some(meta) = meta
                && i as u8 != cs8
                && i as u8 != zs8
            {
                for &(lo, hi) in &spans {
                    meta.mark(lo, hi);
                }
            }
        }
        if let Some(s) = cs {
            self.touch(s);
        }
        if let Some(s) = zs {
            self.touch(s);
        }
        self.slots = (cs8, zs8);
    }

    /// After the native side took the command: draw it into the shadows
    /// (in line, `tex` = all of RDRAM for loads), or queue it as the
    /// native batch holds it (`queued`).
    pub fn emit(&mut self, cmd: &[u64], queued: &[u64], tex: Option<&Texels>) {
        let (cs, zs) = self.slots;
        if let Some(e) = self.engine.as_mut() {
            e.command(cs, zs, cmd, tex);
            return;
        }
        self.batch
            .push(entry::CMD << 56 | (queued.len() as u64) << 16 | (cs as u64) << 8 | zs as u64);
        self.batch.extend_from_slice(queued);
    }

    /// Hand the queued entries to the drawing thread.
    pub fn flush(&mut self) {
        let Some(t) = self.thread.as_ref() else {
            return;
        };
        if self.batch.is_empty() {
            return;
        }
        let fresh = t
            .back
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(4096));
        let b = std::mem::replace(&mut self.batch, fresh);
        self.sent += 1;
        t.tx.as_ref()
            .unwrap()
            .send(b)
            .expect("RDP upscale thread alive");
    }

    /// The shadow the VI should scan out for a picture at RDRAM
    /// `origin`, `width` pixels per row, `rows` rows from there, 32-bit
    /// or 16-bit: made current (stale rows re-seeded, drawing finished).
    pub fn view<'r>(
        &mut self,
        origin: u32,
        width: u32,
        bpp32: bool,
        rows: u32,
        fetch: &mut dyn FnMut(u32, u32) -> Native<'r>,
    ) -> Option<View> {
        if self.gpu {
            // The shadow lives on the GPU: a (no-op) scan reads it back
            // in queue order.
            let (slot, x0, y0, step) = self.locate(origin, width, bpp32, rows, fetch)?;
            let job: ScanJob = Box::new(|v, _, gpu| {
                if let Some(g) = gpu {
                    g.read_back(v);
                }
            });

            if let Some(e) = self.engine.as_mut() {
                let view = View {
                    shared: self.shared.clone(),
                    slot,
                    x0,
                    y0,
                    step,
                };
                e.scan(&view, job);
            } else {
                self.shared.scans.lock().unwrap().push_back(job);
                self.put(&[
                    entry::SCAN << 56 | (step as u64) << 8 | slot as u64,
                    (x0 as u64) << 32 | y0 as u64,
                ]);
                self.flush();
                self.shared.wait_for(self.sent);
            }
            return Some(View {
                shared: self.shared.clone(),
                slot,
                x0,
                y0,
                step,
            });
        }
        let (slot, x0, y0, step) = self.locate(origin, width, bpp32, rows, fetch)?;
        let last = self.metas[slot].unwrap().last;
        self.flush();
        if self.thread.is_some() {
            // Entries for it all went out with the batches sent so far.
            self.shared.wait_for(last.min(self.sent));
        }
        Some(View {
            shared: self.shared.clone(),
            slot,
            x0,
            y0,
            step,
        })
    }

    /// `view`, without waiting: `job` runs on the shadow once everything
    /// queued so far is drawn (in line: now). Returns the queue batch to
    /// wait for (`wait_for`) to know it ran; None (job dropped) when no
    /// shadow holds the picture.
    pub fn queue_view<'r>(
        &mut self,
        origin: u32,
        width: u32,
        bpp32: bool,
        rows: u32,
        fetch: &mut dyn FnMut(u32, u32) -> Native<'r>,
        job: ScanJob,
    ) -> Option<u64> {
        let (slot, x0, y0, step) = self.locate(origin, width, bpp32, rows, fetch)?;
        if let Some(e) = self.engine.as_mut() {
            let view = View {
                shared: self.shared.clone(),
                slot,
                x0,
                y0,
                step,
            };
            e.scan(&view, job);
            return Some(0);
        }
        self.shared.scans.lock().unwrap().push_back(job);
        self.put(&[
            entry::SCAN << 56 | (step as u64) << 8 | slot as u64,
            (x0 as u64) << 32 | y0 as u64,
        ]);
        self.flush();
        Some(self.sent)
    }

    /// Block until queue batch `seq` is drawn.
    pub fn wait_for(&self, seq: u64) {
        if self.thread.is_some() {
            self.shared.wait_for(seq.min(self.sent));
        }
    }

    /// The shadow holding the picture at `origin` (see `view`), made
    /// current: (slot, x0, y0).
    fn locate<'r>(
        &mut self,
        origin: u32,
        width: u32,
        bpp32: bool,
        rows: u32,
        fetch: &mut dyn FnMut(u32, u32) -> Native<'r>,
    ) -> Option<(usize, u32, u32, u32)> {
        self.field += 1;
        let field = self.field;
        for i in 0..SLOTS {
            if self.metas[i].is_some_and(|m| m.used + STALE_FIELDS < field) {
                self.drop_entry(i);
            }
        }
        let sz = if bpp32 { size::B32 } else { size::B16 };
        let origin = origin & RDRAM_MASK;
        // The image the picture lies in: same width, or the VI stepping
        // over whole rows of it (a VI width that is a multiple of the
        // image width: one field of an interlaced 480-line picture).
        let holds = |m: &Meta, step: u32| {
            m.size == sz
                && m.width * step == width
                && origin >= m.addr
                && origin < m.end()
                && (origin - m.addr) % bpp(sz) == 0
        };
        // Of several images holding it, the one starting closest before
        // it: a picture at the start of its own image may also lie deep
        // inside a taller one drawn through an earlier address (Kirby 64
        // clears both frame buffers through the first), whose rows there
        // are only native pixels put back.
        let (slot, step) = [1, 2, 4].into_iter().find_map(|step| {
            (0..SLOTS)
                .filter(|&i| self.metas[i].is_some_and(|m| holds(&m, step)))
                .max_by_key(|&i| self.metas[i].map_or(0, |m| m.addr))
                .map(|i| (i, step))
        })?;
        let m = self.metas[slot].unwrap();
        let px = (origin - m.addr) / bpp(sz);
        let (x0, y0) = (px % m.width, px / m.width);
        // Rows the picture reaches past the drawn ones: from RDRAM (one
        // more when its lines start mid-row and run into the next).
        let need = y0 + rows * step + (x0 > 0) as u32;
        let slot = self.surface(m.addr, m.width, sz, need.max(m.rows), None, fetch)?;
        if let Some(meta) = self.metas[slot].as_mut() {
            meta.used = field;
        }
        Some((slot, x0, y0, step))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose origin is not at the start of a row: its lines
    /// run on into the next image row, as the VI reads RDRAM (Resident
    /// Evil 2's title screens start 4 pixels before a row's end; the
    /// shadow scan-out read black past the row end).
    #[test]
    fn decode_row_runs_on_into_the_next_row() {
        let mut s = Surface::default();
        s.reset(0, 4, size::B16, 3, 2);
        // Native pixel (x, y) = red level 4 * y + x, at every sub-pixel.
        for y in 0..6usize {
            for x in 0..8usize {
                let v = ((4 * (y / 2) + x / 2) as u16) << 11 | 1;
                let a = (y * 8 + x) * 2;
                s.mem[a..a + 2].copy_from_slice(&v.to_be_bytes());
            }
        }
        let red = |p: u32| (p >> 16 & 0xFF) >> 3;
        // From native column 3 of row 0 (fine column 6, sub-row 1): two
        // fine pixels of (3, 0), then row 1 from its start.
        let mut out = [0u32; 6];
        s.decode_row(6, 1, &mut out, false);
        assert_eq!(out.map(red), [3, 3, 4, 4, 5, 5]);
        // An offset of whole rows moves down by that many.
        s.decode_row(8 + 2, 0, &mut out, false);
        assert_eq!(out.map(red), [5, 5, 6, 6, 7, 7]);
        // Past the last row: black.
        s.decode_row(6, 5, &mut out, false);
        assert_eq!(out.map(red), [11, 11, 0, 0, 0, 0]);
    }
}
