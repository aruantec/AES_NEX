//! Video Interface: the registers, line timing (half-line counter,
//! field toggling, the V_INTR compare) and the scan-out of the RDRAM
//! frame buffer to a fixed-size picture through the VI's filters.

use super::mem::{RDRAM_SIZE, Rdram};
use super::rdp::pool::Pool;
use super::rdp::{HiScan, Rdp, ScanJob, ScanSpec, Surface, View};
use aruan_snap::{Reader, Result as SnapResult, Writer};
use std::sync::Arc;

pub const CTRL: usize = 0;
pub const ORIGIN: usize = 1;
pub const WIDTH: usize = 2;
pub const V_INTR: usize = 3;
pub const V_CURRENT: usize = 4;
pub const BURST: usize = 5;
pub const V_SYNC: usize = 6;
pub const H_SYNC: usize = 7;
pub const H_SYNC_LEAP: usize = 8;
pub const H_VIDEO: usize = 9;
pub const V_VIDEO: usize = 10;
pub const V_BURST: usize = 11;
pub const X_SCALE: usize = 12;
pub const Y_SCALE: usize = 13;

/// Writable bits of each register.
const MASK: [u32; 16] = [
    0x0001_FBFF,
    0x00FF_FFFF,
    0x0000_0FFF,
    0x0000_03FF,
    0x0000_03FF,
    0x3FFF_FFFF,
    0x0000_03FF,
    0x001F_0FFF,
    0x0FFF_0FFF,
    0x03FF_03FF,
    0x03FF_03FF,
    0x03FF_03FF,
    0x0FFF_0FFF,
    0x0FFF_0FFF,
    0,
    0,
];

/// Picture size: one row per half-line of the frame.
pub const OUT_W: usize = 640;

pub struct Vi {
    pub regs: [u32; 16],
    /// Current line within the field.
    pub line: u32,
    /// Odd field of an interlaced frame.
    pub field: bool,
    pub pal: bool,
    pub frame: Vec<u32>,
    pub height: usize,
    /// Fields scanned out.
    pub fields: u64,
    /// Threads the scan-out filters may use (1 = this thread only).
    pub threads: usize,
    /// Their pool (built for `threads` on first use).
    pool: Option<(usize, Arc<Pool>)>,
    /// A pool lent for one scan-out (the drawing side's bands).
    lent: Option<Arc<Pool>>,
    /// Upscaled: the scan-out of field N runs on the drawing side while
    /// the emulation goes on, and is shown from the end of field N + 1
    /// (one field of extra latency; off: wait for it at once).
    pub pipelined: bool,
    /// The queued scan-out of the last field, not yet taken.
    pending: Option<Pending>,
    /// The other picture buffer of the queued scan-outs.
    hi_spare: Vec<u32>,
    /// Output scale: the picture is `OUT_W * scale` x `height * scale`
    /// (`hi_frame`) when above 1.
    pub scale: u32,
    /// The VI's anti-alias, divot and de-dither filters (off: a sharper
    /// picture than the console's).
    pub filters: bool,
    /// CPU scan-out and scratch space. Use `picture` for the displayed image.
    pub hi_frame: Vec<u32>,
    #[cfg(feature = "host-gpu")]
    direct: Option<crate::present::Frame>,
    pub hi_valid: bool,
    /// Upscaled fields scanned from a shadow / from the native frame
    /// buffer enlarged (the picture is then only native resolution).
    pub hi_fields: [u64; 2],
    /// Scratch buffers of the upscaled scan-out.
    hi_raw: Vec<u32>,
    hi_out: Vec<u32>,
}

/// A scan-out queued on the drawing side: the batch to wait for, and
/// where its finished copy of the VI lands.
struct Pending {
    seq: u64,
    done: Arc<std::sync::Mutex<Option<Vi>>>,
}

/// Run `f(first_row, band)` over `data` cut into bands of whole rows of
/// `row_len` (rows are independent): on `pool` when there is one, in
/// many more bands than threads so that a thread held up elsewhere
/// (the scan-out shares the host with the drawing threads) only delays
/// a small share.
fn par_rows<T: Send>(
    data: &mut [T],
    row_len: usize,
    pool: Option<&Pool>,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let rows = data.len() / row_len.max(1);
    let Some(pool) = pool.filter(|_| rows >= 16) else {
        f(0, data);
        return;
    };
    let per = rows.div_ceil(pool.width() * 6).max(4);
    let bands: Vec<std::sync::Mutex<(usize, &mut [T])>> = data
        .chunks_mut(per * row_len)
        .enumerate()
        .map(|(i, b)| std::sync::Mutex::new((i * per, b)))
        .collect();
    pool.run(bands.len(), &|i| {
        let mut g = bands[i].lock().unwrap();
        let (r0, ref mut band) = *g;
        f(r0, band);
    });
}

/// Default scan-out threads: the core's share (`threads::split`).
fn default_threads() -> usize {
    super::threads::split(super::threads::default_threads(), 1).vi
}

impl Vi {
    pub fn new(pal: bool) -> Vi {
        let height = if pal { 576 } else { 480 };
        Vi {
            threads: default_threads(),
            frame: vec![0; OUT_W * height],
            ..Vi::bare(pal, height, 1, true)
        }
    }

    /// A VI with no buffers (allocates nothing).
    fn bare(pal: bool, height: usize, scale: u32, filters: bool) -> Vi {
        Vi {
            regs: [0; 16],
            line: 0,
            field: false,
            pal,
            threads: 1,
            pool: None,
            lent: None,
            pipelined: true,
            pending: None,
            hi_spare: Vec::new(),
            frame: Vec::new(),
            height,
            fields: 0,
            scale,
            filters,
            hi_frame: Vec::new(),
            #[cfg(feature = "host-gpu")]
            direct: None,
            hi_valid: false,
            hi_fields: [0; 2],
            hi_raw: Vec::new(),
            hi_out: Vec::new(),
        }
    }

    /// The scan-out pool for `threads` (None: this thread alone).
    fn workers(&mut self) -> Option<Arc<Pool>> {
        if let Some(p) = self.lent.as_ref() {
            return Some(p.clone());
        }
        let want = self.threads.max(1);
        if want == 1 {
            self.pool = None;
            return None;
        }
        if self.pool.as_ref().is_none_or(|(n, _)| *n != want) {
            // Three jobs per field: little to gain from spinning.
            self.pool = Some((want, Arc::new(Pool::with_spin(want - 1, 500, "n64-vi"))));
        }
        self.pool.as_ref().map(|(_, p)| p.clone())
    }

    /// Picture scale (1..=8); the upscaled picture starts as the native
    /// one enlarged.
    pub fn set_scale(&mut self, n: u32) {
        self.pending = None;
        self.scale = n.clamp(1, 8);
        self.hi_frame = Vec::new();
        self.hi_valid = false;
        #[cfg(feature = "host-gpu")]
        { self.direct = None; }
        if self.scale > 1 {
            self.upscale_native();
        }
    }

    /// Packed GPU pixels and dimensions, when the VI produced a GPU picture.
    #[cfg(feature = "host-gpu")]
    pub fn gpu_frame(&self) -> Option<(Arc<wgpu::Buffer>, usize, usize)> {
        let n = self.scale as usize;
        if !self.hi_valid || n <= 1 { return None; }
        Some((self.direct.as_ref()?.buffer.clone(), OUT_W * n, self.height * n))
    }

    fn high_pixels(&self) -> &[u32] {
        #[cfg(feature = "host-gpu")]
        if let Some(frame) = &self.direct {
            return frame.pixels();
        }
        &self.hi_frame
    }

    /// The finished picture: (pixels, width, height).
    pub fn picture(&self) -> (&[u32], usize, usize) {
        if self.scale > 1 && self.hi_valid {
            let n = self.scale as usize;
            (self.high_pixels(), OUT_W * n, self.height * n)
        } else {
            (&self.frame, OUT_W, self.height)
        }
    }

    /// The upscaled picture = the native one, each pixel an n x n block
    /// (when no shadow holds the frame buffer).
    pub fn upscale_native(&mut self) {
        #[cfg(feature = "host-gpu")]
        { self.direct = None; }
        let n = self.scale as usize;
        let (w, h) = (OUT_W * n, self.height * n);
        self.hi_frame.resize(w * h, 0);
        let pool = self.workers();
        let src = &self.frame;
        par_rows(&mut self.hi_frame, w, pool.as_deref(), |r0, band| {
            for (dr, out) in band.chunks_exact_mut(w).enumerate() {
                let row = &src[(r0 + dr) / n * OUT_W..][..OUT_W];
                for (x, o) in out.iter_mut().enumerate() {
                    *o = row[x / n];
                }
            }
        });
        self.hi_valid = true;
    }

    /// The picture at native size: the upscaled one averaged down when
    /// that is what is on screen (savestates keep this one).
    pub fn native_frame(&self) -> std::borrow::Cow<'_, [u32]> {
        if self.scale <= 1 || !self.hi_valid {
            return std::borrow::Cow::Borrowed(&self.frame);
        }
        let n = self.scale as usize;
        let w = OUT_W * n;
        let pixels = self.high_pixels();
        let mut out = vec![0u32; OUT_W * self.height];
        for (y, row) in out.chunks_exact_mut(OUT_W).enumerate() {
            for (x, o) in row.iter_mut().enumerate() {
                let mut sum = [0u32; 3];
                for dy in 0..n {
                    for dx in 0..n {
                        let p = pixels[(y * n + dy) * w + x * n + dx];
                        sum[0] += p >> 16 & 0xFF;
                        sum[1] += p >> 8 & 0xFF;
                        sum[2] += p & 0xFF;
                    }
                }
                let k = (n * n) as u32;
                *o = (sum[0] / k) << 16 | (sum[1] / k) << 8 | sum[2] / k;
            }
        }
        std::borrow::Cow::Owned(out)
    }

    pub fn read(&self, reg: usize) -> u32 {
        match reg {
            V_CURRENT => self.v_current(),
            0..=13 => self.regs[reg],
            _ => 0,
        }
    }

    /// Returns true when the write acknowledges the VI interrupt.
    pub fn write(&mut self, reg: usize, v: u32) -> bool {
        if reg == V_CURRENT {
            return true;
        }
        if reg < 14 {
            self.regs[reg] = v & MASK[reg];
        }
        false
    }

    /// Interlaced output: SERRATE plus an odd number of half-lines
    /// (an even V_SYNC value).
    pub fn interlaced(&self) -> bool {
        self.regs[CTRL] & 0x40 != 0 && self.regs[V_SYNC] & 1 == 0
    }

    /// The half-line counter as V_CURRENT reports it (bit 0 = field on
    /// interlaced frames).
    pub fn v_current(&self) -> u32 {
        let f = (self.interlaced() && self.field) as u32;
        ((self.line * 2) | f) & 0x3FF
    }

    fn v_sync(&self) -> u32 {
        let v = self.regs[V_SYNC];
        if v < 64 {
            if self.pal { 625 } else { 525 }
        } else {
            v
        }
    }

    /// Lines in the current field.
    pub fn field_lines(&self) -> u32 {
        let v = self.v_sync();
        if self.interlaced() {
            v / 2 + self.field as u32
        } else {
            v.div_ceil(2)
        }
    }

    /// VI clocks per line.
    pub fn line_clocks(&self) -> u32 {
        let h = self.regs[H_SYNC] & 0xFFF;
        if h < 256 {
            if self.pal { 3178 } else { 3094 }
        } else {
            h + 1
        }
    }

    pub fn vi_hz(&self, mpal: bool) -> f64 {
        if self.pal {
            49_656_530.0
        } else if mpal {
            48_628_322.0
        } else {
            48_681_812.0
        }
    }

    /// The line counter reached V_INTR. Progressive: bit 0 of V_INTR
    /// is ignored. Interlaced: an even V_INTR fires one line early in
    /// the odd field.
    pub fn intr_hit(&self) -> bool {
        let vi = self.regs[V_INTR] & 0x3FF;
        let cur = self.line * 2;
        if self.interlaced() && self.field && vi & 1 == 0 {
            return cur + 2 == vi;
        }
        cur == vi & 0x3FE
    }

    /// Source pixels the scan-out decodes: (columns, rows, rows that can
    /// reach the picture), or None when the picture is blank. The
    /// decoded area also sets where the filters clamp; rows past the
    /// third count are inside it but no output pixel depends on them
    /// (the lowest row sampled with a non-zero weight, plus the
    /// filters' one-row reach).
    fn source_area(&self) -> Option<(usize, usize, usize)> {
        let hv = self.regs[H_VIDEO];
        let vv = self.regs[V_VIDEO];
        let (h_start, h_end) = (((hv >> 16) & 0x3FF) as i32, (hv & 0x3FF) as i32);
        let (v_start, v_end) = (((vv >> 16) & 0x3FF) as i32, (vv & 0x3FF) as i32);
        if self.regs[CTRL] & 3 < 2 || h_end <= h_start || v_end <= v_start {
            return None;
        }
        let xs = self.regs[X_SCALE];
        let ys = self.regs[Y_SCALE];
        let (x_scale, x_off) = ((xs & 0xFFF) as i64, ((xs >> 16) & 0x3FF) as i64);
        let (y_scale, y_off) = ((ys & 0xFFF) as i64, ((ys >> 16) & 0x3FF) as i64);
        // Source area the window reaches (plus the interpolation tap).
        let cols =
            (((x_off + (h_end - h_start) as i64 * x_scale) >> 10) + 2).clamp(1, 2048) as usize;
        let rows = (((y_off + ((v_end - v_start) as i64 / 2 + 1) * y_scale) >> 10) + 2)
            .clamp(1, 1024) as usize;
        // Lowest filtered row a line samples: its own, plus the next one
        // when the vertical interpolation gives that a weight.
        let resample = (self.regs[CTRL] >> 8) & 3 != 3;
        let last_line = ((v_end - 1 - v_start) / 2) as i64;
        let lowest = (0..=last_line)
            .map(|l| {
                let y = y_off + l * y_scale;
                (y >> 10) + (resample && (y >> 5) & 31 != 0) as i64
            })
            .max()
            .unwrap_or(0);
        // The filters reach one row further.
        let need = (lowest + 2).clamp(1, rows as i64) as usize;
        Some((cols, rows, need))
    }

    /// RDRAM bytes the next scan-out reads, `[lo, hi)`.
    pub fn source_span(&self) -> Option<(u32, u32)> {
        let (cols, _, rows) = self.source_area()?;
        let origin = (self.regs[ORIGIN] & 0x00FF_FFFF) as u64;
        let width = (self.regs[WIDTH] & 0xFFF) as u64;
        let bpp = if self.regs[CTRL] & 3 == 3 { 4 } else { 2 };
        let lim = RDRAM_SIZE as u64;
        let hi = origin + ((rows as u64 - 1) * width + cols as u64) * bpp;
        Some(if origin >= lim || hi > lim {
            (0, lim as u32)
        } else {
            (origin as u32, hi as u32)
        })
    }

    /// Scan the field out of RDRAM into `frame`.
    pub fn scan_out(&mut self, rdram: &Rdram) {
        let done = self.scan_out_before(rdram, u32::MAX);
        debug_assert!(done);
    }

    /// `scan_out`, reading no RDRAM byte at or past `safe` (another
    /// thread may still be writing there). Returns false, with `frame`
    /// unfinished and nothing counted, when the picture depends on such
    /// a byte: the caller makes them current and scans out again.
    pub fn scan_out_before(&mut self, rdram: &Rdram, safe: u32) -> bool {
        self.fields += 1;
        let ctrl = self.regs[CTRL];
        let kind = ctrl & 3;
        let (h_ref, v_ref) = if self.pal {
            (128i32, 44i32)
        } else {
            (108i32, 34i32)
        };
        let hv = self.regs[H_VIDEO];
        let vv = self.regs[V_VIDEO];
        let (h_start, h_end) = (((hv >> 16) & 0x3FF) as i32, (hv & 0x3FF) as i32);
        let (v_start, v_end) = (((vv >> 16) & 0x3FF) as i32, (vv & 0x3FF) as i32);
        let interlaced = self.interlaced();
        let field = self.field as i32;
        if kind < 2 || h_end <= h_start || v_end <= v_start {
            self.frame.fill(0);
            return true;
        }
        let xs = self.regs[X_SCALE];
        let ys = self.regs[Y_SCALE];
        let (x_scale, x_off) = ((xs & 0xFFF) as i64, ((xs >> 16) & 0x3FF) as i64);
        let (y_scale, y_off) = ((ys & 0xFFF) as i64, ((ys >> 16) & 0x3FF) as i64);
        let (cols, rows, need) = self.source_area().expect("checked above");
        let pool = self.workers();
        let src = Source::new(self, rdram, cols, rows, need, safe, pool.as_deref());
        let Some(src) = src else {
            self.fields -= 1;
            return false;
        };
        let dirty = std::sync::atomic::AtomicBool::new(false);
        let resample = (ctrl >> 8) & 3 != 3;
        let gamma = ctrl & 0x08 != 0;
        // Source column and fraction per output column (None = blank).
        let xmap: Vec<Option<(i32, u32)>> = (0..OUT_W as i32)
            .map(|x| {
                let hpos = h_ref + x;
                if hpos < h_start || hpos >= h_end {
                    return None;
                }
                let xv = x_off + (hpos - h_start) as i64 * x_scale;
                Some(((xv >> 10) as i32, ((xv >> 5) & 31) as u32))
            })
            .collect();
        let height = self.height;
        par_rows(
            &mut self.frame[..height * OUT_W],
            OUT_W,
            pool.as_deref(),
            |r0, band| {
                for (dr, out) in band.chunks_exact_mut(OUT_W).enumerate() {
                    let hl = v_ref + (r0 + dr) as i32;
                    if hl < v_start || hl >= v_end {
                        if !interlaced || (hl - v_start).rem_euclid(2) == field {
                            out.fill(0);
                        }
                        continue;
                    }
                    if interlaced && (hl - v_start) % 2 != field {
                        // The other field's line: kept (weave).
                        continue;
                    }
                    let l = ((hl - v_start) / 2) as i64;
                    let y = y_off + l * y_scale;
                    let (sy, fy) = ((y >> 10) as i32, ((y >> 5) & 31) as u32);
                    let check =
                        src.taint_row != usize::MAX && sy as i64 + 2 >= src.taint_row as i64;
                    for (o, m) in out.iter_mut().zip(&xmap) {
                        let Some((sx, fx)) = *m else {
                            *o = 0;
                            continue;
                        };
                        if check {
                            // The filtered pixels this one blends (with a
                            // non-zero weight) must not lean on unread bytes.
                            let fx = resample && fx != 0;
                            let fy = resample && fy != 0;
                            if src.out_tainted(sx, sy)
                                || (fx && src.out_tainted(sx + 1, sy))
                                || (fy && src.out_tainted(sx, sy + 1))
                                || (fx && fy && src.out_tainted(sx + 1, sy + 1))
                            {
                                dirty.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        let mut c = if resample {
                            src.bilinear(sx, sy, fx, fy)
                        } else {
                            src.pixel(sx, sy)
                        };
                        if gamma {
                            c = [
                                GAMMA[c[0] as usize],
                                GAMMA[c[1] as usize],
                                GAMMA[c[2] as usize],
                            ];
                        }
                        *o = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
                    }
                }
            },
        );
        if dirty.into_inner() {
            self.fields -= 1;
            return false;
        }
        true
    }

    /// With `scale` above 1: scan the field out of the RDP's upscaled
    /// shadow of the frame buffer into `hi_frame`. False when no shadow
    /// holds it (the caller scans RDRAM out and enlarges that).
    ///
    /// The scan-out itself runs on the drawing side, in order with the
    /// drawing (so it sees the shadow exactly as at this point), spread
    /// over its band threads; with `pipelined` the picture is taken at
    /// the next field (`finish_pending`) and the emulation runs on
    /// meanwhile.
    pub fn scan_out_upscaled(&mut self, rdp: &mut Rdp, rdram: &Rdram) -> bool {
        self.finish_pending(rdp);
        if self.scale <= 1 || rdp.upscale() != self.scale {
            return false;
        }
        let Some((_, _, need)) = self.source_area() else {
            return false;
        };
        let origin = self.regs[ORIGIN] & 0x00FF_FFFF;
        let width = self.regs[WIDTH] & 0xFFF;
        let bpp32 = self.regs[CTRL] & 3 == 3;
        // A copy of what the scan-out reads, owning the spare picture
        // and the scratch buffers until it is taken back.
        let mut sv = Vi {
            regs: self.regs,
            field: self.field,
            fields: 0,
            threads: 1,
            frame: Vec::new(),
            // Interlaced fields keep the other field's lines: they start
            // from the picture on screen.
            hi_frame: if self.interlaced() {
                let mut f = std::mem::take(&mut self.hi_spare);
                f.clear();
                f.extend_from_slice(self.high_pixels());
                f
            } else {
                std::mem::take(&mut self.hi_spare)
            },
            hi_raw: std::mem::take(&mut self.hi_raw),
            hi_out: std::mem::take(&mut self.hi_out),
            pending: None,
            ..Vi::bare(self.pal, self.height, self.scale, self.filters)
        };
        let done = Arc::new(std::sync::Mutex::new(None));
        let out = done.clone();
        let job: ScanJob = Box::new(move |view, pool, gpu| {
            sv.lent = pool.cloned();
            sv.scan_out_hi(view, gpu);
            sv.lent = None;
            *out.lock().unwrap() = Some(sv);
        });
        let Some(seq) = rdp.hi_queue_view(origin, width, bpp32, need as u32, rdram, job) else {
            return false;
        };
        self.fields += 1;
        self.pending = Some(Pending { seq, done });
        if !self.pipelined {
            self.finish_pending(rdp);
        }
        true
    }

    /// Take the picture of the queued scan-out, waiting for it.
    pub fn finish_pending(&mut self, rdp: &Rdp) {
        let Some(p) = self.pending.take() else {
            return;
        };
        rdp.hi_wait(p.seq);
        let Some(sv) = p.done.lock().unwrap().take() else {
            // The drawing side went away (upscale changed): nothing.
            return;
        };
        self.hi_spare = std::mem::replace(&mut self.hi_frame, sv.hi_frame);
        #[cfg(feature = "host-gpu")]
        { self.direct = sv.direct; }
        self.hi_raw = sv.hi_raw;
        self.hi_out = sv.hi_out;
        self.hi_valid = true;
    }

    /// `scan_out` from a shadow `scale` times the native size: the same
    /// window, scale and interpolation, on a grid `scale` times finer.
    /// No anti-alias or divot filter (the shadow's edges are already
    /// sampled finely); de-dither stays (with `filters`), gamma stays.
    /// A drawing side that keeps its shadows itself (`gpu`, the host
    /// GPU) runs the same steps there.
    pub fn scan_out_hi(&mut self, view: &View, gpu: Option<&mut dyn HiScan>) {
        self.fields += 1;
        let ns = self.scale as usize;
        let n = ns as i64;
        let ctrl = self.regs[CTRL];
        let (h_ref, v_ref) = if self.pal {
            (128i32, 44i32)
        } else {
            (108i32, 34i32)
        };
        let hv = self.regs[H_VIDEO];
        let vv = self.regs[V_VIDEO];
        let (h_start, h_end) = (((hv >> 16) & 0x3FF) as i32, (hv & 0x3FF) as i32);
        let (v_start, v_end) = (((vv >> 16) & 0x3FF) as i32, (vv & 0x3FF) as i32);
        let interlaced = self.interlaced();
        let field = self.field as i32;
        let (ow, oh) = (OUT_W * ns, self.height * ns);
        #[cfg(feature = "host-gpu")]
        if let Some(previous) = self.direct.take() && interlaced {
            self.hi_frame.clone_from(previous.pixels());
        }
        self.hi_valid = true;
        let Some((cols, rows, _)) = self.source_area() else {
            self.hi_frame.resize(ow * oh, 0);
            self.hi_frame.fill(0);
            return;
        };
        let xs = self.regs[X_SCALE];
        let ys = self.regs[Y_SCALE];
        let (x_scale, x_off) = ((xs & 0xFFF) as i64, ((xs >> 16) & 0x3FF) as i64);
        let (y_scale, y_off) = ((ys & 0xFFF) as i64, ((ys >> 16) & 0x3FF) as i64);
        let dither = self.filters && ctrl & 0x1_0000 != 0 && ctrl & 3 != 3;
        if let Some(g) = gpu {
            let spec = ScanSpec {
                ow: ow as u32,
                oh: oh as u32,
                hc: (cols * ns) as u32,
                hr: (rows * ns) as u32,
                n: ns as u32,
                dither,
                resample: (ctrl >> 8) & 3 != 3,
                gamma: ctrl & 0x08 != 0,
                interlaced,
                field: field as u32,
                h_ref,
                h_start,
                h_end,
                v_ref,
                v_start,
                v_end,
                x_off: x_off as i32,
                x_scale: x_scale as i32,
                y_off: y_off as i32,
                y_scale: y_scale as i32,
            };
            let mut out = std::mem::take(&mut self.hi_out);
            if g.scan(view, &spec, &mut out) {
                #[cfg(feature = "host-gpu")]
                if let Some(frame) = g.take_direct() {
                    self.direct = Some(frame);
                    self.hi_out = out;
                    return;
                }
                if interlaced {
                    self.hi_frame.resize(ow * oh, 0);
                    // Only this field's lines: the other field's stay.
                    for oy in 0..oh {
                        let hl = v_ref + (oy / ns) as i32;
                        if (hl - v_start).rem_euclid(2) == field {
                            self.hi_frame[oy * ow..(oy + 1) * ow]
                                .copy_from_slice(&out[oy * ow..(oy + 1) * ow]);
                        }
                    }
                    self.hi_out = out;
                } else {
                    self.hi_out = std::mem::replace(&mut self.hi_frame, out);
                }
                return;
            }
            self.hi_out = out;
            g.read_back(view);
        }
        self.hi_frame.resize(ow * oh, 0);
        let pool = self.workers();
        let threads = pool.as_deref();

        // Decode the shadow area the window reaches (packed 0x00RRGGBB,
        // plus coverage for the de-dither filter).
        let (hc, hr) = (cols * ns, rows * ns);
        let x0 = view.x0 as usize * ns;
        let mut raw = std::mem::take(&mut self.hi_raw);
        raw.clear();
        raw.resize(hc * hr, 0);
        {
            let guard = view.shared.slots[view.slot].lock().unwrap();
            let surf: &Surface = &guard;
            par_rows(&mut raw, hc, threads, |r0, band| {
                for (dr, line) in band.chunks_exact_mut(hc).enumerate() {
                    surf.decode_row(x0, view.fine_row(r0 + dr, ns), line, dither);
                }
            });
        }
        let src = if dither {
            let mut out = std::mem::take(&mut self.hi_out);
            out.clear();
            out.resize(hc * hr, 0);
            let rawr = &raw;
            par_rows(&mut out, hc, threads, |r0, band| {
                for (dr, line) in band.chunks_exact_mut(hc).enumerate() {
                    dedither_row(rawr, hc, hr, r0 + dr, line);
                }
            });
            self.hi_raw = raw;
            out
        } else {
            raw
        };
        let resample = (ctrl >> 8) & 3 != 3;
        let gamma = ctrl & 0x08 != 0;
        // Per output column: source column, the next one (clamped), the
        // fraction (None = blank).
        let lead = (h_start - h_ref) as i64 * n;
        let last = hc as i32 - 1;
        let xmap: Vec<Option<(u32, u32, u32)>> = (0..ow)
            .map(|ox| {
                let hpos = h_ref + (ox / ns) as i32;
                if hpos < h_start || hpos >= h_end {
                    return None;
                }
                let xv = n * x_off + (ox as i64 - lead) * x_scale;
                let sx = ((xv >> 10) as i32).clamp(0, last);
                let fx = if resample { ((xv >> 5) & 31) as u32 } else { 0 };
                Some((sx as u32, (sx + 1).min(last) as u32, fx))
            })
            .collect();
        let srcr = &src;
        par_rows(&mut self.hi_frame, ow, threads, |r0, band| {
            for (dr, o) in band.chunks_exact_mut(ow).enumerate() {
                let oy = r0 + dr;
                let hl = v_ref + (oy / ns) as i32;
                let k = (oy % ns) as i64;
                if hl < v_start || hl >= v_end {
                    if !interlaced || (hl - v_start).rem_euclid(2) == field {
                        o.fill(0);
                    }
                    continue;
                }
                if interlaced && (hl - v_start) % 2 != field {
                    continue;
                }
                // The line's span of source rows, spread over the output
                // rows it covers (both half-lines when progressive).
                let l = ((hl - v_start) / 2) as i64;
                let p = if interlaced {
                    0
                } else {
                    ((hl - v_start) & 1) as i64
                };
                let y = (2 * n * y_off + (2 * n * l + n * p + k) * y_scale) / 2;
                let sy = ((y >> 10) as usize).min(hr - 1);
                let fy = if resample { ((y >> 5) & 31) as u32 } else { 0 };
                let ra = &srcr[sy * hc..(sy + 1) * hc];
                let sy1 = (sy + 1).min(hr - 1);
                let rb = &srcr[sy1 * hc..(sy1 + 1) * hc];
                for (o, m) in o.iter_mut().zip(&xmap) {
                    let Some((sx, sx1, fx)) = *m else {
                        *o = 0;
                        continue;
                    };
                    let a = ra[sx as usize];
                    let c = if fx == 0 && fy == 0 {
                        a
                    } else {
                        let (b, cc, d) = (ra[sx1 as usize], rb[sx as usize], rb[sx1 as usize]);
                        let ch = |sh: u32| {
                            let g = |v: u32| (v >> sh) & 0xFF;
                            let top = g(a) * (32 - fx) + g(b) * fx;
                            let bot = g(cc) * (32 - fx) + g(d) * fx;
                            ((top * (32 - fy) + bot * fy) >> 10) << sh
                        };
                        ch(16) | ch(8) | ch(0)
                    };
                    *o = if gamma {
                        (GAMMA[(c >> 16 & 0xFF) as usize] as u32) << 16
                            | (GAMMA[(c >> 8 & 0xFF) as usize] as u32) << 8
                            | GAMMA[(c & 0xFF) as usize] as u32
                    } else {
                        c
                    };
                }
            }
        });
        if dither {
            self.hi_out = src;
        } else {
            self.hi_raw = src;
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32s(&self.regs);
        w.u32(self.line);
        w.bool(self.field);
        w.u64(self.fields);
        w.u32s(&self.native_frame());
    }

    pub fn load(&mut self, r: &mut Reader) -> SnapResult<()> {
        let regs = r.u32s()?;
        for (d, s) in self.regs.iter_mut().zip(regs) {
            *d = s;
        }
        self.line = r.u32()?;
        self.field = r.bool()?;
        self.fields = r.u64()?;
        self.pending = None;
        let f = r.u32s()?;
        if f.len() == self.frame.len() {
            self.frame = f;
        }
        if self.scale > 1 {
            self.upscale_native();
        }
        Ok(())
    }
}

/// De-dither (see `Source::dedither`) of row `y` of a packed picture
/// `w` x `h` whose bit 24 marks fully covered pixels.
fn dedither_row(src: &[u32], w: usize, h: usize, y: usize, out: &mut [u32]) {
    let rows = [y.saturating_sub(1), y, (y + 1).min(h - 1)].map(|r| &src[r * w..(r + 1) * w]);
    for (x, o) in out.iter_mut().enumerate() {
        let c = rows[1][x];
        if c >> 24 == 0 {
            *o = c & 0xFF_FFFF;
            continue;
        }
        let xs = [x.saturating_sub(1), x, (x + 1).min(w - 1)];
        let mut nbs = [0u32; 9];
        for (i, r) in rows.iter().enumerate() {
            for (j, &xx) in xs.iter().enumerate() {
                nbs[i * 3 + j] = r[xx] & 0xFF_FFFF;
            }
        }
        let c = c & 0xFF_FFFF;
        if nbs.iter().all(|&v| v == c) {
            // Flat: the average is the pixel.
            *o = c;
            continue;
        }
        let mut v = 0;
        for sh in [16, 8, 0] {
            let cc = (c >> sh & 0xFF) as i32;
            let (mut sum, mut cnt) = (0i32, 0i32);
            for &px in &nbs {
                {
                    let nb = (px >> sh & 0xFF) as i32;
                    if (nb - cc).abs() <= 8 {
                        sum += nb;
                        cnt += 1;
                    }
                }
            }
            v |= ((sum / cnt.max(1)) as u32) << sh;
        }
        *o = v;
    }
}

/// Gamma correction: the DAC's square-root curve.
static GAMMA: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        // Integer square root of i * 255.
        let v = i * 255;
        let mut s = 0usize;
        while (s + 1) * (s + 1) <= v {
            s += 1;
        }
        t[i] = s as u8;
        i += 1;
    }
    t
};

/// The frame buffer as the VI's filters see it: every source pixel the
/// window reaches is decoded once, then filtered once (anti-alias,
/// divot, de-dither); the scan-out resamples from `out`.
struct Source {
    cols: usize,
    rows: usize,
    /// First row holding a pixel that was not read (usize::MAX: none),
    /// and what decides which pixels those are.
    taint_row: usize,
    origin: u64,
    width: u64,
    bpp: u64,
    safe: u64,
    need: usize,
    aa: bool,
    dither: bool,
    /// Decoded colour + coverage, `cols` x `rows`.
    raw: Vec<([u8; 3], u8)>,
    /// After the per-pixel filters.
    out: Vec<[u8; 3]>,
}

impl Source {
    /// None when bytes from `safe` on would be needed but the decoded
    /// area wraps around RDRAM (no partial decode then).
    fn new(
        vi: &Vi,
        rdram: &Rdram,
        cols: usize,
        rows: usize,
        need: usize,
        safe: u32,
        threads: Option<&Pool>,
    ) -> Option<Source> {
        let ctrl = vi.regs[CTRL];
        let aa_mode = (ctrl >> 8) & 3;
        let origin = (vi.regs[ORIGIN] & 0x00FF_FFFF) as u64;
        let width = (vi.regs[WIDTH] & 0xFFF) as u64;
        let bpp32 = ctrl & 3 == 3;
        let mem = &rdram.mem;
        let lim = mem.len() as u64;
        let mut raw = vec![([0u8; 3], 0u8); cols * rows];
        let bpp = if bpp32 { 4 } else { 2 };
        // Without wrap-around the addresses need no modulo.
        let flat = origin + ((need as u64 - 1) * width + cols as u64) * bpp <= lim;
        let safe = safe as u64;
        let end = origin + ((need as u64 - 1) * width + cols as u64) * bpp;
        if safe < end && !flat {
            return None;
        }
        // A pixel is unread when its (aligned) bytes reach `safe`.
        let unread = |m: u64| ((origin + m * bpp) & !(bpp - 1)) + bpp > safe;
        let taint_row = if safe >= end {
            usize::MAX
        } else {
            (0..need)
                .find(|&y| unread(y as u64 * width + cols as u64 - 1))
                .unwrap_or(usize::MAX)
        };
        let e = |v: u16| -> u8 {
            let v = (v & 31) as u8;
            (v << 3) | (v >> 2)
        };
        // Rows from `need` on are never sampled (see `Vi::source_area`).
        for (y, line) in raw.chunks_exact_mut(cols).take(need).enumerate() {
            let row = origin + y as u64 * width * bpp;
            for (x, px) in line.iter_mut().enumerate() {
                if y >= taint_row && unread(y as u64 * width + x as u64) {
                    continue;
                }
                let at = row + x as u64 * bpp;
                let at = if flat { at } else { at % lim } as usize;
                *px = if bpp32 {
                    let a = at & !3;
                    ([mem[a], mem[a + 1], mem[a + 2]], mem[a + 3] >> 5)
                } else {
                    let a = at & !1;
                    let p = u16::from_be_bytes([mem[a], mem[a + 1]]);
                    let cvg = (((p & 1) as u8) << 2) | (rdram.hidden[a / 2] & 3);
                    ([e(p >> 11), e(p >> 6), e(p >> 1)], cvg)
                };
            }
        }
        let aa = aa_mode < 2 && vi.filters;
        let mut s = Source {
            cols,
            rows,
            taint_row,
            origin,
            width,
            bpp,
            safe,
            need,
            aa,
            dither: ctrl & 0x1_0000 != 0 && !bpp32 && vi.filters,
            raw,
            out: Vec::new(),
        };
        let divot = ctrl & 0x10 != 0 && aa;
        let dither = ctrl & 0x1_0000 != 0 && !bpp32 && vi.filters;
        let mut out = vec![[0u8; 3]; cols * rows];
        par_rows(&mut out, cols, threads, |y0, band| {
            for (dy, line) in band.chunks_exact_mut(cols).enumerate() {
                let y = (y0 + dy) as i32;
                for (x, o) in line.iter_mut().enumerate() {
                    let x = x as i32;
                    let (c, cvg) = s.at(x, y);
                    *o = if y + 1 >= need as i32 {
                        // Not sampled either: no filtering needed.
                        c
                    } else if cvg < 7 && aa {
                        let c = s.antialias(x, y, c, cvg);
                        if divot { s.divot_at(x, y, c) } else { c }
                    } else if dither && cvg == 7 {
                        s.dedither(x, y, c)
                    } else {
                        c
                    };
                }
            }
        });
        s.out = out;
        Some(s)
    }

    /// Raw pixel (clamped like `at`) was not read.
    fn raw_unread(&self, x: i32, y: i32) -> bool {
        let x = x.clamp(0, self.cols as i32 - 1) as u64;
        let y = y.clamp(0, self.rows as i32 - 1) as u64;
        if (y as usize) < self.taint_row {
            return false;
        }
        let m = y * self.width + x;
        ((self.origin + m * self.bpp) & !(self.bpp - 1)) + self.bpp > self.safe
    }

    /// The filtered pixel (clamped like `pixel`) depends on a pixel
    /// that was not read.
    fn out_tainted(&self, x: i32, y: i32) -> bool {
        let x = x.clamp(0, self.cols as i32 - 1);
        let y = y.clamp(0, self.rows as i32 - 1);
        if self.taint_row == usize::MAX || (y as i64 + 1) < self.taint_row as i64 {
            return false;
        }
        if self.raw_unread(x, y) {
            return true;
        }
        if y + 1 >= self.need as i32 {
            return false;
        }
        let (_, cvg) = self.at(x, y);
        let near: &[(i32, i32)] = if cvg < 7 && self.aa {
            &[
                (-1, -1),
                (1, -1),
                (-2, 0),
                (2, 0),
                (-1, 1),
                (1, 1),
                (-1, 0),
                (1, 0),
            ]
        } else if self.dither && cvg == 7 {
            &[
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ]
        } else {
            &[]
        };
        near.iter().any(|&(dx, dy)| self.raw_unread(x + dx, y + dy))
    }

    /// Decoded pixel, coordinates clamped to the decoded area.
    #[inline]
    fn at(&self, x: i32, y: i32) -> ([u8; 3], u8) {
        let x = x.clamp(0, self.cols as i32 - 1) as usize;
        let y = y.clamp(0, self.rows as i32 - 1) as usize;
        self.raw[y * self.cols + x]
    }

    /// Edge pixels (partial coverage) blend toward the background the
    /// fully covered neighbours suggest, by the uncovered fraction.
    fn antialias(&self, x: i32, y: i32, c: [u8; 3], cvg: u8) -> [u8; 3] {
        let n = [
            (x - 1, y - 1),
            (x + 1, y - 1),
            (x - 2, y),
            (x + 2, y),
            (x - 1, y + 1),
            (x + 1, y + 1),
        ];
        let mut hi = [0u8; 3];
        let mut lo = [255u8; 3];
        let mut any = false;
        for &(nx, ny) in &n {
            let (nc, ncvg) = self.at(nx, ny);
            if ncvg != 7 {
                continue;
            }
            any = true;
            for k in 0..3 {
                hi[k] = hi[k].max(nc[k]);
                lo[k] = lo[k].min(nc[k]);
            }
        }
        if !any {
            return c;
        }
        let mut o = [0u8; 3];
        for k in 0..3 {
            let bg = (hi[k] as i32 + lo[k] as i32 - c[k] as i32).clamp(0, 255);
            o[k] = (c[k] as i32 + (bg - c[k] as i32) * (7 - cvg as i32) / 8).clamp(0, 255) as u8;
        }
        o
    }

    /// Median of three horizontally (removes single-pixel notches left
    /// along anti-aliased edges).
    fn divot_at(&self, x: i32, y: i32, c: [u8; 3]) -> [u8; 3] {
        let (l, _) = self.at(x - 1, y);
        let (r, _) = self.at(x + 1, y);
        let mut o = [0u8; 3];
        for k in 0..3 {
            let mut v = [l[k], c[k], r[k]];
            v.sort_unstable();
            o[k] = v[1];
        }
        o
    }

    /// Undo the RDP's ordered dither on smooth areas: average the 3x3
    /// neighbourhood over values within one 5-bit step of the centre.
    fn dedither(&self, x: i32, y: i32, c: [u8; 3]) -> [u8; 3] {
        let mut sum = [0i32; 3];
        let mut cnt = [0i32; 3];
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (n, _) = self.at(x + dx, y + dy);
                for k in 0..3 {
                    if (n[k] as i32 - c[k] as i32).abs() <= 8 {
                        sum[k] += n[k] as i32;
                        cnt[k] += 1;
                    }
                }
            }
        }
        [0, 1, 2].map(|k| (sum[k] / cnt[k].max(1)) as u8)
    }

    #[inline]
    fn pixel(&self, x: i32, y: i32) -> [u8; 3] {
        let x = x.clamp(0, self.cols as i32 - 1) as usize;
        let y = y.clamp(0, self.rows as i32 - 1) as usize;
        self.out[y * self.cols + x]
    }

    #[inline]
    fn bilinear(&self, x: i32, y: i32, fx: u32, fy: u32) -> [u8; 3] {
        let a = self.pixel(x, y);
        if fx == 0 && fy == 0 {
            return a;
        }
        let b = self.pixel(x + 1, y);
        let c = self.pixel(x, y + 1);
        let d = self.pixel(x + 1, y + 1);
        let mut o = [0u8; 3];
        for k in 0..3 {
            let top = a[k] as u32 * (32 - fx) + b[k] as u32 * fx;
            let bot = c[k] as u32 * (32 - fx) + d[k] as u32 * fx;
            o[k] = ((top * (32 - fy) + bot * fy) >> 10) as u8;
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 320x240 16-bit buffer, NTSC low-res timing.
    fn lowres(vi: &mut Vi) {
        vi.regs[CTRL] = 0x0000_3202 | 0x300; // 16-bit, no AA, no resample
        vi.regs[ORIGIN] = 0x1000;
        vi.regs[WIDTH] = 320;
        vi.regs[V_SYNC] = 525;
        vi.regs[H_SYNC] = 0x0C15;
        vi.regs[H_VIDEO] = (108 << 16) | 748;
        vi.regs[V_VIDEO] = (37 << 16) | 511;
        vi.regs[X_SCALE] = 0x200;
        vi.regs[Y_SCALE] = 0x400;
    }

    #[test]
    fn scans_a_16bit_buffer() {
        let mut vi = Vi::new(false);
        lowres(&mut vi);
        let mut rd = Rdram::new();
        // Pixel (0,0) red, (1,0) green.
        rd.mem[0x1000..0x1002].copy_from_slice(&0xF801u16.to_be_bytes());
        rd.mem[0x1002..0x1004].copy_from_slice(&0x07C1u16.to_be_bytes());
        vi.scan_out(&rd);
        let row = 37 - 34;
        assert_eq!(vi.frame[row * OUT_W], 0xFF0000);
        assert_eq!(vi.frame[row * OUT_W + 1], 0xFF0000);
        assert_eq!(vi.frame[row * OUT_W + 2], 0x00FF00);
        // Progressive: the next half-line repeats the line.
        assert_eq!(vi.frame[(row + 1) * OUT_W], 0xFF0000);
        assert_eq!(vi.frame[0], 0);
    }

    #[test]
    fn field_timing() {
        let mut vi = Vi::new(false);
        lowres(&mut vi);
        assert_eq!(vi.field_lines(), 263);
        // SERRATE alone (odd V_SYNC) stays progressive.
        vi.regs[CTRL] |= 0x40;
        assert!(!vi.interlaced());
        vi.regs[V_SYNC] = 524;
        assert!(vi.interlaced());
        assert_eq!(vi.field_lines(), 262);
        vi.field = true;
        assert_eq!(vi.field_lines(), 263);
        vi.line = 10;
        assert_eq!(vi.v_current(), 21);
    }

    /// 320x240 16-bit with anti-aliasing, divot, de-dither and the
    /// resampler, scaled to 640 wide.
    fn filtered(vi: &mut Vi, rd: &mut Rdram) {
        lowres(vi);
        vi.regs[CTRL] = 0x0001_3012;
        let mut x = 0x1234_5679u32;
        for a in (0x1000..0x1000 + 320 * 260 * 2).step_by(2) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            rd.mem[a..a + 2].copy_from_slice(&(x as u16).to_be_bytes());
            rd.hidden[a / 2] = (x >> 16) as u8 & 3;
        }
    }

    /// Bytes past the rows the picture depends on do not change it, and
    /// a scan-out barred from bytes it needs reports so.
    #[test]
    fn scan_out_reads_only_what_the_picture_needs() {
        let mut vi = Vi::new(false);
        let mut rd = Rdram::new();
        filtered(&mut vi, &mut rd);
        vi.scan_out(&rd);
        let full = vi.frame.clone();
        let (lo, hi) = vi.source_span().unwrap();
        // Change everything past the span: same picture.
        for b in &mut rd.mem[hi as usize..hi as usize + 4096] {
            *b ^= 0x5A;
        }
        vi.scan_out(&rd);
        assert_eq!(vi.frame, full);
        // Barred from the whole last row: the picture needs it.
        let fields = vi.fields;
        assert!(!vi.scan_out_before(&rd, hi - 640));
        assert_eq!(vi.fields, fields);
        // Barred from nothing it needs: same picture.
        vi.frame.fill(0);
        assert!(vi.scan_out_before(&rd, hi));
        assert_eq!(vi.frame, full);
        assert!(lo == 0x1000);
    }

    /// Upscaled: the VI scans the RDP's shadow out when its origin lies
    /// in one (at twice the size), RDRAM otherwise.
    #[test]
    fn upscaled_scan_out_picks_the_shadow() {
        let mut vi = Vi::new(false);
        lowres(&mut vi);
        vi.set_scale(2);
        let mut rd = Rdram::new();
        let mut rdp = Rdp::new();
        rdp.set_upscale(2);
        // Fill the 320x240 buffer at 0x1000 with red.
        let q = |v: u64| v << 2;
        let words = [
            0x3Fu64 << 56 | 2 << 51 | 319 << 32 | 0x1000,
            0x2D << 56 | q(320) << 12 | q(240),
            0x2F << 56 | 3 << 52,
            0x37 << 56 | 0xF801_F801,
            0x36 << 56 | q(319) << 44 | q(239) << 32,
        ];
        for (i, w) in words.iter().enumerate() {
            rd.mem[0x8000 + i * 8..0x8008 + i * 8].copy_from_slice(&w.to_be_bytes());
        }
        let (dmem, mut intr) = ([0u8; 4096], 0);
        rdp.write_reg(0, 0x8000, &mut rd, &dmem, &mut intr);
        rdp.write_reg(
            1,
            0x8000 + 8 * words.len() as u32,
            &mut rd,
            &dmem,
            &mut intr,
        );
        // A native-only change (no guard): the shadow doesn't see it.
        rd.mem[0x1000..0x1002].copy_from_slice(&0x07C1u16.to_be_bytes());
        assert!(vi.scan_out_upscaled(&mut rdp, &rd));
        vi.finish_pending(&rdp);
        let (px, w, h) = vi.picture();
        assert_eq!((w, h), (1280, 960));
        let row = (37 - 34) * 2;
        assert_eq!(px[row * w], 0xFF0000, "from the shadow");
        assert_eq!(px[(row + 1) * w + 3], 0xFF0000);
        assert_eq!(px[0], 0, "above the picture");
        // Elsewhere: no shadow, RDRAM it is.
        vi.regs[ORIGIN] = 0x20_0000;
        assert!(!vi.scan_out_upscaled(&mut rdp, &rd));
        // Unscaled: never.
        vi.regs[ORIGIN] = 0x1000;
        vi.set_scale(1);
        assert!(!vi.scan_out_upscaled(&mut rdp, &rd));
    }

    /// Interlaced 480-line games (Killer Instinct Gold, Donkey Kong 64)
    /// draw a 640-wide image and scan each field with VI_WIDTH 1280:
    /// every other image row. The shadow must serve that too (it fell
    /// back to the native picture, enlarged).
    #[test]
    fn upscaled_scan_out_steps_over_image_rows() {
        let mut vi = Vi::new(false);
        lowres(&mut vi);
        vi.regs[WIDTH] = 640;
        vi.set_scale(2);
        let mut rd = Rdram::new();
        let mut rdp = Rdp::new();
        rdp.set_upscale(2);
        // A 320x480 image at 0x1000: rows 0..240 red, 240..480 green.
        let q = |v: u64| v << 2;
        let words = [
            0x3Fu64 << 56 | 2 << 51 | 319 << 32 | 0x1000,
            0x2D << 56 | q(320) << 12 | q(480),
            0x2F << 56 | 3 << 52,
            0x37 << 56 | 0xF801_F801,
            0x36 << 56 | q(319) << 44 | q(239) << 32,
            0x37 << 56 | 0x07C1_07C1,
            0x36 << 56 | q(319) << 44 | q(479) << 32 | q(240),
        ];
        for (i, w) in words.iter().enumerate() {
            rd.mem[0x10_0000 + i * 8..0x10_0008 + i * 8].copy_from_slice(&w.to_be_bytes());
        }
        let (dmem, mut intr) = ([0u8; 4096], 0);
        rdp.write_reg(0, 0x10_0000, &mut rd, &dmem, &mut intr);
        rdp.write_reg(
            1,
            0x10_0000 + 8 * words.len() as u32,
            &mut rd,
            &dmem,
            &mut intr,
        );
        // A native-only change (no guard) in image row 140: the shadow
        // doesn't see it.
        let a = 0x1000 + 140 * 320 * 2;
        rd.mem[a..a + 2].copy_from_slice(&0x003Fu16.to_be_bytes());
        assert!(vi.scan_out_upscaled(&mut rdp, &rd), "a shadow holds it");
        vi.finish_pending(&rdp);
        let (px, w, _) = vi.picture();
        // Picture row R shows image row 2R.
        let out = |r: usize| (37 - 34 + 2 * r) * 2;
        assert_eq!(px[out(0) * w], 0xFF0000);
        assert_eq!(px[out(70) * w], 0xFF0000, "image row 140, from the shadow");
        assert_eq!(px[out(125) * w], 0x00FF00, "image row 250");
    }

    #[test]
    fn gamma_curve_endpoints() {
        assert_eq!(GAMMA[0], 0);
        assert_eq!(GAMMA[255], 255);
        assert!(GAMMA[64] > 120);
    }
}
