//! Reality Display Processor: the DPC command interface (0x0410_0000)
//! and the rasterizer.
//!
//! The interface fetches 64-bit command words from RDRAM (or the RSP's
//! DMEM when XBUS is set) between CURRENT and END, gathers them into
//! whole commands (a command may straddle two buffers), and hands each
//! one to [`Raster`], which holds every piece of drawing state and only
//! borrows RDRAM while it runs.

#[cfg(feature = "host-gpu")]
pub mod gpu;
#[cfg(not(feature = "host-gpu"))]
#[path = "gpu_stub.rs"]
pub mod gpu;
mod hires;
mod pixel;
mod raster;
mod state;
mod tex;
mod tmem;
pub(crate) mod pool;
mod walk;
mod worker;

#[cfg(test)]
mod tests;

use super::mem::{Rdram, intr};
use aruan_snap::{Reader, Result, Writer};

pub use pixel::{coverage16, z_compress, z_decompress};
pub use hires::{HiScan, HiStats, ScanJob, ScanSpec, Surface, View};
pub use raster::{Raster, Stats, command_name, command_words};
pub use state::{Combine, Image, Modes, Rgba, Scissor, Tile, cycle, fmt, size};

/// DPC_STATUS read bits.
pub mod status {
    pub const XBUS: u32 = 1 << 0;
    pub const FREEZE: u32 = 1 << 1;
    pub const FLUSH: u32 = 1 << 2;
    pub const START_GCLK: u32 = 1 << 3;
    pub const TMEM_BUSY: u32 = 1 << 4;
    pub const PIPE_BUSY: u32 = 1 << 5;
    pub const CMD_BUSY: u32 = 1 << 6;
    pub const CBUF_READY: u32 = 1 << 7;
    pub const DMA_BUSY: u32 = 1 << 8;
    pub const END_VALID: u32 = 1 << 9;
    pub const START_VALID: u32 = 1 << 10;
}

/// Who draws the upscaled shadows (`Rdp::set_renderer`). RDRAM is always
/// drawn by the software rasterizer (bit-exact; games read it back).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Renderer {
    /// The software shadow drawing (the reference).
    #[default]
    Software,
    /// The host GPU (`gpu`, wgpu): the shadows' cost barely grows with
    /// the scale.
    Gpu,
}

/// Longest command: shaded, textured, Z-buffered triangle.
const MAX_WORDS: usize = 22;
const TRACE_CAP: usize = 4096;

/// RDRAM as the rasterizer sees it (data bytes and the hidden bits).
pub struct Vram<'a> {
    pub mem: &'a mut [u8],
    pub hidden: &'a mut [u8],
}

/// Where a primitive's pixels land: RDRAM (`Vram`, colour and Z both in
/// it, addresses wrapping at 8 MiB), or an upscaled shadow (`hires`:
/// separate colour and Z buffers, geometry already scaled).
pub(crate) trait Target: Sized {
    /// Upscaled shadow drawing.
    const HI: bool;
    /// Byte addresses are masked with this.
    const MASK: u32;
    /// Colour image bytes and hidden bits.
    fn color(&mut self) -> (&mut [u8], &mut [u8]);
    /// Z image bytes and hidden bits.
    fn depth(&mut self) -> (&mut [u8], &mut [u8]);
    /// The four buffers as (pointer, length), to hand to band threads.
    fn parts(&mut self) -> [(usize, usize); 4];
    /// Rebuild from `parts`.
    ///
    /// # Safety
    /// The buffers must outlive the result, and its users must not
    /// write bytes another user reads or writes.
    unsafe fn from_parts(p: [(usize, usize); 4]) -> Self;
}

impl Target for Vram<'_> {
    const HI: bool = false;
    const MASK: u32 = 0x7F_FFFF;
    #[inline(always)]
    fn color(&mut self) -> (&mut [u8], &mut [u8]) {
        (&mut *self.mem, &mut *self.hidden)
    }
    #[inline(always)]
    fn depth(&mut self) -> (&mut [u8], &mut [u8]) {
        (&mut *self.mem, &mut *self.hidden)
    }
    fn parts(&mut self) -> [(usize, usize); 4] {
        let m = (self.mem.as_mut_ptr() as usize, self.mem.len());
        let h = (self.hidden.as_mut_ptr() as usize, self.hidden.len());
        [m, h, m, h]
    }
    unsafe fn from_parts(p: [(usize, usize); 4]) -> Self {
        // SAFETY: the caller's contract.
        unsafe {
            Vram {
                mem: std::slice::from_raw_parts_mut(p[0].0 as *mut u8, p[0].1),
                hidden: std::slice::from_raw_parts_mut(p[1].0 as *mut u8, p[1].1),
            }
        }
    }
}

impl Rdram {
    pub fn view(&mut self) -> Vram<'_> {
        Vram {
            mem: &mut self.mem,
            hidden: &mut self.hidden,
        }
    }
}

pub struct Rdp {
    pub start: u32,
    pub end: u32,
    pub current: u32,
    xbus: bool,
    freeze: bool,
    flush: bool,
    start_valid: bool,
    end_valid: bool,
    /// Commands ran since the last SYNC_FULL (pipe busy until then).
    busy: bool,
    pub clock: u32,
    pub bufbusy: u32,
    pub pipebusy: u32,
    pub tmem_ctr: u32,
    pending: [u64; MAX_WORDS],
    pending_len: usize,
    /// Owned through a raw pointer: the worker thread draws with it
    /// while commands are queued (see `worker`).
    raster: *mut Raster,
    worker: Option<worker::Worker>,
    batch: Vec<u64>,
    shadow: worker::Shadow,
    /// RDRAM the queued commands may write / read.
    foot: worker::Footprint,
    /// Batches known drawn (a cache of the worker's count).
    seen_done: u64,
    /// Command trace: when on, each executed command is logged.
    pub trace: bool,
    pub trace_log: Vec<String>,
    /// Wall-clock time spent executing commands (profiling, ns).
    pub busy_ns: u64,
    /// Time the emulation thread spent waiting for the worker (ns), and
    /// how often it had to.
    pub wait_ns: u64,
    pub waits: u64,
    /// Upscaled shadow rendering (off: None).
    hi: Option<Box<hires::Hi>>,
    /// RDRAM `[lo, hi)` holding shadowed pixels (lo > hi: none).
    hi_watch: (u32, u32),
    /// Host threads the core may keep busy (`threads::split`).
    threads: usize,
    /// Who draws the shadows, and the GPU while it is that.
    renderer: Renderer,
    gpu: Option<std::sync::Arc<gpu::Core>>,
}

impl Default for Rdp {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: the raster pointer is owned by `Rdp` (and lent to its worker
// thread, which `Rdp` joins before freeing it).
unsafe impl Send for Rdp {}

impl Drop for Rdp {
    fn drop(&mut self) {
        self.worker = None;
        // SAFETY: allocated in `new`, the worker is gone.
        drop(unsafe { Box::from_raw(self.raster) });
    }
}

impl Rdp {
    /// The rasterizer state (waits for queued commands first).
    pub fn raster(&self) -> &Raster {
        self.wait();
        // SAFETY: the worker is idle.
        unsafe { &*self.raster }
    }

    pub fn raster_mut(&mut self) -> &mut Raster {
        self.sync();
        // SAFETY: the worker is idle.
        unsafe { &mut *self.raster }
    }

    /// Rasterize on a worker thread drawing into `rdram` (true), or in
    /// line (false). Results are identical either way.
    ///
    /// The RDRAM buffers must outlive the worker: the owner turns it
    /// off (or drops the `Rdp`) before freeing them.
    pub fn set_threaded(&mut self, on: bool, rdram: &mut Rdram) {
        self.sync();
        self.worker = None;
        // SAFETY: the worker is stopped; the raster is ours.
        let raster = unsafe { &mut *self.raster };
        raster.pool = None;
        if on {
            // SAFETY: the owner keeps `rdram` alive and honours the
            // footprint (`guard_read` / `guard_write`) while it runs.
            self.worker = Some(unsafe {
                worker::Worker::start(self.raster, &mut rdram.mem, &mut rdram.hidden)
            });
        }
        // The shadows' drawing side follows (in line or on a thread),
        // and the band helpers with it.
        let n = self.upscale();
        self.set_upscale(n);
    }

    /// Host threads the core may keep busy, the emulation thread
    /// included (0: the default, `threads::default_threads`). The pools
    /// are rebuilt to match.
    pub fn set_threads(&mut self, n: usize, rdram: &mut Rdram) {
        self.threads = if n == 0 {
            super::threads::default_threads()
        } else {
            n
        };
        let on = self.threaded();
        self.set_threaded(on, rdram);
    }

    /// The thread budget (`set_threads`).
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Draw every colour image a second time at `n` times the native
    /// size (1 = off, 2..=8). The native picture in RDRAM is unchanged;
    /// the VI scans the shadows out (`hi_view`). Shadows start over from
    /// the native pixels.
    pub fn set_upscale(&mut self, n: u32) {
        let n = n.clamp(1, 8);
        self.sync();
        self.hi = None;
        self.hi_watch = (u32::MAX, 0);
        let mut split = super::threads::split(self.threads, n);
        let gpu = if n > 1 { self.gpu.clone() } else { None };
        if gpu.is_some() {
            // The shadows are drawn on the GPU: the native bands keep the
            // 1x share; the drawing side's helpers only scan out.
            split.native_helpers = super::threads::split(self.threads, 1).native_helpers;
        }
        // SAFETY: synced: the worker is idle.
        let raster = unsafe { &mut *self.raster };
        raster.pool = (self.worker.is_some() && split.native_helpers > 0)
            .then(|| std::sync::Arc::new(pool::Pool::new(split.native_helpers)));
        if n > 1 {
            let threaded = self.worker.is_some();
            let r: &Raster = raster;
            self.hi = Some(Box::new(hires::Hi::new(
                r,
                n,
                threaded,
                split.hires_helpers,
                gpu,
            )));
        }
    }

    /// Draw the upscaled shadows on the host GPU or in software. Err
    /// (and the software renderer stays) when there is no usable GPU
    /// (`N64_GPU=off` simulates that). A device error later switches
    /// back to software by itself. The shadows start over from the
    /// native pixels.
    pub fn set_renderer(&mut self, r: Renderer) -> std::result::Result<(), String> {
        match r {
            Renderer::Software => {
                self.renderer = Renderer::Software;
                self.gpu = None;
            }
            Renderer::Gpu => {
                let core = gpu::open()?;
                self.renderer = Renderer::Gpu;
                self.gpu = Some(core);
            }
        }
        let n = self.upscale();
        self.set_upscale(n);
        Ok(())
    }

    /// The renderer in use for the shadows.
    pub fn renderer(&self) -> Renderer {
        self.renderer
    }

    /// The GPU adapter's name while the GPU renderer is on.
    pub fn gpu_adapter(&self) -> Option<String> {
        self.gpu.as_ref().map(|c| gpu::adapter_name(c))
    }

    /// After a GPU device error: back to the software renderer.
    fn check_gpu(&mut self) {
        if self.hi.as_ref().is_some_and(|h| h.failed()) {
            self.renderer = Renderer::Software;
            self.gpu = None;
            let n = self.upscale();
            self.set_upscale(n);
        }
    }

    /// Time the upscaled drawing has taken on its thread (ns).
    pub fn hi_busy_ns(&self) -> u64 {
        self.hi.as_ref().map_or(0, |h| h.busy_ns())
    }

    /// Shadow diagnostics (zero when not upscaling).
    pub fn hi_stats(&self) -> hires::HiStats {
        self.hi.as_ref().map_or_else(Default::default, |h| h.stats)
    }

    /// The upscale factor (1 = off).
    pub fn upscale(&self) -> u32 {
        self.hi.as_ref().map_or(1, |h| h.n)
    }

    /// The shadow holding a picture at `origin` (`width` pixels per row,
    /// `rows` rows, 32- or 16-bit), current: stale rows re-seeded from
    /// RDRAM and its drawing finished. None: no such shadow (or off).
    pub fn hi_view(
        &mut self,
        origin: u32,
        width: u32,
        bpp32: bool,
        rows: u32,
        rdram: &Rdram,
    ) -> Option<View> {
        let mut hi = self.hi.take()?;
        let v = {
            let mut fetch = |lo: u32, hi: u32| {
                if hi > lo {
                    self.guard_read(lo, hi - lo);
                }
                hires::Native {
                    mem: &rdram.mem,
                    hidden: &rdram.hidden,
                }
            };
            hi.view(origin, width, bpp32, rows, &mut fetch)
        };
        self.hi_watch = hi.watch();
        self.hi = Some(hi);
        v
    }

    /// `hi_view` without waiting: `job` runs on the shadow in queue
    /// order on the drawing side; returns what to `hi_wait` for (None:
    /// no shadow holds the picture, job dropped).
    pub fn hi_queue_view(
        &mut self,
        origin: u32,
        width: u32,
        bpp32: bool,
        rows: u32,
        rdram: &Rdram,
        job: ScanJob,
    ) -> Option<u64> {
        self.check_gpu();
        let mut hi = self.hi.take()?;
        let v = {
            let mut fetch = |lo: u32, hi: u32| {
                if hi > lo {
                    self.guard_read(lo, hi - lo);
                }
                hires::Native {
                    mem: &rdram.mem,
                    hidden: &rdram.hidden,
                }
            };
            hi.queue_view(origin, width, bpp32, rows, &mut fetch, job)
        };
        self.hi_watch = hi.watch();
        self.hi = Some(hi);
        v
    }

    /// Block until the job queued by `hi_queue_view` (returning `seq`)
    /// has run.
    pub fn hi_wait(&self, seq: u64) {
        if let Some(h) = self.hi.as_ref() {
            h.wait_for(seq);
        }
    }

    /// Before command `cmd` goes to the native rasterizer: the shadows'
    /// bookkeeping (seeds read RDRAM as it is before the command).
    fn hi_prepare(&mut self, cmd: &[u64], rdram: &Rdram) {
        let Some(mut hi) = self.hi.take() else {
            return;
        };
        {
            let mut fetch = |lo: u32, hi: u32| {
                if hi > lo {
                    self.guard_read(lo, hi - lo);
                }
                hires::Native {
                    mem: &rdram.mem,
                    hidden: &rdram.hidden,
                }
            };
            hi.prepare(cmd, &mut fetch);
        }
        let id = (cmd[0] >> 56) as u8 & 0x3F;
        if matches!(id, 0x08..=0x0F | 0x24 | 0x25 | 0x36) {
            self.hi_watch = hi.watch();
        }
        self.hi = Some(hi);
    }

    /// Another unit wrote shadowed pixels.
    #[cold]
    #[inline(never)]
    fn hi_wrote(&mut self, addr: u32, len: u32) {
        if let Some(h) = self.hi.as_mut() {
            h.wrote(addr, addr.saturating_add(len));
        }
    }

    /// `[lo, hi)` where other units' RDRAM stores must go through
    /// `guard_write`: the footprint, and the shadowed pixels.
    pub fn write_guard(&self) -> (u32, u32) {
        let (lo, hi) = (self.foot.lo, self.foot.hi);
        let (wl, wh) = self.hi_watch;
        let (lo, hi) = (lo.min(wl), hi.max(wh));
        if lo < hi { (lo & !7, (hi + 7) & !7) } else { (0, 0) }
    }

    pub fn threaded(&self) -> bool {
        self.worker.is_some()
    }

    /// Block until queued commands are drawn (no state changes).
    pub fn wait(&self) {
        if let Some(w) = &self.worker {
            w.wait();
        }
    }

    /// Wait for the worker, take its counter increments and clear the
    /// footprint.
    pub fn sync(&mut self) {
        let Some(w) = &self.worker else {
            return;
        };
        if !w.idle() {
            let t0 = std::time::Instant::now();
            w.wait();
            self.wait_ns += t0.elapsed().as_nanos() as u64;
            self.waits += 1;
        }
        let o = w.owed();
        use std::sync::atomic::Ordering::Relaxed;
        let clock = o.clock.swap(0, Relaxed);
        let tmem = o.tmem.swap(0, Relaxed);
        self.busy_ns += o.busy_ns.swap(0, Relaxed);
        self.clock = self.clock.wrapping_add(clock);
        self.pipebusy = self.pipebusy.wrapping_add(clock);
        self.tmem_ctr = self.tmem_ctr.wrapping_add(tmem);
        self.foot.clear();
        self.seen_done = w.sent;
    }

    /// Drop the footprint if the worker happens to be done already.
    pub fn poll(&mut self) {
        if self.foot.hi != 0 && self.worker.as_ref().is_some_and(|w| w.idle()) {
            self.sync();
        }
    }

    /// Another unit is about to read `len` RDRAM bytes at `addr`.
    #[inline(always)]
    pub fn guard_read(&mut self, addr: u32, len: u32) {
        if addr < self.foot.hi && addr + len > self.foot.lo {
            self.guard_slow(addr, len, false);
        }
    }

    /// Another unit is about to write `len` RDRAM bytes at `addr`.
    #[inline(always)]
    pub fn guard_write(&mut self, addr: u32, len: u32) {
        if addr < self.foot.hi && addr + len > self.foot.lo {
            self.guard_slow(addr, len, true);
        }
        if addr < self.hi_watch.1 && addr + len > self.hi_watch.0 {
            self.hi_wrote(addr, len);
        }
    }

    /// RDRAM `[lo, hi)` queued commands may still touch (lo > hi: none):
    /// accesses there must go through `guard_read` / `guard_write`.
    pub fn footprint(&self) -> (u32, u32) {
        (self.foot.lo, self.foot.hi)
    }

    /// Granularity of `page_busy`, bytes.
    pub const FOOTPRINT_PAGE: u32 = 1 << 9;

    /// Queued commands may still draw into the `FOOTPRINT_PAGE`-byte
    /// page holding `addr`: loads and stores there must go through
    /// `guard_read` / `guard_write`. A finer test than `footprint()`
    /// (whose range can span pages nothing touches, like the gap
    /// between colour and Z images). Stores must also respect the
    /// upscaler's range (`write_guard`).
    #[inline]
    pub fn page_busy(&self, addr: u32) -> bool {
        self.foot.page_pending(addr & 0x7F_FFFF, self.seen_done)
    }

    /// The first byte of `[lo, hi)` queued commands may still draw over
    /// (u32::MAX: none) — what a reader can take without waiting.
    pub fn current_before(&mut self, lo: u32, hi: u32) -> u32 {
        if let Some(w) = &self.worker {
            self.seen_done = w.done();
        }
        self.foot
            .first_pending(lo, hi, self.seen_done)
            .unwrap_or(u32::MAX)
    }

    /// Wait for the last queued batch that may write (or, for a write,
    /// also read) those bytes; later batches keep running.
    #[cold]
    #[inline(never)]
    fn guard_slow(&mut self, addr: u32, len: u32, write: bool) {
        let _ = write;
        let need = self.foot.needs(addr, len);
        if need <= self.seen_done {
            return;
        }
        let Some(w) = self.worker.as_mut() else {
            return;
        };
        self.seen_done = w.done();
        if need <= self.seen_done {
            return;
        }
        if need > w.sent {
            // The batch still being gathered (a command fetch from
            // memory a queued command draws over): send it first.
            let b = std::mem::take(&mut self.batch);
            w.send(b);
        }
        let t0 = std::time::Instant::now();
        w.wait_for(need);
        self.wait_ns += t0.elapsed().as_nanos() as u64;
        self.waits += 1;
        self.seen_done = w.done();
    }

    pub fn new() -> Self {
        Rdp {
            start: 0,
            end: 0,
            current: 0,
            xbus: false,
            freeze: false,
            flush: false,
            start_valid: false,
            end_valid: false,
            busy: false,
            clock: 0,
            bufbusy: 0,
            pipebusy: 0,
            tmem_ctr: 0,
            pending: [0; MAX_WORDS],
            pending_len: 0,
            raster: Box::into_raw(Box::new(Raster::new())),
            worker: None,
            batch: Vec::new(),
            shadow: worker::Shadow::default(),
            foot: worker::Footprint::new(),
            seen_done: 0,
            trace: false,
            trace_log: Vec::new(),
            busy_ns: 0,
            wait_ns: 0,
            waits: 0,
            hi: None,
            hi_watch: (u32::MAX, 0),
            threads: crate::n64::threads::default_threads(),
            renderer: Renderer::Software,
            gpu: None,
        }
    }

    pub fn status(&self) -> u32 {
        let mut s = status::CBUF_READY;
        if self.xbus {
            s |= status::XBUS;
        }
        if self.freeze {
            s |= status::FREEZE;
        }
        if self.flush {
            s |= status::FLUSH;
        }
        if self.busy {
            s |= status::START_GCLK | status::PIPE_BUSY;
        }
        if self.end_valid {
            s |= status::END_VALID | status::CMD_BUSY;
        }
        if self.start_valid {
            s |= status::START_VALID;
        }
        s
    }

    /// DPC register `reg` (0 = START .. 7 = TMEM_BIST).
    pub fn read_reg(&mut self, reg: u32) -> u32 {
        if reg & 7 >= 4 {
            self.sync();
        }
        match reg & 7 {
            0 => self.start,
            1 => self.end,
            2 => self.current,
            3 => self.status(),
            4 => self.clock & 0xFF_FFFF,
            5 => self.bufbusy & 0xFF_FFFF,
            6 => self.pipebusy & 0xFF_FFFF,
            _ => self.tmem_ctr & 0xFF_FFFF,
        }
    }

    /// Write DPC register `reg`. Writing END runs the new commands
    /// (fetched from RDRAM, or from `dmem` when XBUS is set); a
    /// SYNC_FULL raises `mem::intr::DP` in `mi_intr`.
    pub fn write_reg(
        &mut self,
        reg: u32,
        value: u32,
        rdram: &mut Rdram,
        dmem: &[u8; 4096],
        mi_intr: &mut u32,
    ) {
        match reg & 7 {
            0 => {
                if !self.start_valid {
                    self.start = value & 0xFF_FFF8;
                    self.start_valid = true;
                }
            }
            1 => {
                self.end = value & 0xFF_FFF8;
                if self.start_valid {
                    self.current = self.start;
                    self.start_valid = false;
                }
                self.end_valid = true;
                if !self.freeze {
                    self.run(rdram, dmem, mi_intr);
                }
            }
            3 => {
                if value & 0x3C0 != 0 {
                    self.sync();
                }
                let pair = |clear: u32, set: u32, v: &mut bool| {
                    if value & clear != 0 {
                        *v = false;
                    }
                    if value & set != 0 {
                        *v = true;
                    }
                };
                pair(1 << 0, 1 << 1, &mut self.xbus);
                let was_frozen = self.freeze;
                pair(1 << 2, 1 << 3, &mut self.freeze);
                pair(1 << 4, 1 << 5, &mut self.flush);
                if value & (1 << 6) != 0 {
                    self.tmem_ctr = 0;
                }
                if value & (1 << 7) != 0 {
                    self.pipebusy = 0;
                }
                if value & (1 << 8) != 0 {
                    self.bufbusy = 0;
                }
                if value & (1 << 9) != 0 {
                    self.clock = 0;
                }
                if was_frozen && !self.freeze && self.end_valid {
                    self.run(rdram, dmem, mi_intr);
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn fetch(&mut self, addr: u32, rdram: &Rdram, dmem: &[u8; 4096]) -> u64 {
        if !self.xbus {
            self.guard_read(addr & 0x7F_FFF8, 8);
        }
        if self.xbus {
            let a = (addr & 0xFF8) as usize;
            u64::from_be_bytes(dmem[a..a + 8].try_into().unwrap())
        } else {
            let a = (addr & 0x7F_FFF8) as usize;
            u64::from_be_bytes(rdram.mem[a..a + 8].try_into().unwrap())
        }
    }

    /// Process the words from CURRENT to END.
    fn run(&mut self, rdram: &mut Rdram, dmem: &[u8; 4096], mi_intr: &mut u32) {
        if self.worker.is_some() {
            self.run_inner(rdram, dmem, mi_intr);
            return;
        }
        let t0 = std::time::Instant::now();
        self.run_inner(rdram, dmem, mi_intr);
        self.busy_ns += t0.elapsed().as_nanos() as u64;
    }

    fn run_inner(&mut self, rdram: &mut Rdram, dmem: &[u8; 4096], mi_intr: &mut u32) {
        if let Some(w) = &self.worker
            && self.batch.capacity() == 0
        {
            self.batch = w.buffer();
        }
        while self.current < self.end {
            let word = self.fetch(self.current, rdram, dmem);
            self.current += 8;
            self.pending[self.pending_len] = word;
            self.pending_len += 1;
            let id = (self.pending[0] >> 56) as u8 & 0x3F;
            if self.pending_len < command_words(id) {
                continue;
            }
            let n = self.pending_len;
            self.pending_len = 0;
            self.busy = true;
            if self.trace {
                self.log_command(n);
            }
            let cmd = self.pending;
            self.bufbusy = self.bufbusy.wrapping_add(n as u32);
            if self.hi.is_some() {
                self.hi_prepare(&cmd[..n], rdram);
            }
            // Where this command's words start in the batch.
            let mut start = self.batch.len();
            if let Some(w) = &self.worker {
                // This command goes out with the next batch sent.
                let seq = w.sent + 1;
                self.foot.done = self.seen_done;
                match self.shadow.note(&cmd[..n], seq, &mut self.foot) {
                    Some((lo, hi)) => {
                        // The worker gets the bytes as they are now; only
                        // queued drawing into them must land first.
                        if hi > lo {
                            let end = (lo + (hi - lo).min(0x80_0000)) as u32;
                            let lo = lo as u32;
                            if end <= 0x80_0000 {
                                self.guard_read(lo, end - lo);
                            } else {
                                self.guard_read(lo, 0x80_0000 - lo);
                                self.guard_read(0, end - 0x80_0000);
                            }
                        }
                        start = self.batch.len();
                        worker::pack_load(&mut self.batch, cmd[0], &rdram.mem, lo, hi.max(lo));
                    }
                    None => self.batch.extend_from_slice(&cmd[..n]),
                }
                if let Some(h) = self.hi.as_mut() {
                    h.emit(&cmd[..n], &self.batch[start..], None);
                }
            } else {
                // SAFETY: no worker: the raster is ours.
                let raster = unsafe { &mut *self.raster };
                raster.execute(&cmd[..n], &mut rdram.view());
                let work = raster.work;
                self.clock = self.clock.wrapping_add(work);
                self.pipebusy = self.pipebusy.wrapping_add(work);
                if id == 0x30 || id == 0x33 || id == 0x34 {
                    self.tmem_ctr = self.tmem_ctr.wrapping_add(work);
                }
                if let Some(h) = self.hi.as_mut() {
                    let all = tmem::Texels {
                        mem: &rdram.mem,
                        base: 0,
                    };
                    h.emit(&cmd[..n], &[], Some(&all));
                }
            }
            if id == 0x29 {
                self.busy = false;
                *mi_intr |= intr::DP;
            }
        }
        self.end_valid = false;
        if let Some(w) = self.worker.as_mut()
            && !self.batch.is_empty()
        {
            let b = std::mem::replace(&mut self.batch, w.buffer());
            w.send(b);
        }
        if let Some(h) = self.hi.as_mut() {
            h.flush();
        }
    }

    fn log_command(&mut self, n: usize) {
        if self.trace_log.len() >= TRACE_CAP {
            self.trace_log.drain(..TRACE_CAP / 2);
        }
        let id = (self.pending[0] >> 56) as u8 & 0x3F;
        let words: Vec<String> = self.pending[..n]
            .iter()
            .map(|w| format!("{w:016X}"))
            .collect();
        let at = self.current.wrapping_sub(8 * n as u32);
        self.trace_log.push(format!(
            "{at:06X} {:<18} {}",
            command_name(id),
            words.join(" ")
        ));
    }

    /// Human-readable state summary for debug dumps.
    pub fn debug_report(&self) -> String {
        use std::fmt::Write as _;
        let r = self.raster();
        let m = &r.modes;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "DPC start {:06X} end {:06X} current {:06X} status {:03X} clock {}",
            self.start,
            self.end,
            self.current,
            self.status(),
            self.clock
        );
        let _ = writeln!(
            s,
            "stats: {} cmds, {} tris, {} rects, {} pixels",
            r.stats.commands, r.stats.triangles, r.stats.rects, r.stats.pixels
        );
        let ci = &r.color_image;
        let _ = writeln!(
            s,
            "color image {:06X} fmt {} size {} width {}; z image {:06X}",
            ci.addr, ci.fmt, ci.size, ci.width, r.z_image
        );
        let ti = &r.tex_image;
        let _ = writeln!(
            s,
            "texture image {:06X} fmt {} size {} width {}",
            ti.addr, ti.fmt, ti.size, ti.width
        );
        let sc = &r.scissor;
        let _ = writeln!(
            s,
            "scissor ({}, {})-({}, {}) field {} odd {}",
            sc.xh as f32 / 4.0,
            sc.yh as f32 / 4.0,
            sc.xl as f32 / 4.0,
            sc.yl as f32 / 4.0,
            sc.field,
            sc.odd
        );
        let _ = writeln!(
            s,
            "other modes {:014X} cycle {} persp {} lod {} tlut {}/{} bilinear {} z cmp/upd {}/{} mode {} aa {} cvg_dest {} force_bl {} alpha_cmp {}",
            m.raw,
            m.cycle,
            m.persp,
            m.lod,
            m.tlut,
            m.tlut_ia,
            m.bilinear,
            m.z_compare,
            m.z_update,
            m.z_mode,
            m.aa,
            m.cvg_dest,
            m.force_blend,
            m.alpha_compare
        );
        let _ = writeln!(
            s,
            "blender {:?} combine {:014X} {:?}",
            m.blend, r.combine.raw, r.combine.c
        );
        let _ = writeln!(
            s,
            "prim {:08X} env {:08X} blend {:08X} fog {:08X} fill {:08X} prim z {:04X}/{:04X}",
            r.prim.to_word(),
            r.env.to_word(),
            r.blend.to_word(),
            r.fog.to_word(),
            r.fill,
            r.prim_z,
            r.prim_dz
        );
        for (i, t) in r.tiles.iter().enumerate() {
            let _ = writeln!(
                s,
                "tile {i}: fmt {} size {} line {} tmem {:03X} pal {} s({}..{} mask {} shift {} c{} m{}) t({}..{} mask {} shift {} c{} m{})",
                t.fmt,
                t.size,
                t.line,
                t.tmem,
                t.palette,
                t.sl,
                t.sh,
                t.mask_s,
                t.shift_s,
                t.cs as u8,
                t.ms as u8,
                t.tl,
                t.th,
                t.mask_t,
                t.shift_t,
                t.ct as u8,
                t.mt as u8
            );
        }
        s
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32(self.start);
        w.u32(self.end);
        w.u32(self.current);
        for b in [
            self.xbus,
            self.freeze,
            self.flush,
            self.start_valid,
            self.end_valid,
            self.busy,
        ] {
            w.bool(b);
        }
        let r = self.raster();
        let (clock, tmem) = match &self.worker {
            Some(wk) => {
                use std::sync::atomic::Ordering::Relaxed;
                (wk.owed().clock.load(Relaxed), wk.owed().tmem.load(Relaxed))
            }
            None => (0, 0),
        };
        w.u32(self.clock.wrapping_add(clock));
        w.u32(self.bufbusy);
        w.u32(self.pipebusy.wrapping_add(clock));
        w.u32(self.tmem_ctr.wrapping_add(tmem));
        w.u32(self.pending_len as u32);
        for &p in &self.pending {
            w.u64(p);
        }
        w.bytes(&r.tmem.bytes[..]);
        for t in &r.tiles {
            w.u8(t.fmt);
            w.u8(t.size);
            w.u16(t.line);
            w.u16(t.tmem);
            w.u8(t.palette);
            w.bool(t.ct);
            w.bool(t.mt);
            w.u8(t.mask_t);
            w.u8(t.shift_t);
            w.bool(t.cs);
            w.bool(t.ms);
            w.u8(t.mask_s);
            w.u8(t.shift_s);
            w.u16(t.sl);
            w.u16(t.tl);
            w.u16(t.sh);
            w.u16(t.th);
        }
        w.u64(r.modes.raw);
        w.u64(r.combine.raw);
        for c in [r.prim, r.env, r.blend, r.fog] {
            w.u32(c.to_word());
        }
        w.u32(r.fill);
        w.i32(r.prim_lod_frac);
        w.i32(r.prim_min_level);
        w.u16(r.prim_z);
        w.u16(r.prim_dz);
        w.i32s(&r.key.width);
        w.i32s(&r.key.center);
        w.i32s(&r.key.scale);
        w.i32s(&r.k);
        for img in [r.tex_image, r.color_image] {
            w.u8(img.fmt);
            w.u8(img.size);
            w.u32(img.width);
            w.u32(img.addr);
        }
        w.u32(r.z_image);
        let sc = &r.scissor;
        w.i32(sc.xh);
        w.i32(sc.yh);
        w.i32(sc.xl);
        w.i32(sc.yl);
        w.bool(sc.field);
        w.bool(sc.odd);
        w.u32(r.rng);
    }

    pub fn load(&mut self, rd: &mut Reader) -> Result<()> {
        self.sync();
        self.start = rd.u32()?;
        self.end = rd.u32()?;
        self.current = rd.u32()?;
        self.xbus = rd.bool()?;
        self.freeze = rd.bool()?;
        self.flush = rd.bool()?;
        self.start_valid = rd.bool()?;
        self.end_valid = rd.bool()?;
        self.busy = rd.bool()?;
        self.clock = rd.u32()?;
        self.bufbusy = rd.u32()?;
        self.pipebusy = rd.u32()?;
        self.tmem_ctr = rd.u32()?;
        let n = rd.u32()? as usize;
        if n > MAX_WORDS {
            return Err("bad RDP pending command length".into());
        }
        self.pending_len = n;
        for p in self.pending.iter_mut() {
            *p = rd.u64()?;
        }
        // SAFETY: synced above, the worker is idle.
        let r = unsafe { &mut *self.raster };
        rd.bytes_into(&mut r.tmem.bytes[..])?;
        for t in r.tiles.iter_mut() {
            t.fmt = rd.u8()?;
            t.size = rd.u8()?;
            t.line = rd.u16()?;
            t.tmem = rd.u16()?;
            t.palette = rd.u8()?;
            t.ct = rd.bool()?;
            t.mt = rd.bool()?;
            t.mask_t = rd.u8()?;
            t.shift_t = rd.u8()?;
            t.cs = rd.bool()?;
            t.ms = rd.bool()?;
            t.mask_s = rd.u8()?;
            t.shift_s = rd.u8()?;
            t.sl = rd.u16()?;
            t.tl = rd.u16()?;
            t.sh = rd.u16()?;
            t.th = rd.u16()?;
        }
        r.modes = Modes::decode(rd.u64()?);
        r.combine = Combine::decode(rd.u64()?);
        r.prim = Rgba::from_word(rd.u32()?);
        r.env = Rgba::from_word(rd.u32()?);
        r.blend = Rgba::from_word(rd.u32()?);
        r.fog = Rgba::from_word(rd.u32()?);
        r.fill = rd.u32()?;
        r.prim_lod_frac = rd.i32()?;
        r.prim_min_level = rd.i32()?;
        r.prim_z = rd.u16()?;
        r.prim_dz = rd.u16()?;
        let three = |rd: &mut Reader| -> Result<[i32; 3]> {
            rd.i32s()?
                .try_into()
                .map_err(|_| "bad RDP key state".to_string())
        };
        r.key.width = three(rd)?;
        r.key.center = three(rd)?;
        r.key.scale = three(rd)?;
        r.k = rd
            .i32s()?
            .try_into()
            .map_err(|_| "bad RDP convert state".to_string())?;
        for img in [&mut r.tex_image, &mut r.color_image] {
            img.fmt = rd.u8()?;
            img.size = rd.u8()?;
            img.width = rd.u32()?;
            img.addr = rd.u32()?;
        }
        r.z_image = rd.u32()?;
        r.scissor.xh = rd.i32()?;
        r.scissor.yh = rd.i32()?;
        r.scissor.xl = rd.i32()?;
        r.scissor.yl = rd.i32()?;
        r.scissor.field = rd.bool()?;
        r.scissor.odd = rd.bool()?;
        r.rng = rd.u32()?;
        // Shadows are not saved: start them over from the loaded state.
        let n = self.upscale();
        if n > 1 {
            self.set_upscale(n);
        }
        Ok(())
    }
}

/// Helpers for the video interface: the RDP's pixel formats.
pub mod fb {
    use super::Rdram;

    /// 16-bit pixel at `addr` and its 3-bit coverage (alpha bit + the
    /// two hidden bits; 7 = full).
    #[inline]
    pub fn pixel16(rd: &Rdram, addr: u32) -> (u16, u8) {
        let a = (addr & 0x7F_FFFE) as usize;
        let v = u16::from_be_bytes([rd.mem[a], rd.mem[a + 1]]);
        (v, super::coverage16(v, rd.hidden[a >> 1]))
    }

    /// 32-bit pixel at `addr` and its 3-bit coverage (alpha bits 7:5).
    #[inline]
    pub fn pixel32(rd: &Rdram, addr: u32) -> (u32, u8) {
        let a = (addr & 0x7F_FFFC) as usize;
        let v = u32::from_be_bytes([rd.mem[a], rd.mem[a + 1], rd.mem[a + 2], rd.mem[a + 3]]);
        (v, (v as u8) >> 5)
    }
}
