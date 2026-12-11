//! Internal resolution scaling. At scale k every render target is drawn
//! into a "surface" beside memory holding k x k pixels per pixel of the
//! buffer, in the buffer's own format and layout (a tiled 256 x 128
//! buffer becomes a tiled 256k x 128k one). Memory keeps the native
//! picture; the two are kept coherent:
//!
//! - Drawing goes to the surface only and marks the drawn pixels dirty.
//!   They are averaged down into memory (`resolve`) before anything else
//!   reads or writes that memory through the GPU (display transfer,
//!   texture copy, memory fill, DMA, a texture fetch) and at the end of
//!   every frame, so savestates and the CPU see a native picture.
//! - Writes from elsewhere (CPU, DMA, fills) are found by comparing
//!   memory with a copy taken at the last synchronisation (`snap`): the
//!   changed pixels are copied into the surface (k x k each) before it
//!   is used again.
//! - Display transfers and texture copies whose source is (a whole row
//!   band of) a surface are done again at k x on the surfaces, so a frame
//!   reaches the LCD and render-to-texture results reach later draws in
//!   high resolution. Textures matching a surface (same address, width,
//!   pixel size, a single level) are sampled from it.

use super::fb::{ColorFmt, DepthFmt, MemRaw, tiled_index};
use super::pool::Pool;
use super::texture::{Decoded, Level, TexFmt, TexKey, decode_image_on};
use std::sync::Arc;

/// Highest internal scale.
pub const MAX_SCALE: u32 = 8;

/// Surfaces not used for this many frames are dropped.
const KEEP_FRAMES: u64 = 120;

/// Most surfaces kept (the least recently used beyond it are dropped).
const MAX_SURFACES: usize = 32;

/// Native pixels per parallel task.
const TASK_PX: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// 8x8 tiles in Morton order, tiles row by row.
    Tiled,
    /// 8x8 tiles grouped into 32x32 blocks.
    Block32,
    /// Plain rows.
    Linear,
}

impl Layout {
    /// Rows that form one contiguous band of memory.
    pub fn band_rows(self) -> u32 {
        match self {
            Layout::Tiled => 8,
            Layout::Block32 => 32,
            Layout::Linear => 1,
        }
    }

    /// Smallest width the layout allows.
    fn width_unit(self) -> u32 {
        match self {
            Layout::Tiled => 8,
            Layout::Block32 => 32,
            Layout::Linear => 1,
        }
    }
}

/// What the bytes of a surface are; decides how they are averaged down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Color(ColorFmt),
    /// Depth / stencil: a sample is taken, never an average.
    Depth(DepthFmt),
}

impl Kind {
    pub fn bpp(self) -> usize {
        match self {
            Kind::Color(f) => f.bytes(),
            Kind::Depth(f) => f.bytes(),
        }
    }
}

/// A buffer in memory: address, width (pixels per row), rows, layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub addr: u32,
    pub w: u32,
    pub h: u32,
    pub layout: Layout,
    pub kind: Kind,
}

impl Key {
    pub fn bpp(&self) -> usize {
        self.kind.bpp()
    }
    /// Bytes in memory.
    pub fn len(&self) -> usize {
        (self.w * self.h) as usize * self.bpp()
    }
    pub fn end(&self) -> u32 {
        self.addr.saturating_add(self.len() as u32)
    }
    fn overlaps(&self, start: u32, end: u32) -> bool {
        self.addr < end && start < self.end()
    }
    /// Bytes of one memory band (`Layout::band_rows` rows).
    fn band_bytes(&self) -> usize {
        (self.w * self.layout.band_rows()) as usize * self.bpp()
    }
    fn valid(&self) -> bool {
        self.w > 0
            && self.h > 0
            && self.w % self.layout.width_unit() == 0
            && self.h % self.layout.band_rows() == 0
    }
}

/// Pixel index of `(x, row)` in a `w`-wide buffer.
#[inline(always)]
pub fn index(layout: Layout, x: u32, row: u32, w: u32) -> usize {
    match layout {
        Layout::Tiled => tiled_index(x, row, w, false) as usize,
        Layout::Block32 => tiled_index(x, row, w, true) as usize,
        Layout::Linear => (row * w + x) as usize,
    }
}

#[inline(always)]
fn morton_x(m: u32) -> u32 {
    (m & 1) | (m >> 1 & 2) | (m >> 2 & 4)
}

#[inline(always)]
fn morton_y(m: u32) -> u32 {
    (m >> 1 & 1) | (m >> 2 & 2) | (m >> 3 & 4)
}

/// `(x, row)` of pixel index `i` (the inverse of `index`).
#[inline(always)]
pub fn coords(layout: Layout, i: u32, w: u32) -> (u32, u32) {
    match layout {
        Layout::Linear => (i % w, i / w),
        Layout::Tiled => {
            let (tile, m) = (i / 64, i % 64);
            let tw = w / 8;
            ((tile % tw) * 8 + morton_x(m), (tile / tw) * 8 + morton_y(m))
        }
        Layout::Block32 => {
            let (block, t, m) = (i / 1024, (i / 64) % 16, i % 64);
            let bw = w / 32;
            (
                (block % bw) * 32 + morton_x(t) * 8 + morton_x(m),
                (block / bw) * 32 + morton_y(t) * 8 + morton_y(m),
            )
        }
    }
}

struct Surf {
    key: Key,
    k: u32,
    /// The k x scaled buffer (same layout and format).
    hi: Vec<u8>,
    /// Memory as it was when surface and memory last agreed.
    snap: Vec<u8>,
    /// Native pixel indices drawn in `hi` but not yet in memory.
    dirty: Option<(u32, u32)>,
    /// Changes with every write to `hi`.
    gene: u64,
    /// `hi` decoded as a texture, for `gene`.
    tex: Option<(u64, TexFmt, Arc<Decoded>)>,
    used: u64,
}

/// Counters (cumulative).
#[derive(Clone, Copy, Debug, Default)]
pub struct HiStats {
    /// Surfaces created (seeded from memory).
    pub created: u64,
    /// Pixels copied up from memory because something else wrote them.
    pub reseeded_px: u64,
    /// Pixels averaged down into memory.
    pub resolved_px: u64,
    /// Display transfers / texture copies done at the internal scale.
    pub hi_transfers: u64,
    /// ... and those whose source had no surface (native only).
    pub native_transfers: u64,
    /// Texture fetches served from a surface.
    pub hi_textures: u64,
    /// Fills applied to whole surfaces directly.
    pub hi_fills: u64,
}

#[derive(Clone, Copy)]
struct Ptr(*mut u8);
// SAFETY: tasks write disjoint bytes through it (see each use).
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

/// The surfaces and the scale.
pub struct Hires {
    scale: u32,
    surfs: Vec<Surf>,
    frame: u64,
    pub stats: HiStats,
}

impl Default for Hires {
    fn default() -> Self {
        Hires {
            scale: 1,
            surfs: Vec::new(),
            frame: 0,
            stats: HiStats::default(),
        }
    }
}

/// Runs `f(start, end)` over `0..n` in chunks on the pool.
fn par(pool: &Pool, n: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let tasks = n.div_ceil(TASK_PX);
    pool.run(tasks, &|t| {
        let s = t * TASK_PX;
        f(s, (s + TASK_PX).min(n));
    });
}

/// Writes native pixel `i` (bytes `px`) as its k x k block.
#[inline(always)]
fn spread(key: &Key, k: u32, hi: *mut u8, i: u32, px: &[u8]) {
    let bpp = key.bpp();
    let (x, row) = coords(key.layout, i, key.w);
    let hw = key.w * k;
    for dy in 0..k {
        for dx in 0..k {
            let o = index(key.layout, x * k + dx, row * k + dy, hw) * bpp;
            // SAFETY: inside `hi` (scaled coordinates of a pixel of the
            // buffer); every native pixel owns its block.
            unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), hi.add(o), bpp) };
        }
    }
}

/// Native pixel `i` from its k x k block: colours averaged, depth /
/// stencil sampled near the centre.
#[inline(always)]
fn gather(key: &Key, k: u32, hi: &[u8], i: u32, out: &mut [u8]) {
    let bpp = key.bpp();
    let (x, row) = coords(key.layout, i, key.w);
    let hw = key.w * k;
    match key.kind {
        Kind::Color(f) => {
            let mut acc = [0u32; 4];
            for dy in 0..k {
                for dx in 0..k {
                    let o = index(key.layout, x * k + dx, row * k + dy, hw) * bpp;
                    let c = f.decode(&hi[o..]);
                    for c2 in 0..4 {
                        acc[c2] += c[c2] as u32;
                    }
                }
            }
            let n = k * k;
            f.encode(acc.map(|v| ((v + n / 2) / n) as u8), out);
        }
        Kind::Depth(_) => {
            let o = index(key.layout, x * k + k / 2, row * k + k / 2, hw) * bpp;
            out[..bpp].copy_from_slice(&hi[o..o + bpp]);
        }
    }
}

impl Surf {
    /// A new surface holding memory enlarged.
    fn new(key: Key, k: u32, native: &[u8], pool: &Pool, frame: u64) -> Surf {
        let mut s = Surf {
            key,
            k,
            hi: vec![0; key.len() * (k * k) as usize],
            snap: native.to_vec(),
            dirty: None,
            gene: 0,
            tex: None,
            used: frame,
        };
        let hi = Ptr(s.hi.as_mut_ptr());
        let bpp = key.bpp();
        par(pool, (key.w * key.h) as usize, &|a, b| {
            let hi = hi;
            for i in a..b {
                spread(&key, k, hi.0, i as u32, &native[i * bpp..(i + 1) * bpp]);
            }
        });
        s
    }

    /// Copies pixels written behind the surface's back into it. True when
    /// there were any.
    fn validate(&mut self, raw: &MemRaw, pool: &Pool, stats: &mut HiStats) -> bool {
        let len = self.key.len();
        // SAFETY: nothing draws while the command processor runs.
        let Some(native) = (unsafe { raw.slice(self.key.addr, len) }) else {
            return false;
        };
        if native == &self.snap[..] {
            return false;
        }
        let (key, k, bpp) = (self.key, self.k, self.key.bpp());
        let hi = Ptr(self.hi.as_mut_ptr());
        let snap = &self.snap;
        let count = std::sync::atomic::AtomicU64::new(0);
        par(pool, (key.w * key.h) as usize, &|a, b| {
            let hi = hi;
            let (ba, bb) = (a * bpp, b * bpp);
            if native[ba..bb] == snap[ba..bb] {
                return;
            }
            let mut n = 0;
            for i in a..b {
                let p = &native[i * bpp..(i + 1) * bpp];
                if p != &snap[i * bpp..(i + 1) * bpp] {
                    spread(&key, k, hi.0, i as u32, p);
                    n += 1;
                }
            }
            count.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        });
        stats.reseeded_px += count.into_inner();
        self.snap.copy_from_slice(native);
        self.gene += 1;
        true
    }

    /// Brings memory up to date with the surface.
    fn resolve(&mut self, raw: &MemRaw, pool: &Pool, stats: &mut HiStats) {
        let Some((a, b)) = self.dirty else { return };
        self.validate(raw, pool, stats);
        self.dirty = None;
        let (key, k, bpp) = (self.key, self.k, self.key.bpp());
        let Some(native) = raw.ptr(key.addr, key.len()) else {
            return;
        };
        let np = Ptr(native);
        let hi = &self.hi;
        let n = (b - a) as usize;
        par(pool, n, &|s, e| {
            let np = np;
            for i in a as usize + s..a as usize + e {
                // SAFETY: inside the buffer; tasks own disjoint pixels.
                let out = unsafe { std::slice::from_raw_parts_mut(np.0.add(i * bpp), bpp) };
                gather(&key, k, hi, i as u32, out);
            }
        });
        stats.resolved_px += n as u64;
        // SAFETY: as above, no other access is alive.
        let native = unsafe { std::slice::from_raw_parts(native, key.len()) };
        let (ba, bb) = (a as usize * bpp, b as usize * bpp);
        self.snap[ba..bb].copy_from_slice(&native[ba..bb]);
    }
}

impl Hires {
    pub fn scale(&self) -> u32 {
        self.scale
    }

    pub fn active(&self) -> bool {
        self.scale > 1
    }

    /// Number of surfaces held.
    pub fn surfaces(&self) -> usize {
        self.surfs.len()
    }

    /// Changes the scale; memory must have been resolved (`resolve_all`)
    /// first. Every surface is dropped.
    pub fn set_scale(&mut self, k: u32) {
        self.scale = k.clamp(1, MAX_SCALE);
        self.surfs.clear();
    }

    /// Drops every surface without writing them back (memory was
    /// replaced, e.g. by a savestate).
    pub fn clear(&mut self) {
        self.surfs.clear();
    }

    fn find(&self, key: &Key) -> Option<usize> {
        self.surfs.iter().position(|s| s.key == *key)
    }

    /// Resolves every surface overlapping `start..end`. True when memory
    /// changed.
    pub fn resolve_range(&mut self, raw: &MemRaw, pool: &Pool, start: u32, end: u32) -> bool {
        let mut any = false;
        for s in &mut self.surfs {
            if s.dirty.is_some() && s.key.overlaps(start, end) {
                s.resolve(raw, pool, &mut self.stats);
                any = true;
            }
        }
        any
    }

    /// Memory ranges of the dirty surfaces overlapping `start..end` (what
    /// `resolve_range` is about to write).
    pub fn dirty_ranges(&self, start: u32, end: u32) -> Vec<(u32, u32)> {
        self.surfs
            .iter()
            .filter(|s| s.dirty.is_some() && s.key.overlaps(start, end))
            .map(|s| (s.key.addr, s.key.end()))
            .collect()
    }

    /// Resolves everything (end of frame, savestates, scale changes).
    pub fn resolve_all(&mut self, raw: &MemRaw, pool: &Pool) {
        for s in &mut self.surfs {
            s.resolve(raw, pool, &mut self.stats);
        }
    }

    /// Marks the surfaces holding `addr` as used this frame.
    pub fn keep(&mut self, addr: u32) {
        for s in &mut self.surfs {
            if s.key.overlaps(addr, addr.saturating_add(1)) {
                s.used = self.frame;
            }
        }
    }

    /// End of a frame: memory made whole, old surfaces dropped.
    pub fn end_frame(&mut self, raw: &MemRaw, pool: &Pool) {
        self.resolve_all(raw, pool);
        self.frame += 1;
        let f = self.frame;
        self.surfs.retain(|s| f - s.used <= KEEP_FRAMES);
        if self.surfs.len() > MAX_SURFACES {
            self.surfs.sort_by_key(|s| std::cmp::Reverse(s.used));
            self.surfs.truncate(MAX_SURFACES);
        }
    }

    /// The surface for `key`, made up to date with memory; others
    /// overlapping it are resolved and dropped. None when the buffer is
    /// not in memory or has no valid shape.
    fn acquire(&mut self, raw: &MemRaw, pool: &Pool, key: Key) -> Option<usize> {
        if !key.valid() {
            return None;
        }
        if let Some(i) = self.find(&key) {
            self.surfs[i].validate(raw, pool, &mut self.stats);
            self.surfs[i].used = self.frame;
            return Some(i);
        }
        self.drop_overlapping(raw, pool, key.addr, key.end());
        // SAFETY: nothing draws while the command processor runs.
        let native = unsafe { raw.slice(key.addr, key.len()) }?;
        self.surfs
            .push(Surf::new(key, self.scale, native, pool, self.frame));
        self.stats.created += 1;
        Some(self.surfs.len() - 1)
    }

    fn drop_overlapping(&mut self, raw: &MemRaw, pool: &Pool, start: u32, end: u32) {
        let mut i = 0;
        while i < self.surfs.len() {
            if self.surfs[i].key.overlaps(start, end) {
                self.surfs[i].resolve(raw, pool, &mut self.stats);
                self.surfs.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Surfaces for a render target about to be drawn: (colour, depth)
    /// buffers at the scaled size. None when the colour buffer has none.
    pub fn bind_target(
        &mut self,
        raw: &MemRaw,
        pool: &Pool,
        color: Key,
        depth: Option<Key>,
    ) -> Option<(*mut u8, Option<*mut u8>)> {
        let c = self.acquire(raw, pool, color)?;
        let d = depth
            .filter(|d| !d.overlaps(color.addr, color.end()))
            .and_then(|d| self.acquire(raw, pool, d));
        // `acquire` of the depth buffer never drops the colour surface
        // (no overlap), but indices may move: look it up again.
        let c = self.find(&color).unwrap_or(c);
        let cp = self.surfs[c].hi.as_mut_ptr();
        let dp = d.map(|d| self.surfs[d].hi.as_mut_ptr());
        Some((cp, dp))
    }

    /// Marks memory rows `rows` (inclusive, of the native buffer) of the
    /// target's surfaces drawn.
    pub fn drawn(&mut self, keys: &[Key], rows: (u32, u32)) {
        for key in keys {
            let Some(i) = self.find(key) else { continue };
            let s = &mut self.surfs[i];
            let band = key.layout.band_rows();
            let r0 = rows.0 / band * band;
            let r1 = ((rows.1 / band + 1) * band).min(key.h);
            let (a, b) = (r0 * key.w, r1 * key.w);
            s.dirty = Some(match s.dirty {
                Some((x, y)) => (x.min(a), y.max(b)),
                None => (a, b),
            });
            s.gene += 1;
            s.used = self.frame;
        }
    }

    /// The surface holding `rows` rows of a `w`-wide buffer at `addr`
    /// (starting on a band boundary), validated: (surface, byte offset in
    /// the native buffer).
    fn locate(
        &mut self,
        raw: &MemRaw,
        pool: &Pool,
        addr: u32,
        w: u32,
        rows: u32,
        bpp: usize,
        layout: Layout,
    ) -> Option<(usize, usize)> {
        let i = self.surfs.iter().position(|s| {
            let k = &s.key;
            if k.w != w || k.bpp() != bpp || k.layout != layout || addr < k.addr {
                return false;
            }
            let off = (addr - k.addr) as usize;
            off % k.band_bytes() == 0 && off + (w * rows) as usize * bpp <= k.len()
        })?;
        let s = &mut self.surfs[i];
        s.validate(raw, pool, &mut self.stats);
        s.used = self.frame;
        Some((i, (addr - s.key.addr) as usize))
    }

    /// A texture served from a surface: a single level of a plain
    /// (non-compressed) format of the surface's pixel size at its address
    /// with its width. None otherwise.
    pub fn texture(&mut self, raw: &MemRaw, pool: &Pool, key: TexKey) -> Option<Arc<Decoded>> {
        if key.levels != 1
            || !matches!(
                key.fmt,
                TexFmt::Rgba8 | TexFmt::Rgb8 | TexFmt::Rgb5a1 | TexFmt::Rgb565 | TexFmt::Rgba4
            )
        {
            return None;
        }
        let bpp = (key.fmt.bits() / 8) as usize;
        let (w, h) = (key.w as u32, key.h as u32);
        let (i, off) = self.locate(raw, pool, key.addr, w, h, bpp, Layout::Tiled)?;
        let s = &mut self.surfs[i];
        // Memory must not hold newer drawing than the surface; it never
        // does (drawing goes to the surface), but a texture inside a
        // larger surface is cut out at its offset.
        if let Some((g, f, t)) = &s.tex {
            if *g == s.gene && *f == key.fmt && off == 0 && s.key.h == h {
                self.stats.hi_textures += 1;
                return Some(t.clone());
            }
        }
        let k = s.k;
        let kk = (k * k) as usize;
        let src = &s.hi[off * kk..(off + (w * h) as usize * bpp) * kk];
        let mut px = Vec::new();
        decode_image_on(pool, key.fmt, w * k, h * k, src, &mut px);
        let tex = Arc::new(Decoded {
            levels: vec![Level {
                w: w * k,
                h: h * k,
                px,
            }],
        });
        if off == 0 && s.key.h == h {
            s.tex = Some((s.gene, key.fmt, tex.clone()));
        }
        self.stats.hi_textures += 1;
        Some(tex)
    }

    /// The scaled source of a copy out of a surface: `rows` rows of a
    /// `w`-wide buffer at `addr`. Returns (k, bytes) — a copy, so the
    /// caller may write surfaces while using it.
    pub fn source(
        &mut self,
        raw: &MemRaw,
        pool: &Pool,
        addr: u32,
        w: u32,
        rows: u32,
        bpp: usize,
        layout: Layout,
    ) -> Option<(Kind, Vec<u8>)> {
        let (i, off) = self.locate(raw, pool, addr, w, rows, bpp, layout)?;
        let s = &self.surfs[i];
        let kk = (s.k * s.k) as usize;
        let len = (w * rows) as usize * bpp;
        Some((s.key.kind, s.hi[off * kk..(off + len) * kk].to_vec()))
    }

    /// The scaled source of a contiguous copy of `size` bytes at `addr`:
    /// whole row bands of one surface. Returns the copied part's key and
    /// its scaled bytes.
    pub fn band_source(
        &mut self,
        raw: &MemRaw,
        pool: &Pool,
        addr: u32,
        size: u32,
    ) -> Option<(Key, Vec<u8>)> {
        let i = self.surfs.iter().position(|s| {
            let k = &s.key;
            let band = k.band_bytes();
            addr >= k.addr
                && (addr - k.addr) as usize % band == 0
                && size as usize % band == 0
                && (addr - k.addr) as usize + size as usize <= k.len()
        })?;
        let s = &mut self.surfs[i];
        s.validate(raw, pool, &mut self.stats);
        s.used = self.frame;
        let off = (addr - s.key.addr) as usize;
        let key = Key {
            addr,
            h: size / (s.key.w * s.key.bpp() as u32),
            ..s.key
        };
        let kk = (s.k * s.k) as usize;
        Some((key, s.hi[off * kk..(off + size as usize) * kk].to_vec()))
    }

    /// The scaled bytes of `key`'s surface, taken out to be written and
    /// given back with `store`: made up to date with memory first, or
    /// (`overwrite`: every byte will be written) taken as they are. A new
    /// surface is created when there is none.
    pub fn take(
        &mut self,
        raw: &MemRaw,
        pool: &Pool,
        key: Key,
        overwrite: bool,
    ) -> Option<Vec<u8>> {
        if !key.valid() {
            return None;
        }
        let len = key.len() * (self.scale * self.scale) as usize;
        if overwrite {
            if let Some(i) = self.find(&key) {
                return Some(std::mem::take(&mut self.surfs[i].hi));
            }
            // SAFETY: nothing draws while the command processor runs.
            unsafe { raw.slice(key.addr, key.len()) }?;
            return Some(vec![0; len]);
        }
        let i = self.acquire(raw, pool, key)?;
        Some(std::mem::take(&mut self.surfs[i].hi))
    }

    /// Stores `hi` (already scaled) as the surface of `key`, whose memory
    /// was just written with the native result.
    pub fn store(&mut self, raw: &MemRaw, pool: &Pool, key: Key, hi: Vec<u8>) {
        let native = (key.valid() && hi.len() == key.len() * (self.scale * self.scale) as usize)
            // SAFETY: nothing draws while the command processor runs.
            .then(|| unsafe { raw.slice(key.addr, key.len()) })
            .flatten();
        let Some(native) = native else {
            // Never keep a surface whose bytes were taken out.
            if let Some(i) = self.find(&key) {
                self.surfs.swap_remove(i);
            }
            return;
        };
        let native = native.to_vec();
        match self.find(&key) {
            Some(i) => {
                let s = &mut self.surfs[i];
                s.hi = hi;
                s.snap = native;
                s.dirty = None;
                s.gene += 1;
                s.used = self.frame;
            }
            None => {
                self.drop_overlapping(raw, pool, key.addr, key.end());
                self.surfs.push(Surf {
                    key,
                    k: self.scale,
                    hi,
                    snap: native,
                    dirty: None,
                    gene: 0,
                    tex: None,
                    used: self.frame,
                });
            }
        }
        self.stats.hi_transfers += 1;
    }

    /// Before a memory fill of `start..end`: surfaces it covers whole are
    /// filled at the scale afterwards (`after_fill`), the others overlapping
    /// it are resolved so the fill lands on current memory. Returns the
    /// covered surfaces' keys.
    pub fn before_fill(&mut self, raw: &MemRaw, pool: &Pool, start: u32, end: u32) -> Vec<Key> {
        let mut whole = Vec::new();
        for s in &mut self.surfs {
            if !s.key.overlaps(start, end) {
                continue;
            }
            if s.key.addr >= start && s.key.end() <= end {
                whole.push(s.key);
            } else {
                s.resolve(raw, pool, &mut self.stats);
            }
        }
        whole
    }

    /// After the fill: the surfaces in `keys` take the filled memory's
    /// pattern (it repeats every 2, 3 or 4 bytes from `start`).
    pub fn after_fill(&mut self, raw: &MemRaw, keys: &[Key], start: u32, value: u32, width: u32) {
        let pat: Vec<u8> = match width & 3 {
            0 => (value as u16).to_le_bytes().to_vec(),
            2 => value.to_le_bytes().to_vec(),
            _ => value.to_le_bytes()[..3].to_vec(),
        };
        for key in keys {
            let Some(i) = self.find(key) else { continue };
            let bpp = key.bpp();
            // A pixel-aligned pattern fills every pixel alike.
            let phase = (key.addr - start) as usize % pat.len();
            let px: Vec<u8> = (0..bpp).map(|j| pat[(phase + j) % pat.len()]).collect();
            // Both sequences repeat within L * B bytes.
            let uniform = (0..pat.len() * bpp).all(|j| {
                let p = pat[(phase + j) % pat.len()];
                p == px[j % bpp]
            });
            // SAFETY: nothing draws while the command processor runs.
            let Some(native) = (unsafe { raw.slice(key.addr, key.len()) }) else {
                continue;
            };
            let s = &mut self.surfs[i];
            s.dirty = None;
            if uniform {
                for c in s.hi.chunks_exact_mut(bpp) {
                    c.copy_from_slice(&px);
                }
                s.snap.copy_from_slice(native);
                s.gene += 1;
                self.stats.hi_fills += 1;
            }
            // Otherwise the next use copies the filled pixels up.
        }
    }

    /// The LCD's picture from a surface: a linear buffer at `addr` with
    /// rows of `stride` bytes (at least 240 pixels), `rows` of them.
    /// Returns (k, scaled bytes, scaled stride, native snapshot) of the
    /// rows, or None.
    pub fn lcd(&self, addr: u32, stride: usize, rows: u32, bpp: usize) -> Option<LcdSource<'_>> {
        let s = self.surfs.iter().find(|s| {
            let k = &s.key;
            k.layout == Layout::Linear
                && k.bpp() == bpp
                && k.w as usize * bpp == stride
                && k.w >= 240
                && addr >= k.addr
                && (addr - k.addr) as usize % stride == 0
                && (addr - k.addr) as usize + rows as usize * stride <= k.len()
        })?;
        let off = (addr - s.key.addr) as usize;
        let kk = (s.k * s.k) as usize;
        Some(LcdSource {
            k: s.k,
            hi: &s.hi[off * kk..],
            hi_stride: stride * s.k as usize,
            snap: &s.snap[off..],
        })
    }
}

/// A surface seen by the LCD.
pub struct LcdSource<'a> {
    pub k: u32,
    pub hi: &'a [u8],
    /// Bytes per scaled row.
    pub hi_stride: usize,
    /// Memory as the surface last matched it (native rows).
    pub snap: &'a [u8],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coords_invert_index() {
        for layout in [Layout::Tiled, Layout::Block32, Layout::Linear] {
            let (w, h) = (64u32, 64u32);
            let mut seen = vec![false; (w * h) as usize];
            for row in 0..h {
                for x in 0..w {
                    let i = index(layout, x, row, w);
                    assert!(!seen[i], "{layout:?} ({x}, {row}) twice");
                    seen[i] = true;
                    assert_eq!(coords(layout, i as u32, w), (x, row), "{layout:?}");
                }
            }
        }
    }

    #[test]
    fn spread_then_gather_is_identity() {
        let key = Key {
            addr: 0,
            w: 16,
            h: 8,
            layout: Layout::Tiled,
            kind: Kind::Color(ColorFmt::Rgb565),
        };
        for k in 1..=4 {
            let mut hi = vec![0u8; key.len() * (k * k) as usize];
            for i in 0..16 * 8u32 {
                let px = ((i * 2654435761) as u16).to_le_bytes();
                spread(&key, k, hi.as_mut_ptr(), i, &px);
                let mut out = [0u8; 2];
                gather(&key, k, &hi, i, &mut out);
                assert_eq!(out, px, "k {k} pixel {i}");
            }
        }
    }
}
