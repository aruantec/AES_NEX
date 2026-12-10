//! Rasterizing on a second thread.
//!
//! The command interface stays on the emulation thread: it fetches and
//! gathers commands, keeps the DPC registers and raises the DP
//! interrupt at SYNC_FULL exactly when the in-line rasterizer would.
//! Whole commands go to the worker in batches, in order. The worker
//! owns the `Raster` and draws into RDRAM while the CPU and RSP run on.
//!
//! What keeps that exact is the footprint: for every queued command the
//! interface works out, from its own copy of the few registers that
//! place memory (color / Z / texture image, scissor, cycle and Z
//! modes), which RDRAM bytes the command may write (color and Z image
//! rows) and read (texture loads). Until the worker has drained the
//! queue, any other RDRAM access that touches those bytes — a CPU load
//! or store, an SP / PI / SI DMA, the AI fetch, the VI scan-out, a
//! command fetch — first waits for the worker. Reads of what the RDP
//! only reads need no wait. So every access sees exactly the bytes it
//! would have seen with the rasterizer running in line; only accesses
//! to unrelated memory run ahead.

use super::Vram;
use super::raster::Raster;
use super::state::{Image, Modes, Scissor, cycle, size};
use super::tmem::Texels;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;

const RDRAM_MASK: u32 = 0x7F_FFFF;
const RDRAM_END: u64 = 0x80_0000;

/// Granularity of the footprint (bytes).
const PAGE_SHIFT: u32 = 9;
const PAGES: usize = (RDRAM_END >> PAGE_SHIFT) as usize;

/// One page's pending accesses: the last batch, and the byte range
/// within the page every pending batch may touch.
#[derive(Clone, Copy, Default)]
struct Page {
    seq: u64,
    lo: u16,
    hi: u16,
}

/// Per 512-byte page of RDRAM, the last queued batch that may write it
/// (batches count from 1 in send order), with the bytes concerned.
pub(super) struct Footprint {
    write: Vec<Page>,
    /// Bounds of the pages touched since the worker was last idle
    /// (quick rejection; byte addresses).
    pub lo: u32,
    pub hi: u32,
    /// Batches known drawn (`Rdp` keeps it current).
    pub done: u64,
}

impl Footprint {
    pub fn new() -> Self {
        Footprint {
            write: vec![Page::default(); PAGES],
            lo: u32::MAX,
            hi: 0,
            done: 0,
        }
    }

    /// The worker is idle: nothing is pending.
    pub fn clear(&mut self) {
        self.lo = u32::MAX;
        self.hi = 0;
    }

    /// Mark `[lo, hi)` (absolute offsets that may run past the end of
    /// RDRAM: addresses wrap there, so all of RDRAM then).
    fn add(&mut self, lo: u64, hi: u64, seq: u64) {
        if hi <= lo {
            return;
        }
        let (lo, hi) = if hi > RDRAM_END {
            (0, RDRAM_END as u32)
        } else {
            (lo as u32, hi as u32)
        };
        self.lo = self.lo.min(lo);
        self.hi = self.hi.max(hi);
        let done = self.done;
        let t = &mut self.write;
        let size = 1u32 << PAGE_SHIFT;
        for p in (lo >> PAGE_SHIFT)..=((hi - 1) >> PAGE_SHIFT) {
            let base = p << PAGE_SHIFT;
            let a = (lo.max(base) - base) as u16;
            let b = (hi.min(base + size) - base) as u16;
            let e = &mut t[p as usize];
            if e.seq <= done {
                *e = Page { seq, lo: a, hi: b };
            } else {
                *e = Page {
                    seq,
                    lo: e.lo.min(a),
                    hi: e.hi.max(b),
                };
            }
        }
    }

    /// The first byte in `[lo, hi)` a batch after `done` may still write
    /// (None: all of it is current).
    pub fn first_pending(&self, lo: u32, hi: u32, done: u64) -> Option<u32> {
        let hi = hi.min(RDRAM_END as u32);
        if hi <= self.lo.max(lo) || lo >= self.hi {
            return None;
        }
        let mut p = lo >> PAGE_SHIFT;
        while (p << PAGE_SHIFT) < hi && (p as usize) < PAGES {
            let base = p << PAGE_SHIFT;
            let e = &self.write[p as usize];
            let a = lo.max(base) - base;
            let b = hi.min(base + (1 << PAGE_SHIFT)) - base;
            if e.seq > done && a < e.hi as u32 && b > e.lo as u32 {
                return Some(base + a.max(e.lo as u32));
            }
            p += 1;
        }
        None
    }

    /// A batch after `done` may still write the page holding `addr`.
    #[inline]
    pub fn page_pending(&self, addr: u32, done: u64) -> bool {
        addr >= self.lo
            && addr < self.hi
            && self
                .write
                .get((addr >> PAGE_SHIFT) as usize)
                .is_some_and(|e| e.seq > done)
    }

    /// The last batch an access to `len` bytes at `addr` must wait for
    /// (0 = none).
    #[inline]
    pub fn needs(&self, addr: u32, len: u32) -> u64 {
        let end = (addr + len.max(1)).min(RDRAM_END as u32);
        let mut s = 0;
        let mut p = addr >> PAGE_SHIFT;
        while (p << PAGE_SHIFT) < end && (p as usize) < PAGES {
            let base = p << PAGE_SHIFT;
            let a = addr.max(base) - base;
            let b = end.min(base + (1 << PAGE_SHIFT)) - base;
            let hit = |e: &Page| a < e.hi as u32 && b > e.lo as u32;
            let e = &self.write[p as usize];
            if hit(e) {
                s = s.max(e.seq);
            }
            p += 1;
        }
        s
    }
}

/// The registers that decide where a command touches memory, tracked
/// on the interface's side of the queue.
#[derive(Default)]
pub(super) struct Shadow {
    color: Image,
    z: u32,
    tex: Image,
    scissor: Scissor,
    modes: Modes,
}

/// Offset of texel (x, y) of `img` from its base, in bytes.
fn texel_offset(img: &Image, x: u64, y: u64) -> u64 {
    let t = y * img.width as u64 + x;
    match img.size {
        size::B4 => t >> 1,
        size::B8 => t,
        size::B16 => t << 1,
        _ => t << 2,
    }
}

impl Shadow {
    /// Note one command of batch `seq`: update the tracked registers and
    /// mark the memory it may write. A texture load returns the RDRAM
    /// bytes it reads, `[lo, hi)` (hi may pass the end of RDRAM: wrap).
    pub fn note(&mut self, cmd: &[u64], seq: u64, fp: &mut Footprint) -> Option<(u64, u64)> {
        let w0 = cmd[0];
        let id = (w0 >> 56) as u8 & 0x3F;
        let f = |sh: u32| (w0 >> sh) as u32 & 0xFFF;
        match id {
            0x08..=0x0F => {
                // Edge-walked rows: YH..YL (s11.2), inside the scissor.
                let sext14 = |v: u64| ((v << 50) as i64 >> 50) as i32;
                let (yh, yl) = (sext14(w0), sext14(w0 >> 32));
                let y0 = yh.max(self.scissor.yh) >> 2;
                let y1 = (yl.min(self.scissor.yl) - 1) >> 2;
                self.draw(y0, y1, seq, fp);
            }
            0x24 | 0x25 | 0x36 => {
                // Rectangles: rows YH..YL (10.2); fill / copy mode
                // includes the YL row, the scissor's limit stays.
                let (yh, yl) = (f(0) as i32, f(32) as i32);
                let y0 = yh.max(self.scissor.yh) >> 2;
                let y1 = (yl >> 2).min((self.scissor.yl - 1) >> 2);
                self.draw(y0, y1, seq, fp);
            }
            0x2D => {
                self.scissor = Scissor {
                    xh: f(44) as i32,
                    yh: f(32) as i32,
                    xl: f(12) as i32,
                    yl: f(0) as i32,
                    field: false,
                    odd: false,
                };
            }
            0x2F => self.modes = Modes::decode(w0),
            0x30 => {
                let (s0, t0, s1) = (
                    (f(44) >> 2) as u64,
                    (f(32) >> 2) as u64,
                    (f(12) >> 2) as u64,
                );
                if s1 >= s0 {
                    let img = Image {
                        size: size::B16,
                        ..self.tex
                    };
                    let base = (self.tex.addr & RDRAM_MASK) as u64 + texel_offset(&img, s0, t0);
                    return Some((base, base + 2 * (s1 - s0 + 1)));
                }
                return Some((0, 0));
            }
            0x33 => {
                let (s0, t0, s1) = (f(44) as u64, f(32) as u64, f(12) as u64);
                if s1 >= s0 {
                    let count = s1 - s0 + 1;
                    let bytes = match self.tex.size {
                        size::B4 => count.div_ceil(2),
                        size::B8 => count,
                        size::B16 => count * 2,
                        _ => count * 4,
                    };
                    let base =
                        (self.tex.addr & RDRAM_MASK) as u64 + texel_offset(&self.tex, s0, t0);
                    return Some((base, base + bytes.div_ceil(8) * 8));
                }
                return Some((0, 0));
            }
            0x34 => {
                let (s0, t0) = ((f(44) >> 2) as u64, (f(32) >> 2) as u64);
                let (s1, t1) = ((f(12) >> 2) as u64, (f(0) >> 2) as u64);
                if s1 >= s0 && t1 >= t0 {
                    let base = (self.tex.addr & RDRAM_MASK) as u64;
                    return Some((
                        base + texel_offset(&self.tex, s0, t0),
                        base + texel_offset(&self.tex, s1, t1) + 8,
                    ));
                }
                return Some((0, 0));
            }
            0x3D => self.tex.set(w0),
            0x3E => self.z = w0 as u32 & 0x03FF_FFFF,
            0x3F => self.color.set(w0),
            _ => {}
        }
        None
    }

    /// A drawing command covering rows `y0..=y1` (already inside the
    /// scissor): those rows of the color image, and of the Z image when
    /// the mode reads or writes Z.
    fn draw(&self, y0: i32, y1: i32, seq: u64, fp: &mut Footprint) {
        let y0 = y0.max(0);
        if y1 < y0 {
            return;
        }
        let (y0, y1) = (y0 as u64, y1 as u64);
        // Rightmost pixel any primitive can reach (fill rectangles stop
        // one short of XL, edge walks at XL; both are capped at 0xFFF).
        let x1 = ((self.scissor.xl >> 2) as u64 + 1).min(0xFFF);
        let width = self.color.width as u64;
        let first = y0 * width;
        let last = y1 * width + x1;
        let bpp = match self.color.size {
            size::B8 => 1,
            size::B16 => 2,
            size::B32 => 4,
            _ => 0,
        };
        if bpp != 0 {
            let base = (self.color.addr & RDRAM_MASK) as u64;
            fp.add(base + first * bpp, base + (last + 1) * bpp, seq);
        }
        let m = &self.modes;
        if (m.cycle == cycle::ONE || m.cycle == cycle::TWO) && (m.z_compare || m.z_update) {
            let base = (self.z & RDRAM_MASK) as u64;
            fp.add(base + first * 2, base + (last + 1) * 2, seq);
        }
    }
}

/// LOAD_TLUT, LOAD_BLOCK, LOAD_TILE.
pub(super) fn is_load(id: u8) -> bool {
    id == 0x30 || id == 0x33 || id == 0x34
}

/// Queue a texture load: the command word, then a header (RDRAM address
/// of the first byte, byte count) and the bytes `[lo, hi)` it reads as
/// they are now, packed into words in memory order.
pub(super) fn pack_load(batch: &mut Vec<u64>, cmd: u64, mem: &[u8], lo: u64, hi: u64) {
    let len = (hi - lo).min(RDRAM_END);
    batch.push(cmd);
    batch.push(((lo as u32 & RDRAM_MASK) as u64) << 32 | len);
    let mut word = [0u8; 8];
    for k in 0..len.div_ceil(8) {
        for (j, b) in word.iter_mut().enumerate() {
            let i = k * 8 + j as u64;
            *b = if i < len {
                mem[((lo + i) as u32 & RDRAM_MASK) as usize]
            } else {
                0
            };
        }
        batch.push(u64::from_ne_bytes(word));
    }
}

/// Raw access to what the worker draws with. The protocol above keeps
/// the two threads off each other's bytes.
struct Target {
    raster: *mut Raster,
    mem: *mut u8,
    mem_len: usize,
    hidden: *mut u8,
    hidden_len: usize,
}

// SAFETY: the pointers stay valid until the worker is joined (`Worker`
// is dropped before the memory they point into), and the footprint
// protocol keeps the emulation thread away from every byte the worker
// may touch until it has drained.
unsafe impl Send for Target {}

/// Counter increments the worker owes the DPC registers.
#[derive(Default)]
pub(super) struct Owed {
    pub clock: AtomicU32,
    pub tmem: AtomicU32,
    pub busy_ns: AtomicU64,
}

struct Shared {
    done: AtomicU64,
    owed: Owed,
    lock: Mutex<()>,
    wake: Condvar,
}

pub(super) struct Worker {
    tx: Option<mpsc::Sender<Vec<u64>>>,
    back: mpsc::Receiver<Vec<u64>>,
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
    /// Batches sent.
    pub sent: u64,
}

impl Worker {
    /// Start a worker drawing with `raster` into RDRAM `mem` / `hidden`.
    ///
    /// # Safety
    /// The pointers must stay valid, and untouched by anyone else while
    /// the worker is busy except as the footprint allows, until the
    /// worker is dropped.
    pub unsafe fn start(raster: *mut Raster, mem: &mut [u8], hidden: &mut [u8]) -> Worker {
        let target = Target {
            raster,
            mem: mem.as_mut_ptr(),
            mem_len: mem.len(),
            hidden: hidden.as_mut_ptr(),
            hidden_len: hidden.len(),
        };
        let shared = Arc::new(Shared {
            done: AtomicU64::new(0),
            owed: Owed::default(),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        });
        let (tx, rx) = mpsc::channel::<Vec<u64>>();
        let (back_tx, back) = mpsc::channel::<Vec<u64>>();
        let sh = shared.clone();
        let handle = std::thread::Builder::new()
            .name("n64-rdp".into())
            .spawn(move || {
                let _helper = crate::n64::threads::helper_started();
                let t = target;
                for mut batch in rx {
                    let t0 = std::time::Instant::now();
                    // SAFETY: see `Target`.
                    let (raster, mut rd) = unsafe {
                        (
                            &mut *t.raster,
                            Vram {
                                mem: std::slice::from_raw_parts_mut(t.mem, t.mem_len),
                                hidden: std::slice::from_raw_parts_mut(t.hidden, t.hidden_len),
                            },
                        )
                    };
                    let (mut clock, mut tmem) = (0u32, 0u32);
                    let mut i = 0;
                    while i < batch.len() {
                        let id = (batch[i] >> 56) as u8 & 0x3F;
                        let n = super::command_words(id);
                        if is_load(id) {
                            // Followed by the bytes it reads (`pack_load`).
                            let head = batch[i + 1];
                            let len = head as u32 as usize;
                            let words = &batch[i + 2..i + 2 + len.div_ceil(8)];
                            // SAFETY: plain u64s viewed as their bytes.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(words.as_ptr() as *const u8, len)
                            };
                            let copy = Texels {
                                mem: bytes,
                                base: (head >> 32) as u32,
                            };
                            raster.execute_with(&batch[i..i + 1], &mut rd, Some(&copy));
                            let work = raster.work;
                            clock = clock.wrapping_add(work);
                            tmem = tmem.wrapping_add(work);
                            i += 2 + words.len();
                            continue;
                        }
                        raster.execute(&batch[i..i + n], &mut rd);
                        let work = raster.work;
                        clock = clock.wrapping_add(work);
                        if id == 0x30 || id == 0x33 || id == 0x34 {
                            tmem = tmem.wrapping_add(work);
                        }
                        i += n;
                    }
                    let o = &sh.owed;
                    o.clock.fetch_add(clock, Ordering::Relaxed);
                    o.tmem.fetch_add(tmem, Ordering::Relaxed);
                    o.busy_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    batch.clear();
                    let _ = back_tx.send(batch);
                    {
                        let _g = sh.lock.lock().unwrap();
                        sh.done.fetch_add(1, Ordering::Release);
                    }
                    sh.wake.notify_all();
                }
            })
            .expect("RDP worker thread");
        Worker {
            tx: Some(tx),
            back,
            shared,
            handle: Some(handle),
            sent: 0,
        }
    }

    /// An empty batch buffer (recycled from the worker when possible).
    pub fn buffer(&self) -> Vec<u64> {
        self.back
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(1024))
    }

    pub fn send(&mut self, batch: Vec<u64>) {
        self.sent += 1;
        self.tx
            .as_ref()
            .unwrap()
            .send(batch)
            .expect("RDP worker alive");
    }

    pub fn idle(&self) -> bool {
        self.done() >= self.sent
    }

    /// Batches drawn so far.
    #[inline]
    pub fn done(&self) -> u64 {
        self.shared.done.load(Ordering::Acquire)
    }

    /// Block until every batch sent has been drawn.
    pub fn wait(&self) {
        self.wait_for(self.sent);
    }

    /// Block until batch `seq` (and every one before it) is drawn.
    pub fn wait_for(&self, seq: u64) {
        let done = &self.shared.done;
        for _ in 0..200 {
            if done.load(Ordering::Acquire) >= seq {
                return;
            }
            std::hint::spin_loop();
        }
        let mut g = self.shared.lock.lock().unwrap();
        while done.load(Ordering::Acquire) < seq {
            g = self.shared.wake.wait(g).unwrap();
        }
    }

    pub fn owed(&self) -> &Owed {
        &self.shared.owed
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
