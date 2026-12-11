//! Data memory access: the fast page table, alignment rules (CP15 U / A),
//! data endianness (CPSR.E), self-modifying-code detection and the local
//! exclusive monitor.

use crate::{Arm11, Bus, E_BIT, Fault, flow};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const PAGES: usize = 1 << 20;

/// Host pointers for every 4 KiB virtual page: `read[page]` /
/// `write[page]` = address of the page's first byte in host memory, or 0
/// when accesses must go through the [`Bus`]. Shared by all cores
/// (`Arc`); entries are atomics, so the system may remap while it holds
/// shared references.
pub struct FastMem {
    read: Box<[AtomicUsize]>,
    write: Box<[AtomicUsize]>,
}

fn zeroed_table() -> Box<[AtomicUsize]> {
    let v: Box<[usize]> = vec![0usize; PAGES].into_boxed_slice();
    // SAFETY: AtomicUsize has the same size, alignment and bit validity
    // as usize.
    unsafe { Box::from_raw(Box::into_raw(v) as *mut [AtomicUsize]) }
}

impl Default for FastMem {
    fn default() -> Self {
        Self::new()
    }
}

impl FastMem {
    /// An empty table (every page goes through the bus).
    pub fn new() -> Self {
        FastMem {
            read: zeroed_table(),
            write: zeroed_table(),
        }
    }

    /// Map `len` bytes (whole pages) at virtual `vaddr` to host memory
    /// at `host`. `vaddr` and `len` must be multiples of 4096.
    ///
    /// # Safety
    /// `host .. host + len` must stay valid (and writable when
    /// `writable`) until unmapped, for every core using this table.
    pub unsafe fn map(&self, vaddr: u32, len: u32, host: *mut u8, readable: bool, writable: bool) {
        let first = (vaddr >> 12) as usize;
        let n = (len >> 12) as usize;
        for i in 0..n {
            let p = (first + i) & (PAGES - 1);
            let h = host as usize + (i << 12);
            self.read[p].store(if readable { h } else { 0 }, Ordering::Relaxed);
            self.write[p].store(if writable { h } else { 0 }, Ordering::Relaxed);
        }
    }

    /// Route `len` bytes at `vaddr` back through the bus.
    pub fn unmap(&self, vaddr: u32, len: u32) {
        let first = (vaddr >> 12) as usize;
        for i in 0..(len >> 12) as usize {
            let p = (first + i) & (PAGES - 1);
            self.read[p].store(0, Ordering::Relaxed);
            self.write[p].store(0, Ordering::Relaxed);
        }
    }

    /// Host address of the page of `vaddr` for reads (0 = not mapped).
    pub fn read_page(&self, vaddr: u32) -> usize {
        self.read[(vaddr >> 12) as usize].load(Ordering::Relaxed)
    }

    pub fn write_page(&self, vaddr: u32) -> usize {
        self.write[(vaddr >> 12) as usize].load(Ordering::Relaxed)
    }
}

/// The core's view of a `FastMem`: raw table pointers (kept alive by the
/// `Arc`) so a lookup is one indexed load.
pub(crate) struct FastPtrs {
    pub(crate) read: *const AtomicUsize,
    pub(crate) write: *const AtomicUsize,
    _table: Arc<FastMem>,
}

fn empty_table() -> Arc<FastMem> {
    static EMPTY: std::sync::OnceLock<Arc<FastMem>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(|| Arc::new(FastMem::new())).clone()
}

impl FastPtrs {
    pub fn new(t: Arc<FastMem>) -> Self {
        FastPtrs {
            read: t.read.as_ptr(),
            write: t.write.as_ptr(),
            _table: t,
        }
    }

    pub fn empty() -> Self {
        Self::new(empty_table())
    }

    #[inline(always)]
    pub fn rd(&self, addr: u32) -> usize {
        // SAFETY: the table has 2^20 entries; addr >> 12 < 2^20.
        unsafe { (*self.read.add((addr >> 12) as usize)).load(Ordering::Relaxed) }
    }

    #[inline(always)]
    pub fn wr(&self, addr: u32) -> usize {
        // SAFETY: as above.
        unsafe { (*self.write.add((addr >> 12) as usize)).load(Ordering::Relaxed) }
    }
}

type R<T> = Result<T, Fault>;

impl Arm11 {
    #[inline(always)]
    fn big(&self) -> bool {
        self.ctl & E_BIT != 0
    }

    // ---- raw accesses: aligned, memory order (no endian swap) ----

    #[inline(always)]
    fn raw_rd8<B: Bus>(&self, bus: &mut B, a: u32) -> R<u8> {
        let p = self.fm.rd(a);
        if p != 0 {
            // SAFETY: mapped page per the `set_fastmem` contract.
            return Ok(unsafe { *((p + (a & 0xFFF) as usize) as *const u8) });
        }
        bus.read8(self.core_id(), a)
    }

    #[inline(always)]
    fn raw_rd16<B: Bus>(&self, bus: &mut B, a: u32) -> R<u16> {
        let p = self.fm.rd(a);
        if p != 0 {
            // SAFETY: as above; a & 0xFFF <= 0xFFE.
            return Ok(u16::from_le(unsafe {
                ((p + (a & 0xFFF) as usize) as *const u16).read_unaligned()
            }));
        }
        bus.read16(self.core_id(), a)
    }

    #[inline(always)]
    fn raw_rd32<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        let p = self.fm.rd(a);
        if p != 0 {
            // SAFETY: as above; a & 0xFFF <= 0xFFC.
            return Ok(u32::from_le(unsafe {
                ((p + (a & 0xFFF) as usize) as *const u32).read_unaligned()
            }));
        }
        bus.read32(self.core_id(), a)
    }

    #[inline(always)]
    fn smc_check(&mut self, a: u32) {
        if self.cache.smc && self.cache.is_code(a) {
            self.smc_hit(a);
        }
    }

    #[cold]
    fn smc_hit(&mut self, a: u32) {
        self.cache.queue_page(a);
        self.flow = self.flow.max(flow::SYNC);
    }

    #[inline(always)]
    fn raw_wr8<B: Bus>(&mut self, bus: &mut B, a: u32, v: u8) -> R<()> {
        self.smc_check(a);
        let p = self.fm.wr(a);
        if p != 0 {
            // SAFETY: mapped writable page per the `set_fastmem` contract.
            unsafe { *((p + (a & 0xFFF) as usize) as *mut u8) = v };
            return Ok(());
        }
        bus.write8(self.core_id(), a, v)
    }

    #[inline(always)]
    fn raw_wr16<B: Bus>(&mut self, bus: &mut B, a: u32, v: u16) -> R<()> {
        self.smc_check(a);
        let p = self.fm.wr(a);
        if p != 0 {
            // SAFETY: as above.
            unsafe { ((p + (a & 0xFFF) as usize) as *mut u16).write_unaligned(v.to_le()) };
            return Ok(());
        }
        bus.write16(self.core_id(), a, v)
    }

    #[inline(always)]
    fn raw_wr32<B: Bus>(&mut self, bus: &mut B, a: u32, v: u32) -> R<()> {
        self.smc_check(a);
        let p = self.fm.wr(a);
        if p != 0 {
            // SAFETY: as above.
            unsafe { ((p + (a & 0xFFF) as usize) as *mut u32).write_unaligned(v.to_le()) };
            return Ok(());
        }
        bus.write32(self.core_id(), a, v)
    }

    /// Unaligned word in memory order, as four bytes (or one host access
    /// when the page is fast and the word does not cross it).
    #[cold]
    fn raw_rd32_split<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        let p = self.fm.rd(a);
        if p != 0 && a & 0xFFF <= 0xFFC {
            // SAFETY: within the mapped page.
            return Ok(u32::from_le(unsafe {
                ((p + (a & 0xFFF) as usize) as *const u32).read_unaligned()
            }));
        }
        let mut v = 0;
        for i in 0..4 {
            v |= (self.raw_rd8(bus, a.wrapping_add(i))? as u32) << (8 * i);
        }
        Ok(v)
    }

    #[cold]
    fn raw_rd16_split<B: Bus>(&self, bus: &mut B, a: u32) -> R<u16> {
        let lo = self.raw_rd8(bus, a)? as u16;
        let hi = self.raw_rd8(bus, a.wrapping_add(1))? as u16;
        Ok(hi << 8 | lo)
    }

    #[cold]
    fn raw_wr32_split<B: Bus>(&mut self, bus: &mut B, a: u32, v: u32) -> R<()> {
        for i in 0..4 {
            self.raw_wr8(bus, a.wrapping_add(i), (v >> (8 * i)) as u8)?;
        }
        Ok(())
    }

    #[cold]
    fn raw_wr16_split<B: Bus>(&mut self, bus: &mut B, a: u32, v: u16) -> R<()> {
        self.raw_wr8(bus, a, v as u8)?;
        self.raw_wr8(bus, a.wrapping_add(1), (v >> 8) as u8)
    }

    // ---- instruction-level accesses (endianness + alignment rules) ----

    /// Instruction fetch for block decoding (always little-endian).
    pub(crate) fn fetch_word<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        let p = self.fm.rd(a);
        if p != 0 {
            // SAFETY: mapped page.
            return Ok(u32::from_le(unsafe {
                ((p + (a & 0xFFF) as usize) as *const u32).read_unaligned()
            }));
        }
        bus.fetch32(self.core_id(), a)
    }

    #[inline(always)]
    pub(crate) fn ld8<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        Ok(self.raw_rd8(bus, a)? as u32)
    }

    /// LDRH value (zero-extended).
    #[inline(always)]
    pub(crate) fn ld16<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        if a & 1 != 0 {
            return self.ld16_unaligned(bus, a);
        }
        let v = self.raw_rd16(bus, a)?;
        Ok(if self.big() { v.swap_bytes() } else { v } as u32)
    }

    #[cold]
    fn ld16_unaligned<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        if self.strict_align {
            return Err(Fault::alignment(a, false));
        }
        if self.unaligned {
            let v = self.raw_rd16_split(bus, a)?;
            Ok(if self.big() { v.swap_bytes() } else { v } as u32)
        } else {
            // Legacy (U = 0, unpredictable in ARMv6): the aligned
            // halfword rotated on the 32-bit data bus, as ARMv4 cores do.
            let v = self.raw_rd16(bus, a & !1)?;
            let v = if self.big() { v.swap_bytes() } else { v } as u32;
            Ok(v.rotate_right(8))
        }
    }

    /// LDR value.
    #[inline(always)]
    pub(crate) fn ld32<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        let v = if a & 3 == 0 {
            self.raw_rd32(bus, a)?
        } else {
            return self.ld32_unaligned(bus, a);
        };
        Ok(if self.big() { v.swap_bytes() } else { v })
    }

    #[cold]
    fn ld32_unaligned<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        if self.strict_align {
            return Err(Fault::alignment(a, false));
        }
        if self.unaligned {
            let v = self.raw_rd32_split(bus, a)?;
            Ok(if self.big() { v.swap_bytes() } else { v })
        } else {
            // Legacy (U = 0): the aligned word rotated by the low bits.
            let v = self.raw_rd32(bus, a & !3)?;
            let v = if self.big() { v.swap_bytes() } else { v };
            Ok(v.rotate_right((a & 3) * 8))
        }
    }

    /// Word access that must be word aligned when U or A is set (LDM,
    /// LDRD, SWP, VLDR, RFE); legacy mode ignores the low bits.
    #[inline(always)]
    pub(crate) fn ld32a<B: Bus>(&self, bus: &mut B, a: u32) -> R<u32> {
        let a = self.word_addr(a, false)?;
        let v = self.raw_rd32(bus, a)?;
        Ok(if self.big() { v.swap_bytes() } else { v })
    }

    #[inline(always)]
    pub(crate) fn word_addr(&self, a: u32, write: bool) -> R<u32> {
        if a & 3 != 0 {
            if self.unaligned || self.strict_align {
                return Err(Fault::alignment(a, write));
            }
            return Ok(a & !3);
        }
        Ok(a)
    }

    #[inline(always)]
    pub(crate) fn st8<B: Bus>(&mut self, bus: &mut B, a: u32, v: u32) -> R<()> {
        self.raw_wr8(bus, a, v as u8)
    }

    #[inline(always)]
    pub(crate) fn st16<B: Bus>(&mut self, bus: &mut B, a: u32, v: u32) -> R<()> {
        let v = if self.big() {
            (v as u16).swap_bytes()
        } else {
            v as u16
        };
        if a & 1 == 0 {
            self.raw_wr16(bus, a, v)
        } else {
            self.st16_unaligned(bus, a, v)
        }
    }

    #[cold]
    fn st16_unaligned<B: Bus>(&mut self, bus: &mut B, a: u32, v: u16) -> R<()> {
        if self.strict_align {
            return Err(Fault::alignment(a, true));
        }
        if self.unaligned {
            self.raw_wr16_split(bus, a, v)
        } else {
            self.raw_wr16(bus, a & !1, v)
        }
    }

    /// STR.
    #[inline(always)]
    pub(crate) fn st32<B: Bus>(&mut self, bus: &mut B, a: u32, v: u32) -> R<()> {
        let v = if self.big() { v.swap_bytes() } else { v };
        if a & 3 == 0 {
            self.raw_wr32(bus, a, v)
        } else {
            self.st32_unaligned(bus, a, v)
        }
    }

    #[cold]
    fn st32_unaligned<B: Bus>(&mut self, bus: &mut B, a: u32, v: u32) -> R<()> {
        if self.strict_align {
            return Err(Fault::alignment(a, true));
        }
        if self.unaligned {
            let p = self.fm.wr(a);
            if p != 0 && a & 0xFFF <= 0xFFC {
                self.smc_check(a);
                self.smc_check(a.wrapping_add(3));
                // SAFETY: within the mapped page.
                unsafe { ((p + (a & 0xFFF) as usize) as *mut u32).write_unaligned(v.to_le()) };
                return Ok(());
            }
            self.raw_wr32_split(bus, a, v)
        } else {
            self.raw_wr32(bus, a & !3, v)
        }
    }

    /// Word store with the LDM-class alignment rule.
    #[inline(always)]
    pub(crate) fn st32a<B: Bus>(&mut self, bus: &mut B, a: u32, v: u32) -> R<()> {
        let a = self.word_addr(a, true)?;
        let v = if self.big() { v.swap_bytes() } else { v };
        self.raw_wr32(bus, a, v)
    }

    // ---- exclusives ----

    /// LDREX family: `size` 1, 2, 4 or 8 bytes; must be naturally
    /// aligned. Returns the value (8: low word = the word at `a` in
    /// little-endian order, i.e. Rt's value).
    pub(crate) fn ld_excl<B: Bus>(&mut self, bus: &mut B, a: u32, size: u32) -> R<u64> {
        if a & (size - 1) != 0 {
            return Err(Fault::alignment(a, false));
        }
        let v = match size {
            1 => self.ld8(bus, a)? as u64,
            2 => self.ld16(bus, a)? as u64,
            4 => self.ld32(bus, a)? as u64,
            _ => {
                let raw = self.raw_rd64(bus, a)?;
                let (lo, hi) = (raw as u32, (raw >> 32) as u32);
                if self.big() {
                    (hi.swap_bytes() as u64) << 32 | lo.swap_bytes() as u64
                } else {
                    raw
                }
            }
        };
        self.excl = Some((a, size));
        bus.exclusive_load(self.core_id(), a, size);
        Ok(v)
    }

    fn raw_rd64<B: Bus>(&self, bus: &mut B, a: u32) -> R<u64> {
        let p = self.fm.rd(a);
        if p != 0 {
            // SAFETY: 8-aligned, within the mapped page.
            return Ok(u64::from_le(unsafe {
                ((p + (a & 0xFFF) as usize) as *const u64).read_unaligned()
            }));
        }
        bus.read64(self.core_id(), a)
    }

    fn raw_wr64<B: Bus>(&mut self, bus: &mut B, a: u32, v: u64) -> R<()> {
        self.smc_check(a);
        let p = self.fm.wr(a);
        if p != 0 {
            // SAFETY: as above.
            unsafe { ((p + (a & 0xFFF) as usize) as *mut u64).write_unaligned(v.to_le()) };
            return Ok(());
        }
        bus.write64(self.core_id(), a, v)
    }

    /// STREX family: true when the store happened (status 0).
    pub(crate) fn st_excl<B: Bus>(&mut self, bus: &mut B, a: u32, size: u32, v: u64) -> R<bool> {
        if a & (size - 1) != 0 {
            return Err(Fault::alignment(a, true));
        }
        let open = self.excl == Some((a, size));
        if !open || !bus.exclusive_store(self.core_id(), a, size) {
            self.excl = None;
            return Ok(false);
        }
        match size {
            1 => self.st8(bus, a, v as u32)?,
            2 => self.st16(bus, a, v as u32)?,
            4 => self.st32(bus, a, v as u32)?,
            _ => {
                let (lo, hi) = (v as u32, (v >> 32) as u32);
                let raw = if self.big() {
                    (hi.swap_bytes() as u64) << 32 | lo.swap_bytes() as u64
                } else {
                    v
                };
                self.raw_wr64(bus, a, raw)?;
            }
        }
        self.excl = None;
        Ok(true)
    }
}
