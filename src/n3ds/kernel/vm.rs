//! Process address space: a flat table of 4 KiB pages over `PhysMem`,
//! mirrored into the CPU's fast-memory table, plus the FCRAM page
//! allocator (3dbrew "Memory Management": regular heap from the end of a
//! region growing down, LINEAR heap from its start growing up).

use crate::n3ds::mem::{self, PhysMem};
use aruan_arm11::{Bus, FastMem, Fault, SvcAction, fsr};
use std::sync::Arc;

pub const PAGE: u32 = 0x1000;
const PAGES: usize = 1 << 20;

/// MemoryPermission bits.
pub mod perm {
    pub const NONE: u8 = 0;
    pub const R: u8 = 1;
    pub const W: u8 = 2;
    pub const X: u8 = 4;
    pub const RW: u8 = 3;
    pub const RX: u8 = 5;
}

/// MemoryState values (3dbrew "Memory Management").
pub mod state {
    pub const FREE: u8 = 0;
    pub const RESERVED: u8 = 1;
    pub const IO: u8 = 2;
    pub const STATIC: u8 = 3;
    pub const CODE: u8 = 4;
    pub const PRIVATE: u8 = 5;
    pub const SHARED: u8 = 6;
    pub const CONTINUOUS: u8 = 7;
    pub const ALIASED: u8 = 8;
    pub const ALIAS: u8 = 9;
    pub const ALIAS_CODE: u8 = 10;
    pub const LOCKED: u8 = 11;
}

/// One page table entry: physical page | state << 8 | present << 7 | perm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pte(u32);

impl Pte {
    fn new(pa: u32, st: u8, p: u8, present: bool) -> Pte {
        Pte((pa & !0xFFF) | (st as u32) << 8 | (present as u32) << 7 | (p & 7) as u32)
    }
    pub fn present(self) -> bool {
        self.0 & 0x80 != 0
    }
    pub fn paddr(self) -> u32 {
        self.0 & !0xFFF
    }
    pub fn state(self) -> u8 {
        (self.0 >> 8 & 0xF) as u8
    }
    pub fn perm(self) -> u8 {
        (self.0 & 7) as u8
    }
}

/// What `query` reports for the block holding an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub base: u32,
    pub size: u32,
    pub perm: u8,
    pub state: u8,
}

/// Physical memory plus the (single) process address space.
pub struct Memory {
    pub phys: PhysMem,
    pte: Vec<Pte>,
    fm: Arc<FastMem>,
}

impl Memory {
    pub fn new(phys: PhysMem) -> Memory {
        Memory {
            phys,
            pte: vec![Pte::default(); PAGES],
            fm: Arc::new(FastMem::new()),
        }
    }

    /// The fast-memory table the cores install.
    pub fn fastmem(&self) -> Arc<FastMem> {
        self.fm.clone()
    }

    pub fn pte(&self, va: u32) -> Pte {
        self.pte[(va >> 12) as usize]
    }

    fn sync_fast(&mut self, va: u32) {
        let e = self.pte(va);
        let page = va & !0xFFF;
        if e.present() && e.perm() & perm::R != 0 {
            if let Some(h) = self.phys.host_ptr(e.paddr()) {
                // SAFETY: PhysMem buffers are boxed slices that never move
                // or shrink for the life of `self.phys`; the page lies
                // inside one region (regions are page multiples).
                unsafe {
                    self.fm.map(page, PAGE, h, true, e.perm() & perm::W != 0);
                }
                return;
            }
        }
        self.fm.unmap(page, PAGE);
    }

    /// Map `pages` pages at `va` to physical `pa` (contiguous).
    pub fn map(&mut self, va: u32, pa: u32, pages: u32, p: u8, st: u8) {
        for i in 0..pages {
            let v = va.wrapping_add(i * PAGE);
            self.pte[(v >> 12) as usize] = Pte::new(pa + i * PAGE, st, p, true);
            self.sync_fast(v);
        }
    }

    /// Map a list of (possibly scattered) physical pages at `va`.
    pub fn map_pages(&mut self, va: u32, pas: &[u32], p: u8, st: u8) {
        for (i, &pa) in pas.iter().enumerate() {
            let v = va.wrapping_add(i as u32 * PAGE);
            self.pte[(v >> 12) as usize] = Pte::new(pa, st, p, true);
            self.sync_fast(v);
        }
    }

    pub fn unmap(&mut self, va: u32, pages: u32) {
        for i in 0..pages {
            let v = va.wrapping_add(i * PAGE);
            self.pte[(v >> 12) as usize] = Pte::default();
            self.fm.unmap(v & !0xFFF, PAGE);
        }
    }

    /// Change permission (and optionally state) of mapped pages.
    pub fn protect(&mut self, va: u32, pages: u32, p: u8, st: Option<u8>) {
        for i in 0..pages {
            let v = va.wrapping_add(i * PAGE);
            let e = self.pte(v);
            if e.present() {
                self.pte[(v >> 12) as usize] =
                    Pte::new(e.paddr(), st.unwrap_or(e.state()), p, true);
                self.sync_fast(v);
            }
        }
    }

    /// Physical pages behind `[va, va + pages * PAGE)`; None when any is
    /// unmapped.
    pub fn phys_pages(&self, va: u32, pages: u32) -> Option<Vec<u32>> {
        (0..pages)
            .map(|i| {
                let e = self.pte(va.wrapping_add(i * PAGE));
                e.present().then_some(e.paddr())
            })
            .collect()
    }

    /// True when every page of the range is free (no state).
    pub fn is_free(&self, va: u32, pages: u32) -> bool {
        (0..pages).all(|i| {
            let e = self.pte(va.wrapping_add(i * PAGE));
            !e.present() && e.state() == state::FREE
        })
    }

    /// Physical address and permission of `va`.
    #[inline]
    pub fn translate(&self, va: u32) -> Option<(u32, u8)> {
        let e = self.pte(va);
        e.present().then(|| (e.paddr() | (va & 0xFFF), e.perm()))
    }

    pub fn paddr(&self, va: u32) -> Option<u32> {
        self.translate(va).map(|(p, _)| p)
    }

    /// The block of pages with the same state and permission around `va`.
    pub fn query(&self, va: u32) -> Block {
        let key = |e: Pte| (e.state(), e.perm(), e.present());
        let k = key(self.pte(va));
        let mut lo = (va >> 12) as usize;
        while lo > 0 && key(self.pte[lo - 1]) == k {
            lo -= 1;
        }
        let mut hi = (va >> 12) as usize + 1;
        while hi < PAGES && key(self.pte[hi]) == k {
            hi += 1;
        }
        Block {
            base: (lo as u32) << 12,
            size: ((hi - lo) as u64 * PAGE as u64).min(u32::MAX as u64) as u32,
            perm: k.1,
            state: k.0,
        }
    }

    // ---- kernel-side accesses (no permission checks) ----

    pub fn read8(&self, va: u32) -> Option<u8> {
        self.paddr(va).map(|p| self.phys.read8(p))
    }

    pub fn read16(&self, va: u32) -> Option<u16> {
        if va & 0xFFF > 0xFFE {
            return Some(self.read8(va)? as u16 | (self.read8(va + 1)? as u16) << 8);
        }
        self.paddr(va).map(|p| self.phys.read16(p))
    }

    pub fn read32(&self, va: u32) -> Option<u32> {
        if va & 0xFFF > 0xFFC {
            let mut b = [0; 4];
            return self.read_bytes(va, &mut b).then(|| u32::from_le_bytes(b));
        }
        self.paddr(va).map(|p| self.phys.read32(p))
    }

    pub fn write8(&mut self, va: u32, v: u8) -> bool {
        self.paddr(va).map(|p| self.phys.write8(p, v)).is_some()
    }

    pub fn write16(&mut self, va: u32, v: u16) -> bool {
        self.write_bytes(va, &v.to_le_bytes())
    }

    pub fn write32(&mut self, va: u32, v: u32) -> bool {
        if va & 0xFFF > 0xFFC {
            return self.write_bytes(va, &v.to_le_bytes());
        }
        self.paddr(va).map(|p| self.phys.write32(p, v)).is_some()
    }

    /// Copy guest memory out; false when part of it is unmapped.
    pub fn read_bytes(&self, va: u32, out: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < out.len() {
            let a = va.wrapping_add(done as u32);
            let n = ((PAGE - (a & 0xFFF)) as usize).min(out.len() - done);
            let Some(p) = self.paddr(a) else {
                return false;
            };
            match self.phys.slice(p, n) {
                Some(s) => out[done..done + n].copy_from_slice(s),
                None => return false,
            }
            done += n;
        }
        true
    }

    pub fn read_vec(&self, va: u32, len: usize) -> Option<Vec<u8>> {
        let mut v = vec![0; len];
        self.read_bytes(va, &mut v).then_some(v)
    }

    pub fn write_bytes(&mut self, va: u32, data: &[u8]) -> bool {
        let mut done = 0usize;
        while done < data.len() {
            let a = va.wrapping_add(done as u32);
            let n = ((PAGE - (a & 0xFFF)) as usize).min(data.len() - done);
            let Some(p) = self.paddr(a) else {
                return false;
            };
            match self.phys.slice_mut(p, n) {
                Some(s) => s.copy_from_slice(&data[done..done + n]),
                None => return false,
            }
            done += n;
        }
        true
    }

    /// Fill guest memory with a byte.
    pub fn fill(&mut self, va: u32, len: usize, b: u8) -> bool {
        let mut done = 0usize;
        while done < len {
            let a = va.wrapping_add(done as u32);
            let n = ((PAGE - (a & 0xFFF)) as usize).min(len - done);
            let Some(p) = self.paddr(a) else {
                return false;
            };
            match self.phys.slice_mut(p, n) {
                Some(s) => s.fill(b),
                None => return false,
            }
            done += n;
        }
        true
    }

    /// NUL-terminated string of at most `max` bytes.
    pub fn read_cstr(&self, va: u32, max: usize) -> String {
        let mut s = Vec::new();
        for i in 0..max {
            match self.read8(va.wrapping_add(i as u32)) {
                Some(0) | None => break,
                Some(b) => s.push(b),
            }
        }
        String::from_utf8_lossy(&s).into_owned()
    }
}

/// The CPU's view of memory: pages missing from the fast table come here
/// (unmapped pages, writes to read-only pages).
pub struct CpuBus<'a> {
    pub mem: &'a mut Memory,
}

impl CpuBus<'_> {
    #[inline]
    fn rd(&self, addr: u32) -> Result<u32, Fault> {
        match self.mem.translate(addr) {
            Some((pa, p)) if p & perm::R != 0 => Ok(pa),
            Some(_) => Err(Fault {
                addr,
                status: fsr::PERMISSION_PAGE,
                write: false,
            }),
            None => Err(Fault::translation(addr, false)),
        }
    }

    #[inline]
    fn wr(&self, addr: u32) -> Result<u32, Fault> {
        match self.mem.translate(addr) {
            Some((pa, p)) if p & perm::W != 0 => Ok(pa),
            Some(_) => Err(Fault {
                addr,
                status: fsr::PERMISSION_PAGE,
                write: true,
            }),
            None => Err(Fault::translation(addr, true)),
        }
    }
}

impl Bus for CpuBus<'_> {
    fn read8(&mut self, _: usize, a: u32) -> Result<u8, Fault> {
        let p = self.rd(a)?;
        Ok(self.mem.phys.read8(p))
    }
    fn read16(&mut self, _: usize, a: u32) -> Result<u16, Fault> {
        let p = self.rd(a)?;
        Ok(self.mem.phys.read16(p))
    }
    fn read32(&mut self, _: usize, a: u32) -> Result<u32, Fault> {
        let p = self.rd(a)?;
        Ok(self.mem.phys.read32(p))
    }
    fn write8(&mut self, _: usize, a: u32, v: u8) -> Result<(), Fault> {
        let p = self.wr(a)?;
        self.mem.phys.write8(p, v);
        Ok(())
    }
    fn write16(&mut self, _: usize, a: u32, v: u16) -> Result<(), Fault> {
        let p = self.wr(a)?;
        self.mem.phys.write16(p, v);
        Ok(())
    }
    fn write32(&mut self, _: usize, a: u32, v: u32) -> Result<(), Fault> {
        let p = self.wr(a)?;
        self.mem.phys.write32(p, v);
        Ok(())
    }
    fn fetch32(&mut self, _: usize, a: u32) -> Result<u32, Fault> {
        match self.mem.translate(a) {
            Some((pa, p)) if p & (perm::R | perm::X) != 0 => Ok(self.mem.phys.read32(pa)),
            _ => Err(Fault::translation(a, false)),
        }
    }
    fn svc(&mut self, _: usize, _: u32, _: &mut [u32; 16]) -> SvcAction {
        SvcAction::Exit
    }
}

/// Page allocator over one FCRAM region.
pub struct PageAllocator {
    /// Physical address of the first page.
    pub base: u32,
    used: Vec<bool>,
    in_use: u32,
}

impl PageAllocator {
    pub fn new(base: u32, size: u32) -> PageAllocator {
        PageAllocator {
            base,
            used: vec![false; (size / PAGE) as usize],
            in_use: 0,
        }
    }

    pub fn size(&self) -> u32 {
        self.used.len() as u32 * PAGE
    }

    /// Bytes allocated.
    pub fn used_bytes(&self) -> u32 {
        self.in_use * PAGE
    }

    pub fn free_bytes(&self) -> u32 {
        self.size() - self.used_bytes()
    }

    fn take(&mut self, i: usize) -> u32 {
        self.used[i] = true;
        self.in_use += 1;
        self.base + i as u32 * PAGE
    }

    /// `n` pages from the end of the region downwards (not necessarily
    /// contiguous), returned in ascending virtual order.
    pub fn alloc_scattered(&mut self, n: u32) -> Option<Vec<u32>> {
        if (self.used.len() as u32 - self.in_use) < n {
            return None;
        }
        // Prefer one contiguous run from the top.
        if let Some(p) = self.alloc_contiguous(n, true) {
            return Some((0..n).map(|i| p + i * PAGE).collect());
        }
        let mut out = Vec::with_capacity(n as usize);
        let mut i = self.used.len();
        while out.len() < n as usize && i > 0 {
            i -= 1;
            if !self.used[i] {
                out.push(self.take(i));
            }
        }
        out.sort_unstable();
        Some(out)
    }

    /// `n` contiguous pages, first fit from the bottom (`top` = false) or
    /// last fit from the top.
    pub fn alloc_contiguous(&mut self, n: u32, top: bool) -> Option<u32> {
        let n = n as usize;
        if n == 0 || n > self.used.len() {
            return None;
        }
        let fits = |used: &[bool], s: usize| used[s..s + n].iter().all(|u| !u);
        let start = if top {
            (0..=self.used.len() - n)
                .rev()
                .find(|&s| fits(&self.used, s))
        } else {
            let mut s = 0;
            let mut found = None;
            while s + n <= self.used.len() {
                match self.used[s..s + n].iter().rposition(|u| *u) {
                    None => {
                        found = Some(s);
                        break;
                    }
                    Some(k) => s += k + 1,
                }
            }
            found
        }?;
        for i in start..start + n {
            self.take(i);
        }
        Some(self.base + start as u32 * PAGE)
    }

    pub fn contains(&self, pa: u32) -> bool {
        pa >= self.base && ((pa - self.base) / PAGE) < self.used.len() as u32
    }

    pub fn free(&mut self, pa: u32) {
        if self.contains(pa) {
            let i = ((pa - self.base) / PAGE) as usize;
            if self.used[i] {
                self.used[i] = false;
                self.in_use -= 1;
            }
        }
    }
}

/// Physical address of FCRAM offset `o`.
pub const fn fcram(o: u32) -> u32 {
    mem::FCRAM_BASE + o
}

// ---- savestates ----

impl Memory {
    /// The page table (non-empty entries only). Physical memory is saved
    /// separately.
    pub fn save_map(&self, w: &mut aruan_snap::Writer) {
        let used: Vec<(u32, u32)> = self
            .pte
            .iter()
            .enumerate()
            .filter(|(_, e)| e.0 != 0)
            .map(|(i, e)| (i as u32, e.0))
            .collect();
        w.u32(used.len() as u32);
        for (i, e) in used {
            w.u32(i);
            w.u32(e);
        }
    }

    /// Reads a page table written by `save_map` (nothing is changed yet).
    pub fn read_map(r: &mut aruan_snap::Reader) -> aruan_snap::Result<Vec<(u32, u32)>> {
        let n = r.u32()? as usize;
        if n > PAGES || n.saturating_mul(8) > r.remaining() {
            return Err("savestate page table too large".into());
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let i = r.u32()?;
            let e = r.u32()?;
            if i as usize >= PAGES {
                return Err("savestate page out of range".into());
            }
            v.push((i, e));
        }
        Ok(v)
    }

    /// Replaces the page table and rebuilds the fast-memory table from it.
    pub fn set_map(&mut self, entries: &[(u32, u32)]) {
        self.pte.fill(Pte::default());
        for &(i, e) in entries {
            self.pte[i as usize] = Pte(e);
        }
        for i in 0..PAGES as u32 {
            self.sync_fast(i << 12);
        }
    }
}

impl PageAllocator {
    pub fn save(&self, w: &mut aruan_snap::Writer) {
        w.u32(self.base);
        let bits: Vec<u8> = self.used.iter().map(|&u| u as u8).collect();
        w.bytes(&bits);
    }

    /// The allocation map `save` wrote; the region must be this one.
    pub fn read(&self, r: &mut aruan_snap::Reader) -> aruan_snap::Result<PageAllocator> {
        let base = r.u32()?;
        let bits = r.bytes()?;
        if base != self.base || bits.len() != self.used.len() {
            return Err("savestate memory layout differs".into());
        }
        let used: Vec<bool> = bits.iter().map(|&b| b != 0).collect();
        let in_use = used.iter().filter(|&&u| u).count() as u32;
        Ok(PageAllocator { base, used, in_use })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_translate_and_fastmem() {
        let mut m = Memory::new(PhysMem::new(false));
        m.map(0x0010_0000, fcram(0x1000), 2, perm::RX, state::CODE);
        assert_eq!(m.translate(0x0010_1234), Some((fcram(0x2234), perm::RX)));
        assert!(m.fastmem().read_page(0x0010_0000) != 0);
        assert_eq!(m.fastmem().write_page(0x0010_0000), 0, "RX is not writable");
        assert!(
            m.write32(0x0010_0FFE, 0xA1B2_C3D4),
            "kernel writes ignore perms"
        );
        assert_eq!(
            m.read32(0x0010_0FFE),
            Some(0xA1B2_C3D4),
            "page-crossing access"
        );
        let b = m.query(0x0010_1000);
        assert_eq!(
            (b.base, b.size, b.state),
            (0x0010_0000, 0x2000, state::CODE)
        );
        m.unmap(0x0010_0000, 2);
        assert_eq!(m.translate(0x0010_0000), None);
        assert_eq!(m.fastmem().read_page(0x0010_0000), 0);
    }

    #[test]
    fn cpu_bus_faults_on_permissions() {
        let mut m = Memory::new(PhysMem::new(false));
        m.map(0x1000_0000, fcram(0), 1, perm::R, state::SHARED);
        let mut bus = CpuBus { mem: &mut m };
        assert!(bus.read32(0, 0x1000_0000).is_ok());
        let f = bus.write32(0, 0x1000_0000, 1).unwrap_err();
        assert_eq!(f.status, fsr::PERMISSION_PAGE);
        assert_eq!(
            bus.read8(0, 0x2000_0000).unwrap_err().status,
            fsr::TRANSLATION_PAGE
        );
    }

    #[test]
    fn allocator_linear_bottom_heap_top() {
        let mut a = PageAllocator::new(fcram(0), 16 * PAGE);
        let lin = a.alloc_contiguous(4, false).unwrap();
        assert_eq!(lin, fcram(0));
        let heap = a.alloc_scattered(4).unwrap();
        assert_eq!(heap[0], fcram(12 * PAGE), "heap grows down from the end");
        assert_eq!(a.used_bytes(), 8 * PAGE);
        a.free(fcram(PAGE));
        let lin2 = a.alloc_contiguous(1, false).unwrap();
        assert_eq!(lin2, fcram(PAGE), "first fit reuses the hole");
        assert!(a.alloc_contiguous(9, false).is_none());
        assert_eq!(a.alloc_scattered(8).unwrap().len(), 8);
        assert!(a.alloc_scattered(1).is_none());
    }
}
