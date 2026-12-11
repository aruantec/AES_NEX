//! The kernel's state: memory, objects, handles, threads, the event
//! queue, and the process-memory system calls.

use super::object::*;
use super::thread::{Ev, Thread};
use super::trace::Trace;
use super::vm::{self, Memory, PAGE, PageAllocator, perm, state};
use super::{TICKS_PER_SEC, result};
use crate::n3ds::loader::Source;
use crate::n3ds::mem::{FCRAM_BASE, PhysMem};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::PathBuf;

pub const HEAP_BASE: u32 = 0x0800_0000;
pub const HEAP_END: u32 = 0x1000_0000;
pub const SHARED_BASE: u32 = 0x1000_0000;
pub const SHARED_END: u32 = 0x1400_0000;
pub const LINEAR_OLD: u32 = 0x1400_0000;
pub const LINEAR_NEW: u32 = 0x3000_0000;
pub const VRAM_VA: u32 = 0x1F00_0000;
pub const DSP_VA: u32 = 0x1FF0_0000;
pub const CONFIG_VA: u32 = 0x1FF8_0000;
pub const SHARED_PAGE_VA: u32 = 0x1FF8_1000;
pub const TLS_VA: u32 = 0x1FF8_2000;
pub const TLS_SIZE: u32 = 0x200;
/// IPC command buffer offset in the TLS.
pub const CMD_BUF: u32 = 0x80;
/// Receive static buffer descriptors offset in the TLS.
pub const STATIC_BUFS: u32 = 0x180;

/// What the services need to know about the running title.
#[derive(Default)]
pub struct TitleInfo {
    pub program_id: u64,
    pub product_code: String,
    pub name: String,
    /// RomFS level 3 (what the application reads through SelfNCCH).
    pub romfs: Option<Source>,
    /// The ExeFS (SelfNCCH ExeFS file access: icon, banner, logo).
    pub exefs: Option<crate::n3ds::loader::ExeFs>,
    /// SMDH region lockout bits (bit 0 JPN, 1 USA, 2 EUR, 3 AUS, 4 CHN,
    /// 5 KOR, 6 TWN), 0 when unknown.
    pub region_bits: u32,
    pub extdata_id: u64,
    pub save_size: u64,
    /// Host directory for save data / extdata / SD card.
    pub save_root: PathBuf,
    /// Services the ExHeader allows.
    pub services: Vec<String>,
}

/// The (single) application process.
#[derive(Default)]
pub struct Process {
    pub pid: u32,
    pub obj: ObjId,
    pub linear_base: u32,
    pub ideal_core: usize,
    pub exited: bool,
    /// svcBreak or a fatal problem stopped the process.
    pub stop: Option<String>,
    pub created_tick: u64,
}

pub struct Kernel {
    pub mem: Memory,
    /// APPLICATION memory region.
    pub app_heap: PageAllocator,
    /// BASE region (kernel and HLE service allocations).
    pub sys_heap: PageAllocator,
    /// SYSTEM region (between APPLICATION and BASE): blocks system
    /// modules share with applications at fixed addresses (shared font).
    pub system_region: PageAllocator,
    pub app_mem_type: u32,
    pub objects: Objects,
    pub handles: HandleTable,
    pub threads: Vec<Thread>,
    /// Current emulated time (CPU ticks) of whatever is executing.
    pub time: u64,
    pub(crate) queue: BinaryHeap<Reverse<(u64, u64, Ev)>>,
    pub(crate) seq: u64,
    pub proc: Process,
    pub info: TitleInfo,
    pub trace: Trace,
    /// Thread slot running on each core.
    pub current: [Option<usize>; 2],
    pub(crate) next_thread_id: u32,
    pub(crate) tls_slots: Vec<bool>,
    pub config_pa: u32,
    pub shared_page_pa: u32,
    pub new_3ds: bool,
    /// Host clock at boot (Unix milliseconds) the emulated RTC starts from.
    pub boot_unix_ms: u64,
    pub resource_limit: Option<ObjId>,
}

impl Kernel {
    pub fn new(new_3ds: bool, app_mem_type: u32) -> Kernel {
        let phys = PhysMem::new(new_3ds);
        let fcram = phys.fcram.len() as u32;
        let app_size = match app_mem_type {
            2 => 0x0600_0000,
            3 => 0x0500_0000,
            4 => 0x0480_0000,
            5 => 0x0200_0000,
            6 | 8 if new_3ds => 0x07C0_0000,
            7 if new_3ds => 0x0B20_0000,
            _ => 0x0400_0000,
        };
        let base_size = if new_3ds { 0x0200_0000 } else { 0x0140_0000 };
        let mut k = Kernel {
            mem: Memory::new(phys),
            app_heap: PageAllocator::new(FCRAM_BASE, app_size),
            sys_heap: PageAllocator::new(FCRAM_BASE + fcram - base_size, base_size),
            system_region: PageAllocator::new(FCRAM_BASE + app_size, fcram - app_size - base_size),
            app_mem_type,
            objects: Objects::default(),
            handles: HandleTable::new(),
            threads: Vec::new(),
            time: 0,
            queue: BinaryHeap::new(),
            seq: 0,
            proc: Process::default(),
            info: TitleInfo::default(),
            trace: Trace::default(),
            current: [None, None],
            next_thread_id: 0x10,
            tls_slots: Vec::new(),
            config_pa: 0,
            shared_page_pa: 0,
            new_3ds,
            boot_unix_ms: 0,
            resource_limit: None,
        };
        k.proc.pid = 0x26;
        k.proc.linear_base = LINEAR_NEW;
        k.proc.obj = k.objects.create(KObject::Process);
        k.setup_system_pages();
        k
    }

    pub fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    pub fn ns_to_ticks(ns: i64) -> u64 {
        if ns <= 0 {
            return 0;
        }
        ((ns as u128 * TICKS_PER_SEC as u128) / 1_000_000_000) as u64
    }

    // ---- objects and handles ----

    /// New object + a handle to it.
    pub fn create_handle(&mut self, obj: KObject) -> (u32, ObjId) {
        let id = self.objects.create(obj);
        (self.handles.insert(id), id)
    }

    /// A handle to an existing object (takes a new reference).
    pub fn add_handle(&mut self, id: ObjId) -> u32 {
        self.objects.retain(id);
        self.handles.insert(id)
    }

    /// Object behind a handle, pseudo handles included.
    pub fn resolve(&self, h: u32, cur_thread: Option<usize>) -> Option<ObjId> {
        match h {
            CURRENT_THREAD => cur_thread.map(|t| self.threads[t].obj),
            CURRENT_PROCESS => Some(self.proc.obj),
            _ => self.handles.get(h),
        }
    }

    pub fn close_handle(&mut self, h: u32) -> bool {
        match self.handles.remove(h) {
            Some(id) => {
                self.release(id);
                true
            }
            None => false,
        }
    }

    /// Drop a reference; frees what the object owned when it was the last.
    pub fn release(&mut self, id: ObjId) {
        if let Some(obj) = self.objects.release(id) {
            if let KObject::SharedMemory(s) = obj {
                // Blocks the kernel allocated go back to their heap.
                for p in s.pages {
                    if s.name != "app" {
                        self.sys_heap.free(p);
                        self.system_region.free(p);
                    }
                }
            }
        }
    }

    pub fn new_event(&mut self, reset: ResetType, name: &'static str) -> ObjId {
        self.objects.create(KObject::Event(Event {
            signaled: false,
            reset,
            name,
        }))
    }

    /// A memory block allocated from the BASE region (HLE services).
    pub fn new_shared_memory(
        &mut self,
        size: u32,
        other_perm: u8,
        name: &'static str,
    ) -> Option<ObjId> {
        let pa = self.sys_heap.alloc_contiguous(size.div_ceil(PAGE), true)?;
        Some(self.shared_memory_at(pa, size, other_perm, name))
    }

    /// A memory block at the start of the SYSTEM region (where the system
    /// keeps the shared font).
    pub fn new_system_shared_memory(
        &mut self,
        size: u32,
        other_perm: u8,
        name: &'static str,
    ) -> Option<ObjId> {
        let pa = self
            .system_region
            .alloc_contiguous(size.div_ceil(PAGE), false)?;
        Some(self.shared_memory_at(pa, size, other_perm, name))
    }

    /// Address a block mapped with address 0 gets: its place in the
    /// original LINEAR mapping (FCRAM + 0x14000000 - 0x20000000).
    pub fn linear_old_address(pa: u32) -> u32 {
        LINEAR_OLD + (pa - FCRAM_BASE)
    }

    fn shared_memory_at(
        &mut self,
        pa: u32,
        size: u32,
        other_perm: u8,
        name: &'static str,
    ) -> ObjId {
        let pages = size.div_ceil(PAGE);
        if let Some(s) = self.mem.phys.slice_mut(pa, (pages * PAGE) as usize) {
            s.fill(0);
        }
        self.objects.create(KObject::SharedMemory(SharedMem {
            pages: (0..pages).map(|i| pa + i * PAGE).collect(),
            size,
            owner_perm: perm::RW,
            other_perm,
            mapped_at: None,
            name,
        }))
    }

    pub fn shared(&self, id: ObjId) -> Option<&SharedMem> {
        match self.objects.get(id)? {
            KObject::SharedMemory(s) => Some(s),
            _ => None,
        }
    }

    /// Physical address of byte `off` of a memory block.
    pub fn shm_pa(&self, id: ObjId, off: u32) -> Option<u32> {
        self.shared(id)?.paddr(off)
    }

    pub fn shm_read8(&self, id: ObjId, off: u32) -> u8 {
        self.shm_pa(id, off).map_or(0, |p| self.mem.phys.read8(p))
    }
    pub fn shm_read32(&self, id: ObjId, off: u32) -> u32 {
        self.shm_pa(id, off).map_or(0, |p| self.mem.phys.read32(p))
    }
    pub fn shm_write8(&mut self, id: ObjId, off: u32, v: u8) {
        if let Some(p) = self.shm_pa(id, off) {
            self.mem.phys.write8(p, v);
        }
    }
    pub fn shm_write32(&mut self, id: ObjId, off: u32, v: u32) {
        if let Some(p) = self.shm_pa(id, off) {
            self.mem.phys.write32(p, v);
        }
    }
    pub fn shm_write64(&mut self, id: ObjId, off: u32, v: u64) {
        self.shm_write32(id, off, v as u32);
        self.shm_write32(id, off + 4, (v >> 32) as u32);
    }
    pub fn shm_write16(&mut self, id: ObjId, off: u32, v: u16) {
        if let Some(p) = self.shm_pa(id, off) {
            self.mem.phys.write16(p, v);
        }
    }

    // ---- system pages ----

    fn setup_system_pages(&mut self) {
        let pa = self
            .sys_heap
            .alloc_contiguous(2, true)
            .expect("BASE region");
        self.config_pa = pa;
        self.shared_page_pa = pa + PAGE;
        self.mem.map(CONFIG_VA, pa, 1, perm::R, state::STATIC);
        self.mem
            .map(SHARED_PAGE_VA, pa + PAGE, 1, perm::R, state::SHARED);
        // VRAM and DSP RAM, as the GPU / DSP see them.
        self.mem.map(
            VRAM_VA,
            crate::n3ds::mem::VRAM_BASE,
            (crate::n3ds::mem::VRAM_SIZE as u32) / PAGE,
            perm::RW,
            state::STATIC,
        );
        self.mem.map(
            DSP_VA,
            crate::n3ds::mem::DSP_BASE,
            (crate::n3ds::mem::DSP_SIZE as u32) / PAGE,
            perm::RW,
            state::STATIC,
        );
        super::shared::write_config_memory(self);
        super::shared::update_shared_page(self);
    }

    // ---- TLS ----

    /// Reserve a thread-local storage block (0x200 bytes), mapping its
    /// page on first use.
    pub fn alloc_tls(&mut self) -> Option<u32> {
        let i = match self.tls_slots.iter().position(|u| !u) {
            Some(i) => i,
            None => {
                self.tls_slots.push(false);
                self.tls_slots.len() - 1
            }
        };
        let va = TLS_VA + i as u32 * TLS_SIZE;
        if self.mem.translate(va).is_none() {
            let pa = self.sys_heap.alloc_contiguous(1, true)?;
            self.mem.map(va & !0xFFF, pa, 1, perm::RW, state::LOCKED);
            self.mem.phys.slice_mut(pa, PAGE as usize)?.fill(0);
        }
        self.tls_slots[i] = true;
        self.mem.fill(va, TLS_SIZE as usize, 0);
        Some(va)
    }

    pub fn free_tls(&mut self, va: u32) {
        let i = ((va - TLS_VA) / TLS_SIZE) as usize;
        if let Some(s) = self.tls_slots.get_mut(i) {
            *s = false;
        }
    }

    // ---- process memory ----

    fn zero_pages(&mut self, pas: &[u32]) {
        for &p in pas {
            if let Some(s) = self.mem.phys.slice_mut(p, PAGE as usize) {
                s.fill(0);
            }
        }
    }

    /// Map a new private region of `size` bytes at `va` from the
    /// application heap (code, stack).
    pub fn map_private(&mut self, va: u32, size: u32, p: u8, st: u8) -> Result<Vec<u32>, u32> {
        let pages = size.div_ceil(PAGE);
        let pas = self
            .app_heap
            .alloc_scattered(pages)
            .ok_or(result::OUT_OF_MEMORY)?;
        self.zero_pages(&pas);
        self.mem.map_pages(va, &pas, p, st);
        Ok(pas)
    }

    /// svcControlMemory. Returns the output address.
    pub fn control_memory(
        &mut self,
        op: u32,
        addr0: u32,
        addr1: u32,
        size: u32,
        p: u32,
    ) -> Result<u32, u32> {
        if addr0 & 0xFFF != 0 || addr1 & 0xFFF != 0 {
            return Err(result::MISALIGNED_ADDRESS);
        }
        if size & 0xFFF != 0 {
            return Err(result::MISALIGNED_SIZE);
        }
        let pages = size / PAGE;
        let p8 = (p & 7) as u8;
        let p8 = if p8 & perm::W != 0 && p8 & perm::R == 0 {
            p8 & !perm::W
        } else {
            p8
        };
        let linear = op & 0x10000 != 0;
        match op & 0xFF {
            3 => {
                if linear {
                    let pa = self
                        .app_heap
                        .alloc_contiguous(pages.max(1), false)
                        .ok_or(result::OUT_OF_MEMORY)?;
                    let va = self.proc.linear_base + (pa - FCRAM_BASE);
                    let pas: Vec<u32> = (0..pages).map(|i| pa + i * PAGE).collect();
                    self.zero_pages(&pas);
                    self.mem.map(va, pa, pages, perm::RW, state::CONTINUOUS);
                    Ok(va)
                } else {
                    if addr0 < HEAP_BASE
                        || addr0.wrapping_add(size) > HEAP_END
                        || addr0 + size < addr0
                    {
                        return Err(result::INVALID_ADDRESS);
                    }
                    if !self.mem.is_free(addr0, pages) {
                        return Err(result::INVALID_ADDRESS_STATE);
                    }
                    self.map_private(addr0, size, perm::RW, state::PRIVATE)?;
                    Ok(addr0)
                }
            }
            1 => {
                for i in 0..pages {
                    let va = addr0 + i * PAGE;
                    let e = self.mem.pte(va);
                    if e.present() {
                        if matches!(e.state(), state::PRIVATE | state::CONTINUOUS) {
                            self.app_heap.free(e.paddr());
                        }
                        self.mem.unmap(va, 1);
                    }
                }
                Ok(addr0)
            }
            4 => {
                let src = self
                    .mem
                    .phys_pages(addr1, pages)
                    .ok_or(result::INVALID_ADDRESS_STATE)?;
                if !self.mem.is_free(addr0, pages) {
                    return Err(result::INVALID_ADDRESS_STATE);
                }
                self.mem.map_pages(addr0, &src, p8, state::ALIAS);
                self.mem
                    .protect(addr1, pages, perm::NONE, Some(state::ALIASED));
                Ok(addr0)
            }
            5 => {
                self.mem.unmap(addr0, pages);
                self.mem
                    .protect(addr1, pages, perm::RW, Some(state::PRIVATE));
                Ok(addr0)
            }
            6 => {
                self.mem.protect(addr0, pages, p8, None);
                Ok(addr0)
            }
            _ => Err(result::INVALID_ENUM),
        }
    }

    /// Free virtual range of `pages` in `[lo, hi)`.
    pub fn find_free(&self, lo: u32, hi: u32, pages: u32) -> Option<u32> {
        let mut va = lo;
        while va + pages * PAGE <= hi {
            if self.mem.is_free(va, pages) {
                return Some(va);
            }
            va += PAGE;
        }
        None
    }

    /// svcMapMemoryBlock.
    pub fn map_memory_block(&mut self, id: ObjId, addr: u32, p: u32) -> Result<u32, u32> {
        let (pages, size) = match self.shared(id) {
            Some(s) => (s.pages.clone(), s.size),
            None => return Err(result::INVALID_HANDLE),
        };
        let n = size.div_ceil(PAGE);
        let contiguous = pages.windows(2).all(|w| w[1] == w[0] + PAGE);
        let addr = if addr == 0 {
            let lin = pages
                .first()
                .filter(|&&p| contiguous && p >= FCRAM_BASE)
                .map(|&p| Self::linear_old_address(p));
            match lin {
                Some(a) if self.mem.is_free(a, n) => a,
                _ => self
                    .find_free(SHARED_BASE, SHARED_END, n)
                    .ok_or(result::OUT_OF_MEMORY)?,
            }
        } else {
            addr
        };
        if addr & 0xFFF != 0 {
            return Err(result::MISALIGNED_ADDRESS);
        }
        let mut p8 = (p & 7) as u8;
        if p8 == 0 || p == 0x1000_0000 {
            p8 = perm::RW;
        }
        self.mem
            .map_pages(addr, &pages, p8 & perm::RW, state::SHARED);
        if let Some(KObject::SharedMemory(s)) = self.objects.get_mut(id) {
            s.mapped_at = Some(addr);
        }
        Ok(addr)
    }

    pub fn unmap_memory_block(&mut self, id: ObjId, addr: u32) -> Result<(), u32> {
        let size = self.shared(id).ok_or(result::INVALID_HANDLE)?.size;
        self.mem.unmap(addr, size.div_ceil(PAGE));
        if let Some(KObject::SharedMemory(s)) = self.objects.get_mut(id) {
            s.mapped_at = None;
        }
        Ok(())
    }

    /// svcCreateMemoryBlock over existing application memory.
    pub fn create_memory_block(
        &mut self,
        addr: u32,
        size: u32,
        mine: u32,
        other: u32,
    ) -> Result<ObjId, u32> {
        if addr == 0 {
            // Applications may not let the kernel allocate the block.
            return Err(0xD920_07EA);
        }
        if addr & 0xFFF != 0 {
            return Err(result::MISALIGNED_ADDRESS);
        }
        let pages = self
            .mem
            .phys_pages(addr, size.div_ceil(PAGE))
            .ok_or(result::INVALID_ADDRESS_STATE)?;
        Ok(self.objects.create(KObject::SharedMemory(SharedMem {
            pages,
            size,
            owner_perm: (mine & 7) as u8,
            other_perm: (other & 7) as u8,
            mapped_at: Some(addr),
            name: "app",
        })))
    }

    /// Physical address of a guest virtual address, for DMA-capable
    /// memory (linear heap, VRAM, DSP RAM).
    pub fn dma_paddr(&self, va: u32) -> Option<u32> {
        self.mem.paddr(va)
    }

    /// Bytes of the application region in use.
    pub fn app_used(&self) -> u32 {
        self.app_heap.used_bytes()
    }
}

/// FCRAM region helper for tests.
pub fn fcram(o: u32) -> u32 {
    vm::fcram(o)
}
