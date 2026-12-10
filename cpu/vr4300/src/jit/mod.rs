//! Dynamic recompiler: MIPS blocks become x86-64 code (`compile`),
//! cached by (virtual address, mode) and chained to each other; this
//! module owns the code cache, the dispatcher that runs it, and the
//! helper the generated code calls for everything it leaves to the
//! interpreter.
//!
//! Results are those of the interpreter, cycle for cycle: blocks only
//! run whole when they fit before the run's end and the timer (else the
//! interpreter steps), interrupts are taken between blocks (they can
//! only become pending through a helper, which then leaves the block),
//! and every exception, COP0 access and unusual access is the
//! interpreter's own code.
//!
//! Code memory: blocks keyed by virtual address carry their physical
//! page; a write to a page holding code (CPU store, or another unit's
//! DMA reported by `Bus::take_written_pages`) drops its blocks and
//! unlinks every jump into them. Only RAM is compiled; code elsewhere
//! (SP memory, ROM, the boot vector) is interpreted. Blocks reached
//! through the TLB are checked against the current mapping on every
//! entry and never chained to.

mod compile;
mod exec_mem;
mod x64;

use crate::mmu::Access;
use crate::{Bus, FastRam, Vr4300};
use compile::{
    Cfg, NextPc, R_IDLE, R_IO, R_LOOP, R_NORMAL, R_PANIC, ST_AFTER, ST_AFTER_IO, ST_CONT, ST_PANIC,
    ST_PCSET,
};
pub use exec_mem::ExecMem;
use std::any::Any;
use std::collections::HashMap;
use x64::{Alu, Asm, R, m};

/// Why `Vr4300::run_jit` returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitExit {
    /// The cycle budget is used up.
    Budget,
    /// A store reached a device (interrupt lines may have moved).
    Io,
    /// A short backward jump landed (a possible idle loop; see
    /// `run_jit`'s `loop_span`).
    Loop,
}

/// Counters for profiling.
#[derive(Clone, Copy, Debug, Default)]
pub struct JitStats {
    pub blocks: u64,
    pub flushes: u64,
    pub invalidations: u64,
    /// DMA writes that dropped compiled code.
    pub dma_invalidations: u64,
    pub entries: u64,
    pub steps: u64,
    pub helper_calls: u64,
    pub runs: u64,
    pub idle_passes: u64,
}

pub(crate) const TABLE_SIZE: usize = 4096;
/// RAM pages tracked for code (4 KiB each): 16 MiB.
const PAGES: usize = 4096;
/// Code is flagged per chunk of RAM (128 bytes): data stored next to
/// code only reaches the slow path when it shares a chunk.
pub(crate) const CHUNK_SHIFT: u8 = 7;
const CHUNKS: usize = (PAGES * 4096) >> CHUNK_SHIFT;
const CODE_SIZE: usize = 64 << 20;
/// Landings between loop yields (when the caller watches loops).
const LAND_EVERY: u32 = 32;
const NONE: u32 = u32::MAX;

/// Mode bits a block is compiled for.
pub(crate) mod mode {
    /// 64-bit operations allowed.
    pub const OPS64: u8 = 1;
    /// COP1 usable.
    pub const CU1: u8 = 2;
    /// Status.FR.
    pub const FR: u8 = 4;
    /// Kernel mode, 32-bit addressing, no watchpoint: KSEG0/KSEG1
    /// accesses may go straight to RAM.
    pub const FAST: u8 = 8;
}

/// Shared with generated code (offsets in `layout`).
#[repr(C)]
pub(crate) struct Ctx {
    deadline: u64,
    jtarget: u64,
    table: *mut Entry,
    ram_base: *mut u8,
    /// Accesses below this RAM offset may be done inline (0 = none).
    fast_len: u32,
    rg_lo: u32,
    rg_span: u32,
    wg_lo: u32,
    wg_span: u32,
    land: u32,
    exit_site: u32,
    cond: u32,
    /// MXCSR for FPU fast paths: round to nearest, all masked, flags clear.
    mxcsr: u32,
    /// MXCSR after an operation (its flags).
    mxcsr_out: u32,
    /// Self-loop fixed-point check: the block whose previous pass
    /// left idle_regs (1 = none).
    idle_va: u64,
    idle_regs: [u64; 32],
    // Used by the helpers only.
    cpu: *mut Vr4300,
    bus: *mut (),
    jit: *mut Jit,
    /// `cpu.cycles` as last reported to the bus.
    reported: u64,
    /// RAM size for classifying accesses (0 = no RAM view).
    ram_len: u32,
    addr_mask: u32,
    ram_live: bool,
    /// One byte per RAM chunk: nonzero = compiled code lives there.
    pages: [u8; CHUNKS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    va: u64,
    code: u64,
}

pub(crate) mod layout {
    use super::Ctx;
    use crate::Vr4300;
    use core::mem::offset_of;

    pub const GPR: i32 = offset_of!(Vr4300, gpr) as i32;
    pub const HI: i32 = offset_of!(Vr4300, hi) as i32;
    pub const LO: i32 = offset_of!(Vr4300, lo) as i32;
    pub const PC: i32 = offset_of!(Vr4300, pc) as i32;
    pub const CYCLES: i32 = offset_of!(Vr4300, cycles) as i32;
    pub const INSTRET: i32 = offset_of!(Vr4300, instret) as i32;
    pub const FPR: i32 = offset_of!(Vr4300, fpr) as i32;
    pub const FCR31: i32 = offset_of!(Vr4300, fcr31) as i32;

    pub const DEADLINE: i32 = offset_of!(Ctx, deadline) as i32;
    pub const JTARGET: i32 = offset_of!(Ctx, jtarget) as i32;
    pub const TABLE: i32 = offset_of!(Ctx, table) as i32;
    pub const RAM_BASE: i32 = offset_of!(Ctx, ram_base) as i32;
    pub const FAST_LEN: i32 = offset_of!(Ctx, fast_len) as i32;
    pub const RG_LO: i32 = offset_of!(Ctx, rg_lo) as i32;
    pub const RG_SPAN: i32 = offset_of!(Ctx, rg_span) as i32;
    pub const WG_LO: i32 = offset_of!(Ctx, wg_lo) as i32;
    pub const WG_SPAN: i32 = offset_of!(Ctx, wg_span) as i32;
    pub const LAND: i32 = offset_of!(Ctx, land) as i32;
    pub const EXIT_SITE: i32 = offset_of!(Ctx, exit_site) as i32;
    pub const MXCSR: i32 = offset_of!(Ctx, mxcsr) as i32;
    pub const MXCSR_OUT: i32 = offset_of!(Ctx, mxcsr_out) as i32;
    pub const IDLE_VA: i32 = offset_of!(Ctx, idle_va) as i32;
    pub const IDLE_REGS: i32 = offset_of!(Ctx, idle_regs) as i32;
    pub const COND: i32 = offset_of!(Ctx, cond) as i32;
    pub const PAGES: i32 = offset_of!(Ctx, pages) as i32;
}

struct Block {
    va: u64,
    pa: u32,
    mode: u8,
    /// Code address; 0 = interpret this address.
    entry: u64,
    cost: u64,
    alive: bool,
    /// Reached without the TLB: may be chained to and put in the table.
    direct: bool,
    /// Instructions one pass executes (self-loops).
    ninstr: u64,
    /// End of the RAM the block was compiled from.
    pa_end: u32,
    /// Hash of the instruction bytes it was compiled from.
    src_hash: u64,
    /// Exit sites jumping straight here.
    incoming: Vec<u32>,
}

struct Site {
    owner: u32,
    /// Code offset of the exit jump's rel32.
    rel: usize,
    /// Its unlinked target.
    stub: u64,
    target: u64,
    linked: bool,
}

type EnterFn = unsafe extern "sysv64" fn(*mut Vr4300, *mut Ctx, u64) -> u32;

pub(crate) struct Jit {
    ctx: Box<Ctx>,
    mem: ExecMem,
    enter: u64,
    epilogue: u64,
    exit_dec: u64,
    exit_stub: u64,
    descs: Vec<compile::Desc>,
    /// Scratch for Bus::take_written.
    written: Vec<(u32, u32)>,
    code_start: usize,
    cursor: usize,
    blocks: Vec<Block>,
    /// (virtual address, physical address, mode) -> block. A virtual
    /// page the TLB maps to different frames keeps a block per frame.
    map: HashMap<(u64, u32, u8), u32>,
    page_blocks: Vec<Vec<u32>>,
    sites: Vec<Site>,
    table: Box<[Entry]>,
    tab_ids: Box<[u32]>,
    table_mode: u8,
    /// Address of the helper the code was generated for (one per bus
    /// type).
    helper: u64,
    loop_span: u64,
    pub(crate) max_instrs: usize,
    panic: Option<Box<dyn Any + Send>>,
    pub(crate) stats: JitStats,
}

// SAFETY: the raw pointers in `Ctx` are only set and used during a
// `run`, on the calling thread; the code memory is owned.
unsafe impl Send for Jit {}

/// FNV-1a over instruction words.
fn word_hash(words: &[u32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &w in words {
        h = (h ^ w as u64).wrapping_mul(0x100_0000_01B3);
    }
    h
}

/// Is this ERET (COP0 CO, funct 0x18)?
fn is_eret(w: u32) -> bool {
    w >> 26 == 0x10 && (w >> 25) & 1 == 1 && w & 0x3F == 0x18
}

fn mode_of(cpu: &Vr4300) -> u8 {
    let mut md = 0;
    if cpu.ops64 {
        md |= mode::OPS64;
    }
    if cpu.status & crate::status::CU1 != 0 {
        md |= mode::CU1;
    }
    if cpu.fr {
        md |= mode::FR;
    }
    if cpu.ring == 0 && !cpu.addr64 && !cpu.watch_on {
        md |= mode::FAST;
    }
    md
}

/// KSEG0/KSEG1 address in 32-bit kernel mode: no TLB involved.
fn unmapped(va: u64, md: u8) -> bool {
    md & mode::FAST != 0 && va == va as u32 as i32 as i64 as u64 && (va as u32) >> 30 == 2
}

const F_IO_READ: u32 = 1;
const F_IO_STORE: u32 = 2;
const F_RAM: u32 = 4;
const F_INVAL: u32 = 8;

/// The bus as the interpreter sees it under the JIT: notes what kind of
/// memory each access reached and drops code on written RAM pages.
struct Tracked<'a, B: Bus> {
    bus: &'a mut B,
    jit: *mut Jit,
    flags: u32,
}

impl<B: Bus> Tracked<'_, B> {
    #[inline]
    fn note(&mut self, pa: u32, len: u32, store: bool) {
        // SAFETY: the Jit outlives the run; no reference to it is live
        // across this call.
        let jit = unsafe { &mut *self.jit };
        let a = pa & jit.ctx.addr_mask;
        if a >= jit.ctx.ram_len {
            self.flags |= if store { F_IO_STORE } else { F_IO_READ };
            return;
        }
        self.flags |= F_RAM;
        if store
            && jit.ctx.pages[(a >> CHUNK_SHIFT) as usize & (CHUNKS - 1)] != 0
            && jit.invalidate_range(a, len, false)
        {
            self.flags |= F_INVAL;
        }
    }
}

impl<B: Bus> Bus for Tracked<'_, B> {
    fn fetch(&mut self, pa: u32) -> u32 {
        self.bus.fetch(pa)
    }
    fn read32(&mut self, pa: u32) -> u32 {
        self.note(pa, 4, false);
        self.bus.read32(pa)
    }
    fn read64(&mut self, pa: u32) -> u64 {
        self.note(pa, 8, false);
        self.bus.read64(pa)
    }
    fn write32(&mut self, pa: u32, v: u32, mask: u32) {
        self.note(pa & !3, 4, true);
        self.bus.write32(pa, v, mask);
    }
    fn write64(&mut self, pa: u32, v: u64, mask: u64) {
        self.note(pa & !7, 8, true);
        self.bus.write64(pa, v, mask);
    }
}

/// The generated code's way back into the interpreter: run the
/// instruction of descriptor `di` and settle the block's accounting.
/// Returns 0 to go on in the code, else 1 + the reason to leave (the PC
/// is then stored).
unsafe extern "sysv64" fn helper<B: Bus>(ctx: *mut Ctx, di: u32) -> u32 {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: called from generated code during `Jit::run`, which set
        // these pointers.
        unsafe { slow_path::<B>(ctx, di) }
    }));
    match r {
        Ok(s) => s,
        Err(p) => {
            // SAFETY: as above.
            unsafe { (*(*ctx).jit).panic = Some(p) };
            R_PANIC + 1
        }
    }
}

unsafe fn slow_path<B: Bus>(ctx: *mut Ctx, di: u32) -> u32 {
    // SAFETY: the run's pointers; the generated code is suspended.
    let d = unsafe { (&(*(*ctx).jit).descs)[di as usize] };
    let cpu = unsafe { &mut *(*ctx).cpu };
    // The instructions before it, as far as the code has not counted them.
    cpu.cycles += d.pend.0;
    cpu.instret += d.pend.1;
    let st = unsafe { interp_one::<B>(ctx, d.w, d.cur, d.ds) };
    let cpu = unsafe { &mut *(*ctx).cpu };
    let settle = |cpu: &mut Vr4300| {
        cpu.cycles += d.cost - d.xtra;
        cpu.instret += 1;
    };
    match st {
        ST_PANIC => return R_PANIC + 1,
        ST_PCSET => {
            settle(cpu);
            return R_NORMAL + 1;
        }
        _ => {}
    }
    let deadline = unsafe { (*ctx).deadline };
    if st != ST_CONT || d.ender || cpu.cycles + d.rest - d.xtra > deadline {
        settle(cpu);
        cpu.pc = match d.next {
            NextPc::Static(v) => v,
            NextPc::Cond { taken, fall } => {
                if unsafe { (*ctx).cond } & 0xFF != 0 {
                    taken
                } else {
                    fall
                }
            }
            NextPc::Jt => unsafe { (*ctx).jtarget },
        };
        return if st == ST_AFTER_IO {
            R_IO + 1
        } else {
            R_NORMAL + 1
        };
    }
    // Back to the code's bookkeeping.
    cpu.cycles -= d.pend.0 + d.xtra;
    cpu.instret -= d.pend.1;
    0
}

unsafe fn interp_one<B: Bus>(ctx: *mut Ctx, w: u32, cur: u64, ds: bool) -> u32 {
    // SAFETY: the run's pointers; the generated code is suspended.
    let (cpu, bus, jit) = unsafe { (&mut *(*ctx).cpu, &mut *((*ctx).bus as *mut B), (*ctx).jit) };
    unsafe { (*jit).stats.helper_calls += 1 };
    // SAFETY: as above.
    let reported = unsafe { &mut (*ctx).reported };
    if cpu.cycles != *reported {
        bus.advance(cpu.cycles - *reported);
        *reported = cpu.cycles;
    }
    cpu.pc = cur.wrapping_add(4);
    cpu.next_pc = cur.wrapping_add(8);
    cpu.delay_slot = false;
    cpu.extra = 0;
    let mut t = Tracked { bus, jit, flags: 0 };
    let r = cpu.execute(&mut t, w, cur);
    let mut st = ST_CONT;
    match r {
        Err(e) => {
            cpu.raise(e, cur, ds);
            st = ST_PCSET;
        }
        Ok(()) => {
            if is_eret(w) {
                st = ST_PCSET;
            }
        }
    }
    cpu.gpr[0] = 0;
    cpu.cycles += cpu.extra as u64;
    let f = t.flags;
    let bus = t.bus;
    cpu.cycles += bus.take_stall() as u64;
    // SAFETY: as above.
    unsafe { (*jit).after_access(bus, f) };
    if st == ST_PCSET {
        st
    } else if f & F_IO_STORE != 0 {
        ST_AFTER_IO
    } else if f & (F_IO_READ | F_INVAL) != 0 {
        ST_AFTER
    } else {
        st
    }
}

impl Jit {
    pub(crate) fn new() -> Option<Box<Jit>> {
        let mem = ExecMem::new(CODE_SIZE)?;
        let mut a = Asm::new();
        // enter(cpu = rdi, ctx = rsi, code = rdx)
        for r in [R::Rbx, R::Rbp, R::R12, R::R13, R::R14, R::R15] {
            a.push(r);
        }
        a.alu_ri(Alu::Sub, true, R::Rsp, 8);
        // The host's MXCSR is kept in the alignment slot (FPU fast paths
        // load their own).
        a.stmxcsr(m(R::Rsp, 0));
        a.mov_rr(true, R::Rbx, R::Rdi);
        a.mov_rr(true, R::Rbp, R::Rsi);
        a.mov_rm(true, R::R15, m(R::Rbp, layout::RAM_BASE));
        a.jmp_r(R::Rdx);
        let epi = a.pos();
        a.ldmxcsr(m(R::Rsp, 0));
        a.alu_ri(Alu::Add, true, R::Rsp, 8);
        for r in [R::R15, R::R14, R::R13, R::R12, R::Rbp, R::Rbx] {
            a.pop(r);
        }
        a.ret();
        // The empty-table target: leave with the PC already stored.
        let exit = a.pos();
        a.mov_ri(R::Rax, R_NORMAL as u64);
        let back = a.pos();
        a.buf.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        // The helper said leave: eax = 1 + reason.
        let exit_dec = a.pos();
        a.alu_ri(Alu::Sub, false, R::Rax, 1);
        let back2 = a.pos();
        a.buf.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        a.finish();
        for b in [back, back2] {
            let rel = epi as i64 - (b as i64 + 5);
            a.buf[b + 1..b + 5].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        let mut mem = mem;
        mem.write(0, &a.buf);
        let base = mem.base();
        // All-zero is a valid Ctx (null pointers, zero counters); the
        // chunk table is too large to build on the stack.
        // SAFETY: every field of Ctx is an integer, bool or raw pointer.
        let mut ctx: Box<Ctx> = unsafe { Box::<Ctx>::new_zeroed().assume_init() };
        ctx.land = u32::MAX;
        ctx.exit_site = NONE;
        ctx.mxcsr = 0x1F80;
        ctx.idle_va = 1;
        ctx.addr_mask = u32::MAX;
        let exit_stub = base + exit as u64;
        let mut j = Box::new(Jit {
            ctx,
            mem,
            enter: base,
            epilogue: base + epi as u64,
            exit_dec: base + exit_dec as u64,
            exit_stub,
            code_start: a.buf.len().next_multiple_of(64),
            cursor: 0,
            blocks: Vec::new(),
            map: HashMap::new(),
            page_blocks: vec![Vec::new(); PAGES],
            sites: Vec::new(),
            descs: Vec::new(),
            written: Vec::new(),
            table: vec![
                Entry {
                    va: 1,
                    code: exit_stub
                };
                TABLE_SIZE
            ]
            .into_boxed_slice(),
            tab_ids: vec![NONE; TABLE_SIZE].into_boxed_slice(),
            table_mode: 0,
            helper: 0,
            loop_span: 0,
            max_instrs: compile::MAX_INSTRS,
            panic: None,
            stats: JitStats::default(),
        });
        j.cursor = j.code_start;
        j.ctx.table = j.table.as_mut_ptr();
        Some(j)
    }

    /// Drop all generated code.
    pub(crate) fn flush(&mut self) {
        self.cursor = self.code_start;
        self.blocks.clear();
        self.map.clear();
        for p in self.page_blocks.iter_mut() {
            p.clear();
        }
        self.ctx.pages.fill(0);
        self.sites.clear();
        self.descs.clear();
        self.clear_table();
        self.stats.flushes += 1;
    }

    fn clear_table(&mut self) {
        for e in self.table.iter_mut() {
            *e = Entry {
                va: 1,
                code: self.exit_stub,
            };
        }
        self.tab_ids.fill(NONE);
    }

    fn patch(&mut self, rel_off: usize, to: u64) {
        let rel = to as i64 - (self.mem.base() as i64 + rel_off as i64 + 4);
        self.mem.write(rel_off, &(rel as i32).to_le_bytes());
    }

    fn invalidate_block(&mut self, id: u32) {
        let b = &mut self.blocks[id as usize];
        if !b.alive {
            return;
        }
        b.alive = false;
        let (va, pa, md) = (b.va, b.pa, b.mode);
        let incoming = std::mem::take(&mut b.incoming);
        if self.map.get(&(va, pa, md)) == Some(&id) {
            self.map.remove(&(va, pa, md));
        }
        let i = ((va >> 2) as usize) & (TABLE_SIZE - 1);
        if self.tab_ids[i] == id {
            self.table[i] = Entry {
                va: 1,
                code: self.exit_stub,
            };
            self.tab_ids[i] = NONE;
        }
        for s in incoming {
            let site = &mut self.sites[s as usize];
            if site.linked {
                site.linked = false;
                let (rel, stub) = (site.rel, site.stub);
                self.patch(rel, stub);
            }
        }
        self.stats.invalidations += 1;
    }

    /// RAM bytes `[a, a+len)` were written: drop the blocks compiled
    /// from them. Returns whether there were any.
    /// With erify, blocks whose instruction bytes are unchanged stay
    /// (DMA reports can be wider than what was written).
    pub(crate) fn invalidate_range(&mut self, a: u32, len: u32, verify: bool) -> bool {
        let end = a + len.max(1);
        let first = (a >> 12) as usize;
        let last = ((end - 1) >> 12) as usize;
        let mut any = false;
        for p in first..=last.min(PAGES - 1) {
            let list = std::mem::take(&mut self.page_blocks[p]);
            if list.is_empty() {
                continue;
            }
            let mut keep = Vec::with_capacity(list.len());
            for id in list {
                let b = &self.blocks[id as usize];
                if !b.alive {
                    continue;
                }
                if b.pa < end && a < b.pa_end && !(verify && self.unchanged(id)) {
                    self.invalidate_block(id);
                    any = true;
                } else {
                    keep.push(id);
                }
            }
            // Re-flag the page's chunks from what is left.
            let c0 = (p << 12) >> CHUNK_SHIFT;
            self.ctx.pages[c0..c0 + (4096 >> CHUNK_SHIFT)].fill(0);
            for &id in &keep {
                let b = &self.blocks[id as usize];
                for c in (b.pa >> CHUNK_SHIFT)..=((b.pa_end - 1) >> CHUNK_SHIFT) {
                    self.ctx.pages[c as usize] = 1;
                }
            }
            self.page_blocks[p] = keep;
        }
        any
    }

    /// The block's instruction bytes still read as when it was compiled.
    fn unchanged(&self, id: u32) -> bool {
        let b = &self.blocks[id as usize];
        if b.entry == 0 || !self.ctx.ram_live || b.pa_end > self.ctx.ram_len {
            return false;
        }
        // SAFETY: inside the RAM view the bus handed us for this run.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.ctx.ram_base.add(b.pa as usize),
                (b.pa_end - b.pa) as usize,
            )
        };
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
            .collect();
        word_hash(&words) == b.src_hash
    }

    /// Take the RAM view (inline access window, RDP guards).
    fn apply_ram(&mut self, fr: Option<FastRam>) {
        let c = &mut self.ctx;
        match fr {
            Some(f) => {
                c.ram_live = true;
                c.ram_base = f.base;
                c.ram_len = f.len;
                c.addr_mask = f.addr_mask;
                let cap = (PAGES * 4096) as u32;
                c.fast_len = if f.observe { 0 } else { f.len.min(cap) & !7 };
                c.rg_lo = f.read_guard.0;
                c.rg_span = f.read_guard.1.saturating_sub(f.read_guard.0);
                c.wg_lo = f.write_guard.0;
                c.wg_span = f.write_guard.1.saturating_sub(f.write_guard.0);
            }
            None => {
                c.ram_live = false;
                c.ram_len = 0;
                c.fast_len = 0;
            }
        }
    }

    /// After an access the interpreter made for us: other units may have
    /// written RAM (DMA started by a register access), and the guards
    /// may have shrunk.
    fn after_access<B: Bus>(&mut self, bus: &mut B, f: u32) {
        if f & (F_IO_READ | F_IO_STORE) != 0 {
            self.poll_written(bus);
        }
        if f & (F_RAM | F_IO_STORE) != 0 && self.ctx.ram_live {
            let fr = bus.fast_ram();
            self.apply_ram(fr);
        }
    }

    fn poll_written<B: Bus>(&mut self, bus: &mut B) {
        let mut ranges = std::mem::take(&mut self.written);
        bus.take_written(&mut ranges);
        for &(a, len) in &ranges {
            let ram = self.ctx.ram_len.min((PAGES * 4096) as u32);
            if a < ram && self.invalidate_range(a, len.min(ram - a), true) {
                self.stats.dma_invalidations += 1;
            }
        }
        ranges.clear();
        self.written = ranges;
    }
    /// One interpreter step (with the bus told the time and RAM writes
    /// tracked). Some(Io) when it stored to a device.
    fn step_one<B: Bus>(&mut self, cpu: &mut Vr4300, bus: &mut B) -> Option<JitExit> {
        if cpu.cycles != self.ctx.reported {
            bus.advance(cpu.cycles - self.ctx.reported);
            self.ctx.reported = cpu.cycles;
        }
        let me: *mut Jit = self;
        let mut t = Tracked {
            bus,
            jit: me,
            flags: 0,
        };
        cpu.step(&mut t);
        let f = t.flags;
        let bus = t.bus;
        let s = bus.take_stall();
        if s != 0 {
            cpu.stall(s);
        }
        self.stats.steps += 1;
        self.after_access(bus, f);
        (f & F_IO_STORE != 0).then_some(JitExit::Io)
    }

    fn compile_block<B: Bus>(&mut self, bus: &mut B, va: u64, pa: u32, md: u8) -> u32 {
        let page_end = (pa | 0xFFF) + 1;
        let n = (((page_end - pa) / 4) as usize).min(compile::MAX_INSTRS + 1);
        let words: Vec<u32> = (0..n as u32).map(|i| bus.fetch(pa + 4 * i)).collect();
        let cfg = Cfg {
            mode: md,
            epilogue: self.epilogue,
            exit_dec: self.exit_dec,
            helper: self.helper,
            loop_span: self.loop_span,
            max_instrs: self.max_instrs,
        };
        let out = compile::compile(&words, va, &cfg);
        let id = self.blocks.len() as u32;
        let mut blk = Block {
            va,
            pa,
            mode: md,
            entry: 0,
            cost: u64::MAX,
            alive: true,
            direct: unmapped(va, md),
            ninstr: 0,
            pa_end: pa + 8,
            src_hash: 0,
            incoming: Vec::new(),
        };
        if let Some(out) = out {
            let size = out.code.len().next_multiple_of(16);
            if self.cursor + size > self.mem.size() {
                self.flush();
                return self.compile_block(bus, va, pa, md);
            }
            let base = self.mem.base() + self.cursor as u64;
            let mut code = out.code;
            for (pos, target) in out.ext {
                let rel = target as i64 - (base as i64 + pos as i64 + 4);
                code[pos..pos + 4].copy_from_slice(&(rel as i32).to_le_bytes());
            }
            let first_desc = self.descs.len() as u32;
            for &(pos, local) in &out.desc_fix {
                code[pos..pos + 4].copy_from_slice(&(first_desc + local).to_le_bytes());
            }
            self.descs.extend_from_slice(&out.descs);
            let first_site = self.sites.len() as u32;
            for (i, s) in out.sites.iter().enumerate() {
                let sid = first_site + i as u32;
                code[s.imm..s.imm + 4].copy_from_slice(&sid.to_le_bytes());
                self.sites.push(Site {
                    owner: id,
                    rel: self.cursor + s.rel,
                    stub: base + s.stub as u64,
                    target: s.target,
                    linked: false,
                });
            }
            self.mem.write(self.cursor, &code);
            self.cursor += size;
            blk.entry = base;
            blk.cost = out.cost;
            blk.ninstr = out.ninstr;
            blk.pa_end = pa + 4 * out.ninstr as u32;
            blk.src_hash = word_hash(&words[..out.ninstr as usize]);
            self.stats.blocks += 1;
        }
        let p = (pa >> 12) as usize;
        self.page_blocks[p].push(id);
        for c in (pa >> CHUNK_SHIFT)..=((blk.pa_end - 1) >> CHUNK_SHIFT) {
            self.ctx.pages[c as usize] = 1;
        }
        self.blocks.push(blk);
        self.map.insert((va, pa, md), id);
        id
    }

    pub(crate) fn run<B: Bus>(
        &mut self,
        cpu: &mut Vr4300,
        bus: &mut B,
        budget: u64,
        span: u64,
    ) -> JitExit {
        let helper_addr = helper::<B> as *const () as usize as u64;
        if self.helper != helper_addr || (span != 0 && span != self.loop_span) {
            self.flush();
            self.helper = helper_addr;
            if span != 0 {
                self.loop_span = span;
            }
        }
        let end = cpu.cycles.saturating_add(budget);
        let fr = bus.fast_ram();
        self.apply_ram(fr);
        self.poll_written(bus);
        let observe = fr.is_some_and(|f| f.observe);
        self.ctx.land = if span == 0 {
            u32::MAX
        } else if observe {
            1
        } else {
            LAND_EVERY
        };
        self.ctx.cpu = cpu;
        self.ctx.bus = bus as *mut B as *mut ();
        let me: *mut Jit = self;
        self.ctx.jit = me;
        self.ctx.reported = cpu.cycles;
        let enter: EnterFn = unsafe { std::mem::transmute(self.enter as usize) };
        let mut last_site = NONE;
        let exit = loop {
            if cpu.cycles >= end {
                break JitExit::Budget;
            }
            if cpu.cycles >= cpu.next_timer {
                cpu.timer_check();
            }
            let pc = cpu.pc;
            if cpu.irq || cpu.delay_slot || pc & 3 != 0 || !self.ctx.ram_live {
                last_site = NONE;
                if let Some(x) = self.step_one(cpu, bus) {
                    break x;
                }
                continue;
            }
            let md = mode_of(cpu);
            let pa = match cpu.translate(pc, Access::Fetch) {
                Ok(pa) => pa,
                Err(_) => {
                    last_site = NONE;
                    if let Some(x) = self.step_one(cpu, bus) {
                        break x;
                    }
                    continue;
                }
            };
            let pa_ram = pa & self.ctx.addr_mask;
            if pa_ram >= self.ctx.ram_len.min((PAGES * 4096) as u32) || pa != pa_ram {
                last_site = NONE;
                if let Some(x) = self.step_one(cpu, bus) {
                    break x;
                }
                continue;
            }
            if self.table_mode != md {
                self.clear_table();
                self.table_mode = md;
            }
            let ti = ((pc >> 2) as usize) & (TABLE_SIZE - 1);
            let id = if self.table[ti].va == pc && self.tab_ids[ti] != NONE {
                self.tab_ids[ti]
            } else {
                let found = self.map.get(&(pc, pa, md)).copied();
                let id = match found {
                    Some(id) => id,
                    None => {
                        let flushes = self.stats.flushes;
                        let id = self.compile_block(bus, pc, pa, md);
                        if self.stats.flushes != flushes {
                            last_site = NONE;
                        }
                        id
                    }
                };
                let b = &self.blocks[id as usize];
                if b.direct && b.entry != 0 {
                    self.table[ti] = Entry {
                        va: pc,
                        code: b.entry,
                    };
                    self.tab_ids[ti] = id;
                }
                id
            };
            let (entry, cost, direct) = {
                let b = &self.blocks[id as usize];
                (b.entry, b.cost, b.direct)
            };
            let deadline = end.min(cpu.next_timer - 1);
            if entry == 0 || cpu.cycles.saturating_add(cost) > deadline {
                last_site = NONE;
                if let Some(x) = self.step_one(cpu, bus) {
                    break x;
                }
                continue;
            }
            if last_site != NONE && direct {
                let s = &self.sites[last_site as usize];
                if s.target == pc && !s.linked && self.blocks[s.owner as usize].alive {
                    let rel = s.rel;
                    self.sites[last_site as usize].linked = true;
                    self.blocks[id as usize].incoming.push(last_site);
                    self.patch(rel, entry);
                }
            }
            self.ctx.deadline = deadline;
            self.ctx.exit_site = NONE;
            self.stats.entries += 1;
            // SAFETY: `entry` is a live block for this bus type and mode;
            // ctx/cpu pointers are valid for the call.
            let reason = unsafe { enter(cpu, &mut *self.ctx, entry) };
            cpu.next_pc = cpu.pc.wrapping_add(4);
            last_site = self.ctx.exit_site;
            match reason {
                R_NORMAL => {}
                R_IO => break JitExit::Io,
                R_LOOP => break JitExit::Loop,
                R_PANIC => break JitExit::Budget,
                R_IDLE => {
                    // A self-loop at a fixed point: account its passes up
                    // to the deadline (the dispatcher runs the rest).
                    if let Some(&lid) = self.map.get(&(cpu.pc, pa, md)) {
                        let b = &self.blocks[lid as usize];
                        let room = self.ctx.deadline.saturating_sub(cpu.cycles);
                        let k = room / b.cost;
                        if k > 0 {
                            cpu.skip(k * b.cost, k * b.ninstr);
                            self.stats.idle_passes += k;
                        }
                    }
                }
                _ => unreachable!("bad exit reason {reason}"),
            }
        };
        if cpu.cycles != self.ctx.reported {
            bus.advance(cpu.cycles - self.ctx.reported);
            self.ctx.reported = cpu.cycles;
        }
        self.ctx.cpu = std::ptr::null_mut();
        self.ctx.bus = std::ptr::null_mut();
        exit
    }

    pub(crate) fn take_panic(&mut self) -> Option<Box<dyn Any + Send>> {
        self.panic.take()
    }
}
