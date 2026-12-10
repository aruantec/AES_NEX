//! Reality Signal Processor: scalar unit, vector unit, DMEM/IMEM, the
//! SP registers (0x0404_0000) and DMA.
//!
//! Low-level: games run their own microcode on this interpreter. The
//! scalar unit is the 32-bit MIPS subset of the RSP (no multiply/divide,
//! no 64-bit ops, no exceptions; reserved encodings do nothing), with
//! delay slots and a 12-bit PC that wraps inside IMEM. The vector unit
//! lives in `vector.rs`, vector loads/stores in `lsu.rs`, the divide
//! ROMs in `divide.rs`, DMA in `dma.rs` and the cycle model in
//! `timing.rs`. The RSP clock is 62.5 MHz; `run` takes RSP cycles.

mod block;
mod divide;
mod dma;
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
mod jit;
mod lsu;
mod simd;
mod spin;
mod timing;
mod vector;
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
mod x64;

#[cfg(test)]
mod tests;

use super::mem::{self, Rdram};
use super::rdp::Rdp;

pub use vector::VectorUnit;

/// RSP clock in Hz.
pub const CLOCK_HZ: u32 = 62_500_000;

/// What the RSP reaches outside itself.
pub struct RcpCtx<'a> {
    pub rdram: &'a mut Rdram,
    /// COP0 registers 8-15 are the DPC registers.
    pub rdp: &'a mut Rdp,
    /// MI_INTR bits (`mem::intr`).
    pub mi_intr: &'a mut u32,
}

/// SP_STATUS read-layout bits kept in `Rsp::status`.
pub mod status {
    pub const HALT: u32 = 1 << 0;
    pub const BROKE: u32 = 1 << 1;
    pub const DMA_BUSY: u32 = 1 << 2;
    pub const DMA_FULL: u32 = 1 << 3;
    pub const IO_BUSY: u32 = 1 << 4;
    pub const SSTEP: u32 = 1 << 5;
    pub const INTBREAK: u32 = 1 << 6;
    pub const SIG0: u32 = 1 << 7;
}

/// Values exchanged with compiled code (`jit.rs`).
#[repr(C)]
#[derive(Default)]
pub struct JitIo {
    /// No instruction may start at or after this cycle.
    pub limit: u64,
    /// The run window's end (`limit` is refreshed after COP0 writes).
    pub end: u64,
    /// Current `Blocks::link_gen`.
    pub link_gen: u64,
    /// On return: cycle, last variant finished (0 = none) and next PC.
    pub now: u64,
    pub var: u64,
    pub pc: u32,
    /// `now` minus the model's `last` (constant while compiled code runs).
    pub offset: u64,
}

pub struct Rsp {
    pub dmem: Box<[u8; 4096]>,
    /// Written through `imem_mut` (or DMA), which bump `imem_gen`.
    imem: Box<[u8; 4096]>,
    /// Changes whenever IMEM may have changed (blocks recheck then).
    imem_gen: u64,
    pub gpr: [u32; 32],
    pub vu: Box<VectorUnit>,
    pc: u32,
    /// Address fetched after the instruction at `pc`.
    npc: u32,
    /// The instruction at `pc` sits in a delay slot.
    delay: bool,
    /// HALT, BROKE, SSTEP, INTBREAK and SIG0-7 (read layout).
    status: u32,
    semaphore: bool,
    dma: dma::Dma,
    /// Decoded IMEM words; a slot is re-decoded when its word changes.
    cache: Box<[timing::Info; 1024]>,
    timing: timing::Timing,
    blocks: block::Blocks,
    #[cfg_attr(
        not(all(target_arch = "x86_64", any(windows, target_os = "linux"))),
        allow(dead_code)
    )]
    jit_io: JitIo,
    spin: Box<spin::Spin>,
    /// `run` calls so far (poll loops are only skipped within one).
    runs: u64,
    /// Run straight-line blocks with the memoized cycle model (same
    /// results as stepping; off = the plain interpreter, for reference).
    fast: bool,
    /// RSP cycles elapsed.
    now: u64,
    /// End of the window granted by the last `run`.
    horizon: u64,
    /// Instructions executed (statistics).
    pub retired: u64,
    /// Of those, accounted by poll-loop skipping (statistics).
    pub skipped: u64,
}

#[inline(always)]
fn sext16(v: u32) -> u32 {
    v as u16 as i16 as i32 as u32
}

impl Rsp {
    pub fn new() -> Self {
        Rsp {
            dmem: Box::new([0; 4096]),
            imem: Box::new([0; 4096]),
            imem_gen: 0,
            gpr: [0; 32],
            vu: Box::new(VectorUnit::new()),
            pc: 0,
            npc: 4,
            delay: false,
            status: status::HALT,
            semaphore: false,
            dma: dma::Dma::default(),
            // Seeded with the decoded zero word: a NOP must not match an
            // empty slot's default (register 0 instead of "none").
            cache: Box::new([timing::decode(0); 1024]),
            timing: timing::Timing::default(),
            blocks: block::Blocks::default(),
            jit_io: JitIo::default(),
            spin: Box::default(),
            runs: 0,
            fast: true,
            now: 0,
            horizon: 0,
            retired: 0,
            skipped: 0,
        }
    }

    /// IMEM contents.
    pub fn imem(&self) -> &[u8; 4096] {
        &self.imem
    }

    /// IMEM for writing (the CPU's stores, test setups).
    pub fn imem_mut(&mut self) -> &mut [u8; 4096] {
        self.imem_gen += 1;
        &mut self.imem
    }

    pub fn halted(&self) -> bool {
        self.status & status::HALT != 0
    }

    /// True while the RSP needs clocking: running or a DMA in flight.
    pub fn busy(&self) -> bool {
        !self.halted() || self.dma.busy
    }

    /// Block execution (default on) or the plain interpreter.
    pub fn set_fast(&mut self, on: bool) {
        self.fast = on;
    }

    /// RSP cycles elapsed since power-on.
    pub fn cycles(&self) -> u64 {
        self.now
    }

    fn status_read(&self) -> u32 {
        let mut s = self.status;
        if self.dma.busy {
            s |= status::DMA_BUSY;
        }
        if self.dma.full() {
            s |= status::DMA_FULL;
        }
        s
    }

    fn sync_dma(&mut self, ctx: &mut RcpCtx) {
        if self.dma.next_event() <= self.now {
            // Each transfer on its own: one span over both made a read
            // of textures far below a frame buffer and a write above it
            // look like a write over everything between (the upscaled
            // shadows of those frame buffers then went stale every
            // frame and showed the native pixels).
            let (a, b) = self.dma.spans();
            for (lo, hi, wr) in std::iter::once(a).chain(b) {
                if wr {
                    ctx.rdp.guard_write(lo, hi - lo);
                } else {
                    ctx.rdp.guard_read(lo, hi - lo);
                }
            }
            if self
                .dma
                .advance(self.now, ctx.rdram, &mut self.dmem, &mut self.imem)
            {
                self.imem_gen += 1;
            }
        }
    }

    /// SP register `reg` (0 = MEM_ADDR .. 7 = SEMAPHORE) at 0x0404_0000.
    pub fn read_reg(&mut self, reg: u32, ctx: &mut RcpCtx) -> u32 {
        self.sync_dma(ctx);
        match reg & 7 {
            0 => self.dma.cur.mem_addr,
            1 => self.dma.cur.dram_addr,
            2 | 3 => self.dma.read_len(),
            4 => self.status_read(),
            5 => self.dma.full() as u32,
            6 => self.dma.busy as u32,
            _ => {
                let v = self.semaphore as u32;
                self.semaphore = true;
                v
            }
        }
    }

    pub fn write_reg(&mut self, reg: u32, value: u32, ctx: &mut RcpCtx) {
        self.sync_dma(ctx);
        match reg & 7 {
            0 => self.dma.write_mem_addr(value),
            1 => self.dma.write_dram_addr(value),
            2 => self.dma.write_len(value, false, self.now),
            3 => self.dma.write_len(value, true, self.now),
            4 => self.write_status(value, ctx),
            7 => self.semaphore = false,
            _ => {}
        }
    }

    fn write_status(&mut self, v: u32, ctx: &mut RcpCtx) {
        // (clear bit, set bit, status bit)
        let pair = |s: &mut u32, clr: u32, set: u32, bit: u32| {
            let c = v & (1 << clr) != 0;
            let st = v & (1 << set) != 0;
            if c && !st {
                *s &= !bit;
            } else if st && !c {
                *s |= bit;
            }
        };
        pair(&mut self.status, 0, 1, status::HALT);
        if v & (1 << 2) != 0 {
            self.status &= !status::BROKE;
        }
        let (ci, si) = (v & (1 << 3) != 0, v & (1 << 4) != 0);
        if ci && !si {
            *ctx.mi_intr &= !mem::intr::SP;
        } else if si && !ci {
            *ctx.mi_intr |= mem::intr::SP;
        }
        pair(&mut self.status, 5, 6, status::SSTEP);
        pair(&mut self.status, 7, 8, status::INTBREAK);
        for n in 0..8 {
            pair(&mut self.status, 9 + 2 * n, 10 + 2 * n, status::SIG0 << n);
        }
    }

    /// SP_PC (0x0408_0000).
    pub fn pc(&self) -> u32 {
        self.pc
    }

    /// Write SP_PC: also discards the pipeline (pending branch, latencies).
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc & 0xFFC;
        self.npc = (self.pc + 4) & 0xFFC;
        self.delay = false;
        self.timing.reset();
        // Links record the model's state after a block: no longer true.
        self.blocks.link_from = None;
    }

    /// Run up to `cycles` RSP cycles (stops early on halt/break). DMA
    /// keeps progressing while halted.
    pub fn run(&mut self, cycles: u32, ctx: &mut RcpCtx) {
        self.horizon = self.horizon.max(self.now) + cycles as u64;
        let end = self.horizon;
        self.runs += 1;
        // The block cache leaves `self` while blocks run on it.
        let mut blocks = std::mem::take(&mut self.blocks);
        while self.now < end && self.status & status::HALT == 0 {
            if self.dma.next_event() <= self.now {
                self.sync_dma(ctx);
            }
            if self.fast
                && self.status & status::SSTEP == 0
                && !self.delay
                && self.npc == (self.pc + 4) & 0xFFC
                && self.run_block(&mut blocks, end, ctx)
            {
                // A block's closing COP0 write may have set single-step.
                if self.status & status::SSTEP != 0 {
                    self.status |= status::HALT;
                }
                continue;
            }
            self.step(ctx);
            if self.status & status::SSTEP != 0 {
                self.status |= status::HALT;
            }
        }
        self.blocks = blocks;
        if self.now < end {
            self.now = end;
        }
        self.sync_dma(ctx);
    }

    /// Run the block at `pc` (entered outside a delay slot) until it ends
    /// or `end` is reached; compiled code may run on through linked
    /// blocks. False: nothing ran, step one instruction.
    #[inline(always)]
    fn run_block(&mut self, blocks: &mut block::Blocks, end: u64, ctx: &mut RcpCtx) -> bool {
        let i = blocks.get(self.pc, &self.imem, self.imem_gen);
        if blocks.arena[i].infos.is_empty() {
            blocks.link_from = None;
            return false;
        }
        if blocks.arena[i].polls() {
            self.spin(end);
        }
        let memo = blocks.memo(i, &self.timing);
        let now0 = self.now;
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        {
            let m = &blocks.arena[i].memos[memo];
            let code = m.code;
            let limit = end.min(self.dma.next_event());
            if code != 0 && now0 + (m.budget as u64) < limit {
                let pc = self.pc;
                blocks.link(pc, i, memo);
                if let Some(jit) = blocks.jit.as_ref() {
                    self.jit_io.limit = limit;
                    self.jit_io.end = end;
                    self.jit_io.link_gen = blocks.link_gen;
                    // `now` and the model's `last` advance together.
                    let offset = now0 - self.timing.last;
                    self.jit_io.offset = offset;
                    // SAFETY: `code` is a live variant (its memo is in
                    // the arena); compiled code only touches this Rsp,
                    // the context and the variants' links.
                    unsafe {
                        (jit.enter)(
                            self as *mut Rsp,
                            ctx as *mut RcpCtx as *mut std::ffi::c_void,
                            code,
                            now0,
                        )
                    };
                    let io = &self.jit_io;
                    let var = io.var as *const block::Memo;
                    if var.is_null() {
                        return false;
                    }
                    // SAFETY: compiled code only reports live variants.
                    let last = unsafe { &*var };
                    self.now = io.now;
                    self.pc = io.pc;
                    self.npc = (io.pc + 4) & 0xFFC;
                    self.delay = false;
                    // Compiled code stored the ready times.
                    last.apply_exit(io.now - offset, &mut self.timing);
                    blocks.link_from = Some((var as *mut block::Memo, blocks.link_gen));
                    return true;
                }
            }
        }
        blocks.link_from = None;
        let b = &mut blocks.arena[i];
        let n = b.infos.len();
        let mut before = now0;
        let mut limit = end.min(self.dma.next_event());
        let mut k = 0;
        while k < n {
            if before >= limit {
                if before >= end {
                    break;
                }
                self.now = before;
                self.sync_dma(ctx);
                limit = end.min(self.dma.next_event());
                // A DMA into IMEM may have rewritten the rest of the block.
                if !b.valid_from(k, &self.imem) {
                    break;
                }
            }
            let at = now0 + b.memos_at(memo, k);
            self.now = at;
            before = at;
            let op = b.ops[k];
            let pc = self.pc;
            self.pc = self.npc;
            self.npc = (self.npc + 4) & 0xFFC;
            self.delay = b.infos[k].flags & timing::BRANCH != 0;
            (op.f)(self, op.w, pc, ctx);
            k += 1;
        }
        if k == n {
            b.apply(memo, &mut self.timing);
        } else {
            b.issue_prefix(k, &mut self.timing);
        }
        self.retired += k as u64;
        true
    }

    /// Run until halted (or `limit` cycles pass) — convenience for tests
    /// and tools.
    pub fn run_until_halt(&mut self, limit: u64, ctx: &mut RcpCtx) {
        let mut left = limit;
        while !self.halted() && left > 0 {
            let n = left.min(1 << 20) as u32;
            self.run(n, ctx);
            left -= n as u64;
        }
    }

    #[inline(always)]
    fn fetch(&mut self, pc: u32) -> timing::Info {
        let a = (pc & 0xFFC) as usize;
        let w = u32::from_be_bytes(self.imem[a..a + 4].try_into().unwrap());
        let slot = &mut self.cache[a >> 2];
        if slot.word != w {
            *slot = timing::decode(w);
        }
        *slot
    }

    #[inline(always)]
    fn set(&mut self, r: u32, v: u32) {
        if r != 0 {
            self.gpr[r as usize] = v;
        }
    }

    #[inline(always)]
    fn branch(&mut self, target: u32) {
        self.npc = target & 0xFFC;
    }

    // --- DMEM scalar access (unaligned, wrapping) ---------------------

    #[inline(always)]
    fn ld8(&self, a: u32) -> u32 {
        self.dmem[(a & 0xFFF) as usize] as u32
    }

    #[inline(always)]
    fn ld16(&self, a: u32) -> u32 {
        (self.ld8(a) << 8) | self.ld8(a.wrapping_add(1))
    }

    #[inline(always)]
    fn ld32(&self, a: u32) -> u32 {
        let i = (a & 0xFFF) as usize;
        if i <= 0xFFC {
            u32::from_be_bytes([
                self.dmem[i],
                self.dmem[i + 1],
                self.dmem[i + 2],
                self.dmem[i + 3],
            ])
        } else {
            (self.ld16(a) << 16) | self.ld16(a.wrapping_add(2))
        }
    }

    #[inline(always)]
    fn st8(&mut self, a: u32, v: u32) {
        self.dmem[(a & 0xFFF) as usize] = v as u8;
    }

    #[inline(always)]
    fn st16(&mut self, a: u32, v: u32) {
        self.st8(a, v >> 8);
        self.st8(a.wrapping_add(1), v);
    }

    #[inline(always)]
    fn st32(&mut self, a: u32, v: u32) {
        let i = (a & 0xFFF) as usize;
        if i <= 0xFFC {
            self.dmem[i..i + 4].copy_from_slice(&v.to_be_bytes());
        } else {
            self.st16(a, v >> 16);
            self.st16(a.wrapping_add(2), v);
        }
    }

    // --- COP0 ---------------------------------------------------------

    fn mfc0(&mut self, r: u32, ctx: &mut RcpCtx) -> u32 {
        let r = r & 15;
        if r < 8 {
            self.read_reg(r, ctx)
        } else {
            ctx.rdp.read_reg(r - 8)
        }
    }

    fn mtc0(&mut self, r: u32, v: u32, ctx: &mut RcpCtx) {
        let r = r & 15;
        if r < 8 {
            self.write_reg(r, v, ctx);
        } else {
            ctx.rdp
                .write_reg(r - 8, v, ctx.rdram, &self.dmem, ctx.mi_intr);
        }
    }

    // --- execution ----------------------------------------------------

    /// Execute one instruction and account its cycles.
    #[inline(always)]
    fn step(&mut self, ctx: &mut RcpCtx) {
        let pc = self.pc;
        let info = self.fetch(pc);
        let in_delay = self.delay;
        self.now += self.timing.issue(&info, pc, in_delay);
        self.pc = self.npc;
        self.npc = (self.npc + 4) & 0xFFC;
        self.delay = info.flags & timing::BRANCH != 0;
        self.retired += 1;
        self.execute(info.word, pc, ctx);
    }

    fn execute(&mut self, w: u32, pc: u32, ctx: &mut RcpCtx) {
        self.exec_with(w >> 26, w & 63, w, pc, ctx);
    }

    /// The body of `execute` with the primary opcode and (SPECIAL)
    /// function field passed separately, so the block handlers can fix
    /// them at compile time and keep only their own arm.
    #[inline(always)]
    fn exec_with(&mut self, op: u32, funct: u32, w: u32, pc: u32, ctx: &mut RcpCtx) {
        let rs = (w >> 21) & 31;
        let rt = (w >> 16) & 31;
        let rd = (w >> 11) & 31;
        let s = self.gpr[rs as usize];
        let t = self.gpr[rt as usize];
        let imm = sext16(w);
        let link = (pc + 8) & 0xFFC;
        let btarget = pc.wrapping_add(4).wrapping_add(imm << 2);
        match op {
            0 => {
                let sa = (w >> 6) & 31;
                match funct {
                    0x00 => self.set(rd, t << sa),
                    0x02 => self.set(rd, t >> sa),
                    0x03 => self.set(rd, ((t as i32) >> sa) as u32),
                    0x04 => self.set(rd, t << (s & 31)),
                    0x06 => self.set(rd, t >> (s & 31)),
                    0x07 => self.set(rd, ((t as i32) >> (s & 31)) as u32),
                    0x08 => self.branch(s),
                    0x09 => {
                        self.branch(s);
                        self.set(rd, link);
                    }
                    0x0D => {
                        self.status |= status::HALT | status::BROKE;
                        if self.status & status::INTBREAK != 0 {
                            *ctx.mi_intr |= mem::intr::SP;
                        }
                    }
                    0x20 | 0x21 => self.set(rd, s.wrapping_add(t)),
                    0x22 | 0x23 => self.set(rd, s.wrapping_sub(t)),
                    0x24 => self.set(rd, s & t),
                    0x25 => self.set(rd, s | t),
                    0x26 => self.set(rd, s ^ t),
                    0x27 => self.set(rd, !(s | t)),
                    0x2A => self.set(rd, ((s as i32) < (t as i32)) as u32),
                    0x2B => self.set(rd, (s < t) as u32),
                    _ => {}
                }
            }
            1 => {
                let take = match rt & 0x11 {
                    0x00 | 0x10 => (s as i32) < 0,
                    _ => (s as i32) >= 0,
                };
                if rt & 0x0E == 0 {
                    if rt & 0x10 != 0 {
                        self.set(31, link);
                    }
                    if take {
                        self.branch(btarget);
                    }
                }
            }
            2 => self.branch(w << 2),
            3 => {
                self.branch(w << 2);
                self.set(31, link);
            }
            4 => {
                if s == t {
                    self.branch(btarget)
                }
            }
            5 => {
                if s != t {
                    self.branch(btarget)
                }
            }
            6 => {
                if (s as i32) <= 0 {
                    self.branch(btarget)
                }
            }
            7 => {
                if (s as i32) > 0 {
                    self.branch(btarget)
                }
            }
            8 | 9 => self.set(rt, s.wrapping_add(imm)),
            10 => self.set(rt, ((s as i32) < (imm as i32)) as u32),
            11 => self.set(rt, (s < imm) as u32),
            12 => self.set(rt, s & (w & 0xFFFF)),
            13 => self.set(rt, s | (w & 0xFFFF)),
            14 => self.set(rt, s ^ (w & 0xFFFF)),
            15 => self.set(rt, w << 16),
            16 => match rs {
                0 => {
                    let v = self.mfc0(rd, ctx);
                    self.set(rt, v);
                }
                4 => self.mtc0(rd, t, ctx),
                _ => {}
            },
            18 => {
                if rs & 0x10 != 0 {
                    self.vu.execute(w);
                } else {
                    let e = ((w >> 7) & 15) as usize;
                    match rs {
                        0 => {
                            let hi = self.vu.byte(rd as usize, e) as u32;
                            let lo = self.vu.byte(rd as usize, (e + 1) & 15) as u32;
                            self.set(rt, sext16((hi << 8) | lo));
                        }
                        2 => {
                            let v = self.vu.read_control(rd);
                            self.set(rt, v);
                        }
                        4 => {
                            self.vu.set_byte(rd as usize, e, (t >> 8) as u8);
                            if e < 15 {
                                self.vu.set_byte(rd as usize, e + 1, t as u8);
                            }
                        }
                        6 => self.vu.write_control(rd, t),
                        _ => {}
                    }
                }
            }
            32 => self.set(rt, self.ld8(s.wrapping_add(imm)) as i8 as i32 as u32),
            33 => self.set(rt, sext16(self.ld16(s.wrapping_add(imm)))),
            35 | 39 => self.set(rt, self.ld32(s.wrapping_add(imm))),
            36 => self.set(rt, self.ld8(s.wrapping_add(imm))),
            37 => self.set(rt, self.ld16(s.wrapping_add(imm))),
            40 => self.st8(s.wrapping_add(imm), t),
            41 => self.st16(s.wrapping_add(imm), t),
            43 => self.st32(s.wrapping_add(imm), t),
            50 => lsu::load(&mut self.vu, &self.dmem, w, s),
            58 => lsu::store(&self.vu, &mut self.dmem, w, s),
            _ => {}
        }
    }

    // --- savestates -----------------------------------------------------

    pub fn save(&self, w: &mut aruan_snap::Writer) {
        w.bytes(&self.dmem[..]);
        w.bytes(&self.imem[..]);
        w.u32s(&self.gpr);
        for r in &self.vu.regs {
            w.u16s(r);
        }
        for i in 0..8 {
            w.u64(self.vu.acc(i) as u64);
        }
        w.u16(self.vu.vco());
        w.u16(self.vu.vcc());
        w.u8(self.vu.vce_bits());
        w.u16(self.vu.div.div_in);
        w.bool(self.vu.div.in_loaded);
        w.u16(self.vu.div.div_out);
        w.u32(self.pc);
        w.u32(self.npc);
        w.bool(self.delay);
        w.u32(self.status);
        w.bool(self.semaphore);
        let d = &self.dma;
        w.u32(d.latch_mem);
        w.u32(d.latch_dram);
        save_transfer(w, &d.cur);
        w.u32(d.cur_len_read);
        w.bool(d.busy);
        w.bool(d.pending.is_some());
        save_transfer(w, &d.pending.unwrap_or_default());
        w.u64(d.due);
        w.u64(self.now);
        w.u64(self.horizon);
    }

    pub fn load(&mut self, r: &mut aruan_snap::Reader) -> aruan_snap::Result<()> {
        r.bytes_into(&mut self.dmem[..])?;
        r.bytes_into(&mut self.imem[..])?;
        self.imem_gen += 1;
        let g = r.u32s()?;
        if g.len() != 32 {
            return Err("RSP state: bad GPR count".into());
        }
        self.gpr.copy_from_slice(&g);
        self.gpr[0] = 0;
        for i in 0..32 {
            r.u16s_into(&mut self.vu.regs[i])?;
        }
        for i in 0..8 {
            let a = r.u64()? as i64;
            self.vu.set_acc(i, (a << 16) >> 16);
        }
        let vco = r.u16()?;
        let vcc = r.u16()?;
        let vce = r.u8()?;
        self.vu.set_vco(vco);
        self.vu.set_vcc(vcc);
        self.vu.set_vce(vce);
        self.vu.div.div_in = r.u16()?;
        self.vu.div.in_loaded = r.bool()?;
        self.vu.div.div_out = r.u16()?;
        self.pc = r.u32()? & 0xFFC;
        self.npc = r.u32()? & 0xFFC;
        self.delay = r.bool()?;
        self.status = r.u32()?;
        self.semaphore = r.bool()?;
        self.dma.latch_mem = r.u32()?;
        self.dma.latch_dram = r.u32()?;
        self.dma.cur = load_transfer(r)?;
        self.dma.cur_len_read = r.u32()?;
        self.dma.busy = r.bool()?;
        let has_pending = r.bool()?;
        let p = load_transfer(r)?;
        self.dma.pending = has_pending.then_some(p);
        self.dma.due = r.u64()?;
        self.now = r.u64()?;
        self.horizon = r.u64()?;
        self.timing.reset();
        // Links record the model's state after a block: no longer true.
        self.blocks.link_from = None;
        Ok(())
    }

    // --- debugging --------------------------------------------------------

    /// One-paragraph state summary for debug reports.
    pub fn debug_summary(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let st = self.status_read();
        let _ = writeln!(
            s,
            "RSP pc={:03X} status={:04X}{}{}{} cycles={} retired={}",
            self.pc,
            st,
            if st & status::HALT != 0 { " HALT" } else { "" },
            if st & status::BROKE != 0 {
                " BROKE"
            } else {
                ""
            },
            if self.dma.busy { " DMA" } else { "" },
            self.now,
            self.retired
        );
        for row in 0..4 {
            for c in 0..8 {
                let r = row * 8 + c;
                let _ = write!(s, "r{:02}={:08X} ", r, self.gpr[r]);
            }
            s.push('\n');
        }
        let _ = writeln!(
            s,
            "VCO={:04X} VCC={:04X} VCE={:02X} DMA cur={:?} pending={:?}",
            self.vu.vco(),
            self.vu.vcc(),
            self.vu.vce_bits(),
            self.dma.cur,
            self.dma.pending
        );
        s
    }
}

fn save_transfer(w: &mut aruan_snap::Writer, t: &dma::Transfer) {
    w.bool(t.to_rdram);
    w.u32(t.mem_addr);
    w.u32(t.dram_addr);
    w.u32(t.len);
    w.u32(t.count);
    w.u32(t.skip);
}

fn load_transfer(r: &mut aruan_snap::Reader) -> aruan_snap::Result<dma::Transfer> {
    Ok(dma::Transfer {
        to_rdram: r.bool()?,
        mem_addr: r.u32()? & 0x1FF8,
        dram_addr: r.u32()? & 0x00FF_FFF8,
        len: r.u32()? & 0xFF8,
        count: r.u32()? & 0xFF,
        skip: r.u32()? & 0xFF8,
    })
}

impl Default for Rsp {
    fn default() -> Self {
        Self::new()
    }
}
