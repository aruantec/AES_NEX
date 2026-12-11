//! The system bus: the physical memory map, the RCP's interface units
//! (MI, VI, AI, PI, RI, SI) and the event timing that drives them. Time
//! is counted in CPU cycles (93.75 MHz); the RCP runs at 62.5 MHz.

use super::ai::Ai;
use super::cart::{Cart, Tv};
use super::mem::{RDRAM_SIZE, Rdram, intr};
use super::pif::Pif;
use super::rdp::Rdp;
use super::rsp::{RcpCtx, Rsp};
use super::save::SaveMem;
use super::vi::Vi;
use aruan_snap::{Reader, Result as SnapResult, Writer};

pub const CPU_HZ: f64 = 93_750_000.0;

/// MI_VERSION: RSP, RDP, RAC and IO versions of a retail RCP.
const MI_VERSION: u32 = 0x0202_0102;

/// IS-Viewer debug port (development cartridges): a text buffer in the
/// cartridge's upper address space.
const ISV_BASE: u32 = 0x13FF_0000;
const ISV_SIZE: usize = 0x1_0000;

/// SI DMA duration (64 bytes through the PIF, joybus included).
const SI_DMA_CYCLES: u64 = 6000;

/// Scheduled events.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ev {
    Line = 0,
    Ai = 1,
    Pi = 2,
    Si = 3,
}
pub const EVENTS: usize = 4;

pub struct Bus {
    pub now: u64,
    pub events: [u64; EVENTS],
    pub rdram: Rdram,
    pub rsp: Rsp,
    pub rdp: Rdp,
    pub cart: Cart,
    pub save: SaveMem,
    pub pif: Pif,
    pub vi: Vi,
    pub ai: Ai,
    // MI
    pub mi_mode: u32,
    pub mi_intr: u32,
    pub mi_mask: u32,
    // PI
    pub pi_dram: u32,
    pub pi_cart: u32,
    pub pi_dom: [[u32; 4]; 2],
    pub pi_status: u32,
    pub pi_latch: u32,
    pub pi_io_until: u64,
    // SI
    pub si_dram: u32,
    pub si_status: u32,
    /// Pending SI DMA: true = PIF → RDRAM.
    si_to_rdram: bool,
    // RI + RDRAM registers
    pub ri: [u32; 8],
    pub rdram_regs: super::ri::RdramRegs,
    // Debug output (IS-Viewer)
    pub isv: Vec<u8>,
    pub log: String,
    /// What the CPU sees at the reset vector (`boot::stub`).
    pub pif_rom: Vec<u32>,
    // Frame pacing
    pub frame_done: bool,
    pub mpal: bool,
    /// RSP cycles owed (CPU cycles not yet given to the RSP).
    pub rsp_debt: u64,
    pub stats: Stats,
    /// Debug: record register accesses (`trace_io`).
    pub io_trace: Option<Vec<(u64, bool, u32, u32)>>,
    pub trace_range: (u32, u32),
    /// Wall-clock profile (ns): [RSP catch-up incl. RDP, events incl.
    /// VI scan-out, VI scan-out, RDP in RSP catch-ups].
    pub prof: [u64; 4],
    /// Fill `prof` (wall-clock timing per slice costs a little).
    pub profile: bool,
    /// The 6105 IPL3's RSP task is still to come (`boot`).
    pub boot_rsp_hle: bool,
    /// CPU cycles the current access stalled the CPU (taken by the run
    /// loop after each instruction and given to `Vr4300::stall`).
    pub stall: u32,
    /// Idle-loop probe: while `Probe::Watching`, any CPU store or any
    /// load whose value could change before the next event demotes it
    /// to `Probe::Spoiled`.
    pub probe: Probe,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Probe {
    Off,
    Watching,
    Spoiled,
}

/// CPU stall of a read from an RCP register (the uncached round trip
/// through the RCP's bus).
pub const REG_READ_STALL: u32 = 22;

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub pi_dmas: u64,
    pub si_dmas: u64,
    pub ai_buffers: u64,
    pub vi_intrs: u64,
    pub sp_starts: u64,
    pub dp_writes: u64,
}

impl Bus {
    pub fn new(cart: Cart, save: SaveMem) -> Bus {
        let pal = cart.tv == Tv::Pal;
        let mpal = cart.tv == Tv::Mpal;
        Bus {
            now: 0,
            events: [u64::MAX; EVENTS],
            rdram: Rdram::new(),
            rsp: Rsp::new(),
            rdp: Rdp::new(),
            save,
            pif: Pif::new(),
            vi: Vi::new(pal),
            ai: Ai::new(),
            mi_mode: 0,
            mi_intr: 0,
            mi_mask: 0,
            pi_dram: 0,
            pi_cart: 0,
            pi_dom: [[0x40, 0x12, 0x07, 0x03]; 2],
            pi_status: 0,
            pi_latch: 0,
            pi_io_until: 0,
            si_dram: 0,
            si_status: 0,
            si_to_rdram: false,
            ri: [0; 8],
            rdram_regs: super::ri::RdramRegs::new(),
            isv: vec![0; ISV_SIZE],
            log: String::new(),
            pif_rom: Vec::new(),
            frame_done: false,
            mpal,
            rsp_debt: 0,
            stats: Stats::default(),
            io_trace: None,
            trace_range: (0x03F0_0000, 0x04FF_FFFF),
            prof: [0; 4],
            profile: false,
            boot_rsp_hle: false,
            stall: 0,
            probe: Probe::Off,
            cart,
        }
    }

    /// Rasterize on a worker thread (identical results; see
    /// `rdp::worker`).
    pub fn set_rdp_threaded(&mut self, on: bool) {
        self.rdp.set_threaded(on, &mut self.rdram);
    }

    /// The CPU's interrupt line 2 (the RCP).
    pub fn rcp_irq(&self) -> bool {
        self.mi_intr & self.mi_mask & 0x3F != 0
    }

    pub fn schedule(&mut self, ev: Ev, at: u64) {
        self.events[ev as usize] = at;
    }

    pub fn next_event(&self) -> u64 {
        *self.events.iter().min().unwrap()
    }

    /// CPU cycles per VI line.
    pub fn line_cycles(&self) -> u64 {
        let hz = self.vi.vi_hz(self.mpal);
        (self.vi.line_clocks() as f64 * CPU_HZ / hz) as u64
    }

    /// Fire every event due at `now`.
    pub fn run_events(&mut self) {
        loop {
            let (i, &t) = self
                .events
                .iter()
                .enumerate()
                .min_by_key(|&(_, t)| *t)
                .unwrap();
            if t > self.now {
                break;
            }
            self.events[i] = u64::MAX;
            match i {
                0 => self.vi_line(t),
                1 => self.ai_done(t),
                2 => self.pi_done(),
                _ => self.si_done(),
            }
        }
    }

    fn vi_line(&mut self, t: u64) {
        self.vi.line += 1;
        if self.vi.line >= self.vi.field_lines() {
            self.vi.line = 0;
            let t0 = std::time::Instant::now();
            // Upscaled: from the RDP's shadow of the frame buffer.
            if !self.vi.scan_out_upscaled(&mut self.rdp, &self.rdram) {
                // Scan out what the RDP worker has finished; only when the
                // picture depends on bytes it may still draw, wait for it.
                let safe = match self.vi.source_span() {
                    Some((lo, hi)) => self.rdp.current_before(lo, hi),
                    None => u32::MAX,
                };
                if !self.vi.scan_out_before(&self.rdram, safe) {
                    if let Some((lo, hi)) = self.vi.source_span() {
                        self.rdp.guard_read(lo, hi - lo);
                    }
                    self.vi.scan_out(&self.rdram);
                }
                if self.vi.scale > 1 {
                    self.vi.upscale_native();
                    self.vi.hi_fields[1] += 1;
                }
            } else {
                self.vi.hi_fields[0] += 1;
            }
            self.prof[2] += t0.elapsed().as_nanos() as u64;
            if self.vi.interlaced() {
                self.vi.field = !self.vi.field;
            } else {
                self.vi.field = false;
            }
            self.frame_done = true;
        }
        if self.vi.intr_hit() {
            self.mi_intr |= intr::VI;
            self.stats.vi_intrs += 1;
        }
        let next = t + self.line_cycles();
        self.schedule(Ev::Line, next);
    }

    // ---- RSP / RDP ----------------------------------------------------

    /// Give the RSP the cycles it is owed (2 RCP cycles per 3 CPU).
    pub fn catch_up_rsp(&mut self, cpu_cycles: u64) {
        self.rsp_debt += cpu_cycles * 2;
        let n = self.rsp_debt / 3;
        self.rsp_debt %= 3;
        if n > 0 {
            let mut ctx = RcpCtx {
                rdram: &mut self.rdram,
                rdp: &mut self.rdp,
                mi_intr: &mut self.mi_intr,
            };
            let r0 = ctx.rdp.busy_ns;
            self.rsp.run(n as u32, &mut ctx);
            self.prof[3] += self.rdp.busy_ns - r0;
        }
    }

    // ---- MI ------------------------------------------------------------

    fn mi_read(&self, reg: u32) -> u32 {
        match reg {
            0 => self.mi_mode,
            1 => MI_VERSION,
            2 => self.mi_intr & 0x3F,
            3 => self.mi_mask & 0x3F,
            _ => 0,
        }
    }

    fn mi_write(&mut self, reg: u32, v: u32) {
        match reg {
            0 => {
                self.mi_mode = (self.mi_mode & !0x7F) | (v & 0x7F);
                let pairs = [(7, 8, 0x80), (9, 10, 0x100), (12, 13, 0x200)];
                for (clr, set, bit) in pairs {
                    if v & (1 << clr) != 0 {
                        self.mi_mode &= !bit;
                    }
                    if v & (1 << set) != 0 {
                        self.mi_mode |= bit;
                    }
                }
                if v & (1 << 11) != 0 {
                    self.mi_intr &= !intr::DP;
                }
            }
            3 => {
                for i in 0..6 {
                    if v & (1 << (i * 2)) != 0 {
                        self.mi_mask &= !(1 << i);
                    }
                    if v & (2 << (i * 2)) != 0 {
                        self.mi_mask |= 1 << i;
                    }
                }
            }
            _ => {}
        }
    }

    // ---- AI ------------------------------------------------------------

    fn ai_read(&self, reg: u32) -> u32 {
        match reg {
            3 => self.ai.status(),
            _ => self.ai.remaining(self.now),
        }
    }

    fn ai_write(&mut self, reg: u32, v: u32) {
        match reg {
            0 => self.ai.dram_addr = v & 0x00FF_FFF8,
            1 => {
                let len = v & 0x3_FFF8;
                self.ai.len_reg = len;
                if self.ai.count < 2 && len > 0 {
                    let mut addr = self.ai.dram_addr;
                    if self.ai.carry {
                        addr = addr.wrapping_add(0x2000) & 0x00FF_FFF8;
                        self.ai.carry = false;
                    }
                    self.ai.fifo[self.ai.count] = super::ai::Buffer { addr, len };
                    self.ai.count += 1;
                    if self.ai.count == 1 {
                        self.ai_start(self.now);
                    }
                }
            }
            2 => self.ai.enabled = v & 1 != 0,
            3 => self.mi_intr &= !intr::AI,
            4 => self.ai.dacrate = v & 0x3FFF,
            5 => self.ai.bitrate = v & 0xF,
            _ => {}
        }
    }

    fn ai_rate(&self) -> f64 {
        self.vi.vi_hz(self.mpal) / (self.ai.dacrate as f64 + 1.0)
    }

    /// The buffer at the head of the queue begins playing: its samples go
    /// to the output and the AI interrupt fires.
    fn ai_start(&mut self, t: u64) {
        let b = self.ai.fifo[0];
        let rate = self.ai_rate();
        let samples = (b.len / 4) as f64;
        self.ai.start = t;
        self.ai.length = ((samples * CPU_HZ / rate) as u64).max(1);
        let a = (b.addr as usize) & (RDRAM_SIZE - 1);
        let end = (a + b.len as usize).min(RDRAM_SIZE);
        self.rdp.guard_read(a as u32, (end - a) as u32);
        let data = self.rdram.mem[a..end].to_vec();
        self.ai.push_samples(&data, rate);
        if (b.addr + b.len) & 0x1FFF == 0 {
            self.ai.carry = true;
        }
        self.mi_intr |= intr::AI;
        self.stats.ai_buffers += 1;
        self.schedule(Ev::Ai, t + self.ai.length);
    }

    fn ai_done(&mut self, t: u64) {
        if self.ai.count == 0 {
            return;
        }
        self.ai.fifo[0] = self.ai.fifo[1];
        self.ai.count -= 1;
        if self.ai.count > 0 {
            self.ai_start(t);
        }
    }

    // ---- PI ------------------------------------------------------------

    fn pi_read(&self, reg: u32) -> u32 {
        match reg {
            0 => self.pi_dram,
            1 => self.pi_cart,
            2 | 3 => 0x7F,
            4 => {
                let mut s = self.pi_status & 0x0C;
                if self.events[Ev::Pi as usize] != u64::MAX {
                    s |= 1;
                }
                if self.now < self.pi_io_until {
                    s |= 2;
                }
                s
            }
            5..=12 => {
                let r = (reg - 5) as usize;
                self.pi_dom[r / 4][r % 4]
            }
            _ => 0,
        }
    }

    fn pi_write(&mut self, reg: u32, v: u32) {
        match reg {
            0 => self.pi_dram = v & 0x00FF_FFFE,
            1 => self.pi_cart = v & 0xFFFF_FFFE,
            2 => self.pi_dma(false, v),
            3 => self.pi_dma(true, v),
            4 => {
                if v & 1 != 0 {
                    self.pi_status &= !0x04;
                    self.events[Ev::Pi as usize] = u64::MAX;
                }
                if v & 2 != 0 {
                    self.mi_intr &= !intr::PI;
                    self.pi_status &= !0x08;
                }
            }
            5..=12 => {
                let r = (reg - 5) as usize;
                let mask = [0xFF, 0xFF, 0x0F, 0x03][r % 4];
                self.pi_dom[r / 4][r % 4] = v & mask;
            }
            _ => {}
        }
    }

    /// The PI domain (0 or 1) a cartridge-bus address belongs to.
    fn pi_domain(addr: u32) -> usize {
        if (0x0500_0000..0x0600_0000).contains(&addr) || (0x0800_0000..0x1000_0000).contains(&addr)
        {
            1
        } else {
            0
        }
    }

    /// RCP cycles a PI transfer of `len` bytes takes in a domain.
    fn pi_cycles(&self, dom: usize, len: u32) -> u64 {
        let [lat, pwd, pgs, rls] = self.pi_dom[dom];
        let page = 1u64 << (pgs + 2);
        let len = len as u64;
        let pages = len.div_ceil(page);
        pages * (lat as u64 + 1) + len.div_ceil(2) * (pwd as u64 + 1 + rls as u64 + 1)
    }

    /// to_rdram = cart → RDRAM (PI_WR_LEN); else RDRAM → cart.
    fn pi_dma(&mut self, to_rdram: bool, v: u32) {
        if self.events[Ev::Pi as usize] != u64::MAX {
            return;
        }
        let len = (v & 0x00FF_FFFF) + 1;
        let cart = self.pi_cart;
        let dram = self.pi_dram as usize;
        self.stats.pi_dmas += 1;
        if to_rdram {
            let (d, c) = self.pi_blocks_to_rdram(dram as u32, cart, len);
            self.pi_dram = d & 0x00FF_FFFE;
            self.pi_cart = c & 0xFFFF_FFFE;
        } else {
            let mut buf = vec![0u8; len as usize];
            self.rdp.guard_read(dram as u32 & 0x00FF_FFFF, len);
            for (i, b) in buf.iter_mut().enumerate() {
                *b = *self.rdram.mem.get(dram + i).unwrap_or(&0);
            }
            self.cart_write_bytes(cart, &buf);
            let step = (len + 7) & !7;
            self.pi_dram = (self.pi_dram + step) & 0x00FF_FFFE;
            self.pi_cart = self.pi_cart.wrapping_add((len + 1) & !1) & 0xFFFF_FFFE;
        }
        let dom = Bus::pi_domain(cart);
        let cycles = self.pi_cycles(dom, len) * 3 / 2;
        self.schedule(Ev::Pi, self.now + cycles.max(16));
    }

    /// Cart → RDRAM in the PI's blocks: each block fills the 128-byte
    /// buffer from the bus and is written back, never crossing a 2 KiB
    /// RDRAM page. The first block starts filling at the RDRAM
    /// misalignment but counts its length from buffer index 0 (so a
    /// misaligned start moves fewer bytes), writes at byte granularity,
    /// loses its last 6 bytes when misaligned and full, and leaves the
    /// RDRAM address rounded up to 8. Later blocks round odd lengths up
    /// by one byte. Returns the final (RDRAM, cart) addresses.
    fn pi_blocks_to_rdram(&mut self, mut dram: u32, mut cart: u32, len: u32) -> (u32, u32) {
        let mut left = len;
        let mut first = true;
        let mut buf = [0u8; 128];
        while left > 0 {
            let mis = if first { dram & 7 } else { 0 };
            let page_left = 0x800 - (dram & 0x7FF);
            let n = left.min(page_left + mis).min(128);
            if first {
                let mut moved = n.saturating_sub(mis);
                let full = n == 128;
                // Bytes fetched from the bus (whole 16-bit words).
                let fetch = (moved + 1) & !1;
                self.cart_read_bytes(cart, &mut buf[..fetch as usize]);
                let mut write = moved;
                if full {
                    write = (write + 1) & !1;
                    if mis != 0 {
                        write = write.saturating_sub(6);
                    }
                }
                self.rdram_put(dram, &buf[..write as usize]);
                cart = cart.wrapping_add(fetch);
                dram = (dram + moved + 7) & !7;
                moved = n;
                left -= moved;
                first = false;
            } else {
                let fetch = (n + 1) & !1;
                self.cart_read_bytes(cart, &mut buf[..fetch as usize]);
                self.rdram_put(dram, &buf[..fetch as usize]);
                cart = cart.wrapping_add(fetch);
                dram += fetch;
                left -= n;
            }
        }
        (dram, cart)
    }

    fn rdram_put(&mut self, at: u32, data: &[u8]) {
        self.rdp.guard_write(at, data.len() as u32);
        self.rdram.dma_wrote(at, data.len() as u32);
        for (i, &b) in data.iter().enumerate() {
            let a = at as usize + i;
            if a < RDRAM_SIZE {
                self.rdram.mem[a] = b;
            }
        }
    }

    fn pi_done(&mut self) {
        self.mi_intr |= intr::PI;
        self.pi_status |= 0x08;
    }

    fn cart_read_bytes(&mut self, addr: u32, out: &mut [u8]) {
        if (0x0800_0000..0x1000_0000).contains(&addr) {
            self.save.dma_read(addr, out);
            return;
        }
        if (0x1000_0000..0x1FC0_0000).contains(&addr) {
            let o = (addr - 0x1000_0000) as usize;
            let rom = &self.cart.rom;
            for (i, b) in out.iter_mut().enumerate() {
                let p = o + i;
                *b = if p < rom.len() {
                    rom[p]
                } else if self.isv_mapped(addr + i as u32) {
                    self.isv[(addr as usize + i) & (ISV_SIZE - 1)]
                } else {
                    0
                };
            }
            return;
        }
        out.fill(0);
    }

    fn cart_write_bytes(&mut self, addr: u32, data: &[u8]) {
        if (0x0800_0000..0x1000_0000).contains(&addr) {
            self.save.dma_write(addr, data);
        }
    }

    fn isv_mapped(&self, addr: u32) -> bool {
        (ISV_BASE..ISV_BASE + ISV_SIZE as u32).contains(&addr)
            && self.cart.rom.len() <= (ISV_BASE - 0x1000_0000) as usize
    }

    /// CPU read of the cartridge bus (PI I/O).
    fn cart_read32(&mut self, addr: u32) -> u32 {
        if self.now < self.pi_io_until {
            return self.pi_latch;
        }
        if (0x0800_0000..0x1000_0000).contains(&addr) {
            return if self.save.has_dom2() {
                self.save.read32(addr)
            } else {
                open_bus(addr)
            };
        }
        if (0x1000_0000..0x1FC0_0000).contains(&addr) {
            let o = (addr - 0x1000_0000) as usize & !3;
            if o + 4 <= self.cart.rom.len() {
                let r = &self.cart.rom;
                if addr & 2 != 0 {
                    // An 8/16-bit read of a word's second halfword: the
                    // PI hands back the halfword after it in that lane.
                    let n = |i: usize| *r.get(i).unwrap_or(&0);
                    return u32::from_be_bytes([r[o], r[o + 1], n(o + 4), n(o + 5)]);
                }
                return u32::from_be_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]]);
            }
            if self.isv_mapped(addr) {
                let i = (addr as usize) & (ISV_SIZE - 1) & !3;
                return u32::from_be_bytes([
                    self.isv[i],
                    self.isv[i + 1],
                    self.isv[i + 2],
                    self.isv[i + 3],
                ]);
            }
        }
        open_bus(addr)
    }

    fn cart_write32(&mut self, addr: u32, v: u32) {
        if self.isv_mapped(addr) {
            let i = (addr as usize) & (ISV_SIZE - 1) & !3;
            self.isv[i..i + 4].copy_from_slice(&v.to_be_bytes());
            if addr & !3 == ISV_BASE + 0x14 {
                let n = (v as usize).min(ISV_SIZE - 0x20);
                let text = String::from_utf8_lossy(&self.isv[0x20..0x20 + n]).into_owned();
                self.log.push_str(&text);
                if self.log.len() > 1 << 20 {
                    let cut = self.log.len() - (1 << 19);
                    let cut = (cut..self.log.len())
                        .find(|&c| self.log.is_char_boundary(c))
                        .unwrap_or(0);
                    self.log.drain(..cut);
                }
            }
            return;
        }
        if (0x0800_0000..0x1000_0000).contains(&addr) && self.save.has_dom2() {
            self.save.write32(addr, v);
        }
        // The PI latches the word and stays busy while it goes out.
        self.pi_latch = v;
        let dom = Bus::pi_domain(addr);
        self.pi_io_until = self.now + self.pi_cycles(dom, 4) * 3 / 2;
    }

    // ---- SI ------------------------------------------------------------

    fn si_read(&self, reg: u32) -> u32 {
        match reg {
            0 => self.si_dram,
            6 => {
                let mut s = self.si_status & 0x1000;
                if self.events[Ev::Si as usize] != u64::MAX {
                    s |= 1;
                }
                s
            }
            _ => 0,
        }
    }

    fn si_write(&mut self, reg: u32, v: u32) {
        match reg {
            0 => self.si_dram = v & 0x00FF_FFF8,
            1 => self.si_dma(true),
            4 => self.si_dma(false),
            6 => {
                self.mi_intr &= !intr::SI;
                self.si_status &= !0x1000;
            }
            _ => {}
        }
    }

    fn si_dma(&mut self, to_rdram: bool) {
        if self.events[Ev::Si as usize] != u64::MAX {
            return;
        }
        self.si_to_rdram = to_rdram;
        self.stats.si_dmas += 1;
        let a = self.si_dram as usize & (RDRAM_SIZE - 1) & !7;
        if to_rdram {
            self.rdp.guard_write(a as u32, 64);
            self.rdram.dma_wrote(a as u32, 64);
            self.pif.run_joybus(&mut self.save, self.now);
            self.rdram.mem[a..a + 64].copy_from_slice(&self.pif.ram);
        } else {
            self.rdp.guard_read(a as u32, 64);
            self.pif.ram.copy_from_slice(&self.rdram.mem[a..a + 64]);
            self.pif.command();
        }
        self.schedule(Ev::Si, self.now + SI_DMA_CYCLES);
    }

    fn si_done(&mut self) {
        self.mi_intr |= intr::SI;
        self.si_status |= 0x1000;
    }

    // ---- RI / RDRAM registers -----------------------------------------

    fn ri_read(&self, reg: u32) -> u32 {
        self.ri[reg as usize & 7]
    }

    fn ri_write(&mut self, reg: u32, v: u32) {
        self.ri[reg as usize & 7] = v;
    }

    fn rdram_reg_read(&self, addr: u32) -> u32 {
        self.rdram_regs.read(addr)
    }

    fn rdram_reg_write(&mut self, addr: u32, v: u32) {
        self.rdram_regs.write(addr, v);
    }

    // ---- 32-bit access -------------------------------------------------

    pub fn read_word(&mut self, a: u32) -> u32 {
        let a = a & 0x1FFF_FFFF;
        if self.io_trace.is_some() && (self.trace_range.0..=self.trace_range.1).contains(&a) {
            let v = self.read_inner(a);
            let now = self.now;
            self.io_trace.as_mut().unwrap().push((now, false, a, v));
            return v;
        }
        self.read_inner(a)
    }

    fn read_inner(&mut self, a: u32) -> u32 {
        match a >> 20 {
            0x000..=0x007 => {
                let o = a as usize & !3;
                self.rdp.guard_read(o as u32, 4);
                let m = &self.rdram.mem;
                if self.rdram_regs.manual && self.rdram_regs.weak(a) {
                    return 0;
                }
                u32::from_be_bytes([m[o], m[o + 1], m[o + 2], m[o + 3]])
            }
            0x03F => self.rdram_reg_read(a),
            0x040 => {
                if a < 0x0404_0000 {
                    let m = if a & 0x1000 != 0 {
                        self.rsp.imem()
                    } else {
                        &self.rsp.dmem
                    };
                    let o = a as usize & 0xFFC;
                    u32::from_be_bytes([m[o], m[o + 1], m[o + 2], m[o + 3]])
                } else if a < 0x0408_0000 {
                    let mut ctx = RcpCtx {
                        rdram: &mut self.rdram,
                        rdp: &mut self.rdp,
                        mi_intr: &mut self.mi_intr,
                    };
                    self.rsp.read_reg((a >> 2) & 7, &mut ctx)
                } else if a & 0xF == 0 {
                    self.rsp.pc() & 0xFFC
                } else {
                    0
                }
            }
            0x041 => self.rdp.read_reg((a >> 2) & 7),
            0x043 => self.mi_read((a >> 2) & 0xF),
            0x044 => self.vi.read(((a >> 2) & 0xF) as usize),
            0x045 => self.ai_read((a >> 2) & 7),
            0x046 => self.pi_read((a >> 2) & 0xF),
            0x047 => self.ri_read((a >> 2) & 7),
            0x048 => self.si_read((a >> 2) & 7),
            0x050..=0x1FB => self.cart_read32(a),
            0x1FC => {
                if a >= 0x1FC0_07C0 && a < 0x1FC0_0800 {
                    let o = (a & 0x3C) as usize;
                    let r = &self.pif.ram;
                    u32::from_be_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]])
                } else {
                    *self.pif_rom.get(((a & 0x7FF) >> 2) as usize).unwrap_or(&0)
                }
            }
            _ => 0,
        }
    }

    pub fn write_word(&mut self, a: u32, v: u32, mask: u32) {
        let a = a & 0x1FFF_FFFF;
        if self.io_trace.is_some() && (self.trace_range.0..=self.trace_range.1).contains(&a) {
            let now = self.now;
            if let Some(t) = self.io_trace.as_mut() {
                t.push((now, true, a, v));
            }
        }
        match a >> 20 {
            0x000..=0x007 => {
                let o = a as usize & !3;
                self.rdp.guard_write(o as u32, 4);
                let old = u32::from_be_bytes([
                    self.rdram.mem[o],
                    self.rdram.mem[o + 1],
                    self.rdram.mem[o + 2],
                    self.rdram.mem[o + 3],
                ]);
                let n = (old & !mask) | (v & mask);
                self.rdram.mem[o..o + 4].copy_from_slice(&n.to_be_bytes());
            }
            0x03F => self.rdram_reg_write(a, v),
            0x040 => {
                if a < 0x0404_0000 {
                    let m = if a & 0x1000 != 0 {
                        self.rsp.imem_mut()
                    } else {
                        &mut self.rsp.dmem
                    };
                    let o = a as usize & 0xFFC;
                    let old = u32::from_be_bytes([m[o], m[o + 1], m[o + 2], m[o + 3]]);
                    let n = (old & !mask) | (v & mask);
                    m[o..o + 4].copy_from_slice(&n.to_be_bytes());
                } else if a < 0x0408_0000 {
                    let reg = (a >> 2) & 7;
                    if reg == 4 && v & 1 != 0 {
                        self.stats.sp_starts += 1;
                        if std::mem::take(&mut self.boot_rsp_hle) {
                            super::boot::cic6105_rsp_task(self);
                            return;
                        }
                    }
                    let mut ctx = RcpCtx {
                        rdram: &mut self.rdram,
                        rdp: &mut self.rdp,
                        mi_intr: &mut self.mi_intr,
                    };
                    self.rsp.write_reg(reg, v, &mut ctx);
                } else if a & 0xF == 0 {
                    self.rsp.set_pc(v & 0xFFC);
                }
            }
            0x041 => {
                self.stats.dp_writes += 1;
                self.rdp.write_reg(
                    (a >> 2) & 7,
                    v,
                    &mut self.rdram,
                    &self.rsp.dmem,
                    &mut self.mi_intr,
                );
            }
            0x043 => self.mi_write((a >> 2) & 0xF, v),
            0x044 => {
                if self.vi.write(((a >> 2) & 0xF) as usize, v) {
                    self.mi_intr &= !intr::VI;
                }
            }
            0x045 => self.ai_write((a >> 2) & 7, v),
            0x046 => self.pi_write((a >> 2) & 0xF, v),
            0x047 => self.ri_write((a >> 2) & 7, v),
            0x048 => self.si_write((a >> 2) & 7, v),
            0x050..=0x1FB => self.cart_write32(a, v),
            0x1FC => {
                if a >= 0x1FC0_07C0 && a < 0x1FC0_0800 {
                    let o = (a & 0x3C) as usize;
                    let r = &mut self.pif.ram;
                    let old = u32::from_be_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]]);
                    let n = (old & !mask) | (v & mask);
                    r[o..o + 4].copy_from_slice(&n.to_be_bytes());
                    if o == 0x3C {
                        self.pif.command();
                    }
                }
            }
            _ => {}
        }
    }

    /// A CPU load from `a` returns the same value, and has no effect,
    /// until the run loop next catches up the RSP or fires an event —
    /// as long as the CPU stores nothing. RDRAM, SP memory and the
    /// SP/DP/MI/VI/SI/RI registers qualify (their state only moves at
    /// those points); the AI and PI count down with time, cartridge and
    /// PIF accesses have side effects, SP_SEMAPHORE sets itself.
    pub fn stable_load(a: u32) -> bool {
        let a = a & 0x1FFF_FFFF;
        match a >> 20 {
            0x000..=0x007 => true,
            0x040 => a < 0x0404_001C || (0x0408_0000..0x0408_0004).contains(&a),
            0x041 | 0x043 | 0x044 | 0x047 | 0x048 => true,
            _ => false,
        }
    }

    pub fn save(&self, w: &mut Writer) {
        self.rdp.wait();
        w.u64(self.now);
        for &e in &self.events {
            w.u64(e);
        }
        w.bytes(&self.rdram.mem);
        w.bytes(&self.rdram.hidden);
        self.rsp.save(w);
        self.rdp.save(w);
        for v in [
            self.mi_mode,
            self.mi_intr,
            self.mi_mask,
            self.pi_dram,
            self.pi_cart,
            self.pi_status,
            self.pi_latch,
            self.si_dram,
            self.si_status,
        ] {
            w.u32(v);
        }
        for d in &self.pi_dom {
            w.u32s(d);
        }
        w.u64(self.pi_io_until);
        w.bool(self.si_to_rdram);
        w.u32s(&self.ri);
        self.rdram_regs.save(w);
        w.u64(self.rsp_debt);
        self.vi.save(w);
        self.ai.save(w);
        self.pif.save(w);
        self.save.save(w);
    }

    pub fn load(&mut self, r: &mut Reader) -> SnapResult<()> {
        self.rdp.sync();
        self.now = r.u64()?;
        for e in self.events.iter_mut() {
            *e = r.u64()?;
        }
        r.bytes_into(&mut self.rdram.mem)?;
        r.bytes_into(&mut self.rdram.hidden)?;
        self.rsp.load(r)?;
        self.rdp.load(r)?;
        self.mi_mode = r.u32()?;
        self.mi_intr = r.u32()?;
        self.mi_mask = r.u32()?;
        self.pi_dram = r.u32()?;
        self.pi_cart = r.u32()?;
        self.pi_status = r.u32()?;
        self.pi_latch = r.u32()?;
        self.si_dram = r.u32()?;
        self.si_status = r.u32()?;
        for d in self.pi_dom.iter_mut() {
            let v = r.u32s()?;
            for (x, y) in d.iter_mut().zip(v) {
                *x = y;
            }
        }
        self.pi_io_until = r.u64()?;
        self.si_to_rdram = r.bool()?;
        fill32(&mut self.ri, &r.u32s()?);
        self.rdram_regs.load(r)?;
        self.rsp_debt = r.u64()?;
        self.vi.load(r)?;
        self.ai.load(r)?;
        self.pif.load(r)?;
        self.save.load(r)?;
        Ok(())
    }
}

impl Drop for Bus {
    fn drop(&mut self) {
        // The RDP worker draws into `rdram`: stop it before that goes.
        self.rdp.set_threaded(false, &mut self.rdram);
    }
}

fn fill32(d: &mut [u32], s: &[u32]) {
    for (x, y) in d.iter_mut().zip(s) {
        *x = *y;
    }
}

/// An undriven cartridge bus returns the low half of the address on
/// both halves of the word.
pub fn open_bus(addr: u32) -> u32 {
    let lo = addr & 0xFFFF;
    (lo << 16) | lo
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n64::save::SaveType;

    fn bus() -> Bus {
        let mut img = crate::n64::cart::test_image(0x101000);
        img[8..16].copy_from_slice(&[0x80, 0x00, 0x10, 0x00, 0x00, 0x00, 0x14, 0x44]);
        Bus::new(Cart::parse(img, "t").unwrap(), SaveMem::new(SaveType::None))
    }

    /// krom DMAAlignment-PI-ROM-FROM: 16-bit reads of ROM at a word's
    /// second halfword return the next halfword (0xB000_0006 → 0x8000).
    #[test]
    fn rom_subword_reads_take_the_next_halfword() {
        let mut b = bus();
        assert_eq!(b.read_word(0x1000_0008), 0x8000_1000);
        assert_eq!(b.read_word(0x1000_0006) & 0xFFFF, 0x8000);
        assert_eq!(b.read_word(0x1000_000A) & 0xFFFF, 0x0000);
    }

    /// PI DMA from cart to RDRAM with a misaligned RDRAM address: the
    /// first block counts its length from buffer index 0 (misalignment
    /// 6, length 8 moves 2 bytes) and the RDRAM address ends rounded up.
    #[test]
    fn pi_dma_misaligned_first_block() {
        let mut b = bus();
        for i in 0..16 {
            b.cart.rom[0x100 + i] = 0x10 + i as u8;
        }
        b.write_word(0x0460_0000, 0x0000_2006, !0);
        b.write_word(0x0460_0004, 0x1000_0100, !0);
        b.write_word(0x0460_000C, 7, !0);
        assert_eq!(&b.rdram.mem[0x2006..0x200A], &[0x10, 0x11, 0, 0]);
        assert_eq!(b.pi_dram, 0x2008);
    }
}

impl aruan_vr4300::Bus for Bus {
    fn fetch(&mut self, paddr: u32) -> u32 {
        if self.probe == Probe::Watching && paddr & 0x1FFF_FFFF >= 0x0404_0000 {
            self.probe = Probe::Spoiled;
        }
        self.read_inner(paddr & 0x1FFF_FFFF)
    }

    fn read32(&mut self, paddr: u32) -> u32 {
        let a = paddr & 0x1FFF_FFFF;
        if self.probe == Probe::Watching && !Bus::stable_load(a) {
            self.probe = Probe::Spoiled;
        }
        if a >= 0x03F0_0000 {
            self.stall += if (0x0500_0000..0x1FC0_0000).contains(&a) {
                // A cartridge word over the PI: two 16-bit cycles plus
                // the domain's latency, in CPU cycles.
                let [lat, pwd, _, rls] = self.pi_dom[Bus::pi_domain(a)];
                (lat + 1 + 2 * (pwd + rls + 2)) * 3 / 2
            } else {
                REG_READ_STALL
            };
        }
        self.read_word(paddr)
    }

    fn read64(&mut self, paddr: u32) -> u64 {
        let p = paddr & 0x1FFF_FFF8;
        if self.probe == Probe::Watching && !Bus::stable_load(p) {
            self.probe = Probe::Spoiled;
        }
        if (p as usize) < RDRAM_SIZE {
            let o = p as usize;
            self.rdp.guard_read(p, 8);
            let m = &self.rdram.mem;
            return u64::from_be_bytes(m[o..o + 8].try_into().unwrap());
        }
        ((self.read_word(p) as u64) << 32) | self.read_word(p + 4) as u64
    }

    fn write32(&mut self, paddr: u32, value: u32, mask: u32) {
        if self.probe == Probe::Watching {
            self.probe = Probe::Spoiled;
        }
        self.write_word(paddr, value, mask);
    }

    fn write64(&mut self, paddr: u32, value: u64, mask: u64) {
        if self.probe == Probe::Watching {
            self.probe = Probe::Spoiled;
        }
        let p = paddr & 0x1FFF_FFF8;
        let (hm, lm) = ((mask >> 32) as u32, mask as u32);
        if hm != 0 {
            self.write_word(p, (value >> 32) as u32, hm);
        }
        if lm != 0 {
            self.write_word(p + 4, value as u32, lm);
        }
    }

    // Recompiler support.

    fn fast_ram(&mut self) -> Option<aruan_vr4300::FastRam> {
        // RDRAM reads can come back weak during the IPL3's current
        // calibration: no direct view then.
        if self.rdram_regs.manual {
            return None;
        }
        let (lo, hi) = self.rdp.footprint();
        let guard = if lo < hi { (lo & !7, (hi + 7) & !7) } else { (0, 0) };
        Some(aruan_vr4300::FastRam {
            base: self.rdram.mem.as_mut_ptr(),
            len: RDRAM_SIZE as u32,
            read_guard: guard,
            // Also the upscaler's shadowed frame buffers (stores there
            // mark the shadows stale).
            write_guard: self.rdp.write_guard(),
            addr_mask: 0x1FFF_FFFF,
            observe: self.probe == Probe::Watching || self.io_trace.is_some(),
        })
    }

    fn advance(&mut self, cycles: u64) {
        self.now += cycles;
    }

    fn take_stall(&mut self) -> u32 {
        std::mem::take(&mut self.stall)
    }

    fn take_written(&mut self, out: &mut Vec<(u32, u32)>) {
        self.rdram.take_dma_writes(out);
    }
}
