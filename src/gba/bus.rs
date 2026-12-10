//! GBA system bus: memory map, wait states, I/O registers, DMA, timers,
//! interrupts, keypad and the scanline timing (GBATEK "GBA Memory Map",
//! "GBA System Control", "GBA DMA Transfers", "GBA Timers", "GBA
//! Interrupt Control", "LCD I/O Interrupts and Status").
//!
//! Time is counted in CPU cycles (2^24 Hz). Every access adds its cost
//! to `pending`; `advance` then moves the line timing, timers and sound
//! on by that much.

use aruan_arm7::Swi;
use aruan_snap::{Reader, Writer};

use super::apu::Apu;
use super::cart::Cart;
use super::ppu::{HEIGHT, Ppu};

pub const LINE_CYCLES: u32 = 1232;
/// The picture of a line is drawn when its 240 dots have gone out.
const HDRAW_CYCLES: u32 = 960;
/// DISPSTAT's H-blank flag (and the H-blank IRQ / DMA) come 1006 cycles
/// into the line.
const HBLANK_FLAG: u32 = 1006;
pub const LINES: u32 = 228;

pub mod irq {
    pub const VBLANK: u16 = 1 << 0;
    pub const HBLANK: u16 = 1 << 1;
    pub const VCOUNT: u16 = 1 << 2;
    pub const TIMER0: u16 = 1 << 3;
    pub const SERIAL: u16 = 1 << 7;
    pub const DMA0: u16 = 1 << 8;
    pub const KEYPAD: u16 = 1 << 12;
}

#[derive(Clone, Copy, Default)]
pub struct Timer {
    pub reload: u16,
    pub ctl: u16,
    pub counter: u16,
    /// Cycles towards the next prescaler tick.
    acc: u32,
}

#[derive(Clone, Copy, Default)]
pub struct Dma {
    pub sad: u32,
    pub dad: u32,
    pub cnt_l: u16,
    pub cnt_h: u16,
    /// Internal (latched) addresses and count.
    src: u32,
    dst: u32,
    count: u32,
}

impl Dma {
    fn timing(&self) -> u16 {
        (self.cnt_h >> 12) & 3
    }
    fn enabled(&self) -> bool {
        self.cnt_h & 0x8000 != 0
    }
}

pub struct Bus {
    pub bios: Vec<u8>,
    pub ewram: Vec<u8>,
    pub iwram: Vec<u8>,
    pub ppu: Ppu,
    pub apu: Apu,
    pub cart: Cart,
    pub ie: u16,
    pub iflag: u16,
    pub ime: u16,
    pub waitcnt: u16,
    pub postflg: u8,
    pub halted: bool,
    /// An IntrWait is in progress (its SWI repeats until the flag comes).
    pub intr_wait: bool,
    pub dispstat: u16,
    pub vcount: u16,
    /// Cycle within the current line.
    pub line_cycle: u32,
    pub timers: [Timer; 4],
    pub dma: [Dma; 4],
    /// Channels waiting to run (bit n = DMA n).
    dma_pending: u8,
    /// KEYINPUT as the hardware reads it (0 = pressed).
    pub keyinput: u16,
    pub keycnt: u16,
    pub siocnt: u16,
    pub rcnt: u16,
    pub siodata: [u16; 4],
    memctl: u32,
    /// Last written value of every I/O halfword (byte writes merge into
    /// it).
    io_latch: Vec<u16>,
    /// Cycles spent since the last `advance`.
    pub pending: u32,
    pub now: u64,
    /// Sound cycles not yet given to the APU.
    apu_pending: u32,
    /// Most recent opcode fetched (open bus), and the last one fetched
    /// inside the BIOS (BIOS read protection).
    last_fetch: u32,
    bios_latch: u32,
    in_bios: bool,
    /// The frame's last visible line has been drawn and V-blank began.
    pub frame_done: bool,
    /// Access cost per 16 MiB region: [N16, S16, N32, S32].
    waits: [[u32; 4]; 16],
    /// Address of the last ROM access (sequential detection).
    rom_next: u32,
}

const fn base_waits() -> [[u32; 4]; 16] {
    let mut w = [[1, 1, 1, 1]; 16];
    w[2] = [3, 3, 6, 6];
    w[5] = [1, 1, 2, 2];
    w[6] = [1, 1, 2, 2];
    w
}

impl Bus {
    pub fn new(cart: Cart) -> Bus {
        let mut b = Bus {
            bios: super::bios::image(),
            ewram: vec![0; 0x40000],
            iwram: vec![0; 0x8000],
            ppu: Ppu::new(),
            apu: Apu::new(),
            cart,
            ie: 0,
            iflag: 0,
            ime: 0,
            waitcnt: 0,
            postflg: 1,
            halted: false,
            intr_wait: false,
            dispstat: 0,
            vcount: 0,
            line_cycle: 0,
            timers: [Timer::default(); 4],
            dma: [Dma::default(); 4],
            dma_pending: 0,
            keyinput: 0x3FF,
            keycnt: 0,
            siocnt: 0,
            rcnt: 0x8000,
            siodata: [0; 4],
            memctl: 0x0D00_0020,
            io_latch: vec![0; 0x200],
            pending: 0,
            now: 0,
            apu_pending: 0,
            last_fetch: 0,
            // BIOS reads after the boot return the opcode fetched last
            // there: E129F000h (GBATEK).
            bios_latch: 0xE129_F000,
            in_bios: false,
            frame_done: false,
            waits: base_waits(),
            rom_next: u32::MAX,
        };
        b.set_waitcnt(0);
        // The BIOS leaves the sound bias at 200h.
        b.write16_raw(0x0400_0088, 0x200);
        b
    }

    fn set_waitcnt(&mut self, v: u16) {
        self.waitcnt = v & 0x5FFF;
        const N: [u32; 4] = [4, 3, 2, 8];
        let ws = |n: u32, s: u32| {
            let (n, s) = (1 + n, 1 + s);
            [n, s, n + s, 2 * s]
        };
        let v = v as u32;
        let ws0 = ws(N[(v >> 2 & 3) as usize], if v >> 4 & 1 != 0 { 1 } else { 2 });
        let ws1 = ws(N[(v >> 5 & 3) as usize], if v >> 7 & 1 != 0 { 1 } else { 4 });
        let ws2 = ws(N[(v >> 8 & 3) as usize], if v >> 10 & 1 != 0 { 1 } else { 8 });
        let sram = 1 + N[(v & 3) as usize];
        self.waits[8] = ws0;
        self.waits[9] = ws0;
        self.waits[0xA] = ws1;
        self.waits[0xB] = ws1;
        self.waits[0xC] = ws2;
        self.waits[0xD] = ws2;
        self.waits[0xE] = [sram; 4];
        self.waits[0xF] = [sram; 4];
    }

    /// Cost of an access: `wide` = 32-bit.
    #[inline]
    fn cost(&mut self, addr: u32, seq: bool, wide: bool, code: bool) -> u32 {
        let r = ((addr >> 24) & 0xF) as usize;
        if r >= 8 && r <= 0xD {
            // Game Pak ROM: sequential only when it follows the previous
            // ROM access, and never at a 128 KiB boundary.
            let seq = seq && addr == self.rom_next && addr & 0x1_FFFF != 0;
            self.rom_next = addr.wrapping_add(if wide { 4 } else { 2 });
            if code && seq && self.waitcnt & 0x4000 != 0 {
                // Prefetch buffer: sequential opcodes come without waits.
                return if wide { 2 } else { 1 };
            }
            let w = &self.waits[r];
            return match (wide, seq) {
                (false, false) => w[0],
                (false, true) => w[1],
                (true, false) => w[2],
                (true, true) => w[3],
            };
        }
        let w = &self.waits[r];
        if wide { w[2] } else { w[0] }
    }

    // ---- raw access (no timing): DMA, the BIOS functions, debugging ----

    pub fn read8_raw(&mut self, addr: u32) -> u8 {
        if matches!(addr >> 24, 0x0E | 0x0F) {
            return self.cart.backup.read8(addr);
        }
        let h = self.read16_raw(addr & !1);
        (h >> ((addr & 1) * 8)) as u8
    }

    pub fn read16_raw(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        match a >> 24 {
            0x00 => {
                if a < 0x4000 {
                    if self.in_bios {
                        u16::from_le_bytes([self.bios[a as usize], self.bios[a as usize + 1]])
                    } else {
                        (self.bios_latch >> ((a & 2) * 8)) as u16
                    }
                } else {
                    self.open_bus(a)
                }
            }
            0x02 => le16(&self.ewram, (a & 0x3FFFF) as usize),
            0x03 => le16(&self.iwram, (a & 0x7FFF) as usize),
            0x04 => self.io_read16(a),
            0x05 => le16(&self.ppu.pal, (a & 0x3FF) as usize),
            0x06 => le16(&self.ppu.vram, vram_off(a)),
            0x07 => le16(&self.ppu.oam, (a & 0x3FF) as usize),
            0x08..=0x0D => {
                if self.cart.eeprom_at(a) {
                    return self.cart.backup.eeprom_read();
                }
                if let Some(rtc) = self.cart.rtc.as_ref()
                    && rtc.readable
                    && (0x0800_00C4..=0x0800_00C8).contains(&(a & 0x09FF_FFFF))
                {
                    return match a & 0xF {
                        0x4 => rtc.read_data() as u16,
                        0x6 => rtc.dir as u16,
                        _ => rtc.readable as u16,
                    };
                }
                self.cart.read16(a)
            }
            0x0E | 0x0F => {
                let b = self.cart.backup.read8(addr) as u16;
                b * 0x0101
            }
            _ => self.open_bus(a),
        }
    }

    pub fn read32_raw(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        match a >> 24 {
            0x02 => le32(&self.ewram, (a & 0x3FFFF) as usize),
            0x03 => le32(&self.iwram, (a & 0x7FFF) as usize),
            0x0E | 0x0F => self.cart.backup.read8(addr) as u32 * 0x0101_0101,
            _ => self.read16_raw(a) as u32 | (self.read16_raw(a + 2) as u32) << 16,
        }
    }

    fn open_bus(&self, a: u32) -> u16 {
        (self.last_fetch >> ((a & 2) * 8)) as u16
    }

    pub fn write8_raw(&mut self, addr: u32, v: u8) {
        match addr >> 24 {
            0x02 => self.ewram[(addr & 0x3FFFF) as usize] = v,
            0x03 => self.iwram[(addr & 0x7FFF) as usize] = v,
            0x04 => self.io_write8(addr, v),
            // 8-bit writes to palette RAM and BG VRAM store the byte in
            // both halves; OBJ VRAM and OAM ignore them.
            0x05 => {
                let o = (addr & 0x3FE) as usize;
                self.ppu.pal[o] = v;
                self.ppu.pal[o + 1] = v;
            }
            0x06 => {
                let o = vram_off(addr & !1);
                let bitmap = self.ppu_bitmap_mode();
                let bg_end = if bitmap { 0x14000 } else { 0x10000 };
                if o < bg_end {
                    self.ppu.vram[o] = v;
                    self.ppu.vram[o + 1] = v;
                }
            }
            0x07 => {}
            0x08..=0x0D => {
                // ROM: only the GPIO port answers (16-bit writes; a byte
                // write is taken as a halfword with the byte in both).
                self.write16_raw(addr & !1, v as u16 * 0x0101);
            }
            0x0E | 0x0F => self.cart.backup.write8(addr, v),
            _ => {}
        }
    }

    fn ppu_bitmap_mode(&self) -> bool {
        self.io_latch[0] & 7 >= 3
    }

    pub fn write16_raw(&mut self, addr: u32, v: u16) {
        let a = addr & !1;
        match a >> 24 {
            0x02 => put16(&mut self.ewram, (a & 0x3FFFF) as usize, v),
            0x03 => put16(&mut self.iwram, (a & 0x7FFF) as usize, v),
            0x04 => self.io_write16(a, v),
            0x05 => put16(&mut self.ppu.pal, (a & 0x3FF) as usize, v),
            0x06 => put16(&mut self.ppu.vram, vram_off(a), v),
            0x07 => put16(&mut self.ppu.oam, (a & 0x3FF) as usize, v),
            0x08..=0x0D => {
                if self.cart.eeprom_at(a) {
                    self.cart.backup.eeprom_write(v);
                    return;
                }
                if let Some(rtc) = self.cart.rtc.as_mut() {
                    match a & 0x09FF_FFFF {
                        0x0800_00C4 => rtc.write_data(v as u8),
                        0x0800_00C6 => rtc.dir = v as u8 & 0xF,
                        0x0800_00C8 => rtc.readable = v & 1 != 0,
                        _ => {}
                    }
                }
            }
            0x0E | 0x0F => {
                // 8-bit bus: the byte the address selects.
                self.cart.backup.write8(addr, (v >> ((addr & 1) * 8)) as u8);
            }
            _ => {}
        }
    }

    pub fn write32_raw(&mut self, addr: u32, v: u32) {
        let a = addr & !3;
        match a >> 24 {
            0x02 => put32(&mut self.ewram, (a & 0x3FFFF) as usize, v),
            0x03 => put32(&mut self.iwram, (a & 0x7FFF) as usize, v),
            0x0E | 0x0F => {
                self.cart.backup.write8(addr, v.rotate_right((addr & 3) * 8) as u8);
            }
            _ => {
                self.write16_raw(a, v as u16);
                self.write16_raw(a + 2, (v >> 16) as u16);
            }
        }
    }

    // ---- I/O ----

    fn io_read16(&mut self, a: u32) -> u16 {
        let off = if a & 0xFFFF == 0x0800 { 0x800 } else { a - 0x0400_0000 };
        match off {
            0x004 => self.dispstat,
            0x006 => self.vcount,
            0x000..=0x05E => self.ppu.read16(off).unwrap_or(0),
            0x060..=0x0AE => {
                self.flush_apu();
                self.apu.read16(off).unwrap_or(0)
            }
            // Word counts are write-only but share their word with the
            // readable control half: they read 0 (GBATEK).
            0x0B8 | 0x0C4 | 0x0D0 | 0x0DC => 0,
            0x0BA | 0x0C6 | 0x0D2 | 0x0DE => {
                let i = ((off - 0xBA) / 12) as usize;
                self.dma[i].cnt_h & if i == 3 { 0xFFE0 } else { 0xF7E0 }
            }
            0x100 | 0x104 | 0x108 | 0x10C => self.timers[(off as usize - 0x100) / 4].counter,
            0x102 | 0x106 | 0x10A | 0x10E => self.timers[(off as usize - 0x102) / 4].ctl & 0xC7,
            0x120..=0x126 => self.siodata[(off as usize - 0x120) / 2],
            0x128 => self.siocnt,
            0x12A => self.io_latch[0x12A / 2],
            0x130 => self.keyinput,
            0x132 => self.keycnt,
            0x134 => self.rcnt,
            0x136 | 0x138 | 0x13A | 0x13C | 0x140 | 0x150..=0x15E => 0,
            0x200 => self.ie,
            0x202 => self.iflag,
            0x204 => self.waitcnt,
            0x206 | 0x20A => 0,
            0x208 => self.ime,
            0x300 => self.postflg as u16,
            0x302 => 0,
            0x800 => self.memctl as u16,
            0x802 => (self.memctl >> 16) as u16,
            _ => self.open_bus(a),
        }
    }

    fn io_write8(&mut self, addr: u32, v: u8) {
        let off = addr - 0x0400_0000;
        match off {
            0x060..=0x0AF => {
                self.flush_apu();
                self.apu.write8(off, v);
            }
            // Writing 1s acknowledges; the other byte is untouched.
            0x202 => self.iflag &= !(v as u16),
            0x203 => self.iflag &= !((v as u16) << 8),
            0x300 => self.postflg = v & 1,
            0x301 => self.halted = true,
            _ if off < 0x400 => {
                let i = (off / 2) as usize;
                let cur = self.io_latch[i];
                let merged = if off & 1 == 0 { (cur & 0xFF00) | v as u16 } else { (cur & 0x00FF) | (v as u16) << 8 };
                self.io_write16(addr & !1, merged);
            }
            _ => {}
        }
    }

    fn io_write16(&mut self, a: u32, v: u16) {
        let off = if a & 0xFFFF == 0x0800 || a & 0xFFFF == 0x0802 { 0x800 | (a & 2) } else { a - 0x0400_0000 };
        if off < 0x400 {
            self.io_latch[(off / 2) as usize] = v;
        }
        match off {
            0x004 => self.dispstat = (self.dispstat & 7) | (v & 0xFF38),
            0x006 => {}
            0x000..=0x05E => self.ppu.write16(off, v),
            0x060..=0x0AE => {
                self.flush_apu();
                self.apu.write8(off, v as u8);
                self.apu.write8(off + 1, (v >> 8) as u8);
            }
            0x0B0..=0x0DE => self.dma_write(off, v),
            0x100..=0x10E => self.timer_write(off, v),
            0x120..=0x126 => self.siodata[(off as usize - 0x120) / 2] = v,
            0x128 => {
                // No link partner: a started transfer ends at once (all
                // ones received) and raises its IRQ if enabled.
                self.siocnt = v & !0x80;
                if v & 0x80 != 0 {
                    self.siodata = [0xFFFF; 4];
                    if v & 0x4000 != 0 {
                        self.raise(irq::SERIAL);
                    }
                }
            }
            0x130 => {}
            0x132 => {
                self.keycnt = v & 0xC3FF;
                self.check_keypad();
            }
            0x134 => self.rcnt = v,
            0x200 => self.ie = v & 0x3FFF,
            0x202 => self.iflag &= !v,
            0x204 => self.set_waitcnt(v),
            0x208 => self.ime = v & 1,
            0x300 => {
                self.postflg = v as u8 & 1;
                self.halted = true;
            }
            0x800 => self.memctl = (self.memctl & 0xFFFF_0000) | v as u32,
            0x802 => self.memctl = (self.memctl & 0xFFFF) | (v as u32) << 16,
            _ => {}
        }
    }

    pub fn raise(&mut self, bits: u16) {
        self.iflag |= bits;
    }

    pub fn irq_line(&self) -> bool {
        self.ime & 1 != 0 && self.ie & self.iflag != 0
    }

    pub fn set_keys(&mut self, pressed: u16) {
        self.keyinput = !pressed & 0x3FF;
        self.check_keypad();
    }

    fn check_keypad(&mut self) {
        if self.keycnt & 0x4000 == 0 {
            return;
        }
        let sel = self.keycnt & 0x3FF;
        let down = !self.keyinput & 0x3FF;
        let hit = if self.keycnt & 0x8000 != 0 { sel != 0 && down & sel == sel } else { down & sel != 0 };
        if hit {
            self.raise(irq::KEYPAD);
        }
    }

    // ---- timers ----

    fn timer_write(&mut self, off: u32, v: u16) {
        let i = ((off - 0x100) / 4) as usize;
        if off & 2 == 0 {
            self.timers[i].reload = v;
            return;
        }
        let t = &mut self.timers[i];
        let was_on = t.ctl & 0x80 != 0;
        t.ctl = v & 0xC7;
        if !was_on && v & 0x80 != 0 {
            t.counter = t.reload;
            t.acc = 0;
        }
    }

    fn tick_timers(&mut self, cycles: u32) {
        const SHIFT: [u32; 4] = [0, 6, 8, 10];
        for i in 0..4 {
            let t = &mut self.timers[i];
            if t.ctl & 0x80 == 0 || (i > 0 && t.ctl & 4 != 0) {
                continue;
            }
            let sh = SHIFT[(t.ctl & 3) as usize];
            t.acc += cycles;
            let ticks = t.acc >> sh;
            t.acc &= (1 << sh) - 1;
            if ticks > 0 {
                self.timer_add(i, ticks);
            }
        }
    }

    fn timer_add(&mut self, i: usize, mut ticks: u32) {
        while ticks > 0 {
            let t = &mut self.timers[i];
            let room = 0x10000 - t.counter as u32;
            if ticks < room {
                t.counter += ticks as u16;
                return;
            }
            ticks -= room;
            t.counter = t.reload;
            self.timer_overflow(i);
            // A reload of FFFFh overflows every tick: bound the work.
            if ticks > 0 && self.timers[i].reload == 0xFFFF && ticks > 0x10000 {
                ticks %= 0x10000;
            }
        }
    }

    fn timer_overflow(&mut self, i: usize) {
        if self.timers[i].ctl & 0x40 != 0 {
            self.raise(irq::TIMER0 << i);
        }
        if i < 2 {
            self.flush_apu();
            let want = self.apu.timer_overflow(i);
            for (fifo, ch) in [(1u8, 1usize), (2, 2)] {
                if want & fifo != 0 {
                    let d = &self.dma[ch];
                    let target = if fifo == 1 { 0x0400_00A0 } else { 0x0400_00A4 };
                    if d.enabled() && d.timing() == 3 && d.dad & !3 == target {
                        self.dma_pending |= 1 << ch;
                    }
                }
            }
        }
        if i < 3 {
            let n = &self.timers[i + 1];
            if n.ctl & 0x84 == 0x84 {
                self.timer_add(i + 1, 1);
            }
        }
    }

    /// Cycles until the next timer overflow (for skipping idle time).
    fn cycles_to_timer(&self) -> u32 {
        const SHIFT: [u32; 4] = [0, 6, 8, 10];
        let mut best = u32::MAX;
        for (i, t) in self.timers.iter().enumerate() {
            if t.ctl & 0x80 == 0 || (i > 0 && t.ctl & 4 != 0) {
                continue;
            }
            let sh = SHIFT[(t.ctl & 3) as usize];
            let ticks = 0x10000 - t.counter as u32;
            let c = (ticks << sh).saturating_sub(t.acc);
            best = best.min(c.max(1));
        }
        best
    }

    // ---- DMA ----

    fn dma_write(&mut self, off: u32, v: u16) {
        let i = ((off - 0xB0) / 12) as usize;
        let r = (off - 0xB0) % 12;
        let d = &mut self.dma[i];
        match r {
            0 => d.sad = (d.sad & 0xFFFF_0000) | v as u32,
            2 => d.sad = (d.sad & 0xFFFF) | (v as u32) << 16,
            4 => d.dad = (d.dad & 0xFFFF_0000) | v as u32,
            6 => d.dad = (d.dad & 0xFFFF) | (v as u32) << 16,
            8 => d.cnt_l = v,
            _ => {
                let was = d.enabled();
                d.cnt_h = v;
                if !was && d.enabled() {
                    let (smask, dmask) = match i {
                        0 => (0x07FF_FFFF, 0x07FF_FFFF),
                        3 => (0x0FFF_FFFF, 0x0FFF_FFFF),
                        _ => (0x0FFF_FFFF, 0x07FF_FFFF),
                    };
                    d.src = d.sad & smask;
                    d.dst = d.dad & dmask;
                    d.count = Self::dma_len(i, d.cnt_l);
                    if d.timing() == 0 {
                        self.dma_pending |= 1 << i;
                    }
                }
            }
        }
    }

    /// Word count: 14 bits (16 for DMA3), 0 meaning the maximum.
    fn dma_len(i: usize, n: u16) -> u32 {
        let (n, max) = if i == 3 { (n as u32, 0x10000) } else { ((n & 0x3FFF) as u32, 0x4000) };
        if n == 0 { max } else { n }
    }

    /// Start the channels with start timing `timing` (1 V-blank, 2
    /// H-blank, 3 special).
    fn dma_trigger(&mut self, timing: u16) {
        for i in 0..4 {
            let d = &self.dma[i];
            if d.enabled() && d.timing() == timing && !(timing == 3 && (i == 1 || i == 2)) {
                self.dma_pending |= 1 << i;
            }
        }
    }

    /// Run the pending channels, highest priority first.
    pub fn run_dma(&mut self) {
        while self.dma_pending != 0 {
            let i = self.dma_pending.trailing_zeros() as usize;
            self.dma_pending &= !(1 << i);
            if self.dma[i].enabled() {
                self.dma_transfer(i);
            }
        }
    }

    fn dma_transfer(&mut self, i: usize) {
        let d = self.dma[i];
        let sound = (i == 1 || i == 2) && d.timing() == 3;
        let wide = sound || d.cnt_h & 0x400 != 0;
        let n = if sound { 4 } else { d.count };
        let unit = if wide { 4 } else { 2 };
        let step = |ctl: u16| -> i32 {
            match ctl {
                0 | 3 => unit,
                1 => -unit,
                _ => 0,
            }
        };
        let sstep = step((d.cnt_h >> 7) & 3);
        let dstep = if sound { 0 } else { step((d.cnt_h >> 5) & 3) };
        let (mut s, mut t) = (d.src, d.dst);
        if i == 3 && self.cart.eeprom_at(if t >> 24 == 0xD { t } else { s }) {
            self.cart.backup.eeprom_dma(n);
        }
        let (rs, rd) = (((s >> 24) & 0xF) as usize, ((t >> 24) & 0xF) as usize);
        let wi = if wide { 2 } else { 0 };
        let first = self.waits[rs][wi] + self.waits[rd][wi];
        let rest = self.waits[rs][wi + 1] + self.waits[rd][wi + 1];
        let rom_both = rs >= 8 && rd >= 8;
        self.pending += first + rest * (n - 1) + if rom_both { 4 } else { 2 };
        for _ in 0..n {
            if wide {
                let v = self.read32_raw(s & !3);
                self.write32_raw(t & !3, v);
            } else {
                let v = self.read16_raw(s & !1);
                self.write16_raw(t & !1, v);
            }
            s = s.wrapping_add(sstep as u32);
            t = t.wrapping_add(dstep as u32);
        }
        let d = &mut self.dma[i];
        d.src = s;
        d.dst = t;
        if d.cnt_h & 0x4000 != 0 {
            self.iflag |= irq::DMA0 << i;
        }
        let d = &mut self.dma[i];
        if d.cnt_h & 0x200 != 0 && d.timing() != 0 {
            d.count = Self::dma_len(i, d.cnt_l);
            if (d.cnt_h >> 5) & 3 == 3 {
                let dmask = if i == 3 { 0x0FFF_FFFF } else { 0x07FF_FFFF };
                d.dst = d.dad & dmask;
            }
        } else {
            d.cnt_h &= !0x8000;
        }
    }

    // ---- time ----

    fn flush_apu(&mut self) {
        if self.apu_pending > 0 {
            self.apu.run(self.apu_pending);
            self.apu_pending = 0;
        }
    }

    /// Move time on by the cycles spent (`pending`), running DMA that
    /// became due.
    pub fn advance(&mut self) {
        self.run_dma();
        while self.pending > 0 {
            let c = std::mem::take(&mut self.pending);
            self.step_time(c);
            self.run_dma();
        }
    }

    fn step_time(&mut self, mut c: u32) {
        while c > 0 {
            // Up to the next line event.
            let next = if self.line_cycle < HDRAW_CYCLES {
                HDRAW_CYCLES
            } else if self.line_cycle < HBLANK_FLAG {
                HBLANK_FLAG
            } else {
                LINE_CYCLES
            };
            let n = c.min(next - self.line_cycle);
            self.now += n as u64;
            self.apu_pending += n;
            self.tick_timers(n);
            self.line_cycle += n;
            c -= n;
            if self.line_cycle == HDRAW_CYCLES && (self.vcount as usize) < HEIGHT {
                self.ppu.render_line(self.vcount as usize);
            }
            if self.line_cycle == HBLANK_FLAG {
                self.dispstat |= 2;
                let visible = (self.vcount as usize) < HEIGHT;
                if visible && self.dispstat & 0x10 != 0 {
                    self.raise(irq::HBLANK);
                }
                if visible {
                    self.dma_trigger(2);
                }
                // Video capture DMA3: lines 2..=161.
                if (2..162).contains(&self.vcount) {
                    let d = &self.dma[3];
                    if d.enabled() && d.timing() == 3 {
                        self.dma_pending |= 8;
                    }
                }
            }
            if self.line_cycle == LINE_CYCLES {
                self.line_cycle = 0;
                self.flush_apu();
                self.next_line();
            }
        }
    }

    fn next_line(&mut self) {
        self.dispstat &= !2;
        self.vcount = (self.vcount + 1) % LINES as u16;
        if self.vcount == 162 {
            let d = &mut self.dma[3];
            if d.enabled() && d.timing() == 3 {
                d.cnt_h &= !0x8000;
            }
        }
        if self.vcount as usize == HEIGHT {
            self.dispstat |= 1;
            if self.dispstat & 8 != 0 {
                self.raise(irq::VBLANK);
            }
            self.dma_trigger(1);
            self.ppu.vblank();
            self.frame_done = true;
        }
        if self.vcount == 227 {
            self.dispstat &= !1;
        }
        let lyc = self.dispstat >> 8;
        if self.vcount == lyc {
            self.dispstat |= 4;
            if self.dispstat & 0x20 != 0 {
                self.raise(irq::VCOUNT);
            }
        } else {
            self.dispstat &= !4;
        }
    }

    /// Halted: let time pass until an enabled interrupt is requested (or
    /// the frame ends).
    pub fn idle_until_irq(&mut self) {
        while self.halted && !self.frame_done {
            if self.ie & self.iflag != 0 {
                self.halted = false;
                return;
            }
            let to_line = if self.line_cycle < HDRAW_CYCLES {
                HDRAW_CYCLES
            } else if self.line_cycle < HBLANK_FLAG {
                HBLANK_FLAG
            } else {
                LINE_CYCLES
            } - self.line_cycle;
            let n = to_line.min(self.cycles_to_timer()).max(1);
            self.pending += n;
            self.advance();
        }
        if self.ie & self.iflag != 0 {
            self.halted = false;
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.ewram);
        w.bytes(&self.iwram);
        w.u16(self.ie);
        w.u16(self.iflag);
        w.u16(self.ime);
        w.u16(self.waitcnt);
        w.u8(self.postflg);
        w.bool(self.halted);
        w.bool(self.intr_wait);
        w.u16(self.dispstat);
        w.u16(self.vcount);
        w.u32(self.line_cycle);
        for t in &self.timers {
            w.u16(t.reload);
            w.u16(t.ctl);
            w.u16(t.counter);
            w.u32(t.acc);
        }
        for d in &self.dma {
            for v in [d.sad, d.dad, d.cnt_l as u32, d.cnt_h as u32, d.src, d.dst, d.count] {
                w.u32(v);
            }
        }
        w.u8(self.dma_pending);
        w.u16(self.keycnt);
        w.u16(self.siocnt);
        w.u16(self.rcnt);
        w.u16s(&self.siodata);
        w.u32(self.memctl);
        w.u16s(&self.io_latch);
        w.u64(self.now);
        w.u32(self.last_fetch);
        w.u32(self.bios_latch);
        w.bool(self.in_bios);
        w.u32(self.rom_next);
        self.ppu.save(w);
        self.apu.save(w);
        self.cart.backup.save(w);
        w.bool(self.cart.rtc.is_some());
        if let Some(r) = &self.cart.rtc {
            r.save(w);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        r.bytes_into(&mut self.ewram)?;
        r.bytes_into(&mut self.iwram)?;
        self.ie = r.u16()?;
        self.iflag = r.u16()?;
        self.ime = r.u16()?;
        let wc = r.u16()?;
        self.set_waitcnt(wc);
        self.postflg = r.u8()?;
        self.halted = r.bool()?;
        self.intr_wait = r.bool()?;
        self.dispstat = r.u16()?;
        self.vcount = r.u16()?;
        self.line_cycle = r.u32()?;
        for t in &mut self.timers {
            t.reload = r.u16()?;
            t.ctl = r.u16()?;
            t.counter = r.u16()?;
            t.acc = r.u32()?;
        }
        for d in &mut self.dma {
            d.sad = r.u32()?;
            d.dad = r.u32()?;
            d.cnt_l = r.u32()? as u16;
            d.cnt_h = r.u32()? as u16;
            d.src = r.u32()?;
            d.dst = r.u32()?;
            d.count = r.u32()?;
        }
        self.dma_pending = r.u8()?;
        self.keycnt = r.u16()?;
        self.siocnt = r.u16()?;
        self.rcnt = r.u16()?;
        r.u16s_into(&mut self.siodata)?;
        self.memctl = r.u32()?;
        r.u16s_into(&mut self.io_latch)?;
        self.now = r.u64()?;
        self.last_fetch = r.u32()?;
        self.bios_latch = r.u32()?;
        self.in_bios = r.bool()?;
        self.rom_next = r.u32()?;
        self.ppu.load(r)?;
        self.apu.load(r)?;
        self.cart.backup.load(r)?;
        if r.bool()? {
            if self.cart.rtc.is_none() {
                self.cart.rtc = Some(super::rtc::Rtc::new());
            }
            self.cart.rtc.as_mut().unwrap().load(r)?;
        }
        self.pending = 0;
        self.apu_pending = 0;
        self.frame_done = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bus() -> Bus {
        let mut rom = vec![0u8; 0x400];
        rom[0xB2] = 0x96;
        Bus::new(Cart::new(rom).unwrap())
    }

    /// A 32-bit read of DMA3CNT: the write-only word count half reads 0,
    /// the control half its value (the enable bit is what games poll).
    #[test]
    fn dma_count_reads_zero_beside_its_control() {
        let mut b = bus();
        b.write16_raw(0x0400_00DC, 0x1234);
        b.write16_raw(0x0400_00DE, 0x0400);
        assert_eq!(b.read32_raw(0x0400_00DC), 0x0400_0000);
    }

    /// Timers count with their prescaler and reload on overflow, raising
    /// their IRQ.
    #[test]
    fn timer_overflow_reloads_and_interrupts() {
        let mut b = bus();
        b.write16_raw(0x0400_0100, 0xFFF0);
        b.write16_raw(0x0400_0102, 0x00C1); // F/64, IRQ, start
        b.pending = 64 * 16;
        b.advance();
        assert_eq!(b.iflag & irq::TIMER0, irq::TIMER0);
        assert_eq!(b.read16_raw(0x0400_0100), 0xFFF0);
    }

    /// Byte writes to write-only display registers keep the other byte.
    #[test]
    fn io_byte_writes_merge_with_the_last_written_halfword() {
        let mut b = bus();
        b.write16_raw(0x0400_0040, 0x1234); // WIN0H
        b.write8_raw(0x0400_0040, 0x56);
        assert_eq!(b.io_latch[0x20], 0x1256);
    }

    /// Immediate DMA copies with increments and clears its enable bit.
    #[test]
    fn immediate_dma_copies_and_stops() {
        let mut b = bus();
        for i in 0..8u32 {
            b.write16_raw(0x0200_0000 + 2 * i, i as u16 + 1);
        }
        b.write32_raw(0x0400_00D4, 0x0200_0000);
        b.write32_raw(0x0400_00D8, 0x0300_0100);
        b.write16_raw(0x0400_00DC, 8);
        b.write16_raw(0x0400_00DE, 0x8000);
        b.advance();
        assert_eq!(b.read16_raw(0x0300_010E), 8);
        assert_eq!(b.dma[3].cnt_h & 0x8000, 0);
    }
}

/// VRAM offset: 96 KiB, mirrored in 128 KiB steps; the upper 32 KiB of
/// each 128 KiB repeat the OBJ area (10000h-17FFFh).
#[inline]
fn vram_off(a: u32) -> usize {
    let o = a & 0x1FFFF;
    (if o >= 0x18000 { o - 0x8000 } else { o }) as usize
}

#[inline]
fn le16(m: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([m[o], m[o + 1]])
}

#[inline]
fn le32(m: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([m[o], m[o + 1], m[o + 2], m[o + 3]])
}

#[inline]
fn put16(m: &mut [u8], o: usize, v: u16) {
    m[o..o + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn put32(m: &mut [u8], o: usize, v: u32) {
    m[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

impl aruan_arm7::Bus for Bus {
    #[inline]
    fn read8(&mut self, addr: u32, seq: bool) -> u8 {
        self.pending += self.cost(addr, seq, false, false);
        self.read8_raw(addr)
    }

    #[inline]
    fn read16(&mut self, addr: u32, seq: bool) -> u16 {
        self.pending += self.cost(addr, seq, false, false);
        self.read16_raw(addr)
    }

    #[inline]
    fn read32(&mut self, addr: u32, seq: bool) -> u32 {
        self.pending += self.cost(addr, seq, true, false);
        self.read32_raw(addr)
    }

    #[inline]
    fn write8(&mut self, addr: u32, value: u8, seq: bool) {
        self.pending += self.cost(addr, seq, false, false);
        self.write8_raw(addr, value);
    }

    #[inline]
    fn write16(&mut self, addr: u32, value: u16, seq: bool) {
        self.pending += self.cost(addr, seq, false, false);
        self.write16_raw(addr, value);
    }

    #[inline]
    fn write32(&mut self, addr: u32, value: u32, seq: bool) {
        self.pending += self.cost(addr, seq, true, false);
        self.write32_raw(addr, value);
    }

    #[inline]
    fn fetch16(&mut self, addr: u32, seq: bool) -> u16 {
        self.pending += self.cost(addr, seq, false, true);
        self.in_bios = addr < 0x4000;
        let v = self.read16_raw(addr);
        self.last_fetch = v as u32 * 0x0001_0001;
        if self.in_bios {
            self.bios_latch = self.last_fetch;
        }
        v
    }

    #[inline]
    fn fetch32(&mut self, addr: u32, seq: bool) -> u32 {
        self.pending += self.cost(addr, seq, true, true);
        self.in_bios = addr < 0x4000;
        let v = self.read32_raw(addr);
        self.last_fetch = v;
        if self.in_bios {
            self.bios_latch = v;
        }
        v
    }

    #[inline]
    fn idle(&mut self, cycles: u32) {
        self.pending += cycles;
    }

    #[inline]
    fn irq(&self) -> bool {
        self.irq_line()
    }

    fn swi(&mut self, n: u8, r: &mut [u32; 4]) -> Swi {
        // A SWI returns through the BIOS: its reads then show E3A02004h,
        // the opcode the real one fetched last (GBATEK).
        self.bios_latch = 0xE3A0_2004;
        super::bios::swi(self, n, r)
    }
}
