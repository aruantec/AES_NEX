//! 2C02 / 2C07 picture processor, stepped one dot at a time.
//!
//! The background runs the real fetch pipeline (name, attribute and two
//! pattern fetches per tile into 16-bit shifters), so mid-scanline
//! register writes, scroll splits and mapper IRQs land where they do on
//! the chip. Sprites are evaluated at the end of each line for the
//! next and fetched in dots 257-320 with the same address pattern the
//! chip uses (A12 watchers count those fetches).

use super::cart::Region;
use super::mapper::{Fetch, Mapper};
use aruan_snap::{Reader, Result, Writer};

pub const WIDTH: usize = 256;
pub const HEIGHT: usize = 240;

/// Frames an unrefreshed open-bus bit keeps its value (~0.6 s).
const DECAY_FRAMES: u64 = 36;

pub struct Ppu {
    pub region: Region,
    pub ctrl: u8,
    pub mask: u8,
    vbl: bool,
    sprite0_hit: bool,
    overflow: bool,
    pub oam_addr: u8,
    pub oam: [u8; 256],
    sec: [u8; 32],
    /// Current / temporary VRAM address, fine x, write toggle.
    pub v: u16,
    pub t: u16,
    pub x: u8,
    w: bool,
    read_buf: u8,
    /// Last value on the CPU-side data bus and when each bit was last
    /// driven (frame number).
    latch: u8,
    latch_age: [u64; 8],
    pub palette: [u8; 32],
    pub ciram: [u8; 0x800],
    pub line: i32,
    pub dot: u32,
    pub frame: u64,
    odd: bool,
    /// This frame's pre-render line loses its last dot.
    skip_dot: bool,
    /// $2002 read one dot before vblank: the flag is not set this frame.
    suppress_vbl: bool,
    // Background pipeline.
    nt: u8,
    at: u8,
    pt_lo: u8,
    pt_hi: u8,
    bg_lo: u16,
    bg_hi: u16,
    at_lo: u16,
    at_hi: u16,
    // Sprites for the current line.
    spr_count: usize,
    spr_x: [u8; 8],
    spr_attr: [u8; 8],
    spr_lo: [u8; 8],
    spr_hi: [u8; 8],
    spr_zero_line: bool,
    /// Next line's evaluation result (sprite 0 present).
    spr_zero_next: bool,
    /// Palette index (6 bits) | emphasis << 6, per pixel.
    pub frame_buf: Vec<u16>,
    /// A frame finished (start of vblank).
    pub frame_done: bool,
}

impl Ppu {
    pub fn new(region: Region) -> Self {
        Self {
            region,
            ctrl: 0,
            mask: 0,
            vbl: false,
            sprite0_hit: false,
            overflow: false,
            oam_addr: 0,
            oam: [0; 256],
            sec: [0xFF; 32],
            v: 0,
            t: 0,
            x: 0,
            w: false,
            read_buf: 0,
            latch: 0,
            latch_age: [0; 8],
            palette: [0; 32],
            ciram: [0; 0x800],
            line: 0,
            dot: 0,
            frame: 0,
            odd: false,
            skip_dot: false,
            suppress_vbl: false,
            nt: 0,
            at: 0,
            pt_lo: 0,
            pt_hi: 0,
            bg_lo: 0,
            bg_hi: 0,
            at_lo: 0,
            at_hi: 0,
            spr_count: 0,
            spr_x: [0; 8],
            spr_attr: [0; 8],
            spr_lo: [0; 8],
            spr_hi: [0; 8],
            spr_zero_line: false,
            spr_zero_next: false,
            frame_buf: vec![0; WIDTH * HEIGHT],
            frame_done: false,
        }
    }

    pub fn reset(&mut self) {
        self.ctrl = 0;
        self.mask = 0;
        self.w = false;
        self.read_buf = 0;
        self.odd = false;
    }

    fn lines(&self) -> i32 {
        if self.region == Region::Ntsc { 262 } else { 312 }
    }

    /// The pre-render line.
    fn pre(&self) -> i32 {
        self.lines() - 1
    }

    /// First vblank line: right after the post-render line on NTSC/PAL;
    /// Dendy idles 51 lines before vblank.
    fn vbl_line(&self) -> i32 {
        if self.region == Region::Dendy { 291 } else { 241 }
    }

    pub fn rendering(&self) -> bool {
        self.mask & 0x18 != 0
    }

    /// Level of the /NMI output.
    pub fn nmi(&self) -> bool {
        self.vbl && self.ctrl & 0x80 != 0
    }

    // ---- CPU-side registers ----

    fn refresh(&mut self, v: u8, bits: u8) {
        self.latch = (self.latch & !bits) | (v & bits);
        for b in 0..8 {
            if bits & (1 << b) != 0 {
                self.latch_age[b] = self.frame;
            }
        }
    }

    fn decayed_latch(&mut self) -> u8 {
        for b in 0..8 {
            if self.frame.saturating_sub(self.latch_age[b]) > DECAY_FRAMES {
                self.latch &= !(1 << b);
            }
        }
        self.latch
    }

    pub fn read(&mut self, reg: u16, m: &mut dyn Mapper) -> u8 {
        match reg & 7 {
            2 => {
                let lo = self.decayed_latch() & 0x1F;
                let v = (self.vbl as u8) << 7 | (self.sprite0_hit as u8) << 6 | (self.overflow as u8) << 5 | lo;
                // A read on the dot the flag would be set reads it clear
                // and keeps it from being set at all this frame.
                if self.line == self.vbl_line() && self.dot == 1 {
                    self.suppress_vbl = true;
                }
                self.vbl = false;
                self.w = false;
                self.refresh(v, 0xE0);
                v
            }
            4 => {
                let mut v = self.oam[self.oam_addr as usize];
                if self.oam_addr & 3 == 2 {
                    v &= 0xE3;
                }
                if self.rendering() && (self.line < 240 || self.line == self.pre()) && (1..=64).contains(&self.dot) {
                    v = 0xFF; // secondary OAM clear reads back 0xFF
                }
                self.refresh(v, 0xFF);
                v
            }
            7 => {
                let addr = self.v & 0x3FFF;
                let v = if addr >= 0x3F00 {
                    let p = self.palette[pal_index(addr)] & if self.mask & 1 != 0 { 0x30 } else { 0x3F };
                    // The buffer is filled from the nametable "under" the palette.
                    m.ppu_addr(addr - 0x1000);
                    self.read_buf = m.ppu_read(addr - 0x1000, Fetch::Other, &self.ciram);
                    let v = (self.decayed_latch() & 0xC0) | p;
                    self.refresh(v, 0x3F);
                    v
                } else {
                    let v = self.read_buf;
                    m.ppu_addr(addr);
                    self.read_buf = m.ppu_read(addr, Fetch::Other, &self.ciram);
                    self.refresh(v, 0xFF);
                    v
                };
                self.data_increment(m);
                v
            }
            _ => self.decayed_latch(),
        }
    }

    /// Debug read without side effects.
    pub fn peek(&self, reg: u16) -> u8 {
        match reg & 7 {
            2 => (self.vbl as u8) << 7 | (self.sprite0_hit as u8) << 6 | (self.overflow as u8) << 5 | (self.latch & 0x1F),
            4 => self.oam[self.oam_addr as usize],
            7 => self.read_buf,
            _ => self.latch,
        }
    }

    pub fn write(&mut self, reg: u16, v: u8, m: &mut dyn Mapper) {
        self.refresh(v, 0xFF);
        match reg & 7 {
            0 => {
                self.ctrl = v;
                self.t = (self.t & !0x0C00) | ((v as u16 & 3) << 10);
            }
            1 => self.mask = v,
            3 => self.oam_addr = v,
            4 => {
                if self.rendering() && (self.line < 240 || self.line == self.pre()) {
                    // Writes during rendering only bump the high bits.
                    self.oam_addr = self.oam_addr.wrapping_add(4);
                } else {
                    self.oam[self.oam_addr as usize] = v;
                    self.oam_addr = self.oam_addr.wrapping_add(1);
                }
            }
            5 => {
                if !self.w {
                    self.t = (self.t & !0x001F) | (v as u16 >> 3);
                    self.x = v & 7;
                } else {
                    self.t = (self.t & !0x73E0) | ((v as u16 & 7) << 12) | ((v as u16 & 0xF8) << 2);
                }
                self.w = !self.w;
            }
            6 => {
                if !self.w {
                    self.t = (self.t & 0x00FF) | ((v as u16 & 0x3F) << 8);
                } else {
                    self.t = (self.t & 0x7F00) | v as u16;
                    self.v = self.t;
                    m.ppu_addr(self.v & 0x3FFF);
                }
                self.w = !self.w;
            }
            7 => {
                let addr = self.v & 0x3FFF;
                if addr >= 0x3F00 {
                    self.palette[pal_index(addr)] = v & 0x3F;
                } else {
                    m.ppu_addr(addr);
                    m.ppu_write(addr, v, &mut self.ciram);
                }
                self.data_increment(m);
            }
            _ => {}
        }
    }

    /// PPUDATA access moves v by 1 or 32 — or, while rendering, bumps
    /// coarse X and Y at once (the fetch logic owns the increment).
    fn data_increment(&mut self, m: &mut dyn Mapper) {
        if self.rendering() && (self.line < 240 || self.line == self.pre()) {
            self.inc_x();
            self.inc_y();
        } else {
            self.v = self.v.wrapping_add(if self.ctrl & 4 != 0 { 32 } else { 1 }) & 0x7FFF;
            m.ppu_addr(self.v & 0x3FFF);
        }
    }

    // ---- scroll helpers ----

    fn inc_x(&mut self) {
        if self.v & 0x1F == 31 {
            self.v = (self.v & !0x1F) ^ 0x0400;
        } else {
            self.v += 1;
        }
    }

    fn inc_y(&mut self) {
        if self.v & 0x7000 != 0x7000 {
            self.v += 0x1000;
            return;
        }
        self.v &= !0x7000;
        let mut y = (self.v >> 5) & 31;
        if y == 29 {
            y = 0;
            self.v ^= 0x0800;
        } else if y == 31 {
            y = 0;
        } else {
            y += 1;
        }
        self.v = (self.v & !0x03E0) | (y << 5);
    }

    fn fetch(&mut self, m: &mut dyn Mapper, addr: u16, kind: Fetch) -> u8 {
        m.ppu_addr(addr);
        m.ppu_read(addr, kind, &self.ciram)
    }

    // ---- the dot clock ----

    pub fn tick(&mut self, m: &mut dyn Mapper) {
        let line = self.line;
        let dot = self.dot;
        let pre = line == self.pre();
        let visible = (0..240).contains(&line);
        let rendering = self.rendering();

        if dot == 0 && (visible || pre) {
            m.scanline(if pre { -1 } else { line }, rendering);
        }

        // Shift, then reload / fetch, then output: the pixel at dot d
        // comes from the shifters' high byte after d-1 shifts.
        if (visible || pre) && rendering && ((2..=257).contains(&dot) || (322..=337).contains(&dot)) {
            self.shift();
        }
        if (visible || pre) && rendering {
            self.background(m, dot, pre);
            if dot == 257 {
                // Sprite evaluation for the next line (none after the
                // pre-render line's evaluation: line 0 shows no sprites).
                if pre {
                    self.spr_count_next(0, false);
                } else {
                    self.evaluate(line);
                }
            }
            if (257..=320).contains(&dot) {
                self.oam_addr = 0;
                self.sprite_fetch(m, dot, if pre { -1 } else { line });
            }
        }

        if visible && (1..=256).contains(&dot) {
            self.pixel(dot as usize - 1, line as usize);
        }

        if line == self.vbl_line() && dot == 1 {
            if !self.suppress_vbl {
                self.vbl = true;
            }
            self.suppress_vbl = false;
            self.frame_done = true;
        }
        if pre && dot == 1 {
            self.vbl = false;
            self.sprite0_hit = false;
            self.overflow = false;
        }

        // Advance; the NTSC pre-render line is one dot short on odd
        // frames while rendering.
        // Odd NTSC frames are one dot short while rendering. The decision
        // samples rendering at dot 337 of the pre-render line (one dot
        // either way fails ppu_vbl_nmi/10-even_odd_timing); the frame
        // then starts at dot 1.
        if pre && dot == 337 {
            self.skip_dot = self.odd && self.rendering() && self.region == Region::Ntsc;
        }
        self.dot += 1;
        if self.dot > 340 {
            self.dot = if self.skip_dot { 1 } else { 0 };
            self.skip_dot = false;
            self.line += 1;
            if self.line > self.pre() {
                self.line = 0;
                self.frame += 1;
                self.odd = !self.odd;
            }
        }
    }

    fn shift(&mut self) {
        self.bg_lo <<= 1;
        self.bg_hi <<= 1;
        self.at_lo <<= 1;
        self.at_hi <<= 1;
    }

    fn reload(&mut self) {
        self.bg_lo = (self.bg_lo & 0xFF00) | self.pt_lo as u16;
        self.bg_hi = (self.bg_hi & 0xFF00) | self.pt_hi as u16;
        self.at_lo = (self.at_lo & 0xFF00) | if self.at & 1 != 0 { 0xFF } else { 0 };
        self.at_hi = (self.at_hi & 0xFF00) | if self.at & 2 != 0 { 0xFF } else { 0 };
    }

    fn background(&mut self, m: &mut dyn Mapper, dot: u32, pre: bool) {
        let fetching = (1..=256).contains(&dot) || (321..=336).contains(&dot);
        if fetching {
            match dot & 7 {
                1 => {
                    if dot >= 9 {
                        self.reload();
                    }
                    let a = 0x2000 | (self.v & 0x0FFF);
                    self.nt = self.fetch(m, a, Fetch::Name);
                }
                3 => {
                    let v = self.v;
                    let a = 0x23C0 | (v & 0x0C00) | ((v >> 4) & 0x38) | ((v >> 2) & 7);
                    let at = self.fetch(m, a, Fetch::Attr);
                    let shift = ((v >> 4) & 4) | (v & 2);
                    self.at = (at >> shift) & 3;
                }
                5 => {
                    let a = self.bg_addr();
                    self.pt_lo = self.fetch(m, a, Fetch::Bg);
                }
                7 => {
                    let a = self.bg_addr() + 8;
                    self.pt_hi = self.fetch(m, a, Fetch::Bg);
                }
                0 => {
                    self.inc_x();
                    if dot == 256 {
                        self.inc_y();
                    }
                }
                _ => {}
            }
        } else if dot == 257 {
            self.reload();
            self.v = (self.v & !0x041F) | (self.t & 0x041F);
        } else if dot == 337 {
            self.reload();
            let a = 0x2000 | (self.v & 0x0FFF);
            self.fetch(m, a, Fetch::Name);
        } else if dot == 339 {
            let a = 0x2000 | (self.v & 0x0FFF);
            self.fetch(m, a, Fetch::Name);
        }
        if pre && (280..=304).contains(&dot) {
            self.v = (self.v & !0x7BE0) | (self.t & 0x7BE0);
        }
    }

    fn bg_addr(&self) -> u16 {
        ((self.ctrl as u16 & 0x10) << 8) | ((self.nt as u16) << 4) | ((self.v >> 12) & 7)
    }

    fn sprite_height(&self) -> i32 {
        if self.ctrl & 0x20 != 0 { 16 } else { 8 }
    }

    fn spr_count_next(&mut self, n: usize, zero: bool) {
        self.spr_count = n;
        self.spr_zero_next = zero;
    }

    /// Fill secondary OAM with the sprites on `line + 1`, including the
    /// overflow search's misaligned reads after eight are found.
    fn evaluate(&mut self, line: i32) {
        let h = self.sprite_height();
        let target = line;
        self.sec = [0xFF; 32];
        let mut n = 0usize;
        let mut zero = false;
        let mut i = 0usize;
        while i < 64 && n < 8 {
            let y = self.oam[i * 4] as i32;
            if (0..h).contains(&(target - y)) {
                self.sec[n * 4..n * 4 + 4].copy_from_slice(&self.oam[i * 4..i * 4 + 4]);
                if i == 0 {
                    zero = true;
                }
                n += 1;
            }
            i += 1;
        }
        // Overflow check: the byte index drifts along with the sprite
        // index when a sprite is not in range (the hardware bug).
        let mut k = 0usize;
        while i < 64 {
            let y = self.oam[i * 4 + k] as i32;
            if (0..h).contains(&(target - y)) {
                self.overflow = true;
                break;
            }
            i += 1;
            k = (k + 1) & 3;
        }
        self.spr_count_next(n, zero);
    }

    /// Dots 257-320: eight fetch slots of 8 dots (two garbage
    /// nametable reads, then the pattern pair). Empty slots fetch tile
    /// 0xFF so the address pattern matches the chip.
    fn sprite_fetch(&mut self, m: &mut dyn Mapper, dot: u32, line: i32) {
        let slot = ((dot - 257) / 8) as usize;
        let step = (dot - 257) % 8;
        let used = slot < self.spr_count;
        let s = &self.sec[slot * 4..slot * 4 + 4];
        let (y, tile, attr, x) = if used { (s[0], s[1], s[2], s[3]) } else { (0xFF, 0xFF, 0xFF, 0xFF) };
        let h = self.sprite_height();
        let mut row = (line - y as i32).clamp(0, h - 1);
        if attr & 0x80 != 0 {
            row = h - 1 - row;
        }
        let addr = if h == 16 {
            let table = (tile as u16 & 1) << 12;
            let t = (tile & 0xFE) as u16 + if row >= 8 { 1 } else { 0 };
            table | (t << 4) | (row as u16 & 7)
        } else {
            ((self.ctrl as u16 & 0x08) << 9) | ((tile as u16) << 4) | row as u16
        };
        // Addresses go out on the first dot of each two-dot access:
        // garbage name/attribute at 257/259, pattern at 261/263.
        match step {
            0 | 2 => {
                let a = 0x2000 | (self.v & 0x0FFF);
                self.fetch(m, a, Fetch::Name);
            }
            4 => {
                let mut v = self.fetch(m, addr, Fetch::Sprite);
                if !used {
                    v = 0;
                }
                if attr & 0x40 != 0 {
                    v = v.reverse_bits();
                }
                self.spr_lo[slot] = v;
            }
            6 => {
                let mut v = self.fetch(m, addr + 8, Fetch::Sprite);
                if !used {
                    v = 0;
                }
                if attr & 0x40 != 0 {
                    v = v.reverse_bits();
                }
                self.spr_hi[slot] = v;
                self.spr_x[slot] = x;
                self.spr_attr[slot] = attr;
                if slot == 7 {
                    self.spr_zero_line = self.spr_zero_next;
                }
            }
            _ => {}
        }
    }

    fn pixel(&mut self, x: usize, y: usize) {
        let mask = self.mask;
        let mut bg = 0u8;
        if mask & 0x08 != 0 && (x >= 8 || mask & 0x02 != 0) {
            let bit = 15 - self.x as u16;
            let p = ((self.bg_lo >> bit) & 1) | (((self.bg_hi >> bit) & 1) << 1);
            if p != 0 {
                let a = ((self.at_lo >> bit) & 1) | (((self.at_hi >> bit) & 1) << 1);
                bg = (a << 2 | p) as u8;
            }
        }
        let mut spr = 0u8;
        let mut front = false;
        if mask & 0x10 != 0 && (x >= 8 || mask & 0x04 != 0) && y > 0 {
            for i in 0..self.spr_count.min(8) {
                let off = x as i32 - self.spr_x[i] as i32;
                if !(0..8).contains(&off) {
                    continue;
                }
                let bit = 7 - off;
                let p = ((self.spr_lo[i] >> bit) & 1) | (((self.spr_hi[i] >> bit) & 1) << 1);
                if p == 0 {
                    continue;
                }
                if i == 0 && self.spr_zero_line && bg & 3 != 0 && x != 255 {
                    self.sprite0_hit = true;
                }
                spr = 0x10 | (self.spr_attr[i] & 3) << 2 | p;
                front = self.spr_attr[i] & 0x20 == 0;
                break;
            }
        }
        let idx = if spr & 3 != 0 && (front || bg & 3 == 0) {
            spr
        } else if bg & 3 != 0 {
            bg
        } else {
            0
        };
        let mut colour = if self.rendering() {
            self.palette[idx as usize]
        } else if self.v & 0x3F00 == 0x3F00 {
            // Rendering off with v in palette space: that entry shows.
            self.palette[pal_index(self.v)]
        } else {
            self.palette[0]
        };
        if mask & 1 != 0 {
            colour &= 0x30;
        }
        self.frame_buf[y * WIDTH + x] = colour as u16 | ((mask as u16 >> 5) << 6);
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [self.ctrl, self.mask, self.oam_addr, self.x, self.read_buf, self.latch, self.nt, self.at, self.pt_lo, self.pt_hi] {
            w.u8(v);
        }
        for f in [self.vbl, self.sprite0_hit, self.overflow, self.w, self.odd, self.skip_dot, self.suppress_vbl, self.spr_zero_line, self.spr_zero_next] {
            w.bool(f);
        }
        w.u16(self.v);
        w.u16(self.t);
        for v in [self.bg_lo, self.bg_hi, self.at_lo, self.at_hi] {
            w.u16(v);
        }
        for a in self.latch_age {
            w.u64(a);
        }
        w.bytes(&self.oam);
        w.bytes(&self.sec);
        w.bytes(&self.palette);
        w.bytes(&self.ciram);
        w.i32(self.line);
        w.u32(self.dot);
        w.u64(self.frame);
        w.u8(self.spr_count as u8);
        for a in [&self.spr_x, &self.spr_attr, &self.spr_lo, &self.spr_hi] {
            w.bytes(a);
        }
        // The picture on screen: a loaded state shows the frame it was
        // saved on.
        w.u16s(&self.frame_buf);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.ctrl = r.u8()?;
        self.mask = r.u8()?;
        self.oam_addr = r.u8()?;
        self.x = r.u8()?;
        self.read_buf = r.u8()?;
        self.latch = r.u8()?;
        self.nt = r.u8()?;
        self.at = r.u8()?;
        self.pt_lo = r.u8()?;
        self.pt_hi = r.u8()?;
        self.vbl = r.bool()?;
        self.sprite0_hit = r.bool()?;
        self.overflow = r.bool()?;
        self.w = r.bool()?;
        self.odd = r.bool()?;
        self.skip_dot = r.bool()?;
        self.suppress_vbl = r.bool()?;
        self.spr_zero_line = r.bool()?;
        self.spr_zero_next = r.bool()?;
        self.v = r.u16()?;
        self.t = r.u16()?;
        self.bg_lo = r.u16()?;
        self.bg_hi = r.u16()?;
        self.at_lo = r.u16()?;
        self.at_hi = r.u16()?;
        for a in self.latch_age.iter_mut() {
            *a = r.u64()?;
        }
        r.bytes_into(&mut self.oam)?;
        r.bytes_into(&mut self.sec)?;
        r.bytes_into(&mut self.palette)?;
        r.bytes_into(&mut self.ciram)?;
        self.line = r.i32()?;
        self.dot = r.u32()?;
        self.frame = r.u64()?;
        self.spr_count = (r.u8()? as usize).min(8);
        r.bytes_into(&mut self.spr_x)?;
        r.bytes_into(&mut self.spr_attr)?;
        r.bytes_into(&mut self.spr_lo)?;
        r.bytes_into(&mut self.spr_hi)?;
        r.u16s_into(&mut self.frame_buf)?;
        Ok(())
    }

    pub fn status_line(&self) -> String {
        format!(
            "PPU line {} dot {} frame {} ctrl {:02X} mask {:02X} v {:04X} t {:04X} x {} vbl {} s0 {} ovf {}",
            self.line, self.dot, self.frame, self.ctrl, self.mask, self.v, self.t, self.x, self.vbl, self.sprite0_hit, self.overflow
        )
    }
}

/// Palette RAM index: 0x3F10/14/18/1C mirror the background entries.
fn pal_index(addr: u16) -> usize {
    let i = addr as usize & 0x1F;
    if i & 0x13 == 0x10 { i & 0x0F } else { i }
}
