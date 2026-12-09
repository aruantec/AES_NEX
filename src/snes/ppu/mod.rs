//! S-PPU1 + S-PPU2 picture processor, rendered per scanline with
//! catch-up for mid-line register writes.
//!
//! Line semantics: line 0 is the first line of the frame and is never
//! displayed; lines 1..=224 (1..=239 with overscan) are visible and land
//! in frame rows 0..=223 (0..=238). OBJ evaluation for line `L` runs in
//! `start_line(L)` against OAM row `L - 1`, so a sprite with Y = 0 shows
//! on the first visible row while BGs show their line `L + VOFS` (the
//! chip's well-known one-line BG offset).
//!
//! Horizontal mapping: dot `FIRST_PIXEL_DOT` (22) outputs pixel 0, dot
//! 277 outputs pixel 255. A register write at dot `d` takes effect from
//! pixel `d - 22` on; earlier pixels are rendered with the old state
//! before the write is applied.
//!
//! Every visible line is rendered into a 512-wide row (main screen on
//! odd, sub screen on even positions in hi-res; doubled pixels
//! otherwise). V-blank start turns the rows into the output frame.

mod debug;
mod render;
#[cfg(test)]
mod tests;

use aruan_snap::{Reader, Result, Writer};

/// Dot that outputs pixel 0 of a visible line.
pub const FIRST_PIXEL_DOT: u16 = 22;

const VRAM_WORDS: usize = 0x8000;
const ROW_W: usize = 512;
const MAX_ROWS: usize = 240;

/// One BG pixel: resolved BGR15 colour and its depth in the mode's
/// priority order (0 = transparent).
#[derive(Clone, Copy, Default)]
struct Px {
    color: u16,
    z: u8,
}

/// One OBJ line pixel: CGRAM index (128..=255) and priority 0-3.
#[derive(Clone, Copy, Default)]
struct ObjPx {
    cg: u8,
    prio: u8,
    opaque: bool,
}

pub struct Ppu {
    pal: bool,
    vram: Box<[u16]>,
    cgram: [u16; 256],
    oam: [u8; 544],

    // $2100
    forced_blank: bool,
    brightness: u8,
    // $2101
    obsel: u8,
    // $2102-$2104: reload word address, priority rotation, internal byte
    // address (10 bits) and the even-byte write latch.
    oam_reload: u16,
    oam_prio: bool,
    oam_addr: u16,
    oam_latch: u8,
    // $2105-$2106
    bgmode: u8,
    mosaic: u8,
    // $2107-$210C
    bg_sc: [u8; 4],
    bg_nba: [u8; 2],
    // $210D-$2114 (10 bits), the shared previous-byte latch (PPU1) and
    // the separate old-byte latch only HOFS writes update.
    bg_hofs: [u16; 4],
    bg_vofs: [u16; 4],
    ofs_prev: u8,
    hofs_old: u8,
    // Mode 7 ($210D/$210E and $211A-$2120), sign-extended.
    m7_latch: u8,
    m7sel: u8,
    m7: [i16; 4],
    m7x: i16,
    m7y: i16,
    m7hofs: i16,
    m7vofs: i16,
    // $2115-$2119
    vmain: u8,
    vaddr: u16,
    vbuf: u16,
    // $2121-$2122
    cg_addr: u8,
    cg_latch: u8,
    cg_high: bool,
    // $2123-$2133
    wsel: [u8; 3],
    wh: [u8; 4],
    wbglog: u8,
    wobjlog: u8,
    tm: u8,
    ts: u8,
    tmw: u8,
    tsw: u8,
    cgwsel: u8,
    cgadsub: u8,
    fixed: u16,
    setini: u8,

    // Read side.
    mpy: i32,
    hlatch: u16,
    vlatch: u16,
    h_hi: bool,
    v_hi: bool,
    latched: bool,
    ppu1_bus: u8,
    ppu2_bus: u8,
    range_over: bool,
    time_over: bool,
    field: bool,
    in_vblank: bool,

    // Line state.
    cur_line: u16,
    cur_x: u16,
    line_active: bool,
    mos_counter: u8,
    mos_line: u16,
    bg_buf: Box<[[Px; ROW_W]; 4]>,
    obj_line: Box<[ObjPx; 256]>,
    rows: Vec<u32>,
    row_hires: [bool; MAX_ROWS],
    weave: Vec<u32>,
    weave_hires: [bool; MAX_ROWS * 2],
    prev_interlace: bool,
    frame: Vec<u32>,
    frame_w: usize,
    frame_h: usize,
    /// 5-bit component -> 8-bit output, per master brightness.
    bright: [[u8; 32]; 16],
}

impl Ppu {
    pub fn new(pal: bool) -> Self {
        let mut bright = [[0u8; 32]; 16];
        for (b, row) in bright.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                let full = ((c << 3) | (c >> 2)) as u32;
                // Brightness 0 is black, N scales by (N + 1) / 16.
                *v = if b == 0 {
                    0
                } else {
                    (full * (b as u32 + 1) / 16) as u8
                };
            }
        }
        let mut p = Ppu {
            pal,
            vram: vec![0u16; VRAM_WORDS].into_boxed_slice(),
            cgram: [0; 256],
            oam: [0; 544],
            forced_blank: true,
            brightness: 0,
            obsel: 0,
            oam_reload: 0,
            oam_prio: false,
            oam_addr: 0,
            oam_latch: 0,
            bgmode: 0,
            mosaic: 0,
            bg_sc: [0; 4],
            bg_nba: [0; 2],
            bg_hofs: [0; 4],
            bg_vofs: [0; 4],
            ofs_prev: 0,
            hofs_old: 0,
            m7_latch: 0,
            m7sel: 0,
            m7: [0; 4],
            m7x: 0,
            m7y: 0,
            m7hofs: 0,
            m7vofs: 0,
            vmain: 0,
            vaddr: 0,
            vbuf: 0,
            cg_addr: 0,
            cg_latch: 0,
            cg_high: false,
            wsel: [0; 3],
            wh: [0; 4],
            wbglog: 0,
            wobjlog: 0,
            tm: 0,
            ts: 0,
            tmw: 0,
            tsw: 0,
            cgwsel: 0,
            cgadsub: 0,
            fixed: 0,
            setini: 0,
            mpy: 0,
            hlatch: 0,
            vlatch: 0,
            h_hi: false,
            v_hi: false,
            latched: false,
            ppu1_bus: 0,
            ppu2_bus: 0,
            range_over: false,
            time_over: false,
            field: false,
            in_vblank: true,
            cur_line: 0,
            cur_x: 0,
            line_active: false,
            mos_counter: 0,
            mos_line: 1,
            bg_buf: Box::new([[Px::default(); ROW_W]; 4]),
            obj_line: Box::new([ObjPx::default(); 256]),
            rows: vec![0; ROW_W * MAX_ROWS],
            row_hires: [false; MAX_ROWS],
            weave: vec![0; ROW_W * MAX_ROWS * 2],
            weave_hires: [false; MAX_ROWS * 2],
            prev_interlace: false,
            frame: vec![0; 256 * 224],
            frame_w: 256,
            frame_h: 224,
            bright,
        };
        p.reset();
        p
    }

    /// Reset line: forced blank on, registers, latches and flip-flops
    /// cleared. VRAM, CGRAM, OAM and the displayed frame are kept.
    pub fn reset(&mut self) {
        self.forced_blank = true;
        self.brightness = 0;
        self.obsel = 0;
        self.oam_reload = 0;
        self.oam_prio = false;
        self.oam_addr = 0;
        self.oam_latch = 0;
        self.bgmode = 0;
        self.mosaic = 0;
        self.bg_sc = [0; 4];
        self.bg_nba = [0; 2];
        self.bg_hofs = [0; 4];
        self.bg_vofs = [0; 4];
        self.ofs_prev = 0;
        self.hofs_old = 0;
        self.m7_latch = 0;
        self.m7sel = 0;
        self.m7 = [0; 4];
        self.m7x = 0;
        self.m7y = 0;
        self.m7hofs = 0;
        self.m7vofs = 0;
        self.vmain = 0;
        self.vaddr = 0;
        self.vbuf = 0;
        self.cg_addr = 0;
        self.cg_latch = 0;
        self.cg_high = false;
        self.wsel = [0; 3];
        self.wh = [0; 4];
        self.wbglog = 0;
        self.wobjlog = 0;
        self.tm = 0;
        self.ts = 0;
        self.tmw = 0;
        self.tsw = 0;
        self.cgwsel = 0;
        self.cgadsub = 0;
        self.fixed = 0;
        self.setini = 0;
        self.mpy = 0;
        self.h_hi = false;
        self.v_hi = false;
        self.latched = false;
        self.range_over = false;
        self.time_over = false;
        self.in_vblank = true;
        self.line_active = false;
        self.cur_line = 0;
        self.cur_x = 0;
        self.mos_counter = 0;
    }

    // ---------------------------------------------------------------- writes

    /// CPU write to $2100-$2133 (`reg` = low byte).
    pub fn write(&mut self, reg: u8, v: u8, dot: u16, line: u16) {
        self.catch_up(dot, line);
        match reg {
            0x00 => {
                self.forced_blank = v & 0x80 != 0;
                self.brightness = v & 0x0F;
            }
            0x01 => self.obsel = v,
            0x02 => {
                self.oam_reload = (self.oam_reload & 0x100) | v as u16;
                self.oam_addr = self.oam_reload << 1;
            }
            0x03 => {
                self.oam_reload = (self.oam_reload & 0xFF) | ((v as u16 & 1) << 8);
                self.oam_prio = v & 0x80 != 0;
                self.oam_addr = self.oam_reload << 1;
            }
            0x04 => self.oam_write(v),
            0x05 => self.bgmode = v,
            0x06 => self.mosaic = v,
            0x07..=0x0A => self.bg_sc[(reg - 0x07) as usize] = v,
            0x0B | 0x0C => self.bg_nba[(reg - 0x0B) as usize] = v,
            0x0D..=0x14 => {
                let n = ((reg - 0x0D) >> 1) as usize;
                if (reg - 0x0D) & 1 == 0 {
                    // HOFS: current byte, the shared previous byte's upper
                    // 5 bits, and the old-byte latch's low 3 bits.
                    self.bg_hofs[n] = (((v as u16) << 8)
                        | (self.ofs_prev as u16 & !7)
                        | (self.hofs_old as u16 & 7))
                        & 0x3FF;
                    self.hofs_old = v;
                } else {
                    self.bg_vofs[n] = (((v as u16) << 8) | self.ofs_prev as u16) & 0x3FF;
                }
                self.ofs_prev = v;
                if reg == 0x0D {
                    self.m7hofs = sext13(((v as u16) << 8) | self.m7_latch as u16);
                    self.m7_latch = v;
                } else if reg == 0x0E {
                    self.m7vofs = sext13(((v as u16) << 8) | self.m7_latch as u16);
                    self.m7_latch = v;
                }
            }
            0x15 => self.vmain = v,
            0x16 => {
                self.vaddr = (self.vaddr & 0xFF00) | v as u16;
                self.vbuf = self.vram[self.vram_addr()];
            }
            0x17 => {
                self.vaddr = (self.vaddr & 0x00FF) | ((v as u16) << 8);
                self.vbuf = self.vram[self.vram_addr()];
            }
            0x18 | 0x19 => {
                let high = reg == 0x19;
                // VRAM is only reachable in V-blank or forced blank; writes
                // during rendering (H-blank included) are dropped, but the
                // address still increments.
                if self.forced_blank || self.in_vblank {
                    let a = self.vram_addr();
                    let w = &mut self.vram[a];
                    *w = if high {
                        (*w & 0x00FF) | ((v as u16) << 8)
                    } else {
                        (*w & 0xFF00) | v as u16
                    };
                }
                if high == (self.vmain & 0x80 != 0) {
                    self.vaddr = self.vaddr.wrapping_add(self.vram_step());
                }
            }
            0x1A => self.m7sel = v,
            0x1B..=0x1E => {
                self.m7[(reg - 0x1B) as usize] = (((v as u16) << 8) | self.m7_latch as u16) as i16;
                self.m7_latch = v;
                // M7A (16-bit signed) times the last byte written to M7B.
                self.mpy = self.m7[0] as i32 * ((self.m7[1] >> 8) as i8) as i32;
            }
            0x1F => {
                self.m7x = sext13(((v as u16) << 8) | self.m7_latch as u16);
                self.m7_latch = v;
            }
            0x20 => {
                self.m7y = sext13(((v as u16) << 8) | self.m7_latch as u16);
                self.m7_latch = v;
            }
            0x21 => {
                self.cg_addr = v;
                self.cg_high = false;
            }
            0x22 => {
                if !self.cg_high {
                    self.cg_latch = v;
                } else {
                    self.cgram[self.cg_addr as usize] =
                        (((v & 0x7F) as u16) << 8) | self.cg_latch as u16;
                    self.cg_addr = self.cg_addr.wrapping_add(1);
                }
                self.cg_high = !self.cg_high;
            }
            0x23..=0x25 => self.wsel[(reg - 0x23) as usize] = v,
            0x26..=0x29 => self.wh[(reg - 0x26) as usize] = v,
            0x2A => self.wbglog = v,
            0x2B => self.wobjlog = v,
            0x2C => self.tm = v & 0x1F,
            0x2D => self.ts = v & 0x1F,
            0x2E => self.tmw = v & 0x1F,
            0x2F => self.tsw = v & 0x1F,
            0x30 => self.cgwsel = v,
            0x31 => self.cgadsub = v,
            0x32 => {
                let c = (v & 0x1F) as u16;
                if v & 0x20 != 0 {
                    self.fixed = (self.fixed & !0x001F) | c;
                }
                if v & 0x40 != 0 {
                    self.fixed = (self.fixed & !0x03E0) | (c << 5);
                }
                if v & 0x80 != 0 {
                    self.fixed = (self.fixed & !0x7C00) | (c << 10);
                }
            }
            0x33 => self.setini = v,
            _ => {}
        }
    }

    fn oam_write(&mut self, v: u8) {
        let a = self.oam_addr as usize;
        if a & 1 == 0 {
            self.oam_latch = v;
        }
        if a >= 0x200 {
            // High table bytes go straight in.
            self.oam[0x200 | (a & 0x1F)] = v;
        } else if a & 1 == 1 {
            // Low table: the even byte waits in the latch for its pair.
            self.oam[a - 1] = self.oam_latch;
            self.oam[a] = v;
        }
        self.oam_addr = (self.oam_addr + 1) & 0x3FF;
    }

    /// VMADD after the VMAIN address translation.
    fn vram_addr(&self) -> usize {
        let a = self.vaddr;
        let t = match (self.vmain >> 2) & 3 {
            0 => a,
            1 => (a & 0xFF00) | ((a & 0x001F) << 3) | ((a >> 5) & 7),
            2 => (a & 0xFE00) | ((a & 0x003F) << 3) | ((a >> 6) & 7),
            _ => (a & 0xFC00) | ((a & 0x007F) << 3) | ((a >> 7) & 7),
        };
        t as usize & (VRAM_WORDS - 1)
    }

    fn vram_step(&self) -> u16 {
        match self.vmain & 3 {
            0 => 1,
            1 => 32,
            _ => 128,
        }
    }

    // ----------------------------------------------------------------- reads

    /// CPU read of $2134-$213F. The write-only ports that sit on PPU1's
    /// bus ($2104-06, 08-0A, 14-16, 18-1A, 24-26, 28-2A) return PPU1's
    /// open-bus latch; every other unmapped port returns the CPU bus.
    pub fn read(&mut self, reg: u8, dot: u16, line: u16, cpu_open_bus: u8) -> u8 {
        match reg {
            0x34..=0x36 => {
                let v = (self.mpy >> (8 * (reg - 0x34))) as u8;
                self.ppu1_bus = v;
                v
            }
            0x37 => {
                self.latch_counters(dot, line);
                cpu_open_bus
            }
            0x38 => {
                let a = self.oam_addr as usize;
                let v = if a >= 0x200 {
                    self.oam[0x200 | (a & 0x1F)]
                } else {
                    self.oam[a]
                };
                self.oam_addr = (self.oam_addr + 1) & 0x3FF;
                self.ppu1_bus = v;
                v
            }
            0x39 | 0x3A => {
                let high = reg == 0x3A;
                let v = if high {
                    (self.vbuf >> 8) as u8
                } else {
                    self.vbuf as u8
                };
                // The prefetch refills from the current address, then the
                // address steps.
                if high == (self.vmain & 0x80 != 0) {
                    self.vbuf = self.vram[self.vram_addr()];
                    self.vaddr = self.vaddr.wrapping_add(self.vram_step());
                }
                self.ppu1_bus = v;
                v
            }
            0x3B => {
                let c = self.cgram[self.cg_addr as usize];
                let v = if !self.cg_high {
                    c as u8
                } else {
                    self.cg_addr = self.cg_addr.wrapping_add(1);
                    ((c >> 8) as u8 & 0x7F) | (self.ppu2_bus & 0x80)
                };
                self.cg_high = !self.cg_high;
                self.ppu2_bus = v;
                v
            }
            0x3C | 0x3D => {
                let (val, flip) = if reg == 0x3C {
                    (self.hlatch, &mut self.h_hi)
                } else {
                    (self.vlatch, &mut self.v_hi)
                };
                let v = if !*flip {
                    val as u8
                } else {
                    ((val >> 8) as u8 & 1) | (self.ppu2_bus & 0xFE)
                };
                *flip = !*flip;
                self.ppu2_bus = v;
                v
            }
            0x3E => {
                let v = (self.time_over as u8) << 7
                    | (self.range_over as u8) << 6
                    | (self.ppu1_bus & 0x10)
                    | 0x01;
                self.ppu1_bus = v;
                v
            }
            0x3F => {
                let v = (self.field as u8) << 7
                    | (self.latched as u8) << 6
                    | (self.ppu2_bus & 0x20)
                    | (self.pal as u8) << 4
                    | 0x03;
                self.latched = false;
                self.h_hi = false;
                self.v_hi = false;
                self.ppu2_bus = v;
                v
            }
            0x04..=0x06 | 0x08..=0x0A | 0x14..=0x16 | 0x18..=0x1A | 0x24..=0x26 | 0x28..=0x2A => {
                self.ppu1_bus
            }
            _ => cpu_open_bus,
        }
    }

    /// Latch the H/V counters ($2137 read or the WRIO bit-7 edge).
    pub fn latch_counters(&mut self, dot: u16, line: u16) {
        self.hlatch = dot & 0x1FF;
        self.vlatch = line & 0x1FF;
        self.latched = true;
    }

    // ---------------------------------------------------------------- timing

    /// Start of `line`. Line 0 begins the frame (field flip, OBJ flag
    /// reset, vertical mosaic restart). Visible lines evaluate and fetch
    /// their sprites here, against OAM row `line - 1`.
    pub fn start_line(&mut self, line: u16) {
        if self.line_active {
            self.finish_line();
        }
        self.cur_line = line;
        if line == 0 {
            self.in_vblank = false;
            self.field = !self.field;
            // The OBJ overflow flags clear at the end of V-blank, except
            // in forced blank.
            if !self.forced_blank {
                self.range_over = false;
                self.time_over = false;
            }
            self.mos_counter = 0;
            return;
        }
        if self.in_vblank || line > self.visible_lines() {
            return;
        }
        self.line_active = true;
        self.cur_x = 0;
        self.row_hires[(line - 1) as usize] = false;
        // Vertical mosaic: each block repeats the line where it started;
        // the counter restarts at the top of the frame.
        let size = (self.mosaic >> 4) + 1;
        if self.mos_counter == 0 || self.mos_counter >= size {
            self.mos_counter = 0;
            self.mos_line = line;
        }
        self.mos_counter += 1;
        if self.mos_counter >= size {
            self.mos_counter = 0;
        }
        self.eval_obj(line);
    }

    /// H-blank of `line`: the rest of the line is rendered.
    pub fn end_line(&mut self, line: u16) {
        if self.line_active && line == self.cur_line {
            self.finish_line();
        }
    }

    fn finish_line(&mut self) {
        if self.cur_x < 256 {
            self.render_range(self.cur_x as usize, 256);
            self.cur_x = 256;
        }
        self.line_active = false;
    }

    /// V-blank start: OAM address reload and the frame is published.
    pub fn start_vblank(&mut self) {
        if self.line_active {
            self.finish_line();
        }
        self.in_vblank = true;
        if !self.forced_blank {
            self.oam_addr = self.oam_reload << 1;
        }
        self.publish_frame();
    }

    pub fn visible_lines(&self) -> u16 {
        if self.setini & 0x04 != 0 { 239 } else { 224 }
    }

    pub fn interlace(&self) -> bool {
        self.setini & 0x01 != 0
    }

    fn publish_frame(&mut self) {
        let h = self.visible_lines() as usize;
        if self.interlace() {
            // Weave this field's lines; the first interlaced field fills
            // both so no stale picture shows through.
            let f = self.field as usize;
            let both = !self.prev_interlace;
            for r in 0..h {
                for k in 0..2 {
                    if !both && k != f {
                        continue;
                    }
                    let d = 2 * r + k;
                    self.weave[d * ROW_W..(d + 1) * ROW_W]
                        .copy_from_slice(&self.rows[r * ROW_W..(r + 1) * ROW_W]);
                    self.weave_hires[d] = self.row_hires[r];
                }
            }
            let hires = self.weave_hires[..2 * h].iter().any(|&b| b);
            emit(&mut self.frame, &self.weave, 2 * h, hires);
            self.frame_w = if hires { 512 } else { 256 };
            self.frame_h = 2 * h;
        } else {
            let hires = self.row_hires[..h].iter().any(|&b| b);
            emit(&mut self.frame, &self.rows, h, hires);
            self.frame_w = if hires { 512 } else { 256 };
            self.frame_h = h;
        }
        self.prev_interlace = self.interlace();
    }

    /// The finished frame: 0x00RRGGBB pixels, width, height.
    pub fn frame(&self) -> (&[u32], usize, usize) {
        (&self.frame, self.frame_w, self.frame_h)
    }

    // ------------------------------------------------------------- savestate

    fn bytes8(&self) -> [u8; 24] {
        [
            self.brightness,
            self.obsel,
            self.oam_latch,
            self.bgmode,
            self.mosaic,
            self.ofs_prev,
            self.hofs_old,
            self.m7_latch,
            self.m7sel,
            self.vmain,
            self.cg_addr,
            self.cg_latch,
            self.wbglog,
            self.wobjlog,
            self.tm,
            self.ts,
            self.tmw,
            self.tsw,
            self.cgwsel,
            self.cgadsub,
            self.setini,
            self.ppu1_bus,
            self.ppu2_bus,
            self.mos_counter,
        ]
    }

    fn flags(&self) -> [bool; 12] {
        [
            self.forced_blank,
            self.oam_prio,
            self.cg_high,
            self.h_hi,
            self.v_hi,
            self.latched,
            self.range_over,
            self.time_over,
            self.field,
            self.in_vblank,
            self.line_active,
            self.prev_interlace,
        ]
    }

    fn words(&self) -> [u16; 18] {
        [
            self.oam_reload,
            self.oam_addr,
            self.vaddr,
            self.vbuf,
            self.fixed,
            self.hlatch,
            self.vlatch,
            self.cur_line,
            self.cur_x,
            self.mos_line,
            self.m7[0] as u16,
            self.m7[1] as u16,
            self.m7[2] as u16,
            self.m7[3] as u16,
            self.m7x as u16,
            self.m7y as u16,
            self.m7hofs as u16,
            self.m7vofs as u16,
        ]
    }

    pub fn save(&self, w: &mut Writer) {
        w.bool(self.pal);
        w.u16s(&self.vram);
        w.u16s(&self.cgram);
        w.bytes(&self.oam);
        w.bytes(&self.bytes8());
        w.bytes(&self.bg_sc);
        w.bytes(&self.bg_nba);
        w.bytes(&self.wsel);
        w.bytes(&self.wh);
        for f in self.flags() {
            w.bool(f);
        }
        w.u16s(&self.words());
        w.u16s(&self.bg_hofs);
        w.u16s(&self.bg_vofs);
        w.i32(self.mpy);
        let obj: Vec<u8> = self
            .obj_line
            .iter()
            .flat_map(|p| [p.cg, p.prio | (p.opaque as u8) << 7])
            .collect();
        w.bytes(&obj);
        // The displayed picture travels with the state.
        w.u32(self.frame_w as u32);
        w.u32(self.frame_h as u32);
        w.u32s(&self.frame);
        let inter = self.prev_interlace;
        w.bool(inter);
        if inter {
            w.u32s(&self.weave);
            let h: Vec<u8> = self.weave_hires.iter().map(|&b| b as u8).collect();
            w.bytes(&h);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.pal = r.bool()?;
        r.u16s_into(&mut self.vram)?;
        r.u16s_into(&mut self.cgram)?;
        r.bytes_into(&mut self.oam)?;
        let mut b = [0u8; 24];
        r.bytes_into(&mut b)?;
        [
            self.brightness,
            self.obsel,
            self.oam_latch,
            self.bgmode,
            self.mosaic,
            self.ofs_prev,
            self.hofs_old,
            self.m7_latch,
            self.m7sel,
            self.vmain,
            self.cg_addr,
            self.cg_latch,
            self.wbglog,
            self.wobjlog,
            self.tm,
            self.ts,
            self.tmw,
            self.tsw,
            self.cgwsel,
            self.cgadsub,
            self.setini,
            self.ppu1_bus,
            self.ppu2_bus,
            self.mos_counter,
        ] = b;
        r.bytes_into(&mut self.bg_sc)?;
        r.bytes_into(&mut self.bg_nba)?;
        r.bytes_into(&mut self.wsel)?;
        r.bytes_into(&mut self.wh)?;
        let mut f = [false; 12];
        for v in f.iter_mut() {
            *v = r.bool()?;
        }
        [
            self.forced_blank,
            self.oam_prio,
            self.cg_high,
            self.h_hi,
            self.v_hi,
            self.latched,
            self.range_over,
            self.time_over,
            self.field,
            self.in_vblank,
            self.line_active,
            self.prev_interlace,
        ] = f;
        let mut h = [0u16; 18];
        r.u16s_into(&mut h)?;
        [
            self.oam_reload,
            self.oam_addr,
            self.vaddr,
            self.vbuf,
            self.fixed,
            self.hlatch,
            self.vlatch,
            self.cur_line,
            self.cur_x,
            self.mos_line,
            ..,
        ] = h;
        let m: [i16; 8] = std::array::from_fn(|i| h[10 + i] as i16);
        self.m7 = [m[0], m[1], m[2], m[3]];
        [self.m7x, self.m7y, self.m7hofs, self.m7vofs] = [m[4], m[5], m[6], m[7]];
        r.u16s_into(&mut self.bg_hofs)?;
        r.u16s_into(&mut self.bg_vofs)?;
        self.mpy = r.i32()?;
        let obj = r.bytes()?;
        if obj.len() != 512 {
            return Err("savestate size mismatch".into());
        }
        for (p, c) in self.obj_line.iter_mut().zip(obj.chunks(2)) {
            *p = ObjPx {
                cg: c[0],
                prio: c[1] & 3,
                opaque: c[1] & 0x80 != 0,
            };
        }
        let fw = r.u32()? as usize;
        let fh = r.u32()? as usize;
        let frame = r.u32s()?;
        if !(fw == 256 || fw == 512) || fh > MAX_ROWS * 2 || frame.len() != fw * fh {
            return Err("savestate frame mismatch".into());
        }
        self.frame = frame;
        self.frame_w = fw;
        self.frame_h = fh;
        if r.bool()? {
            let weave = r.u32s()?;
            if weave.len() != self.weave.len() {
                return Err("savestate size mismatch".into());
            }
            self.weave = weave;
            let hi = r.bytes()?;
            if hi.len() != self.weave_hires.len() {
                return Err("savestate size mismatch".into());
            }
            for (d, s) in self.weave_hires.iter_mut().zip(hi) {
                *d = s != 0;
            }
        }
        // Seed the line rows from the loaded picture so a state saved
        // mid-frame keeps the rows it had not rendered yet.
        if fh <= MAX_ROWS {
            for y in 0..fh {
                let dst = &mut self.rows[y * ROW_W..(y + 1) * ROW_W];
                for (x, d) in dst.iter_mut().enumerate() {
                    *d = if fw == 512 {
                        self.frame[y * fw + x]
                    } else {
                        self.frame[y * fw + x / 2]
                    };
                }
                self.row_hires[y] = fw == 512;
            }
        }
        Ok(())
    }
}

/// Rows (512 wide) to an output frame, halving when no row is hi-res.
fn emit(out: &mut Vec<u32>, rows: &[u32], h: usize, hires: bool) {
    out.clear();
    if hires {
        out.extend_from_slice(&rows[..h * ROW_W]);
    } else {
        out.extend(rows[..h * ROW_W].iter().step_by(2).copied());
    }
}

/// Sign-extend a 13-bit mode 7 value.
fn sext13(v: u16) -> i16 {
    ((v << 3) as i16) >> 3
}
