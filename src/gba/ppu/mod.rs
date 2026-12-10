//! GBA picture processing unit: the display registers (0x000-0x05F of
//! the I/O area, except DISPSTAT / VCOUNT, which the bus keeps with the
//! line timing), VRAM, palette RAM and OAM; draws one scanline at a time.
//!
//! A line is built in three passes: every enabled background is drawn
//! into its own BGR555 line buffer (`layers::text_bg` / `affine_bg` /
//! `bitmap_bg`), the objects into one shared object line (colour,
//! priority, semi-transparency, OBJ-window coverage), and `compose`
//! then picks the two front-most visible layers per pixel, applies the
//! window masks and the colour special effects, and widens the result
//! to 0x00RRGGBB.

use aruan_snap::{Reader, Writer};

mod layers;
#[cfg(test)]
mod tests;

use layers::ObjLine;

pub const WIDTH: usize = 240;
pub const HEIGHT: usize = 160;

/// Line-buffer value for "nothing drawn here" (colours use bits 0-14).
const CLEAR: u16 = 0x8000;

/// Layer numbers as used by the BLDCNT target bits and the window masks.
const L_OBJ: u8 = 4;
const L_BACKDROP: u8 = 5;

/// Savestate layout version.
const STATE_VERSION: u8 = 1;

/// One rotation/scaling background's parameters (BG2 or BG3): the
/// matrix, the written reference point (28-bit signed 20.8 fixed
/// point, split over two halfwords) and the internal reference point
/// that steps per line.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct AffineBg {
    pa: i16,
    pb: i16,
    pc: i16,
    pd: i16,
    x_lo: u16,
    x_hi: u16,
    y_lo: u16,
    y_hi: u16,
    cur_x: i32,
    cur_y: i32,
}

fn sign28(lo: u16, hi: u16) -> i32 {
    let raw = ((hi as u32 & 0x0FFF) << 16) | lo as u32;
    ((raw << 4) as i32) >> 4
}

impl AffineBg {
    fn reload_x(&mut self) {
        self.cur_x = sign28(self.x_lo, self.x_hi);
    }
    fn reload_y(&mut self) {
        self.cur_y = sign28(self.y_lo, self.y_hi);
    }
    fn step(&mut self) {
        self.cur_x = self.cur_x.wrapping_add(self.pb as i32);
        self.cur_y = self.cur_y.wrapping_add(self.pd as i32);
    }
}

pub struct Ppu {
    /// 96 KiB VRAM, palette RAM (1 KiB), OAM (1 KiB) — little-endian
    /// bytes as the CPU sees them. The bus applies the 8-bit write rules.
    pub vram: Vec<u8>,
    pub pal: Vec<u8>,
    pub oam: Vec<u8>,
    /// The picture, `WIDTH * HEIGHT` pixels, 0x00RRGGBB.
    pub frame: Vec<u32>,

    dispcnt: u16,
    greenswap: u16,
    bgcnt: [u16; 4],
    hofs: [u16; 4],
    vofs: [u16; 4],
    /// BG2, BG3.
    affine: [AffineBg; 2],
    /// WIN0H/WIN1H (X1 << 8 | X2), WIN0V/WIN1V (Y1 << 8 | Y2).
    winh: [u16; 2],
    winv: [u16; 2],
    winin: u16,
    winout: u16,
    mosaic: u16,
    bldcnt: u16,
    bldalpha: u16,
    bldy: u16,

    // Per-line scratch (not part of the state).
    bg_line: Box<[[u16; WIDTH]; 4]>,
    obj: Box<ObjLine>,
    win_line: Box<[u8; WIDTH]>,
    out_line: Box<[u16; WIDTH]>,
    tile_tmp: Box<[u16; layers::TEXT_SPAN]>,
}

impl Default for Ppu {
    fn default() -> Self {
        Self::new()
    }
}

fn rd16(mem: &[u8], a: usize) -> u16 {
    u16::from_le_bytes([mem[a], mem[a + 1]])
}

/// BGR555 -> 0x00RRGGBB, each channel widened 5 -> 8 bits.
#[inline]
fn widen(c: u16) -> u32 {
    let r = (c & 31) as u32;
    let g = ((c >> 5) & 31) as u32;
    let b = ((c >> 10) & 31) as u32;
    let w = |v: u32| (v << 3) | (v >> 2);
    (w(r) << 16) | (w(g) << 8) | w(b)
}

#[inline]
fn channels(c: u16) -> [u32; 3] {
    [
        (c & 31) as u32,
        ((c >> 5) & 31) as u32,
        ((c >> 10) & 31) as u32,
    ]
}

#[inline]
fn pack(ch: [u32; 3]) -> u16 {
    (ch[0] | (ch[1] << 5) | (ch[2] << 10)) as u16
}

/// Alpha blend: per channel min(31, (a*EVA + b*EVB) / 16).
#[inline]
fn blend(a: u16, b: u16, eva: u32, evb: u32) -> u16 {
    let (x, y) = (channels(a), channels(b));
    pack([0, 1, 2].map(|i| ((x[i] * eva + y[i] * evb) >> 4).min(31)))
}

#[inline]
fn brighten(c: u16, evy: u32) -> u16 {
    pack(channels(c).map(|v| v + (((31 - v) * evy) >> 4)))
}

#[inline]
fn darken(c: u16, evy: u32) -> u16 {
    pack(channels(c).map(|v| v - ((v * evy) >> 4)))
}

/// Inside test for one window axis: `lo` is the first covered
/// coordinate, `hi` the first one past the window. `lo > hi` wraps
/// around (covers `>= lo` and `< hi`); `lo == hi` covers nothing.
#[inline]
fn in_span(v: usize, lo: usize, hi: usize) -> bool {
    if lo <= hi {
        v >= lo && v < hi
    } else {
        v >= lo || v < hi
    }
}

impl Ppu {
    pub fn new() -> Ppu {
        Ppu {
            vram: vec![0; 0x18000],
            pal: vec![0; 0x400],
            oam: vec![0; 0x400],
            frame: vec![0; WIDTH * HEIGHT],
            dispcnt: 0,
            greenswap: 0,
            bgcnt: [0; 4],
            hofs: [0; 4],
            vofs: [0; 4],
            affine: [
                AffineBg {
                    pa: 0x100,
                    pd: 0x100,
                    ..Default::default()
                },
                AffineBg {
                    pa: 0x100,
                    pd: 0x100,
                    ..Default::default()
                },
            ],
            winh: [0; 2],
            winv: [0; 2],
            winin: 0,
            winout: 0,
            mosaic: 0,
            bldcnt: 0,
            bldalpha: 0,
            bldy: 0,
            bg_line: Box::new([[CLEAR; WIDTH]; 4]),
            obj: Box::new(ObjLine::new()),
            win_line: Box::new([0x3F; WIDTH]),
            out_line: Box::new([0; WIDTH]),
            tile_tmp: Box::new([CLEAR; layers::TEXT_SPAN]),
        }
    }

    /// Halfword read of display register `off` (address - 0x0400_0000,
    /// even, below 0x60, never 4 or 6). None: write-only or unused (the
    /// bus answers with open bus).
    pub fn read16(&self, off: u32) -> Option<u16> {
        Some(match off {
            0x00 => self.dispcnt,
            0x02 => self.greenswap,
            0x08..=0x0E => self.bgcnt[(off as usize - 0x08) / 2],
            0x48 => self.winin,
            0x4A => self.winout,
            0x50 => self.bldcnt,
            0x52 => self.bldalpha,
            _ => return None,
        })
    }

    /// Halfword write of display register `off` (as `read16`). Byte writes
    /// arrive as read-modify-write halfwords from the bus, except to
    /// write-only registers, which get the other byte as 0.
    pub fn write16(&mut self, off: u32, v: u16) {
        match off {
            // Bit 3 (CGB mode) can only be set from BIOS code.
            0x00 => self.dispcnt = (v & !0x0008) | (self.dispcnt & 0x0008),
            0x02 => self.greenswap = v & 1,
            // BG0/BG1 have no overflow bit (13).
            0x08 | 0x0A => self.bgcnt[(off as usize - 0x08) / 2] = v & 0xDFFF,
            0x0C | 0x0E => self.bgcnt[(off as usize - 0x08) / 2] = v,
            0x10..=0x1E => {
                let i = (off as usize - 0x10) / 4;
                if off & 2 == 0 {
                    self.hofs[i] = v & 0x1FF;
                } else {
                    self.vofs[i] = v & 0x1FF;
                }
            }
            0x20..=0x3E => {
                let a = &mut self.affine[(off as usize - 0x20) / 0x10];
                match off & 0xF {
                    0x0 => a.pa = v as i16,
                    0x2 => a.pb = v as i16,
                    0x4 => a.pc = v as i16,
                    0x6 => a.pd = v as i16,
                    0x8 => {
                        a.x_lo = v;
                        a.reload_x();
                    }
                    0xA => {
                        a.x_hi = v & 0x0FFF;
                        a.reload_x();
                    }
                    0xC => {
                        a.y_lo = v;
                        a.reload_y();
                    }
                    _ => {
                        a.y_hi = v & 0x0FFF;
                        a.reload_y();
                    }
                }
            }
            0x40 | 0x42 => self.winh[(off as usize - 0x40) / 2] = v,
            0x44 | 0x46 => self.winv[(off as usize - 0x44) / 2] = v,
            0x48 => self.winin = v & 0x3F3F,
            0x4A => self.winout = v & 0x3F3F,
            0x4C => self.mosaic = v,
            0x50 => self.bldcnt = v & 0x3FFF,
            0x52 => self.bldalpha = v & 0x1F1F,
            0x54 => self.bldy = v & 0x1F,
            _ => {}
        }
    }

    /// Draw visible line `y` (0..HEIGHT) into `frame` with the registers
    /// as they are now (H-blank of the line before).
    pub fn render_line(&mut self, y: usize) {
        if y >= HEIGHT {
            return;
        }
        let mode = self.dispcnt & 7;
        if self.dispcnt & 0x80 != 0 {
            self.frame[y * WIDTH..(y + 1) * WIDTH].fill(0x00FF_FFFF);
        } else {
            self.draw(y, mode);
        }
        // The internal reference points advance by (PB, PD) per line.
        match mode {
            1 | 3..=5 => self.affine[0].step(),
            2 => {
                self.affine[0].step();
                self.affine[1].step();
            }
            _ => {}
        }
    }

    /// Start of V-blank: the affine backgrounds' internal reference
    /// points reload from BGxX / BGxY.
    pub fn vblank(&mut self) {
        for a in &mut self.affine {
            a.reload_x();
            a.reload_y();
        }
    }

    fn draw(&mut self, y: usize, mode: u16) {
        let avail: u16 = match mode {
            0 => 0xF,
            1 => 0x7,
            2 => 0xC,
            3..=5 => 0x4,
            _ => 0,
        };
        let enabled = (self.dispcnt >> 8) & avail;
        let bg_mh = (self.mosaic & 15) as usize + 1;
        let bg_mv = ((self.mosaic >> 4) & 15) as usize + 1;

        // Front-to-back order: priority, then BG number.
        let mut order = [0u8; 4];
        let mut prio = [0u8; 4];
        let mut n = 0;
        for p in 0..4u16 {
            for b in 0..4 {
                if enabled & (1 << b) != 0 && self.bgcnt[b] & 3 == p {
                    order[n] = b as u8;
                    prio[n] = p as u8;
                    n += 1;
                }
            }
        }

        for &b in &order[..n] {
            let b = b as usize;
            let cnt = self.bgcnt[b];
            let mos = cnt & 0x40 != 0;
            let out = &mut self.bg_line[b];
            if mode == 0 || (mode == 1 && b < 2) {
                let line = if mos { y - y % bg_mv } else { y };
                layers::text_bg(
                    &self.vram,
                    &self.pal,
                    cnt,
                    self.hofs[b],
                    self.vofs[b],
                    line,
                    out,
                    &mut self.tile_tmp,
                );
            } else {
                let back = if mos { (y % bg_mv) as i32 } else { 0 };
                let a = &self.affine[b - 2];
                if mode <= 2 {
                    layers::affine_bg(&self.vram, &self.pal, cnt, a, back, out);
                } else {
                    let page = self.dispcnt & 0x10 != 0;
                    layers::bitmap_bg(&self.vram, &self.pal, mode, page, a, back, out);
                }
            }
            if mos && bg_mh > 1 {
                for x in 0..WIDTH {
                    out[x] = out[x - x % bg_mh];
                }
            }
        }

        layers::objects(
            &self.vram,
            &self.pal,
            &self.oam,
            self.dispcnt,
            self.mosaic,
            y,
            &mut self.obj,
        );
        let windows = self.build_windows(y);
        self.compose(y, &order[..n], &prio[..n], windows);
    }

    /// Fills `win_line` with the per-pixel enable mask (bits 0-3 BGs,
    /// 4 OBJ, 5 colour effects). False when no window is on (all
    /// layers and effects everywhere).
    fn build_windows(&mut self, y: usize) -> bool {
        let d = self.dispcnt;
        if d & 0xE000 == 0 {
            return false;
        }
        let wl = &mut self.win_line;
        wl.fill((self.winout & 0x3F) as u8);
        if d & 0x8000 != 0 && d & 0x1000 != 0 {
            let m = ((self.winout >> 8) & 0x3F) as u8;
            for x in 0..WIDTH {
                if self.obj.win[x] {
                    wl[x] = m;
                }
            }
        }
        // WIN1 first, so WIN0 (higher priority) overwrites it.
        for w in [1usize, 0] {
            if d & (0x2000 << w) == 0 {
                continue;
            }
            let (y1, y2) = ((self.winv[w] >> 8) as usize, (self.winv[w] & 0xFF) as usize);
            if !in_span(y, y1, y2) {
                continue;
            }
            let (x1, x2) = ((self.winh[w] >> 8) as usize, (self.winh[w] & 0xFF) as usize);
            let m = ((self.winin >> (8 * w)) & 0x3F) as u8;
            if x1 <= x2 {
                for p in &mut wl[x1.min(WIDTH)..x2.min(WIDTH)] {
                    *p = m;
                }
            } else {
                for p in &mut wl[..x2.min(WIDTH)] {
                    *p = m;
                }
                for p in &mut wl[x1.min(WIDTH)..] {
                    *p = m;
                }
            }
        }
        true
    }

    fn compose(&mut self, y: usize, order: &[u8], prio: &[u8], windows: bool) {
        let backdrop = rd16(&self.pal, 0) & 0x7FFF;
        let bld = self.bldcnt;
        let effect = (bld >> 6) & 3;
        let first = bld & 0x3F;
        let second = (bld >> 8) & 0x3F;
        let eva = ((self.bldalpha & 31) as u32).min(16);
        let evb = (((self.bldalpha >> 8) & 31) as u32).min(16);
        let evy = ((self.bldy & 31) as u32).min(16);
        let obj = &*self.obj;
        let bgs = &*self.bg_line;

        for x in 0..WIDTH {
            let wm = if windows { self.win_line[x] } else { 0x3F };
            let oc = obj.color[x];
            let mut obj_pending = oc != CLEAR && wm & 0x10 != 0;
            let op = obj.prio[x];

            // The two front-most visible layers.
            let mut col = [backdrop; 2];
            let mut lay = [L_BACKDROP; 2];
            let mut k = 0;
            for (i, &b) in order.iter().enumerate() {
                if obj_pending && op <= prio[i] {
                    col[k] = oc;
                    lay[k] = L_OBJ;
                    k += 1;
                    obj_pending = false;
                    if k == 2 {
                        break;
                    }
                }
                let c = bgs[b as usize][x];
                if c != CLEAR && wm & (1 << b) != 0 {
                    col[k] = c;
                    lay[k] = b;
                    k += 1;
                    if k == 2 {
                        break;
                    }
                }
            }
            if obj_pending && k < 2 {
                col[k] = oc;
                lay[k] = L_OBJ;
            }

            let mut c = col[0];
            if wm & 0x20 != 0 {
                let under_is_second = second & (1 << lay[1]) != 0;
                if lay[0] == L_OBJ && obj.semi[x] && under_is_second {
                    // Semi-transparent OBJs blend over a second target
                    // whatever the BLDCNT mode.
                    c = blend(c, col[1], eva, evb);
                } else if first & (1 << lay[0]) != 0 {
                    match effect {
                        1 if under_is_second => c = blend(c, col[1], eva, evb),
                        2 => c = brighten(c, evy),
                        3 => c = darken(c, evy),
                        _ => {}
                    }
                }
            }
            self.out_line[x] = c;
        }

        if self.greenswap & 1 != 0 {
            for p in self.out_line.as_chunks_mut::<2>().0 {
                let (g0, g1) = (p[0] & 0x03E0, p[1] & 0x03E0);
                p[0] = (p[0] & !0x03E0) | g1;
                p[1] = (p[1] & !0x03E0) | g0;
            }
        }
        let row = &mut self.frame[y * WIDTH..(y + 1) * WIDTH];
        for (d, &s) in row.iter_mut().zip(self.out_line.iter()) {
            *d = widen(s);
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(STATE_VERSION);
        w.bytes(&self.vram);
        w.bytes(&self.pal);
        w.bytes(&self.oam);
        w.u32s(&self.frame);
        let mut regs = vec![self.dispcnt, self.greenswap];
        regs.extend_from_slice(&self.bgcnt);
        regs.extend_from_slice(&self.hofs);
        regs.extend_from_slice(&self.vofs);
        regs.extend_from_slice(&self.winh);
        regs.extend_from_slice(&self.winv);
        regs.extend_from_slice(&[
            self.winin,
            self.winout,
            self.mosaic,
            self.bldcnt,
            self.bldalpha,
            self.bldy,
        ]);
        for a in &self.affine {
            regs.extend_from_slice(&[a.pa as u16, a.pb as u16, a.pc as u16, a.pd as u16]);
            regs.extend_from_slice(&[a.x_lo, a.x_hi, a.y_lo, a.y_hi]);
        }
        w.u16s(&regs);
        for a in &self.affine {
            w.i32(a.cur_x);
            w.i32(a.cur_y);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        if r.u8()? != STATE_VERSION {
            return Err("unsupported GBA PPU state version".into());
        }
        r.bytes_into(&mut self.vram)?;
        r.bytes_into(&mut self.pal)?;
        r.bytes_into(&mut self.oam)?;
        r.u32s_into_frame(&mut self.frame)?;
        let regs = r.u16s()?;
        if regs.len() != 2 + 12 + 4 + 6 + 16 {
            return Err("GBA PPU state size mismatch".into());
        }
        let mut it = regs.into_iter();
        let mut next = || it.next().unwrap_or(0);
        self.dispcnt = next();
        self.greenswap = next();
        for v in &mut self.bgcnt {
            *v = next();
        }
        for v in &mut self.hofs {
            *v = next();
        }
        for v in &mut self.vofs {
            *v = next();
        }
        for v in &mut self.winh {
            *v = next();
        }
        for v in &mut self.winv {
            *v = next();
        }
        self.winin = next();
        self.winout = next();
        self.mosaic = next();
        self.bldcnt = next();
        self.bldalpha = next();
        self.bldy = next();
        for a in &mut self.affine {
            a.pa = next() as i16;
            a.pb = next() as i16;
            a.pc = next() as i16;
            a.pd = next() as i16;
            a.x_lo = next();
            a.x_hi = next();
            a.y_lo = next();
            a.y_hi = next();
        }
        for a in &mut self.affine {
            a.cur_x = r.i32()?;
            a.cur_y = r.i32()?;
        }
        Ok(())
    }
}

/// Fixed-size frame restore (the snapshot reader only has `u32s`).
trait FrameRead {
    fn u32s_into_frame(&mut self, dst: &mut [u32]) -> aruan_snap::Result<()>;
}

impl FrameRead for Reader<'_> {
    fn u32s_into_frame(&mut self, dst: &mut [u32]) -> aruan_snap::Result<()> {
        let v = self.u32s()?;
        if v.len() != dst.len() {
            return Err("savestate size mismatch".into());
        }
        dst.copy_from_slice(&v);
        Ok(())
    }
}
