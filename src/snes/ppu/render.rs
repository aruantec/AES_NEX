//! Line rendering: BG layers (modes 0-7, offset-per-tile, mosaic,
//! hi-res), OBJ evaluation/fetch, windows and colour math.

use super::{FIRST_PIXEL_DOT, ObjPx, Ppu, Px, ROW_W, VRAM_WORDS};

/// Layer bit depths per mode (mode 7 handled apart).
const BPP: [[u8; 4]; 7] = [
    [2, 2, 2, 2],
    [4, 4, 2, 0],
    [4, 4, 0, 0],
    [8, 4, 0, 0],
    [8, 2, 0, 0],
    [4, 2, 0, 0],
    [4, 0, 0, 0],
];

/// Depth of OBJ priorities 0-3. BG depths interleave around these so
/// one comparison resolves the whole per-mode priority order.
const OBJ_Z: [u8; 4] = [3, 6, 9, 12];

/// OBSEL size pairs (small w, h, large w, h), incl. the two
/// rectangular settings 6 and 7.
pub(super) const OBJ_SIZES: [[u8; 4]; 8] = [
    [8, 8, 16, 16],
    [8, 8, 32, 32],
    [8, 8, 64, 64],
    [16, 16, 32, 32],
    [16, 16, 64, 64],
    [32, 32, 64, 64],
    [16, 32, 32, 64],
    [16, 32, 32, 32],
];

/// Planar byte -> eight 0/1 bytes, leftmost pixel (bit 7) first.
const SPREAD: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut b = 0;
    while b < 256 {
        let mut c = 0;
        while c < 8 {
            if b >> (7 - c) & 1 != 0 {
                t[b] |= 1 << (8 * c);
            }
            c += 1;
        }
        b += 1;
    }
    t
};

pub(super) fn dot_to_px(dot: u16) -> u16 {
    dot.saturating_sub(FIRST_PIXEL_DOT).min(256)
}

/// Depth of a BG pixel in the mode's priority order.
pub(super) fn bg_z(mode: u8, bg3_hi: bool, n: usize, prio: bool) -> u8 {
    let p = prio as usize;
    match mode {
        0 => [[8, 11], [7, 10], [2, 5], [1, 4]][n][p],
        1 => match n {
            0 => [8, 11][p],
            1 => [7, 10][p],
            _ => [2, if bg3_hi { 13 } else { 5 }][p],
        },
        2..=6 => [[5, 11], [2, 8]][n.min(1)][p],
        // Mode 7: BG1 sits between OBJ 0 and 1; EXTBG's BG2 uses its
        // pixel bit 7 (below OBJ 0 / between OBJ 1 and 2).
        _ => [[5, 5], [2, 7]][n.min(1)][p],
    }
}

/// BBGGGRRR + 3 palette bits to BGR15.
fn direct_color(i: u8, pal: u16) -> u16 {
    let i = i as u16;
    let r = ((i & 7) << 2) | ((pal & 1) << 1);
    let g = (((i >> 3) & 7) << 2) | (pal & 2);
    let b = (((i >> 6) & 3) << 3) | (pal & 4);
    r | (g << 5) | (b << 10)
}

/// Colour math on two BGR15 colours.
pub(super) fn blend(a: u16, b: u16, sub: bool, half: bool) -> u16 {
    let mut out = 0;
    for s in [0, 5, 10] {
        let x = ((a >> s) & 31) as i32;
        let y = ((b >> s) & 31) as i32;
        let mut c = if sub { (x - y).max(0) } else { x + y };
        if half {
            c >>= 1;
        }
        out |= (c.min(31) as u16) << s;
    }
    out
}

impl Ppu {
    pub(super) fn catch_up(&mut self, dot: u16, line: u16) {
        if self.line_active && line == self.cur_line {
            let px = dot_to_px(dot);
            if px > self.cur_x {
                self.render_range(self.cur_x as usize, px as usize);
                self.cur_x = px;
            }
        }
    }

    fn mode(&self) -> u8 {
        self.bgmode & 7
    }

    /// BG layers the current mode drives.
    pub(super) fn bg_count(&self) -> usize {
        match self.mode() {
            0 => 4,
            1 => 3,
            6 => 1,
            7 => 1 + (self.setini & 0x40 != 0) as usize,
            _ => 2,
        }
    }

    fn hires_bg(&self) -> bool {
        matches!(self.mode(), 5 | 6)
    }

    /// Render pixels `x0..x1` of the current line with the current state.
    pub(super) fn render_range(&mut self, x0: usize, x1: usize) {
        if x0 >= x1 || self.cur_line == 0 {
            return;
        }
        let row = (self.cur_line - 1) as usize;
        let hires_bg = self.hires_bg();
        let hires = hires_bg || self.setini & 0x08 != 0;
        if hires {
            self.row_hires[row] = true;
        }
        if self.forced_blank {
            self.rows[row * ROW_W + 2 * x0..row * ROW_W + 2 * x1].fill(0);
            return;
        }
        let used = self.tm | self.ts;
        for n in 0..self.bg_count() {
            if used & (1 << n) != 0 {
                self.render_bg_layer(n, x0, x1);
            }
        }
        self.compose(row, x0, x1, hires_bg, hires);
    }

    /// Render one BG layer into its line buffer for screen pixels
    /// `x0..x1` (the 512-wide buffer range in modes 5/6).
    pub(super) fn render_bg_layer(&mut self, n: usize, x0: usize, x1: usize) {
        if self.mode() == 7 {
            self.render_m7(n, x0, x1);
        } else {
            self.render_bg(n, x0, x1);
        }
    }

    fn mosaic_on(&self, n: usize) -> bool {
        self.mosaic & (1 << n) != 0 && self.mosaic >> 4 != 0
    }

    /// Tilemap word for cell (tx, ty) of BG `n` (32 or 64 cells per axis).
    fn map_entry(&self, n: usize, tx: usize, ty: usize) -> u16 {
        let sc = self.bg_sc[n] as usize;
        let mut a = ((sc & 0xFC) << 8) + ((ty & 31) << 5) + (tx & 31);
        if tx & 32 != 0 && sc & 1 != 0 {
            a += 0x400;
        }
        if ty & 32 != 0 && sc & 2 != 0 {
            a += if sc & 1 != 0 { 0x800 } else { 0x400 };
        }
        self.vram[a & (VRAM_WORDS - 1)]
    }

    fn char_base(&self, n: usize) -> usize {
        (((self.bg_nba[n >> 1] >> (4 * (n & 1))) & 0x0F) as usize) << 12
    }

    /// Eight pixel indices of one planar tile row.
    pub(super) fn decode_row(&self, addr: usize, bpp: u8) -> [u8; 8] {
        let mut acc = 0u64;
        for pair in 0..(bpp / 2) as usize {
            let w = self.vram[(addr + pair * 8) & (VRAM_WORDS - 1)];
            acc |= (SPREAD[(w & 0xFF) as usize] | SPREAD[(w >> 8) as usize] << 1) << (2 * pair);
        }
        acc.to_le_bytes()
    }

    /// Offset-per-tile scroll for BG `n` at screen tile column `col`.
    /// Column 0 (the partial leftmost tile) always uses the registers.
    fn opt_scroll(&self, n: usize, col: usize) -> (usize, usize) {
        let mut h = self.bg_hofs[n] as usize;
        let mut v = self.bg_vofs[n] as usize;
        if col == 0 {
            return (h, v);
        }
        let tx = (col - 1) + (self.bg_hofs[2] as usize >> 3);
        let ty = self.bg_vofs[2] as usize >> 3;
        let bit = 0x2000u16 << n;
        let eh = self.map_entry(2, tx, ty);
        if self.mode() == 4 {
            // One entry; bit 15 says which offset it carries.
            if eh & bit != 0 {
                if eh & 0x8000 != 0 {
                    v = (eh & 0x3FF) as usize;
                } else {
                    h = (eh & 0x3F8) as usize | (h & 7);
                }
            }
        } else {
            let ev = self.map_entry(2, tx, ty + 1);
            if eh & bit != 0 {
                h = (eh & 0x3F8) as usize | (h & 7);
            }
            if ev & bit != 0 {
                v = (ev & 0x3FF) as usize;
            }
        }
        (h, v)
    }

    fn render_bg(&mut self, n: usize, x0: usize, x1: usize) {
        let mode = self.mode();
        let bpp = BPP[mode as usize][n];
        let hires = self.hires_bg();
        let size16 = self.bgmode & (0x10 << n) != 0;
        let tw: usize = if hires || size16 { 16 } else { 8 };
        let th: usize = if size16 { 16 } else { 8 };
        let mos = self.mosaic_on(n);
        let msize = ((self.mosaic >> 4) + 1) as usize;
        let line = if mos { self.mos_line } else { self.cur_line } as usize;
        // Interlaced hi-res fetches the field's own line.
        let base_y = if hires && self.interlace() {
            2 * line + self.field as usize
        } else {
            line
        };
        let char_base = self.char_base(n);
        let opt = matches!(mode, 2 | 4 | 6);
        let pal_base = if mode == 0 { (n * 32) as u16 } else { 0 };
        let direct = bpp == 8 && self.cgwsel & 1 != 0;
        let bg3_hi = self.bgmode & 0x08 != 0;
        let z = [bg_z(mode, bg3_hi, n, false), bg_z(mode, bg3_hi, n, true)];
        let words = bpp as usize * 4;
        let (bx0, bx1) = if hires { (2 * x0, 2 * x1) } else { (x0, x1) };

        let (tw_sh, th_sh) = (tw.trailing_zeros(), th.trailing_zeros());
        let mut opt_col = usize::MAX;
        let (mut hofs, mut vofs) = (self.bg_hofs[n] as usize, self.bg_vofs[n] as usize);
        let mut i = bx0;
        while i < bx1 {
            let mut sx = if hires { i >> 1 } else { i };
            let mut bi = i;
            if mos {
                sx -= sx % msize;
                bi = if hires { 2 * sx } else { sx };
            }
            if opt {
                let col = (sx + (self.bg_hofs[n] as usize & 7)) >> 3;
                if col != opt_col {
                    opt_col = col;
                    (hofs, vofs) = self.opt_scroll(n, col);
                }
            }
            let px = if hires { bi + 2 * hofs } else { bi + hofs };
            let py = base_y + vofs;
            let entry = self.map_entry(n, px >> tw_sh, py >> th_sh);
            let hflip = entry & 0x4000 != 0;
            let mut fx = px & (tw - 1);
            let mut fy = py & (th - 1);
            if hflip {
                fx = tw - 1 - fx;
            }
            if entry & 0x8000 != 0 {
                fy = th - 1 - fy;
            }
            let tile = ((entry as usize & 0x3FF) + (fx >> 3) + ((fy >> 3) << 4)) & 0x3FF;
            let addr = (char_base + tile * words + (fy & 7)) & (VRAM_WORDS - 1);
            let row = self.decode_row(addr, bpp);
            let pal = (entry >> 10) & 7;
            let zz = z[(entry >> 13) as usize & 1];
            let pbase = (pal_base + (pal << bpp)) as usize;
            // One 8-pixel char row covers px..=px|7 (mosaic samples per
            // pixel instead; OPT columns never split a char).
            let run = if mos { 1 } else { (8 - (px & 7)).min(bx1 - i) };
            let flip = if hflip { 7 } else { 0 };
            let out = &mut self.bg_buf[n][i..i + run];
            for (k, o) in out.iter_mut().enumerate() {
                let idx = row[((px + k) & 7) ^ flip];
                *o = if idx == 0 {
                    Px::default()
                } else {
                    let color = if direct {
                        direct_color(idx, pal)
                    } else if bpp == 8 {
                        self.cgram[idx as usize]
                    } else {
                        self.cgram[(pbase + idx as usize) & 0xFF]
                    };
                    Px { color, z: zz }
                };
            }
            i += run;
        }
    }

    /// Mode 7 colour index at screen (x, y) after flips; 0 = transparent.
    fn m7_pixel(&self, ox: i32, oy: i32, x: usize) -> u8 {
        let mut sx = x as i32;
        if self.m7sel & 1 != 0 {
            sx = 255 - sx;
        }
        let a = self.m7[0] as i32;
        let c = self.m7[2] as i32;
        let tx = (ox + a * sx) >> 8;
        let ty = (oy + c * sx) >> 8;
        let outside = (tx | ty) & !0x3FF != 0;
        let tile = if outside {
            match self.m7sel >> 6 {
                2 => return 0,
                3 => 0,
                _ => {
                    self.vram[(((ty as usize >> 3) & 127) << 7) | ((tx as usize >> 3) & 127)] & 0xFF
                }
            }
        } else {
            self.vram[(((ty as usize >> 3) & 127) << 7) | ((tx as usize >> 3) & 127)] & 0xFF
        } as usize;
        (self.vram[(tile << 6) | ((ty as usize & 7) << 3) | (tx as usize & 7)] >> 8) as u8
    }

    /// Start-of-line mode 7 origin: the documented per-term truncation
    /// to multiples of 64 before the per-pixel A/C steps.
    pub(super) fn m7_origin(&self, line: usize) -> (i32, i32) {
        let clip = |v: i32| {
            if v & 0x2000 != 0 {
                v | !0x3FF
            } else {
                v & 0x3FF
            }
        };
        let mut y = line as i32;
        if self.m7sel & 2 != 0 {
            y = 255 - y;
        }
        let [a, b, c, d] = self.m7.map(|v| v as i32);
        let cx = self.m7x as i32;
        let cy = self.m7y as i32;
        let xx = clip(self.m7hofs as i32 - cx);
        let yy = clip(self.m7vofs as i32 - cy);
        let ox = ((a * xx) & !63) + ((b * yy) & !63) + ((b * y) & !63) + (cx << 8);
        let oy = ((c * xx) & !63) + ((d * yy) & !63) + ((d * y) & !63) + (cy << 8);
        (ox, oy)
    }

    fn render_m7(&mut self, n: usize, x0: usize, x1: usize) {
        let mos = self.mosaic_on(n);
        let msize = ((self.mosaic >> 4) + 1) as usize;
        let line = if mos { self.mos_line } else { self.cur_line } as usize;
        let (ox, oy) = self.m7_origin(line);
        let bg3_hi = false;
        let direct = n == 0 && self.cgwsel & 1 != 0;
        for x in x0..x1 {
            let sx = if mos { x - x % msize } else { x };
            let p = self.m7_pixel(ox, oy, sx);
            self.bg_buf[n][x] = if n == 0 {
                if p == 0 {
                    Px::default()
                } else {
                    let color = if direct {
                        direct_color(p, 0)
                    } else {
                        self.cgram[p as usize]
                    };
                    Px {
                        color,
                        z: bg_z(7, bg3_hi, 0, false),
                    }
                }
            } else {
                // EXTBG: 7-bit colour, bit 7 is the pixel's priority.
                let idx = p & 0x7F;
                if idx == 0 {
                    Px::default()
                } else {
                    Px {
                        color: self.cgram[idx as usize],
                        z: bg_z(7, bg3_hi, 1, p & 0x80 != 0),
                    }
                }
            };
        }
    }

    // ------------------------------------------------------------------- OBJ

    /// (x 9-bit, y, tile 9-bit, attr, large) of sprite `s`.
    pub(super) fn sprite(&self, s: usize) -> (u16, u8, u16, u8, bool) {
        let b = s * 4;
        let hi = self.oam[0x200 + (s >> 2)] >> (2 * (s & 3));
        let x = self.oam[b] as u16 | ((hi as u16 & 1) << 8);
        let attr = self.oam[b + 3];
        let tile = self.oam[b + 2] as u16 | ((attr as u16 & 1) << 8);
        (x, self.oam[b + 1], tile, attr, hi & 2 != 0)
    }

    pub(super) fn sprite_size(&self, large: bool) -> (usize, usize) {
        let s = OBJ_SIZES[(self.obsel >> 5) as usize];
        if large {
            (s[2] as usize, s[3] as usize)
        } else {
            (s[0] as usize, s[1] as usize)
        }
    }

    /// Range evaluation (32 sprites) and tile fetch (34 slivers) for
    /// `line`, into the OBJ line buffer. Evaluation starts at the
    /// rotated first sprite; the list is fetched in order so the last
    /// sprites in it lose their slivers when time runs out, and earlier
    /// sprites win overlaps.
    pub(super) fn eval_obj(&mut self, line: u16) {
        for p in self.obj_line.iter_mut() {
            p.opaque = false;
        }
        if self.forced_blank {
            return;
        }
        let row = (line.wrapping_sub(1) & 0xFF) as u8;
        let interlace = self.setini & 0x02 != 0;
        let first = if self.oam_prio {
            (self.oam_addr as usize >> 2) & 0x7F
        } else {
            0
        };
        let mut list = [0usize; 32];
        let mut count = 0;
        for i in 0..128 {
            let s = (first + i) & 127;
            let (x, y, _, _, large) = self.sprite(s);
            let (w, h) = self.sprite_size(large);
            let hh = if interlace { h / 2 } else { h };
            if (row.wrapping_sub(y) as usize) >= hh {
                continue;
            }
            // X = -256 counts as in range though nothing of it shows.
            let x = x as usize;
            if !(x < 256 || x + w > 512 || x == 256) {
                continue;
            }
            if count == 32 {
                self.range_over = true;
                break;
            }
            list[count] = s;
            count += 1;
        }
        let base = ((self.obsel & 7) as usize) << 13;
        let gap = ((((self.obsel >> 3) & 3) as usize) + 1) << 12;
        let mut slivers = 0;
        'list: for &s in &list[..count] {
            let (x, y, tile, attr, large) = self.sprite(s);
            let (w, h) = self.sprite_size(large);
            let sx = if x >= 256 { x as i32 - 512 } else { x as i32 };
            let mut dy = row.wrapping_sub(y) as usize;
            if interlace {
                dy = 2 * dy + self.field as usize;
            }
            if attr & 0x80 != 0 {
                dy = h - 1 - dy;
            }
            let hflip = attr & 0x40 != 0;
            let prio = (attr >> 4) & 3;
            let cg_base = 128 + ((attr >> 1) & 7) * 16;
            let cols = w / 8;
            for k in 0..cols {
                let px0 = sx + 8 * k as i32;
                if px0 <= -8 || px0 >= 256 {
                    continue;
                }
                if slivers == 34 {
                    self.time_over = true;
                    break 'list;
                }
                slivers += 1;
                let col = if hflip { cols - 1 - k } else { k };
                let lo = ((tile as usize & 0x0F) + col) & 0x0F;
                let hi = (((tile as usize >> 4) & 0x0F) + (dy >> 3)) & 0x0F;
                let mut addr = base + ((hi << 4 | lo) << 4) + (dy & 7);
                if tile & 0x100 != 0 {
                    addr += gap;
                }
                let pix = self.decode_row(addr & (VRAM_WORDS - 1), 4);
                for c in 0..8 {
                    let xx = px0 + c as i32;
                    if !(0..256).contains(&xx) {
                        continue;
                    }
                    let idx = pix[if hflip { 7 - c } else { c }];
                    let o = &mut self.obj_line[xx as usize];
                    if idx != 0 && !o.opaque {
                        *o = ObjPx {
                            cg: cg_base + idx,
                            prio,
                            opaque: true,
                        };
                    }
                }
            }
        }
    }

    // --------------------------------------------------------- compositing

    /// Window mask bits per layer (BG1-4, OBJ, colour) for a pixel
    /// inside (or not) window 1 and window 2.
    fn window_mask(in1: bool, in2: bool, sel: &[u8; 6], log: &[u8; 6]) -> u8 {
        let mut m = 0;
        for l in 0..6 {
            let s = sel[l];
            let a = in1 ^ (s & 1 != 0);
            let b = in2 ^ (s & 4 != 0);
            let r = match (s & 2 != 0, s & 8 != 0) {
                (false, false) => false,
                (true, false) => a,
                (false, true) => b,
                _ => match log[l] {
                    0 => a | b,
                    1 => a & b,
                    2 => a ^ b,
                    _ => !(a ^ b),
                },
            };
            m |= (r as u8) << l;
        }
        m
    }

    fn rgb(&self, c: u16) -> u32 {
        let lut = &self.bright[self.brightness as usize];
        let r = lut[(c & 31) as usize] as u32;
        let g = lut[((c >> 5) & 31) as usize] as u32;
        let b = lut[((c >> 10) & 31) as usize] as u32;
        (r << 16) | (g << 8) | b
    }

    /// Resolve one screen's topmost pixels for `x0..x0+n` into
    /// colour / depth / flag arrays (flag bit 0 = math enabled, bit 1 =
    /// backdrop). `en` = enabled layers, `wen` = layers the window masks.
    #[allow(clippy::too_many_arguments)]
    fn pick(
        &self,
        x0: usize,
        n: usize,
        hires_main: Option<bool>,
        en: u8,
        wen: u8,
        wm: &[u8; 256],
        out: &mut ([u16; 256], [u8; 256], [u8; 256]),
    ) {
        let (mc, mz, mf) = out;
        mc[..n].fill(self.cgram[0]);
        mz[..n].fill(0);
        mf[..n].fill(2 | (self.cgadsub >> 5) & 1);
        let (stride, off) = match hires_main {
            Some(main) => (2, main as usize),
            None => (1, 0),
        };
        for l in 0..self.bg_count() {
            let bit = 1u8 << l;
            if en & bit == 0 {
                continue;
            }
            let buf = &self.bg_buf[l];
            let math = (self.cgadsub >> l) & 1;
            let wbit = if wen & bit != 0 { bit } else { 0 };
            for k in 0..n {
                let p = buf[(x0 + k) * stride + off];
                if p.z > mz[k] && wm[k] & wbit == 0 {
                    mz[k] = p.z;
                    mc[k] = p.color;
                    mf[k] = math;
                }
            }
        }
        if en & 0x10 != 0 {
            let wbit = if wen & 0x10 != 0 { 0x10 } else { 0 };
            let math = self.cgadsub & 0x10 != 0;
            for k in 0..n {
                let o = self.obj_line[x0 + k];
                let z = OBJ_Z[o.prio as usize];
                if o.opaque && z > mz[k] && wm[k] & wbit == 0 {
                    mz[k] = z;
                    mc[k] = self.cgram[o.cg as usize];
                    // Only palettes 4-7 take part in colour math.
                    mf[k] = (math && o.cg >= 192) as u8;
                }
            }
        }
    }

    fn compose(&mut self, row: usize, x0: usize, x1: usize, hires_bg: bool, hires: bool) {
        let n = x1 - x0;
        let sel = [
            self.wsel[0] & 15,
            self.wsel[0] >> 4,
            self.wsel[1] & 15,
            self.wsel[1] >> 4,
            self.wsel[2] & 15,
            self.wsel[2] >> 4,
        ];
        let log = [
            self.wbglog & 3,
            (self.wbglog >> 2) & 3,
            (self.wbglog >> 4) & 3,
            self.wbglog >> 6,
            self.wobjlog & 3,
            (self.wobjlog >> 2) & 3,
        ];
        // Masks for the four inside/outside combinations.
        let wtab: [u8; 4] =
            std::array::from_fn(|k| Self::window_mask(k & 1 != 0, k & 2 != 0, &sel, &log));
        let mut wm = [0u8; 256];
        if wtab.iter().any(|&m| m != 0) {
            let (w1l, w1r) = (self.wh[0] as usize, self.wh[1] as usize);
            let (w2l, w2r) = (self.wh[2] as usize, self.wh[3] as usize);
            for (k, m) in wm[..n].iter_mut().enumerate() {
                let x = x0 + k;
                let in1 = (w1l <= x && x <= w1r) as usize;
                let in2 = (w2l <= x && x <= w2r) as usize;
                *m = wtab[in1 | in2 << 1];
            }
        }
        let use_sub = self.cgwsel & 2 != 0;
        let subtract = self.cgadsub & 0x80 != 0;
        let half_on = self.cgadsub & 0x40 != 0;
        let mut main = ([0u16; 256], [0u8; 256], [0u8; 256]);
        let mut sub = ([0u16; 256], [0u8; 256], [0u8; 256]);
        self.pick(
            x0,
            n,
            hires_bg.then_some(true),
            self.tm,
            self.tmw,
            &wm,
            &mut main,
        );
        let (sub_en, sub_w) = if use_sub || hires {
            (self.ts, self.tsw)
        } else {
            (0, 0)
        };
        self.pick(
            x0,
            n,
            hires_bg.then_some(false),
            sub_en,
            sub_w,
            &wm,
            &mut sub,
        );
        // Clip-to-black and math-enable per colour-window state.
        let region = |sel: u8, cw: bool| match sel {
            0 => false,
            1 => !cw,
            2 => cw,
            _ => true,
        };
        let black_t = [
            region(self.cgwsel >> 6, false),
            region(self.cgwsel >> 6, true),
        ];
        let msel = (self.cgwsel >> 4) & 3;
        let math_on = |cw: bool| match msel {
            0 => true,
            1 => cw,
            2 => !cw,
            _ => false,
        };
        let math_t = [math_on(false), math_on(true)];
        let base = row * ROW_W + 2 * x0;
        for k in 0..n {
            let cw = (wm[k] >> 5) as usize & 1;
            let black = black_t[cw];
            let main_col = if black { 0 } else { main.0[k] };
            // Sub-screen backdrop is the fixed colour.
            let sub_back = sub.2[k] & 2 != 0;
            let operand = if use_sub && !sub_back {
                sub.0[k]
            } else {
                self.fixed
            };
            let apply = math_t[cw] && main.2[k] & 1 != 0;
            // No halving against the sub-screen backdrop, nor for a main
            // pixel clipped to black.
            let half = half_on && !(use_sub && sub_back) && !black;
            let out = if apply {
                blend(main_col, operand, subtract, half)
            } else {
                main_col
            };
            let odd = self.rgb(out);
            let even = if hires {
                // Hi-res sub pixel: the sub-screen colour (backdrop =
                // CGRAM 0), blended the same way against the main colour.
                let sc = if sub_back { self.cgram[0] } else { sub.0[k] };
                self.rgb(if apply {
                    blend(sc, main_col, subtract, half)
                } else {
                    sc
                })
            } else {
                odd
            };
            self.rows[base + 2 * k] = even;
            self.rows[base + 2 * k + 1] = odd;
        }
    }
}
