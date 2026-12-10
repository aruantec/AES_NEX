//! Per-line layer drawing: text, rotation/scaling and bitmap
//! backgrounds into BGR555 line buffers, and the objects into the
//! shared object line. `CLEAR` marks transparent pixels.

use super::{AffineBg, CLEAR, WIDTH, rd16};

/// Text BGs decode 31 whole tiles (248 pixels) so any fine scroll 0-7
/// still covers the 240 visible pixels.
pub(super) const TEXT_SPAN: usize = 31 * 8;

/// BG tile data and maps live in the first 64 KiB of VRAM.
const BG_VRAM: usize = 0x10000;
/// OBJ tiles: the upper 32 KiB.
const OBJ_VRAM: usize = 0x10000;

#[inline]
fn color(pal: &[u8], index: usize) -> u16 {
    rd16(pal, index * 2) & 0x7FFF
}

/// Text (scrolling, tiled) background line. `line` is the screen line,
/// already snapped to the vertical mosaic grid.
#[allow(clippy::too_many_arguments)]
pub(super) fn text_bg(
    vram: &[u8],
    pal: &[u8],
    cnt: u16,
    hofs: u16,
    vofs: u16,
    line: usize,
    out: &mut [u16; WIDTH],
    tmp: &mut [u16; TEXT_SPAN],
) {
    let char_base = ((cnt >> 2) & 3) as usize * 0x4000;
    let screen_base = ((cnt >> 8) & 31) as usize * 0x800;
    let wide = cnt & 0x4000 != 0;
    let tall = cnt & 0x8000 != 0;
    let bpp8 = cnt & 0x80 != 0;

    let by = (line + vofs as usize) & if tall { 511 } else { 255 };
    let row = by >> 3;
    let py = by & 7;
    let blocks_wide = if wide { 2 } else { 1 };
    // Screen blocks are 32x32 entries (2 KiB); a 512-wide map puts the
    // right half in the next block, a 512-tall one the lower half after
    // the upper row of blocks.
    let row_base = screen_base + (row >> 5) * blocks_wide * 0x800 + (row & 31) * 64;
    let col_mask = if wide { 63 } else { 31 };
    let sx = hofs as usize & if wide { 511 } else { 255 };
    let fine = sx & 7;
    let mut col = sx >> 3;

    for t in 0..TEXT_SPAN / 8 {
        let c = col & col_mask;
        col += 1;
        let e = rd16(vram, (row_base + (c >> 5) * 0x800 + (c & 31) * 2) & 0xFFFF);
        let dst: &mut [u16; 8] = (&mut tmp[t * 8..t * 8 + 8]).try_into().unwrap();
        let tile = (e & 0x3FF) as usize;
        let hflip = e & 0x400 != 0;
        let r = if e & 0x800 != 0 { 7 - py } else { py };
        if bpp8 {
            let a = char_base + tile * 64 + r * 8;
            if a + 8 > BG_VRAM {
                dst.fill(CLEAR);
                continue;
            }
            let src = &vram[a..a + 8];
            for i in 0..8 {
                let p = src[i] as usize;
                dst[if hflip { 7 - i } else { i }] = if p == 0 { CLEAR } else { color(pal, p) };
            }
        } else {
            let a = char_base + tile * 32 + r * 4;
            if a + 4 > BG_VRAM {
                dst.fill(CLEAR);
                continue;
            }
            let w = u32::from_le_bytes([vram[a], vram[a + 1], vram[a + 2], vram[a + 3]]);
            if w == 0 {
                dst.fill(CLEAR);
                continue;
            }
            let bank = ((e >> 12) as usize) << 4;
            for i in 0..8 {
                let p = ((w >> (i * 4)) & 15) as usize;
                dst[if hflip { 7 - i } else { i }] =
                    if p == 0 { CLEAR } else { color(pal, bank | p) };
            }
        }
    }
    out.copy_from_slice(&tmp[fine..fine + WIDTH]);
}

/// Start point and per-pixel step of an affine line; `back` lines are
/// undone for vertical mosaic (the line keeps the reference point of
/// the first line of its mosaic block).
#[inline]
fn affine_start(a: &AffineBg, back: i32) -> (i32, i32) {
    (
        a.cur_x.wrapping_sub(back * a.pb as i32),
        a.cur_y.wrapping_sub(back * a.pd as i32),
    )
}

/// Rotation/scaling tiled background (modes 1 and 2): 8bpp tiles, one
/// byte map entries, 128..1024 pixels square.
pub(super) fn affine_bg(
    vram: &[u8],
    pal: &[u8],
    cnt: u16,
    a: &AffineBg,
    back: i32,
    out: &mut [u16; WIDTH],
) {
    let char_base = ((cnt >> 2) & 3) as usize * 0x4000;
    let screen_base = ((cnt >> 8) & 31) as usize * 0x800;
    let size = 128i32 << (cnt >> 14);
    let mask = size - 1;
    let tiles = (size >> 3) as usize;
    let wrap = cnt & 0x2000 != 0;
    let (mut px, mut py) = affine_start(a, back);
    let (dx, dy) = (a.pa as i32, a.pc as i32);

    for o in out.iter_mut() {
        let (mut tx, mut ty) = (px >> 8, py >> 8);
        px = px.wrapping_add(dx);
        py = py.wrapping_add(dy);
        if wrap {
            tx &= mask;
            ty &= mask;
        } else if tx < 0 || ty < 0 || tx >= size || ty >= size {
            *o = CLEAR;
            continue;
        }
        let (tx, ty) = (tx as usize, ty as usize);
        let m = screen_base + (ty >> 3) * tiles + (tx >> 3);
        if m >= BG_VRAM {
            *o = CLEAR;
            continue;
        }
        let ch = char_base + vram[m] as usize * 64 + (ty & 7) * 8 + (tx & 7);
        let p = if ch < BG_VRAM { vram[ch] as usize } else { 0 };
        *o = if p == 0 { CLEAR } else { color(pal, p) };
    }
}

/// Bitmap BG2 (modes 3-5), sampled through BG2's affine parameters.
/// Outside the bitmap is transparent; mode 4 index 0 is transparent.
pub(super) fn bitmap_bg(
    vram: &[u8],
    pal: &[u8],
    mode: u16,
    page1: bool,
    a: &AffineBg,
    back: i32,
    out: &mut [u16; WIDTH],
) {
    let (w, h) = if mode == 5 { (160, 128) } else { (240, 160) };
    let base = if mode != 3 && page1 { 0xA000 } else { 0 };
    let (mut px, mut py) = affine_start(a, back);
    let (dx, dy) = (a.pa as i32, a.pc as i32);
    for o in out.iter_mut() {
        let (tx, ty) = (px >> 8, py >> 8);
        px = px.wrapping_add(dx);
        py = py.wrapping_add(dy);
        if tx < 0 || ty < 0 || tx >= w || ty >= h {
            *o = CLEAR;
            continue;
        }
        let i = (ty * w + tx) as usize;
        *o = if mode == 4 {
            let p = vram[base + i] as usize;
            if p == 0 { CLEAR } else { color(pal, p) }
        } else {
            rd16(vram, base + i * 2) & 0x7FFF
        };
    }
}

/// The objects' contribution to one line.
pub(super) struct ObjLine {
    pub color: [u16; WIDTH],
    pub prio: [u8; WIDTH],
    pub semi: [bool; WIDTH],
    /// Covered by an opaque OBJ-window pixel.
    pub win: [bool; WIDTH],
}

impl ObjLine {
    pub fn new() -> ObjLine {
        ObjLine {
            color: [CLEAR; WIDTH],
            prio: [0; WIDTH],
            semi: [false; WIDTH],
            win: [false; WIDTH],
        }
    }
}

/// Width x height by shape (square, horizontal, vertical) and size.
const OBJ_SIZES: [[(i32, i32); 4]; 3] = [
    [(8, 8), (16, 16), (32, 32), (64, 64)],
    [(16, 8), (32, 8), (32, 16), (64, 32)],
    [(8, 16), (8, 32), (16, 32), (32, 64)],
];

/// Draw cycles available for objects per line: 1210, or 954 when
/// DISPCNT bit 5 (H-blank interval free) is set.
const OBJ_CYCLES: i32 = 1210;
const OBJ_CYCLES_HBLANK_FREE: i32 = 954;

pub(super) fn objects(
    vram: &[u8],
    pal: &[u8],
    oam: &[u8],
    dispcnt: u16,
    mosaic: u16,
    y: usize,
    ol: &mut ObjLine,
) {
    ol.color.fill(CLEAR);
    ol.win.fill(false);
    if dispcnt & 0x1000 == 0 {
        return;
    }
    let one_d = dispcnt & 0x40 != 0;
    let bitmap = dispcnt & 7 >= 3;
    let mut cycles = if dispcnt & 0x20 != 0 {
        OBJ_CYCLES_HBLANK_FREE
    } else {
        OBJ_CYCLES
    };
    let mh = ((mosaic >> 8) & 15) as i32 + 1;
    let mv = ((mosaic >> 12) & 15) as i32 + 1;
    let y = y as i32;
    let obj_pal = &pal[0x200..];

    for i in 0..128 {
        if cycles <= 0 {
            break;
        }
        let a0 = rd16(oam, i * 8);
        let a1 = rd16(oam, i * 8 + 2);
        let a2 = rd16(oam, i * 8 + 4);
        let affine = a0 & 0x100 != 0;
        if !affine && a0 & 0x200 != 0 {
            continue; // disabled
        }
        let mode = (a0 >> 10) & 3;
        let shape = (a0 >> 14) as usize;
        if mode == 3 || shape == 3 {
            continue; // prohibited codes
        }
        let (w, h) = OBJ_SIZES[shape][(a1 >> 14) as usize];
        let double = affine && a0 & 0x200 != 0;
        let (bw, bh) = if double { (w * 2, h * 2) } else { (w, h) };
        // Y is 8 bits and wraps; X is 9-bit signed.
        let ly = (y - (a0 & 0xFF) as i32) & 0xFF;
        if ly >= bh {
            continue;
        }
        let ox = ((a1 as i32 & 0x1FF) << 23) >> 23;

        // Cycle budget: 1 per pixel of a regular OBJ, 10 + 2 per pixel
        // of an affine OBJ's (possibly doubled) width. An OBJ that runs
        // out is cut off where the budget ends.
        let span = if affine {
            ((cycles - 10) / 2).min(bw)
        } else {
            cycles.min(bw)
        };
        cycles -= if affine { 10 + 2 * bw } else { bw };
        if span <= 0 {
            continue;
        }

        let mos = a0 & 0x1000 != 0;
        let ly = if mos { (ly - y % mv).max(0) } else { ly };
        let bpp8 = a0 & 0x2000 != 0;
        let prio = ((a2 >> 10) & 3) as u8;
        let bank = ((a2 >> 12) as usize) << 4;
        let tile_base = (a2 & 0x3FF) as usize;
        let tile_step = if bpp8 { 2 } else { 1 };
        let (base, row_stride) = if one_d {
            (tile_base, (w as usize / 8) * tile_step)
        } else {
            // In 2D mapping the low bit of an 8bpp tile number is ignored.
            (if bpp8 { tile_base & !1 } else { tile_base }, 32)
        };
        let texel = |tx: usize, ty: usize| -> u16 {
            let tile = (base + (ty >> 3) * row_stride + (tx >> 3) * tile_step) & 0x3FF;
            if bitmap && tile < 512 {
                return CLEAR; // that half of OBJ VRAM holds the bitmap
            }
            if bpp8 {
                let p = vram[OBJ_VRAM + ((tile * 32 + (ty & 7) * 8 + (tx & 7)) & 0x7FFF)] as usize;
                if p == 0 { CLEAR } else { color(obj_pal, p) }
            } else {
                let b = vram[OBJ_VRAM + ((tile * 32 + (ty & 7) * 4 + (tx & 7) / 2) & 0x7FFF)];
                let p = if tx & 1 != 0 { b >> 4 } else { b & 15 } as usize;
                if p == 0 {
                    CLEAR
                } else {
                    color(obj_pal, bank | p)
                }
            }
        };
        let first = (-ox).max(0);
        let last = span.min(WIDTH as i32 - ox);
        // Horizontal mosaic snaps the screen X to the mosaic grid.
        let local_x = |lx: i32| -> i32 {
            if mos {
                let sx = ox + lx;
                (sx - sx % mh - ox).max(0)
            } else {
                lx
            }
        };

        let mut put = |sx: usize, c: u16| {
            if mode == 2 {
                ol.win[sx] = true;
            } else if ol.color[sx] == CLEAR || prio < ol.prio[sx] {
                ol.color[sx] = c;
                ol.prio[sx] = prio;
                ol.semi[sx] = mode == 1;
            }
        };

        if affine {
            let g = ((a1 >> 9) & 31) as usize * 32;
            let pa = rd16(oam, g + 6) as i16 as i32;
            let pb = rd16(oam, g + 14) as i16 as i32;
            let pc = rd16(oam, g + 22) as i16 as i32;
            let pd = rd16(oam, g + 30) as i16 as i32;
            let dy = ly - bh / 2;
            for lx in first..last {
                let dx = local_x(lx) - bw / 2;
                let tx = ((pa * dx + pb * dy) >> 8) + w / 2;
                let ty = ((pc * dx + pd * dy) >> 8) + h / 2;
                if tx < 0 || ty < 0 || tx >= w || ty >= h {
                    continue;
                }
                let c = texel(tx as usize, ty as usize);
                if c != CLEAR {
                    put((ox + lx) as usize, c);
                }
            }
        } else {
            let hflip = a1 & 0x1000 != 0;
            let ty = if a1 & 0x2000 != 0 { h - 1 - ly } else { ly } as usize;
            for lx in first..last {
                let l = local_x(lx);
                let tx = if hflip { w - 1 - l } else { l } as usize;
                let c = texel(tx, ty);
                if c != CLEAR {
                    put((ox + lx) as usize, c);
                }
            }
        }
    }
}
