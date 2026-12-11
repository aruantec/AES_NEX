//! The external engines (3dbrew "GPU/External Registers"): memory fill
//! (PSC0 / PSC1), display transfer (tiled <-> linear, format conversion,
//! vertical flip, 2x1 / 2x2 box downscale) and texture copy.

use super::fb::{ColorFmt, tiled_index};
use super::pool::Pool;
use crate::n3ds::mem::PhysMem;

/// Fills `start..end` with `value`; `width` = control bits 8-9
/// (0 = 16-bit, 1 / 3 = 24-bit, 2 = 32-bit).
pub fn memory_fill(mem: &mut PhysMem, start: u32, end: u32, value: u32, width: u32) {
    if end <= start {
        return;
    }
    let Some(buf) = mem.slice_mut(start, (end - start) as usize) else {
        return;
    };
    match width & 3 {
        0 => {
            let v = (value as u16).to_le_bytes();
            for c in buf.chunks_exact_mut(2) {
                c.copy_from_slice(&v);
            }
        }
        2 => {
            let v = value.to_le_bytes();
            for c in buf.chunks_exact_mut(4) {
                c.copy_from_slice(&v);
            }
        }
        _ => {
            let v = value.to_le_bytes();
            for (i, b) in buf.iter_mut().enumerate() {
                *b = v[i % 3];
            }
        }
    }
}

/// Display transfer parameters (the transfer engine registers).
#[derive(Clone, Copy, Debug, Default)]
pub struct Transfer {
    pub input: u32,
    pub output: u32,
    pub in_w: u32,
    pub in_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub flags: u32,
}

impl Transfer {
    /// From the register values (addresses >> 3, dims width | height << 16).
    pub fn from_regs(input: u32, output: u32, in_dim: u32, out_dim: u32, flags: u32) -> Transfer {
        Transfer {
            input: input << 3,
            output: output << 3,
            in_w: in_dim & 0xFFFF,
            in_h: in_dim >> 16,
            out_w: out_dim & 0xFFFF,
            out_h: out_dim >> 16,
            flags,
        }
    }
}

pub fn display_transfer(mem: &mut PhysMem, t: &Transfer) {
    display_transfer_with(mem, t, &|n, f| (0..n).for_each(f));
}

/// `display_transfer` with its output rows spread over `pool`.
pub fn display_transfer_on(pool: &Pool, mem: &mut PhysMem, t: &Transfer) {
    display_transfer_with(mem, t, &|n, f| pool.run(n, f));
}

/// Output rows per task.
const ROWS_PER_TASK: u32 = 16;

/// `run(n, f)` calls `f(0) .. f(n - 1)` (in any order / in parallel).
type Runner<'a> = dyn Fn(usize, &(dyn Fn(usize) + Sync)) + 'a;

/// The layout of a display transfer worked out from its registers.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub fin: ColorFmt,
    pub fout: ColorFmt,
    pub flip: bool,
    pub in_tiled: bool,
    pub out_tiled: bool,
    pub block32: bool,
    /// Box filter: log2 of the pixels averaged in x / y.
    pub sx: u32,
    pub sy: u32,
    /// Output pixels per line / lines written.
    pub ow: u32,
    pub oh: u32,
    /// Output pixels per stored row / stored rows.
    pub out_stride: u32,
    pub out_rows: u32,
    pub in_len: usize,
    pub out_len: usize,
}

impl Shape {
    /// None when the transfer writes nothing.
    pub fn of(t: &Transfer) -> Option<Shape> {
        let f = t.flags;
        let fin = ColorFmt::from_external(f >> 8);
        let fout = ColorFmt::from_external(f >> 12);
        let to_tiled = f & 2 != 0;
        let tiled_to_tiled = f & 0x20 != 0;
        let (sx, sy) = match (f >> 24) & 3 {
            1 => (1, 0),
            2 => (1, 1),
            _ => (0, 0),
        };
        // The output dimensions count input pixels (3dbrew: with downscale
        // "input and output dimensions should be the same"); a narrower
        // output crops the input lines (flag bit 2), then the box filter
        // halves them. MM3D: 512x400 in, 480x400 out, 2x1 -> 240-pixel LCD
        // lines.
        let ow = t.out_w.min(t.in_w) >> sx;
        let oh = t.out_h.min(t.in_h) >> sy;
        if ow == 0 || oh == 0 || t.in_w == 0 {
            return None;
        }
        // Layout of each side: tiled input unless linear -> tiled.
        let in_tiled = !to_tiled || tiled_to_tiled;
        let out_tiled = to_tiled || tiled_to_tiled;
        // Output stride: the effective output width.
        let out_stride = if out_tiled {
            (t.out_w >> sx).max(ow)
        } else {
            ow
        };
        let out_rows = if out_tiled {
            (t.out_h >> sy).max(oh)
        } else {
            oh
        };
        Some(Shape {
            fin,
            fout,
            flip: f & 1 != 0,
            in_tiled,
            out_tiled,
            block32: f >> 16 & 1 != 0,
            sx,
            sy,
            ow,
            oh,
            out_stride,
            out_rows,
            in_len: (t.in_w * t.in_h) as usize * fin.bytes(),
            out_len: (out_stride * out_rows) as usize * fout.bytes(),
        })
    }
}

fn display_transfer_with(mem: &mut PhysMem, t: &Transfer, run: &Runner) {
    let Some(sh) = Shape::of(t) else {
        return;
    };
    let Some(src) = mem.slice(t.input, sh.in_len).map(|s| s.to_vec()) else {
        return;
    };
    let Some(dst) = mem.slice_mut(t.output, sh.out_len) else {
        return;
    };
    convert(t, &sh, &src, dst, run);
}

/// A display transfer between buffers outside memory (`src` = `in_len`
/// bytes, `dst` = `out_len` bytes of `Shape::of(t)`), rows on `pool`.
pub fn display_transfer_buffers(pool: &Pool, t: &Transfer, src: &[u8], dst: &mut [u8]) {
    let Some(sh) = Shape::of(t) else {
        return;
    };
    if src.len() < sh.in_len || dst.len() < sh.out_len {
        return;
    }
    convert(t, &sh, src, dst, &|n, f| pool.run(n, f));
}

fn convert(t: &Transfer, sh: &Shape, src: &[u8], dst: &mut [u8], run: &Runner) {
    let Shape {
        fin,
        fout,
        flip,
        in_tiled,
        out_tiled,
        block32,
        sx,
        sy,
        ow,
        oh,
        out_stride,
        ..
    } = *sh;
    let (ib, obytes) = (fin.bytes(), fout.bytes());
    let out_len = sh.out_len;
    let read = |x: u32, row: u32| -> [u8; 4] {
        let i = if in_tiled {
            tiled_index(x, row, t.in_w, block32)
        } else {
            row * t.in_w + x
        } as usize;
        fin.decode(&src[i * ib..])
    };
    let dst_ptr = dst.as_mut_ptr() as usize;
    let rows = |task: usize| {
        let y0 = task as u32 * ROWS_PER_TASK;
        let y1 = (y0 + ROWS_PER_TASK).min(oh);
        for y in y0..y1 {
            for x in 0..ow {
                let c = if sx == 0 && sy == 0 {
                    read(x, y)
                } else {
                    let mut acc = [0u32; 4];
                    let n = (1 << sx) * (1 << sy);
                    for dy in 0..(1 << sy) {
                        for dx in 0..(1 << sx) {
                            let p = read((x << sx) + dx, (y << sy) + dy);
                            for k in 0..4 {
                                acc[k] += p[k] as u32;
                            }
                        }
                    }
                    acc.map(|v| (v / n) as u8)
                };
                let row = if flip { oh - 1 - y } else { y };
                let o = if out_tiled {
                    tiled_index(x, row, out_stride, block32)
                } else {
                    row * out_stride + x
                } as usize;
                if (o + 1) * obytes > out_len {
                    continue;
                }
                // SAFETY: in bounds (checked); every output pixel belongs
                // to exactly one row,
                // so tasks write disjoint bytes inside `dst`.
                let px = unsafe {
                    std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(o * obytes), obytes)
                };
                fout.encode(c, px);
            }
        }
    };
    run(oh.div_ceil(ROWS_PER_TASK) as usize, &rows);
}

/// TextureCopy: `size` bytes, reading `in_line` bytes then skipping
/// `in_gap`, writing `out_line` then skipping `out_gap` (all in bytes;
/// the registers hold 16-byte units). A zero line width = contiguous.
pub fn texture_copy(
    mem: &mut PhysMem,
    input: u32,
    output: u32,
    size: u32,
    in_lg: u32,
    out_lg: u32,
) {
    let unit = |v: u32| (v & 0xFFFF) * 16;
    let (mut il, ig) = (unit(in_lg), unit(in_lg >> 16));
    let (mut ol, og) = (unit(out_lg), unit(out_lg >> 16));
    if il == 0 {
        il = size;
    }
    if ol == 0 {
        ol = size;
    }
    let size = size & !15;
    if size == 0 {
        return;
    }
    // Gather the input bytes.
    let mut data = Vec::with_capacity(size as usize);
    let mut a = input;
    while (data.len() as u32) < size {
        let n = il.min(size - data.len() as u32);
        match mem.slice(a, n as usize) {
            Some(s) => data.extend_from_slice(s),
            None => return,
        }
        a = a.wrapping_add(il + ig);
    }
    let mut a = output;
    let mut off = 0u32;
    while off < size {
        let n = ol.min(size - off);
        if let Some(d) = mem.slice_mut(a, n as usize) {
            d.copy_from_slice(&data[off as usize..(off + n) as usize]);
        }
        off += n;
        a = a.wrapping_add(ol + og);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::mem::{FCRAM_BASE, VRAM_BASE};

    #[test]
    fn fills_16_24_32() {
        let mut m = PhysMem::new(false);
        memory_fill(&mut m, VRAM_BASE, VRAM_BASE + 8, 0xAABB, 0);
        assert_eq!(
            &m.vram[..8],
            &[0xBB, 0xAA, 0xBB, 0xAA, 0xBB, 0xAA, 0xBB, 0xAA]
        );
        memory_fill(&mut m, VRAM_BASE, VRAM_BASE + 6, 0x11_2233, 1);
        assert_eq!(&m.vram[..6], &[0x33, 0x22, 0x11, 0x33, 0x22, 0x11]);
        memory_fill(&mut m, VRAM_BASE + 8, VRAM_BASE + 16, 0x0102_0304, 2);
        assert_eq!(&m.vram[8..16], &[4, 3, 2, 1, 4, 3, 2, 1]);
        assert_eq!(m.vram[16], 0, "end exclusive");
    }

    fn put_tiled(m: &mut PhysMem, base: u32, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) {
        for row in 0..h {
            for x in 0..w {
                let i = tiled_index(x, row, w, false);
                let mut b = [0u8; 4];
                ColorFmt::Rgba8.encode(f(x, row), &mut b);
                m.slice_mut(base + i * 4, 4).unwrap().copy_from_slice(&b);
            }
        }
    }

    #[test]
    fn tiled_to_linear_with_conversion_flip_and_downscale() {
        let mut m = PhysMem::new(false);
        let (w, h) = (64u32, 16u32);
        put_tiled(&mut m, VRAM_BASE, w, h, |x, row| {
            [x as u8, row as u8, 0x80, 0xFF]
        });
        // RGBA8 -> RGB8, no flip.
        let t = Transfer {
            input: VRAM_BASE,
            output: FCRAM_BASE,
            in_w: w,
            in_h: h,
            out_w: w,
            out_h: h,
            flags: 1 << 12,
        };
        display_transfer(&mut m, &t);
        let px = |m: &PhysMem, x: u32, y: u32, stride: u32| {
            let o = ((y * stride + x) * 3) as usize;
            [m.fcram[o + 2], m.fcram[o + 1], m.fcram[o]]
        };
        assert_eq!(px(&m, 5, 9, w), [5, 9, 0x80]);
        // Flipped.
        let t2 = Transfer {
            flags: 1 << 12 | 1,
            ..t
        };
        display_transfer(&mut m, &t2);
        assert_eq!(px(&m, 5, 9, w), [5, (h - 1 - 9) as u8, 0x80]);
        // RGB565 output.
        let t3 = Transfer {
            flags: 2 << 12,
            ..t
        };
        display_transfer(&mut m, &t3);
        let v = u16::from_le_bytes([
            m.fcram[(9 * w + 8) as usize * 2],
            m.fcram[(9 * w + 8) as usize * 2 + 1],
        ]);
        assert_eq!(v, (8 >> 3) << 11 | (9 >> 2) << 5 | (0x80 >> 3));
        // 2x2 box downscale: averages.
        let t4 = Transfer {
            flags: 2 << 24,
            ..t
        };
        display_transfer(&mut m, &t4);
        let o = ((3 * 32 + 4) * 4) as usize;
        let c = ColorFmt::Rgba8.decode(&m.fcram[o..o + 4]);
        assert_eq!(c, [(8 + 9) / 2, (6 + 7) / 2, 0x80, 0xFF]);
        // 2x1: only x halves.
        let t5 = Transfer {
            flags: 1 << 24,
            ..t
        };
        display_transfer(&mut m, &t5);
        let o = ((3 * 32 + 4) * 4) as usize;
        assert_eq!(
            ColorFmt::Rgba8.decode(&m.fcram[o..o + 4]),
            [8, 3, 0x80, 0xFF]
        );
    }

    /// MM3D's top screen: a 2x1 downscale whose output width (in input
    /// pixels) crops the input lines; the LCD line is out_w / 2 pixels.
    #[test]
    fn downscale_after_crop_uses_the_output_width() {
        let mut m = PhysMem::new(false);
        let (w, h) = (128u32, 16u32);
        put_tiled(&mut m, VRAM_BASE, w, h, |x, row| {
            [x as u8, row as u8, 0, 0xFF]
        });
        let t = Transfer {
            input: VRAM_BASE,
            output: FCRAM_BASE,
            in_w: w,
            in_h: h,
            out_w: 96,
            out_h: h,
            flags: 1 << 24 | 1 << 12 | 1 << 2,
        };
        display_transfer(&mut m, &t);
        // 48 RGB8 pixels per line: line 1 starts at byte 48 * 3.
        let o = (48 * 3) as usize;
        assert_eq!(&m.fcram[o..o + 3], &[0, 1, 0], "(0, 1): b, g = row, r = x");
        let o = (48 * 3 + 47 * 3) as usize;
        assert_eq!(m.fcram[o + 2], (94 + 95) / 2, "last pixel of line 1");
        assert_eq!(
            m.fcram[(48 * 16 * 3) as usize + 1],
            0,
            "nothing past the 16 lines"
        );
    }

    #[test]
    fn linear_to_tiled_round_trip() {
        let mut m = PhysMem::new(false);
        let (w, h) = (64u32, 16u32);
        put_tiled(&mut m, VRAM_BASE, w, h, |x, row| [x as u8, row as u8, 1, 2]);
        let t = Transfer {
            input: VRAM_BASE,
            output: FCRAM_BASE,
            in_w: w,
            in_h: h,
            out_w: w,
            out_h: h,
            flags: 0,
        };
        display_transfer(&mut m, &t);
        let back = Transfer {
            input: FCRAM_BASE,
            output: VRAM_BASE + 0x10000,
            flags: 2,
            ..t
        };
        display_transfer(&mut m, &back);
        let n = (w * h * 4) as usize;
        assert_eq!(m.vram[..n], m.vram[0x10000..0x10000 + n]);
    }

    #[test]
    fn texture_copy_with_gaps() {
        let mut m = PhysMem::new(false);
        for i in 0..256 {
            m.vram[i] = i as u8;
        }
        // Read 32 bytes, skip 16; write 16, skip 16; 64 bytes total.
        texture_copy(&mut m, VRAM_BASE, FCRAM_BASE, 64, 2 | 1 << 16, 1 | 1 << 16);
        let want: Vec<u8> = (0..32).chain(48..80).collect();
        let got: Vec<u8> = m.fcram[0..16]
            .iter()
            .chain(&m.fcram[32..48])
            .chain(&m.fcram[64..80])
            .chain(&m.fcram[96..112])
            .copied()
            .collect();
        assert_eq!(got, want);
        assert_eq!(m.fcram[16], 0, "gap left untouched");
        // Contiguous.
        texture_copy(&mut m, VRAM_BASE, FCRAM_BASE + 0x1000, 48, 0, 0);
        assert_eq!(&m.fcram[0x1000..0x1030], &m.vram[..48]);
    }
}
