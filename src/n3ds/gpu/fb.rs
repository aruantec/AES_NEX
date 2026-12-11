//! Pixel formats, the tiled (8x8 Morton) layout and raw memory access
//! for the drawing threads.

use crate::n3ds::mem::{AXI_BASE, DSP_BASE, FCRAM_BASE, PhysMem, VRAM_BASE};

/// Raw pointers to the physical memory regions. The drawing threads
/// write disjoint framebuffer rows through it while reading textures,
/// so no Rust references to the memory may be alive during a batch.
#[derive(Clone, Copy)]
pub struct MemRaw {
    regions: [(u32, *mut u8, usize); 4],
}

// SAFETY: the pointers stay valid as long as the `PhysMem` they came
// from (its buffers never move); users keep writes disjoint.
unsafe impl Send for MemRaw {}
unsafe impl Sync for MemRaw {}

impl MemRaw {
    pub fn new(mem: &mut PhysMem) -> MemRaw {
        MemRaw {
            regions: [
                (FCRAM_BASE, mem.fcram.as_mut_ptr(), mem.fcram.len()),
                (VRAM_BASE, mem.vram.as_mut_ptr(), mem.vram.len()),
                (AXI_BASE, mem.axi.as_mut_ptr(), mem.axi.len()),
                (DSP_BASE, mem.dsp.as_mut_ptr(), mem.dsp.len()),
            ],
        }
    }

    /// Host pointer to `len` bytes at `paddr`, None if the range leaves
    /// its region.
    pub fn ptr(&self, paddr: u32, len: usize) -> Option<*mut u8> {
        for &(base, p, size) in &self.regions {
            if let Some(o) = (paddr as usize).checked_sub(base as usize) {
                if o < size {
                    return if o + len <= size {
                        Some(unsafe { p.add(o) })
                    } else {
                        None
                    };
                }
            }
        }
        None
    }

    /// `len` bytes at `paddr` as a slice.
    ///
    /// # Safety
    /// The slice must not outlive the memory nor be held while anything
    /// writes the same bytes.
    pub unsafe fn slice<'a>(&self, paddr: u32, len: usize) -> Option<&'a [u8]> {
        self.ptr(paddr, len)
            .map(|p| unsafe { std::slice::from_raw_parts(p, len) })
    }
}

/// Offset (in pixels) of `(x, y)` inside an 8x8 tile, Z-order with x in
/// the even bits.
#[inline(always)]
pub fn morton8(x: u32, y: u32) -> u32 {
    (x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2 | (x & 4) << 2 | (y & 4) << 3
}

/// Pixel index of `(x, row)` in a tiled image `width` pixels wide, `row`
/// counted in memory order (the first stored row is row 0). `block32`
/// groups 4x4 tiles into 32x32 blocks (tiles in Z-order inside).
#[inline(always)]
pub fn tiled_index(x: u32, row: u32, width: u32, block32: bool) -> u32 {
    if block32 {
        let block = (row / 32) * (width / 32) + x / 32;
        let tile = morton8((x / 8) & 3, (row / 8) & 3);
        block * 1024 + tile * 64 + morton8(x & 7, row & 7)
    } else {
        ((row / 8) * (width / 8) + x / 8) * 64 + morton8(x & 7, row & 7)
    }
}

#[inline(always)]
fn x5(v: u32) -> u8 {
    ((v << 3) | (v >> 2)) as u8
}
#[inline(always)]
fn x6(v: u32) -> u8 {
    ((v << 2) | (v >> 4)) as u8
}
#[inline(always)]
fn x4(v: u32) -> u8 {
    (v * 17) as u8
}

/// Colour formats of render targets, display transfers and the LCD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorFmt {
    Rgba8,
    Rgb8,
    Rgb565,
    Rgb5a1,
    Rgba4,
}

impl ColorFmt {
    /// External (LCD / transfer engine) numbering.
    pub fn from_external(v: u32) -> ColorFmt {
        match v & 7 {
            0 => ColorFmt::Rgba8,
            1 => ColorFmt::Rgb8,
            2 => ColorFmt::Rgb565,
            3 => ColorFmt::Rgb5a1,
            4 => ColorFmt::Rgba4,
            // 5-7 behave like RGBA8 (pixel doubled on the LCD).
            _ => ColorFmt::Rgba8,
        }
    }

    /// GPUREG_COLORBUFFER_FORMAT numbering (bits 16-18).
    pub fn from_internal(v: u32) -> ColorFmt {
        match v & 7 {
            0 => ColorFmt::Rgba8,
            1 => ColorFmt::Rgb8,
            2 => ColorFmt::Rgb5a1,
            3 => ColorFmt::Rgb565,
            4 => ColorFmt::Rgba4,
            _ => ColorFmt::Rgba8,
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            ColorFmt::Rgba8 => 4,
            ColorFmt::Rgb8 => 3,
            _ => 2,
        }
    }

    /// Reads one pixel as RGBA (components laid out in reverse byte
    /// order: 16-bit pixels are little-endian words).
    #[inline(always)]
    pub fn decode(self, p: &[u8]) -> [u8; 4] {
        match self {
            ColorFmt::Rgba8 => [p[3], p[2], p[1], p[0]],
            ColorFmt::Rgb8 => [p[2], p[1], p[0], 255],
            _ => {
                let v = u16::from_le_bytes([p[0], p[1]]) as u32;
                match self {
                    ColorFmt::Rgb565 => [x5(v >> 11), x6((v >> 5) & 63), x5(v & 31), 255],
                    ColorFmt::Rgb5a1 => [
                        x5(v >> 11),
                        x5((v >> 6) & 31),
                        x5((v >> 1) & 31),
                        if v & 1 != 0 { 255 } else { 0 },
                    ],
                    _ => [
                        x4(v >> 12),
                        x4((v >> 8) & 15),
                        x4((v >> 4) & 15),
                        x4(v & 15),
                    ],
                }
            }
        }
    }

    #[inline(always)]
    pub fn encode(self, c: [u8; 4], p: &mut [u8]) {
        let [r, g, b, a] = c.map(|v| v as u32);
        match self {
            ColorFmt::Rgba8 => p[..4].copy_from_slice(&[a as u8, b as u8, g as u8, r as u8]),
            ColorFmt::Rgb8 => p[..3].copy_from_slice(&[b as u8, g as u8, r as u8]),
            _ => {
                let v = match self {
                    ColorFmt::Rgb565 => (r >> 3) << 11 | (g >> 2) << 5 | b >> 3,
                    ColorFmt::Rgb5a1 => (r >> 3) << 11 | (g >> 3) << 6 | (b >> 3) << 1 | a >> 7,
                    _ => (r >> 4) << 12 | (g >> 4) << 8 | (b >> 4) << 4 | a >> 4,
                };
                p[..2].copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
    }
}

/// Depth buffer formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthFmt {
    D16,
    D24,
    D24S8,
}

impl DepthFmt {
    pub fn from_reg(v: u32) -> DepthFmt {
        match v & 3 {
            0 | 1 => DepthFmt::D16,
            2 => DepthFmt::D24,
            _ => DepthFmt::D24S8,
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            DepthFmt::D16 => 2,
            DepthFmt::D24 => 3,
            DepthFmt::D24S8 => 4,
        }
    }

    /// Largest depth value.
    pub fn max(self) -> u32 {
        if self == DepthFmt::D16 {
            0xFFFF
        } else {
            0xFF_FFFF
        }
    }

    /// (depth, stencil).
    #[inline(always)]
    pub fn read(self, p: &[u8]) -> (u32, u8) {
        match self {
            DepthFmt::D16 => (u16::from_le_bytes([p[0], p[1]]) as u32, 0),
            DepthFmt::D24 => (p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16, 0),
            DepthFmt::D24S8 => (p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16, p[3]),
        }
    }

    #[inline(always)]
    pub fn write_depth(self, p: &mut [u8], d: u32) {
        match self {
            DepthFmt::D16 => p[..2].copy_from_slice(&(d as u16).to_le_bytes()),
            _ => p[..3].copy_from_slice(&d.to_le_bytes()[..3]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_tile_layout() {
        assert_eq!(morton8(0, 0), 0);
        assert_eq!(morton8(1, 0), 1);
        assert_eq!(morton8(0, 1), 2);
        assert_eq!(morton8(1, 1), 3);
        assert_eq!(morton8(2, 0), 4);
        assert_eq!(morton8(7, 7), 63);
        // Every pixel of a tile gets a distinct slot.
        let mut seen = [false; 64];
        for y in 0..8 {
            for x in 0..8 {
                seen[morton8(x, y) as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
        // Tiles go left to right, then the next row of tiles.
        assert_eq!(tiled_index(8, 0, 32, false), 64);
        assert_eq!(tiled_index(0, 8, 32, false), 4 * 64);
        assert_eq!(tiled_index(9, 9, 32, false), 5 * 64 + 3);
        // 32x32 blocks: 16 tiles per block.
        assert_eq!(tiled_index(32, 0, 64, true), 1024);
        assert_eq!(tiled_index(8, 0, 64, true), 64);
        assert_eq!(tiled_index(0, 8, 64, true), 128);
    }

    #[test]
    fn color_formats_round_trip() {
        let c = [0xFF, 0x41, 0x08, 0xFF];
        for f in [ColorFmt::Rgba8, ColorFmt::Rgb8, ColorFmt::Rgb565] {
            let mut p = [0u8; 4];
            f.encode(c, &mut p);
            assert_eq!(f.decode(&p), c, "{f:?}");
        }
        let mut p = [0u8; 4];
        ColorFmt::Rgba8.encode([1, 2, 3, 4], &mut p);
        assert_eq!(p, [4, 3, 2, 1], "RGBA8 is stored A B G R");
        ColorFmt::Rgb565.encode([255, 0, 0, 255], &mut p);
        assert_eq!(u16::from_le_bytes([p[0], p[1]]), 0xF800);
        ColorFmt::Rgb5a1.encode([0, 0, 255, 255], &mut p);
        assert_eq!(u16::from_le_bytes([p[0], p[1]]), 0x003F);
        assert_eq!(ColorFmt::Rgb5a1.decode(&p), [0, 0, 255, 255]);
        ColorFmt::Rgba4.encode([0x11, 0x22, 0x33, 0x44], &mut p);
        assert_eq!(u16::from_le_bytes([p[0], p[1]]), 0x1234);
        assert_eq!(ColorFmt::Rgba4.decode(&p), [0x11, 0x22, 0x33, 0x44]);
        assert_eq!(ColorFmt::from_external(2), ColorFmt::Rgb565);
        assert_eq!(ColorFmt::from_internal(2), ColorFmt::Rgb5a1);
    }

    #[test]
    fn depth_formats() {
        let mut p = [0u8; 4];
        DepthFmt::D24S8.write_depth(&mut p, 0x123456);
        p[3] = 0x78;
        assert_eq!(DepthFmt::D24S8.read(&p), (0x123456, 0x78));
        DepthFmt::D16.write_depth(&mut p, 0xBEEF);
        assert_eq!(DepthFmt::D16.read(&p).0, 0xBEEF);
    }
}
