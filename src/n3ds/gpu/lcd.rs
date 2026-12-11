//! LCD scan-out from the framebuffer setup registers (PDC0 top at
//! 0x10400400, PDC1 bottom at 0x10400500).
//!
//! LCD framebuffers are stored rotated: each stored row is one screen
//! column of 240 pixels, the first pixel of a row is the BOTTOM of the
//! screen and the first row the LEFT column.

use super::fb::ColorFmt;
use crate::n3ds::mem::PhysMem;

pub const TOP_W: usize = 400;
pub const BOTTOM_W: usize = 320;
pub const SCREEN_H: usize = 240;

/// The framebuffer registers of one screen (word index = offset / 4).
#[derive(Clone, Copy, Debug)]
pub struct Pdc<'a>(pub &'a [u32]);

impl Pdc<'_> {
    pub fn format(&self) -> u32 {
        self.0[0x70 / 4]
    }
    pub fn select(&self) -> usize {
        (self.0[0x78 / 4] & 1) as usize
    }
    pub fn stride(&self) -> u32 {
        self.0[0x90 / 4]
    }
    /// Left (A) or right (B) eye address of the selected buffer.
    pub fn addr(&self, right: bool) -> u32 {
        let s = self.select();
        match (right, s) {
            (false, 0) => self.0[0x68 / 4],
            (false, _) => self.0[0x6C / 4],
            (true, 0) => self.0[0x94 / 4],
            (true, _) => self.0[0x98 / 4],
        }
    }

    /// Draws the screen (`width` columns x 240 rows, display
    /// orientation) into `out` as RGBA (red in the low byte, alpha 255).
    pub fn render(&self, mem: &PhysMem, width: usize, right: bool, out: &mut [u32]) {
        let fmt = ColorFmt::from_external(self.format());
        let bpp = fmt.bytes();
        let addr = self.addr(right);
        let mut stride = self.stride() as usize;
        if stride == 0 {
            stride = SCREEN_H * bpp;
        }
        out[..width * SCREEN_H].fill(0xFF00_0000);
        for x in 0..width {
            let Some(col) = mem.slice(addr.wrapping_add((x * stride) as u32), SCREEN_H * bpp)
            else {
                continue;
            };
            for i in 0..SCREEN_H {
                let c = fmt.decode(&col[i * bpp..]);
                let y = SCREEN_H - 1 - i;
                out[y * width + x] = u32::from_le_bytes([c[0], c[1], c[2], 255]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::mem::FCRAM_BASE;

    #[test]
    fn rotated_columns_to_display_orientation() {
        let mut m = PhysMem::new(false);
        let mut regs = [0u32; 64];
        regs[0x68 / 4] = FCRAM_BASE;
        regs[0x70 / 4] = 1; // RGB8
        regs[0x90 / 4] = 240 * 3;
        // Stored row 2 (screen column 2), first pixel (screen bottom).
        let o = 2 * 240 * 3;
        m.fcram[o..o + 3].copy_from_slice(&[0x30, 0x20, 0x10]);
        // Stored row 0, last pixel (screen top-left corner).
        let o = 239 * 3;
        m.fcram[o..o + 3].copy_from_slice(&[0, 0, 0xFF]);
        let mut out = vec![0u32; TOP_W * SCREEN_H];
        Pdc(&regs).render(&m, TOP_W, false, &mut out);
        assert_eq!(out[239 * TOP_W + 2], 0xFF30_2010);
        assert_eq!(out[0], 0xFF00_00FF, "top-left = red");
        // The second buffer is picked by the select bit.
        regs[0x6C / 4] = FCRAM_BASE + 0x10_0000;
        regs[0x78 / 4] = 1;
        Pdc(&regs).render(&m, TOP_W, false, &mut out);
        assert_eq!(out[0], 0xFF00_0000);
    }
}
