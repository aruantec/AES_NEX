//! The hand-off from the GSP service to the GPU.
//!
//! `gsp::Gpu` decodes the application's GX command queue and register
//! writes and calls a [`GxBackend`] with PHYSICAL addresses (already
//! translated from the application's virtual addresses: linear heap,
//! VRAM). Every operation receives the whole `PhysMem`, so a backend can
//! read command lists / textures and write render targets in FCRAM and
//! VRAM directly. The GSP signals the matching interrupt (P3D, PSC0/1,
//! PPF, DMA) when a call returns — a backend that works asynchronously
//! must finish (or at least make the results visible) before the next
//! call that reads the same memory.
//!
//! Register offsets are relative to the GPU's I/O block as `gsp::Gpu`
//! WriteHWRegs addresses it: offset 0 = physical 0x10400000 (process
//! address 0x1EB00000); e.g. the top screen's LCD framebuffer setup is at
//! 0x400468.
//!
//! [`RecordingGx`] does no drawing: it records what was submitted (and
//! performs memory fills, DMA and plain copies so memory contents stay
//! plausible), which is enough to measure how far a game gets.

use crate::n3ds::mem::PhysMem;

/// One MemoryFill buffer (GX command 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub start: u32,
    pub end: u32,
    pub value: u32,
    /// Control halfword: bit 0 start, bit 1 finished, bits 8/9 = fill
    /// width (0 = 16-bit, 1 = 24-bit, 2 = 32-bit).
    pub control: u16,
}

/// DisplayTransfer (GX command 3) parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    pub src: u32,
    pub dst: u32,
    /// Input dimensions: width | height << 16.
    pub in_dim: u32,
    /// Output dimensions: width | height << 16.
    pub out_dim: u32,
    pub flags: u32,
}

/// TextureCopy (GX command 4) parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexCopy {
    pub src: u32,
    pub dst: u32,
    pub size: u32,
    /// Input line width | gap << 16 (in 16-byte units).
    pub in_line: u32,
    pub out_line: u32,
    pub flags: u32,
}

/// Which LCD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Top,
    Bottom,
}

/// A framebuffer configuration made current (GSP framebuffer info /
/// SetBufferSwap), addresses physical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBuffer {
    pub active: u32,
    pub left: u32,
    pub right: u32,
    pub stride: u32,
    pub format: u32,
    pub select: u32,
}

/// The GPU as seen by the GSP service.
pub trait GxBackend {
    /// Execute a PICA200 command list (GX command 1).
    fn process_command_list(&mut self, mem: &mut PhysMem, paddr: u32, size: u32);
    /// Fill one or two buffers (GX command 2). `None` = buffer unused.
    fn memory_fill(&mut self, mem: &mut PhysMem, fills: [Option<Fill>; 2]);
    /// Copy/convert a rendered image (GX command 3).
    fn display_transfer(&mut self, mem: &mut PhysMem, t: &Transfer);
    /// Raw line copy (GX command 4, also DisplayTransfer flag bit 3).
    fn texture_copy(&mut self, mem: &mut PhysMem, t: &TexCopy);
    /// RequestDma (GX command 0).
    fn dma(&mut self, mem: &mut PhysMem, src: u32, dst: u32, size: u32) {
        copy_phys(mem, src, dst, size);
    }
    /// Cache maintenance: memory written by the CPU in this range must be
    /// visible to the GPU from now on.
    fn flush(&mut self, _mem: &mut PhysMem, _paddr: u32, _size: u32) {}
    /// Write a GPU / LCD register (offset relative to 0x10400000).
    fn write_reg(&mut self, mem: &mut PhysMem, offset: u32, value: u32);
    fn read_reg(&mut self, offset: u32) -> u32;
    /// A framebuffer became current for a screen (at V-blank).
    fn present(&mut self, _mem: &mut PhysMem, _screen: Screen, _fb: &FrameBuffer) {}
    /// Top-screen V-blank (once per frame).
    fn vblank(&mut self, _mem: &mut PhysMem) {}
}

/// Copy `size` bytes between physical addresses (clipped to the regions).
pub fn copy_phys(mem: &mut PhysMem, src: u32, dst: u32, size: u32) {
    if let Some(s) = mem.slice(src, size as usize).map(|s| s.to_vec()) {
        if let Some(d) = mem.slice_mut(dst, size as usize) {
            d.copy_from_slice(&s);
        }
    }
}

/// Something the application submitted, as recorded by `RecordingGx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GxEvent {
    CommandList { paddr: u32, size: u32 },
    MemoryFill([Option<Fill>; 2]),
    DisplayTransfer(Transfer),
    TextureCopy(TexCopy),
    Dma { src: u32, dst: u32, size: u32 },
    Present(Screen, FrameBuffer),
}

/// A backend that records submissions (last `keep` events, plus counts)
/// and keeps the register file. Memory fills, DMA and texture copies are
/// carried out; command lists and display transfers are only recorded.
pub struct RecordingGx {
    pub events: std::collections::VecDeque<GxEvent>,
    pub keep: usize,
    pub command_lists: u64,
    pub command_list_bytes: u64,
    pub fills: u64,
    pub transfers: u64,
    pub copies: u64,
    pub dmas: u64,
    pub presents: u64,
    pub vblanks: u64,
    regs: std::collections::HashMap<u32, u32>,
}

impl Default for RecordingGx {
    fn default() -> Self {
        RecordingGx {
            events: Default::default(),
            keep: 256,
            command_lists: 0,
            command_list_bytes: 0,
            fills: 0,
            transfers: 0,
            copies: 0,
            dmas: 0,
            presents: 0,
            vblanks: 0,
            regs: Default::default(),
        }
    }
}

impl RecordingGx {
    fn record(&mut self, e: GxEvent) {
        if self.events.len() == self.keep {
            self.events.pop_front();
        }
        self.events.push_back(e);
    }
}

impl GxBackend for RecordingGx {
    fn process_command_list(&mut self, _mem: &mut PhysMem, paddr: u32, size: u32) {
        self.command_lists += 1;
        self.command_list_bytes += size as u64;
        self.record(GxEvent::CommandList { paddr, size });
    }

    fn memory_fill(&mut self, mem: &mut PhysMem, fills: [Option<Fill>; 2]) {
        self.fills += 1;
        for f in fills.iter().flatten() {
            let width = match (f.control >> 8) & 3 {
                0 => 2,
                1 => 3,
                _ => 4,
            };
            let len = f.end.saturating_sub(f.start) as usize;
            if let Some(d) = mem.slice_mut(f.start, len) {
                let bytes = f.value.to_le_bytes();
                for (i, b) in d.iter_mut().enumerate() {
                    *b = bytes[i % width];
                }
            }
        }
        self.record(GxEvent::MemoryFill(fills));
    }

    fn display_transfer(&mut self, _mem: &mut PhysMem, t: &Transfer) {
        self.transfers += 1;
        self.record(GxEvent::DisplayTransfer(*t));
    }

    fn texture_copy(&mut self, mem: &mut PhysMem, t: &TexCopy) {
        self.copies += 1;
        let (iw, ig) = ((t.in_line & 0xFFFF) * 16, (t.in_line >> 16) * 16);
        let (ow, og) = ((t.out_line & 0xFFFF) * 16, (t.out_line >> 16) * 16);
        if iw != 0 && ow != 0 {
            let mut left = t.size;
            let (mut s, mut d) = (t.src, t.dst);
            let (mut sl, mut dl) = (iw, ow);
            while left > 0 {
                let n = sl.min(dl).min(left);
                copy_phys(mem, s, d, n);
                s += n;
                d += n;
                left -= n;
                sl -= n;
                dl -= n;
                if sl == 0 {
                    s += ig;
                    sl = iw;
                }
                if dl == 0 {
                    d += og;
                    dl = ow;
                }
            }
        }
        self.record(GxEvent::TextureCopy(*t));
    }

    fn dma(&mut self, mem: &mut PhysMem, src: u32, dst: u32, size: u32) {
        self.dmas += 1;
        copy_phys(mem, src, dst, size);
        self.record(GxEvent::Dma { src, dst, size });
    }

    fn write_reg(&mut self, _mem: &mut PhysMem, offset: u32, value: u32) {
        self.regs.insert(offset, value);
    }

    fn read_reg(&mut self, offset: u32) -> u32 {
        self.regs.get(&offset).copied().unwrap_or(0)
    }

    fn present(&mut self, _mem: &mut PhysMem, screen: Screen, fb: &FrameBuffer) {
        self.presents += 1;
        self.record(GxEvent::Present(screen, *fb));
    }

    fn vblank(&mut self, _mem: &mut PhysMem) {
        self.vblanks += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::mem::VRAM_BASE;

    #[test]
    fn recording_backend_fills_and_copies() {
        let mut m = PhysMem::new(false);
        let mut g = RecordingGx::default();
        g.memory_fill(
            &mut m,
            [
                Some(Fill {
                    start: VRAM_BASE,
                    end: VRAM_BASE + 8,
                    value: 0x1122_3344,
                    control: 0x201,
                }),
                None,
            ],
        );
        assert_eq!(m.read32(VRAM_BASE + 4), 0x1122_3344);
        // Two 16-byte lines with a 16-byte gap in the source.
        for i in 0..64u32 {
            m.write8(VRAM_BASE + 0x100 + i, i as u8);
        }
        g.texture_copy(
            &mut m,
            &TexCopy {
                src: VRAM_BASE + 0x100,
                dst: VRAM_BASE + 0x200,
                size: 32,
                in_line: 1 | 1 << 16,
                out_line: 2,
                flags: 8,
            },
        );
        assert_eq!(
            m.read8(VRAM_BASE + 0x200 + 16),
            32,
            "second line skips the gap"
        );
        assert_eq!(g.copies, 1);
        assert_eq!(g.events.len(), 2);
    }
}
