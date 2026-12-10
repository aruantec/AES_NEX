//! State shared by the RCP's units: RDRAM and the MI interrupt lines.

/// RDRAM: 8 MiB (Expansion Pak fitted), big-endian byte order. RDRAM
/// bytes are 9 bits wide; the RDP uses the extra bits of 16-bit pixels
/// (coverage) and Z values, kept here as two bits per halfword.
pub struct Rdram {
    pub mem: Vec<u8>,
    /// `hidden[a / 2]` = the two hidden bits of the halfword at `a`.
    pub hidden: Vec<u8>,
    /// RAM ranges (start, length) written by DMA since the CPU last
    /// asked (its recompiled code there is stale).
    pub dma_log: Vec<(u32, u32)>,
    /// 4 KiB pages written when the log is full.
    pub dma_pages: [u64; RDRAM_SIZE / 4096 / 64],
}

pub const RDRAM_SIZE: usize = 8 << 20;

impl Rdram {
    pub fn new() -> Self {
        Rdram {
            mem: vec![0; RDRAM_SIZE],
            hidden: vec![0; RDRAM_SIZE / 2],
            dma_log: Vec::new(),
            dma_pages: [0; RDRAM_SIZE / 4096 / 64],
        }
    }

    /// A unit other than the CPU writes `len` bytes at `addr`.
    #[inline]
    pub fn dma_wrote(&mut self, addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        let addr = addr % RDRAM_SIZE as u32;
        let end = (addr + len).min(RDRAM_SIZE as u32);
        // Repeats and continuations of recent transfers merge.
        for r in self.dma_log.iter_mut().rev().take(4) {
            if addr <= r.0 + r.1 && r.0 <= end {
                let lo = r.0.min(addr);
                r.1 = (r.0 + r.1).max(end) - lo;
                r.0 = lo;
                return;
            }
        }
        if self.dma_log.len() >= 64 {
            for p in (addr >> 12)..=((end - 1) >> 12) {
                self.dma_pages[p as usize / 64] |= 1 << (p % 64);
            }
            return;
        }        self.dma_log.push((addr, end - addr));
    }

    /// Hand over (and forget) the written ranges.
    pub fn take_dma_writes(&mut self, out: &mut Vec<(u32, u32)>) {
        out.append(&mut self.dma_log);
        for (i, w) in self.dma_pages.iter_mut().enumerate() {
            let mut b = std::mem::take(w);
            while b != 0 {
                let p = i as u32 * 64 + b.trailing_zeros();
                b &= b - 1;
                out.push((p << 12, 4096));
            }
        }
    }
}

impl Default for Rdram {
    fn default() -> Self {
        Self::new()
    }
}

/// MI_INTR bits (MI_INTR_REG / MI_INTR_MASK_REG).
pub mod intr {
    pub const SP: u32 = 1 << 0;
    pub const SI: u32 = 1 << 1;
    pub const AI: u32 = 1 << 2;
    pub const VI: u32 = 1 << 3;
    pub const PI: u32 = 1 << 4;
    pub const DP: u32 = 1 << 5;
}
