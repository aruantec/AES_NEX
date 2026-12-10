//! SP DMA engine: RDRAM <-> DMEM/IMEM, one active and one pending
//! (double-buffered) transfer.
//!
//! Timing model: a transfer moves one row at a time. A row of `n`
//! bytes completes `ROW_SETUP + n * 23 / 128` RSP cycles after it
//! starts (~5.6 bytes per RSP cycle, i.e. the documented ~3.7 bytes per
//! VR4300 cycle), and its bytes land in the destination when the row
//! completes. While rows remain DMA_BUSY is set; a queued transfer sets
//! DMA_FULL and starts right after the active one ends. The register
//! read-back (current addresses, length counting down to 0xFF8, count
//! reaching 0) follows the row progress.

use crate::n64::mem::Rdram;

const ROW_SETUP: u64 = 8;

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Transfer {
    /// true = SP memory -> RDRAM (WRLEN), false = RDRAM -> SP (RDLEN).
    pub to_rdram: bool,
    /// Bit 12 = IMEM, bits 11..3 = address.
    pub mem_addr: u32,
    pub dram_addr: u32,
    /// Row length field (bytes - 1, low 3 bits forced to 1s).
    pub len: u32,
    /// Remaining rows - 1.
    pub count: u32,
    pub skip: u32,
}

impl Transfer {
    fn row_bytes(&self) -> u32 {
        (self.len | 7) + 1
    }
}

#[derive(Clone, Default, PartialEq)]
pub struct Dma {
    /// Values written to SPADDR / RAMADDR, used by the next length write.
    pub latch_mem: u32,
    pub latch_dram: u32,
    /// What the registers read back: the ongoing or last transfer.
    pub cur: Transfer,
    /// Length field shown on reads (0xFF8 after completion).
    pub cur_len_read: u32,
    pub busy: bool,
    pub pending: Option<Transfer>,
    /// RSP cycle at which the current row completes.
    pub due: u64,
}

impl Dma {
    pub fn full(&self) -> bool {
        self.pending.is_some()
    }

    pub fn read_len(&self) -> u32 {
        (self.cur.skip << 20) | (self.cur.count << 12) | self.cur_len_read
    }

    pub fn write_mem_addr(&mut self, v: u32) {
        self.latch_mem = v & 0x1FF8;
    }

    pub fn write_dram_addr(&mut self, v: u32) {
        self.latch_dram = v & 0x00FF_FFF8;
    }

    /// A write to RDLEN / WRLEN at RSP cycle `now`.
    pub fn write_len(&mut self, v: u32, to_rdram: bool, now: u64) {
        let t = Transfer {
            to_rdram,
            mem_addr: self.latch_mem,
            dram_addr: self.latch_dram,
            len: v & 0xFF8,
            count: (v >> 12) & 0xFF,
            skip: (v >> 20) & 0xFF8,
        };
        if !self.busy {
            self.start(t, now);
        } else if self.pending.is_none() {
            self.pending = Some(t);
        }
    }

    fn start(&mut self, t: Transfer, now: u64) {
        self.cur = t;
        self.cur_len_read = t.len;
        self.busy = true;
        self.due = now + ROW_SETUP + (t.row_bytes() as u64 * 23) / 128;
    }

    /// The RDRAM range of the current transfer and of the queued one
    /// (if any), each with its direction (true: to RDRAM).
    pub fn spans(&self) -> ((u32, u32, bool), Option<(u32, u32, bool)>) {
        let one = |t: &Transfer| {
            let lo = t.dram_addr & 0x00FF_FFF8;
            let n = (t.count as u64 + 1) * (t.row_bytes() as u64 + t.skip as u64);
            (lo, (lo as u64 + n).min(0x0100_0000) as u32, t.to_rdram)
        };
        (one(&self.cur), self.pending.as_ref().map(one))
    }

    /// Cycle of the next completion event (u64::MAX when idle).
    pub fn next_event(&self) -> u64 {
        if self.busy { self.due } else { u64::MAX }
    }

    /// Complete every row due by `now`; true if any row wrote IMEM.
    pub fn advance(
        &mut self,
        now: u64,
        rdram: &mut Rdram,
        dmem: &mut [u8; 4096],
        imem: &mut [u8; 4096],
    ) -> bool {
        let mut wrote_imem = false;
        while self.busy && self.due <= now {
            let at = self.due;
            wrote_imem |= !self.cur.to_rdram && self.cur.mem_addr & 0x1000 != 0;
            self.row(rdram, dmem, imem);
            if self.cur.count == 0 {
                self.cur_len_read = 0xFF8;
                self.busy = false;
                if let Some(next) = self.pending.take() {
                    self.start(next, at);
                }
            } else {
                // The skip only separates rows: none after the last one.
                self.cur.count -= 1;
                self.cur.dram_addr = (self.cur.dram_addr + self.cur.skip) & 0x00FF_FFF8;
                self.due = at + ROW_SETUP + (self.cur.row_bytes() as u64 * 23) / 128;
            }
        }
        wrote_imem
    }

    fn row(&mut self, rdram: &mut Rdram, dmem: &mut [u8; 4096], imem: &mut [u8; 4096]) {
        let t = &mut self.cur;
        let bank = t.mem_addr & 0x1000;
        let mem = if bank != 0 { imem } else { dmem };
        let n = t.row_bytes();
        let size = rdram.mem.len() as u32;
        let mut sp = t.mem_addr & 0xFF8;
        let mut dram = t.dram_addr & 0x00FF_FFF8;
        if t.to_rdram && dram < size {
            // Only this row's bytes: the recompiler re-checks what is logged.
            rdram.dma_wrote(dram, n.min(size - dram));
        }
        if sp + n <= 0x1000 && dram as u64 + n as u64 <= size as u64 {
            // No wrap on either side: one copy.
            let (s, d, k) = (sp as usize, dram as usize, n as usize);
            if t.to_rdram {
                rdram.mem[d..d + k].copy_from_slice(&mem[s..s + k]);
            } else {
                mem[s..s + k].copy_from_slice(&rdram.mem[d..d + k]);
            }
            t.mem_addr = bank | ((sp + n) & 0xFF8);
            t.dram_addr = (dram + n) & 0x00FF_FFF8;
            return;
        }
        for _ in 0..n / 8 {
            for k in 0..8u32 {
                let s = (sp + k) as usize;
                let d = dram + k;
                if t.to_rdram {
                    if d < size {
                        rdram.mem[d as usize] = mem[s];
                    }
                } else {
                    mem[s] = if d < size { rdram.mem[d as usize] } else { 0 };
                }
            }
            sp = (sp + 8) & 0xFF8;
            dram = (dram + 8) & 0x00FF_FFF8;
        }
        t.mem_addr = bank | sp;
        t.dram_addr = dram;
    }
}
