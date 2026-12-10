//! Poll loops: microcode waiting for its own DMA spins on an SP status
//! register (`mfc0 rt, SP_DMA_BUSY; bnez rt, loop; nop`). When the loop
//! head comes round again after exactly one pass, within the same run
//! window, with every register, the cycle model's state and the SP/DMA
//! state unchanged, the next passes repeat it exactly — nothing they read
//! can change before the next DMA event (the CPU runs only between run
//! windows). Those passes are then accounted at once: the clock, the
//! model's times and the instruction count move on, nothing else does.

use super::Rsp;
use super::dma::Dma;
use super::timing::{self, Lead, Timing};

/// The model's state that can still affect later instructions.
#[derive(Clone, PartialEq)]
struct Pipeline {
    gready: [u64; 64],
    vready: [u64; 64],
    mem_load: u64,
    prev: Lead,
    can_lead: bool,
    after_delay: bool,
}

fn pipeline(t: &Timing) -> Pipeline {
    Pipeline {
        gready: t.gready.map(|r| r.saturating_sub(t.last)),
        vready: t.vready.map(|r| r.saturating_sub(t.last)),
        mem_load: t.last.wrapping_sub(t.last_mem_load).min(3),
        prev: t.prev,
        can_lead: t.prev_can_lead,
        after_delay: t.after_delay,
    }
}

/// The loop head visited last.
pub struct Spin {
    pc: u32,
    run: u64,
    now: u64,
    last: u64,
    retired: u64,
    /// Instructions per pass (0 = `pc` heads no poll loop).
    len: u32,
    gpr: [u32; 32],
    status: u32,
    dma: Dma,
    pipe: Pipeline,
}

impl Default for Spin {
    fn default() -> Self {
        Spin {
            pc: u32::MAX,
            run: 0,
            now: 0,
            last: 0,
            retired: 0,
            len: 0,
            gpr: [0; 32],
            status: 0,
            dma: Dma::default(),
            pipe: pipeline(&Timing::default()),
        }
    }
}

fn word(imem: &[u8; 4096], a: u32) -> u32 {
    let a = (a & 0xFFC) as usize;
    u32::from_be_bytes(imem[a..a + 4].try_into().unwrap())
}

/// Instructions that only read DMEM / SP status and write scalar
/// registers.
fn quiet(w: u32) -> bool {
    let rs = (w >> 21) & 31;
    match w >> 26 {
        0 => matches!(
            w & 63,
            0x00 | 0x02 | 0x03 | 0x04 | 0x06 | 0x07 | 0x20..=0x27 | 0x2A | 0x2B
        ),
        8..=15 => true,
        // MFC0 of SP_STATUS, SP_DMA_FULL, SP_DMA_BUSY (no side effects).
        16 => rs == 0 && matches!((w >> 11) & 15, 4..=6),
        32 | 33 | 35..=37 | 39 => true,
        _ => false,
    }
}

/// Length of the poll loop starting at `pc`: quiet instructions up to a
/// conditional branch back to `pc` and its (quiet) delay slot.
pub fn loop_len(imem: &[u8; 4096], pc: u32) -> u32 {
    for k in 0..12u32 {
        let a = (pc + 4 * k) & 0xFFC;
        let w = word(imem, a);
        if timing::decode(w).flags & timing::BRANCH != 0 {
            let op = w >> 26;
            let rt = (w >> 16) & 31;
            let conditional = (4..=7).contains(&op) || (op == 1 && rt & 0x0E == 0);
            let target = a
                .wrapping_add(4)
                .wrapping_add((w as u16 as i16 as i32 as u32) << 2)
                & 0xFFC;
            if !conditional || target != pc || !quiet(word(imem, a + 4)) {
                return 0;
            }
            return k + 2;
        }
        if !quiet(w) {
            return 0;
        }
    }
    0
}

impl Rsp {
    /// At the head `pc` of a block ending in an SP status read: skip
    /// whole passes of a poll loop that provably repeat (see the module
    /// notes), stopping a pass short of `end` and of the next DMA event.
    pub(super) fn spin(&mut self, end: u64) {
        let s = &self.spin;
        let t = &self.timing;
        if s.len != 0
            && s.pc == self.pc
            && s.run == self.runs
            && self.retired - s.retired == s.len as u64
            && self.now > s.now
            && self.now - s.now == t.last.wrapping_sub(s.last)
            && s.gpr == self.gpr
            && s.status == self.status
            && s.dma == self.dma
            && s.pipe == pipeline(t)
        {
            // Pass j (0 = the next) starts at now + j*d; all of it lies
            // before now + (j+1)*d, which must not pass `end` and must
            // come before the next DMA event (its status read).
            let d = self.now - s.now;
            let mut k = (end - self.now) / d;
            let ev = self.dma.next_event();
            if ev != u64::MAX {
                k = k.min((ev - 1).saturating_sub(self.now) / d);
            }
            let k = k.saturating_sub(1);
            if k > 0 {
                let shift = k * d;
                let t = &mut self.timing;
                for r in t.gready.iter_mut().chain(t.vready.iter_mut()) {
                    if *r > t.last {
                        *r += shift;
                    }
                }
                if t.last.wrapping_sub(t.last_mem_load) < 4 {
                    t.last_mem_load = t.last_mem_load.wrapping_add(shift);
                }
                t.last += shift;
                self.now += shift;
                self.retired += k * s.len as u64;
                self.skipped += k * s.len as u64;
            }
        }
        let len = if self.spin.pc == self.pc && self.spin.run == self.runs {
            self.spin.len
        } else {
            loop_len(&self.imem, self.pc)
        };
        *self.spin = Spin {
            pc: self.pc,
            run: self.runs,
            now: self.now,
            last: self.timing.last,
            retired: self.retired,
            len,
            gpr: self.gpr,
            status: self.status,
            dma: self.dma.clone(),
            pipe: pipeline(&self.timing),
        };
    }
}
