//! COP0 register file: read values and write masks.

use crate::{Vr4300, reg, status};

/// Status bits software can write (TS and the reserved bits 23/19 are
/// read-only).
const STATUS_MASK: u32 = 0xFF57_FFFF;
/// Config: EP, BE, CU and K0 are writable; the rest is wired.
const CONFIG_MASK: u32 = 0x0F00_800F;
const ENTRYHI_MASK: u64 = 0xC000_00FF_FFFF_E0FF;
const ENTRYLO_MASK: u64 = 0x3FFF_FFFF;
const PAGEMASK_MASK: u32 = 0x01FF_E000;
const CONTEXT_MASK: u64 = 0xFFFF_FFFF_FF80_0000;
const XCONTEXT_MASK: u64 = 0xFFFF_FFFE_0000_0000;
/// Processor revision: implementation 0x0B, revision 0x22.
pub const PRID: u32 = 0x0000_0B22;

#[inline]
fn sx(v: u32) -> u64 {
    v as i32 as i64 as u64
}

impl Vr4300 {
    /// Read COP0 register `n` as DMFC0 sees it (32-bit registers come
    /// back sign-extended).
    pub fn cop0_read(&self, n: u32) -> u64 {
        match n & 31 {
            reg::INDEX => sx(self.index),
            reg::RANDOM => sx(self.random()),
            reg::ENTRYLO0 => self.entrylo0,
            reg::ENTRYLO1 => self.entrylo1,
            reg::CONTEXT => self.context,
            reg::PAGEMASK => sx(self.pagemask),
            reg::WIRED => sx(self.wired),
            reg::BADVADDR => self.badvaddr,
            reg::COUNT => sx(self.count()),
            reg::ENTRYHI => self.entryhi,
            reg::COMPARE => sx(self.compare),
            reg::STATUS => sx(self.status),
            reg::CAUSE => sx((self.cause & !0xFF00) | (self.ip_bits() << 8)),
            reg::EPC => self.epc,
            reg::PRID => sx(PRID),
            reg::CONFIG => sx(self.config),
            reg::LLADDR => sx(self.lladdr),
            reg::WATCHLO => sx(self.watchlo),
            reg::WATCHHI => sx(self.watchhi),
            reg::XCONTEXT => self.xcontext,
            reg::PARITY => sx(self.parity),
            reg::CACHEERR => 0,
            reg::TAGLO => sx(self.taglo),
            reg::TAGHI => 0,
            reg::ERROREPC => self.errorepc,
            // 7, 21-25, 31: no register; the internal bus still holds
            // the last value moved to COP0.
            _ => self.latch,
        }
    }

    /// Write COP0 register `n` (DMTC0 semantics; MTC0 passes the
    /// sign-extended 32-bit value).
    pub fn cop0_write(&mut self, n: u32, v: u64) {
        self.latch = v;
        let w = v as u32;
        match n & 31 {
            reg::INDEX => self.index = (self.index & 0x8000_0000) | (w & 0x3F),
            reg::ENTRYLO0 => self.entrylo0 = v & ENTRYLO_MASK,
            reg::ENTRYLO1 => self.entrylo1 = v & ENTRYLO_MASK,
            reg::CONTEXT => self.context = (self.context & !CONTEXT_MASK) | (v & CONTEXT_MASK),
            reg::PAGEMASK => self.pagemask = w & PAGEMASK_MASK,
            reg::WIRED => {
                self.wired = w & 0x3F;
                self.random_mark = self.instret;
            }
            reg::COUNT => self.set_count(w),
            reg::ENTRYHI => {
                let new = v & ENTRYHI_MASK;
                if (new ^ self.entryhi) & 0xFF != 0 {
                    self.flush_micro();
                }
                self.entryhi = new;
            }
            reg::COMPARE => {
                self.compare = w;
                self.timer_ip = false;
                self.retime();
                self.update_irq();
            }
            reg::STATUS => {
                self.status = (self.status & !STATUS_MASK) | (w & STATUS_MASK);
                self.mode_changed();
            }
            reg::CAUSE => {
                self.cause = (self.cause & !0x300) | (w & 0x300);
                self.update_irq();
            }
            reg::EPC => self.epc = v,
            reg::CONFIG => self.config = (self.config & !CONFIG_MASK) | (w & CONFIG_MASK),
            reg::LLADDR => self.lladdr = w,
            reg::WATCHLO => {
                self.watchlo = w & 0xFFFF_FFFB;
                self.watch_on = self.watchlo & 3 != 0;
            }
            reg::WATCHHI => self.watchhi = w & 0xF,
            reg::XCONTEXT => self.xcontext = (self.xcontext & !XCONTEXT_MASK) | (v & XCONTEXT_MASK),
            reg::PARITY => self.parity = w & 0xFF,
            reg::TAGLO => self.taglo = w & 0x0FFF_FFC0,
            reg::ERROREPC => self.errorepc = v,
            // Read-only or absent: Random, BadVAddr, PRId, CacheErr,
            // TagHi and the unused numbers.
            _ => {}
        }
    }

    /// The operating mode allows COP0 instructions.
    #[inline]
    pub(crate) fn cop0_usable(&self) -> bool {
        self.ring == 0 || self.status & status::CU0 != 0
    }
}
