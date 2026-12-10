//! Issue timing: per-instruction register usage (pre-decoded and cached
//! per IMEM word) and the cycle model built on it.
//!
//! Modeled, after the documented pipeline behavior:
//! * one instruction per cycle; a scalar-unit and a vector-unit
//!   instruction next to each other issue together (dual issue) unless
//!   the first writes a vector register the second reads or writes, a
//!   CFC2/CTC2 shares a flag register with the vector op, the pair's
//!   first instruction is a delay slot, or it is a branch target that is
//!   not 8-byte aligned. Single-lane vector ops expose their destination
//!   element field as a phantom register to that check (hardware quirk);
//! * result latencies: vector-register writes 4 cycles, DMEM loads and
//!   MFC0/MFC2/CFC2 3 cycles, other scalar results 1 cycle — readers
//!   stall until ready;
//! * a memory store (or COP move) exactly two cycles after a load (or
//!   COP move) stalls one cycle;
//! * every branch/jump costs one bubble cycle after its delay slot.

pub const VU: u8 = 1;
pub const BRANCH: u8 = 2;
pub const LOAD: u8 = 4;
pub const STORE: u8 = 8;
pub const CTRL_MOVE: u8 = 16;
/// Reads or writes more than two vector registers (LTV / STV).
pub const MULTI: u8 = 32;

/// Register index meaning "none" in `gs` / `vs` / `vd`.
pub const NONE: u8 = 32;

/// Register usage of one instruction word.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Info {
    pub word: u32,
    /// Scalar registers read (bit n = rn, r0 excluded).
    pub gsrc: u32,
    /// Vector registers read / written.
    pub vsrc: u32,
    pub vdst: u32,
    /// Extra register bits seen by the dual-issue check only.
    pub vphantom: u32,
    /// Up to two scalar / vector sources and one vector destination as
    /// indices (`NONE` = unused) for the stall check.
    pub gs: [u8; 2],
    pub vs: [u8; 2],
    pub vd: u8,
    /// Scalar destination (0 = none) and its latency.
    pub gdst: u8,
    pub glat: u8,
    pub flags: u8,
    /// Flag registers touched: 1 = VCO, 2 = VCC, 4 = VCE.
    pub ctrl: u8,
}

#[inline(always)]
fn g(r: u32) -> u32 {
    (1u32 << (r & 31)) & !1
}

#[inline(always)]
fn v(r: u32) -> u32 {
    1u32 << (r & 31)
}

#[inline(never)]
pub fn decode(w: u32) -> Info {
    let op = w >> 26;
    let rs = (w >> 21) & 31;
    let rt = (w >> 16) & 31;
    let rd = (w >> 11) & 31;
    let mut i = Info {
        word: w,
        gs: [NONE; 2],
        vs: [NONE; 2],
        vd: NONE,
        ..Info::default()
    };
    let dst = |i: &mut Info, r: u32, lat: u8| {
        if r != 0 {
            i.gdst = r as u8;
            i.glat = lat;
        }
    };
    match op {
        0 => {
            let f = w & 63;
            match f {
                0 | 2 | 3 => {
                    i.gsrc = g(rt);
                    dst(&mut i, rd, 1);
                }
                4 | 6 | 7 | 0x20..=0x27 | 0x2A | 0x2B => {
                    i.gsrc = g(rs) | g(rt);
                    dst(&mut i, rd, 1);
                }
                8 => {
                    i.gsrc = g(rs);
                    i.flags |= BRANCH;
                }
                9 => {
                    i.gsrc = g(rs);
                    i.flags |= BRANCH;
                    dst(&mut i, rd, 1);
                }
                _ => {}
            }
        }
        1 => {
            i.gsrc = g(rs);
            i.flags |= BRANCH;
            if rt & 0x10 != 0 {
                dst(&mut i, 31, 1);
            }
        }
        2 => i.flags |= BRANCH,
        3 => {
            i.flags |= BRANCH;
            dst(&mut i, 31, 1);
        }
        4 | 5 => {
            i.gsrc = g(rs) | g(rt);
            i.flags |= BRANCH;
        }
        6 | 7 => {
            i.gsrc = g(rs);
            i.flags |= BRANCH;
        }
        8..=14 => {
            i.gsrc = g(rs);
            dst(&mut i, rt, 1);
        }
        15 => dst(&mut i, rt, 1),
        16 => {
            i.flags |= LOAD | STORE;
            if rs == 0 {
                dst(&mut i, rt, 3);
            } else if rs == 4 {
                i.gsrc = g(rt);
            }
        }
        18 => {
            if rs & 0x10 != 0 {
                i.flags |= VU;
                let vd = (w >> 6) & 31;
                let f = w & 63;
                match f {
                    0x30..=0x36 => {
                        i.vsrc = v(rt);
                        i.vdst = v(vd);
                        i.vphantom = v(rd);
                    }
                    0x37 | 0x3F => {
                        i.vphantom = if f == 0x37 { v(rd) } else { 0 };
                    }
                    0x1D => i.vdst = v(vd),
                    _ => {
                        i.vsrc = v(rd) | v(rt);
                        i.vdst = v(vd);
                    }
                }
                i.ctrl = match f {
                    0x10 | 0x11 | 0x14 | 0x15 => 1,
                    0x20..=0x23 | 0x27 => 3,
                    0x24..=0x26 => 7,
                    _ => 0,
                };
            } else {
                i.flags |= LOAD | STORE;
                match rs {
                    0 => {
                        i.vsrc = v(rd);
                        dst(&mut i, rt, 3);
                    }
                    4 => {
                        i.gsrc = g(rt);
                        i.vdst = v(rd);
                    }
                    2 => {
                        i.flags |= CTRL_MOVE;
                        i.ctrl = 1 << (rd & 3).min(2);
                        dst(&mut i, rt, 3);
                    }
                    6 => {
                        i.flags |= CTRL_MOVE;
                        i.ctrl = 1 << (rd & 3).min(2);
                        i.gsrc = g(rt);
                    }
                    _ => {}
                }
            }
        }
        32..=39 => {
            i.gsrc = g(rs);
            i.flags |= LOAD;
            dst(&mut i, rt, 3);
        }
        40 | 41 | 43 => {
            i.gsrc = g(rs) | g(rt);
            i.flags |= STORE;
        }
        50 => {
            i.gsrc = g(rs);
            i.flags |= LOAD;
            i.vdst = if rd == 11 { 0xFF << (rt & 24) } else { v(rt) };
        }
        58 => {
            i.gsrc = g(rs);
            i.flags |= STORE;
            i.vsrc = if rd == 11 { 0xFF << (rt & 24) } else { v(rt) };
        }
        _ => {}
    }
    finish(i)
}

/// Derive the index forms of the register sets.
fn finish(mut i: Info) -> Info {
    fn first_two(mut m: u32) -> [u8; 2] {
        let mut out = [NONE; 2];
        for slot in out.iter_mut() {
            if m != 0 {
                *slot = m.trailing_zeros() as u8;
                m &= m - 1;
            }
        }
        out
    }
    if i.vsrc.count_ones() > 2 || i.vdst.count_ones() > 1 {
        i.flags |= MULTI;
    }
    i.gs = first_two(i.gsrc);
    i.vs = first_two(i.vsrc);
    i.vd = if i.vdst != 0 {
        i.vdst.trailing_zeros() as u8
    } else {
        NONE
    };
    i
}

/// What the dual-issue check needs from the first instruction of a pair.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Lead {
    pub vdst: u32,
    pub flags: u8,
    pub ctrl: u8,
}

/// Can `b` issue in the same cycle as `a` (a first)?
#[inline(always)]
pub fn pairs(a: &Lead, b: &Info) -> bool {
    if (a.flags ^ b.flags) & VU == 0 {
        return false;
    }
    if a.vdst & (b.vsrc | b.vdst | b.vphantom) != 0 {
        return false;
    }
    if (a.flags | b.flags) & CTRL_MOVE != 0 && a.ctrl & b.ctrl != 0 {
        return false;
    }
    true
}

/// Pipeline bookkeeping for the cycle model.
pub struct Timing {
    /// Ready cycle per register; index 32 is the always-ready "none"
    /// (sized 64 so a masked index needs no bounds check).
    pub gready: [u64; 64],
    pub vready: [u64; 64],
    /// Issue cycle of the previous instruction.
    pub last: u64,
    pub last_mem_load: u64,
    pub prev: Lead,
    /// The previous instruction issued alone and may lead a pair.
    pub prev_can_lead: bool,
    /// The next instruction follows a delay slot (bubble + target rules).
    pub after_delay: bool,
}

impl Default for Timing {
    fn default() -> Self {
        Timing {
            gready: [0; 64],
            vready: [0; 64],
            last: 0,
            last_mem_load: u64::MAX - 8,
            prev: Lead::default(),
            prev_can_lead: false,
            after_delay: false,
        }
    }
}

impl Timing {
    /// Account for one instruction at `pc`; `delay` = it sits in a delay
    /// slot. Returns the cycles it adds.
    #[inline(always)]
    pub fn issue(&mut self, info: &Info, pc: u32, delay: bool) -> u64 {
        let paired = self.prev_can_lead && !delay && pairs(&self.prev, info);
        self.issue_paired(info, pc, delay, paired)
    }

    /// `issue` with the dual-issue verdict for this instruction given.
    #[inline(always)]
    pub fn issue_paired(&mut self, info: &Info, pc: u32, delay: bool, paired: bool) -> u64 {
        let target = self.after_delay;
        let mut at = self.last + (!paired) as u64 + target as u64;
        self.after_delay = delay;
        at = at
            .max(self.gready[(info.gs[0] & 63) as usize])
            .max(self.gready[(info.gs[1] & 63) as usize])
            .max(self.vready[(info.vs[0] & 63) as usize])
            .max(self.vready[(info.vs[1] & 63) as usize]);
        if info.flags & (STORE | LOAD | MULTI) != 0 {
            at = self.memory_and_multi(info, at);
        }
        self.gready[(info.gdst & 63) as usize] = at + info.glat as u64;
        self.gready[0] = 0;
        self.vready[(info.vd & 63) as usize] = at + 4;
        self.vready[NONE as usize] = 0;
        let cost = at - self.last;
        self.last = at;
        self.prev = Lead {
            vdst: info.vdst,
            flags: info.flags,
            ctrl: info.ctrl,
        };
        self.prev_can_lead =
            !paired && !delay && info.flags & BRANCH == 0 && !(target && pc & 7 != 0);
        cost
    }

    #[cold]
    #[inline(never)]
    fn memory_and_multi(&mut self, info: &Info, mut at: u64) -> u64 {
        if info.flags & MULTI != 0 {
            let mut m = info.vsrc;
            while m != 0 {
                at = at.max(self.vready[(m.trailing_zeros() & 63) as usize]);
                m &= m - 1;
            }
            let mut m = info.vdst;
            while m != 0 {
                self.vready[(m.trailing_zeros() & 63) as usize] = at + 4;
                m &= m - 1;
            }
        }
        if info.flags & STORE != 0 && self.last_mem_load.wrapping_add(2) == at {
            at += 1;
        }
        if info.flags & LOAD != 0 {
            self.last_mem_load = at;
        }
        at
    }

    /// Discard the pipeline state (SP_PC writes, savestate loads).
    pub fn reset(&mut self) {
        *self = Timing::default();
    }
}
