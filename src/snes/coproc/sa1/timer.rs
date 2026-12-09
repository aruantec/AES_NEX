//! The SA-1 H/V timer: a dot counter (four master clocks per dot) that
//! either walks a 341-dot x 262/312-line raster or counts linearly as
//! a 9+9-bit value. TMC bits 0/1 arm the H / V compares; both armed
//! means the exact H,V position.

use aruan_snap::{Reader, Result, Writer};

#[derive(Clone, Debug)]
pub struct Timer {
    pub tmc: u8,
    h: u16,
    v: u16,
    pub hcmp: u16,
    pub vcmp: u16,
    latch_h: u16,
    latch_v: u16,
    /// Master clocks not yet worth a whole dot.
    frac: u8,
    lines: u16,
}

impl Timer {
    pub fn new(pal: bool) -> Self {
        Self { tmc: 0, h: 0, v: 0, hcmp: 0, vcmp: 0, latch_h: 0, latch_v: 0, frac: 0, lines: if pal { 312 } else { 262 } }
    }

    /// (dots per line, lines) of the current mode.
    fn dims(&self) -> (u32, u32) {
        if self.tmc & 0x80 != 0 { (512, 512) } else { (341, self.lines as u32) }
    }

    fn pos(&self) -> u32 {
        let (hl, vl) = self.dims();
        ((self.v as u32 % vl) * hl + (self.h as u32 % hl)) % (hl * vl)
    }

    fn set_pos(&mut self, p: u32) {
        let (hl, _) = self.dims();
        self.h = (p % hl) as u16;
        self.v = (p / hl) as u16;
    }

    pub fn restart(&mut self) {
        self.h = 0;
        self.v = 0;
        self.frac = 0;
    }

    /// Dots from now until the next compare hit (1 = the next dot).
    pub fn until_match(&self) -> Option<u32> {
        let (hl, vl) = self.dims();
        let per = hl * vl;
        let p = self.pos();
        let dist = |t: u32| (t + per - p - 1) % per + 1;
        let (hc, vc) = (self.hcmp as u32, self.vcmp as u32);
        match self.tmc & 3 {
            1 if hc < hl => Some((hc + hl - p % hl - 1) % hl + 1),
            2 if vc < vl => Some(dist(vc * hl)),
            3 if hc < hl && vc < vl => Some(dist(vc * hl + hc)),
            _ => None,
        }
    }

    /// Run `master` clocks; `true` when a compare matched on the way.
    pub fn advance(&mut self, master: u64) -> bool {
        let total = self.frac as u64 + master;
        self.frac = (total & 3) as u8;
        let dots = total >> 2;
        if dots == 0 {
            return false;
        }
        let hit = self.until_match().is_some_and(|d| dots >= d as u64);
        let (hl, vl) = self.dims();
        let per = (hl * vl) as u64;
        self.set_pos(((self.pos() as u64 + dots) % per) as u32);
        hit
    }

    /// Master clocks until the next compare hit.
    pub fn master_until_match(&self) -> Option<u64> {
        self.until_match().map(|d| (d as u64 * 4).saturating_sub(self.frac as u64).max(1))
    }

    /// HCR low byte read: latch the whole position.
    pub fn latch(&mut self) {
        self.latch_h = self.h;
        self.latch_v = self.v;
    }

    pub fn latched(&self) -> (u16, u16) {
        (self.latch_h, self.latch_v)
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.tmc);
        for v in [self.h, self.v, self.hcmp, self.vcmp, self.latch_h, self.latch_v] {
            w.u16(v);
        }
        w.u8(self.frac);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.tmc = r.u8()?;
        self.h = r.u16()? & 0x1FF;
        self.v = r.u16()? & 0x1FF;
        self.hcmp = r.u16()? & 0x1FF;
        self.vcmp = r.u16()? & 0x1FF;
        self.latch_h = r.u16()?;
        self.latch_v = r.u16()?;
        self.frac = r.u8()? & 3;
        Ok(())
    }
}
