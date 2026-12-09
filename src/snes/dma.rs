//! DMA / HDMA channel registers ($43x0-$43xF). The transfers themselves
//! run on the system bus (`super::Bus`), which owns the timing.

use aruan_snap::{Reader, Result, Writer};

/// B-bus register offsets for each transfer mode's unit, in order.
pub const PATTERN: [&[u8]; 8] = [&[0], &[0, 1], &[0, 0], &[0, 0, 1, 1], &[0, 1, 2, 3], &[0, 1, 0, 1], &[0, 0], &[0, 0, 1, 1]];

#[derive(Clone, Copy, Default)]
pub struct Channel {
    /// DMAPx: direction (bit 7, 1 = B→A), HDMA indirect (6), A-bus step
    /// (4-3: 0 increment, 2 decrement, 1/3 fixed), mode (2-0).
    pub ctrl: u8,
    /// BBADx: B-bus address ($21xx).
    pub bbad: u8,
    /// A1Tx / A1Bx: A-bus address and bank.
    pub a1t: u16,
    pub a1b: u8,
    /// DASx: byte count (DMA) or indirect address (HDMA); DASBx its bank.
    pub das: u16,
    pub dasb: u8,
    /// A2Ax: HDMA table address (in bank A1Bx).
    pub a2a: u16,
    /// NTRLx: HDMA line counter (bit 7 = repeat).
    pub ntrl: u8,
    /// $43xB / $43xF: a plain read/write byte.
    pub unused: u8,
}

impl Channel {
    pub fn mode(&self) -> usize {
        (self.ctrl & 7) as usize
    }

    pub fn to_a(&self) -> bool {
        self.ctrl & 0x80 != 0
    }

    pub fn indirect(&self) -> bool {
        self.ctrl & 0x40 != 0
    }

    /// A-bus address step after each byte.
    pub fn step(&self) -> i32 {
        match (self.ctrl >> 3) & 3 {
            0 => 1,
            2 => -1,
            _ => 0,
        }
    }

    pub fn read(&self, reg: u8) -> u8 {
        match reg & 0x0F {
            0x0 => self.ctrl,
            0x1 => self.bbad,
            0x2 => self.a1t as u8,
            0x3 => (self.a1t >> 8) as u8,
            0x4 => self.a1b,
            0x5 => self.das as u8,
            0x6 => (self.das >> 8) as u8,
            0x7 => self.dasb,
            0x8 => self.a2a as u8,
            0x9 => (self.a2a >> 8) as u8,
            0xA => self.ntrl,
            _ => self.unused,
        }
    }

    pub fn write(&mut self, reg: u8, v: u8) {
        match reg & 0x0F {
            0x0 => self.ctrl = v,
            0x1 => self.bbad = v,
            0x2 => self.a1t = (self.a1t & 0xFF00) | v as u16,
            0x3 => self.a1t = (self.a1t & 0x00FF) | (v as u16) << 8,
            0x4 => self.a1b = v,
            0x5 => self.das = (self.das & 0xFF00) | v as u16,
            0x6 => self.das = (self.das & 0x00FF) | (v as u16) << 8,
            0x7 => self.dasb = v,
            0x8 => self.a2a = (self.a2a & 0xFF00) | v as u16,
            0x9 => self.a2a = (self.a2a & 0x00FF) | (v as u16) << 8,
            0xA => self.ntrl = v,
            _ => self.unused = v,
        }
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [self.ctrl, self.bbad, self.a1b, self.dasb, self.ntrl, self.unused] {
            w.u8(v);
        }
        for v in [self.a1t, self.das, self.a2a] {
            w.u16(v);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.ctrl = r.u8()?;
        self.bbad = r.u8()?;
        self.a1b = r.u8()?;
        self.dasb = r.u8()?;
        self.ntrl = r.u8()?;
        self.unused = r.u8()?;
        self.a1t = r.u16()?;
        self.das = r.u16()?;
        self.a2a = r.u16()?;
        Ok(())
    }
}
