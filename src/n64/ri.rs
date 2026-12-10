//! The RDRAM devices' control registers (0x03F0_0000), as the IPL3's
//! initialisation sees them: four 2 MiB devices on one serial chain
//! (two on the board, two on the Expansion Pak).
//!
//! Register space: address bits 9..2 pick the register; bits 18..10 pick
//! the device by its DeviceId; bit 19 broadcasts a write to every
//! device. A non-broadcast access goes to the first device in the chain
//! whose id matches. Mode reads return the current-control field
//! inverted (in automatic mode the device's own setting tracks the
//! value written, so it reads back the same way).
//!
//! The IPL3 calibrates each device by writing all-ones at a range of
//! manual current settings and counting the 1 bits that read back: too
//! little drive current and the bits read as 0. `weak` models that, so
//! the calibration finds a threshold and the device counts as present.

use aruan_snap::{Reader, Result as SnapResult, Writer};

pub const DEVICES: usize = 4;

const DEVICE_TYPE: usize = 0;
const DEVICE_ID: usize = 1;
const MODE: usize = 3;
const MANUFACTURER: usize = 9;

/// The C[5:0] bits of Mode.
const CC_BITS: [u32; 6] = [6, 14, 22, 7, 15, 23];
/// Below this manual current setting, reads return 0 bits.
const MIN_CC: u32 = 0x18;

pub struct RdramRegs {
    pub dev: [[u32; 10]; DEVICES],
    /// Some device is in manual current mode (reads may be weak).
    pub manual: bool,
}

fn cc_field(v: u32) -> u32 {
    CC_BITS
        .iter()
        .enumerate()
        .fold(0, |c, (i, &b)| c | (((v >> b) & 1) << i))
}

fn with_cc(v: u32, cc: u32) -> u32 {
    CC_BITS
        .iter()
        .enumerate()
        .fold(v, |v, (i, &b)| (v & !(1 << b)) | (((cc >> i) & 1) << b))
}

impl RdramRegs {
    pub fn new() -> RdramRegs {
        let mut dev = [[0u32; 10]; DEVICES];
        for d in dev.iter_mut() {
            // 9-bit bytes, 2 bank bits... a 2 MiB (18 Mbit) part: 1 bank
            // bit, 9 row bits, 11 column bits; version 1, type RDRAM.
            d[DEVICE_TYPE] = 0xB419_0010;
            d[MANUFACTURER] = 0x0000_0500;
        }
        RdramRegs { dev, manual: false }
    }

    /// Memory base of a device (DeviceId → 1 MiB units).
    fn base(&self, d: usize) -> u32 {
        RdramRegs::selector(self.dev[d][DEVICE_ID]) << 20
    }

    /// A memory read at `addr` comes back with too little drive.
    pub fn weak(&self, addr: u32) -> bool {
        (0..DEVICES).any(|d| {
            let m = self.dev[d][MODE];
            let b = self.base(d);
            (b..b + 0x20_0000).contains(&addr)
                && m & 0x8000_0000 == 0
                && (cc_field(m) ^ 0x3F) < MIN_CC
        })
    }

    fn update_manual(&mut self) {
        self.manual = self
            .dev
            .iter()
            .any(|d| d[MODE] & 0x8000_0000 == 0 && d[MODE] != 0);
    }

    fn selector(id: u32) -> u32 {
        (id >> 26) & 0x3F
    }

    fn target(&self, addr: u32) -> Option<usize> {
        let sel = (addr >> 10) & 0x1FF;
        (0..DEVICES).find(|&i| RdramRegs::selector(self.dev[i][DEVICE_ID]) == sel)
    }

    pub fn read(&self, addr: u32) -> u32 {
        let reg = ((addr & 0x3FF) >> 2) as usize;
        let Some(d) = self.target(addr) else { return 0 };
        let r = &self.dev[d];
        if reg >= 10 {
            return 0;
        }
        if reg == MODE {
            let m = r[MODE];
            return with_cc(m, !cc_field(m) & 0x3F);
        }
        r[reg]
    }

    pub fn write(&mut self, addr: u32, v: u32) {
        let reg = ((addr & 0x3FF) >> 2) as usize;
        if reg >= 10 || reg == DEVICE_TYPE || reg == MANUFACTURER {
            return;
        }
        if addr & 0x8_0000 != 0 {
            for d in self.dev.iter_mut() {
                d[reg] = v;
            }
        } else if let Some(d) = self.target(addr) {
            self.dev[d][reg] = v;
        }
        if reg == MODE {
            self.update_manual();
        }
    }

    pub fn save(&self, w: &mut Writer) {
        for d in &self.dev {
            w.u32s(d);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> SnapResult<()> {
        for d in self.dev.iter_mut() {
            let v = r.u32s()?;
            for (x, y) in d.iter_mut().zip(v) {
                *x = y;
            }
        }
        self.update_manual();
        Ok(())
    }
}

impl Default for RdramRegs {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cc_bits_round_trip() {
        for cc in 0..64 {
            assert_eq!(cc_field(with_cc(0, cc)), cc);
        }
    }

    #[test]
    fn chain_assigns_ids_in_order() {
        let mut r = RdramRegs::new();
        r.write(0x03F8_0004, 0x8000_0000);
        // The first device answering the reset id takes id 0.
        r.write(0x03F0_8004, 0);
        assert_eq!(r.dev[0][DEVICE_ID], 0);
        assert_eq!(r.dev[1][DEVICE_ID], 0x8000_0000);
        r.write(0x03F0_8004, 0x0800_0000);
        assert_eq!(r.dev[1][DEVICE_ID], 0x0800_0000);
    }
}
