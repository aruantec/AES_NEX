//! The PIF: 64 bytes of RAM shared with the CPU (through the SI), the
//! command byte at 0x3F, the joybus (controllers on channels 0-3, the
//! cartridge EEPROM on channel 4) and the CIC-NUS-6105 challenge.

use super::save::{MEMPAK_SIZE, SaveMem, blank_mempak};
use aruan_snap::{Reader, Result as SnapResult, Writer};

/// Controller buttons as the controller reports them (the high half of
/// the joybus state word).
pub mod button {
    pub const A: u16 = 0x8000;
    pub const B: u16 = 0x4000;
    pub const Z: u16 = 0x2000;
    pub const START: u16 = 0x1000;
    pub const D_UP: u16 = 0x0800;
    pub const D_DOWN: u16 = 0x0400;
    pub const D_LEFT: u16 = 0x0200;
    pub const D_RIGHT: u16 = 0x0100;
    /// Set by the controller itself when L+R+Start are held.
    pub const RESET: u16 = 0x0080;
    pub const L: u16 = 0x0020;
    pub const R: u16 = 0x0010;
    pub const C_UP: u16 = 0x0008;
    pub const C_DOWN: u16 = 0x0004;
    pub const C_LEFT: u16 = 0x0002;
    pub const C_RIGHT: u16 = 0x0001;
}

/// One controller: `button::*` bits (active high), the analog stick
/// (-128..127, up and right positive).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Pad {
    pub buttons: u16,
    pub x: i8,
    pub y: i8,
    pub connected: bool,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Inputs {
    pub pads: [Pad; 4],
}

/// What is plugged into a controller's accessory slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accessory {
    None,
    ControllerPak,
    RumblePak,
}

pub struct Pif {
    pub ram: [u8; 64],
    pub pads: [Pad; 4],
    pub accessory: [Accessory; 4],
    /// Controller Pak contents, one per port.
    pub paks: Vec<Vec<u8>>,
    pub paks_dirty: bool,
    /// Rumble motor state per port.
    pub rumble: [bool; 4],
    rumble_probe: [u8; 4],
    /// CIC challenges answered (debug).
    pub challenges: u64,
}

impl Pif {
    pub fn new() -> Pif {
        Pif {
            ram: [0; 64],
            pads: [
                Pad {
                    connected: true,
                    ..Pad::default()
                },
                Pad::default(),
                Pad::default(),
                Pad::default(),
            ],
            accessory: [Accessory::ControllerPak; 4],
            paks: (0..4).map(|_| blank_mempak()).collect(),
            paks_dirty: false,
            rumble: [false; 4],
            rumble_probe: [0; 4],
            challenges: 0,
        }
    }

    /// Boot info the PIF leaves at 0x24 for IPL2: the CIC's seeds.
    pub fn power_on(&mut self, seed: u8) {
        self.ram = [0; 64];
        self.ram[0x26] = seed;
        self.ram[0x27] = seed;
    }

    /// Handle the command byte after the CPU wrote PIF RAM.
    pub fn command(&mut self) {
        let c = self.ram[0x3F];
        if c & 0x02 != 0 {
            self.challenge();
            self.ram[0x3F] &= !0x02;
        }
        if c & 0x08 != 0 {
            self.ram[0x3F] &= !0x08;
        }
        if c & 0x10 != 0 {
            self.ram[0x3F] &= !0x10;
        }
        if c & 0x20 != 0 {
            // Checksum acquired: the PIF reports completion.
            self.ram[0x3F] = 0x80;
        }
        if c & 0x40 != 0 {
            self.ram[0x3F] &= !0x40;
        }
    }

    /// CIC-NUS-6105 challenge: 30 nibbles in at 0x30, 30 out.
    fn challenge(&mut self) {
        self.challenges += 1;
        if std::env::var_os("N64_LOG_CIC").is_some() {
            eprintln!("challenge in  {:02X?}", &self.ram[0x30..0x40]);
        }
        let mut nib = [0u8; 30];
        for i in 0..15 {
            nib[i * 2] = self.ram[0x30 + i] >> 4;
            nib[i * 2 + 1] = self.ram[0x30 + i] & 0xF;
        }
        let out = cic_6105_response(&nib);
        for i in 0..15 {
            self.ram[0x30 + i] = (out[i * 2] << 4) | out[i * 2 + 1];
        }
        if std::env::var_os("N64_LOG_CIC").is_some() {
            eprintln!("challenge out {:02X?}", &self.ram[0x30..0x40]);
        }
    }

    /// Run the joybus frame in RAM (on the SI read that follows a
    /// command write with bit 0 set).
    pub fn run_joybus(&mut self, save: &mut SaveMem) {
        if self.ram[0x3F] & 0x01 == 0 {
            return;
        }
        let mut i = 0usize;
        let mut ch = 0usize;
        while i < 63 && ch < 5 {
            let tx = self.ram[i];
            match tx {
                0xFE => break,
                0xFF => {
                    i += 1;
                    continue;
                }
                0x00 | 0xFD => {
                    i += 1;
                    ch += 1;
                    continue;
                }
                _ => {}
            }
            let txlen = (tx & 0x3F) as usize;
            let rx_at = i + 1;
            let rxlen = (self.ram[rx_at] & 0x3F) as usize;
            let data_at = i + 2;
            if data_at + txlen + rxlen > 64 {
                break;
            }
            if tx & 0x80 == 0 {
                let cmd: Vec<u8> = self.ram[data_at..data_at + txlen].to_vec();
                let mut reply = [0u8; 64];
                let res = if ch < 4 {
                    self.controller(ch, &cmd, &mut reply)
                } else {
                    cart_device(save, &cmd, &mut reply)
                };
                match res {
                    Some(n) => {
                        let n = n.min(rxlen);
                        self.ram[data_at + txlen..data_at + txlen + n].copy_from_slice(&reply[..n]);
                        if n < rxlen {
                            self.ram[rx_at] |= 0x40;
                        }
                    }
                    None => self.ram[rx_at] |= 0x80,
                }
            }
            i = data_at + txlen + rxlen;
            ch += 1;
        }
    }

    /// A controller command; `None` = nothing answers.
    fn controller(&mut self, port: usize, cmd: &[u8], out: &mut [u8]) -> Option<usize> {
        let pad = self.pads[port];
        if !pad.connected || cmd.is_empty() {
            return None;
        }
        match cmd[0] {
            0x00 | 0xFF => {
                out[0] = 0x05;
                out[1] = 0x00;
                out[2] = if self.accessory[port] == Accessory::None {
                    0x02
                } else {
                    0x01
                };
                Some(3)
            }
            0x01 => {
                out[..2].copy_from_slice(&pad.buttons.to_be_bytes());
                out[2] = pad.x as u8;
                out[3] = pad.y as u8;
                Some(4)
            }
            0x02 if cmd.len() >= 3 => {
                let raw = u16::from_be_bytes([cmd[1], cmd[2]]);
                let addr = (raw & !0x1F) as usize;
                let ok = address_crc(raw) == (raw & 0x1F) as u8;
                match self.accessory[port] {
                    Accessory::ControllerPak if ok => {
                        if addr < MEMPAK_SIZE {
                            out[..32].copy_from_slice(&self.paks[port][addr..addr + 32]);
                        } else {
                            out[..32].fill(0);
                        }
                        out[32] = data_crc(&out[..32]);
                    }
                    Accessory::RumblePak if ok => {
                        let v = if (0x8000..0x9000).contains(&addr)
                            && self.rumble_probe[port] == 0x80
                        {
                            0x80
                        } else {
                            0x00
                        };
                        out[..32].fill(v);
                        out[32] = data_crc(&out[..32]);
                    }
                    _ => {
                        out[..32].fill(0);
                        out[32] = 0xFF;
                    }
                }
                Some(33)
            }
            0x03 if cmd.len() >= 35 => {
                let raw = u16::from_be_bytes([cmd[1], cmd[2]]);
                let addr = (raw & !0x1F) as usize;
                let data = &cmd[3..35];
                let ok = address_crc(raw) == (raw & 0x1F) as u8;
                match self.accessory[port] {
                    Accessory::ControllerPak if ok => {
                        if addr < MEMPAK_SIZE {
                            self.paks[port][addr..addr + 32].copy_from_slice(data);
                            self.paks_dirty = true;
                        }
                        out[0] = data_crc(data);
                    }
                    Accessory::RumblePak if ok => {
                        if (0x8000..0x9000).contains(&addr) {
                            self.rumble_probe[port] = data[31];
                        } else if (0xC000..0xD000).contains(&addr) {
                            self.rumble[port] = data[31] & 1 != 0;
                        }
                        out[0] = data_crc(data);
                    }
                    _ => out[0] = 0xFF,
                }
                Some(1)
            }
            _ => None,
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.ram);
        for p in &self.paks {
            w.bytes(p);
        }
        for i in 0..4 {
            w.bool(self.rumble[i]);
            w.u8(self.rumble_probe[i]);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> SnapResult<()> {
        r.bytes_into(&mut self.ram)?;
        for p in self.paks.iter_mut() {
            r.bytes_into(p)?;
        }
        for i in 0..4 {
            self.rumble[i] = r.bool()?;
            self.rumble_probe[i] = r.u8()?;
        }
        Ok(())
    }
}

impl Default for Pif {
    fn default() -> Self {
        Self::new()
    }
}

/// The cartridge's joybus device (channel 4): the serial EEPROM.
fn cart_device(save: &mut SaveMem, cmd: &[u8], out: &mut [u8]) -> Option<usize> {
    let ident = save.eeprom_ident()?;
    match *cmd.first()? {
        0x00 | 0xFF => {
            out[..3].copy_from_slice(&ident);
            Some(3)
        }
        0x04 if cmd.len() >= 2 => {
            save.eeprom_read(cmd[1], &mut out[..8]);
            Some(8)
        }
        0x05 if cmd.len() >= 10 => {
            save.eeprom_write(cmd[1], &cmd[2..10]);
            out[0] = 0x00;
            Some(1)
        }
        _ => None,
    }
}

/// The 5-bit check the console appends to a Controller Pak address:
/// each set address bit 15..5 contributes a fixed pattern.
pub fn address_crc(addr: u16) -> u8 {
    const BIT: [u8; 11] = [
        0x01, 0x1A, 0x0D, 0x1C, 0x0E, 0x07, 0x19, 0x16, 0x0B, 0x1F, 0x15,
    ];
    let mut c = 0u8;
    for (i, &v) in BIT.iter().enumerate() {
        if addr & (0x8000 >> i) != 0 {
            c ^= v;
        }
    }
    c
}

/// CRC-8 (polynomial x^7 + x^2 + 1, seed 0) over a pak data block.
pub fn data_crc(data: &[u8]) -> u8 {
    let mut c = 0u8;
    for &b in data {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 {
                (c << 1) ^ 0x85
            } else {
                c << 1
            };
        }
    }
    c
}

/// The 6105's response transform: each output nibble mixes the input
/// with a running key that steps through one of two 16-entry tables;
/// which table is used next depends on the nibble just produced.
pub fn cic_6105_response(chal: &[u8; 30]) -> [u8; 30] {
    const TA: [u8; 16] = [
        0x4, 0x7, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0xF, 0x8, 0xF, 0x6, 0x3, 0x6, 0x9,
    ];
    const TB: [u8; 16] = [
        0x4, 0x1, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0x9, 0x8, 0x5, 0x6, 0x3, 0xC, 0x9,
    ];
    let mut out = [0u8; 30];
    let mut key = 0xBu8;
    let mut alt = false;
    // The last two nibbles are the CIC's own preamble slot.
    for i in 0..28 {
        let r = (key.wrapping_add(chal[i].wrapping_mul(5))) & 0xF;
        out[i] = r;
        key = if alt { TB[r as usize] } else { TA[r as usize] };
        let neg = r & 8 != 0;
        let mag = if neg { !r & 7 } else { r & 7 };
        let mut flip = if mag % 3 == 1 { neg } else { !neg };
        if alt && (r == 0x1 || r == 0x9) {
            flip = true;
        }
        if alt && (r == 0xB || r == 0xE) {
            flip = false;
        }
        alt = flip;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n64::save::SaveType;

    #[test]
    fn address_crc_matches_known_addresses() {
        // Address 0 has check 0; address 0x8000 = the bit-15 pattern.
        assert_eq!(address_crc(0x0000), 0x00);
        assert_eq!(address_crc(0x8000), 0x01);
        assert_eq!(address_crc(0xC000), 0x01 ^ 0x1A);
    }

    #[test]
    fn controller_read_through_frame() {
        let mut p = Pif::new();
        let mut s = SaveMem::new(SaveType::Eeprom4k);
        p.pads[0] = Pad {
            buttons: button::A | button::START,
            x: 10,
            y: -5,
            connected: true,
        };
        // ch0: read state; ch1: read state (no controller); ch4 via skips: EEPROM info.
        let frame = [
            0x01, 0x04, 0x01, 0, 0, 0, 0, 0x01, 0x04, 0x01, 0, 0, 0, 0, 0x00, 0x00, 0x01, 0x03,
            0x00, 0, 0, 0, 0xFE,
        ];
        p.ram[..frame.len()].copy_from_slice(&frame);
        p.ram[0x3F] = 0x01;
        p.run_joybus(&mut s);
        assert_eq!(&p.ram[3..7], &[0x90, 0x00, 10, 0xFB]);
        assert_eq!(p.ram[8] & 0x80, 0x80);
        assert_eq!(&p.ram[19..22], &[0x00, 0x80, 0x00]);
    }

    #[test]
    fn mempak_write_then_read() {
        let mut p = Pif::new();
        let mut s = SaveMem::new(SaveType::None);
        let addr = 0x0100u16 | address_crc(0x0100) as u16;
        let mut cmd = vec![0x03, addr.to_be_bytes()[0], addr.to_be_bytes()[1]];
        cmd.extend((0..32).map(|i| i as u8));
        let mut out = [0u8; 64];
        assert_eq!(p.controller(0, &cmd, &mut out), Some(1));
        assert_eq!(out[0], data_crc(&cmd[3..]));
        let r = [0x02, addr.to_be_bytes()[0], addr.to_be_bytes()[1]];
        p.controller(0, &r, &mut out);
        assert_eq!(&out[..32], &cmd[3..]);
        let _ = &mut s;
    }
}
