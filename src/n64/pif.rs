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

impl Accessory {
    /// Savestate / settings code.
    pub fn code(self) -> u8 {
        match self {
            Accessory::None => 0,
            Accessory::ControllerPak => 1,
            Accessory::RumblePak => 2,
        }
    }

    pub fn from_code(c: u8) -> Option<Accessory> {
        Some(match c {
            0 => Accessory::None,
            1 => Accessory::ControllerPak,
            2 => Accessory::RumblePak,
            _ => return None,
        })
    }
}

/// Rumble Pak address regions (the address's top two bits): the
/// identify/unlock register and the motor register. Below 0x8000 the
/// pak has nothing to read.
const RUMBLE_ID: std::ops::Range<usize> = 0x8000..0xC000;
const RUMBLE_MOTOR: usize = 0xC000;
/// The identify value: written to unlock, read back while unlocked.
const RUMBLE_UNLOCK: u8 = 0x80;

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
    /// A pak went in since the last Info command (status 3 once, so
    /// the game re-identifies it).
    inserted: [bool; 4],
    /// The previous accessory command had a bad address check.
    crc_error: [bool; 4],
    /// Motor time: when it last turned on (or the frame began), and the
    /// on-time already counted in this frame, in CPU cycles.
    motor_since: [u64; 4],
    on_cycles: [u64; 4],
    frame_start: u64,
    /// Share of the last frame each motor was on (0..1).
    duty: [f32; 4],
    /// Bus time of the joybus frame being run.
    now: u64,
    /// Rumble Pak unlocks (0x80 written to the identify region) and
    /// motor starts per port (debug, not in savestates).
    pub unlocks: [u32; 4],
    pub motor_starts: [u32; 4],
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
            inserted: [false; 4],
            crc_error: [false; 4],
            motor_since: [0; 4],
            on_cycles: [0; 4],
            frame_start: 0,
            duty: [0.0; 4],
            now: 0,
            unlocks: [0; 4],
            motor_starts: [0; 4],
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

    /// Plug an accessory into a port (at bus time `now`). A change pulls
    /// the old one out: a Rumble Pak's motor stops and it comes back
    /// locked; the Controller Pak's contents stay as they are whatever is
    /// plugged in instead. The next Info command reports the new pak as
    /// just inserted (status 3), which makes the game identify it again.
    pub fn set_accessory(&mut self, port: usize, a: Accessory, now: u64) {
        if port >= 4 || self.accessory[port] == a {
            return;
        }
        self.now = now;
        self.set_motor(port, false);
        self.rumble_probe[port] = 0;
        self.accessory[port] = a;
        self.inserted[port] = a != Accessory::None;
    }

    /// The pak in `port` was there all along (plugged before power-on):
    /// no insertion to report.
    pub fn settle(&mut self, port: usize) {
        if let Some(i) = self.inserted.get_mut(port) {
            *i = false;
        }
    }

    fn set_motor(&mut self, port: usize, on: bool) {
        if on == self.rumble[port] {
            return;
        }
        if on {
            self.motor_starts[port] += 1;
            self.motor_since[port] = self.now;
        } else {
            self.on_cycles[port] += self.now.saturating_sub(self.motor_since[port]);
        }
        self.rumble[port] = on;
    }

    /// Close the motor bookkeeping at the end of a frame: `duty` becomes
    /// the share of the frame each motor was on, so short pulses inside a
    /// frame are not lost between host polls.
    pub fn end_frame(&mut self, now: u64) {
        let span = now.saturating_sub(self.frame_start);
        for p in 0..4 {
            let mut on = self.on_cycles[p];
            if self.rumble[p] {
                on += now.saturating_sub(self.motor_since[p]);
            }
            self.duty[p] = if span > 0 {
                (on as f64 / span as f64).min(1.0) as f32
            } else if self.rumble[p] {
                1.0
            } else {
                0.0
            };
            self.on_cycles[p] = 0;
            self.motor_since[p] = now;
        }
        self.frame_start = now;
    }

    /// Share of the last frame the port's Rumble Pak motor was on.
    pub fn rumble_duty(&self, port: usize) -> f32 {
        self.duty.get(port).copied().unwrap_or(0.0)
    }

    /// Run the joybus frame in RAM (on the SI read that follows a
    /// command write with bit 0 set) at bus time `now`.
    pub fn run_joybus(&mut self, save: &mut SaveMem, now: u64) {
        if self.ram[0x3F] & 0x01 == 0 {
            return;
        }
        self.now = now;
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
        if cmd[0] != 0x01 && std::env::var_os("N64_LOG_PAK").is_some() {
            eprintln!("pak port {port}: {:02X?}", &cmd[..cmd.len().min(4)]);
        }
        match cmd[0] {
            0x00 | 0xFF => {
                out[0] = 0x05;
                out[1] = 0x00;
                // Bits 0-1: 1 = pak in, 2 = none, 3 = inserted since the
                // last Info; bit 2 = the previous command's address check
                // failed.
                let mut st = if self.accessory[port] == Accessory::None {
                    0x02
                } else if std::mem::take(&mut self.inserted[port]) {
                    0x03
                } else {
                    0x01
                };
                if std::mem::take(&mut self.crc_error[port]) {
                    st |= 0x04;
                }
                out[2] = st;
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
                self.crc_error[port] = !ok && self.accessory[port] != Accessory::None;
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
                        // Identify region: 0x80 while unlocked, else 0;
                        // motor region: odd = running.
                        let v = if RUMBLE_ID.contains(&addr) {
                            if self.rumble_probe[port] == RUMBLE_UNLOCK { RUMBLE_UNLOCK } else { 0x00 }
                        } else if addr >= RUMBLE_MOTOR {
                            self.rumble[port] as u8
                        } else {
                            0x00
                        };
                        out[..32].fill(v);
                        out[32] = data_crc(&out[..32]);
                    }
                    // Nothing answers (no pak, or a bad address check):
                    // zeros with the complemented CRC.
                    _ => {
                        out[..32].fill(0);
                        out[32] = !data_crc(&out[..32]);
                    }
                }
                Some(33)
            }
            0x03 if cmd.len() >= 35 => {
                let raw = u16::from_be_bytes([cmd[1], cmd[2]]);
                let addr = (raw & !0x1F) as usize;
                let data = &cmd[3..35];
                let ok = address_crc(raw) == (raw & 0x1F) as u8;
                self.crc_error[port] = !ok && self.accessory[port] != Accessory::None;
                match self.accessory[port] {
                    Accessory::ControllerPak if ok => {
                        if addr < MEMPAK_SIZE {
                            self.paks[port][addr..addr + 32].copy_from_slice(data);
                            self.paks_dirty = true;
                        }
                        out[0] = data_crc(data);
                    }
                    Accessory::RumblePak if ok => {
                        // 0x80 unlocks the pak, any other value locks
                        // it; the motor follows the low bit.
                        if RUMBLE_ID.contains(&addr) {
                            self.rumble_probe[port] = data[31];
                            if data[31] == RUMBLE_UNLOCK {
                                self.unlocks[port] += 1;
                            }
                        } else if addr >= RUMBLE_MOTOR {
                            self.set_motor(port, data[31] & 1 != 0);
                        }
                        out[0] = data_crc(data);
                    }
                    // The write goes nowhere: the CRC comes back
                    // complemented.
                    _ => out[0] = !data_crc(data),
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

    /// Accessory state added after the first state format (appended at
    /// the end of the machine state): which pak is in each port and the
    /// motor bookkeeping.
    pub fn save_ext(&self, w: &mut Writer) {
        for p in 0..4 {
            w.u8(self.accessory[p].code());
            w.bool(self.inserted[p]);
            w.bool(self.crc_error[p]);
            w.u64(self.motor_since[p]);
            w.u64(self.on_cycles[p]);
            w.u32(self.duty[p].to_bits());
        }
        w.u64(self.frame_start);
    }

    pub fn load_ext(&mut self, r: &mut Reader) -> SnapResult<()> {
        for p in 0..4 {
            let code = r.u8()?;
            if let Some(a) = Accessory::from_code(code) {
                self.accessory[p] = a;
            }
            self.inserted[p] = r.bool()?;
            self.crc_error[p] = r.bool()?;
            self.motor_since[p] = r.u64()?;
            self.on_cycles[p] = r.u64()?;
            self.duty[p] = f32::from_bits(r.u32()?);
        }
        self.frame_start = r.u64()?;
        Ok(())
    }

    /// A state from before `save_ext`: the accessories stay as the host
    /// set them; the motor bookkeeping starts over at `now`.
    pub fn reset_ext(&mut self, now: u64) {
        self.inserted = [false; 4];
        self.crc_error = [false; 4];
        self.motor_since = [now; 4];
        self.on_cycles = [0; 4];
        self.frame_start = now;
        self.duty = [0.0; 4];
        for p in 0..4 {
            if self.accessory[p] != Accessory::RumblePak {
                self.rumble[p] = false;
            }
        }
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
        p.run_joybus(&mut s, 0);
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

    /// The 16-bit accessory address with its 5-bit check.
    fn addr(a: u16) -> [u8; 2] {
        (a | address_crc(a) as u16).to_be_bytes()
    }

    fn write(p: &mut Pif, port: usize, a: u16, fill: u8) -> u8 {
        let [h, l] = addr(a);
        let mut cmd = vec![0x03, h, l];
        cmd.extend([fill; 32]);
        let mut out = [0u8; 64];
        assert_eq!(p.controller(port, &cmd, &mut out), Some(1));
        out[0]
    }

    fn read(p: &mut Pif, port: usize, a: u16) -> [u8; 33] {
        let [h, l] = addr(a);
        let mut out = [0u8; 64];
        assert_eq!(p.controller(port, &[0x02, h, l], &mut out), Some(33));
        out[..33].try_into().unwrap()
    }

    fn status(p: &mut Pif, port: usize) -> u8 {
        let mut out = [0u8; 64];
        p.controller(port, &[0x00], &mut out);
        out[2]
    }

    fn rumble_pif() -> Pif {
        let mut p = Pif::new();
        p.set_accessory(0, Accessory::RumblePak, 0);
        p
    }

    /// The identify sequence: 0xFE locks the pak (reads 0), 0x80 unlocks
    /// it (reads 0x80) anywhere in 0x8000-0xBFFF, with a correct CRC.
    #[test]
    fn rumble_pak_identifies_after_unlock() {
        let mut p = rumble_pif();
        assert_eq!(write(&mut p, 0, 0x8000, 0xFE), data_crc(&[0xFE; 32]));
        let r = read(&mut p, 0, 0x8000);
        assert_eq!(&r[..32], &[0u8; 32]);
        assert_eq!(r[32], data_crc(&[0; 32]));
        write(&mut p, 0, 0x8000, 0x80);
        for a in [0x8000u16, 0x8FE0, 0xBFE0] {
            let r = read(&mut p, 0, a);
            assert_eq!(&r[..32], &[0x80u8; 32], "{a:04X}");
            assert_eq!(r[32], data_crc(&[0x80; 32]));
        }
        // Below the identify region there is nothing to read.
        assert_eq!(&read(&mut p, 0, 0x0000)[..32], &[0u8; 32]);
        // A Controller Pak never reads 0x80 there: games tell them apart.
        let mut c = Pif::new();
        write(&mut c, 0, 0x8000, 0x80);
        assert_eq!(&read(&mut c, 0, 0x8000)[..32], &[0u8; 32]);
    }

    /// Motor region 0xC000-0xFFFF: odd = on, even = off; reads report it.
    #[test]
    fn rumble_motor_follows_writes() {
        let mut p = rumble_pif();
        write(&mut p, 0, 0x8000, 0x80);
        write(&mut p, 0, 0xC000, 0x01);
        assert!(p.rumble[0]);
        assert_eq!(&read(&mut p, 0, 0xC000)[..32], &[0x01u8; 32]);
        write(&mut p, 0, 0xFFE0, 0x00);
        assert!(!p.rumble[0]);
        assert_eq!(&read(&mut p, 0, 0xC000)[..32], &[0u8; 32]);
        // Other ports are untouched.
        assert_eq!(p.rumble, [false; 4]);
    }

    /// Duty = share of the frame the motor ran, pulses inside a frame
    /// included; a motor left on runs the whole next frame.
    #[test]
    fn rumble_duty_counts_pulses_within_a_frame() {
        let mut p = rumble_pif();
        p.end_frame(1000);
        p.now = 1100;
        write(&mut p, 0, 0xC000, 1);
        p.now = 1350;
        write(&mut p, 0, 0xC000, 0);
        p.now = 1500;
        write(&mut p, 0, 0xC000, 1);
        p.now = 1750;
        write(&mut p, 0, 0xC000, 0);
        p.end_frame(2000);
        assert!((p.rumble_duty(0) - 0.5).abs() < 1e-6, "{}", p.rumble_duty(0));
        p.now = 2000;
        write(&mut p, 0, 0xC000, 1);
        p.end_frame(3000);
        assert_eq!(p.rumble_duty(0), 1.0);
        p.end_frame(4000);
        assert_eq!(p.rumble_duty(0), 1.0);
        p.now = 4000;
        write(&mut p, 0, 0xC000, 0);
        p.end_frame(5000);
        assert_eq!(p.rumble_duty(0), 0.0);
        assert_eq!(p.rumble_duty(1), 0.0);
    }

    /// No pak, or a bad address check: zeros with the complemented CRC
    /// on reads, the complemented data CRC on writes, and the address
    /// error shows in the next status.
    #[test]
    fn nothing_answers_with_complemented_crcs() {
        let mut p = Pif::new();
        p.set_accessory(0, Accessory::None, 0);
        let r = read(&mut p, 0, 0x0100);
        assert_eq!((&r[..32], r[32]), (&[0u8; 32][..], 0xFF));
        assert_eq!(write(&mut p, 0, 0x0100, 0x42), !data_crc(&[0x42; 32]));
        assert_eq!(status(&mut p, 0), 0x02);

        let mut p = Pif::new();
        let mut cmd = vec![0x03, 0x01, 0x00 | 0x1F];
        cmd.extend([0x42; 32]);
        let mut out = [0u8; 64];
        p.controller(0, &cmd, &mut out);
        assert_eq!(out[0], !data_crc(&[0x42; 32]));
        assert_eq!(p.paks[0][0x100], blank_mempak()[0x100], "bad address must not write");
        assert_eq!(status(&mut p, 0), 0x05);
        assert_eq!(status(&mut p, 0), 0x01);
    }

    /// Switching to a Rumble Pak and back keeps the Controller Pak's
    /// contents; each change reports the new pak as inserted once and
    /// stops the motor.
    #[test]
    fn switching_accessories_keeps_controller_pak_data() {
        let mut p = Pif::new();
        assert_eq!(status(&mut p, 0), 0x01);
        write(&mut p, 0, 0x0300, 0x5A);
        p.set_accessory(0, Accessory::RumblePak, 10);
        assert_eq!(status(&mut p, 0), 0x03);
        assert_eq!(status(&mut p, 0), 0x01);
        write(&mut p, 0, 0x8000, 0x80);
        write(&mut p, 0, 0xC000, 0x01);
        // Rumble writes never reach the pak's memory.
        assert_eq!(p.paks[0][0x300], 0x5A);
        p.set_accessory(0, Accessory::ControllerPak, 20);
        assert!(!p.rumble[0], "pulling the Rumble Pak stops its motor");
        assert_eq!(status(&mut p, 0), 0x03);
        assert_eq!(&read(&mut p, 0, 0x0300)[..32], &[0x5Au8; 32]);
        // Back to rumble: locked again until the game unlocks it.
        p.set_accessory(0, Accessory::RumblePak, 30);
        assert_eq!(&read(&mut p, 0, 0x8000)[..32], &[0u8; 32]);
        p.set_accessory(0, Accessory::None, 40);
        assert_eq!(status(&mut p, 0), 0x02);
        assert_eq!(p.paks[0][0x31F], 0x5A);
    }

    /// The appended accessory state round-trips; a state without it
    /// keeps the host's accessories and restarts the bookkeeping.
    #[test]
    fn accessory_state_round_trips() {
        let mut p = rumble_pif();
        p.set_accessory(2, Accessory::None, 0);
        write(&mut p, 0, 0x8000, 0x80);
        p.now = 500;
        write(&mut p, 0, 0xC000, 1);
        p.end_frame(1000);
        let mut w = Writer::new();
        p.save(&mut w);
        p.save_ext(&mut w);
        let mut q = Pif::new();
        let mut r = Reader::new(&w.buf);
        q.load(&mut r).unwrap();
        q.load_ext(&mut r).unwrap();
        assert_eq!(q.accessory, p.accessory);
        assert!(q.rumble[0]);
        assert_eq!(q.rumble_duty(0), 0.5);
        assert_eq!(&read(&mut q, 0, 0x8000)[..32], &[0x80u8; 32]);
        q.end_frame(2000);
        assert_eq!(q.rumble_duty(0), 1.0);

        // Old format: no extension.
        let mut w = Writer::new();
        p.save(&mut w);
        let mut q = Pif::new();
        let mut r = Reader::new(&w.buf);
        q.load(&mut r).unwrap();
        q.reset_ext(7000);
        assert_eq!(q.accessory, [Accessory::ControllerPak; 4]);
        assert!(!q.rumble[0], "no motor without a Rumble Pak");
        q.end_frame(8000);
        assert_eq!(q.rumble_duty(0), 0.0);
    }
}
