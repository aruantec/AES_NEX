//! The Game Pak GPIO port (80000C4h data, C6h direction, C8h control)
//! with the S-3511 real-time clock on it: bit 0 = SCK, bit 1 = SIO,
//! bit 2 = CS (GBATEK "GBA Cart I/O Port" / "Real-Time Clock").
//!
//! Serial protocol: CS high starts a transfer; data bits go LSB first,
//! the CPU sets SIO while SCK is low and the chip samples it on the
//! rising edge; the chip puts its own bits out on the falling edge. The
//! command byte's fixed code is 0110 — GBA games send the command MSB
//! first (code in bits 7-4, register in 3-1, read flag in bit 0); the LSB
//! first form (code in bits 3-0) is accepted too.

use aruan_snap::{Reader, Writer};

pub struct Rtc {
    /// GPIO registers.
    pub data: u8,
    pub dir: u8,
    pub readable: bool,
    /// Pin levels driven by the chip.
    sio_out: u8,
    cs: bool,
    sck: bool,
    /// Bits shifted in (command, then written data).
    shift: u8,
    nbits: u32,
    cmd: Option<(u8, bool)>,
    /// Bytes to send (read) or received (write) for the register.
    buf: [u8; 7],
    pos: usize,
    len: usize,
    /// Control register (bit 6 = 24-hour mode).
    pub control: u8,
    /// Seconds added to the host clock (Unix time) for the chip's time.
    pub offset: i64,
}

impl Default for Rtc {
    fn default() -> Self {
        Self::new()
    }
}

/// Register numbers in the MSB-first command form.
const REG_RESET: u8 = 0;
const REG_CONTROL: u8 = 1;
const REG_DATETIME: u8 = 2;
const REG_TIME: u8 = 3;
const REG_IRQ: u8 = 6;

fn bcd(v: u32) -> u8 {
    ((v / 10) << 4 | v % 10) as u8
}

/// Civil date of a day count since 1970-01-01 (proleptic Gregorian).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + (m <= 2) as i64;
    (y, m, d)
}

impl Rtc {
    pub fn new() -> Rtc {
        Rtc {
            data: 0,
            dir: 0,
            readable: false,
            sio_out: 0,
            cs: false,
            sck: false,
            shift: 0,
            nbits: 0,
            cmd: None,
            buf: [0; 7],
            pos: 0,
            len: 0,
            control: 0x40,
            offset: 0,
        }
    }

    /// Year, month, day, day of week (0 = Monday), hour, minute, second.
    fn now(&self) -> [u32; 7] {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64)
            + self.offset;
        let days = secs.div_euclid(86_400);
        let t = secs.rem_euclid(86_400) as u32;
        let (y, m, d) = civil(days);
        // 1970-01-01 was a Thursday (3 with Monday = 0).
        let wd = (days + 3).rem_euclid(7) as u32;
        [(y.rem_euclid(100)) as u32, m, d, wd, t / 3600, t / 60 % 60, t % 60]
    }

    fn hour(&self, h: u32) -> u8 {
        let pm = if h >= 12 { 0x80 } else { 0 };
        if self.control & 0x40 != 0 {
            bcd(h) | pm
        } else {
            bcd(h % 12) | pm
        }
    }

    fn start(&mut self, reg: u8, read: bool) {
        self.pos = 0;
        self.len = match reg {
            REG_CONTROL => 1,
            REG_DATETIME => 7,
            REG_TIME => 3,
            _ => 0,
        };
        match reg {
            REG_RESET => self.control = 0,
            REG_IRQ => {}
            _ => {}
        }
        if read {
            let t = self.now();
            match reg {
                REG_CONTROL => self.buf[0] = self.control,
                REG_DATETIME => {
                    self.buf = [bcd(t[0]), bcd(t[1]), bcd(t[2]), t[3] as u8, self.hour(t[4]), bcd(t[5]), bcd(t[6])];
                }
                REG_TIME => {
                    let h = self.hour(t[4]);
                    self.buf[..3].copy_from_slice(&[h, bcd(t[5]), bcd(t[6])]);
                }
                _ => {}
            }
        }
    }

    /// CPU write to the data register (only output pins change).
    pub fn write_data(&mut self, v: u8) {
        let v = (v & self.dir) | (self.data & !self.dir);
        self.data = v & 0xF;
        let (sck, sio, cs) = (v & 1 != 0, (v >> 1) & 1, v & 4 != 0);
        if !cs {
            self.cs = false;
            self.cmd = None;
            self.nbits = 0;
            self.shift = 0;
            self.sck = sck;
            return;
        }
        if !self.cs {
            self.cs = true;
            self.sck = sck;
            return;
        }
        let rising = sck && !self.sck;
        let falling = !sck && self.sck;
        self.sck = sck;
        match self.cmd {
            Some((_, true)) => {
                if falling && self.pos < self.len {
                    let byte = self.buf[self.pos];
                    self.sio_out = (byte >> self.nbits) & 1;
                    self.nbits += 1;
                    if self.nbits == 8 {
                        self.nbits = 0;
                        self.pos += 1;
                    }
                }
            }
            _ if rising => {
                self.shift |= sio << self.nbits;
                self.nbits += 1;
                if self.nbits < 8 {
                    return;
                }
                let b = self.shift;
                self.nbits = 0;
                self.shift = 0;
                match self.cmd {
                    None => {
                        // MSB-first command: first bit received = bit 7.
                        let msb = b.reverse_bits();
                        let (reg, read) = if msb >> 4 == 0b0110 {
                            ((msb >> 1) & 7, msb & 1 != 0)
                        } else if b & 0xF == 0b0110 {
                            ((b >> 4) & 7, b >> 7 != 0)
                        } else {
                            return;
                        };
                        self.cmd = Some((reg, read));
                        self.start(reg, read);
                    }
                    Some((reg, false)) => {
                        if self.pos < self.len {
                            self.buf[self.pos] = b;
                            self.pos += 1;
                        }
                        if reg == REG_CONTROL && self.pos == 1 {
                            self.control = b & 0x6A;
                        }
                    }
                    Some((_, true)) => {}
                }
            }
            _ => {}
        }
    }

    /// Data register as the CPU reads it: output pins as written, input
    /// pins from the chip.
    pub fn read_data(&self) -> u8 {
        let chip = self.sio_out << 1;
        (self.data & self.dir) | (chip & !self.dir) & 0xF
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.data);
        w.u8(self.dir);
        w.bool(self.readable);
        w.u8(self.sio_out);
        w.bool(self.cs);
        w.bool(self.sck);
        w.u8(self.shift);
        w.u32(self.nbits);
        w.u8(self.cmd.map_or(0xFF, |(r, rd)| r << 1 | rd as u8));
        w.bytes(&self.buf);
        w.u32(self.pos as u32);
        w.u32(self.len as u32);
        w.u8(self.control);
    }

    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        self.data = r.u8()?;
        self.dir = r.u8()?;
        self.readable = r.bool()?;
        self.sio_out = r.u8()?;
        self.cs = r.bool()?;
        self.sck = r.bool()?;
        self.shift = r.u8()?;
        self.nbits = r.u32()?;
        let c = r.u8()?;
        self.cmd = (c != 0xFF).then_some((c >> 1, c & 1 != 0));
        r.bytes_into(&mut self.buf)?;
        self.pos = r.u32()? as usize;
        self.len = r.u32()? as usize;
        self.control = r.u8()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Clock one byte out of the CPU, LSB first.
    fn send(r: &mut Rtc, b: u8) {
        for i in 0..8 {
            let sio = (b >> i) & 1;
            r.write_data(4 | sio << 1);
            r.write_data(4 | sio << 1 | 1);
        }
    }

    fn recv(r: &mut Rtc) -> u8 {
        let mut b = 0;
        for i in 0..8 {
            r.write_data(4);
            r.write_data(5);
            b |= ((r.read_data() >> 1) & 1) << i;
        }
        b
    }

    #[test]
    fn reads_the_date_through_the_serial_port() {
        let mut r = Rtc::new();
        r.dir = 0b111;
        // 2001-02-03 04:05:06 UTC (a Saturday).
        let target = 981_173_106i64;
        let host = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
        r.offset = target - host;
        r.write_data(1);
        r.write_data(5);
        // Command 0x65: MSB first = 0110 010 1 (date/time, read). The
        // CPU clocks the command's bit 7 out first.
        send(&mut r, 0x65u8.reverse_bits());
        r.dir = 0b101;
        let mut got = [0u8; 7];
        for b in got.iter_mut() {
            *b = recv(&mut r);
        }
        assert_eq!(&got[..4], &[0x01, 0x02, 0x03, 5]);
        assert_eq!(got[4] & 0x3F, 0x04);
        assert_eq!(&got[5..], &[0x05, 0x06]);
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(11_016), (2000, 2, 29));
    }
}
