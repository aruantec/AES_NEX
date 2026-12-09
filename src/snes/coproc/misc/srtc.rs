//! Sharp S-RTC (Dai Kaiju Monogatari II): a 4-bit serial clock at
//! $2800 (read) / $2801 (write). 0Eh opens a command, 0Dh ends it and
//! starts a read; command 00h takes a 12-digit time. Reads return 0Fh
//! then 13 digits: seconds, minutes, hours, day (BCD pairs, low digit
//! first), month (hex), year (BCD), century (9 = 19xx, 10 = 20xx), and
//! the day of the week. Time is the host clock (UTC) plus the offset
//! the game set, kept with the battery data.

use super::super::{CartMem, Coprocessor};
use aruan_snap::{Reader, Result, Writer};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Idle,
    Command,
    Write,
    Read,
}

pub struct Srtc {
    mode: Mode,
    /// Read: -1 = the 0Fh marker next; write: digits received.
    index: i32,
    digits: [u8; 13],
    /// Seconds added to the host clock.
    offset: i64,
    /// Fixed host time (tests); None = the system clock.
    fixed: Option<i64>,
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, d)
}

/// Seconds since 1970 as the chip's 13 digits.
fn to_digits(t: i64) -> [u8; 13] {
    let days = t.div_euclid(86_400);
    let s = t.rem_euclid(86_400);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, sec) = (s / 3600, s / 60 % 60, s % 60);
    let y = y.clamp(1900, 2099);
    let wd = (days + 4).rem_euclid(7); // 1970-01-01 was a Thursday; 0 = Sunday
    let mut v = [0u8; 13];
    for (k, x) in [sec, mi, h, d].into_iter().enumerate() {
        v[k * 2] = (x % 10) as u8;
        v[k * 2 + 1] = (x / 10) as u8;
    }
    v[8] = mo as u8;
    v[9] = (y % 10) as u8;
    v[10] = (y / 10 % 10) as u8;
    v[11] = (y / 100 - 10) as u8;
    v[12] = wd as u8;
    v
}

fn from_digits(v: &[u8]) -> i64 {
    let pair = |k: usize| (v[k] as i64 % 10) + (v[k + 1] as i64 % 10) * 10;
    let year = 1000 + v[11] as i64 * 100 + pair(9);
    let month = (v[8] as i64).clamp(1, 12);
    let day = pair(6).clamp(1, 31);
    days_from_civil(year, month, day) * 86_400 + pair(4) * 3600 + pair(2) * 60 + pair(0)
}

impl Srtc {
    pub fn new() -> Srtc {
        Srtc {
            mode: Mode::Idle,
            index: -1,
            digits: [0; 13],
            offset: 0,
            fixed: None,
        }
    }

    fn now(&self) -> i64 {
        let host = self.fixed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0)
        });
        host + self.offset
    }

    fn port(addr: u32) -> Option<u16> {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        (bank & 0x40 == 0 && (a == 0x2800 || a == 0x2801)).then_some(a)
    }
}

impl Coprocessor for Srtc {
    fn read(&mut self, addr: u32, _mem: &mut CartMem) -> Option<u8> {
        if Self::port(addr)? != 0x2800 {
            return None;
        }
        if self.mode != Mode::Read {
            return Some(0x00);
        }
        if self.index < 0 {
            self.digits = to_digits(self.now());
            self.index = 0;
            return Some(0x0F);
        }
        let v = self.digits[self.index as usize];
        self.index += 1;
        if self.index >= 13 {
            self.index = -1;
        }
        Some(v)
    }

    fn write(&mut self, addr: u32, v: u8, _mem: &mut CartMem) -> bool {
        match Self::port(addr) {
            Some(0x2801) => {}
            Some(_) => return true,
            None => return false,
        }
        let v = v & 0x0F;
        match v {
            0x0D => {
                self.mode = Mode::Read;
                self.index = -1;
            }
            0x0E => self.mode = Mode::Command,
            _ => match self.mode {
                Mode::Command => {
                    self.mode = if v == 0x00 { Mode::Write } else { Mode::Idle };
                    self.index = 0;
                }
                Mode::Write if self.index < 12 => {
                    self.digits[self.index as usize] = v;
                    self.index += 1;
                    if self.index == 12 {
                        let host = self.now() - self.offset;
                        self.offset = from_digits(&self.digits) - host;
                    }
                }
                _ => {}
            },
        }
        true
    }

    fn catch_up(&mut self, _master: u64, _mem: &mut CartMem) {}

    fn reset(&mut self) {
        self.mode = Mode::Idle;
        self.index = -1;
    }

    fn battery(&self) -> Option<Vec<u8>> {
        Some(self.offset.to_le_bytes().to_vec())
    }

    fn set_battery(&mut self, data: &[u8]) {
        if let Some(b) = data.get(..8) {
            self.offset = i64::from_le_bytes(b.try_into().unwrap());
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u8(self.mode as u8);
        w.i32(self.index);
        w.bytes(&self.digits);
        w.u64(self.offset as u64);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.mode = match r.u8()? {
            1 => Mode::Command,
            2 => Mode::Write,
            3 => Mode::Read,
            _ => Mode::Idle,
        };
        self.index = r.i32()?.clamp(-1, 12);
        r.bytes_into(&mut self.digits)?;
        self.offset = r.u64()? as i64;
        Ok(())
    }

    fn describe(&self) -> String {
        "S-RTC".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read13(r: &mut Srtc, mem: &mut CartMem) -> Vec<u8> {
        assert_eq!(r.read(0x2800, mem), Some(0x0F));
        (0..13).map(|_| r.read(0x2800, mem).unwrap()).collect()
    }

    #[test]
    fn calendar() {
        // 2024-02-29 13:45:07 UTC, a Thursday
        let t = days_from_civil(2024, 2, 29) * 86_400 + 13 * 3600 + 45 * 60 + 7;
        assert_eq!(t, 1_709_214_307);
        assert_eq!(to_digits(t), [7, 0, 5, 4, 3, 1, 9, 2, 2, 4, 2, 10, 4]);
        assert_eq!(from_digits(&to_digits(t)), t);
        assert_eq!(
            civil_from_days(days_from_civil(1999, 12, 31)),
            (1999, 12, 31)
        );
    }

    #[test]
    fn set_and_read_time() {
        let mut r = Srtc::new();
        r.fixed = Some(1_000_000_000);
        let mut sram = vec![];
        let mut mem = CartMem {
            rom: &[],
            sram: &mut sram,
        };
        // Set 1996-05-17 08:30:00.
        let time = [0, 0, 0, 3, 8, 0, 7, 1, 5, 6, 9, 9];
        for v in [0x0E, 0x04, 0x0D, 0x0E, 0x00]
            .into_iter()
            .chain(time)
            .chain([0x0D])
        {
            assert!(r.write(0x2801, v, &mut mem));
        }
        let d = read13(&mut r, &mut mem);
        assert_eq!(&d[..12], &time);
        assert_eq!(d[12], 5, "a Friday");
        // Ten seconds later, read again (the marker re-latches).
        r.fixed = Some(1_000_000_010);
        let d = read13(&mut r, &mut mem);
        assert_eq!(&d[..2], &[0, 1]);
        // The offset rides in the battery data and the savestate.
        let mut s = Srtc::new();
        s.fixed = Some(1_000_000_010);
        s.set_battery(&r.battery().unwrap());
        s.write(0x2801, 0x0D, &mut mem);
        assert_eq!(
            &read13(&mut s, &mut mem)[..12],
            &[0, 1, 0, 3, 8, 0, 7, 1, 5, 6, 9, 9]
        );
        let mut w = Writer::new();
        r.save(&mut w);
        let mut t = Srtc::new();
        t.fixed = r.fixed;
        t.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(t.read(0x2800, &mut mem), Some(0x0F));
        assert_eq!(r.read(0x2900, &mut mem), None);
    }
}
