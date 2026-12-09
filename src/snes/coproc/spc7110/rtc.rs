//! Epson RTC-4513: sixteen 4-bit registers behind a serial port.
//! A transfer is CE high, a command nibble (3 = write, C = read), a
//! start index, then data nibbles with the index auto-incrementing.

use aruan_snap::{Reader, Result, Writer};

const SEC_LO: usize = 0;
const MIN_LO: usize = 2;
const HOUR_LO: usize = 4;
const DAY_LO: usize = 6;
const MON_LO: usize = 8;
const YEAR_LO: usize = 0xA;
const WEEK: usize = 0xC;
const CTL_D: usize = 0xD;
const CTL_F: usize = 0xF;

/// Bits of each register that hold data (WRAP bits come from `wrap`).
const MASK: [u8; 16] = [
    0xF, 0x7, 0xF, 0x7, 0xF, 0x7, 0xF, 0x7, 0xF, 0x7, 0xF, 0xF, 0x7, 0xF, 0xF, 0xF,
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Command,
    Index,
    Read,
    Write,
    Idle,
}

#[derive(Clone)]
pub struct Rtc {
    pub regs: [u8; 16],
    ce: bool,
    phase: Phase,
    index: usize,
    /// Time advanced while the chip was selected.
    wrap: bool,
    /// Master clocks per second, and those accumulated toward the next tick.
    rate: u64,
    acc: u64,
}

fn bcd(v: u8) -> u8 {
    (v >> 4) * 10 + (v & 0xF)
}

fn to_bcd(v: u8) -> u8 {
    (v / 10) << 4 | v % 10
}

fn days_in(month: u8, year: u8) -> u8 {
    match month {
        2 if year % 4 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

impl Rtc {
    pub fn new(rate: u64) -> Self {
        let mut r = Rtc {
            regs: [0; 16],
            ce: false,
            phase: Phase::Idle,
            index: 0,
            wrap: false,
            rate,
            acc: 0,
        };
        // Running, 24-hour mode, 2000-01-01 (a Saturday) until set.
        r.regs[CTL_F] = 0x6;
        r.set(DAY_LO, 0x01, 0x3);
        r.set(MON_LO, 0x01, 0x1);
        r.regs[WEEK] = 5;
        r
    }

    /// A BCD field spread over a low and a high nibble.
    fn get(&self, lo: usize, hi_mask: u8) -> u8 {
        self.regs[lo] | (self.regs[lo + 1] & hi_mask) << 4
    }

    fn set(&mut self, lo: usize, v: u8, hi_mask: u8) {
        self.regs[lo] = v & 0xF;
        self.regs[lo + 1] = self.regs[lo + 1] & !hi_mask | (v >> 4) & hi_mask;
    }

    fn h24(&self) -> bool {
        self.regs[CTL_F] & 4 != 0
    }

    /// Hours as 0-23.
    fn hour(&self) -> u8 {
        if self.h24() {
            bcd(self.get(HOUR_LO, 0x3))
        } else {
            let h = bcd(self.get(HOUR_LO, 0x1)) % 12;
            h + if self.regs[HOUR_LO + 1] & 4 != 0 {
                12
            } else {
                0
            }
        }
    }

    fn set_hour(&mut self, h: u8) {
        if self.h24() {
            self.set(HOUR_LO, to_bcd(h), 0x3);
            self.regs[HOUR_LO + 1] &= !4;
        } else {
            let h12 = if h % 12 == 0 { 12 } else { h % 12 };
            self.set(HOUR_LO, to_bcd(h12), 0x3);
            self.regs[HOUR_LO + 1] = self.regs[HOUR_LO + 1] & !4 | if h >= 12 { 4 } else { 0 };
        }
    }

    fn running(&self) -> bool {
        // STOP=1 means run; RESET and HOLD freeze it.
        self.regs[CTL_F] & 2 != 0 && self.regs[CTL_F] & 1 == 0 && self.regs[CTL_D] & 1 == 0
    }

    /// Advance by one second.
    pub fn tick(&mut self) {
        if !self.running() {
            return;
        }
        if self.ce {
            self.wrap = true;
        }
        let s = bcd(self.get(SEC_LO, 0x7)) + 1;
        if s < 60 {
            self.set(SEC_LO, to_bcd(s), 0x7);
            return;
        }
        self.set(SEC_LO, 0, 0x7);
        self.minute_up();
    }

    fn minute_up(&mut self) {
        let m = bcd(self.get(MIN_LO, 0x7)) + 1;
        if m < 60 {
            self.set(MIN_LO, to_bcd(m), 0x7);
            return;
        }
        self.set(MIN_LO, 0, 0x7);
        let h = self.hour() + 1;
        if h < 24 {
            self.set_hour(h);
            return;
        }
        self.set_hour(0);
        self.regs[WEEK] = ((self.regs[WEEK] & 7) + 1) % 7;
        // With the calendar off the date nibbles are user RAM.
        if self.regs[CTL_D] & 2 == 0 {
            return;
        }
        let year = bcd(self.get(YEAR_LO, 0xF));
        let month = bcd(self.get(MON_LO, 0x1)).clamp(1, 12);
        let day = bcd(self.get(DAY_LO, 0x3)) + 1;
        if day <= days_in(month, year) {
            self.set(DAY_LO, to_bcd(day), 0x3);
            return;
        }
        self.set(DAY_LO, 1, 0x3);
        if month < 12 {
            self.set(MON_LO, to_bcd(month + 1), 0x1);
            return;
        }
        self.set(MON_LO, 1, 0x1);
        self.set(YEAR_LO, to_bcd((year + 1) % 100), 0xF);
    }

    /// Run `clocks` master clocks.
    pub fn advance(&mut self, clocks: u64) {
        self.acc += clocks;
        while self.acc >= self.rate {
            self.acc -= self.rate;
            self.tick();
        }
    }

    /// Set the clock to a calendar time (24-hour, two-digit year).
    pub fn set_time(
        &mut self,
        year: u8,
        month: u8,
        day: u8,
        weekday: u8,
        hour: u8,
        min: u8,
        sec: u8,
    ) {
        self.set(YEAR_LO, to_bcd(year % 100), 0xF);
        self.set(MON_LO, to_bcd(month), 0x1);
        self.set(DAY_LO, to_bcd(day), 0x3);
        self.regs[WEEK] = weekday % 7;
        self.set_hour(hour);
        self.set(MIN_LO, to_bcd(min), 0x7);
        self.set(SEC_LO, to_bcd(sec), 0x7);
    }

    pub fn select(&mut self, on: bool) {
        if on && !self.ce {
            self.phase = Phase::Command;
        }
        if !on && self.ce {
            self.phase = Phase::Idle;
            self.wrap = false;
            // RESET and TEST clear when deselected.
            self.regs[CTL_F] &= !0x9;
        }
        self.ce = on;
    }

    pub fn ce(&self) -> bool {
        self.ce
    }

    pub fn read(&mut self) -> u8 {
        if self.phase != Phase::Read {
            return 0;
        }
        let i = self.index;
        self.index = (i + 1) & 0xF;
        let mut v = self.regs[i];
        if matches!(i, 3 | 5 | 7 | 9 | WEEK) && self.wrap {
            v |= 8;
        }
        v
    }

    pub fn write(&mut self, v: u8) {
        let v = v & 0xF;
        match self.phase {
            Phase::Command => {
                self.phase = match v {
                    0x3 => Phase::Index,
                    0xC => Phase::Index,
                    _ => Phase::Idle,
                };
                self.index = if v == 0xC { 0x10 } else { 0 };
            }
            Phase::Index => {
                // `index` carries the read flag in bit 4 until the index lands.
                self.phase = if self.index & 0x10 != 0 {
                    Phase::Read
                } else {
                    Phase::Write
                };
                self.index = v as usize;
            }
            Phase::Write => {
                let i = self.index;
                self.index = (i + 1) & 0xF;
                self.regs[i] = v & MASK[i];
                match i {
                    // 30-second adjust: round to the nearest minute.
                    CTL_D if v & 8 != 0 => {
                        let s = bcd(self.get(SEC_LO, 0x7));
                        self.set(SEC_LO, 0, 0x7);
                        if s >= 30 {
                            self.minute_up();
                        }
                        self.regs[CTL_D] &= !8;
                    }
                    CTL_F if v & 1 != 0 => self.set(SEC_LO, 0, 0x7),
                    _ => {}
                }
            }
            Phase::Read | Phase::Idle => {}
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.regs);
        w.bool(self.ce);
        w.u8(match self.phase {
            Phase::Command => 0,
            Phase::Index => 1,
            Phase::Read => 2,
            Phase::Write => 3,
            Phase::Idle => 4,
        });
        w.u8(self.index as u8);
        w.bool(self.wrap);
        w.u64(self.acc);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.regs)?;
        self.ce = r.bool()?;
        self.phase = match r.u8()? {
            0 => Phase::Command,
            1 => Phase::Index,
            2 => Phase::Read,
            3 => Phase::Write,
            _ => Phase::Idle,
        };
        self.index = r.u8()? as usize & 0x1F;
        self.wrap = r.bool()?;
        self.acc = r.u64()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_all(r: &mut Rtc) -> Vec<u8> {
        r.select(true);
        r.write(0xC);
        r.write(0);
        let v = (0..16).map(|_| r.read()).collect();
        r.select(false);
        v
    }

    #[test]
    fn serial_write_then_read() {
        let mut r = Rtc::new(100);
        r.select(true);
        r.write(0x3);
        r.write(0x0);
        // 12:34:56 (24h): seconds, minutes, hours low/high.
        for n in [6, 5, 4, 3, 2, 1] {
            r.write(n);
        }
        r.select(false);
        let v = read_all(&mut r);
        assert_eq!(&v[..6], &[6, 5, 4, 3, 2, 1]);
        assert_eq!(v[CTL_F], 0x6);
    }

    #[test]
    fn index_wraps_and_ticks_carry_through_the_calendar() {
        let mut r = Rtc::new(10);
        r.regs[CTL_D] = 2; // calendar on
        r.set_time(99, 12, 31, 6, 23, 59, 59);
        r.advance(10);
        let v = read_all(&mut r);
        assert_eq!(
            &v[..0xD],
            &[0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
            "rolls to 2000-01-01 00:00:00 (weekday 0)"
        );
        // Leap day.
        r.set_time(4, 2, 28, 0, 23, 59, 59);
        r.advance(10);
        assert_eq!((r.get(DAY_LO, 3), r.get(MON_LO, 1)), (0x29, 0x02));
        // 12-hour mode: 11:59:59 PM -> 12:00:00 AM.
        r.regs[CTL_F] = 0x2;
        r.set_time(4, 3, 1, 0, 23, 59, 59);
        assert_eq!((r.get(HOUR_LO, 1), r.regs[HOUR_LO + 1] & 4), (0x11, 4));
        r.advance(10);
        assert_eq!((r.get(HOUR_LO, 1), r.regs[HOUR_LO + 1] & 4), (0x12, 0));
        // Read index wraps from F to 0.
        r.select(true);
        r.write(0xC);
        r.write(0xF);
        assert_eq!(r.read(), 0x2);
        assert_eq!(r.read(), r.regs[0]);
    }

    #[test]
    fn stop_and_wrap_flags() {
        let mut r = Rtc::new(10);
        r.regs[CTL_F] = 0x4; // stopped
        r.advance(50);
        assert_eq!(r.regs[SEC_LO], 0);
        r.regs[CTL_F] = 0x6;
        r.select(true);
        r.write(0xC);
        r.write(0x3);
        r.advance(10);
        assert_eq!(r.read() & 8, 8, "WRAP after a tick while selected");
        r.select(false);
        assert!(!r.wrap);
    }
}
