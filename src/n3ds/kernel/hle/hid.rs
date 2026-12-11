//! "hid:USER" / "hid:SPVR" — buttons, circle pad, touch screen and motion
//! sensors through the shared memory rings of 3dbrew "HID Shared Memory".

use super::{Ctx, Service};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::object::{ObjId, ResetType, read_obj, write_obj};
use crate::n3ds::kernel::state::Kernel;
use crate::n3ds::kernel::vm::perm;
use aruan_snap::{Reader, Writer};
use std::any::Any;

/// PAD state bits.
pub mod button {
    pub const A: u32 = 1 << 0;
    pub const B: u32 = 1 << 1;
    pub const SELECT: u32 = 1 << 2;
    pub const START: u32 = 1 << 3;
    pub const RIGHT: u32 = 1 << 4;
    pub const LEFT: u32 = 1 << 5;
    pub const UP: u32 = 1 << 6;
    pub const DOWN: u32 = 1 << 7;
    pub const R: u32 = 1 << 8;
    pub const L: u32 = 1 << 9;
    pub const X: u32 = 1 << 10;
    pub const Y: u32 = 1 << 11;
}

/// The console's inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inputs {
    /// PAD bits (see [`button`]).
    pub buttons: u32,
    /// Circle pad, about -0x9C..0x9C each axis (+y = up).
    pub circle: (i16, i16),
    /// Touch point in pixels (320x240 bottom screen), None = untouched.
    pub touch: Option<(u16, u16)>,
    pub accel: [i16; 3],
    pub gyro: [i16; 3],
    /// 3D slider 0.0..1.0.
    pub slider: f32,
}

impl Default for Inputs {
    fn default() -> Self {
        Inputs {
            buttons: 0,
            circle: (0, 0),
            touch: None,
            // Resting flat: gravity on the Y axis.
            accel: [0, -0x200, 0],
            gyro: [0; 3],
            slider: 0.0,
        }
    }
}

const PAD: u32 = 0x0;
const TOUCH: u32 = 0xA8;
const ACCEL: u32 = 0x108;
const GYRO: u32 = 0x158;

#[derive(Default)]
pub struct Hid {
    pub shm: Option<ObjId>,
    events: Vec<ObjId>,
    accel_on: bool,
    gyro_on: bool,
    last_buttons: u32,
    pub updates: u64,
}

impl Hid {
    fn ensure(&mut self, k: &mut Kernel) -> Option<ObjId> {
        if self.shm.is_none() {
            let s = k.new_shared_memory(0x1000, perm::R, "hid")?;
            self.shm = Some(s);
            for i in 0..5 {
                let name = [
                    "hid pad 0",
                    "hid pad 1",
                    "hid accel",
                    "hid gyro",
                    "hid debugpad",
                ][i];
                self.events.push(k.new_event(ResetType::OneShot, name));
            }
        }
        self.shm
    }

    /// Advance a ring: tick fields when entry 0 is (re)written, the index.
    fn ring(k: &mut Kernel, shm: ObjId, base: u32, entries: u32) -> u32 {
        let idx = (k.shm_read32(shm, base + 0x10) + 1) % entries;
        if idx == 0 {
            let old = k.shm_read32(shm, base) as u64 | (k.shm_read32(shm, base + 4) as u64) << 32;
            k.shm_write64(shm, base + 8, old);
            k.shm_write64(shm, base, k.time);
        }
        k.shm_write32(shm, base + 0x10, idx);
        idx
    }

    /// One HID update: pad + touch (every call), motion when enabled.
    pub fn update(&mut self, k: &mut Kernel, inp: &Inputs) {
        let Some(shm) = self.shm else {
            return;
        };
        self.updates += 1;
        let (cx, cy) = inp.circle;
        let mut pad = inp.buttons & 0x0FFF;
        if cx >= 41 {
            pad |= 1 << 28;
        }
        if cx <= -41 {
            pad |= 1 << 29;
        }
        if cy >= 41 {
            pad |= 1 << 30;
        }
        if cy <= -41 {
            pad |= 1 << 31;
        }
        let pressed = pad & !self.last_buttons;
        let released = self.last_buttons & !pad;
        self.last_buttons = pad;
        let i = Self::ring(k, shm, PAD, 8);
        k.shm_write32(shm, PAD + 0x18, inp.slider.to_bits());
        k.shm_write32(shm, PAD + 0x1C, pad & 0x0FFF);
        let circle = (cx as u16 as u32) | (cy as u16 as u32) << 16;
        k.shm_write32(shm, PAD + 0x20, circle);
        let e = PAD + 0x28 + i * 0x10;
        k.shm_write32(shm, e, pad);
        k.shm_write32(shm, e + 4, pressed);
        k.shm_write32(shm, e + 8, released);
        k.shm_write32(shm, e + 12, circle);

        let i = Self::ring(k, shm, TOUCH, 8);
        let (x, y, valid) = match inp.touch {
            Some((x, y)) => (x.min(319), y.min(239), 1),
            None => (0, 0, 0),
        };
        k.shm_write32(
            shm,
            TOUCH + 0x18,
            (x as u32 * 4096 / 320) | (y as u32 * 4096 / 240) << 16,
        );
        k.shm_write32(shm, TOUCH + 0x1C, valid);
        let e = TOUCH + 0x20 + i * 8;
        k.shm_write32(shm, e, x as u32 | (y as u32) << 16);
        k.shm_write32(shm, e + 4, valid);

        if self.accel_on {
            let i = Self::ring(k, shm, ACCEL, 8);
            for (j, v) in inp.accel.iter().enumerate() {
                k.shm_write16(shm, ACCEL + 0x18 + j as u32 * 2, *v as u16);
                k.shm_write16(shm, ACCEL + 0x20 + i * 6 + j as u32 * 2, *v as u16);
            }
            k.signal_event(self.events[2]);
        }
        if self.gyro_on {
            let i = Self::ring(k, shm, GYRO, 32);
            for (j, v) in inp.gyro.iter().enumerate() {
                k.shm_write16(shm, GYRO + 0x18 + j as u32 * 2, *v as u16);
                k.shm_write16(shm, GYRO + 0x20 + i * 6 + j as u32 * 2, *v as u16);
            }
            k.signal_event(self.events[3]);
        }
        k.signal_event(self.events[0]);
        k.signal_event(self.events[1]);
    }
}

impl Service for Hid {
    fn name(&self) -> &str {
        "hid"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetIPCHandles
            0x000A => {
                let Some(shm) = self.ensure(ctx.k) else {
                    return Some(Reply::new(req, 0xC860_180A));
                };
                let mut v = vec![shm];
                v.extend_from_slice(&self.events);
                r.copy(v);
            }
            // EnableAccelerometer / DisableAccelerometer
            0x0011 => self.accel_on = true,
            0x0012 => self.accel_on = false,
            // EnableGyroscopeLow / DisableGyroscopeLow
            0x0013 => self.gyro_on = true,
            0x0014 => self.gyro_on = false,
            // GetGyroscopeLowRawToDpsCoefficient
            0x0015 => {
                r.push(14.375f32.to_bits());
            }
            // GetGyroscopeLowCalibrateParam: per axis zero / +scale / -scale.
            0x0016 => {
                let v: [i16; 10] = [0, 6700, -6700, 0, 6700, -6700, 0, 6700, -6700, 0];
                for p in v.chunks(2) {
                    r.push(p[0] as u16 as u32 | (p[1] as u16 as u32) << 16);
                }
            }
            // GetSoundVolume
            0x0017 => {
                r.push(0x3F);
            }
            _ => return None,
        }
        Some(r)
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        write_obj(w, self.shm);
        w.u32s(&self.events);
        w.bool(self.accel_on);
        w.bool(self.gyro_on);
        w.u32(self.last_buttons);
        w.u64(self.updates);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.shm = read_obj(r)?;
        self.events = r.u32s()?;
        self.accel_on = r.bool()?;
        self.gyro_on = r.bool()?;
        self.last_buttons = r.u32()?;
        self.updates = r.u64()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::gx::RecordingGx;
    use crate::n3ds::kernel::hle::testing::call;
    use crate::n3ds::kernel::ipc::{Out, header};

    #[test]
    fn pad_and_touch_rings() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut h = Hid::default();
        let r = call(&mut h, &mut k, &mut gx, 0, &[header(0xA, 0, 0)]);
        assert!(matches!(&r.translate[0], Out::Copy(v) if v.len() == 6));
        let shm = h.shm.unwrap();
        let mut i = Inputs {
            buttons: button::A,
            circle: (100, 0),
            ..Default::default()
        };
        k.time = 1234;
        h.update(&mut k, &i);
        let idx = k.shm_read32(shm, 0x10);
        let e = 0x28 + idx * 0x10;
        assert_eq!(
            k.shm_read32(shm, e),
            button::A | 1 << 28,
            "A + circle right"
        );
        assert_eq!(
            k.shm_read32(shm, e + 4),
            button::A | 1 << 28,
            "newly pressed"
        );
        i.buttons = 0;
        i.touch = Some((10, 20));
        h.update(&mut k, &i);
        let idx = k.shm_read32(shm, 0x10);
        assert_eq!(
            k.shm_read32(shm, 0x28 + idx * 0x10 + 8),
            button::A,
            "released"
        );
        let t = k.shm_read32(shm, 0xA8 + 0x10);
        assert_eq!(k.shm_read32(shm, 0xA8 + 0x20 + t * 8), 10 | 20 << 16);
        assert_eq!(k.shm_read32(shm, 0xA8 + 0x20 + t * 8 + 4), 1);
        for _ in 0..6 {
            h.update(&mut k, &i);
        }
        assert_eq!(k.shm_read32(shm, 0x10), 0, "ring wrapped to entry 0");
        assert_eq!(k.shm_read32(shm, 0), 1234, "tick written with entry 0");
    }

    #[test]
    fn touch_section_layout() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut h = Hid::default();
        call(&mut h, &mut k, &mut gx, 0, &[header(0xA, 0, 0)]);
        let shm = h.shm.unwrap();
        let mut i = Inputs {
            touch: Some((160, 120)),
            ..Default::default()
        };
        k.time = 99;
        // Ring index advances 0 -> 1 ...; entry 0 stamps the tick.
        h.update(&mut k, &i);
        assert_eq!(k.shm_read32(shm, TOUCH + 0x10), 1);
        let entry = |k: &Kernel, n: u32| {
            [
                k.shm_read32(shm, TOUCH + 0x20 + n * 8),
                k.shm_read32(shm, TOUCH + 0x24 + n * 8),
            ]
        };
        assert_eq!(entry(&k, 1), [160 | 120 << 16, 1], "pixel x, y + valid");
        // Raw entry at +0x18: 12-bit ADC values (4096 across the screen).
        assert_eq!(k.shm_read32(shm, TOUCH + 0x18), 2048 | 2048 << 16);
        assert_eq!(k.shm_read32(shm, TOUCH + 0x1C), 1);
        // Clamped to the screen.
        i.touch = Some((999, 999));
        h.update(&mut k, &i);
        assert_eq!(entry(&k, 2), [319 | 239 << 16, 1]);
        // Released: the entry and raw state are all zero.
        i.touch = None;
        h.update(&mut k, &i);
        assert_eq!(entry(&k, 3), [0, 0]);
        assert_eq!(k.shm_read32(shm, TOUCH + 0x18), 0);
        assert_eq!(k.shm_read32(shm, TOUCH + 0x1C), 0);
        for _ in 0..5 {
            h.update(&mut k, &i);
        }
        assert_eq!(
            k.shm_read32(shm, TOUCH + 0x10),
            0,
            "wrapped after 8 entries"
        );
        assert_eq!(k.shm_read32(shm, TOUCH), 99, "tick of entry 0");
    }
}
