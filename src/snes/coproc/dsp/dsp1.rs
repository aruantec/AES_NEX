//! DSP-1 command set computed directly (used when no dsp1 firmware is
//! supplied). Host protocol as the chip presents it: an 8-bit command
//! byte, 16-bit parameters (LSB first), 16-bit results; DR reads 80h
//! once a command has finished. Values are 1.15 fixed point, angles
//! 10000h = 360 degrees, coordinates plain 16-bit integers.

use aruan_snap::{Reader, Result, Writer};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Command,
    Input,
    Output,
}

/// The projection set up by command 02h, used by 06h / 0Ah / 0Eh.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct View {
    sin_az: i32,
    cos_az: i32,
    /// Zenith angle as given (projection) and as clipped (ground mapping).
    sin_ze: i32,
    cos_ze: i32,
    sin_zc: i32,
    cos_zc: i32,
    /// Screen centre point (eye minus LES along the view normal).
    gx: i32,
    gy: i32,
    gz: i32,
    /// Eye height above the ground plane.
    height: i32,
    /// Ground point under the screen centre.
    cx: i32,
    cy: i32,
    les: i32,
    /// LES * cos(clipped zenith): the raster denominator's constant term.
    v_off: i32,
}

pub struct Dsp1 {
    phase: Phase,
    cmd: u8,
    need: usize,
    input: [i16; 8],
    got: usize,
    out: Vec<u16>,
    pos: usize,
    dr: u16,
    drs: bool,
    /// Attitude matrices A, B, C (row-major, 1.15).
    mats: [[i32; 9]; 3],
    view: View,
    /// Next raster line for the repeating 0Ah output.
    raster: i16,
    /// Commands executed (raster continuations count as 0Ah), for diagnostics.
    pub used: [u64; 64],
}

impl Default for Dsp1 {
    fn default() -> Self {
        Self::new()
    }
}

/// Parameter / result counts per command (after folding mirrors).
fn shape(cmd: u8) -> (usize, usize) {
    match cmd {
        0x00 | 0x20 => (2, 1),
        0x10 | 0x30 => (2, 2),
        0x01 | 0x11 | 0x21 | 0x31 => (4, 0),
        0x02 | 0x12 | 0x22 | 0x32 => (7, 4),
        0x03 | 0x13 | 0x23 | 0x33 => (3, 3),
        0x04 | 0x24 => (2, 2),
        0x14 | 0x34 => (6, 3),
        0x06 | 0x16 | 0x26 | 0x36 => (3, 3),
        0x08 => (3, 2),
        0x18 | 0x38 => (4, 1),
        0x28 => (3, 1),
        0x0A | 0x1A | 0x2A | 0x3A => (1, 4),
        0x0B | 0x1B | 0x2B | 0x3B => (3, 1),
        0x0C | 0x2C => (3, 2),
        0x1C | 0x3C => (6, 3),
        0x0D | 0x1D | 0x2D | 0x3D => (3, 3),
        0x0E | 0x1E | 0x2E | 0x3E => (2, 2),
        0x0F | 0x1F | 0x2F | 0x3F => (1, 1),
        _ => (0, 0),
    }
}

// ---- fixed-point helpers ----

fn sat(v: i64) -> i16 {
    v.clamp(-0x8000, 0x7FFF) as i16
}

fn mul(a: i32, b: i32) -> i32 {
    (a * b) >> 15
}

/// sin(x) on [0, pi/2] for x in 0..=4000h (quarter turn), as 1.30.
fn quarter_sin(t: i64) -> i64 {
    const ONE: i64 = 1 << 30;
    // x = t * (pi/2) / 4000h in 2.30
    const HALF_PI: i64 = 1_686_629_713; // pi/2 * 2^30
    let x = (t * HALF_PI) >> 14;
    let x2 = (x * x) >> 30;
    // Horner over the odd Taylor terms up to x^13.
    let mut s = ONE;
    for k in (1..=6).rev() {
        let d = (2 * k) * (2 * k + 1);
        s = ONE - ((x2 * s) >> 30) / d;
    }
    (x * s) >> 30
}

/// sin of a 16-bit angle as 1.15 (saturated to 7FFFh).
pub fn sin(angle: i16) -> i32 {
    let a = angle as u16 as i64;
    let t = a & 0x3FFF;
    let v = match a >> 14 {
        0 => quarter_sin(t),
        1 => quarter_sin(0x4000 - t),
        2 => -quarter_sin(t),
        _ => -quarter_sin(0x4000 - t),
    };
    ((v + (1 << 14)) >> 15).clamp(-0x7FFF, 0x7FFF) as i32
}

pub fn cos(angle: i16) -> i32 {
    sin((angle as u16).wrapping_add(0x4000) as i16)
}

/// 1 / (c * 2^e) as (coefficient, exponent), c in 1.15.
pub fn inverse(c: i16, e: i16) -> (i16, i16) {
    if c == 0 {
        return (0x7FFF, 0x002F);
    }
    let mut m = (c as i32).abs();
    let mut e = e as i32;
    if m == 0x8000 {
        m = 0x4000;
        e += 1;
    }
    while m < 0x4000 {
        m <<= 1;
        e -= 1;
    }
    // 2^29 / m lies in (4000h, 8000h]; the value is r/2^15 * 2^(1-e).
    let mut r = (1 << 29) / m;
    let mut eo = 1 - e;
    if r >= 0x8000 {
        r >>= 1;
        eo += 1;
    }
    (if c < 0 { -r } else { r } as i16, eo as i16)
}

fn isqrt(v: u64) -> u64 {
    if v == 0 {
        return 0;
    }
    let mut x = (v as f64).sqrt() as u64;
    while x * x > v {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= v {
        x += 1;
    }
    x
}

/// Largest zenith angle whose ground point (height * tan) still fits 16 bits.
fn zenith_limit(height: i32) -> i32 {
    let h = height.unsigned_abs().max(1) as i64;
    let k = 63 - h.leading_zeros() as i64;
    // tan(limit) <= 2^(14-k)
    let (mut lo, mut hi) = (0i32, 0x3FFF);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let (s, c) = (sin(mid as i16) as i64, cos(mid as i16) as i64);
        let fits = if k <= 14 {
            s <= c << (14 - k)
        } else {
            s << (k - 14) <= c
        };
        if fits {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

impl Dsp1 {
    pub fn new() -> Dsp1 {
        Dsp1 {
            phase: Phase::Command,
            cmd: 0,
            need: 0,
            input: [0; 8],
            got: 0,
            out: Vec::new(),
            pos: 0,
            dr: 0x80,
            drs: false,
            mats: [[0; 9]; 3],
            view: View::default(),
            raster: 0,
            used: [0; 64],
        }
    }

    pub fn reset(&mut self) {
        self.phase = Phase::Command;
        self.dr = 0x80;
        self.drs = false;
        self.out.clear();
        self.pos = 0;
    }

    /// SR's upper byte: RQM always (results are immediate), DRC while a
    /// command byte is awaited, DRS between the halves of a word.
    pub fn read_sr(&self) -> u8 {
        let mut v = 0x80;
        if self.phase == Phase::Command {
            v |= 0x04;
        }
        if self.drs {
            v |= 0x10;
        }
        v
    }

    pub fn read_dr(&mut self) -> u8 {
        if self.phase != Phase::Output {
            return self.dr as u8;
        }
        if !self.drs {
            self.drs = true;
            return self.dr as u8;
        }
        self.drs = false;
        let v = (self.dr >> 8) as u8;
        self.pos += 1;
        if self.pos >= self.out.len() {
            if self.cmd & 0x0F == 0x0A {
                // Raster data repeats for the following lines.
                self.raster = self.raster.wrapping_add(1);
                self.used[0x0A] += 1;
                self.out = self.raster_line(self.raster).to_vec();
                self.pos = 0;
            } else {
                self.finish();
                return v;
            }
        }
        self.dr = self.out[self.pos];
        v
    }

    pub fn write_dr(&mut self, v: u8) {
        match self.phase {
            Phase::Command | Phase::Output => self.command(v),
            Phase::Input => {
                if !self.drs {
                    self.dr = (self.dr & 0xFF00) | v as u16;
                    self.drs = true;
                    return;
                }
                self.dr = (self.dr & 0x00FF) | (v as u16) << 8;
                self.drs = false;
                self.input[self.got] = self.dr as i16;
                self.got += 1;
                if self.got == self.need {
                    self.execute();
                }
            }
        }
    }

    fn command(&mut self, v: u8) {
        self.drs = false;
        self.out.clear();
        self.pos = 0;
        if v & 0x80 != 0 {
            self.phase = Phase::Command;
            self.dr = 0x80;
            return;
        }
        self.cmd = v & 0x3F;
        let (need, _) = shape(self.cmd);
        self.need = need;
        self.got = 0;
        if need == 0 {
            self.finish();
        } else {
            self.phase = Phase::Input;
        }
    }

    fn finish(&mut self) {
        self.phase = Phase::Command;
        self.out.clear();
        self.pos = 0;
        self.dr = 0x80;
    }

    fn execute(&mut self) {
        let i: [i32; 8] = self.input.map(|v| v as i32);
        self.used[self.cmd as usize & 0x3F] += 1;
        let out: Vec<u16> = self
            .run(self.cmd, &i)
            .into_iter()
            .map(|v| v as u16)
            .collect();
        if out.is_empty() {
            self.finish();
        } else {
            self.out = out;
            self.pos = 0;
            self.dr = self.out[0];
            self.phase = Phase::Output;
        }
    }

    fn run(&mut self, cmd: u8, i: &[i32; 8]) -> Vec<i16> {
        let m = ((cmd >> 4) & 3) as usize % 3;
        match cmd {
            0x00 => vec![mul(i[0], i[1]) as i16],
            0x20 => vec![(mul(i[0], i[1]) + 1) as i16],
            0x10 | 0x30 => {
                let (c, e) = inverse(i[0] as i16, i[1] as i16);
                vec![c, e]
            }
            0x01 | 0x11 | 0x21 | 0x31 => {
                self.mats[m] = attitude(i[0], i[1] as i16, i[2] as i16, i[3] as i16);
                vec![]
            }
            0x02 | 0x12 | 0x22 | 0x32 => self.parameter(i).to_vec(),
            0x03 | 0x13 | 0x23 | 0x33 => {
                let a = &self.mats[m];
                (0..3)
                    .map(|c| {
                        sat((mul(i[0], a[c]) + mul(i[1], a[3 + c]) + mul(i[2], a[6 + c])) as i64)
                    })
                    .collect()
            }
            0x0D | 0x1D | 0x2D | 0x3D => {
                let a = &self.mats[m];
                (0..3)
                    .map(|r| {
                        sat((mul(i[0], a[3 * r])
                            + mul(i[1], a[3 * r + 1])
                            + mul(i[2], a[3 * r + 2])) as i64)
                    })
                    .collect()
            }
            0x0B | 0x1B | 0x2B | 0x3B => {
                let a = &self.mats[m];
                vec![sat(
                    (mul(i[0], a[0]) + mul(i[1], a[1]) + mul(i[2], a[2])) as i64
                )]
            }
            0x04 | 0x24 => {
                let a = i[0] as i16;
                vec![mul(i[1], sin(a)) as i16, mul(i[1], cos(a)) as i16]
            }
            0x14 | 0x34 => gyrate(i).to_vec(),
            0x06 | 0x16 | 0x26 | 0x36 => self.project(i[0], i[1], i[2]).to_vec(),
            0x08 => {
                let r = (i[0] * i[0] + i[1] * i[1] + i[2] * i[2]) << 1;
                vec![r as i16, (r >> 16) as i16]
            }
            0x18 | 0x38 => {
                let d = (i[0] as i64 * i[0] as i64
                    + i[1] as i64 * i[1] as i64
                    + i[2] as i64 * i[2] as i64
                    - i[3] as i64 * i[3] as i64)
                    >> 15;
                vec![sat(d + (cmd == 0x38) as i64)]
            }
            0x28 => {
                let s = (i[0] as i64).pow(2) + (i[1] as i64).pow(2) + (i[2] as i64).pow(2);
                vec![sat(isqrt(s as u64) as i64)]
            }
            0x0A | 0x1A | 0x2A | 0x3A => {
                self.raster = i[0] as i16;
                self.raster_line(self.raster).map(|v| v as i16).to_vec()
            }
            0x0C | 0x2C => {
                let (s, c) = (sin(i[0] as i16), cos(i[0] as i16));
                vec![
                    sat((mul(i[2], s) + mul(i[1], c)) as i64),
                    sat((mul(i[2], c) - mul(i[1], s)) as i64),
                ]
            }
            0x1C | 0x3C => rotate3(i).to_vec(),
            0x0E | 0x1E | 0x2E | 0x3E => self.target(i[0], i[1]).to_vec(),
            0x0F | 0x3F => vec![0],
            0x1F => vec![0; 1024],
            0x2F => vec![0x0100],
            _ => vec![],
        }
    }

    /// 02h: eye at F + LFE * N, N the unit vector from the gaze point
    /// toward the eye (zenith from straight down, azimuth around Z).
    /// Returns Vof, Vva (horizon line), Cx, Cy (ground under the centre).
    fn parameter(&mut self, i: &[i32; 8]) -> [i16; 4] {
        let (fx, fy, fz, lfe, les) = (i[0], i[1], i[2], i[3], i[4]);
        let (aas, azs) = (i[5] as i16, i[6] as i16);
        let (sa, ca) = (sin(aas), cos(aas));
        let (sz, cz) = (sin(azs), cos(azs));
        let n = [mul(-sz, sa), mul(sz, ca), cz];
        let eye = [
            fx + mul(lfe, n[0]),
            fy + mul(lfe, n[1]),
            fz + mul(lfe, n[2]),
        ];
        let height = eye[2];
        let limit = zenith_limit(height);
        let clipped = (azs as i32).clamp(-limit, limit);
        let (szc, czc) = (sin(clipped as i16), cos(clipped as i16));
        // Ground under the centre: height * tan(zenith) ahead of the eye.
        let d = if czc == 0 {
            0
        } else {
            height as i64 * szc as i64 / czc as i64
        };
        let cx = sat(eye[0] as i64 + ((d * sa as i64) >> 15));
        let cy = sat(eye[1] as i64 - ((d * ca as i64) >> 15));
        // Clipping tilts the picture: shift the raster by LES * tan(excess).
        let excess = (azs as i32 - clipped) as i16;
        let vof = if excess == 0 {
            0
        } else {
            sat(les as i64 * sin(excess) as i64 / cos(excess).max(1) as i64)
        };
        let v_off = mul(les, czc);
        let vva = if szc == 0 {
            if czc >= 0 { -0x8000 } else { 0x7FFF }
        } else {
            sat(-(les as i64 * czc as i64) / szc as i64)
        };
        self.view = View {
            sin_az: sa,
            cos_az: ca,
            sin_ze: sz,
            cos_ze: cz,
            sin_zc: szc,
            cos_zc: czc,
            gx: eye[0] - mul(les, n[0]),
            gy: eye[1] - mul(les, n[1]),
            gz: eye[2] - mul(les, n[2]),
            height,
            cx: cx as i32,
            cy: cy as i32,
            les,
            v_off,
        };
        [vof, vva, cx, cy]
    }

    /// Distance term for screen line `v`: LES*cos + v*sin of the zenith.
    fn depth(&self, v: i32) -> i64 {
        (mul(v, self.view.sin_zc) + self.view.v_off) as i64
    }

    /// 0Ah: Mode 7 matrix for screen line `vs` (relative to the centre).
    /// The ground step per pixel along the line is h/depth (8.8); across
    /// lines it is h/(depth*cos zenith).
    fn raster_line(&self, vs: i16) -> [u16; 4] {
        let w = &self.view;
        let den = self.depth(vs as i32);
        let h = w.height as i64 * 256;
        let along = |k: i32| div_sat(h * k as i64, den << 15);
        let across = |k: i32| div_sat(h * k as i64, den * w.cos_zc as i64);
        [
            along(w.cos_az),
            across(-w.sin_az),
            along(w.sin_az),
            across(w.cos_az),
        ]
        .map(|v| v as u16)
    }

    /// 06h: object at (x, y, z) to screen H, V (from the centre) and
    /// scale M (100h = 1:1 at distance LES).
    fn project(&self, x: i32, y: i32, z: i32) -> [i16; 3] {
        let w = &self.view;
        let p = [(x - w.gx) as i64, (y - w.gy) as i64, (z - w.gz) as i64];
        let n = [mul(-w.sin_ze, w.sin_az), mul(w.sin_ze, w.cos_az), w.cos_ze].map(|v| v as i64);
        let right = [w.cos_az as i64, w.sin_az as i64, 0];
        let down = [mul(-w.cos_ze, w.sin_az), mul(w.cos_ze, w.cos_az), -w.sin_ze].map(|v| v as i64);
        let dot = |a: &[i64; 3]| (p[0] * a[0] + p[1] * a[1] + p[2] * a[2]) >> 15;
        let mut depth = w.les as i64 - dot(&n);
        if depth <= 0 {
            depth = 1;
        }
        let les = w.les as i64;
        [
            div_sat(les * dot(&right), depth),
            div_sat(les * dot(&down), depth),
            div_sat(les * 256, depth),
        ]
    }

    /// 0Eh: ground point seen at screen (h, v) relative to the centre.
    fn target(&self, h: i32, v: i32) -> [i16; 2] {
        let w = &self.view;
        let den = self.depth(v);
        let ht = w.height as i64;
        let along = |k: i32| div_sat(ht * h as i64 * k as i64, den << 15) as i64;
        let across = |k: i32| div_sat(ht * v as i64 * k as i64, den * w.cos_zc as i64) as i64;
        [
            sat(w.cx as i64 + along(w.cos_az) + across(-w.sin_az)),
            sat(w.cy as i64 + along(w.sin_az) + across(w.cos_az)),
        ]
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.phase as u8);
        w.u8(self.cmd);
        w.u8(self.need as u8);
        w.u8(self.got as u8);
        for v in self.input {
            w.u16(v as u16);
        }
        w.u16s(&self.out);
        w.u32(self.pos as u32);
        w.u16(self.dr);
        w.bool(self.drs);
        for m in &self.mats {
            w.i32s(m);
        }
        let v = &self.view;
        w.i32s(&[
            v.sin_az, v.cos_az, v.sin_ze, v.cos_ze, v.sin_zc, v.cos_zc, v.gx, v.gy, v.gz, v.height,
            v.cx, v.cy, v.les, v.v_off,
        ]);
        w.u16(self.raster as u16);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.phase = match r.u8()? {
            0 => Phase::Command,
            1 => Phase::Input,
            _ => Phase::Output,
        };
        self.cmd = r.u8()? & 0x3F;
        self.need = (r.u8()? as usize).min(8);
        self.got = (r.u8()? as usize).min(self.need);
        for v in self.input.iter_mut() {
            *v = r.u16()? as i16;
        }
        self.out = r.u16s()?;
        self.pos = r.u32()? as usize;
        if self.phase == Phase::Output && self.pos >= self.out.len() {
            self.finish();
        }
        self.dr = r.u16()?;
        self.drs = r.bool()?;
        for m in self.mats.iter_mut() {
            let v = r.i32s()?;
            if v.len() != 9 {
                return Err("savestate size mismatch".into());
            }
            m.copy_from_slice(&v);
        }
        let v = r.i32s()?;
        if v.len() != 14 {
            return Err("savestate size mismatch".into());
        }
        self.view = View {
            sin_az: v[0],
            cos_az: v[1],
            sin_ze: v[2],
            cos_ze: v[3],
            sin_zc: v[4],
            cos_zc: v[5],
            gx: v[6],
            gy: v[7],
            gz: v[8],
            height: v[9],
            cx: v[10],
            cy: v[11],
            les: v[12],
            v_off: v[13],
        };
        self.raster = r.u16()? as i16;
        Ok(())
    }
}

fn div_sat(n: i64, d: i64) -> i16 {
    if d == 0 {
        return if n < 0 { -0x8000 } else { 0x7FFF };
    }
    sat(n / d)
}

/// Attitude matrix: scale M times Rx(ax) * Ry(ay) * Rz(az).
fn attitude(m: i32, az: i16, ay: i16, ax: i16) -> [i32; 9] {
    let (sz, cz, sy, cy, sx, cx) = (sin(az), cos(az), sin(ay), cos(ay), sin(ax), cos(ax));
    let (mzc, mzs) = (mul(m, cz), mul(m, sz));
    [
        mul(mzc, cy),
        -mul(mzs, cy),
        mul(m, sy),
        mul(mzs, cx) + mul(mul(mzc, sx), sy),
        mul(mzc, cx) - mul(mul(mzs, sx), sy),
        -mul(mul(m, sx), cy),
        mul(mzs, sx) - mul(mul(mzc, cx), sy),
        mul(mzc, sx) + mul(mul(mzs, cx), sy),
        mul(mul(m, cx), cy),
    ]
}

/// 14h: integrate body rotation rates (U, F, L) into the Euler angles
/// (Z, X, Y).
fn gyrate(i: &[i32; 8]) -> [i16; 3] {
    let (az, ax, ay, u, f, l) = (i[0], i[1] as i16, i[2] as i16, i[3], i[4], i[5]);
    let (sx, cx) = (sin(ax), cos(ax));
    let (sy, cy) = (sin(ay), cos(ay));
    let t = (mul(u, cy) - mul(f, sy)) as i64;
    let c = cx.max(1) as i64;
    let dz = sat((t << 15) / c);
    let dx = mul(u, sy) + mul(f, cy);
    let dy = sat(t * sx as i64 / c);
    [
        (az as i16).wrapping_add(dz),
        ax.wrapping_add(dx as i16),
        ay.wrapping_sub(dy).wrapping_add(l as i16),
    ]
}

/// 1Ch: rotate (X, Y, Z) about Z, then Y, then X.
fn rotate3(i: &[i32; 8]) -> [i16; 3] {
    let (az, ay, ax) = (i[0] as i16, i[1] as i16, i[2] as i16);
    let (x, y, z) = (i[3], i[4], i[5]);
    let (s, c) = (sin(az), cos(az));
    let (x1, y1) = (mul(x, c) + mul(y, s), mul(y, c) - mul(x, s));
    let (s, c) = (sin(ay), cos(ay));
    let (x2, z1) = (mul(x1, c) - mul(z, s), mul(x1, s) + mul(z, c));
    let (s, c) = (sin(ax), cos(ax));
    let (y2, z2) = (mul(y1, c) + mul(z1, s), mul(z1, c) - mul(y1, s));
    [sat(x2 as i64), sat(y2 as i64), sat(z2 as i64)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(d: &mut Dsp1, v: i16) {
        d.write_dr(v as u8);
        d.write_dr((v as u16 >> 8) as u8);
    }
    fn near(a: &[i16], b: &[i16], tol: i32) {
        assert!(
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(&x, &y)| (x as i32 - y as i32).abs() <= tol),
            "{a:?} vs {b:?}"
        );
    }
    fn read(d: &mut Dsp1) -> i16 {
        let lo = d.read_dr();
        let hi = d.read_dr();
        u16::from_le_bytes([lo, hi]) as i16
    }
    fn call(d: &mut Dsp1, cmd: u8, args: &[i16], outs: usize) -> Vec<i16> {
        d.write_dr(cmd);
        for &a in args {
            word(d, a);
        }
        (0..outs).map(|_| read(d)).collect()
    }

    #[test]
    fn trig_table() {
        assert_eq!(sin(0), 0);
        assert_eq!(sin(0x4000), 0x7FFF);
        assert_eq!(sin(-0x4000), -0x7FFF);
        assert_eq!(cos(0), 0x7FFF);
        // sin(30) = 0.5
        assert!((sin(0x1555) - 0x4000).abs() <= 2);
        // cos(60) = 0.5, sin(45) = 0.7071
        assert!((cos(0x2AAB) - 0x4000).abs() <= 2);
        assert!((sin(0x2000) - 23170).abs() <= 1);
    }

    #[test]
    fn multiply_and_inverse() {
        let mut d = Dsp1::new();
        assert_eq!(call(&mut d, 0x00, &[0x4000, 0x2000], 1), [0x1000]);
        assert_eq!(call(&mut d, 0x00, &[-0x4000, 0x2000], 1), [-0x1000]);
        assert_eq!(call(&mut d, 0x20, &[0x4000, 0x2000], 1), [0x1001]);
        assert_eq!(d.read_dr(), 0x80, "DR reads 80h after a command");
        // 1 / (0.5 * 2^0) = 2 = 0.5 * 2^2
        assert_eq!(call(&mut d, 0x10, &[0x4000, 0], 1 + 1), [0x4000, 2]);
        // 1 / (0.75 * 2^3) = 1/6 = 0.6667 * 2^-2
        let r = call(&mut d, 0x10, &[0x6000, 3], 2);
        assert_eq!(r[1], -2);
        assert!((r[0] as i32 - 21845).abs() <= 1);
        assert_eq!(call(&mut d, 0x10, &[0, 0], 2), [0x7FFF, 0x2F]);
        // negative
        let r = call(&mut d, 0x10, &[-0x6000, 3], 2);
        assert!((r[0] as i32 + 21845).abs() <= 1);
    }

    #[test]
    fn triangle_rotate_and_vectors() {
        let mut d = Dsp1::new();
        // 30 degrees, radius 1000: (500, 866)
        let r = call(&mut d, 0x04, &[0x1555, 1000], 2);
        assert!((r[0] - 500).abs() <= 1 && (r[1] - 866).abs() <= 1, "{r:?}");
        // rotate (100, 0) by 90 degrees: X2 = Y sin + X cos = 0, Y2 = Y cos - X sin = -100
        let r = call(&mut d, 0x0C, &[0x4000, 100, 0], 2);
        assert!(r[0].abs() <= 1 && (r[1] + 100).abs() <= 1, "{r:?}");
        // radius: (X^2+Y^2+Z^2)*2 as 32 bits
        let r = call(&mut d, 0x08, &[300, 400, 0], 2);
        assert_eq!(
            (r[0] as u16 as u32) | (r[1] as u16 as u32) << 16,
            250_000 * 2
        );
        assert_eq!(call(&mut d, 0x28, &[300, 400, 1200], 1), [1300]);
        assert_eq!(
            call(&mut d, 0x18, &[0x4000, 0, 0, 0x2000], 1),
            [((0x1000_0000i64 - 0x0400_0000) >> 15) as i16]
        );
    }

    #[test]
    fn attitude_and_coordinate_conversions() {
        let mut d = Dsp1::new();
        // Matrix A: scale 1.0, rotate 90 degrees about Z.
        assert_eq!(
            call(&mut d, 0x01, &[0x7FFF, 0x4000, 0, 0], 0),
            Vec::<i16>::new()
        );
        assert_eq!(d.read_sr() & 0x04, 0x04, "no results: back to commands");
        // Global -> object (rows): (1000, 0, 0) -> F = 0, L = 1000
        let r = call(&mut d, 0x0D, &[1000, 0, 0], 3);
        assert!(
            r[0].abs() <= 2 && (r[1] - 1000).abs() <= 2 && r[2].abs() <= 2,
            "{r:?}"
        );
        // Object -> global is the transpose: back to (1000, 0, 0)
        let r = call(&mut d, 0x03, &[r[0], r[1], r[2]], 3);
        assert!((r[0] - 1000).abs() <= 3 && r[1].abs() <= 3, "{r:?}");
        // Inner product with the forward row
        let r = call(&mut d, 0x0B, &[0, 1000, 0], 1);
        assert!((r[0] + 1000).abs() <= 2, "{r:?}");
    }

    /// A camera 100 units up looking straight down (zenith 0): the
    /// ground maps 1:1 per (h/LES), the centre is under the eye.
    #[test]
    fn projection_straight_down() {
        let mut d = Dsp1::new();
        assert_eq!(d.read_sr(), 0x84, "awaiting a command");
        let r = call(&mut d, 0x02, &[500, 600, 0, 100, 100, 0, 0], 4);
        assert_eq!(r, [0, -0x8000, 500, 600]);
        // Raster line 0: A = D = h/(LES) * 100h = 100h, B = C = 0.
        let r = call(&mut d, 0x0A, &[0], 4);
        near(&r, &[0x100, 0, 0, 0x100], 1);
        // Lines keep coming until the next command.
        near(&[read(&mut d)], &[0x100], 1);
        assert_eq!(d.read_sr() & 0x04, 0, "16-bit transfers");
        // The point 10 right / 20 below the ground centre projects to
        // H = 10, V = 20 at scale 100h (the screen sits at the gaze point).
        near(&call(&mut d, 0x06, &[510, 620, 0], 3), &[10, 20, 0x100], 1);
        // ... and the target command inverts it.
        near(&call(&mut d, 0x0E, &[10, 20], 2), &[510, 620], 1);
    }

    /// A tilted camera: project then target round-trips ground points,
    /// and the raster matrix matches the target's per-pixel steps.
    #[test]
    fn projection_tilted_roundtrip() {
        let mut d = Dsp1::new();
        // azimuth 30 degrees, zenith 60 degrees, eye 64 above the gaze point
        let r = call(&mut d, 0x02, &[1000, 1000, 0, 128, 256, 0x1555, 0x2AAB], 4);
        // Horizon: -LES * cot(60) = -147.8
        assert!((r[1] + 148).abs() <= 1, "{r:?}");
        let (cx, cy) = (r[2], r[3]);
        for (x, y) in [(1000, 900), (1040, 980), (950, 1010)] {
            let p = call(&mut d, 0x06, &[x, y, 0], 3);
            let g = call(&mut d, 0x0E, &[p[0], p[1]], 2);
            assert!(
                (g[0] - x).abs() <= 3 && (g[1] - y).abs() <= 3,
                "{x},{y} -> {p:?} -> {g:?}"
            );
        }
        // Screen centre maps to (Cx, Cy).
        assert_eq!(call(&mut d, 0x0E, &[0, 0], 2), [cx, cy]);
        // Raster line 20: A/C = ground step per pixel (x 100h), as target.
        let m = call(&mut d, 0x0A, &[20], 4);
        let a = call(&mut d, 0x0E, &[0, 20], 2);
        let b = call(&mut d, 0x0E, &[64, 20], 2);
        let (dx, dy) = ((b[0] - a[0]) as i32 * 4, (b[1] - a[1]) as i32 * 4);
        assert!(
            (m[0] as i32 - dx).abs() <= 8 && (m[2] as i32 - dy).abs() <= 8,
            "{m:?} vs {dx},{dy}"
        );
    }

    #[test]
    fn save_and_load() {
        let mut d = Dsp1::new();
        call(&mut d, 0x02, &[1000, 1000, 0, 128, 256, 0x1555, 0x2AAB], 4);
        d.write_dr(0x0A);
        word(&mut d, 5);
        let _ = read(&mut d);
        let mut w = Writer::new();
        d.save(&mut w);
        let mut e = Dsp1::new();
        e.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(e.view, d.view);
        assert_eq!(read(&mut e), read(&mut d));
    }
}
