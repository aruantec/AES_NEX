//! Fragment lighting (3dbrew "GPU/Fragment Lighting" and the lighting
//! registers 0x140-0x1D9): per-fragment normal / tangent from the
//! interpolated quaternion (optionally perturbed by a bump or tangent
//! map), up to 8 lights in permutation order, the LUTs D0 / D1 / FR /
//! RB / RG / RR / SP0-7 / DA0-7 with their input selectors, abs flags
//! and output scales, spotlights, distance attenuation, geometric
//! factors, Fresnel to the primary / secondary alpha, shadow
//! attenuation and clamped highlights.

use super::num::{f16, f20, sfixed};
use super::regs::*;
use super::simd::F4;
use std::sync::Arc;

pub const LUT_D0: usize = 0;
pub const LUT_D1: usize = 1;
pub const LUT_FR: usize = 3;
pub const LUT_RB: usize = 4;
pub const LUT_RG: usize = 5;
pub const LUT_RR: usize = 6;
pub const LUT_SP: usize = 8;
pub const LUT_DA: usize = 16;

/// The 24 lighting LUTs, raw 24-bit entries (value bits 0-11, difference
/// to the next entry bits 12-23 as sign + magnitude, see `entry_diff`).
#[derive(Clone)]
pub struct LightLuts {
    pub t: Box<[[u32; 256]; 24]>,
}

impl Default for LightLuts {
    fn default() -> Self {
        LightLuts {
            t: Box::new([[0; 256]; 24]),
        }
    }
}

/// The difference field of a LUT entry in 1/2048 steps: fixed1.0.11 =
/// bit 23 sign, bits 12-22 magnitude (3dbrew "GPUREG_LIGHTING_LUT_DATA":
/// "absolute value of the difference" plus a sign bit). NOT two's
/// complement: games write a falling ramp of step -8/2048 as 0x808, and
/// read as two's complement that is -2040/2048 — the DA / D0 tables of
/// Star Fox 64 3D's characters turned into stripes and speckles.
#[inline(always)]
pub fn entry_diff(e: u32) -> i32 {
    let m = ((e >> 12) & 0x7FF) as i32;
    if e & 0x80_0000 != 0 { -m } else { m }
}

/// Entry value: fixed 0.12 + difference (11 fractional bits) times the
/// position between entries.
#[inline(always)]
fn entry(e: u32, frac: f32) -> f32 {
    (e & 0xFFF) as f32 / 4096.0 + entry_diff(e) as f32 / 2048.0 * frac
}

impl LightLuts {
    /// Looks up `x` in table `t`: `abs` = unsigned domain [0, 1]
    /// (256 steps), else the signed domain [-1, 1] indexed by a
    /// two's complement byte.
    #[inline]
    pub fn lookup(&self, t: usize, x: f32, abs: bool) -> f32 {
        let tab = &self.t[t];
        if abs {
            let v = (x.abs() * 256.0).min(255.999);
            let i = v as usize;
            entry(tab[i], v - i as f32)
        } else {
            let v = (x * 128.0).clamp(-128.0, 127.999);
            let i = super::num::ifloor(v);
            entry(tab[(i & 0xFF) as usize], v - i as f32)
        }
    }
}

/// Builds one LUT entry (tests / tools): value in [0, 1), difference.
pub fn lut_entry(value: f32, diff: f32) -> u32 {
    let v = ((value * 4096.0) as i32).clamp(0, 4095) as u32;
    let d = ((diff * 2048.0).round() as i32).clamp(-2047, 2047);
    v | (d.unsigned_abs() | if d < 0 { 0x800 } else { 0 }) << 12
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Light {
    pub id: usize,
    pub specular0: [f32; 3],
    pub specular1: [f32; 3],
    pub diffuse: [f32; 3],
    pub ambient: [f32; 3],
    pub pos: [f32; 3],
    /// The register value: the negated spot direction.
    pub spot_neg: [f32; 3],
    pub directional: bool,
    pub two_sided: bool,
    pub geo0: bool,
    pub geo1: bool,
    pub shadow: bool,
    pub spot: bool,
    pub dist_atten: bool,
    pub da_bias: f32,
    pub da_scale: f32,
}

/// Per-input LUT configuration: D0, D1, SP, FR, RB, RG, RR (register
/// field order).
#[derive(Clone, Copy, Default, Debug)]
pub struct LutInput {
    pub select: u8,
    pub abs: bool,
    pub scale: f32,
    pub enabled: bool,
}

const IN_D0: usize = 0;
const IN_D1: usize = 1;
const IN_SP: usize = 2;
const IN_FR: usize = 3;
const IN_RB: usize = 4;
const IN_RG: usize = 5;
const IN_RR: usize = 6;

#[derive(Clone)]
pub struct LightState {
    pub lights: Vec<Light>,
    pub ambient: [f32; 3],
    pub luts: Arc<LightLuts>,
    pub inputs: [LutInput; 7],
    pub shadow_enable: bool,
    pub fresnel: u8,
    pub shadow_primary: bool,
    pub shadow_secondary: bool,
    pub shadow_invert: bool,
    pub shadow_alpha: bool,
    pub bump_unit: usize,
    pub shadow_unit: usize,
    pub clamp_highlights: bool,
    pub bump_mode: u8,
    pub bump_renorm: bool,
}

fn rgb10(v: u32) -> [f32; 3] {
    [
        ((v >> 20) & 0xFF) as f32 / 255.0,
        ((v >> 10) & 0xFF) as f32 / 255.0,
        (v & 0xFF) as f32 / 255.0,
    ]
}

/// Which LUTs the light environment configuration provides
/// (bit per LUT_* id; DA always).
fn available(cfg: u32) -> u32 {
    let d0 = 1 << LUT_D0;
    let d1 = 1 << LUT_D1;
    let fr = 1 << LUT_FR;
    let rb = 1 << LUT_RB;
    let rg = 1 << LUT_RG;
    let rr = 1 << LUT_RR;
    let sp = 1 << LUT_SP;
    let all = d0 | d1 | fr | rb | rg | rr | sp;
    match cfg {
        0 => d0 | rr | sp,
        1 => fr | rr | sp,
        2 => d0 | d1 | rr,
        3 => d0 | d1 | fr,
        4 => all & !fr,
        5 => all & !d1,
        6 => all & !(rb | rg),
        _ => all,
    }
}

impl LightState {
    /// Lighting state from the registers, None when lighting is off.
    pub fn from_regs(r: &[u32], luts: &Arc<LightLuts>) -> Option<LightState> {
        if r[LIGHTING_ENABLE0] & 1 == 0 {
            return None;
        }
        let c0 = r[LIGHTING_CONFIG0];
        let c1 = r[LIGHTING_CONFIG1];
        let n = (r[LIGHTING_NUM_LIGHTS] & 7) as usize + 1;
        let perm = r[LIGHTING_LIGHT_PERMUTATION];
        let lights = (0..n)
            .map(|k| {
                let id = ((perm >> (4 * k)) & 7) as usize;
                let b = LIGHT0 + id * 0x10;
                let cfg = r[b + 9];
                let xy = r[b + 4];
                let sxy = r[b + 6];
                Light {
                    id,
                    specular0: rgb10(r[b]),
                    specular1: rgb10(r[b + 1]),
                    diffuse: rgb10(r[b + 2]),
                    ambient: rgb10(r[b + 3]),
                    pos: [f16(xy), f16(xy >> 16), f16(r[b + 5])],
                    spot_neg: [
                        sfixed(sxy, 13, 11),
                        sfixed(sxy >> 16, 13, 11),
                        sfixed(r[b + 7], 13, 11),
                    ],
                    directional: cfg & 1 != 0,
                    two_sided: cfg & 2 != 0,
                    geo0: cfg & 4 != 0,
                    geo1: cfg & 8 != 0,
                    shadow: c1 >> id & 1 == 0,
                    spot: c1 >> (8 + id) & 1 == 0,
                    dist_atten: c1 >> (24 + id) & 1 == 0,
                    da_bias: f20(r[b + 0xA]),
                    da_scale: f20(r[b + 0xB]),
                }
            })
            .collect();
        let avail = available(bits(c0, 4, 7));
        let abs = r[LIGHTING_LUTINPUT_ABS];
        let sel = r[LIGHTING_LUTINPUT_SELECT];
        let scl = r[LIGHTING_LUTINPUT_SCALE];
        // Register field k -> (LUT id, CONFIG1 disable bit).
        let ids = [
            (LUT_D0, 16),
            (LUT_D1, 17),
            (LUT_SP, 99),
            (LUT_FR, 19),
            (LUT_RB, 20),
            (LUT_RG, 21),
            (LUT_RR, 22),
        ];
        let mut inputs = [LutInput::default(); 7];
        for (k, &(id, dis)) in ids.iter().enumerate() {
            let s = (scl >> (4 * k)) & 7;
            inputs[k] = LutInput {
                select: ((sel >> (4 * k)) & 7) as u8,
                abs: abs >> (4 * k + 1) & 1 == 0,
                scale: match s {
                    0 => 1.0,
                    1 => 2.0,
                    2 => 4.0,
                    3 => 8.0,
                    6 => 0.25,
                    7 => 0.5,
                    _ => 1.0,
                },
                enabled: avail >> id & 1 != 0 && (dis == 99 || c1 >> dis & 1 == 0),
            };
        }
        Some(LightState {
            lights,
            ambient: rgb10(r[LIGHTING_AMBIENT]),
            luts: luts.clone(),
            inputs,
            shadow_enable: c0 & 1 != 0,
            fresnel: bits(c0, 2, 3) as u8,
            shadow_primary: c0 >> 16 & 1 != 0,
            shadow_secondary: c0 >> 17 & 1 != 0,
            shadow_invert: c0 >> 18 & 1 != 0,
            shadow_alpha: c0 >> 19 & 1 != 0,
            bump_unit: bits(c0, 22, 23) as usize,
            shadow_unit: bits(c0, 24, 25) as usize,
            clamp_highlights: c0 >> 27 & 1 != 0,
            bump_mode: bits(c0, 28, 29) as u8,
            bump_renorm: c0 >> 30 & 1 == 0,
        })
    }

    /// Lights one fragment. `quat` / `view` are the interpolated
    /// attributes, `tex` the texture unit colours (RGBA bytes). Returns
    /// the primary and secondary colours as RGBA in [0, 1].
    pub fn shade(&self, quat: [f32; 4], view: [f32; 3], tex: &[u32; 4]) -> ([f32; 4], [f32; 4]) {
        let q = normalize4(quat);
        let mut n_local = [0.0, 0.0, 1.0];
        let mut t_local = [1.0, 0.0, 0.0];
        if self.bump_mode != 0 {
            let c = tex[self.bump_unit & 3].to_le_bytes();
            let mut v = [
                c[0] as f32 / 127.5 - 1.0,
                c[1] as f32 / 127.5 - 1.0,
                c[2] as f32 / 127.5 - 1.0,
            ];
            if self.bump_mode == 1 {
                if self.bump_renorm {
                    v[2] = (1.0 - v[0] * v[0] - v[1] * v[1]).max(0.0).sqrt();
                }
                n_local = v;
            } else if self.bump_mode == 2 {
                t_local = v;
            }
        }
        let n = normalize3(rotate(q, n_local));
        // The tangent only feeds the cos-phi input (selector 5).
        let uses_tangent = self.inputs.iter().any(|i| i.enabled && i.select == 5);
        let t = if uses_tangent {
            normalize3(rotate(q, t_local))
        } else {
            [0.0; 3]
        };
        let v = normalize3(view);
        let shadow = if self.shadow_enable {
            let c = tex[self.shadow_unit & 3].to_le_bytes();
            let mut s = [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
                c[3] as f32 / 255.0,
            ];
            if self.shadow_invert {
                s = s.map(|x| 1.0 - x);
            }
            s
        } else {
            [1.0; 4]
        };
        let luts = &*self.luts;
        let lut = |k: usize, table: usize, x: f32| {
            let i = &self.inputs[k];
            luts.lookup(table, x, i.abs) * i.scale
        };
        let mut prim = self.ambient;
        let mut sec = [0.0f32; 3];
        let mut alpha = (1.0f32, 1.0f32);
        let count = self.lights.len();
        for (k, l) in self.lights.iter().enumerate() {
            let lv = if l.directional {
                l.pos
            } else {
                add3(l.pos, view)
            };
            // normalize3, reusing the length as the light distance.
            let dist = len3(lv);
            let lv = if dist > 0.0 {
                scale3(lv, 1.0 / dist)
            } else {
                lv
            };
            let hv_raw = add3(lv, v);
            let h = normalize3(hv_raw);
            let ln = dot3(lv, n);
            let dot_for = |sel: u8| match sel {
                0 => dot3(n, h),
                1 => dot3(v, h),
                2 => dot3(n, v),
                3 => ln,
                4 => dot3(lv, l.spot_neg),
                _ => {
                    // cos phi: the half vector projected on the tangent
                    // plane against the tangent.
                    let hp = sub3(h, scale3(n, dot3(h, n)));
                    let m = len3(hp);
                    if m > 0.0 { dot3(hp, t) / m } else { 0.0 }
                }
            };
            let input = |k: usize| dot_for(self.inputs[k].select);
            let spot = if l.spot && self.inputs[IN_SP].enabled {
                lut(IN_SP, LUT_SP + l.id, input(IN_SP))
            } else {
                1.0
            };
            let da = if l.dist_atten {
                let x = (l.da_bias + l.da_scale * dist).clamp(0.0, 1.0);
                luts.lookup(LUT_DA + l.id, x, true)
            } else {
                1.0
            };
            let atten = spot * da;
            let shadow_on = self.shadow_enable && l.shadow;
            let sp = if shadow_on && self.shadow_primary {
                [shadow[0], shadow[1], shadow[2]]
            } else {
                [1.0; 3]
            };
            let ss = if shadow_on && self.shadow_secondary {
                [shadow[0], shadow[1], shadow[2]]
            } else {
                [1.0; 3]
            };
            let diff = if l.two_sided { ln.abs() } else { ln.max(0.0) };
            let geo = if !(l.geo0 || l.geo1) {
                1.0
            } else {
                let hh = dot3(hv_raw, hv_raw) * 0.25;
                if hh > 0.0 {
                    (ln.max(0.0) / hh).min(1.0e4)
                } else {
                    0.0
                }
            };
            let d0 = if self.inputs[IN_D0].enabled {
                lut(IN_D0, LUT_D0, input(IN_D0))
            } else {
                1.0
            };
            let d1 = if self.inputs[IN_D1].enabled {
                lut(IN_D1, LUT_D1, input(IN_D1))
            } else {
                1.0
            };
            let rr = if self.inputs[IN_RR].enabled {
                lut(IN_RR, LUT_RR, input(IN_RR))
            } else {
                1.0
            };
            let rg = if self.inputs[IN_RG].enabled {
                lut(IN_RG, LUT_RG, input(IN_RG))
            } else if available_rr_only(&self.inputs) {
                rr
            } else {
                1.0
            };
            let rb = if self.inputs[IN_RB].enabled {
                lut(IN_RB, LUT_RB, input(IN_RB))
            } else if available_rr_only(&self.inputs) {
                rr
            } else {
                1.0
            };
            let g0 = if l.geo0 { geo } else { 1.0 };
            let g1 = if l.geo1 { geo } else { 1.0 };
            let clamp = if self.clamp_highlights && ln <= 0.0 {
                0.0
            } else {
                1.0
            };
            let refl = [rr, rg, rb];
            for c in 0..3 {
                prim[c] += (l.ambient[c] + l.diffuse[c] * diff * sp[c]) * atten;
                let s0 = l.specular0[c] * d0 * g0;
                let s1 = l.specular1[c] * refl[c] * d1 * g1;
                sec[c] += (s0 + s1) * clamp * atten * ss[c];
            }
            if k + 1 == count && self.fresnel != 0 && self.inputs[IN_FR].enabled {
                let mut f = lut(IN_FR, LUT_FR, input(IN_FR));
                if self.shadow_enable && self.shadow_alpha {
                    f *= shadow[3];
                }
                if self.fresnel & 1 != 0 {
                    alpha.0 = f;
                }
                if self.fresnel & 2 != 0 {
                    alpha.1 = f;
                }
            }
        }
        let c = |x: f32| x.clamp(0.0, 1.0);
        (
            [c(prim[0]), c(prim[1]), c(prim[2]), c(alpha.0)],
            [c(sec[0]), c(sec[1]), c(sec[2]), c(alpha.1)],
        )
    }
}

type V3 = [F4; 3];

#[inline(always)]
fn dot3x(a: V3, b: V3) -> F4 {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}
#[inline(always)]
fn add3x(a: V3, b: V3) -> V3 {
    [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])]
}
#[inline(always)]
fn sub3x(a: V3, b: V3) -> V3 {
    [a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]
}
#[inline(always)]
fn scale3x(a: V3, s: F4) -> V3 {
    [a[0].mul(s), a[1].mul(s), a[2].mul(s)]
}
#[inline(always)]
fn normalize3x(a: V3) -> V3 {
    let l = dot3x(a, a).sqrt();
    let r = scale3x(a, F4::splat(1.0).div(l));
    let m = l.gt(F4::splat(0.0));
    [0, 1, 2].map(|k| F4::select(m, r[k], a[k]))
}
#[inline(always)]
fn splat3(v: [f32; 3]) -> V3 {
    v.map(F4::splat)
}
#[inline(always)]
fn rotate4(q: [F4; 4], v: V3) -> V3 {
    let u = [q[0], q[1], q[2]];
    let w = q[3];
    let cross = |a: V3, b: V3| {
        [
            a[1].mul(b[2]).sub(a[2].mul(b[1])),
            a[2].mul(b[0]).sub(a[0].mul(b[2])),
            a[0].mul(b[1]).sub(a[1].mul(b[0])),
        ]
    };
    let uv = cross(u, v);
    let uuv = cross(u, uv);
    let two = F4::splat(2.0);
    [0, 1, 2].map(|k| v[k].add(two.mul(w.mul(uv[k]).add(uuv[k]))))
}

/// Channel `k` (0 = red) of each lane's packed RGBA colour, as f32.
#[inline(always)]
fn channel(c: &[u32; 4], k: u32) -> F4 {
    F4::from_i32(c.map(|v| ((v >> (8 * k)) & 0xFF) as i32))
}

impl LightLuts {
    /// `lookup` for four lanes.
    #[inline(always)]
    fn lookup4(&self, t: usize, x: F4, abs: bool) -> F4 {
        let tab = &self.t[t];
        let (idx, frac) = if abs {
            let v = x.abs().mul(F4::splat(256.0)).min(F4::splat(255.999));
            let i = v.trunc_in_range();
            (i, v.sub(F4::from_i32(i)))
        } else {
            let v = x.mul(F4::splat(128.0)).clamp(-128.0, 127.999);
            let mut i = v.trunc_in_range();
            let down = F4::from_i32(i).gt(v).bits();
            for l in 0..4 {
                if down >> l & 1 != 0 {
                    i[l] -= 1;
                }
            }
            (i.map(|k| k & 0xFF), v.sub(F4::from_i32(i)))
        };
        let e = idx.map(|k| tab[k as usize & 0xFF]);
        let val = F4::from_i32(e.map(|e| (e & 0xFFF) as i32)).div(F4::splat(4096.0));
        let d = F4::from_i32(e.map(entry_diff)).div(F4::splat(2048.0));
        val.add(d.mul(frac))
    }
}

impl LightState {
    /// `shade` for four fragments at once (lane l = fragment l), with
    /// exactly `shade`'s arithmetic per lane. `tex[l]` = lane l's texture
    /// unit colours. Returns primary and secondary RGBA.
    pub fn shade4(&self, quat: [F4; 4], view: V3, tex: &[[u32; 4]; 4]) -> ([F4; 4], [F4; 4]) {
        let zero = F4::splat(0.0);
        let one = F4::splat(1.0);
        // normalize4
        let q = {
            let l = quat[0]
                .mul(quat[0])
                .add(quat[1].mul(quat[1]))
                .add(quat[2].mul(quat[2]))
                .add(quat[3].mul(quat[3]))
                .sqrt();
            let m = l.gt(zero);
            let id = [zero, zero, zero, one];
            [0, 1, 2, 3].map(|k| F4::select(m, quat[k].div(l), id[k]))
        };
        let mut n_local = splat3([0.0, 0.0, 1.0]);
        let mut t_local = splat3([1.0, 0.0, 0.0]);
        if self.bump_mode != 0 {
            let c: [u32; 4] = std::array::from_fn(|l| tex[l][self.bump_unit & 3]);
            let mut v = [0, 1, 2].map(|k| channel(&c, k).div(F4::splat(127.5)).sub(one));
            if self.bump_mode == 1 {
                if self.bump_renorm {
                    v[2] = one.sub(v[0].mul(v[0])).sub(v[1].mul(v[1])).max(zero).sqrt();
                }
                n_local = v;
            } else if self.bump_mode == 2 {
                t_local = v;
            }
        }
        let n = normalize3x(rotate4(q, n_local));
        let uses_tangent = self.inputs.iter().any(|i| i.enabled && i.select == 5);
        let t = if uses_tangent {
            normalize3x(rotate4(q, t_local))
        } else {
            [zero; 3]
        };
        let v = normalize3x(view);
        let shadow = if self.shadow_enable {
            let c: [u32; 4] = std::array::from_fn(|l| tex[l][self.shadow_unit & 3]);
            let mut s = [0, 1, 2, 3].map(|k| channel(&c, k).div(F4::splat(255.0)));
            if self.shadow_invert {
                s = s.map(|x| one.sub(x));
            }
            s
        } else {
            [one; 4]
        };
        let luts = &*self.luts;
        let lut = |k: usize, table: usize, x: F4| {
            let i = &self.inputs[k];
            luts.lookup4(table, x, i.abs).mul(F4::splat(i.scale))
        };
        let rr_only = available_rr_only(&self.inputs);
        let mut prim = splat3(self.ambient);
        let mut sec = [zero; 3];
        let mut alpha = (one, one);
        let count = self.lights.len();
        for (k, l) in self.lights.iter().enumerate() {
            let lv = if l.directional {
                splat3(l.pos)
            } else {
                add3x(splat3(l.pos), view)
            };
            let dist = dot3x(lv, lv).sqrt();
            let lvn = scale3x(lv, one.div(dist));
            let dm = dist.gt(zero);
            let lv = [0, 1, 2].map(|c| F4::select(dm, lvn[c], lv[c]));
            let hv_raw = add3x(lv, v);
            let h = normalize3x(hv_raw);
            let ln = dot3x(lv, n);
            let dot_for = |sel: u8| match sel {
                0 => dot3x(n, h),
                1 => dot3x(v, h),
                2 => dot3x(n, v),
                3 => ln,
                4 => dot3x(lv, splat3(l.spot_neg)),
                _ => {
                    let hp = sub3x(h, scale3x(n, dot3x(h, n)));
                    let m = dot3x(hp, hp).sqrt();
                    F4::select(m.gt(zero), dot3x(hp, t).div(m), zero)
                }
            };
            let input = |k: usize| dot_for(self.inputs[k].select);
            let spot = if l.spot && self.inputs[IN_SP].enabled {
                lut(IN_SP, LUT_SP + l.id, input(IN_SP))
            } else {
                one
            };
            let da = if l.dist_atten {
                let x = F4::splat(l.da_bias)
                    .add(F4::splat(l.da_scale).mul(dist))
                    .clamp(0.0, 1.0);
                luts.lookup4(LUT_DA + l.id, x, true)
            } else {
                one
            };
            let atten = spot.mul(da);
            let shadow_on = self.shadow_enable && l.shadow;
            let sp = if shadow_on && self.shadow_primary {
                [shadow[0], shadow[1], shadow[2]]
            } else {
                [one; 3]
            };
            let ss = if shadow_on && self.shadow_secondary {
                [shadow[0], shadow[1], shadow[2]]
            } else {
                [one; 3]
            };
            let diff = if l.two_sided { ln.abs() } else { ln.max(zero) };
            let geo = if !(l.geo0 || l.geo1) {
                one
            } else {
                let hh = dot3x(hv_raw, hv_raw).mul(F4::splat(0.25));
                let g = ln.max(zero).div(hh).min(F4::splat(1.0e4));
                F4::select(hh.gt(zero), g, zero)
            };
            let d0 = if self.inputs[IN_D0].enabled {
                lut(IN_D0, LUT_D0, input(IN_D0))
            } else {
                one
            };
            let d1 = if self.inputs[IN_D1].enabled {
                lut(IN_D1, LUT_D1, input(IN_D1))
            } else {
                one
            };
            let rr = if self.inputs[IN_RR].enabled {
                lut(IN_RR, LUT_RR, input(IN_RR))
            } else {
                one
            };
            let rg = if self.inputs[IN_RG].enabled {
                lut(IN_RG, LUT_RG, input(IN_RG))
            } else if rr_only {
                rr
            } else {
                one
            };
            let rb = if self.inputs[IN_RB].enabled {
                lut(IN_RB, LUT_RB, input(IN_RB))
            } else if rr_only {
                rr
            } else {
                one
            };
            let g0 = if l.geo0 { geo } else { one };
            let g1 = if l.geo1 { geo } else { one };
            let clamp = if self.clamp_highlights {
                F4::select(ln.le(zero), zero, one)
            } else {
                one
            };
            let refl = [rr, rg, rb];
            for c in 0..3 {
                let amb = F4::splat(l.ambient[c]);
                let dif = F4::splat(l.diffuse[c]);
                prim[c] = prim[c].add(amb.add(dif.mul(diff).mul(sp[c])).mul(atten));
                let s0 = F4::splat(l.specular0[c]).mul(d0).mul(g0);
                let s1 = F4::splat(l.specular1[c]).mul(refl[c]).mul(d1).mul(g1);
                sec[c] = sec[c].add(s0.add(s1).mul(clamp).mul(atten).mul(ss[c]));
            }
            if k + 1 == count && self.fresnel != 0 && self.inputs[IN_FR].enabled {
                let mut f = lut(IN_FR, LUT_FR, input(IN_FR));
                if self.shadow_enable && self.shadow_alpha {
                    f = f.mul(shadow[3]);
                }
                if self.fresnel & 1 != 0 {
                    alpha.0 = f;
                }
                if self.fresnel & 2 != 0 {
                    alpha.1 = f;
                }
            }
        }
        let c = |x: F4| x.clamp(0.0, 1.0);
        (
            [c(prim[0]), c(prim[1]), c(prim[2]), c(alpha.0)],
            [c(sec[0]), c(sec[1]), c(sec[2]), c(alpha.1)],
        )
    }
}

/// RG / RB fall back to RR when the configuration lacks them.
fn available_rr_only(inputs: &[LutInput; 7]) -> bool {
    inputs[IN_RR].enabled && !inputs[IN_RG].enabled && !inputs[IN_RB].enabled
}

#[inline(always)]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline(always)]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline(always)]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}
#[inline(always)]
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 0.0 { scale3(a, 1.0 / l) } else { a }
}
fn normalize4(q: [f32; 4]) -> [f32; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 0.0 {
        q.map(|x| x / l)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Rotates `v` by the unit quaternion `q` (x, y, z, w).
pub fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let w = q[3];
    // v' = v + 2w (u x v) + 2 u x (u x v)
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let uv = cross(u, v);
    let uuv = cross(u, uv);
    [
        v[0] + 2.0 * (w * uv[0] + uuv[0]),
        v[1] + 2.0 * (w * uv[1] + uuv[1]),
        v[2] + 2.0 * (w * uv[2] + uuv[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::gpu::num::to_f24;

    fn f16_bits(x: f32) -> u32 {
        // float16 from float24 bits (both exact for the test values).
        let b = to_f24(x);
        if b == 0 {
            return 0;
        }
        let s = (b >> 23) & 1;
        let e = ((b >> 16) & 0x7F) as i32 - 63 + 15;
        let m = (b & 0xFFFF) >> 6;
        (s << 15) | (e as u32) << 10 | m
    }

    fn regs_one_light() -> (Vec<u32>, LightLuts) {
        let mut r = vec![0u32; 0x300];
        r[LIGHTING_ENABLE0] = 1;
        r[LIGHTING_NUM_LIGHTS] = 0;
        r[LIGHTING_LIGHT_PERMUTATION] = 0;
        // Config 0 (D0, RR, SP, DA); disable spot / DA / D1 / FR /
        // RB / RG / RR, keep D0.
        r[LIGHTING_CONFIG0] = 0;
        r[LIGHTING_CONFIG1] = 0xFF << 8 | 0xFF << 24 | 0b111_1010 << 16;
        // Light 0: diffuse grey 128, specular0 white, at +Z (directional).
        r[LIGHT0 + 2] = 128 << 20 | 128 << 10 | 128;
        r[LIGHT0] = 255 << 20 | 255 << 10 | 255;
        r[LIGHT0 + 4] = 0;
        r[LIGHT0 + 5] = f16_bits(1.0);
        r[LIGHT0 + 9] = 1;
        r[LIGHTING_AMBIENT] = 10 << 20;
        // D0 input N.H, abs (bit clear = abs on).
        r[LIGHTING_LUTINPUT_SELECT] = 0;
        r[LIGHTING_LUTINPUT_ABS] = 0;
        let mut luts = LightLuts::default();
        // D0(x) = x / 2 (linear ramp).
        for i in 0..256 {
            luts.t[LUT_D0][i] = lut_entry(i as f32 / 512.0, 1.0 / 512.0);
        }
        (r, luts)
    }

    #[test]
    fn lut_lookup_domains() {
        let mut l = LightLuts::default();
        for i in 0..256 {
            l.t[0][i] = lut_entry(i as f32 / 256.0, 1.0 / 256.0);
        }
        assert!((l.lookup(0, 0.5, true) - 0.5).abs() < 1e-3);
        assert!((l.lookup(0, -0.5, true) - 0.5).abs() < 1e-3, "abs input");
        // Signed: x = -0.5 -> index -64 -> entry 192.
        assert!((l.lookup(0, -0.5, false) - 0.75).abs() < 1e-3);
        assert!((l.lookup(0, 0.25, false) - 0.125).abs() < 1e-3);
        // Interpolation between entries.
        assert!((l.lookup(0, 0.5 + 0.5 / 256.0, true) - (0.5 + 0.5 / 256.0)).abs() < 1e-3);
    }

    /// The difference field is sign + magnitude. These entries are what
    /// Star Fox 64 3D uploads for its characters' distance attenuation
    /// (1 - x: value 0xFFF - 16 i, step 0x808 = -8/2048) and a D0 slope
    /// (0x801 = -1/2048, 0x800 = -0); read as two's complement the step
    /// was ~-1 per entry and the characters came out black with stripes.
    #[test]
    fn lut_difference_is_sign_and_magnitude() {
        assert_eq!(entry_diff(0x808FF0), -8);
        assert_eq!(entry_diff(0x0081D1), 8);
        assert_eq!(entry_diff(0x800000), 0);
        assert_eq!(entry_diff(0x7FF000), 2047);
        assert_eq!(entry_diff(0xFFF000), -2047);
        let mut l = LightLuts::default();
        l.t[LUT_DA][0] = 0x808FFF;
        for i in 1..256 {
            l.t[LUT_DA][i] = 0x808000 | (0x1000 - 16 * i as u32);
        }
        let mut prev = f32::INFINITY;
        for k in 0..=1000 {
            let x = k as f32 / 1000.0;
            let y = l.lookup(LUT_DA, x, true);
            assert!((y - (1.0 - x)).abs() < 2e-3, "DA({x}) = {y}");
            assert!(y <= prev + 1e-6, "DA must fall monotonically at {x}");
            prev = y;
        }
        // Signed domain: a falling slope of -1/2048 per entry.
        l.t[LUT_D0][10] = 0x8011D1;
        let y = l.lookup(LUT_D0, 10.5 / 128.0, false);
        assert!(
            (y - (0x1D1 as f32 / 4096.0 - 0.5 / 2048.0)).abs() < 1e-6,
            "{y}"
        );
        // The test helper writes the same encoding.
        assert_eq!(lut_entry(0.5, -8.0 / 2048.0), 0x808800);
        assert_eq!(lut_entry(0.5, 8.0 / 2048.0), 0x008800);
    }

    #[test]
    fn directional_light_diffuse_and_specular() {
        let (r, luts) = regs_one_light();
        let s = LightState::from_regs(&r, &Arc::new(luts)).unwrap();
        // Identity quaternion: N = +Z; view straight down +Z.
        let (p, sec) = s.shade([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0], &[0; 4]);
        assert!(
            (p[0] - (10.0 / 255.0 + 128.0 / 255.0)).abs() < 1e-3,
            "{p:?}"
        );
        assert!((p[1] - 128.0 / 255.0).abs() < 1e-3);
        // N.H = 1 -> D0 = 0.5 (ramp entry 255 + diff).
        assert!((sec[0] - 0.5).abs() < 2e-3, "{sec:?}");
        assert_eq!(p[3], 1.0);
        // Light from the side: N.L = 0 -> no diffuse.
        let mut r2 = r.clone();
        r2[LIGHT0 + 4] = f16_bits(1.0);
        r2[LIGHT0 + 5] = 0;
        let s = LightState::from_regs(&r2, &s.luts).unwrap();
        let (p, _) = s.shade([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0], &[0; 4]);
        assert!((p[1]).abs() < 1e-3);
        // A quaternion rotating +Z to +X faces that light.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let (p, _) = s.shade([0.0, h, 0.0, h], [0.0, 0.0, 1.0], &[0; 4]);
        assert!((p[1] - 128.0 / 255.0).abs() < 1e-3, "{p:?}");
    }

    #[test]
    fn distance_attenuation_and_shadow() {
        let (mut r, mut luts) = regs_one_light();
        // Positional light 2 units in front of the fragment, DA on.
        r[LIGHT0 + 9] = 0;
        r[LIGHT0 + 5] = f16_bits(2.0);
        r[LIGHTING_CONFIG1] &= !(1 << 24);
        // DA(x) = 1 - x; bias 0, scale 0.25 -> x = 0.5.
        for i in 0..256 {
            luts.t[LUT_DA][i] = lut_entry(1.0 - i as f32 / 256.0, -1.0 / 256.0);
        }
        r[LIGHT0 + 0xB] = 0x3D000; // float20 0.25
        let s = LightState::from_regs(&r, &Arc::new(luts)).unwrap();
        let (p, _) = s.shade([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0], &[0; 4]);
        assert!((p[1] - 0.5 * 128.0 / 255.0).abs() < 2e-3, "{p:?}");
        // Shadow from texture unit 0 on the primary colour.
        r[LIGHTING_CONFIG0] = 1 | 1 << 16;
        let s = LightState::from_regs(&r, &s.luts).unwrap();
        let (p, _) = s.shade(
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            &[0x0000_0000, 0, 0, 0],
        );
        assert!(p[1].abs() < 1e-3, "fully shadowed");
    }

    #[test]
    fn four_lanes_match_shade() {
        let mut seed = 0x9E37_79B9u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..300 {
            let mut r = vec![0u32; 0x300];
            r[LIGHTING_ENABLE0] = 1;
            r[LIGHTING_NUM_LIGHTS] = rnd() & 7;
            r[LIGHTING_LIGHT_PERMUTATION] = rnd();
            r[LIGHTING_CONFIG0] = rnd();
            r[LIGHTING_CONFIG1] = rnd();
            r[LIGHTING_AMBIENT] = rnd();
            r[LIGHTING_LUTINPUT_ABS] = rnd();
            r[LIGHTING_LUTINPUT_SELECT] = rnd() & 0x0777_7777;
            r[LIGHTING_LUTINPUT_SCALE] = rnd();
            for k in 0..8 {
                let b = LIGHT0 + k * 0x10;
                for j in 0..12 {
                    r[b + j] = rnd();
                }
                // Positions / spot directions in a sane float16 range.
                r[b + 4] = f16_bits((rnd() % 400) as f32 / 100.0 - 2.0)
                    | f16_bits((rnd() % 400) as f32 / 100.0 - 2.0) << 16;
                r[b + 5] = f16_bits((rnd() % 400) as f32 / 100.0 - 2.0);
            }
            let mut luts = LightLuts::default();
            for t in 0..24 {
                for i in 0..256 {
                    luts.t[t][i] = rnd() & 0xFF_FFFF;
                }
            }
            let Some(s) = LightState::from_regs(&r, &Arc::new(luts)) else {
                continue;
            };
            let mut f = || (rnd() % 4000) as f32 / 1000.0 - 2.0;
            let quat: [[f32; 4]; 4] = std::array::from_fn(|_| [f(), f(), f(), f()]);
            let mut view: [[f32; 3]; 4] = std::array::from_fn(|_| [f(), f(), f()]);
            if round % 7 == 0 {
                view[1] = [0.0; 3];
            }
            let tex: [[u32; 4]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| rnd()));
            let q4 = [0, 1, 2, 3].map(|c| F4::from_array([0, 1, 2, 3].map(|l| quat[l][c])));
            let v4 = [0, 1, 2].map(|c| F4::from_array([0, 1, 2, 3].map(|l| view[l][c])));
            let (p4, s4) = s.shade4(q4, v4, &tex);
            for l in 0..4 {
                let (p, sc) = s.shade(quat[l], view[l], &tex[l]);
                for c in 0..4 {
                    let (a, b) = (p4[c].to_array()[l], p[c]);
                    assert!(
                        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                        "round {round} lane {l} primary {c}: {a} vs {b}"
                    );
                    let (a, b) = (s4[c].to_array()[l], sc[c]);
                    assert!(
                        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                        "round {round} lane {l} secondary {c}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn quaternion_rotation() {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let v = rotate([0.0, h, 0.0, h], [0.0, 0.0, 1.0]);
        assert!((v[0] - 1.0).abs() < 1e-5 && v[2].abs() < 1e-5, "{v:?}");
        assert_eq!(
            rotate([0.0, 0.0, 0.0, 1.0], [1.0, 2.0, 3.0]),
            [1.0, 2.0, 3.0]
        );
    }
}
