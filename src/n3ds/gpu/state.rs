//! The per-draw snapshot of everything after vertex processing:
//! rasterizer, texture units, lighting, combiners, fog and fragment
//! operations. Built from the registers when they changed since the
//! last draw, shared (`Arc`) by every triangle of the batch that uses it.

use super::combiner::Combiner;
use super::fb::MemRaw;
use super::fragment::{Blend, Fog, Stencil};
use super::lighting::{LightLuts, LightState};
use super::num::{f24, sfixed};
use super::proctex::{ProcTex, ProcTexLuts};
use super::regs::*;
use super::texture::{Decoded, Sampler, TexCache, TexFmt, TexKey, TexKind, Wrap};
use std::sync::Arc;

/// Interpolated attribute slots and the output semantic each holds.
pub const NSLOT: usize = 18;
pub const SLOT_SEM: [usize; NSLOT] = [
    8, 9, 10, 11, 12, 13, 14, 15, 16, 22, 23, 4, 5, 6, 7, 18, 19, 20,
];
pub const SLOT_COLOR: usize = 0;
pub const SLOT_TC0: usize = 4;
pub const SLOT_TC1: usize = 6;
pub const SLOT_TC0W: usize = 8;
pub const SLOT_TC2: usize = 9;
pub const SLOT_QUAT: usize = 11;
pub const SLOT_VIEW: usize = 15;

#[derive(Clone, Copy, Debug, Default)]
pub struct Scissor {
    pub mode: u8,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

pub struct DrawState {
    pub cull: u8,
    pub flat: bool,
    pub scissor: Scissor,
    pub pixel_mask: u8,
    /// Drawn pixels per buffer pixel along x / y (the internal scale): the
    /// pixel mask applies to buffer pixels.
    pub px_div: i32,
    pub w_buffer: bool,
    pub tex: [Option<Sampler>; 3],
    pub tex2_from_tc1: bool,
    pub tex3_coords: u8,
    pub proc: Option<ProcTex>,
    pub lod: bool,
    pub light: Option<LightState>,
    pub comb: Combiner,
    pub fog: Fog,
    pub alpha_test: Option<(u8, u8)>,
    pub stencil: Stencil,
    pub depth_test: bool,
    pub depth_func: u8,
    pub depth_write: bool,
    pub stencil_write: bool,
    pub stencil_read: bool,
    pub depth_read: bool,
    pub color_read: bool,
    /// Per channel write enables (r, g, b, a).
    pub color_mask: [bool; 4],
    pub color_write: bool,
    pub blend: Blend,
    /// Bits 0-3: texture units sampled.
    pub need_tex: u8,
    /// Attribute slots interpolated (0..nslots).
    pub nslots: usize,
}

/// Shared tables that live outside the register file.
pub struct Tables {
    pub light: Arc<LightLuts>,
    pub fog: Arc<[u32; 128]>,
    pub proc: Arc<ProcTexLuts>,
}

/// Where a draw's textures come from: decoded memory (`TexCache::get`) or
/// a surface drawn at the internal scale.
pub type TexFetch<'a> = dyn FnMut(TexKey) -> Option<Arc<Decoded>> + 'a;

impl DrawState {
    /// The draw state from the registers; textures from `cache` / `raw`.
    pub fn build(
        r: &[u32],
        t: &Tables,
        cache: &mut TexCache,
        raw: &MemRaw,
        epoch: u64,
    ) -> DrawState {
        DrawState::build_with(r, t, &mut |key| cache.get(raw, key, epoch), 1)
    }

    /// `build` with textures from `fetch`, for a target drawn at `scale`
    /// pixels per buffer pixel (scissor and pixel mask in drawn pixels).
    pub fn build_with(r: &[u32], t: &Tables, fetch: &mut TexFetch, scale: u32) -> DrawState {
        let comb = Combiner::from_regs(r);
        let light = LightState::from_regs(r, &t.light);
        let srcs = comb.sources_used();
        let tcfg = r[TEXUNIT_CONFIG];
        let mut need_tex = ((srcs >> 3) & 15) as u8;
        if let Some(l) = &light {
            if l.bump_mode != 0 {
                need_tex |= 1 << l.bump_unit;
            }
            if l.shadow_enable {
                need_tex |= 1 << l.shadow_unit;
            }
        }
        let enabled = (tcfg & 7) as u8 | (((tcfg >> 10) & 1) << 3) as u8;
        need_tex &= enabled;
        let mut tex: [Option<Sampler>; 3] = [None, None, None];
        for u in 0..3 {
            if need_tex >> u & 1 != 0 {
                tex[u] = sampler(r, u, fetch);
            }
        }
        let tex2_from_tc1 = tcfg >> 13 & 1 != 0;
        let tex3_coords = bits(tcfg, 8, 9) as u8;
        let proc = if need_tex & 8 != 0 {
            Some(ProcTex::from_regs(r, &t.proc))
        } else {
            None
        };
        let fog = Fog::from_regs(r, &t.fog);
        let at = r[FRAGOP_ALPHA_TEST];
        let dcm = r[DEPTH_COLOR_MASK];
        let dread = r[DEPTHBUFFER_READ];
        let dwrite = r[DEPTHBUFFER_WRITE];
        let mut nslots = if srcs & 1 != 0 || r[FLAT_SHADING] & 1 != 0 {
            4
        } else {
            0
        };
        let tc_used = |u: usize| need_tex >> u & 1 != 0;
        if tc_used(0) {
            nslots = nslots.max(SLOT_TC0 + 2);
            if let Some(s) = &tex[0] {
                if s.kind != TexKind::Tex2d {
                    nslots = nslots.max(SLOT_TC0W + 1);
                }
            }
        }
        if tc_used(1) || (tc_used(2) && tex2_from_tc1) {
            nslots = nslots.max(SLOT_TC1 + 2);
        }
        if tc_used(2) && !tex2_from_tc1 {
            nslots = nslots.max(SLOT_TC2 + 2);
        }
        if tc_used(3) {
            nslots = nslots.max(match tex3_coords {
                0 => SLOT_TC0 + 2,
                1 => SLOT_TC1 + 2,
                _ => SLOT_TC2 + 2,
            });
        }
        if light.is_some() {
            nslots = NSLOT;
        }
        let mut scissor = Scissor {
            mode: (r[SCISSORTEST_MODE] & 3) as u8,
            x1: bits(r[SCISSORTEST_POS], 0, 9) as i32,
            y1: bits(r[SCISSORTEST_POS], 16, 25) as i32,
            x2: bits(r[SCISSORTEST_DIM], 0, 9) as i32,
            y2: bits(r[SCISSORTEST_DIM], 16, 25) as i32,
        };
        let k = scale.max(1) as i32;
        if k > 1 {
            // Buffer pixel x covers drawn pixels k x .. k x + k - 1.
            scissor.x1 *= k;
            scissor.y1 *= k;
            scissor.x2 = scissor.x2 * k + k - 1;
            scissor.y2 = scissor.y2 * k + k - 1;
        }
        DrawState {
            cull: (r[FACECULLING_CONFIG] & 3) as u8,
            flat: r[FLAT_SHADING] & 1 != 0,
            scissor,
            pixel_mask: bits(r[RASTER_PIXEL_MASK], 8, 9) as u8,
            px_div: k,
            w_buffer: r[DEPTHMAP_MODE] & 1 == 0,
            tex,
            tex2_from_tc1,
            tex3_coords,
            proc,
            lod: r[TEXUNIT_LOD_ENABLE] & 1 != 0,
            light,
            comb,
            fog,
            alpha_test: if at & 1 != 0 {
                Some((bits(at, 4, 6) as u8, bits(at, 8, 15) as u8))
            } else {
                None
            },
            stencil: Stencil::from_regs(r),
            depth_test: dcm & 1 != 0,
            depth_func: if dcm & 1 != 0 {
                bits(dcm, 4, 6) as u8
            } else {
                1
            },
            depth_write: dcm >> 12 & 1 != 0 && dwrite >> 1 & 1 != 0,
            stencil_write: dwrite & 1 != 0,
            stencil_read: dread & 1 != 0,
            depth_read: dread >> 1 & 1 != 0,
            color_read: r[COLORBUFFER_READ] & 0xF != 0,
            color_mask: [
                dcm >> 8 & 1 != 0,
                dcm >> 9 & 1 != 0,
                dcm >> 10 & 1 != 0,
                dcm >> 11 & 1 != 0,
            ],
            color_write: r[COLORBUFFER_WRITE] & 0xF != 0,
            blend: Blend::from_regs(r),
            need_tex,
            nslots,
        }
    }
}

/// The geometry-side registers used per vertex / triangle.
#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub half_w: f32,
    pub half_h: f32,
    pub x: f32,
    pub y: f32,
    pub depth_scale: f32,
    pub depth_offset: f32,
    pub clip: Option<[f32; 4]>,
}

impl Viewport {
    /// The window transform of a target drawn at `k` pixels per buffer
    /// pixel (positions scaled by k; depth unchanged).
    pub fn scaled(mut self, k: u32) -> Viewport {
        if k > 1 {
            let k = k as f32;
            self.half_w *= k;
            self.half_h *= k;
            self.x *= k;
            self.y *= k;
        }
        self
    }

    pub fn from_regs(r: &[u32]) -> Viewport {
        let (scale, offset) = if r[DEPTHMAP_ENABLE] & 1 != 0 {
            (f24(r[DEPTHMAP_SCALE]), f24(r[DEPTHMAP_OFFSET]))
        } else {
            (-1.0, 0.0)
        };
        Viewport {
            half_w: f24(r[VIEWPORT_WIDTH]),
            half_h: f24(r[VIEWPORT_HEIGHT]),
            x: super::num::sext(bits(r[VIEWPORT_XY], 0, 9), 10) as f32,
            y: super::num::sext(bits(r[VIEWPORT_XY], 16, 25), 10) as f32,
            depth_scale: scale,
            depth_offset: offset,
            clip: if r[FRAGOP_CLIP] & 1 != 0 {
                Some([0, 1, 2, 3].map(|k| f24(r[FRAGOP_CLIP_DATA0 + k])))
            } else {
                None
            },
        }
    }
}

fn sampler(r: &[u32], unit: usize, fetch: &mut TexFetch) -> Option<Sampler> {
    let b = TEXUNIT_BASE[unit];
    let dim = r[b + 1];
    let param = r[b + 2];
    let lod = r[b + 3];
    let addr_reg = r[b + 4];
    let ty = match unit {
        0 => r[TEX0_TYPE],
        1 => r[TEX1_TYPE],
        _ => r[TEX2_TYPE],
    };
    let fmt = TexFmt::from_reg(ty);
    let (h, w) = (bits(dim, 0, 10), bits(dim, 16, 26));
    let kind = if unit == 0 {
        match bits(param, 28, 30) {
            0 => TexKind::Tex2d,
            1 => TexKind::Cube,
            2 => TexKind::Shadow2d,
            3 => TexKind::Projection,
            4 => TexKind::ShadowCube,
            _ => TexKind::Disabled,
        }
    } else {
        TexKind::Tex2d
    };
    if kind == TexKind::Disabled || w < 8 || h < 8 {
        return None;
    }
    let max_level = bits(lod, 16, 19);
    let mut levels = 1;
    while levels <= max_level && (w >> levels) >= 8 && (h >> levels) >= 8 {
        levels += 1;
    }
    let key = |addr: u32| TexKey {
        addr,
        w: w as u16,
        h: h as u16,
        fmt,
        levels: levels as u8,
    };
    let base = (addr_reg & 0x0FFF_FFFF) << 3;
    let faces = if matches!(kind, TexKind::Cube | TexKind::ShadowCube) {
        let mut v = Vec::with_capacity(6);
        for f in 0..6 {
            let a = if f == 0 {
                base
            } else {
                ((addr_reg & 0x0FC0_0000) | (r[b + 4 + f] & 0x3F_FFFF)) << 3
            };
            v.push(fetch(key(a))?);
        }
        v
    } else {
        vec![fetch(key(base))?]
    };
    Some(Sampler {
        kind,
        faces,
        mag_linear: param >> 1 & 1 != 0,
        min_linear: param >> 2 & 1 != 0,
        mip_linear: param >> 24 & 1 != 0,
        wrap_s: Wrap::from_reg(bits(param, 12, 14)),
        wrap_t: Wrap::from_reg(bits(param, 8, 10)),
        border: r[b],
        bias: sfixed(lod, 13, 8),
        min_level: bits(lod, 24, 27) as f32,
        max_level: max_level as f32,
    })
}
