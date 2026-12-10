//! The rasterizer proper: every piece of state the command stream
//! writes, and the command interpreter. Self-contained (owns TMEM and
//! all registers; only borrows RDRAM per command) so it can move to a
//! worker thread.

use super::state::{Combine, Image, Key, Modes, Rgba, Scissor, Tile, cycle};
use super::tmem::{Texels, Tmem};
use super::walk::{Attr, Walk};
use super::{Target, Vram};

/// Command lengths in 64-bit words, indexed by the 6-bit command id.
pub fn command_words(id: u8) -> usize {
    match id {
        0x08..=0x0F => {
            4 + if id & 4 != 0 { 8 } else { 0 }
                + if id & 2 != 0 { 8 } else { 0 }
                + if id & 1 != 0 { 2 } else { 0 }
        }
        0x24 | 0x25 => 2,
        _ => 1,
    }
}

pub fn command_name(id: u8) -> &'static str {
    match id {
        0x00 => "NOP",
        0x08 => "TRI",
        0x09 => "TRI_Z",
        0x0A => "TRI_TEX",
        0x0B => "TRI_TEX_Z",
        0x0C => "TRI_SHADE",
        0x0D => "TRI_SHADE_Z",
        0x0E => "TRI_SHADE_TEX",
        0x0F => "TRI_SHADE_TEX_Z",
        0x24 => "TEX_RECT",
        0x25 => "TEX_RECT_FLIP",
        0x26 => "SYNC_LOAD",
        0x27 => "SYNC_PIPE",
        0x28 => "SYNC_TILE",
        0x29 => "SYNC_FULL",
        0x2A => "SET_KEY_GB",
        0x2B => "SET_KEY_R",
        0x2C => "SET_CONVERT",
        0x2D => "SET_SCISSOR",
        0x2E => "SET_PRIM_DEPTH",
        0x2F => "SET_OTHER_MODES",
        0x30 => "LOAD_TLUT",
        0x32 => "SET_TILE_SIZE",
        0x33 => "LOAD_BLOCK",
        0x34 => "LOAD_TILE",
        0x35 => "SET_TILE",
        0x36 => "FILL_RECT",
        0x37 => "SET_FILL_COLOR",
        0x38 => "SET_FOG_COLOR",
        0x39 => "SET_BLEND_COLOR",
        0x3A => "SET_PRIM_COLOR",
        0x3B => "SET_ENV_COLOR",
        0x3C => "SET_COMBINE",
        0x3D => "SET_TEXTURE_IMAGE",
        0x3E => "SET_Z_IMAGE",
        0x3F => "SET_COLOR_IMAGE",
        _ => "INVALID",
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub commands: u64,
    pub triangles: u64,
    pub rects: u64,
    pub pixels: u64,
}

pub struct Raster {
    pub tmem: Tmem,
    pub tiles: [Tile; 8],
    pub modes: Modes,
    pub combine: Combine,
    pub prim: Rgba,
    pub env: Rgba,
    pub blend: Rgba,
    pub fog: Rgba,
    pub fill: u32,
    pub prim_lod_frac: i32,
    pub prim_min_level: i32,
    pub prim_z: u16,
    pub prim_dz: u16,
    pub key: Key,
    /// Set Convert K0..K5 (9-bit signed).
    pub k: [i32; 6],
    pub tex_image: Image,
    pub color_image: Image,
    pub z_image: u32,
    pub scissor: Scissor,
    /// Noise / random dither generator.
    pub rng: u32,
    pub stats: Stats,
    /// Work units spent by the last command (pixel clocks + setup).
    pub(super) work: u32,
    /// Helper threads for large primitives (worker-thread mode only).
    pub(super) pool: Option<std::sync::Arc<super::pool::Pool>>,
    /// Scanline buffer reused by `walk`.
    pub(super) lines: Vec<super::walk::Line>,
    /// Upscale factor of the shadow this raster draws (0: native).
    pub(super) hi_n: u32,
    /// Shadow drawing: (band, bands) — this raster draws only the rows
    /// of its stripes (`hi_owns`).
    pub(super) hi_stripe: (u32, u32),
    /// Upscaled drawing: textures loaded from shadowed frame buffers.
    pub(super) fb: [Option<super::tex::FbTex>; 4],
}

impl Default for Raster {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn sext(v: u64, bits: u32) -> i32 {
    let s = 64 - bits;
    ((v << s) as i64 >> s) as i32
}

impl Raster {
    pub fn new() -> Self {
        Raster {
            tmem: Tmem::default(),
            tiles: [Tile::default(); 8],
            modes: Modes::default(),
            combine: Combine::default(),
            prim: Rgba::default(),
            env: Rgba::default(),
            blend: Rgba::default(),
            fog: Rgba::default(),
            fill: 0,
            prim_lod_frac: 0,
            prim_min_level: 0,
            prim_z: 0,
            prim_dz: 0,
            key: Key::default(),
            k: [0; 6],
            tex_image: Image::default(),
            color_image: Image::default(),
            z_image: 0,
            scissor: Scissor::default(),
            rng: 0x1234_5679,
            stats: Stats::default(),
            work: 0,
            pool: None,
            lines: Vec::new(),
            hi_n: 0,
            hi_stripe: (0, 1),
            fb: [None; 4],
        }
    }

    /// Shadow row `y` is this raster's to draw.
    #[inline]
    pub(super) fn hi_owns(&self, y: i32) -> bool {
        let (b, k) = self.hi_stripe;
        k <= 1 || (y as u32 / super::hires::STRIPE) % k == b
    }

    /// A raster with the same drawing state (registers, tiles, TMEM),
    /// fresh statistics and no helpers.
    pub fn clone_state(&self) -> Raster {
        let mut r = Raster::new();
        r.tmem.bytes.copy_from_slice(&self.tmem.bytes[..]);
        r.tiles = self.tiles;
        r.modes = self.modes;
        r.combine = self.combine;
        r.prim = self.prim;
        r.env = self.env;
        r.blend = self.blend;
        r.fog = self.fog;
        r.fill = self.fill;
        r.prim_lod_frac = self.prim_lod_frac;
        r.prim_min_level = self.prim_min_level;
        r.prim_z = self.prim_z;
        r.prim_dz = self.prim_dz;
        r.key = self.key;
        r.k = self.k;
        r.tex_image = self.tex_image;
        r.color_image = self.color_image;
        r.z_image = self.z_image;
        r.scissor = self.scissor;
        r.rng = self.rng;
        r
    }

    /// Run one complete command. Returns true for SYNC_FULL.
    pub fn execute(&mut self, cmd: &[u64], rd: &mut Vram) -> bool {
        self.execute_with(cmd, rd, None)
    }

    /// `execute`, with texture loads reading `copy` (the bytes they
    /// read, captured when the command was queued) instead of RDRAM.
    pub fn execute_with(&mut self, cmd: &[u64], rd: &mut Vram, copy: Option<&Texels>) -> bool {
        let whole = Texels {
            mem: &rd.mem[..],
            base: 0,
        };
        let tx = copy.unwrap_or(&whole);
        let w0 = cmd[0];
        let id = (w0 >> 56) as u8 & 0x3F;
        self.stats.commands += 1;
        self.work = 1;
        match id {
            0x08..=0x0F => self.triangle(id, cmd, rd),
            0x24 | 0x25 => self.tex_rect(cmd, id == 0x25, rd),
            0x29 => return true,
            0x2A => {
                self.key.width[1] = (w0 >> 44) as i32 & 0xFFF;
                self.key.width[2] = (w0 >> 32) as i32 & 0xFFF;
                self.key.center[1] = (w0 >> 24) as i32 & 0xFF;
                self.key.scale[1] = (w0 >> 16) as i32 & 0xFF;
                self.key.center[2] = (w0 >> 8) as i32 & 0xFF;
                self.key.scale[2] = w0 as i32 & 0xFF;
            }
            0x2B => {
                self.key.width[0] = (w0 >> 16) as i32 & 0xFFF;
                self.key.center[0] = (w0 >> 8) as i32 & 0xFF;
                self.key.scale[0] = w0 as i32 & 0xFF;
            }
            0x2C => {
                for i in 0..6 {
                    self.k[i] = sext(w0 >> (45 - 9 * i as u32), 9);
                }
            }
            0x2D => {
                self.scissor = Scissor {
                    xh: (w0 >> 44) as i32 & 0xFFF,
                    yh: (w0 >> 32) as i32 & 0xFFF,
                    xl: (w0 >> 12) as i32 & 0xFFF,
                    yl: w0 as i32 & 0xFFF,
                    field: w0 >> 25 & 1 != 0,
                    odd: w0 >> 24 & 1 != 0,
                };
            }
            0x2E => {
                self.prim_z = (w0 >> 16) as u16;
                self.prim_dz = w0 as u16;
            }
            0x2F => self.modes = Modes::decode(w0),
            0x30 => {
                let t = (w0 >> 24) as usize & 7;
                self.tiles[t].set_size(w0);
                let tile = self.tiles[t];
                let s0 = (w0 >> 44) as u32 & 0xFFF;
                let t0 = (w0 >> 32) as u32 & 0xFFF;
                let s1 = (w0 >> 12) as u32 & 0xFFF;
                self.tmem
                    .load_tlut(tx, &self.tex_image, &tile, s0 >> 2, t0 >> 2, s1 >> 2);
                self.work += (s1 >> 2).saturating_sub(s0 >> 2) + 1;
            }
            0x32 => self.tiles[(w0 >> 24) as usize & 7].set_size(w0),
            0x33 => {
                let t = (w0 >> 24) as usize & 7;
                let s0 = (w0 >> 44) as u32 & 0xFFF;
                let t0 = (w0 >> 32) as u32 & 0xFFF;
                let s1 = (w0 >> 12) as u32 & 0xFFF;
                let dxt = w0 as u32 & 0xFFF;
                {
                    let tile = &mut self.tiles[t];
                    tile.sl = s0 as u16;
                    tile.tl = t0 as u16;
                    tile.sh = s1 as u16;
                    tile.th = dxt as u16;
                }
                if s1 >= s0 {
                    let tile = self.tiles[t];
                    let count = s1 - s0 + 1;
                    self.tmem
                        .load_block(tx, &self.tex_image, &tile, s0, t0, count, dxt);
                    self.work += count / 4 + 1;
                }
            }
            0x34 => {
                let t = (w0 >> 24) as usize & 7;
                self.tiles[t].set_size(w0);
                let tile = self.tiles[t];
                let (s0, t0) = ((tile.sl >> 2) as u32, (tile.tl >> 2) as u32);
                let (s1, t1) = ((tile.sh >> 2) as u32, (tile.th >> 2) as u32);
                self.tmem
                    .load_tile(tx, &self.tex_image, &tile, s0, t0, s1, t1);
                if s1 >= s0 && t1 >= t0 {
                    self.work += (s1 - s0 + 1) * (t1 - t0 + 1) / 4 + 1;
                }
            }
            0x35 => self.tiles[(w0 >> 24) as usize & 7].set(w0),
            0x36 => self.fill_rect(w0, rd),
            0x37 => self.fill = w0 as u32,
            0x38 => self.fog = Rgba::from_word(w0 as u32),
            0x39 => self.blend = Rgba::from_word(w0 as u32),
            0x3A => {
                self.prim_min_level = (w0 >> 40) as i32 & 0x1F;
                self.prim_lod_frac = (w0 >> 32) as i32 & 0xFF;
                self.prim = Rgba::from_word(w0 as u32);
            }
            0x3B => self.env = Rgba::from_word(w0 as u32),
            0x3C => self.combine = Combine::decode(w0),
            0x3D => self.tex_image.set(w0),
            0x3E => self.z_image = w0 as u32 & 0x03FF_FFFF,
            0x3F => self.color_image.set(w0),
            _ => {}
        }
        false
    }

    fn triangle(&mut self, id: u8, cmd: &[u64], rd: &mut Vram) {
        let w = Self::triangle_walk(id, cmd);
        self.stats.triangles += 1;
        self.walk(&w, rd);
    }

    /// The edge walk of triangle command `id`.
    pub(super) fn triangle_walk(id: u8, cmd: &[u64]) -> Walk {
        let w0 = cmd[0];
        let shade = id & 4 != 0;
        let tex = id & 2 != 0;
        let zbuf = id & 1 != 0;
        let mut w = Walk {
            lft: w0 >> 55 & 1 != 0,
            levels: (w0 >> 51) as u8 & 7,
            tile: (w0 >> 48) as u8 & 7,
            yl: sext(w0 >> 32, 14),
            ym: sext(w0 >> 16, 14),
            yh: sext(w0, 14),
            xl: (cmd[1] >> 32) as i32,
            dxldy: cmd[1] as i32,
            xh: (cmd[2] >> 32) as i32,
            dxhdy: cmd[2] as i32,
            xm: (cmd[3] >> 32) as i32,
            dxmdy: cmd[3] as i32,
            shade,
            tex,
            rect: false,
            int_origin: false,
            ..Walk::default()
        };
        let mut i = 4;
        // Coefficient lane `l` of a 4x16-bit integer word + fraction word.
        let lane = |int: u64, frac: u64, l: u32| -> i32 {
            let sh = 48 - 16 * l;
            ((((int >> sh) & 0xFFFF) << 16) | ((frac >> sh) & 0xFFFF)) as u32 as i32
        };
        if shade {
            let c = &cmd[i..i + 8];
            let set = |a: &mut Attr, int: u64, frac: u64| {
                a.r = lane(int, frac, 0);
                a.g = lane(int, frac, 1);
                a.b = lane(int, frac, 2);
                a.a = lane(int, frac, 3);
            };
            set(&mut w.base, c[0], c[2]);
            set(&mut w.dx, c[1], c[3]);
            set(&mut w.de, c[4], c[6]);
            set(&mut w.dy, c[5], c[7]);
            i += 8;
        }
        if tex {
            let c = &cmd[i..i + 8];
            let set = |a: &mut Attr, int: u64, frac: u64| {
                a.s = lane(int, frac, 0);
                a.t = lane(int, frac, 1);
                a.w = lane(int, frac, 2);
            };
            set(&mut w.base, c[0], c[2]);
            set(&mut w.dx, c[1], c[3]);
            set(&mut w.de, c[4], c[6]);
            set(&mut w.dy, c[5], c[7]);
            i += 8;
        }
        if zbuf {
            w.base.z = (cmd[i] >> 32) as i32;
            w.dx.z = cmd[i] as i32;
            w.de.z = (cmd[i + 1] >> 32) as i32;
            w.dy.z = cmd[i + 1] as i32;
        }
        w
    }

    fn tex_rect(&mut self, cmd: &[u64], flip: bool, rd: &mut Vram) {
        let [xh, yh, xl, yl, tile, s, t, dsdx, dtdy] = Self::tex_rect_fields(cmd);
        let tile = tile as u8;
        self.stats.rects += 1;
        match self.modes.cycle {
            cycle::COPY => self.copy_rect(rd, tile, xh, yh, xl, yl, s, t, dsdx, dtdy, flip),
            cycle::FILL => self.fill_rect_area(rd, xh, yh, xl, yl),
            _ => {
                let w = Self::tex_rect_walk(cmd, flip);
                self.walk(&w, rd);
            }
        }
    }

    /// Texture rectangle fields: (xh, yh, xl, yl, tile, s, t, dsdx, dtdy).
    pub(super) fn tex_rect_fields(cmd: &[u64]) -> [i32; 9] {
        let (w0, w1) = (cmd[0], cmd[1]);
        [
            (w0 >> 12) as i32 & 0xFFF,
            w0 as i32 & 0xFFF,
            (w0 >> 44) as i32 & 0xFFF,
            (w0 >> 32) as i32 & 0xFFF,
            (w0 >> 24) as i32 & 7,
            (w1 >> 48) as i16 as i32,
            (w1 >> 32) as i16 as i32,
            (w1 >> 16) as i16 as i32,
            w1 as i16 as i32,
        ]
    }

    /// The 1/2-cycle edge walk of a texture rectangle.
    pub(super) fn tex_rect_walk(cmd: &[u64], flip: bool) -> Walk {
        let [xh, yh, xl, yl, tile, s, t, dsdx, dtdy] = Self::tex_rect_fields(cmd);
        let tile = tile as u8;
        let mut w = Walk {
            lft: true,
            tile,
            levels: 0,
            yh,
            ym: yl,
            yl,
            xh: xh << 14,
            xm: xl << 14,
            xl: xl << 14,
            tex: true,
            rect: true,
            int_origin: true,
            ..Walk::default()
        };
        w.base.s = s << 16;
        w.base.t = t << 16;
        // s5.10 per pixel -> s10.5 per pixel in the 16.16 lanes.
        let (dx_lane, dy_lane) = (dsdx << 11, dtdy << 11);
        if flip {
            w.dx.t = dy_lane;
            w.de.s = dx_lane;
        } else {
            w.dx.s = dx_lane;
            w.de.t = dy_lane;
        }
        w.dy = w.de;
        w
    }

    fn fill_rect(&mut self, w0: u64, rd: &mut Vram) {
        let xl = (w0 >> 44) as i32 & 0xFFF;
        let yl = (w0 >> 32) as i32 & 0xFFF;
        let xh = (w0 >> 12) as i32 & 0xFFF;
        let yh = w0 as i32 & 0xFFF;
        self.stats.rects += 1;
        match self.modes.cycle {
            cycle::FILL | cycle::COPY => self.fill_rect_area(rd, xh, yh, xl, yl),
            _ => {
                let w = Self::fill_rect_walk(w0);
                self.walk(&w, rd);
            }
        }
    }

    /// The 1/2-cycle edge walk of a fill rectangle.
    pub(super) fn fill_rect_walk(w0: u64) -> Walk {
        let xl = (w0 >> 44) as i32 & 0xFFF;
        let yl = (w0 >> 32) as i32 & 0xFFF;
        let xh = (w0 >> 12) as i32 & 0xFFF;
        let yh = w0 as i32 & 0xFFF;
        Walk {
            lft: true,
            yh,
            ym: yl,
            yl,
            xh: xh << 14,
            xm: xl << 14,
            xl: xl << 14,
            rect: true,
            int_origin: true,
            ..Walk::default()
        }
    }

    /// Fill/copy-mode rectangle bounds: inclusive of the lower-right
    /// pixel, clipped to the (exclusive) scissor. Returns
    /// (x0, x1, y0, y1) inclusive, or None when empty.
    pub(super) fn inclusive_bounds(
        &self,
        xh: i32,
        yh: i32,
        xl: i32,
        yl: i32,
    ) -> Option<(i32, i32, i32, i32)> {
        let sc = &self.scissor;
        let x0 = (xh.max(sc.xh) + 3) >> 2;
        let y0 = (yh.max(sc.yh) + 3) >> 2;
        let x1 = (xl >> 2).min((sc.xl - 1) >> 2);
        let y1 = (yl >> 2).min((sc.yl - 1) >> 2);
        (x0 <= x1 && y0 <= y1).then_some((x0, x1, y0, y1))
    }

    #[inline]
    pub(super) fn line_kept(&self, y: i32) -> bool {
        !self.scissor.field || (y & 1 != 0) == self.scissor.odd
    }

    fn fill_rect_area(&mut self, rd: &mut Vram, xh: i32, yh: i32, xl: i32, yl: i32) {
        let Some((x0, x1, y0, y1)) = self.inclusive_bounds(xh, yh, xl, yl) else {
            return;
        };
        let img = self.color_image;
        let fill = self.fill;
        let mut count = 0u32;
        for y in y0..=y1 {
            if !self.line_kept(y) {
                continue;
            }
            let row = (y as u32).wrapping_mul(img.width);
            for x in x0..=x1 {
                let idx = row.wrapping_add(x as u32);
                fill_pixel(rd, &img, idx, x as u32, fill);
                count += 1;
            }
        }
        self.stats.pixels += count as u64;
        // Fill mode writes 64 bits per clock.
        let per_clock = match img.size {
            1 => 8,
            2 => 4,
            _ => 2,
        };
        self.work += count / per_clock + 1;
    }
}

/// Fill-mode store of pixel `idx` (`x` picks the lane of the 32-bit
/// fill pattern).
#[inline]
pub(super) fn fill_pixel<T: Target>(rd: &mut T, img: &Image, idx: u32, x: u32, fill: u32) {
    let (mem, hidden) = rd.color();
    match img.size {
        1 => {
            let a = (img.addr.wrapping_add(idx) & T::MASK) as usize;
            mem[a] = (fill >> (24 - 8 * (x & 3))) as u8;
        }
        2 => {
            let a = (img.addr.wrapping_add(idx << 1) & (T::MASK & !1)) as usize;
            let v = if x & 1 == 0 { fill >> 16 } else { fill } as u16;
            mem[a] = (v >> 8) as u8;
            mem[a + 1] = v as u8;
            hidden[a >> 1] = if v & 1 != 0 { 3 } else { 0 };
        }
        3 => {
            let a = (img.addr.wrapping_add(idx << 2) & (T::MASK & !3)) as usize;
            mem[a..a + 4].copy_from_slice(&fill.to_be_bytes());
            hidden[a >> 1] = if fill >> 16 & 1 != 0 { 3 } else { 0 };
            hidden[(a >> 1) + 1] = if fill & 1 != 0 { 3 } else { 0 };
        }
        _ => {}
    }
}
