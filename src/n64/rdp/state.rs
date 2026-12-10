//! Rasterizer state: the registers every RDP command writes, decoded
//! once per command so the per-pixel path only reads plain fields.

/// An 8-bit-per-channel colour held in `i32` lanes so the combiner can
/// run its signed arithmetic without conversions.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Rgba {
    pub r: i32,
    pub g: i32,
    pub b: i32,
    pub a: i32,
}

impl Rgba {
    pub const fn new(r: i32, g: i32, b: i32, a: i32) -> Self {
        Rgba { r, g, b, a }
    }

    /// From a packed 0xRRGGBBAA word.
    pub fn from_word(v: u32) -> Self {
        Rgba {
            r: (v >> 24) as i32 & 0xFF,
            g: (v >> 16) as i32 & 0xFF,
            b: (v >> 8) as i32 & 0xFF,
            a: v as i32 & 0xFF,
        }
    }

    pub fn to_word(self) -> u32 {
        (self.r as u32 & 0xFF) << 24
            | (self.g as u32 & 0xFF) << 16
            | (self.b as u32 & 0xFF) << 8
            | (self.a as u32 & 0xFF)
    }

    /// From a 5:5:5:1 halfword (channels widened by bit replication).
    #[inline]
    pub fn from_5551(v: u16) -> Self {
        let x = |c: u16| {
            let c = (c & 0x1F) as i32;
            (c << 3) | (c >> 2)
        };
        Rgba {
            r: x(v >> 11),
            g: x(v >> 6),
            b: x(v >> 1),
            a: if v & 1 != 0 { 0xFF } else { 0 },
        }
    }

    /// From an 8-bit intensity + 8-bit alpha halfword.
    #[inline]
    pub fn from_ia16(v: u16) -> Self {
        let i = (v >> 8) as i32;
        Rgba {
            r: i,
            g: i,
            b: i,
            a: (v & 0xFF) as i32,
        }
    }
}

/// Image formats (Set Tile / Set Texture Image / Set Color Image).
pub mod fmt {
    pub const RGBA: u8 = 0;
    pub const YUV: u8 = 1;
    pub const CI: u8 = 2;
    pub const IA: u8 = 3;
    pub const I: u8 = 4;
}

/// Texel sizes.
pub mod size {
    pub const B4: u8 = 0;
    pub const B8: u8 = 1;
    pub const B16: u8 = 2;
    pub const B32: u8 = 3;
}

/// Cycle types (Set Other Modes bits 53:52).
pub mod cycle {
    pub const ONE: u8 = 0;
    pub const TWO: u8 = 1;
    pub const COPY: u8 = 2;
    pub const FILL: u8 = 3;
}

/// One of the eight tile descriptors.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Tile {
    pub fmt: u8,
    pub size: u8,
    /// Row pitch in 64-bit TMEM words.
    pub line: u16,
    /// Start address in 64-bit TMEM words.
    pub tmem: u16,
    pub palette: u8,
    pub ct: bool,
    pub mt: bool,
    pub mask_t: u8,
    pub shift_t: u8,
    pub cs: bool,
    pub ms: bool,
    pub mask_s: u8,
    pub shift_s: u8,
    /// Tile bounds, 10.2 fixed point.
    pub sl: u16,
    pub tl: u16,
    pub sh: u16,
    pub th: u16,
}

impl Tile {
    pub fn set(&mut self, w: u64) {
        self.fmt = (w >> 53) as u8 & 7;
        self.size = (w >> 51) as u8 & 3;
        self.line = (w >> 41) as u16 & 0x1FF;
        self.tmem = (w >> 32) as u16 & 0x1FF;
        self.palette = (w >> 20) as u8 & 0xF;
        self.ct = w >> 19 & 1 != 0;
        self.mt = w >> 18 & 1 != 0;
        self.mask_t = (w >> 14) as u8 & 0xF;
        self.shift_t = (w >> 10) as u8 & 0xF;
        self.cs = w >> 9 & 1 != 0;
        self.ms = w >> 8 & 1 != 0;
        self.mask_s = (w >> 4) as u8 & 0xF;
        self.shift_s = w as u8 & 0xF;
    }

    pub fn set_size(&mut self, w: u64) {
        self.sl = (w >> 44) as u16 & 0xFFF;
        self.tl = (w >> 32) as u16 & 0xFFF;
        self.sh = (w >> 12) as u16 & 0xFFF;
        self.th = w as u16 & 0xFFF;
    }
}

/// Set Texture Image / Set Color Image.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Image {
    pub fmt: u8,
    pub size: u8,
    /// Width in pixels.
    pub width: u32,
    pub addr: u32,
}

impl Image {
    pub fn set(&mut self, w: u64) {
        self.fmt = (w >> 53) as u8 & 7;
        self.size = (w >> 51) as u8 & 3;
        self.width = ((w >> 32) as u32 & 0x3FF) + 1;
        self.addr = w as u32 & 0x03FF_FFFF;
    }
}

/// Set Scissor; bounds in 10.2 fixed point, XL/YL exclusive.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Scissor {
    pub xh: i32,
    pub yh: i32,
    pub xl: i32,
    pub yl: i32,
    /// Interlaced: draw every other line only.
    pub field: bool,
    /// With `field`: keep the odd lines (else the even ones).
    pub odd: bool,
}

/// Set Other Modes, decoded.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Modes {
    pub raw: u64,
    pub cycle: u8,
    pub persp: bool,
    pub detail: bool,
    pub sharpen: bool,
    pub lod: bool,
    pub tlut: bool,
    /// TLUT entries are IA16 (else RGBA16).
    pub tlut_ia: bool,
    pub bilinear: bool,
    pub mid_texel: bool,
    pub bi_lerp0: bool,
    pub bi_lerp1: bool,
    pub convert_one: bool,
    pub key: bool,
    pub rgb_dither: u8,
    pub alpha_dither: u8,
    /// Blender muxes per cycle: [P (m1a), A (m1b), M (m2a), B (m2b)].
    pub blend: [[u8; 4]; 2],
    pub force_blend: bool,
    pub alpha_cvg_sel: bool,
    pub cvg_x_alpha: bool,
    pub z_mode: u8,
    pub cvg_dest: u8,
    pub color_on_cvg: bool,
    pub image_read: bool,
    pub z_update: bool,
    pub z_compare: bool,
    pub aa: bool,
    pub z_prim: bool,
    pub dither_alpha: bool,
    pub alpha_compare: bool,
}

impl Modes {
    pub fn decode(w: u64) -> Self {
        let b = |n: u32| w >> n & 1 != 0;
        let f = |n: u32| (w >> n) as u8 & 3;
        Modes {
            raw: w,
            cycle: f(52),
            persp: b(51),
            detail: b(50),
            sharpen: b(49),
            lod: b(48),
            tlut: b(47),
            tlut_ia: b(46),
            bilinear: b(45),
            mid_texel: b(44),
            bi_lerp0: b(43),
            bi_lerp1: b(42),
            convert_one: b(41),
            key: b(40),
            rgb_dither: f(38),
            alpha_dither: f(36),
            blend: [[f(30), f(26), f(22), f(18)], [f(28), f(24), f(20), f(16)]],
            force_blend: b(14),
            alpha_cvg_sel: b(13),
            cvg_x_alpha: b(12),
            z_mode: f(10),
            cvg_dest: f(8),
            color_on_cvg: b(7),
            image_read: b(6),
            z_update: b(5),
            z_compare: b(4),
            aa: b(3),
            z_prim: b(2),
            dither_alpha: b(1),
            alpha_compare: b(0),
        }
    }
}

/// One combiner cycle's mux selections: (A - B) * C + D.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct CycleMux {
    pub rgb: [u8; 4],
    pub alpha: [u8; 4],
}

impl CycleMux {
    /// Whether any input of the cycle reads combiner input `k` (1 =
    /// texel 0, 2 = texel 1), colour or alpha.
    pub fn reads_texel(&self, k: u8) -> bool {
        let [a, b, c, d] = self.rgb;
        a == k || b == k || c == k || c == k + 7 || d == k || self.alpha.contains(&k)
    }
}

/// Set Combine, decoded into both cycles.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Combine {
    pub raw: u64,
    pub c: [CycleMux; 2],
    /// Texel samples the combiner reads: [1-cycle texel 0, 2-cycle tile
    /// 0, 2-cycle tile 1]. Sampling is free of side effects, so a
    /// sample no input reads is skipped.
    pub uses: [bool; 3],
}

impl Combine {
    pub fn decode(w: u64) -> Self {
        let g = |n: u32, bits: u32| (w >> n) as u8 & ((1u8 << bits) - 1);
        let mut c = Combine {
            raw: w,
            uses: [true; 3],
            c: [
                CycleMux {
                    rgb: [g(52, 4), g(28, 4), g(47, 5), g(15, 3)],
                    alpha: [g(44, 3), g(12, 3), g(41, 3), g(9, 3)],
                },
                CycleMux {
                    rgb: [g(37, 4), g(24, 4), g(32, 5), g(6, 3)],
                    alpha: [g(21, 3), g(3, 3), g(18, 3), g(0, 3)],
                },
            ],
        };
        let [c0, c1] = c.c;
        // 1-cycle: both texel inputs hold texel 0. 2-cycle: the second
        // cycle sees the two samples swapped (`Raster::pixel`).
        c.uses = [
            c1.reads_texel(1) || c1.reads_texel(2),
            c0.reads_texel(1) || c1.reads_texel(2),
            c0.reads_texel(2) || c1.reads_texel(1),
        ];
        c
    }
}

/// Chroma key (Set Key R / Set Key GB): per channel width (4.8),
/// center and scale.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Key {
    pub width: [i32; 3],
    pub center: [i32; 3],
    pub scale: [i32; 3],
}
