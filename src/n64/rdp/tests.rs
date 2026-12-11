//! Hand-built command lists rendered into RDRAM, checked pixel by pixel.

use super::pixel::{cc_eq, dz_encode, shade_clamp, wrap9};
use super::tex::persp;
use super::*;
use crate::n64::mem::{Rdram, intr};

const FB: u32 = 0x10_0000;
const ZB: u32 = 0x20_0000;
const TEX: u32 = 0x30_0000;
const LIST: u32 = 0x40_0000;
const W: u32 = 32;

/// Command list builder.
#[derive(Default)]
struct Gfx(Vec<u64>);

fn op(id: u64) -> u64 {
    id << 56
}

fn q(px: u32) -> u64 {
    (px as u64) << 2
}

/// Mode bits used by most tests: 1-cycle, no dither, blender P = pixel.
const ONE_CYCLE: u64 = 1 << 43 | 1 << 42 | 3 << 38 | 3 << 36 | 1 << 22;
const COPY: u64 = 2 << 52 | 3 << 38 | 3 << 36;
const FILL: u64 = 3 << 52;

/// Combiner selections (same for both cycles).
fn combine(rgb: [u64; 4], alpha: [u64; 4]) -> u64 {
    let [a, b, c, d] = rgb;
    let [aa, ab, ac, ad] = alpha;
    a << 52
        | c << 47
        | aa << 44
        | ac << 41
        | a << 37
        | c << 32
        | b << 28
        | b << 24
        | aa << 21
        | ac << 18
        | d << 15
        | ab << 12
        | ad << 9
        | d << 6
        | ab << 3
        | ad
}

const CC_SHADE: ([u64; 4], [u64; 4]) = ([15, 15, 31, 4], [7, 7, 7, 4]);
const CC_PRIM: ([u64; 4], [u64; 4]) = ([15, 15, 31, 3], [7, 7, 7, 3]);
const CC_TEX0: ([u64; 4], [u64; 4]) = ([15, 15, 31, 1], [7, 7, 7, 1]);

impl Gfx {
    fn push(&mut self, w: u64) -> &mut Self {
        self.0.push(w);
        self
    }
    fn color_image(&mut self, size: u64, width: u32, addr: u32) -> &mut Self {
        self.push(op(0x3F) | size << 51 | ((width - 1) as u64) << 32 | addr as u64)
    }
    fn z_image(&mut self, addr: u32) -> &mut Self {
        self.push(op(0x3E) | addr as u64)
    }
    fn tex_image(&mut self, fmt: u64, size: u64, width: u32, addr: u32) -> &mut Self {
        self.push(op(0x3D) | fmt << 53 | size << 51 | ((width - 1) as u64) << 32 | addr as u64)
    }
    fn scissor(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) -> &mut Self {
        self.push(op(0x2D) | q(x0) << 44 | q(y0) << 32 | q(x1) << 12 | q(y1))
    }
    fn modes(&mut self, raw: u64) -> &mut Self {
        self.push(op(0x2F) | raw)
    }
    fn combine(&mut self, cc: ([u64; 4], [u64; 4])) -> &mut Self {
        self.push(op(0x3C) | combine(cc.0, cc.1))
    }
    fn fill_color(&mut self, c: u32) -> &mut Self {
        self.push(op(0x37) | c as u64)
    }
    fn prim(&mut self, c: u32) -> &mut Self {
        self.push(op(0x3A) | c as u64)
    }
    fn env(&mut self, c: u32) -> &mut Self {
        self.push(op(0x3B) | c as u64)
    }
    fn blend_color(&mut self, c: u32) -> &mut Self {
        self.push(op(0x39) | c as u64)
    }
    fn prim_depth(&mut self, z: u16, dz: u16) -> &mut Self {
        self.push(op(0x2E) | (z as u64) << 16 | dz as u64)
    }
    /// Rectangle in 10.2 units: (xh, yh) upper-left, (xl, yl) lower-right.
    fn fill_rect(&mut self, xh: u64, yh: u64, xl: u64, yl: u64) -> &mut Self {
        self.push(op(0x36) | xl << 44 | yl << 32 | xh << 12 | yh)
    }
    #[allow(clippy::too_many_arguments)]
    fn tile(
        &mut self,
        t: u64,
        fmt: u64,
        size: u64,
        line: u64,
        tmem: u64,
        pal: u64,
        st_bits: u64,
    ) -> &mut Self {
        self.push(
            op(0x35)
                | fmt << 53
                | size << 51
                | line << 41
                | tmem << 32
                | t << 24
                | pal << 20
                | st_bits,
        )
    }
    fn tile_cmd(&mut self, id: u64, t: u64, sl: u64, tl: u64, sh: u64, th: u64) -> &mut Self {
        self.push(op(id) | sl << 44 | tl << 32 | t << 24 | sh << 12 | th)
    }
    #[allow(clippy::too_many_arguments)]
    fn tex_rect(
        &mut self,
        t: u64,
        xh: u64,
        yh: u64,
        xl: u64,
        yl: u64,
        s: i16,
        tt: i16,
        dsdx: i16,
        dtdy: i16,
    ) -> &mut Self {
        self.push(op(0x24) | xl << 44 | yl << 32 | t << 24 | xh << 12 | yh);
        self.push(
            (s as u16 as u64) << 48
                | (tt as u16 as u64) << 32
                | (dsdx as u16 as u64) << 16
                | dtdy as u16 as u64,
        )
    }
    fn sync_full(&mut self) -> &mut Self {
        self.push(op(0x29))
    }
}

struct Rig {
    rdp: Rdp,
    rd: Rdram,
    dmem: [u8; 4096],
    intr: u32,
}

impl Rig {
    fn new() -> Self {
        Rig {
            rdp: Rdp::new(),
            rd: Rdram::new(),
            dmem: [0; 4096],
            intr: 0,
        }
    }

    /// Standard target: 16-bit 32-wide colour image, Z at ZB, full
    /// scissor.
    fn setup(g: &mut Gfx, size: u64) {
        g.color_image(size, W, FB).z_image(ZB).scissor(0, 0, W, 32);
    }

    fn run(&mut self, g: &Gfx) {
        for (i, w) in g.0.iter().enumerate() {
            let a = LIST as usize + i * 8;
            self.rd.mem[a..a + 8].copy_from_slice(&w.to_be_bytes());
        }
        let end = LIST + g.0.len() as u32 * 8;
        self.rdp
            .write_reg(0, LIST, &mut self.rd, &self.dmem, &mut self.intr);
        self.rdp
            .write_reg(1, end, &mut self.rd, &self.dmem, &mut self.intr);
    }

    fn px16(&self, x: u32, y: u32) -> u16 {
        fb::pixel16(&self.rd, FB + (y * W + x) * 2).0
    }

    fn cvg16(&self, x: u32, y: u32) -> u8 {
        fb::pixel16(&self.rd, FB + (y * W + x) * 2).1
    }

    fn px32(&self, x: u32, y: u32) -> u32 {
        fb::pixel32(&self.rd, FB + (y * W + x) * 4).0
    }

    fn put16(&mut self, addr: u32, v: u16) {
        let a = addr as usize;
        self.rd.mem[a..a + 2].copy_from_slice(&v.to_be_bytes());
    }
}

fn red5(p: u16) -> u16 {
    p >> 11
}

#[test]
fn fill_rect_writes_the_fill_pattern_inclusively() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(FILL)
        .fill_color(0xF801_07C1)
        .fill_rect(q(2), q(1), q(5), q(3))
        .sync_full();
    r.run(&g);
    for y in 0..6 {
        for x in 0..8 {
            let inside = (2..=5).contains(&x) && (1..=3).contains(&y);
            let want = if !inside {
                0
            } else if x & 1 == 0 {
                0xF801
            } else {
                0x07C1
            };
            assert_eq!(r.px16(x, y), want, "({x},{y})");
            if inside {
                assert_eq!(r.cvg16(x, y), 7, "full coverage from the alpha bit");
            }
        }
    }
    assert_ne!(r.intr & intr::DP, 0, "SYNC_FULL raises DP");
}

#[test]
fn fill_rect_32bit_and_scissor_clip() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    g.color_image(3, W, FB).scissor(1, 0, 3, 2);
    g.modes(FILL)
        .fill_color(0x1122_33FF)
        .fill_rect(0, 0, q(10), q(10));
    r.run(&g);
    assert_eq!(r.px32(0, 0), 0);
    assert_eq!(r.px32(1, 0), 0x1122_33FF);
    assert_eq!(r.px32(2, 1), 0x1122_33FF);
    assert_eq!(r.px32(3, 0), 0, "scissor right edge is exclusive");
    assert_eq!(r.px32(1, 2), 0, "scissor bottom edge is exclusive");
}

#[test]
fn interlaced_scissor_keeps_one_field() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    g.color_image(2, W, FB);
    // Scissor with field + odd set.
    g.push(op(0x2D) | q(W) << 12 | q(8) | 1 << 25 | 1 << 24);
    g.modes(FILL)
        .fill_color(0xFFFF_FFFF)
        .fill_rect(0, 0, q(3), q(5));
    r.run(&g);
    for y in 0..6 {
        assert_eq!(r.px16(0, y) != 0, y & 1 == 1, "line {y}");
    }
}

/// A 4x2 RGBA16 texture at TEX.
fn texture_4x2(r: &mut Rig) -> [u16; 8] {
    let tex: [u16; 8] = [
        0xF801, 0x07C1, 0x003F, 0xFFFF, 0x0001, 0x8421, 0x4210, 0x1235,
    ];
    for (i, &v) in tex.iter().enumerate() {
        r.put16(TEX + i as u32 * 2, v);
    }
    tex
}

#[test]
fn copy_mode_tex_rect_copies_texels() {
    let mut r = Rig::new();
    let tex = texture_4x2(&mut r);
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.tex_image(0, 2, 4, TEX)
        .tile(0, 0, 2, 1, 0, 0, 0)
        .tile_cmd(0x34, 0, 0, 0, q(3), q(1));
    g.modes(COPY)
        .tex_rect(0, q(10), q(5), q(13), q(6), 0, 0, 4 << 10, 1 << 10);
    r.run(&g);
    // Row 1 is stored with its 32-bit words swapped.
    assert_eq!(r.rdp.raster().tmem.get16(8 ^ 4), tex[4]);
    for y in 0..2 {
        for x in 0..4 {
            assert_eq!(
                r.px16(10 + x, 5 + y),
                tex[(y * 4 + x) as usize],
                "({x},{y})"
            );
        }
    }
    assert_eq!(r.px16(14, 5), 0);
    assert_eq!(r.px16(10, 7), 0);
}

#[test]
fn copy_mode_alpha_compare_skips_clear_texels() {
    let mut r = Rig::new();
    texture_4x2(&mut r);
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.tex_image(0, 2, 4, TEX)
        .tile(0, 0, 2, 1, 0, 0, 0)
        .tile_cmd(0x34, 0, 0, 0, q(3), q(1));
    g.modes(COPY | 1)
        .tex_rect(0, 0, 0, q(3), q(1), 0, 0, 4 << 10, 1 << 10);
    r.run(&g);
    assert_eq!(r.px16(0, 0), 0xF801);
    assert_eq!(r.px16(2, 1), 0, "0x4210 has alpha 0");
    assert_eq!(r.px16(3, 1), 0x1235);
}

#[test]
fn load_block_swaps_odd_rows_by_dxt() {
    let mut r = Rig::new();
    let src: Vec<u16> = (0..16).map(|i| (0x0841 * i as u16) | 1).collect();
    for (i, &v) in src.iter().enumerate() {
        r.put16(TEX + i as u32 * 2, v);
    }
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    // 8x2 texels, 2 TMEM words per row: dxt = 2048 / 2.
    g.tex_image(0, 2, 1, TEX)
        .tile(7, 0, 2, 2, 0, 0, 0)
        .tile_cmd(0x33, 7, 0, 0, 15, 1024);
    g.tile(0, 0, 2, 2, 0, 0, 0)
        .tile_cmd(0x32, 0, 0, 0, q(7), q(1));
    g.modes(COPY)
        .tex_rect(0, 0, 0, q(7), q(1), 0, 0, 4 << 10, 1 << 10);
    r.run(&g);
    let tm = &r.rdp.raster().tmem;
    assert_eq!(tm.get16(0), src[0], "row 0 is straight");
    assert_eq!(
        tm.get16(16),
        src[10],
        "row 1's first word holds the second half"
    );
    for y in 0..2 {
        for x in 0..8 {
            assert_eq!(r.px16(x, y), src[(y * 8 + x) as usize], "({x},{y})");
        }
    }
}

/// CI8 texture with a 4-entry RGBA16 palette.
fn ci8_setup(r: &mut Rig, g: &mut Gfx) -> [u16; 4] {
    let pal: [u16; 4] = [0x0001, 0xF801, 0x07C1, 0x003F];
    for (i, &v) in pal.iter().enumerate() {
        r.put16(TEX + 0x100 + i as u32 * 2, v);
    }
    for (i, b) in [3u8, 2, 1, 0].iter().enumerate() {
        r.rd.mem[TEX as usize + i] = *b;
    }
    g.tex_image(0, 2, 4, TEX + 0x100)
        .tile(7, 0, 2, 0, 0x100, 0, 0)
        .tile_cmd(0x30, 7, 0, 0, q(3), 0);
    g.tex_image(2, 1, 4, TEX)
        .tile(0, 2, 1, 1, 0, 0, 0)
        .tile_cmd(0x34, 0, 0, 0, q(3), 0);
    pal
}

#[test]
fn tlut_load_replicates_entries_and_ci8_copies_through_it() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    let pal = ci8_setup(&mut r, &mut g);
    g.modes(COPY | 1 << 47)
        .tex_rect(0, 0, 0, q(3), 0, 0, 0, 4 << 10, 1 << 10);
    r.run(&g);
    let tm = &r.rdp.raster().tmem;
    for bank in 0..4 {
        assert_eq!(tm.get16(0x800 + 8 + bank * 2), pal[1], "bank {bank}");
    }
    for x in 0..4 {
        assert_eq!(r.px16(x, 0), pal[3 - x as usize]);
    }
}

#[test]
fn ci4_through_the_combiner_uses_the_palette_row() {
    let mut r = Rig::new();
    // Palette 1 (entries 16..31): entry 16 + 5 is red.
    r.put16(TEX + 0x100 + 21 * 2, 0xF801);
    r.rd.mem[TEX as usize] = 0x55;
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.tex_image(0, 2, 32, TEX + 0x100)
        .tile(7, 0, 2, 0, 0x100, 0, 0)
        .tile_cmd(0x30, 7, 0, 0, q(31), 0);
    g.tex_image(2, 1, 1, TEX)
        .tile(0, 2, 0, 1, 0, 1, 0)
        .tile_cmd(0x34, 0, 0, 0, 0, 0);
    g.tile(0, 2, 0, 1, 0, 1, 0).tile_cmd(0x32, 0, 0, 0, q(1), 0);
    g.modes(ONE_CYCLE | 1 << 47).combine(CC_TEX0);
    g.tex_rect(0, 0, 0, q(2), q(1), 0, 0, 1 << 10, 1 << 10);
    r.run(&g);
    assert_eq!(r.px16(0, 0) & !1, 0xF800);
    assert_eq!(r.px16(1, 0) & !1, 0xF800);
    assert_eq!(
        r.px16(2, 0),
        0,
        "rect right edge is exclusive outside fill/copy"
    );
}

/// Right triangle (0,0)-(8,8)-(0,8): major edge vertical on the left.
fn right_triangle(shade_r_per_px: i32) -> Vec<u64> {
    let yh = 0u64;
    let ym = 32u64;
    let yl = 32u64;
    let mut v = vec![
        op(0x0C) | 1 << 55 | yl << 32 | ym << 16 | yh,
        (8u64 << 16) << 32, // XL = 8, DxLDy = 0
        0,                  // XH = 0, DxHDy = 0
        0x0001_0000u64,     // XM = 0, DxMDy = 1.0
    ];
    // Shade: base R=0, A=255; DrDx.
    let int = |r: i32, g: i32, b: i32, a: i32| {
        (r as u16 as u64) << 48
            | (g as u16 as u64) << 32
            | (b as u16 as u64) << 16
            | a as u16 as u64
    };
    v.push(int(0, 0, 0, 255));
    v.push(int(shade_r_per_px, 0, 0, 0));
    v.extend([0, 0, 0, 0, 0, 0]);
    v
}

#[test]
fn shaded_triangle_edges_and_gradient() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(ONE_CYCLE).combine(CC_SHADE);
    for w in right_triangle(16) {
        g.push(w);
    }
    r.run(&g);
    for y in 0..9u32 {
        for x in 0..10u32 {
            let p = r.px16(x, y);
            // Without AA a pixel needs its top-left sample: the right
            // edge x = y (at the top of the row) leaves pixel y out.
            let inside = y < 8 && x < y;
            assert_eq!(p != 0, inside, "({x},{y}) = {p:04X}");
            if inside {
                assert_eq!(red5(p), (16 * x as u16) >> 3, "({x},{y}) red");
            }
        }
    }
    // Without image read, memory coverage counts as full: clamp
    // leaves every written pixel fully covered.
    assert_eq!(r.cvg16(2, 5), 7);

    // With image read + AA the diagonal keeps its partial coverage
    // (2 of 8 samples on top of the cleared 0).
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(ONE_CYCLE | 1 << 6 | 1 << 3).combine(CC_SHADE);
    for w in right_triangle(16) {
        g.push(w);
    }
    r.run(&g);
    assert_eq!(r.cvg16(0, 5), 7, "interior overflows to full");
    assert_eq!(r.cvg16(5, 5), 2, "edge pixel keeps partial coverage");
}

#[test]
fn left_and_right_major_triangles_cover_the_same_pixels() {
    // The same triangle described from the other side: the major edge
    // (0,0)-(8,8) on the right... mirrored: (8,0)-(8,8) vertical right,
    // minor goes from (8,0) to (0,8).
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(ONE_CYCLE).combine(CC_PRIM).prim(0xFFFF_FFFF);
    g.push(op(0x08) | 32 << 32 | 32 << 16);
    g.push(0);
    g.push((8u64 << 16) << 32);
    g.push((8u64 << 16) << 32 | 0xFFFF_0000);
    r.run(&g);
    for y in 0..8u32 {
        for x in 0..10u32 {
            let inside = x < 8 && x + y >= 8;
            assert_eq!(r.px16(x, y) != 0, inside, "({x},{y})");
        }
    }
}

#[test]
fn combiner_equation_and_clamps() {
    assert_eq!(cc_eq(200, 100, 128, 100), 150);
    assert_eq!(cc_eq(0x100, 0, 0x100, 0), 0x100, "1.0 * 1.0");
    assert_eq!(cc_eq(0, 255, 255, 0), wrap9(-254));
    assert_eq!(wrap9(0x17F), 0x17F);
    assert_eq!(wrap9(0x180), -0x80);
    assert_eq!(shade_clamp(0x0123_0000), 0xFF, "0x100-0x17F saturates");
    assert_eq!(shade_clamp(0x01A0_0000), 0, "0x180-0x1FF is negative");
    assert_eq!(shade_clamp(0x0042_8000), 0x42);

    // (PRIM - ENV) * PRIM_ALPHA + ENV through a rectangle.
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 3);
    g.modes(ONE_CYCLE).combine(([3, 5, 10, 5], [7, 7, 7, 6]));
    g.prim(0xC8C8_0080).env(0x6400_C800);
    g.fill_rect(0, 0, q(1), q(1));
    r.run(&g);
    assert_eq!(r.px32(0, 0) >> 8, 0x0096_6464);
}

#[test]
fn two_cycle_feeds_combined_into_the_second_cycle() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 3);
    // Cycle 0: PRIM * ENV; cycle 1: COMBINED + COMBINED (via A=comb, D=comb, C=1? ) ->
    // use (COMBINED - 0) * 1.0... no 1.0 in C, so (1.0 - 0) * ... : A=1.0? keep simple:
    // cycle 1 = (COMBINED - 0) * PRIM_ALPHA + COMBINED.
    let c0 = ([3u64, 15, 5, 7], [7u64, 7, 7, 6]);
    let c1 = ([0u64, 15, 10, 0], [7u64, 7, 7, 6]);
    let raw = c0.0[0] << 52
        | c0.0[2] << 47
        | c0.1[0] << 44
        | c0.1[2] << 41
        | c1.0[0] << 37
        | c1.0[2] << 32
        | c0.0[1] << 28
        | c1.0[1] << 24
        | c1.1[0] << 21
        | c1.1[2] << 18
        | c0.0[3] << 15
        | c0.1[1] << 12
        | c0.1[3] << 9
        | c1.0[3] << 6
        | c1.1[1] << 3
        | c1.1[3];
    g.push(op(0x3C) | raw);
    // 2-cycle; blender cycle 1 P = pixel (blended cycle 0 = P straight).
    g.modes(1 << 52 | 3 << 38 | 3 << 36 | 3 << 18 | 3 << 16);
    g.prim(0x8080_80FF).env(0x4020_1000);
    g.fill_rect(0, 0, q(1), q(1));
    r.run(&g);
    // Cycle 0: 0x80 * 0x40 / 256 = 0x20 (R), 0x10 (G), 0x08 (B);
    // cycle 1: c * 255/256 + c ~= 2c.
    let p = r.px32(0, 0);
    assert_eq!(p >> 24, 0x40);
    assert_eq!(p >> 16 & 0xFF, 0x20);
    assert_eq!(p >> 8 & 0xFF, 0x10);
}

#[test]
fn z_buffer_keeps_the_nearest_surface() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    // Clear Z to max through the colour image.
    g.color_image(2, W, ZB)
        .scissor(0, 0, W, 32)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(7), q(7));
    Rig::setup(&mut g, 2);
    let zmodes = ONE_CYCLE | 1 << 2 | 1 << 4 | 1 << 5;
    g.modes(zmodes).combine(CC_PRIM);
    g.prim(0xFF00_00FF)
        .prim_depth(0x100, 0)
        .fill_rect(0, 0, q(4), q(4));
    g.prim(0x00FF_00FF)
        .prim_depth(0x200, 0)
        .fill_rect(0, 0, q(4), q(4));
    g.prim(0x0000_FFFF)
        .prim_depth(0x080, 0)
        .fill_rect(q(2), q(2), q(4), q(4));
    r.run(&g);
    assert_eq!(r.px16(0, 0) & !1, 0xF800, "red stays in front of green");
    assert_eq!(r.px16(3, 3) & !1, 0x003E, "blue is nearer still");
    let zraw = u16::from_be_bytes([r.rd.mem[ZB as usize], r.rd.mem[ZB as usize + 1]]);
    assert_eq!(z_decompress(zraw as u32 >> 2), 0x100 << 3);
}

#[test]
fn z_compression_round_trips_within_precision() {
    for z in [
        0u32, 1, 0x3F, 0x1_0000, 0x2_0000, 0x3_0000, 0x3_8000, 0x3_F000, 0x3_FF00, 0x3_FFFF,
    ] {
        let back = z_decompress(z_compress(z));
        let step = match z_compress(z) >> 11 {
            e @ 0..=6 => 1u32 << (6 - e),
            _ => 1,
        };
        assert!(back <= z && z - back < step, "{z:05X} -> {back:05X}");
    }
    assert_eq!(z_compress(0x3FFFF), 0x3FFF);
    assert_eq!(dz_encode(0), 0);
    assert_eq!(dz_encode(0x8000), 15);
}

#[test]
fn force_blend_mixes_with_memory() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 3);
    g.modes(FILL)
        .fill_color(0x0000_FFE0)
        .fill_rect(0, 0, q(3), q(3));
    // P = pixel, A = combined alpha, M = memory, B = 1 - A, force blend.
    g.modes(3 << 38 | 3 << 36 | 1 << 22 | 1 << 14 | 1 << 6)
        .combine(CC_PRIM)
        .prim(0xFF00_0080);
    g.fill_rect(0, 0, q(1), q(1));
    r.run(&g);
    let p = r.px32(0, 0);
    let (red, blue) = ((p >> 24) as i32, (p >> 8 & 0xFF) as i32);
    // Alpha 0x80 blends with 5-bit factors: 16/31 and 15/31.
    assert_eq!(red, (255 * 16 + 15) / 31, "red {red:02X}");
    assert_eq!(blue, (255 * 15 + 15) / 31, "blue {blue:02X}");
}

#[test]
fn nearly_opaque_alpha_blends_as_opaque() {
    // Banjo-Kazooie's intro fades the glow out under a black quad whose
    // combined alpha is 253: with the blender's 5-bit alpha that is
    // fully opaque. 8-bit factors left 2/255 of the glow showing, a
    // faint square around the sprite.
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 3);
    g.modes(FILL)
        .fill_color(0xDEF7_FFFF)
        .fill_rect(0, 0, q(3), q(3));
    g.modes(3 << 38 | 3 << 36 | 1 << 22 | 1 << 14 | 1 << 6)
        .combine(CC_PRIM)
        .prim(0x0000_00FD);
    g.fill_rect(0, 0, q(1), q(1));
    r.run(&g);
    assert_eq!(r.px32(0, 0) >> 8, 0, "{:08X}", r.px32(0, 0));
}

/// A fully transparent blend (P*A + M*(1-A), A = 0) writes memory back
/// unchanged under RGB dither: the blender reads 16-bit memory as 5-bit
/// channels shifted left by 3, low bits zero. Widened by bit replication
/// they rounded up wherever the dither threshold was low, and every
/// transparent sprite left its rectangle lighter in a dither pattern
/// (Banjo-Tooie's N64 logo glow: nested boxes).
#[test]
fn transparent_blend_leaves_16bit_memory_unchanged() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    // 5-bit 16 in every channel, coverage bit set.
    g.modes(FILL).fill_color(0x8421_8421).fill_rect(0, 0, q(4), q(4));
    // Magic-square RGB dither, no alpha dither; force blend, image read.
    g.modes(3 << 36 | 1 << 22 | 1 << 14 | 1 << 6)
        .combine(CC_PRIM)
        .prim(0xFFFF_FF00);
    g.fill_rect(0, 0, q(4), q(4));
    r.run(&g);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(r.px16(x, y) & !1, 0x8420, "({x},{y})");
        }
    }
}

/// Colour on coverage writes when pixel + memory coverage overflow, with
/// the coverage memory holds — also when the pixel is in front of it.
/// Treating memory as empty there (as the anti-aliased silhouette rule
/// does for the coverage blend) meant a translucent anti-aliased surface
/// in front of anything never wrote its colour, only its depth:
/// Banjo-Tooie's rotating N64 logo was invisible but for a moment.
#[test]
fn color_on_coverage_in_front_of_full_coverage_writes() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    // Z cleared to the far plane, background fully covered.
    g.color_image(2, W, ZB)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(4), q(4));
    g.color_image(2, W, FB).fill_color(0x8421_8421).fill_rect(0, 0, q(4), q(4));
    // AA, colour on coverage, coverage wrap, force blend, image read,
    // Z compare + update from the primitive depth.
    g.modes(ONE_CYCLE | 1 << 14 | 1 << 8 | 1 << 7 | 1 << 6 | 1 << 5 | 1 << 4 | 1 << 3 | 1 << 2)
        .prim_depth(0x100, 0)
        .combine(CC_PRIM)
        .prim(0xF800_00FF);
    g.fill_rect(0, 0, q(2), q(2));
    r.run(&g);
    assert_eq!(r.px16(1, 1) & !1, 0xF800, "{:04X}", r.px16(1, 1));
}

#[test]
fn alpha_compare_discards_below_blend_alpha() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(ONE_CYCLE | 1)
        .combine(CC_PRIM)
        .blend_color(0x0000_0080);
    g.prim(0xFFFF_FF7F).fill_rect(0, 0, q(1), q(1));
    g.prim(0xFFFF_FF80).fill_rect(q(1), 0, q(2), q(1));
    r.run(&g);
    assert_eq!(r.px16(0, 0), 0);
    assert_ne!(r.px16(1, 0), 0);
}

#[test]
fn magic_square_dither_rounds_per_position() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    // rgb dither = magic square (0), alpha dither none.
    g.modes(3 << 36 | 1 << 22)
        .combine(CC_PRIM)
        .prim(0x0404_04FF);
    g.fill_rect(0, 0, q(4), q(4));
    r.run(&g);
    // 4 & 7 = 4 > threshold rounds up to 1; thresholds 0,6,1,7 on row 0.
    let row0: Vec<u16> = (0..4).map(|x| red5(r.px16(x, 0))).collect();
    assert_eq!(row0, vec![1, 0, 1, 0]);
}

#[test]
fn bilinear_three_point_filter() {
    let mut r = Rig::new();
    // 2x2 I8 texture: 0, 64 / 128, 255.
    r.rd.mem[TEX as usize..TEX as usize + 4].copy_from_slice(&[0, 64, 128, 255]);
    let mut g = Gfx::default();
    Rig::setup(&mut g, 3);
    g.tex_image(4, 1, 2, TEX)
        .tile(0, 4, 1, 1, 0, 0, 0)
        .tile_cmd(0x34, 0, 0, 0, q(1), q(1));
    // Bilinear; s=t=0.25 texel (8 in 10.5) -> lower-left triangle.
    g.modes(ONE_CYCLE | 1 << 45 | 1 << 43 | 1 << 42)
        .combine(CC_TEX0);
    g.tex_rect(0, 0, 0, q(1), q(1), 8, 8, 0, 0);
    // s=t=0.75 (24) -> upper-right triangle.
    g.tex_rect(0, q(1), 0, q(2), q(1), 24, 24, 0, 0);
    r.run(&g);
    let i0 = r.px32(0, 0) >> 24;
    let i1 = r.px32(1, 0) >> 24;
    // 0 + 0.25 * 64 + 0.25 * 128 = 48
    assert_eq!(i0, 48);
    // 255 + 0.25 * (128 - 255) + 0.25 * (64 - 255) = 175.5
    assert!((175..=176).contains(&i1), "{i1}");
}

#[test]
fn tile_wrap_mirror_and_clamp() {
    use super::tex::{axis, wrap};
    // Mask 2 (4 texels): wrap.
    assert_eq!(wrap(5, 2, false), 1);
    // Mirror: 4..7 runs backwards.
    assert_eq!(wrap(4, 2, true), 3);
    assert_eq!(wrap(7, 2, true), 0);
    assert_eq!(wrap(8, 2, true), 0);
    // Clamp to [sl, sh]: 10.2 bounds 0..3 texels.
    assert_eq!(axis(-40, 0, 0, 3 << 2, true), (0, 0));
    assert_eq!(axis(5 << 5, 0, 0, 3 << 2, true), (3, 0));
    assert_eq!(axis((2 << 5) + 7, 0, 0, 3 << 2, true), (2, 7));
    // Shift 1 halves, shift 15 doubles.
    assert_eq!(axis(4 << 5, 1, 0, 0, false), (2, 0));
    assert_eq!(axis(4 << 5, 15, 0, 0, false), (8, 0));
}

#[test]
fn perspective_divide_recovers_texel_coordinates() {
    // s = 100 texels (s10.5 = 3200) at W = 0.5 (1.15 normalized = 0x4000):
    // the interpolated S lane is s * W / 2^15.
    let w = 0x4000 << 16;
    let s_lane = ((3200i64 * 0x4000) << 16 >> 15) as i32;
    let (s, t) = persp(s_lane, -s_lane, w);
    assert_eq!(s, 3200);
    assert_eq!(t, -3200);
}

#[test]
fn commands_straddling_buffers_and_xbus() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(FILL)
        .fill_color(0xFFFF_FFFF)
        .fill_rect(0, 0, q(1), 0);
    let words = g.0.clone();
    for (i, w) in words.iter().enumerate() {
        let a = LIST as usize + i * 8;
        r.rd.mem[a..a + 8].copy_from_slice(&w.to_be_bytes());
    }
    // A texture rectangle split across the END boundary.
    let n = words.len() as u32;
    r.rdp.write_reg(0, LIST, &mut r.rd, &r.dmem, &mut r.intr);
    r.rdp
        .write_reg(1, LIST + n * 8, &mut r.rd, &r.dmem, &mut r.intr);
    assert_eq!(r.px16(0, 0), 0xFFFF);
    assert_eq!(r.rdp.read_reg(2), LIST + n * 8);

    // Now from DMEM: fill rect split in two buffers (first a 2-word
    // tex rect head, then its tail). Use a fill rect via XBUS.
    r.rdp.write_reg(3, 1 << 1, &mut r.rd, &r.dmem, &mut r.intr);
    assert_ne!(r.rdp.read_reg(3) & status::XBUS, 0);
    let mut d = Gfx::default();
    d.fill_color(0x1234_1234)
        .tex_rect(0, q(4), 0, q(5), 0, 0, 0, 0, 0)
        .sync_full();
    for (i, w) in d.0.iter().enumerate() {
        r.dmem[i * 8..i * 8 + 8].copy_from_slice(&w.to_be_bytes());
    }
    r.intr = 0;
    r.rdp.write_reg(0, 0, &mut r.rd, &r.dmem, &mut r.intr);
    r.rdp.write_reg(1, 16, &mut r.rd, &r.dmem, &mut r.intr);
    assert_eq!(r.px16(4, 0), 0, "half a command draws nothing");
    r.rdp.write_reg(1, 32, &mut r.rd, &r.dmem, &mut r.intr);
    assert_eq!(
        r.px16(4, 0),
        0x1234,
        "the tail completes it (fill mode rect)"
    );
    assert_eq!(r.intr & intr::DP, intr::DP);
}

#[test]
fn freeze_defers_processing() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(FILL).fill_color(0xFFFF_FFFF).fill_rect(0, 0, 0, 0);
    r.rdp.write_reg(3, 1 << 3, &mut r.rd, &r.dmem, &mut r.intr);
    r.run(&g);
    assert_eq!(r.px16(0, 0), 0);
    assert_ne!(r.rdp.read_reg(3) & status::END_VALID, 0);
    r.rdp.write_reg(3, 1 << 2, &mut r.rd, &r.dmem, &mut r.intr);
    assert_eq!(r.px16(0, 0), 0xFFFF);
    assert_eq!(r.rdp.read_reg(3) & status::END_VALID, 0);
}

#[test]
fn savestate_round_trip() {
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    let mut tmp = Rig::new();
    ci8_setup(&mut tmp, &mut g);
    // Leave a half command pending.
    g.push(op(0x24));
    for (i, &v) in [0x0001u16, 0xF801, 0x07C1, 0x003F].iter().enumerate() {
        r.put16(TEX + 0x100 + i as u32 * 2, v);
    }
    r.rd.mem[TEX as usize..TEX as usize + 4].copy_from_slice(&[3, 2, 1, 0]);
    r.run(&g);
    let mut w = aruan_snap::Writer::new();
    r.rdp.save(&mut w);
    let mut other = Rdp::new();
    other.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    let mut w2 = aruan_snap::Writer::new();
    other.save(&mut w2);
    assert_eq!(w.buf, w2.buf);
    assert_eq!(other.raster().tmem.bytes[..], r.rdp.raster().tmem.bytes[..]);
    assert_eq!(other.raster().tiles, r.rdp.raster().tiles);
}

#[test]
fn trace_logs_commands() {
    let mut r = Rig::new();
    r.rdp.trace = true;
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.sync_full();
    r.run(&g);
    assert!(r.rdp.trace_log.iter().any(|l| l.contains("SYNC_FULL")));
    assert!(r.rdp.debug_report().contains("color image"));
}

/// Throughput probe: `cargo test --release --lib rdp::tests::bench -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_full_screen_textured() {
    let mut r = Rig::new();
    for i in 0..32 * 32 {
        r.put16(TEX + i * 2, (i as u16).wrapping_mul(0x1357) | 1);
    }
    let mut g = Gfx::default();
    g.color_image(2, 320, ZB)
        .scissor(0, 0, 320, 240)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(319), q(239));
    g.color_image(2, 320, FB)
        .fill_color(0x0001_0001)
        .fill_rect(0, 0, q(319), q(239))
        .z_image(ZB);
    g.tex_image(0, 2, 32, TEX)
        .tile(0, 0, 2, 8, 0, 0, 5 << 14 | 5 << 4)
        .tile_cmd(0x34, 0, 0, 0, q(31), q(31));
    g.tile(1, 0, 2, 8, 0, 0, 5 << 14 | 5 << 4)
        .tile_cmd(0x32, 1, 0, 0, q(31), q(31));
    // 2-cycle, bilinear, z compare/update, AA + image read, fog-style blend.
    let modes = 1u64 << 52
        | 1 << 45
        | 1 << 43
        | 1 << 42
        | 3 << 36
        | 1 << 22
        | 3 << 18
        | 1 << 20
        | 1 << 6
        | 1 << 5
        | 1 << 4
        | 1 << 3;
    g.modes(modes)
        .combine(([1, 2, 13, 2], [1, 2, 0, 2]))
        .prim(0x8080_80FF)
        .env(0x4040_40FF);
    // Two big shaded + textured + Z triangles covering the screen.
    let lane = |v: [i32; 4]| {
        v.iter()
            .fold(0u64, |acc, &x| acc << 16 | (x as u32 >> 16 & 0xFFFF) as u64)
    };
    let frac = |v: [i32; 4]| {
        v.iter()
            .fold(0u64, |acc, &x| acc << 16 | (x as u32 & 0xFFFF) as u64)
    };
    let tri = |g: &mut Gfx, lft: bool, xh: i32, dxh: i32, xm: i32, dxm: i32| {
        g.push(op(0x0F) | (lft as u64) << 55 | (240u64 << 2) << 32 | (240u64 << 2) << 16);
        g.push(0);
        g.push(((xh as u32 as u64) << 32) | dxh as u32 as u64);
        g.push(((xm as u32 as u64) << 32) | dxm as u32 as u64);
        let base = [10 << 16, 200 << 16, 30 << 16, 255 << 16];
        let dx = [1 << 15, -(1 << 14), 1 << 14, 0];
        let de = [0, 1 << 15, 0, 0];
        for v in [
            lane(base),
            lane(dx),
            frac(base),
            frac(dx),
            lane(de),
            lane(de),
            frac(de),
            frac(de),
        ] {
            g.push(v);
        }
        let tb = [0, 0, 0x7FFF << 16, 0];
        let tdx = [40 << 16, 3 << 16, 0, 0];
        let tde = [5 << 16, 36 << 16, 0, 0];
        for v in [
            lane(tb),
            lane(tdx),
            frac(tb),
            frac(tdx),
            lane(tde),
            lane(tde),
            frac(tde),
            frac(tde),
        ] {
            g.push(v);
        }
        g.push((0x100u64 << 16) << 32 | 0x10);
        g.push(0x40);
    };
    // Lower-left half (major left vertical, minor diagonal) and
    // upper-right half.
    let slope = (320 << 16) / 240;
    tri(&mut g, true, 0, 0, 0, slope);
    tri(&mut g, false, 320 << 16, 0, 0, slope);
    g.sync_full();
    let frames = 60;
    let t0 = std::time::Instant::now();
    for _ in 0..frames {
        r.run(&g);
    }
    let dt = t0.elapsed().as_secs_f64();
    let px = r.rdp.raster().stats.pixels as f64;
    println!(
        "{frames} frames in {dt:.3}s: {:.1} fps, {:.1} Mpixel/s, {} px/frame",
        frames as f64 / dt,
        px / dt / 1e6,
        px as u64 / frames
    );
}

#[test]
fn non_antialiased_shared_edge_is_drawn_once() {
    // A square split on its diagonal into two translucent triangles
    // (force blend, P*A + M*(1-A), no AA) over black: every pixel must
    // be blended exactly once. Drawing each pixel any sample touches
    // blended the diagonal twice — the bright seams along the sky
    // dome's triangle edges in Wave Race 64.
    let mut r = Rig::new();
    let mut g = Gfx::default();
    Rig::setup(&mut g, 3);
    g.modes(FILL).fill_color(0).fill_rect(0, 0, q(15), q(15));
    g.modes(3 << 38 | 3 << 36 | 1 << 22 | 1 << 14 | 1 << 6)
        .combine(CC_PRIM)
        .prim(0xFF00_0080);
    // Lower-left half: major edge x = 0 on the left, minor x = y.
    g.push(op(0x08) | 1 << 55 | 32 << 32 | 32 << 16)
        .push((8u64 << 16) << 32)
        .push(0)
        .push(0x0001_0000);
    // Upper-right half: major edge x = 8 on the right, minor x = y.
    g.push(op(0x08) | 32 << 32 | 32 << 16)
        .push(0)
        .push((8u64 << 16) << 32)
        .push(0x0001_0000);
    r.run(&g);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let red = (r.px32(x, y) >> 24) as i32;
            // One blend at alpha 0x80 (5-bit: 16/31).
            assert_eq!(red, (255 * 16 + 15) / 31, "({x},{y}) red {red:02X}");
        }
    }
}

#[test]
fn antialiased_shared_edge_blends_by_coverage() {
    // A square split on its diagonal into two triangles at equal depth,
    // drawn with the standard antialiased opaque Z mode (image read,
    // clamp, opaque Z, alpha = coverage, blend CLR_IN*A_IN + CLR_MEM*A_MEM).
    let mut r = Rig::new();
    let mut g = Gfx::default();
    g.color_image(2, W, ZB)
        .scissor(0, 0, W, 32)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(15), q(15));
    Rig::setup(&mut g, 2);
    let aa = 1 << 43
        | 1 << 42
        | 3 << 38
        | 3 << 36
        | 1 << 22
        | 1 << 18
        | 1 << 13
        | 1 << 6
        | 1 << 5
        | 1 << 4
        | 1 << 3
        | 1 << 2;
    g.modes(aa).combine(CC_PRIM).prim_depth(0x100, 0);
    // Lower-left half, red.
    g.prim(0xFF00_00FF);
    g.push(op(0x08) | 1 << 55 | 32 << 32 | 32 << 16)
        .push((8u64 << 16) << 32)
        .push(0)
        .push(0x0001_0000);
    // Upper-right half, blue: major edge vertical at x = 8 on the right.
    g.prim(0x0000_FFFF);
    g.push(op(0x08) | 32 << 32 | 32 << 16)
        .push(0)
        .push((8u64 << 16) << 32)
        .push(0x0001_0000);
    r.run(&g);
    assert_eq!(r.px16(1, 5) & !1, 0xF800, "red interior");
    assert_eq!(r.px16(5, 1) & !1, 0x003E, "blue interior");
    // (5,5): 2 red samples, then 6 blue ones: 1/4 red + 3/4 blue, full.
    let p = r.px16(5, 5);
    assert_eq!((red5(p), p >> 1 & 0x1F), (63 >> 3, 191 >> 3), "{p:04X}");
    assert_eq!(r.cvg16(5, 5), 7);
}

#[test]
fn lod_picks_mip_tile_and_fraction() {
    let r = Raster::new();
    let m = Modes::decode(1 << 48);
    // 1 texel per pixel: level 0, fraction 0.
    assert_eq!(r.lod_tiles(&m, 2, 5, 32, 0, 0, 32), (2, 3, 0));
    // 3 texels per pixel: level 1, halfway to level 2.
    assert_eq!(r.lod_tiles(&m, 2, 5, 96, 0, 0, 0), (3, 4, 0x80));
    // Beyond the last level: clamped, fraction saturated.
    assert_eq!(r.lod_tiles(&m, 0, 2, 32 * 64, 0, 0, 0), (2, 3, 0xFF));
    // Magnified with sharpen: negative fraction.
    let sharpen = Modes::decode(1 << 48 | 1 << 49);
    assert_eq!(r.lod_tiles(&sharpen, 0, 2, 16, 0, 0, 0).2, -0x80);
    // Detail: mip chain starts one tile above the detail tile.
    let detail = Modes::decode(1 << 48 | 1 << 50);
    assert_eq!(r.lod_tiles(&detail, 0, 3, 64, 0, 0, 0), (2, 3, 0));
}

/// Jumping the noise generator ahead matches stepping it.
#[test]
fn noise_jump_matches_stepping() {
    let mut r = 0x1234_5679u32;
    for n in 0..300u64 {
        assert_eq!(
            super::walk::noise_jump(0x1234_5679, n),
            r,
            "after {n} steps"
        );
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
    }
}

/// A primitive drawn with noise (dithered alpha compare: two noise
/// steps per pixel) and Z, as the worker's helpers draw large ones.
fn noisy_scene(g: &mut Gfx) {
    // Z cleared to the far plane first, as games do.
    g.color_image(2, W, ZB)
        .scissor(0, 0, W, 32)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(31), q(31));
    Rig::setup(g, 2);
    // Alpha compare against noise, Z compare + update.
    g.modes(ONE_CYCLE | 1 << 0 | 1 << 1 | 1 << 4 | 1 << 5)
        .combine(CC_PRIM)
        .prim(0x80C0_40A0)
        .prim_depth(0x100, 0)
        .fill_rect(q(0), q(0), q(32), q(32))
        .prim(0x20E0_9060)
        .fill_rect(q(3), q(2), q(29), q(31));
}

/// Large primitives drawn in bands by the helper threads give exactly
/// the in-order picture, Z and noise state.
#[test]
fn banded_drawing_matches_in_order() {
    let mut g = Gfx::default();
    noisy_scene(&mut g);
    let mut a = Rig::new();
    a.run(&g);
    let mut b = Rig::new();
    b.rdp.raster_mut().pool = Some(std::sync::Arc::new(super::pool::Pool::new(3)));
    b.run(&g);
    assert_eq!(
        a.rd.mem[FB as usize..(FB + W * 32 * 2) as usize],
        b.rd.mem[FB as usize..(FB + W * 32 * 2) as usize]
    );
    assert_eq!(
        a.rd.mem[ZB as usize..(ZB + W * 32 * 2) as usize],
        b.rd.mem[ZB as usize..(ZB + W * 32 * 2) as usize]
    );
    assert_eq!(a.rd.hidden, b.rd.hidden);
    assert_eq!(a.rdp.raster().rng, b.rdp.raster().rng);
    assert_eq!(a.rdp.raster().stats.pixels, b.rdp.raster().stats.pixels);
    // Some pixels were dithered away, others drawn.
    let drawn = (0..32).filter(|&x| a.px16(x, 10) != 0).count();
    assert!(drawn > 0 && drawn < 32, "{drawn}");
}

/// The worker thread draws exactly what the in-line rasterizer draws,
/// counters included.
#[test]
fn worker_thread_matches_in_line() {
    let mut g = Gfx::default();
    noisy_scene(&mut g);
    g.sync_full();
    let mut a = Rig::new();
    a.run(&g);
    let mut b = Rig::new();
    b.rdp.set_threaded(true, &mut b.rd);
    b.run(&g);
    assert_eq!(b.intr & intr::DP, intr::DP, "SYNC_FULL raised at once");
    b.rdp.sync();
    assert_eq!(a.rd.mem, b.rd.mem);
    assert_eq!(a.rd.hidden, b.rd.hidden);
    for reg in 4..8 {
        assert_eq!(a.rdp.read_reg(reg), b.rdp.read_reg(reg), "counter {reg}");
    }
    b.rdp.set_threaded(false, &mut b.rd);
}

/// A texture load queued for the worker reads the bytes as they were
/// when it was queued, even if memory changes before the worker runs.
#[test]
fn queued_texture_load_keeps_its_bytes() {
    let mut r = Rig::new();
    for i in 0..64u32 {
        r.rd.mem[(TEX + i) as usize] = i as u8 + 1;
    }
    let mut g = Gfx::default();
    g.tex_image(0, 2, 16, TEX)
        .tile(0, 0, 2, 4, 0, 0, 0)
        .tile_cmd(0x33, 0, 0, 0, 31, 0);
    r.rdp.set_threaded(true, &mut r.rd);
    r.run(&g);
    // Another unit overwrites the source (as it may once the command
    // has been queued).
    r.rdp.guard_write(TEX, 64);
    r.rd.mem[TEX as usize..(TEX + 64) as usize].fill(0xEE);
    r.rdp.sync();
    let t = &r.rdp.raster().tmem;
    for i in 0..64usize {
        assert_eq!(t.get(i), i as u8 + 1, "TMEM byte {i}");
    }
    r.rdp.set_threaded(false, &mut r.rd);
}

/// 16-bit pixel (x, y) of the upscaled shadow of the standard target
/// (rows 0..32), or None when there is no shadow.
fn hi16(r: &mut Rig, x: u32, y: u32) -> Option<u16> {
    let v = r.rdp.hi_view(FB, W, false, 32, &r.rd)?;
    let s = v.shared.slots[v.slot].lock().unwrap();
    let a = ((y * s.hi_width() + x) * 2) as usize;
    Some(u16::from_be_bytes([s.mem[a], s.mem[a + 1]]))
}

#[test]
fn upscaled_triangle_covers_the_scaled_pixels() {
    for threaded in [false, true] {
        let mut r = Rig::new();
        if threaded {
            r.rdp.set_threaded(true, &mut r.rd);
        }
        r.rdp.set_upscale(2);
        let mut g = Gfx::default();
        Rig::setup(&mut g, 2);
        g.modes(ONE_CYCLE).combine(CC_SHADE);
        for w in right_triangle(16) {
            g.push(w);
        }
        r.run(&g);
        r.rdp.sync();
        for y in 0..18u32 {
            for x in 0..20u32 {
                let p = hi16(&mut r, x, y).expect("shadow of the target");
                let inside = y < 16 && x < y;
                assert_eq!(p != 0, inside, "({x},{y}) = {p:04X}");
                if inside && x > 0 {
                    // Half the native gradient per fine pixel.
                    let want = (8 * x as i32) >> 3;
                    assert!((red5(p) as i32 - want).abs() <= 1, "({x},{y}) red");
                }
            }
        }
        // The native picture is the one drawn without the shadow.
        for y in 0..9u32 {
            for x in 0..10u32 {
                assert_eq!(r.px16(x, y) != 0, y < 8 && x < y, "native ({x},{y})");
            }
        }
        if threaded {
            r.rdp.set_threaded(false, &mut r.rd);
        }
    }
}

/// Upscaling never changes what the RDP draws into RDRAM (picture, Z,
/// hidden bits, noise, counters), in line or threaded.
#[test]
fn upscaling_leaves_rdram_bit_exact() {
    let mut g = Gfx::default();
    noisy_scene(&mut g);
    right_triangle(16).into_iter().for_each(|w| {
        g.push(w);
    });
    g.sync_full();
    let mut a = Rig::new();
    a.run(&g);
    for threaded in [false, true] {
        let mut b = Rig::new();
        if threaded {
            b.rdp.set_threaded(true, &mut b.rd);
        }
        b.rdp.set_upscale(3);
        b.run(&g);
        b.rdp.sync();
        assert_eq!(a.rd.mem, b.rd.mem, "threaded {threaded}");
        assert_eq!(a.rd.hidden, b.rd.hidden);
        for reg in 4..8 {
            assert_eq!(a.rdp.read_reg(reg), b.rdp.read_reg(reg), "counter {reg}");
        }
        assert_eq!(a.rdp.raster().rng, b.rdp.raster().rng);
        b.rdp.set_threaded(false, &mut b.rd);
    }
}

/// Fill rectangles cover the scaled pixels with the pattern lane of
/// their native column; copy-mode texture rectangles land at scaled
/// positions with each texel a sharp n x n block.
#[test]
fn upscaled_rectangles_scale_positions_and_stay_sharp() {
    let mut r = Rig::new();
    let tex = texture_4x2(&mut r);
    r.rdp.set_upscale(2);
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(FILL)
        .fill_color(0xF801_07C1)
        .fill_rect(q(2), q(1), q(5), q(3));
    g.tex_image(0, 2, 4, TEX)
        .tile(0, 0, 2, 1, 0, 0, 0)
        .tile_cmd(0x34, 0, 0, 0, q(3), q(1));
    g.modes(COPY)
        .tex_rect(0, q(10), q(5), q(13), q(6), 0, 0, 4 << 10, 1 << 10);
    r.run(&g);
    for y in 0..12 {
        for x in 0..14 {
            let (nx, ny) = (x / 2, y / 2);
            let inside = (2..=5).contains(&nx) && (1..=3).contains(&ny);
            let want = match (inside, nx & 1) {
                (false, _) => 0,
                (true, 0) => 0xF801,
                _ => 0x07C1,
            };
            assert_eq!(hi16(&mut r, x, y), Some(want), "fill ({x},{y})");
        }
    }
    for y in 10..14 {
        for x in 20..28 {
            let t = tex[((y / 2 - 5) * 4 + (x / 2 - 10)) as usize];
            assert_eq!(hi16(&mut r, x, y), Some(t), "texel ({x},{y})");
        }
    }
    assert_eq!(hi16(&mut r, 28, 10), Some(0), "right of the rectangle");
    assert_eq!(hi16(&mut r, 20, 14), Some(0), "below the rectangle");
}

/// A 1-cycle texture rectangle scales its position and samples between
/// native texel positions (the fine grid sees more of the texture),
/// never past the texels the native one samples.
#[test]
fn upscaled_texture_rectangle_samples_finer() {
    let mut r = Rig::new();
    let tex = texture_4x2(&mut r);
    r.rdp.set_upscale(4);
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.tex_image(0, 2, 4, TEX)
        .tile(0, 0, 2, 1, 0, 0, 0)
        .tile_cmd(0x34, 0, 0, 0, q(3), q(1));
    // 1 texel per pixel, point sampled.
    g.modes(ONE_CYCLE)
        .combine(CC_TEX0)
        .tex_rect(0, q(4), q(4), q(8), q(6), 0, 0, 1 << 10, 1 << 10);
    r.run(&g);
    for y in 16..24 {
        for x in 16..32 {
            let t = tex[((y / 4 - 4) * 4 + (x / 4 - 4)) as usize];
            let got = hi16(&mut r, x, y).unwrap();
            // The combiner path drops the alpha bit's meaning: compare
            // the colour channels.
            assert_eq!(got & !1, t & !1, "({x},{y})");
        }
    }
    assert_eq!(hi16(&mut r, 32, 16), Some(0));
    assert_eq!(hi16(&mut r, 15, 16), Some(0));
}

/// Shadow pixel (x, y) of the 16-bit, W-wide image at `addr`.
fn hi16_at(r: &mut Rig, addr: u32, x: u32, y: u32) -> Option<u16> {
    let v = r.rdp.hi_view(addr, W, false, 32, &r.rd)?;
    let s = v.shared.slots[v.slot].lock().unwrap();
    let a = ((y * s.hi_width() + x) * 2) as usize;
    Some(u16::from_be_bytes([s.mem[a], s.mem[a + 1]]))
}

/// A frame buffer used as a texture (render to texture, then a texture
/// rectangle to the screen) is read from its shadow when upscaled: the
/// copy keeps the finer drawing. Reading the native pixels showed
/// Majora's Mask's title mask magnified and shimmering with its dither.
#[test]
fn upscaled_frame_buffer_texture_reads_the_shadow() {
    for threaded in [false, true] {
        let mut r = Rig::new();
        if threaded {
            r.rdp.set_threaded(true, &mut r.rd);
        }
        r.rdp.set_upscale(2);
        let mut g = Gfx::default();
        Rig::setup(&mut g, 2);
        // The source: a shaded triangle (its diagonal is finer upscaled).
        g.modes(ONE_CYCLE).combine(CC_SHADE);
        for w in right_triangle(16) {
            g.push(w);
        }
        // Copied 1:1 (point sampled, 1-cycle) into a second image.
        let dst = 0x50_0000;
        g.color_image(2, W, dst)
            .tex_image(0, 2, W, FB)
            .tile(0, 0, 2, 4, 0, 0, 0)
            .tile_cmd(0x34, 0, 0, 0, q(15), q(7))
            .modes(ONE_CYCLE)
            .combine(CC_TEX0)
            .tex_rect(0, 0, 0, q(16), q(8), 0, 0, 1 << 10, 1 << 10);
        r.run(&g);
        r.rdp.sync();
        let mut differ = 0;
        for y in 0..16 {
            for x in 0..32 {
                let want = hi16_at(&mut r, FB, x, y).unwrap() & !1;
                let got = hi16_at(&mut r, dst, x, y).unwrap() & !1;
                assert_eq!(got, want, "({x},{y}) threaded {threaded}");
                differ += (hi16_at(&mut r, FB, x & !1, y & !1).unwrap() & !1 != want) as u32;
            }
        }
        assert!(differ > 0, "the source has detail finer than native");
        if threaded {
            r.rdp.set_threaded(false, &mut r.rd);
        }
    }
}

/// A CPU (or DMA) store into a shadowed frame buffer marks those rows
/// stale: the next use replaces them with the native pixels.
#[test]
fn cpu_write_invalidates_the_shadow_rows() {
    for threaded in [false, true] {
        let mut r = Rig::new();
        if threaded {
            r.rdp.set_threaded(true, &mut r.rd);
        }
        r.rdp.set_upscale(2);
        let mut g = Gfx::default();
        Rig::setup(&mut g, 2);
        g.modes(FILL)
            .fill_color(0xF801_F801)
            .fill_rect(0, 0, q(31), q(31));
        r.run(&g);
        assert_eq!(hi16(&mut r, 10, 10), Some(0xF801));
        // The CPU writes native pixel (5, 5).
        let a = FB + (5 * W + 5) * 2;
        r.rdp.guard_write(a, 2);
        r.put16(a, 0x07C1);
        for (x, y) in [(10, 10), (11, 11), (10, 11)] {
            assert_eq!(hi16(&mut r, x, y), Some(0x07C1), "({x},{y})");
        }
        assert_eq!(
            hi16(&mut r, 12, 10),
            Some(0xF801),
            "neighbour keeps its pixels"
        );
        // Drawing again over it draws at the fine resolution again.
        let mut g = Gfx::default();
        g.fill_color(0x003F_003F).fill_rect(0, 0, q(31), q(31));
        r.run(&g);
        assert_eq!(hi16(&mut r, 10, 10), Some(0x003F));
        if threaded {
            r.rdp.set_threaded(false, &mut r.rd);
        }
    }
}

/// A CPU store to a few pixels of a row puts back only those pixels:
/// the rest of the row keeps its upscaled drawing (Kirby 64 and Mortal
/// Kombat 4 write into their frame buffers every frame; re-seeding
/// whole rows from RDRAM left their pictures at native resolution).
#[test]
fn cpu_write_keeps_the_rest_of_the_row_upscaled() {
    for threaded in [false, true] {
        let mut r = Rig::new();
        if threaded {
            r.rdp.set_threaded(true, &mut r.rd);
        }
        r.rdp.set_upscale(2);
        let mut g = Gfx::default();
        Rig::setup(&mut g, 2);
        g.modes(ONE_CYCLE).combine(CC_SHADE);
        for w in right_triangle(16) {
            g.push(w);
        }
        r.run(&g);
        r.rdp.sync();
        // Native pixel (5, 5) is cut by the diagonal at the fine grid.
        let edge = |r: &mut Rig| (hi16(r, 10, 10), hi16(r, 10, 11));
        let before = edge(&mut r);
        assert_ne!(before.0, before.1);
        // The CPU writes native pixel (20, 5), same row.
        let a = FB + (5 * W + 20) * 2;
        r.rdp.guard_write(a, 2);
        r.put16(a, 0x07C1);
        assert_eq!(hi16(&mut r, 40, 10), Some(0x07C1), "written pixel");
        assert_eq!(edge(&mut r), before, "threaded {threaded}");
        if threaded {
            r.rdp.set_threaded(false, &mut r.rd);
        }
    }
}

/// A picture at the start of an image that also lies inside a taller
/// shadow (an image at an earlier address the game once drew far
/// down — Kirby 64 clears both frame buffers through the first one) is
/// served by its own shadow: the taller one only has those rows
/// re-seeded from the native pixels. Scanning that one showed every
/// other frame at native resolution (the N64 logo "shook").
#[test]
fn picture_is_served_by_the_image_starting_at_it() {
    for threaded in [false, true] {
        let mut r = Rig::new();
        if threaded {
            r.rdp.set_threaded(true, &mut r.rd);
        }
        r.rdp.set_upscale(2);
        let mut g = Gfx::default();
        Rig::setup(&mut g, 2);
        // One fill through FB over 32 rows: both "frame buffers".
        g.modes(FILL)
            .fill_color(0xF801_F801)
            .fill_rect(0, 0, q(31), q(31));
        // The second buffer, 8 rows on, drawn with detail finer than
        // native (the diagonal cuts native pixel (5, 5)).
        let fb2 = FB + 8 * W * 2;
        g.color_image(2, W, fb2).modes(ONE_CYCLE).combine(CC_SHADE);
        for w in right_triangle(16) {
            g.push(w);
        }
        r.run(&g);
        r.rdp.sync();
        let v = r.rdp.hi_view(fb2, W, false, 8, &r.rd).expect("served");
        let s = v.shared.slots[v.slot].lock().unwrap();
        let px = |x: u32, y: u32| {
            let a = (((v.y0 * 2 + y) * s.hi_width() + v.x0 * 2 + x) * 2) as usize;
            u16::from_be_bytes([s.mem[a], s.mem[a + 1]])
        };
        assert_ne!(px(10, 10), px(10, 11), "fine edge kept (threaded {threaded})");
        drop(s);
        if threaded {
            r.rdp.set_threaded(false, &mut r.rd);
        }
    }
}

/// The RDP drawing an image over another shadow's bytes (another
/// address and width) makes those rows of it stale too; the same
/// address drawn with another width replaces the shadow.
#[test]
fn overlapping_draw_invalidates_other_shadows() {
    let mut r = Rig::new();
    r.rdp.set_upscale(2);
    let mut g = Gfx::default();
    Rig::setup(&mut g, 2);
    g.modes(FILL)
        .fill_color(0xF801_F801)
        .fill_rect(0, 0, q(31), q(31));
    // A 16-wide image at our row 4: its rows 0..1 are our row 4.
    g.color_image(2, 16, FB + 4 * W * 2)
        .fill_color(0x07C1_07C1)
        .fill_rect(0, 0, q(15), q(1));
    r.run(&g);
    assert_eq!(hi16(&mut r, 0, 8), Some(0x07C1));
    assert_eq!(hi16(&mut r, 63, 9), Some(0x07C1));
    assert_eq!(hi16(&mut r, 0, 7), Some(0xF801));
    assert_eq!(hi16(&mut r, 0, 10), Some(0xF801));
    // Our address drawn as a 16-wide image: no 32-wide shadow is left;
    // a 32-wide picture there reads two 16-wide rows per line, which the
    // 16-wide shadow serves with a row step of 2.
    let mut g = Gfx::default();
    g.color_image(2, 16, FB).fill_rect(0, 0, q(15), q(1));
    r.run(&g);
    let v = r.rdp.hi_view(FB, W, false, 1, &r.rd).expect("served");
    let s = v.shared.slots[v.slot].lock().unwrap();
    assert_eq!((v.step, s.width), (2, 16));
}

/// The per-page footprint query: busy only where queued drawing goes.
#[test]
fn page_busy_follows_queued_drawing() {
    let mut r = Rig::new();
    r.rdp.set_threaded(true, &mut r.rd);
    let mut g = Gfx::default();
    // Colour rows 0..2 (64 bytes each) and Z far away.
    g.color_image(2, W, FB).z_image(ZB).scissor(0, 0, W, 32);
    g.modes(ONE_CYCLE | 1 << 4 | 1 << 5)
        .combine(CC_PRIM)
        .prim(0xFFFF_FFFF)
        .fill_rect(0, 0, q(32), q(2));
    r.run(&g);
    if r.rdp.page_busy(FB) {
        assert!(r.rdp.page_busy(ZB));
        assert!(!r.rdp.page_busy(FB + 0x1000), "untouched page in between");
    }
    assert!(!r.rdp.page_busy(TEX));
    r.rdp.sync();
    assert!(!r.rdp.page_busy(FB));
    r.rdp.set_threaded(false, &mut r.rd);
}

/// A colour shadow taller than its Z shadow (the VI grew it) still
/// draws with the Z shadow over the rows both hold.
#[test]
fn upscaled_z_works_when_colour_rows_outnumber_z_rows() {
    let mut r = Rig::new();
    r.rdp.set_upscale(2);
    let mut g = Gfx::default();
    // Z cleared to the nearest value: nothing may pass the test.
    g.color_image(2, W, ZB).scissor(0, 0, W, 32);
    g.modes(FILL).fill_color(0).fill_rect(0, 0, q(31), q(3));
    g.color_image(2, W, FB).z_image(ZB);
    g.modes(FILL).fill_color(0).fill_rect(0, 0, q(31), q(3));
    r.run(&g);
    // The VI shows 40 rows from FB: its shadow grows past Z's 4.
    assert!(r.rdp.hi_view(FB, W, false, 40, &r.rd).is_some());
    let mut g = Gfx::default();
    g.modes(ONE_CYCLE | 1 << 2 | 1 << 4 | 1 << 5)
        .combine(CC_PRIM)
        .prim_depth(0x100, 0)
        .prim(0xFF00_00FF)
        .fill_rect(0, 0, q(8), q(4));
    r.run(&g);
    assert_eq!(r.px16(3, 2), 0, "native: hidden behind the cleared Z");
    assert_eq!(
        hi16(&mut r, 6, 5),
        Some(0),
        "shadow: tested against Z's shadow"
    );
}

#[test]
fn quad_fetch_matches_single_texels() {
    use super::state::{Rgba, Tile};
    use super::tmem::Tmem;
    let mut tm = Tmem::default();
    let mut x = 0x1234_5678u32;
    for b in tm.bytes.iter_mut() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *b = x as u8;
    }
    for size in 0..4u8 {
        for fmt in 0..5u8 {
            for tlut in [None, Some(false), Some(true)] {
                for line in [1u16, 2, 5] {
                    let tile = Tile {
                        fmt,
                        size,
                        line,
                        tmem: 0x23,
                        palette: 5,
                        ..Tile::default()
                    };
                    for k in 0..200u32 {
                        let s = [k * 7 % 37, (k * 7 + 1) % 37];
                        let t = [k * 3 % 11, (k * 3 + 1) % 11];
                        let got = tm.quad(&tile, s, t, tlut);
                        let want: [Rgba; 4] = [
                            tm.texel(&tile, s[0], t[0], tlut, 0),
                            tm.texel(&tile, s[1], t[0], tlut, 1),
                            tm.texel(&tile, s[0], t[1], tlut, 2),
                            tm.texel(&tile, s[1], t[1], tlut, 3),
                        ];
                        assert_eq!(
                            got, want,
                            "size {size} fmt {fmt} tlut {tlut:?} s {s:?} t {t:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn perspective_reciprocal_is_exact() {
    // Every normalized divisor against the integer division.
    for m in 1u32 << 14..1 << 15 {
        let (s, t) = persp(m as i32, -(m as i32), m as i32);
        assert_eq!((s, t), (0x7FFF.min(1 << 15), -0x8000), "m {m}");
        for c in [1i32, 3, 0x1234, -0x777, 0x7FFF_0000 >> 8] {
            let want = {
                let r = (1i64 << 30) / m as i64;
                let p = c as i64 * r;
                (p >> 15).clamp(-0x8000, 0x7FFF) as i32
            };
            assert_eq!(persp(c, c, m as i32).0, want, "m {m} c {c}");
        }
    }
}

#[test]
fn antialiased_shared_edge_over_background_shows_no_background() {
    // GoldenEye 007's cliffs: an opaque antialiased Z mode whose blender
    // mixes P * A + M * (1 - A) with A = coverage. The first triangle's
    // edge pixel lies in front of the (blue) background: it replaces it
    // (no blend) with partial coverage; the second triangle's edge pixel
    // then blends with the first by coverage. Blending the first edge
    // with the background left blue lines along every shared edge.
    let mut r = Rig::new();
    let mut g = Gfx::default();
    g.color_image(2, W, ZB)
        .scissor(0, 0, W, 32)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(15), q(15));
    Rig::setup(&mut g, 3);
    g.modes(FILL)
        .fill_color(0x0000_FFFF)
        .fill_rect(0, 0, q(15), q(15));
    let aa = 1 << 43
        | 1 << 42
        | 3 << 38
        | 3 << 36
        | 1 << 22
        | 1 << 13
        | 1 << 6
        | 1 << 5
        | 1 << 4
        | 1 << 3
        | 1 << 2;
    g.modes(aa)
        .combine(CC_PRIM)
        .prim_depth(0x100, 0)
        .prim(0xFF00_00FF);
    g.push(op(0x08) | 1 << 55 | 32 << 32 | 32 << 16)
        .push((8u64 << 16) << 32)
        .push(0)
        .push(0x0001_0000);
    g.push(op(0x08) | 32 << 32 | 32 << 16)
        .push(0)
        .push((8u64 << 16) << 32)
        .push(0x0001_0000);
    r.run(&g);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let p = r.px32(x, y);
            assert_eq!(
                p >> 8 & 0xFF,
                0,
                "({x},{y}) = {p:08X}: background blended in"
            );
            assert_eq!(p >> 24, 0xFF, "({x},{y}) = {p:08X}");
        }
    }
}

#[test]
fn antialiased_sliver_cannot_take_a_covered_pixel() {
    // GoldenEye's rock: slivers of a facet a little behind the surface
    // (within delta Z) cover 2/8 of pixels the surface already covers
    // fully. With the coverage overflowing, only a pixel in front may
    // replace them; passing the "close" ones let each sliver take the
    // whole pixel: a dark dashed line down the rock.
    let mut r = Rig::new();
    let mut g = Gfx::default();
    g.color_image(2, W, ZB)
        .scissor(0, 0, W, 32)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(15), q(15));
    Rig::setup(&mut g, 3);
    g.modes(FILL).fill_color(0).fill_rect(0, 0, q(15), q(15));
    let aa = 1 << 43
        | 1 << 42
        | 3 << 38
        | 3 << 36
        | 1 << 22
        | 1 << 18
        | 1 << 13
        | 1 << 6
        | 1 << 5
        | 1 << 4
        | 1 << 3
        | 1 << 2;
    g.modes(aa).combine(CC_PRIM).prim_depth(0x100, 0);
    // The surface: red, fully covering 8x8 pixels.
    g.prim(0xFF00_00FF).fill_rect(0, 0, q(8), q(8));
    // The sliver: blue, x 4.5 .. 4.75 (two samples per pixel).
    g.prim(0x0000_FFFF);
    g.push(op(0x08) | 1 << 55 | 32 << 32 | 32 << 16)
        .push((0x4_C000u64) << 32)
        .push(0x4_8000u64 << 32)
        .push(0x4_C000u64 << 32);
    r.run(&g);
    for y in 0..8u32 {
        let p = r.px32(4, y);
        let (red, blue) = (p >> 24, p >> 8 & 0xFF);
        assert!(red > 0xA0 && blue < 0x60, "(4,{y}) = {p:08X}");
        assert_eq!(r.px32(3, y) >> 8, 0xFF0000, "(3,{y}) untouched");
    }
}

#[cfg(feature = "host-gpu")]
#[path = "gpu_tests.rs"]
mod gpu_tests;
