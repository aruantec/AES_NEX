//! PICA200 end to end: synthetic command lists in memory, drawn through
//! `Pica::process_command_list`, checked in the framebuffer.

use aruannex::n3ds::gpu::fb::{ColorFmt, tiled_index};
use aruannex::n3ds::gpu::num::pack_f24x4;
use aruannex::n3ds::gpu::{Interrupt, Pica};
use aruannex::n3ds::mem::{FCRAM_BASE, PhysMem, VRAM_BASE};

pub const W: u32 = 64;
pub const H: u32 = 64;
pub const COLOR: u32 = VRAM_BASE;
pub const DEPTH: u32 = VRAM_BASE + 0x10000;
pub const CMDS: u32 = FCRAM_BASE;
pub const VERTS: u32 = FCRAM_BASE + 0x10_0000;
pub const TEX: u32 = VRAM_BASE + 0x20000;

/// Command list builder.
#[derive(Default)]
pub struct Cmd(pub Vec<u32>);

impl Cmd {
    pub fn w(&mut self, id: u16, v: u32) -> &mut Self {
        self.0.extend_from_slice(&[v, 0x000F_0000 | id as u32]);
        self
    }
    pub fn masked(&mut self, id: u16, v: u32, mask: u32) -> &mut Self {
        self.0.extend_from_slice(&[v, mask << 16 | id as u32]);
        self
    }
    /// One header, several parameters (`consecutive`: increasing ids).
    pub fn multi(&mut self, id: u16, vals: &[u32], consecutive: bool) -> &mut Self {
        let h =
            (consecutive as u32) << 31 | ((vals.len() as u32 - 1) << 20) | 0xF << 16 | id as u32;
        self.0.push(vals[0]);
        self.0.push(h);
        self.0.extend_from_slice(&vals[1..]);
        if self.0.len() % 2 == 1 {
            self.0.push(0);
        }
        self
    }
    pub fn finish(&mut self) -> &mut Self {
        self.w(0x10, 0x1234_5678);
        while self.0.len() % 4 != 0 {
            self.w(0x0, 0);
        }
        self
    }
    pub fn store(&self, mem: &mut PhysMem, at: u32) -> u32 {
        for (i, w) in self.0.iter().enumerate() {
            mem.write32(at + 4 * i as u32, *w);
        }
        (self.0.len() * 4) as u32
    }
}

// Shader encoders (3dbrew instruction formats).
pub fn mov(dst: u32, src: u32, desc: u32) -> u32 {
    0x13 << 26 | dst << 21 | src << 12 | desc
}
pub const END: u32 = 0x22 << 26;
pub const DESC_XYZW: u32 = 0xF | 0x1B << 5 | 0x1B << 14 | 0x1B << 23;

pub fn f32_uniform(c: &mut Cmd, base: u16, index: u32, v: [f32; 4]) {
    c.w(base + 0x10, 0x8000_0000 | index);
    c.multi(
        base + 0x11,
        &[
            v[3].to_bits(),
            v[2].to_bits(),
            v[1].to_bits(),
            v[0].to_bits(),
        ],
        false,
    );
}

/// Common setup: 64x64 RGBA8 target + D24S8, viewport, a pass-through
/// vertex shader (o0 = v0 position, o1 = v1 colour, o2 = v2 texcoord0),
/// combiner stage 0 = primary colour, blending one / zero.
pub fn setup(c: &mut Cmd) {
    // Framebuffer.
    c.w(0x116, 3)
        .w(0x117, 2)
        .w(0x11C, DEPTH >> 3)
        .w(0x11D, COLOR >> 3);
    c.w(0x11E, W | (H - 1) << 12 | 1 << 24)
        .w(0x6E, W | (H - 1) << 12 | 1 << 24);
    c.w(0x112, 0xF).w(0x113, 0xF).w(0x114, 3).w(0x115, 3);
    c.w(0x107, 0xF00); // colour writes, no depth test / write
    c.w(0x100, 0xE4 << 16 | 1 << 8).w(0x101, 1 << 16 | 1 << 24);
    // Viewport.
    let f24 = |v: f32| pack_f24x4([v, 0.0, 0.0, 0.0])[2] & 0xFF_FFFF;
    c.w(0x41, f24(W as f32 / 2.0))
        .w(0x43, f24(H as f32 / 2.0))
        .w(0x68, 0);
    c.w(0x4C, 0); // depth = -z / w
    c.w(0x6D, 1); // Z buffer
    // Shader: three pass-through outputs.
    c.w(0x2CB, 0);
    c.multi(
        0x2CC,
        &[mov(0, 0, 0), mov(1, 1, 0), mov(2, 2, 0), END],
        false,
    );
    c.w(0x2D5, 0).w(0x2D6, DESC_XYZW);
    c.w(0x2BF, 1).w(0x2BA, 0x7FFF_0000);
    c.w(0x2BD, 0b111).w(0x4F, 3).w(0x24A, 2).w(0x251, 2);
    c.w(0x50, 0x0302_0100)
        .w(0x51, 0x0B0A_0908)
        .w(0x52, 0x1F1F_0D0C);
    c.w(0x2BB, 0x210).w(0x2BC, 0).w(0x242, 2);
    // Combiners: stage 0 = primary colour, 1-5 pass "previous".
    let stage = |c: &mut Cmd, base: u16, src: u32| {
        c.w(base, src | src << 16)
            .w(base + 1, 0)
            .w(base + 2, 0)
            .w(base + 3, 0)
            .w(base + 4, 0);
    };
    stage(c, 0xC0, 0);
    for b in [0xC8, 0xD0, 0xD8, 0xF0, 0xF8] {
        stage(c, b, 15);
    }
    c.w(0x80, 0); // no texture units
    c.w(0x40, 0); // no culling
}

/// Vertex arrays: position (x, y, z, w), colour (r, g, b, a), texcoord
/// (u, v, 0, 1) as floats; buffer 0, stride 48.
pub fn vertex_arrays(c: &mut Cmd, mem: &mut PhysMem, verts: &[[f32; 12]]) {
    for (i, v) in verts.iter().enumerate() {
        for (k, f) in v.iter().enumerate() {
            mem.write32(VERTS + (i * 48 + k * 4) as u32, f.to_bits());
        }
    }
    c.w(0x200, VERTS >> 3);
    c.w(0x201, 0xFFF); // attrs 0-2: float x4
    c.w(0x202, 2 << 28);
    c.w(0x203, 0).w(0x204, 0x210).w(0x205, 3 << 28 | 48 << 16);
    for b in 1..12u16 {
        c.w(0x203 + 3 * b + 2, 0);
    }
}

pub fn vert(x: f32, y: f32, z: f32, col: [f32; 4]) -> [f32; 12] {
    [
        x,
        y,
        z,
        1.0,
        col[0],
        col[1],
        col[2],
        col[3],
        (x + 1.0) / 2.0,
        (y + 1.0) / 2.0,
        0.0,
        1.0,
    ]
}

pub fn draw_arrays(c: &mut Cmd, mode: u32, first: u32, count: u32) {
    c.w(0x25E, mode << 8 | 2)
        .w(0x25F, 1)
        .w(0x227, 0x8000_0000)
        .w(0x228, count)
        .w(0x22A, first);
    c.w(0x245, 0)
        .w(0x22E, 1)
        .w(0x245, 1)
        .w(0x231, 1)
        .w(0x111, 1);
}

/// Pixel at window coordinates (y up) of the RGBA8 target.
pub fn pixel(mem: &PhysMem, x: u32, y: u32) -> [u8; 4] {
    let row = H - 1 - y;
    let i = tiled_index(x, row, W, false);
    let a = COLOR + i * 4;
    ColorFmt::Rgba8.decode(mem.slice(a, 4).unwrap())
}

pub fn run(pica: &mut Pica, mem: &mut PhysMem, c: &mut Cmd) -> aruannex::n3ds::gpu::ListResult {
    c.finish();
    let n = c.store(mem, CMDS);
    pica.process_command_list(mem, CMDS, n)
}

fn quad(z: f32, col: [f32; 4]) -> Vec<[f32; 12]> {
    let (a, b, cc, d) = (
        vert(-1.0, -1.0, z, col),
        vert(1.0, -1.0, z, col),
        vert(1.0, 1.0, z, col),
        vert(-1.0, 1.0, z, col),
    );
    vec![a, b, cc, a, cc, d]
}

#[test]
fn shared_edges_cover_each_pixel_once() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(4);
    let mut c = Cmd::default();
    setup(&mut c);
    // Additive blending: a pixel covered twice would read 2x.
    c.w(0x101, 1 << 16 | 1 << 20 | 1 << 24 | 1 << 28);
    // A fan of 8 triangles around an off-centre point plus the quad
    // diagonal: lots of shared edges at odd slopes.
    let col = [0.25, 0.0, 0.0, 0.25];
    let mut vs = quad(-0.5, col);
    let centre = vert(0.13, -0.27, -0.5, col);
    let ring: Vec<_> = (0..8)
        .map(|k| {
            let a = k as f32 * std::f32::consts::TAU / 8.0 + 0.3;
            vert(0.13 + 0.85 * a.cos(), -0.27 + 0.7 * a.sin(), -0.5, col)
        })
        .collect();
    for k in 0..8 {
        vs.extend([centre, ring[k], ring[(k + 1) % 8]]);
    }
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, 6);
    let r = run(&mut pica, &mut mem, &mut c);
    assert!(r.finalized);
    for y in 0..H {
        for x in 0..W {
            assert_eq!(pixel(&mem, x, y), [64, 0, 0, 64], "quad pixel ({x}, {y})");
        }
    }
    // The fan (no clipping) adds exactly one layer inside its outline
    // and nothing outside; its inner part is certainly covered.
    let mut c = Cmd::default();
    draw_arrays(&mut c, 0, 6, 24);
    run(&mut pica, &mut mem, &mut c);
    let mut covered = 0;
    for y in 0..H {
        for x in 0..W {
            let p = pixel(&mem, x, y);
            assert!(
                p == [64, 0, 0, 64] || p == [128, 0, 0, 128],
                "fan pixel ({x}, {y}): {p:?}"
            );
            let (nx, ny) = (
                (x as f32 + 0.5) / 32.0 - 1.0 - 0.13,
                (y as f32 + 0.5) / 32.0 - 1.0 + 0.27,
            );
            if (nx / 0.85).powi(2) + (ny / 0.7).powi(2) < 0.8 {
                assert_eq!(p, [128, 0, 0, 128], "inside ({x}, {y})");
            }
            covered += (p[0] == 128) as u32;
        }
    }
    assert!(covered > 1000, "{covered}");
    assert_eq!(pica.stats.triangles_in, 10);
}

#[test]
fn window_origin_is_bottom_left_and_rows_are_stored_top_first() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    let mut c = Cmd::default();
    setup(&mut c);
    // A small triangle in the bottom-left corner (NDC -1..-0.5).
    let col = [1.0, 1.0, 1.0, 1.0];
    let vs = [
        vert(-1.0, -1.0, -0.5, col),
        vert(-0.5, -1.0, -0.5, col),
        vert(-1.0, -0.5, -0.5, col),
    ];
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, 3);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 0, 0), [255; 4]);
    assert_eq!(pixel(&mem, 63, 63), [0; 4]);
    // Window y 0 lives in the LAST stored tile row.
    let last_row = tiled_index(0, H - 1, W, false);
    assert_eq!(mem.read32(COLOR + last_row * 4), 0xFFFF_FFFF);
    assert_eq!(mem.read32(COLOR), 0, "first stored pixel = top-left");
}

#[test]
fn interpolation_and_depth_test() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(3);
    let mut c = Cmd::default();
    setup(&mut c);
    // Depth test LESS + depth writes.
    c.w(0x107, 0xF00 | 1 | 4 << 4 | 1 << 12);
    let mut vs = quad(-0.5, [1.0, 0.0, 0.0, 1.0]);
    vs.extend(quad(-0.8, [0.0, 1.0, 0.0, 1.0]));
    vs.extend(quad(-0.2, [0.0, 0.0, 1.0, 1.0]));
    // Gradient quad for interpolation (left black, right white).
    let g = |x: f32, y: f32| vert(x, y, -0.1, [(x + 1.0) / 2.0, 0.0, 0.0, 1.0]);
    vs.extend([
        g(-1.0, -1.0),
        g(1.0, -1.0),
        g(1.0, 1.0),
        g(-1.0, -1.0),
        g(1.0, 1.0),
        g(-1.0, 1.0),
    ]);
    vertex_arrays(&mut c, &mut mem, &vs);
    // Clear depth to max.
    pica.memory_fill(&mut mem, DEPTH, DEPTH + W * H * 4, 0x00FF_FFFF, 2 << 8);
    draw_arrays(&mut c, 0, 0, 6);
    draw_arrays(&mut c, 0, 6, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(
        pixel(&mem, 10, 10),
        [255, 0, 0, 255],
        "farther green quad rejected"
    );
    let mut c = Cmd::default();
    draw_arrays(&mut c, 0, 12, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(
        pixel(&mem, 10, 10),
        [0, 0, 255, 255],
        "nearer blue quad drawn"
    );
    // Stored depth = 0.2 of D24.
    let d = mem.read32(DEPTH + tiled_index(10, H - 1 - 10, W, false) * 4) & 0xFF_FFFF;
    assert!((d as f32 / 16777215.0 - 0.2).abs() < 1e-4, "{d:#x}");
    let mut c = Cmd::default();
    draw_arrays(&mut c, 0, 18, 6);
    run(&mut pica, &mut mem, &mut c);
    // Pixel centre x + 0.5 of 64: red = (x + 0.5) / 64.
    for x in [0u32, 17, 40, 63] {
        let want = ((x as f32 + 0.5) / 64.0 * 255.0).round() as i32;
        let got = pixel(&mem, x, 30)[0] as i32;
        assert!((got - want).abs() <= 1, "x {x}: {got} vs {want}");
    }
}

#[test]
fn perspective_correct_interpolation() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(1);
    let mut c = Cmd::default();
    setup(&mut c);
    // Left edge w = 1, right edge w = 3 (clip x = +-w). Colour red goes
    // 0 -> 1 left to right; the screen midpoint sees red = 0.25.
    let v = |x: f32, y: f32, w: f32, r: f32| {
        let mut a = vert(x * w, y * w, -0.5 * w, [r, 0.0, 0.0, 1.0]);
        a[3] = w;
        a
    };
    let vs = [
        v(-1.0, -1.0, 1.0, 0.0),
        v(1.0, -1.0, 3.0, 1.0),
        v(1.0, 1.0, 3.0, 1.0),
        v(-1.0, -1.0, 1.0, 0.0),
        v(1.0, 1.0, 3.0, 1.0),
        v(-1.0, 1.0, 1.0, 0.0),
    ];
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    // At screen fraction s, t = s / (s + 3 (1 - s)) (1/w interpolation).
    for x in [8u32, 32, 56] {
        let s = (x as f32 + 0.5) / 64.0;
        let t = s / 3.0 / ((1.0 - s) + s / 3.0);
        let got = pixel(&mem, x, 20)[0] as f32 / 255.0;
        assert!((got - t).abs() < 0.01, "x {x}: {got} vs {t}");
    }
}

#[test]
fn culling_and_scissor() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    let mut c = Cmd::default();
    setup(&mut c);
    let col = [1.0; 4];
    // CCW quad then the same quad CW.
    let mut vs = quad(-0.5, col);
    let q = quad(-0.5, [0.0, 1.0, 0.0, 1.0]);
    vs.extend([q[0], q[2], q[1], q[3], q[5], q[4]]);
    vertex_arrays(&mut c, &mut mem, &vs);
    c.w(0x40, 1); // cull counter-clockwise
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 5, 5), [0; 4], "CCW culled");
    let mut c = Cmd::default();
    c.w(0x40, 2);
    draw_arrays(&mut c, 0, 6, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 5, 5), [0; 4], "CW culled");
    let mut c = Cmd::default();
    c.w(0x40, 0)
        .w(0x65, 3)
        .w(0x66, 10 | 20 << 16)
        .w(0x67, 19 | 29 << 16);
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 10, 20), [255; 4]);
    assert_eq!(pixel(&mem, 19, 29), [255; 4]);
    assert_eq!(pixel(&mem, 9, 20), [0; 4]);
    assert_eq!(pixel(&mem, 20, 29), [0; 4]);
    assert_eq!(pixel(&mem, 15, 30), [0; 4]);
}

#[test]
fn textured_quad_nearest() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    // 8x8 RGBA8 texture: texel (s, t) = (s * 32, t * 32, 0, 255),
    // stored tiled with the rows flipped.
    for t in 0..8u32 {
        for s in 0..8u32 {
            let i = tiled_index(s, 7 - t, 8, false);
            let mut b = [0u8; 4];
            ColorFmt::Rgba8.encode([(s * 32) as u8, (t * 32) as u8, 0, 255], &mut b);
            mem.slice_mut(TEX + i * 4, 4).unwrap().copy_from_slice(&b);
        }
    }
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x80, 1 | 1 << 12);
    c.w(0x82, 8 | 8 << 16)
        .w(0x83, 0)
        .w(0x84, 0)
        .w(0x85, TEX >> 3)
        .w(0x8E, 0);
    // Stage 0 = texture 0.
    c.w(0xC0, 3 | 3 << 16);
    let vs = quad(-0.5, [0.0; 4]);
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    // Pixel (x, y) of 64 -> texel (x / 8, y / 8).
    for (x, y) in [(0u32, 0u32), (13, 50), (63, 63), (40, 7)] {
        assert_eq!(
            pixel(&mem, x, y),
            [(x / 8 * 32) as u8, (y / 8 * 32) as u8, 0, 255],
            "({x}, {y})"
        );
    }
    // Same draw again: the decoded texture is reused (no new decode).
    let before = pica.stats.texture_decodes;
    let mut c = Cmd::default();
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pica.stats.texture_decodes, before);
}

/// Games set "clear texture cache" (TEXUNIT_CONFIG bit 16) before nearly
/// every draw. Inside one command list nothing but the GPU can change
/// memory, so the texture is validated once per list, not per draw; a
/// CPU write between lists is still seen by the next one.
#[test]
fn texture_cache_clear_bit_validates_once_per_list() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    let texel = |mem: &mut PhysMem, rgba: [u8; 4]| {
        for i in 0..64u32 {
            let mut b = [0u8; 4];
            ColorFmt::Rgba8.encode(rgba, &mut b);
            mem.slice_mut(TEX + i * 4, 4).unwrap().copy_from_slice(&b);
        }
    };
    texel(&mut mem, [200, 0, 0, 255]);
    let list = |c: &mut Cmd, mem: &mut PhysMem, draws: usize| {
        setup(c);
        c.w(0x82, 8 | 8 << 16)
            .w(0x83, 0)
            .w(0x84, 0)
            .w(0x85, TEX >> 3)
            .w(0x8E, 0);
        c.w(0xC0, 3 | 3 << 16);
        vertex_arrays(c, mem, &quad(-0.5, [0.0; 4]));
        for _ in 0..draws {
            c.w(0x80, 1 | 1 << 12 | 1 << 16);
            draw_arrays(c, 0, 0, 6);
        }
    };
    let mut c = Cmd::default();
    list(&mut c, &mut mem, 5);
    let before = pica.stats.texture_hashes;
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 10, 10), [200, 0, 0, 255]);
    assert_eq!(pica.stats.draws, 5);
    assert!(
        pica.stats.texture_hashes - before <= 1,
        "{} hashes for one texture in one list",
        pica.stats.texture_hashes - before
    );
    // The CPU rewrites the texture between lists: the next list sees it.
    texel(&mut mem, [0, 0, 120, 255]);
    let mut c = Cmd::default();
    list(&mut c, &mut mem, 2);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 10, 10), [0, 0, 120, 255]);
}

#[test]
fn indexed_strips_fans_and_immediate_mode() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    let mut c = Cmd::default();
    setup(&mut c);
    let col = [1.0, 0.0, 1.0, 1.0];
    let vs = [
        vert(-1.0, -1.0, -0.5, col),
        vert(1.0, -1.0, -0.5, col),
        vert(-1.0, 1.0, -0.5, col),
        vert(1.0, 1.0, -0.5, col),
    ];
    vertex_arrays(&mut c, &mut mem, &vs);
    // Strip through 16-bit indices 0 1 2 3: the whole target.
    let idx_off = 0x1000u32;
    for (k, i) in [0u16, 1, 2, 3].iter().enumerate() {
        mem.write16(VERTS + idx_off + 2 * k as u32, *i);
    }
    c.w(0x25E, 1 << 8 | 2)
        .w(0x25F, 1)
        .w(0x227, 0x8000_0000 | idx_off)
        .w(0x228, 4);
    c.w(0x245, 0).w(0x22F, 1).w(0x245, 1);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 2, 60), [255, 0, 255, 255]);
    assert_eq!(pixel(&mem, 60, 2), [255, 0, 255, 255]);
    // Fan through 8-bit indices 0 1 3 in green: the bottom-right half.
    for (k, i) in [0u8, 1, 3].iter().enumerate() {
        mem.write8(VERTS + idx_off + 0x100 + k as u32, *i);
    }
    let mut c = Cmd::default();
    // Fixed colour for attribute 1 (no array provides it).
    c.w(0x204, 0x20).w(0x205, 2 << 28 | 48 << 16); // components: attr0, attr2
    c.w(0x202, 2 << 28 | 1 << 17);
    c.w(0x232, 1);
    for w in pack_f24x4([0.0, 1.0, 0.0, 1.0]) {
        c.w(0x233, w);
    }
    c.w(0x25E, 2 << 8 | 2)
        .w(0x25F, 1)
        .w(0x227, idx_off + 0x100)
        .w(0x228, 3);
    c.w(0x245, 0).w(0x22F, 1).w(0x245, 1);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(
        pixel(&mem, 60, 2),
        [0, 255, 0, 255],
        "fixed attribute colour"
    );
    assert_eq!(pixel(&mem, 2, 60), [255, 0, 255, 255]);
    // Immediate mode: a triangle in yellow in the bottom-left corner.
    let mut c = Cmd::default();
    c.w(0x25E, 2).w(0x25F, 1);
    c.w(0x232, 0xF);
    for (x, y) in [(-1.0f32, -1.0f32), (0.0, -1.0), (-1.0, 0.0)] {
        for a in [
            [x, y, -0.5, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ] {
            c.multi(0x233, &pack_f24x4(a), true);
        }
    }
    c.w(0x25F, 1);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 3, 3), [255, 255, 0, 255]);
    assert_eq!(pixel(&mem, 60, 2), [0, 255, 0, 255]);
}

#[test]
fn command_headers_masks_and_jumps() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(1);
    let mut c = Cmd::default();
    // Byte-masked write: only byte 1 changes.
    c.w(0x103, 0x1111_1111);
    c.masked(0x103, 0xAABB_CCDD, 0b0010);
    // Consecutive ids from 0xC3 (stage 0 colour .. scale); 3 params.
    c.multi(0xC3, &[1, 2, 3], true);
    // Same id repeatedly.
    c.multi(0xFD, &[5, 6, 7], false);
    // Jump to a second buffer that writes 0x104 and finalizes.
    let mut second = Cmd::default();
    second.w(0x104, 0x77);
    second.finish();
    let second_at = CMDS + 0x1000;
    let n2 = second.store(&mut mem, second_at);
    c.w(0x239, n2 >> 3).w(0x23B, second_at >> 3).w(0x23D, 1);
    c.w(0x104, 0x99); // skipped: after the jump
    c.finish();
    let n = c.store(&mut mem, CMDS);
    let r = pica.process_command_list(&mut mem, CMDS, n);
    assert!(r.finalized);
    assert_eq!(pica.read_reg(0x103), 0x1111_CC11);
    assert_eq!(
        (
            pica.read_reg(0xC3),
            pica.read_reg(0xC4),
            pica.read_reg(0xC5)
        ),
        (1, 2, 3)
    );
    assert_eq!(pica.read_reg(0xFD), 7);
    assert_eq!(pica.read_reg(0x104), 0x77);
    // Nothing after FINALIZE runs.
    let mut c = Cmd::default();
    c.w(0x10, 1).w(0x105, 0x55);
    let n = c.store(&mut mem, CMDS);
    assert!(pica.process_command_list(&mut mem, CMDS, n).finalized);
    assert_eq!(pica.read_reg(0x105), 0);
}

#[test]
fn external_registers_fill_transfer_and_kick() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(1);
    // PSC0 fill, 32-bit.
    pica.write_hw(&mut mem, 0x10, VRAM_BASE >> 3);
    pica.write_hw(&mut mem, 0x14, (VRAM_BASE + 0x100) >> 3);
    pica.write_hw(&mut mem, 0x18, 0x1234_5678);
    assert_eq!(
        pica.write_hw(&mut mem, 0x1C, 1 | 2 << 8),
        Some(Interrupt::Psc0)
    );
    assert_eq!(mem.read32(VRAM_BASE + 0xFC), 0x1234_5678);
    assert_eq!(pica.read_hw(0x1C) & 3, 2, "busy clear, finished set");
    // Display transfer 64x16 RGBA8 tiled -> RGB565 linear.
    for i in 0..64 * 16u32 {
        mem.write32(VRAM_BASE + 0x1000 + 4 * i, 0xFF00_00FF);
    }
    pica.write_hw(&mut mem, 0xC00, (VRAM_BASE + 0x1000) >> 3);
    pica.write_hw(&mut mem, 0xC04, FCRAM_BASE >> 3);
    pica.write_hw(&mut mem, 0xC08, 64 | 16 << 16);
    pica.write_hw(&mut mem, 0xC0C, 64 | 16 << 16);
    pica.write_hw(&mut mem, 0xC10, 2 << 12);
    assert_eq!(pica.write_hw(&mut mem, 0xC18, 1), Some(Interrupt::Ppf));
    assert_eq!(
        mem.read16(FCRAM_BASE + 2 * 100),
        0xF800,
        "RGBA8 0xFF0000FF is red -> RGB565 red"
    );
    // Command list kick.
    let mut c = Cmd::default();
    c.w(0x101, 0x42);
    c.finish();
    let n = c.store(&mut mem, CMDS);
    pica.write_hw(&mut mem, 0x18E0, n >> 3);
    pica.write_hw(&mut mem, 0x18E8, CMDS >> 3);
    assert_eq!(pica.write_hw(&mut mem, 0x18F0, 1), Some(Interrupt::P3d));
    assert_eq!(pica.read_reg(0x101), 0x42);
    assert_eq!(
        pica.read_hw(0x1000 + 0x101 * 4),
        0x42,
        "internal register window"
    );
}

#[test]
fn stencil_masks_a_region() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    let mut c = Cmd::default();
    setup(&mut c);
    let mut vs = vec![
        vert(-1.0, -1.0, -0.5, [0.0; 4]),
        vert(0.0, -1.0, -0.5, [0.0; 4]),
        vert(-1.0, 1.0, -0.5, [0.0; 4]),
    ];
    vs.extend(quad(-0.5, [1.0; 4]));
    vertex_arrays(&mut c, &mut mem, &vs);
    // Pass 1: always pass, replace stencil with 1, no colour writes.
    c.w(0x107, 0);
    c.w(0x105, 1 | 1 << 4 | 0xFF << 8 | 1 << 16 | 0xFF << 24)
        .w(0x106, 2 << 8);
    draw_arrays(&mut c, 0, 0, 3);
    // Pass 2: draw where stencil == 1.
    c.w(0x107, 0xF00)
        .w(0x105, 1 | 2 << 4 | 0 << 8 | 1 << 16 | 0xFF << 24)
        .w(0x106, 0);
    draw_arrays(&mut c, 0, 3, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 2, 10), [255; 4], "inside the stencil triangle");
    assert_eq!(pixel(&mem, 60, 10), [0; 4], "outside");
    let s = mem.read32(DEPTH + tiled_index(2, H - 1 - 10, W, false) * 4) >> 24;
    assert_eq!(s, 1);
}

/// Stencil value at window coordinates (y up) of the D24S8 buffer.
pub fn stencil_at(mem: &PhysMem, x: u32, y: u32) -> u32 {
    mem.read32(DEPTH + tiled_index(x, H - 1 - y, W, false) * 4) >> 24
}

/// GPUREG_STENCIL_TEST bit 0 off with stencil writes on: the operations
/// still run (as if the test passed). Star Fox 64 3D clears the stencil
/// with ZERO ops and draws its shadow volumes this way, then darkens where
/// the stencil is not 0. The buffer starts with stale stencil bytes (0x37).
/// Left half: cleared to 0. Bottom-left quadrant: then a z-fail increment
/// (write mask 0x0F) -> 1. Top-right quadrant: the same clear with stencil
/// writes off (GPUREG_DEPTHBUFFER_WRITE bit 0) -> stays 0x37. Then a white
/// quad where 0 < stencil.
pub fn stencil_ops_with_the_test_off(c: &mut Cmd, mem: &mut PhysMem) {
    for i in 0..W * H {
        mem.write32(DEPTH + i * 4, 0x37FF_FFFF);
    }
    setup(c);
    let rect = |x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]| {
        let (a, b, cc, d) = (
            vert(x0, y0, -0.5, col),
            vert(x1, y0, -0.5, col),
            vert(x1, y1, -0.5, col),
            vert(x0, y1, -0.5, col),
        );
        vec![a, b, cc, a, cc, d]
    };
    let mut vs = rect(-1.0, -1.0, 0.0, 1.0, [0.0; 4]);
    vs.extend(rect(-1.0, -1.0, 0.0, 0.0, [0.0; 4]));
    vs.extend(rect(0.0, 0.0, 1.0, 1.0, [0.0; 4]));
    vs.extend(rect(-1.0, -1.0, 1.0, 1.0, [1.0; 4]));
    vertex_arrays(c, mem, &vs);
    // Clear: test off, ALWAYS, write mask 0xFF, ZERO on every outcome.
    c.w(0x107, 0)
        .w(0x105, 1 << 4 | 0xFF << 8)
        .w(0x106, 1 | 1 << 4 | 1 << 8)
        .w(0x115, 3);
    draw_arrays(c, 0, 0, 6);
    // Shadow volume: test off, depth test NEVER, z-fail INCR_WRAP, mask 0x0F.
    c.w(0x107, 1)
        .w(0x105, 1 << 4 | 0x0F << 8)
        .w(0x106, 6 << 4)
        .w(0x115, 1);
    draw_arrays(c, 0, 6, 6);
    // The clear again with stencil writes off: nothing changes.
    c.w(0x107, 0)
        .w(0x105, 1 << 4 | 0xFF << 8)
        .w(0x106, 1 | 1 << 4 | 1 << 8)
        .w(0x115, 2);
    draw_arrays(c, 0, 12, 6);
    // Darken pass: test on, 0 < (stencil & 0xFF).
    c.w(0x107, 0xF00)
        .w(0x105, 1 | 4 << 4 | 0xFF << 24)
        .w(0x106, 0)
        .w(0x115, 3);
    draw_arrays(c, 0, 18, 6);
}

#[test]
fn stencil_operations_run_with_the_test_off() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    let mut c = Cmd::default();
    stencil_ops_with_the_test_off(&mut c, &mut mem);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(stencil_at(&mem, 10, 50), 0, "cleared with the test off");
    assert_eq!(
        stencil_at(&mem, 10, 10),
        1,
        "z-fail increment with the test off"
    );
    assert_eq!(stencil_at(&mem, 50, 50), 0x37, "stencil writes off");
    assert_eq!(stencil_at(&mem, 50, 10), 0x37, "never drawn");
    assert_eq!(pixel(&mem, 10, 50), [0; 4], "cleared: not darkened");
    assert_eq!(pixel(&mem, 10, 10), [255; 4]);
    assert_eq!(pixel(&mem, 50, 50), [255; 4]);
    assert_eq!(pixel(&mem, 50, 10), [255; 4]);
}

#[test]
fn geometry_shader_emits_triangles() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(1);
    let mut c = Cmd::default();
    setup(&mut c);
    // GS: inputs v0 (pos), v1 (colour); emits the input position, then
    // two more corners offset by c0 / c1 -> a triangle per point.
    c.w(0x244, 1); // separate geometry configuration
    c.w(0x229, 2).w(0x253, 0);
    c.w(0x289, 0x0800_0001); // 2 input attributes
    c.w(0x28B, 0x10).w(0x28A, 0x7FFF_0000).w(0x28D, 0b11);
    let add = |dst: u32, s1: u32, s2: u32| 0x00 << 26 | dst << 21 | s1 << 12 | s2 << 7;
    let setemit = |v: u32, prim: bool| 0x2B << 26 | v << 24 | (prim as u32) << 23;
    let code = [
        mov(1, 1, 0),
        mov(0, 0, 0),
        setemit(0, false),
        0x2A << 26,
        add(0, 0x20, 0),
        setemit(1, false),
        0x2A << 26,
        add(0, 0x21, 0),
        setemit(2, true),
        0x2A << 26,
        END,
    ];
    c.w(0x29B, 0);
    c.multi(0x29C, &code, false);
    c.w(0x2A5, 0).w(0x2A6, DESC_XYZW);
    f32_uniform(&mut c, 0x280, 0, [1.0, 0.0, 0.0, 0.0]);
    f32_uniform(&mut c, 0x280, 1, [0.0, 1.0, 0.0, 0.0]);
    c.w(0x2BD, 0b11);
    let vs = [vert(-1.0, -1.0, -0.5, [0.0, 1.0, 1.0, 1.0])];
    vertex_arrays(&mut c, &mut mem, &vs);
    c.w(0x25E, 3 << 8 | 1)
        .w(0x228, 1)
        .w(0x22A, 0)
        .w(0x245, 0)
        .w(0x22E, 1)
        .w(0x245, 1);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 2, 2), [0, 255, 255, 255]);
    assert_eq!(pixel(&mem, 40, 2), [0; 4], "outside the emitted triangle");
    assert_eq!(pica.stats.triangles_in, 1);
}

#[test]
fn fragment_lighting_and_fog_through_registers() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(2);
    let mut c = Cmd::default();
    setup(&mut c);
    // Two more pass-through outputs: o3 = quaternion, o4 = view, both
    // from fixed attributes 3 and 4.
    c.w(0x2CB, 0);
    c.multi(
        0x2CC,
        &[
            mov(0, 0, 0),
            mov(1, 1, 0),
            mov(2, 2, 0),
            mov(3, 3, 0),
            mov(4, 4, 0),
            END,
        ],
        false,
    );
    c.w(0x2BD, 0b1_1111)
        .w(0x4F, 5)
        .w(0x53, 0x0706_0504)
        .w(0x54, 0x1F14_1312);
    c.w(0x2BB, 0x43210).w(0x242, 4);
    let vs = quad(-0.5, [0.0; 4]);
    vertex_arrays(&mut c, &mut mem, &vs);
    c.w(0x202, 4 << 28 | 0b11 << 19);
    c.w(0x232, 3);
    for w in pack_f24x4([0.0, 0.0, 0.0, 1.0])
        .into_iter()
        .chain(pack_f24x4([0.0, 0.0, 1.0, 0.0]))
    {
        c.w(0x233, w);
    }
    // One directional light along +Z: diffuse 0x80 grey, ambient
    // (global) red 0x10; D0 LUT = 0.5 everywhere, specular0 white.
    c.w(0x8F, 1).w(0x1C6, 0).w(0x1C2, 0).w(0x1D9, 0);
    c.w(0x1C3, 0)
        .w(0x1C4, 0xFF << 8 | 0xFF << 24 | 0b111_1010 << 16);
    c.w(0x142, 0x80 << 20 | 0x80 << 10 | 0x80)
        .w(0x140, 0xFF << 20 | 0xFF << 10 | 0xFF);
    c.w(0x144, 0)
        .w(0x145, 0x3C00)
        .w(0x149, 1)
        .w(0x1C0, 0x10 << 20);
    c.w(0x1D0, 0).w(0x1D1, 0).w(0x1D2, 0);
    c.w(0x1C5, 0); // D0 from index 0
    let half = 2048u32; // 0.5 in fixed 0.12, difference 0
    c.multi(0x1C8, &[half; 128], false);
    c.multi(0x1C8, &[half; 128], false);
    // Stage 0 = fragment primary + fragment secondary (add).
    c.w(0xC0, 1 | 2 << 4 | 1 << 16).w(0xC2, 2);
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    // Primary = 0x10 + 0x80 (red), 0x80 (green, blue); secondary = 0.5.
    let p = pixel(&mem, 20, 20);
    let want = [0x90 + 128, 0x80 + 128, 0x80 + 128];
    for k in 0..3 {
        assert!((p[k] as i32 - want[k].min(255)).abs() <= 2, "{p:?}");
    }
    // Fog LUT (all entries 0 -> full fog colour) through the FIFO.
    let mut c = Cmd::default();
    c.w(0x8F, 0).w(0xC0, 0).w(0xC2, 0);
    c.w(0xE0, 5).w(0xE1, 0x0030_2010).w(0xE6, 0);
    c.multi(0xE8, &[0; 128], false);
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(&pixel(&mem, 20, 20)[..3], &[0x10, 0x20, 0x30]);
}

#[test]
fn render_transfer_and_scan_out() {
    // A 240x400 target (the top screen, stored rotated) drawn with a
    // corner triangle, transferred to a linear framebuffer, scanned out.
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(4);
    let (w, h) = (240u32, 400u32);
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x11E, w | (h - 1) << 12 | 1 << 24)
        .w(0x6E, w | (h - 1) << 12 | 1 << 24);
    let f24 = |v: f32| pack_f24x4([v, 0.0, 0.0, 0.0])[2] & 0xFF_FFFF;
    c.w(0x41, f24(w as f32 / 2.0)).w(0x43, f24(h as f32 / 2.0));
    let col = [1.0, 0.0, 0.0, 1.0];
    // Window x 0..24, y 0..40 (the GL bottom-left corner).
    let vs = [
        vert(-1.0, -1.0, -0.5, col),
        vert(-0.8, -1.0, -0.5, col),
        vert(-1.0, -0.8, -0.5, col),
    ];
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, 3);
    run(&mut pica, &mut mem, &mut c);
    let fb = FCRAM_BASE + 0x40_0000;
    pica.display_transfer(&mut mem, COLOR, fb, w | h << 16, w | h << 16, 1 << 12);
    // Top screen: RGB8 at fb, stride 240 * 3.
    pica.write_hw(&mut mem, 0x468, fb);
    pica.write_hw(&mut mem, 0x470, 1);
    pica.write_hw(&mut mem, 0x490, 240 * 3);
    let s = pica.screens(&mem);
    // The same through the GSP-style setter.
    let mut p2 = Pica::with_threads(1);
    p2.set_lcd_framebuffer(0, fb, fb, 240 * 3, 1, 0);
    assert_eq!(p2.screens(&mem).top, s.top);
    // Stored row r (top-first memory order) = screen column r; GL y 0
    // is the last stored row -> the right edge of the screen; GL x 0
    // is the first pixel of a row -> the screen bottom.
    assert_eq!(s.top[239 * 400 + 399], 0xFF00_00FF, "bottom-right red");
    assert_eq!(s.top[0], 0xFF00_0000, "top-left black");
    assert_eq!(s.bottom.len(), 320 * 240);
}

#[test]
fn savestate_restores_registers_shaders_and_tables() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(1);
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x1C5, 3 << 8 | 5).w(0x1C8, 0x00AB_CDEF);
    let vs = quad(-0.5, [0.0, 0.5, 1.0, 1.0]);
    vertex_arrays(&mut c, &mut mem, &vs);
    run(&mut pica, &mut mem, &mut c);
    let mut w = aruan_snap::Writer::new();
    pica.save(&mut w);
    let bytes = w.buf;
    let mut restored = Pica::with_threads(1);
    restored.load(&mut aruan_snap::Reader::new(&bytes)).unwrap();
    assert_eq!(restored.read_reg(0x1C5), pica.read_reg(0x1C5));
    // Draw with the restored GPU: the shader + config still work.
    let mut c = Cmd::default();
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut restored, &mut mem, &mut c);
    assert_eq!(pixel(&mem, 30, 30), [0, 128, 255, 255]);
}

#[test]
fn w_buffer_depth() {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(1);
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x6D, 0); // W buffer
    c.w(0x107, 0xF00 | 1 | 1 << 4 | 1 << 12); // test always, write depth
    // Clip z = -0.5, w = 2 everywhere: -z / w = 0.25, times w = 0.5.
    let v = |x: f32, y: f32| {
        let mut a = vert(2.0 * x, 2.0 * y, -0.5, [1.0; 4]);
        a[3] = 2.0;
        a
    };
    let vs = [v(-1.0, -1.0), v(1.0, -1.0), v(1.0, 1.0)];
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, 3);
    run(&mut pica, &mut mem, &mut c);
    let d = mem.read32(DEPTH + tiled_index(50, H - 1 - 5, W, false) * 4) & 0xFF_FFFF;
    assert!((d as f32 / 16777215.0 - 0.5).abs() < 1e-4, "{d:#x}");
}

#[test]
fn pica_can_move_to_another_thread() {
    fn send<T: Send>() {}
    send::<Pica>();
    let p = Pica::with_threads(3);
    assert_eq!(p.threads(), 3);
    std::thread::spawn(move || drop(p)).join().unwrap();
}

/// The span fragment pipeline and the four-lane vertex shading give
/// exactly the bytes of the reference paths (`Pica::set_reference`) over
/// random fragment states: combiners, texturing with LOD, fog, alpha /
/// stencil / depth tests, blending and logic ops, masks, scissor, pixel
/// masks and all colour / depth formats.
#[test]
fn fast_paths_match_the_reference_pipeline() {
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for round in 0..150 {
        let mut mems = [PhysMem::new(false), PhysMem::new(false)];
        let init: Vec<u8> = (0..0x30000).map(|_| rnd() as u8).collect();
        for m in &mut mems {
            m.vram[..init.len()].copy_from_slice(&init);
        }
        let mut c = Cmd::default();
        setup(&mut c);
        c.w(0x116, rnd() % 4).w(0x117, (rnd() % 5) << 16);
        // Texture unit 0: 16x16 RGBA8 + an 8x8 level (random texels).
        c.w(0x80, 1 | 1 << 12)
            .w(0x81, rnd())
            .w(0x82, 16 | 16 << 16)
            .w(
                0x83,
                (rnd() & 6) | (rnd() % 4) << 8 | (rnd() % 4) << 12 | (rnd() & 1) << 24,
            )
            .w(0x84, (rnd() & 0x1FFF) | 1 << 16)
            .w(0x85, TEX >> 3)
            .w(0x8E, 0)
            .w(0x64, rnd() & 1);
        // Six random combiner stages.
        let src = |r: u32| [0, 1, 2, 3, 4, 13, 14, 15][(r % 8) as usize];
        for b in [0xC0u16, 0xC8, 0xD0, 0xD8, 0xF0, 0xF8] {
            let (a, bb, cc, d, e, f) = (rnd(), rnd(), rnd(), rnd(), rnd(), rnd());
            c.w(
                b,
                src(a)
                    | src(a >> 3) << 4
                    | src(a >> 6) << 8
                    | src(bb) << 16
                    | src(bb >> 3) << 20
                    | src(bb >> 6) << 24,
            )
            .w(b + 1, cc & 0x77_7FFF)
            .w(b + 2, (d % 10) | (d >> 8) % 10 << 16)
            .w(b + 3, e)
            .w(b + 4, (f & 3) | (f >> 8 & 3) << 16);
        }
        let fog = if rnd() % 3 == 0 { 5 } else { 0 };
        c.w(0xE0, fog | (rnd() & 0xFF00) | (rnd() & 1) << 16)
            .w(0xE1, rnd())
            .w(0xFD, rnd())
            .w(0xE6, 0);
        let lut: Vec<u32> = (0..128).map(|_| rnd() & 0xFF_FFFF).collect();
        c.multi(0xE8, &lut, false);
        c.w(0x100, 0xE4 << 16 | (rnd() & 1) << 8)
            .w(0x101, rnd())
            .w(0x102, rnd() & 15)
            .w(0x103, rnd())
            .w(0x104, rnd() & 0xFF71)
            .w(0x105, rnd() & 0xFFFF_FF71)
            .w(0x106, rnd() & 0x777)
            .w(0x107, rnd() & 0x1F71);
        for id in 0x112..=0x115u16 {
            c.w(id, if rnd() % 4 == 0 { 0 } else { 0xF });
        }
        c.w(0x60, (rnd() % 4) << 8)
            .w(0x65, rnd() % 4)
            .w(0x66, rnd() % 32 | (rnd() % 32) << 16)
            .w(0x67, (16 + rnd() % 48) | (16 + rnd() % 48) << 16)
            .w(0x6D, rnd() & 1);
        // Random triangles (some clipped, perspective w); texture
        // coordinates from magnified to strongly minified.
        let tscale = [1.5, 6.0, 40.0][(rnd() % 3) as usize];
        let mut f = || (rnd() % 2000) as f32 / 1000.0 - 1.0;
        let vs: Vec<[f32; 12]> = (0..30)
            .map(|_| {
                let w = 0.6 + (f() + 1.0) * 0.7;
                let mut v = vert(
                    1.3 * f() * w,
                    1.3 * f() * w,
                    (f() - 1.0) * 0.5 * w,
                    [
                        (f() + 1.0) / 2.0,
                        (f() + 1.0) / 2.0,
                        (f() + 1.0) / 2.0,
                        (f() + 1.0) / 2.0,
                    ],
                );
                v[3] = w;
                v[8] = tscale * f() * w;
                v[9] = tscale * f() * w;
                v
            })
            .collect();
        vertex_arrays(&mut c, &mut mems[0], &vs);
        vertex_arrays(&mut Cmd::default(), &mut mems[1], &vs);
        draw_arrays(&mut c, 0, 0, vs.len() as u32);
        let mut fast = Pica::with_threads(3);
        let mut reference = Pica::with_threads(3);
        reference.set_reference(true);
        let mut c2 = Cmd(c.0.clone());
        run(&mut fast, &mut mems[0], &mut c);
        run(&mut reference, &mut mems[1], &mut c2);
        let (a, b) = (&mems[0].vram[..0x20000], &mems[1].vram[..0x20000]);
        if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
            panic!("round {round}: byte {i:#x}: {} vs {}", a[i], b[i]);
        }
    }
}

// Internal resolution (`Pica::set_scale`): render targets drawn at k x k
// pixels per buffer pixel into surfaces, memory written back at the end
// of a frame (or when something reads it).

/// A quad of one colour covering NDC `x0..x1` x `y0..y1`.
fn rect(x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]) -> Vec<[f32; 12]> {
    let (a, b, c, d) = (
        vert(x0, y0, -0.5, col),
        vert(x1, y0, -0.5, col),
        vert(x1, y1, -0.5, col),
        vert(x0, y1, -0.5, col),
    );
    vec![a, b, c, a, c, d]
}

/// Two slanted triangles over a grey background.
fn edges_scene() -> Vec<[f32; 12]> {
    let mut vs = rect(-1.0, -1.0, 1.0, 1.0, [0.25, 0.25, 0.25, 1.0]);
    vs.extend([
        vert(-0.9, -0.8, -0.5, [1.0, 0.0, 0.0, 1.0]),
        vert(0.85, -0.3, -0.5, [1.0, 0.0, 0.0, 1.0]),
        vert(-0.2, 0.9, -0.5, [1.0, 0.0, 0.0, 1.0]),
        vert(-0.95, 0.45, -0.5, [0.0, 1.0, 0.0, 1.0]),
        vert(0.9, 0.95, -0.5, [0.0, 1.0, 0.0, 1.0]),
        vert(0.9, 0.6, -0.5, [0.0, 1.0, 0.0, 1.0]),
    ]);
    vs
}

/// `edges_scene` plus a sliver thinner than a pixel in places.
fn sliver_scene() -> Vec<[f32; 12]> {
    let mut vs = edges_scene();
    vs.extend([
        vert(-0.95, -0.95, -0.5, [0.0, 0.0, 1.0, 1.0]),
        vert(0.9, -0.88, -0.5, [0.0, 0.0, 1.0, 1.0]),
        vert(0.9, -0.9, -0.5, [0.0, 0.0, 1.0, 1.0]),
    ]);
    vs
}

/// The 64x64 target after `vs` drawn at scale `k` (memory written back).
fn draw_at(k: u32, vs: &[[f32; 12]]) -> (PhysMem, Pica) {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(3);
    pica.set_scale(&mut mem, k);
    let mut c = Cmd::default();
    setup(&mut c);
    vertex_arrays(&mut c, &mut mem, vs);
    draw_arrays(&mut c, 0, 0, vs.len() as u32);
    run(&mut pica, &mut mem, &mut c);
    pica.end_frame(&mut mem);
    (mem, pica)
}

/// Pixels whose 5x5 neighbourhood is one colour at native resolution
/// (no edge or corner of a shape reaches into them).
fn interior(mem: &PhysMem, x: u32, y: u32) -> bool {
    let p = pixel(mem, x, y);
    (x.saturating_sub(2)..=(x + 2).min(W - 1))
        .all(|xx| (y.saturating_sub(2)..=(y + 2).min(H - 1)).all(|yy| pixel(mem, xx, yy) == p))
}

#[test]
fn scaled_drawing_averages_down_to_the_native_picture() {
    let vs = edges_scene();
    let (native, _) = draw_at(1, &vs);
    for k in [2u32, 3, 4] {
        let (mem, pica) = draw_at(k, &vs);
        assert_eq!(pica.scale(), k);
        let mut edge = 0;
        for y in 0..H {
            for x in 0..W {
                let (a, b) = (pixel(&native, x, y), pixel(&mem, x, y));
                if interior(&native, x, y) {
                    assert_eq!(a, b, "k {k}: inside a shape at ({x}, {y})");
                } else if a != b {
                    edge += 1;
                }
            }
        }
        // Only pixels along the edges may differ (coverage at k x k
        // sample points instead of one).
        assert!(edge < 3 * 64 * 3, "k {k}: {edge} edge pixels differ");
    }
}

/// The top screen's 240x400 target drawn at scale k, transferred to a
/// linear framebuffer and scanned out.
fn top_screen_at(k: u32, vs: &[[f32; 12]]) -> (aruannex::n3ds::gpu::Screens, Pica, PhysMem) {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(4);
    pica.set_scale(&mut mem, k);
    let (w, h) = (240u32, 400u32);
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x11E, w | (h - 1) << 12 | 1 << 24)
        .w(0x6E, w | (h - 1) << 12 | 1 << 24);
    let f24 = |v: f32| pack_f24x4([v, 0.0, 0.0, 0.0])[2] & 0xFF_FFFF;
    c.w(0x41, f24(w as f32 / 2.0)).w(0x43, f24(h as f32 / 2.0));
    vertex_arrays(&mut c, &mut mem, vs);
    draw_arrays(&mut c, 0, 0, vs.len() as u32);
    run(&mut pica, &mut mem, &mut c);
    let fb = FCRAM_BASE + 0x40_0000;
    pica.display_transfer(&mut mem, COLOR, fb, w | h << 16, w | h << 16, 1 << 12);
    pica.set_lcd_framebuffer(0, fb, fb, 240 * 3, 1, 0);
    pica.end_frame(&mut mem);
    (pica.screens(&mem), pica, mem)
}

#[test]
fn scaled_frames_reach_the_lcd_at_the_scale() {
    let vs = sliver_scene();
    let (native, _, _) = top_screen_at(1, &vs);
    assert_eq!((native.scale, native.top.len()), (1, 400 * 240));
    for k in [2u32, 3] {
        let (s, pica, _) = top_screen_at(k, &vs);
        let (tw, th) = s.top_size();
        assert_eq!(
            (s.scale, tw, th, s.top.len()),
            (k, 400 * k as usize, 240 * k as usize, tw * th)
        );
        assert_eq!(s.bottom.len(), 320 * 240 * (k * k) as usize);
        assert!(
            pica.hires_stats().hi_transfers >= 1,
            "{:?}",
            pica.hires_stats()
        );
        // Box-filtered back to 400x240 it is the native picture, up to
        // edge pixels; and it is NOT the native picture enlarged: the
        // edges are drawn at the scale.
        let k = k as usize;
        let (mut differ, mut finer) = (0, 0);
        for y in 0..240 {
            for x in 0..400 {
                let mut acc = [0u32; 3];
                for dy in 0..k {
                    for dx in 0..k {
                        let p = s.top[(y * k + dy) * tw + x * k + dx];
                        for c in 0..3 {
                            acc[c] += p >> (8 * c) & 0xFF;
                            if p != native.top[y * 400 + x] {
                                finer += 1;
                            }
                        }
                    }
                }
                let n = native.top[y * 400 + x];
                let close = (0..3).all(|c| {
                    let avg = (acc[c] + (k * k) as u32 / 2) / (k * k) as u32;
                    avg.abs_diff(n >> (8 * c) & 0xFF) <= 2
                });
                differ += !close as u32;
            }
        }
        assert!(
            differ < 2000,
            "k {k}: {differ} pixels differ after averaging"
        );
        assert!(finer > 0, "k {k}: the edges must be drawn at the scale");
    }
}

/// Pass 1 draws four coloured quadrants into the 64x64 buffer at TEX;
/// pass 2 draws a quad textured with it (nearest) into COLOR. Returns
/// memory and the GPU after the frame.
fn render_to_texture(k: u32, poke: Option<(u32, u32)>) -> (PhysMem, Pica) {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(3);
    pica.set_scale(&mut mem, k);
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x11D, TEX >> 3);
    let mut vs = rect(-1.0, -1.0, 0.0, 0.0, [1.0, 0.0, 0.0, 1.0]);
    vs.extend(rect(0.0, -1.0, 1.0, 0.0, [0.0, 1.0, 0.0, 1.0]));
    vs.extend(rect(-1.0, 0.0, 0.0, 1.0, [0.0, 0.0, 1.0, 1.0]));
    vs.extend(rect(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 0.0, 1.0]));
    // A diagonal band across all of them.
    vs.extend([
        vert(-0.9, -0.95, -0.5, [1.0, 1.0, 1.0, 1.0]),
        vert(0.95, 0.6, -0.5, [1.0, 1.0, 1.0, 1.0]),
        vert(0.6, 0.95, -0.5, [1.0, 1.0, 1.0, 1.0]),
    ]);
    let full = rect(-1.0, -1.0, 1.0, 1.0, [0.0; 4]);
    let n1 = vs.len() as u32;
    vs.extend(full);
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, n1);
    run(&mut pica, &mut mem, &mut c);
    if let Some((x, y)) = poke {
        // The CPU writes a white pixel into the drawn buffer.
        pica.end_frame(&mut mem);
        let i = tiled_index(x, H - 1 - y, W, false);
        mem.slice_mut(TEX + i * 4, 4)
            .unwrap()
            .copy_from_slice(&[255; 4]);
    }
    let mut c = Cmd::default();
    c.w(0x11D, COLOR >> 3);
    c.w(0x80, 1 | 1 << 12);
    c.w(0x82, H | W << 16)
        .w(0x83, 0)
        .w(0x84, 0)
        .w(0x85, TEX >> 3)
        .w(0x8E, 0);
    c.w(0xC0, 3 | 3 << 16);
    draw_arrays(&mut c, 0, n1, 6);
    run(&mut pica, &mut mem, &mut c);
    pica.display_transfer(
        &mut mem,
        TEX,
        FCRAM_BASE + 0x40_0000,
        W | H << 16,
        W | H << 16,
        1 << 12,
    );
    pica.end_frame(&mut mem);
    (mem, pica)
}

#[test]
fn render_to_texture_at_the_scale_matches_native() {
    let (native, _) = render_to_texture(1, None);
    let fb = FCRAM_BASE + 0x40_0000;
    let lin = |m: &PhysMem| m.slice(fb, (W * H * 3) as usize).unwrap().to_vec();
    for k in [2u32, 4] {
        let (mem, pica) = render_to_texture(k, None);
        let st = pica.hires_stats();
        assert!(
            st.hi_textures >= 1,
            "k {k}: the texture came from the surface: {st:?}"
        );
        assert!(st.hi_transfers >= 1, "k {k}: {st:?}");
        let mut edge = 0;
        for y in 0..H {
            for x in 0..W {
                let (a, b) = (pixel(&native, x, y), pixel(&mem, x, y));
                if interior(&native, x, y) {
                    assert_eq!(a, b, "k {k}: textured pixel ({x}, {y})");
                } else if a != b {
                    edge += 1;
                }
            }
        }
        assert!(edge < 3 * W, "k {k}: {edge} pixels along the diagonal");
        // The transfer of the texture buffer reads the written-back
        // memory: the same, up to the diagonal's edge pixels.
        let (a, b) = (lin(&native), lin(&mem));
        let px_diff = a.chunks(3).zip(b.chunks(3)).filter(|(p, q)| p != q).count();
        assert!(px_diff < 3 * W as usize, "k {k}: {px_diff}");
    }
}

#[test]
fn cpu_writes_to_a_scaled_buffer_are_seen_by_later_draws() {
    let at = (10u32, 20u32);
    let (native, _) = render_to_texture(1, Some(at));
    assert_eq!(pixel(&native, at.0, at.1), [255; 4]);
    let (mem, pica) = render_to_texture(2, Some(at));
    assert_eq!(
        pixel(&mem, at.0, at.1),
        [255; 4],
        "the CPU's pixel was copied up"
    );
    assert!(
        pica.hires_stats().reseeded_px >= 1,
        "{:?}",
        pica.hires_stats()
    );
    assert_eq!(pixel(&mem, at.0 + 1, at.1), pixel(&native, at.0 + 1, at.1));
}

#[test]
fn scale_one_draws_exactly_as_before() {
    // Scale 1 is the native path: switching up and back changes nothing.
    let vs = edges_scene();
    let (a, _) = draw_at(1, &vs);
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(3);
    pica.set_scale(&mut mem, 3);
    pica.set_scale(&mut mem, 1);
    let mut c = Cmd::default();
    setup(&mut c);
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, vs.len() as u32);
    run(&mut pica, &mut mem, &mut c);
    assert_eq!(a.vram[..0x20000], mem.vram[..0x20000]);
    assert_eq!(pica.hires_surfaces(), 0);
}

#[test]
fn scale_changes_live_between_lists() {
    let vs = edges_scene();
    let (native, _) = draw_at(1, &vs);
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(3);
    let mut c = Cmd::default();
    setup(&mut c);
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut pica, &mut mem, &mut c);
    // Background drawn natively; the shapes at 2x on top of it.
    pica.set_scale(&mut mem, 2);
    let mut c = Cmd::default();
    draw_arrays(&mut c, 0, 6, vs.len() as u32 - 6);
    run(&mut pica, &mut mem, &mut c);
    assert!(pica.hires_surfaces() >= 1);
    // Back to 1x: memory gets the 2x drawing averaged down first.
    pica.set_scale(&mut mem, 1);
    assert_eq!(pica.hires_surfaces(), 0);
    let mut differ = 0;
    for y in 0..H {
        for x in 0..W {
            if interior(&native, x, y) {
                assert_eq!(pixel(&mem, x, y), pixel(&native, x, y), "({x}, {y})");
            } else {
                differ += (pixel(&mem, x, y) != pixel(&native, x, y)) as u32;
            }
        }
    }
    assert!(differ < 3 * 64 * 3, "{differ}");
    assert_eq!(pica.screens(&mem).scale, 1);
}

#[test]
fn savestate_drawn_at_a_scale_loads_at_native() {
    let vs = edges_scene();
    let (mut mem, mut pica) = draw_at(2, &vs);
    let mut w = aruan_snap::Writer::new();
    pica.save(&mut w);
    let bytes = w.buf;
    let mut back = Pica::with_threads(1);
    back.load(&mut aruan_snap::Reader::new(&bytes)).unwrap();
    assert_eq!(back.scale(), 1, "the scale is a host setting, not state");
    // The memory written back at the end of the frame is the picture.
    let (native, _) = draw_at(1, &vs);
    for y in 0..H {
        for x in 0..W {
            if interior(&native, x, y) {
                assert_eq!(pixel(&mem, x, y), pixel(&native, x, y));
            }
        }
    }
    // Loading at a scale drops the surfaces: they are drawn anew from
    // memory.
    pica.load(&mut aruan_snap::Reader::new(&bytes)).unwrap();
    assert_eq!(pica.hires_surfaces(), 0);
    let mut c = Cmd::default();
    setup(&mut c);
    vertex_arrays(&mut c, &mut mem, &vs);
    draw_arrays(&mut c, 0, 6, 3);
    run(&mut pica, &mut mem, &mut c);
    pica.end_frame(&mut mem);
    assert!(pica.hires_surfaces() >= 1);
}

#[test]
fn fills_of_a_scaled_buffer_reach_its_surface() {
    // Drawn at 2x, then cleared by a memory fill, then a triangle: the
    // clear must hold everywhere the triangle is not (no old drawing
    // comes back from the surface).
    let vs = edges_scene();
    let (mut mem, mut pica) = draw_at(2, &vs);
    pica.memory_fill(&mut mem, COLOR, COLOR + W * H * 4, 0x1122_3344, 2 << 8);
    assert!(pica.hires_stats().hi_fills >= 1, "{:?}", pica.hires_stats());
    let mut c = Cmd::default();
    draw_arrays(&mut c, 0, 6, 3);
    run(&mut pica, &mut mem, &mut c);
    pica.end_frame(&mut mem);
    let fill = ColorFmt::Rgba8.decode(&0x1122_3344u32.to_le_bytes());
    let (red, _) = draw_at(1, &vs[..9]);
    for y in 0..H {
        for x in 0..W {
            if interior(&red, x, y) && pixel(&red, x, y) != [255, 0, 0, 255] {
                assert_eq!(pixel(&mem, x, y), fill, "({x}, {y})");
            }
        }
    }
    assert_eq!(pixel(&mem, 20, 30), [255, 0, 0, 255]);
}
