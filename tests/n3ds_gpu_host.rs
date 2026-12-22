//! The host-GPU renderer against the software one: the same command
//! lists drawn by both, pictures compared with a per-pixel tolerance.
//! Every test skips (passes) when the machine has no hardware adapter.

use aruannex::n3ds::gpu::fb::{ColorFmt, tiled_index};
use aruannex::n3ds::gpu::num::pack_f24x4;
use aruannex::n3ds::gpu::{Pica, Renderer};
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

/// A Pica drawing on the GPU at scale `k`, or None (no adapter: the
/// test is skipped).
fn gpu_pica(mem: &mut PhysMem, k: u32) -> Option<Pica> {
    let mut p = Pica::with_threads(3);
    // Pictures compared with the software renderer: every draw waits for
    // its pipeline.
    aruannex::n3ds::gpu::host::set_pipe_budget(None);
    if let Err(e) = p.set_renderer(mem, Renderer::Gpu) {
        eprintln!("skipped: {e}");
        return None;
    }
    // Geometry on the GPU from the first draw (its kernels are made in
    // the background; until then the CPU runs it).
    assert!(
        aruannex::n3ds::gpu::host::wait_geometry(std::time::Duration::from_secs(120)),
        "geometry kernels"
    );
    p.set_scale(mem, k);
    Some(p)
}

/// Runs `scene` on a software Pica and a GPU one (both at scale `k`,
/// memory written back at the end). None without an adapter.
fn both(
    k: u32,
    init: &dyn Fn(&mut PhysMem),
    scene: &dyn Fn(&mut Pica, &mut PhysMem),
) -> Option<(PhysMem, PhysMem, Pica)> {
    let mut gm = PhysMem::new(false);
    init(&mut gm);
    let mut g = gpu_pica(&mut gm, k)?;
    let mut sm = PhysMem::new(false);
    init(&mut sm);
    let mut s = Pica::with_threads(3);
    s.set_scale(&mut sm, k);
    scene(&mut s, &mut sm);
    s.resolve_range(&mut sm, 0, u32::MAX);
    scene(&mut g, &mut gm);
    g.resolve_range(&mut gm, 0, u32::MAX);
    assert_eq!(g.renderer(), Renderer::Gpu, "the GPU renderer kept running");
    Some((sm, gm, g))
}

/// Differences of two pictures: (mean absolute channel difference,
/// pixels whose largest channel difference exceeds `tol`).
fn compare(a: &[[u8; 4]], b: &[[u8; 4]], tol: u8) -> (f64, usize) {
    let mut sum = 0u64;
    let mut over = 0;
    for (p, q) in a.iter().zip(b) {
        let mut m = 0;
        for c in 0..4 {
            let d = p[c].abs_diff(q[c]);
            sum += d as u64;
            m = m.max(d);
        }
        over += (m > tol) as usize;
    }
    (sum as f64 / (a.len() * 4).max(1) as f64, over)
}

/// The tiled `w` x `h` buffer at `addr` decoded (memory order).
fn picture(mem: &PhysMem, addr: u32, w: u32, h: u32, fmt: ColorFmt) -> Vec<[u8; 4]> {
    let b = fmt.bytes() as u32;
    (0..h)
        .flat_map(|row| (0..w).map(move |x| (x, row)))
        .map(|(x, row)| {
            let i = tiled_index(x, row, w, false);
            fmt.decode(mem.slice(addr + i * b, b as usize).unwrap())
        })
        .collect()
}

/// The tolerance every comparison uses: channel differences up to 8
/// are rounding (blending in float, log2 / division on another ALU);
/// at most 2% of the pixels may differ more (edge pixels: the GPU's own
/// tie rules on exactly-centred edges), mean difference below 1.5.
fn assert_close(what: &str, a: &[[u8; 4]], b: &[[u8; 4]]) {
    let (mean, over) = compare(a, b, 8);
    let limit = a.len() / 50;
    assert!(
        over <= limit && mean < 1.5,
        "{what}: {over} pixels differ by more than 8 (limit {limit}), mean {mean:.3}"
    );
}

#[test]
fn flat_and_textured_quads_match() {
    let init = |m: &mut PhysMem| {
        for t in 0..8u32 {
            for s in 0..8u32 {
                let i = tiled_index(s, 7 - t, 8, false);
                let mut b = [0u8; 4];
                ColorFmt::Rgba8.encode([(s * 32) as u8, (t * 32) as u8, 0, 255], &mut b);
                m.slice_mut(TEX + i * 4, 4).unwrap().copy_from_slice(&b);
            }
        }
    };
    let scene = |p: &mut Pica, m: &mut PhysMem| {
        let mut c = Cmd::default();
        setup(&mut c);
        c.w(0x80, 1 | 1 << 12);
        c.w(0x82, 8 | 8 << 16)
            .w(0x83, 0)
            .w(0x84, 0)
            .w(0x85, TEX >> 3)
            .w(0x8E, 0);
        c.w(0xC0, 3 | 3 << 16);
        let mut vs = rect(-1.0, -1.0, 1.0, 1.0, [0.0; 4]);
        vs.extend([
            vert(-0.9, -0.8, -0.5, [1.0, 0.0, 0.0, 1.0]),
            vert(0.85, -0.3, -0.5, [0.0, 1.0, 0.0, 1.0]),
            vert(-0.2, 0.9, -0.5, [0.0, 0.0, 1.0, 1.0]),
        ]);
        vertex_arrays(&mut c, m, &vs);
        draw_arrays(&mut c, 0, 0, 6);
        run(p, m, &mut c);
        let mut c = Cmd::default();
        c.w(0x80, 0).w(0xC0, 0);
        draw_arrays(&mut c, 0, 6, 3);
        run(p, m, &mut c);
    };
    let Some((s, g, _)) = both(1, &init, &scene) else {
        return;
    };
    let (a, b) = (
        picture(&s, COLOR, W, H, ColorFmt::Rgba8),
        picture(&g, COLOR, W, H, ColorFmt::Rgba8),
    );
    let (mean, over) = compare(&a, &b, 0);
    eprintln!("flat/textured: mean {mean:.4}, {over} pixels differ");
    assert_close("flat and textured", &a, &b);
}

fn rect(x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]) -> Vec<[f32; 12]> {
    let (a, b, c, d) = (
        vert(x0, y0, -0.5, col),
        vert(x1, y0, -0.5, col),
        vert(x1, y1, -0.5, col),
        vert(x0, y1, -0.5, col),
    );
    vec![a, b, c, a, c, d]
}

/// Random draw states (texture filtering / LOD / wrap, six random
/// combiner stages, fog, blending or logic ops, alpha / stencil / depth
/// tests, write masks, colour formats, scissor, W-buffer) over random
/// buffers, as in `n3ds_gpu.rs` `fast_paths_match_the_reference_pipeline`.
#[test]
fn random_states_match_the_software_renderer() {
    let mut seed = 0x2468_ACE1u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut worst = (0.0f64, 0usize);
    for round in 0..80 {
        let init_bytes: Vec<u8> = (0..0x30000).map(|_| rnd() as u8).collect();
        let mut c = Cmd::default();
        setup(&mut c);
        let cfmt_reg = rnd() % 5;
        c.w(0x116, rnd() % 4).w(0x117, cfmt_reg << 16);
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
        // Out of scope (host GPU limitations): logic ops
        // that read the destination (drawn as copy) and blending into
        // targets below 8 bits per channel (blended at 8 bits, quantized
        // when written back).
        let reg = |c: &Cmd, id: u32| {
            c.0.chunks(2)
                .filter(|w| w[1] & 0x3FF == id)
                .last()
                .map_or(0, |w| w[0])
        };
        let mut cfmt_reg = cfmt_reg;
        let blend_on = reg(&c, 0x100) >> 8 & 1 != 0;
        if blend_on && cfmt_reg >= 2 {
            cfmt_reg = 0;
        }
        let logic = reg(&c, 0x102) & 15;
        let cread = reg(&c, 0x112) & 15 != 0;
        let logic = if !blend_on && cread && !matches!(logic, 0 | 3 | 4 | 5 | 6 | 7) {
            3
        } else {
            logic
        };
        c.w(0x117, cfmt_reg << 16).w(0x102, logic);
        if let Ok(off) = std::env::var("GPU_OFF") {
            for o in off.split(',') {
                match o {
                    "stencil" => {
                        c.w(0x105, 0);
                    }
                    "mask" => {
                        c.w(0x107, reg(&c, 0x107) | 0xF00);
                    }
                    "depth" => {
                        c.w(0x107, reg(&c, 0x107) & !0x1071);
                    }
                    "fog" => {
                        c.w(0xE0, reg(&c, 0xE0) & !7);
                    }
                    "tex" => {
                        c.w(0x80, 0);
                    }
                    "scissor" => {
                        c.w(0x65, 0);
                    }
                    "atest" => {
                        c.w(0x104, 0);
                    }
                    "blend" => {
                        c.w(0x100, 0xE4 << 16);
                    }
                    _ => {}
                }
            }
        }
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
        if std::env::var("GPU_ROUND").is_ok_and(|r| r.parse::<u32>() != Ok(round)) {
            continue;
        }
        let init = |m: &mut PhysMem| {
            m.vram[..init_bytes.len()].copy_from_slice(&init_bytes);
        };
        let scene = |p: &mut Pica, m: &mut PhysMem| {
            let mut c2 = Cmd(c.0.clone());
            vertex_arrays(&mut c2, m, &vs);
            draw_arrays(&mut c2, 0, 0, vs.len() as u32);
            run(p, m, &mut c2);
        };
        let Some((s, g, _)) = both(1, &init, &scene) else {
            return;
        };
        let fmt = match cfmt_reg {
            0 => ColorFmt::Rgba8,
            1 => ColorFmt::Rgb8,
            2 => ColorFmt::Rgb5a1,
            3 => ColorFmt::Rgb565,
            _ => ColorFmt::Rgba4,
        };
        let (a, b) = (picture(&s, COLOR, W, H, fmt), picture(&g, COLOR, W, H, fmt));
        let r = compare(&a, &b, 8);
        if r.1 > worst.1 {
            worst = r;
        }
        if std::env::var_os("GPU_SURVEY").is_some() {
            let reg = |id: u32| {
                c.0.chunks(2)
                    .filter(|w| w[1] & 0x3FF == id)
                    .last()
                    .map_or(0, |w| w[0])
            };
            eprintln!(
                "round {round} {fmt:?} dfmt {} blend {:x} logic {} cread {:x} depth {:x} stencil {:x}: mean {:.3} over {}",
                reg(0x116),
                reg(0x101),
                reg(0x102) & 15,
                reg(0x112),
                reg(0x107),
                reg(0x105),
                r.0,
                r.1
            );
            continue;
        }
        assert_close(&format!("round {round} ({fmt:?})"), &a, &b);
        // Depth / stencil: the GPU evaluates the depth plane per pixel
        // where the software steps it along the row, so 24-bit depths
        // may differ in the last bits; stencil values must agree.
        let dfmt = aruannex::n3ds::gpu::fb::DepthFmt::from_reg(reg(&c, 0x116));
        let n = (W * H) as usize;
        let bpp = dfmt.bytes();
        let d = |m: &PhysMem| m.slice(DEPTH, n * bpp).unwrap().to_vec();
        let (da, db) = (d(&s), d(&g));
        let mut bad = 0;
        for i in 0..n {
            let (x, y) = (dfmt.read(&da[i * bpp..]), dfmt.read(&db[i * bpp..]));
            if x.0.abs_diff(y.0) > 64 || x.1 != y.1 {
                bad += 1;
            }
        }
        assert!(
            bad <= n / 50,
            "round {round}: {bad} depth / stencil pixels differ ({dfmt:?})"
        );
    }
    eprintln!(
        "worst round: mean {:.3}, {} pixels over tolerance",
        worst.0, worst.1
    );
}

/// Random fragment lighting (every light register, all 24 LUTs, input
/// selectors / abs / scales, bump and shadow from texture 0, Fresnel,
/// spot / distance attenuation) and random procedural textures.
#[test]
fn random_lighting_and_procedural_textures_match() {
    let mut seed = 0x1357_9BDFu32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for round in 0..40 {
        let init_bytes: Vec<u8> = (0..0x30000).map(|_| rnd() as u8).collect();
        let mut c = Cmd::default();
        setup(&mut c);
        // o3 = v1 (quaternion), o4 = v2 (view): varying over the triangles.
        c.w(0x2CB, 0);
        c.multi(
            0x2CC,
            &[
                mov(0, 0, 0),
                mov(1, 1, 0),
                mov(2, 2, 0),
                mov(3, 1, 0),
                mov(4, 2, 0),
                END,
            ],
            false,
        );
        c.w(0x2BD, 0b1_1111)
            .w(0x4F, 5)
            .w(0x53, 0x0706_0504)
            .w(0x54, 0x1F14_1312);
        c.w(0x2BB, 0x210).w(0x242, 2);
        c.w(0x80, 1 | 1 << 10 | (rnd() % 3) << 8 | 1 << 12)
            .w(0x82, 16 | 16 << 16)
            .w(0x83, (rnd() & 6) | (rnd() % 4) << 8 | (rnd() % 4) << 12)
            .w(0x84, 0)
            .w(0x85, TEX >> 3)
            .w(0x8E, 0);
        // Lighting.
        c.w(0x8F, 1).w(0x1C6, 0);
        let n = rnd() % 8;
        c.w(0x1C2, n).w(0x1D9, rnd() & 0x7777_7777);
        c.w(0x1C3, rnd() & 0x7FCF_00FF | 0b11 << 22 & 0);
        c.w(0x1C4, rnd()).w(0x1C0, rnd() & 0x0FF3_FCFF);
        c.w(0x1D0, rnd())
            .w(0x1D1, rnd() & 0x0777_7777)
            .w(0x1D2, rnd() & 0x0777_7777);
        for id in 0..8u16 {
            let b = 0x140 + id * 0x10;
            for k in 0..4 {
                c.w(b + k, rnd() & 0x0FF3_FCFF);
            }
            // Positions / spot directions within a few units (f16 / s1.11).
            let f16 = |v: f32| {
                let bits = v.to_bits();
                let e = ((bits >> 23 & 0xFF) as i32 - 127 + 15).clamp(0, 31) as u32;
                (bits >> 16 & 0x8000) | e << 10 | (bits >> 13 & 0x3FF)
            };
            let mut f = || (rnd() % 2000) as f32 / 500.0 - 2.0;
            c.w(b + 4, f16(f()) | f16(f()) << 16).w(b + 5, f16(f()));
            c.w(b + 6, rnd() & 0x1FFF_1FFF).w(b + 7, rnd() & 0x1FFF);
            // Distance attenuation bias / scale: finite (exponent's top bit
            // clear; NaN orders differently on the GPU).
            c.w(b + 9, rnd() & 15)
                .w(b + 0xA, rnd() & 0xB_FFFF)
                .w(b + 0xB, rnd() & 0xB_FFFF);
        }
        for t in 0..24u32 {
            c.w(0x1C5, t << 8);
            let lut: Vec<u32> = (0..256).map(|_| rnd() & 0xFF_FFFF).collect();
            c.multi(0x1C8, &lut, false);
        }
        // Procedural texture: random parameters and tables.
        // Noise frequencies / phases of the size games use (below 16):
        // with extreme ones the noise turns chaotic and fused multiply-adds
        // on the GPU flip the repeat / shift decisions.
        let h16 = |v: f32| {
            let bits = v.to_bits();
            let e = ((bits >> 23 & 0xFF) as i32 - 127 + 15).clamp(0, 31) as u32;
            (bits >> 16 & 0x8000) | e << 10 | (bits >> 13 & 0x3FF)
        };
        let mut small = |m: f32| h16((rnd() % 1000) as f32 / 1000.0 * m);
        let (p0, p1, f0, f1) = (small(4.0), small(4.0), small(16.0), small(16.0));
        c.w(0xA8, rnd() & 0xF_FFFF)
            .w(0xA9, rnd() & 0xFFFF | p0 << 16)
            .w(0xAA, rnd() & 0xFFFF | p1 << 16)
            .w(0xAB, f0 | f1 << 16)
            .w(0xAC, rnd() & 0x7F_FFFF | 0x60 << 11)
            .w(0xAD, rnd() & 0x7F);
        for (table, len) in [(0u32, 128), (2, 128), (3, 128), (4, 256), (5, 256)] {
            c.w(0xAF, table << 8);
            let lut: Vec<u32> = (0..len).map(|_| rnd()).collect();
            for chunk in lut.chunks(8) {
                c.multi(0xB0, chunk, false);
            }
        }
        // Combiners: light primary + secondary, then procedural texture.
        c.w(0xC0, 1 | 2 << 4 | 1 << 16 | 2 << 20)
            .w(0xC1, 0)
            .w(0xC2, 2 | 2 << 16)
            .w(0xC4, 0);
        let mode = rnd() % 3;
        c.w(0xC8, 15 | 6 << 4 | 15 << 16 | 6 << 20)
            .w(0xC9, 0)
            .w(0xCA, if mode == 0 { 0 } else { 1 | 1 << 16 });
        let reg = |c: &Cmd, id: u32| {
            c.0.chunks(2)
                .filter(|w| w[1] & 0x3FF == id)
                .last()
                .map_or(0, |w| w[0])
        };
        let off = std::env::var("GPU_OFF").unwrap_or_default();
        if off.contains("noise") {
            c.w(0xA8, reg(&c, 0xA8) & !0x8000);
        }
        if off.contains("proc") {
            c.w(0xC8, 15 | 15 << 16).w(0xCA, 0);
        }
        if off.contains("light") {
            c.w(0x8F, 0).w(0xC0, 6 | 6 << 16).w(0xC2, 0);
        }
        let mut f = || (rnd() % 2000) as f32 / 1000.0 - 1.0;
        let vs: Vec<[f32; 12]> = (0..24)
            .map(|_| {
                let mut v = vert(1.2 * f(), 1.2 * f(), -0.5, [f(), f(), f(), f()]);
                v[8] = 2.0 * f();
                v[9] = 2.0 * f();
                v[10] = 2.0 * f();
                v
            })
            .collect();
        let init = |m: &mut PhysMem| m.vram[..init_bytes.len()].copy_from_slice(&init_bytes);
        let scene = |p: &mut Pica, m: &mut PhysMem| {
            let mut c2 = Cmd(c.0.clone());
            vertex_arrays(&mut c2, m, &vs);
            draw_arrays(&mut c2, 0, 0, vs.len() as u32);
            run(p, m, &mut c2);
        };
        let Some((s, g, _)) = both(1, &init, &scene) else {
            return;
        };
        let (a, b) = (
            picture(&s, COLOR, W, H, ColorFmt::Rgba8),
            picture(&g, COLOR, W, H, ColorFmt::Rgba8),
        );
        if std::env::var_os("GPU_SURVEY").is_some() {
            let r = compare(&a, &b, 8);
            eprintln!("light round {round}: mean {:.3} over {}", r.0, r.1);
            continue;
        }
        // Procedural noise is a chaotic function of its inputs: the GPU's
        // fused multiply-adds move a few repeat / shift boundaries by a
        // pixel, so up to 5% of the pixels may differ here.
        let (mean, over) = compare(&a, &b, 8);
        assert!(
            over <= a.len() / 20 && mean < 1.5,
            "lighting round {round}: {over} pixels, mean {mean:.3}"
        );
    }
}

/// Draws four colour blocks + a diagonal into a texture buffer (TEX),
/// optionally lets the CPU write a white pixel into it, draws a quad
/// textured with it into the colour buffer and transfers TEX to a linear
/// RGB8 buffer (the render-to-texture / transfer paths).
fn rtt_scene(p: &mut Pica, mem: &mut PhysMem, poke: Option<(u32, u32)>) {
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x11D, TEX >> 3);
    let mut vs = rect(-1.0, -1.0, 0.0, 0.0, [1.0, 0.0, 0.0, 1.0]);
    vs.extend(rect(0.0, -1.0, 1.0, 0.0, [0.0, 1.0, 0.0, 1.0]));
    vs.extend(rect(-1.0, 0.0, 0.0, 1.0, [0.0, 0.0, 1.0, 1.0]));
    vs.extend(rect(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 0.0, 1.0]));
    vs.extend([
        vert(-0.9, -0.95, -0.5, [1.0, 1.0, 1.0, 1.0]),
        vert(0.95, 0.6, -0.5, [1.0, 1.0, 1.0, 1.0]),
        vert(0.6, 0.95, -0.5, [1.0, 1.0, 1.0, 1.0]),
    ]);
    let n1 = vs.len() as u32;
    vs.extend(rect(-1.0, -1.0, 1.0, 1.0, [0.0; 4]));
    vertex_arrays(&mut c, mem, &vs);
    draw_arrays(&mut c, 0, 0, n1);
    run(p, mem, &mut c);
    if let Some((x, y)) = poke {
        p.end_frame(mem);
        p.resolve_range(mem, 0, u32::MAX);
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
    run(p, mem, &mut c);
    p.display_transfer(
        mem,
        TEX,
        FCRAM_BASE + 0x40_0000,
        W | H << 16,
        W | H << 16,
        1 << 12,
    );
    p.end_frame(mem);
}

fn linear(m: &PhysMem) -> Vec<[u8; 4]> {
    let b = m
        .slice(FCRAM_BASE + 0x40_0000, (W * H * 3) as usize)
        .unwrap();
    b.chunks(3).map(|p| ColorFmt::Rgb8.decode(p)).collect()
}

#[test]
fn render_to_texture_and_transfers_stay_on_the_gpu() {
    for k in [1u32, 2, 4] {
        let Some((s, g, p)) = both(k, &|_| {}, &|p, m| rtt_scene(p, m, None)) else {
            return;
        };
        let st = p.host_stats().unwrap();
        assert!(
            st.surface_textures >= 1,
            "k {k}: the texture came from the surface: {st:?}"
        );
        assert!(
            st.gpu_transfers >= 1 && st.native_transfers == 0,
            "k {k}: {st:?}"
        );
        assert_close(
            &format!("k {k} colour"),
            &picture(&s, COLOR, W, H, ColorFmt::Rgba8),
            &picture(&g, COLOR, W, H, ColorFmt::Rgba8),
        );
        assert_close(&format!("k {k} transfer"), &linear(&s), &linear(&g));
    }
}

#[test]
fn cpu_writes_after_gpu_drawing_are_seen_by_later_draws() {
    let at = (10u32, 20u32);
    for k in [1u32, 2] {
        let Some((s, g, p)) = both(k, &|_| {}, &|p, m| rtt_scene(p, m, Some(at))) else {
            return;
        };
        assert_eq!(
            pixel(&g, at.0, at.1),
            [255; 4],
            "k {k}: the CPU's pixel reached the GPU surface"
        );
        assert!(p.host_stats().unwrap().reseeds >= 1);
        assert_close(
            &format!("k {k}"),
            &picture(&s, COLOR, W, H, ColorFmt::Rgba8),
            &picture(&g, COLOR, W, H, ColorFmt::Rgba8),
        );
    }
}

/// A 240x400 target drawn, transferred to a linear RGB8 framebuffer and
/// scanned out by the LCD: the screens at the scale, from the GPU.
fn lcd_scene(p: &mut Pica, mem: &mut PhysMem) {
    let (w, h) = (240u32, 400u32);
    let mut c = Cmd::default();
    setup(&mut c);
    c.w(0x11E, w | (h - 1) << 12 | 1 << 24)
        .w(0x6E, w | (h - 1) << 12 | 1 << 24);
    let f24 = |v: f32| pack_f24x4([v, 0.0, 0.0, 0.0])[2] & 0xFF_FFFF;
    c.w(0x41, f24(w as f32 / 2.0)).w(0x43, f24(h as f32 / 2.0));
    let mut vs = rect(-1.0, -1.0, 1.0, 1.0, [0.1, 0.2, 0.3, 1.0]);
    vs.extend([
        vert(-1.0, -1.0, -0.5, [1.0, 0.0, 0.0, 1.0]),
        vert(-0.2, -1.0, -0.5, [0.0, 1.0, 0.0, 1.0]),
        vert(-1.0, 0.7, -0.5, [0.0, 0.0, 1.0, 1.0]),
    ]);
    vertex_arrays(&mut c, mem, &vs);
    draw_arrays(&mut c, 0, 0, vs.len() as u32);
    run(p, mem, &mut c);
    let fb = FCRAM_BASE + 0x40_0000;
    p.display_transfer(mem, COLOR, fb, w | h << 16, w | h << 16, 1 << 12);
    p.set_lcd_framebuffer(0, fb, fb, 240 * 3, 1, 0);
    p.end_frame(mem);
}

#[test]
fn screens_at_the_scale_match_the_software_surfaces() {
    for k in [1u32, 3] {
        let mut sm = PhysMem::new(false);
        let mut s = Pica::with_threads(3);
        s.set_scale(&mut sm, k);
        lcd_scene(&mut s, &mut sm);
        let mut gm = PhysMem::new(false);
        let Some(mut g) = gpu_pica(&mut gm, k) else {
            return;
        };
        lcd_scene(&mut g, &mut gm);
        let (a, b) = (s.screens(&sm), g.screens(&gm));
        assert_eq!((b.scale, b.top.len()), (k, 400 * 240 * (k * k) as usize));
        let px = |v: &[u32]| v.iter().map(|c| c.to_le_bytes()).collect::<Vec<_>>();
        assert_close(&format!("k {k} top screen"), &px(&a.top), &px(&b.top));
        assert_eq!(g.host_stats().unwrap().native_transfers, 0);
        // Memory holds the native picture after the frame (savestates).
        g.resolve_range(&mut gm, 0, u32::MAX);
        s.resolve_range(&mut sm, 0, u32::MAX);
        let fb = FCRAM_BASE + 0x40_0000;
        let lin = |m: &PhysMem| {
            m.slice(fb, 240 * 400 * 3)
                .unwrap()
                .chunks(3)
                .map(|p| ColorFmt::Rgb8.decode(p))
                .collect::<Vec<_>>()
        };
        assert_close(
            &format!("k {k} framebuffer in memory"),
            &lin(&sm),
            &lin(&gm),
        );
    }
}

#[test]
fn scale_and_renderer_changes_keep_the_picture() {
    let mut m = PhysMem::new(false);
    let Some(mut p) = gpu_pica(&mut m, 1) else {
        return;
    };
    lcd_scene(&mut p, &mut m);
    let one = p.screens(&m);
    p.set_scale(&mut m, 2);
    // The new scale starts from memory's (native) picture.
    let two = p.screens(&m);
    assert_eq!(two.scale, 2);
    assert_eq!(two.top[0], one.top[0]);
    lcd_scene(&mut p, &mut m);
    // Back to software: memory has the GPU's picture.
    p.set_renderer(&mut m, Renderer::Software).unwrap();
    assert_eq!(p.renderer(), Renderer::Software);
    assert_eq!(p.scale(), 2, "the scale carries over");
    let sw = p.screens(&m);
    assert_eq!(sw.top.len(), two.top.len());
    let px = |v: &[u32]| v.iter().map(|c| c.to_le_bytes()).collect::<Vec<_>>();
    assert_close("after the switch", &px(&two.top), &px(&sw.top));
}

#[test]
fn fills_of_gpu_surfaces_reach_them() {
    for k in [1u32, 2] {
        let scene = |p: &mut Pica, m: &mut PhysMem| {
            let mut c = Cmd::default();
            setup(&mut c);
            let vs = rect(-1.0, -1.0, 0.5, 0.5, [1.0, 0.5, 0.0, 1.0]);
            vertex_arrays(&mut c, m, &vs);
            draw_arrays(&mut c, 0, 0, 6);
            run(p, m, &mut c);
            // Clear the whole colour buffer, then draw again.
            p.memory_fill(m, COLOR, COLOR + W * H * 4, 0x1122_3344, 2 << 8);
            let mut c = Cmd::default();
            let vs2 = rect(0.0, 0.0, 1.0, 1.0, [0.0, 0.0, 1.0, 1.0]);
            vertex_arrays(&mut c, m, &vs2);
            draw_arrays(&mut c, 0, 0, 6);
            run(p, m, &mut c);
        };
        let Some((s, g, _)) = both(k, &|_| {}, &scene) else {
            return;
        };
        assert_eq!(pixel(&g, 5, 5), [0x11, 0x22, 0x33, 0x44], "k {k}: the fill");
        assert_close(
            &format!("k {k}"),
            &picture(&s, COLOR, W, H, ColorFmt::Rgba8),
            &picture(&g, COLOR, W, H, ColorFmt::Rgba8),
        );
    }
}

/// Screens read back ahead (`prefetch_screens`, as `N3ds::run_frame`
/// does) are the screens; a prefetch overtaken by more drawing is not
/// used.
#[test]
fn prefetched_screens_are_used_only_while_current() {
    let mut m = PhysMem::new(false);
    let Some(mut p) = gpu_pica(&mut m, 2) else {
        return;
    };
    lcd_scene(&mut p, &mut m);
    let direct = p.screens(&m);
    p.prefetch_screens(&m);
    let pre = p.screens(&m);
    assert!(pre.top == direct.top && pre.bottom == direct.bottom);
    assert!(p.host_stats().unwrap().screen_reads >= 2);
    // The publisher owns this snapshot while the GPU renders more frames.
    p.prefetch_screens(&m);
    let held = p.take_prefetched_screens().unwrap();
    assert!(p.take_prefetched_screens().is_none());
    p.prefetch_screens(&m);
    drop(p.take_prefetched_screens().unwrap());
    // Prefetch, then draw a white frame: the screens show the new one.
    p.prefetch_screens(&m);
    let mut c = Cmd::default();
    setup(&mut c);
    let (w, h) = (240u32, 400u32);
    c.w(0x11E, w | (h - 1) << 12 | 1 << 24)
        .w(0x6E, w | (h - 1) << 12 | 1 << 24);
    let f24 = |v: f32| pack_f24x4([v, 0.0, 0.0, 0.0])[2] & 0xFF_FFFF;
    c.w(0x41, f24(w as f32 / 2.0)).w(0x43, f24(h as f32 / 2.0));
    let vs = rect(-1.0, -1.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
    vertex_arrays(&mut c, &mut m, &vs);
    draw_arrays(&mut c, 0, 0, 6);
    run(&mut p, &mut m, &mut c);
    let fb = FCRAM_BASE + 0x40_0000;
    p.display_transfer(&mut m, COLOR, fb, w | h << 16, w | h << 16, 1 << 12);
    let after = p.screens(&m);
    std::thread::spawn(move || {
        held.with_pixels(|scale, top, bottom| {
            assert_eq!(scale, 2);
            assert_eq!(top, direct.top);
            assert_eq!(bottom, direct.bottom);
        });
    }).join().unwrap();
    assert_eq!(
        after.top[1000] & 0xFF_FFFF,
        0xFF_FFFF,
        "the new frame, not the prefetched one"
    );
}

/// Stencil test off (GPUREG_STENCIL_TEST bit 0) with stencil writes on:
/// the operations still run, on both renderers and at every scale (Star
/// Fox 64 3D's stencil clears and shadow volumes). Stale stencil bytes
/// (0x37) at the start; the left half is cleared to 0 (ZERO ops), the
/// bottom-left quadrant then gets a z-fail increment (mask 0x0F) -> 1, the
/// top-right one the clear with stencil writes off -> 0x37; a white quad
/// is drawn where 0 < stencil.
#[test]
fn stencil_operations_with_the_test_off_match() {
    let init = |m: &mut PhysMem| {
        for i in 0..W * H {
            m.write32(DEPTH + i * 4, 0x37FF_FFFF);
        }
    };
    let scene = |p: &mut Pica, m: &mut PhysMem| {
        let mut c = Cmd::default();
        setup(&mut c);
        let mut vs = rect(-1.0, -1.0, 0.0, 1.0, [0.0; 4]);
        vs.extend(rect(-1.0, -1.0, 0.0, 0.0, [0.0; 4]));
        vs.extend(rect(0.0, 0.0, 1.0, 1.0, [0.0; 4]));
        vs.extend(rect(-1.0, -1.0, 1.0, 1.0, [1.0; 4]));
        vertex_arrays(&mut c, m, &vs);
        c.w(0x107, 0)
            .w(0x105, 1 << 4 | 0xFF << 8)
            .w(0x106, 1 | 1 << 4 | 1 << 8)
            .w(0x115, 3);
        draw_arrays(&mut c, 0, 0, 6);
        c.w(0x107, 1)
            .w(0x105, 1 << 4 | 0x0F << 8)
            .w(0x106, 6 << 4)
            .w(0x115, 1);
        draw_arrays(&mut c, 0, 6, 6);
        c.w(0x107, 0)
            .w(0x105, 1 << 4 | 0xFF << 8)
            .w(0x106, 1 | 1 << 4 | 1 << 8)
            .w(0x115, 2);
        draw_arrays(&mut c, 0, 12, 6);
        c.w(0x107, 0xF00)
            .w(0x105, 1 | 4 << 4 | 0xFF << 24)
            .w(0x106, 0)
            .w(0x115, 3);
        draw_arrays(&mut c, 0, 18, 6);
        run(p, m, &mut c);
    };
    let stencil = |m: &PhysMem, x: u32, y: u32| {
        m.read32(DEPTH + tiled_index(x, H - 1 - y, W, false) * 4) >> 24
    };
    for k in [1, 3] {
        let Some((s, g, _)) = both(k, &init, &scene) else {
            return;
        };
        for (name, m) in [("software", &s), ("GPU", &g)] {
            let at = |x, y| (stencil(m, x, y), pixel(m, x, y));
            assert_eq!(
                at(10, 50),
                (0, [0; 4]),
                "{name} {k}x: cleared, not darkened"
            );
            assert_eq!(at(10, 10), (1, [255; 4]), "{name} {k}x: z-fail increment");
            assert_eq!(
                at(50, 50),
                (0x37, [255; 4]),
                "{name} {k}x: stencil writes off"
            );
            assert_eq!(at(50, 10), (0x37, [255; 4]), "{name} {k}x: not drawn");
        }
        let (a, b) = (
            picture(&s, COLOR, W, H, ColorFmt::Rgba8),
            picture(&g, COLOR, W, H, ColorFmt::Rgba8),
        );
        assert_close(&format!("stencil ops with the test off at {k}x"), &a, &b);
    }
}

/// Random triangles across every clip plane (near / far, behind the eye,
/// the user plane), lists / strips / fans, culling, flat shading and
/// scissors: the host GPU runs their geometry (the draws are counted)
/// and draws what the software renderer draws.
#[test]
fn random_geometry_on_the_gpu_matches_the_software_renderer() {
    let mut seed = 0x1357_9BDFu32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut f = move |lo: f32, hi: f32| lo + (hi - lo) * (rnd() >> 8) as f32 / (1 << 24) as f32;
    let f24 = |v: f32| pack_f24x4([v, 0.0, 0.0, 0.0])[2] & 0xFF_FFFF;
    for round in 0..24 {
        let mut verts = Vec::new();
        for _ in 0..90 {
            let w = if f(0.0, 1.0) < 0.1 { f(-1.0, 0.3) } else { f(0.3, 2.0) };
            let col = [f(0.0, 1.0), f(0.0, 1.0), f(0.0, 1.0), 1.0];
            let mut v = vert(f(-1.6, 1.6) * w, f(-1.6, 1.6) * w, f(-1.3, 0.3) * w, col);
            v[3] = w;
            verts.push(v);
        }
        let mode = (round % 3) as u32;
        let cull = (round / 3 % 3) as u32;
        let flat = round % 4 == 1;
        let user = round % 5 == 2;
        let scissor = round % 6 == 3;
        let plane = [f(-1.0, 1.0), f(-1.0, 1.0), f(-0.5, 0.5), f(0.0, 0.5)];
        let scene = |p: &mut Pica, m: &mut PhysMem| {
            let mut c = Cmd::default();
            setup(&mut c);
            c.w(0x40, cull);
            c.w(0x58, flat as u32);
            if user {
                c.w(0x47, 1);
                for (k, v) in plane.iter().enumerate() {
                    c.w(0x48 + k as u16, f24(*v));
                }
            }
            if scissor {
                c.w(0x65, 3).w(0x66, 9 | 12 << 16).w(0x67, 50 | 41 << 16);
            }
            vertex_arrays(&mut c, m, &verts);
            draw_arrays(&mut c, mode, 0, 90);
            run(p, m, &mut c);
        };
        let Some((s, g, gp)) = both(1 + (round % 2) as u32, &|_| {}, &scene) else {
            return;
        };
        let st = gp.host_stats().unwrap();
        assert!(st.geo_draws > 0, "round {round}: the draw ran on the GPU");
        let (a, b) = (
            picture(&s, COLOR, W, H, ColorFmt::Rgba8),
            picture(&g, COLOR, W, H, ColorFmt::Rgba8),
        );
        assert_close(&format!("round {round}"), &a, &b);
    }
}
