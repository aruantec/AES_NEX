//! PICA200 throughput (ignored by default):
//! `cargo test --release --test n3ds_gpu_bench -- --ignored --nocapture`.
//! Prints triangles / s (small textured triangles, depth tested, a
//! 4x DP4 transform in the vertex shader) and fill rate (screen-sized
//! textured, blended quads) for 1 thread and the default thread count.

use aruannex::n3ds::gpu::Pica;
use aruannex::n3ds::gpu::fb::{ColorFmt, tiled_index};
use aruannex::n3ds::gpu::num::pack_f24x4;
use aruannex::n3ds::mem::{FCRAM_BASE, PhysMem, VRAM_BASE};
use std::time::Instant;

const W: u32 = 240;
const H: u32 = 400;
const COLOR: u32 = VRAM_BASE;
const DEPTH: u32 = VRAM_BASE + 0x80000;
const TEX: u32 = VRAM_BASE + 0x100000;
const CMDS: u32 = FCRAM_BASE;
const VERTS: u32 = FCRAM_BASE + 0x100_0000;

struct Cmd(Vec<u32>);

impl Cmd {
    fn w(&mut self, id: u16, v: u32) -> &mut Self {
        self.0.extend_from_slice(&[v, 0x000F_0000 | id as u32]);
        self
    }
    fn fifo(&mut self, id: u16, vals: &[u32]) -> &mut Self {
        self.0.push(vals[0]);
        self.0
            .push(((vals.len() as u32 - 1) << 20) | 0xF << 16 | id as u32);
        self.0.extend_from_slice(&vals[1..]);
        if self.0.len() % 2 == 1 {
            self.0.push(0);
        }
        self
    }
}

fn f24(v: f32) -> u32 {
    pack_f24x4([v, 0.0, 0.0, 0.0])[2] & 0xFF_FFFF
}

/// Target, shader (o0 = MVP * v0 via 4 DP4, o1 = colour, o2 = uv),
/// texture 0 (64x64 RGBA8) modulated by the colour, depth LESS.
fn setup(c: &mut Cmd, mem: &mut PhysMem, blend: bool) {
    c.w(0x116, 3)
        .w(0x117, 2)
        .w(0x11C, DEPTH >> 3)
        .w(0x11D, COLOR >> 3);
    c.w(0x11E, W | (H - 1) << 12 | 1 << 24);
    c.w(0x112, 0xF).w(0x113, 0xF).w(0x114, 3).w(0x115, 3);
    if blend {
        c.w(0x107, 0xF00)
            .w(0x100, 0xE4 << 16 | 1 << 8)
            .w(0x101, 6 << 16 | 7 << 20 | 1 << 24 | 0 << 28);
    } else {
        c.w(0x107, 0x1F00 | 1 | 4 << 4)
            .w(0x100, 0xE4 << 16 | 1 << 8)
            .w(0x101, 1 << 16 | 1 << 24);
    }
    c.w(0x41, f24(W as f32 / 2.0))
        .w(0x43, f24(H as f32 / 2.0))
        .w(0x68, 0)
        .w(0x4C, 0)
        .w(0x6D, 1);
    let dp4 = |k: u32| 0x02 << 26 | 0 << 21 | (0x20 + k) << 12 | 0 << 7 | k;
    let mov = |d: u32, s: u32| 0x13 << 26 | d << 21 | s << 12 | 4;
    let code = [
        dp4(0),
        dp4(1),
        dp4(2),
        dp4(3),
        mov(1, 1),
        mov(2, 2),
        0x22 << 26,
    ];
    c.w(0x2CB, 0).fifo(0x2CC, &code);
    let sel = 0x1B;
    let descs: Vec<u32> = [8u32, 4, 2, 1, 0xF]
        .iter()
        .map(|&m| m | sel << 5 | sel << 14 | sel << 23)
        .collect();
    c.w(0x2D5, 0).fifo(0x2D6, &descs);
    c.w(0x2BF, 1).w(0x2BA, 0x7FFF_0000);
    // Identity MVP rows in c0..c3 (float32 uploads, w first).
    for k in 0..4 {
        let mut row = [0.0f32; 4];
        row[k] = 1.0;
        c.w(0x2C0, 0x8000_0000 | k as u32);
        c.fifo(
            0x2C1,
            &[
                row[3].to_bits(),
                row[2].to_bits(),
                row[1].to_bits(),
                row[0].to_bits(),
            ],
        );
    }
    c.w(0x2BD, 0b111)
        .w(0x4F, 3)
        .w(0x50, 0x0302_0100)
        .w(0x51, 0x0B0A_0908)
        .w(0x52, 0x1F1F_0D0C);
    c.w(0x2BB, 0x210).w(0x242, 2);
    // Texture 0: 64x64 RGBA8, linear filtering, repeat.
    for t in 0..64u32 {
        for s in 0..64u32 {
            let mut b = [0u8; 4];
            ColorFmt::Rgba8.encode([(s * 4) as u8, (t * 4) as u8, 128, 200], &mut b);
            let i = tiled_index(s, t, 64, false);
            mem.slice_mut(TEX + i * 4, 4).unwrap().copy_from_slice(&b);
        }
    }
    c.w(0x80, 1 | 1 << 12)
        .w(0x82, 64 | 64 << 16)
        .w(0x83, 6 | 2 << 8 | 2 << 12)
        .w(0x84, 0)
        .w(0x85, TEX >> 3)
        .w(0x8E, 0);
    // Stage 0: texture 0 * primary colour; the rest pass.
    c.w(0xC0, 3 | 0 << 4 | 3 << 16 | 0 << 20)
        .w(0xC1, 0)
        .w(0xC2, 1 | 1 << 16)
        .w(0xC3, 0)
        .w(0xC4, 0);
    for b in [0xC8u16, 0xD0, 0xD8, 0xF0, 0xF8] {
        c.w(b, 15 | 15 << 16)
            .w(b + 1, 0)
            .w(b + 2, 0)
            .w(b + 3, 0)
            .w(b + 4, 0);
    }
    c.w(0x40, 0);
    c.w(0x200, VERTS >> 3).w(0x201, 0xFFF).w(0x202, 2 << 28);
    c.w(0x203, 0).w(0x204, 0x210).w(0x205, 3 << 28 | 48 << 16);
}

fn store_verts(mem: &mut PhysMem, verts: &[[f32; 12]]) {
    let mut bytes = Vec::with_capacity(verts.len() * 48);
    for v in verts {
        for f in v {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    mem.slice_mut(VERTS, bytes.len())
        .unwrap()
        .copy_from_slice(&bytes);
}

fn draw(c: &mut Cmd, first: u32, count: u32) {
    c.w(0x25E, 2)
        .w(0x25F, 1)
        .w(0x228, count)
        .w(0x22A, first)
        .w(0x245, 0)
        .w(0x22E, 1)
        .w(0x245, 1)
        .w(0x111, 1);
}

fn run(pica: &mut Pica, mem: &mut PhysMem, mut c: Cmd) -> f64 {
    c.w(0x10, 1);
    while c.0.len() % 4 != 0 {
        c.w(0, 0);
    }
    for (i, w) in c.0.iter().enumerate() {
        mem.write32(CMDS + 4 * i as u32, *w);
    }
    let t = Instant::now();
    pica.process_command_list(mem, CMDS, (c.0.len() * 4) as u32);
    t.elapsed().as_secs_f64()
}

/// Small triangles: a grid of 2 * n * n triangles over the target.
fn triangles(threads: usize) -> (f64, u64) {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(threads);
    let n = 160usize;
    let mut verts = Vec::with_capacity(n * n * 6);
    let mut rng = 0x1234_5678u32;
    let mut rnd = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        (rng >> 8) as f32 / 16_777_216.0
    };
    for j in 0..n {
        for i in 0..n {
            let (x0, y0) = (
                i as f32 / n as f32 * 2.0 - 1.0,
                j as f32 / n as f32 * 2.0 - 1.0,
            );
            let d = 2.0 / n as f32;
            let z = -0.1 - 0.8 * rnd();
            let col = [rnd(), rnd(), rnd(), 1.0];
            let v = |x: f32, y: f32| {
                [
                    x,
                    y,
                    z,
                    1.0,
                    col[0],
                    col[1],
                    col[2],
                    col[3],
                    x * 4.0,
                    y * 4.0,
                    0.0,
                    1.0,
                ]
            };
            verts.extend([
                v(x0, y0),
                v(x0 + d, y0),
                v(x0 + d, y0 + d),
                v(x0, y0),
                v(x0 + d, y0 + d),
                v(x0, y0 + d),
            ]);
        }
    }
    store_verts(&mut mem, &verts);
    let mut c = Cmd(Vec::new());
    setup(&mut c, &mut mem, false);
    run(&mut pica, &mut mem, c);
    let frames = 5;
    let mut total = 0.0;
    for _ in 0..frames {
        pica.memory_fill(&mut mem, DEPTH, DEPTH + W * H * 4, 0xFF_FFFF, 2 << 8);
        let mut c = Cmd(Vec::new());
        // Draws of 600 vertices (100 quads) each.
        for k in 0..(verts.len() / 600) {
            draw(&mut c, (k * 600) as u32, 600);
        }
        total += run(&mut pica, &mut mem, c);
    }
    (total, (verts.len() / 3 * frames) as u64)
}

/// Fill rate: full-screen textured quads with alpha blending.
fn fill(threads: usize) -> (f64, u64) {
    let mut mem = PhysMem::new(false);
    let mut pica = Pica::with_threads(threads);
    let col = [1.0, 1.0, 1.0, 0.5];
    let v = |x: f32, y: f32| {
        [
            x, y, -0.5, 1.0, col[0], col[1], col[2], col[3], x, y, 0.0, 1.0,
        ]
    };
    let verts = [
        v(-1.0, -1.0),
        v(1.0, -1.0),
        v(1.0, 1.0),
        v(-1.0, -1.0),
        v(1.0, 1.0),
        v(-1.0, 1.0),
    ];
    store_verts(&mut mem, &verts);
    let mut c = Cmd(Vec::new());
    setup(&mut c, &mut mem, true);
    run(&mut pica, &mut mem, c);
    let quads = 400;
    let mut c = Cmd(Vec::new());
    for _ in 0..quads {
        draw(&mut c, 0, 6);
    }
    let t = run(&mut pica, &mut mem, c);
    (t, quads as u64 * (W * H) as u64)
}

#[test]
#[ignore]
fn pica_throughput() {
    let default = Pica::new().threads();
    for threads in [1, default] {
        let (t, tris) = triangles(threads);
        println!(
            "threads {threads}: {:.2} M triangles/s ({tris} small textured depth-tested triangles in {:.1} ms)",
            tris as f64 / t / 1e6,
            t * 1e3
        );
        let (t, px) = fill(threads);
        println!(
            "threads {threads}: {:.1} M pixels/s fill (textured, blended; {px} pixels in {:.1} ms)",
            px as f64 / t / 1e6,
            t * 1e3
        );
    }
}
