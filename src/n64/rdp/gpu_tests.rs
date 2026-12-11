//! The host-GPU shadow drawing against the software one: the same
//! command lists drawn at the same scale, the shadows compared pixel by
//! pixel. Skipped (passing) without a usable GPU.

use super::*;

/// A rig drawing shadows at `n` on `renderer`; None (skip) when the GPU
/// renderer is asked for and there is none.
fn rig(n: u32, renderer: Renderer, threaded: bool) -> Option<Rig> {
    let mut r = Rig::new();
    if threaded {
        r.rdp.set_threaded(true, &mut r.rd);
    }
    r.rdp.set_upscale(n);
    if let Err(e) = r.rdp.set_renderer(renderer) {
        eprintln!("skipped: {e}");
        return None;
    }
    Some(r)
}

/// Shadow pixels of the standard target (rows 0..32) as stored, with
/// their hidden bits.
fn shadow(r: &mut Rig, bpp32: bool) -> Vec<(u32, u8)> {
    let v = r.rdp.hi_view(FB, W, bpp32, 32, &r.rd).expect("a shadow");
    let s = v.shared.slots[v.slot].lock().unwrap();
    let (w, h) = (s.hi_width(), s.hi_rows().min(32 * s.n));
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| s.raw(x, y))
        .collect()
}

/// Channels (8-bit scale) and coverage of a stored pixel.
fn channels(p: (u32, u8), bpp32: bool) -> ([i32; 3], i32) {
    if bpp32 {
        let v = p.0;
        (
            [
                (v >> 24) as i32 & 0xFF,
                (v >> 16) as i32 & 0xFF,
                (v >> 8) as i32 & 0xFF,
            ],
            (v as i32 & 0xFF) >> 5,
        )
    } else {
        let v = p.0;
        let c = |s: u32| ((v >> s) & 31) as i32 * 8;
        ([c(11), c(6), c(1)], ((v as i32 & 1) << 2) | p.1 as i32)
    }
}

/// (pixels off by more than `tol` in a channel or in coverage, total).
fn compare(a: &[(u32, u8)], b: &[(u32, u8)], bpp32: bool, tol: i32) -> (usize, usize) {
    assert_eq!(a.len(), b.len());
    let off = a
        .iter()
        .zip(b)
        .filter(|&(&p, &q)| {
            let ((ca, va), (cb, vb)) = (channels(p, bpp32), channels(q, bpp32));
            va != vb || ca.iter().zip(&cb).any(|(x, y)| (x - y).abs() > tol)
        })
        .count();
    (off, a.len())
}

/// Draw `g` (plus `prep` on RDRAM first) on software and GPU at `n`;
/// None without a GPU.
fn both(
    g: &Gfx,
    n: u32,
    bpp32: bool,
    threaded: bool,
    prep: &dyn Fn(&mut Rig),
) -> Option<(Vec<(u32, u8)>, Vec<(u32, u8)>)> {
    let mut gpu = rig(n, Renderer::Gpu, threaded)?;
    let mut sw = rig(n, Renderer::Software, threaded).unwrap();
    for r in [&mut sw, &mut gpu] {
        prep(r);
        r.run(g);
        r.rdp.sync();
    }
    // Native pictures are the software rasterizer's either way.
    assert!(sw.rd.mem == gpu.rd.mem, "RDRAM differs");
    let a = shadow(&mut sw, bpp32);
    let b = shadow(&mut gpu, bpp32);
    if threaded {
        sw.rdp.set_threaded(false, &mut sw.rd);
        gpu.rdp.set_threaded(false, &mut gpu.rd);
    }
    Some((a, b))
}

fn clear(g: &mut Gfx, size: u64) {
    g.color_image(2, W, ZB)
        .scissor(0, 0, W, 32)
        .modes(FILL)
        .fill_color(0xFFFC_FFFC)
        .fill_rect(0, 0, q(31), q(31));
    Rig::setup(g, size);
    g.modes(FILL)
        .fill_color(if size == 3 { 0x2040_6000 } else { 0x1083_1083 })
        .fill_rect(0, 0, q(31), q(31));
}

#[test]
fn gpu_draws_a_shaded_triangle_like_software() {
    for n in [2, 4] {
        let mut g = Gfx::default();
        clear(&mut g, 2);
        g.modes(ONE_CYCLE).combine(CC_SHADE);
        for w in right_triangle(16) {
            g.push(w);
        }
        g.sync_full();
        let Some((a, b)) = both(&g, n, false, false, &|_| {}) else {
            return;
        };
        let (off, total) = compare(&a, &b, false, 0);
        assert_eq!(off, 0, "{n}x: {off} of {total} pixels differ");
    }
}

#[test]
fn gpu_copy_and_fill_rectangles_match() {
    let mut g = Gfx::default();
    clear(&mut g, 2);
    g.tex_image(0, 2, 4, TEX)
        .tile(0, 0, 2, 1, 0, 0, 0)
        .tile_cmd(0x34, 0, 0, 0, q(3), q(1));
    g.modes(COPY)
        .tex_rect(0, q(10), q(5), q(13), q(6), 0, 0, 4 << 10, 1 << 10)
        .tex_rect(0, q(1), q(20), q(9), q(27), 0, 0, 2 << 10, 1 << 9);
    g.modes(FILL)
        .fill_color(0xF801_07C1)
        .fill_rect(q(2), q(1), q(5), q(3));
    g.sync_full();
    for threaded in [false, true] {
        let Some((a, b)) = both(&g, 3, false, threaded, &|r| {
            texture_4x2(r);
        }) else {
            return;
        };
        let (off, total) = compare(&a, &b, false, 0);
        assert_eq!(off, 0, "{off} of {total} pixels differ");
    }
}

/// xorshift for the random states.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut r = self.0;
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        self.0 = r;
        r
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn chance(&mut self, k: u32) -> bool {
        self.below(k) == 0
    }
}

/// A triangle command through three vertices (pixels, y down) with
/// planes for shade (r, g, b, a), texture (s, t, w as 16.16 per pixel)
/// and Z: each attribute is `a0 + dadx * x + dady * y`.
fn tri(
    v: [(f64, f64); 3],
    shade: Option<[[f64; 3]; 4]>,
    tex: Option<[[f64; 3]; 3]>,
    z: Option<[f64; 3]>,
    tile: u64,
) -> Vec<u64> {
    let mut v = v;
    v.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let q4 = |y: f64| (y * 4.0).floor() as i64;
    let (yh, ym, yl) = (q4(v[0].1), q4(v[1].1), q4(v[2].1));
    let slope = |a: (f64, f64), b: (f64, f64)| {
        if (b.1 - a.1).abs() < 1e-9 {
            0.0
        } else {
            (b.0 - a.0) / (b.1 - a.1)
        }
    };
    let fx = |x: f64| (x * 65536.0).round() as i64 as i32 as u32 as u64;
    let dxh = slope(v[0], v[2]);
    let dxm = slope(v[0], v[1]);
    let dxl = slope(v[1], v[2]);
    // Edges at the top of YH's scanline (XH, XM) and at YM (XL).
    let ytop = (yh & !3) as f64 / 4.0;
    let xh = v[0].0 + dxh * (ytop - v[0].1);
    let xm = v[0].0 + dxm * (ytop - v[0].1);
    let xl = v[1].0;
    // Major edge on the left when the middle vertex lies right of it.
    let at_mid = v[0].0 + dxh * (v[1].1 - v[0].1);
    let lft = v[1].0 > at_mid;
    let shade_on = shade.is_some();
    let tex_on = tex.is_some();
    let z_on = z.is_some();
    let id = 0x08 | (shade_on as u64) << 2 | (tex_on as u64) << 1 | z_on as u64;
    let s14 = |y: i64| (y as u64) & 0x3FFF;
    let mut out = vec![
        op(id) | (lft as u64) << 55 | tile << 48 | s14(yl) << 32 | s14(ym) << 16 | s14(yh),
        fx(xl) << 32 | fx(dxl),
        fx(xh) << 32 | fx(dxh),
        fx(xm) << 32 | fx(dxm),
    ];
    // Lanes of a group of four attributes: integer words then fractions.
    let group = |out: &mut Vec<u64>, planes: &[[f64; 3]]| {
        let fixed = |v: f64| (v * 65536.0).round() as i64 as i32 as u32;
        let base: Vec<u32> = planes
            .iter()
            .map(|p| fixed(p[0] + p[1] * xh + p[2] * ytop))
            .collect();
        let dx: Vec<u32> = planes.iter().map(|p| fixed(p[1])).collect();
        let de: Vec<u32> = planes.iter().map(|p| fixed(p[2] + p[1] * dxh)).collect();
        let dy: Vec<u32> = planes.iter().map(|p| fixed(p[2])).collect();
        let pack = |v: &[u32], hi: bool| {
            let mut w = 0u64;
            for (i, &x) in v.iter().enumerate() {
                let half = if hi { x >> 16 } else { x & 0xFFFF } as u64;
                w |= half << (48 - 16 * i as u64);
            }
            w
        };
        out.extend([
            pack(&base, true),
            pack(&dx, true),
            pack(&base, false),
            pack(&dx, false),
            pack(&de, true),
            pack(&dy, true),
            pack(&de, false),
            pack(&dy, false),
        ]);
    };
    if let Some(s) = shade {
        group(&mut out, &s);
    }
    if let Some(t) = tex {
        group(&mut out, &t);
    }
    if let Some(z) = z {
        let fixed = |v: f64| (v * 65536.0).round() as i64 as i32 as u32 as u64;
        out.push(fixed(z[0] + z[1] * xh + z[2] * ytop) << 32 | fixed(z[1]));
        out.push(fixed(z[2] + z[1] * dxh) << 32 | fixed(z[2]));
    }
    out
}

/// Random texture data at TEX.
fn random_texture(r: &mut Rig, seed: u32) {
    let mut rng = Rng(seed | 1);
    for i in 0..4096u32 {
        r.rd.mem[(TEX + i) as usize] = rng.next() as u8;
    }
}

/// A random scene of `prims` primitives with random modes, combiner,
/// blender, Z, textures and coverage settings (no noise: its bits are a
/// documented approximation on the GPU).
fn random_scene(rng: &mut Rng, size: u64, prims: usize) -> Gfx {
    let mut g = Gfx::default();
    clear(&mut g, size);
    for _ in 0..prims {
        // Texture: format / size pairs that load as Load Tile.
        let (fmt, sz) =
            [(0u64, 2u64), (0, 3), (3, 1), (4, 0), (2, 1), (3, 2), (4, 1)][rng.below(7) as usize];
        let tlut = fmt == 2;
        if tlut {
            g.tex_image(0, 2, 16, TEX + 0x800)
                .tile(7, 0, 2, 0, 0x100, 0, 0)
                .tile_cmd(0x30, 7, 0, 0, q(255), 0);
        }
        let width = 16u32;
        g.tex_image(fmt, sz, width, TEX);
        let line = ((width as u64) << sz >> 1).div_ceil(8).max(1);
        let ms = rng.below(2) as u64;
        let mask = 4u64;
        let st_bits = (rng.below(2) as u64) << 19
            | ms << 18
            | mask << 14
            | (rng.below(2) as u64) << 9
            | (rng.below(2) as u64) << 8
            | mask << 4;
        let pal = rng.below(16) as u64;
        g.tile(0, fmt, sz, line, 0, pal, st_bits)
            .tile(1, fmt, sz, line, 0, pal, st_bits ^ 1 << 9)
            .tile_cmd(0x34, 0, 0, 0, q(15), q(15))
            .tile_cmd(0x32, 1, 0, 0, q(15), q(15));
        // Modes.
        let cycle = rng.below(2) as u64;
        let mut m = cycle << 52;
        m |= (rng.below(2) as u64) << 51; // persp
        if tlut {
            m |= 1 << 47 | (rng.below(2) as u64) << 46;
        }
        m |= (rng.below(2) as u64) << 45; // bilinear
        m |= (rng.below(2) as u64) << 44; // mid texel
        m |= (rng.below(4) as u64) << 42; // bilerp 0/1
        m |= (rng.below(4) as u64) << 28 | (rng.below(4) as u64) << 30; // P / A (cycle 0, 1)
        m |= (rng.below(4) as u64) << 24 | (rng.below(4) as u64) << 26;
        m |= (rng.below(4) as u64) << 20 | (rng.below(4) as u64) << 22;
        m |= (rng.below(4) as u64) << 16 | (rng.below(4) as u64) << 18;
        m |= [0u64, 1, 3][rng.below(3) as usize] << 38; // no noise dither
        m |= 3 << 36;
        m |= (rng.below(2) as u64) << 14; // force blend
        m |= (rng.below(2) as u64) << 13; // alpha cvg sel
        m |= ((rng.below(4) == 0) as u64) << 12; // cvg x alpha
        m |= (rng.below(4) as u64) << 10; // z mode
        m |= (rng.below(4) as u64) << 8; // cvg dest
        m |= (rng.below(2) as u64) << 7; // color on cvg
        m |= (rng.below(2) as u64) << 6; // image read
        m |= (rng.below(2) as u64) << 5; // z update
        m |= (rng.below(2) as u64) << 4; // z compare
        m |= (rng.below(2) as u64) << 3; // aa
        m |= ((rng.below(6) == 0) as u64) << 2; // z prim
        m |= (rng.below(3) == 0) as u64; // alpha compare (no dither)
        g.modes(m);
        // Combiner: anything but the noise input (rgb A = 7).
        let mut a = || {
            let v = rng.below(16) as u64;
            if v == 7 { 1 } else { v }
        };
        let (a0, a1) = (a(), a());
        let mut w = a0 << 52 | a1 << 37;
        w |= (rng.below(32) as u64) << 47 | (rng.below(32) as u64) << 32;
        w |= (rng.below(16) as u64) << 28 | (rng.below(16) as u64) << 24;
        w |= (rng.below(8) as u64) << 15 | (rng.below(8) as u64) << 6;
        for sh in [44, 12, 41, 9, 21, 3, 18, 0] {
            w |= (rng.below(8) as u64) << sh;
        }
        g.push(op(0x3C) | w);
        g.prim(rng.next())
            .env(rng.next())
            .blend_color(rng.next())
            .push(op(0x38) | rng.next() as u64)
            .prim_depth(rng.below(0x8000) as u16, rng.below(64) as u16);
        g.push(op(0x2C) | (rng.next() as u64 & 0xFF_FFFF) << 32 | rng.next() as u64);
        g.push(op(0x2A) | (rng.next() as u64 & 0xFFF_FFFF_FFFF));
        g.push(op(0x2B) | (rng.next() as u64 & 0xFF_FFFF));
        match rng.below(6) {
            0 => {
                // A 1/2-cycle texture rectangle.
                let x0 = rng.below(24) as u64;
                let y0 = rng.below(24) as u64;
                let s = rng.below(512) as i16;
                let t = rng.below(512) as i16;
                let dsdx = (rng.below(2048) as i16) - 1024;
                let dtdy = (rng.below(2048) as i16) - 1024;
                g.tex_rect(
                    0,
                    q(x0 as u32) + rng.below(4) as u64,
                    q(y0 as u32),
                    q(x0 as u32 + 8) + rng.below(4) as u64,
                    q(y0 as u32 + 6),
                    s,
                    t,
                    dsdx,
                    dtdy,
                );
            }
            1 => {
                let x0 = rng.below(28) as u64;
                let y0 = rng.below(28) as u64;
                g.fill_rect(
                    q(x0 as u32),
                    q(y0 as u32),
                    q(x0 as u32 + 3) + 2,
                    q(y0 as u32 + 4),
                );
            }
            _ => {
                let p = |rng: &mut Rng| {
                    (
                        rng.below(34 * 16) as f64 / 16.0 - 1.0,
                        rng.below(34 * 16) as f64 / 16.0 - 1.0,
                    )
                };
                let v = [p(rng), p(rng), p(rng)];
                let plane = |rng: &mut Rng, k: f64| {
                    [
                        rng.below(256) as f64 * k,
                        (rng.below(64) as f64 - 32.0) * k / 16.0,
                        (rng.below(64) as f64 - 32.0) * k / 16.0,
                    ]
                };
                let shade = rng.chance(4).then_some(()).map_or_else(
                    || {
                        Some([
                            plane(rng, 1.0),
                            plane(rng, 1.0),
                            plane(rng, 1.0),
                            plane(rng, 1.0),
                        ])
                    },
                    |_| None,
                );
                let tex = (!rng.chance(4)).then(|| {
                    let w = [
                        0x7000 as f64 + rng.below(0x800) as f64,
                        (rng.below(64) as f64 - 32.0) * 4.0,
                        (rng.below(64) as f64 - 32.0) * 4.0,
                    ];
                    [plane(rng, 4.0), plane(rng, 4.0), w]
                });
                let z = (!rng.chance(5)).then(|| {
                    [
                        rng.below(0x3FFFF) as f64 * 8.0,
                        (rng.below(2000) as f64 - 1000.0) * 8.0,
                        (rng.below(2000) as f64 - 1000.0) * 8.0,
                    ]
                });
                for w in tri(v, shade, tex, z, 0) {
                    g.push(w);
                }
            }
        }
    }
    g.sync_full();
    g
}

/// Random states: the GPU's shadows match the software's, at 2x and 4x,
/// 16- and 32-bit targets. A pixel counts as off when a channel differs
/// by more than one 5-bit step / 8 levels or its coverage differs.
#[test]
fn gpu_matches_software_on_random_states() {
    let mut worst = (0usize, 0usize, 0u32);
    let mut off_all = 0;
    let mut total_all = 0;
    for seed in 1..=120u32 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9) | 1);
        let size = if seed % 3 == 0 { 3 } else { 2 };
        let g = random_scene(&mut rng, size, 16);
        let n = [2, 4, 3][seed as usize % 3];
        let threaded = seed % 5 == 0;
        let Some((a, b)) = both(&g, n, size == 3, threaded, &|r| random_texture(r, seed)) else {
            return;
        };
        let (off, total) = compare(&a, &b, size == 3, 8);
        if off * worst.1.max(1) > worst.0 * total {
            worst = (off, total, seed);
        }
        off_all += off;
        total_all += total;
        if std::env::var_os("GPU_TEST_VERBOSE").is_some() {
            eprintln!("seed {seed} ({n}x, size {size}): {off} of {total}");
            if off > 0 && std::env::var("GPU_TEST_SEED").is_ok_and(|s| s == seed.to_string()) {
                let w = (W * n) as usize;
                for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                    let ((ca, va), (cb, vb)) = (channels(*p, size == 3), channels(*q, size == 3));
                    if va != vb || ca.iter().zip(&cb).any(|(x, y)| (x - y).abs() > 8) {
                        eprintln!(
                            "  ({}, {}) sw {:08X}/{} gpu {:08X}/{}",
                            i % w,
                            i / w,
                            p.0,
                            p.1,
                            q.0,
                            q.1
                        );
                    }
                }
            }
            continue;
        }
        assert!(
            off * 100 <= total,
            "seed {seed} ({n}x, size {size}): {off} of {total} pixels differ"
        );
    }
    eprintln!(
        "random states: {off_all} of {total_all} pixels off; worst seed {} ({} of {})",
        worst.2, worst.0, worst.1
    );
    assert!(off_all * 1000 <= total_all * 2, "{off_all} of {total_all}");
}

/// Debugging aid: `GPU_BISECT=<seed>` reports, per prefix of the random
/// scene, how many pixels differ, and the last command words.
#[test]
fn gpu_bisect_random_scene() {
    let Some(seed) = std::env::var("GPU_BISECT")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
    else {
        return;
    };
    let size = if seed % 3 == 0 { 3 } else { 2 };
    let n = if seed % 2 == 0 { 2 } else { 4 };
    for k in 1..=12 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9) | 1);
        let g = random_scene(&mut rng, size, k);
        let Some((a, b)) = both(&g, n, size == 3, false, &|r| random_texture(r, seed)) else {
            return;
        };
        let (off, total) = compare(&a, &b, size == 3, 8);
        eprintln!("prims {k}: {off} of {total}");
        if off > 0 {
            for w in &g.0 {
                eprintln!("  {:<18} {w:016X}", command_name((w >> 56) as u8 & 0x3F));
            }
            break;
        }
    }
}

/// `steps` on a software and a GPU rig at `n`; None without a GPU.
fn run_both(n: u32, threaded: bool, steps: &dyn Fn(&mut Rig)) -> Option<(Rig, Rig)> {
    let mut gpu = rig(n, Renderer::Gpu, threaded)?;
    let mut sw = rig(n, Renderer::Software, threaded).unwrap();
    steps(&mut sw);
    steps(&mut gpu);
    sw.rdp.sync();
    gpu.rdp.sync();
    assert!(sw.rd.mem == gpu.rd.mem, "RDRAM differs");
    Some((sw, gpu))
}

/// The 16-bit W-wide shadow at `addr` (32 rows) of both rigs compared;
/// (pixels off, total).
fn compare_at(sw: &mut Rig, gpu: &mut Rig, addr: u32, tol: i32) -> (usize, usize) {
    let get = |r: &mut Rig| {
        let v = r.rdp.hi_view(addr, W, false, 32, &r.rd).expect("a shadow");
        let s = v.shared.slots[v.slot].lock().unwrap();
        let (w, h) = (s.hi_width(), 32 * s.n);
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| s.raw(x, y))
            .collect::<Vec<_>>()
    };
    let (a, b) = (get(sw), get(gpu));
    compare(&a, &b, false, tol)
}

fn finish(mut sw: Rig, mut gpu: Rig, threaded: bool) {
    if threaded {
        sw.rdp.set_threaded(false, &mut sw.rd);
        gpu.rdp.set_threaded(false, &mut gpu.rd);
    }
}

/// Render to texture: a frame buffer loaded as a texture is sampled from
/// its shadow on the GPU too (the copy keeps the finer drawing).
#[test]
fn gpu_frame_buffer_texture_matches_software() {
    for threaded in [false, true] {
        let dst = 0x50_0000;
        let Some((mut sw, mut gpu)) = run_both(2, threaded, &|r| {
            let mut g = Gfx::default();
            Rig::setup(&mut g, 2);
            g.modes(ONE_CYCLE).combine(CC_SHADE);
            for w in right_triangle(16) {
                g.push(w);
            }
            g.color_image(2, W, dst)
                .tex_image(0, 2, W, FB)
                .tile(0, 0, 2, 4, 0, 0, 0)
                .tile_cmd(0x34, 0, 0, 0, q(15), q(7))
                .modes(ONE_CYCLE | 1 << 45)
                .combine(CC_TEX0)
                .tex_rect(0, 0, 0, q(16), q(8), 0, 0, 1 << 10, 1 << 10)
                .tex_rect(0, q(16), q(8), q(32), q(24), 0, 0, 1 << 9, 1 << 9);
            r.run(&g);
        }) else {
            return;
        };
        for addr in [FB, dst] {
            let (off, total) = compare_at(&mut sw, &mut gpu, addr, 0);
            assert_eq!(off, 0, "{addr:X} threaded {threaded}: {off} of {total}");
        }
        // The copy is not the native picture enlarged.
        let v = gpu.rdp.hi_view(dst, W, false, 32, &gpu.rd).unwrap();
        let s = v.shared.slots[v.slot].lock().unwrap();
        let fine = (0..16)
            .flat_map(|y| (0..32).map(move |x| (x, y)))
            .filter(|&(x, y)| s.raw(x, y) != s.raw(x & !1, y & !1))
            .count();
        assert!(fine > 0, "the copy holds detail finer than native");
        drop(s);
        finish(sw, gpu, threaded);
    }
}

/// CPU stores into a shadowed frame buffer put those pixels back to
/// native on the GPU too; later drawing is upscaled again.
#[test]
fn gpu_cpu_writes_reseed_like_software() {
    for threaded in [false, true] {
        let Some((mut sw, mut gpu)) = run_both(3, threaded, &|r| {
            let mut g = Gfx::default();
            Rig::setup(&mut g, 2);
            g.modes(ONE_CYCLE).combine(CC_SHADE);
            for w in right_triangle(16) {
                g.push(w);
            }
            r.run(&g);
            r.rdp.sync();
            // Force the shadow current, then the CPU writes two pixels.
            let _ = r.rdp.hi_view(FB, W, false, 32, &r.rd);
            for (x, y) in [(5u32, 5u32), (20, 6)] {
                let a = FB + (y * W + x) * 2;
                r.rdp.guard_write(a, 2);
                r.put16(a, 0x07C1);
            }
            let mut g = Gfx::default();
            g.modes(ONE_CYCLE).combine(CC_PRIM).prim(0x30F0_80FF);
            g.fill_rect(q(10), q(10), q(20), q(30));
            r.run(&g);
        }) else {
            return;
        };
        let (off, total) = compare_at(&mut sw, &mut gpu, FB, 0);
        assert_eq!(off, 0, "threaded {threaded}: {off} of {total}");
        finish(sw, gpu, threaded);
    }
}

/// A shadow that grows (drawing reaches rows past the first ones) keeps
/// its drawn rows on the GPU.
#[test]
fn gpu_grown_shadow_keeps_its_rows() {
    let Some((mut sw, mut gpu)) = run_both(2, false, &|r| {
        let mut g = Gfx::default();
        g.color_image(2, W, FB).z_image(ZB).scissor(0, 0, W, 8);
        g.modes(ONE_CYCLE).combine(CC_SHADE);
        for w in right_triangle(16) {
            g.push(w);
        }
        g.scissor(0, 0, W, 32)
            .modes(ONE_CYCLE)
            .combine(CC_PRIM)
            .prim(0xF080_20FF);
        g.fill_rect(q(4), q(12), q(30), q(31));
        r.run(&g);
    }) else {
        return;
    };
    let (off, total) = compare_at(&mut sw, &mut gpu, FB, 0);
    assert_eq!(off, 0, "{off} of {total}");
}

/// Noise (noise dither, the combiner's noise input, dithered alpha
/// compare) is a per-pixel hash on the GPU, a sequence in drawing order
/// in software: the pictures differ in those random bits only.
#[test]
fn gpu_noise_modes_stay_close() {
    let mut off_all = 0;
    let mut total_all = 0;
    for seed in 1..=20u32 {
        let mut g = Gfx::default();
        clear(&mut g, 2);
        let mut rng = Rng(seed * 7919 | 1);
        // Noise dither on a shaded quad, then noise as a combiner input
        // at a quarter strength.
        g.modes((ONE_CYCLE & !(3 << 38)) | 2 << 38)
            .combine(CC_SHADE);
        for w in right_triangle(rng.below(32) as i32 - 16) {
            g.push(w);
        }
        g.modes(ONE_CYCLE)
            .push(op(0x3C) | combine([7, 15, 31, 4], [7, 7, 7, 4]))
            .fill_rect(q(16), q(0), q(32), q(16));
        g.sync_full();
        let Some((a, b)) = both(&g, 2, false, false, &|_| {}) else {
            return;
        };
        let (off, total) = compare(&a, &b, false, 8);
        off_all += off;
        total_all += total;
    }
    // Noise reaches the low bits only: within one 5-bit step.
    eprintln!("noise modes: {off_all} of {total_all} pixels off by more than 8");
    assert!(off_all * 100 <= total_all * 2, "{off_all} of {total_all}");
}
