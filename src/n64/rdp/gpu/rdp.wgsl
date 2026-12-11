// The RDP's upscaled drawing on the host GPU: one compute kernel for
// every primitive and state (`draw`), the native-pixel seed (`seed`) and
// a word fill (`fill`). The layout constants (P_*, S_*, F_*, K_*) are
// generated from `mod.rs` and prepended.
//
// `draw` runs one invocation per shadow pixel, in 8 x 8 workgroups; each
// walks, in command order, the primitives binned to its native 8 x 8
// tile, so every pixel sees its primitives in order and the blender /
// depth / coverage read-modify-writes need no fixed-function state.
// Everything is integer arithmetic, ported step by step from the
// software rasterizer (walk.rs, pixel.rs, tex.rs, tmem.rs); 64-bit
// intermediates go through the small `I64` helpers below.

struct Hdr {
    w: array<vec4<u32>, 8>,
}

@group(0) @binding(0) var<storage, read_write> heap: array<u32>;
@group(0) @binding(1) var<storage, read> prims: array<i32>;
@group(0) @binding(2) var<storage, read> states: array<u32>;
@group(0) @binding(3) var<storage, read> tmem: array<u32>;
@group(0) @binding(4) var<storage, read> bins: array<u32>;
@group(0) @binding(5) var<storage, read> bytes: array<u32>;
@group(0) @binding(6) var<uniform> hdr: Hdr;

fn hd(i: u32) -> u32 {
    return hdr.w[i >> 2u][i & 3u];
}

// ---------------------------------------------------------------- i64

// (low word, high word), two's complement.
fn i64_of(a: i32) -> vec2<u32> {
    return vec2<u32>(u32(a), select(0u, 0xFFFFFFFFu, a < 0));
}

fn i64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn i64_neg(a: vec2<u32>) -> vec2<u32> {
    return i64_add(vec2<u32>(~a.x, ~a.y), vec2<u32>(1u, 0u));
}

fn i64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return i64_add(a, i64_neg(b));
}

// Full 64-bit product of two unsigned words.
fn umul(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xFFFFu;
    let ah = a >> 16u;
    let bl = b & 0xFFFFu;
    let bh = b >> 16u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let mid = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    return vec2<u32>((ll & 0xFFFFu) | (mid << 16u), hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u));
}

// Signed 32 x 32 -> 64.
fn mul32(a: i32, b: i32) -> vec2<u32> {
    var p = umul(u32(a), u32(b));
    if (a < 0) {
        p.y = p.y - u32(b);
    }
    if (b < 0) {
        p.y = p.y - u32(a);
    }
    return p;
}

// 64 x signed 32, wrapping at 64 bits.
fn mul64(a: vec2<u32>, b: i32) -> vec2<u32> {
    var p = umul(a.x, u32(b));
    if (b < 0) {
        p.y = p.y - a.x;
    }
    p.y = p.y + a.y * u32(b);
    return p;
}

fn i64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        return vec2<u32>((a.x >> s) | (a.y << (32u - s)), u32(i32(a.y) >> s));
    }
    let hi = i32(a.y);
    return vec2<u32>(u32(hi >> min(s - 32u, 31u)), u32(hi >> 31u));
}

fn i64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
    }
    if (s >= 64u) {
        return vec2<u32>(0u, 0u);
    }
    return vec2<u32>(0u, a.x << (s - 32u));
}

fn i64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let ah = i32(a.y);
    let bh = i32(b.y);
    return ah < bh || (ah == bh && a.x < b.x);
}

fn i64_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return select(a, b, i64_lt(a, b));
}

fn i64_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return select(a, b, i64_lt(b, a));
}

// Bits 16..47 (a 16.16 product back to the lane).
fn mid32(a: vec2<u32>) -> i32 {
    return i32((a.x >> 16u) | (a.y << 16u));
}

// i32 floor division (Rust's div_euclid for a positive divisor).
fn floor_div(a: i32, b: i32) -> i32 {
    let q = a / b;
    return select(q, q - 1, (a % b) != 0 && (a < 0));
}

// -------------------------------------------------------------- state

var<private> sb: u32;
var<private> tmbase: u32;
var<private> rng: u32;

fn st(i: u32) -> u32 {
    return states[sb + i];
}

fn sti(i: u32) -> i32 {
    return i32(states[sb + i]);
}

fn bits64(lo: u32, hi: u32, n: u32, w: u32) -> u32 {
    let m = (1u << w) - 1u;
    if (n >= 32u) {
        return (hi >> (n - 32u)) & m;
    }
    if (n + w <= 32u) {
        return (lo >> n) & m;
    }
    return ((lo >> n) | (hi << (32u - n))) & m;
}

struct Modes {
    cycle: u32,
    persp: bool,
    detail: bool,
    sharpen: bool,
    lod: bool,
    tlut: bool,
    tlut_ia: bool,
    bilinear: bool,
    mid_texel: bool,
    bi_lerp0: bool,
    bi_lerp1: bool,
    convert_one: bool,
    key: bool,
    rgb_dither: u32,
    blend0: vec4<u32>,
    blend1: vec4<u32>,
    force_blend: bool,
    alpha_cvg_sel: bool,
    cvg_x_alpha: bool,
    z_mode: u32,
    cvg_dest: u32,
    color_on_cvg: bool,
    image_read: bool,
    z_update: bool,
    z_compare: bool,
    aa: bool,
    z_prim: bool,
    dither_alpha: bool,
    alpha_compare: bool,
}

fn modes() -> Modes {
    let lo = st(S_MODES);
    let hi = st(S_MODES + 1u);
    var m: Modes;
    m.cycle = bits64(lo, hi, 52u, 2u);
    m.persp = bits64(lo, hi, 51u, 1u) != 0u;
    m.detail = bits64(lo, hi, 50u, 1u) != 0u;
    m.sharpen = bits64(lo, hi, 49u, 1u) != 0u;
    m.lod = bits64(lo, hi, 48u, 1u) != 0u;
    m.tlut = bits64(lo, hi, 47u, 1u) != 0u;
    m.tlut_ia = bits64(lo, hi, 46u, 1u) != 0u;
    m.bilinear = bits64(lo, hi, 45u, 1u) != 0u;
    m.mid_texel = bits64(lo, hi, 44u, 1u) != 0u;
    m.bi_lerp0 = bits64(lo, hi, 43u, 1u) != 0u;
    m.bi_lerp1 = bits64(lo, hi, 42u, 1u) != 0u;
    m.convert_one = bits64(lo, hi, 41u, 1u) != 0u;
    m.key = bits64(lo, hi, 40u, 1u) != 0u;
    m.rgb_dither = bits64(lo, hi, 38u, 2u);
    m.blend0 = vec4<u32>(bits64(lo, hi, 30u, 2u), bits64(lo, hi, 26u, 2u), bits64(lo, hi, 22u, 2u), bits64(lo, hi, 18u, 2u));
    m.blend1 = vec4<u32>(bits64(lo, hi, 28u, 2u), bits64(lo, hi, 24u, 2u), bits64(lo, hi, 20u, 2u), bits64(lo, hi, 16u, 2u));
    m.force_blend = bits64(lo, hi, 14u, 1u) != 0u;
    m.alpha_cvg_sel = bits64(lo, hi, 13u, 1u) != 0u;
    m.cvg_x_alpha = bits64(lo, hi, 12u, 1u) != 0u;
    m.z_mode = bits64(lo, hi, 10u, 2u);
    m.cvg_dest = bits64(lo, hi, 8u, 2u);
    m.color_on_cvg = bits64(lo, hi, 7u, 1u) != 0u;
    m.image_read = bits64(lo, hi, 6u, 1u) != 0u;
    m.z_update = bits64(lo, hi, 5u, 1u) != 0u;
    m.z_compare = bits64(lo, hi, 4u, 1u) != 0u;
    m.aa = bits64(lo, hi, 3u, 1u) != 0u;
    m.z_prim = bits64(lo, hi, 2u, 1u) != 0u;
    m.dither_alpha = bits64(lo, hi, 1u, 1u) != 0u;
    m.alpha_compare = bits64(lo, hi, 0u, 1u) != 0u;
    return m;
}

// Combiner muxes of a cycle: (rgb a, b, c, d), (alpha a, b, c, d).
fn cmux(cyc: u32) -> array<vec4<u32>, 2> {
    let lo = st(S_COMBINE);
    let hi = st(S_COMBINE + 1u);
    if (cyc == 0u) {
        return array<vec4<u32>, 2>(
            vec4<u32>(bits64(lo, hi, 52u, 4u), bits64(lo, hi, 28u, 4u), bits64(lo, hi, 47u, 5u), bits64(lo, hi, 15u, 3u)),
            vec4<u32>(bits64(lo, hi, 44u, 3u), bits64(lo, hi, 12u, 3u), bits64(lo, hi, 41u, 3u), bits64(lo, hi, 9u, 3u)));
    }
    return array<vec4<u32>, 2>(
        vec4<u32>(bits64(lo, hi, 37u, 4u), bits64(lo, hi, 24u, 4u), bits64(lo, hi, 32u, 5u), bits64(lo, hi, 6u, 3u)),
        vec4<u32>(bits64(lo, hi, 21u, 3u), bits64(lo, hi, 3u, 3u), bits64(lo, hi, 18u, 3u), bits64(lo, hi, 0u, 3u)));
}

fn word_rgba(v: u32) -> vec4<i32> {
    return vec4<i32>(i32((v >> 24u) & 0xFFu), i32((v >> 16u) & 0xFFu), i32((v >> 8u) & 0xFFu), i32(v & 0xFFu));
}

fn rgba_word(c: vec4<i32>) -> u32 {
    return (u32(c.r) & 0xFFu) << 24u | (u32(c.g) & 0xFFu) << 16u | (u32(c.b) & 0xFFu) << 8u | (u32(c.a) & 0xFFu);
}

fn from_5551(v: u32) -> vec4<i32> {
    let r = (v >> 11u) & 0x1Fu;
    let g = (v >> 6u) & 0x1Fu;
    let b = (v >> 1u) & 0x1Fu;
    return vec4<i32>(i32((r << 3u) | (r >> 2u)), i32((g << 3u) | (g >> 2u)), i32((b << 3u) | (b >> 2u)), select(0, 0xFF, (v & 1u) != 0u));
}

fn from_ia16(v: u32) -> vec4<i32> {
    let i = i32((v >> 8u) & 0xFFu);
    return vec4<i32>(i, i, i, i32(v & 0xFFu));
}

// ---------------------------------------------------------------- TMEM

struct Tile {
    fmt: u32,
    size: u32,
    line: u32,
    tmem: u32,
    palette: u32,
    ct: bool,
    mt: bool,
    cs: bool,
    ms: bool,
    mask_t: u32,
    shift_t: u32,
    mask_s: u32,
    shift_s: u32,
    sl: u32,
    tl: u32,
    sh: u32,
    th: u32,
}

fn tile(i: u32) -> Tile {
    let b = S_TILES + (i & 7u) * 4u;
    let w0 = st(b);
    let w1 = st(b + 1u);
    let w2 = st(b + 2u);
    let w3 = st(b + 3u);
    var t: Tile;
    t.fmt = w0 & 7u;
    t.size = (w0 >> 3u) & 3u;
    t.line = (w0 >> 5u) & 0x1FFu;
    t.tmem = (w0 >> 14u) & 0x1FFu;
    t.palette = (w0 >> 23u) & 0xFu;
    t.ct = ((w0 >> 27u) & 1u) != 0u;
    t.mt = ((w0 >> 28u) & 1u) != 0u;
    t.cs = ((w0 >> 29u) & 1u) != 0u;
    t.ms = ((w0 >> 30u) & 1u) != 0u;
    t.mask_t = w1 & 0xFu;
    t.shift_t = (w1 >> 4u) & 0xFu;
    t.mask_s = (w1 >> 8u) & 0xFu;
    t.shift_s = (w1 >> 12u) & 0xFu;
    t.sl = w2 & 0xFFFFu;
    t.tl = w2 >> 16u;
    t.sh = w3 & 0xFFFFu;
    t.th = w3 >> 16u;
    return t;
}

fn tget(a: u32) -> u32 {
    let a2 = a & 0xFFFu;
    return (tmem[tmbase + (a2 >> 2u)] >> ((a2 & 3u) * 8u)) & 0xFFu;
}

fn tget16(a: u32) -> u32 {
    return (tget(a) << 8u) | tget(a + 1u);
}

fn tlut_entry(index: u32, bank: u32) -> u32 {
    return tget16(0x800u + ((index & 0xFFu) << 3u) + bank * 2u);
}

// (row address, swap) of tile row t.
fn trow(t: Tile, tt: u32, tlut: bool) -> vec2<u32> {
    var row = t.tmem * 8u + tt * t.line * 8u;
    if (tlut || t.size == 3u || t.fmt == 1u) {
        row = row & 0x7FFu;
    } else {
        row = row & 0xFFFu;
    }
    return vec2<u32>(row, select(0u, 4u, (tt & 1u) != 0u));
}

// Texel (s, t) of `t` decoded (tmem.rs `texel`).
fn texel(t: Tile, s: u32, tt: u32, tlut: bool, tlut_ia: bool, bank: u32) -> vec4<i32> {
    let rs = trow(t, tt, tlut);
    let row = rs.x;
    let swap = rs.y;
    let mask = select(0xFFFu, 0x7FFu, tlut);
    switch t.size {
        case 0u: {
            let b = tget(((row + (s >> 1u)) & mask) ^ swap);
            let n = select(b & 0xFu, b >> 4u, (s & 1u) == 0u);
            if (tlut) {
                let e = tlut_entry((t.palette << 4u) | n, bank);
                return select(from_5551(e), from_ia16(e), tlut_ia);
            }
            if (t.fmt == 3u) {
                let i0 = i32(n >> 1u);
                let i = (i0 << 5u) | (i0 << 2u) | (i0 >> 1u);
                return vec4<i32>(i, i, i, select(0, 0xFF, (n & 1u) != 0u));
            }
            if (t.fmt == 2u) {
                let i = i32((t.palette << 4u) | n);
                return vec4<i32>(i, i, i, i);
            }
            let i = i32((n << 4u) | n);
            return vec4<i32>(i, i, i, i);
        }
        case 1u: {
            let b = tget(((row + s) & mask) ^ swap);
            if (tlut) {
                let e = tlut_entry(b, bank);
                return select(from_5551(e), from_ia16(e), tlut_ia);
            }
            if (t.fmt == 3u) {
                let i = i32(b >> 4u) * 0x11;
                return vec4<i32>(i, i, i, i32(b & 0xFu) * 0x11);
            }
            let i = i32(b);
            return vec4<i32>(i, i, i, i);
        }
        case 2u: {
            if (t.fmt == 1u) {
                let u = i32(tget(((row + (s & ~1u)) & 0x7FFu) ^ swap));
                let v = i32(tget(((row + (s | 1u)) & 0x7FFu) ^ swap));
                let y = i32(tget((((row + s) & 0x7FFu) ^ swap) | 0x800u));
                return vec4<i32>(u, v, y, y);
            }
            let v = tget16(((row + (s << 1u)) & mask) ^ swap);
            if (tlut) {
                let e = tlut_entry(v >> 8u, bank);
                return select(from_5551(e), from_ia16(e), tlut_ia);
            }
            if (t.fmt == 3u || t.fmt == 4u) {
                return from_ia16(v);
            }
            return from_5551(v);
        }
        default: {
            let at = ((row + (s << 1u)) & 0x7FFu) ^ swap;
            let rg = tget16(at);
            let ba = tget16(at | 0x800u);
            return vec4<i32>(i32(rg >> 8u), i32(rg & 0xFFu), i32(ba >> 8u), i32(ba & 0xFFu));
        }
    }
}

// Copy mode's raw TMEM value (tmem.rs `raw16`).
fn raw16(t: Tile, s: u32, tt: u32, tlut: bool) -> u32 {
    let rs = trow(t, tt, tlut);
    let row = rs.x;
    let swap = rs.y;
    switch t.size {
        case 0u: {
            let b = tget((row + (s >> 1u)) ^ swap);
            let n = select(b & 0xFu, b >> 4u, (s & 1u) == 0u);
            if (tlut) {
                return tlut_entry((t.palette << 4u) | n, 0u);
            }
            let i = (n << 4u) | n;
            return (i << 8u) | i;
        }
        case 1u: {
            let b = tget((row + s) ^ swap);
            if (tlut) {
                return tlut_entry(b, 0u);
            }
            return (b << 8u) | b;
        }
        case 2u: {
            let v = tget16(((row + (s << 1u)) & 0xFFFu) ^ swap);
            if (tlut) {
                return tlut_entry(v >> 8u, 0u);
            }
            return v;
        }
        default: {
            return tget16(((row + (s << 1u)) & 0x7FFu) ^ swap);
        }
    }
}

// ------------------------------------------------------------- texture

// One axis of the tile pipeline: (integer texel, 5-bit fraction).
fn axis(c0: i32, shift: u32, lo: u32, hi: u32, clamp: bool) -> vec2<i32> {
    var c: i32;
    if (shift < 11u) {
        c = c0 >> shift;
    } else {
        c = c0 << (16u - shift);
    }
    c = c - (i32(lo) << 3u);
    if (clamp) {
        let mx = (i32(hi) - i32(lo)) << 3u;
        if (c < 0) {
            return vec2<i32>(0, 0);
        }
        if (c >= mx) {
            return vec2<i32>(max(mx, 0) >> 5u, 0);
        }
    }
    return vec2<i32>(c >> 5u, c & 0x1F);
}

fn wrap(c0: i32, mask: u32, mirror: bool) -> u32 {
    if (mask == 0u) {
        return u32(c0) & 0x3FFu;
    }
    let m = min(mask, 10u);
    var c = c0;
    if (mirror && ((c >> m) & 1) != 0) {
        c = ~c;
    }
    return u32(c) & ((1u << m) - 1u);
}

fn lerp3(t0: i32, ta: i32, tb: i32, fa: i32, fb: i32) -> i32 {
    return t0 + (((ta - t0) * fa + (tb - t0) * fb + 0x10) >> 5u);
}

// Perspective-correct S/T (tex.rs `persp`).
fn persp(s: i32, t: i32, w: i32) -> vec2<i32> {
    if (w <= 0) {
        return vec2<i32>(select(0x7FFF, -0x8000, s < 0), select(0x7FFF, -0x8000, t < 0));
    }
    let v = u32(w);
    let nbits = 32 - i32(countLeadingZeros(v));
    let e = nbits - 15;
    var m: u32;
    if (e >= 0) {
        m = v >> u32(e);
    } else {
        m = v << u32(-e);
    }
    let r = i32((1u << 30u) / m);
    let sh = 15 + e;
    let lo = i64_of(-0x8000);
    let hi = i64_of(0x7FFF);
    var ps = mul32(s, r);
    var pt = mul32(t, r);
    if (sh >= 0) {
        ps = i64_shr(ps, u32(sh));
        pt = i64_shr(pt, u32(sh));
    } else {
        ps = i64_shl(ps, u32(-sh));
        pt = i64_shl(pt, u32(-sh));
    }
    return vec2<i32>(i32(i64_min(i64_max(ps, lo), hi).x), i32(i64_min(i64_max(pt, lo), hi).x));
}

fn convert(t: vec4<i32>) -> vec4<i32> {
    let u = t.r - 0x80;
    let v = t.g - 0x80;
    let y = t.b;
    let k0 = sti(S_K);
    let k1 = sti(S_K + 1u);
    let k2 = sti(S_K + 2u);
    let k3 = sti(S_K + 3u);
    return vec4<i32>(y + ((k0 * v) >> 7u), y + ((k1 * u + k2 * v) >> 7u), y + ((k3 * u) >> 7u), t.a);
}

// (tile 0, tile 1, LOD fraction) (tex.rs `lod_tiles`).
fn lod_tiles(m: Modes, base: u32, levels: u32, dsx: i32, dtx: i32, dsy: i32, dty: i32) -> vec3<i32> {
    var lod = max(max(abs(dsx), abs(dtx)), max(abs(dsy), abs(dty)));
    lod = min(max(lod, sti(S_PRIM_MIN_LEVEL) << 1u), 0x7FFF);
    if (lod < 0x20) {
        var frac = 0;
        if (m.sharpen) {
            frac = (lod << 3u) - 0x100;
        } else if (m.detail) {
            frac = lod << 3u;
        }
        return vec3<i32>(i32(base & 7u), i32((base + 1u) & 7u), frac);
    }
    var level = (31 - i32(countLeadingZeros(u32(lod)))) - 5;
    var frac: i32;
    if (level >= i32(levels)) {
        level = i32(levels);
        frac = 0xFF;
    } else {
        frac = ((lod << 3u) >> u32(level)) - 0x100;
    }
    let first = base + u32(level) + select(0u, 1u, m.detail);
    return vec3<i32>(i32(first & 7u), i32((first + 1u) & 7u), frac);
}

// Shadow pixel of a frame-buffer texture binding `fb` (state words).
fn fb_fine(fb: u32, x: i32, y: i32) -> vec4<i32> {
    let n = i32(st(S_N));
    let lx = i32(st(fb + F_X0)) * n;
    let ly = i32(st(fb + F_Y0)) * n;
    let cx = clamp(x, lx, lx + i32(st(fb + F_W)) * n - 1);
    let cy = clamp(y, ly, ly + i32(st(fb + F_H)) * n - 1);
    let i = u32(cy) * st(fb + F_WIDTH) * u32(n) + u32(cx);
    if (i >= st(fb + F_LEN)) {
        return vec4<i32>(0, 0, 0, 0);
    }
    let v = heap[st(fb + F_OFF) + i];
    if (st(fb + F_SIZE) == 3u) {
        return word_rgba(v);
    }
    return from_5551(v & 0xFFFFu);
}

// The frame-buffer binding tile `t` reads (state word offset), or 0.
fn fb_for(t: Tile, m: Modes) -> u32 {
    if (m.tlut || t.fmt != 0u) {
        return 0u;
    }
    for (var k = 0u; k < 4u; k = k + 1u) {
        let fb = S_FB + k * F_WORDS;
        if (st(fb + F_VALID) != 0u && st(fb + F_TMEM) == t.tmem && st(fb + F_LINE) == t.line && st(fb + F_SIZE) == t.size) {
            return fb;
        }
    }
    return 0u;
}

fn fb_axis(c0: i32, shift: u32, lo: u32, mask: u32, mirror: bool, len: u32) -> i32 {
    var c: i32;
    if (shift < 11u) {
        c = c0 >> shift;
    } else {
        c = c0 << (16u - shift);
    }
    c = c - (i32(lo) << 3u);
    if (mask == 0u) {
        return clamp(c, 0, i32(len) * 32 - 1);
    }
    let i = i32(wrap(c >> 5u, mask, mirror));
    return clamp(i * 32 + (c & 31), 0, i32(len) * 32 - 1);
}

fn fb_sample(m: Modes, fb: u32, t: Tile, s: i32, tt: i32) -> vec4<i32> {
    let ps = fb_axis(s, t.shift_s, t.sl, t.mask_s, t.ms, st(fb + F_W));
    let pt = fb_axis(tt, t.shift_t, t.tl, t.mask_t, t.mt, st(fb + F_H));
    let n = i32(st(S_N));
    let fx = (i32(st(fb + F_X0)) * 32 + ps) * n;
    let fy = (i32(st(fb + F_Y0)) * 32 + pt) * n;
    let x = fx >> 5u;
    let xf = fx & 31;
    let y = fy >> 5u;
    let yf = fy & 31;
    if (!m.bilinear) {
        return fb_fine(fb, x + select(0, 1, xf >= 16), y + select(0, 1, yf >= 16));
    }
    let a = fb_fine(fb, x, y);
    let b = fb_fine(fb, x + 1, y);
    let c = fb_fine(fb, x, y + 1);
    let d = fb_fine(fb, x + 1, y + 1);
    let top = a * (32 - xf) + b * xf;
    let bot = c * (32 - xf) + d * xf;
    return (top * (32 - yf) + bot * yf + vec4<i32>(512)) >> vec4<u32>(10u);
}

// Filtered texel of tile `ti` at s10.5 (s, t) (tex.rs `sample`).
fn tex_sample(m: Modes, ti: u32, s: i32, tt: i32) -> vec4<i32> {
    let t = tile(ti);
    let a_s = axis(s, t.shift_s, t.sl, t.sh, t.cs || t.mask_s == 0u);
    let a_t = axis(tt, t.shift_t, t.tl, t.th, t.ct || t.mask_t == 0u);
    let s0 = wrap(a_s.x, t.mask_s, t.ms);
    let t0 = wrap(a_t.x, t.mask_t, t.mt);
    if (!m.bilinear) {
        return texel(t, s0, t0, m.tlut, m.tlut_ia, 0u);
    }
    let s1 = wrap(a_s.x + 1, t.mask_s, t.ms);
    let t1 = wrap(a_t.x + 1, t.mask_t, t.mt);
    let a = texel(t, s0, t0, m.tlut, m.tlut_ia, 0u);
    let b = texel(t, s1, t0, m.tlut, m.tlut_ia, 1u);
    let c = texel(t, s0, t1, m.tlut, m.tlut_ia, 2u);
    let d = texel(t, s1, t1, m.tlut, m.tlut_ia, 3u);
    let sf = a_s.y;
    let tf = a_t.y;
    if (m.mid_texel && sf == 0x10 && tf == 0x10) {
        return (a + b + c + d + vec4<i32>(2)) >> vec4<u32>(2u);
    }
    if (sf + tf < 0x20) {
        return vec4<i32>(lerp3(a.r, b.r, c.r, sf, tf), lerp3(a.g, b.g, c.g, sf, tf), lerp3(a.b, b.b, c.b, sf, tf), lerp3(a.a, b.a, c.a, sf, tf));
    }
    let fs = 0x20 - sf;
    let ft = 0x20 - tf;
    return vec4<i32>(lerp3(d.r, c.r, b.r, fs, ft), lerp3(d.g, c.g, b.g, fs, ft), lerp3(d.b, c.b, b.b, fs, ft), lerp3(d.a, c.a, b.a, fs, ft));
}

// ------------------------------------------------------------- pixel

fn noise() -> u32 {
    var r = rng;
    r = r ^ (r << 13u);
    r = r ^ (r >> 17u);
    r = r ^ (r << 5u);
    rng = r;
    return r;
}

fn shade_clamp(v: i32) -> i32 {
    let c = (v >> 16u) & 0x1FF;
    if ((c & 0x100) == 0) {
        return c;
    }
    return select(0, 0xFF, (c & 0x80) == 0);
}

fn wrap9(v: i32) -> i32 {
    let c = v & 0x1FF;
    return select(c, c - 0x200, c >= 0x180);
}

fn wrap9v(c: vec4<i32>) -> vec4<i32> {
    return vec4<i32>(wrap9(c.r), wrap9(c.g), wrap9(c.b), wrap9(c.a));
}

fn cc_eq(a: i32, b: i32, c: i32, d: i32) -> i32 {
    return wrap9((((a - b) * c) + (d << 8u) + 0x80) >> 8u);
}

struct Src {
    comb: vec4<i32>,
    t0: vec4<i32>,
    t1: vec4<i32>,
    prim: vec4<i32>,
    shade: vec4<i32>,
    env: vec4<i32>,
    key_center: vec4<i32>,
    key_scale: vec4<i32>,
    noise: i32,
    lod: i32,
    prim_lod: i32,
    k4: i32,
    k5: i32,
}

fn rgb_a(s: Src, i: u32) -> vec4<i32> {
    switch i {
        case 0u: { return s.comb; }
        case 1u: { return s.t0; }
        case 2u: { return s.t1; }
        case 3u: { return s.prim; }
        case 4u: { return s.shade; }
        case 5u: { return s.env; }
        case 6u: { return vec4<i32>(0x100); }
        case 7u: { return vec4<i32>(s.noise); }
        default: { return vec4<i32>(0); }
    }
}

fn rgb_b(s: Src, i: u32) -> vec4<i32> {
    switch i {
        case 0u: { return s.comb; }
        case 1u: { return s.t0; }
        case 2u: { return s.t1; }
        case 3u: { return s.prim; }
        case 4u: { return s.shade; }
        case 5u: { return s.env; }
        case 6u: { return s.key_center; }
        case 7u: { return vec4<i32>(s.k4); }
        default: { return vec4<i32>(0); }
    }
}

fn rgb_c(s: Src, i: u32) -> vec4<i32> {
    switch i {
        case 0u: { return s.comb; }
        case 1u: { return s.t0; }
        case 2u: { return s.t1; }
        case 3u: { return s.prim; }
        case 4u: { return s.shade; }
        case 5u: { return s.env; }
        case 6u: { return s.key_scale; }
        case 7u: { return vec4<i32>(s.comb.a); }
        case 8u: { return vec4<i32>(s.t0.a); }
        case 9u: { return vec4<i32>(s.t1.a); }
        case 10u: { return vec4<i32>(s.prim.a); }
        case 11u: { return vec4<i32>(s.shade.a); }
        case 12u: { return vec4<i32>(s.env.a); }
        case 13u: { return vec4<i32>(s.lod); }
        case 14u: { return vec4<i32>(s.prim_lod); }
        case 15u: { return vec4<i32>(s.k5); }
        default: { return vec4<i32>(0); }
    }
}

fn rgb_d(s: Src, i: u32) -> vec4<i32> {
    switch i {
        case 0u: { return s.comb; }
        case 1u: { return s.t0; }
        case 2u: { return s.t1; }
        case 3u: { return s.prim; }
        case 4u: { return s.shade; }
        case 5u: { return s.env; }
        case 6u: { return vec4<i32>(0x100); }
        default: { return vec4<i32>(0); }
    }
}

fn alpha_abd(s: Src, i: u32) -> i32 {
    switch i {
        case 0u: { return s.comb.a; }
        case 1u: { return s.t0.a; }
        case 2u: { return s.t1.a; }
        case 3u: { return s.prim.a; }
        case 4u: { return s.shade.a; }
        case 5u: { return s.env.a; }
        case 6u: { return 0x100; }
        default: { return 0; }
    }
}

fn alpha_c(s: Src, i: u32) -> i32 {
    switch i {
        case 0u: { return s.lod; }
        case 1u: { return s.t0.a; }
        case 2u: { return s.t1.a; }
        case 3u: { return s.prim.a; }
        case 4u: { return s.shade.a; }
        case 5u: { return s.env.a; }
        case 6u: { return s.prim_lod; }
        default: { return 0; }
    }
}

fn ccycle(s: Src, c: array<vec4<u32>, 2>) -> vec4<i32> {
    let a = rgb_a(s, c[0].x);
    let b = rgb_b(s, c[0].y);
    let cc = rgb_c(s, c[0].z);
    let d = rgb_d(s, c[0].w);
    return vec4<i32>(
        cc_eq(a.r, b.r, cc.r, d.r),
        cc_eq(a.g, b.g, cc.g, d.g),
        cc_eq(a.b, b.b, cc.b, d.b),
        cc_eq(alpha_abd(s, c[1].x), alpha_abd(s, c[1].y), alpha_c(s, c[1].z), alpha_abd(s, c[1].w)));
}

fn z_compress(z0: u32) -> u32 {
    let z = z0 & 0x3FFFFu;
    let ones = min(countLeadingZeros(~(z << 14u)), 7u);
    var mant: u32;
    if (ones < 7u) {
        mant = (z >> (6u - ones)) & 0x7FFu;
    } else {
        mant = z & 0x7FFu;
    }
    return (ones << 11u) | mant;
}

fn z_decompress(c: u32) -> u32 {
    let e = (c >> 11u) & 7u;
    let mant = c & 0x7FFu;
    if (e < 7u) {
        let prefix = (0x3FFFFu << (18u - e)) & 0x3FFFFu;
        return prefix | (mant << (6u - e));
    }
    return 0x3F800u | mant;
}

fn dz_encode(dz: u32) -> u32 {
    return 31u - countLeadingZeros(clamp(dz, 1u, 0xFFFFu));
}

fn depth_pass(mode: u32, front: bool, close: bool, mx: bool, overflow: bool) -> bool {
    if (mode == 3u) {
        return close;
    }
    if (mode == 2u) {
        return front || close;
    }
    return mx || front || (close && !overflow);
}

fn blend_color(sel: u32, pix: vec4<i32>, mem: vec4<i32>) -> vec4<i32> {
    switch sel {
        case 0u: { return pix; }
        case 1u: { return mem; }
        case 2u: { return word_rgba(st(S_BLEND)); }
        default: { return word_rgba(st(S_FOG)); }
    }
}

fn straight(p: vec4<i32>, mc: vec4<i32>, a0: i32, b0: i32) -> vec4<i32> {
    let a = a0 >> 3u;
    let b = b0 >> 3u;
    let rgb = clamp((p.rgb * a + mc.rgb * b + vec3<i32>(15)) / vec3<i32>(31), vec3<i32>(0), vec3<i32>(0xFF));
    return vec4<i32>(rgb, p.a);
}

fn key_alpha(c: vec4<i32>) -> i32 {
    var a = 0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let d = abs(c[i] - sti(S_KEY_CENTER + i));
        let v = ((d * sti(S_KEY_SCALE + i)) - sti(S_KEY_WIDTH + i)) >> 4u;
        a = max(a, clamp(v, 0, 0xFF));
    }
    return a;
}

// Interpolated lanes of the pixel: r g b a, s t w z.
struct Attr {
    c: vec4<i32>,
    q: vec4<i32>,
}

// Shade one 1/2-cycle pixel (pixel.rs `pixel`).
fn pixel(pb: u32, x: i32, y: i32, cvg0: u32, v: Attr) {
    let m = modes();
    let hw = st(S_HW);
    let idx = u32(y) * hw + u32(x);
    let cw = st(S_COFF) + idx;
    let csize = st(S_CSIZE);
    let flags = u32(prims[pb + P_KIND]) >> 8u;
    let tex_on = (flags & FL_TEX) != 0u;
    let shade_on = (flags & FL_SHADE) != 0u;
    let rect = (flags & FL_RECT) != 0u;
    var z: u32;
    var dz: u32;
    if (m.z_prim) {
        z = (st(S_PRIM_Z) & 0x7FFFu) << 3u;
        dz = st(S_PRIM_DZ);
    } else {
        z = u32(clamp(v.q.w >> 13u, 0, 0x3FFFF));
        let dxz = prims[pb + P_DX + 7u];
        let dyz = prims[pb + P_DY + 7u];
        let sum = i64_add(vec2<u32>(u32(abs(dxz)), 0u), vec2<u32>(u32(abs(dyz)), 0u));
        let s2 = i64_shr(mul64(sum, i32(st(S_N))), 13u);
        dz = select(min(s2.x, 0xFFFFu), 0xFFFFu, s2.y != 0u);
    }
    let dz_code = dz_encode(dz);
    // Memory colour + coverage.
    let mw = heap[cw];
    var mem = vec4<i32>(0, 0, 0, 0);
    var mem_cvg = 7;
    switch csize {
        case 2u: {
            let pv = mw & 0xFFFFu;
            let ch = vec3<u32>((pv >> 11u) & 0x1Fu, (pv >> 6u) & 0x1Fu, (pv >> 1u) & 0x1Fu) << vec3<u32>(3u);
            mem = vec4<i32>(vec3<i32>(ch), 0xFF);
            mem_cvg = i32(((pv & 1u) << 2u) | ((mw >> 16u) & 3u));
        }
        case 3u: {
            mem = word_rgba(mw);
            mem_cvg = mem.a >> 5u;
            mem.a = 0xFF;
        }
        case 1u: {
            let i = i32(mw & 0xFFu);
            mem = vec4<i32>(i, i, i, 0xFF);
        }
        default: {}
    }
    if (!m.image_read) {
        mem_cvg = 7;
    }
    let zw = st(S_ZOFF) + idx;
    var clear_mem = false;
    var late = false;
    var l_front = false;
    var l_close = false;
    var l_max = false;
    if (m.z_compare) {
        let zword = heap[zw];
        let zraw = zword & 0xFFFFu;
        let zmem = z_decompress(zraw >> 2u);
        let dz_mem = 1u << (((zraw & 3u) << 2u) | ((zword >> 16u) & 3u));
        let dz_max = i32(max(dz_mem, 1u << dz_code));
        let diff = i32(z) - i32(zmem);
        let front = diff < 0;
        let close = abs(diff) <= dz_max;
        let mx = zmem == 0x3FFFFu;
        if (m.z_mode < 2u && m.cvg_x_alpha) {
            late = true;
            l_front = front;
            l_close = close;
            l_max = mx;
        }
        let ok = late || depth_pass(m.z_mode, front, close, mx, mem_cvg + i32(cvg0) > 7);
        if (!ok) {
            return;
        }
        clear_mem = front && !close && m.z_mode != 3u;
    }
    var shade = vec4<i32>(0);
    if (shade_on) {
        shade = vec4<i32>(shade_clamp(v.c.r), shade_clamp(v.c.g), shade_clamp(v.c.b), shade_clamp(v.c.a));
    }
    var t0 = vec4<i32>(0);
    var t1 = vec4<i32>(0);
    var lod = 0;
    let two = m.cycle == 1u;
    if (tex_on) {
        let persp_on = m.persp && !rect;
        var st0: vec2<i32>;
        if (persp_on) {
            st0 = persp(v.q.x, v.q.y, v.q.z);
        } else {
            st0 = vec2<i32>(v.q.x >> 16u, v.q.y >> 16u);
        }
        var s = st0.x;
        var t = st0.y;
        let fs = s;
        let ft = t;
        if ((flags & FL_CLAMPED) != 0u) {
            s = clamp(s, prims[pb + P_CLAMP], prims[pb + P_CLAMP + 1u]);
            t = clamp(t, prims[pb + P_CLAMP + 2u], prims[pb + P_CLAMP + 3u]);
        }
        let ptile = (u32(prims[pb + P_KIND]) >> 20u) & 7u;
        let levels = (u32(prims[pb + P_KIND]) >> 16u) & 7u;
        var tile0 = ptile;
        var tile1 = (ptile + 1u) & 7u;
        if (m.lod) {
            let sx_q = v.q + vec4<i32>(prims[pb + P_DX + 4u], prims[pb + P_DX + 5u], prims[pb + P_DX + 6u], 0);
            let sy_q = v.q + vec4<i32>(prims[pb + P_DY + 4u], prims[pb + P_DY + 5u], prims[pb + P_DY + 6u], 0);
            var stx: vec2<i32>;
            var sty: vec2<i32>;
            if (persp_on) {
                stx = persp(sx_q.x, sx_q.y, sx_q.z);
                sty = persp(sy_q.x, sy_q.y, sy_q.z);
            } else {
                stx = vec2<i32>(sx_q.x >> 16u, sx_q.y >> 16u);
                sty = vec2<i32>(sy_q.x >> 16u, sy_q.y >> 16u);
            }
            let lt = lod_tiles(m, ptile, levels, stx.x - s, stx.y - t, sty.x - s, sty.y - t);
            tile0 = u32(lt.x);
            tile1 = u32(lt.y);
            lod = lt.z;
        }
        let uses = st(S_USES);
        var need0: bool;
        if (two) {
            need0 = (uses & 2u) != 0u || (m.convert_one && (uses & 4u) != 0u);
        } else {
            need0 = (uses & 1u) != 0u;
        }
        if (need0) {
            var raw0: vec4<i32>;
            let tl0 = tile(tile0);
            let fb0 = fb_for(tl0, m);
            if (fb0 != 0u) {
                raw0 = fb_sample(m, fb0, tl0, fs, ft);
            } else {
                raw0 = tex_sample(m, tile0, s, t);
            }
            t0 = select(convert(raw0), raw0, m.bi_lerp0);
        }
        if (!two) {
            t1 = t0;
        } else if ((uses & 4u) == 0u) {
            t1 = vec4<i32>(0);
        } else if (m.convert_one) {
            t1 = convert(t0);
        } else {
            var raw1: vec4<i32>;
            let tl1 = tile(tile1);
            let fb1 = fb_for(tl1, m);
            if (fb1 != 0u) {
                raw1 = fb_sample(m, fb1, tl1, fs, ft);
            } else {
                raw1 = tex_sample(m, tile1, s, t);
            }
            t1 = select(convert(raw1), raw1, m.bi_lerp1);
        }
    }
    var src: Src;
    src.comb = vec4<i32>(0);
    src.t0 = wrap9v(t0);
    src.t1 = wrap9v(t1);
    src.prim = word_rgba(st(S_PRIM));
    src.shade = shade;
    src.env = word_rgba(st(S_ENV));
    src.key_center = vec4<i32>(sti(S_KEY_CENTER), sti(S_KEY_CENTER + 1u), sti(S_KEY_CENTER + 2u), 0);
    src.key_scale = vec4<i32>(sti(S_KEY_SCALE), sti(S_KEY_SCALE + 1u), sti(S_KEY_SCALE + 2u), 0);
    src.noise = i32(noise() & 0xFFu);
    src.lod = lod;
    src.prim_lod = sti(S_PRIM_LOD_FRAC);
    src.k4 = sti(S_K + 4u);
    src.k5 = sti(S_K + 5u);
    var out: vec4<i32>;
    if (two) {
        src.comb = ccycle(src, cmux(0u));
        src.t0 = wrap9v(t1);
        src.t1 = wrap9v(t0);
        out = ccycle(src, cmux(1u));
    } else {
        out = ccycle(src, cmux(1u));
    }
    var pix = clamp(out, vec4<i32>(0), vec4<i32>(0xFF));
    if (m.key) {
        pix.a = key_alpha(pix);
    }
    if (m.alpha_compare) {
        var threshold: i32;
        if (m.dither_alpha) {
            threshold = i32(noise() & 0xFFu);
        } else {
            threshold = word_rgba(st(S_BLEND)).a;
        }
        if (pix.a < threshold) {
            return;
        }
    }
    var cvg = i32(cvg0);
    if (m.cvg_x_alpha) {
        cvg = (cvg * pix.a + 0x80) >> 8u;
        if (cvg == 0) {
            return;
        }
    }
    if (late && !depth_pass(m.z_mode, l_front, l_close, l_max, mem_cvg + cvg > 7)) {
        return;
    }
    var blend_a = pix.a;
    if (m.alpha_cvg_sel) {
        blend_a = min(cvg << 5u, 0xFF);
    }
    let mem_eff = select(mem_cvg, -1, clear_mem);
    let sum = mem_eff + cvg;
    let overflow = sum > 7;
    var new_cvg: i32;
    switch m.cvg_dest {
        case 0u: { new_cvg = select(sum, 7, overflow); }
        case 1u: { new_cvg = sum & 7; }
        case 2u: { new_cvg = 7; }
        default: { new_cvg = mem_cvg; }
    }
    var mem_a = 0;
    if (mem_eff >= 0) {
        mem_a = min((mem_eff + 1) << 5u, 0xFF);
    }
    let fog_a = word_rgba(st(S_FOG)).a;
    var p_in = pix;
    var last = m.blend0;
    if (two) {
        let s0 = m.blend0;
        var a: i32;
        switch s0.y {
            case 0u: { a = blend_a; }
            case 1u: { a = fog_a; }
            case 2u: { a = shade.a; }
            default: { a = 0; }
        }
        var b: i32;
        switch s0.w {
            case 0u: { b = 0xFF - a; }
            case 1u: { b = mem_a; }
            case 2u: { b = 0xFF; }
            default: { b = 0; }
        }
        p_in = straight(blend_color(s0.x, pix, mem), blend_color(s0.z, pix, mem), a, b);
        last = m.blend1;
    }
    var a: i32;
    switch last.y {
        case 0u: { a = blend_a; }
        case 1u: { a = fog_a; }
        case 2u: { a = shade.a; }
        default: { a = 0; }
    }
    var b: i32;
    switch last.w {
        case 0u: { b = 0xFF - a; }
        case 1u: { b = mem_a; }
        case 2u: { b = 0xFF; }
        default: { b = 0; }
    }
    let p = blend_color(last.x, p_in, mem);
    let mc = blend_color(last.z, p_in, mem);
    var color: vec4<i32>;
    if (m.force_blend) {
        color = straight(p, mc, a, b);
    } else if (m.aa && !overflow && !clear_mem) {
        let a5 = a >> 3u;
        let b5 = b >> 3u;
        let sab = a5 + b5;
        if (sab == 0) {
            color = p;
        } else {
            color = vec4<i32>(clamp((p.rgb * a5 + mc.rgb * b5) / vec3<i32>(sab), vec3<i32>(0), vec3<i32>(0xFF)), p.a);
        }
    } else {
        color = p;
    }
    let write_color = !(m.color_on_cvg && mem_cvg + cvg <= 7);
    switch csize {
        case 2u: {
            var nv: u32;
            if (write_color) {
                var d = -1;
                let k = u32(((y & 3) << 2u) | (x & 3));
                switch m.rgb_dither {
                    case 0u: { d = i32(MAGIC[k]); }
                    case 1u: { d = i32(BAYER[k]); }
                    case 2u: { d = i32(noise() & 7u); }
                    default: { d = -1; }
                }
                let c5 = color.rgb >> vec3<u32>(3u);
                let up = ((color.rgb & vec3<i32>(7)) > vec3<i32>(d)) & vec3<bool>(d >= 0);
                let q = select(c5, min(c5 + vec3<i32>(1), vec3<i32>(31)), up);
                nv = u32((q.r << 11u) | (q.g << 6u) | (q.b << 1u));
            } else {
                nv = mw & 0xFFFEu;
            }
            nv = nv | (u32(new_cvg >> 2u) & 1u);
            heap[cw] = nv | ((u32(new_cvg) & 3u) << 16u);
        }
        case 3u: {
            var nw = mw & 0xFFFFFF00u;
            if (write_color) {
                nw = (u32(color.r) << 24u) | (u32(color.g) << 16u) | (u32(color.b) << 8u);
            }
            heap[cw] = nw | ((u32(new_cvg) << 5u) & 0xFFu);
        }
        case 1u: {
            if (write_color) {
                heap[cw] = u32(color.r) & 0xFFu;
            }
        }
        default: {
            return;
        }
    }
    if (m.z_update) {
        let zc = (z_compress(z) << 2u) | (dz_code >> 2u);
        heap[zw] = (zc & 0xFFFFu) | ((dz_code & 3u) << 16u);
    }
}

const MAGIC = array<u32, 16>(0u, 6u, 1u, 7u, 4u, 2u, 5u, 3u, 3u, 5u, 2u, 4u, 7u, 1u, 6u, 0u);
const BAYER = array<u32, 16>(0u, 4u, 1u, 5u, 4u, 0u, 5u, 1u, 3u, 7u, 2u, 6u, 7u, 3u, 6u, 2u);

// Fill-mode store (raster.rs `fill_pixel`), lane = native column.
fn fill_pixel(x: i32, y: i32, lane: u32) {
    let idx = u32(y) * st(S_HW) + u32(x);
    let cw = st(S_COFF) + idx;
    let fill = st(S_FILL);
    switch st(S_CSIZE) {
        case 1u: {
            heap[cw] = (fill >> (24u - 8u * (lane & 3u))) & 0xFFu;
        }
        case 2u: {
            let v = select(fill & 0xFFFFu, fill >> 16u, (lane & 1u) == 0u);
            heap[cw] = v | (select(0u, 3u, (v & 1u) != 0u) << 16u);
        }
        case 3u: {
            heap[cw] = fill;
        }
        default: {}
    }
}

fn line_kept(y: i32) -> bool {
    return st(S_SC + 4u) == 0u || (((y & 1) != 0) == (st(S_SC + 5u) != 0u));
}

fn first_sample(x: vec2<u32>) -> i32 {
    return i32(i64_shr(i64_add(x, vec2<u32>(8191u, 0u)), 14u).x);
}

// A walked primitive (triangle or rectangle) at pixel (x, y).
fn walk_pixel(pb: u32, x: i32, y: i32, fill: bool) {
    let n = i32(st(S_N));
    if (!line_kept(y / n)) {
        return;
    }
    let yh = prims[pb + P_YH];
    let ym = prims[pb + P_YM];
    let yl = prims[pb + P_YL];
    let y_lo = max(yh, sti(S_SC + 1u));
    let y_hi = min(yl, sti(S_SC + 3u));
    if (y_lo >= y_hi || y < (y_lo >> 2u) || y > ((y_hi - 1) >> 2u)) {
        return;
    }
    let ystart = yh & ~3;
    let flags = u32(prims[pb + P_KIND]) >> 8u;
    let lft = (flags & FL_LFT) != 0u;
    let clip0 = i64_of(sti(S_SC) << 14u);
    let clip1 = i64_of(sti(S_SC + 2u) << 14u);
    let xh = i64_of(prims[pb + P_XH]);
    let xm = i64_of(prims[pb + P_XM]);
    let xl = i64_of(prims[pb + P_XL]);
    let dxh = prims[pb + P_DXH];
    let dxm = prims[pb + P_DXM];
    let dxl = prims[pb + P_DXL];
    var lo = vec4<i32>(0);
    var hi = vec4<i32>(0);
    var xs = 0x7FFFFFFF;
    var xe = -0x7FFFFFFF;
    for (var k = 0; k < 4; k = k + 1) {
        let ys = y * 4 + k;
        if (ys < y_lo || ys >= y_hi) {
            continue;
        }
        let d = ys - ystart;
        let xmaj = i64_add(xh, i64_shr(mul32(dxh, d), 2u));
        var xmin: vec2<u32>;
        if (ys < ym) {
            xmin = i64_add(xm, i64_shr(mul32(dxm, d), 2u));
        } else {
            xmin = i64_add(xl, i64_shr(mul32(dxl, ys - ym), 2u));
        }
        var l = select(xmin, xmaj, lft);
        var r = select(xmaj, xmin, lft);
        l = i64_max(l, clip0);
        r = i64_min(r, clip1);
        if (!i64_lt(l, r)) {
            continue;
        }
        let n0 = first_sample(l);
        let n1 = first_sample(r);
        if (n0 >= n1) {
            continue;
        }
        lo[k] = n0;
        hi[k] = n1;
        xs = min(xs, n0 >> 2u);
        xe = max(xe, (n1 - 1) >> 2u);
    }
    if (xs > xe) {
        return;
    }
    xs = max(xs, 0);
    xe = min(xe, i32(st(S_HW)) - 1);
    if (x < xs || x > xe) {
        return;
    }
    // Coverage (walk.rs `pixel_coverage` / `drawn_coverage`).
    var cvg = 0u;
    for (var k = 0; k < 4; k = k + 1) {
        let c = x * 4 + (k & 1);
        cvg = cvg + select(0u, 1u, c >= lo[k] && c < hi[k]);
        cvg = cvg + select(0u, 1u, c + 2 >= lo[k] && c + 2 < hi[k]);
    }
    if (fill) {
        if (cvg != 0u) {
            fill_pixel(x, y, u32(x / n));
        }
        return;
    }
    if (!modes().aa) {
        let c = x * 4;
        if (c < lo[0] || c >= hi[0]) {
            return;
        }
    }
    if (cvg == 0u) {
        return;
    }
    // The planes at this pixel: base + DaDe * lines, then DaDx from the
    // major edge's crossing of the scanline top.
    let lines = y - (ystart >> 2u);
    let xmaj_line = i64_add(xh, mul32(dxh, lines));
    var origin = xmaj_line;
    if ((flags & FL_INT_ORIGIN) != 0u) {
        origin = vec2<u32>(origin.x & 0xFFFF0000u, origin.y);
    }
    let nn = i64_sub(i64_of(x << 16u), origin);
    var a: Attr;
    var lane = array<i32, 8>();
    for (var i = 0u; i < 8u; i = i + 1u) {
        let at = prims[pb + P_BASE + i] + prims[pb + P_DE + i] * lines;
        lane[i] = at + mid32(mul64(nn, prims[pb + P_DX + i]));
    }
    a.c = vec4<i32>(lane[0], lane[1], lane[2], lane[3]);
    a.q = vec4<i32>(lane[4], lane[5], lane[6], lane[7]);
    pixel(pb, x, y, cvg, a);
}

// Copy-mode texture rectangle pixel (hires.rs `copy_rect`).
fn copy_pixel(pb: u32, x: i32, y: i32) {
    let n = i32(st(S_N));
    let flip = ((u32(prims[pb + P_KIND]) >> 8u) & FL_FLIP) != 0u;
    let dy = y - (prims[pb + R_XH + 1u] >> 2u) * n;
    let dx = x - (prims[pb + R_XH] >> 2u) * n;
    let s = prims[pb + R_XH + 2u];
    let t = prims[pb + R_XH + 3u];
    let dsdx = prims[pb + R_XH + 4u];
    let dtdy = prims[pb + R_XH + 5u];
    var ss: i32;
    var tt: i32;
    if (flip) {
        ss = s + floor_div(dsdx * dy, 32 * n);
        tt = t + floor_div(dtdy * dx, 128 * n);
    } else {
        ss = s + floor_div(dsdx * dx, 128 * n);
        tt = t + floor_div(dtdy * dy, 32 * n);
    }
    let tl = tile(u32(prims[pb + R_XH + 6u]));
    let m = modes();
    let si = wrap(axis(ss, tl.shift_s, tl.sl, tl.sh, tl.cs || tl.mask_s == 0u).x, tl.mask_s, tl.ms);
    let ti = wrap(axis(tt, tl.shift_t, tl.tl, tl.th, tl.ct || tl.mask_t == 0u).x, tl.mask_t, tl.mt);
    let cw = st(S_COFF) + u32(y) * st(S_HW) + u32(x);
    switch st(S_CSIZE) {
        case 2u: {
            let raw = raw16(tl, si, ti, m.tlut);
            if (m.alpha_compare && (raw & 1u) == 0u) {
                return;
            }
            heap[cw] = raw | (select(0u, 3u, (raw & 1u) != 0u) << 16u);
        }
        case 1u: {
            heap[cw] = raw16(tl, si, ti, m.tlut) >> 8u;
        }
        case 3u: {
            let c = texel(tl, si, ti, m.tlut, m.tlut_ia, 0u);
            if (m.alpha_compare && c.a == 0) {
                return;
            }
            heap[cw] = rgba_word(c);
        }
        default: {}
    }
}

fn hash(v0: u32) -> u32 {
    var v = v0 * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}

@compute @workgroup_size(8, 8, 1)
fn draw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let tx0 = hd(H_TX0);
    let ty0 = hd(H_TY0);
    let rw = hd(H_RW);
    let n = hd(H_N);
    let fx = (tx0 * n + wg.x) * 8u + li.x;
    let fy = (ty0 * n + wg.y) * 8u + li.y;
    if (fx >= hd(H_HW) || fy >= hd(H_HR)) {
        return;
    }
    let tile_i = (fx / (8u * n) - tx0) + (fy / (8u * n) - ty0) * rw;
    let base = hd(H_BINS);
    let first = bins[base + tile_i];
    let end = bins[base + tile_i + 1u];
    let list = base + hd(H_TILES) + 1u;
    let seed = hash(fx * 0x9E3779B1u ^ hash(fy ^ hd(H_FRAME)));
    for (var i = first; i < end; i = i + 1u) {
        let p = bins[list + i];
        let pb = p * P_WORDS;
        sb = u32(prims[pb + P_STATE]) * S_WORDS;
        tmbase = st(S_TMEM);
        rng = hash(seed ^ p) | 1u;
        let kind = u32(prims[pb + P_KIND]) & 0xFFu;
        let x = i32(fx);
        let y = i32(fy);
        // A target's rows / columns end at its own size.
        if (fx >= st(S_HW) || fy >= st(S_HR)) {
            continue;
        }
        switch kind {
            case 0u: {
                walk_pixel(pb, x, y, false);
            }
            case 1u: {
                walk_pixel(pb, x, y, true);
            }
            case 2u: {
                // Fill-mode area, fine inclusive bounds.
                if (x >= prims[pb + R_X0] && x <= prims[pb + R_X0 + 1u] && y >= prims[pb + R_X0 + 2u] && y <= prims[pb + R_X0 + 3u] && line_kept(y / i32(n))) {
                    fill_pixel(x, y, u32(x) / n);
                }
            }
            default: {
                if (x >= prims[pb + R_X0] && x <= prims[pb + R_X0 + 1u] && y >= prims[pb + R_X0 + 2u] && y <= prims[pb + R_X0 + 3u] && line_kept(y / i32(n))) {
                    copy_pixel(pb, x, y);
                }
            }
        }
    }
}

fn byte_at(i: u32) -> u32 {
    return (bytes[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
}

// Native pixels from the upload into their n x n blocks.
@compute @workgroup_size(64, 1, 1)
fn seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x + gid.y * 65535u * 64u;
    if (k >= hd(H_COUNT)) {
        return;
    }
    let b = hd(H_BPP);
    let w = hd(H_WIDTH);
    let n = hd(H_SN);
    let p = hd(H_FIRST) + k;
    let row = p / w;
    let x0 = p % w;
    if (row >= hd(H_ROWS)) {
        return;
    }
    let mb = hd(H_MEM) + k * b;
    var v: u32;
    switch b {
        case 1u: {
            v = byte_at(mb);
        }
        case 2u: {
            v = (byte_at(mb) << 8u) | byte_at(mb + 1u);
            if (hd(H_HAS_HID) != 0u) {
                v = v | ((byte_at(hd(H_HID) + k) & 3u) << 16u);
            }
        }
        default: {
            v = (byte_at(mb) << 24u) | (byte_at(mb + 1u) << 16u) | (byte_at(mb + 2u) << 8u) | byte_at(mb + 3u);
        }
    }
    let hw = w * n;
    let off = hd(H_OFF);
    for (var sy = 0u; sy < n; sy = sy + 1u) {
        let line = off + (row * n + sy) * hw + x0 * n;
        for (var sx = 0u; sx < n; sx = sx + 1u) {
            heap[line + sx] = v;
        }
    }
}

// `count` words from `off` on set to `value`.
@compute @workgroup_size(64, 1, 1)
fn fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x + gid.y * 65535u * 64u;
    if (k >= hd(H_COUNT)) {
        return;
    }
    heap[hd(H_OFF) + k] = hd(H_VALUE);
}

// `count` words from `src` to `off` (non-overlapping).
@compute @workgroup_size(64, 1, 1)
fn copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= hd(H_COUNT)) {
        return;
    }
    heap[hd(H_OFF) + k] = heap[hd(H_SRC) + k];
}

// ------------------------------------------------------------ scan-out
//
// The VI's scan-out of an upscaled shadow (vi.rs `scan_out_hi`): decode
// the area the window reaches, de-dither it, resample and gamma-correct
// it into the picture.

// Decode: shadow pixels from (V_X0, row of V_Y0) on, lines running on
// into the next image row as the VI reads memory (`Surface::decode_row`).
@compute @workgroup_size(8, 8, 1)
fn vi_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let hc = hd(V_HC);
    if (x >= hc || y >= hd(V_HR)) {
        return;
    }
    let w = hd(V_W);
    let h = hd(V_H);
    let n = hd(V_N);
    var yy = (hd(V_Y0) + (y / n) * hd(V_STEP)) * n + y % n;
    var xx = hd(V_X0) + x;
    var v = 0u;
    if (w > 0u) {
        yy = yy + (xx / w) * n;
        xx = xx % w;
        if (yy < h) {
            let p = heap[hd(V_SLOT) + yy * w + xx];
            let cvg = hd(V_DITHER) != 0u;
            switch hd(V_SIZE) {
                case 2u: {
                    let e = vec3<u32>((p >> 11u) & 31u, (p >> 6u) & 31u, (p >> 1u) & 31u);
                    let c = (e << vec3<u32>(3u)) | (e >> vec3<u32>(2u));
                    let full = cvg && (p & 1u) != 0u && ((p >> 16u) & 3u) == 3u;
                    v = (c.r << 16u) | (c.g << 8u) | c.b | (select(0u, 1u, full) << 24u);
                }
                case 3u: {
                    let full = cvg && ((p & 0xFFu) >> 5u) == 7u;
                    v = (p >> 8u) | (select(0u, 1u, full) << 24u);
                }
                default: {
                    v = (p & 0xFFu) * 0x010101u | (select(0u, 1u, cvg) << 24u);
                }
            }
        }
    }
    heap[hd(V_RAW) + y * hc + x] = v;
}

// De-dither (vi.rs `dedither_row`).
@compute @workgroup_size(8, 8, 1)
fn vi_dedither(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let w = hd(V_HC);
    let h = hd(V_HR);
    if (x >= w || y >= h) {
        return;
    }
    let src = hd(V_RAW);
    let c = heap[src + y * w + x];
    let o = hd(V_DED) + y * w + x;
    if ((c >> 24u) == 0u) {
        heap[o] = c & 0xFFFFFFu;
        return;
    }
    let rows = array<u32, 3>(max(y, 1u) - 1u, y, min(y + 1u, h - 1u));
    let xs = array<u32, 3>(max(x, 1u) - 1u, x, min(x + 1u, w - 1u));
    var nbs: array<u32, 9>;
    var flat = true;
    let cc = c & 0xFFFFFFu;
    for (var i = 0u; i < 3u; i = i + 1u) {
        for (var j = 0u; j < 3u; j = j + 1u) {
            let v = heap[src + rows[i] * w + xs[j]] & 0xFFFFFFu;
            nbs[i * 3u + j] = v;
            flat = flat && v == cc;
        }
    }
    if (flat) {
        heap[o] = cc;
        return;
    }
    var v = 0u;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let sh = 16u - 8u * k;
        let ci = i32((cc >> sh) & 0xFFu);
        var sum = 0;
        var cnt = 0;
        for (var i = 0u; i < 9u; i = i + 1u) {
            let nb = i32((nbs[i] >> sh) & 0xFFu);
            if (abs(nb - ci) <= 8) {
                sum = sum + nb;
                cnt = cnt + 1;
            }
        }
        v = v | (u32(sum / max(cnt, 1)) << sh);
    }
    heap[o] = v;
}

// Integer square root of i * 255 (the DAC's gamma curve).
fn gamma(i: u32) -> u32 {
    let v = i * 255u;
    var s = u32(sqrt(f32(v)));
    if (s * s > v) {
        s = s - 1u;
    }
    if ((s + 1u) * (s + 1u) <= v) {
        s = s + 1u;
    }
    return s;
}

// Resample into the picture (vi.rs `scan_out_hi`); rows of the other
// field are left alone.
@compute @workgroup_size(8, 8, 1)
fn vi_resample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let ow = hd(V_OW);
    if (ox >= ow || oy >= hd(V_OH)) {
        return;
    }
    let ns = hd(V_N);
    let n = i32(ns);
    let interlaced = hd(V_INTERLACED) != 0u;
    let field = i32(hd(V_FIELD));
    let v_start = i32(hd(V_VSTART));
    let hl = i32(hd(V_VREF)) + i32(oy / ns);
    let k = i32(oy % ns);
    let o = hd(V_OUT) + oy * ow + ox;
    if (hl < v_start || hl >= i32(hd(V_VEND))) {
        let d = hl - v_start;
        if (!interlaced || (((d % 2) + 2) % 2) == field) {
            heap[o] = 0u;
        }
        return;
    }
    if (interlaced && (hl - v_start) % 2 != field) {
        return;
    }
    let hc = hd(V_HC);
    let hr = hd(V_HR);
    let resample = hd(V_RESAMPLE) != 0u;
    let l = (hl - v_start) / 2;
    let p = select((hl - v_start) & 1, 0, interlaced);
    let y = (2 * n * i32(hd(V_YOFF)) + (2 * n * l + n * p + k) * i32(hd(V_YSCALE))) / 2;
    let sy = min(u32(y >> 10u), hr - 1u);
    let fy = select(0u, u32((y >> 5u) & 31), resample);
    let hpos = i32(hd(V_HREF)) + i32(ox / ns);
    if (hpos < i32(hd(V_HSTART)) || hpos >= i32(hd(V_HEND))) {
        heap[o] = 0u;
        return;
    }
    let lead = (i32(hd(V_HSTART)) - i32(hd(V_HREF))) * n;
    let last = i32(hc) - 1;
    let xv = n * i32(hd(V_XOFF)) + (i32(ox) - lead) * i32(hd(V_XSCALE));
    let sx = u32(clamp(xv >> 10u, 0, last));
    let fx = select(0u, u32((xv >> 5u) & 31), resample);
    let sx1 = min(sx + 1u, u32(last));
    let src = hd(V_SRC);
    let sy1 = min(sy + 1u, hr - 1u);
    let a = heap[src + sy * hc + sx];
    var c: u32;
    if (fx == 0u && fy == 0u) {
        c = a;
    } else {
        let b = heap[src + sy * hc + sx1];
        let cc = heap[src + sy1 * hc + sx];
        let d = heap[src + sy1 * hc + sx1];
        c = 0u;
        for (var q = 0u; q < 3u; q = q + 1u) {
            let sh = 8u * q;
            let top = ((a >> sh) & 0xFFu) * (32u - fx) + ((b >> sh) & 0xFFu) * fx;
            let bot = ((cc >> sh) & 0xFFu) * (32u - fx) + ((d >> sh) & 0xFFu) * fx;
            c = c | (((top * (32u - fy) + bot * fy) >> 10u) << sh);
        }
    }
    if (hd(V_GAMMA) != 0u) {
        c = (gamma((c >> 16u) & 0xFFu) << 16u) | (gamma((c >> 8u) & 0xFFu) << 8u) | gamma(c & 0xFFu);
    }
    heap[o] = c;
}
