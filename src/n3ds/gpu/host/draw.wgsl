// PICA200 fragment pipeline on the host GPU: one shader for every draw
// state. The state of each draw is a block of words in `states`
// (layout constants are prepended by `draw.rs`), every triangle a block
// in `tris` with its corner positions and the attribute planes the
// software rasterizer uses, so the arithmetic per fragment follows the
// software pipeline (`raster.rs` `Band::pixel`) step by step. Branches
// depend on the draw state only, so they are uniform per draw.

@group(0) @binding(0) var<storage, read> tris: array<u32>;
@group(0) @binding(1) var<storage, read> states: array<u32>;
@group(0) @binding(2) var<storage, read> luts: array<u32>;
@group(1) @binding(0) var tex0: texture_2d_array<f32>;
@group(1) @binding(1) var tex1: texture_2d_array<f32>;
@group(1) @binding(2) var tex2: texture_2d_array<f32>;

var<private> sb: u32;
var<private> tb: u32;
var<private> lb: u32;
// Combiner inputs 0..6 (primary, fragment primary / secondary, textures).
var<private> cin: array<vec4<u32>, 7>;
// Perspective-corrected attributes.
var<private> attr: array<f32, 18>;

fn S(i: u32) -> u32 { return states[sb + i]; }
fn Sf(i: u32) -> f32 { return bitcast<f32>(states[sb + i]); }
fn Si(i: u32) -> i32 { return bitcast<i32>(states[sb + i]); }
fn T(i: u32) -> f32 { return bitcast<f32>(tris[tb + i]); }
fn L(i: u32) -> u32 { return luts[lb + i]; }
fn bit(v: u32, b: u32) -> bool { return ((v >> b) & 1u) != 0u; }
fn fld(v: u32, lo: u32, n: u32) -> u32 { return (v >> lo) & ((1u << n) - 1u); }
fn sext(v: u32, n: u32) -> i32 { return bitcast<i32>(v << (32u - n)) >> (32u - n); }
fn ifloor(x: f32) -> i32 { return i32(floor(x)); }
fn iround(x: f32) -> i32 {
    if (x >= 0.0) { return i32(x + 0.5); }
    return -i32(-x + 0.5);
}
fn unpack(c: u32) -> vec4<u32> {
    return vec4<u32>(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u, c >> 24u);
}
fn to8(v: f32) -> u32 { return u32(clamp(v, 0.0, 1.0) * 255.0 + 0.5); }
fn test(func: u32, a: u32, b: u32) -> bool {
    switch (func & 7u) {
        case 0u: { return false; }
        case 1u: { return true; }
        case 2u: { return a == b; }
        case 3u: { return a != b; }
        case 4u: { return a < b; }
        case 5u: { return a <= b; }
        case 6u: { return a > b; }
        default: { return a >= b; }
    }
}

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) tri: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
    let tri = vi / 3u;
    let c = vi - tri * 3u;
    tb = tri * TRI_WORDS;
    let x = T(c * 2u);
    let y = T(c * 2u + 1u);
    sb = tris[tb + T_STATE] * STATE_WORDS;
    let w = f32(S(S_WIDTH));
    let h = f32(S(S_HEIGHT));
    // Window y is up; the image holds stored rows (flip: row 0 = top).
    var row = y;
    if (bit(S(S_FLAGS), F_FLIP)) { row = h - y; }
    var o: VOut;
    o.pos = vec4<f32>(x / w * 2.0 - 1.0, 1.0 - row / h * 2.0, 0.5, 1.0);
    o.tri = tri;
    return o;
}

// ---- textures -------------------------------------------------------

fn ub(u: u32) -> u32 { return S_TEX + u * TEX_WORDS; }

fn tload(u: u32, p: vec2<i32>, layer: u32, level: u32) -> vec4<u32> {
    var v = vec4<f32>(0.0);
    switch (u) {
        case 0u: { v = textureLoad(tex0, p, layer, level); }
        case 1u: { v = textureLoad(tex1, p, layer, level); }
        default: { v = textureLoad(tex2, p, layer, level); }
    }
    return vec4<u32>(round(v * 255.0));
}

fn rem_e(i: i32, n: i32) -> i32 {
    let r = i % n;
    return select(r, r + n, r < 0);
}

// Wrap modes: 0 edge, 1 border (-1), 2 repeat, 3 mirror.
fn wrap_i(i: i32, n: i32, mode: u32) -> i32 {
    switch (mode) {
        case 2u: {
            if ((n & (n - 1)) == 0) { return i & (n - 1); }
            return rem_e(i, n);
        }
        case 0u: { return clamp(i, 0, n - 1); }
        case 1u: {
            if (u32(i) < u32(n)) { return i; }
            return -1;
        }
        default: {
            let m = rem_e(i, 2 * n);
            if (m >= n) { return 2 * n - 1 - m; }
            return m;
        }
    }
}

// Texel (s, t) of a level; surfaces store rows the other way up.
fn texel(u: u32, layer: u32, level: u32, s: i32, t: i32, h: i32) -> vec4<u32> {
    let b = ub(u);
    var row = t;
    if (bit(S(b + U_FLAGS), 8u)) { row = i32(S(b + U_ROWOFF)) + h - 1 - t; }
    return tload(u, vec2<i32>(s, row), layer, level);
}

fn get4(u: u32, layer: u32, level: u32, x: i32, y: i32, h: i32) -> vec4<u32> {
    if (x < 0 || y < 0) { return unpack(S(ub(u) + U_BORDER)); }
    return texel(u, layer, level, x, y, h);
}

fn lerp4(a: vec4<u32>, b: vec4<u32>, w: u32) -> vec4<u32> {
    return (a * (256u - w) + b * w + vec4<u32>(128u)) >> vec4<u32>(8u);
}

fn sample_level(u: u32, layer: u32, level_in: u32, uu: f32, vv: f32, linear: bool) -> vec4<u32> {
    let b = ub(u);
    let fl = S(b + U_FLAGS);
    let level = min(level_in, S(b + U_LEVELS) - 1u);
    let w = i32(S(b + U_W) >> level);
    let h = i32(S(b + U_H) >> level);
    let ms = fld(fl, 4u, 2u);
    let mt = fld(fl, 6u, 2u);
    var s = uu * f32(w);
    var t = vv * f32(h);
    if (!linear) {
        return get4(u, layer, level, wrap_i(ifloor(s), w, ms), wrap_i(ifloor(t), h, mt), h);
    }
    s = s - 0.5;
    t = t - 0.5;
    let s0 = ifloor(s);
    let t0 = ifloor(t);
    let fs = u32(i32((s - f32(s0)) * 256.0));
    let ft = u32(i32((t - f32(t0)) * 256.0));
    let x0 = wrap_i(s0, w, ms);
    let x1 = wrap_i(s0 + 1, w, ms);
    let y0 = wrap_i(t0, h, mt);
    let y1 = wrap_i(t0 + 1, h, mt);
    let a = get4(u, layer, level, x0, y0, h);
    let bb = get4(u, layer, level, x1, y0, h);
    let c = get4(u, layer, level, x0, y1, h);
    let d = get4(u, layer, level, x1, y1, h);
    return lerp4(lerp4(a, c, ft), lerp4(bb, d, ft), fs);
}

fn sample(u: u32, layer: u32, uu: f32, vv: f32, has_lod: bool, lod_in: f32) -> vec4<u32> {
    let b = ub(u);
    let fl = S(b + U_FLAGS);
    let mag = bit(fl, 0u);
    let minl = bit(fl, 1u);
    let min_level = Sf(b + U_MINL);
    let max_level = Sf(b + U_MAXL);
    if (!has_lod) {
        return sample_level(u, layer, u32(max(min_level, 0.0)), uu, vv, mag);
    }
    var lod = lod_in + Sf(b + U_BIAS);
    if (lod <= 0.0) {
        return sample_level(u, layer, u32(max(min_level, 0.0)), uu, vv, mag);
    }
    let top = min(f32(S(b + U_LEVELS)) - 1.0, max_level);
    lod = clamp(lod, min_level, max(top, min_level));
    if (bit(fl, 2u)) {
        let l0 = f32(ifloor(lod));
        let f = u32((lod - l0) * 256.0);
        let a = sample_level(u, layer, u32(l0), uu, vv, minl);
        if (f == 0u || l0 >= top) { return a; }
        let c = sample_level(u, layer, u32(l0) + 1u, uu, vv, minl);
        return lerp4(a, c, f);
    }
    return sample_level(u, layer, u32(max(iround(lod), 0)), uu, vv, minl);
}

fn sample_cube(u: u32, x: f32, y: f32, z: f32) -> vec4<u32> {
    let ax = abs(x);
    let ay = abs(y);
    let az = abs(z);
    var face = 0u;
    var sc = 0.0;
    var tc = 0.0;
    var ma = 0.0;
    if (ax >= ay && ax >= az) {
        if (x >= 0.0) { face = 0u; sc = -z; } else { face = 1u; sc = z; }
        tc = y;
        ma = ax;
    } else if (ay >= az) {
        if (y >= 0.0) { face = 2u; tc = -z; } else { face = 3u; tc = z; }
        sc = x;
        ma = ay;
    } else {
        if (z >= 0.0) { face = 4u; sc = x; } else { face = 5u; sc = -x; }
        tc = y;
        ma = az;
    }
    if (ma == 0.0) { ma = 1.0; }
    return sample(u, face, (sc / ma + 1.0) * 0.5, (tc / ma + 1.0) * 0.5, false, 0.0);
}

// ---- procedural texture --------------------------------------------

fn pt_map12(base: u32, x: f32) -> f32 {
    let v = min(clamp(x, 0.0, 1.0) * 127.0, 126.999);
    let i = u32(v);
    let e = L(base + i);
    let value = f32(e & 0xFFFu) / 4096.0;
    let diff = f32(sext((e >> 12u) & 0xFFFu, 12u)) / 2048.0;
    return clamp(value + diff * (v - f32(i)), 0.0, 1.0);
}

fn pt_clamp(x: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: { return select(x, 0.0, x > 1.0); }
        case 2u: { return x - trunc(x); }
        case 3u: {
            let m = x - 2.0 * trunc(x / 2.0);
            return select(m, 2.0 - m, m > 1.0);
        }
        case 4u: { return select(0.0, 1.0, x > 0.5); }
        default: { return min(x, 1.0); }
    }
}

fn pt_shape(f: u32, u: f32, v: f32) -> f32 {
    var g = 0.0;
    switch (f) {
        case 0u: { g = u; }
        case 1u: { g = u * u; }
        case 2u: { g = v; }
        case 3u: { g = v * v; }
        case 4u: { g = (u + v) * 0.5; }
        case 5u: { g = (u * u + v * v) * 0.5; }
        case 6u: { g = sqrt(u * u + v * v); }
        case 7u: { g = min(u, v); }
        case 8u: { g = max(u, v); }
        default: { g = ((u + v) * 0.5 + sqrt(u * u + v * v)) * 0.5; }
    }
    return clamp(g, 0.0, 1.0);
}

fn pt_hash(a: i32, b: i32) -> f32 {
    let e = L(L_PT_NOISE + (u32((a * 31) ^ (b * 17)) & 127u));
    return f32(e & 0xFFFu) / 4096.0 * 2.0 - 1.0;
}

fn pt_noise(x: f32, y: f32) -> f32 {
    let fx0 = floor(x);
    let fy0 = floor(y);
    let fx = x - fx0;
    let fy = y - fy0;
    let ix = i32(fx0);
    let iy = i32(fy0);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = pt_hash(ix, iy) + (pt_hash(ix + 1, iy) - pt_hash(ix, iy)) * sx;
    let b = pt_hash(ix, iy + 1) + (pt_hash(ix + 1, iy + 1) - pt_hash(ix, iy + 1)) * sx;
    return a + (b - a) * sy;
}

fn pt_color(f: f32) -> vec4<f32> {
    let width = S(S_PT + 9u);
    let pos = f32(S(S_PT + 10u)) + f * f32(width - 1u);
    let i = min(u32(pos), 255u);
    let frac = pos - f32(i);
    let c = unpack(L(L_PT_COLOR + i));
    let dw = L(L_PT_DIFF + i);
    var o = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let d = f32(sext((dw >> (8u * k)) & 255u, 8u));
        o[k] = clamp(f32(c[k]) + 2.0 * d * frac, 0.0, 255.0);
    }
    return o;
}

fn pt_shift(x: f32, other: f32, mode: u32) -> f32 {
    let odd = (i32(floor(other)) & 1) == 1;
    if (mode == 1u && odd) { return x + 0.5; }
    if (mode == 2u && !odd) { return x + 0.5; }
    return x;
}

fn proctex(u_in: f32, v_in: f32) -> vec4<u32> {
    let p = S(S_PT);
    var u = abs(u_in);
    var v = abs(v_in);
    if (bit(p, 15u)) {
        let n = pt_noise(u * Sf(S_PT + 5u) + Sf(S_PT + 3u), v * Sf(S_PT + 6u) + Sf(S_PT + 4u));
        u = abs(u + Sf(S_PT + 1u) * n);
        v = abs(v + Sf(S_PT + 2u) * n);
    }
    let su = pt_shift(u, v, fld(p, 16u, 2u));
    let sv = pt_shift(v, u, fld(p, 18u, 2u));
    let cu = pt_clamp(su, fld(p, 0u, 3u));
    let cv = pt_clamp(sv, fld(p, 3u, 3u));
    let rgb = pt_color(pt_map12(L_PT_RGB, pt_shape(fld(p, 6u, 4u), cu, cv)));
    var a = rgb.w;
    if (bit(p, 14u)) {
        a = pt_color(pt_map12(L_PT_ALPHA, pt_shape(fld(p, 10u, 4u), cu, cv))).w;
    }
    return vec4<u32>(u32(rgb.x), u32(rgb.y), u32(rgb.z), u32(a));
}

// ---- fragment lighting ----------------------------------------------

// Difference: bit 23 sign, bits 12-22 magnitude (not two's complement).
fn lut_entry(e: u32, frac: f32) -> f32 {
    let m = i32((e >> 12u) & 0x7FFu);
    let d = select(m, -m, (e & 0x800000u) != 0u);
    return f32(e & 0xFFFu) / 4096.0 + f32(d) / 2048.0 * frac;
}

fn lut_lookup(t: u32, x: f32, absm: bool) -> f32 {
    let base = L_LIGHT + t * 256u;
    if (absm) {
        let v = min(abs(x) * 256.0, 255.999);
        let i = u32(v);
        return lut_entry(L(base + i), v - f32(i));
    }
    let v = clamp(x * 128.0, -128.0, 127.999);
    let i = ifloor(v);
    return lut_entry(L(base + u32(i & 255)), v - f32(i));
}

fn v3(i: u32) -> vec3<f32> { return vec3<f32>(Sf(i), Sf(i + 1u), Sf(i + 2u)); }
fn dot3(a: vec3<f32>, b: vec3<f32>) -> f32 { return a.x * b.x + a.y * b.y + a.z * b.z; }
fn len3(a: vec3<f32>) -> f32 { return sqrt(dot3(a, a)); }
fn norm3(a: vec3<f32>) -> vec3<f32> {
    let l = len3(a);
    if (l > 0.0) { return a * (1.0 / l); }
    return a;
}
fn cross3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let uv = cross3(u, v);
    let uuv = cross3(u, uv);
    return v + 2.0 * (q.w * uv + uuv);
}

// Input k (0 D0, 1 D1, 2 SP, 3 FR, 4 RB, 5 RG, 6 RR): select | abs << 4 |
// enabled << 5, then its scale.
fn lin_word(k: u32) -> u32 { return S(S_LIGHT + 5u + 2u * k); }
fn lin_scale(k: u32) -> f32 { return Sf(S_LIGHT + 6u + 2u * k); }
fn lin_on(k: u32) -> bool { return bit(lin_word(k), 5u); }

struct Lit {
    prim: vec4<f32>,
    sec: vec4<f32>,
};

fn shade_light(q_in: vec4<f32>, view: vec3<f32>) -> Lit {
    let gf = S(S_LIGHT + 1u);
    var q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let ql = sqrt(q_in.x * q_in.x + q_in.y * q_in.y + q_in.z * q_in.z + q_in.w * q_in.w);
    if (ql > 0.0) { q = q_in / ql; }
    var n_local = vec3<f32>(0.0, 0.0, 1.0);
    var t_local = vec3<f32>(1.0, 0.0, 0.0);
    let bump_mode = fld(gf, 12u, 2u);
    if (bump_mode != 0u) {
        let c = cin[3u + fld(gf, 7u, 2u)];
        var v = vec3<f32>(f32(c.x) / 127.5 - 1.0, f32(c.y) / 127.5 - 1.0, f32(c.z) / 127.5 - 1.0);
        if (bump_mode == 1u) {
            if (bit(gf, 14u)) { v.z = sqrt(max(1.0 - v.x * v.x - v.y * v.y, 0.0)); }
            n_local = v;
        } else if (bump_mode == 2u) {
            t_local = v;
        }
    }
    let n = norm3(rotate(q, n_local));
    var t = vec3<f32>(0.0);
    if (bit(gf, 15u)) { t = norm3(rotate(q, t_local)); }
    let v = norm3(view);
    let shadow_enable = bit(gf, 0u);
    var shadow = vec4<f32>(1.0);
    if (shadow_enable) {
        let c = cin[3u + fld(gf, 9u, 2u)];
        shadow = vec4<f32>(f32(c.x) / 255.0, f32(c.y) / 255.0, f32(c.z) / 255.0, f32(c.w) / 255.0);
        if (bit(gf, 5u)) { shadow = vec4<f32>(1.0) - shadow; }
    }
    var prim = v3(S_LIGHT + 2u);
    var sec = vec3<f32>(0.0);
    var alpha = vec2<f32>(1.0, 1.0);
    let count = S(S_LIGHT);
    let rr_only = bit(gf, 16u);
    for (var k = 0u; k < count; k = k + 1u) {
        let lb0 = S_LIGHTS + k * LIGHT_WORDS;
        let lf = S(lb0 + 18u);
        let id = fld(lf, 0u, 3u);
        var lv = v3(lb0 + 12u);
        if (!bit(lf, 4u)) { lv = lv + view; }
        let dist = len3(lv);
        if (dist > 0.0) { lv = lv * (1.0 / dist); }
        let hv_raw = lv + v;
        let h = norm3(hv_raw);
        let ln = dot3(lv, n);
        let spot_neg = v3(lb0 + 15u);
        // The seven LUT inputs.
        var dots: array<f32, 7>;
        for (var i = 0u; i < 7u; i = i + 1u) {
            let sel = fld(lin_word(i), 0u, 3u);
            var d = 0.0;
            switch (sel) {
                case 0u: { d = dot3(n, h); }
                case 1u: { d = dot3(v, h); }
                case 2u: { d = dot3(n, v); }
                case 3u: { d = ln; }
                case 4u: { d = dot3(lv, spot_neg); }
                default: {
                    let hp = h - n * dot3(h, n);
                    let m = len3(hp);
                    if (m > 0.0) { d = dot3(hp, t) / m; }
                }
            }
            dots[i] = d;
        }
        var spot = 1.0;
        if (bit(lf, 9u) && lin_on(2u)) {
            spot = lut_lookup(LUT_SP + id, dots[2], bit(lin_word(2u), 4u)) * lin_scale(2u);
        }
        var da = 1.0;
        if (bit(lf, 10u)) {
            let x = clamp(Sf(lb0 + 19u) + Sf(lb0 + 20u) * dist, 0.0, 1.0);
            da = lut_lookup(LUT_DA + id, x, true);
        }
        let atten = spot * da;
        let shadow_on = shadow_enable && bit(lf, 8u);
        var sp = vec3<f32>(1.0);
        var ss = vec3<f32>(1.0);
        if (shadow_on && bit(gf, 3u)) { sp = shadow.xyz; }
        if (shadow_on && bit(gf, 4u)) { ss = shadow.xyz; }
        var diff = max(ln, 0.0);
        if (bit(lf, 5u)) { diff = abs(ln); }
        var geo = 1.0;
        if (bit(lf, 6u) || bit(lf, 7u)) {
            let hh = dot3(hv_raw, hv_raw) * 0.25;
            if (hh > 0.0) { geo = min(max(ln, 0.0) / hh, 1.0e4); } else { geo = 0.0; }
        }
        var d0 = 1.0;
        if (lin_on(0u)) { d0 = lut_lookup(LUT_D0, dots[0], bit(lin_word(0u), 4u)) * lin_scale(0u); }
        var d1 = 1.0;
        if (lin_on(1u)) { d1 = lut_lookup(LUT_D1, dots[1], bit(lin_word(1u), 4u)) * lin_scale(1u); }
        var rr = 1.0;
        if (lin_on(6u)) { rr = lut_lookup(LUT_RR, dots[6], bit(lin_word(6u), 4u)) * lin_scale(6u); }
        var rg = 1.0;
        if (lin_on(5u)) { rg = lut_lookup(LUT_RG, dots[5], bit(lin_word(5u), 4u)) * lin_scale(5u); } else if (rr_only) { rg = rr; }
        var rb = 1.0;
        if (lin_on(4u)) { rb = lut_lookup(LUT_RB, dots[4], bit(lin_word(4u), 4u)) * lin_scale(4u); } else if (rr_only) { rb = rr; }
        let g0 = select(1.0, geo, bit(lf, 6u));
        let g1 = select(1.0, geo, bit(lf, 7u));
        var clampv = 1.0;
        if (bit(gf, 11u) && ln <= 0.0) { clampv = 0.0; }
        let refl = vec3<f32>(rr, rg, rb);
        let s0 = v3(lb0) ;
        let s1 = v3(lb0 + 3u);
        let dif = v3(lb0 + 6u);
        let amb = v3(lb0 + 9u);
        for (var c = 0u; c < 3u; c = c + 1u) {
            prim[c] = prim[c] + (amb[c] + dif[c] * diff * sp[c]) * atten;
            let x0 = s0[c] * d0 * g0;
            let x1 = s1[c] * refl[c] * d1 * g1;
            sec[c] = sec[c] + (x0 + x1) * clampv * atten * ss[c];
        }
        let fresnel = fld(gf, 1u, 2u);
        if (k + 1u == count && fresnel != 0u && lin_on(3u)) {
            var f = lut_lookup(LUT_FR, dots[3], bit(lin_word(3u), 4u)) * lin_scale(3u);
            if (shadow_enable && bit(gf, 6u)) { f = f * shadow.w; }
            if ((fresnel & 1u) != 0u) { alpha.x = f; }
            if ((fresnel & 2u) != 0u) { alpha.y = f; }
        }
    }
    var o: Lit;
    o.prim = clamp(vec4<f32>(prim, alpha.x), vec4<f32>(0.0), vec4<f32>(1.0));
    o.sec = clamp(vec4<f32>(sec, alpha.y), vec4<f32>(0.0), vec4<f32>(1.0));
    return o;
}

// ---- combiners ------------------------------------------------------

fn csrc(id: u32, slot: u32, s2: u32, first: bool, prev: vec4<u32>, buf: vec4<u32>, color: vec4<u32>) -> vec4<u32> {
    if (id <= 6u) { return cin[id]; }
    if (id == 13u) { return buf; }
    if (id == 14u) { return color; }
    if (id == 15u) {
        if (!first) { return prev; }
        // First stage: "previous" reads the third source.
        if (slot == 2u) { return vec4<u32>(0u); }
        if (s2 <= 6u) { return cin[s2]; }
        if (s2 == 14u) { return color; }
    }
    return vec4<u32>(0u);
}

fn op_rgb(op: u32, c: vec4<u32>) -> vec3<i32> {
    let v = vec4<i32>(c);
    switch (op) {
        case 0u: { return v.xyz; }
        case 1u: { return vec3<i32>(255) - v.xyz; }
        case 2u: { return vec3<i32>(v.w); }
        case 3u: { return vec3<i32>(255 - v.w); }
        case 4u: { return vec3<i32>(v.x); }
        case 5u: { return vec3<i32>(255 - v.x); }
        case 8u: { return vec3<i32>(v.y); }
        case 9u: { return vec3<i32>(255 - v.y); }
        case 12u: { return vec3<i32>(v.z); }
        case 13u: { return vec3<i32>(255 - v.z); }
        default: { return v.xyz; }
    }
}

fn op_a(op: u32, c: vec4<u32>) -> i32 {
    let v = vec4<i32>(c);
    switch (op & 7u) {
        case 0u: { return v.w; }
        case 1u: { return 255 - v.w; }
        case 2u: { return v.x; }
        case 3u: { return 255 - v.x; }
        case 4u: { return v.y; }
        case 5u: { return 255 - v.y; }
        case 6u: { return v.z; }
        default: { return 255 - v.z; }
    }
}

fn comb1(f: u32, a: i32, b: i32, c: i32) -> i32 {
    var v = a;
    switch (f) {
        case 1u: { v = a * b / 255; }
        case 2u: { v = a + b; }
        case 3u: { v = a + b - 128; }
        case 4u: { v = (a * c + b * (255 - c)) / 255; }
        case 5u: { v = a - b; }
        case 8u: { v = a * b / 255 + c; }
        case 9u: { v = min(a + b, 255) * c / 255; }
        default: { v = a; }
    }
    return clamp(v, 0, 255);
}

fn nargs(f: u32) -> u32 {
    if (f == 0u) { return 1u; }
    if (f <= 3u || f == 5u || f == 6u || f == 7u) { return 2u; }
    return 3u;
}

fn combine(inputs_prev: vec4<u32>) -> vec4<u32> {
    var prev = vec4<u32>(0u);
    var buf = vec4<u32>(0u);
    var next = unpack(S(S_COMB));
    let upd = S(S_COMB + 1u);
    let nstages = S(S_COMB + 2u);
    for (var k = 0u; k < nstages; k = k + 1u) {
        let base = S_STAGES + k * 4u;
        let sw = S(base);
        let ow = S(base + 1u);
        let fw = S(base + 2u);
        let color = unpack(S(base + 3u));
        let first = k == 0u;
        let fr = fld(fw, 0u, 4u);
        let fa = fld(fw, 8u, 4u);
        let s2r = fld(sw, 8u, 4u);
        let s2a = fld(sw, 24u, 4u);
        let nr = nargs(fr);
        let na = nargs(fa);
        let a0 = op_rgb(fld(ow, 0u, 4u), csrc(fld(sw, 0u, 4u), 0u, s2r, first, prev, buf, color));
        var a1 = vec3<i32>(0);
        var a2 = vec3<i32>(0);
        if (nr > 1u) { a1 = op_rgb(fld(ow, 4u, 4u), csrc(fld(sw, 4u, 4u), 1u, s2r, first, prev, buf, color)); }
        if (nr > 2u) { a2 = op_rgb(fld(ow, 8u, 4u), csrc(s2r, 2u, s2r, first, prev, buf, color)); }
        let b0 = op_a(fld(ow, 16u, 4u), csrc(fld(sw, 16u, 4u), 0u, s2a, first, prev, buf, color));
        var b1 = 0;
        var b2 = 0;
        if (na > 1u) { b1 = op_a(fld(ow, 20u, 4u), csrc(fld(sw, 20u, 4u), 1u, s2a, first, prev, buf, color)); }
        if (na > 2u) { b2 = op_a(fld(ow, 24u, 4u), csrc(s2a, 2u, s2a, first, prev, buf, color)); }
        var rgb = vec3<i32>(0);
        if (fr == 6u || fr == 7u) {
            var s = 0;
            for (var c = 0u; c < 3u; c = c + 1u) {
                s = s + (a0[c] * 2 - 255) * (a1[c] * 2 - 255);
            }
            rgb = vec3<i32>(clamp(s / 255, 0, 255));
        } else {
            rgb = vec3<i32>(comb1(fr, a0.x, a1.x, a2.x), comb1(fr, a0.y, a1.y, a2.y), comb1(fr, a0.z, a1.z, a2.z));
        }
        var out = vec4<u32>(vec3<u32>(rgb), 0u);
        if (fr == 7u) { out.w = u32(rgb.x); } else { out.w = u32(comb1(fa, b0, b1, b2)); }
        let scr = fld(fw, 16u, 2u);
        let sca = fld(fw, 24u, 2u);
        if (scr != 0u) {
            let s = min(scr, 2u);
            out = vec4<u32>(min(out.xyz << vec3<u32>(s), vec3<u32>(255u)), out.w);
        }
        if (sca != 0u) { out.w = min(out.w << min(sca, 2u), 255u); }
        // The buffer: stage k's output reaches stage k + 2.
        var after = next;
        if (k < 4u) {
            if (bit(upd, k)) { after = vec4<u32>(out.xyz, after.w); }
            if (bit(upd, 8u + k)) { after.w = out.w; }
        }
        buf = next;
        next = after;
        prev = out;
    }
    return prev;
}

// ---- fog ------------------------------------------------------------

fn fog_apply(c: vec4<u32>, z_in: f32) -> vec4<u32> {
    let fw = S(S_FOG);
    var z = z_in;
    if (bit(fw, 8u)) { z = 1.0 - z; }
    var f = 0.0;
    if ((fw & 7u) == 1u) {
        f = floor(clamp(Sf(S_FOG + 2u) * z + Sf(S_FOG + 3u), 0.0, 1.0) * 256.0) / 256.0;
    } else {
        let x = clamp(z * 128.0, 0.0, 127.999);
        let i = u32(x);
        let e = L(L_FOG + i);
        let value = f32((e >> 13u) & 0x7FFu) / 2048.0;
        let diff = f32(sext(e & 0x1FFFu, 13u)) / 2048.0;
        f = clamp(value + diff * (x - f32(i)), 0.0, 1.0);
    }
    let fc = unpack(S(S_FOG + 1u));
    var o = c;
    for (var k = 0u; k < 3u; k = k + 1u) {
        o[k] = u32(clamp(f * f32(c[k]) + (1.0 - f) * f32(fc[k]) + 0.5, 0.0, 255.0));
    }
    return o;
}

// ---- output -----------------------------------------------------------

fn x5(v: u32) -> u32 { return (v << 3u) | (v >> 2u); }
fn x6(v: u32) -> u32 { return (v << 2u) | (v >> 4u); }

// What the target's format can hold of `c`.
fn quantize(c: vec4<u32>, fmt: u32) -> vec4<u32> {
    switch (fmt) {
        case 1u: { return vec4<u32>(c.xyz, 255u); }
        case 2u: { return vec4<u32>(x5(c.x >> 3u), x6(c.y >> 2u), x5(c.z >> 3u), 255u); }
        case 3u: { return vec4<u32>(x5(c.x >> 3u), x5(c.y >> 3u), x5(c.z >> 3u), (c.w >> 7u) * 255u); }
        case 4u: { return (c >> vec4<u32>(4u)) * 17u; }
        default: { return c; }
    }
}

// ---- blending / logic ops against a zero destination ----------------
// (COLORBUFFER_READ off: the software pipeline blends with 0 and writes
// 0 into masked channels.)

fn bfactor(f: u32, c: u32, s: vec4<u32>, k: vec4<u32>) -> i32 {
    let sc = i32(s[c]);
    let sa = i32(s.w);
    switch (f) {
        case 0u: { return 0; }
        case 1u: { return 255; }
        case 2u: { return sc; }
        case 3u: { return 255 - sc; }
        case 4u: { return 0; }
        case 5u: { return 255; }
        case 6u: { return sa; }
        case 7u: { return 255 - sa; }
        case 8u: { return 0; }
        case 9u: { return 255; }
        case 10u: { return i32(k[c]); }
        case 11u: { return 255 - i32(k[c]); }
        case 12u: { return i32(k.w); }
        case 13u: { return 255 - i32(k.w); }
        case 14u: {
            if (c == 3u) { return 255; }
            return min(sa, 255);
        }
        default: { return 0; }
    }
}

fn bchan(eq: u32, c: u32, sf: i32, s: vec4<u32>) -> u32 {
    let a = i32(s[c]) * sf;
    var v = 0;
    switch (eq) {
        case 1u: { v = a / 255; }
        case 2u: { v = -a / 255; }
        case 3u: { v = 0; }
        case 4u: { v = i32(s[c]); }
        default: { v = (a + 127) / 255; }
    }
    return u32(clamp(v, 0, 255));
}

fn logic0(op: u32, s: u32) -> u32 {
    switch (op) {
        case 0u, 1u, 6u, 13u: { return 0u; }
        case 2u, 3u, 9u, 11u: { return s; }
        case 5u, 10u, 12u, 15u: { return 255u - s; }
        default: { return 255u; }
    }
}

fn dst_zero(c: vec4<u32>) -> vec4<u32> {
    let w = S(S_BLENDZ);
    let k = unpack(S(S_BCONST));
    var o = c;
    if (bit(w, 24u)) {
        for (var ch = 0u; ch < 4u; ch = ch + 1u) {
            let alpha = ch == 3u;
            let eq = select(fld(w, 0u, 3u), fld(w, 4u, 3u), alpha);
            let f = select(fld(w, 8u, 4u), fld(w, 12u, 4u), alpha);
            o[ch] = bchan(eq, ch, bfactor(f, ch, c, k), c);
        }
    } else {
        let op = fld(w, 16u, 4u);
        o = vec4<u32>(logic0(op, c.x), logic0(op, c.y), logic0(op, c.z), logic0(op, c.w));
    }
    for (var ch = 0u; ch < 4u; ch = ch + 1u) {
        if (!bit(w, 20u + ch)) { o[ch] = 0u; }
    }
    return o;
}

struct Frag {
    color: vec4<f32>,
    depth: f32,
};

fn shade(pos: vec4<f32>, tri: u32) -> Frag {
    tb = tri * TRI_WORDS;
    sb = tris[tb + T_STATE] * STATE_WORDS;
    lb = S(S_LUTBASE);
    let flags = S(S_FLAGS);
    let height = i32(S(S_HEIGHT));
    let x = i32(floor(pos.x));
    let row = i32(floor(pos.y));
    var y = row;
    if (bit(flags, F_FLIP)) { y = height - 1 - row; }
    // Scissor (mode 1: outside only, mode 3: inside only) and pixel mask.
    let smode = fld(flags, F_SCISSOR, 2u);
    let inside = x >= Si(S_SCISSOR) && x <= Si(S_SCISSOR + 2u) && y >= Si(S_SCISSOR + 1u) && y <= Si(S_SCISSOR + 3u);
    if ((smode == 1u && inside) || (smode == 3u && !inside)) { discard; }
    let pm = fld(flags, F_PIXMASK, 2u);
    let pd = i32(S(S_PXDIV));
    if ((pm == 1u || pm == 2u) && ((x / pd) & 1) != 0) { discard; }
    if (pm == 2u && ((y / pd) & 1) == 0) { discard; }
    let fx = f32(x) + 0.5 - T(T_ORIGIN);
    let fy = f32(y) + 0.5 - T(T_ORIGIN + 1u);
    let iw = T(T_INVW) + T(T_INVW + 1u) * fx + T(T_INVW + 2u) * fy;
    let dz = T(T_DEPTH) + T(T_DEPTH + 1u) * fx + T(T_DEPTH + 2u) * fy;
    var w = 0.0;
    if (iw != 0.0) { w = 1.0 / iw; }
    var zf = dz;
    if (bit(flags, F_WBUF)) { zf = dz * w; }
    let dmax = S(S_DMAX);
    let depth = u32(clamp(zf, 0.0, 1.0) * f32(dmax));
    // Depth reads off: the stored depth reads as 0 (before shading, as
    // the software pipeline's early test).
    if (bit(flags, F_ZREAD0) && !test(S(S_DFUNC), depth, 0u)) { discard; }
    let nslots = S(S_NSLOTS);
    for (var s = 0u; s < 18u; s = s + 1u) {
        if (s < nslots) {
            attr[s] = (T(T_ATTR + s) + T(T_ATTR + 18u + s) * fx + T(T_ATTR + 36u + s) * fy) * w;
        } else {
            attr[s] = 0.0;
        }
    }
    for (var i = 0u; i < 7u; i = i + 1u) { cin[i] = vec4<u32>(0u); }
    // Textures.
    let need = S(S_NEEDTEX);
    for (var u = 0u; u < 3u; u = u + 1u) {
        let b = ub(u);
        let kind = S(b + U_KIND);
        if (!bit(need, u) || kind == KIND_NONE) { continue; }
        var su = SLOT_TC0;
        if (u == 1u || (u == 2u && bit(flags, F_TEX2_TC1))) { su = SLOT_TC1; } else if (u == 2u) { su = SLOT_TC2; }
        var tu = attr[su];
        var tv = attr[su + 1u];
        if (kind == 1u || kind == 4u) {
            cin[3u + u] = sample_cube(u, tu, tv, attr[SLOT_TC0W]);
            continue;
        }
        if (kind == 3u) {
            let q = attr[SLOT_TC0W];
            if (q != 0.0) { tu = tu / q; tv = tv / q; }
        }
        var has_lod = false;
        var lod = 0.0;
        if (bit(flags, F_LOD)) {
            let lw = f32(S(b + U_W));
            let lh = f32(S(b + U_H));
            let iw1 = T(T_INVW + 1u);
            let iw2 = T(T_INVW + 2u);
            let dudx = (T(T_ATTR + 18u + su) - tu * iw1) * w * lw;
            let dvdx = (T(T_ATTR + 19u + su) - tv * iw1) * w * lh;
            let dudy = (T(T_ATTR + 36u + su) - tu * iw2) * w * lw;
            let dvdy = (T(T_ATTR + 37u + su) - tv * iw2) * w * lh;
            let rho = max(dudx * dudx + dvdx * dvdx, dudy * dudy + dvdy * dvdy);
            lod = 0.5 * log2(max(rho, 1e-12));
            has_lod = true;
        }
        cin[3u + u] = sample(u, 0u, tu, tv, has_lod, lod);
    }
    if (bit(need, 3u)) {
        let c3 = fld(flags, F_TEX3, 2u);
        var su = SLOT_TC2;
        if (c3 == 0u) { su = SLOT_TC0; } else if (c3 == 1u) { su = SLOT_TC1; }
        cin[6] = proctex(attr[su], attr[su + 1u]);
    }
    cin[0] = vec4<u32>(to8(attr[0]), to8(attr[1]), to8(attr[2]), to8(attr[3]));
    if (bit(flags, F_LIGHT)) {
        let l = shade_light(
            vec4<f32>(attr[SLOT_QUAT], attr[SLOT_QUAT + 1u], attr[SLOT_QUAT + 2u], attr[SLOT_QUAT + 3u]),
            vec3<f32>(attr[SLOT_VIEW], attr[SLOT_VIEW + 1u], attr[SLOT_VIEW + 2u]),
        );
        cin[1] = vec4<u32>(to8(l.prim.x), to8(l.prim.y), to8(l.prim.z), to8(l.prim.w));
        cin[2] = vec4<u32>(to8(l.sec.x), to8(l.sec.y), to8(l.sec.z), to8(l.sec.w));
    }
    var color = combine(vec4<u32>(0u));
    if (bit(flags, F_FOG)) { color = fog_apply(color, clamp(zf, 0.0, 1.0)); }
    if (bit(flags, F_ATEST) && !test(fld(flags, F_AFUNC, 3u), color.w, S(S_AREF))) { discard; }
    if (bit(flags, F_DSTZERO)) {
        color = dst_zero(color);
    }
    // Logic ops without a destination read (the others draw as copy).
    switch (S(S_LOGIC)) {
        case 1u: { color = vec4<u32>(0u); }
        case 2u: { color = vec4<u32>(255u); }
        case 3u: { color = vec4<u32>(255u) - color; }
        default: {}
    }
    if (bit(flags, F_QUANT)) { color = quantize(color, S(S_CFMT)); }
    var o: Frag;
    o.color = vec4<f32>(color) / 255.0;
    if (DEPTH_EXACT) { o.depth = f32(depth) / 16777216.0; } else { o.depth = f32(depth) / f32(dmax); }
    return o;
}

struct DepthOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_depth(v: VOut) -> DepthOut {
    let f = shade(v.pos, v.tri);
    var o: DepthOut;
    o.color = f.color;
    o.depth = f.depth;
    return o;
}

@fragment
fn fs_color(v: VOut) -> @location(0) vec4<f32> {
    return shade(v.pos, v.tri).color;
}
