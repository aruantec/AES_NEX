// PICA200 geometry on the host GPU: vertex fetch, the vertex program
// (an interpreter), primitive assembly, clipping and triangle setup,
// writing the triangle records `draw.wgsl` draws. Layout constants and
// the op numbers are prepended by `geo.rs`.
//
// Exactness: every step follows the software path (`geometry.rs`,
// `shader.rs`, `raster.rs` `setup_tri`) operation by operation in f32.
// GPU compilers may fuse a multiply into a following add (one rounding
// instead of two); every product that feeds an addition goes through
// `fe`, an integer OR with a zero the compiler cannot know, so each
// product is rounded on its own as on the CPU. Divisions and square
// roots are done on the integer bits (correctly rounded like IEEE), NaN
// tests on the bits. The attribute planes of the set-up triangles (f64 in
// the software setup) are computed in double-f32 (~48 bits) and rounded
// once: nearly always the same f32 coefficients.

@group(0) @binding(0) var<storage, read> gin: array<u32>;
@group(0) @binding(1) var<storage, read_write> verts: array<u32>;
@group(0) @binding(2) var<storage, read_write> scan: array<u32>;
@group(0) @binding(3) var<storage, read_write> tris: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<u32>;

const NONE: u32 = 0xFFFFFFFFu;

// A zero read from the input: `fe` cannot be folded away.
var<private> Z: u32;
// Current draw descriptor (word offset in `gin`).
var<private> DB: u32;

fn G(i: u32) -> u32 { return gin[DB + i]; }
fn Gf(i: u32) -> f32 { return bitcast<f32>(gin[DB + i]); }
fn Gi(i: u32) -> i32 { return bitcast<i32>(gin[DB + i]); }

fn fe(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | Z); }
fn fm(a: f32, b: f32) -> f32 { return fe(a * b); }
fn nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7FFFFFFFu) > 0x7F800000u; }
fn ge(a: f32, b: f32) -> bool { return !nan(a) && !nan(b) && a >= b; }
fn gt(a: f32, b: f32) -> bool { return !nan(a) && !nan(b) && a > b; }
fn le(a: f32, b: f32) -> bool { return !nan(a) && !nan(b) && a <= b; }
fn lt(a: f32, b: f32) -> bool { return !nan(a) && !nan(b) && a < b; }
fn eq(a: f32, b: f32) -> bool { return !nan(a) && !nan(b) && a == b; }
fn fabs(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) & 0x7FFFFFFFu); }
fn fneg(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ 0x80000000u); }
fn finf(neg: bool) -> f32 { return bitcast<f32>(select(0x7F800000u, 0xFF800000u, neg)); }
fn fnan() -> f32 { return bitcast<f32>(0x7FC00000u); }

// Rust `as i32` (saturating, NaN = 0).
fn sat_i32(x: f32) -> i32 {
    if (nan(x)) { return 0; }
    if (x >= 2147483648.0) { return 2147483647; }
    if (x < -2147483648.0) { return -2147483647 - 1; }
    return i32(x);
}

// `num::iround`.
fn iround(x: f32) -> i32 {
    if (ge(x, 0.0)) { return sat_i32(x + 0.5); }
    return -sat_i32(fneg(x) + 0.5);
}

// `num::f24_round`.
fn r24(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    let e = (b >> 23u) & 0xFFu;
    if (e == 0xFFu) { return x; }
    if (e < 65u) { return 0.0; }
    if (e > 190u) { return bitcast<f32>((b & 0x80000000u) | 0x7F800000u); }
    return bitcast<f32>(b & ~0x7Fu);
}

// Mantissa with the leading one, exponent (unbiased) of a finite
// non-zero f32 (subnormals normalized).
fn unpack_f(b: u32) -> vec2<i32> {
    var e = i32((b >> 23u) & 0xFFu);
    var m = b & 0x7FFFFFu;
    if (e == 0) {
        let hb = 31 - i32(countLeadingZeros(m));
        m = m << u32(23 - hb);
        e = hb - 149;
    } else {
        m = m | 0x800000u;
        e = e - 127;
    }
    return vec2<i32>(bitcast<i32>(m), e);
}

// Packs sign, unbiased exponent (of the leading one) and a value `q`
// whose leading one is at bit `top` (> 23), rounding to nearest even with
// `sticky` = any lower bits; gradual underflow and overflow as IEEE.
fn pack_f(sign: u32, e: i32, q: u32, top: u32, sticky: bool) -> f32 {
    var sh = top - 23u;
    var ex = e + 127;
    if (ex <= 0) {
        // Subnormal: shift further.
        sh = sh + u32(1 - ex);
        ex = 0;
    }
    var m: u32;
    var rest: u32;
    var half: u32;
    if (sh >= 32u) {
        m = 0u;
        rest = q;
        half = 0u;
        // Below half of the smallest subnormal: rounds to zero.
        return bitcast<f32>(sign);
    }
    m = q >> sh;
    rest = q & ((1u << sh) - 1u);
    half = 1u << (sh - 1u);
    if (rest > half || (rest == half && (sticky || (m & 1u) != 0u))) {
        m = m + 1u;
    }
    if (ex == 0) {
        // m holds the subnormal fraction (a carry into bit 23 makes it
        // the smallest normal, encoded the same way).
        return bitcast<f32>(sign | m);
    }
    if (m >= 0x1000000u) {
        m = m >> 1u;
        ex = ex + 1;
    }
    if (ex >= 255) { return bitcast<f32>(sign | 0x7F800000u); }
    return bitcast<f32>(sign | (u32(ex) << 23u) | (m & 0x7FFFFFu));
}

// a / b correctly rounded (IEEE, round to nearest even).
fn fdiv(a: f32, b: f32) -> f32 {
    let ua = bitcast<u32>(a);
    let ub = bitcast<u32>(b);
    let sign = (ua ^ ub) & 0x80000000u;
    if (nan(a) || nan(b)) { return fnan(); }
    let ia = (ua & 0x7FFFFFFFu) == 0x7F800000u;
    let ib = (ub & 0x7FFFFFFFu) == 0x7F800000u;
    let za = (ua & 0x7FFFFFFFu) == 0u;
    let zb = (ub & 0x7FFFFFFFu) == 0u;
    if (ia && ib) || (za && zb) { return fnan(); }
    if (ia || zb) { return bitcast<f32>(sign | 0x7F800000u); }
    if (ib || za) { return bitcast<f32>(sign); }
    let pa = unpack_f(ua);
    let pb = unpack_f(ub);
    var ma = u32(pa.x);
    let mb = u32(pb.x);
    var e = pa.y - pb.y;
    if (ma < mb) {
        ma = ma << 1u;
        e = e - 1;
    }
    // 26 quotient bits (leading one at bit 25), remainder for the sticky.
    var r = ma;
    var q = 0u;
    for (var i = 0u; i < 26u; i = i + 1u) {
        q = q << 1u;
        if (r >= mb) {
            r = r - mb;
            q = q | 1u;
        }
        r = r << 1u;
    }
    return pack_f(sign, e, q, 25u, r != 0u);
}

// sqrt(a) correctly rounded.
fn fsqrt(a: f32) -> f32 {
    let ua = bitcast<u32>(a);
    if (nan(a)) { return fnan(); }
    if ((ua & 0x7FFFFFFFu) == 0u) { return a; }
    if ((ua >> 31u) != 0u) { return fnan(); }
    if (ua == 0x7F800000u) { return a; }
    let p = unpack_f(ua);
    var m = u32(p.x);
    var e = p.y;
    if ((e & 1) != 0) {
        m = m << 1u;
        e = e - 1;
    }
    // Radicand m * 2^25 (50 bits): 25 root bits, two radicand bits per
    // step from the top (bit 49).
    var root = 0u;
    var rem = 0u;
    for (var i = 24; i >= 0; i = i - 1) {
        let pos = 2 * i - 25;
        var pair = 0u;
        if (pos >= 0) {
            pair = (m >> u32(pos)) & 3u;
        } else if (pos == -1) {
            pair = (m << 1u) & 3u;
        }
        rem = (rem << 2u) | pair;
        let t = (root << 2u) | 1u;
        if (rem >= t) {
            rem = rem - t;
            root = (root << 1u) | 1u;
        } else {
            root = root << 1u;
        }
    }
    return pack_f(0u, e / 2, root, 24u, rem != 0u);
}

// `num::pica_exp2` / `num::pica_log2`, operation for operation.
fn pica_exp2(x: f32) -> f32 {
    if (nan(x)) { return x; }
    if (x >= 128.0) { return finf(false); }
    if (x < -150.0) { return 0.0; }
    let n = iround(x);
    let f = x - f32(n);
    let y = fm(f, C_LN2);
    var p = exp_c[0];
    for (var i = 1u; i < 9u; i = i + 1u) {
        p = fm(p, y) + exp_c[i];
    }
    let n1 = n / 2;
    let n2 = n - n1;
    let p1 = bitcast<f32>(u32(n1 + 127) << 23u);
    let p2 = bitcast<f32>(u32(n2 + 127) << 23u);
    return fm(fm(p, p1), p2);
}

fn pica_log2(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if (nan(x)) { return x; }
    if ((b & 0x7FFFFFFFu) == 0u) { return finf(true); }
    if ((b >> 31u) != 0u) { return fnan(); }
    if (b == 0x7F800000u) { return x; }
    var ex = i32((b >> 23u) & 0xFFu);
    var frac = b & 0x7FFFFFu;
    if (ex == 0) {
        let hb = 31 - i32(countLeadingZeros(frac));
        frac = (frac << u32(23 - hb)) & 0x7FFFFFu;
        ex = hb - 22;
    }
    var e = ex - 127;
    var m = bitcast<f32>(0x3F800000u | frac);
    if (m > C_SQRT2) {
        m = fm(m, 0.5);
        e = e + 1;
    }
    let s = fdiv(m - 1.0, m + 1.0);
    let s2 = fm(s, s);
    var p = log_c[0];
    for (var i = 1u; i < 6u; i = i + 1u) {
        p = fm(p, s2) + log_c[i];
    }
    return f32(e) + fm(fm(s, p), C_INV_LN2);
}

// ---- the shader unit ------------------------------------------------

// v0-v15, r0-r15, o0-o15.
var<private> R: array<vec4<f32>, 48>;
var<private> A0: vec2<i32>;
var<private> AL: i32;
var<private> CX: bool;
var<private> CY: bool;
// The instruction being run.
var<private> IW0: u32;
var<private> IW1: u32;
var<private> IW2: u32;

fn pmul(a: f32, b: f32) -> f32 {
    let p = fm(a, b);
    if (nan(p) && !nan(a) && !nan(b)) { return 0.0; }
    return p;
}
fn pmax(a: f32, b: f32) -> f32 { if (gt(a, b)) { return a; } return b; }
fn pmin(a: f32, b: f32) -> f32 { if (lt(a, b)) { return a; } return b; }

fn compare(op: u32, a: f32, b: f32) -> bool {
    if (nan(a) || nan(b)) { return (op & 7u) == 1u; }
    switch (op & 7u) {
        case 0u: { return a == b; }
        case 1u: { return a != b; }
        case 2u: { return a < b; }
        case 3u: { return a <= b; }
        case 4u: { return a > b; }
        case 5u: { return a >= b; }
        case 6u: { return a < b || a > b; }
        default: { return a <= b || a >= b; }
    }
}

fn src(k: u32) -> vec4<f32> {
    var i: u32;
    if (k == 0u) {
        i = (IW0 >> 16u) & 0xFFu;
    } else if (k == 1u) {
        i = IW0 >> 24u;
    } else {
        i = IW1 & 0xFFu;
    }
    let idx = (IW1 >> 8u) & 3u;
    if (idx != 0u && ((IW1 >> 10u) & 3u) == k && i >= 32u) {
        var off = AL;
        if (idx == 1u) {
            off = A0.x;
        } else if (idx == 2u) {
            off = A0.y;
        }
        if (off < -128 || off > 127) { off = 0; }
        let c = (i32(i) - 32 + off) & 0x7F;
        if (c > 95) {
            i = 128u;
        } else {
            i = 32u + u32(c);
        }
    }
    var v: vec4<f32>;
    if (i < 32u) {
        v = R[i];
    } else if (i == 128u) {
        v = vec4<f32>(1.0);
    } else {
        let o = G(D_UNI) + (i - 32u) * 4u;
        v = vec4<f32>(bitcast<f32>(gin[o]), bitcast<f32>(gin[o + 1u]),
                      bitcast<f32>(gin[o + 2u]), bitcast<f32>(gin[o + 3u]));
    }
    let s = (IW2 >> (8u * k)) & 0xFFu;
    var o = vec4<f32>(v[s & 3u], v[(s >> 2u) & 3u], v[(s >> 4u) & 3u], v[(s >> 6u) & 3u]);
    if ((((IW1 >> 16u) >> k) & 1u) != 0u) {
        o = vec4<f32>(fneg(o.x), fneg(o.y), fneg(o.z), fneg(o.w));
    }
    return o;
}

fn wr(v: vec4<f32>, round: bool) {
    let d = (IW0 >> 8u) & 0xFFu;
    let m = (IW1 >> 12u) & 15u;
    var r = R[d];
    for (var c = 0u; c < 4u; c = c + 1u) {
        if (((m >> c) & 1u) != 0u) {
            if (round) {
                r[c] = r24(v[c]);
            } else {
                r[c] = v[c];
            }
        }
    }
    R[d] = r;
}

fn cond(c: u32) -> bool {
    let x = CX == (((c >> 3u) & 1u) != 0u);
    let y = CY == (((c >> 2u) & 1u) != 0u);
    switch (c & 3u) {
        case 0u: { return x || y; }
        case 1u: { return x && y; }
        case 2u: { return x; }
        default: { return y; }
    }
}

// `Unit::run` from the descriptor's entry point.
fn run_program() {
    let pbase = G(D_PROG);
    let plen = G(D_PLEN);
    let bools = G(D_BOOLS);
    var cs_end: array<u32, 4>;
    var cs_ret: array<u32, 4>;
    var cn = 0u;
    var is_end: array<u32, 8>;
    var is_tgt: array<u32, 8>;
    var ifn = 0u;
    var ls_start: array<u32, 4>;
    var ls_end: array<u32, 4>;
    var ls_rem: array<u32, 4>;
    var ls_inc: array<i32, 4>;
    var ln = 0u;
    var pc = G(D_ENTRY);
    var steps = 0u;
    loop {
        if (pc >= plen || steps >= STEP_LIMIT) { break; }
        steps = steps + 1u;
        let ib = pbase + pc * 4u;
        IW0 = gin[ib];
        IW1 = gin[ib + 1u];
        IW2 = gin[ib + 2u];
        let w3 = gin[ib + 3u];
        let fdst = w3 & 0xFFFFu;
        let num = w3 >> 16u;
        let cnd = (IW1 >> 20u) & 0xFFu;
        let uid = IW1 >> 28u;
        let op = IW0 & 0xFFu;
        let next = pc + 1u;
        var jump = NONE;
        var done = false;
        switch (op) {
            case OP_ADD: {
                let a = src(0u);
                let b = src(1u);
                wr(a + b, true);
            }
            case OP_MUL: {
                let a = src(0u);
                let b = src(1u);
                wr(vec4<f32>(pmul(a.x, b.x), pmul(a.y, b.y), pmul(a.z, b.z), pmul(a.w, b.w)), true);
            }
            case OP_MAD: {
                let a = src(0u);
                let b = src(1u);
                let c = src(2u);
                var o: vec4<f32>;
                for (var k = 0u; k < 4u; k = k + 1u) {
                    o[k] = r24(pmul(a[k], b[k])) + c[k];
                }
                wr(o, true);
            }
            case OP_DP3, OP_DP4, OP_DPH: {
                var a = src(0u);
                let b = src(1u);
                if (op == OP_DPH) { a.w = 1.0; }
                var n = 4u;
                if (op == OP_DP3) { n = 3u; }
                var s = 0.0;
                for (var k = 0u; k < n; k = k + 1u) {
                    s = s + pmul(a[k], b[k]);
                }
                wr(vec4<f32>(s), true);
            }
            case OP_DST: {
                let a = src(0u);
                let b = src(1u);
                wr(vec4<f32>(1.0, pmul(a.y, b.y), a.z, b.w), true);
            }
            case OP_EX2: {
                wr(vec4<f32>(pica_exp2(src(0u).x)), true);
            }
            case OP_LG2: {
                wr(vec4<f32>(pica_log2(src(0u).x)), true);
            }
            case OP_RCP: {
                let a = src(0u).x;
                var r = finf(false);
                if (!eq(a, 0.0)) { r = fdiv(1.0, a); }
                wr(vec4<f32>(r), true);
            }
            case OP_RSQ: {
                let a = src(0u).x;
                var r = finf(false);
                if (!eq(a, 0.0)) { r = fdiv(1.0, fsqrt(a)); }
                wr(vec4<f32>(r), true);
            }
            case OP_LITP: {
                let a = src(0u);
                var y = a.y;
                if (lt(y, -127.9961)) {
                    y = -127.9961;
                } else if (gt(y, 127.9961)) {
                    y = 127.9961;
                }
                CX = ge(a.x, 0.0);
                CY = ge(a.w, 0.0);
                wr(vec4<f32>(pmax(a.x, 0.0), y, 0.0, pmax(a.w, 0.0)), true);
            }
            case OP_SGE, OP_SLT: {
                let a = src(0u);
                let b = src(1u);
                let g = op == OP_SGE;
                var o: vec4<f32>;
                for (var k = 0u; k < 4u; k = k + 1u) {
                    o[k] = select(0.0, 1.0, ge(a[k], b[k]) == g);
                }
                wr(o, false);
            }
            case OP_FLR: {
                wr(floor(src(0u)), true);
            }
            case OP_MAX: {
                let a = src(0u);
                let b = src(1u);
                wr(vec4<f32>(pmax(a.x, b.x), pmax(a.y, b.y), pmax(a.z, b.z), pmax(a.w, b.w)), false);
            }
            case OP_MIN: {
                let a = src(0u);
                let b = src(1u);
                wr(vec4<f32>(pmin(a.x, b.x), pmin(a.y, b.y), pmin(a.z, b.z), pmin(a.w, b.w)), false);
            }
            case OP_MOV: {
                wr(src(0u), false);
            }
            case OP_MOVA: {
                let a = src(0u);
                let m = (IW1 >> 12u) & 15u;
                if ((m & 1u) != 0u) { A0.x = sat_i32(a.x); }
                if ((m & 2u) != 0u) { A0.y = sat_i32(a.y); }
            }
            case OP_CMP: {
                let a = src(0u);
                let b = src(1u);
                CX = compare(cnd, a.x, b.x);
                CY = compare(cnd >> 4u, a.y, b.y);
            }
            case OP_END: {
                done = true;
            }
            case OP_BREAK, OP_BREAKC: {
                if (op == OP_BREAK || cond(cnd)) {
                    if (ln > 0u) {
                        ln = ln - 1u;
                        jump = ls_end[ln];
                    }
                }
            }
            case OP_CALL, OP_CALLC, OP_CALLU: {
                var take = true;
                if (op == OP_CALLC) {
                    take = cond(cnd);
                } else if (op == OP_CALLU) {
                    take = ((bools >> uid) & 1u) != 0u;
                }
                if (take) {
                    if (cn == 4u) {
                        for (var k = 0u; k < 3u; k = k + 1u) {
                            cs_end[k] = cs_end[k + 1u];
                            cs_ret[k] = cs_ret[k + 1u];
                        }
                        cn = 3u;
                    }
                    cs_end[cn] = (fdst + num) & 0xFFFFu;
                    cs_ret[cn] = next;
                    cn = cn + 1u;
                    jump = fdst;
                }
            }
            case OP_IFU, OP_IFC: {
                var take: bool;
                if (op == OP_IFU) {
                    take = ((bools >> uid) & 1u) != 0u;
                } else {
                    take = cond(cnd);
                }
                if (take) {
                    if (ifn == 8u) {
                        for (var k = 0u; k < 7u; k = k + 1u) {
                            is_end[k] = is_end[k + 1u];
                            is_tgt[k] = is_tgt[k + 1u];
                        }
                        ifn = 7u;
                    }
                    is_end[ifn] = fdst;
                    is_tgt[ifn] = (fdst + num) & 0xFFFFu;
                    ifn = ifn + 1u;
                } else {
                    jump = fdst;
                }
            }
            case OP_LOOP: {
                let i = gin[DB + D_INTS + (uid & 3u)];
                AL = i32((i >> 8u) & 0xFFu);
                if (ln == 4u) {
                    for (var k = 0u; k < 3u; k = k + 1u) {
                        ls_start[k] = ls_start[k + 1u];
                        ls_end[k] = ls_end[k + 1u];
                        ls_rem[k] = ls_rem[k + 1u];
                        ls_inc[k] = ls_inc[k + 1u];
                    }
                    ln = 3u;
                }
                ls_start[ln] = next;
                ls_end[ln] = (fdst + 1u) & 0xFFFFu;
                ls_rem[ln] = (i & 0xFFu) + 1u;
                ls_inc[ln] = (bitcast<i32>(i << 8u)) >> 24u;
                ln = ln + 1u;
            }
            case OP_JMPC: {
                if (cond(cnd)) { jump = fdst; }
            }
            case OP_JMPU: {
                let b = ((bools >> uid) & 1u) != 0u;
                if (b != ((num & 1u) != 0u)) { jump = fdst; }
            }
            default: {}
        }
        if (done) { break; }
        if ((cn | ifn | ln) == 0u) {
            pc = select(next, jump, jump != NONE);
            continue;
        }
        // Stacks see the incremented PC; LOOP > IF > CALL > jump > next.
        var call_pc = NONE;
        var cpc = next;
        loop {
            if (cn == 0u) { break; }
            if (cs_end[cn - 1u] != cpc) { break; }
            cn = cn - 1u;
            cpc = cs_ret[cn];
            call_pc = cpc;
        }
        var if_pc = NONE;
        if (ifn > 0u && is_end[ifn - 1u] == next) {
            ifn = ifn - 1u;
            if_pc = is_tgt[ifn];
        }
        var loop_pc = NONE;
        if (ln > 0u && ls_end[ln - 1u] == next) {
            AL = AL + ls_inc[ln - 1u];
            if (ls_rem[ln - 1u] > 1u) {
                ls_rem[ln - 1u] = ls_rem[ln - 1u] - 1u;
                loop_pc = ls_start[ln - 1u];
            } else {
                ln = ln - 1u;
            }
        }
        if (loop_pc != NONE) {
            pc = loop_pc;
        } else if (if_pc != NONE) {
            pc = if_pc;
        } else if (call_pc != NONE) {
            pc = call_pc;
        } else if (jump != NONE) {
            pc = jump;
        } else {
            pc = next;
        }
    }
}

// ---- vertex fetch and shading ----------------------------------------

fn blob_byte(o: u32) -> u32 {
    let b = gin[H_BLOB] + o;
    return (gin[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

fn element(ty: u32, at: u32) -> f32 {
    switch (ty) {
        case 0u: { return f32((bitcast<i32>(blob_byte(at)) << 24u) >> 24u); }
        case 1u: { return f32(blob_byte(at)); }
        case 2u: {
            let h = blob_byte(at) | (blob_byte(at + 1u) << 8u);
            return f32((bitcast<i32>(h) << 16u) >> 16u);
        }
        default: {
            return bitcast<f32>(blob_byte(at) | (blob_byte(at + 1u) << 8u)
                | (blob_byte(at + 2u) << 16u) | (blob_byte(at + 3u) << 24u));
        }
    }
}

// The draw covering item `x` of the field pair (base, count) at `f`
// (draws are in increasing order of base).
fn find_draw(x: u32, f: u32) -> u32 {
    var lo = 0u;
    var hi = gin[H_NDRAW] - 1u;
    let d0 = gin[H_DESC];
    while (lo < hi) {
        let mid = (lo + hi + 1u) / 2u;
        if (gin[d0 + mid * DESC_WORDS + f] <= x) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return lo;
}

@compute @workgroup_size(64)
fn vs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    Z = gin[H_ZERO];
    let v = gid.x;
    if (v >= gin[H_NVERT]) { return; }
    DB = gin[H_DESC] + find_draw(v, D_VBASE) * DESC_WORDS;
    let j = v - G(D_VBASE);
    for (var i = 0u; i < 48u; i = i + 1u) {
        R[i] = vec4<f32>(0.0);
    }
    var vals: array<vec4<f32>, 16>;
    for (var k = 0u; k < 16u; k = k + 1u) {
        let o = D_DEF + 4u * k;
        vals[k] = vec4<f32>(Gf(o), Gf(o + 1u), Gf(o + 2u), Gf(o + 3u));
    }
    let nbuf = G(D_NBUF);
    for (var b = 0u; b < nbuf; b = b + 1u) {
        let at = G(D_BUFS + 3u * b) + j * G(D_BUFS + 3u * b + 1u);
        let cw = G(D_BUFS + 3u * b + 2u);
        let first = cw >> 8u;
        let n = cw & 0xFFu;
        for (var c = 0u; c < n; c = c + 1u) {
            let comp = G(D_COMPS + first + c);
            let attr = comp & 15u;
            let ty = (comp >> 4u) & 3u;
            let cnt = (comp >> 6u) & 7u;
            let off = comp >> 9u;
            let size = select(select(4u, 2u, ty == 2u), 1u, ty < 2u);
            var o = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            for (var e = 0u; e < cnt; e = e + 1u) {
                o[e] = element(ty, at + off + e * size);
            }
            vals[attr] = o;
        }
    }
    let count = G(D_LCOUNT);
    for (var k = 0u; k < count; k = k + 1u) {
        let r = (G(D_PERM + k / 8u) >> (4u * (k % 8u))) & 15u;
        R[r] = vals[k];
    }
    A0 = vec2<i32>(0, 0);
    AL = 0;
    CX = false;
    CY = false;
    run_program();
    let ob = v * 24u;
    for (var s = 0u; s < 24u; s = s + 1u) {
        let e = (G(D_OUTMAP + s / 4u) >> (8u * (s % 4u))) & 0xFFu;
        var x = 0.0;
        if (e != 0xFFu) {
            x = R[32u + (e >> 2u)][e & 3u];
        }
        verts[ob + s] = bitcast<u32>(x);
    }
}

// ---- assembly, clipping, setup ---------------------------------------

// Two polygons of up to 12 vertices x 24 values.
var<private> P: array<f32, 576>;
// Window vertices: x, y, z, 1/w, 18 attribute slots.
var<private> WV: array<f32, 264>;

fn slot(i: u32) -> u32 { return gin[G(D_SLOTS) + i]; }

// The input triangle `t` of the draw: global vertex slots.
fn tri_verts(t: u32) -> vec3<u32> {
    let mode = G(D_MODE);
    var s: vec3<u32>;
    if (mode == 1u) {
        s = vec3<u32>(slot(t), slot(t + 1u), slot(t + 2u));
        if ((t & 1u) != 0u) { s = vec3<u32>(s.y, s.x, s.z); }
    } else if (mode == 2u) {
        s = vec3<u32>(slot(0u), slot(t + 1u), slot(t + 2u));
    } else {
        s = vec3<u32>(slot(3u * t), slot(3u * t + 1u), slot(3u * t + 2u));
    }
    return s + vec3<u32>(G(D_VBASE));
}

fn plane(p: u32) -> vec4<f32> {
    switch (p) {
        case 0u: { return vec4<f32>(-1.0, 0.0, 0.0, 1.0); }
        case 1u: { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
        case 2u: { return vec4<f32>(0.0, -1.0, 0.0, 1.0); }
        case 3u: { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
        case 4u: { return vec4<f32>(0.0, 0.0, -1.0, 0.0); }
        case 5u: { return vec4<f32>(0.0, 0.0, 1.0, 1.0); }
        case 6u: { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        default: {
            return vec4<f32>(Gf(D_VP + 7u), Gf(D_VP + 8u), Gf(D_VP + 9u), Gf(D_VP + 10u));
        }
    }
}

// `geometry::dist` of polygon vertex `i` of buffer `b` to plane `p`.
fn pdist(p: u32, b: u32, i: u32) -> f32 {
    let o = (b * 12u + i) * 24u;
    var bias = 0.0;
    if (p == 6u) { bias = 1.0e-6; }
    let q = plane(p);
    return fm(q.x, P[o]) + fm(q.y, P[o + 1u]) + fm(q.z, P[o + 2u]) + fm(q.w, P[o + 3u]) - bias;
}

fn inside(i: u32) -> bool {
    let o = i * 24u;
    let w = P[o + 3u];
    var ok = gt(w, 1.0e-6) && le(fabs(P[o]), w) && le(fabs(P[o + 1u]), w)
        && le(P[o + 2u], 0.0) && ge(P[o + 2u], fneg(w));
    if (ok && G(D_VP + 6u) != 0u) {
        ok = ge(pdist(7u, 0u, i), 0.0);
    }
    return ok;
}

// `geometry::to_win` of polygon vertex `i` of buffer `b` into WV[k].
fn to_win(b: u32, i: u32, k: u32, attrs: bool) {
    let o = (b * 12u + i) * 24u;
    let iw = fdiv(1.0, P[o + 3u]);
    let hw = Gf(D_VP);
    let hh = Gf(D_VP + 1u);
    let w = k * 22u;
    WV[w] = fm(fm(P[o], iw), hw) + hw + Gf(D_VP + 2u);
    WV[w + 1u] = fm(fm(P[o + 1u], iw), hh) + hh + Gf(D_VP + 3u);
    WV[w + 2u] = fm(fm(Gf(D_VP + 4u), P[o + 2u]), iw) + Gf(D_VP + 5u);
    WV[w + 3u] = iw;
    if (attrs) {
        for (var s = 0u; s < 18u; s = s + 1u) {
            WV[w + 4u + s] = P[o + slot_sem[s]];
        }
    }
}

// `geometry::clip` of the triangle in buffer 0: polygon vertices in WV,
// their number returned. `nc` = values per vertex carried (4 = only the
// position, enough to count; 24 = all).
fn clip(nc: u32) -> u32 {
    var np = 7u;
    if (G(D_VP + 6u) != 0u) { np = 8u; }
    let attrs = nc > 4u;
    if (inside(0u) && inside(1u) && inside(2u)) {
        for (var k = 0u; k < 3u; k = k + 1u) { to_win(0u, k, k, attrs); }
        return 3u;
    }
    var first = np;
    for (var p = 0u; p < np; p = p + 1u) {
        let d0 = pdist(p, 0u, 0u);
        let d1 = pdist(p, 0u, 1u);
        let d2 = pdist(p, 0u, 2u);
        if (ge(d0, 0.0) && ge(d1, 0.0) && ge(d2, 0.0)) { continue; }
        if (lt(d0, 0.0) && lt(d1, 0.0) && lt(d2, 0.0)) { return 0u; }
        first = p;
        break;
    }
    if (first == np) {
        for (var k = 0u; k < 3u; k = k + 1u) { to_win(0u, k, k, attrs); }
        return 3u;
    }
    var a = 0u;
    var n = 3u;
    for (var p = first; p < np; p = p + 1u) {
        let b = 1u - a;
        var m = 0u;
        for (var i = 0u; i < n; i = i + 1u) {
            var nx = i + 1u;
            if (nx == n) { nx = 0u; }
            let dc = pdist(p, a, i);
            let dn = pdist(p, a, nx);
            let co = (a * 12u + i) * 24u;
            let no = (a * 12u + nx) * 24u;
            if (ge(dc, 0.0) && m < 12u) {
                let mo = (b * 12u + m) * 24u;
                for (var k = 0u; k < nc; k = k + 1u) { P[mo + k] = P[co + k]; }
                m = m + 1u;
            }
            if (ge(dc, 0.0) != ge(dn, 0.0)) {
                let t = fdiv(dc, dc - dn);
                if (m < 12u) {
                    let mo = (b * 12u + m) * 24u;
                    for (var k = 0u; k < nc; k = k + 1u) {
                        P[mo + k] = P[co + k] + fm(P[no + k] - P[co + k], t);
                    }
                    m = m + 1u;
                }
            }
        }
        n = m;
        a = b;
        if (n < 3u) { return 0u; }
    }
    for (var k = 0u; k < n; k = k + 1u) { to_win(a, k, k, attrs); }
    return n;
}

// i64 as (low, high) words, wrapping like Rust's release builds.
fn w64(x: i32) -> vec2<u32> {
    return vec2<u32>(bitcast<u32>(x), select(0u, 0xFFFFFFFFu, x < 0));
}
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return add64(a, add64(~b, vec2<u32>(1u, 0u)));
}
fn mul32(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xFFFFu;
    let ah = a >> 16u;
    let bl = b & 0xFFFFu;
    let bh = b >> 16u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let mid = lh + hl;
    let mid_c = select(0u, 0x10000u, mid < lh);
    let lo = ll + (mid << 16u);
    let c = select(0u, 1u, lo < ll);
    return vec2<u32>(lo, hh + (mid >> 16u) + mid_c + c);
}
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = mul32(a.x, b.x);
    return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}
fn f64to32(a: vec2<u32>) -> f32 {
    return f32(bitcast<i32>(a.y)) * 4294967296.0 + f32(a.x);
}


// Double-f32 arithmetic (value = x + y, |y| <= ulp(x) / 2); every product
// fenced so no fused multiply-add changes the error terms.
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = fe(a + b);
    let bb = fe(s - a);
    return vec2<f32>(s, fe(a - fe(s - bb)) + fe(b - bb));
}
fn quick_sum(a: f32, b: f32) -> vec2<f32> {
    let s = fe(a + b);
    return vec2<f32>(s, fe(b - fe(s - a)));
}
fn split(a: f32) -> vec2<f32> {
    let c = fm(4097.0, a);
    let hi = fe(c - fe(c - a));
    return vec2<f32>(hi, fe(a - hi));
}
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = fm(a, b);
    let sa = split(a);
    let sb = split(b);
    let e = fe(fe(fe(fm(sa.x, sb.x) - p) + fm(sa.x, sb.y)) + fm(sa.y, sb.x)) + fm(sa.y, sb.y);
    return vec2<f32>(p, e);
}
fn df_neg(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(fneg(a.x), fneg(a.y)); }
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    return quick_sum(s.x, fe(s.y + fe(a.y + b.y)));
}
fn df_mul_f(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = two_prod(a.x, b);
    return quick_sum(p.x, fe(p.y + fm(a.y, b)));
}
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    return quick_sum(p.x, fe(p.y + fe(fm(a.x, b.y) + fm(a.y, b.x))));
}
// 256 / area (the corners' determinant is area / 256) as double-f32.
fn df_inv_det(area: vec2<u32>) -> vec2<f32> {
    // area = h + r exactly: h its f32 rounding, r the (small) rest.
    let h = f64to32(area);
    let hh = u32(floor(h * 2.3283064e-10));
    let hl = u32(h - f32(hh) * 4294967296.0);
    let rest = sub64(area, vec2<u32>(hl, hh));
    let r = f32(bitcast<i32>(rest.x));
    let det = quick_sum(h * 0.00390625, r * 0.00390625);
    let r0 = fdiv(1.0, det.x);
    // One Newton step: inv = r0 + r0 * (1 - det * r0).
    let p = df_mul_f(det, r0);
    let e = fe(fe(1.0 - p.x) - p.y);
    return quick_sum(r0, fm(r0, e));
}

// First pixel centre at or after m / 16 (`setup_tri`'s `lo`) and the
// last at or before it (`hi`).
fn px_lo(m: i32) -> i32 { return (m >> 4u) + (((m & 15) + 7) >> 4u); }
fn px_hi(m: i32) -> i32 { return (m >> 4u) + (((m & 15) - 8) >> 4u); }

fn wv(k: u32, i: u32) -> f32 { return WV[k * 22u + i]; }

// `raster::setup_tri` of polygon vertices (0, k, k + 1): false when it
// draws nothing; with `out` != NONE the triangle record is written
// there.
fn setup(k: u32, out: u32) -> bool {
    var ix = vec3<u32>(0u, k, k + 1u);
    var px: vec3<i32>;
    var py: vec3<i32>;
    for (var c = 0u; c < 3u; c = c + 1u) {
        px[c] = iround(fm(wv(ix[c], 0u), 16.0));
        py[c] = iround(fm(wv(ix[c], 1u), 16.0));
    }
    let area = sub64(
        mul64(sub64(w64(px.y), w64(px.x)), sub64(w64(py.z), w64(py.x))),
        mul64(sub64(w64(py.y), w64(py.x)), sub64(w64(px.z), w64(px.x))));
    if (area.x == 0u && area.y == 0u) { return false; }
    let neg = (area.y >> 31u) != 0u;
    let cull = G(D_CULL);
    if ((cull == 1u && !neg) || (cull == 2u && neg)) { return false; }
    // The provoking vertex (flat shading) keeps its place.
    let prov = ix.z;
    if (neg) {
        ix = vec3<u32>(ix.x, ix.z, ix.y);
        px = vec3<i32>(px.x, px.z, px.y);
        py = vec3<i32>(py.x, py.z, py.y);
    }
    var xmin = max(px_lo(min(min(px.x, px.y), px.z)), 0);
    var xmax = min(px_hi(max(max(px.x, px.y), px.z)), Gi(D_WIDTH) - 1);
    var ymin = max(px_lo(min(min(py.x, py.y), py.z)), 0);
    var ymax = min(px_hi(max(max(py.x, py.y), py.z)), Gi(D_HEIGHT) - 1);
    if (G(D_SCISSOR) == 3u) {
        xmin = max(xmin, Gi(D_SCISSOR + 1u));
        ymin = max(ymin, Gi(D_SCISSOR + 2u));
        xmax = min(xmax, Gi(D_SCISSOR + 3u));
        ymax = min(ymax, Gi(D_SCISSOR + 4u));
    }
    if (xmin > xmax || ymin > ymax) { return false; }
    if (out == NONE) { return true; }
    let o = out * TRI_WORDS;
    let x = vec3<f32>(f32(px.x), f32(px.y), f32(px.z)) * 0.0625;
    let y = vec3<f32>(f32(py.x), f32(py.y), f32(py.z)) * 0.0625;
    for (var c = 0u; c < 3u; c = c + 1u) {
        tris[o + 2u * c] = bitcast<u32>(x[c]);
        tris[o + 2u * c + 1u] = bitcast<u32>(y[c]);
    }
    tris[o + T_STATE] = G(D_STATE);
    let ox = f32(xmin) + 0.5;
    let oy = f32(ymin) + 0.5;
    tris[o + T_ORIGIN] = bitcast<u32>(ox);
    tris[o + T_ORIGIN + 1u] = bitcast<u32>(oy);
    // After the swap the corners are counter-clockwise: det = |area|
    // (negated as an integer: converting the negative words would round
    // 2^32 - |area|).
    var pos_area = area;
    if (neg) { pos_area = sub64(vec2<u32>(0u, 0u), area); }
    let inv_det = df_inv_det(pos_area);
    let y20 = y.z - y.x;
    let y10 = y.y - y.x;
    let x10 = x.y - x.x;
    let x20 = x.z - x.x;
    let iw = vec3<f32>(wv(ix.x, 3u), wv(ix.y, 3u), wv(ix.z, 3u));
    let flat = G(D_FLAT) != 0u;
    let nslot = G(D_NSLOT);
    // Planes: 0 = 1/w, 1 = depth, 2 + s = attribute slot s; values and
    // coefficients in double-f32 (the software setup works in f64).
    for (var q = 0u; q < 2u + NSLOT; q = q + 1u) {
        var v0 = vec2<f32>(0.0);
        var v1 = vec2<f32>(0.0);
        var v2 = vec2<f32>(0.0);
        if (q == 0u) {
            v0.x = iw.x;
            v1.x = iw.y;
            v2.x = iw.z;
        } else if (q == 1u) {
            v0.x = wv(ix.x, 2u);
            v1.x = wv(ix.y, 2u);
            v2.x = wv(ix.z, 2u);
        } else {
            let s = q - 2u;
            if (s >= nslot) {
                tris[o + T_ATTR + s] = 0u;
                tris[o + T_ATTR + NSLOT + s] = 0u;
                tris[o + T_ATTR + 2u * NSLOT + s] = 0u;
                continue;
            }
            var a = vec3<f32>(wv(ix.x, 4u + s), wv(ix.y, 4u + s), wv(ix.z, 4u + s));
            if (flat && s < 4u) {
                a = vec3<f32>(wv(prov, 4u + s));
            }
            v0 = two_prod(a.x, iw.x);
            v1 = two_prod(a.y, iw.y);
            v2 = two_prod(a.z, iw.z);
        }
        let d1 = df_add(v1, df_neg(v0));
        let d2 = df_add(v2, df_neg(v0));
        let dxd = df_mul(df_add(df_mul_f(d1, y20), df_neg(df_mul_f(d2, y10))), inv_det);
        let dyd = df_mul(df_add(df_mul_f(d2, x10), df_neg(df_mul_f(d1, x20))), inv_det);
        let cd = df_add(df_add(v0, df_mul_f(dxd, ox - x.x)), df_mul_f(dyd, oy - y.x));
        let dx = dxd.x + dxd.y;
        let dy = dyd.x + dyd.y;
        let c0 = cd.x + cd.y;
        if (q == 0u) {
            tris[o + T_INVW] = bitcast<u32>(c0);
            tris[o + T_INVW + 1u] = bitcast<u32>(dx);
            tris[o + T_INVW + 2u] = bitcast<u32>(dy);
        } else if (q == 1u) {
            tris[o + T_DEPTH] = bitcast<u32>(c0);
            tris[o + T_DEPTH + 1u] = bitcast<u32>(dx);
            tris[o + T_DEPTH + 2u] = bitcast<u32>(dy);
        } else {
            let s = q - 2u;
            tris[o + T_ATTR + s] = bitcast<u32>(c0);
            tris[o + T_ATTR + NSLOT + s] = bitcast<u32>(dx);
            tris[o + T_ATTR + 2u * NSLOT + s] = bitcast<u32>(dy);
        }
    }
    return true;
}

// Clips and sets up input triangle `t` (global); returns the number of
// triangles it draws, written from record `out` on (NONE: only counted).
fn clip_setup(t: u32, out: u32) -> u32 {
    DB = gin[H_DESC] + find_draw(t, D_TBASE) * DESC_WORDS;
    let vs = tri_verts(t - G(D_TBASE));
    var nc = 24u;
    if (out == NONE) { nc = 4u; }
    for (var c = 0u; c < 3u; c = c + 1u) {
        let vo = vs[c] * 24u;
        for (var k = 0u; k < nc; k = k + 1u) {
            P[c * 24u + k] = bitcast<f32>(verts[vo + k]);
        }
    }
    if (out != NONE && G(D_FLAT) != 0u) {
        for (var k = 8u; k < 12u; k = k + 1u) {
            P[k] = P[48u + k];
            P[24u + k] = P[48u + k];
        }
    }
    let n = clip(nc);
    var drawn = 0u;
    let cap = gin[H_CAP];
    for (var k = 1u; k + 1u < n; k = k + 1u) {
        var at = NONE;
        if (out != NONE) {
            if (out + drawn >= cap) { break; }
            at = gin[H_TBASE] + out + drawn;
        }
        if (setup(k, at)) { drawn = drawn + 1u; }
    }
    return drawn;
}

var<workgroup> wsum: array<u32, 256>;

// Pass 1: triangles drawn per input triangle, prefix sums per block of
// 256 (`scan[t]`) and block totals (`scan[ntri + block]`).
@compute @workgroup_size(256)
fn tri_count(@builtin(global_invocation_id) gid: vec3<u32>,
             @builtin(local_invocation_index) li: u32,
             @builtin(workgroup_id) wg: vec3<u32>) {
    Z = gin[H_ZERO];
    let ntri = gin[H_NTRI];
    let t = gid.x;
    var c = 0u;
    if (t < ntri) {
        c = clip_setup(t, NONE);
    }
    wsum[li] = c;
    workgroupBarrier();
    for (var o = 1u; o < 256u; o = o << 1u) {
        var x = 0u;
        if (li >= o) { x = wsum[li - o]; }
        workgroupBarrier();
        wsum[li] = wsum[li] + x;
        workgroupBarrier();
    }
    if (t < ntri) {
        scan[t] = wsum[li] - c;
    }
    if (li == 255u) {
        scan[ntri + wg.x] = wsum[255];
    }
}

var<workgroup> bsum: array<u32, 256>;

// Pass 2 (one workgroup): block totals to block offsets, then the
// indirect draw of every draw.
@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) li: u32) {
    let ntri = gin[H_NTRI];
    let nb = gin[H_NBLOCK];
    let per = (nb + 255u) / 256u;
    let b0 = min(li * per, nb);
    let b1 = min(b0 + per, nb);
    var s = 0u;
    for (var b = b0; b < b1; b = b + 1u) {
        s = s + scan[ntri + b];
    }
    bsum[li] = s;
    workgroupBarrier();
    for (var o = 1u; o < 256u; o = o << 1u) {
        var x = 0u;
        if (li >= o) { x = bsum[li - o]; }
        workgroupBarrier();
        bsum[li] = bsum[li] + x;
        workgroupBarrier();
    }
    var run = bsum[li] - s;
    for (var b = b0; b < b1; b = b + 1u) {
        let v = scan[ntri + b];
        scan[ntri + b] = run;
        run = run + v;
    }
    if (li == 255u) {
        scan[ntri + nb] = bsum[255];
    }
    storageBarrier();
    workgroupBarrier();
    let nd = gin[H_NDRAW];
    let cap = gin[H_CAP];
    let base = gin[H_TBASE];
    for (var d = li; d < nd; d = d + 256u) {
        DB = gin[H_DESC] + d * DESC_WORDS;
        let t0 = G(D_TBASE);
        let t1 = t0 + G(D_TCOUNT);
        var a = scan[ntri + nb];
        if (t0 < ntri) { a = scan[ntri + t0 / 256u] + scan[t0]; }
        var e = scan[ntri + nb];
        if (t1 < ntri) { e = scan[ntri + t1 / 256u] + scan[t1]; }
        a = min(a, cap);
        e = min(e, cap);
        args[4u * d] = 3u * (e - a);
        args[4u * d + 1u] = 1u;
        args[4u * d + 2u] = 3u * (base + a);
        args[4u * d + 3u] = 0u;
    }
    if (li == 0u) {
        // Triangles the batch wanted (more than `cap`: some left out).
        args[4u * nd] = scan[ntri + nb];
    }
}

// Pass 3: the triangle records.
@compute @workgroup_size(256)
fn tri_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    Z = gin[H_ZERO];
    let ntri = gin[H_NTRI];
    let t = gid.x;
    if (t >= ntri) { return; }
    let at = scan[ntri + t / 256u] + scan[t];
    if (at >= gin[H_CAP]) { return; }
    clip_setup(t, at);
}
