// Surface operations: native memory bytes <-> the k x k image of a
// surface, the display transfer engine and the LCD scan-out, all on the
// image. A colour surface is an RGBA8 image whose rows are the buffer's
// stored rows (memory order); a depth surface a depth / stencil image of
// the same shape. Pixel formats and layouts follow `fb.rs` / `hires.rs`.

struct P {
    // Native buffer: width, rows, scale, lay (0 tiled, 1 block32,
    // 2 linear), format (colour 0-4 as `ColorFmt`, depth 0 D16 1 D24 2
    // D24S8), bytes per pixel, length in bytes, mode.
    w: u32,
    h: u32,
    k: u32,
    lay: u32,
    fmt: u32,
    bpp: u32,
    len: u32,
    mode: u32,
    // Operation specific.
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    hh: u32,
};

@group(0) @binding(0) var<uniform> p: P;

fn morton8(x: u32, y: u32) -> u32 {
    return (x & 1u) | ((y & 1u) << 1u) | ((x & 2u) << 1u) | ((y & 2u) << 2u) | ((x & 4u) << 2u) | ((y & 4u) << 3u);
}
fn morton_x(m: u32) -> u32 { return (m & 1u) | ((m >> 1u) & 2u) | ((m >> 2u) & 4u); }
fn morton_y(m: u32) -> u32 { return ((m >> 1u) & 1u) | ((m >> 2u) & 2u) | ((m >> 3u) & 4u); }

fn pindex(lay: u32, x: u32, row: u32, w: u32) -> u32 {
    if (lay == 2u) { return row * w + x; }
    if (lay == 1u) {
        let block = (row / 32u) * (w / 32u) + x / 32u;
        let tile = morton8((x / 8u) & 3u, (row / 8u) & 3u);
        return block * 1024u + tile * 64u + morton8(x & 7u, row & 7u);
    }
    return ((row / 8u) * (w / 8u) + x / 8u) * 64u + morton8(x & 7u, row & 7u);
}

fn pcoords(lay: u32, i: u32, w: u32) -> vec2<u32> {
    if (lay == 2u) { return vec2<u32>(i % w, i / w); }
    if (lay == 1u) {
        let block = i / 1024u;
        let t = (i / 64u) % 16u;
        let m = i % 64u;
        let bw = w / 32u;
        return vec2<u32>((block % bw) * 32u + morton_x(t) * 8u + morton_x(m), (block / bw) * 32u + morton_y(t) * 8u + morton_y(m));
    }
    let tile = i / 64u;
    let m = i % 64u;
    let tw = w / 8u;
    return vec2<u32>((tile % tw) * 8u + morton_x(m), (tile / tw) * 8u + morton_y(m));
}

fn x5(v: u32) -> u32 { return ((v << 3u) | (v >> 2u)) & 255u; }
fn x6(v: u32) -> u32 { return ((v << 2u) | (v >> 4u)) & 255u; }

// One pixel's bytes (little-endian in a u32) -> RGBA.
fn decode(fmt: u32, v: u32) -> vec4<u32> {
    switch (fmt) {
        case 0u: { return vec4<u32>(v >> 24u, (v >> 16u) & 255u, (v >> 8u) & 255u, v & 255u); }
        case 1u: { return vec4<u32>((v >> 16u) & 255u, (v >> 8u) & 255u, v & 255u, 255u); }
        case 2u: { return vec4<u32>(x5((v >> 11u) & 31u), x6((v >> 5u) & 63u), x5(v & 31u), 255u); }
        case 3u: { return vec4<u32>(x5((v >> 11u) & 31u), x5((v >> 6u) & 31u), x5((v >> 1u) & 31u), (v & 1u) * 255u); }
        default: { return vec4<u32>(((v >> 12u) & 15u) * 17u, ((v >> 8u) & 15u) * 17u, ((v >> 4u) & 15u) * 17u, (v & 15u) * 17u); }
    }
}

fn encode(fmt: u32, c: vec4<u32>) -> u32 {
    switch (fmt) {
        case 0u: { return (c.x << 24u) | (c.y << 16u) | (c.z << 8u) | c.w; }
        case 1u: { return (c.x << 16u) | (c.y << 8u) | c.z; }
        case 2u: { return ((c.x >> 3u) << 11u) | ((c.y >> 2u) << 5u) | (c.z >> 3u); }
        case 3u: { return ((c.x >> 3u) << 11u) | ((c.y >> 3u) << 6u) | ((c.z >> 3u) << 1u) | (c.w >> 7u); }
        default: { return ((c.x >> 4u) << 12u) | ((c.y >> 4u) << 8u) | ((c.z >> 4u) << 4u) | (c.w >> 4u); }
    }
}

fn quant(fmt: u32, c: vec4<u32>) -> vec4<u32> { return decode(fmt, encode(fmt, c)); }

fn to_u8(v: vec4<f32>) -> vec4<u32> { return vec4<u32>(round(clamp(v, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0)); }

// ---- seeding the image from memory ---------------------------------

@group(0) @binding(1) var<storage, read> native: array<u32>;
@group(0) @binding(2) var<storage, read> snap: array<u32>;

fn byte_of(buf_is_snap: bool, i: u32) -> u32 {
    var w = 0u;
    if (buf_is_snap) { w = snap[i >> 2u]; } else { w = native[i >> 2u]; }
    return (w >> ((i & 3u) * 8u)) & 255u;
}

fn pixel_bytes(is_snap: bool, i: u32) -> u32 {
    var v = 0u;
    for (var j = 0u; j < p.bpp; j = j + 1u) {
        v = v | (byte_of(is_snap, i * p.bpp + j) << (8u * j));
    }
    return v;
}

// The native pixel under image texel (x, y), or none (mask mode: only
// pixels memory changed since the snapshot).
fn seed_source(x: u32, y: u32) -> vec2<u32> {
    let i = pindex(p.lay, x / p.k, y / p.k, p.w);
    let v = pixel_bytes(false, i);
    if (p.mode == 1u && v == pixel_bytes(true, i)) { return vec2<u32>(0u, 0u); }
    return vec2<u32>(1u, v);
}

@group(0) @binding(3) var seed_dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn seed_color(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.w * p.k || id.y >= p.h * p.k) { return; }
    let s = seed_source(id.x, id.y);
    if (s.x == 0u) { return; }
    textureStore(seed_dst, vec2<i32>(id.xy), vec4<f32>(decode(p.fmt, s.y)) / 255.0);
}

struct FsIn {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> FsIn {
    var o: FsIn;
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return o;
}

fn depth_max() -> f32 { return select(16777215.0, 65535.0, p.fmt == 0u); }

// Depth (and stencil cleared to 0 by the pipeline) of changed pixels.
@fragment
fn seed_depth(v: FsIn) -> @builtin(frag_depth) f32 {
    let s = seed_source(u32(v.pos.x), u32(v.pos.y));
    if (s.x == 0u) { discard; }
    let d = select(s.y & 0xFFFFFFu, s.y & 0xFFFFu, p.fmt == 0u);
    if (DEPTH_EXACT) { return f32(d) / 16777216.0; }
    return f32(d) / depth_max();
}

// Stencil bit `p.a` set where the pixel's stencil has it (the pipeline
// replaces with 0xFF through a one-bit write mask).
@fragment
fn seed_stencil(v: FsIn) {
    let s = seed_source(u32(v.pos.x), u32(v.pos.y));
    if (s.x == 0u || ((s.y >> (24u + p.a)) & 1u) == 0u) { discard; }
}

// ---- writing back to memory ----------------------------------------

@group(0) @binding(4) var src_color: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(6) var src_depth: texture_depth_2d;
@group(0) @binding(7) var src_stencil: texture_2d<u32>;

// Native pixel i of a colour surface: the box average of its k x k block.
fn gather_color_px(i: u32) -> u32 {
    let xy = pcoords(p.lay, i, p.w);
    var acc = vec4<u32>(0u);
    for (var dy = 0u; dy < p.k; dy = dy + 1u) {
        for (var dx = 0u; dx < p.k; dx = dx + 1u) {
            let t = textureLoad(src_color, vec2<i32>(i32(xy.x * p.k + dx), i32(xy.y * p.k + dy)), 0);
            acc = acc + quant(p.fmt, to_u8(t));
        }
    }
    let n = p.k * p.k;
    return encode(p.fmt, (acc + vec4<u32>(n / 2u)) / n);
}

@compute @workgroup_size(64)
fn gather_color(@builtin(global_invocation_id) id: vec3<u32>) {
    let words = (p.len + 3u) / 4u;
    if (id.x >= words) { return; }
    var word = 0u;
    var last = 0xFFFFFFFFu;
    var px = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let b = id.x * 4u + j;
        if (b >= p.len) { break; }
        let i = b / p.bpp;
        if (i != last) { px = gather_color_px(i); last = i; }
        word = word | (((px >> (8u * (b % p.bpp))) & 255u) << (8u * j));
    }
    out_words[id.x] = word;
}

// Native pixel i of a depth surface: the sample nearest the block centre.
fn gather_depth_px(i: u32) -> u32 {
    let xy = pcoords(p.lay, i, p.w);
    let c = vec2<i32>(i32(xy.x * p.k + p.k / 2u), i32(xy.y * p.k + p.k / 2u));
    var scale = depth_max();
    if (DEPTH_EXACT) { scale = 16777216.0; }
    let d = u32(round(textureLoad(src_depth, c, 0) * scale));
    if (p.fmt == 2u) {
        let s = textureLoad(src_stencil, c, 0).x;
        return (d & 0xFFFFFFu) | (s << 24u);
    }
    return d;
}

@compute @workgroup_size(64)
fn gather_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    let words = (p.len + 3u) / 4u;
    if (id.x >= words) { return; }
    var word = 0u;
    var last = 0xFFFFFFFFu;
    var px = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let b = id.x * 4u + j;
        if (b >= p.len) { break; }
        let i = b / p.bpp;
        if (i != last) { px = gather_depth_px(i); last = i; }
        word = word | (((px >> (8u * (b % p.bpp))) & 255u) << (8u * j));
    }
    out_words[id.x] = word;
}

// ---- display transfer -------------------------------------------------
// p.a = first source image row, p.b = sx | sy << 4 | flip << 8,
// p.c = output width, p.d = output lines (both at the scale),
// p.e = output stride, p.f = output rows (at the scale),
// p.fmt = input format (quantized), p.g = output format.

@group(0) @binding(8) var xfer_dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn transfer(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= p.c || y >= p.d) { return; }
    let sx = p.b & 15u;
    let sy = (p.b >> 4u) & 15u;
    var acc = vec4<u32>(0u);
    for (var dy = 0u; dy < (1u << sy); dy = dy + 1u) {
        for (var dx = 0u; dx < (1u << sx); dx = dx + 1u) {
            let t = textureLoad(src_color, vec2<i32>(i32((x << sx) + dx), i32(p.a + (y << sy) + dy)), 0);
            acc = acc + quant(p.fmt, to_u8(t));
        }
    }
    let c = acc / ((1u << sx) * (1u << sy));
    var row = y;
    if (((p.b >> 8u) & 1u) != 0u) { row = p.d - 1u - y; }
    if (x >= p.e || row >= p.f) { return; }
    textureStore(xfer_dst, vec2<i32>(i32(x), i32(row)), vec4<f32>(quant(p.g, c)) / 255.0);
}

// ---- LCD scan-out -------------------------------------------------------
// p.a = first image row of the framebuffer, p.c = screen width, p.d =
// screen height (both at the scale), p.fmt = LCD format.

@compute @workgroup_size(8, 8)
fn screen(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.c || id.y >= p.d) { return; }
    // Stored row = screen column, first pixel of a row = screen bottom.
    let t = textureLoad(src_color, vec2<i32>(i32(p.d - 1u - id.y), i32(p.a + id.x)), 0);
    let c = quant(p.fmt, to_u8(t));
    out_words[id.y * p.c + id.x] = c.x | (c.y << 8u) | (c.z << 16u) | (255u << 24u);
}
