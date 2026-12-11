//! Texture combiners (TEXENV0-5): sources, operands, the RGB / alpha
//! combine functions, scales and the combiner buffer with its update
//! masks. All in 8-bit integer arithmetic.

use super::regs::*;

/// One stage, decoded.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stage {
    pub src_rgb: [u8; 3],
    pub src_a: [u8; 3],
    pub op_rgb: [u8; 3],
    pub op_a: [u8; 3],
    pub fn_rgb: u8,
    pub fn_a: u8,
    pub color: [u8; 4],
    pub scale_rgb: u8,
    pub scale_a: u8,
}

impl Stage {
    pub fn from_regs(r: &[u32], base: usize) -> Stage {
        let s = r[base];
        let o = r[base + 1];
        let c = r[base + 2];
        let sc = r[base + 4];
        Stage {
            src_rgb: [
                bits(s, 0, 3) as u8,
                bits(s, 4, 7) as u8,
                bits(s, 8, 11) as u8,
            ],
            src_a: [
                bits(s, 16, 19) as u8,
                bits(s, 20, 23) as u8,
                bits(s, 24, 27) as u8,
            ],
            op_rgb: [
                bits(o, 0, 3) as u8,
                bits(o, 4, 7) as u8,
                bits(o, 8, 11) as u8,
            ],
            op_a: [
                bits(o, 12, 14) as u8,
                bits(o, 16, 18) as u8,
                bits(o, 20, 22) as u8,
            ],
            fn_rgb: bits(c, 0, 3) as u8,
            fn_a: bits(c, 16, 19) as u8,
            color: r[base + 3].to_le_bytes(),
            scale_rgb: bits(sc, 0, 1) as u8,
            scale_a: bits(sc, 16, 17) as u8,
        }
    }

    /// A stage that passes "previous" through unchanged.
    pub fn is_passthrough(&self) -> bool {
        self.fn_rgb == 0
            && self.fn_a == 0
            && self.src_rgb[0] == 15
            && self.src_a[0] == 15
            && self.op_rgb[0] == 0
            && self.op_a[0] == 0
            && self.scale_rgb == 0
            && self.scale_a == 0
    }
}

#[derive(Clone, Debug, Default)]
pub struct Combiner {
    pub stages: [Stage; 6],
    pub buffer_color: [u8; 4],
    /// Bit k ("TexEnv k+1 buffer input"): the buffer takes stage k's
    /// output, which stage k + 2 and later read — one stage of delay.
    /// Stage 0 reads zero, stage 1 the buffer colour (RGB).
    pub update_rgb: u8,
    pub update_a: u8,
    /// Stages that do something (passthrough stages at the end skipped).
    pub active: usize,
}

impl Combiner {
    pub fn from_regs(r: &[u32]) -> Combiner {
        let mut stages = [Stage::default(); 6];
        for (k, &b) in TEXENV_BASE.iter().enumerate() {
            stages[k] = Stage::from_regs(r, b);
        }
        let mut active = 6;
        while active > 1 && stages[active - 1].is_passthrough() {
            active -= 1;
        }
        let u = r[TEXENV_UPDATE_BUFFER];
        Combiner {
            stages,
            buffer_color: r[TEXENV_BUFFER_COLOR].to_le_bytes(),
            update_rgb: bits(u, 8, 11) as u8,
            update_a: bits(u, 12, 15) as u8,
            active,
        }
    }

    /// Which inputs any stage reads (bit per source id).
    pub fn sources_used(&self) -> u32 {
        let mut m = 0;
        for s in &self.stages[..self.active] {
            for k in 0..3 {
                m |= 1 << s.src_rgb[k] | 1 << s.src_a[k];
            }
        }
        m
    }

    /// Runs the stages. `inputs` = the colours for sources 0..=6
    /// (primary, fragment primary, fragment secondary, textures 0-3).
    #[inline]
    pub fn run(&self, inputs: &[[u8; 4]; 7]) -> [u8; 4] {
        let mut prev = [0u8; 4];
        // `buf` = what this stage reads, `next` = what the next one reads.
        let mut buf = [0u8; 4];
        let mut next = self.buffer_color;
        for k in 0..self.active {
            let st = &self.stages[k];
            let first = k == 0;
            let src = |id: u8, slot: usize, srcs: &[u8; 3]| -> [u8; 4] {
                match id {
                    0..=6 => inputs[id as usize],
                    13 => buf,
                    14 => st.color,
                    15 if !first => prev,
                    15 => {
                        // First stage: "previous" reads the third source
                        // (zero if that is "previous" too).
                        let s2 = srcs[2];
                        match s2 {
                            _ if slot == 2 => [0; 4],
                            0..=6 => inputs[s2 as usize],
                            14 => st.color,
                            _ => [0; 4],
                        }
                    }
                    _ => [0; 4],
                }
            };
            let nr = args(st.fn_rgb);
            let a0 = op_rgb(st.op_rgb[0], src(st.src_rgb[0], 0, &st.src_rgb));
            let a1 = if nr > 1 {
                op_rgb(st.op_rgb[1], src(st.src_rgb[1], 1, &st.src_rgb))
            } else {
                [0; 3]
            };
            let a2 = if nr > 2 {
                op_rgb(st.op_rgb[2], src(st.src_rgb[2], 2, &st.src_rgb))
            } else {
                [0; 3]
            };
            let na = args(st.fn_a);
            let b0 = op_a(st.op_a[0], src(st.src_a[0], 0, &st.src_a));
            let b1 = if na > 1 {
                op_a(st.op_a[1], src(st.src_a[1], 1, &st.src_a))
            } else {
                0
            };
            let b2 = if na > 2 {
                op_a(st.op_a[2], src(st.src_a[2], 2, &st.src_a))
            } else {
                0
            };
            let mut out = [0u8; 4];
            let rgb = combine3(st.fn_rgb, a0, a1, a2);
            out[..3].copy_from_slice(&rgb);
            out[3] = if st.fn_rgb == 7 {
                rgb[0]
            } else {
                combine(st.fn_a, b0, b1, b2)
            };
            if st.scale_rgb != 0 {
                let s = st.scale_rgb.min(2);
                for c in 0..3 {
                    out[c] = ((out[c] as u32) << s).min(255) as u8;
                }
            }
            if st.scale_a != 0 {
                out[3] = ((out[3] as u32) << st.scale_a.min(2)).min(255) as u8;
            }
            // The buffer: stage k's output reaches stage k + 2.
            let mut after = next;
            if k < 4 {
                if self.update_rgb >> k & 1 != 0 {
                    after[0] = out[0];
                    after[1] = out[1];
                    after[2] = out[2];
                }
                if self.update_a >> k & 1 != 0 {
                    after[3] = out[3];
                }
            }
            buf = next;
            next = after;
            prev = out;
        }
        prev
    }
}

/// Fragments per span (`Combiner::run_span`).
pub const SPAN: usize = 64;
/// One RGBA colour.
pub type Px = [u8; 4];

/// Where a stage argument comes from in `run_span`.
#[derive(Clone, Copy)]
enum Src {
    Input(usize),
    Buf,
    Prev,
    Const([u8; 4]),
}

impl Combiner {
    /// `run` for `m` fragments at once, stage by stage, so every
    /// per-stage decision is taken once per span instead of once per
    /// fragment. `inputs[k][i]` = source k of fragment i. Results are
    /// exactly `run`'s.
    pub fn run_span(&self, inputs: &[[Px; SPAN]; 7], m: usize, out: &mut [Px; SPAN]) {
        #[cfg(target_arch = "x86_64")]
        if self.stages[..self.active]
            .iter()
            .all(|st| st.fn_rgb != 6 && st.fn_rgb != 7)
        {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            unsafe { sse::run_span(self, inputs, m, out) };
            return;
        }
        self.run_span_scalar(inputs, m, out);
    }

    /// `run_span` one fragment at a time per stage (any function).
    pub fn run_span_scalar(&self, inputs: &[[Px; SPAN]; 7], m: usize, out: &mut [Px; SPAN]) {
        let m = m.min(SPAN);
        let mut prev = [[0u8; 4]; SPAN];
        // `buf` = what this stage reads, `next` = what the next one reads.
        let mut buf = [[0u8; 4]; SPAN];
        let mut next = [self.buffer_color; SPAN];
        let mut cst = [[0u8; 4]; SPAN];
        let mut a = [[[0u8; 4]; SPAN]; 3];
        let mut b = [[0u8; SPAN]; 3];
        for k in 0..self.active {
            let st = &self.stages[k];
            let first = k == 0;
            let resolve = |id: u8, slot: usize, srcs: &[u8; 3]| -> Src {
                match id {
                    0..=6 => Src::Input(id as usize),
                    13 => Src::Buf,
                    14 => Src::Const(st.color),
                    15 if !first => Src::Prev,
                    15 => match srcs[2] {
                        _ if slot == 2 => Src::Const([0; 4]),
                        s2 @ 0..=6 => Src::Input(s2 as usize),
                        14 => Src::Const(st.color),
                        _ => Src::Const([0; 4]),
                    },
                    _ => Src::Const([0; 4]),
                }
            };
            let nr = args(st.fn_rgb);
            let na = args(st.fn_a);
            for j in 0..3 {
                let need_rgb = j < nr;
                let need_a = j < na;
                if !need_rgb && !need_a {
                    continue;
                }
                if need_rgb {
                    let src = resolve(st.src_rgb[j], j, &st.src_rgb);
                    let sl: &[Px; SPAN] = match src {
                        Src::Input(i) => &inputs[i],
                        Src::Buf => &buf,
                        Src::Prev => &prev,
                        Src::Const(c) => {
                            cst[..m].fill(c);
                            &cst
                        }
                    };
                    op_rgb_span(st.op_rgb[j], &sl[..m], &mut a[j][..m]);
                }
                if need_a {
                    let src = resolve(st.src_a[j], j, &st.src_a);
                    let sl: &[Px; SPAN] = match src {
                        Src::Input(i) => &inputs[i],
                        Src::Buf => &buf,
                        Src::Prev => &prev,
                        Src::Const(c) => {
                            cst[..m].fill(c);
                            &cst
                        }
                    };
                    op_a_span(st.op_a[j], &sl[..m], &mut b[j][..m]);
                }
            }
            let [a0, a1, a2] = &a;
            rgb_span(st.fn_rgb, &a0[..m], &a1[..m], &a2[..m], &mut out[..m]);
            if st.fn_rgb == 7 {
                for o in out[..m].iter_mut() {
                    o[3] = o[0];
                }
            } else {
                let [b0, b1, b2] = &b;
                alpha_span(st.fn_a, &b0[..m], &b1[..m], &b2[..m], &mut out[..m]);
            }
            if st.scale_rgb != 0 {
                let s = st.scale_rgb.min(2);
                for o in out[..m].iter_mut() {
                    for c in 0..3 {
                        o[c] = ((o[c] as u32) << s).min(255) as u8;
                    }
                }
            }
            if st.scale_a != 0 {
                let s = st.scale_a.min(2);
                for o in out[..m].iter_mut() {
                    o[3] = ((o[3] as u32) << s).min(255) as u8;
                }
            }
            // The buffer: stage k's output reaches stage k + 2.
            buf[..m].copy_from_slice(&next[..m]);
            if k < 4 {
                let (ur, ua) = (self.update_rgb >> k & 1 != 0, self.update_a >> k & 1 != 0);
                if ur || ua {
                    for (d, o) in next[..m].iter_mut().zip(out[..m].iter()) {
                        if ur {
                            d[0] = o[0];
                            d[1] = o[1];
                            d[2] = o[2];
                        }
                        if ua {
                            d[3] = o[3];
                        }
                    }
                }
            }
            if k + 1 < self.active {
                prev[..m].copy_from_slice(&out[..m]);
            }
        }
        if self.active == 0 {
            out[..m].fill([0; 4]);
        }
    }
}

/// The combiner on four fragments per SSE2 register (RGBA bytes in each
/// 32-bit lane), every function in exact integer arithmetic. DOT3 stages
/// use the scalar path.
#[cfg(target_arch = "x86_64")]
mod sse {
    use super::{Combiner, Px, SPAN, Src, args};
    use std::arch::x86_64::*;

    const Q: usize = SPAN / 4;

    /// floor(t / 255) for t <= 65535 in 16-bit lanes.
    #[inline(always)]
    unsafe fn div255(t: __m128i) -> __m128i {
        unsafe { _mm_srli_epi16(_mm_mulhi_epu16(t, _mm_set1_epi16(0x8081u16 as i16)), 7) }
    }

    /// Byte k of each 32-bit lane copied to bytes 0-2.
    #[inline(always)]
    unsafe fn spread(v: __m128i, k: i32) -> __m128i {
        unsafe {
            let x = match k {
                0 => _mm_and_si128(v, _mm_set1_epi32(0xFF)),
                1 => _mm_and_si128(_mm_srli_epi32(v, 8), _mm_set1_epi32(0xFF)),
                2 => _mm_and_si128(_mm_srli_epi32(v, 16), _mm_set1_epi32(0xFF)),
                _ => _mm_srli_epi32(v, 24),
            };
            _mm_or_si128(_mm_or_si128(x, _mm_slli_epi32(x, 8)), _mm_slli_epi32(x, 16))
        }
    }

    /// RGB operand (bytes 0-2; byte 3 left undefined).
    #[inline(always)]
    unsafe fn op_rgb(op: u8, v: __m128i) -> __m128i {
        unsafe {
            let ones = _mm_set1_epi32(-1);
            match op {
                1 => _mm_xor_si128(v, ones),
                2 => spread(v, 3),
                3 => _mm_xor_si128(spread(v, 3), ones),
                4 => spread(v, 0),
                5 => _mm_xor_si128(spread(v, 0), ones),
                8 => spread(v, 1),
                9 => _mm_xor_si128(spread(v, 1), ones),
                12 => spread(v, 2),
                13 => _mm_xor_si128(spread(v, 2), ones),
                _ => v,
            }
        }
    }

    /// Alpha operand, in byte 3 (bytes 0-2 zero).
    #[inline(always)]
    unsafe fn op_a(op: u8, v: __m128i) -> __m128i {
        unsafe {
            let v = if op & 1 != 0 {
                _mm_xor_si128(v, _mm_set1_epi32(-1))
            } else {
                v
            };
            let x = match op & 7 {
                0 | 1 => v,
                2 | 3 => _mm_slli_epi32(v, 24),
                4 | 5 => _mm_slli_epi32(v, 16),
                _ => _mm_slli_epi32(v, 8),
            };
            _mm_and_si128(x, _mm_set1_epi32(0xFF00_0000u32 as i32))
        }
    }

    /// The combine function on every byte (`combine` / `combine3`).
    #[inline(always)]
    unsafe fn func(f: u8, a: __m128i, b: __m128i, c: __m128i) -> __m128i {
        unsafe {
            let z = _mm_setzero_si128();
            match f {
                1 | 3 | 4 | 8 | 9 => {
                    let lo = |x: __m128i| _mm_unpacklo_epi8(x, z);
                    let hi = |x: __m128i| _mm_unpackhi_epi8(x, z);
                    let half = |a: __m128i, b: __m128i, c: __m128i| match f {
                        1 => div255(_mm_mullo_epi16(a, b)),
                        3 => _mm_sub_epi16(_mm_add_epi16(a, b), _mm_set1_epi16(128)),
                        4 => {
                            let ic = _mm_sub_epi16(_mm_set1_epi16(255), c);
                            div255(_mm_add_epi16(_mm_mullo_epi16(a, c), _mm_mullo_epi16(b, ic)))
                        }
                        8 => _mm_add_epi16(div255(_mm_mullo_epi16(a, b)), c),
                        _ => {
                            let s = _mm_min_epi16(_mm_add_epi16(a, b), _mm_set1_epi16(255));
                            div255(_mm_mullo_epi16(s, c))
                        }
                    };
                    _mm_packus_epi16(half(lo(a), lo(b), lo(c)), half(hi(a), hi(b), hi(c)))
                }
                2 => _mm_adds_epu8(a, b),
                5 => _mm_subs_epu8(a, b),
                _ => a,
            }
        }
    }

    /// Exactly `Combiner::run_span_scalar` for stages without DOT3.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn run_span(
        c: &Combiner,
        inputs: &[[Px; SPAN]; 7],
        m: usize,
        out: &mut [Px; SPAN],
    ) {
        let m = m.min(SPAN);
        let n4 = m.div_ceil(4);
        let z = _mm_setzero_si128();
        let mut prev = [z; Q];
        // `buf` = what this stage reads, `nbuf` = what the next one reads.
        let mut buf = [z; Q];
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFF);
        let a_mask = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let bufc = _mm_set1_epi32(u32::from_le_bytes(c.buffer_color) as i32);
        let mut nbuf = [bufc; Q];
        for k in 0..c.active {
            let st = &c.stages[k];
            let first = k == 0;
            let resolve = |id: u8, slot: usize, srcs: &[u8; 3]| -> Src {
                match id {
                    0..=6 => Src::Input(id as usize),
                    13 => Src::Buf,
                    14 => Src::Const(st.color),
                    15 if !first => Src::Prev,
                    15 => match srcs[2] {
                        _ if slot == 2 => Src::Const([0; 4]),
                        s2 @ 0..=6 => Src::Input(s2 as usize),
                        14 => Src::Const(st.color),
                        _ => Src::Const([0; 4]),
                    },
                    _ => Src::Const([0; 4]),
                }
            };
            let (nr, na) = (args(st.fn_rgb), args(st.fn_a));
            let srgb: [Src; 3] = std::array::from_fn(|j| resolve(st.src_rgb[j], j, &st.src_rgb));
            let sa: [Src; 3] = std::array::from_fn(|j| resolve(st.src_a[j], j, &st.src_a));
            let same_fn = st.fn_rgb == st.fn_a;
            let (ur, ua) = (c.update_rgb >> k & 1 != 0, c.update_a >> k & 1 != 0);
            let upd = _mm_or_si128(if ur { rgb_mask } else { z }, if ua { a_mask } else { z });
            let mut next = [z; Q];
            for q in 0..n4 {
                let fetch = |s: Src| match s {
                    Src::Input(i) => unsafe {
                        _mm_loadu_si128(inputs[i].as_ptr().add(4 * q) as *const __m128i)
                    },
                    Src::Buf => buf[q],
                    Src::Prev => prev[q],
                    Src::Const(v) => _mm_set1_epi32(u32::from_le_bytes(v) as i32),
                };
                let mut a = [z; 3];
                for j in 0..3 {
                    let r = if j < nr {
                        _mm_and_si128(unsafe { op_rgb(st.op_rgb[j], fetch(srgb[j])) }, rgb_mask)
                    } else {
                        z
                    };
                    let al = if j < na {
                        unsafe { op_a(st.op_a[j], fetch(sa[j])) }
                    } else {
                        z
                    };
                    a[j] = _mm_or_si128(r, al);
                }
                let mut o = if same_fn {
                    unsafe { func(st.fn_rgb, a[0], a[1], a[2]) }
                } else {
                    _mm_or_si128(
                        _mm_and_si128(unsafe { func(st.fn_rgb, a[0], a[1], a[2]) }, rgb_mask),
                        _mm_and_si128(unsafe { func(st.fn_a, a[0], a[1], a[2]) }, a_mask),
                    )
                };
                // Scales: x2 / x4 saturating (rgb and alpha apart).
                let sr = st.scale_rgb.min(2);
                let sa2 = st.scale_a.min(2);
                if sr != 0 || sa2 != 0 {
                    let mut x = o;
                    let mut y = o;
                    for _ in 0..sr {
                        x = _mm_adds_epu8(x, x);
                    }
                    for _ in 0..sa2 {
                        y = _mm_adds_epu8(y, y);
                    }
                    o = _mm_or_si128(_mm_and_si128(x, rgb_mask), _mm_and_si128(y, a_mask));
                }
                // The buffer: stage k's output reaches stage k + 2.
                let b1 = nbuf[q];
                buf[q] = b1;
                if k < 4 {
                    nbuf[q] = _mm_or_si128(_mm_and_si128(o, upd), _mm_andnot_si128(upd, b1));
                }
                next[q] = o;
            }
            prev = next;
        }
        for q in 0..n4 {
            let mut tmp = [[0u8; 4]; 4];
            unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, prev[q]) };
            for l in 0..4 {
                if 4 * q + l < m {
                    out[4 * q + l] = tmp[l];
                }
            }
        }
    }
}

macro_rules! const_dispatch {
    ($v:expr, $f:ident, ($($arg:expr),*)) => {
        match $v {
            0 => $f::<0>($($arg),*),
            1 => $f::<1>($($arg),*),
            2 => $f::<2>($($arg),*),
            3 => $f::<3>($($arg),*),
            4 => $f::<4>($($arg),*),
            5 => $f::<5>($($arg),*),
            6 => $f::<6>($($arg),*),
            7 => $f::<7>($($arg),*),
            8 => $f::<8>($($arg),*),
            9 => $f::<9>($($arg),*),
            10 => $f::<10>($($arg),*),
            11 => $f::<11>($($arg),*),
            12 => $f::<12>($($arg),*),
            13 => $f::<13>($($arg),*),
            14 => $f::<14>($($arg),*),
            _ => $f::<15>($($arg),*),
        }
    };
}

fn op_rgb_span(op: u8, src: &[Px], dst: &mut [Px]) {
    fn go<const OP: u8>(src: &[Px], dst: &mut [Px]) {
        for (d, s) in dst.iter_mut().zip(src) {
            let v = op_rgb(OP, *s);
            *d = [v[0], v[1], v[2], 0];
        }
    }
    const_dispatch!(op & 15, go, (src, dst))
}

fn op_a_span(op: u8, src: &[Px], dst: &mut [u8]) {
    fn go<const OP: u8>(src: &[Px], dst: &mut [u8]) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = op_a(OP, *s);
        }
    }
    const_dispatch!(op & 7, go, (src, dst))
}

/// Writes the RGB of `out` (alpha left alone).
fn rgb_span(f: u8, a: &[Px], b: &[Px], c: &[Px], out: &mut [Px]) {
    fn go<const F: u8>(a: &[Px], b: &[Px], c: &[Px], out: &mut [Px]) {
        for i in 0..out.len().min(a.len()).min(b.len()).min(c.len()) {
            let (x, y, z) = (a[i], b[i], c[i]);
            let v = combine3(
                F,
                [x[0], x[1], x[2]],
                [y[0], y[1], y[2]],
                [z[0], z[1], z[2]],
            );
            out[i][0] = v[0];
            out[i][1] = v[1];
            out[i][2] = v[2];
        }
    }
    const_dispatch!(f & 15, go, (a, b, c, out))
}

fn alpha_span(f: u8, a: &[u8], b: &[u8], c: &[u8], out: &mut [Px]) {
    fn go<const F: u8>(a: &[u8], b: &[u8], c: &[u8], out: &mut [Px]) {
        for i in 0..out.len().min(a.len()).min(b.len()).min(c.len()) {
            out[i][3] = combine(F, a[i], b[i], c[i]);
        }
    }
    const_dispatch!(f & 15, go, (a, b, c, out))
}

/// The RGB combine function on three channels at once.
#[inline(always)]
fn combine3(f: u8, a: [u8; 3], b: [u8; 3], c: [u8; 3]) -> [u8; 3] {
    let m = |x: u8, y: u8| (x as u32 * y as u32 / 255) as u8;
    match f {
        0 => a,
        1 => [m(a[0], b[0]), m(a[1], b[1]), m(a[2], b[2])],
        2 => [
            a[0].saturating_add(b[0]),
            a[1].saturating_add(b[1]),
            a[2].saturating_add(b[2]),
        ],
        5 => [
            a[0].saturating_sub(b[0]),
            a[1].saturating_sub(b[1]),
            a[2].saturating_sub(b[2]),
        ],
        6 | 7 => [dot3(a, b); 3],
        _ => [
            combine(f, a[0], b[0], c[0]),
            combine(f, a[1], b[1], c[1]),
            combine(f, a[2], b[2], c[2]),
        ],
    }
}

#[inline(always)]
fn args(f: u8) -> usize {
    match f {
        0 => 1,
        1 | 2 | 3 | 5 | 6 | 7 => 2,
        _ => 3,
    }
}

#[inline(always)]
fn op_rgb(op: u8, c: [u8; 4]) -> [u8; 3] {
    let inv = |v: [u8; 3]| v.map(|x| 255 - x);
    match op {
        0 => [c[0], c[1], c[2]],
        1 => inv([c[0], c[1], c[2]]),
        2 => [c[3]; 3],
        3 => [255 - c[3]; 3],
        4 => [c[0]; 3],
        5 => [255 - c[0]; 3],
        8 => [c[1]; 3],
        9 => [255 - c[1]; 3],
        12 => [c[2]; 3],
        13 => [255 - c[2]; 3],
        _ => [c[0], c[1], c[2]],
    }
}

#[inline(always)]
fn op_a(op: u8, c: [u8; 4]) -> u8 {
    match op & 7 {
        0 => c[3],
        1 => 255 - c[3],
        2 => c[0],
        3 => 255 - c[0],
        4 => c[1],
        5 => 255 - c[1],
        6 => c[2],
        _ => 255 - c[2],
    }
}

#[inline(always)]
fn combine(f: u8, a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let v = match f {
        0 => a,
        1 => a * b / 255,
        2 => a + b,
        3 => a + b - 128,
        4 => (a * c + b * (255 - c)) / 255,
        5 => a - b,
        8 => a * b / 255 + c,
        9 => (a + b).min(255) * c / 255,
        _ => a,
    };
    v.clamp(0, 255) as u8
}

/// 4 * ((a - 0.5) . (b - 0.5)) in bytes.
#[inline(always)]
fn dot3(a: [u8; 3], b: [u8; 3]) -> u8 {
    let mut s = 0i32;
    for c in 0..3 {
        s += (a[c] as i32 * 2 - 255) * (b[c] as i32 * 2 - 255);
    }
    // s / (255 * 255) is the dot of vectors in [-1, 1]; output 255 * dot.
    (s / 255).clamp(0, 255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(src: [u8; 3], op: [u8; 3], f: u8) -> Stage {
        Stage {
            src_rgb: src,
            src_a: src,
            op_rgb: op,
            op_a: [0; 3],
            fn_rgb: f,
            fn_a: f,
            ..Stage::default()
        }
    }

    fn one(st: Stage, inputs: &[[u8; 4]; 7]) -> [u8; 4] {
        let mut c = Combiner::default();
        c.stages[0] = st;
        c.active = 1;
        c.run(inputs)
    }

    fn inputs() -> [[u8; 4]; 7] {
        [
            [200, 100, 50, 255],
            [0; 4],
            [0; 4],
            [100, 100, 100, 128],
            [0; 4],
            [0; 4],
            [0; 4],
        ]
    }

    #[test]
    fn combine_functions() {
        let i = inputs();
        assert_eq!(
            one(stage([0, 3, 0], [0; 3], 0), &i),
            [200, 100, 50, 255],
            "replace"
        );
        assert_eq!(
            one(stage([0, 3, 0], [0; 3], 1), &i),
            [78, 39, 19, 128],
            "modulate"
        );
        assert_eq!(
            one(stage([0, 3, 0], [0; 3], 2), &i),
            [255, 200, 150, 255],
            "add saturates"
        );
        assert_eq!(
            one(stage([0, 3, 0], [0; 3], 3), &i),
            [172, 72, 22, 255],
            "add signed"
        );
        assert_eq!(
            one(stage([0, 3, 0], [0; 3], 5), &i),
            [100, 0, 0, 127],
            "subtract"
        );
        // interpolate(a, b, c): c = texture 0 alpha (128).
        let mut st = stage([0, 1, 3], [0, 0, 2], 4);
        st.op_a = [0, 0, 0];
        assert_eq!(one(st, &i)[0], ((200 * 128) / 255) as u8);
        assert_eq!(
            one(stage([0, 3, 3], [0; 3], 8), &i)[0],
            178,
            "multiply then add"
        );
        assert_eq!(
            one(stage([0, 3, 3], [0; 3], 9), &i)[1],
            78,
            "add then multiply"
        );
    }

    #[test]
    fn operands_and_constant() {
        let i = inputs();
        let mut st = stage([14, 0, 0], [1, 0, 0], 0);
        st.color = [10, 20, 30, 40];
        st.op_a = [1, 0, 0];
        assert_eq!(one(st, &i), [245, 235, 225, 215], "one minus constant");
        let st = stage([0, 0, 0], [8, 0, 0], 0);
        assert_eq!(one(st, &i)[..3], [100; 3], "source green");
        let mut st = stage([0, 0, 0], [2, 0, 0], 0);
        st.op_a = [6, 0, 0];
        assert_eq!(one(st, &i), [255, 255, 255, 50], "alpha / blue operands");
    }

    #[test]
    fn dot3_and_scale() {
        let mut i = inputs();
        i[0] = [255, 128, 128, 255];
        i[3] = [255, 128, 128, 255];
        let st = stage([0, 3, 0], [0; 3], 6);
        let o = one(st, &i);
        assert!(o[0] >= 250 && o[0] == o[1] && o[1] == o[2], "{o:?}");
        assert_eq!(o[3], 255, "DOT3_RGB keeps the alpha function");
        let st = stage([0, 3, 0], [0; 3], 7);
        assert_eq!(one(st, &i)[3], one(st, &i)[0], "DOT3_RGBA");
        let mut st = stage([3, 0, 0], [0; 3], 0);
        st.scale_rgb = 1;
        st.scale_a = 2;
        assert_eq!(one(st, &i), [255, 255, 255, 255]);
        i[3] = [60, 10, 0, 40];
        assert_eq!(one(st, &i), [120, 20, 0, 160]);
    }

    #[test]
    fn span_paths_match_run() {
        let mut seed = 0x51ED_2701u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let src = [0u8, 1, 2, 3, 4, 5, 6, 13, 14, 15, 7, 12];
        for round in 0..4000 {
            let mut c = Combiner::default();
            for st in c.stages.iter_mut() {
                let mut r = || src[(rnd() % src.len() as u32) as usize];
                st.src_rgb = [r(), r(), r()];
                st.src_a = [r(), r(), r()];
                st.op_rgb = [(rnd() % 16) as u8, (rnd() % 16) as u8, (rnd() % 16) as u8];
                st.op_a = [(rnd() % 8) as u8, (rnd() % 8) as u8, (rnd() % 8) as u8];
                // DOT3 only now and then (it takes the scalar path).
                let f = |x: u32| {
                    (if round % 5 == 0 {
                        x % 16
                    } else {
                        [0, 1, 2, 3, 4, 5, 8, 9, 10, 15][(x % 10) as usize]
                    }) as u8
                };
                st.fn_rgb = f(rnd());
                st.fn_a = if rnd() % 3 == 0 {
                    st.fn_rgb
                } else {
                    (rnd() % 16) as u8
                };
                st.color = rnd().to_le_bytes();
                st.scale_rgb = (rnd() % 4) as u8;
                st.scale_a = (rnd() % 4) as u8;
            }
            c.buffer_color = rnd().to_le_bytes();
            c.update_rgb = (rnd() % 16) as u8;
            c.update_a = (rnd() % 16) as u8;
            c.active = 1 + (rnd() % 6) as usize;
            let m = 1 + (rnd() as usize % SPAN);
            let mut inputs = [[[0u8; 4]; SPAN]; 7];
            for k in 0..7 {
                for i in 0..SPAN {
                    inputs[k][i] = match rnd() % 8 {
                        0 => [0; 4],
                        1 => [255; 4],
                        2 => [128; 4],
                        _ => rnd().to_le_bytes(),
                    };
                }
            }
            let mut a = [[0u8; 4]; SPAN];
            let mut b = [[0u8; 4]; SPAN];
            c.run_span(&inputs, m, &mut a);
            c.run_span_scalar(&inputs, m, &mut b);
            for i in 0..m {
                let one: [[u8; 4]; 7] = std::array::from_fn(|k| inputs[k][i]);
                let want = c.run(&one);
                assert_eq!(a[i], want, "round {round} fragment {i} (fast)");
                assert_eq!(b[i], want, "round {round} fragment {i} (scalar span)");
            }
        }
    }

    #[test]
    fn previous_and_buffer() {
        let i = inputs();
        let mut c = Combiner::default();
        // Stage 0: primary; stage 1: tex0; stage 2: previous buffer.
        c.stages[0] = stage([0, 0, 0], [0; 3], 0);
        c.stages[1] = stage([3, 0, 0], [0; 3], 0);
        c.stages[2] = stage([13, 0, 0], [0; 3], 0);
        c.active = 3;
        c.buffer_color = [1, 2, 3, 4];
        // No update bits: stage 2 sees the initial buffer colour.
        assert_eq!(c.run(&i), [1, 2, 3, 4]);
        // Bit 0: the buffer takes stage 0's output; stage 2 sees it.
        c.update_rgb = 1;
        c.update_a = 1;
        assert_eq!(c.run(&i), [200, 100, 50, 255]);
        // Bit 0 RGB + bit 1: stage 1's output only reaches stage 3.
        c.update_rgb = 3;
        c.update_a = 2;
        assert_eq!(c.run(&i), [200, 100, 50, 4]);
        c.stages[3] = stage([13, 0, 0], [0; 3], 0);
        c.active = 4;
        assert_eq!(c.run(&i), [100, 100, 100, 128]);
        c.active = 3;
        // Stage 1 reads the buffer colour whatever the bits say.
        let mut c1 = c.clone();
        c1.stages[1] = stage([13, 0, 0], [0; 3], 0);
        c1.active = 2;
        assert_eq!(c1.run(&i), [1, 2, 3, 4]);
        // Stage 0's buffer reads as zero.
        let mut c0 = Combiner::default();
        c0.stages[0] = stage([13, 0, 0], [0; 3], 0);
        c0.active = 1;
        c0.buffer_color = [9; 4];
        assert_eq!(c0.run(&i), [0; 4]);
        // Previous in later stages.
        c.stages[2] = stage([15, 0, 0], [1, 0, 0], 0);
        c.stages[2].op_a = [1, 0, 0];
        assert_eq!(c.run(&i), [155, 155, 155, 127]);
    }

    /// Kirby: Planet Robobot's file-details screen: stage 3 = white,
    /// stage 4 = interpolate(previous, buffer, texture 1), update bit 3
    /// only, buffer colour 0. Stage 4 must still see the buffer colour
    /// (its icon), not stage 3's white — that drew solid white panels.
    #[test]
    fn buffer_written_by_a_stage_skips_the_next_stage() {
        let mut i = inputs();
        i[4] = [40, 90, 160, 255];
        let mut c = Combiner::default();
        for k in 0..3 {
            c.stages[k] = stage([15, 0, 0], [0; 3], 0);
        }
        c.stages[3] = stage([14, 0, 0], [0; 3], 0);
        c.stages[3].color = [255; 4];
        c.stages[4] = stage([15, 13, 4], [0; 3], 4);
        c.active = 5;
        c.update_rgb = 8;
        let want = [40, 90, 160, 255];
        assert_eq!(c.run(&i), want);
        let mut span = [[[0u8; 4]; SPAN]; 7];
        for (k, s) in span.iter_mut().enumerate() {
            s.fill(i[k]);
        }
        let mut out = [[0u8; 4]; SPAN];
        c.run_span(&span, 9, &mut out);
        assert_eq!(out[..9], [want; 9]);
        c.run_span_scalar(&span, 9, &mut out);
        assert_eq!(out[..9], [want; 9]);
    }
}
#[cfg(test)]
mod perf_probe {
    use super::*;
    #[test]
    #[ignore]
    fn combiner_speed() {
        let mut c = Combiner::default();
        c.stages[0] = Stage {
            src_rgb: [3, 0, 0],
            src_a: [3, 0, 0],
            op_rgb: [0; 3],
            op_a: [0; 3],
            fn_rgb: 1,
            fn_a: 1,
            ..Stage::default()
        };
        for k in 1..6 {
            c.stages[k] = Stage {
                src_rgb: [15, 0, 0],
                src_a: [15, 0, 0],
                ..Stage::default()
            };
        }
        c.active = 1;
        let n = 20_000_000u32;
        let t0 = std::time::Instant::now();
        let mut acc = 0u32;
        let mut inputs = [[0u8; 4]; 7];
        for i in 0..n {
            inputs[0] = (i.wrapping_mul(2654435761)).to_le_bytes();
            inputs[3] = (i.wrapping_mul(40503)).to_le_bytes();
            acc = acc.wrapping_add(u32::from_le_bytes(std::hint::black_box(&c).run(&inputs)));
        }
        println!(
            "{:.2} ns/run ({acc})",
            t0.elapsed().as_secs_f64() * 1e9 / n as f64
        );
    }
}
