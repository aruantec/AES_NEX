//! The system font that APT:GetSharedFont hands to games, built by us.
//!
//! Format (3dbrew "BCFNT" / "System Font"): a CFNT file — header, FINF,
//! TGLP (glyph sheets in a GPU texture format), CWDH (per-glyph widths)
//! and a chain of CMAP sections (code point -> glyph index). In the
//! shared block the file sits at +0x80 behind a 0x80-byte header, its
//! magic reads "CFNU" and every file offset has been turned into the
//! absolute address it has in the mapped block (`relocate`).
//!
//! Offsets in FINF and the CMAP / CWDH "next" fields point at a section's
//! body (just past its 8-byte magic + size); the sheet data offset points
//! at the first sheet.
//!
//! The stroke renderer draws directly into A4 cells, including the
//! button labels at U+E000..U+E006. Sheets use the PICA200's 8x8-tile
//! Morton order, top row first.

mod glyphs;

use crate::n3ds::gpu::fb::tiled_index;
use std::sync::OnceLock;

/// Glyph cell size in sheet pixels.
pub const CELL_W: u8 = 24;
pub const CELL_H: u8 = 24;
/// Rows from the cell top to the baseline.
pub const BASELINE: u8 = 21;
pub const ASCENT: u8 = 21;
pub const LINE_FEED: u8 = 28;
pub const SHEET_W: u16 = 256;
pub const SHEET_H: u16 = 512;
/// Texture format A4 (index in the PICA200 format list).
pub const SHEET_FMT: u16 = 11;
/// Cells are laid out with a 1-pixel gap so filtering never picks up a
/// neighbour.
pub const STRIDE_X: u16 = CELL_W as u16 + 1;
pub const STRIDE_Y: u16 = CELL_H as u16 + 1;
pub const COLS: u16 = SHEET_W / STRIDE_X;
pub const ROWS: u16 = SHEET_H / STRIDE_Y;
pub const SHEET_BYTES: u32 = SHEET_W as u32 * SHEET_H as u32 / 2;
/// FINF font type: glyphs are in texture sheets.
pub const FONT_TYPE_TEXTURE: u8 = 1;
/// FINF encoding: UTF-16.
pub const ENCODING_UTF16: u8 = 1;

const FINF_AT: usize = 0x14;
const TGLP_AT: usize = 0x34;
const CWDH_AT: usize = 0x54;

/// CWDH entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Width {
    pub left: i8,
    pub glyph: u8,
    pub char: u8,
}

struct Glyph {
    code: u16,
    /// Cell pixels (alpha 0..=15), row 0 = top.
    px: Box<[[u8; CELL_W as usize]; CELL_H as usize]>,
    width: Width,
}

type Cell = [[u8; CELL_W as usize]; CELL_H as usize];

/// Button icon: a filled disc (A/B/X/Y) or rounded box (L/R) with the
/// letter cut out, or a D-pad cross.
fn icon(kind: u8) -> Cell {
    let mut c = [[0u8; 24]; 24];
    let inside = |x: usize, y: usize| -> bool {
        let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
        match kind {
            b'L' | b'R' => {
                let (x0, x1, y0, y1, r) = (1.0f32, 23.0f32, 4.0f32, 21.0f32, 5.0f32);
                let cx = fx.clamp(x0 + r, x1 - r);
                let cy = fy.clamp(y0 + r, y1 - r);
                (fx - cx).powi(2) + (fy - cy).powi(2) <= r * r
                    && (x0..x1).contains(&fx)
                    && (y0..y1).contains(&fy)
            }
            b'+' => {
                let arm = |v: f32| (8.0..16.0).contains(&v);
                let span = |v: f32| (1.0..23.0).contains(&v);
                (arm(fx) && span(fy)) || (arm(fy) && span(fx))
            }
            _ => (fx - 12.0).powi(2) + (fy - 12.0).powi(2) <= 11.5 * 11.5,
        }
    };
    for (y, row) in c.iter_mut().enumerate() {
        for (x, p) in row.iter_mut().enumerate() {
            if inside(x, y) {
                *p = 15;
            }
        }
    }
    if kind != b'+' {
        let mask = glyphs::button(kind);
        for (row, holes) in c.iter_mut().zip(mask) {
            for (p, alpha) in row.iter_mut().zip(holes) {
                *p = p.saturating_sub(alpha);
            }
        }
    }
    c
}

/// Trims a cell to its ink and derives the widths. `blank` is the advance
/// of an empty glyph (spaces).
fn glyph(code: u16, cell: Cell, blank: u8) -> Glyph {
    let ink: Vec<usize> = (0..CELL_W as usize)
        .filter(|&x| cell.iter().any(|r| r[x] != 0))
        .collect();
    let mut px = Box::new([[0u8; CELL_W as usize]; CELL_H as usize]);
    let width = match (ink.first(), ink.last()) {
        (Some(&x0), Some(&x1)) => {
            for (dst, src) in px.iter_mut().zip(cell.iter()) {
                dst[..=x1 - x0].copy_from_slice(&src[x0..=x1]);
            }
            let w = (x1 - x0 + 1) as u8;
            Width {
                left: 2,
                glyph: w,
                char: w + 4,
            }
        }
        _ => Width {
            left: 0,
            glyph: 0,
            char: blank,
        },
    };
    Glyph { code, px, width }
}

/// Every glyph, sorted by code point.
fn glyph_set() -> Vec<Glyph> {
    let mut v = Vec::new();
    let codes = (' '..='~')
        .chain('\u{a0}'..='ÿ')
        .chain('ΐ'..='ω')
        .chain('ぁ'..='ゔ')
        .chain("゛゜ゝゞ–—‘’“”•…←↑→↓　、。「」ー".chars());
    for c in codes {
        let blank = match c {
            '\u{ad}' => 0, // soft hyphen
            '　' => CELL_W,
            _ => 10,
        };
        v.push(glyph(c as u16, glyphs::draw(c), blank));
    }
    for (i, k) in b"ABXYLR+".iter().enumerate() {
        v.push(glyph(0xE000 + i as u16, icon(*k), 10));
    }
    v.sort_by_key(|g| g.code);
    v.dedup_by_key(|g| g.code);
    v
}

struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn tag(&mut self, t: &[u8; 4]) {
        self.0.extend_from_slice(t);
    }
    fn align(&mut self, a: usize) {
        while self.0.len() % a != 0 {
            self.0.push(0);
        }
    }
    fn at(&self) -> u32 {
        self.0.len() as u32
    }
    fn put32(&mut self, off: usize, v: u32) {
        self.0[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
}

enum Map {
    /// First code, last code, index of the first.
    Direct(u16, u16, u16),
    /// (code, index) pairs.
    Scan(Vec<(u16, u16)>),
}

/// Splits the sorted code list into Direct runs (>= 16 consecutive codes)
/// and one Scan section for the rest.
fn maps(codes: &[u16]) -> Vec<Map> {
    let mut out = Vec::new();
    let mut scan = Vec::new();
    let mut i = 0;
    while i < codes.len() {
        let mut j = i;
        while j + 1 < codes.len() && codes[j + 1] == codes[j] + 1 {
            j += 1;
        }
        if j - i + 1 >= 16 {
            out.push(Map::Direct(codes[i], codes[j], i as u16));
        } else {
            scan.extend((i..=j).map(|k| (codes[k], k as u16)));
        }
        i = j + 1;
    }
    if !scan.is_empty() {
        out.push(Map::Scan(scan));
    }
    out
}

fn build() -> Vec<u8> {
    let set = glyph_set();
    let n = set.len();
    let per_sheet = (COLS * ROWS) as usize;
    let sheets = n.div_ceil(per_sheet);
    let codes: Vec<u16> = set.iter().map(|g| g.code).collect();
    let alter = codes.iter().position(|&c| c == b'?' as u16).unwrap_or(0) as u16;
    let maps = maps(&codes);

    let mut w = W(Vec::new());
    // CFNT header.
    w.tag(b"CFNT");
    w.u16(0xFEFF);
    w.u16(0x14);
    w.u32(0x0300_0000);
    w.u32(0); // file size, patched
    w.u32(3 + maps.len() as u32);
    // FINF.
    debug_assert_eq!(w.0.len(), FINF_AT);
    w.tag(b"FINF");
    w.u32(0x20);
    w.u8(FONT_TYPE_TEXTURE);
    w.u8(LINE_FEED);
    w.u16(alter);
    w.u8(0); // default widths: left, glyph, char
    w.u8(CELL_W - 4);
    w.u8(CELL_W);
    w.u8(ENCODING_UTF16);
    w.u32(TGLP_AT as u32 + 8);
    w.u32(CWDH_AT as u32 + 8);
    w.u32(0); // first CMAP, patched
    w.u8(CELL_H);
    w.u8(CELL_W);
    w.u8(ASCENT);
    w.u8(0);
    // TGLP.
    debug_assert_eq!(w.0.len(), TGLP_AT);
    w.tag(b"TGLP");
    w.u32(0x20);
    w.u8(CELL_W);
    w.u8(CELL_H);
    w.u8(BASELINE);
    w.u8(CELL_W);
    w.u32(SHEET_BYTES);
    w.u16(sheets as u16);
    w.u16(SHEET_FMT);
    w.u16(COLS);
    w.u16(ROWS);
    w.u16(SHEET_W);
    w.u16(SHEET_H);
    w.u32(0); // sheet data, patched
    // CWDH: one section for every glyph.
    debug_assert_eq!(w.0.len(), CWDH_AT);
    w.tag(b"CWDH");
    let size_at = w.0.len();
    w.u32(0);
    w.u16(0);
    w.u16(n as u16 - 1);
    w.u32(0); // no next CWDH
    for g in &set {
        w.u8(g.width.left as u8);
        w.u8(g.width.glyph);
        w.u8(g.width.char);
    }
    w.align(4);
    let size = w.at() - CWDH_AT as u32;
    w.put32(size_at, size);
    // CMAP chain.
    let mut link = FINF_AT + 0x18;
    for m in &maps {
        let start = w.0.len();
        w.put32(link, start as u32 + 8);
        w.tag(b"CMAP");
        w.u32(0);
        match m {
            Map::Direct(first, last, index) => {
                w.u16(*first);
                w.u16(*last);
                w.u16(0);
                w.u16(0);
                link = w.0.len();
                w.u32(0);
                w.u16(*index);
            }
            Map::Scan(pairs) => {
                w.u16(pairs[0].0);
                w.u16(pairs[pairs.len() - 1].0);
                w.u16(2);
                w.u16(0);
                link = w.0.len();
                w.u32(0);
                w.u16(pairs.len() as u16);
                for &(c, i) in pairs {
                    w.u16(c);
                    w.u16(i);
                }
            }
        }
        w.align(4);
        let size = w.0.len() - start;
        w.put32(start + 4, size as u32);
    }
    // Sheets.
    w.align(0x80);
    let sheet_at = w.at();
    w.put32(TGLP_AT + 0x1C, sheet_at);
    let base = w.0.len();
    w.0.resize(base + sheets * SHEET_BYTES as usize, 0);
    for (k, g) in set.iter().enumerate() {
        let sheet = base + (k / per_sheet) * SHEET_BYTES as usize;
        let r = (k % per_sheet) as u16;
        let (cx, cy) = ((r % COLS) * STRIDE_X, (r / COLS) * STRIDE_Y);
        for (y, row) in g.px.iter().enumerate() {
            for (x, &a) in row.iter().enumerate() {
                if a == 0 {
                    continue;
                }
                let i = tiled_index(
                    cx as u32 + x as u32,
                    cy as u32 + y as u32,
                    SHEET_W as u32,
                    false,
                );
                let b = &mut w.0[sheet + i as usize / 2];
                *b |= if i & 1 == 0 { a } else { a << 4 };
            }
        }
    }
    let len = w.at();
    w.put32(0x0C, len);
    w.0
}

/// The font as a CFNT file (offsets relative to its start).
pub fn cfnt() -> &'static [u8] {
    static F: OnceLock<Vec<u8>> = OnceLock::new();
    F.get_or_init(build)
}

fn rd32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(d[o..o + 4].try_into().unwrap())
}

/// Turns a CFNT file into its shared-memory form: magic "CFNU" and every
/// offset (FINF's TGLP / CWDH / CMAP, the sheet data, the CWDH and CMAP
/// "next" links) made absolute for a file placed at address `base`.
pub fn relocate(cfnt: &[u8], base: u32) -> Vec<u8> {
    let mut d = cfnt.to_vec();
    d[..4].copy_from_slice(b"CFNU");
    let fix = |d: &mut Vec<u8>, o: usize| -> usize {
        let v = rd32(d, o);
        if v != 0 {
            d[o..o + 4].copy_from_slice(&(v + base).to_le_bytes());
        }
        v as usize
    };
    // FINF follows the header (its size is at +6).
    let finf_body = u16::from_le_bytes([d[6], d[7]]) as usize + 8;
    let tglp = fix(&mut d, finf_body + 0x08);
    let mut cwdh = fix(&mut d, finf_body + 0x0C);
    let mut cmap = fix(&mut d, finf_body + 0x10);
    fix(&mut d, tglp + 0x14);
    while cwdh != 0 {
        cwdh = fix(&mut d, cwdh + 4);
    }
    while cmap != 0 {
        cmap = fix(&mut d, cmap + 8);
    }
    d
}

/// The shared-font block content from +0x80 for a block mapped at `addr`.
pub fn shared_font(addr: u32) -> Vec<u8> {
    relocate(cfnt(), addr + 0x80)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rd16(d: &[u8], o: usize) -> u16 {
        u16::from_le_bytes([d[o], d[o + 1]])
    }

    /// Follows the CMAP chain of a file whose offsets are `base`-relative.
    fn index_of(d: &[u8], base: u32, code: u16) -> Option<u16> {
        let mut p = rd32(d, 0x14 + 8 + 0x10);
        while p != 0 {
            let o = (p - base) as usize;
            let (first, last, method) = (rd16(d, o), rd16(d, o + 2), rd16(d, o + 4));
            if (first..=last).contains(&code) {
                match method {
                    0 => return Some(code - first + rd16(d, o + 12)),
                    1 => return Some(rd16(d, o + 12 + 2 * (code - first) as usize)),
                    _ => {
                        let n = rd16(d, o + 12) as usize;
                        for k in 0..n {
                            if rd16(d, o + 14 + 4 * k) == code {
                                return Some(rd16(d, o + 16 + 4 * k));
                            }
                        }
                    }
                }
            }
            p = rd32(d, o + 8);
        }
        None
    }

    fn width_of(d: &[u8], base: u32, index: u16) -> Width {
        let o = (rd32(d, 0x14 + 8 + 0x0C) - base) as usize;
        assert!(index >= rd16(d, o) && index <= rd16(d, o + 2));
        let e = o + 8 + 3 * (index - rd16(d, o)) as usize;
        Width {
            left: d[e] as i8,
            glyph: d[e + 1],
            char: d[e + 2],
        }
    }

    /// Alpha of a pixel of glyph `index` (cell coordinates).
    fn texel(d: &[u8], base: u32, index: u16, x: u32, y: u32) -> u8 {
        let t = (rd32(d, 0x14 + 8 + 0x08) - base) as usize;
        let sheets = (rd32(d, t + 0x14) - base) as usize;
        let per = (COLS * ROWS) as usize;
        let k = index as usize;
        let r = (k % per) as u16;
        let sx = (r % COLS) * STRIDE_X;
        let sy = (r / COLS) * STRIDE_Y;
        let i = tiled_index(sx as u32 + x, sy as u32 + y, SHEET_W as u32, false) as usize;
        let b = d[sheets + (k / per) * SHEET_BYTES as usize + i / 2];
        if i & 1 == 0 { b & 15 } else { b >> 4 }
    }

    #[test]
    fn header_and_sections_are_in_the_documented_layout() {
        let d = cfnt();
        assert_eq!(&d[..4], b"CFNT");
        assert_eq!(rd16(d, 4), 0xFEFF);
        assert_eq!(rd16(d, 6), 0x14);
        assert_eq!(rd32(d, 8), 0x0300_0000);
        assert_eq!(rd32(d, 0x0C) as usize, d.len());
        assert_eq!(&d[0x14..0x18], b"FINF");
        assert_eq!(rd32(d, 0x18), 0x20);
        let finf = 0x14 + 8;
        assert_eq!(d[finf], FONT_TYPE_TEXTURE);
        assert_eq!(d[finf + 7], ENCODING_UTF16);
        assert_eq!(
            (d[finf + 0x14], d[finf + 0x15], d[finf + 0x16]),
            (CELL_H, CELL_W, ASCENT)
        );
        // Offsets point past each section's magic + size.
        let tglp = rd32(d, finf + 0x08) as usize;
        let cwdh = rd32(d, finf + 0x0C) as usize;
        let cmap = rd32(d, finf + 0x10) as usize;
        assert_eq!(&d[tglp - 8..tglp - 4], b"TGLP");
        assert_eq!(&d[cwdh - 8..cwdh - 4], b"CWDH");
        assert_eq!(&d[cmap - 8..cmap - 4], b"CMAP");
        // Block count = FINF + TGLP + CWDH + every CMAP.
        let mut cmaps = 0;
        let mut p = cmap;
        while p != 0 {
            assert_eq!(&d[p - 8..p - 4], b"CMAP");
            assert_eq!(rd32(d, p - 4) % 4, 0);
            cmaps += 1;
            p = rd32(d, p + 8) as usize;
        }
        assert_eq!(rd32(d, 0x10), 3 + cmaps);
        // TGLP: A4 sheets of whole 8x8 tiles, data 0x80-aligned.
        assert_eq!(
            (d[tglp], d[tglp + 1], d[tglp + 2]),
            (CELL_W, CELL_H, BASELINE)
        );
        assert_eq!(rd16(d, tglp + 0x0A), SHEET_FMT);
        assert_eq!(
            (rd16(d, tglp + 0x10), rd16(d, tglp + 0x12)),
            (SHEET_W, SHEET_H)
        );
        assert_eq!(rd32(d, tglp + 4), SHEET_BYTES);
        let sheets = rd16(d, tglp + 8) as usize;
        let data = rd32(d, tglp + 0x14) as usize;
        assert_eq!(data % 0x80, 0);
        assert_eq!(data + sheets * SHEET_BYTES as usize, d.len());
        assert!(COLS * STRIDE_X <= SHEET_W && ROWS * STRIDE_Y <= SHEET_H);
    }

    #[test]
    fn cmap_resolves_codes_to_their_glyphs() {
        let d = cfnt();
        let set = glyph_set();
        assert!(set.len() > 300, "{} glyphs", set.len());
        for (k, g) in set.iter().enumerate() {
            assert_eq!(index_of(d, 0, g.code), Some(k as u16), "U+{:04X}", g.code);
        }
        // ASCII and Latin-1 printable are all there, controls are not.
        for c in (0x20..0x7F).chain(0xA0..=0xFF) {
            assert!(index_of(d, 0, c).is_some(), "U+{c:04X}");
        }
        assert_eq!(index_of(d, 0, 0x0A), None);
        assert_eq!(index_of(d, 0, 0x4E00), None);
        for c in [0x3042, 0x03A9, 0x2026, 0xE000, 0xE006] {
            assert!(index_of(d, 0, c).is_some(), "U+{c:04X}");
        }
        // The alternate character is '?'.
        let alter = rd16(d, 0x14 + 8 + 2);
        assert_eq!(Some(alter), index_of(d, 0, b'?' as u16));
    }

    #[test]
    fn strokes_survive_sheet_packing() {
        let d = cfnt();
        let set = glyph_set();
        assert_eq!(set.len(), 362);
        for (i, glyph) in set.iter().enumerate() {
            let blank = matches!(glyph.code, 0x20 | 0xa0 | 0xad | 0x3000);
            assert_eq!(glyph.width.glyph == 0, blank, "U+{:04X}", glyph.code);
            for (y, row) in glyph.px.iter().enumerate() {
                for (x, &alpha) in row.iter().enumerate() {
                    assert_eq!(texel(d, 0, i as u16, x as u32, y as u32), alpha);
                }
            }
        }
        let pixels = |c: char| &set[index_of(d, 0, c as u16).unwrap() as usize].px;
        assert!(pixels('A').iter().flatten().any(|a| (1..15).contains(a)));
        for (a, b) in [('e', 'é'), ('Α', 'Δ'), ('ぁ', 'あ'), ('は', 'ぱ'), ('ぱ', 'ば')] {
            assert_ne!(pixels(a), pixels(b));
        }
    }

    #[test]
    fn widths_follow_the_ink() {
        let d = cfnt();
        let w = |c: u8| width_of(d, 0, index_of(d, 0, c as u16).unwrap());
        // 'i' is narrow, 'W' wide, space has no ink but advances.
        assert!(w(b'i').glyph < w(b'W').glyph);
        assert_eq!(
            w(b' '),
            Width {
                left: 0,
                glyph: 0,
                char: 10
            }
        );
        let m = w(b'M');
        assert_eq!(m.char, m.glyph + 4);
        assert!(m.glyph > 12 && m.glyph <= CELL_W);
        // The sheet holds the glyph from the cell's left edge: '|' has ink in column 0 and none past its width.
        let l = index_of(d, 0, b'|' as u16).unwrap();
        let lw = width_of(d, 0, l).glyph as u32;
        assert!((0..CELL_H as u32).any(|y| texel(d, 0, l, 0, y) == 15));
        assert!((0..CELL_H as u32).all(|y| texel(d, 0, l, lw, y) == 0));
        // 'A' sits on the baseline: ink in the row above it, none below.
        let a = index_of(d, 0, b'A' as u16).unwrap();
        let row = |y: u32| (0..CELL_W as u32).any(|x| texel(d, 0, a, x, y) != 0);
        assert!(row(BASELINE as u32 - 1) && !row(BASELINE as u32));
    }

    #[test]
    fn shared_form_holds_absolute_addresses() {
        let base = 0x1800_0080;
        let d = shared_font(0x1800_0000);
        assert_eq!(&d[..4], b"CFNU");
        assert_eq!(d.len(), cfnt().len());
        let tglp = rd32(&d, 0x14 + 8 + 8);
        assert_eq!(tglp, base + rd32(cfnt(), 0x14 + 8 + 8));
        let t = (tglp - base) as usize;
        assert_eq!(rd32(&d, t + 0x14), base + rd32(cfnt(), t + 0x14));
        // Every code still resolves through the relocated chain, and the
        // last CMAP / the only CWDH keep a null link.
        for (k, g) in glyph_set().iter().enumerate() {
            assert_eq!(index_of(&d, base, g.code), Some(k as u16));
        }
        let c = (rd32(&d, 0x14 + 8 + 0x0C) - base) as usize;
        assert_eq!(rd32(&d, c + 4), 0);
        assert_eq!(width_of(&d, base, 5), width_of(cfnt(), 0, 5));
    }

    #[test]
    fn fits_the_shared_block() {
        assert!(0x80 + cfnt().len() <= 0x0033_2000);
    }
}
