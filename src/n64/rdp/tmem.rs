//! Texture memory: 4 KiB in two 2 KiB halves. Loads copy RDRAM into
//! it with the odd-row word swap; texel fetches decode every format.
//!
//! Layout rules (all addresses are TMEM bytes):
//! - A tile row `t` starts at `tile.tmem * 8 + t * tile.line * 8`.
//! - Rows with odd `t` hold their two 32-bit words of each 64-bit word
//!   swapped (`addr ^ 4`) so neighbouring rows land in different banks.
//! - 32-bit RGBA texels split: red/green in the low half, blue/alpha at
//!   the same offset in the high half (2 bytes per texel per half).
//! - YUV16 splits the same way: chroma (U or V) low, luma high, one
//!   byte per texel per half; U sits at even columns, V at odd ones.
//! - With a TLUT the palette lives in the high half, each 16-bit entry
//!   replicated over four banks: entry `i` at `0x800 + i * 8 + bank * 2`.

use super::state::{Image, Rgba, Tile, fmt, size};
/// Where texture loads read RDRAM: all of it (`base` 0), or a copy of
/// the bytes a load reads, taken when the command was queued (`base` =
/// the RDRAM address of its first byte).
pub struct Texels<'a> {
    pub mem: &'a [u8],
    pub base: u32,
}

impl Texels<'_> {
    #[inline]
    fn byte(&self, a: u32) -> u8 {
        let i = (a.wrapping_sub(self.base) & 0x7F_FFFF) as usize;
        debug_assert!(i < self.mem.len(), "texture load outside its copy");
        self.mem.get(i).copied().unwrap_or(0)
    }
}

pub const TMEM_SIZE: usize = 4096;

#[inline]
fn rd8(rd: &Texels, a: u32) -> u8 {
    rd.byte(a)
}

#[inline]
fn rd16(rd: &Texels, a: u32) -> u16 {
    let a = a & 0x7F_FFFE;
    u16::from_be_bytes([rd.byte(a), rd.byte(a + 1)])
}

/// Bytes per texel, as a shift of the 4-bit unit (4-bit = 0 .. 32-bit = 3).
#[inline]
fn src_offset(img: &Image, x: u32, y: u32) -> u32 {
    let texel = y.wrapping_mul(img.width).wrapping_add(x);
    match img.size {
        size::B4 => texel >> 1,
        size::B8 => texel,
        size::B16 => texel << 1,
        _ => texel << 2,
    }
    .wrapping_add(img.addr)
}

pub struct Tmem {
    pub bytes: Box<[u8; TMEM_SIZE]>,
}

impl Default for Tmem {
    fn default() -> Self {
        Tmem {
            bytes: Box::new([0; TMEM_SIZE]),
        }
    }
}

impl Tmem {
    #[inline]
    fn put(&mut self, a: usize, v: u8) {
        self.bytes[a & 0xFFF] = v;
    }

    #[inline]
    pub fn get(&self, a: usize) -> u8 {
        self.bytes[a & 0xFFF]
    }

    #[inline]
    pub fn get16(&self, a: usize) -> u16 {
        (self.get(a) as u16) << 8 | self.get(a + 1) as u16
    }

    /// Load Tile: the rectangle `[s0, s1] x [t0, t1]` (integer texels)
    /// of the texture image into `tile`'s TMEM area.
    #[allow(clippy::too_many_arguments)]
    pub fn load_tile(
        &mut self,
        rd: &Texels,
        img: &Image,
        tile: &Tile,
        s0: u32,
        t0: u32,
        s1: u32,
        t1: u32,
    ) {
        if s1 < s0 || t1 < t0 {
            return;
        }
        let width = (s1 - s0 + 1) as usize;
        let base = tile.tmem as usize * 8;
        let pitch = tile.line as usize * 8;
        for row in 0..=(t1 - t0) as usize {
            let y = t0 + row as u32;
            let dst = base + row * pitch;
            let swap = if row & 1 != 0 { 4 } else { 0 };
            let src = src_offset(img, s0, y);
            if img.size == size::B32 {
                for i in 0..width {
                    let a = src + (i as u32) * 4;
                    let lo = dst + i * 2;
                    for k in 0..2 {
                        let at = ((lo + k) & 0x7FF) ^ swap;
                        self.put(at, rd8(rd, a + k as u32));
                        self.put(at | 0x800, rd8(rd, a + 2 + k as u32));
                    }
                }
            } else if tile.fmt == fmt::YUV && img.size == size::B16 {
                for i in 0..width {
                    let a = src + (i as u32) * 2;
                    let at = ((dst + i) & 0x7FF) ^ swap;
                    self.put(at, rd8(rd, a));
                    self.put(at | 0x800, rd8(rd, a + 1));
                }
            } else {
                let n = match img.size {
                    size::B4 => width.div_ceil(2),
                    size::B8 => width,
                    _ => width * 2,
                };
                for i in 0..n {
                    self.put((dst + i) ^ swap, rd8(rd, src + i as u32));
                }
            }
        }
    }

    /// Load Block: `count` texels starting at texel (s0, t0) copied
    /// linearly; `dxt` (1.11) advances a row counter per 64-bit source
    /// word, and words whose row is odd are stored swapped.
    #[allow(clippy::too_many_arguments)]
    pub fn load_block(
        &mut self,
        rd: &Texels,
        img: &Image,
        tile: &Tile,
        s0: u32,
        t0: u32,
        count: u32,
        dxt: u32,
    ) {
        let src = src_offset(img, s0, t0);
        let bytes = match img.size {
            size::B4 => count.div_ceil(2),
            size::B8 => count,
            size::B16 => count * 2,
            _ => count * 4,
        } as usize;
        let words = bytes.div_ceil(8);
        let base = tile.tmem as usize * 8;
        let split32 = img.size == size::B32;
        let split_yuv = tile.fmt == fmt::YUV && img.size == size::B16;
        for w in 0..words {
            let row = (w as u32).wrapping_mul(dxt) >> 11;
            let swap = if row & 1 != 0 { 4 } else { 0 };
            let s = src + (w as u32) * 8;
            if split32 {
                // Two texels: RG pairs low, BA pairs high, 4 bytes each.
                for k in 0..4usize {
                    let texel = k >> 1;
                    let at = ((base + w * 4 + k) & 0x7FF) ^ swap;
                    let sb = s + texel as u32 * 4 + (k & 1) as u32;
                    self.put(at, rd8(rd, sb));
                    self.put(at | 0x800, rd8(rd, sb + 2));
                }
            } else if split_yuv {
                for k in 0..4usize {
                    let at = ((base + w * 4 + k) & 0x7FF) ^ swap;
                    self.put(at, rd8(rd, s + k as u32 * 2));
                    self.put(at | 0x800, rd8(rd, s + k as u32 * 2 + 1));
                }
            } else {
                for k in 0..8 {
                    self.put((base + w * 8 + k) ^ swap, rd8(rd, s + k as u32));
                }
            }
        }
    }

    /// Load TLUT: 16-bit entries `s0..=s1` of row `t0`, each written to
    /// all four banks.
    pub fn load_tlut(&mut self, rd: &Texels, img: &Image, tile: &Tile, s0: u32, t0: u32, s1: u32) {
        if s1 < s0 {
            return;
        }
        let mut src = src_offset(
            &Image {
                size: size::B16,
                ..*img
            },
            s0,
            t0,
        );
        let base = tile.tmem as usize * 8;
        for i in 0..=(s1 - s0) as usize {
            let v = rd16(rd, src);
            src += 2;
            for bank in 0..4 {
                let at = base + i * 8 + bank * 2;
                self.put(at, (v >> 8) as u8);
                self.put(at + 1, v as u8);
            }
        }
    }

    #[inline]
    fn tlut(&self, index: u32, bank: usize) -> u16 {
        self.get16(0x800 + ((index as usize & 0xFF) << 3) + bank * 2)
    }

    /// The raw TMEM value of texel (s, t) for copy mode: 16-bit texels
    /// as stored, CI/indexed texels through the TLUT, others widened.
    #[inline]
    pub fn raw16(&self, tile: &Tile, s: u32, t: u32, tlut: bool) -> u16 {
        let (row, swap) = self.row(tile, t, tlut);
        match tile.size {
            size::B4 => {
                let b = self.get((row + (s as usize >> 1)) ^ swap);
                let n = if s & 1 == 0 { b >> 4 } else { b & 0xF };
                if tlut {
                    self.tlut((tile.palette as u32) << 4 | n as u32, 0)
                } else {
                    let i = (n << 4 | n) as u16;
                    i << 8 | i
                }
            }
            size::B8 => {
                let b = self.get((row + s as usize) ^ swap);
                if tlut {
                    self.tlut(b as u32, 0)
                } else {
                    (b as u16) << 8 | b as u16
                }
            }
            size::B16 => {
                let v = self.get16(((row + ((s as usize) << 1)) & 0xFFF) ^ swap);
                if tlut {
                    self.tlut((v >> 8) as u32, 0)
                } else {
                    v
                }
            }
            _ => self.get16(((row + ((s as usize) << 1)) & 0x7FF) ^ swap),
        }
    }

    #[inline]
    fn row(&self, tile: &Tile, t: u32, tlut: bool) -> (usize, usize) {
        let mut row = tile.tmem as usize * 8 + (t as usize) * (tile.line as usize) * 8;
        // Texture data shares the low half with nothing when a TLUT or
        // a split format occupies the high half.
        if tlut || tile.size == size::B32 || tile.fmt == fmt::YUV {
            row &= 0x7FF;
        } else {
            row &= 0xFFF;
        }
        (row, if t & 1 != 0 { 4 } else { 0 })
    }

    /// The four bilinear taps (s0, t0), (s1, t0), (s0, t1), (s1, t1),
    /// from TLUT banks 0..3: `texel` four times, with the row addresses
    /// worked out once per row and the format decided once.
    #[inline]
    pub fn quad(&self, tile: &Tile, s: [u32; 2], t: [u32; 2], tlut: Option<bool>) -> [Rgba; 4] {
        let rows = [
            self.row(tile, t[0], tlut.is_some()),
            self.row(tile, t[1], tlut.is_some()),
        ];
        #[inline(always)]
        fn four(
            rows: [(usize, usize); 2],
            s: [u32; 2],
            f: impl Fn(usize, usize, u32, usize) -> Rgba,
        ) -> [Rgba; 4] {
            [
                f(rows[0].0, rows[0].1, s[0], 0),
                f(rows[0].0, rows[0].1, s[1], 1),
                f(rows[1].0, rows[1].1, s[0], 2),
                f(rows[1].0, rows[1].1, s[1], 3),
            ]
        }
        let mask = if tlut.is_some() { 0x7FF } else { 0xFFF };
        let pal = |idx: u32, bank: usize| {
            let e = self.tlut(idx, bank);
            if tlut == Some(true) {
                Rgba::from_ia16(e)
            } else {
                Rgba::from_5551(e)
            }
        };
        let nibble = |row: usize, swap: usize, s: u32| {
            let b = self.get(((row + (s as usize >> 1)) & mask) ^ swap);
            (if s & 1 == 0 { b >> 4 } else { b & 0xF }) as i32
        };
        let byte =
            |row: usize, swap: usize, s: u32| self.get(((row + s as usize) & mask) ^ swap) as i32;
        let half = |row: usize, swap: usize, s: u32| {
            self.get16(((row + ((s as usize) << 1)) & mask) ^ swap)
        };
        match tile.size {
            size::B4 => {
                if tlut.is_some() {
                    let p = (tile.palette as u32) << 4;
                    return four(rows, s, |r, w, s, k| pal(p | nibble(r, w, s) as u32, k));
                }
                match tile.fmt {
                    fmt::IA => four(rows, s, |r, w, s, _| {
                        let n = nibble(r, w, s);
                        let i = n >> 1;
                        let i = (i << 5) | (i << 2) | (i >> 1);
                        Rgba::new(i, i, i, if n & 1 != 0 { 0xFF } else { 0 })
                    }),
                    fmt::CI => {
                        let p = (tile.palette as i32) << 4;
                        four(rows, s, |r, w, s, _| {
                            let i = p | nibble(r, w, s);
                            Rgba::new(i, i, i, i)
                        })
                    }
                    _ => four(rows, s, |r, w, s, _| {
                        let n = nibble(r, w, s);
                        let i = n << 4 | n;
                        Rgba::new(i, i, i, i)
                    }),
                }
            }
            size::B8 => {
                if tlut.is_some() {
                    return four(rows, s, |r, w, s, k| pal(byte(r, w, s) as u32, k));
                }
                match tile.fmt {
                    fmt::IA => four(rows, s, |r, w, s, _| {
                        let b = byte(r, w, s);
                        let i = (b >> 4) * 0x11;
                        Rgba::new(i, i, i, (b & 0xF) * 0x11)
                    }),
                    _ => four(rows, s, |r, w, s, _| {
                        let b = byte(r, w, s);
                        Rgba::new(b, b, b, b)
                    }),
                }
            }
            size::B16 => {
                if tile.fmt == fmt::YUV {
                    return four(rows, s, |row, swap, s, _| {
                        let at = |c: usize| ((row + c) & 0x7FF) ^ swap;
                        let u = self.get(at(s as usize & !1)) as i32;
                        let v = self.get(at(s as usize | 1)) as i32;
                        let y = self.get(at(s as usize) | 0x800) as i32;
                        Rgba::new(u, v, y, y)
                    });
                }
                if tlut.is_some() {
                    return four(rows, s, |r, w, s, k| pal((half(r, w, s) >> 8) as u32, k));
                }
                match tile.fmt {
                    fmt::IA | fmt::I => four(rows, s, |r, w, s, _| Rgba::from_ia16(half(r, w, s))),
                    _ => four(rows, s, |r, w, s, _| Rgba::from_5551(half(r, w, s))),
                }
            }
            _ => four(rows, s, |row, swap, s, _| {
                let at = ((row + ((s as usize) << 1)) & 0x7FF) ^ swap;
                let rg = self.get16(at);
                let ba = self.get16(at | 0x800);
                Rgba::new(
                    (rg >> 8) as i32,
                    (rg & 0xFF) as i32,
                    (ba >> 8) as i32,
                    (ba & 0xFF) as i32,
                )
            }),
        }
    }

    /// Texel (s, t) of `tile` (already wrapped/masked), decoded to RGBA.
    /// `bank` picks the TLUT copy, as the four filter taps read four
    /// banks in parallel.
    #[inline]
    pub fn texel(&self, tile: &Tile, s: u32, t: u32, tlut: Option<bool>, bank: usize) -> Rgba {
        let (row, swap) = self.row(tile, t, tlut.is_some());
        let mask = if tlut.is_some() { 0x7FF } else { 0xFFF };
        let pal = |idx: u32| {
            let e = self.tlut(idx, bank);
            if tlut == Some(true) {
                Rgba::from_ia16(e)
            } else {
                Rgba::from_5551(e)
            }
        };
        match tile.size {
            size::B4 => {
                let b = self.get(((row + (s as usize >> 1)) & mask) ^ swap);
                let n = if s & 1 == 0 { b >> 4 } else { b & 0xF } as i32;
                if tlut.is_some() {
                    return pal((tile.palette as u32) << 4 | n as u32);
                }
                match tile.fmt {
                    fmt::IA => {
                        let i = n >> 1;
                        let i = (i << 5) | (i << 2) | (i >> 1);
                        Rgba::new(i, i, i, if n & 1 != 0 { 0xFF } else { 0 })
                    }
                    fmt::CI => {
                        let i = (tile.palette as i32) << 4 | n;
                        Rgba::new(i, i, i, i)
                    }
                    _ => {
                        let i = n << 4 | n;
                        Rgba::new(i, i, i, i)
                    }
                }
            }
            size::B8 => {
                let b = self.get(((row + s as usize) & mask) ^ swap) as i32;
                if tlut.is_some() {
                    return pal(b as u32);
                }
                match tile.fmt {
                    fmt::IA => {
                        let i = (b >> 4) * 0x11;
                        Rgba::new(i, i, i, (b & 0xF) * 0x11)
                    }
                    _ => Rgba::new(b, b, b, b),
                }
            }
            size::B16 => {
                if tile.fmt == fmt::YUV {
                    let at = |c: usize| ((row + c) & 0x7FF) ^ swap;
                    let u = self.get(at(s as usize & !1)) as i32;
                    let v = self.get(at(s as usize | 1)) as i32;
                    let y = self.get(at(s as usize) | 0x800) as i32;
                    return Rgba::new(u, v, y, y);
                }
                let v = self.get16(((row + ((s as usize) << 1)) & mask) ^ swap);
                if tlut.is_some() {
                    return pal((v >> 8) as u32);
                }
                match tile.fmt {
                    fmt::IA | fmt::I => Rgba::from_ia16(v),
                    _ => Rgba::from_5551(v),
                }
            }
            _ => {
                let at = ((row + ((s as usize) << 1)) & 0x7FF) ^ swap;
                let rg = self.get16(at);
                let ba = self.get16(at | 0x800);
                Rgba::new(
                    (rg >> 8) as i32,
                    (rg & 0xFF) as i32,
                    (ba >> 8) as i32,
                    (ba & 0xFF) as i32,
                )
            }
        }
    }
}
