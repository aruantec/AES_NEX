//! SPC7110 decompressor: a binary arithmetic decoder (8-bit range,
//! 16-bit code register) driven by 32 adaptive contexts.
//!
//! - Mode 0: bytes, each as two 4-bit trees; every nibble is XORed onto
//!   the nibble two bytes back (the same 2bpp plane one row up).
//! - Mode 1: 2bpp tile rows. Each pixel is coded as a rank in a
//!   move-to-front list seeded by its neighbours (left, above, above-right).
//! - Mode 2: 4bpp, the same with four bits per pixel; planes 2/3 of a
//!   tile are held back and emitted after planes 0/1 of all 8 rows.

use aruan_snap::{Reader, Result, Writer};

/// The format specifies a discrete 8-bit LPS threshold for each state.
/// Keep these exact. Rounding a probability differently changes the stream.
const PROB: [u8; 53] = [
    90, 37, 17, 8, 3, 1, 90, 63, 44, 32, 23, 17, 12, 9, 7, 5, 4, 3, 2, //
    90, 72, 58, 46, 38, 31, 25, 21, 17, 14, 11, 9, 8, 7, 5, 4, 4, 3, 2, //
    2, 88, 77, 67, 59, 52, 46, 41, 37, 86, 79, 71, 65, 60, 55,
];

/// A surprise on a fast ladder moves to a slower one. Once settled,
/// retreat by one or two rungs instead. Compute the transitions once.
const NEXT_LPS: [u8; 53] = {
    let mut next = [0; 53];
    let mut s = 0u8;
    while s < 53 {
        next[s as usize] = match s {
            0 | 6 | 19 => s + 1,
            1..=4 => 4 + 2 * s,
            5 => 15,
            7..=9 => 19 + (3 * (s - 7) + 1) / 2,
            10..=18 => 23 + (3 * (s - 10) + 1) / 2,
            20 => 39,
            21..=22 => 40 + 2 * (s - 21),
            23..=25 => s + 21,
            28..=33 | 35..=38 => s - 2,
            39 | 47 => s,
            40..=44 => s + 7,
            _ => s - 1,
        };
        s += 1;
    }
    next
};

/// Renormalising an MPS advances within the current probability ladder.
/// Its last rung transfers to a slower ladder, or stays at minimum risk.
const fn after_mps(state: usize) -> u8 {
    match state {
        5 | 18 | 38 => 5,
        46 => 24,
        52 => 43,
        _ => state as u8 + 1,
    }
}

/// Fourth-bit contexts come in pairs. A leading 01 merges all five
/// neighbour classes into a single pair, while 00 keeps them separate.
fn fourth_context(third: usize, bit: usize) -> usize {
    let pair = match third {
        3..=7 => third - 3,
        8..=12 => 5,
        13 | 14 => third - 7,
        _ => unreachable!(),
    };
    15 + pair * 2 + bit
}

/// Neighbour agreement class: 0 = all equal, 1 = a=b, 2 = b=c, 3 = a=c,
/// 4 = all differ.
fn agreement(a: u8, b: u8, c: u8) -> usize {
    if a == b && b == c {
        0
    } else if a == b {
        1
    } else if b == c {
        2
    } else if a == c {
        3
    } else {
        4
    }
}

/// Move `v` to the front of `list`, shifting what was ahead of it back.
fn to_front(list: &mut [u8], v: u8) {
    if let Some(p) = list.iter().position(|&x| x == v) {
        list[..=p].rotate_right(1);
    }
}

#[derive(Clone)]
pub struct Decomp {
    pub mode: u8,
    /// Data-ROM offset of the next compressed byte.
    pub src: u32,
    range: u8,
    code: u16,
    /// Bits left in the code register's low byte.
    pending: u8,
    state: [u8; 32],
    invert: [u8; 32],
    /// Recently produced pixels / nibbles, newest in the low bits.
    out: u32,
    /// The pixel above-right of the previous one.
    prev_b: u8,
    order: [u8; 16],
    /// Output position within a tile (modes 1/2).
    pos: u8,
    /// Plane 1 of the row just decoded.
    odd: u8,
    /// Mode 2: planes 2/3 of the tile's rows, emitted after planes 0/1.
    held: [u8; 16],
}

impl Decomp {
    /// Start a stream of `mode` whose first byte is `first`.
    pub fn new(mode: u8, src: u32, first: u8) -> Self {
        let mut order = [0u8; 16];
        for (i, o) in order.iter_mut().enumerate() {
            *o = i as u8;
        }
        Decomp {
            mode,
            src: src.wrapping_add(1),
            range: 255,
            code: (first as u16) << 8,
            pending: 0,
            state: [0; 32],
            invert: [0; 32],
            out: 0,
            prev_b: 0,
            order,
            pos: 0,
            odd: 0,
            held: [0; 16],
        }
    }

    /// Decode one bit in context `con`, appending it to `acc`.
    fn bit(&mut self, con: usize, acc: &mut u32, data: &dyn Fn(u32) -> u8) {
        *acc = *acc << 1 ^ self.invert[con] as u32;
        let s = self.state[con] as usize;
        let p = PROB[s];
        let mps_top = self.range - p;
        let hi = (self.code >> 8) as u8;
        if hi > mps_top {
            // LPS: the upper `p` values of the range.
            self.code -= ((mps_top + 1) as u16) << 8;
            self.range = p - 1;
            if self.range > 79 {
                self.invert[con] ^= 1;
            }
            *acc ^= 1;
            self.state[con] = NEXT_LPS[s];
        } else {
            self.range = mps_top;
            if self.range <= 126 {
                self.state[con] = after_mps(s);
            }
        }
        while self.range <= 126 {
            if self.pending == 0 {
                self.code |= data(self.src) as u16;
                self.src = self.src.wrapping_add(1);
                self.pending = 8;
            }
            self.range = self.range << 1 | 1;
            self.code <<= 1;
            self.pending -= 1;
        }
    }

    /// Re-rank pixel value `rank` against the neighbours and append it.
    fn emit_pixel(&mut self, a: u8, b: u8, bits: u32, rank: u32) {
        let n = 1usize << bits;
        to_front(&mut self.order, a);
        let mut real = [0u8; 16];
        real[..n].copy_from_slice(&self.order[..n]);
        for v in [self.prev_b, b, a] {
            to_front(&mut real[..n], v);
        }
        self.out = self.out << bits | real[rank as usize] as u32;
        self.prev_b = b;
    }

    /// Gather every `step`-th bit of `out` starting at bit `top` (MSB first).
    fn plane(&self, top: u32, step: u32) -> u8 {
        (0..8).fold(0u8, |v, i| {
            v << 1 | (self.out >> (top - i * step) & 1) as u8
        })
    }

    /// Next decompressed byte; `data` reads the data ROM.
    pub fn byte(&mut self, data: &dyn Fn(u32) -> u8) -> u8 {
        match self.mode {
            0 => {
                for half in 0..2 {
                    let base = half * 15;
                    let mut d = 0u32;
                    for step in [0, 1, 3, 7] {
                        self.bit(base + step + d as usize, &mut d, data);
                    }
                    self.out = self.out << 4 ^ ((self.out >> 12 ^ d) & 0xF);
                }
                self.out as u8
            }
            1 => {
                let v = if self.pos & 1 == 0 {
                    for _ in 0..8 {
                        let a = (self.out >> 2 & 3) as u8;
                        let b = (self.out >> 14 & 3) as u8;
                        let mut d = 0u32;
                        let con = agreement(a, b, self.prev_b);
                        self.bit(con, &mut d, data);
                        self.bit(con * 2 + 5 + d as usize, &mut d, data);
                        self.emit_pixel(a, b, 2, d);
                    }
                    self.odd = self.plane(14, 2);
                    self.plane(15, 2)
                } else {
                    self.odd
                };
                self.pos = self.pos.wrapping_add(1);
                v
            }
            _ => {
                let i = self.pos & 0x1F;
                let v = if i & 0x11 == 0 {
                    for _ in 0..8 {
                        let a = (self.out & 0xF) as u8;
                        let b = (self.out >> 28 & 0xF) as u8;
                        let mut d = 0u32;
                        self.bit(0, &mut d, data);
                        let first = d;
                        self.bit(1 + d as usize, &mut d, data);
                        let con = if first == 1 {
                            d as usize + 11
                        } else {
                            agreement(a, b, self.prev_b) + 3 + d as usize * 5
                        };
                        self.bit(con, &mut d, data);
                        self.bit(fourth_context(con, (d & 1) as usize), &mut d, data);
                        self.emit_pixel(a, b, 4, d);
                    }
                    self.held[i as usize] = self.plane(29, 4);
                    self.held[i as usize + 1] = self.plane(28, 4);
                    self.odd = self.plane(30, 4);
                    self.plane(31, 4)
                } else if i & 0x10 == 0 {
                    self.odd
                } else {
                    self.held[(i & 0xF) as usize]
                };
                self.pos = self.pos.wrapping_add(1);
                v
            }
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.mode);
        w.u32(self.src);
        w.u8(self.range);
        w.u16(self.code);
        w.u8(self.pending);
        w.bytes(&self.state);
        w.bytes(&self.invert);
        w.u32(self.out);
        w.u8(self.prev_b);
        w.bytes(&self.order);
        w.u8(self.pos);
        w.u8(self.odd);
        w.bytes(&self.held);
    }

    pub fn load(r: &mut Reader) -> Result<Self> {
        let mut d = Decomp::new(0, 0, 0);
        d.mode = r.u8()?;
        d.src = r.u32()?;
        d.range = r.u8()?;
        d.code = r.u16()?;
        d.pending = r.u8()?;
        r.bytes_into(&mut d.state)?;
        r.bytes_into(&mut d.invert)?;
        d.out = r.u32()?;
        d.prev_b = r.u8()?;
        r.bytes_into(&mut d.order)?;
        d.pos = r.u8()?;
        d.odd = r.u8()?;
        r.bytes_into(&mut d.held)?;
        Ok(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: &[u8; 64] = b"Test123.ABCDABCDAAAAAAAAaaaabbbbccccdddd7654321076543210.Test123";

    fn hex(s: &str) -> Vec<u8> {
        s.split_whitespace()
            .map(|h| u8::from_str_radix(h, 16).unwrap())
            .collect()
    }

    fn run(mode: u8, packed: &[u8]) -> Vec<u8> {
        let data = |a: u32| packed.get(a as usize).copied().unwrap_or(0);
        let mut d = Decomp::new(mode, 0, data(0));
        (0..64).map(|_| d.byte(&data)).collect()
    }

    // The documented 64-byte example, compressed in each mode.
    #[test]
    fn mode0_reference_stream() {
        let c = hex(
            "68 91 36 15 F8 BF 42 35 2F 67 3D B7 AA 05 B4 F7 70 7A 26 20 EA 58 2C 09 61 00                      C5 00 8C 6F FF D1 42 9D EE 7F 72 87 DF D6 5F 92 65 00 00",
        );
        assert_eq!(
            String::from_utf8_lossy(&run(0, &c)),
            String::from_utf8_lossy(PLAIN)
        );
    }

    #[test]
    fn mode1_reference_stream() {
        let c = hex(
            "4B F6 80 1E 3A 4C 42 6C DA 16 0F C6 44 ED 64 10 77 AF 50 00 05 C0 01 27 22 B0                      83 51 05 32 4A 1E 74 93 08 76 07 E5 32 12 B4 99 9E 55 A3 F8 00",
        );
        assert_eq!(
            String::from_utf8_lossy(&run(1, &c)),
            String::from_utf8_lossy(PLAIN)
        );
    }

    #[test]
    fn mode2_reference_stream() {
        let c = hex(
            "13 B3 27 A6 F4 5C D8 ED 6C 6D F8 76 80 A7 87 20 39 4B 37 1A CC 3F E4 3D BE 65                      2D 89 7E 0B 0A D3 46 D5 0C 1F D3 81 F3 AD DD E8 5C C0 BD 62 AA CB F8 B5 38 00",
        );
        assert_eq!(
            String::from_utf8_lossy(&run(2, &c)),
            String::from_utf8_lossy(PLAIN)
        );
    }

    #[test]
    fn state_round_trips_mid_stream() {
        let c = hex(
            "13 B3 27 A6 F4 5C D8 ED 6C 6D F8 76 80 A7 87 20 39 4B 37 1A CC 3F E4 3D BE 65                      2D 89 7E 0B 0A D3 46 D5 0C 1F D3 81 F3 AD DD E8 5C C0 BD 62 AA CB F8 B5 38 00",
        );
        let data = |a: u32| c.get(a as usize).copied().unwrap_or(0);
        let mut d = Decomp::new(2, 0, data(0));
        let head: Vec<u8> = (0..21).map(|_| d.byte(&data)).collect();
        let mut w = Writer::new();
        d.save(&mut w);
        let mut e = Decomp::load(&mut Reader::new(&w.buf)).unwrap();
        let tail: Vec<u8> = (21..64).map(|_| e.byte(&data)).collect();
        assert_eq!([head, tail].concat(), PLAIN.to_vec());
    }
}
