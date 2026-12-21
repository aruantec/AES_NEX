//! S-DD1: a ROM mapper with an inline graphics decompressor.
//!
//! Registers ($4800-$4807, banks 00-3F/80-BF):
//! - $4800: DMA channels the decompressor serves.
//! - $4801: channels armed for the next transfer; cleared once it runs.
//! - $4804-$4807: 1 MiB ROM block shown at C0-CF / D0-DF / E0-EF / F0-FF.
//!   Bit 7 of $4805 / $4807 folds banks 20-3F / A0-BF onto 00-1F.
//!
//! A general DMA on a channel set in both $4800 and $4801 does not read
//! ROM: the source address is where a compressed stream starts, and
//! every byte the channel transfers comes out of the decoder instead.
//!
//! The stream's first nibble picks the output format (bits 7-6: 2bpp,
//! 8bpp, 4bpp or packed mode-7 pixels) and the context shape (bits
//! 5-4). Each output bit is predicted from earlier bits of its own
//! bitplane; 32 contexts each hold one of 33 probability states and the
//! currently more probable value (MPS). A state names one of eight
//! run-length coders (Golomb codes of order 0-7) that turn the input
//! bits into runs of MPS ending, or not, in one LPS. When a coder's run
//! ends, the context adapts its run length to the outcome.

use super::{CartMem, Coprocessor};
use crate::snes::cart::{Cart, mirror};
use aruan_snap::{Reader, Result, Writer};

pub fn create(cart: &Cart) -> std::result::Result<Box<dyn Coprocessor>, String> {
    if cart.rom.is_empty() {
        return Err("S-DD1: empty ROM".into());
    }
    Ok(Box::new(Sdd1::new()))
}

/// Build (order, next MPS, next LPS) once so decoding takes one lookup.
/// A fresh context starts in the rapid learning sequence, trying one
/// higher order per successful run until it reaches the steady states.
const EVOLUTION: [(u8, u8, u8); 33] = {
    let mut states = [(0, 25, 25); 33];
    let mut s = 1u8;
    while s <= 24 {
        // Four states per low order, two per high order.
        let order = if s <= 16 { (s - 1) / 4 } else { 4 + (s - 17) / 2 };
        let success = if s == 24 { 24 } else { s + 1 };
        let miss = if s <= 2 { 1 } else { s - 1 };
        states[s as usize] = (order, success, miss);
        s += 1;
    }
    let mut order = 0u8;
    while order < 8 {
        // A miss leaves rapid learning and picks a steady-state confidence.
        let miss = match order {
            0..=2 => 1 << order,
            3..=5 => 4 * (order - 1),
            6 => 18,
            _ => 22,
        };
        let success = if order == 7 { 24 } else { 26 + order };
        states[25 + order as usize] = (order, success, miss);
        order += 1;
    }
    states
};

/// One run from a coder: `mps` more-probable bits, then an LPS if `lps`.
#[derive(Clone, Copy, Default)]
struct Run {
    mps: u16,
    lps: bool,
}

impl Run {
    fn empty(&self) -> bool {
        self.mps == 0 && !self.lps
    }
}

/// Context index for plane `p` from its bit history `h` (bit 0 = the
/// previous pixel, bits 6/7/8 = the row above: right / centre / left).
fn context(shape: u8, p: usize, h: usize) -> usize {
    let near = match shape {
        0 => (h >> 5 & 0xE) | (h & 1),
        1 => (h >> 5 & 0xC) | (h & 1),
        2 => (h >> 5 & 0x6) | (h & 1),
        _ => (h >> 5 & 0xC) | (h & 3),
    };
    (p & 1) << 4 | near
}

/// The decompressor. Bytes are pulled from `src` as the coders need them.
#[derive(Clone)]
pub struct Decoder {
    /// Output format (0 = 2bpp, 1 = 8bpp, 2 = 4bpp, 3 = mode 7).
    format: u8,
    /// Context shape (0-3).
    shape: u8,
    /// Input byte being consumed (MSB first) and bits left in it.
    cur: u8,
    left: u8,
    runs: [Run; 8],
    /// Per context: probability state and MPS value.
    ctx: [(u8, u8); 32],
    /// Per bitplane: the bits it produced so far (newest in bit 0).
    hist: [u16; 8],
    /// Output bits produced.
    n: u32,
    /// The second byte of a decoded plane pair, not yet handed out.
    held: Option<u8>,
}

impl Decoder {
    fn blank(format: u8, shape: u8) -> Self {
        Decoder {
            format,
            shape,
            cur: 0,
            left: 0,
            runs: [Run::default(); 8],
            ctx: [(0, 0); 32],
            hist: [0; 8],
            n: 0,
            held: None,
        }
    }

    /// Start a stream; `src` yields the compressed bytes in order.
    pub fn new(src: &mut dyn FnMut() -> u8) -> Self {
        let head = src();
        let mut d = Self::blank(head >> 6, head >> 4 & 3);
        // The code stream starts in the header byte's low nibble.
        d.cur = head << 4;
        d.left = 4;
        d
    }

    fn input_bit(&mut self, src: &mut dyn FnMut() -> u8) -> bool {
        if self.left == 0 {
            self.cur = src();
            self.left = 8;
        }
        let b = self.cur & 0x80 != 0;
        self.cur <<= 1;
        self.left -= 1;
        b
    }

    /// Read a codeword for an order-`k` coder: `0` = 2^k MPS, `1`
    /// followed by `k` bits (least significant first, inverted) = that
    /// many MPS and an LPS.
    fn next_run(&mut self, k: u8, src: &mut dyn FnMut() -> u8) -> Run {
        if !self.input_bit(src) {
            return Run {
                mps: 1 << k,
                lps: false,
            };
        }
        let mut mps = 0u16;
        for i in 0..k {
            if !self.input_bit(src) {
                mps |= 1 << i;
            }
        }
        Run { mps, lps: true }
    }

    /// One bit in context `c`.
    fn bit(&mut self, c: usize, src: &mut dyn FnMut() -> u8) -> u8 {
        let (state, mps) = self.ctx[c];
        let (k, on_mps, on_lps) = EVOLUTION[state as usize];
        let k = k as usize;
        if self.runs[k].empty() {
            self.runs[k] = self.next_run(k as u8, src);
        }
        let r = &mut self.runs[k];
        let lps = if r.mps > 0 {
            r.mps -= 1;
            false
        } else {
            r.lps = false;
            true
        };
        if r.empty() {
            self.ctx[c] = if lps {
                (on_lps, if state < 2 { mps ^ 1 } else { mps })
            } else {
                (on_mps, mps)
            };
        }
        mps ^ lps as u8
    }

    /// The bitplane the next output bit belongs to.
    fn plane(&self) -> usize {
        let n = self.n as usize;
        match self.format {
            0 => n & 1,
            // Plane pairs advance every 128 bits (one tile's 8 rows).
            1 => (n >> 7 & 3) * 2 + (n & 1),
            2 => (n >> 7 & 1) * 2 + (n & 1),
            _ => n & 7,
        }
    }

    /// Next output bit through the context model.
    fn model_bit(&mut self, src: &mut dyn FnMut() -> u8) -> u8 {
        let p = self.plane();
        let b = self.bit(context(self.shape, p, self.hist[p] as usize), src);
        self.hist[p] = self.hist[p] << 1 | b as u16;
        self.n = self.n.wrapping_add(1);
        b
    }

    /// Next output byte.
    pub fn byte(&mut self, src: &mut dyn FnMut() -> u8) -> u8 {
        if self.format == 3 {
            // One pixel: bit i from plane i.
            let mut v = 0u8;
            for i in 0..8 {
                v |= self.model_bit(src) << i;
            }
            return v;
        }
        if let Some(v) = self.held.take() {
            return v;
        }
        // Two planes' rows interleaved bit by bit, MSB first.
        let (mut a, mut b) = (0u8, 0u8);
        for i in (0..8).rev() {
            a |= self.model_bit(src) << i;
            b |= self.model_bit(src) << i;
        }
        self.held = Some(b);
        a
    }
}

pub struct Sdd1 {
    /// $4800 / $4801.
    enable: u8,
    armed: u8,
    /// $4804-$4807.
    mmc: [u8; 4],
    /// Channels decompressing in the current DMA, and those whose
    /// stream hasn't started yet.
    active: u8,
    fresh: u8,
    dec: Option<Decoder>,
    /// Next compressed byte's S-CPU address.
    src: u32,
}

impl Sdd1 {
    fn new() -> Self {
        Sdd1 {
            enable: 0,
            armed: 0,
            mmc: [0, 1, 2, 3],
            active: 0,
            fresh: 0,
            dec: None,
            src: 0,
        }
    }

    /// ROM offset of `addr` as the S-DD1 maps it.
    fn rom_offset(&self, addr: u32, len: usize) -> Option<usize> {
        let bank = (addr >> 16) as u8;
        let a = addr as u16 as usize;
        let off = if bank >= 0xC0 {
            ((self.mmc[(bank >> 4 & 3) as usize] as usize & 7) << 20)
                | ((bank as usize & 0x0F) << 16)
                | a
        } else if bank & 0x40 == 0 && a >= 0x8000 {
            let fold = if bank & 0x80 == 0 {
                self.mmc[1]
            } else {
                self.mmc[3]
            };
            let mut b = bank as usize & 0x3F;
            if fold & 0x80 != 0 {
                b &= 0x1F;
            }
            (b << 15) | (a & 0x7FFF)
        } else {
            return None;
        };
        Some(mirror(off, len))
    }

    fn is_reg(addr: u32) -> Option<usize> {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        (bank & 0x40 == 0 && (0x4800..0x4808).contains(&a)).then_some(a as usize & 7)
    }

    /// Fetch the next compressed byte, advancing like a ROM pointer.
    fn pull(&mut self, rom: &[u8]) -> u8 {
        let v = self.rom_offset(self.src, rom.len()).map_or(0, |o| rom[o]);
        let bank = self.src >> 16;
        let a = (self.src as u16).wrapping_add(1);
        self.src = if a == 0 {
            // LoROM windows continue at the next bank's $8000.
            let next = (bank + 1) & 0xFF;
            next << 16 | if next >= 0xC0 { 0 } else { 0x8000 }
        } else {
            bank << 16 | a as u32
        };
        v
    }
}

impl Coprocessor for Sdd1 {
    fn read(&mut self, addr: u32, mem: &mut CartMem) -> Option<u8> {
        if let Some(r) = Self::is_reg(addr) {
            return Some(match r {
                0 => self.enable,
                1 => self.armed,
                4..=7 => self.mmc[r - 4],
                _ => 0,
            });
        }
        self.rom_offset(addr, mem.rom.len()).map(|o| mem.rom[o])
    }

    fn write(&mut self, addr: u32, v: u8, _mem: &mut CartMem) -> bool {
        match Self::is_reg(addr) {
            Some(0) => self.enable = v,
            Some(1) => self.armed = v,
            Some(r @ 4..=7) => self.mmc[r - 4] = v,
            Some(_) => {}
            None => return false,
        }
        true
    }

    fn catch_up(&mut self, _master: u64, _mem: &mut CartMem) {}

    fn dma_start(&mut self, channels: u8) {
        self.active = channels & self.enable & self.armed;
        self.fresh = self.active;
        self.armed &= !self.active;
    }

    fn dma_read(&mut self, ch: usize, addr: u32, mem: &mut CartMem) -> Option<u8> {
        let bit = 1u8 << ch;
        if self.active & bit == 0 {
            return None;
        }
        if self.fresh & bit != 0 {
            self.fresh &= !bit;
            self.src = addr;
            let dec = Decoder::new(&mut || self.pull(mem.rom));
            self.dec = Some(dec);
        }
        let mut dec = self.dec.take()?;
        let v = dec.byte(&mut || self.pull(mem.rom));
        self.dec = Some(dec);
        Some(v)
    }

    fn reset(&mut self) {
        *self = Sdd1::new();
    }

    // A transfer runs to completion inside one DMA, so only the
    // registers outlive an instruction boundary.
    fn save(&self, w: &mut Writer) {
        w.u8(self.enable);
        w.u8(self.armed);
        w.bytes(&self.mmc);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.enable = r.u8()?;
        self.armed = r.u8()?;
        r.bytes_into(&mut self.mmc)?;
        self.active = 0;
        self.fresh = 0;
        self.dec = None;
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "S-DD1 enable={:02X} armed={:02X} mmc={:02X?}",
            self.enable, self.armed, self.mmc
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test-side encoder on the same model: walks the target bits,
    /// routes each to its context's coder, and places each run's
    /// codeword where the decoder will fetch it (when the run starts),
    /// filling it in once the run's length is known.
    fn encode(format: u8, shape: u8, data: &[u8]) -> Vec<u8> {
        let mut bits = Vec::new();
        if format == 3 {
            for &v in data {
                for i in 0..8 {
                    bits.push(v >> i & 1);
                }
            }
        } else {
            for pair in data.chunks(2) {
                let (a, b) = (pair[0], *pair.get(1).unwrap_or(&0));
                for i in (0..8).rev() {
                    bits.push(a >> i & 1);
                    bits.push(b >> i & 1);
                }
            }
        }
        let mut model = Decoder::blank(format, shape);
        // Codewords in fetch order; `open[k]` = (slot, MPS count so far).
        let mut words: Vec<Option<Vec<bool>>> = Vec::new();
        let mut open: [Option<(usize, u16)>; 8] = [None; 8];
        for &b in &bits {
            let p = model.plane();
            let c = context(shape, p, model.hist[p] as usize);
            let (state, mps) = model.ctx[c];
            let (k, on_mps, on_lps) = EVOLUTION[state as usize];
            let k = k as usize;
            let lps = b != mps;
            let (slot, count) = open[k].unwrap_or_else(|| {
                words.push(None);
                (words.len() - 1, 0)
            });
            let ended = if lps {
                let mut w = vec![true];
                for i in 0..k {
                    w.push(count >> i & 1 == 0);
                }
                words[slot] = Some(w);
                true
            } else if count + 1 == 1 << k {
                words[slot] = Some(vec![false]);
                true
            } else {
                open[k] = Some((slot, count + 1));
                false
            };
            if ended {
                open[k] = None;
                model.ctx[c] = if lps {
                    (on_lps, if state < 2 { mps ^ 1 } else { mps })
                } else {
                    (on_mps, mps)
                };
            }
            model.hist[p] = model.hist[p] << 1 | b as u16;
            model.n += 1;
        }
        let mut out = vec![
            format & 2 != 0,
            format & 1 != 0,
            shape & 2 != 0,
            shape & 1 != 0,
        ];
        for w in words {
            out.extend(w.unwrap_or_else(|| vec![false]));
        }
        out.resize(out.len().div_ceil(8) * 8 + 64, false);
        out.chunks(8)
            .map(|c| c.iter().fold(0u8, |v, &b| v << 1 | b as u8))
            .collect()
    }

    fn decode(stream: &[u8], n: usize) -> Vec<u8> {
        let mut i = 0;
        let mut src = || {
            let v = stream.get(i).copied().unwrap_or(0);
            i += 1;
            v
        };
        let mut d = Decoder::new(&mut src);
        (0..n).map(|_| d.byte(&mut src)).collect()
    }

    /// Tile-like data: zero stretches and structured noise.
    fn sample(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed;
        (0..len)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                if (i / 16) % 3 == 0 {
                    0
                } else if x % 4 == 0 {
                    x as u8
                } else {
                    (i as u8) & 0x3C
                }
            })
            .collect()
    }

    #[test]
    fn zero_stream_decodes_to_zeros() {
        // Every codeword "0" = a full MPS run; MPS starts at 0.
        assert_eq!(decode(&[0x00; 64], 256), vec![0u8; 256]);
        assert_eq!(decode(&[0xC0, 0, 0, 0], 16), vec![0u8; 16]);
    }

    #[test]
    fn first_lps_flips_state_zero() {
        // Header nibble 0 (2bpp, shape 0), then codeword "1": an order-0
        // run of no MPS + LPS. Context 0 in state 0 outputs 1 and flips its
        // MPS; everything after decodes from "0" codewords (all MPS).
        let out = decode(&[0x08, 0x00, 0x00, 0x00], 4);
        // Plane 0 row 0: pixel 0 = 1; then whenever the previous pixel is
        // 0 and the row above is blank (context 0) the flipped MPS gives 1,
        // otherwise context 1 / 3 still give 0: 1010_1010. Pixel 7 sees
        // pixel 0 as "above-right" (history bit 6) -> context 3.
        assert_eq!(out[0], 0xAA);
        // Plane 1 only uses contexts 16-31: untouched.
        assert_eq!(out[1], 0x00);
        // Row 1: the row above is never blank around any pixel.
        assert_eq!(out[2], 0x00);
    }

    #[test]
    fn round_trips_every_format_and_shape() {
        for format in 0..4u8 {
            for shape in 0..4u8 {
                for seed in [1u32, 77, 4242] {
                    let data = sample(1024, seed + format as u32 * 7 + shape as u32);
                    let enc = encode(format, shape, &data);
                    assert!(enc.len() < data.len(), "compresses ({format},{shape})");
                    assert_eq!(
                        decode(&enc, data.len()),
                        data,
                        "format {format} shape {shape} seed {seed}"
                    );
                }
            }
        }
    }

    fn mem<'a>(rom: &'a [u8], sram: &'a mut [u8]) -> CartMem<'a> {
        CartMem { rom, sram }
    }

    #[test]
    fn rom_mapping_and_mmc() {
        let mut rom = vec![0u8; 0x40_0000];
        for (i, v) in rom.iter_mut().enumerate() {
            *v = (i >> 16) as u8 ^ (i >> 8) as u8 ^ i as u8;
        }
        let mut sram = [];
        let mut c = Sdd1::new();
        let mut m = mem(&rom, &mut sram);
        // LoROM: bank 01:8000 = offset 0x8000; 81 mirrors.
        assert_eq!(c.read(0x01_8000, &mut m), Some(rom[0x8000]));
        assert_eq!(c.read(0x81_8001, &mut m), Some(rom[0x8001]));
        assert_eq!(c.read(0x3F_FFFF, &mut m), Some(rom[0x1F_FFFF]));
        assert_eq!(c.read(0x00_7000, &mut m), None);
        // C0-FF default to blocks 0-3.
        assert_eq!(c.read(0xD1_2345, &mut m), Some(rom[0x11_2345]));
        assert_eq!(c.read(0xF0_0000, &mut m), Some(rom[0x30_0000]));
        assert!(c.write(0x00_4807, 0x01, &mut m));
        assert_eq!(c.read(0xF0_0010, &mut m), Some(rom[0x10_0010]));
        assert_eq!(c.read(0x80_4807, &mut m), Some(0x01));
        // Fold 20-3F onto 00-1F.
        c.write(0x00_4805, 0x81, &mut m);
        assert_eq!(c.read(0x21_8000, &mut m), Some(rom[0x8000]));
    }

    #[test]
    fn dma_decompresses_armed_channels_once() {
        let data = sample(256, 9);
        let enc = encode(2, 1, &data);
        let mut rom = vec![0u8; 0x20_0000];
        rom[0x12_0000..0x12_0000 + enc.len()].copy_from_slice(&enc);
        let mut sram = [];
        let mut c = Sdd1::new();
        let mut m = mem(&rom, &mut sram);
        c.write(0x4800, 0x02, &mut m);
        c.write(0x4801, 0x02, &mut m);
        c.dma_start(0x03);
        assert_eq!(
            c.dma_read(0, 0xD2_0000, &mut m),
            None,
            "channel 0 not enabled"
        );
        let out: Vec<u8> = (0..256)
            .map(|i| c.dma_read(1, 0xD2_0000 + i, &mut m).unwrap())
            .collect();
        assert_eq!(out, data);
        assert_eq!(c.read(0x4801, &mut m), Some(0), "arm clears");
        c.dma_start(0x02);
        assert_eq!(
            c.dma_read(1, 0xD2_0000, &mut m),
            None,
            "plain DMA afterwards"
        );
    }

    #[test]
    fn stream_crosses_lorom_banks() {
        let data = sample(512, 3);
        let enc = encode(0, 0, &data);
        let mut rom = vec![0u8; 0x20_0000];
        // Starts 5 bytes before the end of LoROM bank 03 (offset 0x1FFFB).
        rom[0x1_FFFB..0x1_FFFB + enc.len()].copy_from_slice(&enc);
        let mut sram = [];
        let mut c = Sdd1::new();
        let mut m = mem(&rom, &mut sram);
        c.write(0x4800, 1, &mut m);
        c.write(0x4801, 1, &mut m);
        c.dma_start(1);
        let out: Vec<u8> = (0..512)
            .map(|_| c.dma_read(0, 0x03_FFFB, &mut m).unwrap())
            .collect();
        assert_eq!(out, data);
    }

    #[test]
    fn save_and_load_registers() {
        let mut c = Sdd1::new();
        let rom = [0u8; 16];
        let mut sram = [];
        let mut m = mem(&rom, &mut sram);
        c.write(0x4800, 0x0F, &mut m);
        c.write(0x4806, 0x05, &mut m);
        let mut w = Writer::new();
        c.save(&mut w);
        let mut d = Sdd1::new();
        d.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!((d.enable, d.mmc), (0x0F, [0, 1, 5, 3]));
    }
}
