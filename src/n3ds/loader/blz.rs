//! The backward LZ77 scheme of compressed `.code` ExeFS files.
//!
//! The stream is decoded from its END towards its start, writing the
//! output from its end too, so it can expand in place. The last 8 bytes
//! are a footer:
//! - u32 at len-8: bits 0..23 = how many bytes at the end of the file are
//!   compressed (footer included), bits 24..31 = footer length;
//! - u32 at len-4: how many bytes the output is longer than the input.
//!
//! Bytes before the compressed range are stored as-is. Inside it, a flag
//! byte (read backwards) covers 8 items, most significant bit first:
//! 0 = one literal byte, 1 = a back-reference of two bytes (high byte
//! first, read backwards): length = (top nibble) + 3; each copied byte
//! comes from (low 12 bits) + 3 bytes above the byte being written.

use super::source::u32le;

/// Output length a stream decodes to, from its footer.
pub fn decoded_len(data: &[u8]) -> Result<usize, String> {
    if data.len() < 8 {
        return Err("compressed code shorter than its footer".into());
    }
    let extra = u32le(data, data.len() - 4) as usize;
    Ok(data.len() + extra)
}

pub fn decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    let total = decoded_len(data)?;
    let len = data.len();
    let info = u32le(data, len - 8);
    let footer = (info >> 24) as usize;
    let packed = (info & 0x00FF_FFFF) as usize;
    if packed > len || footer > packed || footer < 8 {
        return Err(format!(
            "bad compressed code footer ({packed:#x} packed, {footer:#x} footer, {len:#x} bytes)"
        ));
    }
    let mut out = vec![0u8; total];
    out[..len].copy_from_slice(data);
    let stop = len - packed;
    let mut src = len - footer;
    let mut dst = total;
    let corrupt = || "compressed code is corrupt".to_string();
    'outer: while src > stop {
        src -= 1;
        let flags = data[src];
        for bit in (0..8).rev() {
            if src <= stop {
                break 'outer;
            }
            if flags >> bit & 1 == 0 {
                src -= 1;
                dst = dst.checked_sub(1).ok_or_else(corrupt)?;
                out[dst] = data[src];
            } else {
                if src < stop + 2 {
                    return Err(corrupt());
                }
                let hi = data[src - 1] as usize;
                let lo = data[src - 2] as usize;
                src -= 2;
                let word = hi << 8 | lo;
                let dist = (word & 0x0FFF) + 3;
                let n = (word >> 12) + 3;
                for _ in 0..n {
                    dst = dst.checked_sub(1).ok_or_else(corrupt)?;
                    let from = dst + dist;
                    if from >= total {
                        return Err(corrupt());
                    }
                    out[dst] = out[from];
                }
            }
        }
    }
    // Everything below the write position is the stored prefix, already
    // in place; writing into it means the stream overran.
    if dst < stop {
        return Err(corrupt());
    }
    Ok(out)
}

/// Encoder for the same format (greedy matching). Used by the tests to
/// build streams; the output always decodes back to `data`.
pub fn compress(data: &[u8]) -> Vec<u8> {
    // Items in decode order (from the end of `data` downwards).
    enum Item {
        Lit(u8),
        Copy { dist: usize, n: usize },
    }
    let mut items = Vec::new();
    let mut pos = data.len(); // bytes below `pos` still to emit
    while pos > 0 {
        let mut best = (0usize, 0usize);
        let max_n = 18.min(pos);
        if max_n >= 3 {
            for dist in 3..=(0x0FFF + 3) {
                // the copied bytes come from out[dst + dist], dst counting
                // down from pos - 1
                if pos - 1 + dist >= data.len() {
                    break;
                }
                let mut n = 0;
                while n < max_n && data[pos - 1 - n] == data[pos - 1 - n + dist] {
                    n += 1;
                }
                if n > best.1 {
                    best = (dist, n);
                    if n == max_n {
                        break;
                    }
                }
            }
        }
        if best.1 >= 3 {
            items.push(Item::Copy {
                dist: best.0,
                n: best.1,
            });
            pos -= best.1;
        } else {
            pos -= 1;
            items.push(Item::Lit(data[pos]));
        }
    }
    // Serialise backwards: the decoder reads from the end, so build the
    // stream reversed and flip it at the end.
    let mut rev = Vec::new();
    for group in items.chunks(8) {
        let mut flags = 0u8;
        for (i, it) in group.iter().enumerate() {
            if matches!(it, Item::Copy { .. }) {
                flags |= 0x80 >> i;
            }
        }
        rev.push(flags);
        for it in group {
            match *it {
                Item::Lit(b) => rev.push(b),
                Item::Copy { dist, n } => {
                    let word = ((n - 3) << 12 | (dist - 3)) as u16;
                    rev.push((word >> 8) as u8);
                    rev.push(word as u8);
                }
            }
        }
    }
    rev.reverse();
    // The whole result is the packed range (no stored prefix); inputs that
    // don't shrink can't be represented and are not produced by the tests.
    let packed = rev.len() + 8;
    let extra = data.len().saturating_sub(packed);
    let mut out = rev;
    out.extend_from_slice(&((8u32 << 24) | packed as u32).to_le_bytes());
    out.extend_from_slice(&(extra as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_built_stream() {
        // "XYZ" x 6 + "Q", decoded from the end: literals Q, Z, Y, X, then
        // a copy of 15 bytes at distance 3 repeats the "XYZ" above it.
        let word: u16 = (15 - 3) << 12;
        let mut rev = vec![
            0b0000_1000u8,
            b'Q',
            b'Z',
            b'Y',
            b'X',
            (word >> 8) as u8,
            word as u8,
        ];
        rev.reverse();
        let mut s = rev;
        let packed = s.len() + 8;
        let total = 19;
        s.extend_from_slice(&((8u32 << 24) | packed as u32).to_le_bytes());
        s.extend_from_slice(&((total - packed) as u32).to_le_bytes());
        assert_eq!(decoded_len(&s).unwrap(), 19);
        assert_eq!(decompress(&s).unwrap(), b"XYZXYZXYZXYZXYZXYZQ");
    }

    #[test]
    fn round_trips() {
        let mut text = Vec::new();
        for i in 0..4000u32 {
            text.extend_from_slice(&(0xE3A0_0000u32 | (i % 37)).to_le_bytes());
            if i % 5 == 0 {
                text.push((i * 13) as u8);
            }
        }
        let mut noise = Vec::new();
        let mut x = 0x1234_5678u32;
        for _ in 0..3000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            noise.push(x as u8);
        }
        for data in [
            text.clone(),
            [text.clone(), noise.clone(), text.clone()].concat(),
            vec![0u8; 5000],
            b"ab".repeat(700),
        ] {
            let c = compress(&data);
            assert!(c.len() < data.len(), "{} -> {}", data.len(), c.len());
            assert_eq!(decoded_len(&c).unwrap(), data.len());
            assert_eq!(decompress(&c).unwrap(), data);
        }
    }

    #[test]
    fn stored_prefix_is_kept() {
        // A packed range that covers only the tail: the bytes before it
        // stay where they are.
        let tail = b"0123456789".repeat(20);
        let c = compress(&tail);
        let prefix = b"HEADER--".to_vec();
        let mut s = prefix.clone();
        s.extend_from_slice(&c);
        let out = decompress(&s).unwrap();
        assert_eq!(&out[..8], b"HEADER--");
        assert_eq!(&out[8..], &tail[..]);
    }

    #[test]
    fn rejects_bad_footers() {
        assert!(decompress(&[1, 2, 3]).is_err());
        let mut s = vec![0u8; 16];
        s[8..12].copy_from_slice(&((8u32 << 24) | 0x100).to_le_bytes());
        assert!(decompress(&s).is_err());
    }
}
