//! 3DSX: the homebrew executable. A 0x20-byte header (sizes of the code,
//! rodata and data segments, data including BSS), an optional extension
//! (SMDH and RomFS offsets), one relocation header per segment (counts of
//! absolute and relative relocations), the segment bytes (data without
//! its BSS part), then the relocation tables.
//!
//! In memory the segments follow each other page-aligned from
//! 0x00100000. Words stored in the segments address that same layout from
//! zero; a relocation entry (u16 words to skip, u16 words to patch) walks
//! a segment and patches words: absolute = base + value, relative =
//! base + value - the word's own address.

use super::source::{Source, align_up, u16le, u32le};

pub const BASE: u32 = 0x0010_0000;
const PAGE: u64 = 0x1000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreeDsxHeader {
    pub header_size: u16,
    pub reloc_header_size: u16,
    pub format_version: u32,
    pub flags: u32,
    pub code_size: u32,
    pub rodata_size: u32,
    /// Data segment size in memory, BSS included.
    pub data_size: u32,
    pub bss_size: u32,
    pub smdh: Option<(u32, u32)>,
    pub romfs_offset: Option<u32>,
}

/// A relocated 3DSX image.
#[derive(Clone, Debug)]
pub struct ThreeDsx {
    pub header: ThreeDsxHeader,
    /// Code, rodata, data (data includes the zeroed BSS); `(address, bytes)`.
    pub segments: [(u32, Vec<u8>); 3],
    pub entry: u32,
    pub smdh: Option<Vec<u8>>,
}

impl ThreeDsxHeader {
    pub fn parse(b: &[u8]) -> Result<ThreeDsxHeader, String> {
        if b.len() < 0x20 || &b[0..4] != b"3DSX" {
            return Err("not a 3DSX".into());
        }
        let header_size = u16le(b, 4);
        let ext = header_size as usize >= 0x2C && b.len() >= 0x2C;
        let h = ThreeDsxHeader {
            header_size,
            reloc_header_size: u16le(b, 6),
            format_version: u32le(b, 8),
            flags: u32le(b, 0xC),
            code_size: u32le(b, 0x10),
            rodata_size: u32le(b, 0x14),
            data_size: u32le(b, 0x18),
            bss_size: u32le(b, 0x1C),
            smdh: ext
                .then(|| (u32le(b, 0x20), u32le(b, 0x24)))
                .filter(|s| s.1 != 0),
            romfs_offset: ext.then(|| u32le(b, 0x28)).filter(|&o| o != 0),
        };
        if h.bss_size > h.data_size || h.reloc_header_size < 8 || h.header_size < 0x20 {
            return Err("bad 3DSX header".into());
        }
        Ok(h)
    }

    /// Load addresses of the three segments.
    pub fn addresses(&self) -> [u32; 3] {
        let code = BASE as u64;
        let ro = code + align_up(self.code_size as u64, PAGE);
        let data = ro + align_up(self.rodata_size as u64, PAGE);
        [code as u32, ro as u32, data as u32]
    }
}

impl ThreeDsx {
    pub fn load(src: &Source) -> Result<ThreeDsx, String> {
        let head = src.read_vec(0, 0x2C.min(src.len() as usize))?;
        let header = ThreeDsxHeader::parse(&head)?;
        let rh = header.reloc_header_size as u64;
        let relocs = src.read_vec(header.header_size as u64, (rh * 3) as usize)?;
        let counts: Vec<(u32, u32)> = (0..3)
            .map(|i| {
                (
                    u32le(&relocs, i * rh as usize),
                    u32le(&relocs, i * rh as usize + 4),
                )
            })
            .collect();
        let file_sizes = [
            header.code_size,
            header.rodata_size,
            header.data_size - header.bss_size,
        ];
        let mem_sizes = [header.code_size, header.rodata_size, header.data_size];
        let addrs = header.addresses();
        let mut at = header.header_size as u64 + rh * 3;
        let mut segs: Vec<Vec<u8>> = Vec::new();
        for i in 0..3 {
            let mut v = src.read_vec(at, file_sizes[i] as usize)?;
            v.resize(mem_sizes[i] as usize, 0);
            segs.push(v);
            at += file_sizes[i] as u64;
        }
        let layout_end = addrs[2] as u64 + header.data_size as u64 - BASE as u64;
        for i in 0..3 {
            let (n_abs, n_rel) = counts[i];
            for (count, relative) in [(n_abs, false), (n_rel, true)] {
                let table = src.read_vec(at, count as usize * 4)?;
                at += count as u64 * 4;
                let mut pos = 0usize; // word index in the segment
                for e in table.chunks_exact(4) {
                    pos += u16le(e, 0) as usize;
                    for _ in 0..u16le(e, 2) {
                        let o = pos * 4;
                        if o + 4 > segs[i].len() {
                            return Err(format!("3DSX relocation past segment {i}"));
                        }
                        let w = u32le(&segs[i], o);
                        let target = w & if relative { 0x0FFF_FFFF } else { 0xFFFF_FFFF };
                        if target as u64 > layout_end {
                            return Err(format!(
                                "3DSX relocation target {target:#x} outside the image"
                            ));
                        }
                        let addr = BASE.wrapping_add(target);
                        let v = if relative {
                            addr.wrapping_sub(addrs[i] + o as u32)
                        } else {
                            addr
                        };
                        segs[i][o..o + 4].copy_from_slice(&v.to_le_bytes());
                        pos += 1;
                    }
                }
            }
        }
        let smdh = match header.smdh {
            Some((off, len)) => Some(src.read_vec(off as u64, len as usize)?),
            None => None,
        };
        let mut it = segs.into_iter();
        let segments = [
            (addrs[0], it.next().unwrap()),
            (addrs[1], it.next().unwrap()),
            (addrs[2], it.next().unwrap()),
        ];
        Ok(ThreeDsx {
            header,
            segments,
            entry: BASE,
            smdh,
        })
    }
}

/// Build a 3DSX: segments as (bytes, absolute patch words, relative patch
/// words) — word indices whose stored value is an image offset.
#[cfg(test)]
pub(crate) fn build_for_tests(
    segs: [(&[u8], &[usize], &[usize]); 3],
    bss: u32,
    smdh: Option<&[u8]>,
    romfs: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = vec![0u8; 0x2C];
    out[0..4].copy_from_slice(b"3DSX");
    out[4..6].copy_from_slice(&0x2Cu16.to_le_bytes());
    out[6..8].copy_from_slice(&8u16.to_le_bytes());
    out[0x10..0x14].copy_from_slice(&(segs[0].0.len() as u32).to_le_bytes());
    out[0x14..0x18].copy_from_slice(&(segs[1].0.len() as u32).to_le_bytes());
    out[0x18..0x1C].copy_from_slice(&(segs[2].0.len() as u32 + bss).to_le_bytes());
    out[0x1C..0x20].copy_from_slice(&bss.to_le_bytes());
    // relocation tables as runs: one entry per patched word
    let table = |words: &[usize]| -> Vec<u8> {
        let mut t = Vec::new();
        let mut pos = 0;
        for &w in words {
            t.extend_from_slice(&((w - pos) as u16).to_le_bytes());
            t.extend_from_slice(&1u16.to_le_bytes());
            pos = w + 1;
        }
        t
    };
    for s in &segs {
        out.extend_from_slice(&(s.1.len() as u32).to_le_bytes());
        out.extend_from_slice(&(s.2.len() as u32).to_le_bytes());
    }
    for s in &segs {
        out.extend_from_slice(s.0);
    }
    for s in &segs {
        out.extend_from_slice(&table(s.1));
        out.extend_from_slice(&table(s.2));
    }
    if let Some(m) = smdh {
        let at = out.len() as u32;
        out.extend_from_slice(m);
        out[0x20..0x24].copy_from_slice(&at.to_le_bytes());
        out[0x24..0x28].copy_from_slice(&(m.len() as u32).to_le_bytes());
    }
    if let Some(r) = romfs {
        let at = out.len() as u32;
        out.extend_from_slice(r);
        out[0x28..0x2C].copy_from_slice(&at.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relocates_segments() {
        // code: word 0 = pointer to rodata start (image offset 0x1000),
        // word 2 = relative pointer to data word 1 (offset 0x2004).
        let mut code = vec![0u8; 0x10];
        code[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
        code[4..8].copy_from_slice(&0xE1A0_0000u32.to_le_bytes());
        code[8..12].copy_from_slice(&0x2004u32.to_le_bytes());
        let ro = b"rodata!!".to_vec();
        let mut data = vec![0u8; 8];
        data[4..8].copy_from_slice(&0x0008u32.to_le_bytes()); // -> code word 2
        let raw = build_for_tests(
            [(&code, &[0], &[2]), (&ro, &[], &[]), (&data, &[1], &[])],
            0x20,
            None,
            None,
        );
        let x = ThreeDsx::load(&Source::from_vec(raw)).unwrap();
        assert_eq!(x.entry, 0x0010_0000);
        assert_eq!(x.segments[0].0, 0x0010_0000);
        assert_eq!(x.segments[1].0, 0x0010_1000);
        assert_eq!(x.segments[2].0, 0x0010_2000);
        let c = &x.segments[0].1;
        assert_eq!(u32le(c, 0), 0x0010_1000);
        assert_eq!(u32le(c, 4), 0xE1A0_0000); // untouched
        // relative: target 0x102004 - own address 0x100008
        assert_eq!(u32le(c, 8), 0x0010_2004 - 0x0010_0008);
        assert_eq!(x.segments[1].1, ro);
        assert_eq!(x.segments[2].1.len(), 8 + 0x20); // BSS zero-filled
        assert_eq!(u32le(&x.segments[2].1, 4), 0x0010_0008);
        assert!(x.smdh.is_none());
    }

    #[test]
    fn extended_header() {
        let icon = super::super::smdh::build_for_tests("Hb", "Homebrew", "Me", &|_, _| 0);
        let raw = build_for_tests(
            [(&[0u8; 4], &[], &[]), (&[], &[], &[]), (&[], &[], &[])],
            0,
            Some(&icon),
            Some(b"ROMFS"),
        );
        let h = ThreeDsxHeader::parse(&raw).unwrap();
        assert!(h.romfs_offset.is_some());
        let x = ThreeDsx::load(&Source::from_vec(raw)).unwrap();
        assert_eq!(x.smdh.as_deref(), Some(&icon[..]));
    }

    #[test]
    fn bad_relocations_are_rejected() {
        let code = 0x0900_0000u32.to_le_bytes(); // far outside the image
        let raw = build_for_tests(
            [(&code, &[0], &[]), (&[], &[], &[]), (&[], &[], &[])],
            0,
            None,
            None,
        );
        assert!(ThreeDsx::load(&Source::from_vec(raw)).is_err());
    }
}
