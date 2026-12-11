//! CIA: the installable title archive. A little-endian header (section
//! sizes + a bit set of present content indices), then, each aligned to
//! 64 bytes: certificate chain, ticket, TMD (title metadata, big-endian,
//! lists the contents), the contents themselves (NCCHs), and an optional
//! meta block (dependencies, core version, SMDH icon).

use super::smdh::SMDH_SIZE;
use super::source::{Source, align_up, u16be, u32be, u32le, u64be, u64le};

/// Content chunk type bits.
pub mod chunk {
    pub const ENCRYPTED: u16 = 0x0001;
    pub const DISC: u16 = 0x0002;
    pub const CFM: u16 = 0x0004;
    pub const OPTIONAL: u16 = 0x4000;
    pub const SHARED: u16 = 0x8000;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CiaContent {
    pub id: u32,
    pub index: u16,
    pub kind: u16,
    /// Byte offset in the CIA file.
    pub offset: u64,
    pub size: u64,
    pub hash: [u8; 32],
}

impl CiaContent {
    pub fn encrypted(&self) -> bool {
        self.kind & chunk::ENCRYPTED != 0
    }
}

#[derive(Clone, Debug)]
pub struct CiaHeader {
    pub header_size: u32,
    pub kind: u16,
    pub version: u16,
    pub cert_offset: u64,
    pub cert_size: u32,
    pub ticket_offset: u64,
    pub ticket_size: u32,
    pub tmd_offset: u64,
    pub tmd_size: u32,
    pub content_offset: u64,
    pub content_size: u64,
    pub meta_offset: u64,
    pub meta_size: u32,
    pub title_id: u64,
    pub title_version: u16,
    pub ticket_title_id: Option<u64>,
    pub contents: Vec<CiaContent>,
    /// From the meta block.
    pub core_version: Option<u32>,
    pub meta_icon: Option<Vec<u8>>,
    pub dependencies: Vec<u64>,
}

/// Bytes of signature + padding in front of a signed blob, by type.
pub fn signature_skip(kind: u32) -> Result<u64, String> {
    Ok(match kind {
        0x010000 | 0x010003 => 0x200 + 0x3C,
        0x010001 | 0x010004 => 0x100 + 0x3C,
        0x010002 | 0x010005 => 0x3C + 0x40,
        k => return Err(format!("unknown signature type {k:#x}")),
    })
}

impl CiaHeader {
    pub fn looks_like(b: &[u8]) -> bool {
        b.len() >= 0x20 && u32le(b, 0) == 0x2020 && u16::from_le_bytes([b[4], b[5]]) == 0
    }

    pub fn parse(src: &Source) -> Result<CiaHeader, String> {
        let h = src.read_vec(0, 0x2020)?;
        if !Self::looks_like(&h) {
            return Err("not a CIA".into());
        }
        let header_size = u32le(&h, 0);
        let cert_size = u32le(&h, 0x08);
        let ticket_size = u32le(&h, 0x0C);
        let tmd_size = u32le(&h, 0x10);
        let meta_size = u32le(&h, 0x14);
        let content_size = u64le(&h, 0x18);
        let cert_offset = align_up(header_size as u64, 64);
        let ticket_offset = align_up(cert_offset + cert_size as u64, 64);
        let tmd_offset = align_up(ticket_offset + ticket_size as u64, 64);
        let content_offset = align_up(tmd_offset + tmd_size as u64, 64);
        let meta_offset = align_up(content_offset + content_size, 64);
        let present = |i: u16| h[0x20 + i as usize / 8] & (0x80 >> (i % 8)) != 0;

        let ticket_title_id = (|| -> Result<u64, String> {
            let t = src.read_vec(ticket_offset, ticket_size.min(0x400) as usize)?;
            if t.len() < 4 {
                return Err("short ticket".into());
            }
            let skip = signature_skip(u32be(&t, 0))? as usize + 4;
            if t.len() < skip + 0xA4 {
                return Err("short ticket".into());
            }
            Ok(u64be(&t, skip + 0x9C))
        })()
        .ok();

        let tmd = src.read_vec(tmd_offset, tmd_size as usize)?;
        if tmd.len() < 4 {
            return Err("CIA TMD too short".into());
        }
        let skip = signature_skip(u32be(&tmd, 0))? as usize + 4;
        if tmd.len() < skip + 0xC4 + 0x900 {
            return Err("CIA TMD too short".into());
        }
        let th = &tmd[skip..];
        let title_id = u64be(th, 0x4C);
        let title_version = u16be(th, 0x9C);
        let count = u16be(th, 0x9E) as usize;
        let chunks = &th[0xC4 + 0x900..];
        if chunks.len() < count * 0x30 {
            return Err("CIA TMD content list truncated".into());
        }
        let mut contents = Vec::new();
        let mut at = content_offset;
        for k in 0..count {
            let c = &chunks[k * 0x30..k * 0x30 + 0x30];
            let index = u16be(c, 4);
            if !present(index) {
                continue;
            }
            let size = u64be(c, 8);
            contents.push(CiaContent {
                id: u32be(c, 0),
                index,
                kind: u16be(c, 6),
                offset: at,
                size,
                hash: c[0x10..0x30].try_into().unwrap(),
            });
            at = align_up(at + size, 64);
        }
        if at > align_up(content_offset + content_size, 64) {
            return Err("CIA contents exceed the content section".into());
        }

        let (mut core_version, mut meta_icon, mut dependencies) = (None, None, Vec::new());
        if meta_size as usize >= 0x400 + SMDH_SIZE && meta_offset + meta_size as u64 <= src.len() {
            let m = src.read_vec(meta_offset, 0x400 + SMDH_SIZE)?;
            dependencies = (0..48)
                .map(|i| u64le(&m, i * 8))
                .filter(|&d| d != 0)
                .collect();
            core_version = Some(u32le(&m, 0x300));
            if &m[0x400..0x404] == b"SMDH" {
                meta_icon = Some(m[0x400..].to_vec());
            }
        }
        Ok(CiaHeader {
            header_size,
            kind: u16::from_le_bytes([h[4], h[5]]),
            version: u16::from_le_bytes([h[6], h[7]]),
            cert_offset,
            cert_size,
            ticket_offset,
            ticket_size,
            tmd_offset,
            tmd_size,
            content_offset,
            content_size,
            meta_offset,
            meta_size,
            title_id,
            title_version,
            ticket_title_id,
            contents,
            core_version,
            meta_icon,
            dependencies,
        })
    }

    /// The content with index 0 (the executable for applications).
    pub fn main_content(&self) -> Option<&CiaContent> {
        self.contents
            .iter()
            .find(|c| c.index == 0)
            .or(self.contents.first())
    }
}

#[cfg(test)]
pub(crate) fn build_for_tests(
    title_id: u64,
    contents: &[(u16, Vec<u8>, bool)],
    icon: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = vec![0u8; 0x2020];
    out[0..4].copy_from_slice(&0x2020u32.to_le_bytes());
    let pad = |v: &mut Vec<u8>| {
        while v.len() % 64 != 0 {
            v.push(0);
        }
    };
    pad(&mut out);
    // certificate chain (opaque)
    out.extend_from_slice(&[0xCE; 0x30]);
    pad(&mut out);
    // ticket: RSA-2048 signature
    let mut ticket = vec![0u8; 4 + 0x13C + 0x164];
    ticket[0..4].copy_from_slice(&0x010004u32.to_be_bytes());
    ticket[4 + 0x13C + 0x9C..4 + 0x13C + 0xA4].copy_from_slice(&title_id.to_be_bytes());
    out.extend_from_slice(&ticket);
    pad(&mut out);
    let mut tmd = vec![0u8; 4 + 0x13C + 0xC4 + 0x900 + contents.len() * 0x30];
    tmd[0..4].copy_from_slice(&0x010004u32.to_be_bytes());
    let th = 4 + 0x13C;
    tmd[th + 0x4C..th + 0x54].copy_from_slice(&title_id.to_be_bytes());
    tmd[th + 0x9C..th + 0x9E].copy_from_slice(&0x0410u16.to_be_bytes());
    tmd[th + 0x9E..th + 0xA0].copy_from_slice(&(contents.len() as u16).to_be_bytes());
    for (k, (idx, data, enc)) in contents.iter().enumerate() {
        let c = th + 0xC4 + 0x900 + k * 0x30;
        tmd[c..c + 4].copy_from_slice(&(k as u32).to_be_bytes());
        tmd[c + 4..c + 6].copy_from_slice(&idx.to_be_bytes());
        tmd[c + 6..c + 8].copy_from_slice(&(*enc as u16).to_be_bytes());
        tmd[c + 8..c + 16].copy_from_slice(&(data.len() as u64).to_be_bytes());
        out[0x20 + *idx as usize / 8] |= 0x80 >> (idx % 8);
    }
    out.extend_from_slice(&tmd);
    pad(&mut out);
    let content_start = out.len();
    for (_, data, _) in contents {
        out.extend_from_slice(data);
        pad(&mut out);
    }
    let content_size = out.len() - content_start;
    let meta_size = if let Some(icon) = icon {
        let mut m = vec![0u8; 0x400];
        m[0x300..0x304].copy_from_slice(&2u32.to_le_bytes());
        m.extend_from_slice(icon);
        out.extend_from_slice(&m);
        m.len()
    } else {
        0
    };
    let sizes = [
        0x30u32,
        ticket.len() as u32,
        tmd.len() as u32,
        meta_size as u32,
    ];
    for (i, s) in sizes.iter().enumerate() {
        out[0x08 + i * 4..0x0C + i * 4].copy_from_slice(&s.to_le_bytes());
    }
    out[0x18..0x20].copy_from_slice(&(content_size as u64).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sections_and_contents() {
        let icon = super::super::smdh::build_for_tests("S", "L", "P", &|_, _| 0);
        let raw = build_for_tests(
            0x0004_0000_0003_3500,
            &[(0, vec![9; 0x400], false), (1, vec![8; 0x200], true)],
            Some(&icon),
        );
        let src = Source::from_vec(raw);
        let h = CiaHeader::parse(&src).unwrap();
        assert_eq!(h.cert_offset, 0x2040);
        assert_eq!(h.ticket_offset, 0x2080);
        assert_eq!(h.title_id, 0x0004_0000_0003_3500);
        assert_eq!(h.ticket_title_id, Some(0x0004_0000_0003_3500));
        assert_eq!(h.title_version, 0x0410);
        assert_eq!(h.contents.len(), 2);
        assert_eq!(h.contents[0].offset, h.content_offset);
        assert_eq!(h.contents[1].offset, h.content_offset + 0x400);
        assert!(!h.contents[0].encrypted());
        assert!(h.contents[1].encrypted());
        assert_eq!(src.read_vec(h.contents[1].offset, 1).unwrap(), vec![8]);
        assert_eq!(h.core_version, Some(2));
        assert_eq!(h.meta_icon.as_deref(), Some(&icon[..]));
        assert_eq!(h.main_content().unwrap().index, 0);
    }

    #[test]
    fn absent_indices_are_skipped() {
        let mut raw = build_for_tests(
            1,
            &[(0, vec![1; 0x200], false), (1, vec![2; 0x200], false)],
            None,
        );
        // drop index 1 from the present set and the content section
        raw[0x20] &= !0x40;
        let src = Source::from_vec(raw);
        let h = CiaHeader::parse(&src).unwrap();
        assert_eq!(
            h.contents.iter().map(|c| c.index).collect::<Vec<_>>(),
            vec![0]
        );
    }
}
