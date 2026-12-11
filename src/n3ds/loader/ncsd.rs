//! NCSD: the game-card image (.3ds / .cci). A 0x200-byte header with a
//! table of eight NCCH partitions: 0 = the game (CXI), 1 = electronic
//! manual, 2 = download-play child, 6 / 7 = New / Old 3DS system update
//! data.

use super::source::{Source, u32le, u64le};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    pub index: usize,
    /// Byte offset in the image.
    pub offset: u64,
    pub size: u64,
    pub id: u64,
    pub fs_type: u8,
    pub crypt_type: u8,
}

impl Partition {
    pub fn role(&self) -> &'static str {
        match self.index {
            0 => "game",
            1 => "manual",
            2 => "download play",
            6 => "update (New 3DS)",
            7 => "update",
            _ => "data",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NcsdHeader {
    /// Image size in bytes.
    pub size: u64,
    pub media_id: u64,
    pub flags: [u8; 8],
    pub partitions: Vec<Partition>,
}

impl NcsdHeader {
    pub fn parse(b: &[u8]) -> Result<NcsdHeader, String> {
        if b.len() < 0x200 || &b[0x100..0x104] != b"NCSD" {
            return Err("not an NCSD".into());
        }
        let flags: [u8; 8] = b[0x188..0x190].try_into().unwrap();
        let unit = 0x200u64 << flags[6].min(20);
        let mut partitions = Vec::new();
        for i in 0..8 {
            let off = u32le(b, 0x120 + i * 8) as u64 * unit;
            let len = u32le(b, 0x124 + i * 8) as u64 * unit;
            if len == 0 {
                continue;
            }
            partitions.push(Partition {
                index: i,
                offset: off,
                size: len,
                id: u64le(b, 0x190 + i * 8),
                fs_type: b[0x110 + i],
                crypt_type: b[0x118 + i],
            });
        }
        Ok(NcsdHeader {
            size: u32le(b, 0x104) as u64 * unit,
            media_id: u64le(b, 0x108),
            flags,
            partitions,
        })
    }

    pub fn partition(&self, index: usize) -> Option<&Partition> {
        self.partitions.iter().find(|p| p.index == index)
    }

    pub fn window(&self, src: &Source, index: usize) -> Result<Source, String> {
        let p = self
            .partition(index)
            .ok_or_else(|| format!("NCSD has no partition {index}"))?;
        src.slice(p.offset, p.size)
    }
}

#[cfg(test)]
pub(crate) fn build_for_tests(parts: &[(usize, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0u8; 0x4000];
    out[0x100..0x104].copy_from_slice(b"NCSD");
    out[0x108..0x110].copy_from_slice(&0x0004_0000_0055_5500u64.to_le_bytes());
    for (i, data) in parts {
        let at = out.len() / 0x200;
        out.extend_from_slice(data);
        while out.len() % 0x200 != 0 {
            out.push(0);
        }
        let n = out.len() / 0x200 - at;
        out[0x120 + i * 8..0x124 + i * 8].copy_from_slice(&(at as u32).to_le_bytes());
        out[0x124 + i * 8..0x128 + i * 8].copy_from_slice(&(n as u32).to_le_bytes());
        out[0x190 + i * 8..0x198 + i * 8]
            .copy_from_slice(&(0x0004_0000_0055_5500u64 + *i as u64).to_le_bytes());
    }
    let n = (out.len() / 0x200) as u32;
    out[0x104..0x108].copy_from_slice(&n.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_table() {
        let raw = build_for_tests(&[
            (0, vec![1; 0x600]),
            (1, vec![2; 0x200]),
            (7, vec![3; 0x400]),
        ]);
        let h = NcsdHeader::parse(&raw).unwrap();
        assert_eq!(h.media_id, 0x0004_0000_0055_5500);
        assert_eq!(h.size, raw.len() as u64);
        assert_eq!(h.partitions.len(), 3);
        assert_eq!(h.partitions[0].offset, 0x4000);
        assert_eq!(h.partitions[0].size, 0x600);
        assert_eq!(h.partitions[1].offset, 0x4600);
        assert_eq!(h.partition(7).unwrap().role(), "update");
        assert_eq!(h.partition(1).unwrap().id, 0x0004_0000_0055_5501);
        let src = Source::from_vec(raw);
        assert_eq!(
            h.window(&src, 1).unwrap().read_vec(0, 2).unwrap(),
            vec![2, 2]
        );
        assert!(h.window(&src, 2).is_err());
    }
}
