//! NCCH: one content of a title (the executable CXI or a data-only CFA).
//!
//! 0x200-byte header ("NCCH" at 0x100), then at fixed offsets in media
//! units: the ExHeader (CXI only, right after the header), the plain
//! region, the logo, the ExeFS and the RomFS.

use super::exefs::ExeFs;
use super::exheader::{EXHEADER_HASHED, EXHEADER_SIZE, ExHeader};
use super::romfs::RomFs;
use super::sha256::sha256;
use super::source::{Source, ascii, u16le, u32le, u64le};

/// Content type bits (flags byte 5).
pub mod content {
    pub const DATA: u8 = 0x01;
    pub const EXECUTABLE: u8 = 0x02;
    pub const SYSTEM_UPDATE: u8 = 0x04;
    pub const MANUAL: u8 = 0x08;
    pub const CHILD: u8 = 0x10;
    pub const TRIAL: u8 = 0x20;
}

/// Bits of flags byte 7.
pub mod crypto {
    pub const FIXED_KEY: u8 = 0x01;
    pub const NO_ROMFS: u8 = 0x02;
    pub const NO_CRYPTO: u8 = 0x04;
    pub const SEED: u8 = 0x20;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    /// Byte offset from the NCCH start.
    pub offset: u64,
    pub size: u64,
    /// Bytes at its start covered by the header's superblock hash.
    pub hashed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NcchHeader {
    /// Total size in bytes.
    pub size: u64,
    pub partition_id: u64,
    pub maker_code: String,
    pub version: u16,
    pub program_id: u64,
    pub product_code: String,
    pub logo_hash: [u8; 32],
    pub exheader_hash: [u8; 32],
    pub exheader_size: u32,
    pub flags: [u8; 8],
    pub plain: Region,
    pub logo: Region,
    pub exefs: Region,
    pub romfs: Region,
    pub exefs_super_hash: [u8; 32],
    pub romfs_super_hash: [u8; 32],
}

impl NcchHeader {
    pub fn parse(b: &[u8]) -> Result<NcchHeader, String> {
        if b.len() < 0x200 || &b[0x100..0x104] != b"NCCH" {
            return Err("not an NCCH".into());
        }
        let flags: [u8; 8] = b[0x188..0x190].try_into().unwrap();
        let unit = 0x200u64 << flags[6].min(20);
        let region = |at: usize, hashed_at: Option<usize>| Region {
            offset: u32le(b, at) as u64 * unit,
            size: u32le(b, at + 4) as u64 * unit,
            hashed: hashed_at.map_or(0, |h| u32le(b, h) as u64 * unit),
        };
        Ok(NcchHeader {
            size: u32le(b, 0x104) as u64 * unit,
            partition_id: u64le(b, 0x108),
            maker_code: ascii(&b[0x110..0x112]),
            version: u16le(b, 0x112),
            program_id: u64le(b, 0x118),
            logo_hash: b[0x130..0x150].try_into().unwrap(),
            product_code: ascii(&b[0x150..0x160]),
            exheader_hash: b[0x160..0x180].try_into().unwrap(),
            exheader_size: u32le(b, 0x180),
            flags,
            plain: region(0x190, None),
            logo: region(0x198, None),
            exefs: region(0x1A0, Some(0x1A8)),
            romfs: region(0x1B0, Some(0x1B8)),
            exefs_super_hash: b[0x1C0..0x1E0].try_into().unwrap(),
            romfs_super_hash: b[0x1E0..0x200].try_into().unwrap(),
        })
    }

    pub fn content_type(&self) -> u8 {
        self.flags[5]
    }
    pub fn is_executable(&self) -> bool {
        self.flags[5] & content::EXECUTABLE != 0
    }
    /// Content is stored encrypted unless the NoCrypto bit is set.
    pub fn encrypted(&self) -> bool {
        self.flags[7] & crypto::NO_CRYPTO == 0
    }
    pub fn crypto_method(&self) -> u8 {
        self.flags[3]
    }
    /// 1 = Old 3DS, 2 = New 3DS.
    pub fn platform(&self) -> u8 {
        self.flags[4]
    }
    pub fn has_exheader(&self) -> bool {
        self.exheader_size != 0
    }
}

/// A parsed NCCH with its parts opened.
#[derive(Clone, Debug)]
pub struct Ncch {
    pub header: NcchHeader,
    pub exheader: Option<ExHeader>,
    pub exefs: Option<ExeFs>,
    pub romfs: Option<RomFs>,
    src: Source,
}

impl Ncch {
    /// Open an NCCH occupying `src`. Encrypted content is refused (the
    /// header alone is still readable through `NcchHeader::parse`).
    pub fn open(src: Source) -> Result<Ncch, String> {
        let raw = src.read_vec(0, 0x200)?;
        let header = NcchHeader::parse(&raw)?;
        if header.encrypted() {
            return Err(format!(
                "NCCH {} is encrypted — decrypt it first",
                header.product_code
            ));
        }
        let exheader = if header.has_exheader() {
            let ex = src.read_vec(0x200, EXHEADER_SIZE)?;
            if sha256(&ex[..EXHEADER_HASHED]) != header.exheader_hash {
                return Err("ExHeader hash mismatch (corrupt or still encrypted)".into());
            }
            Some(ExHeader::parse(&ex)?)
        } else {
            None
        };
        let exefs = if header.exefs.size != 0 {
            let w = src.slice(header.exefs.offset, header.exefs.size)?;
            let sb = w.read_vec(0, header.exefs.hashed as usize)?;
            if sha256(&sb) != header.exefs_super_hash {
                return Err("ExeFS header hash mismatch".into());
            }
            Some(ExeFs::parse(w)?)
        } else {
            None
        };
        let romfs = if header.romfs.size != 0 && header.flags[7] & crypto::NO_ROMFS == 0 {
            let w = src.slice(header.romfs.offset, header.romfs.size)?;
            let sb = w.read_vec(0, header.romfs.hashed as usize)?;
            if sha256(&sb) != header.romfs_super_hash {
                return Err("RomFS superblock hash mismatch".into());
            }
            Some(RomFs::open(w)?)
        } else {
            None
        };
        Ok(Ncch {
            header,
            exheader,
            exefs,
            romfs,
            src,
        })
    }

    pub fn source(&self) -> &Source {
        &self.src
    }

    /// The logo: its own region in newer images, else the ExeFS `logo`.
    pub fn logo(&self) -> Result<Option<Vec<u8>>, String> {
        if self.header.logo.size != 0 {
            let v = self
                .src
                .read_vec(self.header.logo.offset, self.header.logo.size as usize)?;
            if sha256(&v) != self.header.logo_hash {
                return Err("logo hash mismatch".into());
            }
            return Ok(Some(v));
        }
        match &self.exefs {
            Some(e) if e.file("logo").is_some() => e.read("logo").map(Some),
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
pub(crate) struct NcchParts<'a> {
    pub exheader: Option<Vec<u8>>,
    pub exefs: Option<Vec<u8>>,
    pub romfs: Option<Vec<u8>>,
    pub program_id: u64,
    pub product_code: &'a str,
    pub content_type: u8,
    pub encrypted: bool,
}

/// Assemble a (decrypted) NCCH image for tests.
#[cfg(test)]
pub(crate) fn build_for_tests(p: &NcchParts) -> Vec<u8> {
    let mut out = vec![0u8; 0x200];
    let pad = |v: &mut Vec<u8>| {
        while v.len() % 0x200 != 0 {
            v.push(0);
        }
    };
    let put = |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    if let Some(ex) = &p.exheader {
        out.extend_from_slice(ex);
        let h = sha256(&ex[..EXHEADER_HASHED]);
        out[0x160..0x180].copy_from_slice(&h);
        put(&mut out, 0x180, EXHEADER_HASHED as u32);
    }
    pad(&mut out);
    if let Some(e) = &p.exefs {
        let at = out.len() / 0x200;
        out.extend_from_slice(e);
        pad(&mut out);
        put(&mut out, 0x1A0, at as u32);
        let n = (out.len() / 0x200 - at) as u32;
        put(&mut out, 0x1A4, n);
        put(&mut out, 0x1A8, 1);
        let h = sha256(&e[..0x200]);
        out[0x1C0..0x1E0].copy_from_slice(&h);
    }
    if let Some(r) = &p.romfs {
        let at = out.len() / 0x200;
        out.extend_from_slice(r);
        pad(&mut out);
        put(&mut out, 0x1B0, at as u32);
        let n = (out.len() / 0x200 - at) as u32;
        put(&mut out, 0x1B4, n);
        put(&mut out, 0x1B8, 1);
        let h = sha256(&r[..0x200]);
        out[0x1E0..0x200].copy_from_slice(&h);
    }
    out[0x100..0x104].copy_from_slice(b"NCCH");
    let n = (out.len() / 0x200) as u32;
    put(&mut out, 0x104, n);
    out[0x108..0x110].copy_from_slice(&p.program_id.to_le_bytes());
    out[0x110..0x112].copy_from_slice(b"01");
    out[0x118..0x120].copy_from_slice(&p.program_id.to_le_bytes());
    out[0x150..0x150 + p.product_code.len()].copy_from_slice(p.product_code.as_bytes());
    out[0x188 + 4] = 1;
    out[0x188 + 5] = p.content_type;
    out[0x188 + 7] = if p.encrypted { 0 } else { crypto::NO_CRYPTO };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_fields_and_encryption() {
        let parts = NcchParts {
            exheader: None,
            exefs: None,
            romfs: None,
            program_id: 0x0004_0000_0012_3400,
            product_code: "CTR-P-ABCE",
            content_type: content::DATA | content::MANUAL,
            encrypted: false,
        };
        let raw = build_for_tests(&parts);
        let h = NcchHeader::parse(&raw).unwrap();
        assert_eq!(h.program_id, 0x0004_0000_0012_3400);
        assert_eq!(h.product_code, "CTR-P-ABCE");
        assert_eq!(h.maker_code, "01");
        assert!(!h.is_executable());
        assert_eq!(h.content_type(), content::DATA | content::MANUAL);
        assert!(!h.encrypted());
        assert_eq!(h.platform(), 1);
        let n = Ncch::open(Source::from_vec(raw)).unwrap();
        assert!(n.exheader.is_none() && n.exefs.is_none() && n.romfs.is_none());

        let enc = build_for_tests(&NcchParts {
            encrypted: true,
            ..parts
        });
        let err = Ncch::open(Source::from_vec(enc)).unwrap_err();
        assert!(err.contains("encrypted — decrypt it first"), "{err}");
    }

    #[test]
    fn media_unit_scales_offsets() {
        let mut raw = vec![0u8; 0x200];
        raw[0x100..0x104].copy_from_slice(b"NCCH");
        raw[0x188 + 6] = 1; // 0x400-byte units
        raw[0x1A0..0x1A4].copy_from_slice(&3u32.to_le_bytes());
        raw[0x1A4..0x1A8].copy_from_slice(&2u32.to_le_bytes());
        let h = NcchHeader::parse(&raw).unwrap();
        assert_eq!(h.exefs.offset, 0xC00);
        assert_eq!(h.exefs.size, 0x800);
    }

    #[test]
    fn tampered_exheader_is_rejected() {
        use super::super::exheader::{CodeSetInfo, build_for_tests as exh};
        let c = CodeSetInfo::default();
        let mut raw = build_for_tests(&NcchParts {
            exheader: Some(exh(c, c, c, 0, false)),
            exefs: None,
            romfs: None,
            program_id: 1,
            product_code: "CTR-P-TEST",
            content_type: content::EXECUTABLE,
            encrypted: false,
        });
        assert!(Ncch::open(Source::from_vec(raw.clone())).is_ok());
        raw[0x210] ^= 0xFF;
        assert!(
            Ncch::open(Source::from_vec(raw))
                .unwrap_err()
                .contains("ExHeader hash")
        );
    }
}
