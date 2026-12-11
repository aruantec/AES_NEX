//! 3DS game containers: NCSD card images (.3ds/.cci), bare NCCH
//! (.cxi/.cfa), CIA archives and 3DSX homebrew — decrypted images only.
//!
//! `open` detects the container from its contents, opens the executable
//! content and returns a `Title`: ids, the ExHeader, the code segments
//! ready to map, the SMDH and a lazily read RomFS. Nothing reads a whole
//! image; RomFS/ExeFS data is fetched by offset when asked for.

pub mod blz;
pub mod cia;
pub mod exefs;
pub mod exheader;
pub mod ncch;
pub mod ncsd;
pub mod romfs;
pub mod sha256;
pub mod smdh;
pub mod source;
pub mod threedsx;

use std::path::Path;

pub use cia::CiaHeader;
pub use exefs::ExeFs;
pub use exheader::ExHeader;
pub use ncch::{Ncch, NcchHeader};
pub use ncsd::NcsdHeader;
pub use romfs::{RomDir, RomFile, RomFs};
pub use smdh::Smdh;
pub use source::Source;
pub use threedsx::ThreeDsxHeader;

pub const PAGE: u32 = 0x1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Ncsd,
    Ncch,
    Cia,
    ThreeDsx,
}

/// One code segment, ready to be mapped at `address`.
#[derive(Clone, PartialEq, Eq)]
pub struct Segment {
    pub address: u32,
    /// Size in bytes (what the ExHeader / 3DSX header gives).
    pub size: u32,
    /// Pages reserved for it.
    pub pages: u32,
    /// `size` bytes of content.
    pub data: Vec<u8>,
}

impl std::fmt::Debug for Segment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Segment {{ address: {:#x}, size: {:#x}, pages: {:#x}, {} bytes }}",
            self.address,
            self.size,
            self.pages,
            self.data.len()
        )
    }
}

impl Segment {
    pub fn end(&self) -> u32 {
        self.address + self.pages * PAGE
    }
}

/// The executable image: three segments plus the BSS that follows data.
#[derive(Clone, Debug)]
pub struct CodeImage {
    pub text: Segment,
    pub ro: Segment,
    pub data: Segment,
    /// Zeroed bytes after `data` (for a 3DSX already inside `data`).
    pub bss_size: u32,
    pub entry: u32,
    pub stack_size: u32,
}

/// Another content of the title (NCSD partition or CIA content).
#[derive(Clone, Debug)]
pub struct ContentInfo {
    /// Partition index (NCSD) or content index (CIA).
    pub index: usize,
    pub role: &'static str,
    /// Byte offset/size in the file.
    pub offset: u64,
    pub size: u64,
    /// Its NCCH header, when it is one (readable even when encrypted).
    pub ncch: Option<NcchHeader>,
    /// CIA content stored title-key encrypted.
    pub encrypted: bool,
}

#[derive(Debug)]
pub struct Title {
    pub kind: Kind,
    pub program_id: u64,
    pub product_code: String,
    /// The executable NCCH (none for 3DSX).
    pub ncch: Option<Ncch>,
    pub ncsd: Option<NcsdHeader>,
    pub cia: Option<CiaHeader>,
    pub threedsx: Option<ThreeDsxHeader>,
    /// Every partition / content, the executable included.
    pub contents: Vec<ContentInfo>,
    pub code: Option<CodeImage>,
    pub smdh: Option<Smdh>,
    pub romfs: Option<RomFs>,
    src: Source,
}

/// Open a container file.
pub fn open(path: impl AsRef<Path>) -> Result<Title, String> {
    let path = path.as_ref();
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    open_source(Source::new(f)?)
}

/// Open a container from any byte source.
pub fn open_source(src: Source) -> Result<Title, String> {
    let head = src.read_vec(0, 0x200.min(src.len() as usize))?;
    if head.len() >= 0x200 && &head[0x100..0x104] == b"NCSD" {
        open_ncsd(src, &head)
    } else if head.len() >= 0x200 && &head[0x100..0x104] == b"NCCH" {
        let ncch = Ncch::open(src.clone())?;
        let info = ContentInfo {
            index: 0,
            role: role_of(&ncch.header),
            offset: 0,
            size: src.len(),
            ncch: Some(ncch.header.clone()),
            encrypted: false,
        };
        from_ncch(Kind::Ncch, src, ncch, vec![info])
    } else if head.len() >= 4 && &head[0..4] == b"3DSX" {
        open_threedsx(src)
    } else if CiaHeader::looks_like(&head) {
        open_cia(src)
    } else {
        Err("unknown container (not NCSD, NCCH, CIA or 3DSX)".into())
    }
}

fn role_of(h: &NcchHeader) -> &'static str {
    let t = h.content_type();
    if t & ncch::content::EXECUTABLE != 0 {
        "executable"
    } else if t & ncch::content::MANUAL != 0 {
        "manual"
    } else if t & ncch::content::CHILD != 0 {
        "download play"
    } else if t & ncch::content::SYSTEM_UPDATE != 0 {
        "update"
    } else {
        "data"
    }
}

fn peek_ncch(src: &Source, offset: u64) -> Option<NcchHeader> {
    let b = src.read_vec(offset, 0x200).ok()?;
    NcchHeader::parse(&b).ok()
}

fn open_ncsd(src: Source, head: &[u8]) -> Result<Title, String> {
    let ncsd = NcsdHeader::parse(head)?;
    let contents = ncsd
        .partitions
        .iter()
        .map(|p| ContentInfo {
            index: p.index,
            role: p.role(),
            offset: p.offset,
            size: p.size,
            ncch: peek_ncch(&src, p.offset),
            encrypted: false,
        })
        .collect();
    let ncch = Ncch::open(ncsd.window(&src, 0)?)?;
    let mut t = from_ncch(Kind::Ncsd, src, ncch, contents)?;
    t.ncsd = Some(ncsd);
    Ok(t)
}

fn open_cia(src: Source) -> Result<Title, String> {
    let cia = CiaHeader::parse(&src)?;
    let contents = cia
        .contents
        .iter()
        .map(|c| {
            let h = if c.encrypted() {
                None
            } else {
                peek_ncch(&src, c.offset)
            };
            ContentInfo {
                index: c.index as usize,
                role: h.as_ref().map_or("content", role_of),
                offset: c.offset,
                size: c.size,
                ncch: h,
                encrypted: c.encrypted(),
            }
        })
        .collect();
    let main = cia.main_content().ok_or("CIA has no contents")?;
    if main.encrypted() {
        return Err("CIA content is encrypted — decrypt it first".into());
    }
    let ncch = Ncch::open(src.slice(main.offset, main.size)?)?;
    let mut t = from_ncch(Kind::Cia, src, ncch, contents)?;
    if t.smdh.is_none() {
        t.smdh = cia.meta_icon.as_deref().map(Smdh::parse).transpose()?;
    }
    if t.program_id == 0 {
        t.program_id = cia.title_id;
    }
    t.cia = Some(cia);
    Ok(t)
}

fn open_threedsx(src: Source) -> Result<Title, String> {
    let x = threedsx::ThreeDsx::load(&src)?;
    let h = x.header.clone();
    let [(ta, td), (ra, rd), (da, dd)] = x.segments;
    let seg = |address, data: Vec<u8>, size: u32| Segment {
        address,
        size,
        pages: size.div_ceil(PAGE),
        data,
    };
    let code = CodeImage {
        text: seg(ta, td, h.code_size),
        ro: seg(ra, rd, h.rodata_size),
        data: seg(da, dd, h.data_size),
        bss_size: h.bss_size,
        entry: x.entry,
        stack_size: 0,
    };
    let smdh = x.smdh.as_deref().map(Smdh::parse).transpose()?;
    let romfs = match h.romfs_offset {
        Some(off) => Some(RomFs::open(
            src.slice(off as u64, src.len().saturating_sub(off as u64))?,
        )?),
        None => None,
    };
    Ok(Title {
        kind: Kind::ThreeDsx,
        program_id: 0,
        product_code: String::new(),
        ncch: None,
        ncsd: None,
        cia: None,
        threedsx: Some(h),
        contents: Vec::new(),
        code: Some(code),
        smdh,
        romfs,
        src,
    })
}

/// Split a decompressed `.code` into its segments.
pub fn code_image(ex: &ExHeader, code: &[u8]) -> Result<CodeImage, String> {
    let sci = &ex.sci;
    let mut at = 0usize;
    let mut take = |c: &exheader::CodeSetInfo, name: &str| -> Result<Segment, String> {
        let end = at + c.size as usize;
        if end > code.len() {
            return Err(format!(
                ".code too short for the {name} segment ({end:#x} > {:#x})",
                code.len()
            ));
        }
        let s = Segment {
            address: c.address,
            size: c.size,
            pages: c.pages,
            data: code[at..end].to_vec(),
        };
        at = (c.size as usize).div_ceil(PAGE as usize) * PAGE as usize + at;
        Ok(s)
    };
    let text = take(&sci.text, "text")?;
    let ro = take(&sci.ro, "ro")?;
    let data = take(&sci.data, "data")?;
    Ok(CodeImage {
        entry: text.address,
        text,
        ro,
        data,
        bss_size: sci.bss_size,
        stack_size: sci.stack_size,
    })
}

fn from_ncch(
    kind: Kind,
    src: Source,
    ncch: Ncch,
    contents: Vec<ContentInfo>,
) -> Result<Title, String> {
    let mut code = None;
    let mut smdh = None;
    if let Some(exefs) = &ncch.exefs {
        if let (Some(ex), Some(_)) = (&ncch.exheader, exefs.file(".code")) {
            let raw = exefs.read(".code")?;
            let bin = if ex.sci.code_compressed() {
                blz::decompress(&raw)?
            } else {
                raw
            };
            code = Some(code_image(ex, &bin)?);
        }
        if exefs.file("icon").is_some() {
            smdh = Smdh::parse(&exefs.read("icon")?).ok();
        }
    }
    Ok(Title {
        kind,
        program_id: ncch.header.program_id,
        product_code: ncch.header.product_code.clone(),
        romfs: ncch.romfs.clone(),
        ncch: Some(ncch),
        ncsd: None,
        cia: None,
        threedsx: None,
        contents,
        code,
        smdh,
        src,
    })
}

impl Title {
    pub fn exheader(&self) -> Option<&ExHeader> {
        self.ncch.as_ref()?.exheader.as_ref()
    }

    pub fn exefs(&self) -> Option<&ExeFs> {
        self.ncch.as_ref()?.exefs.as_ref()
    }

    /// Short title in `lang` (see `smdh::LANGUAGES`), from the SMDH, else
    /// the ExHeader's application title.
    pub fn name(&self, lang: usize) -> String {
        if let Some(s) = &self.smdh {
            let t = s.title(lang);
            if !t.short.is_empty() {
                return t.short.clone();
            }
        }
        self.exheader()
            .map(|e| e.sci.title.clone())
            .unwrap_or_default()
    }

    /// The 48x48 RGBA icon, when the title has an SMDH.
    pub fn icon_rgba(&self) -> Option<Vec<u8>> {
        self.smdh.as_ref().map(|s| s.large_icon_rgba())
    }

    /// Open another NCSD partition / CIA content as an NCCH (manual,
    /// download-play child, update data ...).
    pub fn open_content(&self, index: usize) -> Result<Ncch, String> {
        let c = self
            .contents
            .iter()
            .find(|c| c.index == index)
            .ok_or_else(|| format!("no content {index}"))?;
        if c.encrypted {
            return Err("content is encrypted — decrypt it first".into());
        }
        Ncch::open(self.src.slice(c.offset, c.size)?)
    }

    /// The whole file.
    pub fn source(&self) -> &Source {
        &self.src
    }
}

#[cfg(test)]
mod tests {
    use super::exheader::CodeSetInfo;
    use super::ncch::{NcchParts, content};
    use super::*;

    fn code_bytes() -> (Vec<u8>, [CodeSetInfo; 3]) {
        let text_size = 0x1234;
        let ro_size = 0x0800;
        let data_size = 0x0400;
        let mut bin = Vec::new();
        for i in 0..text_size / 4 {
            bin.extend_from_slice(&(0xE3A0_0000u32 | (i % 97)).to_le_bytes());
        }
        bin.resize(0x2000, 0);
        bin.extend((0..ro_size).map(|i| (i % 7) as u8 + b'a'));
        bin.resize(0x3000, 0);
        bin.extend((0..data_size).map(|i| (i % 3) as u8));
        let infos = [
            CodeSetInfo {
                address: 0x0010_0000,
                pages: 2,
                size: text_size,
            },
            CodeSetInfo {
                address: 0x0010_2000,
                pages: 1,
                size: ro_size,
            },
            CodeSetInfo {
                address: 0x0010_3000,
                pages: 1,
                size: data_size,
            },
        ];
        (bin, infos)
    }

    fn sample_cxi(compressed: bool) -> (Vec<u8>, Vec<u8>) {
        let (bin, [t, r, d]) = code_bytes();
        let code = if compressed {
            blz::compress(&bin)
        } else {
            bin.clone()
        };
        let icon = smdh::build_for_tests("Sample", "Sample Game", "Studio", &|x, y| {
            ((x + y) as u16) << 5
        });
        let exefs =
            exefs::build_for_tests(&[(".code", &code), ("icon", &icon), ("banner", b"CBMD")]);
        let romfs = romfs::build::ivfc(&romfs::build::level3(
            &[("a/b.txt", b"bee"), ("top.bin", b"top")],
            3,
        ));
        let cxi = ncch::build_for_tests(&NcchParts {
            exheader: Some(exheader::build_for_tests(t, r, d, 0x5000, compressed)),
            exefs: Some(exefs),
            romfs: Some(romfs),
            program_id: 0x0004_0000_0003_3500,
            product_code: "CTR-P-AQEE",
            content_type: content::EXECUTABLE,
            encrypted: false,
        });
        (cxi, bin)
    }

    fn check_title(t: &Title, bin: &[u8]) {
        assert_eq!(t.program_id, 0x0004_0000_0003_3500);
        assert_eq!(t.product_code, "CTR-P-AQEE");
        assert_eq!(t.name(smdh::LANG_ENGLISH), "Sample");
        let c = t.code.as_ref().unwrap();
        assert_eq!(c.text.address, 0x0010_0000);
        assert_eq!(c.text.data, &bin[..0x1234]);
        assert_eq!(c.ro.data, &bin[0x2000..0x2800]);
        assert_eq!(c.data.data, &bin[0x3000..0x3400]);
        assert_eq!(c.bss_size, 0x5000);
        assert_eq!(c.entry, 0x0010_0000);
        assert_eq!(t.exheader().unwrap().services().len(), 4);
        assert!(t.exefs().unwrap().verify().unwrap().is_empty());
        let fs = t.romfs.as_ref().unwrap();
        assert_eq!(
            fs.read_all(&fs.file("a/b.txt").unwrap().unwrap()).unwrap(),
            b"bee"
        );
        assert_eq!(t.icon_rgba().unwrap().len(), 48 * 48 * 4);
    }

    #[test]
    fn opens_bare_ncch() {
        for compressed in [false, true] {
            let (cxi, bin) = sample_cxi(compressed);
            let t = open_source(Source::from_vec(cxi)).unwrap();
            assert_eq!(t.kind, Kind::Ncch);
            check_title(&t, &bin);
        }
    }

    #[test]
    fn opens_ncsd_with_partitions() {
        let (cxi, bin) = sample_cxi(true);
        let manual = ncch::build_for_tests(&NcchParts {
            exheader: None,
            exefs: None,
            romfs: Some(romfs::build::ivfc(&romfs::build::level3(
                &[("Manual.bcma", b"manual")],
                1,
            ))),
            program_id: 0x0004_0000_0003_3500,
            product_code: "CTR-P-AQEE",
            content_type: content::DATA | content::MANUAL,
            encrypted: false,
        });
        let img = ncsd::build_for_tests(&[(0, cxi), (1, manual)]);
        let t = open_source(Source::from_vec(img)).unwrap();
        assert_eq!(t.kind, Kind::Ncsd);
        check_title(&t, &bin);
        assert_eq!(t.contents.len(), 2);
        assert_eq!(t.contents[1].role, "manual");
        let m = t.open_content(1).unwrap();
        let fs = m.romfs.unwrap();
        assert_eq!(
            fs.read_all(&fs.file("Manual.bcma").unwrap().unwrap())
                .unwrap(),
            b"manual"
        );
    }

    #[test]
    fn opens_cia() {
        let (cxi, bin) = sample_cxi(true);
        let img = cia::build_for_tests(0x0004_0000_0003_3500, &[(0, cxi.clone(), false)], None);
        let t = open_source(Source::from_vec(img)).unwrap();
        assert_eq!(t.kind, Kind::Cia);
        check_title(&t, &bin);
        assert_eq!(t.cia.as_ref().unwrap().title_id, 0x0004_0000_0003_3500);

        let enc = cia::build_for_tests(1, &[(0, cxi, true)], None);
        let e = open_source(Source::from_vec(enc)).unwrap_err();
        assert!(e.contains("encrypted — decrypt it first"), "{e}");
    }

    #[test]
    fn opens_threedsx() {
        let icon = smdh::build_for_tests("Hb", "Homebrew", "Me", &|_, _| 0xFFFF);
        let romfs = romfs::build::level3(&[("hello.txt", b"hi")], 2);
        let code = 0x1000u32.to_le_bytes();
        let raw = threedsx::build_for_tests(
            [(&code, &[0], &[]), (b"ro", &[], &[]), (&[], &[], &[])],
            0x100,
            Some(&icon),
            Some(&romfs),
        );
        let t = open_source(Source::from_vec(raw)).unwrap();
        assert_eq!(t.kind, Kind::ThreeDsx);
        let c = t.code.as_ref().unwrap();
        assert_eq!(c.entry, 0x0010_0000);
        assert_eq!(c.text.data, 0x0010_1000u32.to_le_bytes());
        assert_eq!(c.data.data.len(), 0x100);
        assert_eq!(t.name(1), "Hb");
        let fs = t.romfs.as_ref().unwrap();
        assert_eq!(
            fs.read_all(&fs.file("hello.txt").unwrap().unwrap())
                .unwrap(),
            b"hi"
        );
    }

    #[test]
    fn unknown_and_encrypted_inputs() {
        assert!(
            open_source(Source::from_vec(vec![0; 0x400]))
                .unwrap_err()
                .contains("unknown container")
        );
        let (cxi, _) = sample_cxi(false);
        let mut enc = cxi;
        enc[0x188 + 7] = 0; // NoCrypto cleared
        let img = ncsd::build_for_tests(&[(0, enc)]);
        let e = open_source(Source::from_vec(img)).unwrap_err();
        assert!(e.contains("encrypted — decrypt it first"), "{e}");
    }

    #[test]
    fn code_shorter_than_exheader_says_is_an_error() {
        let (bin, [t, r, d]) = code_bytes();
        let ex = ExHeader::parse(&exheader::build_for_tests(t, r, d, 0, false)).unwrap();
        assert!(code_image(&ex, &bin[..0x3100]).is_err());
        assert!(code_image(&ex, &bin).is_ok());
    }
}
