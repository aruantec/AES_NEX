//! The loader over the local decrypted 3DS games (skipped when absent;
//! `N3DS_GAMES` overrides the folder).

use aruannex::n3ds::loader::{self, Kind, blz, smdh};
use std::path::PathBuf;

fn games() -> Option<PathBuf> {
    let p = std::env::var_os("N3DS_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\3DS"));
    p.is_dir().then_some(p)
}

fn images(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("3ds") || e.eq_ignore_ascii_case("cci"))
        })
        .collect();
    v.sort();
    v
}

#[test]
fn n3ds_loader_opens_local_games() {
    let Some(dir) = games() else {
        eprintln!("no 3DS games folder, skipped");
        return;
    };
    let list = images(&dir);
    if list.is_empty() {
        eprintln!("no .3ds/.cci images, skipped");
        return;
    }
    println!(
        "{:<44} {:<11} {:<40} {:>9} {:>7}",
        "game", "product", "title", "code", "romfs"
    );
    for path in list {
        let name = path
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .chars()
            .take(43)
            .collect::<String>();
        let t = loader::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(t.kind, Kind::Ncsd);
        assert!(
            t.product_code.starts_with("CTR-"),
            "{name}: product code {}",
            t.product_code
        );
        assert_ne!(t.program_id, 0);

        // SMDH title + icon
        let s = t.smdh.as_ref().unwrap_or_else(|| panic!("{name}: no SMDH"));
        let title = s.title(smdh::LANG_ENGLISH).short.clone();
        assert!(!title.is_empty(), "{name}: empty title");
        let icon = t.icon_rgba().unwrap();
        assert_eq!(icon.len(), 48 * 48 * 4);
        assert!(
            icon.chunks_exact(4).any(|p| p[..3] != icon[..3]),
            "{name}: flat icon"
        );

        // ExeFS: every hash verifies
        let exefs = t.exefs().unwrap();
        assert!(exefs.file(".code").is_some());
        let bad = exefs.verify().unwrap();
        assert!(bad.is_empty(), "{name}: ExeFS hash mismatch in {bad:?}");

        // .code decompresses to exactly what the code set info lays out:
        // text and ro padded to their pages, then data.
        let ex = t.exheader().unwrap();
        let sci = &ex.sci;
        let raw = exefs.read(".code").unwrap();
        let bin = if sci.code_compressed() {
            blz::decompress(&raw).unwrap()
        } else {
            raw
        };
        let laid_out = (sci.text.pages + sci.ro.pages) as usize * 0x1000 + sci.data.size as usize;
        assert!(
            bin.len() == laid_out || bin.len() == laid_out.div_ceil(0x1000) * 0x1000,
            "{name}: .code {:#x} bytes, code set info lays out {laid_out:#x} (text {:x?} ro {:x?} data {:x?})",
            bin.len(),
            sci.text,
            sci.ro,
            sci.data
        );
        let c = t.code.as_ref().unwrap();
        assert_eq!(c.text.data.len(), sci.text.size as usize);
        assert_eq!(c.ro.data.len(), sci.ro.size as usize);
        assert_eq!(c.data.data.len(), sci.data.size as usize);
        assert_eq!(c.text.address, 0x0010_0000, "{name}");
        assert!(c.ro.address >= c.text.end() && c.data.address >= c.ro.end());
        // A correct decode is ARM code: many words use the "always"
        // condition and the entry point starts with a BL.
        let words: Vec<u32> = c
            .text
            .data
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        let always = words.iter().filter(|&&w| w >> 28 == 0xE).count();
        // (Thumb-heavy games still reach ~47%; a wrong decode stays near
        // 20% and loses the start-up branch.)
        assert!(
            always * 10 > words.len() * 4,
            "{name}: text doesn't look like ARM code ({always}/{})",
            words.len()
        );
        assert_eq!(
            words[0] >> 24,
            0xEB,
            "{name}: entry is not a BL ({:08x})",
            words[0]
        );

        // ExHeader / access control sanity
        assert_eq!(ex.program_id(), t.program_id, "{name}");
        assert!(
            ex.services().iter().any(|s| s == "fs:USER"),
            "{name}: services {:?}",
            ex.services()
        );
        let k = &ex.aci.kernel;
        assert!(
            k.svc_allowed(0x01) && k.svc_allowed(0x3C),
            "{name}: svc mask"
        );
        assert_eq!(
            k.flags.map(|f| f.memory_type()),
            Some(1),
            "{name}: memory type"
        );

        // RomFS: list the root, resolve every walked file through the hash
        // buckets, read one file.
        let fs = t
            .romfs
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: no RomFS"));
        let (dirs, files) = fs.list(loader::RomFs::ROOT).unwrap();
        assert!(
            !dirs.is_empty() || !files.is_empty(),
            "{name}: empty RomFS root"
        );
        let mut all = Vec::new();
        fs.walk(|p, f| all.push((p.to_string(), f.clone())))
            .unwrap();
        for (p, f) in &all {
            let found = fs
                .file(p)
                .unwrap()
                .unwrap_or_else(|| panic!("{name}: {p} not found through the hash buckets"));
            assert_eq!(&found, f);
        }
        let (p, f) = all
            .iter()
            .find(|(_, f)| f.size >= 4)
            .expect("a non-empty RomFS file");
        let mut head = [0u8; 4];
        assert_eq!(fs.read(f, 0, &mut head).unwrap(), 4, "{name}: {p}");
        if f.size >= 0x100 {
            let mut tail = [0u8; 16];
            assert_eq!(fs.read(f, f.size - 8, &mut tail).unwrap(), 8);
        }

        println!(
            "{name:<44} {:<11} {:<40} {:>9} {:>7}",
            t.product_code,
            title.chars().take(40).collect::<String>(),
            bin.len(),
            all.len()
        );
        for c in &t.contents {
            let h = c.ncch.as_ref();
            println!(
                "    partition {} {:<16} {:>11} bytes  {}{}",
                c.index,
                c.role,
                c.size,
                h.map_or("", |h| h.product_code.as_str()),
                if h.is_some_and(|h| h.encrypted()) {
                    "  (encrypted)"
                } else {
                    ""
                }
            );
            // every decrypted partition opens (manual, child, update data)
            if h.is_some_and(|h| !h.encrypted()) && c.index != 0 {
                let n = t
                    .open_content(c.index)
                    .unwrap_or_else(|e| panic!("{name}: partition {}: {e}", c.index));
                if let Some(fs) = &n.romfs {
                    fs.list(loader::RomFs::ROOT).unwrap();
                }
            }
        }
        // the logo region (or ExeFS logo) is present and its hash holds
        let logo = t.ncch.as_ref().unwrap().logo().unwrap();
        assert!(logo.is_some_and(|l| !l.is_empty()), "{name}: no logo");
    }
}
