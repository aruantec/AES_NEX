//! "fs:USER" — archives, files and directories (3dbrew "Filesystem
//! services").
//!
//! - SelfNCCH (0x3): the title's RomFS (level 3, what the application's
//!   RomFS reader sees) through the loader's lazy source.
//! - SaveData (0x4), ExtSaveData (0x6/0x7), SystemSaveData (0x8), SDMC
//!   (0x9/0xA): plain directories on the host under the configurable save
//!   root:
//!   `<root>/<program id>/save/`, `<root>/extdata/<id>/`,
//!   `<root>/sharedext/<id>/`, `<root>/sysdata/<id>/`, `<root>/sdmc/`.
//!
//! File and directory handles are sessions to this service whose `sub`
//! value names the open file / directory.

use super::{Ctx, Service, read_path};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::object::{read_str, write_str};
use crate::n3ds::kernel::state::Kernel;
use crate::n3ds::loader::Source;
use aruan_snap::{Reader, Writer};
use std::any::Any;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Result codes (level / summary / module FS / description).
pub mod err {
    pub const NOT_FOUND: u32 = 0xC880_4478;
    pub const PATH_NOT_FOUND: u32 = 0xC880_4470;
    pub const ALREADY_EXISTS: u32 = 0xC820_44BE;
    pub const NOT_FORMATTED: u32 = 0xC8A0_4554;
    pub const INVALID_PATH: u32 = 0xE0E0_46BE;
    pub const UNSUPPORTED: u32 = 0xE0C0_46F8;
    pub const INVALID_HANDLE: u32 = 0xE0E0_47F7;
    pub const ARCHIVE_NOT_FOUND: u32 = 0xC880_4464;
}

pub mod archive {
    pub const SELF_NCCH: u32 = 0x3;
    pub const SAVE_DATA: u32 = 0x4;
    pub const EXT_SAVE_DATA: u32 = 0x6;
    pub const SHARED_EXT_SAVE_DATA: u32 = 0x7;
    pub const SYSTEM_SAVE_DATA: u32 = 0x8;
    pub const SDMC: u32 = 0x9;
    pub const SDMC_WRITE_ONLY: u32 = 0xA;
    pub const SAVE_DATA_CHECK: u32 = 0x5678_90B2;
    pub const GAMECARD_SAVE_CHECK: u32 = 0x5678_90B1;
    pub const TITLE_ACCESS: u32 = 0x2345_678A;
}

enum Archive {
    RomFs,
    Host(PathBuf),
    /// Title content we generate ourselves (shared data archives): the
    /// title id and its RomFS level-3 image.
    Image(u64, Source),
}

/// Where an open file came from (a savestate reopens it from there).
#[derive(Clone)]
enum Origin {
    RomFs,
    ExeFs(String),
    Title(u64),
    /// Host file and whether it was opened for writing.
    Host(PathBuf, bool),
}

enum FileData {
    Rom(Source),
    Host(std::fs::File),
}

struct OpenFile {
    data: FileData,
    path: String,
    origin: Origin,
}

struct OpenDir {
    entries: Vec<(String, bool, u64)>,
    pos: usize,
}

#[derive(Default)]
pub struct Fs {
    archives: HashMap<u64, Archive>,
    next_archive: u64,
    files: HashMap<u32, OpenFile>,
    dirs: HashMap<u32, OpenDir>,
    next_sub: u32,
    pub bytes_read: u64,
    pub files_opened: Vec<String>,
}

/// A host path in a savestate: relative to the save root when it lies
/// inside it (the state then follows the root), else absolute.
fn write_host_path(w: &mut Writer, root: &Path, p: &Path) {
    match p.strip_prefix(root) {
        Ok(rel) => {
            w.bool(true);
            let parts: Vec<String> = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            write_str(w, &parts.join("/"));
        }
        Err(_) => {
            w.bool(false);
            write_str(w, &p.to_string_lossy());
        }
    }
}

fn read_host_path(r: &mut Reader, root: &Path) -> aruan_snap::Result<PathBuf> {
    let rel = r.bool()?;
    let s = read_str(r)?;
    if !rel {
        return Ok(PathBuf::from(s));
    }
    host_path(root, &s).ok_or_else(|| "savestate: bad save data path".into())
}

/// Join a guest path under `root`, refusing `..`.
fn host_path(root: &Path, p: &str) -> Option<PathBuf> {
    let mut out = root.to_path_buf();
    for c in p.split(['/', '\\']).filter(|c| !c.is_empty() && *c != ".") {
        if c == ".." || c.contains(':') {
            return None;
        }
        out.push(c);
    }
    Some(out)
}

fn binary_words(k: &crate::n3ds::kernel::state::Kernel, addr: u32, size: u32) -> Vec<u32> {
    k.mem
        .read_vec(addr, size.min(0x100) as usize)
        .unwrap_or_default()
        .chunks(4)
        .map(|c| {
            let mut b = [0; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        })
        .collect()
}

impl Fs {
    fn save_root(ctx: &Ctx) -> PathBuf {
        ctx.k.info.save_root.clone()
    }

    fn save_dir(ctx: &Ctx) -> PathBuf {
        Self::save_root(ctx).join(format!("{:016X}", ctx.k.info.program_id))
    }

    /// Host directory of an archive, None for RomFS. `create` makes it.
    fn archive_dir(ctx: &mut Ctx, id: u32, path: &[u32]) -> Result<Option<PathBuf>, u32> {
        let w = |i: usize| path.get(i).copied().unwrap_or(0);
        let root = Self::save_root(ctx);
        let dir = match id {
            archive::SELF_NCCH => return Ok(None),
            archive::SAVE_DATA | archive::SAVE_DATA_CHECK | archive::GAMECARD_SAVE_CHECK => {
                let d = Self::save_dir(ctx);
                if !d.join("format.bin").exists() {
                    return Err(err::NOT_FORMATTED);
                }
                d.join("save")
            }
            archive::EXT_SAVE_DATA => {
                let d = root
                    .join("extdata")
                    .join(format!("{:08X}{:08X}", w(2), w(1)));
                if !d.exists() {
                    return Err(err::NOT_FOUND);
                }
                d
            }
            // Shared extdata is created by the system (always present).
            archive::SHARED_EXT_SAVE_DATA => {
                root.join("sharedext")
                    .join(format!("{:08X}{:08X}", w(2), w(1)))
            }
            archive::SYSTEM_SAVE_DATA => root.join("sysdata").join(format!("{:08X}", w(1))),
            archive::SDMC | archive::SDMC_WRITE_ONLY => root.join("sdmc"),
            archive::TITLE_ACCESS => {
                // System data titles belong to the console's firmware; none
                // is shipped. `resolve` serves the ones we generate.
                let tid = w(0) as u64 | (w(1) as u64) << 32;
                ctx.k.trace.note(match super::sysdata::optional_title(tid) {
                    Some(what) => format!(
                        "fs: title content {tid:016X} ({what}) absent; NOT_FOUND returned (games carry on without it)"
                    ),
                    None => format!(
                        "BLOCKER: fs: title content {tid:016X} (system data archive) requested; not available"
                    ),
                });
                return Err(err::NOT_FOUND);
            }
            _ => return Err(err::UNSUPPORTED),
        };
        std::fs::create_dir_all(&dir).map_err(|_| err::UNSUPPORTED)?;
        Ok(Some(dir))
    }

    /// The archive `id` with binary path `words`.
    fn resolve(ctx: &mut Ctx, id: u32, words: &[u32]) -> Result<Archive, u32> {
        if id == archive::TITLE_ACCESS {
            let tid = words.first().copied().unwrap_or(0) as u64
                | (words.get(1).copied().unwrap_or(0) as u64) << 32;
            if let Some(img) = super::sysdata::title_romfs(tid) {
                ctx.k.trace.note(format!(
                    "fs: title content {tid:016X} served from generated data"
                ));
                return Ok(Archive::Image(tid, Source::from_vec(img)));
            }
        }
        match Self::archive_dir(ctx, id, words)? {
            None if ctx.k.info.romfs.is_none() => Err(err::NOT_FOUND),
            None => Ok(Archive::RomFs),
            Some(d) => Ok(Archive::Host(d)),
        }
    }

    fn open_archive(
        &mut self,
        ctx: &mut Ctx,
        id: u32,
        ptype: u32,
        paddr: u32,
        psize: u32,
    ) -> Result<u64, u32> {
        let words = if ptype == 2 {
            binary_words(ctx.k, paddr, psize)
        } else {
            Vec::new()
        };
        let a = match Self::resolve(ctx, id, &words) {
            Ok(a) => a,
            Err(e) => {
                ctx.k
                    .trace
                    .note(format!("fs: OpenArchive {id:#x} -> {e:08X}"));
                return Err(e);
            }
        };
        self.next_archive += 1;
        let h = 0x1_0000_0000 | self.next_archive;
        self.archives.insert(h, a);
        Ok(h)
    }

    fn new_file(&mut self, ctx: &mut Ctx, f: OpenFile) -> u32 {
        self.next_sub += 1;
        let sub = self.next_sub;
        self.files_opened.push(f.path.clone());
        if self.files_opened.len() > 4096 {
            self.files_opened.remove(0);
        }
        self.files.insert(sub, f);
        ctx.new_session(sub)
    }

    /// Open `path` in archive `h`.
    fn open_file(
        &mut self,
        ctx: &mut Ctx,
        a: &Archive,
        ptype: u32,
        paddr: u32,
        psize: u32,
        flags: u32,
    ) -> Result<u32, u32> {
        match a {
            Archive::RomFs => {
                // Binary path: word 0 = 0 for the RomFS.
                // Binary path: word 0 = 0 RomFS, 2 = ExeFS file (8-byte
                // name in words 1-2).
                let words = binary_words(ctx.k, paddr, psize);
                let (src, path, origin) = match words.first().copied().unwrap_or(0) {
                    0 => (
                        ctx.k.info.romfs.clone().ok_or(err::NOT_FOUND)?,
                        "romfs:".to_string(),
                        Origin::RomFs,
                    ),
                    2 => {
                        let name: Vec<u8> = words[1..words.len().min(3)]
                            .iter()
                            .flat_map(|w| w.to_le_bytes())
                            .take_while(|&b| b != 0)
                            .collect();
                        let name = String::from_utf8_lossy(&name).into_owned();
                        let exefs = ctx.k.info.exefs.as_ref().ok_or(err::NOT_FOUND)?;
                        if exefs.file(&name).is_none() {
                            ctx.k
                                .trace
                                .note(format!("fs: ExeFS file {name} not present"));
                            return Err(err::NOT_FOUND);
                        }
                        let data = exefs.read(&name).map_err(|_| err::NOT_FOUND)?;
                        (
                            Source::from_vec(data),
                            format!("exefs:/{name}"),
                            Origin::ExeFs(name),
                        )
                    }
                    _ => {
                        ctx.k
                            .trace
                            .note(format!("fs: SelfNCCH file path {words:08X?} not supported"));
                        return Err(err::NOT_FOUND);
                    }
                };
                Ok(self.new_file(
                    ctx,
                    OpenFile {
                        data: FileData::Rom(src),
                        path,
                        origin,
                    },
                ))
            }
            Archive::Image(tid, src) => {
                // Title access file path: access type 0 (high-level NCCH
                // content), NCCH access type 0 (RomFS).
                let words = binary_words(ctx.k, paddr, psize);
                if words.first().copied().unwrap_or(0) != 0
                    || words.get(1).copied().unwrap_or(0) != 0
                {
                    ctx.k.trace.note(format!(
                        "fs: title content file path {words:08X?} not supported"
                    ));
                    return Err(err::NOT_FOUND);
                }
                Ok(self.new_file(
                    ctx,
                    OpenFile {
                        data: FileData::Rom(src.clone()),
                        path: "title:romfs".to_string(),
                        origin: Origin::Title(*tid),
                    },
                ))
            }
            Archive::Host(root) => {
                let p = read_path(ctx.k, ptype, paddr, psize).ok_or(err::INVALID_PATH)?;
                let hp = host_path(root, &p).ok_or(err::INVALID_PATH)?;
                if hp.is_dir() {
                    return Err(err::NOT_FOUND);
                }
                let exists = hp.exists();
                if !exists && flags & 4 == 0 {
                    ctx.k.trace.note(format!("fs: file not found: {p}"));
                    return Err(err::NOT_FOUND);
                }
                if !exists && !hp.parent().is_some_and(|d| d.is_dir()) {
                    return Err(err::PATH_NOT_FOUND);
                }
                let writable = flags & 6 != 0;
                let f = std::fs::OpenOptions::new()
                    .read(true)
                    .write(writable)
                    .create(flags & 4 != 0)
                    .truncate(false)
                    .open(&hp)
                    .map_err(|_| err::NOT_FOUND)?;
                Ok(self.new_file(
                    ctx,
                    OpenFile {
                        data: FileData::Host(f),
                        path: p,
                        origin: Origin::Host(hp, writable),
                    },
                ))
            }
        }
    }

    fn host_archive(&self, h: u64) -> Result<PathBuf, u32> {
        match self.archives.get(&h) {
            Some(Archive::Host(p)) => Ok(p.clone()),
            Some(Archive::RomFs | Archive::Image(..)) => Err(err::UNSUPPORTED),
            None => Err(err::INVALID_HANDLE),
        }
    }

    fn file_cmd(&mut self, ctx: &mut Ctx, req: &Request, sub: u32) -> Option<Reply> {
        let mut r = Reply::ok(req);
        let Some(f) = self.files.get_mut(&sub) else {
            return Some(Reply::new(req, err::INVALID_HANDLE));
        };
        match req.command() {
            // Read
            0x0802 => {
                let (off, size) = (req.p64(0), req.p(2));
                let (addr, _) = req.mapped_buf(0).unwrap_or((0, 0));
                let mut buf = vec![0u8; size as usize];
                let n = match &mut f.data {
                    FileData::Rom(s) => s.read_at(off, &mut buf).unwrap_or(0),
                    FileData::Host(h) => {
                        let _ = h.seek(SeekFrom::Start(off));
                        let mut n = 0;
                        while n < buf.len() {
                            match h.read(&mut buf[n..]) {
                                Ok(0) | Err(_) => break,
                                Ok(k) => n += k,
                            }
                        }
                        n
                    }
                };
                ctx.k.mem.write_bytes(addr, &buf[..n]);
                self.bytes_read += n as u64;
                if ctx.k.trace.verbose {
                    let p = f.path.clone();
                    ctx.k.trace.note(format!(
                        "fs: read {p} @{off:#x} {size:#x} -> {n:#x} to {addr:#010x}"
                    ));
                }
                r.push(n as u32);
            }
            // Write
            0x0803 => {
                let (off, size) = (req.p64(0), req.p(2));
                let (addr, _) = req.mapped_buf(0).unwrap_or((0, 0));
                let data = ctx.k.mem.read_vec(addr, size as usize).unwrap_or_default();
                match &mut f.data {
                    FileData::Host(h) => {
                        let ok = h.seek(SeekFrom::Start(off)).is_ok() && h.write_all(&data).is_ok();
                        if !ok {
                            return Some(Reply::new(req, err::UNSUPPORTED));
                        }
                        r.push(data.len() as u32);
                    }
                    FileData::Rom(_) => return Some(Reply::new(req, err::UNSUPPORTED)),
                }
            }
            // GetSize
            0x0804 => {
                let n = match &f.data {
                    FileData::Rom(s) => s.len(),
                    FileData::Host(h) => h.metadata().map(|m| m.len()).unwrap_or(0),
                };
                r.push64(n);
            }
            // SetSize
            0x0805 => {
                if let FileData::Host(h) = &f.data {
                    let _ = h.set_len(req.p64(0));
                }
            }
            // GetAttributes / SetAttributes
            0x0806 => {
                r.push(0);
            }
            0x0807 => {}
            // Close
            0x0808 => {
                self.files.remove(&sub);
            }
            // Flush
            0x0809 => {
                if let FileData::Host(h) = &mut f.data {
                    let _ = h.flush();
                }
            }
            // SetPriority / GetPriority
            0x080A => {}
            0x080B => {
                r.push(0);
            }
            // OpenLinkFile: another session to the same file.
            0x080C => {
                let data = match &f.data {
                    FileData::Rom(s) => FileData::Rom(s.clone()),
                    FileData::Host(h) => match h.try_clone() {
                        Ok(c) => FileData::Host(c),
                        Err(_) => return Some(Reply::new(req, err::UNSUPPORTED)),
                    },
                };
                let path = f.path.clone();
                let origin = f.origin.clone();
                let s = self.new_file(ctx, OpenFile { data, path, origin });
                r.moved(vec![s]);
            }
            _ => return None,
        }
        Some(r)
    }

    fn dir_cmd(&mut self, ctx: &mut Ctx, req: &Request, sub: u32) -> Option<Reply> {
        let mut r = Reply::ok(req);
        let Some(d) = self.dirs.get_mut(&sub) else {
            return Some(Reply::new(req, err::INVALID_HANDLE));
        };
        match req.command() {
            // Read
            0x0801 => {
                let count = req.p(0) as usize;
                let (addr, _) = req.mapped_buf(0).unwrap_or((0, 0));
                let mut n = 0;
                while n < count && d.pos < d.entries.len() {
                    let (name, is_dir, size) = &d.entries[d.pos];
                    let mut e = vec![0u8; 0x228];
                    for (i, c) in name.encode_utf16().take(0x105).enumerate() {
                        e[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
                    }
                    let (stem, ext) = match name.rsplit_once('.') {
                        Some((s, x)) if !*is_dir => (s, x),
                        _ => (name.as_str(), ""),
                    };
                    for (i, b) in stem.to_ascii_uppercase().bytes().take(8).enumerate() {
                        e[0x20C + i] = b;
                    }
                    for (i, b) in ext.to_ascii_uppercase().bytes().take(3).enumerate() {
                        e[0x216 + i] = b;
                    }
                    e[0x21A] = 1;
                    e[0x21C] = *is_dir as u8;
                    e[0x220..0x228].copy_from_slice(&size.to_le_bytes());
                    ctx.k.mem.write_bytes(addr + n as u32 * 0x228, &e);
                    n += 1;
                    d.pos += 1;
                }
                r.push(n as u32);
            }
            // Close
            0x0802 => {
                self.dirs.remove(&sub);
            }
            0x0803 => {}
            0x0804 => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }

    fn path_arg(ctx: &Ctx, root: &Path, ty: u32, addr: u32, size: u32) -> Result<PathBuf, u32> {
        let p = read_path(ctx.k, ty, addr, size).ok_or(err::INVALID_PATH)?;
        host_path(root, &p).ok_or(err::INVALID_PATH)
    }
}

impl Service for Fs {
    fn name(&self) -> &str {
        "fs:USER"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let sub = ctx.target.sub;
        if sub != 0 {
            if self.files.contains_key(&sub) {
                return self.file_cmd(ctx, req, sub);
            }
            if self.dirs.contains_key(&sub) {
                return self.dir_cmd(ctx, req, sub);
            }
            return Some(Reply::new(req, err::INVALID_HANDLE));
        }
        let mut r = Reply::ok(req);
        let sbuf = |n: usize| req.static_buf(n).unwrap_or((0, 0));
        match req.command() {
            // Initialize / InitializeWithSdkVersion
            0x0801 | 0x0861 => {}
            // OpenFile
            0x0802 => {
                let h = req.p64(1);
                let (addr, _) = sbuf(0);
                let a = match self.archives.remove(&h) {
                    Some(a) => a,
                    None => return Some(Reply::new(req, err::INVALID_HANDLE)),
                };
                let res = self.open_file(ctx, &a, req.p(3), addr, req.p(4), req.p(5));
                self.archives.insert(h, a);
                match res {
                    Ok(s) => {
                        r.moved(vec![s]);
                    }
                    Err(e) => return Some(Reply::new(req, e)),
                }
            }
            // OpenFileDirectly
            0x0803 => {
                let (aaddr, _) = sbuf(0);
                let (faddr, _) = sbuf(1);
                let words = if req.p(2) == 2 {
                    binary_words(ctx.k, aaddr, req.p(3))
                } else {
                    Vec::new()
                };
                let a = match Self::resolve(ctx, req.p(1), &words) {
                    Ok(a) => a,
                    Err(e) => {
                        ctx.k.trace.note(format!(
                            "fs: OpenFileDirectly archive {:#x} path {words:08X?} -> {e:08X}",
                            req.p(1)
                        ));
                        return Some(Reply::new(req, e));
                    }
                };
                match self.open_file(ctx, &a, req.p(4), faddr, req.p(5), req.p(6)) {
                    Ok(s) => {
                        r.moved(vec![s]);
                    }
                    Err(e) => return Some(Reply::new(req, e)),
                }
            }
            // DeleteFile
            0x0804 => {
                let root = match self.host_archive(req.p64(1)) {
                    Ok(p) => p,
                    Err(e) => return Some(Reply::new(req, e)),
                };
                let (addr, _) = sbuf(0);
                match Self::path_arg(ctx, &root, req.p(3), addr, req.p(4)) {
                    Ok(p) if p.is_file() => {
                        let _ = std::fs::remove_file(p);
                    }
                    Ok(_) => return Some(Reply::new(req, err::NOT_FOUND)),
                    Err(e) => return Some(Reply::new(req, e)),
                }
            }
            // RenameFile / RenameDirectory
            0x0805 | 0x080A => {
                let (src_root, dst_root) =
                    match (self.host_archive(req.p64(1)), self.host_archive(req.p64(5))) {
                        (Ok(a), Ok(b)) => (a, b),
                        _ => return Some(Reply::new(req, err::INVALID_HANDLE)),
                    };
                let (sa, _) = sbuf(0);
                let (da, _) = sbuf(1);
                let s = Self::path_arg(ctx, &src_root, req.p(3), sa, req.p(4));
                let d = Self::path_arg(ctx, &dst_root, req.p(7), da, req.p(8));
                match (s, d) {
                    (Ok(s), Ok(d)) => {
                        if !s.exists() {
                            return Some(Reply::new(req, err::NOT_FOUND));
                        }
                        if d.exists() {
                            return Some(Reply::new(req, err::ALREADY_EXISTS));
                        }
                        let _ = std::fs::rename(s, d);
                    }
                    _ => return Some(Reply::new(req, err::INVALID_PATH)),
                }
            }
            // DeleteDirectory / DeleteDirectoryRecursively
            0x0806 | 0x0807 => {
                let root = match self.host_archive(req.p64(1)) {
                    Ok(p) => p,
                    Err(e) => return Some(Reply::new(req, e)),
                };
                let (addr, _) = sbuf(0);
                match Self::path_arg(ctx, &root, req.p(3), addr, req.p(4)) {
                    Ok(p) if p.is_dir() && p != root => {
                        let ok = if req.command() == 0x0807 {
                            std::fs::remove_dir_all(p).is_ok()
                        } else {
                            std::fs::remove_dir(p).is_ok()
                        };
                        if !ok {
                            return Some(Reply::new(req, err::UNSUPPORTED));
                        }
                    }
                    Ok(_) => return Some(Reply::new(req, err::PATH_NOT_FOUND)),
                    Err(e) => return Some(Reply::new(req, e)),
                }
            }
            // CreateFile
            0x0808 => {
                let root = match self.host_archive(req.p64(1)) {
                    Ok(p) => p,
                    Err(e) => return Some(Reply::new(req, e)),
                };
                let (addr, _) = sbuf(0);
                match Self::path_arg(ctx, &root, req.p(3), addr, req.p(4)) {
                    Ok(p) => {
                        if p.exists() {
                            return Some(Reply::new(req, err::ALREADY_EXISTS));
                        }
                        if !p.parent().is_some_and(|d| d.is_dir()) {
                            return Some(Reply::new(req, err::PATH_NOT_FOUND));
                        }
                        let size = req.p64(6);
                        match std::fs::File::create(&p) {
                            Ok(f) => {
                                let _ = f.set_len(size);
                            }
                            Err(_) => return Some(Reply::new(req, err::UNSUPPORTED)),
                        }
                    }
                    Err(e) => return Some(Reply::new(req, e)),
                }
            }
            // CreateDirectory
            0x0809 => {
                let root = match self.host_archive(req.p64(1)) {
                    Ok(p) => p,
                    Err(e) => return Some(Reply::new(req, e)),
                };
                let (addr, _) = sbuf(0);
                match Self::path_arg(ctx, &root, req.p(3), addr, req.p(4)) {
                    Ok(p) => {
                        if p.exists() {
                            return Some(Reply::new(req, err::ALREADY_EXISTS));
                        }
                        if std::fs::create_dir(&p).is_err() {
                            return Some(Reply::new(req, err::PATH_NOT_FOUND));
                        }
                    }
                    Err(e) => return Some(Reply::new(req, e)),
                }
            }
            // OpenDirectory
            0x080B => {
                let root = match self.host_archive(req.p64(0)) {
                    Ok(p) => p,
                    Err(e) => return Some(Reply::new(req, e)),
                };
                let (addr, _) = sbuf(0);
                let p = match Self::path_arg(ctx, &root, req.p(2), addr, req.p(3)) {
                    Ok(p) => p,
                    Err(e) => return Some(Reply::new(req, e)),
                };
                let Ok(rd) = std::fs::read_dir(&p) else {
                    return Some(Reply::new(req, err::PATH_NOT_FOUND));
                };
                let mut entries: Vec<(String, bool, u64)> = rd
                    .filter_map(|e| e.ok())
                    .map(|e| {
                        let m = e.metadata().ok();
                        (
                            e.file_name().to_string_lossy().into_owned(),
                            m.as_ref().is_some_and(|m| m.is_dir()),
                            m.map_or(0, |m| m.len()),
                        )
                    })
                    .collect();
                entries.sort();
                self.next_sub += 1;
                let sub = self.next_sub;
                self.dirs.insert(sub, OpenDir { entries, pos: 0 });
                let s = ctx.new_session(sub);
                r.moved(vec![s]);
            }
            // OpenArchive
            0x080C => {
                let (addr, _) = sbuf(0);
                match self.open_archive(ctx, req.p(0), req.p(1), addr, req.p(2)) {
                    Ok(h) => {
                        r.push64(h);
                    }
                    Err(e) => return Some(Reply::new(req, e)),
                }
            }
            // ControlArchive: commit etc.
            0x080D => {
                if let Some((addr, size)) = req.mapped_buf(1) {
                    ctx.k.mem.fill(addr, size.min(0x100) as usize, 0);
                }
            }
            // CloseArchive
            0x080E => {
                self.archives.remove(&req.p64(0));
            }
            // GetFreeBytes
            0x0812 => {
                r.push64(0x4000_0000);
            }
            // GetCardType
            0x0813 => {
                r.push(0);
            }
            // GetSdmcArchiveResource / GetNandArchiveResource / GetArchiveResource
            0x0814 | 0x0815 | 0x0849 => {
                r.push(0x200).push(0x4000).push(0x10_0000).push(0x8_0000);
            }
            // GetSdmcFatfsError
            0x0816 => {
                r.push(0);
            }
            // IsSdmcDetected / IsSdmcWritable / CardSlotIsInserted
            0x0817 | 0x0818 | 0x0821 => {
                r.push(1);
            }
            // GetProgramLaunchInfo
            0x082F => {
                r.push64(ctx.k.info.program_id).push(2).push(0);
            }
            // GetFormatInfo
            0x0845 => {
                let id = req.p(0);
                if id == archive::SAVE_DATA {
                    let f = Self::save_dir(ctx).join("format.bin");
                    match std::fs::read(&f) {
                        Ok(b) if b.len() >= 16 => {
                            for c in b.chunks(4).take(4) {
                                r.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                            }
                        }
                        _ => return Some(Reply::new(req, err::NOT_FORMATTED)),
                    }
                } else {
                    r.push(0x10_0000).push(16).push(64).push(0);
                }
            }
            // FormatSaveData / FormatThisUserSaveData (older SDKs)
            0x084C | 0x080F => {
                // The older command has no archive / path words.
                let (dirs, files, dup) = if req.command() == 0x080F {
                    (req.p(1), req.p(2), req.p(5))
                } else {
                    (req.p(4), req.p(5), req.p(8))
                };
                let d = Self::save_dir(ctx);
                let _ = std::fs::remove_dir_all(d.join("save"));
                let ok = std::fs::create_dir_all(d.join("save")).is_ok();
                let total = ctx.k.info.save_size as u32;
                let info: Vec<u8> = [total, dirs, files, dup & 0xFF]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                if !ok || std::fs::write(d.join("format.bin"), info).is_err() {
                    return Some(Reply::new(req, err::UNSUPPORTED));
                }
                ctx.k.trace.note("fs: save data formatted".into());
            }
            // CreateExtSaveData / DeleteExtSaveData
            0x0851 | 0x0852 => {
                let id = req.p64(1);
                let dir = Self::save_root(ctx).join("extdata").join(format!(
                    "{:08X}{:08X}",
                    (id >> 32) as u32,
                    id as u32
                ));
                if req.command() == 0x0851 {
                    if dir.exists() {
                        return Some(Reply::new(req, err::ALREADY_EXISTS));
                    }
                    let _ = std::fs::create_dir_all(&dir);
                    if let Some((addr, size)) = req.mapped_buf(0) {
                        if let Some(icon) = ctx.k.mem.read_vec(addr, size as usize) {
                            let _ = std::fs::write(dir.with_extension("icon"), icon);
                        }
                    }
                } else {
                    let _ = std::fs::remove_dir_all(&dir);
                }
            }
            // CreateSystemSaveData / DeleteSystemSaveData
            0x0856 | 0x0857 => {}
            // SetPriority / GetPriority
            0x0862 => {}
            0x0863 => {
                r.push(0);
            }
            // SetSaveDataSecureValue / GetSaveDataSecureValue
            0x0865 => {}
            0x0866 => {
                r.push(0).push64(0);
            }
            // GetMediaType: game card
            0x0868 => {
                r.push(2);
            }
            // SetThisSaveDataSecureValue / GetThisSaveDataSecureValue
            0x086E => {}
            0x086F => {
                r.push(0).push(1).push64(0);
            }
            // CheckArchive
            0x0870 => {
                r.push(1);
            }
            // SetSaveArchiveSecureValue / GetSaveArchiveSecureValue
            0x0875 => {}
            0x0876 => {
                r.push(0).push64(0);
            }
            _ => return None,
        }
        Some(r)
    }

    fn session_closed(&mut self, _ctx: &mut Ctx, sub: u32) {
        self.files.remove(&sub);
        self.dirs.remove(&sub);
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn save(&self, w: &mut Writer, k: &Kernel) {
        let root = &k.info.save_root;
        let mut archives: Vec<_> = self.archives.iter().collect();
        archives.sort_by_key(|a| *a.0);
        w.u32(archives.len() as u32);
        for (&h, a) in archives {
            w.u64(h);
            match a {
                Archive::RomFs => w.u8(0),
                Archive::Host(p) => {
                    w.u8(1);
                    write_host_path(w, root, p);
                }
                Archive::Image(tid, _) => {
                    w.u8(2);
                    w.u64(*tid);
                }
            }
        }
        w.u64(self.next_archive);
        let mut files: Vec<_> = self.files.iter().collect();
        files.sort_by_key(|f| *f.0);
        w.u32(files.len() as u32);
        for (&sub, f) in files {
            w.u32(sub);
            write_str(w, &f.path);
            match &f.origin {
                Origin::RomFs => w.u8(0),
                Origin::ExeFs(name) => {
                    w.u8(1);
                    write_str(w, name);
                }
                Origin::Title(tid) => {
                    w.u8(2);
                    w.u64(*tid);
                }
                Origin::Host(p, writable) => {
                    w.u8(3);
                    write_host_path(w, root, p);
                    w.bool(*writable);
                }
            }
        }
        let mut dirs: Vec<_> = self.dirs.iter().collect();
        dirs.sort_by_key(|d| *d.0);
        w.u32(dirs.len() as u32);
        for (&sub, d) in dirs {
            w.u32(sub);
            w.u32(d.entries.len() as u32);
            for (name, is_dir, size) in &d.entries {
                write_str(w, name);
                w.bool(*is_dir);
                w.u64(*size);
            }
            w.u64(d.pos as u64);
        }
        w.u32(self.next_sub);
        w.u64(self.bytes_read);
    }

    /// Archives and files are reopened from the title and the host; save
    /// data on the host is not part of a savestate.
    fn load(&mut self, r: &mut Reader, k: &Kernel) -> aruan_snap::Result<()> {
        let image = |tid: u64| {
            super::sysdata::title_romfs(tid)
                .map(Source::from_vec)
                .ok_or_else(|| format!("savestate: title content {tid:016X} unavailable"))
        };
        let n = r.u32()? as usize;
        for _ in 0..n {
            let h = r.u64()?;
            let a = match r.u8()? {
                0 => Archive::RomFs,
                1 => Archive::Host(read_host_path(r, &k.info.save_root)?),
                2 => {
                    let tid = r.u64()?;
                    Archive::Image(tid, image(tid)?)
                }
                _ => return Err("savestate: bad archive".into()),
            };
            self.archives.insert(h, a);
        }
        self.next_archive = r.u64()?;
        let n = r.u32()? as usize;
        for _ in 0..n {
            let sub = r.u32()?;
            let path = read_str(r)?;
            let origin = match r.u8()? {
                0 => Origin::RomFs,
                1 => Origin::ExeFs(read_str(r)?),
                2 => Origin::Title(r.u64()?),
                3 => Origin::Host(read_host_path(r, &k.info.save_root)?, r.bool()?),
                _ => return Err("savestate: bad file".into()),
            };
            let data = match &origin {
                Origin::RomFs => FileData::Rom(
                    k.info
                        .romfs
                        .clone()
                        .ok_or("savestate: the title has no RomFS")?,
                ),
                Origin::ExeFs(name) => {
                    let exefs = k
                        .info
                        .exefs
                        .as_ref()
                        .ok_or("savestate: the title has no ExeFS")?;
                    let data = exefs
                        .read(name)
                        .map_err(|_| format!("savestate: ExeFS file {name} unavailable"))?;
                    FileData::Rom(Source::from_vec(data))
                }
                Origin::Title(tid) => FileData::Rom(image(*tid)?),
                Origin::Host(p, writable) => FileData::Host(
                    std::fs::OpenOptions::new()
                        .read(true)
                        .write(*writable)
                        .create(*writable)
                        .truncate(false)
                        .open(p)
                        .map_err(|e| format!("savestate: cannot reopen {}: {e}", p.display()))?,
                ),
            };
            self.files.insert(sub, OpenFile { data, path, origin });
        }
        let n = r.u32()? as usize;
        for _ in 0..n {
            let sub = r.u32()?;
            let m = r.u32()? as usize;
            if m > r.remaining() {
                return Err("savestate truncated".into());
            }
            let entries = (0..m)
                .map(|_| Ok((read_str(r)?, r.bool()?, r.u64()?)))
                .collect::<aruan_snap::Result<_>>()?;
            let pos = r.u64()? as usize;
            self.dirs.insert(sub, OpenDir { entries, pos });
        }
        self.next_sub = r.u32()?;
        self.bytes_read = r.u64()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::gx::RecordingGx;
    use crate::n3ds::kernel::hle::testing::{call, scratch};
    use crate::n3ds::kernel::ipc::{Out, header};
    use crate::n3ds::kernel::object::KObject;
    use crate::n3ds::kernel::state::Kernel;

    fn sub_of(k: &Kernel, r: &Reply) -> u32 {
        match &r.translate[0] {
            Out::Move(v) => match k.objects.get(v[0]) {
                Some(KObject::ClientSession(t)) => t.sub,
                _ => panic!("not a session"),
            },
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn save_data_format_create_write_read() {
        let mut k = Kernel::new(false, 0);
        let root = std::env::temp_dir().join(format!("aruannex-fs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        k.info.save_root = root.clone();
        k.info.program_id = 0x0004_0000_0012_3400;
        let mut gx = RecordingGx::default();
        let mut fs = Fs::default();
        let buf = scratch(&mut k, 0x1000);
        let path = buf + 0x800;
        k.mem.write_bytes(path, b"/game.sav ");

        // Not formatted yet.
        let r = call(
            &mut fs,
            &mut k,
            &mut gx,
            0,
            &[header(0x80C, 3, 2), 4, 1, 1, 1 << 14 | 2, path],
        );
        assert_eq!(r.result(), err::NOT_FORMATTED);
        let r = call(
            &mut fs,
            &mut k,
            &mut gx,
            0,
            &[
                header(0x84C, 9, 2),
                4,
                1,
                1,
                0x200,
                10,
                10,
                11,
                11,
                0,
                1 << 14 | 2,
                path,
            ],
        );
        assert_eq!(r.result(), 0);
        let r = call(
            &mut fs,
            &mut k,
            &mut gx,
            0,
            &[header(0x80C, 3, 2), 4, 1, 1, 1 << 14 | 2, path],
        );
        assert_eq!(r.result(), 0);
        let (lo, hi) = (r.normal[1], r.normal[2]);

        // Missing file, then create it.
        let open = [
            header(0x802, 7, 2),
            0,
            lo,
            hi,
            3,
            10,
            3,
            0,
            10 << 14 | 2,
            path,
        ];
        assert_eq!(
            call(&mut fs, &mut k, &mut gx, 0, &open).result(),
            err::NOT_FOUND
        );
        let create = [
            header(0x808, 8, 2),
            0,
            lo,
            hi,
            3,
            10,
            0,
            0,
            0,
            10 << 14 | 2,
            path,
        ];
        assert_eq!(call(&mut fs, &mut k, &mut gx, 0, &create).result(), 0);
        assert_eq!(
            call(&mut fs, &mut k, &mut gx, 0, &create).result(),
            err::ALREADY_EXISTS
        );
        let r = call(&mut fs, &mut k, &mut gx, 0, &open);
        assert_eq!(r.result(), 0);
        let sub = sub_of(&k, &r);

        k.mem.write_bytes(buf, b"hello 3ds");
        let w = call(
            &mut fs,
            &mut k,
            &mut gx,
            sub,
            &[header(0x803, 4, 2), 2, 0, 9, 1, 9 << 4 | 0xA, buf],
        );
        assert_eq!(w.normal, vec![0, 9]);
        let r = call(&mut fs, &mut k, &mut gx, sub, &[header(0x804, 0, 0)]);
        assert_eq!(r.normal, vec![0, 11, 0], "written at offset 2");
        let r = call(
            &mut fs,
            &mut k,
            &mut gx,
            sub,
            &[
                header(0x802, 3, 2),
                2,
                0,
                0x100,
                0x100 << 4 | 0xC,
                buf + 0x100,
            ],
        );
        assert_eq!(r.normal, vec![0, 9], "short read at the end");
        assert_eq!(k.mem.read_vec(buf + 0x100, 9).unwrap(), b"hello 3ds");
        assert!(root.join("0004000000123400/save/game.sav").is_file());

        // Directory listing.
        k.mem.write_bytes(path + 0x40, b"/ ");
        let d = call(
            &mut fs,
            &mut k,
            &mut gx,
            0,
            &[header(0x80B, 4, 2), lo, hi, 3, 2, 2 << 14 | 2, path + 0x40],
        );
        assert_eq!(d.result(), 0);
        let dsub = sub_of(&k, &d);
        let r = call(
            &mut fs,
            &mut k,
            &mut gx,
            dsub,
            &[header(0x801, 1, 2), 4, (4 * 0x228) << 4 | 0xC, buf + 0x200],
        );
        assert_eq!(r.normal, vec![0, 1]);
        let name = k.mem.read_vec(buf + 0x200, 16).unwrap();
        assert_eq!(&name[..8], &[b'g', 0, b'a', 0, b'm', 0, b'e', 0]);
        assert_eq!(k.mem.read32(buf + 0x200 + 0x220), Some(11), "entry size");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Kirby: Planet Robobot opens the Mii resource archive (shared data
    /// 0004009B00010202) at boot and throws err:f when it is missing.
    #[test]
    fn title_access_serves_the_generated_mii_resource_archive() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut fs = Fs::default();
        let buf = scratch(&mut k, 0x4000);
        let (apath, fpath) = (buf + 0x3800, buf + 0x3900);
        for (i, w) in [0x0001_0202u32, 0x0004_009B, 0xFFFF_FF00, 2]
            .iter()
            .enumerate()
        {
            k.mem.write32(apath + 4 * i as u32, *w);
        }
        k.mem.write_bytes(fpath, &[0; 0x14]);
        let r = call(
            &mut fs,
            &mut k,
            &mut gx,
            0,
            &[
                header(0x803, 8, 4),
                0,
                archive::TITLE_ACCESS,
                2,
                0x10,
                2,
                0x14,
                1,
                0,
                0x10 << 14 | 2,
                apath,
                0x14 << 14 | 1 << 10 | 2,
                fpath,
            ],
        );
        assert_eq!(r.result(), 0);
        let sub = sub_of(&k, &r);
        let size = call(&mut fs, &mut k, &mut gx, sub, &[header(0x804, 0, 0)]);
        let n = size.normal[1];
        assert!(n >= 0x28 && n < 0x3800);
        let rd = call(
            &mut fs,
            &mut k,
            &mut gx,
            sub,
            &[header(0x802, 3, 2), 0, 0, n, n << 4 | 0xC, buf],
        );
        assert_eq!(rd.normal, vec![0, n]);
        let img = k.mem.read_vec(buf, n as usize).unwrap();
        let rom = crate::n3ds::loader::romfs::RomFs::open(Source::from_vec(img)).unwrap();
        assert!(rom.file("/CFL_Res.dat").unwrap().is_some());

        // Other system titles stay absent.
        k.mem.write32(apath, 0x0001_0402);
        let r = call(
            &mut fs,
            &mut k,
            &mut gx,
            0,
            &[
                header(0x803, 8, 4),
                0,
                archive::TITLE_ACCESS,
                2,
                0x10,
                2,
                0x14,
                1,
                0,
                0x10 << 14 | 2,
                apath,
                0x14 << 14 | 1 << 10 | 2,
                fpath,
            ],
        );
        assert_eq!(r.result(), err::NOT_FOUND);
    }

    #[test]
    fn host_paths_stay_inside_the_root() {
        let root = Path::new("/r");
        assert_eq!(
            host_path(root, "/a/b.bin"),
            Some(PathBuf::from("/r/a/b.bin"))
        );
        assert_eq!(host_path(root, "a//./b"), Some(PathBuf::from("/r/a/b")));
        assert_eq!(host_path(root, "/../x"), None);
        assert_eq!(host_path(root, "c:/x"), None);
    }
}
