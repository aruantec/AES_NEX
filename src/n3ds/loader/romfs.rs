//! RomFS: the read-only file system of an NCCH (and optionally a 3DSX).
//!
//! An NCCH RomFS is wrapped in an IVFC hash tree: a 0x5C-byte header
//! (three levels, each with logical offset, size and block size), the
//! master hash, then level 3 — the file system itself — aligned to its
//! block size. Levels 1 and 2 (hashes of hashes) follow it and are not
//! needed for reading.
//!
//! Level 3 starts with a 0x28-byte header giving offset + size of four
//! tables (directory hash buckets, directory entries, file hash buckets,
//! file entries) and the offset of the file data. Entries link to each
//! other by their offset in their table; 0xFFFFFFFF = none. Names are
//! UTF-16LE. A bucket chain holds every entry whose (parent, name) hashes
//! to it, so a path resolves with one chain walk per component.
//!
//! The tables stay in memory (a few MiB at most); file data is read from
//! the image on demand.

use super::source::{Source, align_up, u32le, u64le};

pub const NONE: u32 = 0xFFFF_FFFF;

/// Hash of a directory/file name under a parent directory.
pub fn name_hash(parent: u32, name: &[u16]) -> u32 {
    let mut h = parent ^ 123_456_789;
    for &u in name {
        h = h.rotate_right(5) ^ u as u32;
    }
    h
}

/// A file found in the RomFS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomFile {
    /// Offset of the entry in the file table (its identity).
    pub id: u32,
    pub name: String,
    /// Offset of the data from the start of level 3.
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomDir {
    pub id: u32,
    pub name: String,
}

#[derive(Clone)]
pub struct RomFs {
    /// Window over level 3.
    src: Source,
    dir_hash: Vec<u32>,
    dir_meta: Vec<u8>,
    file_hash: Vec<u32>,
    file_meta: Vec<u8>,
    data_offset: u64,
}

impl std::fmt::Debug for RomFs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "RomFs {{ level3: {:?}, dir table: {:#x} bytes, file table: {:#x} bytes }}",
            self.src,
            self.dir_meta.len(),
            self.file_meta.len()
        )
    }
}

fn table(src: &Source, h: &[u8], at: usize) -> Result<Vec<u8>, String> {
    let off = u32le(h, at) as u64;
    let len = u32le(h, at + 4) as usize;
    src.read_vec(off, len)
        .map_err(|e| format!("RomFS table at {off:#x}: {e}"))
}

fn words(b: Vec<u8>) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

impl RomFs {
    /// Open a RomFS: an IVFC tree, or (no "IVFC" magic) a bare level 3.
    pub fn open(src: Source) -> Result<RomFs, String> {
        let head = src.read_vec(0, 0x60.min(src.len() as usize))?;
        let level3 = if head.len() >= 0x60 && &head[0..4] == b"IVFC" {
            if u32le(&head, 4) != 0x10000 {
                return Err(format!("unknown IVFC type {:#x}", u32le(&head, 4)));
            }
            let master = u32le(&head, 8) as u64;
            let l3_size = u64le(&head, 0x3C + 8);
            let l3_block = u32le(&head, 0x3C + 0x10);
            if l3_block > 30 {
                return Err("bad IVFC block size".into());
            }
            let l3_off = align_up(0x60 + master, 1u64 << l3_block);
            src.slice(l3_off, l3_size.min(src.len().saturating_sub(l3_off)))?
        } else {
            src
        };
        let h = level3.read_vec(0, 0x28)?;
        if u32le(&h, 0) != 0x28 {
            return Err("not a RomFS (bad level 3 header)".into());
        }
        Ok(RomFs {
            dir_hash: words(table(&level3, &h, 0x04)?),
            dir_meta: table(&level3, &h, 0x0C)?,
            file_hash: words(table(&level3, &h, 0x14)?),
            file_meta: table(&level3, &h, 0x1C)?,
            data_offset: u32le(&h, 0x24) as u64,
            src: level3,
        })
    }

    pub const ROOT: u32 = 0;

    fn dir_entry(&self, id: u32) -> Result<(&[u8], Vec<u16>), String> {
        let o = id as usize;
        if o + 0x18 > self.dir_meta.len() {
            return Err(format!("RomFS directory {id:#x} out of range"));
        }
        let e = &self.dir_meta[o..];
        let n = u32le(e, 0x14) as usize;
        if 0x18 + n > e.len() {
            return Err(format!("RomFS directory {id:#x} name out of range"));
        }
        Ok((
            e,
            e[0x18..0x18 + n]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
        ))
    }

    fn file_entry(&self, id: u32) -> Result<(&[u8], Vec<u16>), String> {
        let o = id as usize;
        if o + 0x20 > self.file_meta.len() {
            return Err(format!("RomFS file {id:#x} out of range"));
        }
        let e = &self.file_meta[o..];
        let n = u32le(e, 0x1C) as usize;
        if 0x20 + n > e.len() {
            return Err(format!("RomFS file {id:#x} name out of range"));
        }
        Ok((
            e,
            e[0x20..0x20 + n]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
        ))
    }

    fn make_file(&self, id: u32) -> Result<RomFile, String> {
        let (e, name) = self.file_entry(id)?;
        Ok(RomFile {
            id,
            name: String::from_utf16_lossy(&name),
            offset: self.data_offset + u64le(e, 0x08),
            size: u64le(e, 0x10),
        })
    }

    /// Subdirectories and files directly inside `dir`.
    pub fn list(&self, dir: u32) -> Result<(Vec<RomDir>, Vec<RomFile>), String> {
        let (e, _) = self.dir_entry(dir)?;
        let mut dirs = Vec::new();
        let mut files = Vec::new();
        let mut d = u32le(e, 0x08);
        while d != NONE {
            let (de, name) = self.dir_entry(d)?;
            dirs.push(RomDir {
                id: d,
                name: String::from_utf16_lossy(&name),
            });
            d = u32le(de, 0x04);
            if dirs.len() > self.dir_meta.len() {
                return Err("RomFS directory loop".into());
            }
        }
        let mut f = u32le(e, 0x0C);
        while f != NONE {
            let file = self.make_file(f)?;
            f = u32le(self.file_entry(f)?.0, 0x04);
            files.push(file);
            if files.len() > self.file_meta.len() {
                return Err("RomFS file loop".into());
            }
        }
        Ok((dirs, files))
    }

    fn child_dir(&self, parent: u32, name: &[u16]) -> Result<Option<u32>, String> {
        if self.dir_hash.is_empty() {
            return Ok(None);
        }
        let mut id = self.dir_hash[(name_hash(parent, name) % self.dir_hash.len() as u32) as usize];
        let mut steps = 0;
        while id != NONE {
            let (e, n) = self.dir_entry(id)?;
            if u32le(e, 0) == parent && n == name {
                return Ok(Some(id));
            }
            id = u32le(e, 0x10);
            steps += 1;
            if steps > self.dir_meta.len() {
                return Err("RomFS hash chain loop".into());
            }
        }
        Ok(None)
    }

    fn child_file(&self, parent: u32, name: &[u16]) -> Result<Option<u32>, String> {
        if self.file_hash.is_empty() {
            return Ok(None);
        }
        let mut id =
            self.file_hash[(name_hash(parent, name) % self.file_hash.len() as u32) as usize];
        let mut steps = 0;
        while id != NONE {
            let (e, n) = self.file_entry(id)?;
            if u32le(e, 0) == parent && n == name {
                return Ok(Some(id));
            }
            id = u32le(e, 0x18);
            steps += 1;
            if steps > self.file_meta.len() {
                return Err("RomFS hash chain loop".into());
            }
        }
        Ok(None)
    }

    fn components(path: &str) -> Vec<Vec<u16>> {
        path.split(['/', '\\'])
            .filter(|c| !c.is_empty())
            .map(|c| c.encode_utf16().collect())
            .collect()
    }

    /// Resolve a directory path ("/", "a/b"). Through the hash buckets.
    pub fn dir(&self, path: &str) -> Result<Option<u32>, String> {
        let mut cur = Self::ROOT;
        for c in Self::components(path) {
            match self.child_dir(cur, &c)? {
                Some(d) => cur = d,
                None => return Ok(None),
            }
        }
        Ok(Some(cur))
    }

    /// Resolve a file path ("a/b/file.bin"). Through the hash buckets.
    pub fn file(&self, path: &str) -> Result<Option<RomFile>, String> {
        let mut parts = Self::components(path);
        let Some(last) = parts.pop() else {
            return Ok(None);
        };
        let mut cur = Self::ROOT;
        for c in parts {
            match self.child_dir(cur, &c)? {
                Some(d) => cur = d,
                None => return Ok(None),
            }
        }
        match self.child_file(cur, &last)? {
            Some(f) => self.make_file(f).map(Some),
            None => Ok(None),
        }
    }

    /// Read from a file at `off`; returns the bytes read (short at EOF).
    pub fn read(&self, f: &RomFile, off: u64, buf: &mut [u8]) -> Result<usize, String> {
        if off >= f.size {
            return Ok(0);
        }
        let n = buf.len().min((f.size - off) as usize);
        self.src.read_exact_at(f.offset + off, &mut buf[..n])?;
        Ok(n)
    }

    pub fn read_all(&self, f: &RomFile) -> Result<Vec<u8>, String> {
        let mut v = vec![0; f.size as usize];
        self.read(f, 0, &mut v)?;
        Ok(v)
    }

    /// Visit every file with its full path ("dir/sub/name").
    pub fn walk(&self, mut visit: impl FnMut(&str, &RomFile)) -> Result<(), String> {
        let mut stack = vec![(Self::ROOT, String::new())];
        let mut seen = 0usize;
        while let Some((dir, prefix)) = stack.pop() {
            let (dirs, files) = self.list(dir)?;
            for f in &files {
                visit(&format!("{prefix}{}", f.name), f);
            }
            for d in dirs.into_iter().rev() {
                stack.push((d.id, format!("{prefix}{}/", d.name)));
            }
            seen += 1;
            if seen > self.dir_meta.len() {
                return Err("RomFS directory loop".into());
            }
        }
        Ok(())
    }

    /// Number of file entries (by walking the tree).
    pub fn file_count(&self) -> Result<usize, String> {
        let mut n = 0;
        self.walk(|_, _| n += 1)?;
        Ok(n)
    }

    /// The level-3 window (for raw access).
    pub fn source(&self) -> &Source {
        &self.src
    }
}

/// Builds RomFS images: level 3 (generated system data archives, tests)
/// plus an IVFC wrapper (tests).
pub(crate) mod build {
    use super::*;

    struct Dir {
        name: Vec<u16>,
        parent: usize,
        dirs: Vec<usize>,
        files: Vec<usize>,
    }
    struct File {
        name: Vec<u16>,
        parent: usize,
        data: Vec<u8>,
    }

    fn padded(n: &[u16]) -> usize {
        (n.len() * 2).div_ceil(4) * 4
    }

    /// Level 3 holding `files` (paths with '/'), `buckets` per hash table.
    pub fn level3(files: &[(&str, &[u8])], buckets: usize) -> Vec<u8> {
        let mut dirs = vec![Dir {
            name: vec![],
            parent: 0,
            dirs: vec![],
            files: vec![],
        }];
        let mut fl: Vec<File> = Vec::new();
        for (path, data) in files {
            let parts: Vec<&str> = path.split('/').collect();
            let mut cur = 0;
            for p in &parts[..parts.len() - 1] {
                let name: Vec<u16> = p.encode_utf16().collect();
                cur = match dirs[cur].dirs.iter().find(|&&d| dirs[d].name == name) {
                    Some(&d) => d,
                    None => {
                        dirs.push(Dir {
                            name,
                            parent: cur,
                            dirs: vec![],
                            files: vec![],
                        });
                        let id = dirs.len() - 1;
                        dirs[cur].dirs.push(id);
                        id
                    }
                };
            }
            fl.push(File {
                name: parts.last().unwrap().encode_utf16().collect(),
                parent: cur,
                data: data.to_vec(),
            });
            let id = fl.len() - 1;
            dirs[cur].files.push(id);
        }
        let mut doff = Vec::new();
        let mut o = 0u32;
        for d in &dirs {
            doff.push(o);
            o += 0x18 + padded(&d.name) as u32;
        }
        let dir_len = o as usize;
        let mut foff = Vec::new();
        let mut o = 0u32;
        for f in &fl {
            foff.push(o);
            o += 0x20 + padded(&f.name) as u32;
        }
        let file_len = o as usize;
        let mut data = Vec::new();
        let mut data_at = Vec::new();
        for f in &fl {
            while data.len() % 16 != 0 {
                data.push(0);
            }
            data_at.push(data.len() as u64);
            data.extend_from_slice(&f.data);
        }
        let mut dhash = vec![NONE; buckets];
        let mut fhash = vec![NONE; buckets];
        let mut dmeta = vec![0u8; dir_len];
        let mut fmeta = vec![0u8; file_len];
        let put =
            |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        for (i, d) in dirs.iter().enumerate() {
            let at = doff[i] as usize;
            let sib = dirs[d.parent]
                .dirs
                .iter()
                .position(|&x| x == i)
                .and_then(|p| dirs[d.parent].dirs.get(p + 1));
            let b = (name_hash(doff[d.parent], &d.name) % buckets as u32) as usize;
            put(&mut dmeta, at, doff[d.parent]);
            put(
                &mut dmeta,
                at + 4,
                if i == 0 {
                    NONE
                } else {
                    sib.map_or(NONE, |&s| doff[s])
                },
            );
            put(
                &mut dmeta,
                at + 8,
                d.dirs.first().map_or(NONE, |&c| doff[c]),
            );
            put(
                &mut dmeta,
                at + 12,
                d.files.first().map_or(NONE, |&c| foff[c]),
            );
            put(&mut dmeta, at + 16, dhash[b]);
            dhash[b] = doff[i];
            put(&mut dmeta, at + 20, (d.name.len() * 2) as u32);
            for (k, u) in d.name.iter().enumerate() {
                dmeta[at + 0x18 + k * 2..at + 0x1A + k * 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        for (i, f) in fl.iter().enumerate() {
            let at = foff[i] as usize;
            let list = &dirs[f.parent].files;
            let sib = list
                .iter()
                .position(|&x| x == i)
                .and_then(|p| list.get(p + 1));
            let b = (name_hash(doff[f.parent], &f.name) % buckets as u32) as usize;
            put(&mut fmeta, at, doff[f.parent]);
            put(&mut fmeta, at + 4, sib.map_or(NONE, |&s| foff[s]));
            fmeta[at + 8..at + 16].copy_from_slice(&data_at[i].to_le_bytes());
            fmeta[at + 16..at + 24].copy_from_slice(&(f.data.len() as u64).to_le_bytes());
            put(&mut fmeta, at + 24, fhash[b]);
            fhash[b] = foff[i];
            put(&mut fmeta, at + 28, (f.name.len() * 2) as u32);
            for (k, u) in f.name.iter().enumerate() {
                fmeta[at + 0x20 + k * 2..at + 0x22 + k * 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        let mut out = vec![0u8; 0x28];
        let push_table = |out: &mut Vec<u8>, slot: usize, t: &[u8]| {
            let at = out.len() as u32;
            out[slot..slot + 4].copy_from_slice(&at.to_le_bytes());
            out[slot + 4..slot + 8].copy_from_slice(&(t.len() as u32).to_le_bytes());
            out.extend_from_slice(t);
        };
        let dh: Vec<u8> = dhash.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fh: Vec<u8> = fhash.iter().flat_map(|w| w.to_le_bytes()).collect();
        out[0..4].copy_from_slice(&0x28u32.to_le_bytes());
        push_table(&mut out, 0x04, &dh);
        push_table(&mut out, 0x0C, &dmeta);
        push_table(&mut out, 0x14, &fh);
        push_table(&mut out, 0x1C, &fmeta);
        while out.len() % 16 != 0 {
            out.push(0);
        }
        let d = out.len() as u32;
        out[0x24..0x28].copy_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[cfg(test)]
    /// Wrap level 3 in an IVFC header (master hash 0x20 bytes, level-3
    /// block size 4 KiB; the hash levels themselves are left zero).
    pub fn ivfc(level3: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; 0x1000];
        out[0..4].copy_from_slice(b"IVFC");
        out[4..8].copy_from_slice(&0x10000u32.to_le_bytes());
        out[8..12].copy_from_slice(&0x20u32.to_le_bytes());
        out[0x3C + 8..0x3C + 16].copy_from_slice(&(level3.len() as u64).to_le_bytes());
        out[0x3C + 16..0x3C + 20].copy_from_slice(&12u32.to_le_bytes());
        out.extend_from_slice(level3);
        out.extend_from_slice(&[0xAA; 0x200]); // stand-in for levels 1/2
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<(&'static str, &'static [u8])> {
        vec![
            ("readme.txt", b"hello"),
            ("data/level1.bin", &[1, 2, 3, 4, 5, 6, 7]),
            ("data/level2.bin", b"second"),
            ("data/sound/bgm.bcstm", b"music!"),
            ("\u{30BF}\u{30A4}\u{30C8}\u{30EB}.bin", b"utf16 name"),
            ("empty", b""),
        ]
    }

    #[test]
    fn walks_lists_and_resolves_through_buckets() {
        for buckets in [1, 3, 17] {
            let img = build::ivfc(&build::level3(&sample(), buckets));
            let fs = RomFs::open(Source::from_vec(img)).unwrap();
            let (dirs, files) = fs.list(RomFs::ROOT).unwrap();
            assert_eq!(
                dirs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
                ["data"]
            );
            assert_eq!(files.len(), 3);
            let mut all = Vec::new();
            fs.walk(|p, f| all.push((p.to_string(), f.size))).unwrap();
            all.sort();
            let mut want: Vec<_> = sample()
                .iter()
                .map(|(p, d)| (p.to_string(), d.len() as u64))
                .collect();
            want.sort();
            assert_eq!(all, want);
            assert_eq!(fs.file_count().unwrap(), 6);
            for (p, d) in sample() {
                let f = fs
                    .file(p)
                    .unwrap()
                    .unwrap_or_else(|| panic!("{p} with {buckets} buckets"));
                assert_eq!(fs.read_all(&f).unwrap(), d);
            }
            assert!(fs.file("data/missing.bin").unwrap().is_none());
            assert!(fs.file("nope/level1.bin").unwrap().is_none());
            assert!(fs.file("data").unwrap().is_none()); // a directory, not a file
            assert!(fs.dir("/data/sound").unwrap().is_some());
            assert!(fs.dir("/").unwrap() == Some(RomFs::ROOT));
            let f = fs.file("/data/level1.bin").unwrap().unwrap();
            let mut buf = [0u8; 4];
            assert_eq!(fs.read(&f, 5, &mut buf).unwrap(), 2);
            assert_eq!(&buf[..2], &[6, 7]);
            assert_eq!(fs.read(&f, 9, &mut buf).unwrap(), 0);
        }
    }

    #[test]
    fn bare_level3_opens_too() {
        let fs = RomFs::open(Source::from_vec(build::level3(&sample(), 5))).unwrap();
        assert_eq!(
            fs.read_all(&fs.file("data/sound/bgm.bcstm").unwrap().unwrap())
                .unwrap(),
            b"music!"
        );
    }

    #[test]
    fn hash_of_names() {
        // the root's hash: the seed with no name mixed in
        assert_eq!(name_hash(0, &[]), 123_456_789);
        let h = name_hash(0x18, &[0x61]);
        assert_eq!(h, (0x18u32 ^ 123_456_789).rotate_right(5) ^ 0x61);
    }
}
