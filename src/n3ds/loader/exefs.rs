//! ExeFS: a 0x200-byte header with up to ten file entries (name, offset
//! from the end of the header, size) and their SHA-256 hashes, stored in
//! reverse order (file 0's hash is the last slot). Files: `.code`,
//! `icon` (SMDH), `banner`, `logo`.

use super::sha256::Sha256;
use super::source::{Source, ascii, u32le};

pub const EXEFS_HEADER: u64 = 0x200;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExeFsFile {
    pub name: String,
    /// Offset from the start of the ExeFS (header included).
    pub offset: u64,
    pub size: u64,
    pub hash: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct ExeFs {
    src: Source,
    pub files: Vec<ExeFsFile>,
}

impl ExeFs {
    pub fn parse(src: Source) -> Result<ExeFs, String> {
        let h = src
            .read_vec(0, EXEFS_HEADER as usize)
            .map_err(|e| format!("ExeFS header: {e}"))?;
        let mut files = Vec::new();
        for i in 0..10 {
            let e = &h[i * 16..i * 16 + 16];
            if e[0] == 0 {
                continue;
            }
            let offset = EXEFS_HEADER + u32le(e, 8) as u64;
            let size = u32le(e, 12) as u64;
            if offset + size > src.len() {
                return Err(format!("ExeFS file {} runs past the ExeFS", ascii(&e[..8])));
            }
            let hash_at = 0xC0 + (9 - i) * 0x20;
            files.push(ExeFsFile {
                name: ascii(&e[..8]),
                offset,
                size,
                hash: h[hash_at..hash_at + 32].try_into().unwrap(),
            });
        }
        Ok(ExeFs { src, files })
    }

    pub fn file(&self, name: &str) -> Option<&ExeFsFile> {
        self.files.iter().find(|f| f.name == name)
    }

    /// Read a whole file and check it against its hash.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let f = self
            .file(name)
            .ok_or_else(|| format!("ExeFS has no {name}"))?;
        let data = self.src.read_vec(f.offset, f.size as usize)?;
        let mut h = Sha256::new();
        h.update(&data);
        if h.finish() != f.hash {
            return Err(format!("ExeFS {name}: SHA-256 mismatch"));
        }
        Ok(data)
    }

    /// Check every file's hash, streaming. Returns the names that failed.
    pub fn verify(&self) -> Result<Vec<String>, String> {
        let mut bad = Vec::new();
        let mut buf = vec![0u8; 1 << 20];
        for f in &self.files {
            let mut h = Sha256::new();
            let mut done = 0;
            while done < f.size {
                let n = (f.size - done).min(buf.len() as u64) as usize;
                self.src.read_exact_at(f.offset + done, &mut buf[..n])?;
                h.update(&buf[..n]);
                done += n as u64;
            }
            if h.finish() != f.hash {
                bad.push(f.name.clone());
            }
        }
        Ok(bad)
    }

    pub fn source(&self) -> &Source {
        &self.src
    }
}

#[cfg(test)]
pub(crate) fn build_for_tests(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = vec![0u8; EXEFS_HEADER as usize];
    for (i, (name, data)) in files.iter().enumerate() {
        let off = out.len() - EXEFS_HEADER as usize;
        out[i * 16..i * 16 + name.len()].copy_from_slice(name.as_bytes());
        out[i * 16 + 8..i * 16 + 12].copy_from_slice(&(off as u32).to_le_bytes());
        out[i * 16 + 12..i * 16 + 16].copy_from_slice(&(data.len() as u32).to_le_bytes());
        let hash = super::sha256::sha256(data);
        let at = 0xC0 + (9 - i) * 0x20;
        out[at..at + 32].copy_from_slice(&hash);
        out.extend_from_slice(data);
        while out.len() % 0x200 != 0 {
            out.push(0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_and_reversed_hashes() {
        let raw = build_for_tests(&[
            (".code", b"code bytes"),
            ("icon", b"icon!"),
            ("banner", &[7u8; 700]),
        ]);
        let fs = ExeFs::parse(Source::from_vec(raw.clone())).unwrap();
        assert_eq!(fs.files.len(), 3);
        assert_eq!(fs.files[0].name, ".code");
        assert_eq!(fs.files[0].offset, 0x200);
        assert_eq!(fs.files[1].offset, 0x400);
        assert_eq!(fs.files[2].size, 700);
        // file 0's hash sits in the last slot
        assert_eq!(
            &raw[0x1E0..0x200],
            &super::super::sha256::sha256(b"code bytes")
        );
        assert_eq!(fs.read("icon").unwrap(), b"icon!");
        assert!(fs.verify().unwrap().is_empty());
        assert!(fs.read("logo").is_err());

        let mut broken = raw;
        broken[0x400] ^= 1;
        let fs = ExeFs::parse(Source::from_vec(broken)).unwrap();
        assert!(fs.read("icon").is_err());
        assert_eq!(fs.verify().unwrap(), vec!["icon".to_string()]);
    }
}
