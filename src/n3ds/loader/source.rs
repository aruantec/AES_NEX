//! Shared random-access byte source behind every container.
//!
//! Images run to several GiB, so nothing reads a whole file: parsers ask
//! for byte ranges at absolute offsets. A `Source` is cheap to clone (the
//! handle is shared) and can be narrowed to a window (`slice`) so nested
//! containers (NCSD partition -> NCCH -> RomFS) address their own bytes
//! from zero.

use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

/// Anything that can be read at an offset.
pub trait ReadSeek: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeek for T {}

#[derive(Clone)]
pub struct Source {
    inner: Arc<Mutex<Box<dyn ReadSeek>>>,
    base: u64,
    len: u64,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Source {{ base: {:#x}, len: {:#x} }}",
            self.base, self.len
        )
    }
}

impl Source {
    /// Wrap a reader; its current length becomes the window size.
    pub fn new(mut r: impl ReadSeek + 'static) -> Result<Source, String> {
        let len = r.seek(SeekFrom::End(0)).map_err(|e| format!("seek: {e}"))?;
        Ok(Source {
            inner: Arc::new(Mutex::new(Box::new(r))),
            base: 0,
            len,
        })
    }

    /// An in-memory source (tests, small blobs).
    pub fn from_vec(v: Vec<u8>) -> Source {
        let len = v.len() as u64;
        Source {
            inner: Arc::new(Mutex::new(Box::new(std::io::Cursor::new(v)))),
            base: 0,
            len,
        }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Absolute position of this window's first byte in the underlying file.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// A sub-window `[off, off + len)`; fails when it leaves this window.
    pub fn slice(&self, off: u64, len: u64) -> Result<Source, String> {
        let end = off.checked_add(len).ok_or("range overflow")?;
        if end > self.len {
            return Err(format!(
                "range {off:#x}+{len:#x} past the end ({:#x})",
                self.len
            ));
        }
        Ok(Source {
            inner: self.inner.clone(),
            base: self.base + off,
            len,
        })
    }

    /// Fill `buf` from `off`; the whole range must lie inside the window.
    pub fn read_exact_at(&self, off: u64, buf: &mut [u8]) -> Result<(), String> {
        let end = off.checked_add(buf.len() as u64).ok_or("range overflow")?;
        if end > self.len {
            return Err(format!(
                "read {off:#x}+{:#x} past the end ({:#x})",
                buf.len(),
                self.len
            ));
        }
        let mut f = self.inner.lock().map_err(|_| "source lock poisoned")?;
        f.seek(SeekFrom::Start(self.base + off))
            .map_err(|e| format!("seek: {e}"))?;
        f.read_exact(buf)
            .map_err(|e| format!("read at {:#x}: {e}", self.base + off))
    }

    /// Read up to `buf.len()` bytes from `off`, clipped at the window end;
    /// returns how many were read.
    pub fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<usize, String> {
        if off >= self.len {
            return Ok(0);
        }
        let n = buf.len().min((self.len - off) as usize);
        self.read_exact_at(off, &mut buf[..n])?;
        Ok(n)
    }

    pub fn read_vec(&self, off: u64, len: usize) -> Result<Vec<u8>, String> {
        let mut v = vec![0; len];
        self.read_exact_at(off, &mut v)?;
        Ok(v)
    }
}

pub(crate) fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

pub(crate) fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

pub(crate) fn u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

pub(crate) fn u16be(b: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([b[o], b[o + 1]])
}

pub(crate) fn u32be(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}

pub(crate) fn u64be(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes(b[o..o + 8].try_into().unwrap())
}

/// A fixed-size ASCII field up to its first NUL.
pub(crate) fn ascii(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    b[..end]
        .iter()
        .map(|&c| {
            if c.is_ascii_graphic() || c == b' ' {
                c as char
            } else {
                '?'
            }
        })
        .collect()
}

/// UTF-16LE text up to its first NUL unit.
pub(crate) fn utf16le(b: &[u8]) -> String {
    let units: Vec<u16> = b
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .take_while(|&u| u != 0)
        .collect();
    String::from_utf16_lossy(&units)
}

pub(crate) fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_address_from_their_own_zero() {
        let s = Source::from_vec((0u8..=255).collect());
        let a = s.slice(16, 32).unwrap();
        let b = a.slice(8, 8).unwrap();
        assert_eq!(b.base(), 24);
        assert_eq!(b.read_vec(0, 4).unwrap(), vec![24, 25, 26, 27]);
        assert!(b.read_vec(6, 4).is_err());
        assert!(a.slice(30, 4).is_err());
        let mut buf = [0u8; 8];
        assert_eq!(b.read_at(5, &mut buf).unwrap(), 3);
    }

    #[test]
    fn text_fields() {
        assert_eq!(ascii(b"CTR-P-AQEE\0\0\0"), "CTR-P-AQEE");
        let mut w = Vec::new();
        for u in "Zelda".encode_utf16() {
            w.extend_from_slice(&u.to_le_bytes());
        }
        w.extend_from_slice(&[0, 0, b'x', 0]);
        assert_eq!(utf16le(&w), "Zelda");
        assert_eq!(align_up(0x61, 0x40), 0x80);
        assert_eq!(align_up(0x80, 0x40), 0x80);
    }
}
