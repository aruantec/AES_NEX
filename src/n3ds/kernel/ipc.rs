//! IPC messages (3dbrew "IPC"): the command header, normal parameters and
//! translate parameters (handles, calling PID, static buffers, mapped
//! buffers), decoded from the sender's command buffer and encoded into
//! the reply.
//!
//! Services are emulated in the kernel's own address space, so buffers
//! are not copied or remapped on the way in: a service reads and writes
//! the application's memory directly at the addresses the descriptors
//! give. Static buffers a service sends back are copied into the
//! receiving thread's static buffers set up at TLS+0x180.

use super::object::ObjId;

/// Command header word.
pub const fn header(cmd: u16, normal: u32, translate: u32) -> u32 {
    (cmd as u32) << 16 | (normal & 0x3F) << 6 | (translate & 0x3F)
}

/// A decoded translate parameter of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum In {
    /// Handles (already resolved to objects; None = handle value 0 or
    /// invalid). `moved` = the sender gave them up.
    Handles {
        moved: bool,
        objs: Vec<Option<ObjId>>,
    },
    /// The kernel filled in the sender's process id.
    Pid(u32),
    /// Static buffer: data at `addr` in the sender, `size` bytes.
    Static { index: u8, addr: u32, size: u32 },
    /// Mapped buffer with permission bits (1 read, 2 write).
    Mapped { perm: u8, addr: u32, size: u32 },
    /// PXI buffer descriptor (type 2/3).
    Pxi { index: u8, addr: u32, size: u32 },
}

/// A request as the service sees it.
#[derive(Clone, Debug)]
pub struct Request {
    pub header: u32,
    /// The raw 64 command words.
    pub raw: [u32; 64],
    pub normal: Vec<u32>,
    pub translate: Vec<In>,
}

impl Request {
    pub fn command(&self) -> u16 {
        (self.header >> 16) as u16
    }

    /// Normal parameter `i` (0 when absent).
    pub fn p(&self, i: usize) -> u32 {
        self.normal.get(i).copied().unwrap_or(0)
    }

    pub fn p64(&self, i: usize) -> u64 {
        self.p(i) as u64 | (self.p(i + 1) as u64) << 32
    }

    /// The `n`-th static buffer descriptor's (addr, size).
    pub fn static_buf(&self, n: usize) -> Option<(u32, u32)> {
        self.translate
            .iter()
            .filter_map(|t| match t {
                In::Static { addr, size, .. } => Some((*addr, *size)),
                _ => None,
            })
            .nth(n)
    }

    /// The `n`-th mapped buffer's (addr, size).
    pub fn mapped_buf(&self, n: usize) -> Option<(u32, u32)> {
        self.translate
            .iter()
            .filter_map(|t| match t {
                In::Mapped { addr, size, .. } => Some((*addr, *size)),
                _ => None,
            })
            .nth(n)
    }

    /// The `n`-th handle passed in.
    pub fn handle(&self, n: usize) -> Option<ObjId> {
        self.translate
            .iter()
            .flat_map(|t| match t {
                In::Handles { objs, .. } => objs.clone(),
                _ => Vec::new(),
            })
            .nth(n)
            .flatten()
    }
}

/// Decode a command buffer. `resolve` maps a handle value to an object;
/// `pid` is the sender's process id.
pub fn decode(raw: [u32; 64], pid: u32, mut resolve: impl FnMut(u32) -> Option<ObjId>) -> Request {
    let header = raw[0];
    let n = ((header >> 6) & 0x3F) as usize;
    let t = (header & 0x3F) as usize;
    let normal = raw[1..1 + n.min(63)].to_vec();
    let mut translate = Vec::new();
    let end = (1 + n + t).min(64);
    let mut i = 1 + n;
    while i < end {
        let d = raw[i];
        i += 1;
        if d & 8 != 0 {
            let addr = raw.get(i).copied().unwrap_or(0);
            i += 1;
            translate.push(In::Mapped {
                perm: ((d >> 1) & 3) as u8,
                addr,
                size: d >> 4,
            });
            continue;
        }
        match (d >> 1) & 7 {
            0 => {
                let count = (d >> 26) as usize + 1;
                if d & 0x20 != 0 {
                    translate.push(In::Pid(pid));
                    i += count;
                } else {
                    let objs = (0..count)
                        .map(|k| raw.get(i + k).copied().unwrap_or(0))
                        .map(|h| if h == 0 { None } else { resolve(h) })
                        .collect();
                    translate.push(In::Handles {
                        moved: d & 0x10 != 0,
                        objs,
                    });
                    i += count;
                }
            }
            1 => {
                let addr = raw.get(i).copied().unwrap_or(0);
                i += 1;
                translate.push(In::Static {
                    index: ((d >> 10) & 0xF) as u8,
                    addr,
                    size: d >> 14,
                });
            }
            2 | 3 => {
                let addr = raw.get(i).copied().unwrap_or(0);
                i += 1;
                translate.push(In::Pxi {
                    index: ((d >> 4) & 0xF) as u8,
                    addr,
                    size: d >> 8,
                });
            }
            _ => {}
        }
    }
    Request {
        header,
        raw,
        normal,
        translate,
    }
}

/// Handle values the sender moved (to close on its side).
pub fn moved_handles(raw: &[u32; 64]) -> Vec<u32> {
    let header = raw[0];
    let n = ((header >> 6) & 0x3F) as usize;
    let end = (1 + n + (header & 0x3F) as usize).min(64);
    let mut out = Vec::new();
    let mut i = 1 + n;
    while i < end {
        let d = raw[i];
        i += 1;
        if d & 8 != 0 || (d >> 1) & 7 != 0 {
            i += 1;
            continue;
        }
        let count = (d >> 26) as usize + 1;
        if d & 0x30 == 0x10 {
            out.extend(
                raw[i..(i + count).min(64)]
                    .iter()
                    .filter(|&&h| h != 0 && h < 0xFFFF_8000),
            );
        }
        i += count;
    }
    out
}

/// A translate parameter of a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Out {
    /// Copy handles to these objects into the client.
    Copy(Vec<ObjId>),
    /// Move: the service gives up its reference.
    Move(Vec<ObjId>),
    /// Copy `data` into the client's static buffer `index`.
    Static { index: u8, data: Vec<u8> },
    /// Echo a mapped buffer descriptor back.
    Mapped { perm: u8, addr: u32, size: u32 },
    /// A raw word pair (descriptor, value) written as-is.
    Raw(u32, u32),
}

/// A reply under construction.
#[derive(Clone, Debug, Default)]
pub struct Reply {
    pub cmd: u16,
    pub normal: Vec<u32>,
    pub translate: Vec<Out>,
}

impl Reply {
    /// Reply to `req` with result code `res`.
    pub fn new(req: &Request, res: u32) -> Reply {
        Reply {
            cmd: req.command(),
            normal: vec![res],
            translate: Vec::new(),
        }
    }

    pub fn ok(req: &Request) -> Reply {
        Self::new(req, 0)
    }

    pub fn push(&mut self, v: u32) -> &mut Self {
        self.normal.push(v);
        self
    }

    pub fn push64(&mut self, v: u64) -> &mut Self {
        self.normal.push(v as u32);
        self.normal.push((v >> 32) as u32);
        self
    }

    pub fn copy(&mut self, objs: Vec<ObjId>) -> &mut Self {
        self.translate.push(Out::Copy(objs));
        self
    }

    pub fn moved(&mut self, objs: Vec<ObjId>) -> &mut Self {
        self.translate.push(Out::Move(objs));
        self
    }

    pub fn static_buf(&mut self, index: u8, data: Vec<u8>) -> &mut Self {
        self.translate.push(Out::Static { index, data });
        self
    }

    pub fn mapped(&mut self, perm: u8, addr: u32, size: u32) -> &mut Self {
        self.translate.push(Out::Mapped { perm, addr, size });
        self
    }

    pub fn result(&self) -> u32 {
        self.normal.first().copied().unwrap_or(0)
    }

    pub fn set_result(&mut self, r: u32) {
        if self.normal.is_empty() {
            self.normal.push(r);
        } else {
            self.normal[0] = r;
        }
    }
}

/// Words a reply's translate parameters take.
pub fn translate_words(t: &[Out]) -> u32 {
    t.iter()
        .map(|o| match o {
            Out::Copy(v) | Out::Move(v) => 1 + v.len() as u32,
            _ => 2,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_every_descriptor_kind() {
        let mut raw = [0u32; 64];
        raw[0] = header(0x0803, 2, 11);
        raw[1] = 7;
        raw[2] = 9;
        raw[3] = 0x20; // calling pid
        raw[4] = 0;
        raw[5] = 1 << 26 | 0x10; // move two handles
        raw[6] = 0x1234;
        raw[7] = 0;
        raw[8] = 5 << 14 | 3 << 10 | 2; // static #3, 5 bytes
        raw[9] = 0x0800_0000;
        raw[10] = 0x40 << 4 | 0xC; // mapped write
        raw[11] = 0x0900_0000;
        raw[12] = 0x10 << 8 | 1 << 4 | 4; // pxi
        raw[13] = 0x0A00_0000;
        let r = decode(raw, 0x26, |h| (h == 0x1234).then_some(77));
        assert_eq!(r.command(), 0x0803);
        assert_eq!(r.normal, vec![7, 9]);
        assert_eq!(
            r.translate,
            vec![
                In::Pid(0x26),
                In::Handles {
                    moved: true,
                    objs: vec![Some(77), None]
                },
                In::Static {
                    index: 3,
                    addr: 0x0800_0000,
                    size: 5
                },
                In::Mapped {
                    perm: 2,
                    addr: 0x0900_0000,
                    size: 0x40
                },
                In::Pxi {
                    index: 1,
                    addr: 0x0A00_0000,
                    size: 0x10
                },
            ]
        );
        assert_eq!(r.handle(0), Some(77));
        assert_eq!(r.static_buf(0), Some((0x0800_0000, 5)));
        assert_eq!(r.mapped_buf(0), Some((0x0900_0000, 0x40)));
    }

    #[test]
    fn reply_sizes() {
        let mut raw = [0u32; 64];
        raw[0] = header(0x13, 1, 2);
        let req = decode(raw, 1, |_| None);
        let mut r = Reply::ok(&req);
        r.push(3).copy(vec![1, 2]).static_buf(0, vec![1, 2, 3]);
        assert_eq!(r.normal, vec![0, 3]);
        assert_eq!(translate_words(&r.translate), 3 + 2);
        assert_eq!(header(0x13, 2, 5), 0x0013_0085);
    }
}
