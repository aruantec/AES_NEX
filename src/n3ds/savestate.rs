//! 3DS savestates (`N3ds::save_state` / `load_state`).
//!
//! Layout: the magic, the format version, a fingerprint of the title, a
//! CRC-32 and the length of the payload, then the payload: the kernel
//! side (`kernel::snapshot`: cores, kernel, services, clocks), the
//! PICA200 registers and tables, the touch point, and physical memory.
//! Memory is stored in 1 MiB chunks, all-zero chunks as one byte, the
//! rest deflated (in parallel). The pictures on both screens come from
//! memory and the LCD registers, so a loaded state shows the frame that
//! was on screen when it was saved.
//!
//! Loading parses and checks everything before the running machine is
//! touched; a refused state leaves it as it was.

use super::console::N3ds;
use super::gpu::Pica;
use super::mem::PhysMem;
use aruan_snap::{Reader, Writer};
use flate2::{Compression, Crc, Decompress, FlushDecompress, Status};
use std::io::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAGIC: &[u8; 8] = b"AX3DSST1";
const FORMAT: u32 = 1;
const HEADER: usize = 8 + 4 + 8 + 4 + 8;
const CHUNK: usize = 1 << 20;

/// Runs `job(i)` for `i in 0..n` on all hardware threads.
fn parallel<F: Fn(usize) + Sync>(n: usize, job: F) {
    let threads = std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(n)
        .max(1);
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            job(i);
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(work);
        }
        work();
    });
}

/// One memory region as zero-chunk flags and deflated chunks.
fn save_region(w: &mut Writer, data: &[u8]) {
    let chunks: Vec<&[u8]> = data.chunks(CHUNK).collect();
    let out: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
        chunks.iter().map(|_| std::sync::Mutex::new(None)).collect();
    parallel(chunks.len(), |i| {
        let c = chunks[i];
        if c.iter().all(|&b| b == 0) {
            return;
        }
        let mut e = flate2::write::DeflateEncoder::new(
            Vec::with_capacity(c.len() / 4),
            Compression::fast(),
        );
        let _ = e.write_all(c);
        let z = e.finish().unwrap_or_default();
        *out[i].lock().unwrap() = Some(z);
    });
    w.u64(data.len() as u64);
    w.u32(chunks.len() as u32);
    for o in out {
        match o.into_inner().unwrap() {
            None => w.u8(0),
            Some(z) => {
                w.u8(1);
                w.bytes(&z);
            }
        }
    }
}

/// A region `save_region` wrote, decompressed into a new buffer of
/// `len` bytes.
fn load_region(r: &mut Reader, len: usize) -> Result<Vec<u8>, String> {
    if r.u64()? != len as u64 {
        return Err("savestate memory size differs".into());
    }
    let n = r.u32()? as usize;
    if n != len.div_ceil(CHUNK) {
        return Err("savestate memory layout differs".into());
    }
    let mut packed: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
    for _ in 0..n {
        packed.push(match r.u8()? {
            0 => None,
            1 => Some(r.bytes()?),
            _ => return Err("savestate memory chunk is corrupt".into()),
        });
    }
    let mut out = vec![0u8; len];
    let parts: Vec<std::sync::Mutex<&mut [u8]>> =
        out.chunks_mut(CHUNK).map(std::sync::Mutex::new).collect();
    let failed = std::sync::atomic::AtomicBool::new(false);
    parallel(n, |i| {
        let Some(z) = &packed[i] else {
            return;
        };
        let mut guard = parts[i].lock().unwrap();
        let dst: &mut [u8] = &mut guard;
        let mut d = Decompress::new(false);
        let ok = matches!(
            d.decompress(z, dst, FlushDecompress::Finish),
            Ok(Status::StreamEnd)
        ) && d.total_out() as usize == dst.len()
            && d.total_in() as usize == z.len();
        if !ok {
            failed.store(true, Ordering::Relaxed);
        }
    });
    drop(parts);
    if failed.load(Ordering::Relaxed) {
        return Err("savestate memory chunk is corrupt".into());
    }
    Ok(out)
}

fn regions(m: &PhysMem) -> [&[u8]; 4] {
    [&m.fcram, &m.vram, &m.dsp, &m.axi]
}

/// FNV-1a over the title's identity: a state only loads into the title
/// that made it.
fn fingerprint(n: &N3ds) -> u64 {
    let i = &n.sys.k.info;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let bytes = i
        .program_id
        .to_le_bytes()
        .into_iter()
        .chain(i.product_code.bytes())
        .chain([0])
        .chain(i.name.bytes());
    for b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl N3ds {
    /// The whole machine: cores, kernel, services, GPU, memory and the
    /// picture on screen. Save data on the host is not included.
    pub fn save_state(&self) -> Vec<u8> {
        let mut p = Writer::new();
        let mut k = Writer::new();
        self.sys.save_state(&mut k);
        p.bytes(&k.buf);
        let mut g = Writer::new();
        self.sys.gx.pica.save(&mut g);
        p.bytes(&g.buf);
        p.bool(self.touch.is_some());
        let (x, y) = self.touch.unwrap_or((0, 0));
        p.u16(x);
        p.u16(y);
        for r in regions(&self.sys.k.mem.phys) {
            save_region(&mut p, r);
        }
        let mut crc = Crc::new();
        crc.update(&p.buf);
        let mut out = Vec::with_capacity(HEADER + p.buf.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT.to_le_bytes());
        out.extend_from_slice(&fingerprint(self).to_le_bytes());
        out.extend_from_slice(&crc.sum().to_le_bytes());
        out.extend_from_slice(&(p.buf.len() as u64).to_le_bytes());
        out.extend_from_slice(&p.buf);
        out
    }

    /// Load a state from `save_state`. A state of another title, of a
    /// different format or a damaged one is refused and the machine is
    /// left as it was. The screens show the saved picture at once.
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < HEADER || &data[..8] != MAGIC {
            return Err("not a 3DS savestate".into());
        }
        let word = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        let dword = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
        if word(8) != FORMAT {
            return Err("unsupported 3DS savestate version".into());
        }
        if dword(12) != fingerprint(self) {
            return Err("savestate is from another game".into());
        }
        let payload = &data[HEADER..];
        if dword(24) != payload.len() as u64 {
            return Err("savestate truncated".into());
        }
        let mut crc = Crc::new();
        crc.update(payload);
        if crc.sum() != word(20) {
            return Err("savestate is corrupt (checksum mismatch)".into());
        }

        let mut r = Reader::new(payload);
        let kernel = r.bytes()?;
        let mut kr = Reader::new(&kernel);
        let restored = self.sys.read_state(&mut kr)?;
        if kr.remaining() != 0 {
            return Err("savestate: kernel state has extra bytes".into());
        }
        let gpu = r.bytes()?;
        {
            let mut scratch = Pica::with_threads(1);
            let mut gr = Reader::new(&gpu);
            scratch.load(&mut gr)?;
            if gr.remaining() != 0 {
                return Err("savestate: GPU state has extra bytes".into());
            }
        }
        let touched = r.bool()?;
        let touch = (r.u16()?, r.u16()?);
        let phys = &self.sys.k.mem.phys;
        let lens = regions(phys).map(|m| m.len());
        let mut mem = Vec::with_capacity(4);
        for len in lens {
            mem.push(load_region(&mut r, len)?);
        }
        if r.remaining() != 0 {
            return Err("savestate has extra bytes".into());
        }

        // Everything checked: apply. Memory keeps its host buffers (the
        // cores' fast-memory table and the GPU point into them).
        let phys = &mut self.sys.k.mem.phys;
        for (dst, src) in [
            &mut phys.fcram,
            &mut phys.vram,
            &mut phys.dsp,
            &mut phys.axi,
        ]
        .into_iter()
        .zip(&mem)
        {
            dst.copy_from_slice(src);
        }
        drop(mem);
        let keyboard = self.apt().keyboard_text.clone();
        self.sys.apply_state(restored);
        self.apt().keyboard_text = keyboard;
        let _ = self.sys.gx.pica.load(&mut Reader::new(&gpu));
        self.touch = touched.then_some(touch);
        Ok(())
    }

    fn apt(&mut self) -> &mut crate::n3ds::kernel::hle::apt::Apt {
        let i = self.sys.services.apt;
        self.sys.services.get_mut(i)
    }
}
