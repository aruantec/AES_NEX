//! 3DS physical memory (3dbrew "Memory layout"): FCRAM (128 MiB on the
//! original 3DS, 256 MiB on the New 3DS), VRAM (6 MiB), DSP RAM (512 KiB)
//! and AXI WRAM (512 KiB). Each region is one contiguous host buffer that
//! stays at a fixed host address for the life of the machine — the CPU's
//! fastmem page table and the GPU point straight into it.
//!
//! Physical addresses:
//! - `0x1800_0000..0x1860_0000` VRAM
//! - `0x1FF0_0000..0x1FF8_0000` DSP RAM
//! - `0x1FF8_0000..0x2000_0000` AXI WRAM
//! - `0x2000_0000..0x2800_0000` FCRAM (`..0x3000_0000` on the New 3DS)

use aruan_snap::{Reader, Writer};

pub const VRAM_BASE: u32 = 0x1800_0000;
pub const VRAM_SIZE: usize = 0x60_0000;
pub const DSP_BASE: u32 = 0x1FF0_0000;
pub const DSP_SIZE: usize = 0x8_0000;
pub const AXI_BASE: u32 = 0x1FF8_0000;
pub const AXI_SIZE: usize = 0x8_0000;
pub const FCRAM_BASE: u32 = 0x2000_0000;
pub const FCRAM_SIZE: usize = 0x800_0000;
pub const FCRAM_SIZE_NEW: usize = 0x1000_0000;

/// Which physical region an address falls in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Vram,
    Dsp,
    Axi,
    Fcram,
}

pub struct PhysMem {
    pub vram: Box<[u8]>,
    pub dsp: Box<[u8]>,
    pub axi: Box<[u8]>,
    pub fcram: Box<[u8]>,
}

impl PhysMem {
    /// `new_3ds` selects the 256 MiB FCRAM.
    pub fn new(new_3ds: bool) -> PhysMem {
        let fc = if new_3ds { FCRAM_SIZE_NEW } else { FCRAM_SIZE };
        PhysMem {
            vram: vec![0; VRAM_SIZE].into_boxed_slice(),
            dsp: vec![0; DSP_SIZE].into_boxed_slice(),
            axi: vec![0; AXI_SIZE].into_boxed_slice(),
            fcram: vec![0; fc].into_boxed_slice(),
        }
    }

    /// The region holding `paddr` and the offset in it.
    #[inline]
    pub fn locate(&self, paddr: u32) -> Option<(Region, usize)> {
        let p = paddr as usize;
        let rel = |base: u32, size: usize| p.checked_sub(base as usize).filter(|&o| o < size);
        if let Some(o) = rel(FCRAM_BASE, self.fcram.len()) {
            return Some((Region::Fcram, o));
        }
        if let Some(o) = rel(VRAM_BASE, VRAM_SIZE) {
            return Some((Region::Vram, o));
        }
        if let Some(o) = rel(AXI_BASE, AXI_SIZE) {
            return Some((Region::Axi, o));
        }
        rel(DSP_BASE, DSP_SIZE).map(|o| (Region::Dsp, o))
    }

    fn region(&self, r: Region) -> &[u8] {
        match r {
            Region::Vram => &self.vram,
            Region::Dsp => &self.dsp,
            Region::Axi => &self.axi,
            Region::Fcram => &self.fcram,
        }
    }

    fn region_mut(&mut self, r: Region) -> &mut [u8] {
        match r {
            Region::Vram => &mut self.vram,
            Region::Dsp => &mut self.dsp,
            Region::Axi => &mut self.axi,
            Region::Fcram => &mut self.fcram,
        }
    }

    /// `len` bytes at `paddr`, None when the range leaves its region.
    pub fn slice(&self, paddr: u32, len: usize) -> Option<&[u8]> {
        let (r, o) = self.locate(paddr)?;
        self.region(r).get(o..o.checked_add(len)?)
    }

    pub fn slice_mut(&mut self, paddr: u32, len: usize) -> Option<&mut [u8]> {
        let (r, o) = self.locate(paddr)?;
        self.region_mut(r).get_mut(o..o.checked_add(len)?)
    }

    /// Host pointer of `paddr` (fastmem page tables, the GPU).
    pub fn host_ptr(&mut self, paddr: u32) -> Option<*mut u8> {
        let (r, o) = self.locate(paddr)?;
        Some(unsafe { self.region_mut(r).as_mut_ptr().add(o) })
    }

    pub fn read8(&self, paddr: u32) -> u8 {
        self.slice(paddr, 1).map_or(0, |s| s[0])
    }

    pub fn read16(&self, paddr: u32) -> u16 {
        self.slice(paddr, 2).map_or(0, |s| u16::from_le_bytes([s[0], s[1]]))
    }

    pub fn read32(&self, paddr: u32) -> u32 {
        self.slice(paddr, 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub fn write8(&mut self, paddr: u32, v: u8) {
        if let Some(s) = self.slice_mut(paddr, 1) {
            s[0] = v;
        }
    }

    pub fn write16(&mut self, paddr: u32, v: u16) {
        if let Some(s) = self.slice_mut(paddr, 2) {
            s.copy_from_slice(&v.to_le_bytes());
        }
    }

    pub fn write32(&mut self, paddr: u32, v: u32) {
        if let Some(s) = self.slice_mut(paddr, 4) {
            s.copy_from_slice(&v.to_le_bytes());
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.vram);
        w.bytes(&self.dsp);
        w.bytes(&self.axi);
        w.bytes(&self.fcram);
    }

    /// Contents only — the buffers keep their host addresses.
    pub fn load(&mut self, r: &mut Reader) -> aruan_snap::Result<()> {
        r.bytes_into(&mut self.vram)?;
        r.bytes_into(&mut self.dsp)?;
        r.bytes_into(&mut self.axi)?;
        r.bytes_into(&mut self.fcram)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_map_and_bounds() {
        let mut m = PhysMem::new(false);
        m.write32(VRAM_BASE + 0x10, 0xDEAD_BEEF);
        assert_eq!(m.read32(VRAM_BASE + 0x10), 0xDEAD_BEEF);
        assert_eq!(m.locate(FCRAM_BASE + 0x7FF_FFFF), Some((Region::Fcram, 0x7FF_FFFF)));
        assert_eq!(m.locate(FCRAM_BASE + 0x800_0000), None, "128 MiB on the original 3DS");
        assert!(PhysMem::new(true).locate(FCRAM_BASE + 0x800_0000).is_some());
        assert_eq!(m.locate(AXI_BASE), Some((Region::Axi, 0)));
        assert_eq!(m.locate(DSP_BASE + 4), Some((Region::Dsp, 4)));
        assert!(m.slice(VRAM_BASE + VRAM_SIZE as u32 - 2, 4).is_none(), "no straddling");
    }
}
