//! Virtual -> physical translation: segment decode for the three
//! operating modes in 32- and 64-bit addressing, the 32-entry joint
//! TLB, and a small per-page translation cache in front of it.

use crate::{Exc, MICRO_SLOTS, Vr4300, status};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Access {
    Fetch,
    Load,
    Store,
}

/// Where an address lands before the TLB.
enum Seg {
    /// Unmapped: the physical address.
    Direct(u32),
    /// Goes through the TLB.
    Mapped,
    /// Not accessible in this mode.
    Bad,
}

impl Vr4300 {
    /// Drop every cached translation (TLB writes, ASID or mode changes).
    #[inline]
    pub(crate) fn flush_micro(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            // Wrapped: stale slots could alias the new epoch.
            for m in self.micro_r.iter_mut().chain(self.micro_w.iter_mut()) {
                m.epoch = 0;
            }
            self.epoch = 1;
        }
    }

    /// Translate a virtual address for an access, raising the matching
    /// exception on failure. Alignment is checked by the caller.
    #[inline(always)]
    pub(crate) fn translate(&mut self, va: u64, acc: Access) -> Result<u32, Exc> {
        let va = if self.addr64 {
            va
        } else {
            va as i32 as i64 as u64
        };
        // Kernel KSEG0/KSEG1 (and CKSEG0/1): the overwhelmingly common
        // case on the N64.
        if self.ring == 0 && (va >> 30) == 0x3_FFFF_FFFE {
            return Ok(va as u32 & 0x1FFF_FFFF);
        }
        let store = acc == Access::Store;
        let slot = ((va >> 12) as usize) & (MICRO_SLOTS - 1);
        let tag = va >> 12;
        let m = if store {
            &self.micro_w[slot]
        } else {
            &self.micro_r[slot]
        };
        if m.epoch == self.epoch && m.tag == tag {
            return Ok(m.pbase | (va as u32 & 0xFFF));
        }
        self.translate_slow(va, acc, slot, tag)
    }

    #[inline(never)]
    fn translate_slow(&mut self, va: u64, acc: Access, slot: usize, tag: u64) -> Result<u32, Exc> {
        let store = acc == Access::Store;
        let pa = match self.segment(va) {
            Seg::Direct(pa) => pa,
            Seg::Bad => return Err(Exc::AddrErr { va, store }),
            Seg::Mapped => self.tlb_translate(va, store)?,
        };
        let m = if store {
            &mut self.micro_w[slot]
        } else {
            &mut self.micro_r[slot]
        };
        m.tag = tag;
        m.epoch = self.epoch;
        m.pbase = pa & !0xFFF;
        Ok(pa)
    }

    fn segment(&self, va: u64) -> Seg {
        let erl = self.status & status::ERL != 0;
        if !self.addr64 {
            let a = va as u32;
            return match self.ring {
                0 => match a >> 29 {
                    0..=3 if erl => Seg::Direct(a),
                    0..=3 => Seg::Mapped,
                    4 | 5 => Seg::Direct(a & 0x1FFF_FFFF),
                    _ => Seg::Mapped,
                },
                1 => {
                    if a < 0x8000_0000 || (0xC000_0000..0xE000_0000).contains(&a) {
                        Seg::Mapped
                    } else {
                        Seg::Bad
                    }
                }
                _ => {
                    if a < 0x8000_0000 {
                        Seg::Mapped
                    } else {
                        Seg::Bad
                    }
                }
            };
        }
        let r = va >> 62;
        let low = va & 0x3FFF_FFFF_FFFF_FFFF;
        match self.ring {
            0 => match r {
                0 if va < 1 << 40 => {
                    if erl && va < 1 << 32 {
                        Seg::Direct(va as u32)
                    } else {
                        Seg::Mapped
                    }
                }
                1 if low < 1 << 40 => Seg::Mapped,
                2 => {
                    // xkphys: bits 61:59 select the cache attribute;
                    // only a 32-bit physical address is legal.
                    if (va >> 32) & 0x07FF_FFFF == 0 {
                        Seg::Direct(va as u32)
                    } else {
                        Seg::Bad
                    }
                }
                3 => {
                    if va >= 0xFFFF_FFFF_8000_0000 {
                        match (va as u32) >> 29 {
                            4 | 5 => Seg::Direct(va as u32 & 0x1FFF_FFFF),
                            _ => Seg::Mapped,
                        }
                    } else if low < 0xFF_8000_0000 {
                        Seg::Mapped
                    } else {
                        Seg::Bad
                    }
                }
                _ => Seg::Bad,
            },
            1 => {
                if (r <= 1 && low < 1 << 40)
                    || (0xFFFF_FFFF_C000_0000..0xFFFF_FFFF_E000_0000).contains(&va)
                {
                    Seg::Mapped
                } else {
                    Seg::Bad
                }
            }
            _ => {
                if va < 1 << 40 {
                    Seg::Mapped
                } else {
                    Seg::Bad
                }
            }
        }
    }

    /// Index of the entry matching `va` (with EntryHi's ASID).
    #[inline]
    pub(crate) fn tlb_match(&self, va: u64, asid: u8) -> Option<usize> {
        self.tlb
            .iter()
            .position(|e| (va & e.cmp) == e.vpn && (e.global || e.hi as u8 == asid))
    }

    fn tlb_translate(&mut self, va: u64, store: bool) -> Result<u32, Exc> {
        let Some(i) = self.tlb_match(va, self.entryhi as u8) else {
            return Err(Exc::TlbMiss {
                va,
                store,
                xtlb: self.addr64,
            });
        };
        let e = &self.tlb[i];
        let lo = if va & e.select != 0 { e.lo[1] } else { e.lo[0] };
        if lo & 2 == 0 {
            return Err(Exc::TlbInvalid { va, store });
        }
        if store && lo & 4 == 0 {
            return Err(Exc::TlbMod { va });
        }
        let off = e.select - 1;
        let pfn = ((lo >> 6) & 0xF_FFFF) << 12;
        Ok(((pfn & !off) | (va & off)) as u32)
    }

    /// Public translation probe for debuggers/HLE: `None` if the access
    /// would fault (no state is changed).
    pub fn virt_to_phys(&self, va: u64) -> Option<u32> {
        let va = if self.addr64 {
            va
        } else {
            va as i32 as i64 as u64
        };
        match self.segment(va) {
            Seg::Direct(pa) => Some(pa),
            Seg::Bad => None,
            Seg::Mapped => {
                let i = self.tlb_match(va, self.entryhi as u8)?;
                let e = &self.tlb[i];
                let lo = if va & e.select != 0 { e.lo[1] } else { e.lo[0] };
                if lo & 2 == 0 {
                    return None;
                }
                let off = e.select - 1;
                let pfn = ((lo >> 6) & 0xF_FFFF) << 12;
                Some(((pfn & !off) | (va & off)) as u32)
            }
        }
    }

    // TLB instructions.

    pub(crate) fn tlbr(&mut self) {
        let e = self.tlb[(self.index & 31) as usize];
        self.pagemask = e.mask;
        self.entryhi = e.hi;
        let g = e.global as u64;
        self.entrylo0 = e.lo[0] | g;
        self.entrylo1 = e.lo[1] | g;
        self.flush_micro();
    }

    pub(crate) fn tlb_write(&mut self, i: usize) {
        let mask = self.pagemask;
        let e = &mut self.tlb[i & 31];
        e.mask = mask;
        e.hi = self.entryhi & 0xC000_00FF_FFFF_E0FF & !(mask as u64);
        e.global = self.entrylo0 & self.entrylo1 & 1 != 0;
        e.lo = [self.entrylo0 & !1, self.entrylo1 & !1];
        e.derive();
        self.flush_micro();
    }

    pub(crate) fn tlbp(&mut self) {
        let hi = self.entryhi;
        match self.tlb_match(hi, hi as u8) {
            Some(i) => self.index = i as u32,
            None => self.index |= 0x8000_0000,
        }
    }
}
