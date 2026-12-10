//! LWC2 / SWC2: vector loads and stores between DMEM and the vector
//! registers. DMEM addresses wrap at 4 KiB; the byte patterns of the
//! packed, transposed and rotated forms follow the hardware's 128-bit
//! DMEM port (accesses rotate inside an aligned 16-byte window).

use super::vector::VectorUnit;

const MASK: u32 = 0xFFF;

/// Address scale (log2) of the 7-bit signed offset per sub-opcode.
#[inline(always)]
fn scale(sub: u32) -> u32 {
    match sub {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        6 | 7 => 3,
        _ => 4,
    }
}

#[inline(always)]
fn address(op: u32, base: u32) -> u32 {
    let sub = (op >> 11) & 31;
    let off = (((op & 0x7F) as i32) << 25) >> 25;
    base.wrapping_add((off << scale(sub)) as u32)
}

/// Execute an LWC2 instruction; `base` is the value of the base GPR.
pub fn load(vu: &mut VectorUnit, dmem: &[u8; 4096], op: u32, base: u32) {
    let sub = (op >> 11) & 31;
    let vt = ((op >> 16) & 31) as usize;
    let e = ((op >> 7) & 15) as usize;
    let addr = address(op, base);
    let rd = |a: u32| dmem[(a & MASK) as usize];
    match sub {
        // LBV / LSV / LLV / LDV: up to 1/2/4/8 bytes, no wrap inside the register.
        0..=3 => {
            let n = 1usize << sub;
            for i in 0..n.min(16 - e) {
                vu.set_byte(vt, e + i, rd(addr.wrapping_add(i as u32)));
            }
        }
        // LQV: up to the next 16-byte boundary.
        4 => {
            let n = 16 - (addr & 15) as usize;
            for i in 0..n.min(16 - e) {
                vu.set_byte(vt, e + i, rd(addr.wrapping_add(i as u32)));
            }
        }
        // LRV: the bytes below the address, right-aligned in the register.
        5 => {
            let n = (addr & 15) as usize;
            let start = addr & !15;
            for i in (16 - n)..16 {
                if e + i > 15 {
                    break;
                }
                vu.set_byte(vt, e + i, rd(start + (i - (16 - n)) as u32));
            }
        }
        // LPV / LUV / LHV: eight bytes into the upper bits of each lane.
        6..=8 => {
            let (shift, step) = match sub {
                6 => (8, 1),
                7 => (7, 1),
                _ => (7, 2),
            };
            let aligned = addr & !7;
            let mis = (addr & 7) as usize;
            for i in 0..8usize {
                let off = (16 - e + i * step + mis) & 15;
                let b = rd(aligned + off as u32) as u16;
                vu.regs[vt][i] = b << shift;
            }
        }
        // LFV: four bytes, every fourth, into half the register.
        9 => {
            let aligned = addr & !7;
            let mis = (addr & 7) as usize;
            let pick = |k: usize| (rd(aligned + (k & 15) as u32) as u16) << 7;
            let tmp: [u16; 8] = [
                pick(mis + e),
                pick(mis + 4 + 16 - e),
                pick(mis + 8 + 16 - e),
                pick(mis + 12 + 16 - e),
                pick(mis + 8 + 16 - e),
                pick(mis + 12 + 16 - e),
                pick(mis + 16 - e),
                pick(mis + 4 + 16 - e),
            ];
            let end = (e + 8).min(16);
            for b in e..end {
                let w = tmp[b >> 1];
                let v = if b & 1 == 0 { (w >> 8) as u8 } else { w as u8 };
                vu.set_byte(vt, b, v);
            }
        }
        // LWV does not exist: the register is left unchanged.
        10 => {}
        // LTV: one lane into each of eight consecutive registers.
        11 => {
            let group = vt & !7;
            let aligned = addr & !7;
            let odd = (addr & 8) as usize;
            for i in 0..8usize {
                let r = group + (((e >> 1) + i) & 7);
                let hi = rd(aligned + ((odd + e + i * 2) & 15) as u32);
                let lo = rd(aligned + ((odd + e + i * 2 + 1) & 15) as u32);
                vu.regs[r][i] = ((hi as u16) << 8) | lo as u16;
            }
        }
        _ => {}
    }
}

/// Execute an SWC2 instruction.
pub fn store(vu: &VectorUnit, dmem: &mut [u8; 4096], op: u32, base: u32) {
    let sub = (op >> 11) & 31;
    let vt = ((op >> 16) & 31) as usize;
    let e = ((op >> 7) & 15) as usize;
    let addr = address(op, base);
    let mut wr = |a: u32, v: u8| dmem[(a & MASK) as usize] = v;
    match sub {
        // SBV / SSV / SLV / SDV: full size, wrapping inside the register.
        0..=3 => {
            for i in 0..(1usize << sub) {
                wr(addr.wrapping_add(i as u32), vu.byte(vt, (e + i) & 15));
            }
        }
        // SQV: up to the next 16-byte boundary.
        4 => {
            let n = 16 - (addr & 15) as usize;
            for i in 0..n {
                wr(addr.wrapping_add(i as u32), vu.byte(vt, (e + i) & 15));
            }
        }
        // SRV: the bytes below the address.
        5 => {
            let n = (addr & 15) as usize;
            let start = addr & !15;
            for i in (16 - n)..16 {
                wr(start + (i - (16 - n)) as u32, vu.byte(vt, (e + i) & 15));
            }
        }
        // SPV / SUV: eight lanes packed to bytes; the element walks
        // across a 16-lane window whose upper half uses the other shift.
        6 | 7 => {
            let (lo_shift, hi_shift) = if sub == 6 { (8, 7) } else { (7, 8) };
            for i in 0..8usize {
                let idx = e + i;
                let shift = if idx & 8 == 0 { lo_shift } else { hi_shift };
                let v = (vu.regs[vt][idx & 7] >> shift) as u8;
                wr(addr.wrapping_add(i as u32), v);
            }
        }
        // SHV: every other byte, rotating in the aligned 16-byte window.
        8 => {
            let mis = (addr & 7) as usize;
            let aligned = addr - mis as u32;
            for i in 0..8usize {
                let b = e + i * 2;
                let w = ((vu.byte(vt, b & 15) as u16) << 8) | vu.byte(vt, (b + 1) & 15) as u16;
                wr(aligned + ((mis + i * 2) & 15) as u32, (w >> 7) as u8);
            }
        }
        // SFV: four lanes to every fourth byte; elements outside the
        // supported set store zeros.
        9 => {
            let mis = (addr & 7) as usize;
            let aligned = addr - mis as u32;
            let lanes: Option<[usize; 4]> = match e {
                0 | 15 => Some([0, 1, 2, 3]),
                1 => Some([6, 7, 4, 5]),
                4 => Some([1, 2, 3, 0]),
                5 => Some([7, 4, 5, 6]),
                8 => Some([4, 5, 6, 7]),
                11 => Some([3, 0, 1, 2]),
                12 => Some([5, 6, 7, 4]),
                _ => None,
            };
            for i in 0..4usize {
                let v = lanes.map_or(0, |l| (vu.regs[vt][l[i]] >> 7) as u8);
                wr(aligned + ((mis + i * 4) & 15) as u32, v);
            }
        }
        // SWV: 16 bytes rotated inside the aligned window.
        10 => {
            let mis = (addr & 7) as usize;
            let aligned = addr & !7;
            for i in 0..16usize {
                wr(aligned + ((mis + i) & 15) as u32, vu.byte(vt, (e + i) & 15));
            }
        }
        // STV: one lane from each of eight consecutive registers.
        11 => {
            let group = vt & !7;
            let aligned = addr & !7;
            let odd = (addr & 8) as usize;
            for i in 0..16usize {
                let r = group + (((i >> 1) + (e >> 1) + 8 - (odd >> 1)) & 7);
                let b = (i + odd) & 15;
                wr(aligned + ((addr as usize + i) & 15) as u32, vu.byte(r, b));
            }
        }
        _ => {}
    }
}
