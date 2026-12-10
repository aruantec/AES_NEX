//! The vector unit's divide unit: VRCP / VRSQ and their L/H variants.
//!
//! Both functions look up a 512-entry, 16-bit ROM with the bits that
//! follow the leading one of the normalized input. The ROM contents are
//! generated here from their definitions:
//!
//! * reciprocal: entry `i` holds the 16 fraction bits of `2 / (1 + i/512)`
//!   computed with 34-bit precision and a +1 bump before the final
//!   truncation (`(2^34 / (512 + i) + 1) / 2^8`); entry 0 (exactly 2.0)
//!   saturates to 0xFFFF.
//! * inverse square root: the table is split by the parity of the input
//!   exponent. Entry `i` holds the fraction bits of the largest 1.17
//!   value `b` with `b^2 * x < 4` (so `b` is just below `2 / sqrt(x)`),
//!   truncated to 1.16, where
//!   `x = 1 + (i mod 256) / 256` for the first half and twice that for the
//!   second half.

use std::sync::OnceLock;

pub struct Roms {
    pub rcp: [u16; 512],
    pub rsq: [u16; 512],
}

fn isqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u64;
    while x * x > n {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    x
}

fn build() -> Roms {
    let mut rcp = [0u16; 512];
    let mut rsq = [0u16; 512];
    for i in 0..512u64 {
        rcp[i as usize] = if i == 0 {
            0xFFFF
        } else {
            ((((1u64 << 34) / (512 + i)) + 1) >> 8) as u16
        };
        // Mantissa scaled by 256: 256..511 for the first half, 512..1022
        // (even steps) for the second.
        let half = i >> 8;
        let m = 256 + (i & 0xFF);
        let x256 = m << half;
        // b in 1.17 fixed point: b^2 * x < 4  <=>  b^2 * x256 < 2^44.
        let b = isqrt(((1u64 << 44) - 1) / x256);
        rsq[i as usize] = (b >> 1) as u16;
    }
    Roms { rcp, rsq }
}

pub fn roms() -> &'static Roms {
    static ROMS: OnceLock<Roms> = OnceLock::new();
    ROMS.get_or_init(build)
}

/// Magnitude used for the table lookup: two's complement negation for
/// inputs above -32768, one's complement for -32768 and below (the
/// hardware only has a 16-bit incrementer on the negation path).
#[inline]
fn magnitude(input: i32) -> (u32, bool) {
    if input >= 0 {
        (input as u32, false)
    } else if input > -32768 {
        ((input as u32).wrapping_neg(), true)
    } else {
        (!(input as u32), true)
    }
}

/// 32-bit reciprocal of a 32-bit signed fixed-point input.
pub fn reciprocal(input: i32) -> u32 {
    if input == 0 {
        return 0x7FFF_FFFF;
    }
    if input == -32768 {
        return 0xFFFF_0000;
    }
    let (mag, neg) = magnitude(input);
    let lz = mag.leading_zeros();
    let norm = mag << lz;
    let index = ((norm >> 22) & 0x1FF) as usize;
    let unit = 0x4000_0000 | ((roms().rcp[index] as u32) << 14);
    let out = unit >> (31 - lz);
    if neg { !out } else { out }
}

/// 32-bit inverse square root of a 32-bit signed fixed-point input.
pub fn inv_sqrt(input: i32) -> u32 {
    if input == 0 {
        return 0x7FFF_FFFF;
    }
    if input == -32768 {
        return 0xFFFF_0000;
    }
    let (mag, neg) = magnitude(input);
    let lz = mag.leading_zeros();
    let norm = mag << lz;
    // Odd exponents (even leading-zero counts) use the second half.
    let index = (((norm >> 23) & 0xFF) | (((lz + 1) & 1) << 8)) as usize;
    let unit = 0x4000_0000 | ((roms().rsq[index] as u32) << 14);
    let out = unit >> ((31 - lz) >> 1);
    if neg { !out } else { out }
}

/// Divide-unit latches shared by VRCP*/VRSQ*.
#[derive(Clone, Copy, Default)]
pub struct DivUnit {
    /// High half written by VRCPH/VRSQH.
    pub div_in: u16,
    /// Set by VRCPH/VRSQH; makes the next VRCPL/VRSQL a 32-bit operation.
    pub in_loaded: bool,
    /// High half of the last result, read by VRCPH/VRSQH.
    pub div_out: u16,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_rom_known_entries() {
        let r = &roms().rcp;
        assert_eq!(&r[..6], &[0xFFFF, 0xFF00, 0xFE01, 0xFD04, 0xFC07, 0xFB0C]);
        assert_eq!(r[511], 0x0040);
    }

    #[test]
    fn rsq_rom_is_monotonic_and_bounded() {
        let r = &roms().rsq;
        // 2/sqrt(1) saturates; 2/sqrt(2) = sqrt(2).
        assert_eq!(r[0], 0xFFFF);
        assert_eq!(r[256], 0x6A09);
        for i in 1..256 {
            assert!(r[i] < r[i - 1]);
            assert!(r[256 + i] < r[256 + i - 1]);
        }
    }

    #[test]
    fn reciprocal_special_inputs() {
        assert_eq!(reciprocal(0), 0x7FFF_FFFF);
        assert_eq!(reciprocal(-32768), 0xFFFF_0000);
        // 1/1 in the 16.16 result format saturates near 2^31.
        assert_eq!(reciprocal(1), 0x7FFF_C000);
        assert_eq!(reciprocal(-1), !0x7FFF_C000);
        // 1/2 -> 2^30
        assert_eq!(reciprocal(2), 0x3FFF_E000);
    }
}
