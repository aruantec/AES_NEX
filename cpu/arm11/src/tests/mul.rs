//! Multiplies: MUL/MLA, long multiplies, UMAAL, the halfword (DSP)
//! multiplies, dual 16-bit and most-significant-word multiplies, USAD8.

use super::*;

fn q(t: &T) -> bool {
    t.cpu.cpsr() & (1 << 27) != 0
}

fn exec(code: &[u32], regs: &[(usize, u32)]) -> T {
    let mut t = T::arm(code);
    for &(i, v) in regs {
        t.set(i, v);
    }
    t.done();
    t
}

#[test]
fn mul_mla_keep_carry() {
    // CMP r0, r0 (C = 1) ; MULS r2, r0, r1 ; MLA r3, r0, r1, r4
    let t = exec(
        &[dpr(10, true, 0, 0, 0, 0, 0), 0xE012_0190, 0xE023_4190],
        &[(0, 0x1_0001), (1, 0x7FFF), (4, 10)],
    );
    assert_eq!(t.r(2), 0x1_0001u32.wrapping_mul(0x7FFF));
    assert_eq!(t.r(3), t.r(2) + 10);
    assert_eq!(t.flags(), 2); // N = 0, Z = 0, C kept
    let t = exec(&[0xE012_0190], &[(0, 0x1_0000), (1, 0x1_0000)]);
    assert_eq!(t.flags() & 4, 4);
}

#[test]
fn long_multiplies() {
    let a = 0xFFFF_FFFEu32; // -2
    let b = 0x0000_0003u32;
    // UMULL r2, r3, r0, r1 ; SMULL r4, r5, r0, r1
    let t = exec(&[0xE083_2190, 0xE0C5_4190], &[(0, a), (1, b)]);
    assert_eq!((t.r(2), t.r(3)), (0xFFFF_FFFA, 2));
    assert_eq!((t.r(4), t.r(5)), (0xFFFF_FFFA, 0xFFFF_FFFF));
    // UMLAL / SMLAL accumulate; SMLALS sets Z on all 64 bits.
    let t = exec(&[0xE0A3_2190], &[(0, 0xFFFF_FFFF), (1, 2), (2, 2), (3, 0)]);
    assert_eq!((t.r(2), t.r(3)), (0, 2));
    let t = exec(&[0xE0F3_2190], &[(0, 0xFFFF_FFFF), (1, 1), (2, 1), (3, 0)]);
    assert_eq!((t.r(2), t.r(3)), (0, 0));
    assert_eq!(t.flags() & 4, 4);
    let t = exec(&[0xE0F3_2190], &[(0, 0), (1, 0), (2, 0), (3, 0x8000_0000)]);
    assert_eq!(t.flags() & 0xC, 8);
}

#[test]
fn umaal_never_overflows() {
    // UMAAL r2, r3, r0, r1
    let t = exec(
        &[0xE043_2190],
        &[
            (0, 0xFFFF_FFFF),
            (1, 0xFFFF_FFFF),
            (2, 0xFFFF_FFFF),
            (3, 0xFFFF_FFFF),
        ],
    );
    assert_eq!((t.r(2), t.r(3)), (0xFFFF_FFFF, 0xFFFF_FFFF));
    let t = exec(&[0xE043_2190], &[(0, 3), (1, 5), (2, 7), (3, 11)]);
    assert_eq!((t.r(2), t.r(3)), (33, 0));
}

#[test]
fn halfword_multiplies() {
    let rm = 0x8000_0003; // top -32768, bottom 3
    let rs = 0x0002_FFFF; // top 2, bottom -1
    // SMULBB r2, r0, r1 ; SMULTB r3 ; SMULBT r4 ; SMULTT r5
    let code = [0xE162_0180, 0xE163_01A0, 0xE164_01C0, 0xE165_01E0];
    let t = exec(&code, &[(0, rm), (1, rs)]);
    assert_eq!(t.r(2), (-3i32) as u32);
    assert_eq!(t.r(3), 32768);
    assert_eq!(t.r(4), 6);
    assert_eq!(t.r(5), (-65536i32) as u32);
    // SMLABB r2, r0, r1, r6 overflowing sets Q, result wraps.
    let t = exec(
        &[0xE102_6180],
        &[(0, 0x7FFF), (1, 0x7FFF), (6, 0x7FFF_FFFF)],
    );
    assert_eq!(t.r(2), 0x7FFF_FFFFu32.wrapping_add(0x3FFF_0001));
    assert!(q(&t));
    let t = exec(&[0xE102_6180], &[(0, 2), (1, 3), (6, 4)]);
    assert_eq!(t.r(2), 10);
    assert!(!q(&t));
}

#[test]
fn word_by_halfword_multiplies() {
    // SMULWB r2, r0, r1 ; SMULWT r3, r0, r1 ; SMLAWB r4, r0, r1, r5
    let code = [0xE122_01A0, 0xE123_01E0, 0xE124_5180];
    let t = exec(&code, &[(0, 0x4000_0000), (1, 0xFFFE_0004), (5, 1)]);
    assert_eq!(t.r(2), 0x4000_0000u32 >> 14); // * 4 >> 16
    assert_eq!(t.r(3), (-0x8000i32) as u32); // * -2 >> 16
    assert_eq!(t.r(4), (0x4000_0000u32 >> 14) + 1);
    let t = exec(
        &[0xE124_5180],
        &[(0, 0x7FFF_FFFF), (1, 0x7FFF), (5, 0x7FFF_FFFF)],
    );
    assert!(q(&t));
}

#[test]
fn smlal_halfword() {
    // SMLALBB r2, r3, r0, r1: r3:r2 += -2 * 3
    let t = exec(&[0xE143_2180], &[(0, 0xFFFE), (1, 3), (2, 0), (3, 1)]);
    assert_eq!((t.r(2), t.r(3)), (0xFFFF_FFFA, 0));
}

#[test]
fn dual_multiplies() {
    let n = 0x0003_0002; // hi 3, lo 2
    let m = 0x0005_0004; // hi 5, lo 4
    // SMUAD r2, r0, r1 ; SMUADX r3 ; SMUSD r4 ; SMLAD r5, r0, r1, r6
    let code = [0xE702_F110, 0xE703_F130, 0xE704_F150, 0xE705_6110];
    let t = exec(&code, &[(0, n), (1, m), (6, 100)]);
    assert_eq!(t.r(2), 8 + 15);
    assert_eq!(t.r(3), 2 * 5 + 3 * 4);
    assert_eq!(t.r(4), (8i32 - 15) as u32);
    assert_eq!(t.r(5), 123);
    assert!(!q(&t));
    // -32768 * -32768 twice = 2^31: overflow sets Q.
    let t = exec(&[0xE702_F110], &[(0, 0x8000_8000), (1, 0x8000_8000)]);
    assert_eq!(t.r(2), 0x8000_0000);
    assert!(q(&t));
    // SMLALD r2, r3, r0, r1 / SMLSLD
    let t = exec(&[0xE743_2110], &[(0, n), (1, m), (2, 0xFFFF_FFFF), (3, 0)]);
    assert_eq!((t.r(2), t.r(3)), (22, 1));
    let t = exec(&[0xE743_2150], &[(0, n), (1, m), (2, 0), (3, 0)]);
    assert_eq!((t.r(2), t.r(3)), ((-7i32) as u32, 0xFFFF_FFFF));
}

#[test]
fn most_significant_word_multiplies() {
    // SMMUL r2, r0, r1 ; SMMULR r3, r0, r1
    let t = exec(
        &[0xE752_F110, 0xE753_F130],
        &[(0, 0x4000_0000), (1, 0x0000_0003)],
    );
    // 0x4000_0000 * 3 = 0xC000_0000 -> high word 0, rounded 1
    assert_eq!((t.r(2), t.r(3)), (0, 1));
    let t = exec(&[0xE752_F110], &[(0, 0xFFFF_FFFF), (1, 1)]);
    assert_eq!(t.r(2), 0xFFFF_FFFF); // -1 >> 32 = -1
    // SMMLA r2, r0, r1, r4 ; SMMLS r3, r0, r1, r4 ; SMMLSR r5
    let t = exec(
        &[0xE752_4110, 0xE753_41D0, 0xE755_41F0],
        &[(0, 0x4000_0000), (1, 3), (4, 10)],
    );
    assert_eq!(t.r(2), 10);
    // (10 << 32) - 0xC000_0000 = 0x9_4000_0000
    assert_eq!(t.r(3), 9);
    assert_eq!(t.r(5), 9);
    let t = exec(&[0xE755_41F0], &[(0, 0x4000_0000), (1, 1), (4, 10)]);
    // (10 << 32) - 0x4000_0000 + 0x8000_0000 = 0xA_4000_0000
    assert_eq!(t.r(5), 10);
}

#[test]
fn usad8() {
    // USAD8 r2, r0, r1 ; USADA8 r3, r0, r1, r4
    let t = exec(
        &[0xE782_F110, 0xE783_4110],
        &[(0, 0x01FF_0510), (1, 0xFF00_0A0F), (4, 1000)],
    );
    let sum = 0xFE + 0xFF + 5 + 1;
    assert_eq!(t.r(2), sum);
    assert_eq!(t.r(3), sum + 1000);
}
