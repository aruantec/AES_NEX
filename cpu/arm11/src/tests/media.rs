//! ARMv6 media instructions.

use super::*;

/// <op> r2, r0, r1 from the parallel add / subtract group.
fn par(op1: u32, op2: u32) -> u32 {
    0xE600_0F10 | op1 << 20 | 2 << 12 | op2 << 5 | 1
}

fn exec(code: &[u32], regs: &[(usize, u32)]) -> T {
    let mut t = T::arm(code);
    for &(i, v) in regs {
        t.set(i, v);
    }
    t.done();
    t
}

fn ge(t: &T) -> u32 {
    (t.cpu.cpsr() >> 16) & 15
}

#[test]
fn parallel_add_subtract_and_ge() {
    // (op1, op2, a, b, result, GE after or None = unchanged)
    type Case = (u32, u32, u32, u32, u32, Option<u32>);
    let cases: &[Case] = &[
        (1, 0, 0x0001_FFFF, 0x0002_FFFF, 0x0003_FFFE, Some(0b1100)), // SADD16
        (5, 4, 0xFF01_8040, 0x0101_8040, 0x0002_0080, Some(0b1010)), // UADD8
        (5, 3, 0x0005_0003, 0x0003_0005, 0x0002_FFFE, Some(0b1100)), // USUB16
        (1, 7, 0x807F_0001, 0x01FF_0101, 0x7F80_FF00, Some(0b0101)), // SSUB8
        (1, 1, 0x0010_0020, 0x0030_0005, 0x0015_FFF0, Some(0b1100)), // SASX
        (5, 2, 0x0001_FFFF, 0x0001_0002, 0xFFFF_0000, Some(0b0011)), // USAX
        (5, 1, 0xFFFF_0005, 0x0003_0001, 0x0000_0002, Some(0b1111)), // UASX
        (1, 2, 0x0005_0001, 0x0001_0007, 0xFFFE_0002, Some(0b0011)), // SSAX
        (2, 0, 0x7FFF_8000, 0x0001_FFFF, 0x7FFF_8000, None),         // QADD16
        (6, 7, 0x1020_3040, 0x2010_3050, 0x0010_0000, None),         // UQSUB8
        (3, 4, 0x807F_02FF, 0x807F_02FF, 0x807F_02FF, None),         // SHADD8
        (7, 3, 0x0000_0010, 0x0002_0004, 0xFFFF_0006, None),         // UHSUB16
        (6, 0, 0xFFFF_0001, 0x0001_0001, 0xFFFF_0002, None),         // UQADD16
        (2, 7, 0x8000_7F00, 0x0100_81FF, 0x8000_7F01, None),         // QSUB8
    ];
    for &(op1, op2, a, b, res, g) in cases {
        let mut t = T::arm(&[par(op1, op2)]);
        t.set(0, a).set(1, b);
        // Preset GE to a recognizable value.
        t.cpu.set_cpsr(t.cpu.cpsr() | 0b0110 << 16);
        t.done();
        assert_eq!(t.r(2), res, "op1 {op1} op2 {op2}");
        assert_eq!(ge(&t), g.unwrap_or(0b0110), "GE op1 {op1} op2 {op2}");
    }
}

#[test]
fn sel_picks_bytes_by_ge() {
    // SADD16 r2, r0, r1 (GE = 1100) ; SEL r3, r4, r5
    let t = exec(
        &[par(1, 0), 0xE684_3FB5],
        &[
            (0, 0x0001_FFFF),
            (1, 0x0002_FFFF),
            (4, 0xAABB_CCDD),
            (5, 0x1122_3344),
        ],
    );
    assert_eq!(t.r(3), 0xAABB_3344);
}

#[test]
fn saturation_instructions() {
    // SSAT r2, #8, r0 ; USAT r3, #8, r0 ; SSAT r4, #8, r0, ASR #4 ; SSAT r5, #32, r0
    let code = [0xE6A7_2010, 0xE6E8_3010, 0xE6A7_4250, 0xE6BF_5010];
    let t = exec(&code, &[(0, 300)]);
    assert_eq!((t.r(2), t.r(3), t.r(4), t.r(5)), (127, 255, 18, 300));
    assert!(t.cpu.cpsr() & (1 << 27) != 0);
    let t = exec(&code, &[(0, (-300i32) as u32)]);
    assert_eq!((t.r(2), t.r(3)), ((-128i32) as u32, 0));
    let t = exec(&[0xE6A7_2010], &[(0, 5)]);
    assert_eq!(t.r(2), 5);
    assert!(t.cpu.cpsr() & (1 << 27) == 0);
    // SSAT16 r2, #4, r0 ; USAT16 r3, #4, r1
    let t = exec(
        &[0xE6A3_2F30, 0xE6E4_3F31],
        &[(0, 0x0008_FFF0), (1, 0x0020_FFFF)],
    );
    assert_eq!(t.r(2), 0x0007_FFF8);
    assert_eq!(t.r(3), 0x000F_0000);
    assert!(t.cpu.cpsr() & (1 << 27) != 0);
}

#[test]
fn pack_halfwords() {
    // PKHBT r2, r0, r1, LSL #8 ; PKHTB r3, r0, r1, ASR #16 ; PKHTB r4, r0, r5, ASR #32
    let t = exec(
        &[0xE680_2411, 0xE680_3851, 0xE680_4055],
        &[(0, 0x1111_2222), (1, 0x0033_4400), (5, 0x8000_0000)],
    );
    assert_eq!(t.r(2), 0x3344_2222);
    assert_eq!(t.r(3), 0x1111_0033);
    assert_eq!(t.r(4), 0x1111_FFFF);
}

#[test]
fn extend_with_rotation_and_accumulate() {
    // SXTB r2, r0, ROR #8 ; UXTH r3, r6, ROR #16 ; SXTAB16 r4, r1, r7 ; UXTAH r5, r8, r7
    let t = exec(
        &[0xE6AF_2470, 0xE6FF_3876, 0xE681_4077, 0xE6F8_5077],
        &[
            (0, 0x0000_8000),
            (6, 0xABCD_8000),
            (1, 0x0001_0100),
            (7, 0x00FF_0080),
            (8, 0xFFFF_FFFF),
        ],
    );
    assert_eq!(t.r(2), 0xFFFF_FF80);
    assert_eq!(t.r(3), 0xABCD);
    assert_eq!(t.r(4), 0x0000_0080);
    assert_eq!(t.r(5), 0x7F);
    // SXTH / UXTB / UXTB16 / SXTAH
    let t = exec(
        &[0xE6BF_2070, 0xE6EF_3070, 0xE6CF_4070, 0xE6B1_5070],
        &[(0, 0x1234_80F0), (1, 10)],
    );
    assert_eq!(t.r(2), 0xFFFF_80F0);
    assert_eq!(t.r(3), 0xF0);
    assert_eq!(t.r(4), 0x0034_00F0);
    assert_eq!(t.r(5), 10u32.wrapping_add(0xFFFF_80F0));
}

#[test]
fn byte_reversal() {
    // REV r2, r0 ; REV16 r3, r0 ; REVSH r4, r0 ; REVSH r5, r1
    let t = exec(
        &[0xE6BF_2F30, 0xE6BF_3FB0, 0xE6FF_4FB0, 0xE6FF_5FB1],
        &[(0, 0x1122_3344), (1, 0x80)],
    );
    assert_eq!(t.r(2), 0x4433_2211);
    assert_eq!(t.r(3), 0x2211_4433);
    assert_eq!(t.r(4), 0x4433);
    assert_eq!(t.r(5), 0xFFFF_8000);
}
