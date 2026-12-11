//! Data processing, shifter, branches, CLZ, saturating add/subtract.

use super::*;

const N: u32 = 8;
const Z: u32 = 4;
const C: u32 = 2;
const V: u32 = 1;

fn flags_after(code: &[u32], regs: &[(usize, u32)]) -> (T, u32) {
    let mut t = T::arm(code);
    for &(i, v) in regs {
        t.set(i, v);
    }
    t.done();
    let f = t.flags();
    (t, f)
}

#[test]
fn add_sub_flags() {
    let (t, f) = flags_after(&[dpr(4, true, 0, 2, 1, 0, 0)], &[(0, 0x7FFF_FFFF), (1, 1)]);
    assert_eq!(t.r(2), 0x8000_0000);
    assert_eq!(f, N | V);
    let (t, f) = flags_after(&[dpi(2, true, 0, 2, 1, 0)], &[(0, 0)]);
    assert_eq!(t.r(2), 0xFFFF_FFFF);
    assert_eq!(f, N);
    let (_, f) = flags_after(&[dpi(10, true, 0, 0, 5, 0)], &[(0, 5)]);
    assert_eq!(f, Z | C);
    let (_, f) = flags_after(&[dpr(11, true, 0, 0, 1, 0, 0)], &[(0, 0xFFFF_FFFF), (1, 1)]);
    assert_eq!(f, Z | C);
    // RSBS r2, r0, #0 of 0x80000000 overflows.
    let (t, f) = flags_after(&[dpi(3, true, 0, 2, 0, 0)], &[(0, 0x8000_0000)]);
    assert_eq!(t.r(2), 0x8000_0000);
    assert_eq!(f, N | V);
}

#[test]
fn carry_chains_add_and_subtract_64_bit() {
    // r1:r0 + r3:r2 -> r5:r4, then r5:r4 - r3:r2 -> r7:r6.
    let (t, _) = flags_after(
        &[
            dpr(4, true, 0, 4, 2, 0, 0),
            dpr(5, false, 1, 5, 3, 0, 0),
            dpr(2, true, 4, 6, 2, 0, 0),
            dpr(6, false, 5, 7, 3, 0, 0),
        ],
        &[(0, 0xFFFF_FFFF), (1, 1), (2, 2), (3, 0x10)],
    );
    assert_eq!((t.r(4), t.r(5)), (1, 0x12));
    assert_eq!((t.r(6), t.r(7)), (0xFFFF_FFFF, 1));
    // RSC: 0 - x with borrow in.
    let (t, _) = flags_after(
        &[dpi(10, true, 0, 0, 1, 0), dpi(7, false, 1, 2, 0, 0)],
        &[(0, 0), (1, 5)],
    );
    assert_eq!(t.r(2), 0u32.wrapping_sub(5).wrapping_sub(1));
}

#[test]
fn logical_ops_take_the_shifter_carry() {
    // MOVS r0, #0x80000000 (2 ror 2): C = bit 31.
    let (t, f) = flags_after(&[dpi(13, true, 0, 0, 2, 1)], &[]);
    assert_eq!(t.r(0), 0x8000_0000);
    assert_eq!(f, N | C);
    // Unrotated immediates keep C; V is never touched.
    let (_, f) = flags_after(
        &[dpi(10, true, 0, 0, 0, 0), dpi(13, true, 0, 0, 0, 0)],
        &[(0, 1)],
    );
    assert_eq!(f, Z | C);
    let (t, f) = flags_after(
        &[dpr(1, true, 0, 2, 1, 0, 1)],
        &[(0, 0xF0), (1, 0x8000_0001)],
    );
    assert_eq!(t.r(2), 0xF2);
    assert_eq!(f, C);
    let (t, _) = flags_after(
        &[dpr(14, false, 0, 2, 1, 0, 0), dpr(15, false, 0, 3, 1, 0, 0)],
        &[(0, 0xFF), (1, 0x0F)],
    );
    assert_eq!((t.r(2), t.r(3)), (0xF0, 0xFFFF_FFF0));
}

#[test]
fn immediate_shift_edge_cases() {
    let v = 0x8000_0001;
    // LSR #32, ASR #32, RRX, LSL #0.
    let (t, f) = flags_after(&[dpr(13, true, 0, 0, 1, 1, 0)], &[(1, v)]);
    assert_eq!((t.r(0), f), (0, Z | C));
    let (t, f) = flags_after(&[dpr(13, true, 0, 0, 1, 2, 0)], &[(1, v)]);
    assert_eq!((t.r(0), f), (0xFFFF_FFFF, N | C));
    let (t, f) = flags_after(
        &[dpi(10, true, 0, 0, 0, 0), dpr(13, true, 0, 0, 1, 3, 0)],
        &[(0, 1), (1, v)],
    );
    assert_eq!((t.r(0), f), (0xC000_0000, N | C));
    let (t, f) = flags_after(&[dpr(13, true, 0, 0, 1, 0, 0)], &[(1, 0)]);
    assert_eq!((t.r(0), f), (0, Z));
    // Without S, the plain shift path gives the same values.
    let (t, _) = flags_after(
        &[
            dpr(13, false, 0, 0, 1, 1, 0),
            dpr(13, false, 0, 2, 1, 2, 0),
            dpr(13, false, 0, 3, 1, 2, 4),
            dpr(13, false, 0, 4, 1, 3, 4),
        ],
        &[(1, v)],
    );
    assert_eq!(
        (t.r(0), t.r(2), t.r(3), t.r(4)),
        (0, 0xFFFF_FFFF, 0xF800_0000, 0x1800_0000)
    );
}

#[test]
fn register_shift_edge_cases() {
    let v = 0x8000_0001;
    let case = |kind: u32, amount: u32| -> (u32, u32) {
        let (t, f) = flags_after(&[dprs(13, true, 0, 0, 1, kind, 2)], &[(1, v), (2, amount)]);
        (t.r(0), f & C)
    };
    assert_eq!(case(0, 0), (v, 0)); // amount 0: C unchanged (clear)
    assert_eq!(case(0, 32), (0, C)); // LSL 32: C = bit 0
    assert_eq!(case(0, 33), (0, 0));
    assert_eq!(case(1, 32), (0, C)); // LSR 32: C = bit 31
    assert_eq!(case(1, 0x100), (v, 0)); // only the low byte counts
    assert_eq!(case(2, 40), (0xFFFF_FFFF, C));
    assert_eq!(case(3, 32), (v, C)); // ROR 32: value kept, C = bit 31
    assert_eq!(case(3, 4), (0x1800_0000, 0));
}

#[test]
fn pc_reads_plus_8_and_plus_12_with_register_shift() {
    let (t, _) = flags_after(
        &[
            dpr(13, false, 0, 0, 15, 0, 0),
            dprs(4, false, 15, 1, 2, 0, 3),
        ],
        &[(2, 0), (3, 0)],
    );
    assert_eq!(t.r(0), CODE + 8);
    assert_eq!(t.r(1), CODE + 4 + 12);
}

#[test]
fn conditions_skip_instructions() {
    // CMP r0, #1 ; MOVEQ r1, #1 ; MOVNE r2, #2 ; MOVGT r3, #3 ; MOVLE r4, #4
    let code = [
        dpi(10, true, 0, 0, 1, 0),
        mov(1, 1) & 0x0FFF_FFFF,
        mov(2, 2) & 0x0FFF_FFFF | 0x1000_0000,
        mov(3, 3) & 0x0FFF_FFFF | 0xC000_0000,
        mov(4, 4) & 0x0FFF_FFFF | 0xD000_0000,
    ];
    let (t, _) = flags_after(&code, &[(0, 2)]);
    assert_eq!((t.r(1), t.r(2), t.r(3), t.r(4)), (0, 2, 3, 0));
    let (t, _) = flags_after(&code, &[(0, 1)]);
    assert_eq!((t.r(1), t.r(2), t.r(3), t.r(4)), (1, 0, 0, 4));
}

#[test]
fn branches_and_links() {
    // B over one instruction; BL to a subroutine that returns with BX lr.
    let code = [
        0xEA00_0000, // B +0 -> skips the next
        mov(0, 1),   // skipped
        0xEB00_0001, // BL sub (pc + 8 + 4)
        mov(2, 2),
        END,
        mov(1, 7),   // sub:
        0xE12F_FF1E, // BX lr
    ];
    let mut t = T::arm(&code);
    t.done();
    assert_eq!((t.r(0), t.r(1), t.r(2)), (0, 7, 2));
    assert_eq!(t.r(14), CODE + 12);
    // Backward branch loop: count r0 down from 5.
    let code = [mov(0, 5), dpi(2, true, 0, 0, 1, 0), 0x1AFF_FFFD];
    let (t, _) = flags_after(&code, &[]);
    assert_eq!(t.r(0), 0);
}

#[test]
fn bx_blx_interwork() {
    // BLX r1 to Thumb code that returns with BX lr.
    let mut t = T::arm(&[0xE12F_FF31, mov(2, 9)]);
    t.mem.halves(0x2000, &[0x2005, 0x4770]); // MOVS r0, #5 ; BX lr
    t.set(1, 0x2001);
    t.done();
    assert_eq!((t.r(0), t.r(2)), (5, 9));
    assert!(!t.cpu.thumb());
    // BLX immediate with H = 1 lands on a halfword.
    // target = CODE + 8 + 0x400 * 4 + 2
    let mut t = T::arm(&[0xFB00_0400, mov(2, 9)]);
    t.mem.halves(CODE + 8 + 0x1000 + 2, &[0x2006, 0x4770]);
    t.done();
    assert_eq!((t.r(0), t.r(2)), (6, 9));
    // BXJ behaves as BX.
    let mut t = T::arm(&[0xE12F_FF21]);
    t.mem.words(0x3000, &[mov(3, 3), END]);
    t.set(1, 0x3000);
    t.done();
    assert_eq!(t.r(3), 3);
}

#[test]
fn data_processing_to_pc_branches() {
    // ADD pc, pc, #4 skips one instruction (pc + 8 + 4).
    let (t, _) = flags_after(
        &[dpi(4, false, 15, 15, 4, 0), mov(0, 1), mov(1, 1), mov(2, 2)],
        &[],
    );
    assert_eq!((t.r(0), t.r(1), t.r(2)), (0, 0, 2));
    // MOV pc, r0 with bit 0 set does NOT switch to Thumb in ARMv6.
    let mut t = T::arm(&[dpr(13, false, 0, 15, 0, 0, 0)]);
    t.mem.words(0x3000, &[mov(3, 3), END]);
    t.set(0, 0x3001);
    t.done();
    assert!(!t.cpu.thumb());
    assert_eq!(t.r(3), 3);
}

#[test]
fn clz() {
    for (v, n) in [(0u32, 32u32), (1, 31), (0x8000_0000, 0), (0x00F0_0000, 8)] {
        let (t, _) = flags_after(&[0xE16F_0F11], &[(1, v)]);
        assert_eq!(t.r(0), n);
    }
}

#[test]
fn saturating_add_subtract_sets_q() {
    // QADD r0, r1, r2 ; QSUB r3, r1, r2 ; QDADD r4, r5, r6 ; QDSUB r7, r5, r6
    let code = [0xE102_0051, 0xE122_3051, 0xE146_4055, 0xE166_7055];
    let (t, _) = flags_after(
        &code,
        &[(1, 0x7FFF_FFF0), (2, 0x100), (5, 1), (6, 0x4000_0000)],
    );
    assert_eq!(t.r(0), 0x7FFF_FFFF);
    assert_eq!(t.r(3), 0x7FFF_FEF0);
    assert_eq!(t.r(4), 0x7FFF_FFFF); // 2 * r6 saturates first
    assert_eq!(t.r(7), 0x8000_0002); // 1 - 0x7FFFFFFF
    assert!(t.cpu.cpsr() & (1 << 27) != 0);
    let (t, _) = flags_after(&[0xE102_0051], &[(1, 5), (2, 6)]);
    assert_eq!(t.r(0), 11);
    assert!(t.cpu.cpsr() & (1 << 27) == 0);
    let (t, _) = flags_after(&[0xE122_0051], &[(1, 0x8000_0000), (2, 1)]);
    assert_eq!(t.r(0), 0x8000_0000);
    assert!(t.cpu.cpsr() & (1 << 27) != 0);
}

#[test]
fn undefined_encodings_trap() {
    // MOVW (ARMv6T2) and the permanently undefined space.
    for op in [
        0xE300_0000u32,
        0xE7F0_00F0,
        0xE060_0090, /* MLS */
        0xEE00_0300, /* CDP p3 */
    ] {
        let mut t = T::arm(&[op]);
        assert_eq!(t.run(), Exit::Undefined(op), "{op:#x}");
        assert_eq!(t.cpu.pc(), CODE);
    }
}
