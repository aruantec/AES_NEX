//! Thumb (ARMv6, 16-bit) instructions.

use super::*;

fn exec(code: &[u16], regs: &[(usize, u32)]) -> T {
    let mut t = T::thumb(code);
    for &(i, v) in regs {
        t.set(i, v);
    }
    t.done();
    t
}

#[test]
fn shifts_immediates_and_add_sub() {
    let t = exec(
        &[
            0x2005, // MOVS r0, #5
            0x0081, // LSLS r1, r0, #2
            0x0813, // LSRS r3, r2, #32
            0x1014, // ASRS r4, r2, #32
            0x1845, // ADDS r5, r0, r1
            0x1E6E, // SUBS r6, r5, #1
            0x3E19, // SUBS r6, #25
        ],
        &[(2, 0x8000_0000)],
    );
    assert_eq!((t.r(0), t.r(1), t.r(3), t.r(4)), (5, 20, 0, 0xFFFF_FFFF));
    assert_eq!((t.r(5), t.r(6)), (25, 0xFFFF_FFFF));
    assert_eq!(t.flags(), 8); // N, borrow (C clear)
}

#[test]
fn alu_operations() {
    let t = exec(
        &[
            0x4248, // NEGS r0, r1
            0x4353, // MULS r3, r2
            0x438C, // BICS r4, r1
            0x43CD, // MVNS r5, r1
            0x41EE, // RORS r6, r5
        ],
        &[
            (1, 0xF),
            (2, 3),
            (3, 7),
            (4, 0xFF),
            (5, 0),
            (6, 0x0000_00F0),
        ],
    );
    assert_eq!(t.r(0), (-15i32) as u32);
    assert_eq!(t.r(3), 21);
    assert_eq!(t.r(4), 0xF0);
    assert_eq!(t.r(5), 0xFFFF_FFF0);
    // ROR by 0xF0 & 0xFF = 240 -> 240 % 32 = 16
    assert_eq!(t.r(6), 0x00F0_0000);
    // ADCS / SBCS / TST / CMN / LSLS by register
    let t = exec(
        &[
            0x4288, // CMP r0, r1 (r0 = r1: C = 1)
            0x414A, // ADCS r2, r1 -> r2 + r1 + 1
            0x418B, // SBCS r3, r1 -> r3 - r1 - !C (C clear after ADCS)
            0x4214, // TST r4, r2
            0x408D, // LSLS r5, r1
        ],
        &[(0, 4), (1, 4), (2, 10), (3, 100), (4, 0), (5, 1)],
    );
    assert_eq!(t.r(2), 15);
    assert_eq!(t.r(3), 95);
    assert_eq!(t.r(5), 16);
}

#[test]
fn high_registers_and_branches_through_pc() {
    let t = exec(
        &[
            0x4688, // MOV r8, r1
            0x4440, // ADD r0, r8
            0x4588, // CMP r8, r1
            0x467A, // MOV r2, pc
        ],
        &[(0, 1), (1, 41)],
    );
    assert_eq!(t.r(8), 41);
    assert_eq!(t.r(0), 42);
    assert_eq!(t.flags(), 6);
    assert_eq!(t.r(2), CODE + 6 + 4);
    // ADD pc, r1 jumps (no state change): pc + 4 + 2 skips two.
    let t = exec(&[0x448F, 0x2001, 0x2002, 0x2003], &[(1, 2)]);
    assert_eq!(t.r(0), 3);
    assert!(t.cpu.thumb());
}

#[test]
fn pc_relative_addressing_is_word_aligned() {
    let mut t = T::thumb(&[
        0x2100, // MOVS r1, #0           CODE
        0x4801, // LDR r0, [pc, #4]      CODE+2 -> Align(CODE+6) + 4 = CODE+8
        0xE002, // B CODE+12             CODE+4
        0x0000, //                       CODE+6
        0x5678, 0x1234, // data          CODE+8
        0xA201, // ADD r2, pc, #4        CODE+12 -> CODE+16 + 4
    ]);
    t.done();
    assert_eq!(t.r(0), 0x1234_5678);
    assert_eq!(t.r(2), CODE + 20);
}

#[test]
fn load_store_forms() {
    let t = exec(
        &[
            0x5088, // STR r0, [r1, r2]
            0x588B, // LDR r3, [r1, r2]
            0x6048, // STR r0, [r1, #4]
            0x7208, // STRB r0, [r1, #8]
            0x8188, // STRH r0, [r1, #12]
            0x5E8C, // LDRSH r4, [r1, r2] (r2 = 0)
            0x568D, // LDRSB r5, [r1, r2]
            0x9001, // STR r0, [sp, #4]
            0x9E01, // LDR r6, [sp, #4]
            0x7A0F, // LDRB r7, [r1, #8]
            0x898B, // LDRH r3, [r1, #12]
        ],
        &[(0, 0x8180_F0FE), (1, DATA), (2, 0), (13, DATA + 0x100)],
    );
    assert_eq!(t.r(4), 0xFFFF_F0FE);
    assert_eq!(t.r(5), 0xFFFF_FFFE);
    assert_eq!(t.r(6), 0x8180_F0FE);
    assert_eq!(t.r(7), 0xFE);
    assert_eq!(t.r(3), 0xF0FE);
    assert_eq!(t.mem.get(DATA + 4, 4), 0x8180_F0FE);
}

#[test]
fn bl_and_blx_pairs() {
    // BL +0x100 ; ... at target: MOVS r0, #9 ; BX lr
    let mut t = T::thumb(&[0xF000, 0xF87E, 0x2101]);
    t.mem.halves(CODE + 4 + 0xFC, &[0x2009, 0x4770]);
    t.done();
    assert_eq!((t.r(0), t.r(1)), (9, 1));
    assert_eq!(t.r(14), (CODE + 4) | 1);
    // BLX to ARM code: target aligned to a word.
    let mut t = T::thumb(&[0x2000, 0xF000, 0xE87E, 0x2101]);
    // BLX at CODE+2: target = (CODE+6 + 0xFC) & !3
    let target = (CODE + 6 + 0xFC) & !3;
    t.mem.words(target, &[mov(0, 8), 0xE12F_FF1E]);
    t.done();
    assert_eq!((t.r(0), t.r(1)), (8, 1));
    assert!(t.cpu.thumb());
    // BLX r2 / BX r2 to ARM
    let mut t = T::thumb(&[0x4790, 0x2101]);
    t.mem.words(0x3000, &[mov(0, 3), 0xE12F_FF1E]);
    t.set(2, 0x3000);
    t.done();
    assert_eq!((t.r(0), t.r(1)), (3, 1));
}

#[test]
fn push_pop_and_block_transfers() {
    let t = exec(
        &[
            0xB506, // PUSH {r1, r2, lr}
            0xBC38, // POP {r3, r4, r5}
            0xC103, // STMIA r1!, {r0, r1}  (r1 not lowest)
            0xC906, // LDMIA r1!, {r1, r2} -> base in list, no writeback
        ],
        &[
            (0, 0xAA),
            (1, DATA),
            (2, 22),
            (13, DATA + 0x100),
            (14, 0x77),
        ],
    );
    assert_eq!((t.r(3), t.r(4), t.r(5)), (DATA, 22, 0x77));
    assert_eq!(t.r(13), DATA + 0x100);
    assert_eq!(t.mem.get(DATA, 4), 0xAA);
    // LDMIA from DATA + 8 (base after STMIA): loads zeros.
    assert_eq!((t.r(1), t.r(2)), (0, 0));
    // POP {pc} to an ARM address switches state.
    let mut t = T::thumb(&[0xBD00]);
    t.mem.words(DATA, &[0x3000]);
    t.mem.words(0x3000, &[mov(0, 4), END]);
    t.set(13, DATA);
    let e = t.run();
    assert_eq!(e, Exit::Svc(0));
    assert!(!t.cpu.thumb());
    assert_eq!(t.r(0), 4);
}

#[test]
fn conditional_branch_loop() {
    // MOVS r0, #3 ; loop: ADDS r1, #2 ; SUBS r0, #1 ; BNE loop ; BEQ +0 (skips one)
    let t = exec(
        &[0x2003, 0x3102, 0x3801, 0xD1FC, 0xD000, 0x2263, 0x2301],
        &[],
    );
    assert_eq!(t.r(1), 6);
    assert_eq!(t.r(2), 0);
    assert_eq!(t.r(3), 1);
    // A not-taken branch falls through.
    let t = exec(&[0x2001, 0xD000, 0x2263], &[]);
    assert_eq!(t.r(2), 0x63);
}

#[test]
fn sp_adjust_and_address_generation() {
    let t = exec(&[0xB082, 0xA902, 0xB001, 0xB07F], &[(13, DATA)]);
    assert_eq!(t.r(1), DATA - 8 + 8);
    assert_eq!(t.r(13), DATA - 8 + 4 + 508);
}

#[test]
fn v6_additions() {
    let t = exec(
        &[
            0xBA08, // REV r0, r1
            0xBA4A, // REV16 r2, r1
            0xBACB, // REVSH r3, r1
            0xB20C, // SXTH r4, r1
            0xB24D, // SXTB r5, r1
            0xB28E, // UXTH r6, r1
            0xB2CF, // UXTB r7, r1
        ],
        &[(1, 0x1234_80F0)],
    );
    assert_eq!(t.r(0), 0xF080_3412);
    assert_eq!(t.r(2), 0x3412_F080);
    assert_eq!(t.r(3), 0xFFFF_F080);
    assert_eq!(t.r(4), 0xFFFF_80F0);
    assert_eq!(t.r(5), 0xFFFF_FFF0);
    assert_eq!(t.r(6), 0x80F0);
    assert_eq!(t.r(7), 0xF0);
    // SETEND BE ; STR ; SETEND LE ; CPSID i
    let t = exec(
        &[0xB658, 0x6008, 0xB650, 0xB672],
        &[(0, 0x1122_3344), (1, DATA)],
    );
    assert_eq!(t.mem.get(DATA, 4), 0x4433_2211);
    assert!(t.cpu.cpsr() & E_BIT == 0);
    assert!(t.cpu.cpsr() & I_BIT != 0);
    // BKPT #0x42
    let mut t = T::thumb(&[0xBE42]);
    assert_eq!(t.run(), Exit::Breakpoint(0x42));
    // SVC carries its 8-bit number.
    let mut t = T::thumb(&[0xDF7F]);
    assert_eq!(t.run(), Exit::Svc(0x7F));
    assert_eq!(t.cpu.pc(), CODE + 2);
}

#[test]
fn undefined_thumb_encodings() {
    // B<cond> with cond 1110, CBZ (Thumb-2), the IT/hint space, a BLX
    // suffix with bit 0 set.
    for h in [0xDE00u16, 0xB100, 0xBF00, 0xE801] {
        let mut t = T::thumb(&[h]);
        assert_eq!(t.run(), Exit::Undefined(h as u32), "{h:#x}");
        assert_eq!(t.cpu.pc(), CODE);
    }
}
