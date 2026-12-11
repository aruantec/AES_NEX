//! Loads, stores, block transfers, exclusives, endianness, alignment,
//! aborts, fast memory and code-cache coherency.

use super::*;
use std::sync::Arc;

fn exec(code: &[u32], regs: &[(usize, u32)]) -> T {
    let mut t = T::arm(code);
    for &(i, v) in regs {
        t.set(i, v);
    }
    t.done();
    t
}

#[test]
fn single_transfer_addressing_modes() {
    let mut t = T::arm(&[
        ldst(true, false, true, true, true, 0, 1, 4), // LDR r1, [r0, #4]!
        ldst(true, false, false, false, false, 0, 2, 8), // LDR r2, [r0], #-8
        0xE790_3104,                                  // LDR r3, [r0, r4, LSL #2]
        ldst(false, true, true, true, false, 0, 5, 1), // STRB r5, [r0, #1]
        ldst(true, true, true, true, false, 0, 6, 3), // LDRB r6, [r0, #3]
    ]);
    t.mem.words(DATA, &[0x10, 0x20, 0x30, 0x40]);
    t.set(0, DATA).set(4, 3).set(5, 0xABCD_EF99);
    t.done();
    assert_eq!((t.r(1), t.r(2)), (0x20, 0x20));
    assert_eq!(t.r(0), DATA - 4);
    assert_eq!(t.r(3), 0x30);
    assert_eq!(t.mem.get(DATA - 3, 1), 0x99);
    assert_eq!(t.r(6), 0x00);
}

#[test]
fn pc_relative_load_and_store_of_pc() {
    let t = exec(
        &[ldr(0, 15, 4), str(15, 1, 0), END, 0xCAFE_F00D],
        &[(1, DATA)],
    );
    assert_eq!(t.r(0), 0xCAFE_F00D);
    assert_eq!(t.mem.get(DATA, 4), CODE + 4 + 8);
}

#[test]
fn unaligned_word_and_halfword_accesses_with_u_set() {
    let mut t = T::arm(&[
        ldr(1, 0, 1),                                // LDR r1, [r0, #1]
        ldst_x(true, 1, true, true, false, 0, 2, 3), // LDRH r2, [r0, #3]
        str(3, 0, 6),                                // STR r3, [r0, #6]
        ldst_x(true, 3, true, true, false, 0, 4, 1), // LDRSH r4, [r0, #1]
    ]);
    t.mem.words(DATA, &[0x4433_2211, 0x8877_6655]);
    t.set(0, DATA).set(3, 0xDDCC_BBAA);
    t.done();
    assert_eq!(t.r(1), 0x5544_3322);
    assert_eq!(t.r(2), 0x5544);
    assert_eq!(t.mem.get(DATA + 4, 4), 0xBBAA_6655);
    assert_eq!(t.mem.get(DATA + 8, 2), 0xDDCC);
    assert_eq!(t.r(4), 0x3322);
}

#[test]
fn legacy_alignment_rotates() {
    let mut t = T::arm(&[
        ldr(1, 0, 1),
        str(3, 0, 6),
        ldst_x(true, 3, true, true, false, 0, 4, 1),
        ldst_x(true, 1, true, true, false, 0, 5, 1),
    ]);
    t.cpu.set_control(0);
    t.mem.words(DATA, &[0x4433_2211, 0x8877_6655]);
    t.set(0, DATA).set(3, 0xDDCC_BBAA);
    t.done();
    assert_eq!(t.r(1), 0x1144_3322);
    assert_eq!(t.mem.get(DATA + 4, 4), 0xDDCC_BBAA);
    // LDRSH from an odd address loads the signed byte.
    assert_eq!(t.r(4), 0x22);
    // LDRH from an odd address: the aligned halfword rotated on the
    // 32-bit bus (ARMv4 behaviour, checked against the ARM7TDMI core).
    assert_eq!(t.r(5), 0x1100_0022);
}

#[test]
fn strict_alignment_faults() {
    let mut t = T::arm(&[mov(5, 1), ldr(1, 0, 1), mov(6, 1)]);
    t.cpu.set_control(1 << 1);
    t.set(0, DATA);
    let e = t.run();
    assert_eq!(e, Exit::DataAbort(Fault::alignment(DATA + 1, false)));
    assert_eq!(t.cpu.pc(), CODE + 4);
    assert_eq!((t.r(1), t.r(5), t.r(6)), (0, 1, 0));
    // LDM needs word alignment even with U set.
    let mut t = T::arm(&[ldm(true, 1, false, true, 0, 0b110)]);
    t.set(0, DATA + 2);
    assert!(matches!(t.run(), Exit::DataAbort(f) if f.status == fsr::ALIGNMENT));
    assert_eq!(t.r(0), DATA + 2);
}

#[test]
fn halfword_and_signed_loads() {
    let mut t = T::arm(&[
        ldst_x(true, 1, true, true, false, 0, 1, 0), // LDRH
        ldst_x(true, 2, true, true, false, 0, 2, 1), // LDRSB
        ldst_x(true, 3, true, true, false, 0, 3, 2), // LDRSH
        ldst_x(false, 1, true, true, true, 0, 4, 8), // STRH r4, [r0, #8]!
        0xE190_50B6,                                 // LDRH r5, [r0, r6]
    ]);
    t.mem.words(DATA, &[0x8081_F0F1]);
    t.set(0, DATA).set(4, 0x1234_5678).set(6, 0);
    t.done();
    assert_eq!(t.r(1), 0xF0F1);
    assert_eq!(t.r(2), 0xFFFF_FFF0);
    assert_eq!(t.r(3), 0xFFFF_8081);
    assert_eq!(t.r(0), DATA + 8);
    assert_eq!(t.r(5), 0x5678);
}

#[test]
fn doubleword_transfers() {
    let mut t = T::arm(&[
        ldst_x(false, 2, true, true, false, 0, 2, 0), // LDRD r2, r3, [r0]
        ldst_x(false, 3, true, true, true, 0, 2, 16), // STRD r2, r3, [r0, #16]!
    ]);
    t.mem.words(DATA, &[0x1111_1111, 0x2222_2222]);
    t.set(0, DATA);
    t.done();
    assert_eq!((t.r(2), t.r(3)), (0x1111_1111, 0x2222_2222));
    assert_eq!(t.mem.get(DATA + 16, 4), 0x1111_1111);
    assert_eq!(t.mem.get(DATA + 20, 4), 0x2222_2222);
    assert_eq!(t.r(0), DATA + 16);
    // An odd first register is undefined.
    let op = ldst_x(false, 2, true, true, false, 0, 3, 0);
    let mut t = T::arm(&[op]);
    assert_eq!(t.run(), Exit::Undefined(op));
}

#[test]
fn block_transfer_modes() {
    let words: Vec<u32> = (0..10).collect();
    for (pu, w, first, base_after) in [
        (1u32, true, 4u32, DATA + 24), // IA!
        (3, false, 5, DATA + 16),      // IB
        (0, false, 3, DATA + 16),      // DA
        (2, true, 2, DATA + 8),        // DB!
    ] {
        let mut t = T::arm(&[ldm(true, pu, false, w, 0, 0b110)]);
        t.mem.words(DATA, &words);
        t.set(0, DATA + 16);
        t.done();
        assert_eq!((t.r(1), t.r(2)), (first, first + 1), "pu {pu}");
        assert_eq!(t.r(0), base_after, "pu {pu}");
    }
    // STMDB sp!, {r1, r2, lr} then LDMIA sp!, {r3, r4, r5}
    let t = exec(
        &[
            ldm(false, 2, false, true, 13, 0x4006),
            ldm(true, 1, false, true, 13, 0x38),
        ],
        &[(13, DATA + 0x100), (1, 11), (2, 22), (14, 33)],
    );
    assert_eq!((t.r(3), t.r(4), t.r(5)), (11, 22, 33));
    assert_eq!(t.r(13), DATA + 0x100);
}

#[test]
fn ldm_pc_interworks() {
    let mut t = T::arm(&[ldm(true, 1, false, false, 0, 0x8000)]);
    t.mem.words(DATA, &[0x2001]);
    t.mem.halves(0x2000, &[0x2007, TEND]);
    t.set(0, DATA);
    t.done();
    assert!(t.cpu.thumb());
    assert_eq!(t.r(0), 7);
    // LDR pc interworks too.
    let mut t = T::arm(&[ldr(15, 0, 0)]);
    t.mem.words(DATA, &[0x2001]);
    t.mem.halves(0x2000, &[0x2007, TEND]);
    t.set(0, DATA);
    t.done();
    assert!(t.cpu.thumb());
}

#[test]
fn user_bank_transfers() {
    let mut t = T::arm(&[
        ldm(false, 1, true, false, 0, 0x6000),
        ldm(true, 1, true, false, 1, 0x6000),
    ]);
    t.cpu.set_cpsr(mode::IRQ);
    t.cpu.set_reg_in_mode(mode::USER, 13, 0x1234);
    t.cpu.set_reg_in_mode(mode::USER, 14, 0x5678);
    t.set(13, 0xAAAA)
        .set(14, 0xBBBB)
        .set(0, DATA)
        .set(1, DATA + 0x40);
    t.mem.words(DATA + 0x40, &[0x99, 0x88]);
    t.done();
    assert_eq!(t.mem.get(DATA, 4), 0x1234);
    assert_eq!(t.mem.get(DATA + 4, 4), 0x5678);
    assert_eq!(t.cpu.reg_in_mode(mode::USER, 13), 0x99);
    assert_eq!(t.cpu.reg_in_mode(mode::USER, 14), 0x88);
    assert_eq!((t.r(13), t.r(14)), (0xAAAA, 0xBBBB));
}

#[test]
fn ldm_exception_return() {
    let mut t = T::arm(&[ldm(true, 1, true, true, 13, 0x8000)]);
    t.cpu.set_cpsr(mode::SUPERVISOR);
    t.cpu.set_spsr(mode::USER | T_BIT | 0x2000_0000);
    t.set(13, DATA);
    t.mem.words(DATA, &[0x2001]);
    t.mem.halves(0x2000, &[0x2005, TEND]);
    t.done();
    assert_eq!(t.cpu.mode(), mode::USER);
    assert!(t.cpu.thumb());
    assert_eq!(t.r(0), 5);
    assert_eq!(t.cpu.reg_in_mode(mode::SUPERVISOR, 13), DATA + 4);
}

#[test]
fn swap() {
    let mut t = T::arm(&[0xE100_2091, 0xE140_3094]); // SWP r2, r1, [r0] ; SWPB r3, r4, [r0]
    t.mem.words(DATA, &[0x1122_3344]);
    t.set(0, DATA).set(1, 0xAABB_CCDD).set(4, 0x55);
    t.done();
    assert_eq!(t.r(2), 0x1122_3344);
    assert_eq!(t.r(3), 0xDD);
    assert_eq!(t.mem.get(DATA, 4), 0xAABB_CC55);
}

const LDREX: u32 = 0xE190_0F9F;
const STREX: u32 = 0xE180_0F90;

#[test]
fn exclusive_monitor() {
    // LDREX r1, [r0] ; ADD r1, r1, #1 ; STREX r2, r1, [r0] ; STREX r3, r1, [r0]
    let code = [
        LDREX | 1 << 12,
        dpi(4, false, 1, 1, 1, 0),
        STREX | 2 << 12 | 1,
        STREX | 3 << 12 | 1,
    ];
    let mut t = T::arm(&code);
    t.mem.words(DATA, &[41]);
    t.set(0, DATA);
    t.done();
    assert_eq!(t.mem.get(DATA, 4), 42);
    assert_eq!((t.r(2), t.r(3)), (0, 1));
    // CLREX in between makes the store fail.
    let mut t = T::arm(&[LDREX | 1 << 12, 0xF57F_F01F, STREX | 2 << 12 | 1]);
    t.mem.words(DATA, &[41]);
    t.set(0, DATA).set(1, 0);
    t.done();
    assert_eq!(t.r(2), 1);
    assert_eq!(t.mem.get(DATA, 4), 41);
    // A different address fails; the global monitor can refuse.
    let mut t = T::arm(&[LDREX | 1 << 12, STREX | 2 << 12 | 4 << 16 | 1]);
    t.set(0, DATA).set(4, DATA + 4);
    t.done();
    assert_eq!(t.r(2), 1);
    let mut t = T::arm(&[LDREX | 1 << 12, STREX | 2 << 12 | 1]);
    t.mem.global_ok = false;
    t.set(0, DATA);
    t.done();
    assert_eq!(t.r(2), 1);
}

#[test]
fn exclusive_sizes_and_alignment() {
    // LDREXD r2, r3, [r0] ; STREXD r1, r4, r5, [r0] ; LDREXB r6, [r7] ; STREXB r8, r9, [r7] ; LDREXH / STREXH
    let code = [
        0xE1B0_2F9F,
        0xE1A0_1F94,
        0xE1D7_6F9F,
        0xE1C7_8F99,
        0xE1FA_BF9F,
        0xE1EA_CF99,
    ];
    let mut t = T::arm(&code);
    t.mem.words(DATA, &[0x1111_1111, 0x2222_2222, 0x0000_ABCD]);
    t.set(0, DATA)
        .set(4, 0xA)
        .set(5, 0xB)
        .set(7, DATA + 9)
        .set(9, 0x77)
        .set(10, DATA + 8);
    t.done();
    assert_eq!((t.r(2), t.r(3)), (0x1111_1111, 0x2222_2222));
    assert_eq!(t.r(1), 0);
    assert_eq!((t.mem.get(DATA, 4), t.mem.get(DATA + 4, 4)), (0xA, 0xB));
    assert_eq!(t.r(6), 0xAB);
    assert_eq!(t.r(8), 0);
    assert_eq!(t.r(11), 0x77CD);
    assert_eq!(t.r(12), 0);
    // Unaligned LDREX is an alignment fault regardless of U.
    let mut t = T::arm(&[LDREX | 1 << 12]);
    t.set(0, DATA + 2);
    assert_eq!(t.run(), Exit::DataAbort(Fault::alignment(DATA + 2, false)));
}

#[test]
fn big_endian_data_with_setend() {
    let t = exec(
        &[
            0xF101_0200,                                 // SETEND BE
            str(0, 1, 0),                                // STR r0, [r1]
            ldst_x(true, 1, true, true, false, 1, 2, 0), // LDRH r2, [r1]
            0xF101_0000,                                 // SETEND LE
            ldr(3, 1, 0),
        ],
        &[(0, 0x1122_3344), (1, DATA)],
    );
    assert_eq!(t.mem.get(DATA, 1), 0x11);
    assert_eq!(t.r(2), 0x1122);
    assert_eq!(t.r(3), 0x4433_2211);
    assert!(t.cpu.cpsr() & E_BIT == 0);
}

#[test]
fn data_aborts_trapped_and_taken() {
    let mut t = T::arm(&[mov(2, 1), ldr(1, 0, 0), mov(3, 1)]);
    t.set(0, 0x4000_0000);
    let e = t.run();
    assert_eq!(e, Exit::DataAbort(Fault::translation(0x4000_0000, false)));
    assert_eq!(t.cpu.pc(), CODE + 4);
    // Taken through the vector: abort mode, LR = instruction + 8.
    let mut t = T::arm(&[mov(2, 1), str(1, 0, 0), mov(3, 1)]);
    t.cpu.set_traps(trap::ALL & !trap::DATA_ABORT);
    t.mem.words(vector::DATA_ABORT, &[END]);
    t.set(0, 0x4000_0000);
    let before = t.cpu.cpsr();
    t.done();
    assert_eq!(t.cpu.mode(), mode::ABORT);
    assert_eq!(t.r(14), CODE + 4 + 8);
    assert_eq!(t.cpu.spsr(), before);
    assert_eq!(
        t.mem.aborts,
        vec![(Fault::translation(0x4000_0000, true), false)]
    );
    assert!(t.cpu.cpsr() & (I_BIT | A_BIT) == I_BIT | A_BIT);
}

#[test]
fn prefetch_abort() {
    let mut t = T::arm(&[0xE12F_FF10]); // BX r0
    t.set(0, 0x4000_0000);
    assert_eq!(
        t.run(),
        Exit::PrefetchAbort(Fault::translation(0x4000_0000, false))
    );
    assert_eq!(t.cpu.pc(), 0x4000_0000);
}

fn fast_table(t: &mut T) -> Arc<FastMem> {
    let fm = Arc::new(FastMem::new());
    // SAFETY: the RAM outlives the core within the test.
    unsafe {
        fm.map(0, SIZE as u32, t.mem.ram.as_mut_ptr(), true, true);
        t.cpu.set_fastmem(fm.clone());
    }
    fm
}

#[test]
fn fast_memory_bypasses_the_bus() {
    let mut t = T::arm(&[
        str(1, 0, 0),
        ldr(2, 0, 0),
        ldr(3, 0, 0xFFE), // crosses into the next page
        str(1, 0, 0xFFE), // store crossing the page
        ldst_x(false, 1, true, true, false, 0, 1, 0x20),
        ldm(false, 1, false, false, 0, 0x6),
    ]);
    let _fm = fast_table(&mut t);
    t.mem.words(DATA + 0x1000, &[0xAABB_CCDD]);
    t.set(0, DATA).set(1, 0x1234_5678).set(2, 0x9999);
    t.done();
    assert_eq!(t.r(2), 0x1234_5678);
    assert_eq!(t.r(3), 0xCCDD_0000);
    assert_eq!(t.mem.get(DATA + 0xFFE, 4), 0x1234_5678);
    assert_eq!(t.mem.get(DATA + 0x20, 2), 0x5678);
    assert_eq!(t.mem.bus_writes, 0);
    // Unmapping routes accesses back to the bus.
    _fm.unmap(DATA, 0x1000);
    t.cpu.set_pc(CODE);
    t.done();
    assert!(t.mem.bus_writes > 0);
}

#[test]
fn store_into_the_running_block_takes_effect() {
    // The second instruction overwrites a later one in the same block.
    let mut t = T::arm(&[
        ldr(1, 15, 12),
        str(1, 15, 0),
        0xE1A0_0000,
        mov(2, 1),
        END,
        mov(2, 2),
    ]);
    t.done();
    assert_eq!(t.r(2), 2);
    // The same with fast memory.
    let mut t = T::arm(&[
        ldr(1, 15, 12),
        str(1, 15, 0),
        0xE1A0_0000,
        mov(2, 1),
        END,
        mov(2, 2),
    ]);
    let _fm = fast_table(&mut t);
    t.done();
    assert_eq!(t.r(2), 2);
}

#[test]
fn external_code_changes_need_invalidation() {
    let mut t = T::arm(&[mov(2, 1)]);
    t.done();
    assert_eq!(t.r(2), 1);
    t.mem.words(CODE, &[mov(2, 2)]);
    t.cpu.set_pc(CODE);
    t.done();
    assert_eq!(t.r(2), 1, "stale block until invalidated");
    t.cpu.invalidate_range(CODE, 4);
    t.cpu.set_pc(CODE);
    t.done();
    assert_eq!(t.r(2), 2);
    // Guest I-cache invalidation (MCR p15, 0, r0, c7, c5, 0) drops it too.
    t.mem.words(CODE, &[0xEE07_0F15, mov(2, 3), END]);
    t.cpu.invalidate_all();
    t.cpu.set_pc(CODE);
    t.done();
    assert_eq!(t.r(2), 3);
    t.mem.words(CODE + 4, &[mov(2, 4)]);
    t.cpu.set_pc(CODE);
    t.done();
    assert_eq!(t.r(2), 4);
}
