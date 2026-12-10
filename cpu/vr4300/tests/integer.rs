mod common;

use aruannex_vr4300::{Vr4300, exc, reg};
use common::*;

fn run(prog: &[u32]) -> (Vr4300, Flat) {
    let (mut cpu, mut bus) = setup(prog);
    run_prog(&mut cpu, &mut bus, prog.len());
    (cpu, bus)
}

#[test]
fn reset_state() {
    let cpu = Vr4300::new();
    assert_eq!(cpu.pc, 0xFFFF_FFFF_BFC0_0000);
    assert_eq!(cpu.cop0_read(reg::STATUS) as u32, 0x0040_0004); // BEV | ERL
    assert_eq!(cpu.cop0_read(reg::RANDOM), 31);
    assert_eq!(cpu.cop0_read(reg::PRID), 0xB22);
    assert_eq!(cpu.cop0_read(reg::CONFIG) as u32, 0x7006_E463);
    // Hardware power-on readings (krom's COP0Register / COP0Cause).
    assert_eq!(cpu.cop0_read(reg::CAUSE) as u32 & 0x7FFF_FF03, 0x3000_0000);
    assert_eq!(cpu.cop0_read(reg::EPC), u64::MAX);
    assert_eq!(cpu.cop0_read(reg::ERROREPC), u64::MAX);
}

#[test]
fn ce_survives_writes_and_other_exceptions() {
    // CE is read-only to MTC0 and only Coprocessor Unusable loads it.
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::CAUSE, 0xFFFF_FFFF);
    assert_eq!(cpu.cop0_read(reg::CAUSE) as u32 & 0x7FFF_FF03, 0x3000_0300);
    cpu.cop0_write(reg::CAUSE, 0);
    assert_eq!(cpu.cop0_read(reg::CAUSE) as u32 & 0x7FFF_FF03, 0x3000_0000);
    let (mut cpu, mut bus) = setup(&[fop(16, 0, 0, 0, 0), NOP]);
    cpu.cop0_write(reg::STATUS, 0);
    cpu.step(&mut bus); // CpU(1)
    assert_eq!((cpu.cop0_read(reg::CAUSE) >> 28) & 3, 1);
    cpu.cop0_write(reg::STATUS, 0);
    cpu.pc = PROG_VA + 4;
    cpu.next_pc = cpu.pc + 4;
    bus.w32(PROG + 4, r(0x0C, 0, 0, 0, 0));
    cpu.step(&mut bus); // syscall
    assert_eq!(cause_code(&cpu), exc::SYS);
    assert_eq!((cpu.cop0_read(reg::CAUSE) >> 28) & 3, 1);
}

#[test]
fn thirty_two_bit_results_sign_extend() {
    let mut p = li32(8, 0x7FFF_FFFF);
    p.push(i(ADDIU, 8, 9, 1)); // addiu t1, t0, 1 -> 0xFFFFFFFF80000000
    p.push(r(0x00, 0, 8, 10, 1)); // sll t2, t0, 1 -> 0xFFFFFFFFFFFFFFFE
    p.extend(li64(11, 0x0000_0001_8000_0000));
    p.push(r(0x02, 0, 11, 12, 0)); // srl t4, t3, 0 -> low word sign-extended
    p.push(r(0x03, 0, 11, 13, 4)); // sra t5, t3, 4: 64-bit shift, low 32 kept
    p.push(r(0x21, 11, 0, 14, 0)); // addu t6, t3, zero
    p.push(i(LUI, 0, 15, 0x8000));
    let (cpu, _) = run(&p);
    assert_eq!(cpu.gpr[9], 0xFFFF_FFFF_8000_0000);
    assert_eq!(cpu.gpr[10], 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(cpu.gpr[12], 0xFFFF_FFFF_8000_0000);
    assert_eq!(cpu.gpr[13], 0x0000_0000_1800_0000);
    assert_eq!(cpu.gpr[14], 0xFFFF_FFFF_8000_0000);
    assert_eq!(cpu.gpr[15], 0xFFFF_FFFF_8000_0000);
}

#[test]
fn add_overflow_traps_without_writing() {
    let mut p = li32(8, 0x7FFF_FFFF);
    p.push(i(ADDIU, 0, 9, 0x1234));
    p.push(i(ADDI, 8, 9, 1)); // overflows: t1 unchanged
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.gpr[9], 0x1234);
    assert_eq!(cause_code(&cpu), exc::OV);
    assert_eq!(cpu.cop0_read(reg::EPC), PROG_VA + 12);
    assert_eq!(cpu.pc, 0xFFFF_FFFF_8000_0180);
    assert_ne!(cpu.cop0_read(reg::STATUS) & 2, 0, "EXL set");
}

#[test]
fn dadd_overflow_and_daddu_wrap() {
    let mut p = li64(8, 0x7FFF_FFFF_FFFF_FFFF);
    p.push(r(0x2D, 8, 8, 9, 0)); // daddu
    p.push(i(DADDI, 8, 10, 1)); // overflow
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, p.len());
    assert_eq!(cpu.gpr[9], 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(cpu.gpr[10], 0);
    assert_eq!(cause_code(&cpu), exc::OV);
}

#[test]
fn multiply_and_divide() {
    let mut p = li32(8, 0xFFFF_FFFE); // -2
    p.extend(li32(9, 0x7000_0000));
    p.push(r(0x18, 8, 9, 0, 0)); // mult
    p.push(r(0x10, 0, 0, 10, 0)); // mfhi t2
    p.push(r(0x12, 0, 0, 11, 0)); // mflo t3
    p.push(r(0x19, 8, 9, 0, 0)); // multu
    p.push(r(0x10, 0, 0, 12, 0));
    p.push(r(0x12, 0, 0, 13, 0));
    p.push(r(0x1A, 9, 0, 0, 0)); // div by zero (positive)
    p.push(r(0x10, 0, 0, 14, 0));
    p.push(r(0x12, 0, 0, 15, 0));
    p.push(r(0x1A, 8, 0, 0, 0)); // div by zero (negative)
    p.push(r(0x12, 0, 0, 16, 0));
    p.extend(li32(17, 0x8000_0000));
    p.push(i(ADDIU, 0, 18, 0xFFFF));
    p.push(r(0x1A, 17, 18, 0, 0)); // INT_MIN / -1
    p.push(r(0x12, 0, 0, 19, 0));
    p.push(r(0x10, 0, 0, 20, 0));
    p.push(r(0x1B, 9, 0, 0, 0)); // divu by zero
    p.push(r(0x12, 0, 0, 21, 0));
    p.push(r(0x1D, 8, 8, 0, 0)); // dmultu
    p.push(r(0x10, 0, 0, 22, 0));
    p.push(r(0x12, 0, 0, 23, 0));
    let (cpu, _) = run(&p);
    let prod = (-2i64) * 0x7000_0000;
    assert_eq!(cpu.gpr[10], (prod >> 32) as i32 as i64 as u64);
    assert_eq!(cpu.gpr[11], prod as i32 as i64 as u64);
    let uprod = 0xFFFF_FFFEu64 * 0x7000_0000;
    assert_eq!(cpu.gpr[12], (uprod >> 32) as i32 as i64 as u64);
    assert_eq!(cpu.gpr[13], uprod as i32 as i64 as u64);
    assert_eq!(cpu.gpr[14], 0x7000_0000);
    assert_eq!(cpu.gpr[15], u64::MAX);
    assert_eq!(cpu.gpr[16], 1);
    assert_eq!(cpu.gpr[19], 0xFFFF_FFFF_8000_0000);
    assert_eq!(cpu.gpr[20], 0);
    assert_eq!(cpu.gpr[21], u64::MAX);
    let big = (u64::MAX - 1) as u128 * (u64::MAX - 1) as u128;
    assert_eq!(cpu.gpr[22], (big >> 64) as u64);
    assert_eq!(cpu.gpr[23], big as u64);
}

#[test]
fn multiply_divide_cost_cycles() {
    let p = [
        r(0x18, 0, 0, 0, 0),
        r(0x1A, 0, 0, 0, 0),
        r(0x1E, 0, 0, 0, 0),
        NOP,
    ];
    let (mut cpu, mut bus) = setup(&p);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.step(&mut bus), 36);
    assert_eq!(cpu.step(&mut bus), 68);
    assert_eq!(cpu.step(&mut bus), 1);
}

#[test]
fn branch_delay_slot_runs() {
    let p = [
        i(BEQ, 0, 0, 2),    // -> +12
        i(ADDIU, 0, 8, 1),  // delay slot: runs
        i(ADDIU, 0, 9, 1),  // skipped
        i(ADDIU, 0, 10, 1), // target
    ];
    let (cpu, _) = run(&p);
    assert_eq!((cpu.gpr[8], cpu.gpr[9], cpu.gpr[10]), (1, 0, 1));
}

#[test]
fn likely_branch_nullifies_slot_when_not_taken() {
    let p = [
        i(BNEL, 0, 0, 2),  // not taken
        i(ADDIU, 0, 8, 1), // nullified
        i(ADDIU, 0, 9, 1),
        i(BEQL, 0, 0, 2),   // taken
        i(ADDIU, 0, 10, 1), // runs
        i(ADDIU, 0, 11, 1), // skipped
    ];
    let (cpu, _) = run(&p);
    assert_eq!(
        (cpu.gpr[8], cpu.gpr[9], cpu.gpr[10], cpu.gpr[11]),
        (0, 1, 1, 0)
    );
}

#[test]
fn jal_links_past_the_delay_slot() {
    let p = [
        j(3, 0x8000_100C), // jal +12
        i(ADDIU, 0, 8, 7),
        NOP,
        i(ADDIU, 0, 9, 1),
    ];
    let (cpu, _) = run(&p);
    assert_eq!(cpu.gpr[31], PROG_VA + 8);
    assert_eq!(cpu.gpr[8], 7);
    assert_eq!(cpu.gpr[9], 1);
}

#[test]
fn bltzal_links_even_when_not_taken() {
    let p = [regimm(0x10, 0, 5), NOP];
    let (cpu, _) = run(&p);
    assert_eq!(cpu.gpr[31], PROG_VA + 8);
}

#[test]
fn exception_in_delay_slot_sets_bd_and_branch_epc() {
    let p = [
        i(BEQ, 0, 0, 4),
        r(0x0C, 0, 0, 0, 0), // syscall in the slot
    ];
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 2);
    assert_eq!(cause_code(&cpu), exc::SYS);
    assert_eq!(cpu.cop0_read(reg::EPC), PROG_VA);
    assert_ne!(cpu.cop0_read(reg::CAUSE) as u32 & 0x8000_0000, 0);
    assert_eq!(cpu.pc, 0xFFFF_FFFF_8000_0180);
}

#[test]
fn eret_returns_and_clears_llbit() {
    let mut p = li32(8, 0x8000_1100);
    p.push(mtc0(8, 14)); // EPC
    p.push(i(ADDIU, 0, 9, 2)); // EXL
    p.push(mtc0(9, 12));
    p.push(i(LL, 28, 10, 0x200)); // llbit = 1
    p.push(co0(0x18)); // eret
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 6);
    assert!(cpu.llbit);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0xFFFF_FFFF_8000_1100);
    assert!(!cpu.llbit);
    assert_eq!(cpu.cop0_read(reg::STATUS) & 2, 0);
}

#[test]
fn ll_sc_pair() {
    let p = [
        i(LL, 28, 8, 0x200),
        i(ADDIU, 8, 8, 5),
        i(SC, 28, 8, 0x200), // succeeds: t0 = 1
        i(ADDIU, 0, 9, 9),
        i(SC, 28, 9, 0x200), // llbit still set -> succeeds again
    ];
    let (mut cpu, mut bus) = setup(&p);
    bus.w32(0x200, 10);
    run_prog(&mut cpu, &mut bus, p.len());
    assert_eq!(cpu.gpr[8], 1);
    assert_eq!(bus.r32(0x200), 9);
    // A failed SC writes nothing and returns 0.
    let p2 = [i(ADDIU, 0, 9, 77), i(SC, 28, 9, 0x200)];
    let (mut cpu, mut bus2) = setup(&p2);
    bus2.w32(0x200, 3);
    run_prog(&mut cpu, &mut bus2, p2.len());
    assert_eq!(cpu.gpr[9], 0);
    assert_eq!(bus2.r32(0x200), 3);
}

#[test]
fn byte_and_half_lanes() {
    let p = [
        i(LB, 28, 8, 0x201),
        i(LBU, 28, 9, 0x201),
        i(LH, 28, 10, 0x202),
        i(LHU, 28, 11, 0x202),
        i(ADDIU, 0, 12, 0x5A),
        i(SB, 28, 12, 0x206),
        i(ADDIU, 0, 13, 0x1234),
        i(SH, 28, 13, 0x20C),
    ];
    let (mut cpu, mut bus) = setup(&p);
    bus.w32(0x200, 0x1280_FEDC);
    bus.w32(0x204, 0x1111_1111);
    bus.w32(0x20C, 0x2222_2222);
    run_prog(&mut cpu, &mut bus, p.len());
    assert_eq!(cpu.gpr[8], 0xFFFF_FFFF_FFFF_FF80);
    assert_eq!(cpu.gpr[9], 0x80);
    assert_eq!(cpu.gpr[10], 0xFFFF_FFFF_FFFF_FEDC);
    assert_eq!(cpu.gpr[11], 0xFEDC);
    assert_eq!(bus.r32(0x204), 0x1111_5A11);
    assert_eq!(bus.r32(0x20C), 0x1234_2222);
}

#[test]
fn unaligned_word_loads() {
    // memory 0x200: 00 11 22 33 44 55 66 77
    for k in 0..4u16 {
        let p = [
            i(LUI, 0, 8, 0xAABB),
            i(ORI, 8, 8, 0xCCDD),
            i(LWL, 28, 8, 0x200 + k),
            i(LUI, 0, 9, 0xAABB),
            i(ORI, 9, 9, 0xCCDD),
            i(LWR, 28, 9, 0x200 + k),
        ];
        let (mut cpu, mut bus) = setup(&p);
        bus.w64(0x200, 0x0011_2233_4455_6677);
        run_prog(&mut cpu, &mut bus, p.len());
        let word = 0x0011_2233u32;
        let lwl = (0xAABB_CCDDu32 & ((1u64 << (8 * k)) - 1) as u32) | (word << (8 * k));
        let sh = 24 - 8 * k as u32;
        let keep = if sh == 0 { 0 } else { !(u32::MAX >> sh) };
        let lwr = (0xAABB_CCDDu32 & keep) | (word >> sh);
        assert_eq!(cpu.gpr[8], lwl as i32 as i64 as u64, "lwl k={k}");
        assert_eq!(cpu.gpr[9], lwr as i32 as i64 as u64, "lwr k={k}");
    }
}

#[test]
fn unaligned_word_stores() {
    for k in 0..4u16 {
        let p = [
            i(LUI, 0, 8, 0xAABB),
            i(ORI, 8, 8, 0xCCDD),
            i(SWL, 28, 8, 0x200 + k),
            i(SWR, 28, 8, 0x208 + k),
        ];
        let (mut cpu, mut bus) = setup(&p);
        bus.w32(0x200, 0x0011_2233);
        bus.w32(0x208, 0x0011_2233);
        run_prog(&mut cpu, &mut bus, p.len());
        let bytes_l: [u32; 4] = [0xAABB_CCDD, 0x00AA_BBCC, 0x0011_AABB, 0x0011_22AA];
        let bytes_r: [u32; 4] = [0xDD11_2233, 0xCCDD_2233, 0xBBCC_DD33, 0xAABB_CCDD];
        assert_eq!(bus.r32(0x200), bytes_l[k as usize], "swl k={k}");
        assert_eq!(bus.r32(0x208), bytes_r[k as usize], "swr k={k}");
    }
}

#[test]
fn unaligned_doubleword_access() {
    let m = 0x0011_2233_4455_6677u64;
    let reg_v = 0xAABB_CCDD_EEFF_1122u64;
    for k in 0..8u16 {
        let mut p = li64(8, reg_v);
        p.extend(li64(9, reg_v));
        p.push(i(LDL, 28, 8, 0x200 + k));
        p.push(i(LDR, 28, 9, 0x200 + k));
        p.extend(li64(10, reg_v));
        p.push(i(SDL, 28, 10, 0x300 + k));
        p.push(i(SDR, 28, 10, 0x308 + k));
        let (mut cpu, mut bus) = setup(&p);
        bus.w64(0x200, m);
        bus.w64(0x300, m);
        bus.w64(0x308, m);
        run_prog(&mut cpu, &mut bus, p.len());
        let s = 8 * k as u32;
        let low = if s == 0 { 0 } else { (1u64 << s) - 1 };
        assert_eq!(cpu.gpr[8], (reg_v & low) | (m << s), "ldl {k}");
        let sh = 56 - s;
        let high = if sh == 0 { 0 } else { !(u64::MAX >> sh) };
        assert_eq!(cpu.gpr[9], (reg_v & high) | (m >> sh), "ldr {k}");
        let lmask = u64::MAX >> s;
        assert_eq!(
            bus.r64(0x300),
            (m & !lmask) | ((reg_v >> s) & lmask),
            "sdl {k}"
        );
        let rmask = u64::MAX << sh;
        assert_eq!(
            bus.r64(0x308),
            (m & !rmask) | ((reg_v << sh) & rmask),
            "sdr {k}"
        );
    }
}

#[test]
fn misaligned_load_is_address_error() {
    let p = [i(ADDIU, 0, 8, 0x55), i(LW, 28, 8, 0x202)];
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 2);
    assert_eq!(cause_code(&cpu), exc::ADEL);
    assert_eq!(cpu.cop0_read(reg::BADVADDR), 0xFFFF_FFFF_8000_0202);
    assert_eq!(cpu.gpr[8], 0x55);
    let p = [i(SD, 28, 0, 0x204)];
    let (mut cpu, mut bus) = setup(&p);
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::ADES);
}

#[test]
fn jump_to_misaligned_target_faults_on_fetch() {
    let mut p = li32(8, 0x8000_1102);
    p.push(r(0x08, 8, 0, 0, 0)); // jr
    p.push(NOP);
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 5);
    assert_eq!(cause_code(&cpu), exc::ADEL);
    assert_eq!(cpu.cop0_read(reg::EPC), 0xFFFF_FFFF_8000_1102);
    assert_eq!(cpu.cop0_read(reg::BADVADDR), 0xFFFF_FFFF_8000_1102);
}

#[test]
fn traps() {
    let p = [i(ADDIU, 0, 8, 3), regimm(0x0C, 8, 3)]; // teqi t0, 3
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 2);
    assert_eq!(cause_code(&cpu), exc::TR);
    let p = [i(ADDIU, 0, 8, 3), r(0x36, 8, 0, 0, 0), NOP]; // tne t0, zero
    let (mut cpu, mut bus) = setup(&p);
    steps(&mut cpu, &mut bus, 2);
    assert_eq!(cause_code(&cpu), exc::TR);
    let p = [r(0x34, 0, 8, 0, 0), i(ADDIU, 0, 8, 1), r(0x30, 0, 8, 0, 0)]; // teq 0,0 traps
    let (mut cpu, mut bus) = setup(&p);
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::TR);
}

#[test]
fn reserved_instruction_and_64bit_ops_in_user_mode() {
    let (mut cpu, mut bus) = setup(&[0x7C00_0000]);
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::RI);
    // User mode with UX=0: DADDU is reserved. kuseg program at 0x1000
    // needs the TLB, so map it.
    let (mut cpu, mut bus) = setup(&[]);
    bus.load(0x1000, &[r(0x2D, 0, 0, 8, 0)]);
    map_identity_page(&mut cpu, 0x0000_0000);
    cpu.cop0_write(reg::STATUS, 0x0000_0010); // KSU = user
    cpu.pc = 0x1000;
    cpu.next_pc = 0x1004;
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::RI);
}

#[test]
fn cop_unusable_sets_ce() {
    let (mut cpu, mut bus) = setup(&[fop(16, 0, 0, 0, 0)]);
    cpu.cop0_write(reg::STATUS, 0);
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::CPU);
    assert_eq!((cpu.cop0_read(reg::CAUSE) >> 28) & 3, 1);
    let (mut cpu, mut bus) = setup(&[i(0x12, 0, 0, 0)]);
    cpu.step(&mut bus);
    assert_eq!((cpu.cop0_read(reg::CAUSE) >> 28) & 3, 2);
}

#[test]
fn kernel_segment_access_from_user_mode_is_address_error() {
    let (mut cpu, mut bus) = setup(&[]);
    let mut prog = li32(8, 0x8000_0000);
    prog.push(i(LW, 8, 9, 0));
    bus.load(0x1000, &prog);
    map_identity_page(&mut cpu, 0);
    cpu.cop0_write(reg::STATUS, 0x0000_0010);
    cpu.pc = 0x1000;
    cpu.next_pc = 0x1004;
    steps(&mut cpu, &mut bus, 3);
    assert_eq!(cause_code(&cpu), exc::ADEL);
    assert_eq!(cpu.cop0_read(reg::BADVADDR), 0xFFFF_FFFF_8000_0000);
}

#[test]
fn count_compare_raises_ip7() {
    let (mut cpu, mut bus) = setup(&[]);
    for k in 0..64 {
        bus.w32(PROG + 4 * k, NOP);
    }
    cpu.cop0_write(reg::COUNT, 0);
    cpu.cop0_write(reg::COMPARE, 10);
    // IE + IM7.
    cpu.cop0_write(reg::STATUS, 0x3400_8001);
    let mut taken_at = None;
    for n in 0..40 {
        cpu.step(&mut bus);
        if cpu.pc == 0xFFFF_FFFF_8000_0180 {
            taken_at = Some(n);
            break;
        }
    }
    // Count ticks every other cycle: 20 instructions reach 10.
    assert_eq!(taken_at, Some(20));
    assert_eq!(cause_code(&cpu), exc::INT);
    assert_ne!(cpu.cop0_read(reg::CAUSE) & 0x8000, 0);
    // Writing Compare acknowledges.
    cpu.cop0_write(reg::COMPARE, 0);
    assert_eq!(cpu.cop0_read(reg::CAUSE) & 0x8000, 0);
}

#[test]
fn external_interrupt_needs_ie_and_mask() {
    let (mut cpu, mut bus) = setup(&[NOP, NOP, NOP, NOP]);
    cpu.set_ip(1); // IP2
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, PROG_VA + 4, "IE clear: no interrupt");
    cpu.cop0_write(reg::STATUS, 0x3400_0401); // IE + IM2
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0xFFFF_FFFF_8000_0180);
    assert_eq!(cpu.cop0_read(reg::EPC), PROG_VA + 4);
    assert_eq!(cpu.cop0_read(reg::CAUSE) & 0xFF00, 0x0400);
}

#[test]
fn software_interrupt_via_cause() {
    let (mut cpu, mut bus) = setup(&[NOP, NOP]);
    cpu.cop0_write(reg::STATUS, 0x3400_0101);
    cpu.cop0_write(reg::CAUSE, 0x100);
    cpu.step(&mut bus);
    assert_eq!(cause_code(&cpu), exc::INT);
}

#[test]
fn cop0_masks_and_random() {
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::STATUS, 0xFFFF_FFFF);
    assert_eq!(cpu.cop0_read(reg::STATUS) as u32, 0xFF57_FFFF);
    cpu.cop0_write(reg::CONFIG, 0);
    assert_eq!(cpu.cop0_read(reg::CONFIG) as u32, 0x7006_6460);
    cpu.cop0_write(reg::ENTRYHI, u64::MAX);
    assert_eq!(cpu.cop0_read(reg::ENTRYHI), 0xC000_00FF_FFFF_E0FF);
    cpu.cop0_write(reg::PAGEMASK, 0xFFFF_FFFF);
    assert_eq!(cpu.cop0_read(reg::PAGEMASK), 0x01FF_E000);
    // Unused registers echo the last write.
    cpu.cop0_write(reg::EPC, 0x1234_5678_9ABC_DEF0);
    assert_eq!(cpu.cop0_read(7), 0x1234_5678_9ABC_DEF0);
    // Random counts down to Wired and wraps to 31.
    cpu.cop0_write(reg::STATUS, 0);
    cpu.cop0_write(reg::WIRED, 28);
    assert_eq!(cpu.cop0_read(reg::RANDOM), 31);
    let mut bus = Flat::new();
    let mut seen = vec![];
    cpu.pc = 0xFFFF_FFFF_8000_1000;
    cpu.next_pc = cpu.pc + 4;
    for _ in 0..5 {
        cpu.step(&mut bus);
        seen.push(cpu.cop0_read(reg::RANDOM));
    }
    assert_eq!(seen, vec![30, 29, 28, 31, 30]);
}

#[test]
fn nmi_enters_reset_vector_with_sr() {
    let (mut cpu, mut bus) = setup(&[NOP, NOP]);
    cpu.step(&mut bus);
    cpu.nmi();
    assert_eq!(cpu.pc, 0xFFFF_FFFF_BFC0_0000);
    assert_eq!(cpu.cop0_read(reg::ERROREPC), PROG_VA + 4);
    let st = cpu.cop0_read(reg::STATUS) as u32;
    assert_eq!(st & 0x0050_0004, 0x0050_0004);
}

#[test]
fn bev_moves_vectors() {
    let (mut cpu, mut bus) = setup(&[r(0x0D, 0, 0, 0, 0)]);
    cpu.cop0_write(reg::STATUS, 0x3440_0000);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0xFFFF_FFFF_BFC0_0380);
    assert_eq!(cause_code(&cpu), exc::BP);
}

#[test]
fn savestate_roundtrip() {
    let (mut cpu, mut bus) = setup(&[i(ADDIU, 0, 8, 1), i(ADDIU, 8, 8, 1), NOP]);
    cpu.step(&mut bus);
    cpu.fpr[3] = 0xDEAD;
    let mut w = aruan_snap::Writer::new();
    cpu.save(&mut w);
    let bytes = w.buf;
    let mut other = Vr4300::new();
    other.load(&mut aruan_snap::Reader::new(&bytes)).unwrap();
    assert_eq!(other.pc, cpu.pc);
    assert_eq!(other.gpr, cpu.gpr);
    assert_eq!(other.fpr[3], 0xDEAD);
    assert_eq!(other.cop0_read(reg::STATUS), cpu.cop0_read(reg::STATUS));
    other.step(&mut bus);
    assert_eq!(other.gpr[8], 2);
}

#[test]
fn disassembles() {
    assert_eq!(
        aruannex_vr4300::disasm(i(ADDIU, 29, 29, 0xFFE8), 0),
        "addiu   sp, sp, -24"
    );
    assert_eq!(aruannex_vr4300::disasm(0, 0), "nop");
    assert_eq!(
        aruannex_vr4300::disasm(i(LW, 29, 31, 0x14), 0),
        "lw      ra, 20(sp)"
    );
    assert_eq!(
        aruannex_vr4300::disasm(fop(16, 0, 2, 4, 6), 0),
        "add.s   f6, f4, f2"
    );
    assert_eq!(aruannex_vr4300::disasm(co0(0x18), 0), "eret");
}
