//! PSR transfers, modes and banking, CPS / SRS / RFE, exceptions and
//! interrupts, trap exits, hints, CP15.

use super::*;

const MSR_REG: u32 = 0xE120_F000; // | mask << 16 | rm
const MRS_CPSR: u32 = 0xE10F_0000; // | rd << 12

#[test]
fn msr_mrs_fields() {
    // MSR CPSR_fs, r0 ; MRS r1, CPSR
    let mut t = T::arm(&[MSR_REG | 0xC << 16, MRS_CPSR | 1 << 12]);
    t.set(0, 0xF80A_0000);
    t.done();
    assert_eq!(t.r(1), 0xF80A_0000 | mode::SYSTEM);
    assert_eq!(t.flags(), 0xF);
    // MSR SPSR_fsxc / MRS SPSR in supervisor mode.
    let mut t = T::arm(&[0xE16F_F000, 0xE14F_2000]);
    t.cpu.set_cpsr(mode::SUPERVISOR);
    t.set(0, 0x1234_0010);
    t.done();
    assert_eq!(t.r(2), 0x1234_0010);
}

#[test]
fn user_mode_msr_writes_only_flags_ge_and_e() {
    let mut t = T::arm(&[MSR_REG | 0xF << 16, MRS_CPSR | 1 << 12]);
    t.cpu.set_cpsr(mode::USER);
    t.set(0, 0xF80F_02D3);
    t.done();
    assert_eq!(t.r(1), 0xF80F_0200 | mode::USER);
    assert_eq!(t.cpu.mode(), mode::USER);
}

#[test]
fn mode_switch_banks_registers() {
    // MSR CPSR_c, #0xD1 (FIQ) ; MOV r8, #1 ; MOV r13, #2 ; MSR CPSR_c, #0xDF (system)
    let mut t = T::arm(&[0xE321_F0D1, mov(8, 1), mov(13, 2), 0xE321_F0DF]);
    t.set(8, 0x88).set(13, 0xDD);
    t.done();
    assert_eq!((t.r(8), t.r(13)), (0x88, 0xDD));
    assert_eq!(t.cpu.reg_in_mode(mode::FIQ, 8), 1);
    assert_eq!(t.cpu.reg_in_mode(mode::FIQ, 13), 2);
    assert_eq!(t.cpu.reg_in_mode(mode::IRQ, 8), 0x88);
    // Every privileged bank keeps its own r13 / r14.
    let mut c = Arm11::new(0);
    for (i, m) in [
        mode::SUPERVISOR,
        mode::ABORT,
        mode::UNDEFINED,
        mode::IRQ,
        mode::FIQ,
        mode::SYSTEM,
    ]
    .iter()
    .enumerate()
    {
        c.set_cpsr(*m);
        c.set_reg(13, i as u32 * 16);
        c.set_reg(14, i as u32 * 16 + 1);
    }
    for (i, m) in [
        mode::SUPERVISOR,
        mode::ABORT,
        mode::UNDEFINED,
        mode::IRQ,
        mode::FIQ,
        mode::USER,
    ]
    .iter()
    .enumerate()
    {
        let i = if *m == mode::USER { 5 } else { i } as u32;
        assert_eq!(c.reg_in_mode(*m, 13), i * 16);
        assert_eq!(c.reg_in_mode(*m, 14), i * 16 + 1);
    }
}

#[test]
fn cps_changes_masks_and_mode_only_when_privileged() {
    // CPSID if ; CPS #0x13 ; MRS r1, CPSR
    let mut t = T::arm(&[0xF10C_00C0, 0xF102_0013, MRS_CPSR | 1 << 12]);
    t.done();
    assert_eq!(t.r(1) & 0xFF, 0xC0 | mode::SUPERVISOR);
    // CPSIE i
    let mut t = T::arm(&[0xF108_0080]);
    t.cpu.set_cpsr(mode::SYSTEM | I_BIT | F_BIT);
    t.done();
    assert_eq!(t.cpu.cpsr() & 0xFF, F_BIT | mode::SYSTEM);
    let mut t = T::arm(&[0xF10C_00C0, 0xF102_0013]);
    t.cpu.set_cpsr(mode::USER);
    t.done();
    assert_eq!(t.cpu.cpsr() & 0xFF, mode::USER);
}

#[test]
fn srs_and_rfe() {
    // SRSDB sp!, #0x13 ; RFEIA sp!
    let mut t = T::arm(&[0xF96D_0513, 0xF8BD_0A00]);
    t.cpu.set_cpsr(mode::SUPERVISOR);
    t.cpu.set_spsr(mode::SYSTEM | 0x4000_0000);
    t.set(13, DATA + 0x20).set(14, 0x3000);
    t.mem.words(0x3000, &[mov(5, 5), END]);
    t.done();
    assert_eq!(t.mem.get(DATA + 0x18, 4), 0x3000);
    assert_eq!(t.mem.get(DATA + 0x1C, 4), mode::SYSTEM | 0x4000_0000);
    assert_eq!(t.cpu.mode(), mode::SYSTEM);
    assert_eq!(t.flags(), 4);
    assert_eq!(t.r(5), 5);
    assert_eq!(t.cpu.reg_in_mode(mode::SUPERVISOR, 13), DATA + 0x20);
}

#[test]
fn exception_return_with_subs_pc_lr() {
    // SUBS pc, lr, #4 from IRQ mode back to Thumb system code.
    let mut t = T::arm(&[dpi(2, true, 14, 15, 4, 0)]);
    t.cpu.set_cpsr(mode::IRQ);
    t.cpu.set_spsr(mode::SYSTEM | T_BIT);
    t.set(14, 0x2004);
    t.mem.halves(0x2000, &[0x2003, TEND]);
    t.done();
    assert!(t.cpu.thumb());
    assert_eq!(t.cpu.mode(), mode::SYSTEM);
    assert_eq!(t.r(0), 3);
}

#[test]
fn trapped_exits() {
    // SVC with a 24-bit comment.
    let mut t = T::arm(&[0xEF12_3456, mov(1, 1)]);
    assert_eq!(t.run(), Exit::Svc(0x12_3456));
    assert_eq!(t.cpu.pc(), CODE + 4);
    t.done();
    assert_eq!(t.r(1), 1);
    // BKPT #0x1234 stays on the instruction.
    let mut t = T::arm(&[0xE121_2374]);
    assert_eq!(t.run(), Exit::Breakpoint(0x1234));
    assert_eq!(t.cpu.pc(), CODE);
    // SVCs handled by the bus do not leave `run`.
    let mut t = T::arm(&[0xEF00_0005, 0xEF00_0007]);
    t.mem.svc_done = true;
    t.done();
    assert_eq!(t.r(0), 12);
    assert_eq!(t.mem.svcs, vec![5, 7]);
}

#[test]
fn exceptions_through_the_vectors() {
    // Undefined: LR = next instruction, undefined mode.
    let mut t = T::arm(&[mov(1, 1), 0xE7F0_00F0]);
    t.mem.words(vector::UNDEFINED, &[END]);
    t.cpu.set_traps(trap::SVC);
    t.done();
    assert_eq!(t.cpu.mode(), mode::UNDEFINED);
    assert_eq!(t.r(14), CODE + 8);
    assert_eq!(t.cpu.spsr(), mode::SYSTEM);
    // SVC from Thumb: LR = next halfword, ARM state, supervisor; the
    // handler returns with MOVS pc, lr.
    let mut t = T::thumb(&[0x2001, 0xDF09, 0xBE01]);
    t.mem.words(vector::SVC, &[0xE1B0_F00E]);
    t.cpu.set_traps(trap::BREAKPOINT);
    assert_eq!(t.run(), Exit::Breakpoint(1));
    assert_eq!(t.cpu.mode(), mode::SYSTEM);
    assert!(t.cpu.thumb());
    assert_eq!(t.r(0), 1);
    assert_eq!(t.cpu.reg_in_mode(mode::SUPERVISOR, 14), CODE + 4);
    assert_eq!(t.cpu.spsr_of(mode::SUPERVISOR), mode::SYSTEM | T_BIT);
    // BKPT taken: prefetch abort vector, LR = BKPT + 4.
    let mut t = T::arm(&[0xE120_0070]);
    t.cpu.set_traps(trap::SVC);
    t.mem.words(vector::PREFETCH_ABORT, &[END]);
    t.done();
    assert_eq!(t.cpu.mode(), mode::ABORT);
    assert_eq!(t.r(14), CODE + 4);
}

#[test]
fn interrupts() {
    // IRQ taken between blocks: LR = next + 4; handler returns with
    // SUBS pc, lr, #4 after dropping the line.
    let mut t = T::arm(&[mov(0, 1), mov(1, 2)]);
    t.mem.words(vector::IRQ, &[mov(9, 9), END]);
    t.mem.irq = true;
    let e = t.run();
    assert_eq!(e, Exit::Svc(0));
    assert_eq!(t.cpu.mode(), mode::IRQ);
    assert_eq!(t.r(14), CODE + 4);
    assert_eq!(t.r(9), 9);
    assert_eq!(t.cpu.spsr(), mode::SYSTEM);
    // Masked: nothing happens.
    let mut t = T::arm(&[mov(0, 1)]);
    t.cpu.set_cpsr(mode::SYSTEM | I_BIT);
    t.mem.irq = true;
    t.done();
    assert_eq!(t.cpu.mode(), mode::SYSTEM);
    // FIQ has priority and masks both.
    let mut t = T::arm(&[mov(0, 1)]);
    t.mem.words(vector::FIQ, &[END]);
    t.mem.irq = true;
    t.mem.fiq = true;
    t.done();
    assert_eq!(t.cpu.mode(), mode::FIQ);
    assert_eq!(t.cpu.cpsr() & (I_BIT | F_BIT), I_BIT | F_BIT);
    // An instruction unmasking IRQs ends its block: the IRQ is taken
    // right after it.
    let mut t = T::arm(&[0xF108_0080, mov(5, 5)]);
    t.cpu.set_cpsr(mode::SYSTEM | I_BIT);
    t.mem.words(vector::IRQ, &[END]);
    t.mem.irq = true;
    t.done();
    assert_eq!(t.cpu.mode(), mode::IRQ);
    assert_eq!(t.r(5), 0);
    assert_eq!(t.r(14), CODE + 4 + 4);
}

#[test]
fn high_vectors() {
    let mut t = T::arm(&[0xE7F0_00F0]);
    t.cpu.set_traps(0);
    t.cpu.set_control(1 << 13);
    let e = t.run();
    // The vector page is outside the test RAM: fetching it aborts, and
    // the abort is taken through the high vectors as well.
    assert_eq!(e, Exit::Budget);
    assert!(
        t.mem
            .aborts
            .iter()
            .all(|(f, p)| *p && f.addr >= 0xFFFF_0000)
    );
    assert!(t.cpu.pc() >= 0xFFFF_0000);
}

#[test]
fn hints() {
    // SEV ; WFE (event set: continues) ; WFE (waits)
    let mut t = T::arm(&[0xE320_F004, 0xE320_F002, 0xE320_F002, mov(1, 1)]);
    assert_eq!(t.run(), Exit::Wfe);
    assert_eq!(t.cpu.pc(), CODE + 12);
    assert_eq!(t.mem.sevs, 1);
    t.done();
    assert_eq!(t.r(1), 1);
    // WFI, YIELD, NOP
    let mut t = T::arm(&[0xE320_F001, 0xE320_F000, 0xE320_F003, mov(1, 1)]);
    assert_eq!(t.run(), Exit::Wfi);
    assert_eq!(t.cpu.pc(), CODE + 12);
    // The ARMv6 CP15 wait-for-interrupt.
    let mut t = T::arm(&[0xEE07_0F90]);
    assert_eq!(t.run(), Exit::Wfi);
    // Another core's SEV releases a WFE.
    let mut t = T::arm(&[0xE320_F002, mov(1, 1)]);
    t.cpu.signal_event();
    t.done();
    assert_eq!(t.r(1), 1);
}

#[test]
fn cp15_thread_id_registers() {
    // MRC p15, 0, r0, c13, c0, 3 ; MCR p15, 0, r1, c13, c0, 2 ; MRC p15, 0, r2, c13, c0, 2
    let mut t = T::arm(&[0xEE1D_0F70, 0xEE0D_1F50, 0xEE1D_2F50]);
    t.cpu.set_tls(1, 0x1FF8_2200);
    t.set(1, 0xABCD);
    t.done();
    assert_eq!((t.r(0), t.r(2)), (0x1FF8_2200, 0xABCD));
    // User mode cannot write TPIDRURO (c13, c0, 3) or read TPIDRPRW.
    for op in [0xEE0D_1F70u32, 0xEE1D_0F90] {
        let mut t = T::arm(&[op]);
        t.cpu.set_cpsr(mode::USER);
        assert_eq!(t.run(), Exit::Undefined(op));
    }
}

#[test]
fn cp15_goes_to_the_bus() {
    // MCR p15, 0, r1, c1, c0, 0 (control: A bit) ; MRC p15, 0, r2, c1, c0, 0 ; LDR r3, [r4, #1]
    let mut t = T::arm(&[0xEE01_1F10, 0xEE11_2F10, ldr(3, 4, 1)]);
    t.set(1, 0x2).set(4, DATA);
    assert!(matches!(t.run(), Exit::DataAbort(f) if f.status == fsr::ALIGNMENT));
    assert_eq!(t.r(2), 2);
    // Registers the bus does not know are undefined; so is MCRR here.
    for op in [0xEE1F_0F10u32, 0xEC42_1F02] {
        let mut t = T::arm(&[op]);
        assert_eq!(t.run(), Exit::Undefined(op));
    }
}
