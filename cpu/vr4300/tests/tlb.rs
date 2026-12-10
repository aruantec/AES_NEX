mod common;

use aruannex_vr4300::{Vr4300, exc, reg};
use common::*;

const VEC_REFILL: u64 = 0xFFFF_FFFF_8000_0000;
const VEC_XREFILL: u64 = 0xFFFF_FFFF_8000_0080;
const VEC_GENERAL: u64 = 0xFFFF_FFFF_8000_0180;

/// EntryLo with PFN, cache attribute 3 and the D/V/G bits.
fn lo(pfn: u64, d: bool, v: bool, g: bool) -> u64 {
    (pfn << 6) | (3 << 3) | ((d as u64) << 2) | ((v as u64) << 1) | g as u64
}

/// A program that loads `va` into t1 (and optionally stores t0 there).
fn access(va: u64, store: bool) -> Vec<u32> {
    let mut p = li64(8, va);
    p.push(if store {
        i(SW, 8, 9, 0)
    } else {
        i(LW, 8, 9, 0)
    });
    p
}

fn exec_access(cpu: &mut Vr4300, bus: &mut Flat, va: u64, store: bool) {
    let p = access(va, store);
    bus.load(PROG, &p);
    cpu.pc = PROG_VA;
    cpu.next_pc = PROG_VA + 4;
    steps(cpu, bus, p.len());
}

#[test]
fn mapped_load_and_dirty_check() {
    let (mut cpu, mut bus) = setup(&[]);
    tlb_write(
        &mut cpu,
        5,
        0,
        0x0040_0000,
        lo(0x100, true, true, true),
        lo(0x200, false, true, true),
    );
    bus.w32(0x10_0010, 0xCAFE_F00D);
    bus.w32(0x20_0020, 0x1234_5678);
    exec_access(&mut cpu, &mut bus, 0x0040_0010, false);
    assert_eq!(cpu.gpr[9] as u32, 0xCAFE_F00D);
    exec_access(&mut cpu, &mut bus, 0x0040_1020, false);
    assert_eq!(cpu.gpr[9] as u32, 0x1234_5678);
    // Store to the clean odd page: TLB modification.
    cpu.cop0_write(reg::ENTRYHI, 0x42);
    exec_access(&mut cpu, &mut bus, 0x0040_1020, true);
    assert_eq!(cpu.pc, VEC_GENERAL);
    assert_eq!(cause_code(&cpu), exc::MOD);
    assert_eq!(cpu.cop0_read(reg::BADVADDR), 0x0040_1020);
    assert_eq!(
        cpu.cop0_read(reg::ENTRYHI),
        0x0040_0042,
        "VPN2 set, ASID kept"
    );
    assert_eq!(bus.r32(0x20_0020), 0x1234_5678);
}

#[test]
fn refill_miss_sets_context_and_vector() {
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::CONTEXT, 0xFFFF_FFFF_FF80_0000);
    exec_access(&mut cpu, &mut bus, 0x0080_6000, false);
    assert_eq!(cpu.pc, VEC_REFILL);
    assert_eq!(cause_code(&cpu), exc::TLBL);
    assert_eq!(cpu.cop0_read(reg::BADVADDR), 0x0080_6000);
    assert_eq!(
        cpu.cop0_read(reg::CONTEXT),
        0xFFFF_FFFF_FF80_0000 | ((0x0080_6000 >> 13) << 4)
    );
    assert_eq!(cpu.cop0_read(reg::ENTRYHI) & !0xFF, 0x0080_6000);
    let epc = cpu.cop0_read(reg::EPC);
    assert_eq!(epc, PROG_VA + 4 * 6, "EPC = the load");
    // A store miss reports TLBS.
    let (mut cpu, mut bus) = setup(&[]);
    exec_access(&mut cpu, &mut bus, 0x0080_6000, true);
    assert_eq!(cause_code(&cpu), exc::TLBS);
}

#[test]
fn refill_with_exl_set_uses_general_vector() {
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::EPC, 0x1111);
    cpu.cop0_write(reg::STATUS, 0x3400_0002);
    exec_access(&mut cpu, &mut bus, 0x0080_0000, false);
    assert_eq!(cpu.pc, VEC_GENERAL);
    assert_eq!(cpu.cop0_read(reg::EPC), 0x1111, "EPC untouched with EXL");
}

#[test]
fn invalid_entry_is_general_exception() {
    let (mut cpu, mut bus) = setup(&[]);
    tlb_write(
        &mut cpu,
        0,
        0,
        0x0040_0000,
        lo(0x100, true, false, true),
        lo(0x101, true, false, true),
    );
    exec_access(&mut cpu, &mut bus, 0x0040_0000, false);
    assert_eq!(cpu.pc, VEC_GENERAL);
    assert_eq!(cause_code(&cpu), exc::TLBL);
}

#[test]
fn asid_must_match_unless_global() {
    let (mut cpu, mut bus) = setup(&[]);
    tlb_write(
        &mut cpu,
        0,
        0,
        0x0040_0007,
        lo(0x100, true, true, false),
        lo(0x101, true, true, false),
    );
    bus.w32(0x10_0000, 77);
    cpu.cop0_write(reg::ENTRYHI, 7);
    exec_access(&mut cpu, &mut bus, 0x0040_0000, false);
    assert_eq!(cpu.gpr[9], 77);
    cpu.cop0_write(reg::ENTRYHI, 8);
    exec_access(&mut cpu, &mut bus, 0x0040_0000, false);
    assert_eq!(cpu.pc, VEC_REFILL);
}

#[test]
fn xtlb_refill_in_64bit_kernel_mode() {
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::STATUS, 0x3400_0080); // KX
    let va = 0x0000_0010_0000_2000u64;
    exec_access(&mut cpu, &mut bus, va, false);
    assert_eq!(cpu.pc, VEC_XREFILL);
    assert_eq!(
        cpu.cop0_read(reg::XCONTEXT) & 0x1_FFFF_FFF0,
        (va >> 13) << 4
    );
    // xksseg region bits land in XContext.R.
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::STATUS, 0x3400_0080);
    let va = 0x4000_0000_0000_4000u64;
    exec_access(&mut cpu, &mut bus, va, false);
    assert_eq!(cpu.pc, VEC_XREFILL);
    assert_eq!((cpu.cop0_read(reg::XCONTEXT) >> 31) & 3, 1);
    assert_eq!(cpu.cop0_read(reg::ENTRYHI), 0x4000_0000_0000_4000);
}

#[test]
fn mapped_64bit_access() {
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::STATUS, 0x3400_0080);
    let va = 0x0000_0012_3456_0000u64;
    tlb_write(
        &mut cpu,
        3,
        0,
        va,
        lo(0x300, true, true, true),
        lo(0x301, true, true, true),
    );
    bus.w32(0x30_0008, 0xABCD);
    exec_access(&mut cpu, &mut bus, va + 8, false);
    assert_eq!(cpu.gpr[9], 0xABCD);
}

#[test]
fn xkphys_and_address_errors_in_64bit_mode() {
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::STATUS, 0x3400_0080);
    bus.w32(0x2000, 0x55AA);
    exec_access(&mut cpu, &mut bus, 0x9000_0000_0000_2000, false);
    assert_eq!(cpu.gpr[9], 0x55AA);
    exec_access(&mut cpu, &mut bus, 0x9000_0001_0000_2000, false);
    assert_eq!(cause_code(&cpu), exc::ADEL);
    // Beyond xkuseg.
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::STATUS, 0x3400_0080);
    exec_access(&mut cpu, &mut bus, 0x0000_0100_0000_0000, false);
    assert_eq!(cause_code(&cpu), exc::ADEL);
}

#[test]
fn large_pages_select_by_mask() {
    let (mut cpu, mut bus) = setup(&[]);
    // 16 KiB pages: one entry maps 32 KiB.
    tlb_write(
        &mut cpu,
        1,
        0x6000,
        0x0100_0000,
        lo(0x400, true, true, true),
        lo(0x500, true, true, true),
    );
    bus.w32(0x40_3FFC, 1);
    bus.w32(0x50_0004, 2);
    exec_access(&mut cpu, &mut bus, 0x0100_3FFC, false);
    assert_eq!(cpu.gpr[9], 1);
    exec_access(&mut cpu, &mut bus, 0x0100_4004, false);
    assert_eq!(cpu.gpr[9], 2);
}

#[test]
fn tlbp_tlbr_tlbwr() {
    let (mut cpu, mut bus) = setup(&[co0(0x08), co0(0x01), co0(0x08)]);
    tlb_write(
        &mut cpu,
        9,
        0x6000,
        0x0200_0000,
        lo(0x10, true, true, true),
        lo(0x11, false, true, true),
    );
    cpu.cop0_write(reg::ENTRYHI, 0x0200_4000);
    cpu.cop0_write(reg::PAGEMASK, 0);
    cpu.step(&mut bus); // tlbp
    assert_eq!(cpu.cop0_read(reg::INDEX), 9);
    cpu.step(&mut bus); // tlbr
    assert_eq!(cpu.cop0_read(reg::PAGEMASK), 0x6000);
    assert_eq!(cpu.cop0_read(reg::ENTRYHI), 0x0200_0000);
    assert_eq!(cpu.cop0_read(reg::ENTRYLO0), lo(0x10, true, true, true));
    assert_eq!(cpu.cop0_read(reg::ENTRYLO1), lo(0x11, false, true, true));
    cpu.cop0_write(reg::ENTRYHI, 0x0700_0000);
    cpu.step(&mut bus); // tlbp miss
    assert_ne!(cpu.cop0_read(reg::INDEX) as u32 & 0x8000_0000, 0);

    // TLBWR writes the entry Random points at.
    let (mut cpu, mut bus) = setup(&[co0(0x06)]);
    cpu.cop0_write(reg::ENTRYHI, 0x0300_0000);
    cpu.cop0_write(reg::ENTRYLO0, lo(0x20, true, true, true));
    cpu.cop0_write(reg::ENTRYLO1, lo(0x21, true, true, true));
    let random = cpu.cop0_read(reg::RANDOM);
    cpu.step(&mut bus);
    cpu.cop0_write(reg::INDEX, random);
    let (mut c2, mut b2) = (cpu, bus);
    b2.load(PROG, &[co0(0x01)]);
    c2.pc = PROG_VA;
    c2.next_pc = PROG_VA + 4;
    c2.cop0_write(reg::ENTRYHI, 0);
    c2.step(&mut b2);
    assert_eq!(c2.cop0_read(reg::ENTRYHI), 0x0300_0000);
}

#[test]
fn rewriting_an_entry_drops_cached_translations() {
    let (mut cpu, mut bus) = setup(&[]);
    tlb_write(
        &mut cpu,
        0,
        0,
        0x0040_0000,
        lo(0x100, true, true, true),
        lo(0x101, true, true, true),
    );
    bus.w32(0x10_0000, 1);
    bus.w32(0x18_0000, 2);
    exec_access(&mut cpu, &mut bus, 0x0040_0000, false);
    assert_eq!(cpu.gpr[9], 1);
    tlb_write(
        &mut cpu,
        0,
        0,
        0x0040_0000,
        lo(0x180, true, true, true),
        lo(0x181, true, true, true),
    );
    exec_access(&mut cpu, &mut bus, 0x0040_0000, false);
    assert_eq!(cpu.gpr[9], 2);
    // Changing the ASID also re-translates (non-global entry).
    tlb_write(
        &mut cpu,
        0,
        0,
        0x0040_0001,
        lo(0x100, true, true, false),
        lo(0x101, true, true, false),
    );
    cpu.cop0_write(reg::ENTRYHI, 1);
    exec_access(&mut cpu, &mut bus, 0x0040_0000, false);
    assert_eq!(cpu.gpr[9], 1);
    cpu.cop0_write(reg::ENTRYHI, 2);
    exec_access(&mut cpu, &mut bus, 0x0040_0000, false);
    assert_eq!(cpu.pc, VEC_REFILL);
}

#[test]
fn erl_unmaps_kuseg() {
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::STATUS, 0x3400_0004);
    bus.w32(0x0012_3450, 99);
    exec_access(&mut cpu, &mut bus, 0x0012_3450, false);
    assert_eq!(cpu.gpr[9], 99);
}

#[test]
fn fetch_through_tlb_and_fetch_miss() {
    let (mut cpu, mut bus) = setup(&[]);
    // User program at virtual 0x0040_0000 -> physical 0x0010_0000.
    tlb_write(
        &mut cpu,
        0,
        0,
        0x0040_0000,
        lo(0x100, true, true, true),
        lo(0x101, true, true, true),
    );
    bus.load(0x10_0000, &[i(ADDIU, 0, 8, 42), j(2, 0x0080_0000), NOP]);
    cpu.cop0_write(reg::STATUS, 0x3400_0010);
    cpu.pc = 0x0040_0000;
    cpu.next_pc = 0x0040_0004;
    steps(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr[8], 42);
    cpu.step(&mut bus); // fetch at 0x00800000 misses
    assert_eq!(cpu.pc, VEC_REFILL);
    assert_eq!(cause_code(&cpu), exc::TLBL);
    assert_eq!(cpu.cop0_read(reg::EPC), 0x0080_0000);
    assert_eq!(cpu.cop0_read(reg::BADVADDR), 0x0080_0000);
}

#[test]
fn virt_to_phys_probe() {
    let (mut cpu, _) = setup(&[]);
    assert_eq!(cpu.virt_to_phys(0xFFFF_FFFF_A400_0040), Some(0x0400_0040));
    assert_eq!(cpu.virt_to_phys(0x0040_0000), None);
    tlb_write(
        &mut cpu,
        0,
        0,
        0x0040_0000,
        lo(0x100, true, true, true),
        lo(0x101, true, true, true),
    );
    assert_eq!(cpu.virt_to_phys(0x0040_0123), Some(0x0010_0123));
}

#[test]
fn clearing_erl_remaps_kuseg() {
    // A kuseg page translated while ERL was set (unmapped) must go back
    // through the TLB once ERL clears.
    let (mut cpu, mut bus) = setup(&[]);
    cpu.cop0_write(reg::STATUS, 0x3400_0004);
    bus.w32(0x0012_3450, 99);
    exec_access(&mut cpu, &mut bus, 0x0012_3450, false);
    assert_eq!(cpu.gpr[9], 99);
    cpu.cop0_write(reg::STATUS, 0x3400_0000);
    exec_access(&mut cpu, &mut bus, 0x0012_3450, false);
    assert_eq!(cpu.pc, VEC_REFILL);
}
