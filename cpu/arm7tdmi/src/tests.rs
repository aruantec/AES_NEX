//! Focused unit tests: shifter, block transfers, misaligned loads, PSR
//! transfers, banking, multiplies, Thumb BL, exceptions, bus timing.

use super::*;

/// What the CPU put on the bus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cyc {
    /// Code fetch, sequential?
    F(bool),
    /// Data read / write, sequential?
    R(bool),
    W(bool),
    /// Internal cycles.
    I(u32),
}

struct Ram {
    mem: Vec<u8>,
    log: Vec<Cyc>,
    irq: bool,
    swi_reply: Option<Swi>,
    swi_seen: Vec<u8>,
}

const MASK: usize = 0xFFFF;

impl Ram {
    fn new() -> Self {
        Ram {
            mem: vec![0; MASK + 1],
            log: Vec::new(),
            irq: false,
            swi_reply: None,
            swi_seen: Vec::new(),
        }
    }
    fn get(&self, a: u32, n: usize) -> u32 {
        (0..n).fold(0, |v, i| {
            v | (self.mem[(a as usize + i) & MASK] as u32) << (8 * i)
        })
    }
    fn put(&mut self, a: u32, v: u32, n: usize) {
        for i in 0..n {
            self.mem[(a as usize + i) & MASK] = (v >> (8 * i)) as u8;
        }
    }
    fn words(&mut self, a: u32, ws: &[u32]) {
        for (i, &w) in ws.iter().enumerate() {
            self.put(a + 4 * i as u32, w, 4);
        }
    }
    fn halves(&mut self, a: u32, hs: &[u16]) {
        for (i, &h) in hs.iter().enumerate() {
            self.put(a + 2 * i as u32, h as u32, 2);
        }
    }
}

impl Bus for Ram {
    fn read8(&mut self, addr: u32, seq: bool) -> u8 {
        self.log.push(Cyc::R(seq));
        self.get(addr, 1) as u8
    }
    fn read16(&mut self, addr: u32, seq: bool) -> u16 {
        self.log.push(Cyc::R(seq));
        self.get(addr & !1, 2) as u16
    }
    fn read32(&mut self, addr: u32, seq: bool) -> u32 {
        self.log.push(Cyc::R(seq));
        self.get(addr & !3, 4)
    }
    fn write8(&mut self, addr: u32, value: u8, seq: bool) {
        self.log.push(Cyc::W(seq));
        self.put(addr, value as u32, 1)
    }
    fn write16(&mut self, addr: u32, value: u16, seq: bool) {
        self.log.push(Cyc::W(seq));
        self.put(addr & !1, value as u32, 2)
    }
    fn write32(&mut self, addr: u32, value: u32, seq: bool) {
        self.log.push(Cyc::W(seq));
        self.put(addr & !3, value, 4)
    }
    fn fetch16(&mut self, addr: u32, seq: bool) -> u16 {
        self.log.push(Cyc::F(seq));
        self.get(addr, 2) as u16
    }
    fn fetch32(&mut self, addr: u32, seq: bool) -> u32 {
        self.log.push(Cyc::F(seq));
        self.get(addr, 4)
    }
    fn idle(&mut self, cycles: u32) {
        self.log.push(Cyc::I(cycles));
    }
    fn irq(&self) -> bool {
        self.irq
    }
    fn swi(&mut self, n: u8, r: &mut [u32; 4]) -> Swi {
        self.swi_seen.push(n);
        match self.swi_reply {
            Some(reply) => {
                r[0] = r[0].wrapping_add(1);
                reply
            }
            None => Swi::Exception,
        }
    }
}

const CODE: u32 = 0x1000;

/// CPU in system mode at `CODE` running `code` (ARM).
fn arm(code: &[u32]) -> (Arm7, Ram) {
    let mut ram = Ram::new();
    ram.words(CODE, code);
    let mut cpu = Arm7::new();
    cpu.skip_bios(CODE);
    (cpu, ram)
}

/// Same in Thumb state.
fn thumb(code: &[u16]) -> (Arm7, Ram) {
    let mut ram = Ram::new();
    ram.halves(CODE, code);
    let mut cpu = Arm7::new();
    cpu.skip_bios(CODE);
    cpu.set_cpsr(cpu.cpsr() | T_BIT);
    (cpu, ram)
}

fn steps(cpu: &mut Arm7, ram: &mut Ram, n: usize) {
    for _ in 0..n {
        cpu.step(ram);
    }
}

/// Bus activity of the next step only.
fn step_log(cpu: &mut Arm7, ram: &mut Ram) -> Vec<Cyc> {
    if cpu.empty {
        // Prime the pipeline outside the measured step.
        let pc = cpu.r[15];
        cpu.refill(ram, pc);
    }
    ram.log.clear();
    cpu.step(ram);
    std::mem::take(&mut ram.log)
}

// ---- shifter ----

#[test]
fn shift_by_register_edge_cases() {
    // LSL: 32 moves bit 0 into C, beyond clears it.
    assert_eq!(shift_reg(0, 32, 0x0000_0001, false), (0, true));
    assert_eq!(shift_reg(0, 33, 0xFFFF_FFFF, true), (0, false));
    // LSR 32 → bit 31; more → 0.
    assert_eq!(shift_reg(1, 32, 0x8000_0000, false), (0, true));
    assert_eq!(shift_reg(1, 40, 0x8000_0000, true), (0, false));
    // ASR >= 32 fills with the sign.
    assert_eq!(shift_reg(2, 200, 0x8000_0000, false), (0xFFFF_FFFF, true));
    // ROR by a multiple of 32: value unchanged, C = bit 31.
    assert_eq!(shift_reg(3, 64, 0x8000_0001, false), (0x8000_0001, true));
    // Amount 0 leaves value and carry alone, whatever the type.
    for k in 0..4 {
        assert_eq!(shift_reg(k, 0, 0x1234_5678, true), (0x1234_5678, true));
    }
}

#[test]
fn shift_by_immediate_special_encodings() {
    assert_eq!(shift_imm(0, 0, 0x8000_0000, true), (0x8000_0000, true)); // LSL #0
    assert_eq!(shift_imm(1, 0, 0x8000_0000, false), (0, true)); // LSR #32
    assert_eq!(shift_imm(2, 0, 0x8000_0000, false), (0xFFFF_FFFF, true)); // ASR #32
    assert_eq!(shift_imm(3, 0, 0x0000_0003, true), (0x8000_0001, true)); // RRX
    assert_eq!(shift_imm(3, 0, 0x0000_0002, false), (0x0000_0001, false));
}

#[test]
fn register_shift_reads_pc_plus_12() {
    // mov r1, #0 ; mov r0, pc, lsl r1
    let (mut cpu, mut ram) = arm(&[0xE3A01000, 0xE1A0011F]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.reg(0), CODE + 4 + 12);
}

#[test]
fn rrx_operand_with_adc_uses_old_carry() {
    // msr cpsr_f, #C ; mov r1, #1 ; adcs r0, r2, r1, rrx  (r2 = 0)
    // operand = 0x80000000 (old C shifted in), ADC adds the old C too.
    let (mut cpu, mut ram) = arm(&[0xE328F202, 0xE3A01001, 0xE0B20061]);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.reg(0), 0x8000_0001);
    assert_eq!(cpu.cpsr() & 0xF000_0000, 0x8000_0000);
}

// ---- data processing with r15 ----

#[test]
fn compare_with_rd_pc_restores_cpsr_without_flush() {
    // In FIQ mode with SPSR = system mode: cmp pc, pc, r0 (Rd = 15)
    // copies SPSR to CPSR, and the next instruction still runs.
    let (mut cpu, mut ram) = arm(&[
        0xE321F011, // msr cpsr_c, #0x11 (FIQ)
        0xE369F01F, // msr spsr_fc, #0x1F
        0xE15FF000, // cmp pc, pc, r0 (Rd = 15)
        0xE3A08007, // mov r8, #7
    ]);
    steps(&mut cpu, &mut ram, 4);
    assert_eq!(cpu.mode(), mode::SYSTEM);
    assert_eq!(
        cpu.cpsr() & 0x4000_0000,
        0,
        "Z comes from the SPSR, not the compare"
    );
    assert_eq!(cpu.reg(8), 7);
    assert_eq!(cpu.reg_in_mode(mode::FIQ, 8), 0);
    assert_eq!(cpu.pc(), CODE + 16);
}

#[test]
fn subs_pc_lr_returns_from_mode() {
    let (mut cpu, mut ram) = arm(&[
        0xE321F012, // msr cpsr_c, #0x12 (IRQ)
        0xE369F01F, // msr spsr_fc, #0x1F
        0xE3A0EA02, // mov lr, #0x2000
        0xE25EF004, // subs pc, lr, #4
    ]);
    steps(&mut cpu, &mut ram, 4);
    assert_eq!(cpu.mode(), mode::SYSTEM);
    assert_eq!(cpu.pc(), 0x2000 - 4);
}

// ---- block transfers ----

#[test]
fn ldm_stm_empty_list_moves_r15_and_0x40() {
    // mov r0, #0x4000 ; stmia r0!, {}
    let (mut cpu, mut ram) = arm(&[0xE3A00901, 0xE8A00000]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.reg(0), 0x4040);
    assert_eq!(ram.get(0x4000, 4), CODE + 4 + 12);
    // ldmia r0!, {} loads r15
    let (mut cpu, mut ram) = arm(&[0xE3A00901, 0xE8B00000]);
    ram.put(0x4000, 0x3000, 4);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.reg(0), 0x4040);
    assert_eq!(cpu.pc(), 0x3000);
}

#[test]
fn stm_base_in_list_stores_old_only_when_first() {
    // mov r0, #0x4000 ; mov r1, #0x5000 ; stmia r0!, {r0, r1}
    let (mut cpu, mut ram) = arm(&[0xE3A00901, 0xE3A01A05, 0xE8A00003]);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(ram.get(0x4000, 4), 0x4000);
    // mov r1, #0x4000 ; stmia r1!, {r0, r1}: r1 is second → new base
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE8A10003]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(ram.get(0x4004, 4), 0x4008);
    assert_eq!(cpu.reg(1), 0x4008);
}

#[test]
fn ldm_base_in_list_keeps_loaded_value() {
    // mov r1, #0x4000 ; ldmia r1!, {r0, r1}
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE8B10003]);
    ram.words(0x4000, &[0x11, 0x22]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.reg(0), 0x11);
    assert_eq!(cpu.reg(1), 0x22);
}

#[test]
fn stm_decrement_with_unaligned_base() {
    // mov r2, #0x4000 ; add r2, r2, #3 ; mov r0, #1 ; mov r1, #2 ; stmdb r2!, {r0, r1}
    let (mut cpu, mut ram) = arm(&[0xE3A02901, 0xE2822003, 0xE3A00001, 0xE3A01002, 0xE9220003]);
    steps(&mut cpu, &mut ram, 5);
    assert_eq!(cpu.reg(2), 0x4003 - 8);
    assert_eq!(ram.get(0x3FF8, 4), 1);
    assert_eq!(ram.get(0x3FFC, 4), 2);
}

#[test]
fn block_transfer_user_bank_from_fiq() {
    let (mut cpu, mut ram) = arm(&[
        0xE3A08020, // mov r8, #32 (user bank)
        0xE3A00901, // mov r0, #0x4000
        0xE321F011, // msr cpsr_c, #0x11 (FIQ)
        0xE3A08040, // mov r8, #64 (FIQ bank)
        0xE8C00100, // stmia r0, {r8}^
        0xE8D00200, // ldmia r0, {r9}^  (user r9 = 32)
    ]);
    steps(&mut cpu, &mut ram, 6);
    assert_eq!(ram.get(0x4000, 4), 32);
    assert_eq!(cpu.reg(8), 64);
    assert_eq!(cpu.reg_in_mode(mode::USER, 9), 32);
    assert_eq!(cpu.reg(9), 0, "the FIQ r9 is untouched");
}

#[test]
fn ldm_with_pc_and_s_restores_cpsr() {
    let (mut cpu, mut ram) = arm(&[
        0xE321F013, // msr cpsr_c, #0x13 (SVC)
        0xE369F03F, // msr spsr_fc, #0x3F (system, Thumb)
        0xE3A00901, // mov r0, #0x4000
        0xE8D08000, // ldmia r0, {pc}^
    ]);
    ram.put(0x4000, 0x2001, 4);
    steps(&mut cpu, &mut ram, 4);
    assert_eq!(cpu.mode(), mode::SYSTEM);
    assert!(cpu.thumb());
    assert_eq!(cpu.pc(), 0x2000);
}

// ---- single transfers ----

#[test]
fn misaligned_loads_follow_arm_rules() {
    let init = |ram: &mut Ram| ram.put(0x4000, 0x8877_6655, 4);
    // mov r1, #0x4000 ; add r1, r1, #1 ; ldr r0, [r1]
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE2811001, 0xE5910000]);
    init(&mut ram);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.reg(0), 0x5588_7766);
    // ldrh r0, [r1] at an odd address: the halfword rotated by 8
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE2811001, 0xE1D100B0]);
    init(&mut ram);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.reg(0), 0x5500_0066);
    // ldrsh r0, [r1] at an odd address: the signed byte
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE2811003, 0xE1D100F0]);
    init(&mut ram);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.reg(0), 0xFFFF_FF88);
    // ldrsb
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE2811002, 0xE1D100D0]);
    init(&mut ram);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.reg(0), 0x77);
}

#[test]
fn misaligned_store_and_swap_align() {
    // mov r1, #0x4000 ; add r1, r1, #3 ; mvn r0, #0 ; str r0, [r1]
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE2811003, 0xE3E00000, 0xE5810000]);
    steps(&mut cpu, &mut ram, 4);
    assert_eq!(ram.get(0x4000, 4), 0xFFFF_FFFF);
    // swp r0, r2, [r1] with r1 = 0x4001: rotated read, aligned write
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE2811001, 0xE3A02005, 0xE1010092]);
    ram.put(0x4000, 0x4433_2211, 4);
    steps(&mut cpu, &mut ram, 4);
    assert_eq!(cpu.reg(0), 0x1144_3322);
    assert_eq!(ram.get(0x4000, 4), 5);
}

#[test]
fn str_pc_stores_plus_12_and_writeback_rules() {
    // mov r1, #0x4000 ; str pc, [r1]
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE581F000]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(ram.get(0x4000, 4), CODE + 4 + 12);
    // ldr r0, [r0, #4]! : the load wins over the writeback
    let (mut cpu, mut ram) = arm(&[0xE3A00901, 0xE5B00004]);
    ram.put(0x4004, 0x99, 4);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.reg(0), 0x99);
    // str r0, [r0, #4]! stores the old base
    let (mut cpu, mut ram) = arm(&[0xE3A00901, 0xE5A00004]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(ram.get(0x4004, 4), 0x4000);
    assert_eq!(cpu.reg(0), 0x4004);
}

// ---- PSR transfers and banking ----

#[test]
fn msr_masks_and_user_mode() {
    let (mut cpu, mut ram) = arm(&[
        0xE3E00000, // mvn r0, #0
        0xE128F000, // msr cpsr_f, r0
        0xE321F010, // msr cpsr_c, #0x10 (user)
        0xE321F01F, // msr cpsr_c, #0x1F: ignored in user mode
        0xE3A00000, // mov r0, #0
        0xE129F000, // msr cpsr_fc, r0: only the flags change
    ]);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.cpsr() >> 28, 0xF);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.mode(), mode::USER);
    assert_eq!(cpu.cpsr(), mode::USER);
}

#[test]
fn msr_cannot_set_thumb_bit() {
    // mov r0, #0x3F ; msr cpsr_c, r0 ; mov r1, #1 (still ARM)
    let (mut cpu, mut ram) = arm(&[0xE3A0003F, 0xE121F000, 0xE3A01001]);
    steps(&mut cpu, &mut ram, 3);
    assert!(!cpu.thumb());
    assert_eq!(cpu.reg(1), 1);
}

#[test]
fn mode_banking_of_r8_to_r14() {
    let (mut cpu, mut ram) = arm(&[
        0xE3A08001, // mov r8, #1
        0xE3A0D002, // mov sp, #2
        0xE321F011, // FIQ
        0xE3A08003, // mov r8, #3
        0xE3A0D004, // mov sp, #4
        0xE321F012, // IRQ
        0xE3A0D005, // mov sp, #5
        0xE321F01F, // system
    ]);
    steps(&mut cpu, &mut ram, 6);
    assert_eq!(cpu.reg(8), 1, "IRQ shares r8 with user");
    steps(&mut cpu, &mut ram, 2);
    assert_eq!((cpu.reg(8), cpu.reg(13)), (1, 2));
    assert_eq!(cpu.reg_in_mode(mode::FIQ, 8), 3);
    assert_eq!(cpu.reg_in_mode(mode::FIQ, 13), 4);
    assert_eq!(cpu.reg_in_mode(mode::IRQ, 13), 5);
    assert_eq!(cpu.reg_in_mode(mode::SUPERVISOR, 13), 0x0300_7FE0);
}

#[test]
fn spsr_in_system_mode_reads_cpsr() {
    // mrs r0, spsr
    let (mut cpu, mut ram) = arm(&[0xE14F0000]);
    steps(&mut cpu, &mut ram, 1);
    assert_eq!(cpu.reg(0), cpu.cpsr());
}

// ---- multiplies ----

#[test]
fn multiply_flags_and_results() {
    // msr cpsr_f, #C|V ; mvn r1, #0 ; mov r2, #2 ; muls r0, r1, r2
    let (mut cpu, mut ram) = arm(&[0xE328F203, 0xE3E01000, 0xE3A02002, 0xE0100291]);
    steps(&mut cpu, &mut ram, 4);
    assert_eq!(cpu.reg(0), 0xFFFF_FFFE);
    assert_eq!(
        cpu.cpsr() >> 28,
        0b1011,
        "N set, Z clear, C and V unchanged"
    );
    // smulls r0, r1, r2, r3 with r2 = -1, r3 = 2 → -2 as 64 bits
    let (mut cpu, mut ram) = arm(&[0xE3E02000, 0xE3A03002, 0xE0D10392]);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!((cpu.reg(0), cpu.reg(1)), (0xFFFF_FFFE, 0xFFFF_FFFF));
    assert_eq!(cpu.cpsr() >> 31, 1);
    // umull r0, r1, r2, r3 with r2 = 0xFFFFFFFF, r3 = 2
    let (mut cpu, mut ram) = arm(&[0xE3E02000, 0xE3A03002, 0xE0810392]);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!((cpu.reg(0), cpu.reg(1)), (0xFFFF_FFFE, 1));
    // umlals: 64-bit accumulate, Z from the full result
    let (mut cpu, mut ram) = arm(&[0xE3E00000, 0xE3E01000, 0xE3A02001, 0xE3A03001, 0xE0B10392]);
    steps(&mut cpu, &mut ram, 5);
    assert_eq!((cpu.reg(0), cpu.reg(1)), (0, 0));
    assert_eq!(cpu.cpsr() & 0x4000_0000, 0x4000_0000);
}

#[test]
fn multiply_cycle_counts_follow_operand_size() {
    assert_eq!(mul_cycles(0xFF, false), 1);
    assert_eq!(mul_cycles(0xFFFF_FF00, true), 1);
    assert_eq!(mul_cycles(0xFFFF_FF00, false), 4);
    assert_eq!(mul_cycles(0x0001_0000, false), 3);
    assert_eq!(mul_cycles(0xFFFF_8000, true), 2);
    assert_eq!(mul_cycles(0x8000_0000, true), 4);
}

// ---- Thumb ----

#[test]
fn thumb_bl_pair() {
    // bl to CODE + 4 + 0x1234
    let off = 0x1234u32 >> 1;
    let (mut cpu, mut ram) = thumb(&[0xF000 | (off >> 11) as u16, 0xF800 | (off & 0x7FF) as u16]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.pc(), CODE + 4 + 0x1234);
    assert_eq!(cpu.reg(14), (CODE + 4) | 1);
    // Negative offset
    let off = (-0x100i32 >> 1) as u32 & 0x3F_FFFF;
    let (mut cpu, mut ram) = thumb(&[
        0xF000 | ((off >> 11) & 0x7FF) as u16,
        0xF800 | (off & 0x7FF) as u16,
    ]);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.pc(), CODE + 4 - 0x100);
}

#[test]
fn thumb_push_pop_and_bx() {
    let (mut cpu, mut ram) = thumb(&[
        0x2005, // mov r0, #5
        0x46C6, // mov lr, r8
        0xB501, // push {r0, lr}
        0xBC02, // pop {r1}
        0x4778, // bx pc → ARM at CODE + 12
        0x46C0, // (skipped)
    ]);
    ram.put(CODE + 12, 0xE3A02009, 4); // ARM: mov r2, #9
    steps(&mut cpu, &mut ram, 6);
    assert_eq!(cpu.reg(1), 5);
    assert!(!cpu.thumb());
    assert_eq!(cpu.reg(2), 9);
    assert_eq!(cpu.reg(13), 0x0300_7F00 - 4);
}

#[test]
fn thumb_pop_pc_stays_in_thumb() {
    // mov r0, #0x41 ; lsl r0, r0, #8 ; push {r0} ; pop {pc}
    let (mut cpu, mut ram) = thumb(&[0x2041, 0x0200, 0xB401, 0xBD00]);
    steps(&mut cpu, &mut ram, 4);
    assert!(cpu.thumb());
    assert_eq!(cpu.pc(), 0x4100);
}

#[test]
fn thumb_ldr_pc_relative_is_word_aligned() {
    // At CODE + 2: ldr r0, [pc, #4] → ((CODE + 6) & !2) + 4 = CODE + 8
    let (mut cpu, mut ram) = thumb(&[0x46C0, 0x4801]);
    ram.put(CODE + 8, 0xCAFE_F00D, 4);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.reg(0), 0xCAFE_F00D);
}

#[test]
fn thumb_shift_by_register_flags() {
    // mov r0, #1 ; mov r1, #32 ; lsl r0, r1 → 0, C = 1, Z = 1
    let (mut cpu, mut ram) = thumb(&[0x2001, 0x2120, 0x4088]);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.reg(0), 0);
    assert_eq!(cpu.cpsr() >> 28, 0b0110);
}

// ---- exceptions ----

#[test]
fn irq_entry_and_return() {
    let (mut cpu, mut ram) = arm(&[0xE3A00001, 0xE3A01002, 0xE3A02003]);
    ram.words(0x18, &[0xE25EF004]); // subs pc, lr, #4
    cpu.step(&mut ram);
    ram.irq = true;
    cpu.step(&mut ram);
    assert_eq!(cpu.mode(), mode::IRQ);
    assert_eq!(cpu.reg(14), CODE + 4 + 4);
    assert_eq!(cpu.spsr(), mode::SYSTEM);
    assert_ne!(cpu.cpsr() & I_BIT, 0);
    ram.irq = false;
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(cpu.mode(), mode::SYSTEM);
    assert_eq!((cpu.reg(1), cpu.reg(2)), (2, 3));
}

#[test]
fn irq_from_thumb_returns_to_thumb() {
    let (mut cpu, mut ram) = thumb(&[0x2001, 0x2102, 0x2203]);
    ram.words(0x18, &[0xE25EF004]);
    cpu.step(&mut ram);
    ram.irq = true;
    cpu.step(&mut ram);
    assert!(!cpu.thumb());
    assert_eq!(cpu.reg(14), CODE + 2 + 4);
    ram.irq = false;
    steps(&mut cpu, &mut ram, 3);
    assert!(cpu.thumb());
    assert_eq!((cpu.reg(1), cpu.reg(2)), (2, 3));
}

#[test]
fn swi_hook_replies() {
    // Exception: SVC mode, vector 8, LR = next
    let (mut cpu, mut ram) = arm(&[0xEF050000]);
    cpu.step(&mut ram);
    assert_eq!(ram.swi_seen, vec![5]);
    assert_eq!(cpu.mode(), mode::SUPERVISOR);
    assert_eq!(cpu.pc(), 0x08);
    assert_eq!(cpu.reg(14), CODE + 4);
    assert_eq!(cpu.spsr(), mode::SYSTEM);
    // Done: r0..r3 written back, execution continues
    let (mut cpu, mut ram) = arm(&[0xEF060000, 0xE3A01007]);
    ram.swi_reply = Some(Swi::Done);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!((cpu.reg(0), cpu.reg(1)), (1, 7));
    // Repeat: the same SWI runs again
    let (mut cpu, mut ram) = thumb(&[0xDF02, 0x2107]);
    ram.swi_reply = Some(Swi::Repeat);
    steps(&mut cpu, &mut ram, 3);
    assert_eq!(ram.swi_seen, vec![2, 2, 2]);
    assert_eq!(cpu.reg(0), 3);
    assert_eq!(cpu.pc(), CODE);
    ram.swi_reply = Some(Swi::Done);
    steps(&mut cpu, &mut ram, 2);
    assert_eq!(cpu.reg(1), 7);
    // Reset: restart at the given pc in system mode
    let (mut cpu, mut ram) = thumb(&[0xDF00]);
    ram.swi_reply = Some(Swi::Reset(0x2000));
    ram.put(0x2000, 0xE3A01005, 4);
    steps(&mut cpu, &mut ram, 2);
    assert!(!cpu.thumb());
    assert_eq!(cpu.mode(), mode::SYSTEM);
    assert_eq!((cpu.reg(0), cpu.reg(1), cpu.reg(13)), (1, 5, 0x0300_7F00));
}

#[test]
fn undefined_instruction_traps() {
    let (mut cpu, mut ram) = arm(&[0xE6000010]);
    cpu.step(&mut ram);
    assert_eq!(cpu.mode(), mode::UNDEFINED);
    assert_eq!(cpu.pc(), 0x04);
    assert_eq!(cpu.reg(14), CODE + 4);
}

// ---- timing ----

use Cyc::*;

#[test]
fn timing_of_basic_instructions() {
    // mov r0, #0 : 1S
    let (mut cpu, mut ram) = arm(&[0xE3A00000, 0xEAFFFFFE]);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true)]);
    // b . : 2S + 1N
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true), F(false), F(true)]);

    // mov r1, #0x4000 ; ldr r0, [r1] ; str r0, [r1] ; mov r0, r0
    let (mut cpu, mut ram) = arm(&[0xE3A01901, 0xE5910000, 0xE5810000, 0xE1A00000]);
    step_log(&mut cpu, &mut ram);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true), R(false), I(1)]);
    // After LDR's internal cycle the fetch stays sequential; STR leaves
    // the next fetch non-sequential.
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true), W(false)]);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(false)]);
}

#[test]
fn timing_of_register_shift_and_multiply() {
    // mov r1, #3 ; add r0, r0, r0, lsl r1 ; mul r0, r1, r1 ; mla r0, r1, r1, r0
    let (mut cpu, mut ram) = arm(&[0xE3A01003, 0xE0800110, 0xE0000191, 0xE0200191]);
    step_log(&mut cpu, &mut ram);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true), I(1)]);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true), I(1)]);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true), I(2)]);
}

#[test]
fn timing_of_block_transfers_and_load_pc() {
    // mov r0, #0x4000 ; stmia r0, {r1-r3} ; ldmia r0, {r1-r3} ; ldr pc, [r0]
    let (mut cpu, mut ram) = arm(&[0xE3A00901, 0xE880000E, 0xE890000E, 0xE590F000]);
    step_log(&mut cpu, &mut ram);
    assert_eq!(
        step_log(&mut cpu, &mut ram),
        [F(true), W(false), W(true), W(true)]
    );
    assert_eq!(
        step_log(&mut cpu, &mut ram),
        [F(false), R(false), R(true), R(true), I(1)]
    );
    // LDR PC: 2S + 2N + 1I
    assert_eq!(
        step_log(&mut cpu, &mut ram),
        [F(true), R(false), I(1), F(false), F(true)]
    );
}

#[test]
fn timing_of_thumb_bl_and_conditional_branch() {
    // bl +0 pair ; beq (not taken: Z clear)
    let (mut cpu, mut ram) = thumb(&[0xF000, 0xF800, 0xD000]);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true)]);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true), F(false), F(true)]);
    assert_eq!(step_log(&mut cpu, &mut ram), [F(true)]);
}

// ---- savestates ----

#[test]
fn save_load_round_trip_resumes_identically() {
    let code = [
        0xE3A00001, // mov r0, #1
        0xE321F011, // FIQ
        0xE3A08005, // mov r8, #5
        0xE0800000, // add r0, r0, r0
        0xEAFFFFFD, // b -> add
    ];
    let (mut a, mut ram) = arm(&code);
    steps(&mut a, &mut ram, 5);
    let mut w = aruan_snap::Writer::new();
    a.save(&mut w);
    let mut b = Arm7::new();
    b.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    let mut ram2 = Ram::new();
    ram2.mem.copy_from_slice(&ram.mem);
    steps(&mut a, &mut ram, 7);
    steps(&mut b, &mut ram2, 7);
    for i in 0..16 {
        assert_eq!(a.reg(i), b.reg(i), "r{i}");
    }
    assert_eq!(a.cpsr(), b.cpsr());
    assert_eq!(b.reg_in_mode(mode::USER, 8), 0);
    assert_eq!(b.reg(8), 5);
}
