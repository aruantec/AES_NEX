#![allow(dead_code)]

use aruannex_vr4300::{Bus, Vr4300, reg};

/// 8 MiB of flat big-endian memory at physical 0.
pub struct Flat {
    pub mem: Vec<u8>,
    pub reads: u32,
}

impl Flat {
    pub fn new() -> Self {
        Flat {
            mem: vec![0; 8 << 20],
            reads: 0,
        }
    }
    fn at(&self, pa: u32) -> usize {
        (pa as usize) & (self.mem.len() - 1)
    }
    pub fn w32(&mut self, pa: u32, v: u32) {
        let a = self.at(pa);
        self.mem[a..a + 4].copy_from_slice(&v.to_be_bytes());
    }
    pub fn r32(&self, pa: u32) -> u32 {
        let a = self.at(pa);
        u32::from_be_bytes(self.mem[a..a + 4].try_into().unwrap())
    }
    pub fn w64(&mut self, pa: u32, v: u64) {
        let a = self.at(pa);
        self.mem[a..a + 8].copy_from_slice(&v.to_be_bytes());
    }
    pub fn r64(&self, pa: u32) -> u64 {
        let a = self.at(pa);
        u64::from_be_bytes(self.mem[a..a + 8].try_into().unwrap())
    }
    pub fn load(&mut self, pa: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            self.w32(pa + 4 * i as u32, w);
        }
    }
}

impl Bus for Flat {
    fn fetch(&mut self, pa: u32) -> u32 {
        self.r32(pa)
    }
    fn read32(&mut self, pa: u32) -> u32 {
        self.reads += 1;
        self.r32(pa & !3)
    }
    fn read64(&mut self, pa: u32) -> u64 {
        self.reads += 1;
        self.r64(pa & !7)
    }
    fn write32(&mut self, pa: u32, v: u32, mask: u32) {
        let old = self.r32(pa & !3);
        self.w32(pa & !3, (old & !mask) | (v & mask));
    }
    fn write64(&mut self, pa: u32, v: u64, mask: u64) {
        let old = self.r64(pa & !7);
        self.w64(pa & !7, (old & !mask) | (v & mask));
    }
}

// Encoders.
pub fn i(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | imm as u32
}
pub fn r(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}
pub fn regimm(rt_op: u32, rs: u32, imm: u16) -> u32 {
    (1 << 26) | (rs << 21) | (rt_op << 16) | imm as u32
}
pub fn j(op: u32, target: u32) -> u32 {
    (op << 26) | ((target >> 2) & 0x03FF_FFFF)
}
pub fn mtc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
}
pub fn mfc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (rt << 16) | (rd << 11)
}
pub fn co0(funct: u32) -> u32 {
    (0x10 << 26) | (1 << 25) | funct
}
/// COP1 arithmetic: fmt 16=S 17=D 20=W 21=L.
pub fn fop(fmt: u32, funct: u32, ft: u32, fs: u32, fd: u32) -> u32 {
    (0x11 << 26) | (fmt << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
}
pub fn c1move(sub: u32, rt: u32, fs: u32) -> u32 {
    (0x11 << 26) | (sub << 21) | (rt << 16) | (fs << 11)
}

pub const NOP: u32 = 0;
pub const ADDI: u32 = 0x08;
pub const ADDIU: u32 = 0x09;
pub const ORI: u32 = 0x0D;
pub const LUI: u32 = 0x0F;
pub const BEQ: u32 = 0x04;
pub const BNE: u32 = 0x05;
pub const BEQL: u32 = 0x14;
pub const BNEL: u32 = 0x15;
pub const DADDI: u32 = 0x18;
pub const LDL: u32 = 0x1A;
pub const LDR: u32 = 0x1B;
pub const LB: u32 = 0x20;
pub const LH: u32 = 0x21;
pub const LWL: u32 = 0x22;
pub const LW: u32 = 0x23;
pub const LBU: u32 = 0x24;
pub const LHU: u32 = 0x25;
pub const LWR: u32 = 0x26;
pub const SB: u32 = 0x28;
pub const SH: u32 = 0x29;
pub const SWL: u32 = 0x2A;
pub const SW: u32 = 0x2B;
pub const SDL: u32 = 0x2C;
pub const SDR: u32 = 0x2D;
pub const SWR: u32 = 0x2E;
pub const LL: u32 = 0x30;
pub const LWC1: u32 = 0x31;
pub const LDC1: u32 = 0x35;
pub const LD: u32 = 0x37;
pub const SC: u32 = 0x38;
pub const SD: u32 = 0x3F;

/// Where test programs live: physical 0x1000, run from KSEG0.
pub const PROG: u32 = 0x1000;
pub const PROG_VA: u64 = 0xFFFF_FFFF_8000_1000;

/// A CPU in kernel mode (ERL/BEV clear) about to run `prog`, with the
/// general exception vector holding an idle loop.
pub fn setup(prog: &[u32]) -> (Vr4300, Flat) {
    let mut bus = Flat::new();
    bus.load(PROG, prog);
    // Idle loops at the vectors (j self; nop).
    for v in [0x000u32, 0x080, 0x180] {
        bus.load(v, &[j(2, 0x8000_0000 | v), NOP]);
    }
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::STATUS, 0x3400_0000); // CU0|CU1, FR
    cpu.pc = PROG_VA;
    cpu.next_pc = PROG_VA + 4;
    // gp points at KSEG0 so tests address RAM as offset(gp).
    cpu.gpr[28] = 0xFFFF_FFFF_8000_0000;
    (cpu, bus)
}

/// Run `n` instructions.
pub fn steps(cpu: &mut Vr4300, bus: &mut Flat, n: usize) {
    for _ in 0..n {
        cpu.step(bus);
    }
}

/// Run until the PC leaves the program (falls off its end) or `limit`.
pub fn run_prog(cpu: &mut Vr4300, bus: &mut Flat, len: usize) {
    let end = PROG_VA + 4 * len as u64;
    for _ in 0..100_000 {
        if cpu.pc == end {
            return;
        }
        cpu.step(bus);
    }
    panic!("program did not finish; pc = {:#x}", cpu.pc);
}

/// Load a 64-bit constant into a register (lui/ori/dsll sequence).
pub fn li64(rt: u32, v: u64) -> Vec<u32> {
    let mut out = vec![
        i(LUI, 0, rt, (v >> 48) as u16),
        i(ORI, rt, rt, (v >> 32) as u16),
    ];
    for part in [(v >> 16) as u16, v as u16] {
        out.push(r(0x38, 0, rt, rt, 16)); // dsll rt, rt, 16
        out.push(i(ORI, rt, rt, part));
    }
    out
}

/// Load a sign-extended 32-bit constant.
pub fn li32(rt: u32, v: u32) -> Vec<u32> {
    vec![i(LUI, 0, rt, (v >> 16) as u16), i(ORI, rt, rt, v as u16)]
}

pub fn cause_code(cpu: &Vr4300) -> u32 {
    (cpu.cop0_read(reg::CAUSE) as u32 >> 2) & 31
}

/// Write TLB entry `idx` through TLBWI (run from a scratch bus so the
/// caller's memory is untouched).
pub fn tlb_write(cpu: &mut Vr4300, idx: u32, mask: u32, hi: u64, lo0: u64, lo1: u64) {
    cpu.cop0_write(reg::INDEX, idx as u64);
    cpu.cop0_write(reg::PAGEMASK, mask as u64);
    cpu.cop0_write(reg::ENTRYHI, hi);
    cpu.cop0_write(reg::ENTRYLO0, lo0);
    cpu.cop0_write(reg::ENTRYLO1, lo1);
    let mut scratch = Flat::new();
    scratch.load(0, &[co0(0x02)]);
    let (pc, npc, st) = (cpu.pc, cpu.next_pc, cpu.cop0_read(reg::STATUS));
    cpu.cop0_write(reg::STATUS, 0);
    cpu.pc = 0xFFFF_FFFF_8000_0000;
    cpu.next_pc = cpu.pc + 4;
    cpu.step(&mut scratch);
    cpu.cop0_write(reg::STATUS, st);
    cpu.pc = pc;
    cpu.next_pc = npc;
}

/// Map the 8 KiB virtual page pair at `va` onto the same physical
/// pages (global, dirty, valid).
pub fn map_identity_page(cpu: &mut Vr4300, va: u64) {
    let pfn = (va as u32 >> 12) as u64;
    tlb_write(cpu, 0, 0, va, (pfn << 6) | 0x1F, ((pfn + 1) << 6) | 0x1F);
}
