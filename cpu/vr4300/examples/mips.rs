//! Interpreter speed probe: runs a mixed integer/load-store/branch loop
//! (and an FPU loop) out of KSEG0 and from TLB-mapped kuseg, printing
//! millions of instructions per second.
//!
//! cargo run --release -p aruannex-vr4300 --example mips

use aruannex_vr4300::{Bus, Vr4300};
use std::time::Instant;

struct Ram(Vec<u32>);

impl Bus for Ram {
    #[inline]
    fn fetch(&mut self, pa: u32) -> u32 {
        self.0[(pa as usize >> 2) & (self.0.len() - 1)]
    }
    #[inline]
    fn read32(&mut self, pa: u32) -> u32 {
        self.0[(pa as usize >> 2) & (self.0.len() - 1)]
    }
    #[inline]
    fn read64(&mut self, pa: u32) -> u64 {
        let i = (pa as usize >> 2) & (self.0.len() - 2);
        ((self.0[i] as u64) << 32) | self.0[i + 1] as u64
    }
    #[inline]
    fn write32(&mut self, pa: u32, v: u32, mask: u32) {
        let i = (pa as usize >> 2) & (self.0.len() - 1);
        self.0[i] = (self.0[i] & !mask) | (v & mask);
    }
    #[inline]
    fn write64(&mut self, pa: u32, v: u64, mask: u64) {
        self.write32(pa, (v >> 32) as u32, (mask >> 32) as u32);
        self.write32(pa + 4, v as u32, mask as u32);
    }
}

fn i(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | imm as u32
}
fn r(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}
fn fop(fmt: u32, funct: u32, ft: u32, fs: u32, fd: u32) -> u32 {
    (0x11 << 26) | (fmt << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
}

fn bench(name: &str, prog: &[u32], base: u64, mapped: bool) {
    let mut ram = Ram(vec![0; 2 << 20]);
    for (k, &w) in prog.iter().enumerate() {
        ram.0[0x400 + k] = w;
    }
    let mut cpu = Vr4300::new();
    cpu.cop0_write(12, 0x3400_0000);
    if mapped {
        // Map virtual 0x0000_0000.. onto physical 0.. with 16 MiB pages.
        cpu.cop0_write(0, 0);
        cpu.cop0_write(5, 0x01FF_E000);
        cpu.cop0_write(10, 0);
        cpu.cop0_write(2, (0 << 6) | 0x1F);
        cpu.cop0_write(3, (0x1000 << 6) | 0x1F);
        let mut tmp = Ram(vec![0; 1024]);
        tmp.0[0] = (0x10 << 26) | (1 << 25) | 2; // tlbwi
        cpu.pc = 0xFFFF_FFFF_8000_0000;
        cpu.next_pc = cpu.pc + 4;
        cpu.step(&mut tmp);
    }
    cpu.gpr[28] = base;
    cpu.pc = base + 0x1000;
    cpu.next_pc = cpu.pc + 4;
    cpu.fpr[1] = 1.5f32.to_bits() as u64;
    cpu.fpr[2] = 1.0001f32.to_bits() as u64;
    let n = 50_000_000u64;
    let t = Instant::now();
    let mut cycles = 0u64;
    for _ in 0..n {
        cycles += cpu.step(&mut ram) as u64;
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "{name:<22} {:7.1} MIPS  ({:.2} PClocks/instr, {:.2}x a 93.75 MHz VR4300)",
        n as f64 / dt / 1e6,
        cycles as f64 / n as f64,
        cycles as f64 / dt / 93.75e6
    );
}

fn main() {
    // t0 = loop counter; mixes ALU, shifts, loads/stores, a branch.
    let int_loop = [
        i(0x09, 0, 8, 1000),     // addiu t0, zero, 1000
        i(0x23, 28, 9, 0x2000),  // lw t1, 0x2000(gp)
        i(0x09, 9, 9, 3),        // addiu t1, t1, 3
        r(0x00, 0, 9, 10, 2),    // sll t2, t1, 2
        r(0x26, 10, 9, 11, 0),   // xor t3, t2, t1
        r(0x2D, 11, 10, 12, 0),  // daddu t4, t3, t2
        i(0x2B, 28, 12, 0x2004), // sw t4, 0x2004(gp)
        i(0x24, 28, 13, 0x2005), // lbu t5, 0x2005(gp)
        r(0x2B, 13, 11, 14, 0),  // sltu t6, t5, t3
        i(0x2B, 28, 9, 0x2000),  // sw t1, 0x2000(gp)
        i(0x09, 8, 8, 0xFFFF),   // addiu t0, t0, -1
        i(0x05, 8, 0, 0xFFF5),   // bne t0, zero, loop (-11)
        0,                       // delay slot
        i(0x04, 0, 0, 0xFFF2),   // b start
        0,
    ];
    let fp_loop = [
        fop(16, 0, 2, 1, 3),    // add.s f3, f1, f2
        fop(16, 2, 2, 3, 4),    // mul.s f4, f3, f2
        fop(16, 1, 1, 4, 5),    // sub.s f5, f4, f1
        fop(16, 0x3C, 2, 5, 0), // c.lt.s f5, f2
        i(0x09, 9, 9, 1),       // addiu t1, t1, 1
        i(0x04, 0, 0, 0xFFFA),  // b loop
        0,
    ];
    bench("integer, KSEG0", &int_loop, 0xFFFF_FFFF_8000_0000, false);
    bench("integer, TLB-mapped", &int_loop, 0, true);
    bench("FPU single, KSEG0", &fp_loop, 0xFFFF_FFFF_8000_0000, false);
}
