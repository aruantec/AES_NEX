//! Throughput benchmark (ignored by default):
//! `cargo test --release -p aruannex-arm11 --test bench -- --ignored --nocapture`
//!
//! Mixed integer loop (ALU, shifts, loads / stores, multiply, block
//! transfer, conditional execution, branch), the same kind of loop in
//! Thumb, and a VFP loop — each with fast memory and through the bus.

use aruannex_arm11::{Arm11, Bus, Exit, FastMem, Fault, mode};
use std::sync::Arc;
use std::time::Instant;

const SIZE: usize = 1 << 20;
const CODE: u32 = 0x1000;
const DATA: u32 = 0x8000;

struct Ram(Vec<u8>);

impl Ram {
    fn put32(&mut self, a: u32, v: u32) {
        self.0[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put16(&mut self, a: u32, v: u16) {
        self.0[a as usize..a as usize + 2].copy_from_slice(&v.to_le_bytes());
    }
}

impl Bus for Ram {
    fn read8(&mut self, _: usize, a: u32) -> Result<u8, Fault> {
        Ok(self.0[a as usize])
    }
    fn read16(&mut self, _: usize, a: u32) -> Result<u16, Fault> {
        Ok(u16::from_le_bytes(
            self.0[a as usize..a as usize + 2].try_into().unwrap(),
        ))
    }
    fn read32(&mut self, _: usize, a: u32) -> Result<u32, Fault> {
        Ok(u32::from_le_bytes(
            self.0[a as usize..a as usize + 4].try_into().unwrap(),
        ))
    }
    fn write8(&mut self, _: usize, a: u32, v: u8) -> Result<(), Fault> {
        self.0[a as usize] = v;
        Ok(())
    }
    fn write16(&mut self, _: usize, a: u32, v: u16) -> Result<(), Fault> {
        self.put16(a, v);
        Ok(())
    }
    fn write32(&mut self, _: usize, a: u32, v: u32) -> Result<(), Fault> {
        self.put32(a, v);
        Ok(())
    }
}

const ITERS: u32 = 10_000_000;

fn arm_loop(ram: &mut Ram) -> u32 {
    let code = [
        0xE0833004, // loop: ADD r3, r3, r4
        0xE0244183, // EOR r4, r4, r3, LSL #3
        0xE5915004, // LDR r5, [r1, #4]
        0xE5813008, // STR r3, [r1, #8]
        0xE0060395, // MUL r6, r5, r3
        0xE20670FF, // AND r7, r6, #0xFF
        0xE3570080, // CMP r7, #0x80
        0xC2888001, // ADDGT r8, r8, #1
        0xE8910600, // LDMIA r1, {r9, r10}
        0xE189900A, // ORR r9, r9, r10
        0xE2500001, // SUBS r0, r0, #1
        0x1AFFFFF3, // BNE loop
        0xEF000000, // SVC #0
    ];
    for (i, w) in code.iter().enumerate() {
        ram.put32(CODE + 4 * i as u32, *w);
    }
    12
}

fn thumb_loop(ram: &mut Ram) -> u32 {
    let code: [u16; 12] = [
        0x18E3, // loop: ADDS r3, r4, r3
        0x405C, // EORS r4, r3
        0x684D, // LDR r5, [r1, #4]
        0x608B, // STR r3, [r1, #8]
        0x436E, // MULS r6, r5
        0x0E37, // LSRS r7, r6, #24
        0x2F80, // CMP r7, #0x80
        0xDC00, // BGT +0
        0x3201, // ADDS r2, #1
        0xC960, // LDMIA r1!, {r5, r6}
        0x3908, // SUBS r1, #8
        0x3801, // SUBS r0, #1
    ];
    for (i, h) in code.iter().enumerate() {
        ram.put16(CODE + 2 * i as u32, *h);
    }
    ram.put16(CODE + 24, 0xD1F2); // BNE loop
    ram.put16(CODE + 26, 0xDF00); // SVC #0
    12
}

fn vfp_loop(ram: &mut Ram) -> u32 {
    let code = [
        0xEE300A01, // loop: VADD.F32 s0, s0, s2
        0xEE211A01, // VMUL.F32 s2, s2, s2  (bounded below by the VSQRT)
        0xEEB11AC1, // VSQRT.F32 s2, s2
        0xEE0A2A0B, // VMLA.F32 s4, s20, s22
        0xEE843A02, // VDIV.F32 s6, s8, s4
        0xEE266B07, // VMUL.F64 d6, d6, d7
        0xE2500001, // SUBS r0, r0, #1
        0x1AFFFFF7, // BNE loop
        0xEF000000,
    ];
    for (i, w) in code.iter().enumerate() {
        ram.put32(CODE + 4 * i as u32, *w);
    }
    8
}

fn run(name: &str, thumb: bool, per_iter: u32, ram: &mut Ram, fast: bool, fpscr: u32) {
    let mut cpu = Arm11::new(0);
    cpu.set_cpsr(mode::USER | if thumb { 0x20 } else { 0 });
    cpu.set_pc(CODE);
    cpu.set_reg(0, ITERS);
    cpu.set_reg(1, DATA);
    cpu.set_reg(4, 0x1234_5678);
    cpu.set_fpscr(fpscr);
    cpu.set_vfp_s(2, 1.5f32.to_bits());
    cpu.set_vfp_s(4, 1.0f32.to_bits());
    cpu.set_vfp_s(8, 3.0f32.to_bits());
    cpu.set_vfp_s(20, 0.25f32.to_bits());
    cpu.set_vfp_s(22, 0.5f32.to_bits());
    cpu.set_vfp_d(6, 1.0f64.to_bits());
    cpu.set_vfp_d(7, 1.0000001f64.to_bits());
    let table;
    if fast {
        table = Arc::new(FastMem::new());
        // SAFETY: `ram` outlives the core in this function.
        unsafe {
            table.map(0, SIZE as u32, ram.0.as_mut_ptr(), true, true);
            cpu.set_fastmem(table.clone());
        }
    }
    let start = Instant::now();
    let mut total = 0u64;
    loop {
        let r = cpu.run(ram, 1_000_000);
        total += r.executed;
        match r.exit {
            Exit::Budget => {}
            Exit::Svc(0) => break,
            e => panic!("{name}: unexpected exit {e:?} at {:#x}", cpu.pc()),
        }
    }
    let secs = start.elapsed().as_secs_f64();
    let expect = ITERS as u64 * per_iter as u64;
    assert!(total >= expect, "{name}: {total} < {expect}");
    println!(
        "{name:<28} {:>6.0} MIPS  ({total} instructions in {secs:.3} s)",
        total as f64 / secs / 1e6
    );
}

#[test]
#[ignore]
fn throughput() {
    for fast in [true, false] {
        let mem = if fast { "fastmem" } else { "bus" };
        let mut ram = Ram(vec![0; SIZE]);
        let n = arm_loop(&mut ram);
        run(&format!("ARM mixed ({mem})"), false, n, &mut ram, fast, 0);
        let mut ram = Ram(vec![0; SIZE]);
        let n = thumb_loop(&mut ram);
        run(&format!("Thumb mixed ({mem})"), true, n, &mut ram, fast, 0);
    }
    for (label, fpscr) in [("RN", 0), ("3DS RZ+FZ+DN", 0x03C0_0000)] {
        let mut ram = Ram(vec![0; SIZE]);
        let n = vfp_loop(&mut ram);
        run(
            &format!("VFP {label} (fastmem)"),
            false,
            n,
            &mut ram,
            true,
            fpscr,
        );
    }
}
