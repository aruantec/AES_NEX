//! The recompiler's inline VFP code against the interpreter: random
//! streams of VFP instructions (every data-processing opcode in both
//! precisions, compares, conversions, register transfers, FPSCR reads
//! and writes switching rounding mode / FZ / DN / IXC / short vectors,
//! loads and stores, conditional execution on the transferred flags) on
//! operands built to hit every special case (zeros of both signs,
//! denormals, the lowest and highest binades, products and quotients
//! that underflow or overflow, infinities, quiet and signalling NaNs,
//! integer edges). An interpreting and a compiling core run the same
//! program in random budget slices; registers, flags, every VFP
//! register, FPSCR, `Run` and memory must be bit-identical.

use super::*;
use crate::vfp::soft::{IXC, UFC};
use std::sync::Arc;

const DATA_MID: u32 = 0x40000;

/// A single-precision value from one of the special classes.
fn value32(r: &mut Rng) -> u32 {
    let sign = (r.u32() & 1) << 31;
    let frac = r.u32() & 0x7F_FFFF;
    let exp = |e: u32| e << 23 | frac;
    sign | match r.u32() % 25 {
        0 | 1 => 0,
        2 => frac.max(1),
        3 => exp(1),
        4 => exp(2),
        5 => exp(0xFD),
        6 => exp(0xFE),
        7 => 0x7F80_0000,
        8 => 0x7FC0_0000 | (frac & 0x3F_FFFF),
        9 => 0x7F80_0000 | (frac & 0x3F_FFFF).max(1),
        10 => 0x3F80_0000,
        // Products / quotients that leave the range.
        11 => exp(20 + r.u32() % 60),
        12 => exp(190 + r.u32() % 60),
        // Integer-valued, and around the 32-bit integer limits.
        13 => ((r.u32() % 100_000) as f32).to_bits() & 0x7FFF_FFFF,
        14 => exp(155 + r.u32() % 5),
        15 => (((r.u32() % 8) as f32) + 0.5).to_bits(),
        // Raw integers (operands of the int -> float conversions).
        16 => r.u32() & 0x7FFF_FFFF,
        // Few fraction bits: exact results, exact cancellation.
        17 => exp(120 + r.u32() % 16) & !0xFFFF,
        // Just below / above 1 and the smallest normals with few
        // fraction bits: products / quotients whose exact value lies
        // just under the smallest normal and rounds up to it (tiny
        // before rounding: an underflow).
        18 => 0x3F7F_FFFF - r.u32() % 4,
        19 => 0x3F80_0001 + r.u32() % 4,
        20 => 1 << 23 | (frac & 7),
        _ => exp(1 + r.u32() % 0xFE),
    }
}

/// A double-precision value from one of the special classes.
fn value64(r: &mut Rng) -> u64 {
    let sign = ((r.u32() & 1) as u64) << 63;
    let frac = r.next() & 0xF_FFFF_FFFF_FFFF;
    let exp = |e: u64| e << 52 | frac;
    sign | match r.u32() % 23 {
        0 | 1 => 0,
        2 => frac.max(1),
        3 => exp(1),
        4 => exp(2),
        5 => exp(0x7FD),
        6 => exp(0x7FE),
        7 => 0x7FF0_0000_0000_0000,
        8 => 0x7FF8_0000_0000_0000 | (frac & 0x7_FFFF_FFFF_FFFF),
        9 => 0x7FF0_0000_0000_0000 | (frac & 0x7_FFFF_FFFF_FFFF).max(1),
        10 => 0x3FF0_0000_0000_0000,
        11 => exp(100 + r.u32() as u64 % 450),
        12 => exp(1500 + r.u32() as u64 % 540),
        13 => ((r.u32() % 100_000) as f64).to_bits(),
        14 => exp(1053 + r.u32() as u64 % 5),
        // Single-precision values (VCVT.F32.F64 exactness, binade edges
        // after narrowing).
        15 => (f32::from_bits(value32(r) & 0x7FFF_FFFF) as f64).to_bits(),
        16 => exp(0x380 + r.u32() as u64 % 4),
        17 => exp(1015 + r.u32() as u64 % 16) & !0xFFFF_FFFF,
        18 => 0x3FEF_FFFF_FFFF_FFFF - r.u32() as u64 % 4,
        19 => 0x3FF0_0000_0000_0001 + r.u32() as u64 % 4,
        20 => 1 << 52 | (frac & 7),
        _ => exp(1 + r.u32() as u64 % 0x7FE),
    }
}

/// Fill the VFP registers: special values, single and double, with
/// repeats and negations so that exact cancellation and equal compares
/// happen.
fn fill(r: &mut Rng, s: &mut [u32; 32]) {
    for i in 0..16 {
        match r.u32() % 8 {
            0..=3 => {
                let v = value64(r);
                s[2 * i] = v as u32;
                s[2 * i + 1] = (v >> 32) as u32;
            }
            4 if i > 0 => {
                let j = (r.u32() % i as u32) as usize;
                let flip = (r.u32() & 1) << 31;
                s[2 * i] = s[2 * j];
                s[2 * i + 1] = s[2 * j + 1] ^ flip;
            }
            _ => {
                s[2 * i] = value32(r);
                s[2 * i + 1] = value32(r);
            }
        }
    }
    for i in 0..32 {
        if r.u32() % 10 == 0 {
            let j = r.u32() as usize % 32;
            s[i] = s[j] ^ (r.u32() & 1) << 31;
        }
    }
}

/// A random FPSCR: rounding mode, FZ, DN, cumulative flags (IXC set most
/// of the time, as in the games), now and then a short vector length.
fn fpscr(r: &mut Rng) -> u32 {
    let mut v = (r.u32() % 4) << 22 | (r.u32() % 4) << 24 | (r.u32() & 0x9F);
    if r.u32() % 4 != 0 {
        v |= 1 << 4;
    }
    if r.u32() % 12 == 0 {
        v |= (r.u32() % 8) << 16 | (r.u32() % 4) << 20;
    }
    v
}

fn cond(r: &mut Rng) -> u32 {
    if r.u32() % 4 == 0 { r.u32() % 14 } else { 14 }
}

/// Register field pair (4-bit field, extra bit) for register `x`.
fn split(dbl: bool, x: u32) -> (u32, u32) {
    if dbl {
        (x & 15, x >> 4)
    } else {
        (x >> 1, x & 1)
    }
}

/// CDP 10 / 11 with the 4-bit opcode p:q:r:s.
fn cdp(c: u32, opc: u32, dbl: bool, d: u32, n: u32, m: u32) -> u32 {
    let (dv, dx) = split(dbl, d);
    let (nv, nx) = split(dbl, n);
    let (mv, mx) = split(dbl, m);
    c << 28
        | 0x0E00_0A00
        | (opc >> 3 & 1) << 23
        | (opc >> 2 & 1) << 21
        | (opc >> 1 & 1) << 20
        | (opc & 1) << 6
        | (dbl as u32) << 8
        | dx << 22
        | dv << 12
        | nx << 7
        | nv << 16
        | mx << 5
        | mv
}

/// Extension opcode `opc2` (N bit `nb`); `dd` / `md`: whether Fd / Fm are
/// double registers.
#[allow(clippy::too_many_arguments)]
fn ext(c: u32, dbl: bool, opc2: u32, nb: u32, dd: bool, d: u32, md: bool, m: u32) -> u32 {
    let (dv, dx) = split(dd, d);
    let (mv, mx) = split(md, m);
    c << 28
        | 0x0EB0_0A40
        | (dbl as u32) << 8
        | opc2 << 16
        | nb << 7
        | dx << 22
        | dv << 12
        | mx << 5
        | mv
}

/// A register number of the precision; once in a while a double with the
/// extra bit set (undefined on VFPv2).
fn pick(r: &mut Rng, dbl: bool) -> u32 {
    if dbl {
        if r.u32() % 64 == 0 {
            16 + r.u32() % 16
        } else {
            r.u32() % 16
        }
    } else {
        r.u32() % 32
    }
}

/// `MOV r7, #a ; ORR r7, #b ; ORR r7, #c ; VMSR FPSCR, r7` for a random
/// FPSCR (operand-2 immediates: 8 bits rotated right by an even amount).
fn set_fpscr(r: &mut Rng, out: &mut Vec<u32>) {
    let v = fpscr(r);
    out.push(0xE3A0_7000 | 5 << 8 | (v >> 22 & 0xF)); // bits 22..25
    out.push(0xE387_7000 | 8 << 8 | (v >> 16 & 0x3F)); // bits 16..21
    out.push(0xE387_7000 | (v & 0x9F)); // flags
    out.push(0xEEE1_7A10);
}

fn inst(r: &mut Rng, out: &mut Vec<u32>) {
    let c = cond(r);
    let dbl = r.u32() % 4 == 0;
    match r.u32() % 40 {
        0..=13 => {
            let opc = r.u32() % 9;
            out.push(cdp(c, opc, dbl, pick(r, dbl), pick(r, dbl), pick(r, dbl)));
        }
        14..=16 => {
            // VMOV / VABS / VNEG / VSQRT.
            let k = r.u32() % 4;
            out.push(ext(
                c,
                dbl,
                k >> 1,
                k & 1,
                dbl,
                pick(r, dbl),
                dbl,
                pick(r, dbl),
            ));
        }
        17..=19 => {
            // VCMP(E) Fd, Fm / #0, then VMRS APSR_nzcv now and then.
            let opc2 = 4 + (r.u32() % 3 == 0) as u32;
            out.push(ext(
                c,
                dbl,
                opc2,
                r.u32() & 1,
                dbl,
                pick(r, dbl),
                dbl,
                pick(r, dbl),
            ));
            if r.u32() & 1 == 0 {
                out.push(cond(r) << 28 | 0x0EF1_FA10);
            }
        }
        20 => {
            // VCVT between the precisions.
            out.push(ext(c, dbl, 7, 1, !dbl, pick(r, !dbl), dbl, pick(r, dbl)));
        }
        21 | 22 => {
            // VCVT from a 32-bit integer (S32 when N).
            out.push(ext(
                c,
                dbl,
                8,
                r.u32() & 1,
                dbl,
                pick(r, dbl),
                false,
                pick(r, false),
            ));
        }
        23 | 24 => {
            // VCVT(R) to a 32-bit integer (S32 for 13; N = toward zero).
            let opc2 = 12 + (r.u32() & 1);
            out.push(ext(
                c,
                dbl,
                opc2,
                r.u32() & 1,
                false,
                pick(r, false),
                dbl,
                pick(r, dbl),
            ));
        }
        25 => {
            // Opcodes VFPv2 does not have (fixed-point forms, VCVTB...).
            let opc2 = [2, 3, 6, 9, 10, 11, 14, 15][(r.u32() % 8) as usize];
            out.push(ext(
                c,
                dbl,
                opc2,
                r.u32() & 1,
                dbl,
                pick(r, dbl),
                dbl,
                pick(r, dbl),
            ));
        }
        26 | 27 => set_fpscr(r, out),
        37 if r.u32() % 4 == 0 => {
            // VMSR FPSCR from a raw register (bits outside the mask).
            out.push(c << 28 | 0x0EE1_0A10 | (r.u32() % 7) << 12);
        }
        28 => {
            // VMRS Rt, FPSCR / APSR_nzcv.
            let rt = if r.u32() & 1 == 0 { 15 } else { r.u32() % 7 };
            out.push(c << 28 | 0x0EF1_0A10 | rt << 12);
        }
        29 | 30 => {
            // VMOV Sn <-> Rt.
            let n = r.u32() % 32;
            out.push(
                c << 28
                    | 0x0E00_0A10
                    | (r.u32() & 1) << 20
                    | (n >> 1) << 16
                    | (r.u32() % 7) << 12
                    | (n & 1) << 7,
            );
        }
        31 => {
            // VMOV Dn[x] <-> Rt.
            let n = pick(r, true);
            out.push(
                c << 28
                    | 0x0E00_0B10
                    | (r.u32() & 1) << 21
                    | (r.u32() & 1) << 20
                    | (n & 15) << 16
                    | (n >> 4) << 7
                    | (r.u32() % 7) << 12,
            );
        }
        32 => {
            // VMOV Rt, Rt2 <-> Sm, Sm+1 / Dm.
            let (rt, rt2) = (r.u32() % 7, r.u32() % 7);
            let base = c << 28 | 0x0C40_0A10 | (r.u32() & 1) << 20 | rt2 << 16 | rt << 12;
            out.push(if dbl {
                base | 1 << 8 | pick(r, true) % 16 | (r.u32() % 64 == 0) as u32 * (1 << 5)
            } else {
                let m = r.u32() % 32;
                base | (m & 1) << 5 | m >> 1
            });
        }
        33..=35 => {
            // VLDR / VSTR around r11 (special values live there).
            let d = pick(r, dbl) % if dbl { 16 } else { 32 };
            let (dv, dx) = split(dbl, d);
            out.push(
                c << 28
                    | 0x0D00_0A00
                    | (r.u32() & 1) << 23
                    | dx << 22
                    | (r.u32() % 3 != 0) as u32 * (1 << 20)
                    | 11 << 16
                    | dv << 12
                    | (dbl as u32) << 8
                    | (r.u32() % 64),
            );
        }
        36 => {
            // Integer work on the transferred values (flags for the
            // conditions that follow).
            let (rn, rd, rm) = (r.u32() % 7, r.u32() % 7, r.u32() % 7);
            let opc = [2, 4, 10, 0, 12][(r.u32() % 5) as usize];
            out.push(c << 28 | opc << 21 | 1 << 20 | rn << 16 | rd << 12 | rm);
        }
        37 if r.u32() % 16 == 0 => {
            // VMSR FPEXC: disable / enable the unit.
            let en = (r.u32() & 1) << 30;
            out.push(0xE3A0_6000 | 1 << 8 | en >> 30); // MOV r6, #en (1 ror 2)
            out.push(0xEEE8_6A10);
        }
        _ => {
            let opc = [0, 4, 6, 7][(r.u32() % 4) as usize];
            out.push(cdp(c, opc, dbl, pick(r, dbl), pick(r, dbl), pick(r, dbl)));
        }
    }
}

struct Side {
    cpu: Arm11,
    mem: Mem,
    _fm: Arc<FastMem>,
}

impl Side {
    fn new(image: &[u8], data: &[u32], jit: bool, fast: bool) -> Side {
        let mut mem = Mem::new();
        mem.ram[..image.len()].copy_from_slice(image);
        let at = DATA_MID - 4 * (data.len() as u32 / 2);
        mem.words(at, data);
        let mut cpu = Arm11::new(0);
        cpu.set_jit(jit);
        let fm = Arc::new(FastMem::new());
        if fast {
            // SAFETY: the RAM outlives the core (both live in `Side`).
            unsafe {
                fm.map(0, SIZE as u32, mem.ram.as_mut_ptr(), true, true);
                cpu.set_fastmem(fm.clone());
            }
        }
        Side { cpu, mem, _fm: fm }
    }

    /// Fresh registers, VFP state and flags; restart at CODE.
    fn start(&mut self, regs: &[u32; 16], s: &[u32; 32], fpscr: u32, flags: u32) {
        self.cpu.set_cpsr(mode::SYSTEM | flags << 28);
        for (i, &v) in regs.iter().enumerate().take(15) {
            self.cpu.set_reg(i, v);
        }
        for (i, &v) in s.iter().enumerate() {
            self.cpu.set_vfp_s(i, v);
        }
        self.cpu.set_fpscr(fpscr);
        self.cpu.set_fpexc(1 << 30);
        self.cpu.set_pc(CODE);
    }
}

fn same(a: &Side, b: &Side, what: &str) {
    assert_eq!(a.cpu.regs(), b.cpu.regs(), "registers ({what})");
    assert_eq!(a.cpu.cpsr(), b.cpu.cpsr(), "cpsr ({what})");
    for i in 0..32 {
        assert_eq!(
            a.cpu.vfp_s(i),
            b.cpu.vfp_s(i),
            "s{i} ({what}): {:#010x} vs {:#010x}",
            a.cpu.vfp_s(i),
            b.cpu.vfp_s(i)
        );
    }
    assert_eq!(
        a.cpu.fpscr(),
        b.cpu.fpscr(),
        "fpscr ({what}): {:#010x} vs {:#010x}",
        a.cpu.fpscr(),
        b.cpu.fpscr()
    );
    assert_eq!(a.cpu.fpexc(), b.cpu.fpexc(), "fpexc ({what})");
}

/// One program: `rounds` runs with fresh operands each (the second and
/// later runs reuse the compiled blocks under other FPSCR settings).
fn run_case(r: &mut Rng, prog: &[u32], rounds: u32, what: &str) {
    let image: Vec<u8> = (0..CODE as usize)
        .map(|_| 0)
        .chain(prog.iter().flat_map(|w| w.to_le_bytes()))
        .collect();
    let data: Vec<u32> = (0..128)
        .flat_map(|_| {
            if r.u32() & 1 == 0 {
                let v = value64(r);
                [v as u32, (v >> 32) as u32]
            } else {
                [value32(r), value32(r)]
            }
        })
        .collect();
    let fast = r.u32() % 4 != 0;
    let mut a = Side::new(&image, &data, false, fast);
    let mut b = Side::new(&image, &data, true, fast);
    for round in 0..rounds {
        let mut regs = [0u32; 16];
        for (i, v) in regs.iter_mut().enumerate() {
            *v = match i {
                11 => DATA_MID + (r.u32() % 16) * 4,
                13 => 0x60000,
                _ => {
                    if r.u32() & 1 == 0 {
                        value32(r)
                    } else {
                        r.u32()
                    }
                }
            };
        }
        let mut s = [0u32; 32];
        fill(r, &mut s);
        let f = fpscr(r);
        let flags = r.u32() % 16;
        a.start(&regs, &s, f, flags);
        b.start(&regs, &s, f, flags);
        let mut total = 0;
        for slice in 0..10_000 {
            let budget = if r.u32() % 4 == 0 {
                1000
            } else {
                1 + (r.u32() % 40) as u64
            };
            let ra = a.cpu.run(&mut a.mem, budget);
            let rb = b.cpu.run(&mut b.mem, budget);
            let w = format!("{what}, round {round}, slice {slice}");
            assert_eq!(ra, rb, "run result ({w})");
            same(&a, &b, &w);
            total += ra.executed;
            if ra.exit != Exit::Budget || total > 10_000 {
                break;
            }
        }
        assert!(a.mem.ram == b.mem.ram, "memory ({what}, round {round})");
    }
}

#[test]
fn recompiled_vfp_matches_interpreter() {
    if !JIT_SUPPORTED {
        return;
    }
    let mut r = Rng(0x5EED_F00D_1234_ABCD);
    for case in 0..6000 {
        let n = 4 + (r.u32() % 48) as usize;
        let mut prog = Vec::new();
        if r.u32() & 1 == 0 {
            set_fpscr(&mut r, &mut prog);
        }
        while prog.len() < n {
            inst(&mut r, &mut prog);
        }
        prog.push(END);
        run_case(&mut r, &prog, 3, &format!("case {case}"));
    }
}

/// Every arithmetic opcode on every pair of operand classes, in every
/// FPSCR configuration that matters (rounding modes, FZ, DN, IXC clear),
/// through the same compiled block.
#[test]
fn recompiled_vfp_arithmetic_on_special_operands() {
    if !JIT_SUPPORTED {
        return;
    }
    let mut r = Rng(0x0DD5_EED5_CAFE_F00D);
    let mut prog = Vec::new();
    for dbl in [false, true] {
        let k = if dbl { 16 } else { 32 };
        for opc in 0..9 {
            prog.push(cdp(14, opc, dbl, r.u32() % k, r.u32() % k, r.u32() % k));
        }
        for kind in 0..4 {
            prog.push(ext(
                14,
                dbl,
                kind >> 1,
                kind & 1,
                dbl,
                r.u32() % k,
                dbl,
                r.u32() % k,
            ));
        }
        prog.push(ext(14, dbl, 4, 1, dbl, r.u32() % k, dbl, r.u32() % k));
        prog.push(0xEEF1_FA10);
        prog.push(ext(14, dbl, 7, 1, !dbl, r.u32() % 16, dbl, r.u32() % k));
        prog.push(ext(14, dbl, 8, 1, dbl, r.u32() % k, false, r.u32() % 32));
        prog.push(ext(14, dbl, 8, 0, dbl, r.u32() % k, false, r.u32() % 32));
        for opc2 in [12, 13] {
            for nb in [0, 1] {
                prog.push(ext(
                    14,
                    dbl,
                    opc2,
                    nb,
                    false,
                    r.u32() % 32,
                    dbl,
                    r.u32() % k,
                ));
            }
        }
    }
    prog.push(END);
    run_case(&mut r, &prog, 20_000, "special operands");
}

/// Exact values just below the smallest normal number that round up to
/// it are underflows (tininess is detected before rounding: UFC, and FZ
/// flushes them to zero) although the host's result is the smallest
/// normal. The compiled code must leave them to the interpreter.
#[test]
fn recompiled_vfp_underflow_rounding_up_to_the_smallest_normal() {
    if !JIT_SUPPORTED {
        return;
    }
    // s0 = s2 * s3, s1 = s2 / s4, s5 += s2 * s3; d3 = d4 * d5,
    // d6 = d4 / d7, d8 += d4 * d5.
    let prog = [
        cdp(14, 4, false, 0, 2, 3),
        cdp(14, 8, false, 1, 2, 4),
        cdp(14, 0, false, 5, 2, 3),
        cdp(14, 4, true, 3, 4, 5),
        cdp(14, 8, true, 6, 4, 7),
        cdp(14, 0, true, 8, 4, 5),
        END,
    ];
    let image: Vec<u8> = (0..CODE as usize)
        .map(|_| 0)
        .chain(prog.iter().flat_map(|w| w.to_le_bytes()))
        .collect();
    let mut a = Side::new(&image, &[], false, true);
    let mut b = Side::new(&image, &[], true, true);
    let singles = [
        (0x0080_0000, 0x3F7F_FFFF, 0x3F80_0001),
        (0x0080_0001, 0x3F7F_FFFF, 0x3F80_0002),
        (0x8080_0000, 0x3F7F_FFFF, 0x3F80_0003),
    ];
    let doubles = [
        (
            0x0010_0000_0000_0000u64,
            0x3FEF_FFFF_FFFF_FFFFu64,
            0x3FF0_0000_0000_0001u64,
        ),
        (
            0x0010_0000_0000_0001,
            0x3FEF_FFFF_FFFF_FFFF,
            0x3FF0_0000_0000_0002,
        ),
        (
            0x8010_0000_0000_0000,
            0x3FEF_FFFF_FFFF_FFFF,
            0x3FF0_0000_0000_0003,
        ),
    ];
    for (k, (&(x, y, q), &(xd, yd, qd))) in singles.iter().zip(doubles.iter()).enumerate() {
        for rm in 0..4 {
            for fzdn in 0..4 {
                let mut s = [0u32; 32];
                (s[2], s[3], s[4]) = (x, y, q);
                for (i, v) in [(4, xd), (5, yd), (7, qd)] {
                    s[2 * i] = v as u32;
                    s[2 * i + 1] = (v >> 32) as u32;
                }
                let f = rm << 22 | fzdn << 24 | IXC;
                let regs = [0u32; 16];
                a.start(&regs, &s, f, 0);
                b.start(&regs, &s, f, 0);
                let ra = a.cpu.run(&mut a.mem, 100);
                let rb = b.cpu.run(&mut b.mem, 100);
                let w = format!("pair {k}, rmode {rm}, fz/dn {fzdn}");
                assert_eq!(ra, rb, "{w}");
                same(&a, &b, &w);
                assert_ne!(a.cpu.fpscr() & UFC, 0, "{w}: an underflow");
            }
        }
    }
}
