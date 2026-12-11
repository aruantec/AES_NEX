//! The recompiler against the interpreter: random ARM and Thumb
//! programs (data processing in every shape, multiplies, loads / stores
//! of every size with and without writeback, aligned and not, block
//! transfers, conditional forward branches, calls and returns through
//! BX / BL, stores into the code page) run on two cores with the same
//! fast-memory setup, one interpreting and one compiled, in random
//! budget slices. Registers, flags, `executed` and the exit are compared
//! after every slice, memory at the end.

use super::*;
use std::sync::Arc;

const DATA_MID: u32 = 0x40000;
const STACK: u32 = 0x60000;
/// Inside the code page, behind any program: stores here are code-page
/// stores (the slow path) without changing what runs.
const CODE_SCRATCH: u32 = CODE + 0xC00;

struct Side {
    cpu: Arm11,
    mem: Mem,
    _fm: Arc<FastMem>,
}

impl Side {
    fn new(image: &[u8], thumb: bool, regs: &[u32; 16], flags: u32, jit: bool, fast: bool) -> Side {
        let mut mem = Mem::new();
        mem.ram[..image.len()].copy_from_slice(image);
        let mut cpu = Arm11::new(0);
        cpu.set_jit(jit);
        cpu.set_cpsr(mode::SYSTEM | if thumb { T_BIT } else { 0 } | flags << 28);
        for (i, &v) in regs.iter().enumerate().take(15) {
            cpu.set_reg(i, v);
        }
        cpu.set_pc(CODE);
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
}

fn cond(r: &mut Rng) -> u32 {
    if r.u32() % 3 == 0 { r.u32() % 14 } else { 14 }
}

/// A random ARM instruction at word index `i` of a program of `n` words.
fn arm_inst(r: &mut Rng, i: usize, n: usize) -> u32 {
    let c = cond(r) << 28;
    let lo = |r: &mut Rng| r.u32() % 9; // r0..r8 as data registers
    match r.u32() % 16 {
        0..=4 => {
            // Data processing, any shape; Rd never r11-r15.
            let opc = r.u32() % 16;
            let s = r.u32() & 1;
            let rd = lo(r);
            let rn = if r.u32() % 8 == 0 { 15 } else { r.u32() % 15 };
            let shape = r.u32() % 3;
            let base = c | opc << 21 | s << 20 | rn << 16 | rd << 12;
            match shape {
                0 => base | 1 << 25 | (r.u32() % 16) << 8 | (r.u32() & 0xFF),
                1 => {
                    let rm = if r.u32() % 8 == 0 { 15 } else { r.u32() % 15 };
                    base | (r.u32() % 32) << 7 | (r.u32() % 4) << 5 | rm
                }
                _ => {
                    let rm = if r.u32() % 8 == 0 { 15 } else { r.u32() % 15 };
                    base | lo(r) << 8 | (r.u32() % 4) << 5 | 1 << 4 | rm
                }
            }
        }
        5 => {
            // MUL / MLA / long multiplies.
            let (rd, rn, rs, rm) = (lo(r), lo(r), lo(r), lo(r));
            if r.u32() & 1 == 0 {
                c | (r.u32() & 3) << 20 | rd << 16 | rn << 12 | rs << 8 | 0x90 | rm
            } else {
                let hi = lo(r);
                let lo_ = if rn == hi { (hi + 1) % 9 } else { rn };
                c | 0x0080_0090 | (r.u32() & 7) << 20 | hi << 16 | lo_ << 12 | rs << 8 | rm
            }
        }
        6..=9 => {
            // LDR / STR / LDRB / STRB, immediate or register offset; base
            // r11 / r12 (data) or r10 = scratch in the code page.
            let load = r.u32() & 1;
            let byte = r.u32() & 1;
            let p = (r.u32() % 4 != 0) as u32;
            let u = r.u32() & 1;
            let w = (r.u32() % 4 == 0) as u32;
            let rn = [11, 12, 12, 9][(r.u32() % 4) as usize];
            let rd = lo(r);
            let base = c
                | 1 << 26
                | p << 24
                | u << 23
                | byte << 22
                | w << 21
                | load << 20
                | rn << 16
                | rd << 12;
            if r.u32() & 1 == 0 {
                base | (r.u32() % 64)
            } else {
                base | 1 << 25 | (r.u32() % 4) << 7 | (r.u32() % 4) << 5 | lo(r)
            }
        }
        10 | 11 => {
            // Halfword and signed loads / stores.
            let load = r.u32() & 1;
            let sh = if load == 1 { 1 + r.u32() % 3 } else { 1 };
            let p = (r.u32() % 4 != 0) as u32;
            let u = r.u32() & 1;
            let w = (r.u32() % 4 == 0) as u32;
            let rn = [11, 12, 9][(r.u32() % 3) as usize];
            let rd = lo(r);
            let base =
                c | p << 24 | u << 23 | w << 21 | load << 20 | rn << 16 | rd << 12 | 0x90 | sh << 5;
            if r.u32() & 1 == 0 {
                let off = r.u32() % 32;
                base | 1 << 22 | (off >> 4) << 8 | (off & 15)
            } else {
                base | lo(r)
            }
        }
        12 => {
            // LDM / STM on the stack or the data pointer.
            let load = r.u32() & 1;
            let pu = r.u32() % 4;
            let rn = if r.u32() & 1 == 0 { 13 } else { 12 };
            let w = (rn == 13 || r.u32() & 1 == 0) as u32;
            let mut list = r.u32() & 0x07FF;
            if list == 0 {
                list = 1;
            }
            c | 0x0800_0000 | pu << 23 | w << 21 | load << 20 | rn << 16 | list
        }
        13 if i + 2 < n => {
            // Forward branch.
            let k = 1 + r.u32() % ((n - i - 2) as u32).min(6);
            c | 0x0A00_0000 | (k - 1)
        }
        14 if i + 4 < n => {
            // Call a short leaf that returns with BX LR: BL +2;
            // B +2 (skip it); leaf: ADD r0, r0, #1; BX LR. Emitted as one
            // word here; the program builder expands `0xFFFF_FFFF`.
            0xFFFF_FFFF
        }
        15 if r.u32() & 1 == 0 => {
            // VFP: VLDR / VSTR, VLDM / VSTM on the stack, VADD / VMUL.
            let d = r.u32() & 1;
            let vd = r.u32() % 16;
            let sz = r.u32() & 1;
            match r.u32() % 4 {
                0 | 1 => {
                    let rn = [11, 12, 9][(r.u32() % 3) as usize];
                    c | 0x0D00_0A00
                        | (r.u32() & 1) << 23
                        | (d & !sz) << 22
                        | (r.u32() & 1) << 20
                        | rn << 16
                        | vd << 12
                        | sz << 8
                        | (r.u32() % 16)
                }
                2 => {
                    let count = 1 + r.u32() % 6;
                    let vd = vd.min(16 - count);
                    let imm = if sz == 1 { 2 * count } else { count };
                    let mode = if r.u32() & 1 == 0 {
                        0x0CA0_0A00
                    } else {
                        0x0D20_0A00
                    };
                    c | mode | (r.u32() & 1) << 20 | 13 << 16 | vd << 12 | sz << 8 | imm
                }
                _ => {
                    let opc = if r.u32() & 1 == 0 {
                        0x0E30_0A00
                    } else {
                        0x0E20_0A00
                    };
                    c | opc | (r.u32() % 16) << 16 | vd << 12 | sz << 8 | (r.u32() % 16)
                }
            }
        }
        _ => {
            // CLZ / extend / rev (interpreter handlers in compiled code).
            match r.u32() % 3 {
                0 => c | 0x016F_0F10 | lo(r) << 12 | lo(r),
                1 => c | 0x06EF_0070 | lo(r) << 12 | lo(r),
                _ => c | 0x06BF_0F30 | lo(r) << 12 | lo(r),
            }
        }
    }
}

fn arm_program(r: &mut Rng, n: usize) -> Vec<u32> {
    let mut v = Vec::new();
    while v.len() < n {
        let w = arm_inst(r, v.len(), n);
        if w == 0xFFFF_FFFF {
            // BL leaf / B over / leaf: ADD r0, #1 ; BX LR
            v.extend_from_slice(&[0xEB00_0000, 0xEA00_0001, 0xE280_0001, 0xE12F_FF1E]);
        } else {
            v.push(w);
        }
    }
    v.push(END);
    v
}

/// A random Thumb instruction (16-bit formats).
fn thumb_inst(r: &mut Rng, i: usize, n: usize) -> u16 {
    let l = |r: &mut Rng| (r.u32() % 8) as u16;
    let h = match r.u32() % 14 {
        0 => (r.u32() % 3) << 11 | (r.u32() % 32) << 6 | (l(r) as u32) << 3 | l(r) as u32,
        1 => 0x1800 | (r.u32() % 4) << 9 | (l(r) as u32) << 6 | (l(r) as u32) << 3 | l(r) as u32,
        2 => 0x2000 | (r.u32() % 4) << 11 | (l(r) as u32) << 8 | (r.u32() & 0xFF),
        3 | 4 => 0x4000 | (r.u32() % 16) << 6 | (l(r) as u32) << 3 | l(r) as u32,
        5 => {
            // ADD / CMP / MOV with high registers (never r13-r15 as Rd).
            let op = r.u32() % 3;
            let d = l(r) as u32;
            let m = r.u32() % 13;
            0x4400 | op << 8 | (m >> 3) << 6 | (m & 7) << 3 | d
        }
        6 | 7 => {
            // Register-offset loads / stores, base r6 or r7 (data).
            let base = 6 + r.u32() % 2;
            0x5000 | (r.u32() % 8) << 9 | (l(r) as u32) << 6 | base << 3 | l(r) as u32
        }
        8 => {
            // Immediate-offset word / byte / halfword, base r6 / r7.
            let base = 6 + r.u32() % 2;
            let f = [0x6000, 0x6800, 0x7000, 0x7800, 0x8000, 0x8800][(r.u32() % 6) as usize];
            f | (r.u32() % 32) << 6 | base << 3 | l(r) as u32
        }
        9 => 0x9000 | (r.u32() % 2) << 11 | (l(r) as u32) << 8 | (r.u32() % 64),
        10 => {
            // PUSH / POP of low registers (balanced enough over a run).
            let list = (r.u32() & 0x3F) as u16 | 1;
            if r.u32() & 1 == 0 {
                0xB400 | list as u32
            } else {
                0xBC00 | list as u32
            }
        }
        11 if i + 2 < n => {
            let k = r.u32() % ((n - i - 2) as u32).min(6);
            0xD000 | (r.u32() % 14) << 8 | k
        }
        12 => 0xB000 | (r.u32() & 1) << 7 | (r.u32() % 8),
        _ => 0xBA00 | (r.u32() % 2) << 6 | (l(r) as u32) << 3 | l(r) as u32,
    };
    h as u16
}

fn thumb_program(r: &mut Rng, n: usize) -> Vec<u16> {
    let mut v: Vec<u16> = (0..n).map(|i| thumb_inst(r, i, n)).collect();
    // A call and return through BL / BX LR at the end: BL +2 halfwords
    // (to the leaf), B over it, leaf: ADDS r0, #1 ; BX LR.
    v.extend_from_slice(&[0xF000, 0xF801, 0xE001, 0x3001, 0x4770]);
    v.push(TEND);
    v
}

fn compare(a: &Side, b: &Side, what: &str) {
    assert_eq!(a.cpu.regs(), b.cpu.regs(), "registers ({what})");
    assert_eq!(a.cpu.cpsr(), b.cpu.cpsr(), "cpsr ({what})");
    for i in 0..32 {
        assert_eq!(a.cpu.vfp_s(i), b.cpu.vfp_s(i), "s{i} ({what})");
    }
    assert_eq!(a.cpu.fpscr(), b.cpu.fpscr(), "fpscr ({what})");
}

fn run_pair(image: &[u8], thumb: bool, end: u32, r: &mut Rng, what: &str, fast: bool) {
    let mut regs = [0u32; 16];
    for (i, v) in regs.iter_mut().enumerate() {
        *v = match i {
            9 => CODE_SCRATCH + (r.u32() % 64) * 4,
            6 | 7 if thumb => DATA_MID + (r.u32() % 256) * 4 + (r.u32() % 4),
            11 | 12 => DATA_MID + (r.u32() % 256) * 4 + (r.u32() % 4) * (r.u32() & 1),
            13 => STACK,
            // Returns from a leaf reached by a branch end the program.
            14 => end | thumb as u32,
            _ => r.u32(),
        };
    }
    let flags = r.u32() % 16;
    let mut a = Side::new(image, thumb, &regs, flags, false, fast);
    let mut b = Side::new(image, thumb, &regs, flags, true, fast);
    for i in 0..32 {
        let v = r.u32();
        a.cpu.set_vfp_s(i, v);
        b.cpu.set_vfp_s(i, v);
    }
    for s in [&mut a, &mut b] {
        for k in 0..0x4000u32 {
            let v = (k.wrapping_mul(0x9E37_79B9) >> 7) as u8;
            s.mem.ram[(DATA_MID - 0x2000 + k) as usize] = v;
        }
    }
    let mut total = 0;
    for slice in 0..10_000 {
        let budget = 1 + (r.u32() % 40) as u64;
        let ra = a.cpu.run(&mut a.mem, budget);
        let rb = b.cpu.run(&mut b.mem, budget);
        let w = format!("{what}, slice {slice}");
        assert_eq!(ra, rb, "run result ({w})");
        compare(&a, &b, &w);
        total += ra.executed;
        if ra.exit != Exit::Budget {
            break;
        }
        if total > 100_000 {
            // A program that loops (it may have rewritten itself): both
            // sides agreed all along.
            break;
        }
    }
    assert!(a.mem.ram == b.mem.ram, "memory ({what})");
}

#[test]
fn recompiler_matches_interpreter_arm() {
    if !JIT_SUPPORTED {
        return;
    }
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    for case in 0..3000 {
        let n = 4 + (r.u32() % 40) as usize;
        let prog = arm_program(&mut r, n);
        let image: Vec<u8> = (0..CODE as usize)
            .map(|_| 0)
            .chain(prog.iter().flat_map(|w| w.to_le_bytes()))
            .collect();
        let end = CODE + 4 * (prog.len() as u32 - 1);
        run_pair(
            &image,
            false,
            end,
            &mut r,
            &format!("arm case {case}"),
            case % 4 != 0,
        );
    }
}

#[test]
fn recompiler_matches_interpreter_thumb() {
    if !JIT_SUPPORTED {
        return;
    }
    let mut r = Rng(0x0F1E_2D3C_4B5A_6978);
    for case in 0..3000 {
        let n = 4 + (r.u32() % 40) as usize;
        let prog = thumb_program(&mut r, n);
        let image: Vec<u8> = (0..CODE as usize)
            .map(|_| 0)
            .chain(prog.iter().flat_map(|h| h.to_le_bytes()))
            .collect();
        let end = CODE + 2 * (prog.len() as u32 - 1);
        run_pair(
            &image,
            true,
            end,
            &mut r,
            &format!("thumb case {case}"),
            case % 4 != 0,
        );
    }
}

/// The same program run whole (large budgets: blocks chain into each
/// other) gives the same result, and compiled code is used.
#[test]
fn recompiler_chains_blocks() {
    if !JIT_SUPPORTED {
        return;
    }
    // A loop: r0 counts down from 1000, r1 accumulates through calls.
    let l = li(0, 1000);
    let prog = [
        l[0],
        l[1],
        l[2],
        l[3],
        mov(1, 0),
        0xEB00_0003,              // loop: BL leaf
        dpi(2, true, 0, 0, 1, 0), // SUBS r0, r0, #1
        0x1AFF_FFFC,              // BNE loop
        END,
        0,
        dpr(4, false, 1, 1, 0, 0, 1), // leaf: ADD r1, r1, r0, LSL #1
        0xE12F_FF1E,                  // BX LR
    ];
    let mut t = T::arm(&prog);
    t.cpu.set_jit(true);
    t.done();
    assert_eq!(t.r(1), (1..=1000u32).map(|v| v * 2).sum::<u32>());
    let st = t.cpu.jit_stats().unwrap();
    assert!(st.blocks >= 3, "{st:?}");
    assert!(st.entries < 100, "blocks were linked: {st:?}");
}

/// Code rewritten by a store between runs is recompiled (the store drops
/// the page's blocks and their links).
#[test]
fn recompiler_sees_self_modifying_code() {
    if !JIT_SUPPORTED {
        return;
    }
    // r0 = 1 (patched to r0 = 2 by the store), then the program returns.
    let mut t = T::arm(&[
        mov(0, 1),
        ldr(1, 15, 4),                                     // r1 = word 4
        ldst(false, false, true, false, false, 15, 1, 16), // word 0 = r1
        END,
        mov(0, 2),
    ]);
    t.cpu.set_jit(true);
    let fm = Arc::new(FastMem::new());
    // SAFETY: the RAM outlives the core within the test.
    unsafe {
        fm.map(0, SIZE as u32, t.mem.ram.as_mut_ptr(), true, true);
        t.cpu.set_fastmem(fm.clone());
    }
    t.done();
    assert_eq!(t.r(0), 1);
    t.cpu.set_pc(CODE);
    t.done();
    assert_eq!(t.r(0), 2, "the stored instruction runs");
}
