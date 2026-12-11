//! Randomized consistency against this repository's ARM7TDMI core on
//! the ARMv4T subset whose semantics ARMv6 keeps unchanged: data
//! processing, multiplies, single / halfword / block transfers, SWP,
//! conditional execution, short forward branches, and the Thumb formats.
//! The ARM11 runs with CP15 U = 0 (legacy alignment), where misaligned
//! words rotate exactly as on ARMv4. Both cores step one instruction at
//! a time; registers, flags and state are compared after every step and
//! memory at the end.

use aruan_arm7 as v4;
use aruannex_arm11 as v6;

const SIZE: usize = 1 << 20;
const CODE: u32 = 0x1000;
const DATA: u32 = 0x40000;
const SPAN: usize = 0x10000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn chance(&mut self, pct: u32) -> bool {
        self.below(100) < pct
    }
}

struct M7(Vec<u8>);
struct M11(Vec<u8>);

fn get(m: &[u8], a: u32, n: usize) -> u32 {
    (0..n).fold(0, |v, i| v | (m[(a as usize + i) % SIZE] as u32) << (8 * i))
}

fn put(m: &mut [u8], a: u32, v: u32, n: usize) {
    for i in 0..n {
        m[(a as usize + i) % SIZE] = (v >> (8 * i)) as u8;
    }
}

impl v4::Bus for M7 {
    fn read8(&mut self, a: u32, _: bool) -> u8 {
        get(&self.0, a, 1) as u8
    }
    fn read16(&mut self, a: u32, _: bool) -> u16 {
        get(&self.0, a & !1, 2) as u16
    }
    fn read32(&mut self, a: u32, _: bool) -> u32 {
        get(&self.0, a & !3, 4)
    }
    fn write8(&mut self, a: u32, v: u8, _: bool) {
        put(&mut self.0, a, v as u32, 1)
    }
    fn write16(&mut self, a: u32, v: u16, _: bool) {
        put(&mut self.0, a & !1, v as u32, 2)
    }
    fn write32(&mut self, a: u32, v: u32, _: bool) {
        put(&mut self.0, a & !3, v, 4)
    }
    fn fetch16(&mut self, a: u32, _: bool) -> u16 {
        get(&self.0, a, 2) as u16
    }
    fn fetch32(&mut self, a: u32, _: bool) -> u32 {
        get(&self.0, a, 4)
    }
    fn idle(&mut self, _: u32) {}
    fn irq(&self) -> bool {
        false
    }
}

impl v6::Bus for M11 {
    fn read8(&mut self, _: usize, a: u32) -> Result<u8, v6::Fault> {
        Ok(get(&self.0, a, 1) as u8)
    }
    fn read16(&mut self, _: usize, a: u32) -> Result<u16, v6::Fault> {
        Ok(get(&self.0, a, 2) as u16)
    }
    fn read32(&mut self, _: usize, a: u32) -> Result<u32, v6::Fault> {
        Ok(get(&self.0, a, 4))
    }
    fn write8(&mut self, _: usize, a: u32, v: u8) -> Result<(), v6::Fault> {
        put(&mut self.0, a, v as u32, 1);
        Ok(())
    }
    fn write16(&mut self, _: usize, a: u32, v: u16) -> Result<(), v6::Fault> {
        put(&mut self.0, a, v as u32, 2);
        Ok(())
    }
    fn write32(&mut self, _: usize, a: u32, v: u32) -> Result<(), v6::Fault> {
        put(&mut self.0, a, v, 4);
        Ok(())
    }
}

fn interesting(r: &mut Rng) -> u32 {
    match r.below(8) {
        0 => 0,
        1 => 0x8000_0000,
        2 => 0xFFFF_FFFF,
        3 => 0x7FFF_FFFF,
        4 => r.below(64),
        _ => r.next(),
    }
}

/// Base register value inside the data window (any alignment).
fn base(r: &mut Rng) -> u32 {
    DATA + 0x6000 + r.below(0x4000)
}

// ---- ARM generator ----

fn arm_dp(r: &mut Rng) -> u32 {
    let opc = r.below(16);
    let s = if (8..=11).contains(&opc) {
        1
    } else {
        r.below(2)
    };
    let rd = r.below(8);
    let rn = r.below(15);
    let op2 = match r.below(3) {
        0 => 1 << 25 | r.below(16) << 8 | r.below(256),
        1 => r.below(32) << 7 | r.below(4) << 5 | r.below(16),
        _ => r.below(15) << 8 | r.below(4) << 5 | 1 << 4 | r.below(15),
    };
    let rn = if op2 & 0x0200_0010 == 0x10 {
        rn % 15
    } else {
        rn
    };
    opc << 21 | s << 20 | rn << 16 | rd << 12 | op2
}

fn distinct(r: &mut Rng, n: usize, below: u32) -> Vec<u32> {
    let mut v = Vec::new();
    while v.len() < n {
        let x = r.below(below);
        if !v.contains(&x) {
            v.push(x);
        }
    }
    v
}

fn arm_instr(r: &mut Rng) -> u32 {
    let body = match r.below(20) {
        0..=7 => arm_dp(r),
        8 => {
            let v = distinct(r, 4, 8);
            r.below(2) << 21 | r.below(2) << 20 | v[0] << 16 | v[1] << 12 | v[2] << 8 | 0x90 | v[3]
        }
        9 => {
            let v = distinct(r, 4, 8);
            0x0080_0090
                | r.below(4) << 21
                | r.below(2) << 20
                | v[0] << 16
                | v[1] << 12
                | v[2] << 8
                | v[3]
        }
        10..=12 => {
            // LDR / STR (B) immediate, base r8..r12
            let rn = 8 + r.below(5);
            0x0400_0000
                | r.below(2) << 24
                | r.below(2) << 23
                | r.below(2) << 22
                | r.below(2) << 21
                | r.below(2) << 20
                | rn << 16
                | r.below(8) << 12
                | r.below(64)
        }
        13..=14 => {
            // LDRH / STRH / LDRSB / LDRSH immediate
            let rn = 8 + r.below(5);
            let load = r.below(2);
            let sh = if load == 1 { 1 + r.below(3) } else { 1 };
            let off = r.below(64);
            0x0040_0090
                | r.below(2) << 24
                | r.below(2) << 23
                | r.below(2) << 21
                | load << 20
                | rn << 16
                | r.below(8) << 12
                | (off >> 4) << 8
                | sh << 5
                | (off & 15)
        }
        15..=16 => {
            // LDM / STM, base r8..r12, registers r0..r7
            let rn = 8 + r.below(5);
            let list = 1 + r.below(255);
            0x0800_0000 | r.below(4) << 23 | r.below(2) << 21 | r.below(2) << 20 | rn << 16 | list
        }
        17 => {
            let rn = 8 + r.below(5);
            0x0100_0090 | r.below(2) << 22 | rn << 16 | r.below(8) << 12 | r.below(8)
        }
        18 => 0x0A00_0000, // B +0: skips the next instruction
        _ => arm_dp(r),
    };
    let cond = if r.chance(25) { r.below(15) } else { 14 };
    cond << 28 | body
}

// ---- Thumb generator (r0..r5 data, r6 / r7 / sp addresses) ----

fn thumb_instr(r: &mut Rng) -> u16 {
    let d = r.below(6);
    let lo = |r: &mut Rng| r.below(8);
    let base = |r: &mut Rng| 6 + r.below(2);
    let h = match r.below(22) {
        0..=2 => r.below(3) << 11 | r.below(32) << 6 | lo(r) << 3 | d,
        3..=4 => 0x1800 | r.below(4) << 9 | lo(r) << 6 | lo(r) << 3 | d,
        5..=7 => {
            let op = r.below(4);
            let reg = if op == 1 { lo(r) } else { d };
            0x2000 | op << 11 | reg << 8 | r.below(256)
        }
        8..=11 => 0x4000 | r.below(16) << 6 | lo(r) << 3 | d,
        12 => {
            // ADD / CMP / MOV with high registers r8..r12 (no PC / SP).
            let op = r.below(3);
            let hd = if r.chance(50) { 8 + r.below(5) } else { d };
            let hm = if r.chance(50) { 8 + r.below(5) } else { lo(r) };
            0x4400 | op << 8 | (hd & 8) << 4 | hm << 3 | (hd & 7)
        }
        13 => 0x4800 | d << 8 | r.below(256),
        14..=15 => {
            let (opc, sh) = match r.below(6) {
                0 => (0x6000, 2),
                1 => (0x6800, 2),
                2 => (0x7000, 0),
                3 => (0x7800, 0),
                4 => (0x8000, 1),
                _ => (0x8800, 1),
            };
            let _ = sh;
            opc | r.below(32) << 6 | base(r) << 3 | d
        }
        16 => 0x9000 | r.below(2) << 11 | d << 8 | r.below(256),
        17 => 0xA000 | r.below(2) << 11 | d << 8 | r.below(256),
        18 => {
            let list = 1 + r.below(63);
            if r.chance(50) {
                0xB400 | list
            } else {
                0xBC00 | list
            }
        }
        19 => {
            let list = 1 + r.below(63);
            0xC000 | r.below(2) << 11 | base(r) << 8 | list
        }
        20 => 0xD000 | r.below(14) << 8, // B<cond> +0: skips one
        _ => 0x4000 | r.below(16) << 6 | lo(r) << 3 | d,
    };
    h as u16
}

fn run_case(seed: u64, thumb: bool) {
    let mut r = Rng(seed);
    let mut mem = vec![0u8; SIZE];
    for i in 0..SPAN {
        mem[DATA as usize + i] = r.next() as u8;
    }
    const LEN: u32 = 48;
    if thumb {
        for i in 0..LEN {
            put(&mut mem, CODE + 2 * i, thumb_instr(&mut r) as u32, 2);
        }
    } else {
        for i in 0..LEN {
            put(&mut mem, CODE + 4 * i, arm_instr(&mut r), 4);
        }
    }
    let mut regs = [0u32; 16];
    for (i, x) in regs.iter_mut().enumerate().take(15) {
        *x = if thumb {
            match i {
                6 | 7 | 13 => base(&mut r) & !3,
                _ => interesting(&mut r),
            }
        } else if (8..=12).contains(&i) {
            base(&mut r)
        } else if i == 13 {
            base(&mut r) & !3
        } else {
            interesting(&mut r)
        };
    }
    let cpsr = (r.next() & 0xF000_0000) | 0x1F | if thumb { 0x20 } else { 0 };

    let mut a = v4::Arm7::new();
    let mut b = v6::Arm11::new(0);
    b.set_control(0);
    a.set_cpsr(cpsr);
    b.set_cpsr(cpsr);
    for (i, &v) in regs.iter().enumerate().take(15) {
        a.set_reg(i, v);
        b.set_reg(i, v);
    }
    a.set_reg(15, CODE);
    b.set_reg(15, CODE);
    let mut ma = M7(mem.clone());
    let mut mb = M11(mem);
    let end = CODE + LEN * if thumb { 2 } else { 4 };
    let mut steps = 0;
    while a.pc() < end && steps < 200 {
        let at = a.pc();
        let op = if thumb {
            get(&ma.0, at, 2)
        } else {
            get(&ma.0, at, 4)
        };
        a.step(&mut ma);
        let run = b.run(&mut mb, 1);
        assert_eq!(
            run.exit,
            v6::Exit::Budget,
            "seed {seed:#x} pc {at:#x} op {op:#010x}"
        );
        for i in 0..16 {
            assert_eq!(
                b.reg(i),
                a.reg(i),
                "seed {seed:#x} thumb {thumb} pc {at:#x} op {op:#010x}: r{i}"
            );
        }
        assert_eq!(
            b.cpsr() & 0xF000_003F,
            a.cpsr() & 0xF000_003F,
            "seed {seed:#x} pc {at:#x} op {op:#010x}: cpsr"
        );
        steps += 1;
    }
    assert!(ma.0 == mb.0, "seed {seed:#x}: memory differs");
}

#[test]
fn arm_subset_matches_arm7tdmi() {
    for seed in 1..=3000u64 {
        run_case(seed * 0x9E37_79B9_7F4A_7C15, false);
    }
}

#[test]
fn thumb_subset_matches_arm7tdmi() {
    for seed in 1..=3000u64 {
        run_case(seed * 0xC2B2_AE3D_27D4_EB4F, true);
    }
}
