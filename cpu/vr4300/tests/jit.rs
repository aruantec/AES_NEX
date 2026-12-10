//! The recompiler against the interpreter: random instruction streams
//! (integer, multiply/divide, loads/stores incl. unaligned and
//! exceptions, branches and likely branches, COP1, Count/Random reads,
//! a time-stamping device register, timer interrupts) run both ways and
//! must leave identical CPU state, cycle counts, memory and device
//! state. Plus targeted cases: self-modifying code, DMA over compiled
//! code, TLB remaps, RDP-style guard windows and observed runs.

use aruannex_vr4300::{Bus, FastRam, JitExit, Vr4300, reg};

const RAM: usize = 8 << 20;
const DEV: u32 = 0x0400_0000;

struct Sys {
    ram: Vec<u8>,
    now: u64,
    stall: u32,
    dev_writes: Vec<(u64, u32)>,
    dev_reg: u32,
    written: Vec<(u32, u32)>,
    guard_r: (u32, u32),
    guard_w: (u32, u32),
    observe: bool,
    direct: bool,
}

impl Sys {
    fn new() -> Self {
        Sys {
            ram: vec![0; RAM],
            now: 0,
            stall: 0,
            dev_writes: Vec::new(),
            dev_reg: 0,
            written: Vec::new(),
            guard_r: (0, 0),
            guard_w: (0, 0),
            observe: false,
            direct: true,
        }
    }
    fn w32(&mut self, pa: u32, v: u32) {
        let a = pa as usize;
        self.ram[a..a + 4].copy_from_slice(&v.to_be_bytes());
    }
    fn r32(&self, pa: u32) -> u32 {
        let a = pa as usize & !3;
        u32::from_be_bytes(self.ram[a..a + 4].try_into().unwrap())
    }
    /// Another unit writes RAM (reported like DMA).
    fn dma(&mut self, pa: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let a = pa + 4 * i as u32;
            self.w32(a, w);
            self.written.push((a, 4));
        }
    }
}

impl Bus for Sys {
    fn fetch(&mut self, pa: u32) -> u32 {
        let pa = pa & 0x1FFF_FFFF;
        if (pa as usize) < RAM { self.r32(pa) } else { 0 }
    }
    fn read32(&mut self, pa: u32) -> u32 {
        let pa = pa & 0x1FFF_FFFF;
        if (pa as usize) < RAM {
            return self.r32(pa);
        }
        if pa & !0xF == DEV {
            self.stall += 22;
            return if pa & 4 == 0 {
                self.now as u32
            } else {
                self.dev_reg
            };
        }
        0
    }
    fn read64(&mut self, pa: u32) -> u64 {
        let pa = pa & 0x1FFF_FFF8;
        if (pa as usize) < RAM {
            return ((self.r32(pa) as u64) << 32) | self.r32(pa + 4) as u64;
        }
        ((self.read32(pa) as u64) << 32) | self.read32(pa + 4) as u64
    }
    fn write32(&mut self, pa: u32, v: u32, mask: u32) {
        let pa = pa & 0x1FFF_FFFC;
        if (pa as usize) < RAM {
            let old = self.r32(pa);
            self.w32(pa, (old & !mask) | (v & mask));
        } else if pa & !0xF == DEV {
            self.dev_reg = (self.dev_reg & !mask) | (v & mask);
            self.dev_writes.push((self.now, v & mask));
        }
    }
    fn write64(&mut self, pa: u32, v: u64, mask: u64) {
        let pa = pa & 0x1FFF_FFF8;
        if (mask >> 32) as u32 != 0 {
            self.write32(pa, (v >> 32) as u32, (mask >> 32) as u32);
        }
        if mask as u32 != 0 {
            self.write32(pa + 4, v as u32, mask as u32);
        }
    }
    fn fast_ram(&mut self) -> Option<FastRam> {
        self.direct.then(|| FastRam {
            base: self.ram.as_mut_ptr(),
            len: RAM as u32,
            read_guard: self.guard_r,
            write_guard: self.guard_w,
            addr_mask: 0x1FFF_FFFF,
            observe: self.observe,
        })
    }
    fn advance(&mut self, c: u64) {
        self.now += c;
    }
    fn take_stall(&mut self) -> u32 {
        std::mem::take(&mut self.stall)
    }
    fn take_written(&mut self, out: &mut Vec<(u32, u32)>) {
        out.append(&mut self.written);
    }
}

/// The interpreter as the system runs it: the bus sees the time of each
/// instruction's start, stalls are added after it.
fn run_interp(cpu: &mut Vr4300, bus: &mut Sys, budget: u64) {
    let end = cpu.cycles + budget;
    while cpu.cycles < end {
        bus.now = cpu.cycles;
        cpu.step(bus);
        let s = bus.take_stall();
        if s != 0 {
            cpu.stall(s);
        }
    }
    bus.now = cpu.cycles;
}

/// The recompiler in random-sized slices.
fn run_jit(cpu: &mut Vr4300, bus: &mut Sys, budget: u64, rng: &mut Rng, span: u64) -> u32 {
    let end = cpu.cycles + budget;
    let mut loops = 0;
    bus.now = cpu.cycles;
    while cpu.cycles < end {
        let slice = (1 + rng.below(3000)).min(end - cpu.cycles);
        if cpu.run_jit(bus, slice, span) == JitExit::Loop {
            loops += 1;
        }
        assert_eq!(bus.now, cpu.cycles, "bus time out of step");
    }
    loops
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u64) as usize]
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

const PROG_PA: u32 = 0x1000;
const PROG_VA: u64 = 0xFFFF_FFFF_8000_1000;
const DATA_VA: u64 = 0xFFFF_FFFF_8010_0000;
const HANDLER: u32 = 0x180;

/// Exception handler: timer interrupts move Compare on, everything else
/// skips the faulting instruction.
fn handler() -> Vec<u32> {
    let k0 = 26;
    let k1 = 27;
    vec![
        (0x10 << 26) | (k0 << 16) | (13 << 11), // mfc0 k0, Cause
        i(0x0C, k0, k0, 0x7C),                  // andi k0, k0, 0x7C
        i(0x05, k0, 0, 6),                      // bne k0, zero, +6
        0,
        (0x10 << 26) | (k1 << 16) | (9 << 11), // mfc0 k1, Count
        i(0x09, k1, k1, 700),                  // addiu k1, k1, 700
        (0x10 << 26) | (4 << 21) | (k1 << 16) | (11 << 11), // mtc0 k1, Compare
        (0x10 << 26) | (1 << 25) | 0x18,       // eret
        0,
        (0x10 << 26) | (k0 << 16) | (14 << 11), // mfc0 k0, EPC
        i(0x09, k0, k0, 4),                     // addiu k0, k0, 4
        (0x10 << 26) | (4 << 21) | (k0 << 16) | (14 << 11), // mtc0 k0, EPC
        (0x10 << 26) | (1 << 25) | 0x18,        // eret
    ]
}

/// Registers the generator may write (not k0/k1, gp, the device base).
const FREE: &[u32] = &[
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 20, 21, 22, 24, 30, 31,
];
const ANY: &[u32] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 20, 21, 22, 24, 30, 31,
];

fn random_program(rng: &mut Rng, len: usize) -> Vec<u32> {
    let mut p = Vec::with_capacity(len + 8);
    while p.len() < len {
        let d = rng.pick(FREE);
        let s = rng.pick(ANY);
        let t = rng.pick(ANY);
        let sa = rng.below(32) as u32;
        let imm = rng.next() as u16;
        let here = p.len() as i64;
        let k = rng.below(100);
        let w = match k {
            0..=19 => {
                let f = rng.pick(&[
                    0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E,
                    0x2F, 0x04, 0x06, 0x07, 0x14, 0x16, 0x17,
                ]);
                r(f, s, t, d, 0)
            }
            20..=27 => r(
                rng.pick(&[0x00, 0x02, 0x03, 0x38, 0x3A, 0x3B, 0x3C, 0x3E, 0x3F]),
                0,
                t,
                d,
                sa,
            ),
            28..=31 => {
                let f = rng.pick(&[
                    0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x10, 0x12, 0x11, 0x13,
                ]);
                match f {
                    0x10 | 0x12 => r(f, 0, 0, d, 0),
                    0x11 | 0x13 => r(f, s, 0, 0, 0),
                    _ => r(f, s, t, 0, 0),
                }
            }
            32..=43 => i(
                rng.pick(&[0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x18, 0x19]),
                s,
                d,
                imm,
            ),
            44..=59 => {
                // Loads/stores around gp; mostly aligned.
                let op = rng.pick(&[
                    0x20, 0x21, 0x23, 0x24, 0x25, 0x27, 0x37, 0x22, 0x26, 0x1A, 0x1B, 0x30, 0x28,
                    0x29, 0x2B, 0x3F, 0x2A, 0x2E, 0x2C, 0x2D, 0x38, 0x31, 0x35, 0x39, 0x3D,
                ]);
                let mut off = (rng.below(0x400) as u16) * 8;
                if rng.below(10) == 0 {
                    off += rng.below(8) as u16;
                } else {
                    off += rng.pick(&[0, 4]) as u16;
                }
                let rt = if matches!(
                    op,
                    0x28 | 0x29
                        | 0x2B
                        | 0x3F
                        | 0x2A
                        | 0x2E
                        | 0x2C
                        | 0x2D
                        | 0x31
                        | 0x35
                        | 0x39
                        | 0x3D
                ) {
                    rng.pick(ANY)
                } else {
                    d
                };
                let rt = if matches!(op, 0x31 | 0x35 | 0x39 | 0x3D) {
                    rng.below(32) as u32
                } else {
                    rt
                };
                i(op, 28, rt, off)
            }
            60..=62 => {
                // The device: time stamp / register.
                if rng.below(2) == 0 {
                    i(0x23, 25, d, 0)
                } else {
                    i(0x2B, 25, t, 4)
                }
            }
            63..=74 => {
                // Branches within the program.
                let off = (rng.below(40) as i64 - 12).max(-here) as i16 as u16;
                let op = rng.below(14);
                match op {
                    0..=7 => i(
                        rng.pick(&[0x04, 0x05, 0x06, 0x07, 0x14, 0x15, 0x16, 0x17]),
                        s,
                        t,
                        off,
                    ),
                    8..=11 => {
                        let rt = rng.pick(&[0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13]);
                        i(1, s, rt, off)
                    }
                    12 => {
                        let target =
                            PROG_VA as u32 + 4 * ((here + off as i16 as i64).max(0) as u32);
                        ((2 + rng.below(2) as u32) << 26) | ((target >> 2) & 0x03FF_FFFF)
                    }
                    _ => (0x11 << 26) | (8 << 21) | ((rng.below(4) as u32) << 16) | off as u32,
                }
            }
            75..=86 => {
                // COP1 arithmetic and moves.
                let fmt = rng.pick(&[16, 17, 16, 17, 20, 21]);
                let (ft, fs, fd) = (
                    rng.below(32) as u32,
                    rng.below(32) as u32,
                    rng.below(32) as u32,
                );
                match rng.below(8) {
                    0..=3 => {
                        let f = rng.pick(&[
                            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0xA, 0xC, 0xD, 0xE, 0xF, 0x20, 0x21,
                            0x24, 0x25, 0x30, 0x32, 0x34, 0x3C, 0x3E,
                        ]);
                        fop(fmt, f, ft, fs, fd)
                    }
                    4 => {
                        (0x11 << 26)
                            | (rng.pick(&[0u32, 1, 4, 5]) << 21)
                            | (rng.pick(ANY) << 16)
                            | (fs << 11)
                    }
                    5 => (0x11 << 26) | (2 << 21) | (d << 16) | (31 << 11),
                    6 => (0x11 << 26) | (rng.pick(&[0u32, 1]) << 21) | (d << 16) | (fs << 11),
                    _ => (0x11 << 26) | (4 << 21) | (t << 16) | (fs << 11),
                }
            }
            87..=89 => {
                // Count / Random reads.
                (0x10 << 26) | (d << 16) | (rng.pick(&[9u32, 1, 12, 13]) << 11)
            }
            90 => {
                // CTC1: a rounding mode (and sometimes flags/enables).
                let v = rng.below(4) as u32
                    | if rng.below(4) == 0 {
                        (rng.next() as u32) & 0x0003_FFFC
                    } else {
                        0
                    };
                p.push(i(0x0D, 0, 1, v as u16));
                p.push(i(0x0F, 0, 24, (v >> 16) as u16));
                p.push(r(0x25, 1, 24, 1, 0));
                (0x11 << 26) | (6 << 21) | (1 << 16) | (31 << 11)
            }
            91 => r(
                rng.pick(&[0x30, 0x31, 0x32, 0x33, 0x34, 0x36, 0x0F, 0x0C, 0x0D]),
                s,
                t,
                0,
                0,
            ),
            92 => {
                // jr / jalr to a program address.
                let target = PROG_VA as u32 + 4 * rng.below(len as u64) as u32;
                p.push(i(0x0F, 0, 24, (target >> 16) as u16));
                p.push(i(0x0D, 24, 24, target as u16));
                if rng.below(2) == 0 {
                    r(0x08, 24, 0, 0, 0)
                } else {
                    r(0x09, 24, 0, rng.pick(FREE), 0)
                }
            }
            93 => i(0x2F, 28, rng.below(32) as u32, imm & 0x7FF8),
            _ => 0,
        };
        p.push(w);
    }
    // Loop back to the start forever.
    let back = -(p.len() as i64) - 1;
    p.push(i(0x04, 0, 0, back as i16 as u16));
    p.push(0);
    p
}

fn setup(rng: &mut Rng, prog: &[u32], fr: bool, timer: bool) -> (Vr4300, Sys) {
    let mut bus = Sys::new();
    for (k, &w) in handler().iter().enumerate() {
        bus.w32(HANDLER + 4 * k as u32, w);
    }
    for (k, &w) in prog.iter().enumerate() {
        bus.w32(PROG_PA + 4 * k as u32, w);
    }
    for a in (0x10_0000..0x10_4000u32).step_by(4) {
        let v = rng.next() as u32;
        bus.w32(a, v);
    }
    let mut cpu = Vr4300::new();
    let mut st = 0x3000_0000 | if fr { 0x0400_0000 } else { 0 };
    if timer {
        st |= 0x8001; // IM7, IE
    }
    cpu.cop0_write(reg::STATUS, st);
    cpu.cop0_write(reg::COMPARE, 300 + rng.below(2000));
    for g in 1..32 {
        let v = rng.next();
        cpu.gpr[g] = match rng.below(3) {
            0 => v as u32 as i32 as i64 as u64,
            1 => v & 0xFF,
            _ => v,
        };
    }
    for f in 0..32 {
        cpu.fpr[f] = match rng.below(3) {
            0 => (rng.below(2000) as f64 / 7.0 - 100.0).to_bits(),
            1 => ((rng.below(2000) as f32 / 3.0 - 300.0).to_bits()) as u64,
            _ => rng.next(),
        };
    }
    cpu.gpr[28] = DATA_VA;
    cpu.gpr[25] = 0xFFFF_FFFF_A400_0000;
    cpu.pc = PROG_VA;
    cpu.next_pc = PROG_VA + 4;
    (cpu, bus)
}

fn same(a: &Vr4300, b: &Vr4300, ba: &Sys, bb: &Sys, what: &str) {
    assert_eq!(a.pc, b.pc, "{what}: pc");
    for g in 0..32 {
        assert_eq!(a.gpr[g], b.gpr[g], "{what}: gpr {g} (pc {:#x})", a.pc);
    }
    assert_eq!((a.hi, a.lo), (b.hi, b.lo), "{what}: hi/lo");
    assert_eq!(a.fpr, b.fpr, "{what}: fpr");
    assert_eq!(a.fcr31, b.fcr31, "{what}: fcr31");
    assert_eq!(a.cycles, b.cycles, "{what}: cycles");
    assert_eq!(a.instret, b.instret, "{what}: instret");
    for n in 0..32 {
        assert_eq!(a.cop0_read(n), b.cop0_read(n), "{what}: cop0 {n}");
    }
    assert!(a.loop_snapshot() == b.loop_snapshot(), "{what}: snapshot");
    assert!(ba.ram == bb.ram, "{what}: ram");
    assert_eq!(ba.dev_writes, bb.dev_writes, "{what}: device writes");
    assert_eq!(ba.now, bb.now, "{what}: bus time");
}

fn differential(
    seed: u64,
    len: usize,
    budget: u64,
    tweak: impl Fn(&mut Sys),
) -> aruannex_vr4300::JitStats {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let prog = random_program(&mut rng, len);
    let fr = rng.below(2) == 0;
    let timer = rng.below(3) != 0;
    let mut r1 = Rng(seed + 7);
    let (mut ci, mut bi) = setup(&mut r1, &prog, fr, timer);
    let mut r2 = Rng(seed + 7);
    let (mut cj, mut bj) = setup(&mut r2, &prog, fr, timer);
    tweak(&mut bj);
    run_interp(&mut ci, &mut bi, budget);
    let mut rs = Rng(seed ^ 0x55);
    run_jit(&mut cj, &mut bj, budget, &mut rs, 0);
    same(&ci, &cj, &bi, &bj, &format!("seed {seed}"));
    cj.jit_stats()
}

#[test]
fn random_streams_match_the_interpreter() {
    let (mut entries, mut steps, mut instrs) = (0, 0, 0);
    for seed in 0..300 {
        let s = differential(seed, 300, 60_000, |_| {});
        assert!(s.blocks > 0, "nothing was compiled");
        entries += s.entries;
        steps += s.steps;
        instrs += s.helper_calls;
    }
    eprintln!("block entries {entries}, interpreter steps {steps}, helper calls {instrs}");
    // Random streams are dense with exceptions, device accesses and
    // interrupts (each forces stepping nearby); blocks still dominate.
    assert!(entries * 2 > steps, "mostly interpreted");
}

/// FPU-heavy streams over operands chosen to sit on every edge the
/// inline SSE paths must hand back to the soft-float: zeros, the
/// smallest normals, denormals, values that overflow, infinities, NaNs,
/// integers at the 32-bit conversion limits; rounding modes 0/1 mostly.
fn random_fp_program(rng: &mut Rng, len: usize) -> Vec<u32> {
    let mut p = Vec::with_capacity(len + 8);
    while p.len() < len {
        let fmt = rng.pick(&[16u32, 17, 16, 17, 20]);
        let (ft, fs, fd) = (
            rng.below(32) as u32,
            rng.below(32) as u32,
            rng.below(32) as u32,
        );
        let w = match rng.below(20) {
            0..=11 => {
                let f = match fmt {
                    20 => rng.pick(&[0x20u32, 0x21]),
                    _ => rng.pick(&[
                        0, 1, 2, 3, 4, 5, 6, 7, 0xC, 0xD, 0x24, 0x20, 0x21, 0x30, 0x32, 0x34, 0x36,
                        0x3A, 0x3C, 0x3E,
                    ]),
                };
                fop(fmt, f, ft, fs, fd)
            }
            12 => {
                let v = if rng.below(4) == 0 {
                    rng.below(4) as u32
                } else {
                    rng.below(2) as u32
                } | if rng.below(6) == 0 {
                    0x80 | ((rng.below(32) as u32) << 7)
                } else {
                    0
                } | if rng.below(6) == 0 { 1 << 24 } else { 0 };
                p.push(i(0x0D, 0, 1, v as u16));
                p.push(i(0x0F, 0, 24, (v >> 16) as u16));
                p.push(r(0x25, 1, 24, 1, 0));
                (0x11 << 26) | (6 << 21) | (1 << 16) | (31 << 11)
            }
            13 => (0x11 << 26) | (2 << 21) | (rng.pick(FREE) << 16) | (31 << 11),
            14 => {
                (0x11 << 26)
                    | (rng.pick(&[0u32, 1, 4, 5]) << 21)
                    | (rng.pick(FREE) << 16)
                    | (fs << 11)
            }
            15 => {
                let op = rng.pick(&[0x31u32, 0x35, 0x39, 0x3D]);
                i(op, 28, rng.below(32) as u32, (rng.below(0x400) as u16) * 8)
            }
            16 => {
                let off = (rng.below(20) as i64 - 4).max(-(p.len() as i64)) as i16 as u16;
                (0x11 << 26) | (8 << 21) | ((rng.below(4) as u32) << 16) | off as u32
            }
            _ => r(
                rng.pick(&[0x21u32, 0x2D, 0x25]),
                rng.pick(ANY),
                rng.pick(ANY),
                rng.pick(FREE),
                0,
            ),
        };
        p.push(w);
    }
    let back = -(p.len() as i64) - 1;
    p.push(i(0x04, 0, 0, back as i16 as u16));
    p.push(0);
    p
}

fn edge_float(rng: &mut Rng) -> u64 {
    let s = [
        0x0000_0000u32,
        0x8000_0000,
        0x0080_0000,
        0x0080_0001,
        0x8080_0000,
        0x0000_0001,
        0x007F_FFFF,
        0x7F7F_FFFF,
        0x7F00_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FBF_FFFF,
        0x7FC0_0000,
        0x4F00_0000,
        0xCF00_0000,
        0x4EFF_FFFF,
        0x3F80_0000,
        0x3F00_0000,
        0x3FC0_0000,
        0x4040_0000,
        0x1F80_0000,
        0x2000_0001,
    ];
    let d = [
        0x0000_0000_0000_0000u64,
        0x8000_0000_0000_0000,
        0x0010_0000_0000_0000,
        0x0010_0000_0000_0001,
        0x0000_0000_0000_0001,
        0x7FEF_FFFF_FFFF_FFFF,
        0x7FE0_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0x7FF7_FFFF_FFFF_FFFF,
        0x7FF8_0000_0000_0000,
        0x41E0_0000_0000_0000,
        0xC1E0_0000_0000_0000,
        0x41DF_FFFF_FFC0_0000,
        0x3FF0_0000_0000_0000,
        0x3FE0_0000_0000_0000,
        0x3FF8_0000_0000_0000,
        0x2000_0000_0000_0001,
        0x47EF_FFFF_E000_0000,
        0x3800_0000_0000_0000,
    ];
    match rng.below(6) {
        0 => rng.pick(&s) as u64 | ((rng.pick(&s) as u64) << 32),
        1 => rng.pick(&d),
        2 => (rng.below(100_000) as f64 / 37.0 - 1000.0).to_bits(),
        3 => {
            ((rng.below(100_000) as f32 / 7.0 - 5000.0).to_bits() as u64)
                | ((rng.next() as u32 as u64) << 32)
        }
        4 => rng.below(1 << 31) as u32 as i32 as i64 as u64,
        _ => rng.next(),
    }
}

#[test]
fn random_fpu_streams_match_the_interpreter() {
    for seed in 5000..5400 {
        let mut rng = Rng(seed * 0x2545_F491_4F6C_DD1D | 1);
        let prog = random_fp_program(&mut rng, 200);
        let fr = rng.below(2) == 0;
        let mut r1 = Rng(seed + 11);
        let (mut ci, mut bi) = setup(&mut r1, &prog, fr, false);
        let mut r2 = Rng(seed + 11);
        let (mut cj, mut bj) = setup(&mut r2, &prog, fr, false);
        let mut fr_rng = Rng(seed + 99);
        for f in 0..32 {
            let v = edge_float(&mut fr_rng);
            ci.fpr[f] = v;
            cj.fpr[f] = v;
        }
        // Data the FPU loads also sits on the edges.
        for a in (0x10_0000..0x10_2000u32).step_by(8) {
            let v = edge_float(&mut fr_rng);
            for b in [&mut bi, &mut bj] {
                b.w32(a, (v >> 32) as u32);
                b.w32(a + 4, v as u32);
            }
        }
        // Lock step in short slices: the first difference points at the
        // instruction.
        let end = ci.cycles + 40_000;
        while cj.cycles < end {
            cj.run_jit(&mut bj, 150, 0);
            bj.now = cj.cycles;
            let mut trace = Vec::new();
            while ci.instret < cj.instret {
                let w = bi.r32(ci.pc as u32 & 0x1FFF_FFFF);
                trace.push((
                    ci.pc,
                    aruannex_vr4300::disasm(w, ci.pc),
                    ci.fpr[((w >> 11) & 31) as usize],
                    ci.fpr[((w >> 16) & 31) as usize],
                    ci.fcr31,
                ));
                bi.now = ci.cycles;
                ci.step(&mut bi);
                let s = bi.take_stall();
                if s != 0 {
                    ci.stall(s);
                }
            }
            bi.now = ci.cycles;
            if ci.fpr != cj.fpr
                || ci.fcr31 != cj.fcr31
                || ci.cycles != cj.cycles
                || ci.gpr != cj.gpr
            {
                let fd: Vec<_> = (0..32)
                    .filter(|&k| ci.fpr[k] != cj.fpr[k])
                    .map(|k| (k, ci.fpr[k], cj.fpr[k]))
                    .collect();
                panic!(
                    "fpu seed {seed}: fcr31 {:#x} vs {:#x}, cycles {} vs {}, fpr diffs {fd:x?}\n{}",
                    ci.fcr31,
                    cj.fcr31,
                    ci.cycles,
                    cj.cycles,
                    trace
                        .iter()
                        .map(|t| format!(
                            "{:#x} {:<28} fs {:#x} ft {:#x} fcr31 {:#x}",
                            t.0, t.1, t.2, t.3, t.4
                        ))
                        .collect::<Vec<_>>()
                        .join("\n")
                );
            }
        }
        same(&ci, &cj, &bi, &bj, &format!("fpu seed {seed}"));
    }
}

#[test]
fn random_streams_match_with_guard_windows() {
    // Part of the data area must go through the bus (another unit is
    // drawing there).
    for seed in 1000..1100 {
        let s = differential(seed, 300, 40_000, |b| {
            b.guard_r = (0x10_1000, 0x10_2000);
            b.guard_w = (0x10_0800, 0x10_2800);
        });
        assert!(s.blocks > 0);
    }
}

#[test]
fn random_streams_match_when_observed() {
    for seed in 2000..2050 {
        differential(seed, 200, 30_000, |b| b.observe = true);
    }
}

#[test]
fn random_streams_match_without_a_ram_view() {
    for seed in 3000..3020 {
        differential(seed, 200, 20_000, |b| b.direct = false);
    }
}

/// A store over code that already ran (and was compiled) must take
/// effect: the next pass executes the new instruction.
#[test]
fn self_modifying_code_is_recompiled() {
    // t0 = 0; loop: addiu t0, t0, 1 (patched to addiu t0, t0, 100 by the
    // store after a few passes)
    let patch = i(0x09, 8, 8, 100);
    let prog = [
        i(0x09, 8, 8, 1),        // 0: addiu t0, t0, 1
        i(0x09, 9, 9, 1),        // 1: addiu t1, t1, 1
        i(0x0B, 9, 10, 5),       // 2: sltiu t2, t1, 5
        i(0x05, 10, 0, 3),       // 3: bne t2, zero, +3 (skip patch)
        0,                       // 4
        i(0x2B, 28, 11, 0x1000), // 5: sw t3, 0x1000(gp) -> word 0
        0,                       // 6
        i(0x04, 0, 0, 0xFFF8),   // 7: b 0
        0,                       // 8
    ];
    for direct in [true, false] {
        let mut bus = Sys::new();
        bus.direct = direct;
        for (k, &w) in prog.iter().enumerate() {
            bus.w32(PROG_PA + 4 * k as u32, w);
        }
        let mut cpu = Vr4300::new();
        cpu.cop0_write(reg::STATUS, 0x3000_0000);
        cpu.gpr[28] = 0xFFFF_FFFF_8000_0000;
        cpu.gpr[11] = patch as u64;
        cpu.pc = PROG_VA;
        cpu.next_pc = PROG_VA + 4;
        let mut reference = Vr4300::new();
        let mut rbus = Sys::new();
        rbus.ram.clone_from(&bus.ram);
        reference.cop0_write(reg::STATUS, 0x3000_0000);
        reference.gpr = cpu.gpr;
        reference.pc = PROG_VA;
        reference.next_pc = PROG_VA + 4;
        let mut rng = Rng(5);
        run_jit(&mut cpu, &mut bus, 3000, &mut rng, 0);
        run_interp(&mut reference, &mut rbus, 3000);
        assert_eq!(cpu.gpr[8], reference.gpr[8]);
        assert!(
            cpu.gpr[8] > 1000,
            "patched instruction never ran: t0 = {}",
            cpu.gpr[8]
        );
        same(&reference, &cpu, &rbus, &bus, "smc");
    }
}

/// DMA into a page with compiled code (reported by the bus) replaces it.
#[test]
fn dma_over_code_is_recompiled() {
    let prog = [i(0x09, 8, 8, 1), i(0x04, 0, 0, 0xFFFE), 0];
    let mut bus = Sys::new();
    for (k, &w) in prog.iter().enumerate() {
        bus.w32(PROG_PA + 4 * k as u32, w);
    }
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::STATUS, 0x3000_0000);
    cpu.pc = PROG_VA;
    cpu.next_pc = PROG_VA + 4;
    cpu.run_jit(&mut bus, 1000, 0);
    let t0 = cpu.gpr[8];
    assert!(t0 > 100);
    bus.dma(PROG_PA, &[i(0x09, 8, 8, 1000)]);
    cpu.run_jit(&mut bus, 1000, 0);
    let per = (cpu.gpr[8] - t0) as f64;
    assert!(
        per > 100.0 * 1000.0,
        "old code still running: {}",
        cpu.gpr[8] - t0
    );
}

/// Code reached through the TLB: remapping the virtual page to another
/// physical page must run the new page's code.
#[test]
fn tlb_remap_runs_the_new_code() {
    let mut bus = Sys::new();
    // Physical 0x2000: t0 += 1; physical 0x4000: t0 += 50. Both loop.
    bus.w32(0x2000, i(0x09, 8, 8, 1));
    bus.w32(0x2004, i(0x04, 0, 0, 0xFFFE));
    bus.w32(0x2008, 0);
    bus.w32(0x4000, i(0x09, 8, 8, 50));
    bus.w32(0x4004, i(0x04, 0, 0, 0xFFFE));
    bus.w32(0x4008, 0);
    // TLBWI from a scratch spot in KSEG0.
    bus.w32(0x100, (0x10 << 26) | (1 << 25) | 2);
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::STATUS, 0x3000_0000);
    let map = |cpu: &mut Vr4300, bus: &mut Sys, pfn: u64| {
        cpu.cop0_write(reg::INDEX, 0);
        cpu.cop0_write(reg::PAGEMASK, 0);
        cpu.cop0_write(reg::ENTRYHI, 0x0001_0000);
        cpu.cop0_write(reg::ENTRYLO0, (pfn << 6) | 0x1F);
        cpu.cop0_write(reg::ENTRYLO1, ((pfn + 1) << 6) | 0x1F);
        cpu.pc = 0xFFFF_FFFF_8000_0100;
        cpu.next_pc = cpu.pc + 4;
        cpu.step(bus);
        cpu.pc = 0x0001_0000;
        cpu.next_pc = cpu.pc + 4;
    };
    map(&mut cpu, &mut bus, 2);
    cpu.run_jit(&mut bus, 600, 0);
    let a = cpu.gpr[8];
    assert!(a > 50 && a < 600, "{a}");
    map(&mut cpu, &mut bus, 4);
    cpu.run_jit(&mut bus, 600, 0);
    assert!(
        cpu.gpr[8] - a > 50 * 50,
        "old mapping still used: {}",
        cpu.gpr[8] - a
    );
}

/// Idle self-loops (a RAM flag poll and `b .`) are skipped to the
/// deadline in whole passes: the timer interrupt that ends the wait
/// arrives at exactly the interpreter's cycle.
#[test]
fn idle_self_loops_are_skipped_exactly() {
    let k0 = 26;
    let k1 = 27;
    // Interrupt: flag = Count, Compare += 5000, eret.
    let handler = [
        (0x10 << 26) | (k1 << 16) | (9 << 11), // mfc0 k1, Count
        i(0x2B, 28, k1, 0x2000),               // sw k1, 0x2000(gp)
        i(0x09, k1, k1, 5000),                 // addiu k1, k1, 5000
        (0x10 << 26) | (4 << 21) | (k1 << 16) | (11 << 11), // mtc0 k1, Compare
        (0x10 << 26) | (1 << 25) | 0x18,       // eret
    ];
    let _ = k0;
    // Main: wait for the flag (self-loop), count passes of the outer
    // loop, clear the flag, again; after 20 waits spin on `b .`.
    let prog = [
        i(0x23, 28, 8, 0x2000), // 0: lw t0, 0x2000(gp)
        i(0x04, 8, 0, 0xFFFE),  // 1: beq t0, zero, 0
        0,                      // 2
        i(0x2B, 28, 0, 0x2000), // 3: sw zero, 0x2000(gp)
        i(0x09, 9, 9, 1),       // 4: addiu t1, t1, 1
        i(0x0B, 9, 10, 20),     // 5: sltiu t2, t1, 20
        i(0x05, 10, 0, 0xFFF9), // 6: bne t2, zero, 0
        0,                      // 7
        i(0x04, 0, 0, 0xFFFF),  // 8: b .
        0,                      // 9
    ];
    let build = || {
        let mut bus = Sys::new();
        for (k, &w) in handler.iter().enumerate() {
            bus.w32(HANDLER + 4 * k as u32, w);
        }
        for (k, &w) in prog.iter().enumerate() {
            bus.w32(PROG_PA + 4 * k as u32, w);
        }
        let mut cpu = Vr4300::new();
        cpu.cop0_write(reg::STATUS, 0x3000_8001);
        cpu.cop0_write(reg::COMPARE, 3000);
        cpu.gpr[28] = 0xFFFF_FFFF_8000_0000;
        cpu.pc = PROG_VA;
        cpu.next_pc = PROG_VA + 4;
        (cpu, bus)
    };
    let (mut ci, mut bi) = build();
    let (mut cj, mut bj) = build();
    run_interp(&mut ci, &mut bi, 300_000);
    let mut rng = Rng(42);
    run_jit(&mut cj, &mut bj, 300_000, &mut rng, 0);
    same(&ci, &cj, &bi, &bj, "idle loops");
    assert_eq!(cj.gpr[9], 20);
    assert!(cj.jit_stats().idle_passes > 10_000, "{:?}", cj.jit_stats());
}

/// DMA reports may cover more than was written (a unit reports a whole
/// transfer window): code whose bytes did not change stays compiled.
/// (Banjo-Tooie recompiled ~1600 blocks a frame before this.)
#[test]
fn dma_report_over_unchanged_code_keeps_it() {
    let prog = [i(0x09, 8, 8, 1), i(0x04, 0, 0, 0xFFFE), 0];
    let mut bus = Sys::new();
    for (k, &w) in prog.iter().enumerate() {
        bus.w32(PROG_PA + 4 * k as u32, w);
    }
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::STATUS, 0x3000_0000);
    cpu.pc = PROG_VA;
    cpu.next_pc = PROG_VA + 4;
    cpu.run_jit(&mut bus, 1000, 0);
    bus.written.push((0, 0x10_0000));
    cpu.run_jit(&mut bus, 1000, 0);
    assert_eq!(cpu.jit_stats().invalidations, 0);
}

/// A virtual page the TLB maps to alternating frames keeps one block
/// per frame instead of recompiling on every switch.
#[test]
fn tlb_frame_switches_reuse_blocks() {
    let mut bus = Sys::new();
    for base in [0x2000u32, 0x4000] {
        bus.w32(base, i(0x09, 8, 8, 1));
        bus.w32(base + 4, i(0x04, 0, 0, 0xFFFE));
        bus.w32(base + 8, 0);
    }
    bus.w32(0x100, (0x10 << 26) | (1 << 25) | 2);
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::STATUS, 0x3000_0000);
    let mut blocks = Vec::new();
    for round in 0..6u64 {
        cpu.cop0_write(reg::INDEX, 0);
        cpu.cop0_write(reg::PAGEMASK, 0);
        cpu.cop0_write(reg::ENTRYHI, 0x0001_0000);
        let pfn = if round % 2 == 0 { 2 } else { 4 };
        cpu.cop0_write(reg::ENTRYLO0, (pfn << 6) | 0x1F);
        cpu.cop0_write(reg::ENTRYLO1, ((pfn + 1) << 6) | 0x1F);
        cpu.pc = 0xFFFF_FFFF_8000_0100;
        cpu.next_pc = cpu.pc + 4;
        cpu.step(&mut bus);
        cpu.pc = 0x0001_0000;
        cpu.next_pc = cpu.pc + 4;
        cpu.run_jit(&mut bus, 500, 0);
        blocks.push(cpu.jit_stats().blocks);
    }
    assert_eq!(
        blocks[1], blocks[5],
        "recompiled on frame switches: {blocks:?}"
    );
}

/// Loop landings are reported when asked for.
#[test]
fn loop_landings_are_reported() {
    let prog = [i(0x09, 8, 8, 1), i(0x05, 8, 0, 0xFFFE), 0];
    let mut bus = Sys::new();
    for (k, &w) in prog.iter().enumerate() {
        bus.w32(PROG_PA + 4 * k as u32, w);
    }
    let mut cpu = Vr4300::new();
    cpu.cop0_write(reg::STATUS, 0x3000_0000);
    cpu.pc = PROG_VA;
    cpu.next_pc = PROG_VA + 4;
    let mut rng = Rng(9);
    let landings = run_jit(&mut cpu, &mut bus, 20_000, &mut rng, 128);
    assert!(landings > 10, "{landings}");
}

#[test]
fn interpreter_fallback_switch() {
    let mut cpu = Vr4300::new();
    cpu.set_jit(false);
    assert!(!cpu.jit_enabled());
    let mut rng = Rng(77);
    let prog = random_program(&mut rng, 100);
    let mut r1 = Rng(3);
    let (mut a, mut ba) = setup(&mut r1, &prog, false, true);
    let mut r2 = Rng(3);
    let (mut b, mut bb) = setup(&mut r2, &prog, false, true);
    b.set_jit(false);
    run_interp(&mut a, &mut ba, 20_000);
    let mut rs = Rng(1);
    run_jit(&mut b, &mut bb, 20_000, &mut rs, 0);
    same(&a, &b, &ba, &bb, "stepping fallback");
    assert_eq!(b.jit_stats().blocks, 0);
}
