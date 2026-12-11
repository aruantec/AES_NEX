//! Unit tests: a 1 MiB test bus, a few encoders, one module per
//! instruction group.

use super::*;
use std::collections::HashMap;

mod alu;
mod jit;
mod jit_vfp;
mod media;
mod memory;
mod mul;
mod system;
mod thumb;
mod vfp;

pub const SIZE: usize = 1 << 20;
pub const CODE: u32 = 0x1000;
pub const DATA: u32 = 0x8000;
/// SVC #0: ends every test program.
pub const END: u32 = 0xEF00_0000;
pub const TEND: u16 = 0xDF00;

/// Flat RAM below 1 MiB; everything above faults (translation).
pub struct Mem {
    pub ram: Vec<u8>,
    pub cp15: HashMap<Cp15, u32>,
    pub svc_done: bool,
    pub svcs: Vec<u32>,
    pub irq: bool,
    pub fiq: bool,
    pub global_ok: bool,
    pub sevs: u32,
    pub aborts: Vec<(Fault, bool)>,
    pub bus_writes: u32,
}

impl Mem {
    pub fn new() -> Self {
        Mem {
            ram: vec![0; SIZE],
            cp15: HashMap::new(),
            svc_done: false,
            svcs: Vec::new(),
            irq: false,
            fiq: false,
            global_ok: true,
            sevs: 0,
            aborts: Vec::new(),
            bus_writes: 0,
        }
    }
    pub fn get(&self, a: u32, n: usize) -> u32 {
        (0..n).fold(0, |v, i| v | (self.ram[a as usize + i] as u32) << (8 * i))
    }
    pub fn put(&mut self, a: u32, v: u32, n: usize) {
        for i in 0..n {
            self.ram[a as usize + i] = (v >> (8 * i)) as u8;
        }
    }
    pub fn words(&mut self, a: u32, ws: &[u32]) {
        for (i, &w) in ws.iter().enumerate() {
            self.put(a + 4 * i as u32, w, 4);
        }
    }
    pub fn halves(&mut self, a: u32, hs: &[u16]) {
        for (i, &h) in hs.iter().enumerate() {
            self.put(a + 2 * i as u32, h as u32, 2);
        }
    }
    fn check(&self, a: u32, n: u32, write: bool) -> Result<(), Fault> {
        assert_eq!(a % n, 0, "unaligned access reached the bus at {a:#x}");
        if a as usize + n as usize > SIZE {
            Err(Fault::translation(a, write))
        } else {
            Ok(())
        }
    }
}

impl Bus for Mem {
    fn read8(&mut self, _: usize, a: u32) -> Result<u8, Fault> {
        self.check(a, 1, false)?;
        Ok(self.get(a, 1) as u8)
    }
    fn read16(&mut self, _: usize, a: u32) -> Result<u16, Fault> {
        self.check(a, 2, false)?;
        Ok(self.get(a, 2) as u16)
    }
    fn read32(&mut self, _: usize, a: u32) -> Result<u32, Fault> {
        self.check(a, 4, false)?;
        Ok(self.get(a, 4))
    }
    fn write8(&mut self, _: usize, a: u32, v: u8) -> Result<(), Fault> {
        self.check(a, 1, true)?;
        self.bus_writes += 1;
        self.put(a, v as u32, 1);
        Ok(())
    }
    fn write16(&mut self, _: usize, a: u32, v: u16) -> Result<(), Fault> {
        self.check(a, 2, true)?;
        self.bus_writes += 1;
        self.put(a, v as u32, 2);
        Ok(())
    }
    fn write32(&mut self, _: usize, a: u32, v: u32) -> Result<(), Fault> {
        self.check(a, 4, true)?;
        self.bus_writes += 1;
        self.put(a, v, 4);
        Ok(())
    }
    fn cp15_read(&mut self, _: usize, reg: Cp15, _: bool) -> Option<u32> {
        self.cp15.get(&reg).copied()
    }
    fn cp15_write(&mut self, _: usize, reg: Cp15, v: u32, _: bool) -> bool {
        if reg.crn == 15 {
            return false;
        }
        self.cp15.insert(reg, v);
        true
    }
    fn svc(&mut self, _: usize, imm: u32, regs: &mut [u32; 16]) -> SvcAction {
        if self.svc_done && imm != 0 {
            self.svcs.push(imm);
            regs[0] = regs[0].wrapping_add(imm);
            return SvcAction::Done;
        }
        SvcAction::Exit
    }
    fn exclusive_store(&mut self, _: usize, _: u32, _: u32) -> bool {
        self.global_ok
    }
    fn sev(&mut self, _: usize) {
        self.sevs += 1;
    }
    fn irq(&mut self, _: usize) -> bool {
        self.irq
    }
    fn fiq(&mut self, _: usize) -> bool {
        self.fiq
    }
    fn abort(&mut self, _: usize, f: &Fault, prefetch: bool) {
        self.aborts.push((*f, prefetch));
    }
}

/// A core plus memory.
pub struct T {
    pub cpu: Arm11,
    pub mem: Mem,
}

impl T {
    /// ARM code at CODE followed by SVC #0; system mode.
    pub fn arm(code: &[u32]) -> T {
        let mut mem = Mem::new();
        mem.words(CODE, code);
        mem.put(CODE + 4 * code.len() as u32, END, 4);
        let mut cpu = Arm11::new(0);
        cpu.set_cpsr(mode::SYSTEM);
        cpu.set_pc(CODE);
        T { cpu, mem }
    }

    /// Thumb code at CODE followed by SVC #0; system mode.
    pub fn thumb(code: &[u16]) -> T {
        let mut mem = Mem::new();
        mem.halves(CODE, code);
        mem.put(CODE + 2 * code.len() as u32, TEND as u32, 2);
        let mut cpu = Arm11::new(0);
        cpu.set_cpsr(mode::SYSTEM | T_BIT);
        cpu.set_pc(CODE);
        T { cpu, mem }
    }

    pub fn run(&mut self) -> Exit {
        self.cpu.run(&mut self.mem, 100_000).exit
    }

    /// Run to the final SVC #0 and check that it was reached.
    pub fn done(&mut self) -> &mut Self {
        let e = self.run();
        assert_eq!(e, Exit::Svc(0), "pc {:#x}", self.cpu.pc());
        self
    }

    pub fn r(&self, i: usize) -> u32 {
        self.cpu.reg(i)
    }

    pub fn set(&mut self, i: usize, v: u32) -> &mut Self {
        self.cpu.set_reg(i, v);
        self
    }

    /// NZCV as a 4-bit value.
    pub fn flags(&self) -> u32 {
        self.cpu.cpsr() >> 28
    }
}

// ---- encoders (cond = AL) ----

pub fn dpi(opc: u32, s: bool, rn: u32, rd: u32, imm8: u32, rot: u32) -> u32 {
    0xE200_0000 | opc << 21 | (s as u32) << 20 | rn << 16 | rd << 12 | rot << 8 | imm8
}

/// Register operand shifted by an immediate (kind 0 LSL, 1 LSR, 2 ASR,
/// 3 ROR).
pub fn dpr(opc: u32, s: bool, rn: u32, rd: u32, rm: u32, kind: u32, amount: u32) -> u32 {
    0xE000_0000 | opc << 21 | (s as u32) << 20 | rn << 16 | rd << 12 | amount << 7 | kind << 5 | rm
}

/// Register operand shifted by a register.
pub fn dprs(opc: u32, s: bool, rn: u32, rd: u32, rm: u32, kind: u32, rs: u32) -> u32 {
    0xE000_0010 | opc << 21 | (s as u32) << 20 | rn << 16 | rd << 12 | rs << 8 | kind << 5 | rm
}

pub fn mov(rd: u32, imm8: u32) -> u32 {
    dpi(13, false, 0, rd, imm8, 0)
}

/// LDR/STR immediate.
#[allow(clippy::too_many_arguments)]
pub fn ldst(load: bool, byte: bool, p: bool, u: bool, w: bool, rn: u32, rd: u32, off: u32) -> u32 {
    0xE400_0000
        | (p as u32) << 24
        | (u as u32) << 23
        | (byte as u32) << 22
        | (w as u32) << 21
        | (load as u32) << 20
        | rn << 16
        | rd << 12
        | off
}

pub fn ldr(rd: u32, rn: u32, off: u32) -> u32 {
    ldst(true, false, true, true, false, rn, rd, off)
}

pub fn str(rd: u32, rn: u32, off: u32) -> u32 {
    ldst(false, false, true, true, false, rn, rd, off)
}

/// Extra load/store immediate (sh: 1 H, 2 SB / LDRD, 3 SH / STRD).
#[allow(clippy::too_many_arguments)]
pub fn ldst_x(load: bool, sh: u32, p: bool, u: bool, w: bool, rn: u32, rd: u32, off: u32) -> u32 {
    0xE040_0090
        | (p as u32) << 24
        | (u as u32) << 23
        | (w as u32) << 21
        | (load as u32) << 20
        | rn << 16
        | rd << 12
        | (off >> 4) << 8
        | sh << 5
        | (off & 15)
}

/// LDM/STM: `pu` = 0 DA, 1 IA, 2 DB, 3 IB.
pub fn ldm(load: bool, pu: u32, s: bool, w: bool, rn: u32, list: u32) -> u32 {
    0xE800_0000
        | pu << 23
        | (s as u32) << 22
        | (w as u32) << 21
        | (load as u32) << 20
        | rn << 16
        | list
}

/// MOV + ORRs: any 32-bit constant.
pub fn li(rd: u32, v: u32) -> [u32; 4] {
    [
        mov(rd, v & 0xFF),
        dpi(12, false, rd, rd, (v >> 8) & 0xFF, 12),
        dpi(12, false, rd, rd, (v >> 16) & 0xFF, 8),
        dpi(12, false, rd, rd, v >> 24, 4),
    ]
}

/// Deterministic generator for randomized tests.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn u32(&mut self) -> u32 {
        (self.next() >> 16) as u32
    }
}

#[test]
fn li_builds_any_constant() {
    for v in [0u32, 1, 0xDEAD_BEEF, 0x8000_0000, 0xFFFF_FFFF, 0x0012_3400] {
        let mut t = T::arm(&li(3, v));
        t.done();
        assert_eq!(t.r(3), v);
    }
}

#[test]
fn savestate_round_trip() {
    let mut t = T::arm(&[mov(0, 5), END, mov(0, 7)]);
    t.cpu.set_vfp_d(3, 0x4009_21FB_5444_2D18);
    t.cpu.set_fpscr(0x03C0_0000);
    t.cpu.set_tls(1, 0x1FF8_2000);
    t.done();
    let mut w = aruan_snap::Writer::new();
    t.cpu.save(&mut w);
    let mut c = Arm11::new(0);
    c.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(c.regs(), t.cpu.regs());
    assert_eq!(c.cpsr(), t.cpu.cpsr());
    assert_eq!(c.vfp_d(3), 0x4009_21FB_5444_2D18);
    assert_eq!(c.fpscr(), 0x03C0_0000);
    assert_eq!(c.tls(1), 0x1FF8_2000);
    // The restored core continues where the saved one stopped.
    let e = c.run(&mut t.mem, 100).exit;
    assert_eq!(e, Exit::Svc(0));
    assert_eq!(c.reg(0), 7);
    assert!(c.load(&mut aruan_snap::Reader::new(&w.buf[..10])).is_err());
}
