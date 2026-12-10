//! Public GBA CPU test ROMs on a minimal GBA-like bus (no PPU, no BIOS).
//!
//! - jsmolka gba-tests `arm/arm.gba`, `thumb/thumb.gba`: the failing test
//!   number is left in r12 (ARM) / r7 (Thumb) when the program parks in
//!   its final `b idle` loop; 0 = all passed.
//! - FuzzARM ROMs: every failed test dumps a record to EWRAM starting
//!   with the word 'AAAA' / 'TTTT' and then waits for a key press; the
//!   bus counts those records and keeps answering key reads with
//!   alternating released / pressed states so the run continues to the
//!   end ("End of testing", `b mainloop`).
//!
//! Data folder: `%LOCALAPPDATA%\AruanNEX\testdata\gba` (override with
//! `GBA_TEST_DATA`). The tests print a note and return when it is absent.

use aruannex_arm7::{Arm7, Bus, Swi};
use std::path::PathBuf;

struct GbaBus {
    rom: Vec<u8>,
    ewram: Vec<u8>,
    iwram: Vec<u8>,
    io: Vec<u8>,
    pal: Vec<u8>,
    vram: Vec<u8>,
    oam: Vec<u8>,
    vblank: bool,
    key_down: bool,
    /// FuzzARM failure records (EWRAM dump words), one per failure.
    failures: Vec<[u32; 16]>,
    dump_open: bool,
    cycles: u64,
}

impl GbaBus {
    fn new(rom: Vec<u8>) -> Self {
        GbaBus {
            rom,
            ewram: vec![0; 256 * 1024],
            iwram: vec![0; 32 * 1024],
            io: vec![0; 1024],
            pal: vec![0; 1024],
            vram: vec![0; 96 * 1024],
            oam: vec![0; 1024],
            vblank: false,
            key_down: false,
            failures: Vec::new(),
            dump_open: false,
            cycles: 0,
        }
    }

    fn snapshot_dump(&mut self) {
        let mut d = [0u32; 16];
        for (i, w) in d.iter_mut().enumerate() {
            *w = u32::from_le_bytes(self.ewram[i * 4..i * 4 + 4].try_into().unwrap());
        }
        self.failures.push(d);
    }

    /// Memory slice + offset for an address, None = unmapped.
    fn map(&mut self, addr: u32) -> Option<(&mut Vec<u8>, usize)> {
        let a = addr as usize;
        match addr >> 24 {
            0x02 => Some((&mut self.ewram, a & 0x3FFFF)),
            0x03 => Some((&mut self.iwram, a & 0x7FFF)),
            0x04 => {
                let off = a & 0xFFFFFF;
                if off < 0x400 {
                    Some((&mut self.io, off))
                } else {
                    None
                }
            }
            0x05 => Some((&mut self.pal, a & 0x3FF)),
            0x06 => {
                let mut off = a & 0x1FFFF;
                if off >= 0x18000 {
                    off -= 0x8000;
                }
                Some((&mut self.vram, off))
            }
            0x07 => Some((&mut self.oam, a & 0x3FF)),
            0x08..=0x0D => {
                let off = a & 0x1FFFFFF;
                if off < self.rom.len() {
                    Some((&mut self.rom, off))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn rd(&mut self, addr: u32, size: usize) -> u32 {
        // Status registers that the test programs poll.
        if addr & !3 == 0x0400_0004 {
            self.vblank = !self.vblank;
            return self.vblank as u32;
        }
        if addr & !3 == 0x0400_0130 {
            self.key_down = !self.key_down;
            return if self.key_down { 0x3FE } else { 0x3FF };
        }
        match self.map(addr) {
            Some((mem, off)) => {
                let mut v = 0u32;
                for i in 0..size {
                    v |= (*mem.get(off + i).unwrap_or(&0) as u32) << (8 * i);
                }
                v
            }
            None => 0,
        }
    }

    fn wr(&mut self, addr: u32, v: u32, size: usize) {
        if addr >> 24 == 0x08 {
            return;
        }
        if addr == 0x0200_0000 && size == 4 && (v == 0x4141_4141 || v == 0x5454_5454) {
            if self.dump_open {
                self.snapshot_dump();
            }
            self.dump_open = true;
        }
        if let Some((mem, off)) = self.map(addr) {
            for i in 0..size {
                if let Some(b) = mem.get_mut(off + i) {
                    *b = (v >> (8 * i)) as u8;
                }
            }
        }
    }
}

impl Bus for GbaBus {
    fn read8(&mut self, addr: u32, _seq: bool) -> u8 {
        self.cycles += 1;
        self.rd(addr, 1) as u8
    }
    fn read16(&mut self, addr: u32, _seq: bool) -> u16 {
        self.cycles += 1;
        self.rd(addr & !1, 2) as u16
    }
    fn read32(&mut self, addr: u32, _seq: bool) -> u32 {
        self.cycles += 1;
        self.rd(addr & !3, 4)
    }
    fn write8(&mut self, addr: u32, value: u8, _seq: bool) {
        self.cycles += 1;
        self.wr(addr, value as u32, 1)
    }
    fn write16(&mut self, addr: u32, value: u16, _seq: bool) {
        self.cycles += 1;
        self.wr(addr & !1, value as u32, 2)
    }
    fn write32(&mut self, addr: u32, value: u32, _seq: bool) {
        self.cycles += 1;
        self.wr(addr & !3, value, 4)
    }
    fn fetch16(&mut self, addr: u32, _seq: bool) -> u16 {
        self.cycles += 1;
        self.rd(addr, 2) as u16
    }
    fn fetch32(&mut self, addr: u32, _seq: bool) -> u32 {
        self.cycles += 1;
        self.rd(addr, 4)
    }
    fn idle(&mut self, cycles: u32) {
        self.cycles += cycles as u64;
    }
    fn irq(&self) -> bool {
        false
    }
    /// High-level Div (the only BIOS call the test programs make).
    fn swi(&mut self, n: u8, r: &mut [u32; 4]) -> Swi {
        if n == 6 && r[1] != 0 {
            let (a, b) = (r[0] as i32, r[1] as i32);
            let q = a.wrapping_div(b);
            r[0] = q as u32;
            r[1] = a.wrapping_rem(b) as u32;
            r[3] = q.unsigned_abs();
            return Swi::Done;
        }
        Swi::Exception
    }
}

fn data_dir() -> Option<PathBuf> {
    let dir = match std::env::var_os("GBA_TEST_DATA") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("LOCALAPPDATA")?)
            .join("AruanNEX")
            .join("testdata")
            .join("gba"),
    };
    dir.is_dir().then_some(dir)
}

fn load(rel: &str) -> Option<Vec<u8>> {
    let Some(dir) = data_dir() else {
        println!("GBA test data not found, skipping {rel}");
        return None;
    };
    match std::fs::read(dir.join(rel)) {
        Ok(d) => Some(d),
        Err(_) => {
            println!("{rel} not found, skipping");
            None
        }
    }
}

/// Run until the program parks on a branch-to-self. Returns the CPU, the
/// bus and the number of executed steps.
fn run(rom: Vec<u8>, limit: u64) -> (Arm7, GbaBus, u64) {
    let mut bus = GbaBus::new(rom);
    let mut cpu = Arm7::new();
    cpu.skip_bios(0x0800_0000);
    let mut steps = 0;
    let mut still = 0;
    while steps < limit {
        let pc = cpu.pc();
        cpu.step(&mut bus);
        steps += 1;
        if cpu.pc() == pc {
            still += 1;
            if still >= 4 {
                break;
            }
        } else {
            still = 0;
        }
    }
    if bus.dump_open {
        bus.snapshot_dump();
    }
    (cpu, bus, steps)
}

fn jsmolka(rel: &str, result_reg: usize) {
    let Some(rom) = load(rel) else { return };
    let (cpu, mut bus, steps) = run(rom, 50_000_000);
    let failed = cpu.reg(result_reg);
    println!(
        "{rel}: {} after {steps} steps, {} cycles, pc {:08X}",
        if failed == 0 {
            "all tests passed".to_string()
        } else {
            format!("FAILED test {failed}")
        },
        bus.cycles,
        cpu.pc()
    );
    assert!(
        steps < 50_000_000,
        "{rel}: never reached the idle loop (pc {:08X})",
        cpu.pc()
    );
    // The final loop is the ARM `b idle` right after the evaluation.
    assert!(
        !cpu.thumb() && bus.rd(cpu.pc(), 4) == 0xEAFF_FFFE,
        "{rel}: parked outside the idle loop (pc {:08X})",
        cpu.pc()
    );
    assert_eq!(failed, 0, "{rel}: failed test {failed}");
}

#[test]
fn jsmolka_arm() {
    jsmolka("gba-tests-master/arm/arm.gba", 12);
}

#[test]
fn jsmolka_thumb() {
    jsmolka("gba-tests-master/thumb/thumb.gba", 7);
}

fn word_text(w: u32) -> String {
    w.to_le_bytes()
        .iter()
        .map(|&b| {
            if (0x20..0x7F).contains(&b) {
                b as char
            } else {
                '.'
            }
        })
        .collect()
}

fn fuzzarm(name: &str) {
    let Some(rom) = load(&format!("FuzzARM-master/{name}")) else {
        return;
    };
    let (cpu, bus, steps) = run(rom, 400_000_000);
    let done = steps < 400_000_000;
    println!(
        "FuzzARM {name}: {} failed tests, {} after {steps} steps",
        bus.failures.len(),
        if done { "finished" } else { "did NOT finish" }
    );
    for d in bus.failures.iter().take(8) {
        println!(
            "  {} {}{}  in r0 {:08X} r1 {:08X} r2 {:08X} cpsr {:08X} | got r3 {:08X} r4 {:08X} cpsr {:08X} | want r3 {:08X} r4 {:08X} cpsr {:08X}",
            word_text(d[0]),
            word_text(d[1]),
            word_text(d[2]),
            d[4],
            d[5],
            d[6],
            d[7],
            d[8],
            d[9],
            d[11],
            d[12],
            d[13],
            d[15]
        );
    }
    assert!(
        done,
        "FuzzARM {name}: did not reach the end (pc {:08X})",
        cpu.pc()
    );
    assert!(
        bus.failures.is_empty(),
        "FuzzARM {name}: {} failed tests",
        bus.failures.len()
    );
}

#[test]
fn fuzzarm_arm_any() {
    fuzzarm("ARM_Any.gba");
}

#[test]
fn fuzzarm_arm_data_processing() {
    fuzzarm("ARM_DataProcessing.gba");
}

#[test]
fn fuzzarm_thumb_any() {
    fuzzarm("THUMB_Any.gba");
}

#[test]
fn fuzzarm_thumb_data_processing() {
    fuzzarm("THUMB_DataProcessing.gba");
}

#[test]
fn fuzzarm_mixed() {
    fuzzarm("FuzzARM.gba");
}
