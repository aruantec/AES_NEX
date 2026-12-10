//! Dillon's n64-tests (public CPU instruction test ROMs), run headless:
//! the boot copy is done by hand and r30 reports the result (-1 pass,
//! otherwise the failing test number). Skipped when the ROMs are absent
//! (`%LOCALAPPDATA%\AruanNEX\testdata\n64\dillon`, override with
//! `N64_DILLON_TESTS`).

use aruannex_vr4300::{Bus, Vr4300};
use std::path::PathBuf;

struct Sys {
    ram: Vec<u8>,
    rom: Vec<u8>,
    /// PI DRAM / cartridge addresses.
    pi: [u32; 2],
}

impl Sys {
    fn rd32(&self, pa: u32) -> u32 {
        let pa = pa & !3;
        if (pa as usize) < self.ram.len() {
            let a = pa as usize;
            u32::from_be_bytes(self.ram[a..a + 4].try_into().unwrap())
        } else if (0x1000_0000..0x1FC0_0000).contains(&pa) {
            let a = (pa - 0x1000_0000) as usize;
            if a + 4 <= self.rom.len() {
                u32::from_be_bytes(self.rom[a..a + 4].try_into().unwrap())
            } else {
                0
            }
        } else {
            0
        }
    }
}

impl Bus for Sys {
    fn fetch(&mut self, pa: u32) -> u32 {
        self.rd32(pa)
    }
    fn read32(&mut self, pa: u32) -> u32 {
        self.rd32(pa)
    }
    fn read64(&mut self, pa: u32) -> u64 {
        ((self.rd32(pa) as u64) << 32) | self.rd32(pa + 4) as u64
    }
    fn write32(&mut self, pa: u32, v: u32, mask: u32) {
        let pa = pa & !3;
        if (pa as usize) < self.ram.len() {
            let a = pa as usize;
            let old = u32::from_be_bytes(self.ram[a..a + 4].try_into().unwrap());
            self.ram[a..a + 4].copy_from_slice(&((old & !mask) | (v & mask)).to_be_bytes());
        } else if (0x0460_0000..0x0460_0008).contains(&pa) {
            self.pi[((pa >> 2) & 1) as usize] = v;
        } else if pa == 0x0460_000C {
            // PI DMA, cartridge -> RDRAM, length + 1 bytes.
            let len = (v & 0x00FF_FFFF) as usize + 1;
            let dram = (self.pi[0] & 0x00FF_FFFE) as usize;
            let cart = (self.pi[1] & 0x0FFF_FFFE) as usize;
            for k in 0..len {
                let b = self.rom.get(cart + k).copied().unwrap_or(0);
                if let Some(d) = self.ram.get_mut(dram + k) {
                    *d = b;
                }
            }
        }
    }
    fn write64(&mut self, pa: u32, v: u64, mask: u64) {
        self.write32(pa, (v >> 32) as u32, (mask >> 32) as u32);
        self.write32(pa + 4, v as u32, mask as u32);
    }
}

fn dir() -> PathBuf {
    if let Ok(p) = std::env::var("N64_DILLON_TESTS") {
        return p.into();
    }
    let base = std::env::var("LOCALAPPDATA").unwrap_or_default();
    PathBuf::from(base).join("AruanNEX/testdata/n64/dillon")
}

/// Run one ROM; Ok(()) on pass.
fn run(path: &std::path::Path) -> Result<(), String> {
    let rom = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut sys = Sys {
        ram: vec![0; 8 << 20],
        rom,
        pi: [0; 2],
    };
    let n = (0x10_0000).min(sys.rom.len().saturating_sub(0x1000));
    sys.ram[0x1000..0x1000 + n].copy_from_slice(&sys.rom[0x1000..0x1000 + n]);
    let mut cpu = Vr4300::new();
    // State the boot code leaves behind: kernel mode, 64-bit FPU regs.
    cpu.cop0_write(12, 0x3400_0000);
    cpu.gpr[29] = 0xFFFF_FFFF_A400_1FF0;
    cpu.pc = 0xFFFF_FFFF_8000_1000;
    cpu.next_pc = cpu.pc + 4;
    for _ in 0..200_000_000u64 {
        cpu.step(&mut sys);
        if cpu.gpr[30] != 0 {
            return if cpu.gpr[30] == u64::MAX {
                Ok(())
            } else {
                Err(format!("failed test #{} (pc {:#x})", cpu.gpr[30], cpu.pc))
            };
        }
    }
    Err(format!("timeout at pc {:#x}", cpu.pc))
}

#[test]
fn dillon_cpu_tests() {
    let d = dir();
    let Ok(entries) = std::fs::read_dir(&d) else {
        eprintln!("skipped: no test ROMs at {}", d.display());
        return;
    };
    let mut roms: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "z64"))
        .collect();
    roms.sort();
    let mut fails = vec![];
    for rom in &roms {
        let name = rom.file_name().unwrap().to_string_lossy().to_string();
        match run(rom) {
            Ok(()) => eprintln!("PASS {name}"),
            Err(e) => {
                eprintln!("FAIL {name}: {e}");
                fails.push(name);
            }
        }
    }
    assert!(fails.is_empty(), "failing: {fails:?}");
}
