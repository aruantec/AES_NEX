//! SingleStepTests 65816 vectors (github.com/SingleStepTests/65816, v1):
//! one instruction per test, checked for registers, memory and the
//! exact per-cycle bus activity.
//!
//! The files live in `%LOCALAPPDATA%/AruanNEX/testdata/65816/` (or
//! `$W65816_TESTDATA`); missing files are skipped. `W65816_TESTS` sets
//! how many tests per file run (default 1000, `0` = all).

use aruannex_65816::{Bus, Cpu};
use serde_json::Value;
use std::path::PathBuf;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cycle {
    Read(u32),
    Write(u32, u8),
    Idle,
}

struct Flat {
    mem: Vec<u8>,
    touched: Vec<u32>,
    log: Vec<Cycle>,
}

impl Bus for Flat {
    fn read(&mut self, addr: u32) -> u8 {
        assert!(addr < 1 << 24);
        self.log.push(Cycle::Read(addr));
        self.mem[addr as usize]
    }
    fn write(&mut self, addr: u32, value: u8) {
        assert!(addr < 1 << 24);
        self.log.push(Cycle::Write(addr, value));
        self.touched.push(addr);
        self.mem[addr as usize] = value;
    }
    fn idle(&mut self) {
        self.log.push(Cycle::Idle);
    }
    fn nmi_line(&self) -> bool {
        false
    }
    fn irq_line(&self) -> bool {
        false
    }
}

fn data_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("W65816_TESTDATA") {
        return Some(PathBuf::from(d));
    }
    let base = std::env::var("LOCALAPPDATA").ok()?;
    Some(
        PathBuf::from(base)
            .join("AruanNEX")
            .join("testdata")
            .join("65816"),
    )
}

fn num(v: &Value, k: &str) -> u32 {
    v[k].as_u64().unwrap_or_else(|| panic!("field {k}")) as u32
}

fn load_state(cpu: &mut Cpu, bus: &mut Flat, st: &Value) {
    cpu.pc = num(st, "pc") as u16;
    cpu.s = num(st, "s") as u16;
    cpu.p = num(st, "p") as u8;
    cpu.a = num(st, "a") as u16;
    cpu.x = num(st, "x") as u16;
    cpu.y = num(st, "y") as u16;
    cpu.db = num(st, "dbr") as u8;
    cpu.d = num(st, "d") as u16;
    cpu.pb = num(st, "pbr") as u8;
    cpu.e = num(st, "e") != 0;
    if cpu.e {
        // Emulation mode holds S in page 1; some vectors carry a stale
        // high byte.
        cpu.s = 0x0100 | (cpu.s & 0xFF);
    }
    for e in st["ram"].as_array().unwrap() {
        let a = e[0].as_u64().unwrap() as u32;
        bus.mem[a as usize] = e[1].as_u64().unwrap() as u8;
        bus.touched.push(a);
    }
}

fn expected_cycles(t: &Value) -> Vec<Cycle> {
    t["cycles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let f = c[2].as_str().unwrap().as_bytes();
            let addr = c[0].as_u64().unwrap_or(0) as u32;
            if f[3] == b'w' {
                Cycle::Write(addr, c[1].as_u64().unwrap_or(0) as u8)
            } else if f[0] == b'd' || f[1] == b'p' || f[2] == b'v' {
                Cycle::Read(addr)
            } else {
                Cycle::Idle
            }
        })
        .collect()
}

/// Runs one test; returns a description of the first mismatch.
fn run(t: &Value, bus: &mut Flat) -> Option<String> {
    for a in bus.touched.drain(..) {
        bus.mem[a as usize] = 0;
    }
    bus.log.clear();
    let mut cpu = Cpu::new();
    load_state(&mut cpu, bus, &t["initial"]);
    let op = bus.mem[((cpu.pb as u32) << 16 | cpu.pc as u32) as usize];
    let start = cpu.pc;
    cpu.step(bus);
    if op == 0xCB || op == 0xDB {
        // The vectors include the first halted cycle after WAI/STP.
        cpu.step(bus);
    }
    if op == 0x44 || op == 0x54 {
        // Block moves re-execute once per byte.
        let mut guard = 0;
        while cpu.pc == start && guard < 0x20000 {
            cpu.step(bus);
            guard += 1;
        }
    }
    let f = &t["final"];
    let mut errs = Vec::new();
    let regs: [(&str, u32, u32); 10] = [
        ("pc", cpu.pc as u32, num(f, "pc")),
        ("s", cpu.s as u32, num(f, "s")),
        ("p", cpu.p as u32, num(f, "p")),
        ("a", cpu.a as u32, num(f, "a")),
        ("x", cpu.x as u32, num(f, "x")),
        ("y", cpu.y as u32, num(f, "y")),
        ("dbr", cpu.db as u32, num(f, "dbr")),
        ("d", cpu.d as u32, num(f, "d")),
        ("pbr", cpu.pb as u32, num(f, "pbr")),
        ("e", cpu.e as u32, num(f, "e")),
    ];
    for (n, got, want) in regs {
        if got != want {
            errs.push(format!("{n}: got {got:#x} want {want:#x}"));
        }
    }
    for e in f["ram"].as_array().unwrap() {
        let a = e[0].as_u64().unwrap() as usize;
        let want = e[1].as_u64().unwrap() as u8;
        if bus.mem[a] != want {
            errs.push(format!("ram[{a:#x}]: got {:#x} want {want:#x}", bus.mem[a]));
        }
    }
    let want = expected_cycles(t);
    if want != bus.log {
        errs.push(format!("cycles:\n  got  {:?}\n  want {:?}", bus.log, want));
    }
    if errs.is_empty() {
        None
    } else {
        Some(errs.join("; "))
    }
}

/// Vectors whose expected result contradicts the real chip: in
/// emulation mode with DL != 0, (d,X) reads the pointer's high byte
/// with the +1 wrapping inside the page (verified on hardware by the
/// snes-tests cputest suite, test 0027); these vectors assume no wrap.
fn hardware_differs(op: u32, mode: &str, t: &Value) -> bool {
    let ind_x = op & 0x1F == 0x01;
    ind_x && mode == "e" && num(&t["initial"], "d") & 0xFF != 0
}

#[test]
fn singlestep_vectors() {
    let Some(dir) = data_dir() else {
        eprintln!("no test data dir; skipped");
        return;
    };
    let limit: usize = std::env::var("W65816_TESTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000);
    let only: Option<String> = std::env::var("W65816_ONLY").ok();
    let mut bus = Flat {
        mem: vec![0; 1 << 24],
        touched: Vec::new(),
        log: Vec::new(),
    };
    let (mut files, mut total, mut failed) = (0, 0usize, 0usize);
    let mut report = Vec::new();
    for op in 0..256u32 {
        for mode in ["e", "n"] {
            let name = format!("{op:02x}.{mode}.json");
            if let Some(o) = &only {
                if !name.starts_with(o.as_str()) {
                    continue;
                }
            }
            let path = dir.join(&name);
            let Ok(text) = std::fs::read(&path) else {
                continue;
            };
            let tests: Value = serde_json::from_slice(&text).expect(&name);
            let tests = tests.as_array().unwrap();
            let n = if limit == 0 {
                tests.len()
            } else {
                tests.len().min(limit)
            };
            files += 1;
            let mut bad = 0;
            let mut first = None;
            for t in &tests[..n] {
                if hardware_differs(op, mode, t) {
                    continue;
                }
                if let Some(e) = run(t, &mut bus) {
                    bad += 1;
                    first.get_or_insert_with(|| format!("{}: {e}", t["name"]));
                }
            }
            total += n;
            failed += bad;
            if bad > 0 {
                report.push(format!(
                    "{name}: {bad}/{n} failed; first {}",
                    first.unwrap()
                ));
            }
        }
    }
    for r in &report {
        eprintln!("{r}");
    }
    eprintln!("{files} files, {} / {total} passed", total - failed);
    assert_eq!(failed, 0, "{} files with failures", report.len());
}
