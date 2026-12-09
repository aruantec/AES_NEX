//! SingleStepTests spc700 (v1): per-opcode JSON vectors with the initial
//! and final state and every bus cycle. Data lives outside the repo:
//! `%LOCALAPPDATA%/AruanNEX/testdata/spc700/spc700-main/v1/XX.json`
//! (override with `SPC700_TESTS_DIR`). `SPC700_TESTS_PER_FILE` caps the
//! vectors run per opcode (default 1000 = all).

use aruannex_spc700::{Bus, Cpu};
use serde_json::Value;
use std::path::PathBuf;

#[derive(Debug, PartialEq)]
enum Cycle {
    Read(u16, Option<u8>),
    Write(u16, u8),
    Idle,
}

struct Mem {
    ram: Vec<u8>,
    log: Vec<Cycle>,
}

impl Bus for Mem {
    fn read(&mut self, a: u16) -> u8 {
        let v = self.ram[a as usize];
        self.log.push(Cycle::Read(a, Some(v)));
        v
    }
    fn write(&mut self, a: u16, v: u8) {
        self.ram[a as usize] = v;
        self.log.push(Cycle::Write(a, v));
    }
    fn idle(&mut self) {
        self.log.push(Cycle::Idle);
    }
}

fn data_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("SPC700_TESTS_DIR") {
        return Some(d.into());
    }
    let base = std::env::var("LOCALAPPDATA").ok()?;
    let d = PathBuf::from(base).join("AruanNEX/testdata/spc700/spc700-main/v1");
    d.is_dir().then_some(d)
}

fn reg(s: &Value, k: &str) -> u16 {
    s[k].as_u64().unwrap() as u16
}

fn expected_cycles(t: &Value) -> Vec<Cycle> {
    t["cycles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let a = c[0].as_u64().map(|v| v as u16);
            let v = c[1].as_u64().map(|v| v as u8);
            match c[2].as_str().unwrap() {
                "read" => Cycle::Read(a.unwrap(), v),
                "write" => Cycle::Write(a.unwrap(), v.unwrap()),
                _ => Cycle::Idle,
            }
        })
        .collect()
}

/// Returns an error description, or None on a pass.
fn run_one(t: &Value, mem: &mut Mem) -> Option<String> {
    let init = &t["initial"];
    let fin = &t["final"];
    mem.ram.fill(0);
    mem.log.clear();
    for e in init["ram"].as_array().unwrap() {
        mem.ram[e[0].as_u64().unwrap() as usize] = e[1].as_u64().unwrap() as u8;
    }
    let mut cpu = Cpu::new();
    cpu.pc = reg(init, "pc");
    cpu.a = reg(init, "a") as u8;
    cpu.x = reg(init, "x") as u8;
    cpu.y = reg(init, "y") as u8;
    cpu.sp = reg(init, "sp") as u8;
    cpu.psw = reg(init, "psw") as u8;
    let want = expected_cycles(t);
    while mem.log.len() < want.len() {
        cpu.step(mem);
    }
    let mut errs = Vec::new();
    let got = (cpu.a, cpu.x, cpu.y, cpu.sp, cpu.psw, cpu.pc);
    let exp = (
        reg(fin, "a") as u8,
        reg(fin, "x") as u8,
        reg(fin, "y") as u8,
        reg(fin, "sp") as u8,
        reg(fin, "psw") as u8,
        reg(fin, "pc"),
    );
    if got != exp {
        errs.push(format!(
            "regs a,x,y,sp,psw,pc got {got:02X?} want {exp:02X?}"
        ));
    }
    for e in fin["ram"].as_array().unwrap() {
        let a = e[0].as_u64().unwrap() as usize;
        let v = e[1].as_u64().unwrap() as u8;
        if mem.ram[a] != v {
            errs.push(format!("ram[{a:04X}] = {:02X} want {v:02X}", mem.ram[a]));
        }
    }
    let same = mem.log.len() == want.len()
        && mem.log.iter().zip(&want).all(|(g, w)| match (g, w) {
            (Cycle::Read(ga, _), Cycle::Read(wa, None)) => ga == wa,
            _ => g == w,
        });
    if !same {
        errs.push(format!("cycles got {:?}\n   want {:?}", mem.log, want));
    }
    (!errs.is_empty()).then(|| errs.join("; "))
}

#[test]
fn singlestep_spc700() {
    let Some(dir) = data_dir() else {
        eprintln!("spc700 SingleStepTests not found; skipping");
        return;
    };
    let per_file: usize = std::env::var("SPC700_TESTS_PER_FILE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let mut mem = Mem {
        ram: vec![0; 0x10000],
        log: Vec::new(),
    };
    let (mut total, mut failed) = (0usize, 0usize);
    let mut bad_ops = Vec::new();
    for op in 0..256 {
        let path = dir.join(format!("{op:02x}.json"));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let tests: Value = serde_json::from_str(&text).unwrap();
        let mut op_fail = 0;
        for t in tests.as_array().unwrap().iter().take(per_file) {
            total += 1;
            if let Some(e) = run_one(t, &mut mem) {
                if op_fail < 2 {
                    eprintln!("{} {}: {e}", t["name"], t["initial"]);
                }
                op_fail += 1;
            }
        }
        if op_fail > 0 {
            bad_ops.push(format!("{op:02X}({op_fail})"));
            failed += op_fail;
        }
    }
    eprintln!("spc700: {}/{} passed", total - failed, total);
    assert!(failed == 0, "failing opcodes: {}", bad_ops.join(" "));
}
