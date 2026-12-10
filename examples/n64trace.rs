//! `n64trace <rom> <from-cycle> <count>`: disassemble the instructions
//! the CPU executes starting at a cycle count (with a few registers).
//! `STOP_AT=<hex pc>` starts tracing at the first time that PC runs.
use aruannex::n64::N64;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut n = N64::load(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    let from: u64 = a[2].parse().unwrap();
    let count: usize = a[3].parse().unwrap();
    let stop = std::env::var("STOP_AT")
        .ok()
        .map(|s| u64::from_str_radix(&s, 16).unwrap());
    // BEFORE=<n>: also print the n instructions that led to STOP_AT.
    let before: usize = std::env::var("BEFORE")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    let mut ring: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    loop {
        if before > 0 {
            let pc = n.cpu.pc;
            let w = n.peek32((pc as u32) & 0x1FFF_FFFF);
            ring.push_back(format!(
                "{:>10} {:08X}: {:08X} {:32} v0 {:X} v1 {:X} a0 {:X} a1 {:X} t0 {:X} t1 {:X}",
                n.bus.now,
                pc as u32,
                w,
                aruan_vr4300::disasm(w, pc),
                n.cpu.gpr[2],
                n.cpu.gpr[3],
                n.cpu.gpr[4],
                n.cpu.gpr[5],
                n.cpu.gpr[8],
                n.cpu.gpr[9]
            ));
            if ring.len() > before {
                ring.pop_front();
            }
        }
        let pc = n.cpu.pc as u32 as u64;
        if let Some(s) = stop {
            if pc == s & 0xFFFF_FFFF {
                for l in &ring {
                    println!("{l}");
                }
                println!("----");
                break;
            }
        } else if n.bus.now >= from {
            break;
        }
        if n.bus.now > 2_000_000_000 {
            println!("not reached");
            return;
        }
        n.step();
    }
    for _ in 0..count {
        let pc = n.cpu.pc;
        let pa = (pc as u32) & 0x1FFF_FFFF;
        let word = n.peek32(pa);
        let g = &n.cpu.gpr;
        println!(
            "{:>10} {:08X}: {:08X} {:32} v0 {:X} v1 {:X} a0 {:X} a1 {:X} t0 {:X} t1 {:X} t2 {:X} t3 {:X} s0 {:X} s1 {:X}",
            n.bus.now,
            pc as u32,
            word,
            aruan_vr4300::disasm(word, pc),
            g[2],
            g[3],
            g[4],
            g[5],
            g[8],
            g[9],
            g[10],
            g[11],
            g[16],
            g[17]
        );
        n.step();
    }
}
