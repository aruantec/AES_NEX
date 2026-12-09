//! `snestrace <rom> <frames>`: step a SNES game instruction by
//! instruction and print every change of NMITIMEN and the PCs the CPU
//! spent the most instructions at (spin loops) — a boot-hang probe.
use aruannex::snes::Snes;
use std::collections::HashMap;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut s = Snes::load(std::path::Path::new(&a[1])).unwrap();
    let frames: u64 = a[2].parse().unwrap();
    let mut last = s.bus.nmitimen;
    let mut hot: HashMap<u32, u64> = HashMap::new();
    // STOP_AT=<hex pc>: print the last 40 instructions before reaching it.
    let stop = std::env::var("STOP_AT").ok().and_then(|v| u32::from_str_radix(&v, 16).ok());
    let mut ring: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    while s.frame_count() < frames {
        let pc = (s.cpu.pb as u32) << 16 | s.cpu.pc as u32;
        if stop == Some(pc) {
            for l in &ring {
                println!("{l}");
            }
            println!("reached {pc:06X} at frame {} line {}", s.frame_count(), s.bus.line);
            return;
        }
        let c = &s.cpu;
        ring.push_back(format!(
            "{pc:06X} op {:02X} {:02X} {:02X} {:02X}  a {:04X} x {:04X} y {:04X} s {:04X} d {:04X} db {:02X} p {:02X} e {}",
            s.peek(pc), s.peek(pc + 1), s.peek(pc + 2), s.peek(pc + 3), c.a, c.x, c.y, c.s, c.d, c.db, c.p, c.e
        ));
        if ring.len() > 40 {
            ring.pop_front();
        }
        s.cpu.step(&mut s.bus);
        *hot.entry(pc).or_default() += 1;
        if s.bus.nmitimen != last {
            println!("frame {} line {} pc {pc:06X}: NMITIMEN {last:02X} -> {:02X}", s.frame_count(), s.bus.line, s.bus.nmitimen);
            last = s.bus.nmitimen;
        }
    }
    let mut v: Vec<_> = hot.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (pc, n) in v.iter().take(12) {
        println!("{pc:06X} x{n}");
    }
}
