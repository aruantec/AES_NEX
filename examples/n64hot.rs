//! `n64hot <rom> [frames]`: CPU PC histogram sampled at slice starts.
use aruannex::n64::N64;
use std::collections::HashMap;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut n = N64::load(std::path::Path::new(&a[1])).unwrap();
    n.idle_skip = false;
    let frames: u64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(600);
    for _ in 0..frames / 2 {
        n.run_frame();
    }
    n.pc_samples = Some(Vec::new());
    for _ in 0..frames / 2 {
        n.run_frame();
    }
    let v = n.pc_samples.take().unwrap();
    let mut h: HashMap<u64, u64> = HashMap::new();
    for &pc in &v {
        *h.entry(pc).or_default() += 1;
    }
    let mut e: Vec<_> = h.into_iter().collect();
    e.sort_by(|a, b| b.1.cmp(&a.1));
    for (pc, c) in e.iter().take(12) {
        let pa = n.cpu.virt_to_phys(*pc).unwrap_or(0);
        let mut dis = String::new();
        for i in -2i64..4 {
            let w = n.bus.read_word((pa as i64 + i * 4) as u32);
            dis += &format!(
                "\n      {:08X}: {}",
                pc.wrapping_add((i * 4) as u64) as u32,
                aruan_vr4300::disasm(w, pc.wrapping_add((i * 4) as u64))
            );
        }
        println!(
            "{:08X} {:5.1}%{}",
            *pc as u32,
            *c as f64 * 100.0 / v.len() as f64,
            dis
        );
    }
}
