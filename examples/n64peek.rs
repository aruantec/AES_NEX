//! `n64peek <rom> <frames> <hex paddr>...`: run, then print words.
use aruannex::n64::N64;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut n = N64::load(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    let frames: u64 = a[2].parse().unwrap();
    for _ in 0..frames {
        n.run_frame();
    }
    for s in &a[3..] {
        let (addr, cnt) = s
            .split_once(':')
            .map(|(x, c)| (x, c.parse().unwrap()))
            .unwrap_or((s, 1usize));
        let p = u32::from_str_radix(addr, 16).unwrap();
        let words: Vec<String> = (0..cnt)
            .map(|i| format!("{:08X}", n.peek32(p + i as u32 * 4)))
            .collect();
        println!("{p:08X}: {}", words.join(" "));
    }
}
