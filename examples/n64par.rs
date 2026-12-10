//! `n64par <rom> [instances] [frames] [rounds]`: run several N64
//! instances of one game in parallel threads (as a host running two
//! sessions at once does), alternating upscale factors, saving and
//! loading states and dropping the instances every round. Checks that
//! each instance's picture/state digest matches a lone run of the same
//! configuration (shared state between instances would show here).
use aruannex::n64::N64;
use std::path::PathBuf;

fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
    }
    h
}

fn run(rom: &PathBuf, up: u32, frames: u64) -> (u64, u64) {
    let mut n = N64::load(rom).unwrap();
    n.set_upscale(up);
    n.set_pipelined_scan_out(false);
    for f in 0..frames {
        n.run_frame();
        n.take_audio();
        if f == frames / 2 {
            // A state round trip mid-run.
            let s = n.save_state();
            n.load_state(&s).unwrap();
        }
    }
    let (px, _, _) = n.framebuffer();
    let bytes: Vec<u8> = px.iter().flat_map(|p| p.to_le_bytes()).collect();
    (fnv(&bytes), fnv(&n.save_state()))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rom = PathBuf::from(&a[1]);
    let k: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(2);
    let frames: u64 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(300);
    let rounds: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(3);
    let ups: Vec<u32> = (0..k).map(|i| [1, 2, 4][i % 3]).collect();
    // Native picture and state of each configuration on its own. The
    // state digest only depends on emulation, the picture on the scale.
    let want: Vec<(u64, u64)> = ups.iter().map(|&u| run(&rom, u, frames)).collect();
    for r in 0..rounds {
        let got: Vec<(u64, u64)> = std::thread::scope(|s| {
            let hs: Vec<_> = ups
                .iter()
                .map(|&u| {
                    let rom = &rom;
                    s.spawn(move || run(rom, u, frames))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let ok = g.1 == w.1;
            println!(
                "round {r} instance {i} x{}: state {} picture {}",
                ups[i],
                if ok { "same" } else { "DIFFERS" },
                if g.0 == w.0 { "same" } else { "differs" }
            );
        }
    }
    println!(
        "live helpers after drop: {}",
        aruannex::n64::threads::live_helpers()
    );
}
