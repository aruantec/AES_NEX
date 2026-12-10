//! `n64equiv <dir|rom> [frames] [every]`: run each game in the
//! reference configuration (in-line RDP, idle loops executed, RSP
//! interpreted instruction by instruction) and the
//! fast one, compare the picture and the savestate every `every` frames.
use aruannex::n64::N64;
use std::path::{Path, PathBuf};

fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
    }
    h
}

fn trace(
    p: &Path,
    frames: u64,
    every: u64,
    fast: bool,
) -> Result<(Vec<(u64, u64, u64)>, f64), String> {
    let mut n = N64::load(p)?;
    n.idle_skip = fast;
    n.set_rdp_threaded(fast);
    n.bus.rsp.set_fast(fast);
    let t = std::time::Instant::now();
    let mut out = Vec::new();
    for f in 1..=frames {
        n.run_frame();
        n.take_audio();
        if f % every == 0 {
            let (px, _, _) = n.framebuffer();
            let bytes: Vec<u8> = px.iter().flat_map(|p| p.to_le_bytes()).collect();
            out.push((f, fnv(&bytes), fnv(&n.save_state())));
        }
    }
    Ok((out, t.elapsed().as_secs_f64()))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(600);
    let every: u64 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(60);
    let root = PathBuf::from(&a[1]);
    let mut roms: Vec<PathBuf> = if root.is_dir() {
        std::fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("z64"))
            })
            .collect()
    } else {
        vec![root]
    };
    roms.sort();
    let mut bad = 0;
    for p in &roms {
        let name = p.file_stem().unwrap().to_string_lossy();
        let r = trace(p, frames, every, false);
        let f = trace(p, frames, every, true);
        match (r, f) {
            (Ok((r, tr)), Ok((f, tf))) => {
                let first = r.iter().zip(&f).find(|(a, b)| a != b).map(|(a, _)| a.0);
                match first {
                    None => println!("same  {name} ({tr:.1}s -> {tf:.1}s)"),
                    Some(fr) => {
                        bad += 1;
                        println!("DIFF  {name} first at frame {fr}")
                    }
                }
            }
            (Err(e), _) | (_, Err(e)) => println!("skip  {name}: {e}"),
        }
    }
    std::process::exit(if bad > 0 { 1 } else { 0 });
}
