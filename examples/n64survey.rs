//! `n64survey <dir> <frames>`: boot every N64 image in a folder (.z64,
//! .v64, .n64, .zip), flag load errors, panics, hangs (the frame took
//! the whole time limit) and blank screens; prints a line per game.
use aruannex::n64::N64;
use std::panic::AssertUnwindSafe;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(600);
    let mut paths: Vec<_> = std::fs::read_dir(&a[1])
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .as_deref(),
                Some("z64" | "v64" | "n64" | "zip")
            )
        })
        .collect();
    paths.sort();
    std::panic::set_hook(Box::new(|_| {}));
    for p in paths {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let t = std::time::Instant::now();
        let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut n = N64::load(&p)?;
            let mut stalled = 0;
            for _ in 0..frames {
                n.run_frame();
                n.take_audio();
                if n.last_frame_cycles >= 4 * 1_600_000 {
                    stalled += 1;
                }
            }
            let (px, _, _) = n.framebuffer();
            let lit = px.iter().filter(|&&v| v != 0).count();
            let colours = {
                let mut v: Vec<u32> = px.iter().copied().step_by(7).collect();
                v.sort_unstable();
                v.dedup();
                v.len()
            };
            let st = n.bus.stats;
            Ok::<_, String>(format!(
                "lit {:5.1}% colours {:4} vi-off-frames {} | pi {} si {} ai {} sp {} dp {} | pc {:08X}",
                lit as f64 * 100.0 / px.len() as f64,
                colours,
                stalled,
                st.pi_dmas,
                st.si_dmas,
                st.ai_buffers,
                st.sp_starts,
                st.dp_writes,
                n.cpu.pc as u32
            ))
        }));
        let el = t.elapsed().as_secs_f64();
        let line = match r {
            Ok(Ok(s)) => {
                let flag = if s.starts_with("lit   0.0%") {
                    "BLANK"
                } else {
                    "ok   "
                };
                format!("{flag} {s}")
            }
            Ok(Err(e)) => format!("LOAD  {e}"),
            Err(_) => "PANIC".to_string(),
        };
        println!("{:45} {line} ({el:.1}s)", &name[..name.len().min(45)]);
    }
}
