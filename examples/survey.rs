//! `survey <dir> <frames>`: boot every .nes in a folder headless (start
//! pressed now and then) and report load errors, panics, CPU jams and
//! blank screens — the games worth a closer look.
use aruannex::nes::{button, Inputs, Nes};
use std::collections::HashSet;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a[2].parse().unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&a[1]).unwrap().flatten().map(|e| e.path()).collect();
    files.sort();
    let (mut ok, mut bad) = (0, 0);
    for p in files {
        if p.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()) != Some("nes".into()) {
            continue;
        }
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        let r = std::panic::catch_unwind(|| {
            let mut nes = match Nes::load(&p) {
                Ok(n) => n,
                Err(e) => return format!("LOAD  {e}"),
            };
            for f in 0..frames {
                let start = f % 120 >= 100 && f % 120 < 108;
                nes.set_inputs(Inputs { p1: if start { button::START } else { 0 }, p2: 0 });
                nes.run_frame();
                if nes.cpu.jammed {
                    return format!("JAM   mapper {} at frame {f} pc {:04X}", nes.cart_mapper, nes.cpu.pc);
                }
            }
            let colours: HashSet<u32> = nes.framebuffer().iter().copied().collect();
            if colours.len() <= 1 {
                return format!("BLANK mapper {}", nes.cart_mapper);
            }
            String::new()
        });
        let msg = match r {
            Ok(m) => m,
            Err(e) => format!("PANIC {}", e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()),
        };
        if msg.is_empty() {
            ok += 1;
        } else {
            bad += 1;
            println!("{msg:60} {name}");
        }
    }
    println!("ok {ok}, flagged {bad}");
}
