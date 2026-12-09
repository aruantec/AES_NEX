//! `testrom <rom.nes>...`: run test ROMs that report through 0x6000
//! (status byte, signature DE B0 61, text from 0x6004) and print the
//! verdict of each.
use aruannex::nes::Nes;
use std::path::Path;

/// (status, text) once the ROM finished; None on timeout.
pub fn run(path: &Path, max_frames: u64) -> (Option<u8>, String) {
    let mut nes = match Nes::load(path) {
        Ok(n) => n,
        Err(e) => return (None, e),
    };
    let mut reset_at = None;
    let mut started = false;
    for f in 0..max_frames {
        nes.run_frame();
        let sig = (nes.peek(0x6001), nes.peek(0x6002), nes.peek(0x6003)) == (0xDE, 0xB0, 0x61);
        if !sig {
            continue;
        }
        let st = nes.peek(0x6000);
        if st == 0x80 {
            started = true;
            continue;
        }
        if st == 0x81 {
            // The test asks for a reset press; give it ~6 frames.
            match reset_at {
                None => reset_at = Some(f + 6),
                Some(t) if f >= t => {
                    nes.reset();
                    reset_at = None;
                }
                _ => {}
            }
            continue;
        }
        if started || f > 2 {
            let mut text = String::new();
            for a in 0x6004..0x7000u16 {
                let c = nes.peek(a);
                if c == 0 {
                    break;
                }
                text.push(c as char);
            }
            return (Some(st), text);
        }
    }
    (None, "timeout".into())
}

fn main() {
    for p in std::env::args().skip(1) {
        let (st, text) = run(Path::new(&p), 3000);
        let name = Path::new(&p).file_name().unwrap().to_string_lossy().into_owned();
        let verdict = match st {
            Some(0) => "PASS".to_string(),
            Some(s) => format!("FAIL {s}"),
            None => "TIMEOUT".to_string(),
        };
        println!("{verdict:8} {name}: {}", text.trim().replace('\n', " | "));
    }
}
