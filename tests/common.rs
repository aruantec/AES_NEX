//! Shared helpers for the test-ROM suites.
#![allow(dead_code)]

use std::path::PathBuf;

/// The public NES test-ROM collection, if present
/// (`NES_TEST_ROMS`, else %LOCALAPPDATA%/AruanNEX/testdata/nes-test-roms-master).
pub fn roms() -> Option<PathBuf> {
    let p = std::env::var_os("NES_TEST_ROMS").map(PathBuf::from).or_else(|| {
        std::env::var_os("LOCALAPPDATA").map(|l| PathBuf::from(l).join("AruanNEX/testdata/nes-test-roms-master"))
    })?;
    p.is_dir().then_some(p)
}

/// Run a test ROM that reports through 0x6000 (status, signature
/// DE B0 61, text from 0x6004; 0x81 = press reset). Returns the final
/// status (0 = passed) and text, or None on timeout.
pub fn run_6000(path: &std::path::Path, max_frames: u64) -> (Option<u8>, String) {
    let mut nes = aruannex::nes::Nes::load(path).unwrap();
    let mut reset_at = None;
    let mut started = false;
    for f in 0..max_frames {
        nes.run_frame();
        if (nes.peek(0x6001), nes.peek(0x6002), nes.peek(0x6003)) != (0xDE, 0xB0, 0x61) {
            continue;
        }
        match nes.peek(0x6000) {
            0x80 => started = true,
            0x81 => match reset_at {
                None => reset_at = Some(f + 6),
                Some(t) if f >= t => {
                    nes.reset();
                    reset_at = None;
                }
                _ => {}
            },
            st if started || f > 2 => {
                let text: String = (0x6004..0x7000u16).map(|a| nes.peek(a)).take_while(|&c| c != 0).map(|c| c as char).collect();
                return (Some(st), text);
            }
            _ => {}
        }
    }
    (None, "timeout".into())
}
