//! jsmolka's gba-tests on the whole machine (CPU, bus, BIOS, backup
//! chips): each ROM leaves the number of its first failing test in r12
//! (0 = all passed) and parks. The CPU-only ROMs (arm, thumb) and
//! FuzzARM run in `cpu/arm7tdmi/tests`. Skipped when the test data is
//! absent (`%LOCALAPPDATA%\AruanNEX\testdata\gba`, or `GBA_TEST_DATA`).

use std::path::PathBuf;

use aruannex::gba::Gba;

fn data() -> Option<PathBuf> {
    let base = std::env::var_os("GBA_TEST_DATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|l| PathBuf::from(l).join("AruanNEX").join("testdata").join("gba")))?;
    let d = base.join("gba-tests-master");
    d.is_dir().then_some(d)
}

#[test]
fn jsmolka_system_tests_pass() {
    let Some(dir) = data() else {
        eprintln!("skipped: GBA test data not found");
        return;
    };
    let roms = [
        "memory/memory.gba",
        "bios/bios.gba",
        "nes/nes.gba",
        "save/none.gba",
        "save/sram.gba",
        "save/flash64.gba",
        "save/flash128.gba",
        "arm/arm.gba",
        "thumb/thumb.gba",
    ];
    let mut failed = Vec::new();
    for r in roms {
        let mut g = Gba::load(&dir.join(r)).unwrap();
        for _ in 0..120 {
            g.run_frame();
        }
        // The Thumb suite reports in r7 (it can't reach r12 cheaply).
        let reg = if r.starts_with("thumb") { 7 } else { 12 };
        let code = g.cpu.reg(reg);
        eprintln!("{r}: {}", if code == 0 { "all tests passed".to_string() } else { format!("failed test {code}") });
        if code != 0 {
            failed.push((r, code));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
