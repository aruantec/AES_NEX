//! nestest in automation mode (PC = 0xC000): every instruction's
//! registers, CPU cycle and PPU position against the published log.

mod common;
use aruannex::nes::{cart::Cart, Nes};

#[test]
fn nestest_matches_the_reference_log() {
    let Some(dir) = common::roms() else {
        eprintln!("skipped: test ROMs not found");
        return;
    };
    let rom = std::fs::read(dir.join("other/nestest.nes")).unwrap();
    let log = std::fs::read_to_string(dir.join("other/nestest.log")).unwrap();
    let mut nes = Nes::new(Cart::parse(&rom, "nestest.nes").unwrap()).unwrap();
    nes.cpu.pc = 0xC000;
    for (n, line) in log.lines().enumerate() {
        let field = |k: &str| -> &str {
            let i = line.find(k).unwrap() + k.len();
            line[i..].split_whitespace().next().unwrap()
        };
        let want = format!(
            "{} A:{} X:{} Y:{} P:{} SP:{} CYC:{}",
            &line[..4],
            field("A:"),
            field("X:"),
            field("Y:"),
            field("P:"),
            field("SP:"),
            field("CYC:")
        );
        let c = &nes.cpu;
        let got = format!("{:04X} A:{:02X} X:{:02X} Y:{:02X} P:{:02X} SP:{:02X} CYC:{}", c.pc, c.a, c.x, c.y, c.p, c.s, c.cycles);
        assert_eq!(got, want, "line {}: {}", n + 1, line);
        let ppu = line.split("PPU:").nth(1).unwrap().split("CYC").next().unwrap();
        let mut it = ppu.split(',').map(|s| s.trim().parse::<i32>().unwrap());
        let (sl, dot) = (it.next().unwrap(), it.next().unwrap());
        assert_eq!((nes.bus.ppu.line, nes.bus.ppu.dot as i32), (sl, dot), "PPU position, line {}: {}", n + 1, line);
        nes.cpu.step(&mut nes.bus);
    }
    // The test's own result codes: 0x02 / 0x03 hold 0 when everything passed.
    assert_eq!((nes.peek(2), nes.peek(3)), (0, 0));
}
