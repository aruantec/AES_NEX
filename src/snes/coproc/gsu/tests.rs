use super::*;

/// A 64 KiB ROM with `code` at $00:8000, run until STOP.
fn gsu_with(code: &[u8]) -> Gsu {
    let mut rom = vec![0u8; 0x10000];
    rom[..code.len()].copy_from_slice(code);
    let mut g = Gsu::new(rom, 0x10000, 4, false);
    g.clsr = 1;
    g
}

fn run(code: &[u8]) -> Gsu {
    let mut g = gsu_with(code);
    go(&mut g, 0x8000);
    g
}

fn go(g: &mut Gsu, pc: u16) {
    g.r[15] = pc;
    g.start();
    for _ in 0..1_000_000 {
        if !g.go {
            return;
        }
        g.step();
    }
    panic!("GSU did not stop");
}

const STOP: [u8; 2] = [0x00, 0x01];

fn prog(parts: &[&[u8]]) -> Vec<u8> {
    let mut v: Vec<u8> = parts.concat();
    v.extend_from_slice(&STOP);
    v
}

fn iwt(r: u8, v: u16) -> Vec<u8> {
    vec![0xF0 | r, v as u8, (v >> 8) as u8]
}

#[test]
fn add_sub_flags() {
    let g = run(&prog(&[&iwt(0, 0x7FFF), &[0x3E, 0x51]]));
    assert_eq!(g.r[0], 0x8000);
    assert!(g.ov && g.s && !g.cy && !g.z);

    let g = run(&prog(&[&iwt(0, 0xFFFF), &iwt(1, 0x0001), &[0x51]]));
    assert_eq!(g.r[0], 0);
    assert!(g.cy && g.z && !g.ov && !g.s);

    // ADC adds the carry from the previous ADD.
    let g = run(&prog(&[
        &iwt(0, 0xFFFF),
        &[0x3E, 0x51],
        &iwt(0, 0x0010),
        &[0x3F, 0x52],
    ]));
    assert_eq!(g.r[0], 0x0013);

    let g = run(&prog(&[&iwt(0, 0x0000), &[0x3E, 0x61]]));
    assert_eq!(g.r[0], 0xFFFF);
    assert!(!g.cy && g.s && !g.ov);

    let g = run(&prog(&[&iwt(0, 0x8000), &iwt(1, 0x0001), &[0x61]]));
    assert_eq!(g.r[0], 0x7FFF);
    assert!(g.cy && g.ov && !g.s);

    // CMP sets flags only.
    let g = run(&prog(&[&iwt(0, 5), &iwt(1, 5), &[0x3F, 0x61]]));
    assert_eq!(g.r[0], 5);
    assert!(g.z && g.cy);

    // WITH r1: source and destination r1; MOVES flags.
    let g = run(&prog(&[&iwt(1, 0x0F0F), &[0x21, 0x3E, 0x71]]));
    assert_eq!(g.r[1], 0x0001);
    let g = run(&prog(&[&iwt(2, 0x0080), &[0x23, 0xB2]]));
    assert_eq!(g.r[3], 0x0080);
    assert!(g.ov && !g.s && !g.z);

    // Shifts: LSR / ASR / DIV2 / ROL / ROR.
    let g = run(&prog(&[&iwt(0, 0x8001), &[0x03]]));
    assert_eq!((g.r[0], g.cy), (0x4000, true));
    let g = run(&prog(&[&iwt(0, 0x8001), &[0x96]]));
    assert_eq!((g.r[0], g.cy), (0xC000, true));
    let g = run(&prog(&[&iwt(0, 0xFFFF), &[0x3D, 0x96]]));
    assert_eq!(g.r[0], 0);
    let g = run(&prog(&[
        &iwt(0, 0xFFFF),
        &[0x3E, 0x51],
        &iwt(0, 0x8000),
        &[0x04],
    ]));
    assert_eq!((g.r[0], g.cy), (0x0001, true));
    let g = run(&prog(&[&iwt(0, 0x0001), &[0x97]]));
    assert_eq!((g.r[0], g.cy), (0x0000, true));

    // MERGE.
    let g = run(&prog(&[&iwt(7, 0x12FF), &iwt(8, 0x3400), &[0x70]]));
    assert_eq!(g.r[0], 0x1234);
}

#[test]
fn multiplies() {
    // MULT: signed 8x8.
    let g = run(&prog(&[&iwt(0, 0x00FE), &iwt(1, 0x0003), &[0x81]]));
    assert_eq!(g.r[0], 0xFFFA);
    // UMULT.
    let g = run(&prog(&[&iwt(0, 0x00FE), &iwt(1, 0x0003), &[0x3D, 0x81]]));
    assert_eq!(g.r[0], 0x02FA);
    // MULT #n / UMULT #n.
    let g = run(&prog(&[&iwt(0, 0x00FF), &[0x3E, 0x85]]));
    assert_eq!(g.r[0], 0xFFFB);
    let g = run(&prog(&[&iwt(0, 0x00FF), &[0x3F, 0x85]]));
    assert_eq!(g.r[0], 0x04FB);
    // FMULT: (Sreg * R6) >> 16, CY = bit 15 of the product.
    let g = run(&prog(&[&iwt(0, 0x4000), &iwt(6, 0x4000), &[0x9F]]));
    assert_eq!((g.r[0], g.cy), (0x1000, false));
    let g = run(&prog(&[&iwt(0, 0xFFFF), &iwt(6, 0x0002), &[0x9F]]));
    assert_eq!((g.r[0], g.cy, g.s), (0xFFFF, true, true));
    // LMULT: low word to R4.
    let g = run(&prog(&[&iwt(0, 0xFFFF), &iwt(6, 0x0002), &[0x3D, 0x9F]]));
    assert_eq!((g.r[0], g.r[4]), (0xFFFF, 0xFFFE));
    // The slow multiplier costs more time than the fast one.
    let code = prog(&[&iwt(0, 0x1234), &iwt(6, 0x5678), &[0x9F; 8]]);
    let mut slow = gsu_with(&code);
    go(&mut slow, 0x8000);
    let mut fast = gsu_with(&code);
    fast.cfgr = CFGR_FAST_MUL;
    go(&mut fast, 0x8000);
    assert!(slow.clock > fast.clock);
}

#[test]
fn branch_delay_slot() {
    // ibt r0,#0; bra +2; inc r0 (delay, runs); inc r0 (skipped); stop
    let g = run(&prog(&[&[0xA0, 0x00, 0x05, 0x02, 0xD0, 0xD0]]));
    assert_eq!(g.r[0], 1);
    // An untaken branch runs everything.
    let g = run(&prog(&[&[0xA0, 0x00, 0x09, 0x02, 0xD0, 0xD0]]));
    assert_eq!(g.r[0], 2);
    // LOOP with its delay slot: r12 = 4, body = inc r0, delay = inc r1.
    // iwt r12,#4; ibt r0,#0; ibt r1,#0; move r13,r15; inc r0; loop; inc r1
    let g = run(&prog(&[
        &iwt(12, 4),
        &[0xA0, 0, 0xA1, 0, 0x2F, 0x1D, 0xD0, 0x3C, 0xD1],
    ]));
    assert_eq!((g.r[0], g.r[1], g.r[12]), (4, 4, 0));
    // JMP via IWT r15 executes the next byte before landing.
    let mut code = prog(&[&iwt(15, 0x8010), &[0xD0, 0xD0, 0xD0]]);
    code.resize(0x10, 0x01);
    code.extend_from_slice(&[0xD1, 0x00, 0x01]);
    let g = run(&code);
    assert_eq!((g.r[0], g.r[1]), (1, 1));
    // LINK: R11 = address of the instruction after LINK + n.
    let g = run(&prog(&[&[0x01, 0x94]]));
    assert_eq!(g.r[11], 0x8002 + 4);
    // Reading R15 gives the address of the next instruction.
    let g = run(&prog(&[&[0x01, 0x01, 0x2F, 0x10]]));
    assert_eq!(g.r[0], 0x8004);
    // After STOP, R15 points past the delay-slot byte.
    assert_eq!(g.r[15], 0x8006);
}

#[test]
fn cache_fills_on_execution() {
    // cache; then sixteen nops and stop.
    let mut code = vec![0x01; 0x10];
    code[0] = 0x02;
    code.extend_from_slice(&[0xD0, 0xD0, 0x00, 0x01]);
    let mut g = gsu_with(&code);
    go(&mut g, 0x8000);
    assert_eq!(g.cbr, 0x8000);
    assert_eq!(g.cache_valid, 0b11);
    assert_eq!(&g.cache[..0x14], &code[..0x14]);
    assert_eq!(g.r[0], 2);
    // A second run from the cache is faster than the first.
    let t0 = g.clock;
    go(&mut g, 0x8001);
    let cached = g.clock - t0;
    let mut cold = gsu_with(&code);
    cold.cbr = 0x8000;
    let t0 = cold.clock;
    go(&mut cold, 0x8001);
    assert!(cached < cold.clock - t0);
    assert_eq!(g.r[0], 4);

    // S-CPU cache upload: the last byte of a line marks it valid.
    let mut g = gsu_with(&[]);
    let rom: [u8; 0] = [];
    let mut sram: [u8; 0] = [];
    let mut mem = CartMem {
        rom: &rom,
        sram: &mut sram,
    };
    g.write(0x3030, 0x00, &mut mem);
    for (i, b) in [0xA0, 0x07, 0x00, 0x01]
        .iter()
        .chain([0x01; 12].iter())
        .enumerate()
    {
        g.write(0x3100 + i as u32, *b, &mut mem);
    }
    assert_eq!(g.cache_valid, 1);
    g.write(0x301E, 0x00, &mut mem);
    g.write(0x301F, 0x00, &mut mem);
    let end = g.clock + 100_000;
    g.catch_up(end, &mut mem);
    assert!(!g.go);
    assert_eq!(g.r[0], 7);
}

#[test]
fn rom_buffer() {
    let mut code = prog(&[
        &iwt(14, 0x8040),
        &[0xEF, 0x12, 0xEF, 0xDE, 0x3D, 0xEF, 0x13, 0x3F, 0xEF],
    ]);
    code.resize(0x40, 0);
    code.extend_from_slice(&[0xAB, 0xCD]);
    let g = run(&code);
    assert_eq!((g.r[0], g.r[2], g.r[3]), (0xCDAB, 0x00AB, 0xFFCD));
    // GETC loads COLR; ROMB switches the bank the buffer reads.
    let mut code = prog(&[&[0xA0, 0x01, 0x3F, 0xDF], &iwt(14, 0x8000), &[0xDF]]);
    code.resize(0x10000, 0);
    let mut rom = code.clone();
    rom.resize(0x20000, 0);
    rom[0x8000] = 0x5A;
    let mut g = Gsu::new(rom, 0x10000, 4, false);
    go(&mut g, 0x8000);
    assert_eq!((g.rombr, g.colr), (1, 0x5A));
}

#[test]
fn ram_loads_and_stores() {
    // iwt r1,#$1234; sm ($0100),r1; lm r2,($0100); ibt r3,#$20; with r1 ... stb (r3)
    let g = run(&prog(&[
        &iwt(1, 0x1234),
        &[0x3E, 0xF1, 0x00, 0x01],
        &[0x3D, 0xF2, 0x00, 0x01],
        &[0xA3, 0x20, 0xB1, 0x3D, 0x33],
        &[0xA4, 0x40, 0x3E, 0xA1, 0x20, 0x3D, 0xA5, 0x20],
    ]));
    assert_eq!(&g.ram[0x100..0x102], &[0x34, 0x12]);
    assert_eq!(g.r[2], 0x1234);
    assert_eq!(g.ram[0x20], 0x34);
    // SMS stores at k*2; LMS reloads.
    assert_eq!(&g.ram[0x40..0x42], &[0x34, 0x12]);
    assert_eq!(g.r[5], 0x1234);
}

/// Independent decode of one pixel from a planar character screen.
fn pixel_at(g: &Gsu, x: usize, y: usize, bpp: usize, rows: Option<usize>) -> u8 {
    let ch = match rows {
        Some(r) => (x / 8) * r + y / 8,
        None => (y / 128) * 512 + (x / 128) * 256 + ((y / 8) % 16) * 16 + (x / 8) % 16,
    };
    let base = g.scbr as usize * 1024 + ch * bpp * 8 + (y % 8) * 2;
    let mut c = 0;
    for p in 0..bpp {
        let a = base + (p / 2) * 16 + (p % 2);
        c |= ((g.ram[a] >> (7 - x % 8)) & 1) << p;
    }
    c
}

#[test]
fn plot_writes_bitplanes_in_every_mode() {
    let modes: [(u8, Option<usize>); 4] = [
        (0x00, Some(16)),
        (0x04, Some(20)),
        (0x20, Some(24)),
        (0x24, None),
    ];
    for (md, bpp) in [(0u8, 2usize), (1, 4), (3, 8)] {
        for &(ht, rows) in &modes {
            let mut g = gsu_with(&[]);
            g.scmr = md | ht;
            g.scbr = 2;
            g.por = 0x01;
            let mask = ((1u16 << bpp) - 1) as u8;
            let pts: Vec<(u8, u8)> = vec![
                (0, 0),
                (1, 0),
                (7, 0),
                (8, 0),
                (9, 3),
                (130, 140),
                (255, 191),
                (17, 100),
                (100, 17),
                (3, 9),
            ];
            for (i, &(x, y)) in pts.iter().enumerate() {
                if rows.is_some() && y as usize >= rows.unwrap() * 8 {
                    continue;
                }
                g.colr = (0x5B_u8.wrapping_mul(i as u8 + 1)) & mask | 1;
                g.r[1] = x as u16;
                g.r[2] = y as u16;
                g.plot();
                assert_eq!(g.r[1], x as u16 + 1, "PLOT advances R1");
            }
            g.plot_flush();
            for (i, &(x, y)) in pts.iter().enumerate() {
                if rows.is_some() && y as usize >= rows.unwrap() * 8 {
                    continue;
                }
                let want = (0x5B_u8.wrapping_mul(i as u8 + 1)) & mask | 1;
                assert_eq!(
                    pixel_at(&g, x as usize, y as usize, bpp, rows),
                    want,
                    "bpp {bpp} ht {ht:02X} at ({x},{y})"
                );
                g.r[1] = x as u16;
                g.r[2] = y as u16;
                assert_eq!(g.rpix(), want);
            }
            // Untouched neighbours stay 0.
            assert_eq!(pixel_at(&g, 2, 0, bpp, rows), 0);
        }
    }
}

#[test]
fn plot_transparency_dither_and_obj_flag() {
    let mut g = gsu_with(&[]);
    g.scmr = 0x01; // 4bpp, 128 high
    g.ram.iter_mut().for_each(|b| *b = 0xFF);
    // Transparent: color 0 leaves RAM alone.
    g.colr = 0x00;
    g.r[1] = 4;
    g.r[2] = 4;
    g.plot();
    g.plot_flush();
    assert_eq!(pixel_at(&g, 4, 4, 4, Some(16)), 15);
    // Opaque color 0 writes, merging into the existing row.
    g.por = 0x01;
    g.r[1] = 4;
    g.plot();
    g.plot_flush();
    assert_eq!(pixel_at(&g, 4, 4, 4, Some(16)), 0);
    assert_eq!(pixel_at(&g, 5, 4, 4, Some(16)), 15);
    // Dither: odd (x^y) takes the high nibble.
    g.por = 0x03;
    g.colr = 0x93;
    g.r[1] = 0;
    g.r[2] = 0;
    g.plot();
    g.plot();
    g.plot_flush();
    assert_eq!(pixel_at(&g, 0, 0, 4, Some(16)), 3);
    assert_eq!(pixel_at(&g, 1, 0, 4, Some(16)), 9);
    // POR.OBJ forces the OBJ layout.
    let mut g = gsu_with(&[]);
    g.scmr = 0x00;
    g.por = 0x11;
    g.colr = 2;
    g.r[1] = 200;
    g.r[2] = 150;
    g.plot();
    g.plot_flush();
    assert_eq!(pixel_at(&g, 200, 150, 2, None), 2);
    // COLOR with the high-nibble option.
    let mut g = gsu_with(&prog(&[&[0xA0, 0x04, 0x3D, 0x4E, 0xA0, 0xB0, 0x4E]]));
    go(&mut g, 0x8000);
    assert_eq!(g.colr, 0x0B);
}

#[test]
fn stop_raises_irq_unless_masked() {
    let rom_dummy: [u8; 0] = [];
    let mut sram: [u8; 0] = [];
    let mut g = run(&STOP);
    assert!(g.irq() && g.sfr() & sfr::IRQ != 0);
    let mut mem = CartMem {
        rom: &rom_dummy,
        sram: &mut sram,
    };
    assert_eq!(g.read(0x3031, &mut mem), Some(0x80));
    assert!(!g.irq());
    assert_eq!(g.read(0x3031, &mut mem), Some(0x00));

    let mut g = gsu_with(&STOP);
    g.cfgr = CFGR_IRQ_MASK;
    go(&mut g, 0x8000);
    assert!(!g.irq());
    assert!(g.sfr() & sfr::IRQ != 0);
}

#[test]
fn cpu_side_lockouts() {
    let rom_dummy: [u8; 0] = [];
    let mut sram: [u8; 0] = [];
    let mut mem = CartMem {
        rom: &rom_dummy,
        sram: &mut sram,
    };
    // bra -2 (spin) forever.
    let mut g = gsu_with(&[0x05, 0xFE, 0x01]);
    g.ram[0x10] = 0x77;
    g.scmr = SCMR_RON | SCMR_RAN;
    assert_eq!(g.read(0x00_8000, &mut mem), Some(0x05));
    assert_eq!(g.read(0x70_0010, &mut mem), Some(0x77));
    assert_eq!(g.read(0x00_6010, &mut mem), Some(0x77));
    g.write(0x301E, 0x00, &mut mem);
    g.write(0x301F, 0x80, &mut mem);
    g.catch_up(g.clock + 1000, &mut mem);
    assert!(g.go);
    assert_eq!(g.read(0x00_FFEA, &mut mem), Some(0x08));
    assert_eq!(g.read(0x00_FFEE, &mut mem), Some(0x0C));
    assert_eq!(g.read(0x00_FFEF, &mut mem), Some(0x01));
    assert_eq!(g.read(0x70_0010, &mut mem), Some(0x00));
    // Clearing GO stops it and frees the buses.
    g.write(0x3030, 0x00, &mut mem);
    assert!(!g.go);
    assert_eq!(g.read(0x00_FFEA, &mut mem), Some(0x00));
    assert_eq!(g.read(0x40_0000, &mut mem), Some(0x05));
    assert_eq!(g.read(0x70_0010, &mut mem), Some(0x77));
    assert_eq!(g.read(0x00_303B, &mut mem), Some(4));
}

#[test]
fn save_load_round_trip() {
    // A long loop, interrupted halfway.
    let code = prog(&[&iwt(12, 3000), &[0x2F, 0x1D, 0xD0, 0x4C, 0x3C, 0xD1]]);
    let mut a = gsu_with(&code);
    a.scmr = 0x01 | SCMR_RON | SCMR_RAN;
    a.por = 1;
    a.colr = 5;
    a.r[15] = 0x8000;
    a.start();
    let t = a.clock + 20_000;
    a.run_to(t);
    assert!(a.go);
    let mut w = Writer::new();
    a.save(&mut w);
    let mut b = gsu_with(&code);
    b.load(&mut Reader::new(&w.buf)).unwrap();
    let end = a.clock + 10_000_000;
    a.run_to(end);
    b.run_to(end);
    assert!(!a.go && !b.go);
    assert_eq!(a.r, b.r);
    assert_eq!(a.ram, b.ram);
    assert_eq!(a.clock, b.clock);
    assert_eq!(a.r[0], 3000);
}

#[test]
fn waits_for_rom_ownership() {
    let mut g = gsu_with(&prog(&[&[0xA0, 0x09]]));
    g.r[15] = 0x8000;
    g.start();
    let t = g.clock + 10_000;
    g.run_to(t);
    assert!(g.go && g.r[0] == 0, "no ROM access without RON");
    g.scmr = SCMR_RON;
    let t = g.clock + 10_000;
    g.run_to(t);
    assert!(!g.go);
    assert_eq!(g.r[0], 9);
}
