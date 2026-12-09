use super::*;
use crate::snes::Snes;
use crate::snes::cart::{Map, test_image};

/// A LoROM SA-1 cartridge (map mode $23, chip $35) with 8 KiB BW-RAM.
fn image(size: usize) -> Vec<u8> {
    let mut rom = test_image(Map::LoRom, size, 0x35, 0x03);
    rom[0x7FD5] = 0x23;
    rom
}

fn cart_of(rom: Vec<u8>) -> Cart {
    let c = Cart::parse(&rom, "sa1.sfc").unwrap();
    assert_eq!(c.chip, crate::snes::cart::Chip::Sa1);
    c
}

fn put(rom: &mut [u8], off: usize, code: &[u8]) {
    rom[off..off + code.len()].copy_from_slice(code);
}

struct Rig {
    sa1: Sa1,
    rom: Vec<u8>,
    sram: Vec<u8>,
}

impl Rig {
    fn new(rom: Vec<u8>) -> Self {
        let cart = cart_of(rom);
        let sram = vec![0; cart.sram];
        Self { sa1: Sa1::new(&cart), rom: cart.rom, sram }
    }
    fn r(&mut self, addr: u32) -> u8 {
        let mut m = CartMem { rom: &self.rom, sram: &mut self.sram };
        self.sa1.read(addr, &mut m).unwrap_or(0xEE)
    }
    fn w(&mut self, addr: u32, v: u8) {
        let mut m = CartMem { rom: &self.rom, sram: &mut self.sram };
        self.sa1.write(addr, v, &mut m);
    }
    /// SA-1 side register write (as the SA-1 CPU would).
    fn cw(&mut self, reg: u16, v: u8) {
        let mut m = CartMem { rom: &self.rom, sram: &mut self.sram };
        self.sa1.hw.sa1_reg_write(reg, v, &mut m);
    }
    fn cr(&mut self, reg: u16) -> u8 {
        let mut m = CartMem { rom: &self.rom, sram: &mut self.sram };
        self.sa1.hw.sa1_reg_read(reg, &mut m)
    }
    fn run_to(&mut self, master: u64) {
        let mut m = CartMem { rom: &self.rom, sram: &mut self.sram };
        self.sa1.catch_up(master, &mut m);
    }
    /// Point CRV at `pc` and release the SA-1 from reset.
    fn start(&mut self, pc: u16, msg: u8) {
        self.w(0x2203, pc as u8);
        self.w(0x2204, (pc >> 8) as u8);
        self.w(0x2200, msg & 0x0F);
    }
}

#[test]
fn mmc_maps_rom_blocks() {
    let mut rom = image(0x80_0000);
    for b in 0..8 {
        rom[b << 20 | 0x1234] = 0xA0 + b as u8;
    }
    let mut t = Rig::new(rom);
    // Defaults: LoROM areas fixed to blocks 0-3, HiROM C/D/E/F = 0-3.
    assert_eq!(t.r(0x00_9234), 0xA0);
    assert_eq!(t.r(0x20_9234), 0xA1);
    assert_eq!(t.r(0x80_9234), 0xA2);
    assert_eq!(t.r(0xA0_9234), 0xA3);
    assert_eq!(t.r(0xC0_1234), 0xA0);
    assert_eq!(t.r(0xF0_1234), 0xA3);
    // Bit 7 clear: HiROM follows the register, LoROM keeps its block.
    t.w(0x2220, 0x05);
    assert_eq!(t.r(0xC0_1234), 0xA5);
    assert_eq!(t.r(0x00_9234), 0xA0);
    // Bit 7 set: projected to LoROM as well.
    t.w(0x2220, 0x86);
    assert_eq!(t.r(0x00_9234), 0xA6);
    assert_eq!(t.r(0x80_9234), 0xA2);
    t.w(0x2223, 0x87);
    assert_eq!(t.r(0xA0_9234), 0xA7);
    assert_eq!(t.r(0xF0_1234), 0xA7);
    // LoROM banks are 32 KiB pieces of the block.
    let mut rom = image(0x20_0000);
    rom[0x1_8000 + 0x10] = 0x5A;
    let mut t = Rig::new(rom);
    assert_eq!(t.r(0x03_8010), 0x5A);
    assert_eq!(t.r(0xC1_8010), 0x5A, "LoROM 03 = HiROM C1 upper half");
}

#[test]
fn iram_and_bwram_protection() {
    let mut t = Rig::new(image(0x10_0000));
    // I-RAM: S-CPU writes need SIWP per 256-byte page.
    t.w(0x00_3010, 0x11);
    assert_eq!(t.r(0x00_3010), 0x00);
    t.w(0x2229, 0x01);
    t.w(0x00_3010, 0x11);
    t.w(0x00_3110, 0x22);
    assert_eq!((t.r(0x00_3010), t.r(0x80_3110)), (0x11, 0x00));
    // BW-RAM: BWPA protects 256 << n bytes from the start unless a
    // write-enable is set.
    t.w(0x2228, 0x01); // 512 bytes
    t.w(0x40_0100, 0x33);
    t.w(0x40_0200, 0x44);
    assert_eq!((t.r(0x40_0100), t.r(0x40_0200)), (0x00, 0x44));
    t.w(0x2226, 0x80);
    t.w(0x40_0100, 0x33);
    assert_eq!(t.r(0x40_0100), 0x33);
    // The 6000-7FFF window follows BMAPS (8 KiB RAM: block 1 mirrors 0).
    assert_eq!(t.r(0x00_6100), 0x33);
    t.w(0x2224, 0x01);
    assert_eq!(t.r(0x3F_6200), 0x44);
    // SA-1 side: CIWP gates its I-RAM writes, both windows.
    let mut m = CartMem { rom: &t.rom, sram: &mut t.sram };
    t.sa1.hw.sa1_write(0x00_0020, 0x55, &mut m);
    assert_eq!(t.sa1.hw.iram[0x20], 0);
    t.sa1.hw.sa1_reg_write(0x222A, 0x01, &mut m);
    t.sa1.hw.sa1_write(0x00_0020, 0x55, &mut m);
    t.sa1.hw.sa1_write(0x00_3021, 0x66, &mut m);
    assert_eq!((t.sa1.hw.iram[0x20], t.sa1.hw.iram[0x21]), (0x55, 0x66));
}

#[test]
fn bitmap_view_packs_pixels() {
    let mut t = Rig::new(image(0x10_0000));
    t.w(0x2226, 0x80);
    let mut m = CartMem { rom: &t.rom, sram: &mut t.sram };
    let hw = &mut t.sa1.hw;
    // 4bpp: two pixels per byte, the left one in the low nibble.
    hw.sa1_write(0x60_0000, 0x0A, &mut m);
    hw.sa1_write(0x60_0001, 0x15, &mut m);
    assert_eq!(m.sram[0], 0x5A);
    assert_eq!(hw.sa1_read(0x60_0001, &mut m), 0x05);
    // 2bpp: four per byte.
    hw.sa1_reg_write(0x223F, 0x80, &mut m);
    hw.sa1_write(0x60_0007, 0x03, &mut m);
    assert_eq!(m.sram[1] >> 6, 3);
    // BMAP bit 7 shows the bitmap at 6000-7FFF.
    hw.sa1_reg_write(0x2225, 0x80, &mut m);
    assert_eq!(hw.sa1_read(0x00_6007, &mut m), 3);
}

#[test]
fn arithmetic_unit() {
    let mut t = Rig::new(image(0x10_0000));
    let res = |t: &mut Rig| (0..5).fold(0u64, |a, i| a | (t.cr(0x2306 + i) as u64) << (8 * i));
    let ab = |t: &mut Rig, a: i32, b: i32| {
        t.cw(0x2251, a as u8);
        t.cw(0x2252, (a >> 8) as u8);
        t.cw(0x2253, b as u8);
        t.cw(0x2254, (b >> 8) as u8);
    };
    // Signed multiply.
    t.cw(0x2250, 0);
    ab(&mut t, -300, 1234);
    assert_eq!(res(&mut t) as u32, (-300i32 * 1234) as u32);
    ab(&mut t, -32768, -32768);
    assert_eq!(res(&mut t) as u32, 0x4000_0000);
    // Divide: signed dividend, unsigned divisor, remainder >= 0.
    t.cw(0x2250, 1);
    ab(&mut t, 1000, 7);
    assert_eq!(res(&mut t) as u32, 6 << 16 | 142);
    ab(&mut t, -7, 2);
    assert_eq!(res(&mut t) as u32, 1 << 16 | 0xFFFC, "-7 / 2 = -4 r 1");
    ab(&mut t, 5, 40000);
    assert_eq!(res(&mut t) as u32, 5 << 16);
    ab(&mut t, 5, 0);
    assert_eq!(res(&mut t) as u32, 0);
    // Cumulative sum: selecting the mode clears it; 40-bit, signed.
    t.cw(0x2250, 2);
    ab(&mut t, 100, 100);
    ab(&mut t, -50, 4);
    assert_eq!(res(&mut t), 9800);
    ab(&mut t, -100, 100);
    assert_eq!(res(&mut t), (-200i64 as u64) & ((1 << 40) - 1));
    assert_eq!(t.cr(0x230B), 0);
    // 2^30 per step: the 40-bit sum overflows after 512 positive steps.
    t.cw(0x2250, 2);
    for _ in 0..512 {
        ab(&mut t, -32768, -32768);
    }
    assert_eq!(t.cr(0x230B), 0x80);
    t.cw(0x2250, 2);
    assert_eq!((res(&mut t), t.cr(0x230B)), (0, 0));
}

#[test]
fn variable_length_bits() {
    let mut rom = image(0x10_0000);
    // Bits from 00:9000 on: 0x5A 0xC3 0x0F 0xF0.
    put(&mut rom, 0x1000, &[0x5A, 0xC3, 0x0F, 0xF0]);
    let mut t = Rig::new(rom);
    t.cw(0x2259, 0x00);
    t.cw(0x225A, 0x90);
    t.cw(0x225B, 0x00);
    assert_eq!((t.cr(0x230C), t.cr(0x230D)), (0x5A, 0xC3));
    // Fixed mode: a VBD write steps by its length.
    t.cw(0x2258, 0x04);
    assert_eq!((t.cr(0x230C), t.cr(0x230D)), (0x35, 0xFC));
    t.cw(0x2258, 0x0C);
    assert_eq!((t.cr(0x230C), t.cr(0x230D)), (0x0F, 0xF0));
    // Auto-increment: reading the high byte steps.
    t.cw(0x225B, 0x00);
    t.cw(0x2258, 0x83);
    assert_eq!(t.cr(0x230C), 0x5A);
    t.cr(0x230D);
    assert_eq!(t.cr(0x230C), 0x6B, "0xC35A >> 3");
    t.cr(0x230D);
    assert_eq!(t.cr(0x230C) & 0x1F, (0xC35A >> 6) as u8 & 0x1F);
}

#[test]
fn timers() {
    let mut t = Rig::new(image(0x10_0000));
    t.cw(0x220A, 0x40);
    // H compare every line at dot 100.
    t.cw(0x2212, 100);
    t.cw(0x2210, 0x01);
    t.cw(0x2211, 0);
    t.sa1.hw.clock += 4 * 99;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0);
    t.sa1.hw.clock += 4;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0x40);
    t.cw(0x220B, 0x40);
    t.sa1.hw.clock += 1364 - 4;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0);
    t.sa1.hw.clock += 4;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0x40, "next line");
    // Counter read with latching.
    t.cw(0x220B, 0x40);
    t.cw(0x2211, 0);
    t.sa1.hw.clock += 1364 * 3 + 4 * 7;
    assert_eq!((t.cr(0x2302), t.cr(0x2304)), (7, 3));
    // V compare: line 5, dot 0.
    t.cw(0x2214, 5);
    t.cw(0x2210, 0x02);
    t.cw(0x2211, 0);
    t.cw(0x220B, 0x40);
    t.sa1.hw.clock += 1364 * 5 - 4;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0);
    t.sa1.hw.clock += 4;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0x40);
    // Linear mode: 512-dot rows, the H compare matches at 300.
    t.cw(0x220B, 0x40);
    t.cw(0x2212, 0x2C);
    t.cw(0x2213, 0x01);
    t.cw(0x2210, 0x81);
    t.cw(0x2211, 0);
    t.sa1.hw.clock += 4 * 299;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0);
    t.sa1.hw.clock += 4 * 512;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0x40);
    // Disabled in CIE: no flag.
    t.cw(0x220B, 0x40);
    t.cw(0x220A, 0x00);
    t.sa1.hw.clock += 4 * 2048;
    t.sa1.hw.sync_timer();
    assert_eq!(t.cr(0x2301) & 0x40, 0);
}

#[test]
fn ccnt_reset_runs_a_program() {
    let mut rom = image(0x10_0000);
    put(
        &mut rom,
        0x1000,
        &[
            0x18, 0xFB, // CLC; XCE
            0xA9, 0xFF, 0x8D, 0x2A, 0x22, // CIWP = FF
            0xAD, 0x01, 0x23, 0x29, 0x0F, // LDA $2301; AND #$0F
            0x8D, 0x00, 0x30, // STA $3000
            0x1A, 0x8D, 0x01, 0x00, // INC; STA $0001
            0xDB, // STP
        ],
    );
    let mut t = Rig::new(rom);
    // Held in reset at power-on: nothing runs.
    t.run_to(10_000);
    assert_eq!(t.sa1.hw.iram[0], 0);
    t.start(0x9000, 0x6);
    t.run_to(20_000);
    assert!(t.sa1.cpu.stopped);
    assert_eq!((t.r(0x3000), t.r(0x3001)), (6, 7));
    // Each instruction costs 2 master clocks per cycle (ROM / I-RAM).
    assert!(t.sa1.cpu.cycles < 60);
}

#[test]
fn interrupts_both_ways() {
    let mut rom = image(0x10_0000);
    put(
        &mut rom,
        0x1000,
        &[
            0x18, 0xFB, // CLC; XCE
            0xA9, 0xFF, 0x8D, 0x2A, 0x22, // CIWP
            0xA9, 0x90, 0x8D, 0x0A, 0x22, // CIE: IRQ + NMI from S-CPU
            0x58, // CLI
            0xCB, 0x80, 0xFD, // WAI; BRA -3
        ],
    );
    // IRQ: report CFR, acknowledge, IRQ the S-CPU with message 5.
    put(
        &mut rom,
        0x1100,
        &[
            0xAD, 0x01, 0x23, 0x8D, 0x00, 0x30, // LDA $2301; STA $3000
            0xA9, 0x80, 0x8D, 0x0B, 0x22, // CIC
            0xA9, 0x85, 0x8D, 0x09, 0x22, // SCNT: IRQ, message 5
            0x40, // RTI
        ],
    );
    // NMI: mark I-RAM, acknowledge.
    put(&mut rom, 0x1200, &[0xA9, 0x77, 0x8D, 0x01, 0x30, 0xA9, 0x10, 0x8D, 0x0B, 0x22, 0x40]);
    let mut t = Rig::new(rom);
    t.w(0x2207, 0x00);
    t.w(0x2208, 0x91);
    t.w(0x2205, 0x00);
    t.w(0x2206, 0x92);
    t.w(0x2201, 0x80);
    t.start(0x9000, 0);
    t.run_to(5_000);
    assert!(t.sa1.cpu.waiting);
    assert!(!t.sa1.irq());
    t.w(0x2200, 0x83);
    t.run_to(10_000);
    assert_eq!(t.r(0x3000), 0x83);
    assert!(t.sa1.irq(), "SA-1 -> S-CPU IRQ");
    assert_eq!(t.r(0x2300), 0x85);
    t.w(0x2202, 0x80);
    assert!(!t.sa1.irq());
    assert_eq!(t.r(0x2300), 0x05);
    // Disabled in SIE: the flag is still visible, the line stays low.
    t.w(0x2201, 0x00);
    t.w(0x2200, 0x80);
    t.run_to(15_000);
    assert_eq!(t.r(0x2300) & 0x80, 0x80);
    assert!(!t.sa1.irq());
    // NMI to the SA-1.
    t.w(0x2200, 0x10);
    t.run_to(20_000);
    assert_eq!(t.r(0x3001), 0x77);
    assert_eq!(t.cr(0x2301) & 0x10, 0);
}

#[test]
fn snes_vectors_redirect_when_enabled() {
    let mut rom = image(0x10_0000);
    put(&mut rom, 0x7FEA, &[0x34, 0x12]);
    put(&mut rom, 0x7FEE, &[0x78, 0x56]);
    let mut t = Rig::new(rom);
    assert_eq!((t.r(0x00_FFEA), t.r(0x00_FFEE)), (0x34, 0x78));
    t.cw(0x220C, 0xCD);
    t.cw(0x220D, 0xAB);
    t.cw(0x220E, 0x01);
    t.cw(0x220F, 0xEF);
    t.cw(0x2209, 0x50);
    assert_eq!((t.r(0x00_FFEA), t.r(0x00_FFEB), t.r(0x00_FFEE), t.r(0x00_FFEF)), (0xCD, 0xAB, 0x01, 0xEF));
    assert_eq!(t.r(0x2300), 0x50);
}

#[test]
fn normal_dma_rom_to_iram_and_bwram() {
    let mut rom = image(0x10_0000);
    for i in 0..64 {
        rom[0x2000 + i] = i as u8 ^ 0x3C;
    }
    let mut t = Rig::new(rom);
    t.cw(0x220A, 0x20);
    // ROM (C0:2000) -> I-RAM 0x100, 64 bytes.
    t.cw(0x2230, 0x80);
    for (r, v) in [(0x2232, 0x00), (0x2233, 0x20), (0x2234, 0xC0), (0x2238, 64), (0x2239, 0), (0x2235, 0x00), (0x2236, 0x01)] {
        t.cw(r, v);
    }
    assert!((0..64).all(|i| t.sa1.hw.iram[0x100 + i] == i as u8 ^ 0x3C));
    assert_eq!(t.cr(0x2301) & 0x20, 0x20);
    t.cw(0x220B, 0x20);
    // I-RAM -> BW-RAM starts on the DDA high byte.
    t.cw(0x2230, 0x86);
    for (r, v) in [(0x2232, 0x00), (0x2233, 0x01), (0x2234, 0x00), (0x2235, 0x10), (0x2236, 0x00)] {
        t.cw(r, v);
    }
    assert_eq!(t.sram[0x10], 0);
    t.cw(0x2237, 0x00);
    assert!((0..64).all(|i| t.sram[0x10 + i] == i as u8 ^ 0x3C));
}

/// Decode a planar tile back into pixel values.
fn untile(t: &[u8], bpp: usize) -> Vec<u8> {
    let mut out = vec![0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut c = 0;
            for p in 0..bpp {
                c |= (t[(p / 2) * 16 + y * 2 + (p & 1)] >> (7 - x) & 1) << p;
            }
            out[y * 8 + x] = c;
        }
    }
    out
}

#[test]
fn char_conversion_type1_4bpp() {
    let mut t = Rig::new(image(0x10_0000));
    // A 4bpp bitmap two tiles wide at BW-RAM 0: pixel (x, y) = x + 3y.
    let px = |x: usize, y: usize| ((x + 3 * y) & 15) as u8;
    for y in 0..8 {
        for x in (0..16).step_by(2) {
            t.sram[y * 8 + x / 2] = px(x, y) | px(x + 1, y) << 4;
        }
    }
    t.cw(0x2230, 0xB0); // enable, char conversion, type 1
    t.w(0x2201, 0x20);
    for (r, v) in [(0x2232, 0x00), (0x2233, 0x00), (0x2234, 0x00), (0x2231, 0x05), (0x2235, 0x00), (0x2236, 0x02)] {
        t.w(r, v);
    }
    assert_eq!(t.r(0x2300) & 0x20, 0x20, "first character ready");
    assert!(t.sa1.irq());
    // The S-CPU's DMA reads "BW-RAM" and gets tiles.
    let stream: Vec<u8> = (0..64).map(|i| t.r(0x40_0000 + i)).collect();
    for tile in 0..2 {
        let got = untile(&stream[tile * 32..tile * 32 + 32], 4);
        let want: Vec<u8> = (0..64).map(|i| px(tile * 8 + i % 8, i / 8)).collect();
        assert_eq!(got, want, "tile {tile}");
    }
    // The tiles went through the I-RAM buffer at DDA.
    assert_eq!(&t.sa1.hw.iram[0x220..0x240], &stream[32..64]);
    t.w(0x2202, 0x20);
    assert!(!t.sa1.irq());
    // Terminating returns BW-RAM to normal.
    t.cw(0x2231, 0x80);
    assert_eq!(t.r(0x40_0000), t.sram[0]);
}

#[test]
fn char_conversion_type2_2bpp() {
    let mut t = Rig::new(image(0x10_0000));
    t.cw(0x2230, 0xA0); // enable, char conversion, type 2
    t.cw(0x2231, 0x02);
    t.cw(0x2235, 0x00);
    t.cw(0x2236, 0x01);
    let px = |x: usize, y: usize| ((x ^ y) & 3) as u8;
    for y in 0..8 {
        for x in 0..8 {
            t.cw(0x2240 + (x + (y & 1) * 8) as u16, px(x, y));
        }
    }
    let got = untile(&t.sa1.hw.iram[0x100..0x110], 2);
    assert_eq!(got, (0..64).map(|i| px(i % 8, i / 8)).collect::<Vec<_>>());
}

#[test]
fn save_and_load_round_trip() {
    let mut rom = image(0x10_0000);
    put(
        &mut rom,
        0x1000,
        &[
            0x18, 0xFB, 0xA9, 0xFF, 0x8D, 0x2A, 0x22, // CLC XCE; CIWP
            0xEE, 0x00, 0x30, 0x80, 0xFB, // INC $3000; BRA -5
        ],
    );
    let mut t = Rig::new(rom);
    t.w(0x2220, 0x81);
    t.start(0x9000, 3);
    t.cw(0x2250, 2);
    t.cw(0x2251, 9);
    t.cw(0x2252, 0);
    t.cw(0x2253, 9);
    t.cw(0x2254, 0);
    t.run_to(50_000);
    let mut w = Writer::new();
    t.sa1.save(&mut w);
    let snap = (t.sa1.describe(), t.sa1.hw.iram.clone(), t.cr(0x2306));
    t.run_to(90_000);
    t.w(0x2220, 0x00);
    assert_ne!(t.sa1.hw.iram, snap.1);
    let mut r = Reader::new(&w.buf);
    t.sa1.load(&mut r).unwrap();
    assert_eq!(r.remaining(), 0);
    assert_eq!((t.sa1.describe(), t.sa1.hw.iram.clone(), t.cr(0x2306)), snap);
    // And it carries on identically.
    t.run_to(90_000);
    let a = t.sa1.hw.iram[0];
    let mut t2 = Rig::new(t.rom.clone());
    t2.sa1.load(&mut Reader::new(&w.buf)).unwrap();
    t2.run_to(90_000);
    assert_eq!(t2.sa1.hw.iram[0], a);
}

/// A whole cartridge through the console: the S-CPU boots the SA-1,
/// sleeps, and is woken by the SA-1's IRQ (through SIV) with the result.
#[test]
fn end_to_end_through_the_console() {
    let mut rom = image(0x10_0000);
    // S-CPU at 00:8000.
    put(
        &mut rom,
        0x0000,
        &[
            0x78, 0x18, 0xFB, // SEI; CLC; XCE
            0xA9, 0x80, 0x8D, 0x01, 0x22, // SIE: IRQ from SA-1
            0xA9, 0x00, 0x8D, 0x03, 0x22, // CRV = 9000
            0xA9, 0x90, 0x8D, 0x04, 0x22, //
            0xA9, 0x07, 0x8D, 0x00, 0x22, // CCNT: run, message 7
            0x58, 0xCB, 0x80, 0xFD, // CLI; WAI; BRA -3
        ],
    );
    // S-CPU IRQ through SIV = 8100: copy the result, acknowledge, stop.
    put(
        &mut rom,
        0x0100,
        &[
            0xAD, 0x01, 0x30, 0x8D, 0x00, 0x01, // LDA $3001; STA $0100
            0xAD, 0x00, 0x23, 0x8D, 0x01, 0x01, // LDA $2300; STA $0101
            0xA9, 0x80, 0x8D, 0x02, 0x22, // SIC
            0xDB, // STP
        ],
    );
    // The ROM IRQ vector leads to a bare STP (SIV must win).
    put(&mut rom, 0x0200, &[0xDB]);
    put(&mut rom, 0x7FEE, &[0x00, 0x82]);
    // SA-1 at 00:9000.
    put(
        &mut rom,
        0x1000,
        &[
            0x18, 0xFB, // CLC; XCE
            0xA9, 0xFF, 0x8D, 0x2A, 0x22, // CIWP
            0xAD, 0x01, 0x23, 0x29, 0x0F, 0x8D, 0x00, 0x30, // message -> $3000
            0x9C, 0x50, 0x22, // STZ MCNT (multiply)
            0xC2, 0x20, // REP #$20
            0xA9, 0xFD, 0xFF, 0x8D, 0x51, 0x22, // MA = -3
            0xA9, 0x07, 0x00, 0x8D, 0x53, 0x22, // MB = 7
            0xAD, 0x06, 0x23, 0x8D, 0x02, 0x30, // MR -> $3002
            0xE2, 0x20, // SEP #$20
            0xA9, 0x2A, 0x8D, 0x01, 0x30, // 42 -> $3001
            0xA9, 0x00, 0x8D, 0x0E, 0x22, // SIV = 8100
            0xA9, 0x81, 0x8D, 0x0F, 0x22, //
            0xA9, 0xC9, 0x8D, 0x09, 0x22, // SCNT: IRQ, SIV, message 9
            0xDB, // STP
        ],
    );
    let mut snes = Snes::new(cart_of(rom)).unwrap();
    for _ in 0..3 {
        snes.run_frame();
    }
    assert!(snes.cpu.stopped);
    assert_eq!(snes.bus.wram[0x100], 42);
    assert_eq!(snes.bus.wram[0x101], 0xC9);
    let b = &mut snes.bus;
    let mut mem = CartMem { rom: &b.cart.rom, sram: &mut b.sram };
    let chip = b.coproc.as_mut().unwrap();
    assert_eq!(chip.read(0x00_3000, &mut mem), Some(7));
    assert_eq!((chip.read(0x00_3002, &mut mem), chip.read(0x00_3003, &mut mem)), (Some(0xEB), Some(0xFF)));
    assert!(!chip.irq());
    assert!(chip.describe().contains("stp"));
}

/// BW-RAM is the cartridge's battery RAM: what the host restores is
/// what both CPUs see.
#[test]
fn battery_is_the_bwram() {
    let mut snes = Snes::new(cart_of(image(0x10_0000))).unwrap();
    let mut save = vec![0u8; 0x2000];
    save[0x123] = 0x9C;
    snes.set_nvram(&save);
    let b = &mut snes.bus;
    let mut mem = CartMem { rom: &b.cart.rom, sram: &mut b.sram };
    let chip = b.coproc.as_mut().unwrap();
    assert_eq!(chip.read(0x40_0123, &mut mem), Some(0x9C));
    chip.write(0x2226, 0x80, &mut mem);
    chip.write(0x00_6124, 0x5E, &mut mem);
    assert_eq!(snes.nvram().unwrap()[0x124], 0x5E);
}
