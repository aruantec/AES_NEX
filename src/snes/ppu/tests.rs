use super::*;

/// A V-blank line for setup writes (no catch-up happens there).
const VB: u16 = 300;

const RED: u16 = 0x001F;
const GREEN: u16 = 0x03E0;
const BLUE: u16 = 0x7C00;

fn ppu() -> Ppu {
    Ppu::new(false)
}

fn wr(p: &mut Ppu, reg: u8, v: u8) {
    p.write(reg, v, 0, VB);
}

/// Write-twice register: low byte then high byte.
fn wr16(p: &mut Ppu, reg: u8, v: u16) {
    wr(p, reg, v as u8);
    wr(p, reg, (v >> 8) as u8);
}

fn on(p: &mut Ppu) {
    wr(p, 0x00, 0x0F);
}

fn vaddr(p: &mut Ppu, a: u16) {
    wr(p, 0x16, a as u8);
    wr(p, 0x17, (a >> 8) as u8);
}

fn vram(p: &mut Ppu, addr: u16, data: &[u16]) {
    wr(p, 0x15, 0x80);
    vaddr(p, addr);
    for &d in data {
        wr(p, 0x18, d as u8);
        wr(p, 0x19, (d >> 8) as u8);
    }
}

fn cg(p: &mut Ppu, i: u8, c: u16) {
    wr(p, 0x21, i);
    wr(p, 0x22, c as u8);
    wr(p, 0x22, (c >> 8) as u8);
}

/// Planar tile from a per-pixel index function.
fn tile(bpp: u8, f: impl Fn(usize, usize) -> u8) -> Vec<u16> {
    let mut t = vec![0u16; bpp as usize * 4];
    for y in 0..8 {
        for x in 0..8 {
            let i = f(x, y);
            for plane in 0..bpp as usize {
                if (i >> plane) & 1 != 0 {
                    t[(plane / 2) * 8 + y] |= 1 << ((7 - x) + 8 * (plane & 1));
                }
            }
        }
    }
    t
}

fn solid(bpp: u8, i: u8) -> Vec<u16> {
    tile(bpp, |_, _| i)
}

fn fill_map(p: &mut Ppu, base: u16, entry: u16) {
    vram(p, base, &[entry; 1024]);
}

fn rgb(c: u16) -> u32 {
    let e = |v: u16| ((v << 3) | (v >> 2)) as u32;
    e(c & 31) << 16 | e((c >> 5) & 31) << 8 | e((c >> 10) & 31)
}

fn c5(r: u16, g: u16, b: u16) -> u16 {
    r | g << 5 | b << 10
}

fn run(p: &mut Ppu) {
    for l in 0..=p.visible_lines() {
        p.start_line(l);
        p.end_line(l);
    }
    p.start_vblank();
}

fn px(p: &Ppu, x: usize, y: usize) -> u32 {
    let (f, w, _) = p.frame();
    f[y * w + x]
}

fn oam_blank() -> [u8; 544] {
    let mut o = [0u8; 544];
    for s in 0..128 {
        o[s * 4 + 1] = 240;
    }
    o
}

fn spr(o: &mut [u8; 544], s: usize, x: i32, y: u8, tile: u8, attr: u8, large: bool) {
    let x = (x & 0x1FF) as u16;
    o[s * 4] = x as u8;
    o[s * 4 + 1] = y;
    o[s * 4 + 2] = tile;
    o[s * 4 + 3] = attr;
    let sh = 2 * (s & 3);
    let hi = &mut o[0x200 + s / 4];
    *hi &= !(3 << sh);
    *hi |= (((x >> 8) as u8 & 1) | (large as u8) << 1) << sh;
}

fn oam_load(p: &mut Ppu, o: &[u8; 544]) {
    wr(p, 0x02, 0);
    wr(p, 0x03, 0);
    for &b in o.iter() {
        wr(p, 0x04, b);
    }
    wr(p, 0x02, 0);
    wr(p, 0x03, 0);
}

/// Mode 1 scene: BG1 4bpp (chr $2000, map $0400) and BG2 4bpp (chr
/// $3000, map $0800), both filled with tile 1 of a solid index.
fn two_layers(p: &mut Ppu, i1: u8, i2: u8) {
    wr(p, 0x05, 0x01);
    wr(p, 0x0B, 0x32);
    wr(p, 0x07, 0x04);
    wr(p, 0x08, 0x08);
    vram(p, 0x2010, &solid(4, i1));
    vram(p, 0x3010, &solid(4, i2));
    fill_map(p, 0x400, 1);
    fill_map(p, 0x800, 1);
}

// ------------------------------------------------------------ BG modes

#[test]
fn mode0_decodes_2bpp_with_per_bg_palette_offsets() {
    let mut p = ppu();
    vram(&mut p, 8, &solid(2, 1));
    let colors = [RED, GREEN, BLUE, c5(9, 9, 9)];
    for n in 0..4u8 {
        wr(&mut p, 0x07 + n, (n + 1) * 4);
        fill_map(&mut p, 0x400 * (n as u16 + 1), 1 | 1 << 10);
        cg(&mut p, n * 32 + 5, colors[n as usize]);
    }
    on(&mut p);
    for n in 0..4 {
        wr(&mut p, 0x2C, 1 << n);
        run(&mut p);
        assert_eq!(px(&p, 0, 0), rgb(colors[n]), "BG{}", n + 1);
    }
}

#[test]
fn mode0_priority_order() {
    let mut p = ppu();
    vram(&mut p, 8, &solid(2, 1));
    for n in 0..3u8 {
        wr(&mut p, 0x07 + n, (n + 1) * 4);
    }
    cg(&mut p, 1, RED);
    cg(&mut p, 33, GREEN);
    cg(&mut p, 65, BLUE);
    on(&mut p);
    wr(&mut p, 0x2C, 0x07);
    // BG1 low, BG2 high: BG2H sits above BG1L.
    fill_map(&mut p, 0x400, 1);
    fill_map(&mut p, 0x800, 1 | 0x2000);
    fill_map(&mut p, 0xC00, 1 | 0x2000);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
    // BG2 low still beats BG3 high.
    fill_map(&mut p, 0x400, 0);
    fill_map(&mut p, 0x800, 1);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
    fill_map(&mut p, 0x800, 0);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(BLUE));
}

#[test]
fn mode1_4bpp_and_bg3_priority_bit() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x01);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x0C, 0x03);
    wr(&mut p, 0x07, 0x04);
    wr(&mut p, 0x09, 0x0C);
    vram(&mut p, 0x2010, &solid(4, 5));
    vram(&mut p, 0x3008, &solid(2, 1));
    fill_map(&mut p, 0x400, 1 | 2 << 10);
    fill_map(&mut p, 0xC00, 1 | 0x2000);
    cg(&mut p, 37, RED);
    cg(&mut p, 1, GREEN);
    on(&mut p);
    wr(&mut p, 0x2C, 0x05);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    wr(&mut p, 0x05, 0x09);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
}

#[test]
fn mode3_8bpp_and_direct_colour() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x03);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x07, 0x04);
    vram(&mut p, 0x2020, &solid(8, 200));
    fill_map(&mut p, 0x400, 1 | 5 << 10);
    cg(&mut p, 200, RED);
    on(&mut p);
    wr(&mut p, 0x2C, 0x01);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    // 200 = BB=3 GGG=1 RRR=0, palette bits 101.
    wr(&mut p, 0x30, 0x01);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(c5(2, 4, 28)));
}

#[test]
fn modes_drive_their_layer_counts() {
    let mut p = ppu();
    for (mode, n) in [
        (0, 4),
        (1, 3),
        (2, 2),
        (3, 2),
        (4, 2),
        (5, 2),
        (6, 1),
        (7, 1),
    ] {
        wr(&mut p, 0x05, mode);
        assert_eq!(p.bg_count(), n, "mode {mode}");
    }
    wr(&mut p, 0x33, 0x40);
    assert_eq!(p.bg_count(), 2);
    // Mode 6 ignores BG2 even when enabled.
    wr(&mut p, 0x33, 0);
    two_layers(&mut p, 1, 2);
    wr(&mut p, 0x05, 0x06);
    cg(&mut p, 2, GREEN);
    on(&mut p);
    wr(&mut p, 0x2C, 0x02);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), 0);
}

#[test]
fn tiles_16x16_and_flips() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x11);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x07, 0x04);
    for (t, i) in [(2u16, 1u8), (3, 2), (18, 3), (19, 4)] {
        vram(&mut p, 0x2000 + t * 16, &solid(4, i));
    }
    let cols = [RED, GREEN, BLUE, c5(31, 31, 0)];
    for i in 0..4 {
        cg(&mut p, i as u8 + 1, cols[i]);
    }
    wr16(&mut p, 0x0E, 0x3FF);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    fill_map(&mut p, 0x400, 2);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 8, 0), rgb(GREEN));
    assert_eq!(px(&p, 0, 8), rgb(BLUE));
    assert_eq!(px(&p, 8, 8), rgb(cols[3]));
    fill_map(&mut p, 0x400, 2 | 0x4000);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
    fill_map(&mut p, 0x400, 2 | 0x8000);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(BLUE));
    // Inside an 8x8 tile.
    wr(&mut p, 0x05, 0x01);
    vram(&mut p, 0x2050, &tile(4, |x, _| if x < 4 { 1 } else { 2 }));
    fill_map(&mut p, 0x400, 5);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    fill_map(&mut p, 0x400, 5 | 0x4000);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
    assert_eq!(px(&p, 7, 0), rgb(RED));
}

#[test]
fn tilemap_64_wide_and_scroll() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x01);
    wr(&mut p, 0x0B, 0x02);
    vram(&mut p, 0x2010, &solid(4, 1));
    cg(&mut p, 1, RED);
    vram(&mut p, 0x400, &[0; 2048]);
    vram(&mut p, 0x800, &[1]);
    wr16(&mut p, 0x0D, 0x100);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    wr(&mut p, 0x07, 0x05);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 8, 0), 0);
    // 32 wide: column 32 wraps onto column 0 of the first screen.
    wr(&mut p, 0x07, 0x04);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), 0);
}

// -------------------------------------------------------------- mode 7

fn m7_cell(p: &mut Ppu, tx: u16, ty: u16, t: u8) {
    wr(p, 0x15, 0x00);
    vaddr(p, ty * 128 + tx);
    wr(p, 0x18, t);
}

fn m7_tile(p: &mut Ppu, t: u16, f: impl Fn(usize) -> u8) {
    wr(p, 0x15, 0x80);
    vaddr(p, t * 64);
    for i in 0..64 {
        wr(p, 0x19, f(i));
    }
}

fn m7_scene() -> Ppu {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x07);
    wr16(&mut p, 0x1B, 0x100);
    wr16(&mut p, 0x1E, 0x100);
    m7_tile(&mut p, 1, |_| 10);
    m7_tile(&mut p, 2, |_| 20);
    m7_tile(&mut p, 3, |_| 30);
    m7_cell(&mut p, 0, 0, 1);
    m7_cell(&mut p, 0, 1, 2);
    m7_cell(&mut p, 1, 0, 3);
    m7_cell(&mut p, 31, 0, 3);
    m7_cell(&mut p, 127, 0, 1);
    cg(&mut p, 0, c5(1, 1, 1));
    cg(&mut p, 10, RED);
    cg(&mut p, 20, GREEN);
    cg(&mut p, 30, BLUE);
    cg(&mut p, 40, c5(31, 31, 0));
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    p
}

#[test]
fn mode7_identity_and_rotation() {
    let mut p = m7_scene();
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 8, 0), rgb(BLUE));
    assert_eq!(px(&p, 16, 0), rgb(c5(1, 1, 1)));
    // Transpose: X follows the line, Y follows the screen column.
    wr16(&mut p, 0x1B, 0);
    wr16(&mut p, 0x1C, 0x100);
    wr16(&mut p, 0x1D, 0x100);
    wr16(&mut p, 0x1E, 0);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 9, 0), rgb(GREEN));
}

#[test]
fn mode7_screen_over_modes_and_flip() {
    let mut p = m7_scene();
    wr16(&mut p, 0x0D, 1020);
    run(&mut p);
    assert_eq!(px(&p, 3, 0), rgb(RED));
    assert_eq!(px(&p, 4, 0), rgb(RED), "wrap");
    wr(&mut p, 0x1A, 0x80);
    run(&mut p);
    assert_eq!(px(&p, 3, 0), rgb(RED));
    assert_eq!(px(&p, 4, 0), rgb(c5(1, 1, 1)), "transparent");
    m7_tile(&mut p, 0, |_| 40);
    wr(&mut p, 0x1A, 0xC0);
    run(&mut p);
    assert_eq!(px(&p, 4, 0), rgb(c5(31, 31, 0)), "tile 0");
    m7_tile(&mut p, 0, |_| 0);
    wr16(&mut p, 0x0D, 0);
    wr(&mut p, 0x1A, 0x01);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(BLUE), "x flip reads column 255");
}

#[test]
fn mode7_math_truncates_terms() {
    let mut p = m7_scene();
    // A = 1.5 on an odd HOFS: (A * xx) & !63 drops the low bits.
    wr16(&mut p, 0x1B, 0x0181);
    wr16(&mut p, 0x0D, 3);
    let (ox, _) = p.m7_origin(1);
    assert_eq!(ox, (0x181 * 3) & !63);
    // Negative centre offsets keep their sign through the clip.
    wr16(&mut p, 0x0D, 0);
    wr16(&mut p, 0x1F, 5);
    let (ox, _) = p.m7_origin(0);
    assert_eq!(ox, ((0x181 * -5) & !63) + (5 << 8));
}

#[test]
fn mode7_direct_colour_and_extbg_priority() {
    let mut p = m7_scene();
    m7_tile(&mut p, 1, |_| 0xD5);
    wr(&mut p, 0x30, 0x01);
    run(&mut p);
    // 0xD5: BB=3 GGG=2 RRR=5, no palette bits.
    assert_eq!(px(&p, 0, 0), rgb(c5(20, 8, 24)));
    wr(&mut p, 0x30, 0x00);
    // EXTBG: BG2 pixel bit 7 is its priority against OBJ priority 1.
    wr(&mut p, 0x33, 0x40);
    wr(&mut p, 0x01, 0x03);
    vram(&mut p, 0x6000, &solid(4, 1));
    let mut o = oam_blank();
    spr(&mut o, 0, 0, 0, 0, 0x10, false);
    oam_load(&mut p, &o);
    cg(&mut p, 129, GREEN);
    cg(&mut p, 5, RED);
    wr(&mut p, 0x2C, 0x12);
    m7_tile(&mut p, 1, |_| 0x85);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    m7_tile(&mut p, 1, |_| 0x05);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
}

// --------------------------------------------------------- offset per tile

#[test]
fn offset_per_tile_mode2() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x02);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x07, 0x04);
    wr(&mut p, 0x09, 0x10);
    let cols = [RED, GREEN, BLUE, c5(31, 31, 0)];
    for k in 0..4u16 {
        vram(&mut p, 0x2000 + (k + 1) * 16, &solid(4, k as u8 + 1));
        cg(&mut p, k as u8 + 1, cols[k as usize]);
    }
    let map: Vec<u16> = (0..1024)
        .map(|i| ((i % 32 + i / 32) % 4 + 1) as u16)
        .collect();
    vram(&mut p, 0x400, &map);
    vram(&mut p, 0x1000, &[0; 64]);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    run(&mut p);
    let base: Vec<u32> = (0..4).map(|c| px(&p, c * 8, 0)).collect();
    assert_eq!(base, vec![rgb(RED), rgb(GREEN), rgb(BLUE), rgb(cols[3])]);
    // Entry 0 drives screen column 1 (column 0 has no entry).
    vram(&mut p, 0x1000, &[0x2000 | 16]);
    vram(&mut p, 0x1000 + 32 + 1, &[0x2000 | 16]);
    vram(&mut p, 0x1000 + 2, &[0x4000 | 16]);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED), "column 0 untouched");
    assert_eq!(px(&p, 8, 0), rgb(cols[3]), "H offset: tile column 3");
    assert_eq!(px(&p, 16, 0), rgb(RED), "V offset: tile row 2");
    assert_eq!(px(&p, 24, 0), rgb(cols[3]), "BG2-only entry ignored");
}

#[test]
fn offset_per_tile_mode4_single_entry() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x04);
    wr(&mut p, 0x0B, 0x32);
    wr(&mut p, 0x08, 0x08);
    wr(&mut p, 0x09, 0x10);
    vram(&mut p, 0x3008, &solid(2, 1));
    let map: Vec<u16> = (0..1024)
        .map(|i| 1 | (((i % 32 + i / 32) % 4) as u16) << 10)
        .collect();
    vram(&mut p, 0x800, &map);
    let cols = [RED, GREEN, BLUE, c5(31, 31, 0)];
    for k in 0..4 {
        cg(&mut p, k * 4 + 1, cols[k as usize]);
    }
    vram(&mut p, 0x1000, &[0xC000 | 16, 0x4000 | 16]);
    on(&mut p);
    wr(&mut p, 0x2C, 2);
    run(&mut p);
    assert_eq!(px(&p, 8, 0), rgb(cols[3]), "bit 15: vertical");
    assert_eq!(px(&p, 16, 0), rgb(RED), "horizontal");
    assert_eq!(px(&p, 24, 0), rgb(cols[3]), "no entry: column 3");
}

// ------------------------------------------------------- hi-res / interlace

#[test]
fn hires_mode5_main_odd_sub_even() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x05);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x07, 0x04);
    vram(&mut p, 0x2010, &solid(4, 1));
    vram(&mut p, 0x2020, &solid(4, 2));
    fill_map(&mut p, 0x400, 1);
    cg(&mut p, 0, c5(1, 1, 1));
    cg(&mut p, 1, RED);
    cg(&mut p, 2, GREEN);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    run(&mut p);
    let (_, w, h) = p.frame();
    assert_eq!((w, h), (512, 224));
    assert_eq!(px(&p, 1, 0), rgb(RED));
    assert_eq!(px(&p, 9, 0), rgb(GREEN), "16-wide tile, second half");
    assert_eq!(px(&p, 17, 0), rgb(RED));
    assert_eq!(px(&p, 8, 0), rgb(c5(1, 1, 1)), "empty sub screen");
    wr(&mut p, 0x2D, 1);
    run(&mut p);
    assert_eq!(px(&p, 8, 0), rgb(GREEN));
    assert_eq!(px(&p, 6, 0), rgb(RED));
}

#[test]
fn pseudo_hires_and_normal_width() {
    let mut p = ppu();
    two_layers(&mut p, 1, 2);
    cg(&mut p, 1, RED);
    cg(&mut p, 2, GREEN);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    wr(&mut p, 0x2D, 2);
    run(&mut p);
    assert_eq!(p.frame().1, 256);
    wr(&mut p, 0x33, 0x08);
    run(&mut p);
    assert_eq!(p.frame().1, 512);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
    assert_eq!(px(&p, 1, 0), rgb(RED));
}

#[test]
fn interlace_and_overscan_heights_and_field_weave() {
    let mut p = ppu();
    on(&mut p);
    wr(&mut p, 0x33, 0x04);
    run(&mut p);
    assert_eq!(p.frame().2, 239);
    assert_eq!(p.visible_lines(), 239);
    wr(&mut p, 0x33, 0x05);
    run(&mut p);
    assert_eq!(p.frame().2, 478);
    wr(&mut p, 0x33, 0x01);
    assert!(p.interlace());
    cg(&mut p, 0, RED);
    run(&mut p);
    let f1 = p.field as usize;
    cg(&mut p, 0, GREEN);
    run(&mut p);
    assert_eq!(p.frame().2, 448);
    assert_eq!(px(&p, 0, f1), rgb(RED));
    assert_eq!(px(&p, 0, 1 - f1), rgb(GREEN));
    let mut r = p.read(0x3F, 0, VB, 0);
    assert_eq!(r >> 7, p.field as u8);
    run(&mut p);
    r ^= p.read(0x3F, 0, VB, 0);
    assert_eq!(r & 0x80, 0x80, "field alternates");
}

#[test]
fn interlaced_hires_doubles_bg_lines() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x05);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x07, 0x04);
    vram(&mut p, 0x2010, &tile(4, |_, y| 1 + (y as u8 & 1)));
    vram(&mut p, 0x2020, &tile(4, |_, y| 1 + (y as u8 & 1)));
    fill_map(&mut p, 0x400, 1);
    cg(&mut p, 1, RED);
    cg(&mut p, 2, GREEN);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    wr(&mut p, 0x33, 0x01);
    run(&mut p);
    run(&mut p);
    // Field 0 fetches even BG lines, field 1 odd ones.
    assert_eq!(px(&p, 1, 0), rgb(RED));
    assert_eq!(px(&p, 1, 1), rgb(GREEN));
}

#[test]
fn obj_interlace_halves_sprite_height() {
    let mut p = ppu();
    vram(&mut p, 0, &solid(4, 1));
    vram(&mut p, 16, &solid(4, 1));
    vram(&mut p, 256, &solid(4, 1));
    vram(&mut p, 272, &solid(4, 1));
    cg(&mut p, 129, RED);
    let mut o = oam_blank();
    spr(&mut o, 0, 0, 10, 0, 0, true);
    oam_load(&mut p, &o);
    on(&mut p);
    wr(&mut p, 0x2C, 0x10);
    run(&mut p);
    assert_eq!(px(&p, 0, 25), rgb(RED));
    wr(&mut p, 0x33, 0x02);
    run(&mut p);
    assert_eq!(px(&p, 0, 17), rgb(RED));
    assert_eq!(px(&p, 0, 18), 0);
}

// ----------------------------------------------------------- colour math

fn math_scene() -> Ppu {
    let mut p = ppu();
    two_layers(&mut p, 1, 2);
    cg(&mut p, 1, c5(10, 10, 10));
    cg(&mut p, 2, c5(25, 4, 8));
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    wr(&mut p, 0x2D, 2);
    wr(&mut p, 0x30, 0x02);
    p
}

#[test]
fn colour_math_add_sub_half() {
    let mut p = math_scene();
    for (adsub, want) in [
        (0x01, c5(31, 14, 18)),
        (0x81, c5(0, 6, 2)),
        (0x41, c5(17, 7, 9)),
        (0xC1, c5(0, 3, 1)),
        (0x00, c5(10, 10, 10)),
    ] {
        wr(&mut p, 0x31, adsub);
        run(&mut p);
        assert_eq!(px(&p, 0, 0), rgb(want), "CGADSUB {adsub:02X}");
    }
}

#[test]
fn colour_math_fixed_colour_and_backdrop_half_rule() {
    let mut p = math_scene();
    wr(&mut p, 0x32, 0x25);
    wr(&mut p, 0x32, 0x46);
    wr(&mut p, 0x32, 0x87);
    wr(&mut p, 0x30, 0x00);
    wr(&mut p, 0x31, 0x01);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(c5(15, 16, 17)));
    wr(&mut p, 0x31, 0x41);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(c5(7, 8, 8)), "fixed colour halves");
    // Sub screen enabled but empty: backdrop = fixed colour, no halving.
    wr(&mut p, 0x30, 0x02);
    wr(&mut p, 0x2D, 0);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(c5(15, 16, 17)));
    // Backdrop math (bit 5).
    wr(&mut p, 0x2C, 0);
    cg(&mut p, 0, c5(1, 1, 1));
    wr(&mut p, 0x31, 0x20);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(c5(6, 7, 8)));
}

#[test]
fn obj_palettes_4_to_7_only_take_math() {
    let mut p = math_scene();
    vram(&mut p, 0, &solid(4, 1));
    let mut o = oam_blank();
    spr(&mut o, 0, 0, 0, 0, 3 << 1 | 0x30, false);
    spr(&mut o, 1, 8, 0, 0, 4 << 1 | 0x30, false);
    oam_load(&mut p, &o);
    cg(&mut p, 128 + 3 * 16 + 1, c5(1, 1, 1));
    cg(&mut p, 128 + 4 * 16 + 1, c5(1, 1, 1));
    wr(&mut p, 0x2C, 0x11);
    wr(&mut p, 0x31, 0x10);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(c5(1, 1, 1)));
    assert_eq!(px(&p, 8, 0), rgb(c5(26, 5, 9)));
}

#[test]
fn colour_window_clip_and_prevent_math() {
    let mut p = math_scene();
    wr(&mut p, 0x26, 50);
    wr(&mut p, 0x27, 150);
    wr(&mut p, 0x25, 0x20);
    wr(&mut p, 0x30, 0x80);
    run(&mut p);
    assert_eq!(px(&p, 100, 0), 0);
    assert_eq!(px(&p, 25, 0), rgb(c5(10, 10, 10)));
    wr(&mut p, 0x30, 0x40);
    run(&mut p);
    assert_eq!(px(&p, 100, 0), rgb(c5(10, 10, 10)));
    assert_eq!(px(&p, 25, 0), 0);
    wr(&mut p, 0x31, 0x01);
    wr(&mut p, 0x30, 0x12);
    run(&mut p);
    assert_eq!(px(&p, 100, 0), rgb(c5(31, 14, 18)));
    assert_eq!(px(&p, 25, 0), rgb(c5(10, 10, 10)));
    wr(&mut p, 0x30, 0x22);
    run(&mut p);
    assert_eq!(px(&p, 100, 0), rgb(c5(10, 10, 10)));
    assert_eq!(px(&p, 25, 0), rgb(c5(31, 14, 18)));
    // Clipped main + half: added but not halved.
    wr(&mut p, 0x30, 0xC2);
    wr(&mut p, 0x31, 0x41);
    run(&mut p);
    assert_eq!(px(&p, 25, 0), rgb(c5(25, 4, 8)));
}

// --------------------------------------------------------------- windows

#[test]
fn window_logic_ops_invert_and_masks() {
    let mut p = math_scene();
    wr(&mut p, 0x30, 0);
    wr(&mut p, 0x2D, 0);
    wr(&mut p, 0x26, 50);
    wr(&mut p, 0x27, 150);
    wr(&mut p, 0x28, 100);
    wr(&mut p, 0x29, 200);
    wr(&mut p, 0x2E, 1);
    wr(&mut p, 0x23, 0x0A);
    let xs = [25, 75, 125, 175, 225];
    let bg = rgb(c5(10, 10, 10));
    for (log, masked) in [
        (0, [false, true, true, true, false]),
        (1, [false, false, true, false, false]),
        (2, [false, true, false, true, false]),
        (3, [true, false, true, false, true]),
    ] {
        wr(&mut p, 0x2A, log);
        run(&mut p);
        for (x, m) in xs.iter().zip(masked) {
            assert_eq!(px(&p, *x, 0) != bg, m, "logic {log} x {x}");
        }
    }
    wr(&mut p, 0x23, 0x03);
    run(&mut p);
    let got: Vec<bool> = xs.iter().map(|&x| px(&p, x, 0) != bg).collect();
    assert_eq!(got, [true, false, false, true, true]);
    // Without TMW the window does nothing to the main screen.
    wr(&mut p, 0x2E, 0);
    run(&mut p);
    assert!(xs.iter().all(|&x| px(&p, x, 0) == bg));
    // TSW masks the sub screen only: inside, math falls back to the
    // fixed colour (black here).
    wr(&mut p, 0x23, 0x20);
    wr(&mut p, 0x2D, 2);
    wr(&mut p, 0x2F, 2);
    wr(&mut p, 0x30, 2);
    wr(&mut p, 0x31, 1);
    run(&mut p);
    assert_eq!(px(&p, 100, 0), bg);
    assert_eq!(px(&p, 25, 0), rgb(c5(31, 14, 18)));
}

// ---------------------------------------------------------------- mosaic

#[test]
fn mosaic_horizontal_and_vertical() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x01);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x07, 0x04);
    fill_map(&mut p, 0x400, 1);
    cg(&mut p, 1, RED);
    cg(&mut p, 2, GREEN);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    vram(&mut p, 0x2010, &tile(4, |x, _| 1 + (x as u8 & 1)));
    run(&mut p);
    assert_eq!(px(&p, 1, 0), rgb(GREEN));
    wr(&mut p, 0x06, 0x21);
    run(&mut p);
    assert_eq!(px(&p, 1, 0), rgb(RED));
    assert_eq!(px(&p, 4, 0), rgb(GREEN));
    vram(&mut p, 0x2010, &tile(4, |_, y| 1 + (y as u8 & 1)));
    wr16(&mut p, 0x0E, 0x3FF);
    run(&mut p);
    assert_eq!(px(&p, 0, 1), rgb(RED));
    assert_eq!(px(&p, 0, 3), rgb(GREEN));
    assert_eq!(px(&p, 0, 4), rgb(GREEN));
    wr(&mut p, 0x06, 0x20);
    run(&mut p);
    assert_eq!(px(&p, 0, 1), rgb(GREEN), "BG1 not enabled");
}

// ------------------------------------------------------------------- OBJ

fn obj_scene() -> Ppu {
    let mut p = ppu();
    let t = solid(4, 1);
    for k in 0..256u16 {
        vram(&mut p, k * 16, &t);
    }
    cg(&mut p, 129, RED);
    on(&mut p);
    wr(&mut p, 0x2C, 0x10);
    p
}

fn obj_extent(p: &Ppu, x: usize, y: usize) -> (usize, usize) {
    let red = rgb(RED);
    let w = (x..256).take_while(|&i| px(p, i, y) == red).count();
    let h = (y..224).take_while(|&j| px(p, x, j) == red).count();
    (w, h)
}

#[test]
fn obj_all_size_pairs() {
    let mut p = obj_scene();
    for sz in 0..8u8 {
        let s = render::OBJ_SIZES[sz as usize];
        wr(&mut p, 0x01, sz << 5);
        for large in [false, true] {
            let mut o = oam_blank();
            spr(&mut o, 0, 10, 20, 0, 0, large);
            oam_load(&mut p, &o);
            run(&mut p);
            let want = if large { (s[2], s[3]) } else { (s[0], s[1]) };
            assert_eq!(
                obj_extent(&p, 10, 20),
                (want.0 as usize, want.1 as usize),
                "size {sz} large {large}"
            );
        }
    }
}

#[test]
fn obj_x_wraps_and_y_wraps() {
    let mut p = obj_scene();
    let mut o = oam_blank();
    spr(&mut o, 0, 500, 50, 0, 0, true);
    spr(&mut o, 1, 100, 250, 0, 0, true);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(px(&p, 3, 50), rgb(RED));
    assert_eq!(px(&p, 4, 50), 0);
    assert_eq!(obj_extent(&p, 100, 0), (16, 10));
}

#[test]
fn obj_range_and_time_limits() {
    let mut p = obj_scene();
    let mut o = oam_blank();
    for s in 0..33 {
        spr(&mut o, s, 0, 0, 0, 0, false);
    }
    spr(&mut o, 32, 200, 0, 0, 0, false);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(p.read(0x3E, 0, VB, 0) & 0xC0, 0x40);
    assert_eq!(px(&p, 200, 0), 0, "33rd sprite dropped");
    // Flags clear at the end of V-blank.
    spr(&mut o, 32, 0, 240, 0, 0, false);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(p.read(0x3E, 0, VB, 0) & 0xC0, 0);
    // 18 16x16 sprites = 36 slivers: the last one loses both.
    let mut o = oam_blank();
    for s in 0..18 {
        spr(&mut o, s, 0, 0, 0, 0, true);
    }
    spr(&mut o, 17, 100, 0, 0, 0, true);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(p.read(0x3E, 0, VB, 0) & 0xC0, 0x80);
    assert_eq!(px(&p, 100, 0), 0);
    spr(&mut o, 16, 0, 240, 0, 0, true);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(p.read(0x3E, 0, VB, 0) & 0xC0, 0);
    assert_eq!(px(&p, 100, 0), rgb(RED));
}

#[test]
fn obj_priority_rotation() {
    let mut p = obj_scene();
    cg(&mut p, 128 + 16 + 1, GREEN);
    let mut o = oam_blank();
    spr(&mut o, 0, 0, 0, 0, 0, false);
    spr(&mut o, 5, 0, 0, 0, 1 << 1, false);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    wr(&mut p, 0x02, 10);
    wr(&mut p, 0x03, 0x80);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
}

#[test]
fn obj_priority_against_bgs_and_name_select() {
    let mut p = ppu();
    two_layers(&mut p, 1, 2);
    wr(&mut p, 0x05, 0x02);
    fill_map(&mut p, 0x800, 1 | 0x2000);
    cg(&mut p, 2, GREEN);
    wr(&mut p, 0x01, 0x02);
    vram(&mut p, 0x4000, &solid(4, 1));
    cg(&mut p, 129, RED);
    on(&mut p);
    wr(&mut p, 0x2C, 0x12);
    let mut o = oam_blank();
    spr(&mut o, 0, 0, 0, 0, 0x10, false);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN), "BG2 high over OBJ 1");
    spr(&mut o, 0, 0, 0, 0, 0x20, false);
    oam_load(&mut p, &o);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED), "OBJ 2 over BG2 high");
    // Tile $100 lives (name select + 1) * $1000 words above the base.
    vram(&mut p, 0x4000 + 0x2000, &solid(4, 2));
    cg(&mut p, 130, BLUE);
    spr(&mut o, 0, 0, 0, 0, 0x21, false);
    oam_load(&mut p, &o);
    wr(&mut p, 0x01, 0x0A);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(BLUE));
}

// ------------------------------------------------------- latches / memory

#[test]
fn scroll_write_twice_latches() {
    let mut p = ppu();
    wr(&mut p, 0x0D, 0x15);
    wr(&mut p, 0x0D, 0x03);
    assert_eq!(p.bg_hofs[0], 0x315);
    // VOFS shares the previous-byte latch...
    wr(&mut p, 0x0E, 0x01);
    assert_eq!(p.bg_vofs[0], 0x103);
    // ...but not the old-byte latch HOFS takes its low 3 bits from.
    wr(&mut p, 0x0F, 0x00);
    assert_eq!(p.bg_hofs[1], 0x003);
    wr(&mut p, 0x0F, 0x02);
    assert_eq!(p.bg_hofs[1], 0x200);
    // Mode 7 latch: separate from the BG one.
    wr(&mut p, 0x1F, 0x34);
    wr(&mut p, 0x1F, 0x12);
    assert_eq!(p.m7x, sext13(0x1234));
    wr16(&mut p, 0x20, 0x1FFF);
    assert_eq!(p.m7y, -1);
}

#[test]
fn multiplication_result() {
    let mut p = ppu();
    wr16(&mut p, 0x1B, 0xFFFE);
    wr(&mut p, 0x1C, 0x00);
    wr(&mut p, 0x1C, 0x03);
    let r: Vec<u8> = (0x34..=0x36).map(|r| p.read(r, 0, VB, 0)).collect();
    assert_eq!(r, [0xFA, 0xFF, 0xFF]);
    wr16(&mut p, 0x1B, 0x1234);
    wr(&mut p, 0x1C, 0x80);
    let v = (0x34..=0x36u8).fold(0u32, |a, r| {
        a | (p.read(r, 0, VB, 0) as u32) << (8 * (r - 0x34))
    });
    assert_eq!(v, (0x1234i32 * -128) as u32 & 0xFF_FFFF);
}

#[test]
fn vmain_translation_and_steps() {
    let mut p = ppu();
    wr(&mut p, 0x15, 0x04);
    vaddr(&mut p, 0x0021);
    wr(&mut p, 0x18, 0xAB);
    assert_eq!(p.vram[9], 0xAB);
    wr(&mut p, 0x15, 0x08);
    vaddr(&mut p, 0x0041);
    wr(&mut p, 0x18, 0xCD);
    assert_eq!(p.vram[9], 0xCD);
    wr(&mut p, 0x15, 0x0C);
    vaddr(&mut p, 0x0081);
    wr(&mut p, 0x18, 0xEF);
    assert_eq!(p.vram[9], 0xEF);
    for (vm, step) in [(0x00, 1), (0x01, 32), (0x02, 128), (0x03, 128)] {
        wr(&mut p, 0x15, vm);
        vaddr(&mut p, 0x100);
        wr(&mut p, 0x19, 0x11);
        assert_eq!(p.vaddr, 0x100, "high write without bit 7");
        wr(&mut p, 0x18, 0x22);
        assert_eq!(p.vaddr, 0x100 + step);
        assert_eq!(p.vram[0x100], 0x1122);
    }
    wr(&mut p, 0x15, 0x80);
    vaddr(&mut p, 0x200);
    wr(&mut p, 0x18, 0x01);
    assert_eq!(p.vaddr, 0x200);
    wr(&mut p, 0x19, 0x02);
    assert_eq!(p.vaddr, 0x201);
}

#[test]
fn vram_read_prefetch_buffer() {
    let mut p = ppu();
    vram(&mut p, 0x100, &[0x1234, 0x5678]);
    wr(&mut p, 0x15, 0x80);
    // Setting the address prefetches the word there.
    vaddr(&mut p, 0x100);
    p.vram[0x100] = 0xAAAA;
    assert_eq!(p.read(0x39, 0, VB, 0), 0x34);
    assert_eq!(p.vaddr, 0x100);
    assert_eq!(p.read(0x3A, 0, VB, 0), 0x12);
    assert_eq!(p.vaddr, 0x101);
    // The refill reads the address before the step.
    assert_eq!(p.vbuf, 0xAAAA);
    assert_eq!(p.read(0x39, 0, VB, 0), 0xAA);
    assert_eq!(p.read(0x3A, 0, VB, 0), 0xAA);
    assert_eq!(p.vbuf, 0x5678);
}

#[test]
fn vram_writes_dropped_during_active_display() {
    let mut p = ppu();
    on(&mut p);
    p.start_line(0);
    p.start_line(10);
    wr(&mut p, 0x15, 0x80);
    vaddr(&mut p, 0x40);
    p.write(0x18, 0x55, 300, 10);
    p.write(0x19, 0x66, 300, 10);
    assert_eq!(p.vram[0x40], 0);
    assert_eq!(p.vaddr, 0x41, "address still steps");
    p.end_line(10);
    p.start_vblank();
    vram(&mut p, 0x40, &[0x6655]);
    assert_eq!(p.vram[0x40], 0x6655);
    // Forced blank opens VRAM mid-frame too.
    p.start_line(0);
    wr(&mut p, 0x00, 0x80);
    vram(&mut p, 0x41, &[0x7777]);
    assert_eq!(p.vram[0x41], 0x7777);
}

#[test]
fn cgram_write_latch_and_read_open_bus() {
    let mut p = ppu();
    cg(&mut p, 3, 0xFFFF);
    assert_eq!(p.cgram[3], 0x7FFF);
    p.ppu2_bus = 0x80;
    wr(&mut p, 0x21, 3);
    assert_eq!(p.read(0x3B, 0, VB, 0), 0xFF);
    assert_eq!(p.read(0x3B, 0, VB, 0), 0xFF);
    // Index 4 is zero: bit 7 of its high byte reads PPU2 open bus.
    p.ppu2_bus = 0x00;
    assert_eq!(p.read(0x3B, 0, VB, 0), 0x00);
    assert_eq!(p.read(0x3B, 0, VB, 0), 0x00);
    wr(&mut p, 0x21, 4);
    p.read(0x3B, 0, VB, 0);
    p.ppu2_bus = 0x80;
    assert_eq!(p.read(0x3B, 0, VB, 0), 0x80);
    // A lone low write doesn't commit.
    wr(&mut p, 0x21, 5);
    wr(&mut p, 0x22, 0x1F);
    assert_eq!(p.cgram[5], 0);
}

#[test]
fn open_bus_status_and_counter_latches() {
    let mut p = Ppu::new(true);
    wr16(&mut p, 0x1B, 0x0010);
    wr(&mut p, 0x1C, 0x01);
    assert_eq!(p.read(0x34, 0, VB, 0xEE), 0x10);
    // Write-only PPU1 ports read PPU1's latch; others the CPU bus.
    assert_eq!(p.read(0x04, 0, VB, 0xEE), 0x10);
    assert_eq!(p.read(0x2A, 0, VB, 0xEE), 0x10);
    assert_eq!(p.read(0x00, 0, VB, 0xEE), 0xEE);
    assert_eq!(p.read(0x37, 0x123, 0x105, 0xEE), 0xEE);
    p.ppu1_bus = 0x10;
    assert_eq!(p.read(0x3E, 0, VB, 0) & 0x3F, 0x11);
    p.ppu2_bus = 0x00;
    let s = p.read(0x3F, 0, VB, 0);
    assert_eq!(s & 0x7F, 0x40 | 0x10 | 0x03, "latch flag, PAL, version 3");
    assert_eq!(p.read(0x3F, 0, VB, 0) & 0x40, 0, "flag cleared by the read");
    p.ppu2_bus = 0x20;
    assert_eq!(p.read(0x3F, 0, VB, 0) & 0x20, 0x20);
    assert_eq!(p.read(0x3C, 0, VB, 0), 0x23);
    p.ppu2_bus = 0xFE;
    assert_eq!(p.read(0x3C, 0, VB, 0), 0xFF);
    assert_eq!(p.read(0x3D, 0, VB, 0), 0x05);
    // $213F resets both flip-flops.
    p.read(0x3F, 0, VB, 0);
    assert_eq!(p.read(0x3C, 0, VB, 0), 0x23);
    assert_eq!(p.read(0x3D, 0, VB, 0), 0x05);
    p.latch_counters(0x40, 0x107);
    assert_eq!(
        p.read(0x3D, 0, VB, 0) & 1,
        1,
        "flip-flop not reset by a latch"
    );
    let mut n = Ppu::new(false);
    assert_eq!(n.read(0x3F, 0, VB, 0) & 0x10, 0);
}

#[test]
fn oam_write_latch_high_table_and_reload() {
    let mut p = ppu();
    wr(&mut p, 0x02, 0);
    wr(&mut p, 0x03, 0);
    wr(&mut p, 0x04, 0x11);
    assert_eq!(p.oam[0], 0, "even byte waits");
    wr(&mut p, 0x04, 0x22);
    assert_eq!(&p.oam[0..2], &[0x11, 0x22]);
    wr(&mut p, 0x02, 0x00);
    wr(&mut p, 0x03, 0x01);
    wr(&mut p, 0x04, 0x55);
    assert_eq!(p.oam[0x200], 0x55, "high table is direct");
    // Mirrors over the 32 high-table bytes.
    wr(&mut p, 0x02, 0x10);
    wr(&mut p, 0x03, 0x01);
    wr(&mut p, 0x04, 0x66);
    assert_eq!(p.oam[0x200], 0x66);
    wr(&mut p, 0x02, 0x00);
    wr(&mut p, 0x03, 0x00);
    assert_eq!(p.read(0x38, 0, VB, 0), 0x11);
    assert_eq!(p.read(0x38, 0, VB, 0), 0x22);
    on(&mut p);
    wr(&mut p, 0x02, 0x08);
    wr(&mut p, 0x04, 0);
    wr(&mut p, 0x04, 0);
    assert_eq!(p.oam_addr, 0x12);
    p.start_vblank();
    assert_eq!(p.oam_addr, 0x10, "reload at V-blank start");
}

// ----------------------------------------------------- timing / display

#[test]
fn mid_line_write_lands_at_dot_offset() {
    let mut p = ppu();
    cg(&mut p, 0, RED);
    on(&mut p);
    for l in 0..=224 {
        p.start_line(l);
        if l == 5 {
            let d = FIRST_PIXEL_DOT + 100;
            p.write(0x21, 0, d, 5);
            p.write(0x22, GREEN as u8, d, 5);
            p.write(0x22, (GREEN >> 8) as u8, d, 5);
        }
        p.end_line(l);
    }
    p.start_vblank();
    assert_eq!(px(&p, 255, 3), rgb(RED));
    assert_eq!(px(&p, 99, 4), rgb(RED));
    assert_eq!(px(&p, 100, 4), rgb(GREEN));
    assert_eq!(px(&p, 0, 5), rgb(GREEN));
}

#[test]
fn mid_line_scroll_change_and_hblank_write() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x01);
    wr(&mut p, 0x0B, 0x02);
    wr(&mut p, 0x07, 0x04);
    vram(&mut p, 0x2010, &tile(4, |x, _| if x < 4 { 1 } else { 2 }));
    fill_map(&mut p, 0x400, 1);
    cg(&mut p, 1, RED);
    cg(&mut p, 2, GREEN);
    on(&mut p);
    wr(&mut p, 0x2C, 1);
    for l in 0..=224 {
        p.start_line(l);
        if l == 1 {
            p.write(0x0D, 4, FIRST_PIXEL_DOT + 16, 1);
            p.write(0x0D, 0, FIRST_PIXEL_DOT + 16, 1);
        }
        p.end_line(l);
        if l == 1 {
            // H-blank: affects the next line only.
            p.write(0x0D, 0, 300, 1);
            p.write(0x0D, 0, 300, 1);
        }
    }
    p.start_vblank();
    assert_eq!(px(&p, 8, 0), rgb(RED));
    assert_eq!(px(&p, 16, 0), rgb(GREEN));
    assert_eq!(px(&p, 16, 1), rgb(RED));
}

#[test]
fn brightness_and_forced_blank() {
    let mut p = ppu();
    cg(&mut p, 0, 0x7FFF);
    on(&mut p);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), 0xFFFFFF);
    wr(&mut p, 0x00, 0x07);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), 0x7F7F7F);
    wr(&mut p, 0x00, 0x00);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), 0);
    wr(&mut p, 0x00, 0x8F);
    run(&mut p);
    assert_eq!(px(&p, 0, 0), 0);
}

#[test]
fn save_load_round_trip_keeps_frame() {
    let mut p = math_scene();
    wr(&mut p, 0x31, 0x41);
    run(&mut p);
    let mut w = aruan_snap::Writer::new();
    p.save(&mut w);
    let mut q = ppu();
    q.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(q.frame(), p.frame());
    assert_eq!(px(&q, 0, 0), rgb(c5(17, 7, 9)));
    run(&mut p);
    run(&mut q);
    assert_eq!(q.frame(), p.frame());
    assert_eq!(q.debug_report(), p.debug_report());
    // Interlaced frames carry the woven field buffer.
    wr(&mut p, 0x33, 0x01);
    run(&mut p);
    let mut w = aruan_snap::Writer::new();
    p.save(&mut w);
    let mut q = ppu();
    q.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(q.frame(), p.frame());
    run(&mut p);
    run(&mut q);
    assert_eq!(q.frame(), p.frame());
    assert!(q.load(&mut aruan_snap::Reader::new(&w.buf[..100])).is_err());
}

#[test]
fn debug_views_and_report() {
    let mut p = math_scene();
    run(&mut p);
    let before = p.frame().0.to_vec();
    let views = p.debug_views();
    let names: Vec<&str> = views.iter().map(|v| v.0).collect();
    assert_eq!(names, ["bg1", "bg2", "bg3", "obj", "vram", "cgram"]);
    for (n, w, h, pix) in &views {
        assert_eq!(pix.len(), w * h, "{n}");
    }
    assert_eq!(views[0].3[0], rgb(c5(10, 10, 10)));
    assert!(p.debug_report().contains("mode 1"));
    assert_eq!(p.frame().0, &before[..]);
}

#[test]
fn full_frame_renders_fast() {
    let mut p = ppu();
    wr(&mut p, 0x05, 0x01);
    wr(&mut p, 0x0B, 0x32);
    wr(&mut p, 0x0C, 0x05);
    wr(&mut p, 0x07, 0x04);
    wr(&mut p, 0x08, 0x08);
    wr(&mut p, 0x09, 0x0C);
    for k in 0..64u16 {
        vram(
            &mut p,
            0x2000 + k * 16,
            &tile(4, |x, y| ((x + y + k as usize) % 16) as u8),
        );
        vram(
            &mut p,
            0x3000 + k * 16,
            &tile(4, |x, y| ((x * y + k as usize) % 16) as u8),
        );
        vram(&mut p, 0x5000 + k * 8, &tile(2, |x, y| ((x ^ y) % 4) as u8));
        vram(&mut p, 0x6000 + k * 16, &tile(4, |x, _| (x % 16) as u8));
    }
    let map: Vec<u16> = (0..1024u16)
        .map(|i| (i % 64) | (i % 7) << 10 | (i & 0x40) << 7)
        .collect();
    vram(&mut p, 0x400, &map);
    vram(&mut p, 0x800, &map);
    vram(&mut p, 0xC00, &map);
    for i in 0..=255u8 {
        cg(&mut p, i, (i as u16).wrapping_mul(0x1234) & 0x7FFF);
    }
    wr(&mut p, 0x01, 0x63);
    let mut o = oam_blank();
    for s in 0..128 {
        spr(
            &mut o,
            s,
            (s * 13 % 256) as i32,
            (s * 7 % 224) as u8,
            (s % 64) as u8,
            0x30,
            s % 3 == 0,
        );
    }
    oam_load(&mut p, &o);
    on(&mut p);
    wr(&mut p, 0x2C, 0x17);
    wr(&mut p, 0x2D, 0x02);
    wr(&mut p, 0x30, 0x02);
    wr(&mut p, 0x31, 0x43);
    wr(&mut p, 0x23, 0x02);
    wr(&mut p, 0x26, 40);
    wr(&mut p, 0x27, 200);
    wr(&mut p, 0x2E, 0x01);
    run(&mut p);
    let n = 60;
    let t = std::time::Instant::now();
    for _ in 0..n {
        run(&mut p);
    }
    let per = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    eprintln!("PPU frame: {per:.3} ms");
    assert!(per < 4.0, "{per} ms per frame");
}
