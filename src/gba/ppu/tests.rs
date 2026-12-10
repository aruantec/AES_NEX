use super::*;

const RED: u16 = 0x001F;
const GREEN: u16 = 0x03E0;
const BLUE: u16 = 0x7C00;
const WHITE: u16 = 0x7FFF;

// Register offsets.
const DISPCNT: u32 = 0x00;
const BG0CNT: u32 = 0x08;
const BG1CNT: u32 = 0x0A;
const BG2CNT: u32 = 0x0C;
const BG0HOFS: u32 = 0x10;
const BG0VOFS: u32 = 0x12;
const BG2PA: u32 = 0x20;
const BG2PB: u32 = 0x22;
const BG2PC: u32 = 0x24;
const BG2PD: u32 = 0x26;
const BG2X_L: u32 = 0x28;
const BG2X_H: u32 = 0x2A;
const BG2Y_L: u32 = 0x2C;
const WIN0H: u32 = 0x40;
const WIN1H: u32 = 0x42;
const WIN0V: u32 = 0x44;
const WIN1V: u32 = 0x46;
const WININ: u32 = 0x48;
const WINOUT: u32 = 0x4A;
const MOSAIC: u32 = 0x4C;
const BLDCNT: u32 = 0x50;
const BLDALPHA: u32 = 0x52;
const BLDY: u32 = 0x54;

fn set_pal(p: &mut Ppu, i: usize, c: u16) {
    p.pal[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
}

fn vram16(p: &mut Ppu, a: usize, v: u16) {
    p.vram[a..a + 2].copy_from_slice(&v.to_le_bytes());
}

/// Fill 4bpp tile `tile` of the char block at `base` with index `idx`.
fn solid4(p: &mut Ppu, base: usize, tile: usize, idx: u8) {
    let a = base + tile * 32;
    p.vram[a..a + 32].fill(idx | (idx << 4));
}

fn solid8(p: &mut Ppu, base: usize, tile: usize, idx: u8) {
    let a = base + tile * 64;
    p.vram[a..a + 64].fill(idx);
}

/// Set 4bpp pixel (x, y) of a tile.
fn pix4(p: &mut Ppu, base: usize, tile: usize, x: usize, y: usize, idx: u8) {
    let a = base + tile * 32 + y * 4 + x / 2;
    let b = &mut p.vram[a];
    *b = if x & 1 != 0 {
        (*b & 0x0F) | (idx << 4)
    } else {
        (*b & 0xF0) | idx
    };
}

fn oam(p: &mut Ppu, i: usize, a0: u16, a1: u16, a2: u16) {
    for (k, v) in [a0, a1, a2].into_iter().enumerate() {
        p.oam[i * 8 + k * 2..i * 8 + k * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
}

fn affine_group(p: &mut Ppu, g: usize, pa: i16, pb: i16, pc: i16, pd: i16) {
    for (k, v) in [pa, pb, pc, pd].into_iter().enumerate() {
        let a = g * 32 + 6 + k * 8;
        p.oam[a..a + 2].copy_from_slice(&(v as u16).to_le_bytes());
    }
}

/// Every OBJ off (non-affine with the disable bit).
fn hide_objs(p: &mut Ppu) {
    for i in 0..128 {
        oam(p, i, 0x0200, 0, 0);
    }
}

fn frame(p: &mut Ppu) {
    p.vblank();
    for y in 0..HEIGHT {
        p.render_line(y);
    }
}

fn px(p: &Ppu, x: usize, y: usize) -> u32 {
    p.frame[y * WIDTH + x]
}

fn rgb(c: u16) -> u32 {
    widen(c)
}

/// Mode 0 with BG0 (and optionally more) showing a solid 256x256 map of
/// tile 1 in colour index 1 of palette bank 0. Char block 0, screen
/// block `sb`.
fn solid_text_bg(p: &mut Ppu, bg: usize, sb: u16, tile: usize, idx: u8, c: u16) {
    let cb = bg; // a char block per BG keeps them apart
    p.write16(
        BG0CNT + bg as u32 * 2,
        ((cb as u16) << 2) | (sb << 8) | (bg as u16 & 3),
    );
    solid4(p, cb * 0x4000, tile, idx);
    set_pal(p, idx as usize, c);
    for e in 0..1024 {
        vram16(p, sb as usize * 0x800 + e * 2, tile as u16);
    }
}

#[test]
fn widens_bgr555_channels() {
    assert_eq!(widen(0x7FFF), 0x00FF_FFFF);
    assert_eq!(widen(RED), 0x00FF_0000);
    assert_eq!(widen(GREEN), 0x0000_FF00);
    assert_eq!(widen(BLUE), 0x0000_00FF);
    assert_eq!(widen(0x0001), 0x0008_0000);
    assert_eq!(widen(0x0010), 0x0084_0000);
}

#[test]
fn forced_blank_is_white_and_backdrop_otherwise() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0, RED);
    p.write16(DISPCNT, 0x0080);
    frame(&mut p);
    assert!(p.frame.iter().all(|&c| c == 0x00FF_FFFF));
    p.write16(DISPCNT, 0);
    frame(&mut p);
    assert!(p.frame.iter().all(|&c| c == rgb(RED)));
}

#[test]
fn text_bg_4bpp_tile_and_palette_bank() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    p.write16(DISPCNT, 0x0100);
    p.write16(BG0CNT, 8 << 8); // char block 0, screen block 8
    for x in 0..8 {
        pix4(&mut p, 0, 1, x, 0, x as u8 + 1);
        set_pal(&mut p, 32 + x + 1, (x as u16 + 1) * 3);
    }
    vram16(&mut p, 0x4000, 1 | (2 << 12));
    set_pal(&mut p, 0, BLUE);
    frame(&mut p);
    for x in 0..8 {
        assert_eq!(px(&p, x, 0), rgb((x as u16 + 1) * 3), "x={x}");
    }
    assert_eq!(px(&p, 0, 1), rgb(BLUE)); // row 1 of the tile is empty
    assert_eq!(px(&p, 8, 0), rgb(BLUE)); // tile 0 is empty
}

#[test]
fn text_bg_8bpp() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    p.write16(DISPCNT, 0x0100);
    p.write16(BG0CNT, (1 << 2) | 0x80 | (8 << 8)); // char block 1
    solid8(&mut p, 0x4000, 3, 200);
    set_pal(&mut p, 200, GREEN);
    vram16(&mut p, 0x4000 + 2, 3 | (5 << 12)); // palette bits ignored
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(0));
    assert_eq!(px(&p, 8, 0), rgb(GREEN));
    assert_eq!(px(&p, 15, 7), rgb(GREEN));
    assert_eq!(px(&p, 16, 0), rgb(0));
}

#[test]
fn text_bg_scroll_wraps_at_map_edge() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    p.write16(DISPCNT, 0x0100);
    p.write16(BG0CNT, 8 << 8);
    solid4(&mut p, 0, 1, 1);
    solid4(&mut p, 0, 2, 2);
    set_pal(&mut p, 1, RED);
    set_pal(&mut p, 2, GREEN);
    vram16(&mut p, 0x4000 + 31 * 2, 1); // map (31, 0)
    vram16(&mut p, 0x4000, 2); // map (0, 0)
    p.write16(BG0HOFS, 250);
    p.write16(BG0VOFS, 255);
    frame(&mut p);
    // Screen line 1 is map line 256 -> 0.
    assert_eq!(px(&p, 0, 1), rgb(RED));
    assert_eq!(px(&p, 5, 1), rgb(RED));
    assert_eq!(px(&p, 6, 1), rgb(GREEN));
    assert_eq!(px(&p, 13, 1), rgb(GREEN));
    assert_eq!(px(&p, 14, 1), rgb(0));
    // Line 0 is map line 255 (row 31): empty.
    assert_eq!(px(&p, 0, 0), rgb(0));
}

#[test]
fn text_bg_large_maps_use_following_screen_blocks() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    solid4(&mut p, 0, 1, 1);
    set_pal(&mut p, 1, RED);
    p.write16(DISPCNT, 0x0100);
    // 512x256: block 9 is the right half.
    p.write16(BG0CNT, (8 << 8) | (1 << 14));
    vram16(&mut p, 9 * 0x800, 1);
    p.write16(BG0HOFS, 256);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    p.write16(BG0HOFS, 0);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(0));
    // 256x512: block 9 is the lower half.
    p.write16(BG0CNT, (8 << 8) | (2 << 14));
    p.write16(BG0VOFS, 256);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    // 512x512: block 11 is bottom-right, block 10 bottom-left.
    p.vram[9 * 0x800..9 * 0x800 + 2].fill(0);
    p.write16(BG0CNT, (8 << 8) | (3 << 14));
    vram16(&mut p, 11 * 0x800, 1);
    p.write16(BG0HOFS, 256);
    p.write16(BG0VOFS, 256);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    p.write16(BG0HOFS, 0);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(0));
    vram16(&mut p, 10 * 0x800, 1);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
}

#[test]
fn text_bg_flips() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    p.write16(DISPCNT, 0x0100);
    p.write16(BG0CNT, 8 << 8);
    pix4(&mut p, 0, 1, 0, 0, 1);
    set_pal(&mut p, 1, RED);
    vram16(&mut p, 0x4000, 1);
    vram16(&mut p, 0x4000 + 2, 1 | 0x400);
    vram16(&mut p, 0x4000 + 4, 1 | 0x800);
    vram16(&mut p, 0x4000 + 6, 1 | 0xC00);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 15, 0), rgb(RED));
    assert_eq!(px(&p, 8, 0), rgb(0));
    assert_eq!(px(&p, 16, 7), rgb(RED));
    assert_eq!(px(&p, 16, 0), rgb(0));
    assert_eq!(px(&p, 31, 7), rgb(RED));
    assert_eq!(px(&p, 24, 0), rgb(0));
}

/// Mode 1, BG2 affine 128x128, char block 0, screen block 8, tile 1 =
/// solid index 5 (red).
fn affine_scene(p: &mut Ppu, wrap: bool) {
    hide_objs(p);
    p.write16(DISPCNT, 0x0401);
    p.write16(BG2CNT, (8 << 8) | if wrap { 0x2000 } else { 0 });
    solid8(p, 0, 1, 5);
    set_pal(p, 5, RED);
}

#[test]
fn affine_bg_identity_scale_and_rotation() {
    let mut p = Ppu::new();
    affine_scene(&mut p, false);
    p.vram[0x4000] = 1; // map (0, 0)
    frame(&mut p);
    assert_eq!(px(&p, 7, 7), rgb(RED));
    assert_eq!(px(&p, 8, 0), rgb(0));
    assert_eq!(px(&p, 0, 8), rgb(0));

    // Half-step per pixel: the tile covers twice the screen.
    p.write16(BG2PA, 0x80);
    p.write16(BG2PD, 0x80);
    frame(&mut p);
    assert_eq!(px(&p, 15, 15), rgb(RED));
    assert_eq!(px(&p, 16, 0), rgb(0));
    assert_eq!(px(&p, 0, 16), rgb(0));

    // Swap axes: screen (x, y) samples (y, x).
    p.vram[0x4000] = 0;
    p.vram[0x4000 + 16] = 1; // map (0, 1)
    p.write16(BG2PA, 0);
    p.write16(BG2PB, 0x100);
    p.write16(BG2PC, 0x100);
    p.write16(BG2PD, 0);
    frame(&mut p);
    assert_eq!(px(&p, 8, 0), rgb(RED));
    assert_eq!(px(&p, 15, 7), rgb(RED));
    assert_eq!(px(&p, 0, 8), rgb(0));
    assert_eq!(px(&p, 0, 0), rgb(0));
}

#[test]
fn affine_bg_overflow_wraps_or_is_transparent() {
    for wrap in [false, true] {
        let mut p = Ppu::new();
        affine_scene(&mut p, wrap);
        p.vram[0x4000 + 15] = 1; // map (15, 0): x 120..127
        // X = -8.0 (28-bit two's complement).
        let v = (-8i32 << 8) as u32 & 0x0FFF_FFFF;
        p.write16(BG2X_L, v as u16);
        p.write16(BG2X_H, (v >> 16) as u16);
        frame(&mut p);
        let want = if wrap { rgb(RED) } else { rgb(0) };
        assert_eq!(px(&p, 0, 0), want, "wrap={wrap}");
        assert_eq!(px(&p, 7, 0), want);
        assert_eq!(px(&p, 8, 0), rgb(0));
        // Past the right edge: x 128+ wraps to 0..
        assert_eq!(px(&p, 136, 0), rgb(0));
    }
}

#[test]
fn affine_reference_point_steps_and_reloads() {
    let mut p = Ppu::new();
    affine_scene(&mut p, false);
    p.write16(BG2PB, 3);
    p.write16(BG2PD, 0x100);
    p.write16(BG2X_L, 0x1000);
    p.write16(BG2Y_L, 0x0200);
    assert_eq!(p.affine[0].cur_x, 0x1000);
    p.render_line(0);
    p.render_line(1);
    assert_eq!(p.affine[0].cur_x, 0x1006);
    assert_eq!(p.affine[0].cur_y, 0x0400);
    // A write reloads that coordinate at once.
    p.write16(BG2X_H, 0);
    assert_eq!(p.affine[0].cur_x, 0x1000);
    assert_eq!(p.affine[0].cur_y, 0x0400);
    p.render_line(2);
    p.vblank();
    assert_eq!((p.affine[0].cur_x, p.affine[0].cur_y), (0x1000, 0x0200));
    // Bit 27 is the sign.
    p.write16(BG2X_H, 0x0800);
    assert_eq!(p.affine[0].cur_x, -0x0800_0000 + 0x1000);
    p.write16(BG2X_H, 0xF000); // bits 12-15 unused
    assert_eq!(p.affine[0].cur_x, 0x1000);
    // Text mode does not step BG2.
    p.write16(DISPCNT, 0x0100);
    p.render_line(0);
    assert_eq!(p.affine[0].cur_x, 0x1000);
    // Mode 2 steps BG3 too.
    p.write16(DISPCNT, 0x0002);
    p.write16(0x32, 7); // BG3PB
    p.render_line(0);
    assert_eq!(p.affine[1].cur_x, 7);
    assert_eq!(p.affine[0].cur_x, 0x1003);
}

#[test]
fn affine_bg_lines_follow_the_internal_reference() {
    let mut p = Ppu::new();
    affine_scene(&mut p, false);
    p.vram[0x4000 + 16] = 1; // map (0, 1): y 8..15
    p.write16(BG2PD, 0x200); // two texture lines per screen line
    frame(&mut p);
    assert_eq!(px(&p, 0, 3), rgb(0));
    assert_eq!(px(&p, 0, 4), rgb(RED));
    assert_eq!(px(&p, 0, 7), rgb(RED));
    assert_eq!(px(&p, 0, 8), rgb(0));
}

#[test]
fn bitmap_mode3() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0, BLUE);
    p.write16(DISPCNT, 0x0403);
    vram16(&mut p, (5 * 240 + 7) * 2, RED);
    vram16(&mut p, (159 * 240 + 239) * 2, GREEN | 0x8000);
    frame(&mut p);
    assert_eq!(px(&p, 7, 5), rgb(RED));
    assert_eq!(px(&p, 239, 159), rgb(GREEN));
    assert_eq!(px(&p, 0, 0), rgb(0)); // colour 0 is black, not transparent
    p.write16(DISPCNT, 0x0003); // BG2 off
    frame(&mut p);
    assert_eq!(px(&p, 7, 5), rgb(BLUE));
}

#[test]
fn bitmap_mode4_frame_select() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0, BLUE);
    set_pal(&mut p, 3, RED);
    set_pal(&mut p, 4, GREEN);
    p.vram[10 * 240 + 20] = 3;
    p.vram[0xA000 + 10 * 240 + 20] = 4;
    p.write16(DISPCNT, 0x0404);
    frame(&mut p);
    assert_eq!(px(&p, 20, 10), rgb(RED));
    assert_eq!(px(&p, 21, 10), rgb(BLUE)); // index 0 transparent
    p.write16(DISPCNT, 0x0414);
    frame(&mut p);
    assert_eq!(px(&p, 20, 10), rgb(GREEN));
}

#[test]
fn bitmap_mode5_size_and_frame_select() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0, BLUE);
    p.write16(DISPCNT, 0x0405);
    vram16(&mut p, (127 * 160 + 159) * 2, RED);
    vram16(&mut p, 0xA000 + (127 * 160 + 159) * 2, GREEN);
    frame(&mut p);
    assert_eq!(px(&p, 159, 127), rgb(RED));
    assert_eq!(px(&p, 160, 0), rgb(BLUE));
    assert_eq!(px(&p, 0, 128), rgb(BLUE));
    assert_eq!(px(&p, 0, 0), rgb(0));
    p.write16(DISPCNT, 0x0415);
    frame(&mut p);
    assert_eq!(px(&p, 159, 127), rgb(GREEN));
}

/// OBJ tile `t` (4bpp) solid with `idx`.
fn obj_solid4(p: &mut Ppu, t: usize, idx: u8) {
    solid4(p, 0x10000, t, idx);
}

#[test]
fn obj_regular_4bpp_and_palette_bank() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    p.write16(DISPCNT, 0x1000);
    obj_solid4(&mut p, 5, 2);
    set_pal(&mut p, 0x100 + 3 * 16 + 2, RED);
    oam(&mut p, 0, 20, 10, 5 | (3 << 12));
    frame(&mut p);
    assert_eq!(px(&p, 10, 20), rgb(RED));
    assert_eq!(px(&p, 17, 27), rgb(RED));
    assert_eq!(px(&p, 18, 20), rgb(0));
    assert_eq!(px(&p, 10, 28), rgb(0));
    assert_eq!(px(&p, 9, 20), rgb(0));
    // OBJ layer off.
    p.write16(DISPCNT, 0);
    frame(&mut p);
    assert_eq!(px(&p, 10, 20), rgb(0));
}

#[test]
fn obj_1d_and_2d_mapping() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0x101, RED);
    set_pal(&mut p, 0x102, GREEN);
    set_pal(&mut p, 0x103, BLUE);
    obj_solid4(&mut p, 1, 1); // top-right in both
    obj_solid4(&mut p, 2, 2); // bottom-left in 1D
    obj_solid4(&mut p, 32, 3); // bottom-left in 2D
    oam(&mut p, 0, 0, 1 << 14, 0); // 16x16 at (0, 0)
    p.write16(DISPCNT, 0x1040);
    frame(&mut p);
    assert_eq!(px(&p, 8, 0), rgb(RED));
    assert_eq!(px(&p, 0, 8), rgb(GREEN));
    p.write16(DISPCNT, 0x1000);
    frame(&mut p);
    assert_eq!(px(&p, 8, 0), rgb(RED));
    assert_eq!(px(&p, 0, 8), rgb(BLUE));
}

#[test]
fn obj_8bpp_tiles_take_two_numbers() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0x100 + 7, RED);
    set_pal(&mut p, 0x100 + 9, GREEN);
    solid8(&mut p, 0x10000, 2, 7); // tile numbers 4-5
    solid8(&mut p, 0x10000, 3, 9); // tile numbers 6-7
    // 16x8 (shape 1, size 0), 8bpp, tile 4, at (30, 40).
    oam(&mut p, 0, 40 | 0x2000 | (1 << 14), 30, 4);
    p.write16(DISPCNT, 0x1040);
    frame(&mut p);
    assert_eq!(px(&p, 30, 40), rgb(RED));
    assert_eq!(px(&p, 38, 47), rgb(GREEN));
    // 2D mapping ignores the low bit of the tile number.
    oam(&mut p, 0, 40 | 0x2000 | (1 << 14), 30, 5);
    p.write16(DISPCNT, 0x1000);
    frame(&mut p);
    assert_eq!(px(&p, 30, 40), rgb(RED));
}

#[test]
fn obj_flips() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    pix4(&mut p, 0x10000, 0, 0, 0, 1);
    set_pal(&mut p, 0x101, RED);
    oam(&mut p, 0, 0, 0, 0);
    oam(&mut p, 1, 0, 20 | 0x1000, 0);
    oam(&mut p, 2, 0, 40 | 0x2000, 0);
    oam(&mut p, 3, 0, 60 | 0x3000, 0);
    p.write16(DISPCNT, 0x1040);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 27, 0), rgb(RED));
    assert_eq!(px(&p, 20, 0), rgb(0));
    assert_eq!(px(&p, 40, 7), rgb(RED));
    assert_eq!(px(&p, 67, 7), rgb(RED));
}

#[test]
fn obj_affine_and_double_size() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    obj_solid4(&mut p, 0, 1);
    pix4(&mut p, 0x10000, 0, 0, 0, 2);
    set_pal(&mut p, 0x101, RED);
    set_pal(&mut p, 0x102, GREEN);
    p.write16(DISPCNT, 0x1040);

    // Identity, regular size: same as a plain OBJ.
    affine_group(&mut p, 1, 0x100, 0, 0, 0x100);
    oam(&mut p, 0, 10 | 0x100, 10 | (1 << 9), 0);
    frame(&mut p);
    assert_eq!(px(&p, 10, 10), rgb(GREEN));
    assert_eq!(px(&p, 17, 17), rgb(RED));
    assert_eq!(px(&p, 18, 10), rgb(0));

    // Double size: the 8x8 picture centred in a 16x16 box.
    oam(&mut p, 0, 10 | 0x300, 10 | (1 << 9), 0);
    frame(&mut p);
    assert_eq!(px(&p, 13, 13), rgb(0));
    assert_eq!(px(&p, 14, 14), rgb(GREEN));
    assert_eq!(px(&p, 21, 21), rgb(RED));
    assert_eq!(px(&p, 22, 22), rgb(0));

    // Double size + 2x magnification fills the whole box.
    affine_group(&mut p, 1, 0x80, 0, 0, 0x80);
    frame(&mut p);
    assert_eq!(px(&p, 10, 10), rgb(GREEN));
    assert_eq!(px(&p, 11, 11), rgb(GREEN));
    assert_eq!(px(&p, 12, 12), rgb(RED));
    assert_eq!(px(&p, 25, 25), rgb(RED));
    assert_eq!(px(&p, 26, 25), rgb(0));

    // Mirror through the matrix: sampling is centred on the box, so
    // box column 0 lands one texel past the right edge and texel 0 is
    // never reached (the picture shifts by one).
    affine_group(&mut p, 1, -0x100, 0, 0, 0x100);
    oam(&mut p, 0, 10 | 0x100, 10 | (1 << 9), 0);
    frame(&mut p);
    assert_eq!(px(&p, 10, 10), rgb(0));
    assert_eq!(px(&p, 11, 10), rgb(RED));
    assert_eq!(px(&p, 17, 10), rgb(RED));
    pix4(&mut p, 0x10000, 0, 7, 0, 2);
    frame(&mut p);
    assert_eq!(px(&p, 11, 10), rgb(GREEN));
}

#[test]
fn obj_coordinates_wrap() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    obj_solid4(&mut p, 0, 1);
    obj_solid4(&mut p, 1, 1);
    obj_solid4(&mut p, 2, 1);
    obj_solid4(&mut p, 3, 1);
    set_pal(&mut p, 0x101, RED);
    // 16x16 at Y 250, X -4 (9-bit 0x1FC).
    oam(&mut p, 0, 250, 0x1FC | (1 << 14), 0);
    p.write16(DISPCNT, 0x1040);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 11, 9), rgb(RED));
    assert_eq!(px(&p, 12, 0), rgb(0));
    assert_eq!(px(&p, 0, 10), rgb(0));
    assert_eq!(px(&p, 239, 0), rgb(0));
    // The non-affine disable bit hides it.
    oam(&mut p, 0, 250 | 0x200, 0x1FC | (1 << 14), 0);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(0));
}

#[test]
fn obj_low_tiles_hidden_in_bitmap_modes() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    obj_solid4(&mut p, 0, 1);
    obj_solid4(&mut p, 512, 1);
    set_pal(&mut p, 0x101, RED);
    oam(&mut p, 0, 0, 0, 0);
    oam(&mut p, 1, 0, 20, 512);
    p.write16(DISPCNT, 0x1043);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(0));
    assert_eq!(px(&p, 20, 0), rgb(RED));
    p.write16(DISPCNT, 0x1040);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
}

#[test]
fn bg_priority_order() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    solid_text_bg(&mut p, 0, 8, 1, 1, RED);
    solid_text_bg(&mut p, 1, 9, 1, 2, GREEN);
    p.write16(DISPCNT, 0x0300);
    // Equal priority: BG0 in front.
    p.write16(BG0CNT, (8 << 8) | 1);
    p.write16(BG1CNT, (1 << 2) | (9 << 8) | 1);
    frame(&mut p);
    assert_eq!(px(&p, 50, 50), rgb(RED));
    // BG1 priority 0 beats BG0 priority 1.
    p.write16(BG1CNT, (1 << 2) | (9 << 8));
    frame(&mut p);
    assert_eq!(px(&p, 50, 50), rgb(GREEN));
    // BG1 off.
    p.write16(DISPCNT, 0x0100);
    frame(&mut p);
    assert_eq!(px(&p, 50, 50), rgb(RED));
}

#[test]
fn obj_priority_against_bg_and_objs() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    solid_text_bg(&mut p, 0, 8, 1, 1, RED);
    p.write16(BG0CNT, (8 << 8) | 1);
    obj_solid4(&mut p, 1, 1);
    obj_solid4(&mut p, 2, 2);
    set_pal(&mut p, 0x101, GREEN);
    set_pal(&mut p, 0x102, BLUE);
    p.write16(DISPCNT, 0x1140);
    // OBJ priority 1 == BG priority 1: OBJ in front.
    oam(&mut p, 0, 0, 0, 1 | (1 << 10));
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
    // OBJ priority 2 behind BG priority 1.
    oam(&mut p, 0, 0, 0, 1 | (2 << 10));
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    // Two OBJs, same priority: the lower OAM index is in front.
    oam(&mut p, 0, 0, 0, 1);
    oam(&mut p, 1, 0, 0, 2);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(GREEN));
    // A better priority on the higher index wins.
    oam(&mut p, 0, 0, 0, 1 | (1 << 10));
    oam(&mut p, 1, 0, 0, 2);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(BLUE));
}

#[test]
fn window_rectangles_and_wrap() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0, BLUE);
    solid_text_bg(&mut p, 0, 8, 1, 1, RED);
    p.write16(DISPCNT, 0x2100);
    p.write16(WININ, 0x0001);
    p.write16(WINOUT, 0x0000);
    p.write16(WIN0H, (10 << 8) | 20);
    p.write16(WIN0V, (5 << 8) | 15);
    frame(&mut p);
    assert_eq!(px(&p, 10, 5), rgb(RED));
    assert_eq!(px(&p, 19, 14), rgb(RED));
    assert_eq!(px(&p, 9, 5), rgb(BLUE));
    assert_eq!(px(&p, 20, 5), rgb(BLUE));
    assert_eq!(px(&p, 10, 4), rgb(BLUE));
    assert_eq!(px(&p, 10, 15), rgb(BLUE));
    // X1 > X2 and Y1 > Y2 wrap around the screen edges.
    p.write16(WIN0H, (200 << 8) | 10);
    p.write16(WIN0V, (150 << 8) | 5);
    frame(&mut p);
    assert_eq!(px(&p, 5, 0), rgb(RED));
    assert_eq!(px(&p, 239, 159), rgb(RED));
    assert_eq!(px(&p, 200, 150), rgb(RED));
    assert_eq!(px(&p, 100, 0), rgb(BLUE));
    assert_eq!(px(&p, 5, 100), rgb(BLUE));
    assert_eq!(px(&p, 10, 0), rgb(BLUE));
    // X2 past the screen edge clamps; X1 == X2 is empty.
    p.write16(WIN0H, (230 << 8) | 255);
    p.write16(WIN0V, 160);
    frame(&mut p);
    assert_eq!(px(&p, 239, 0), rgb(RED));
    assert_eq!(px(&p, 0, 0), rgb(BLUE));
    p.write16(WIN0H, (50 << 8) | 50);
    frame(&mut p);
    assert_eq!(px(&p, 50, 0), rgb(BLUE));
}

#[test]
fn window_priority_and_obj_window() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    set_pal(&mut p, 0, BLUE);
    solid_text_bg(&mut p, 0, 8, 1, 1, RED);
    solid_text_bg(&mut p, 1, 9, 1, 2, GREEN);
    p.write16(BG1CNT, (1 << 2) | (9 << 8) | 1); // BG1 behind BG0
    // WIN0 shows BG1 only, WIN1 shows BG0 only; they overlap at 10..20.
    p.write16(DISPCNT, 0x6300);
    p.write16(WININ, 0x0102);
    p.write16(WINOUT, 0x0000);
    p.write16(WIN0H, (10 << 8) | 20);
    p.write16(WIN0V, 160);
    p.write16(WIN1H, 30);
    p.write16(WIN1V, 160);
    frame(&mut p);
    assert_eq!(px(&p, 15, 0), rgb(GREEN));
    assert_eq!(px(&p, 5, 0), rgb(RED));
    assert_eq!(px(&p, 25, 0), rgb(RED));
    assert_eq!(px(&p, 35, 0), rgb(BLUE));

    // OBJ window: OBJ mode 2 pixels select WINOUT's upper half.
    obj_solid4(&mut p, 1, 1);
    set_pal(&mut p, 0x101, WHITE);
    oam(&mut p, 0, 0x0800, 100, 1); // mode 2 at (100, 0)
    p.write16(DISPCNT, 0x9300 | 0x40);
    p.write16(WINOUT, 0x0200);
    frame(&mut p);
    assert_eq!(px(&p, 100, 0), rgb(GREEN));
    assert_eq!(px(&p, 107, 7), rgb(GREEN));
    assert_eq!(px(&p, 108, 0), rgb(BLUE));
    // OBJ window needs the OBJ layer on.
    p.write16(DISPCNT, 0x8300 | 0x40);
    frame(&mut p);
    assert_eq!(px(&p, 100, 0), rgb(BLUE));
}

#[test]
fn window_gates_obj_and_effects() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    solid_text_bg(&mut p, 0, 8, 1, 1, RED);
    obj_solid4(&mut p, 1, 1);
    set_pal(&mut p, 0x101, GREEN);
    oam(&mut p, 0, 0, 0, 1);
    p.write16(DISPCNT, 0x3140);
    p.write16(WIN0H, 4);
    p.write16(WIN0V, 160);
    p.write16(WININ, 0x0021); // BG0 + effects, no OBJ
    p.write16(WINOUT, 0x0011); // BG0 + OBJ, no effects
    p.write16(BLDCNT, 0x0081); // brighten BG0
    p.write16(BLDY, 16);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(WHITE)); // OBJ masked, BG0 brightened
    assert_eq!(px(&p, 4, 0), rgb(GREEN));
    assert_eq!(px(&p, 8, 0), rgb(RED)); // no effects outside
}

#[test]
fn alpha_blend_brighten_darken() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    solid_text_bg(&mut p, 0, 8, 1, 1, RED);
    solid_text_bg(&mut p, 1, 9, 1, 2, BLUE);
    p.write16(BG1CNT, (1 << 2) | (9 << 8) | 1);
    p.write16(DISPCNT, 0x0300);
    p.write16(BLDCNT, 0x0241); // BG0 first, BG1 second, alpha
    p.write16(BLDALPHA, 0x0808);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(15 | (15 << 10)));
    // Coefficients above 16 count as 16.
    p.write16(BLDALPHA, 0x0814 | 0x1000);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(31 | (31 << 10)));
    // No second target under: no blend.
    p.write16(BLDCNT, 0x0441);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    // The backdrop can be the second target.
    set_pal(&mut p, 0, BLUE);
    p.write16(DISPCNT, 0x0100);
    p.write16(BLDCNT, 0x2041);
    p.write16(BLDALPHA, 0x0808);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(15 | (15 << 10)));
    // Brighten / darken.
    p.write16(BLDCNT, 0x0081);
    p.write16(BLDY, 8);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(31 | (15 << 5) | (15 << 10)));
    p.write16(BLDCNT, 0x00C1);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(16));
    p.write16(BLDY, 31); // clamps at 16
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(0));
    // Not a first target: unchanged. The backdrop as first target.
    p.write16(DISPCNT, 0);
    p.write16(BLDCNT, 0x00E0);
    p.write16(BLDY, 16);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(0));
    p.write16(BLDCNT, 0x00C2);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(BLUE));
}

#[test]
fn semi_transparent_obj_forces_alpha() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    solid_text_bg(&mut p, 0, 8, 1, 1, BLUE);
    obj_solid4(&mut p, 1, 1);
    set_pal(&mut p, 0x101, RED);
    oam(&mut p, 0, 0x0400, 0, 1); // mode 1 (semi-transparent)
    p.write16(DISPCNT, 0x1140);
    p.write16(BLDALPHA, 0x0808);
    p.write16(BLDCNT, 0x0100); // BG0 second target, mode none
    frame(&mut p);
    let mixed = rgb(15 | (15 << 10));
    assert_eq!(px(&p, 0, 0), mixed);
    // Brightness mode: the semi-transparent blend takes precedence.
    p.write16(BLDCNT, 0x0190);
    p.write16(BLDY, 16);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), mixed);
    // Nothing to blend with: the OBJ gets the brightness effect.
    p.write16(BLDCNT, 0x0090);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(WHITE));
    p.write16(BLDCNT, 0x0000);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    // A normal OBJ does not blend without BLDCNT selecting it.
    oam(&mut p, 0, 0, 0, 1);
    p.write16(BLDCNT, 0x0100);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
}

#[test]
fn bg_mosaic() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    p.write16(DISPCNT, 0x0100);
    p.write16(BG0CNT, (8 << 8) | 0x40);
    // Tile 1: pixel (x, y) = index x + 1 on every row, colour by row.
    for y in 0..8 {
        for x in 0..8 {
            pix4(&mut p, 0, 1, x, y, (x + 1) as u8);
        }
    }
    for i in 1..9 {
        set_pal(&mut p, i, i as u16);
    }
    vram16(&mut p, 0x4000, 1);
    p.write16(MOSAIC, 0x0033); // 4x4 blocks
    frame(&mut p);
    for x in 0..4 {
        assert_eq!(px(&p, x, 0), rgb(1), "x={x}");
        assert_eq!(px(&p, x + 4, 3), rgb(5));
    }
    // Vertical: line 3 repeats line 0; make row 0 differ.
    pix4(&mut p, 0, 1, 0, 0, 8);
    frame(&mut p);
    assert_eq!(px(&p, 0, 3), rgb(8));
    assert_eq!(px(&p, 0, 4), rgb(1));
    // Mosaic bit off: unaffected.
    p.write16(BG0CNT, 8 << 8);
    frame(&mut p);
    assert_eq!(px(&p, 1, 0), rgb(2));
    assert_eq!(px(&p, 0, 3), rgb(1));
}

#[test]
fn obj_mosaic() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    for y in 0..8 {
        for x in 0..8 {
            pix4(&mut p, 0x10000, 0, x, y, (x + 1) as u8);
        }
    }
    for i in 1..9 {
        set_pal(&mut p, 0x100 + i, i as u16);
    }
    p.write16(DISPCNT, 0x1040);
    p.write16(MOSAIC, 0x1200); // OBJ H 3, V 2
    oam(&mut p, 0, 0x1000, 0, 0);
    frame(&mut p);
    assert_eq!(px(&p, 2, 0), rgb(1));
    assert_eq!(px(&p, 3, 0), rgb(4));
    assert_eq!(px(&p, 5, 0), rgb(4));
    assert_eq!(px(&p, 6, 0), rgb(7));
    // Without the OAM mosaic bit.
    oam(&mut p, 0, 0, 0, 0);
    frame(&mut p);
    assert_eq!(px(&p, 2, 0), rgb(3));
}

#[test]
fn obj_cycle_budget_limits_sprites_per_line() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    obj_solid4(&mut p, 0, 1);
    set_pal(&mut p, 0x101, RED);
    // n 64-wide OBJs off-screen on line 0 (they still cost 64 cycles),
    // then an 8x8 OBJ at (0, 0).
    let scene = |p: &mut Ppu, n: usize| {
        hide_objs(p);
        for i in 0..n {
            oam(p, i, 0, 300 | (3 << 14), 0);
        }
        oam(p, n, 0, 0, 0);
        frame(p);
        px(p, 0, 0)
    };
    p.write16(DISPCNT, 0x1040);
    assert_eq!(scene(&mut p, 18), rgb(RED)); // 1152 + 8 <= 1210
    assert_eq!(scene(&mut p, 19), rgb(0)); // 1216 already spent
    p.write16(DISPCNT, 0x1060); // H-blank interval free: 954
    assert_eq!(scene(&mut p, 14), rgb(RED));
    assert_eq!(scene(&mut p, 15), rgb(0));

    // A wide OBJ is cut where the budget ends: 1210 - 1152 = 58 px.
    p.write16(DISPCNT, 0x1040);
    hide_objs(&mut p);
    for i in 0..18 {
        oam(&mut p, i, 0, 300 | (3 << 14), 0);
    }
    for t in 0..8 {
        obj_solid4(&mut p, t, 1);
    }
    oam(&mut p, 18, 1 << 14, 3 << 14, 0); // 64x32 at (0, 0)
    frame(&mut p);
    assert_eq!(px(&p, 57, 0), rgb(RED));
    assert_eq!(px(&p, 58, 0), rgb(0));
    assert_eq!(px(&p, 58, 40), rgb(0)); // OBJ lines end at 32
    // Affine OBJs cost 10 + 2 per pixel of the box.
    hide_objs(&mut p);
    affine_group(&mut p, 0, 0x100, 0, 0, 0x100);
    // 64x64 double size -> 128-pixel box: 10 + 256 cycles each.
    for i in 0..4 {
        oam(&mut p, i, 0x300, 300 | (3 << 14), 0);
    }
    oam(&mut p, 4, 0, 0, 0);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED)); // 1064 + 8
    oam(&mut p, 4, 0x100, 0, 0); // affine 8x8: 1064 + 26
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    oam(&mut p, 4, 0x300, 0, 0); // double 8x8: 1064 + 42
    oam(&mut p, 5, 0, 0, 0);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED)); // 1106 + 8
    oam(&mut p, 4, 0x300, 0x1F0 | (3 << 14), 0); // another 266
    frame(&mut p);
    // OBJ 4 is cut after (146 - 10) / 2 = 68 box pixels, OBJ 5 never runs.
    assert_eq!(px(&p, 0, 0), rgb(0));
}

#[test]
fn register_reads_and_masks() {
    let mut p = Ppu::new();
    p.write16(DISPCNT, 0xFFFF);
    assert_eq!(p.read16(DISPCNT), Some(0xFFF7));
    p.write16(0x02, 0xFFFF);
    assert_eq!(p.read16(0x02), Some(1));
    for i in 0..4 {
        p.write16(BG0CNT + i * 2, 0xFFFF);
    }
    assert_eq!(p.read16(BG0CNT), Some(0xDFFF));
    assert_eq!(p.read16(BG1CNT), Some(0xDFFF));
    assert_eq!(p.read16(BG2CNT), Some(0xFFFF));
    assert_eq!(p.read16(0x0E), Some(0xFFFF));
    p.write16(WININ, 0xFFFF);
    p.write16(WINOUT, 0xFFFF);
    p.write16(BLDCNT, 0xFFFF);
    p.write16(BLDALPHA, 0xFFFF);
    assert_eq!(p.read16(WININ), Some(0x3F3F));
    assert_eq!(p.read16(WINOUT), Some(0x3F3F));
    assert_eq!(p.read16(BLDCNT), Some(0x3FFF));
    assert_eq!(p.read16(BLDALPHA), Some(0x1F1F));
    for off in (0x10..0x48)
        .step_by(2)
        .chain([MOSAIC, 0x4E, BLDY, 0x56, 0x58, 0x5E])
    {
        p.write16(off, 0xFFFF);
        assert_eq!(p.read16(off), None, "off={off:#x}");
    }
}

fn busy_scene(p: &mut Ppu) {
    // Four 4bpp text BGs with varied tiles, 32 OBJs, blending.
    let mut seed = 0x1234_5678u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for a in 0..0x18000 {
        p.vram[a] = rnd() as u8;
    }
    for a in 0..0x400 {
        p.pal[a] = rnd() as u8;
    }
    p.write16(DISPCNT, 0x1F40);
    for b in 0..4u16 {
        // Char blocks 0-1, screen blocks 28-31.
        p.write16(BG0CNT + b as u32 * 2, ((b & 1) << 2) | ((28 + b) << 8) | b);
        p.write16(BG0HOFS + b as u32 * 4, b * 37);
        p.write16(BG0VOFS + b as u32 * 4, b * 11);
    }
    hide_objs(p);
    for i in 0..32 {
        let y = (i * 5) as u16 & 0xFF;
        let x = (i * 7) as u16 & 0x1FF;
        oam(
            p,
            i,
            y | (if i % 4 == 0 { 0x2000 } else { 0 }),
            x | (1 << 14),
            (i as u16 * 4) | ((i as u16 & 3) << 10),
        );
    }
    p.write16(BLDCNT, 0x0F41);
    p.write16(BLDALPHA, 0x0808);
}

#[test]
fn save_load_round_trip() {
    let mut p = Ppu::new();
    busy_scene(&mut p);
    p.write16(BG2X_L, 0x1234);
    p.render_line(0);
    p.render_line(1);
    let mut w = Writer::new();
    p.save(&mut w);
    let bytes = w.buf.clone();

    let mut q = Ppu::new();
    q.load(&mut Reader::new(&bytes)).unwrap();
    assert_eq!(q.frame, p.frame);
    assert_eq!(q.affine, p.affine);
    for off in (0..0x60).step_by(2) {
        assert_eq!(q.read16(off), p.read16(off));
    }
    frame(&mut p);
    frame(&mut q);
    assert_eq!(q.frame, p.frame);
    assert!(q.load(&mut Reader::new(&bytes[..bytes.len() - 1])).is_err());
}

#[test]
fn green_swap_exchanges_neighbour_greens() {
    let mut p = Ppu::new();
    hide_objs(&mut p);
    p.write16(DISPCNT, 0x0403);
    vram16(&mut p, 0, GREEN | RED);
    vram16(&mut p, 2, BLUE);
    p.write16(0x02, 1);
    frame(&mut p);
    assert_eq!(px(&p, 0, 0), rgb(RED));
    assert_eq!(px(&p, 1, 0), rgb(GREEN | BLUE));
}

/// Release-mode timing probe:
/// `cargo test --release --lib gba::ppu::tests::line_cost -- --ignored --nocapture`
#[test]
#[ignore]
fn line_cost() {
    let mut p = Ppu::new();
    busy_scene(&mut p);
    for _ in 0..50 {
        frame(&mut p);
    }
    let frames = 2000;
    let t = std::time::Instant::now();
    for _ in 0..frames {
        frame(&mut p);
    }
    let per_line = t.elapsed().as_secs_f64() / (frames * HEIGHT) as f64;
    println!("busy mode 0 scene: {:.2} us per line", per_line * 1e6);
}
