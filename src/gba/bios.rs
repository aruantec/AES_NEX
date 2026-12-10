//! Our own BIOS: no Nintendo code. The BIOS area holds a short program
//! of ours (exception vectors and the IRQ dispatcher GBATEK describes:
//! push r0-r3, r12, lr, call the handler whose address the game left at
//! 03007FFCh, pop, return); SWI functions run in Rust (`swi`), written
//! from GBATEK's "BIOS Functions" chapters.

use aruan_arm7::Swi;

use super::bus::Bus;

/// The BIOS image: vectors at 0, the IRQ dispatcher at 128h.
pub fn image() -> Vec<u8> {
    let mut b = vec![0u8; 0x4000];
    let mut put = |at: usize, w: u32| b[at..at + 4].copy_from_slice(&w.to_le_bytes());
    // Reset: branch to self (never used — games start directly).
    put(0x00, 0xEAFF_FFFE);
    // Undefined instruction / SWI / aborts / FIQ: return to the caller.
    put(0x04, 0xE1B0_F00E); // movs pc, lr
    put(0x08, 0xE1B0_F00E); // movs pc, lr
    put(0x0C, 0xE25E_F004); // subs pc, lr, #4
    put(0x10, 0xE25E_F008); // subs pc, lr, #8
    put(0x1C, 0xE25E_F004); // subs pc, lr, #4
    // IRQ: b 128h
    put(0x18, 0xEA00_0042);
    put(0x128, 0xE92D_500F); // stmfd sp!, {r0-r3, r12, lr}
    put(0x12C, 0xE3A0_0301); // mov r0, #04000000h
    put(0x130, 0xE28F_E000); // add lr, pc, #0
    put(0x134, 0xE510_F004); // ldr pc, [r0, #-4]  (03FFFFFCh = 03007FFCh)
    put(0x138, 0xE8BD_500F); // ldmfd sp!, {r0-r3, r12, lr}
    put(0x13C, 0xE25E_F004); // subs pc, lr, #4
    // Not code: what a BIOS read returns after an IRQ returns is the word
    // the pipeline fetched last, at 13Ch+8 — GBATEK documents E55EC002h.
    put(0x144, 0xE55E_C002);
    b
}

/// Where the BIOS keeps its interrupt flags for IntrWait.
const BIOS_IF: u32 = 0x0300_7FF8;

pub fn swi(bus: &mut Bus, n: u8, r: &mut [u32; 4]) -> Swi {
    match n {
        0x00 => soft_reset(bus),
        0x01 => {
            register_ram_reset(bus, r[0]);
            Swi::Done
        }
        0x02 | 0x27 => {
            bus.halted = true;
            Swi::Done
        }
        0x03 => {
            bus.halted = true;
            Swi::Done
        }
        0x04 => intr_wait(bus, r),
        0x05 => {
            r[0] = 1;
            r[1] = 1;
            intr_wait(bus, r)
        }
        0x06 => {
            div(r, r[0] as i32, r[1] as i32);
            Swi::Done
        }
        0x07 => {
            div(r, r[1] as i32, r[0] as i32);
            Swi::Done
        }
        0x08 => {
            r[0] = isqrt(r[0]);
            Swi::Done
        }
        0x09 => {
            let t = (r[0] as i16) as f64 / 16384.0;
            let a = t.atan() / std::f64::consts::FRAC_PI_2 * 16384.0;
            r[0] = (a.round() as i32 as u32) & 0xFFFF;
            r[0] = sign16(r[0]);
            Swi::Done
        }
        0x0A => {
            let (x, y) = ((r[0] as i16) as f64, (r[1] as i16) as f64);
            let mut a = y.atan2(x);
            if a < 0.0 {
                a += std::f64::consts::TAU;
            }
            r[0] = ((a / std::f64::consts::TAU * 65536.0).round() as u32) & 0xFFFF;
            Swi::Done
        }
        0x0B => {
            cpu_set(bus, r[0], r[1], r[2]);
            Swi::Done
        }
        0x0C => {
            cpu_fast_set(bus, r[0], r[1], r[2]);
            Swi::Done
        }
        0x0D => {
            r[0] = 0xBAAE_187F;
            Swi::Done
        }
        0x0E => {
            bg_affine_set(bus, r[0], r[1], r[2]);
            Swi::Done
        }
        0x0F => {
            obj_affine_set(bus, r[0], r[1], r[2], r[3]);
            Swi::Done
        }
        0x10 => {
            bit_unpack(bus, r[0], r[1], r[2]);
            Swi::Done
        }
        0x11 | 0x12 => {
            let out = lz77(bus, r[0]);
            write_out(bus, r[1], &out, n == 0x12);
            Swi::Done
        }
        0x13 => {
            let out = huffman(bus, r[0]);
            write_out(bus, r[1], &out, true);
            Swi::Done
        }
        0x14 | 0x15 => {
            let out = run_length(bus, r[0]);
            write_out(bus, r[1], &out, n == 0x15);
            Swi::Done
        }
        0x16 | 0x17 | 0x18 => {
            let out = diff_unfilter(bus, r[0]);
            write_out(bus, r[1], &out, n != 0x16);
            Swi::Done
        }
        0x19 => {
            let level: u16 = if r[0] == 0 { 0 } else { 0x200 };
            let cur = bus.read16_raw(0x0400_0088);
            bus.write16_raw(0x0400_0088, (cur & !0x3FE) | level);
            Swi::Done
        }
        0x1F => {
            let freq = bus.read32_raw(r[0].wrapping_add(4)) as f64;
            let key = (r[1] & 0xFF) as f64 + (r[2] & 0xFF) as f64 / 256.0;
            r[0] = (freq / 2f64.powf((180.0 - key) / 12.0)) as u32;
            Swi::Done
        }
        // MultiBoot: no link partner.
        0x25 => {
            r[0] = 1;
            Swi::Done
        }
        0x26 => Swi::Reset(0x0800_0000),
        // Sound driver functions (games link their own driver), the
        // rest: nothing to do.
        _ => Swi::Done,
    }
}

fn sign16(v: u32) -> u32 {
    v & 0xFFFF
}

fn div(r: &mut [u32; 4], num: i32, den: i32) {
    if den == 0 {
        // The real function never returns; a game doing this is broken
        // either way — give something harmless.
        r[0] = if num < 0 { u32::MAX } else { 1 };
        r[1] = num as u32;
        r[3] = 1;
        return;
    }
    let q = num.wrapping_div(den);
    r[0] = q as u32;
    r[1] = num.wrapping_rem(den) as u32;
    r[3] = q.unsigned_abs();
}

fn isqrt(v: u32) -> u32 {
    let mut x = (v as f64).sqrt() as u32;
    while (x as u64) * (x as u64) > v as u64 {
        x -= 1;
    }
    while ((x + 1) as u64) * ((x + 1) as u64) <= v as u64 {
        x += 1;
    }
    x
}

fn soft_reset(bus: &mut Bus) -> Swi {
    let to_ram = bus.read8_raw(0x0300_7FFA) != 0;
    for a in (0x0300_7E00..0x0300_8000).step_by(4) {
        bus.write32_raw(a, 0);
    }
    Swi::Reset(if to_ram { 0x0200_0000 } else { 0x0800_0000 })
}

fn register_ram_reset(bus: &mut Bus, flags: u32) {
    if flags & 1 != 0 {
        bus.ewram.fill(0);
    }
    if flags & 2 != 0 {
        bus.iwram[..0x7E00].fill(0);
    }
    if flags & 4 != 0 {
        bus.ppu.pal.fill(0);
    }
    if flags & 8 != 0 {
        bus.ppu.vram.fill(0);
    }
    if flags & 0x10 != 0 {
        bus.ppu.oam.fill(0);
    }
    if flags & 0x20 != 0 {
        for a in (0x0400_0120..0x0400_0130).step_by(2) {
            bus.write16_raw(a, 0);
        }
        bus.write16_raw(0x0400_0134, 0x8000);
    }
    if flags & 0x40 != 0 {
        for a in (0x0400_0060..0x0400_00A8).step_by(2) {
            if a != 0x0400_0088 {
                bus.write16_raw(a, 0);
            }
        }
    }
    if flags & 0x80 != 0 {
        for a in (0x0400_0000..0x0400_0060).step_by(2) {
            bus.write16_raw(a, 0);
        }
        for a in (0x0400_00B0..0x0400_0120).step_by(2) {
            bus.write16_raw(a, 0);
        }
        for a in [0x0400_0200, 0x0400_0204, 0x0400_0208] {
            bus.write16_raw(a, 0);
        }
        bus.write16_raw(0x0400_0202, 0xFFFF);
    }
    // The screen always ends up white (forced blank).
    bus.write16_raw(0x0400_0000, 0x0080);
}

/// IntrWait / VBlankIntrWait. The SWI is executed again after every
/// interrupt until a wanted flag is set at 03007FF8h; only the FIRST
/// execution discards old flags (`bus.intr_wait` marks the repeats —
/// VBlankIntrWait sets r0 = 1 itself each time, and discarding on every
/// repeat threw away the flag the game's handler had just set: games
/// waiting on V-blank never got past their first frame).
fn intr_wait(bus: &mut Bus, r: &mut [u32; 4]) -> Swi {
    let want = r[1] as u16;
    if r[0] & 1 != 0 && !bus.intr_wait {
        let f = bus.read16_raw(BIOS_IF);
        bus.write16_raw(BIOS_IF, f & !want);
    }
    bus.ime = 1;
    let f = bus.read16_raw(BIOS_IF);
    if f & want != 0 {
        bus.write16_raw(BIOS_IF, f & !want);
        bus.intr_wait = false;
        return Swi::Done;
    }
    bus.intr_wait = true;
    bus.halted = true;
    Swi::Repeat
}

/// Source addresses in the BIOS area are refused (GBATEK).
fn bios_source(src: u32, bytes: u32) -> bool {
    src < 0x4000 || src.wrapping_add(bytes) < 0x4000
}

fn cpu_set(bus: &mut Bus, src: u32, dst: u32, ctl: u32) {
    let n = ctl & 0x1F_FFFF;
    let fill = ctl & (1 << 24) != 0;
    if ctl & (1 << 26) != 0 {
        let (mut s, mut d) = (src & !3, dst & !3);
        if bios_source(s, n * 4) {
            return;
        }
        let v = bus.read32_raw(s);
        for _ in 0..n {
            let x = if fill { v } else { bus.read32_raw(s) };
            bus.write32_raw(d, x);
            if !fill {
                s = s.wrapping_add(4);
            }
            d = d.wrapping_add(4);
        }
    } else {
        let (mut s, mut d) = (src & !1, dst & !1);
        if bios_source(s, n * 2) {
            return;
        }
        let v = bus.read16_raw(s);
        for _ in 0..n {
            let x = if fill { v } else { bus.read16_raw(s) };
            bus.write16_raw(d, x);
            if !fill {
                s = s.wrapping_add(2);
            }
            d = d.wrapping_add(2);
        }
    }
}

fn cpu_fast_set(bus: &mut Bus, src: u32, dst: u32, ctl: u32) {
    let n = (ctl & 0x1F_FFFF).div_ceil(8) * 8;
    let fill = ctl & (1 << 24) != 0;
    let (mut s, mut d) = (src & !3, dst & !3);
    if bios_source(s, n * 4) {
        return;
    }
    let v = bus.read32_raw(s);
    for _ in 0..n {
        let x = if fill { v } else { bus.read32_raw(s) };
        bus.write32_raw(d, x);
        if !fill {
            s = s.wrapping_add(4);
        }
        d = d.wrapping_add(4);
    }
}

/// sin / cos of an 8-bit angle (the low 8 bits of the 16-bit angle are
/// ignored), 1.14 fixed point.
fn sin_cos(angle: u16) -> (i32, i32) {
    let t = (angle >> 8) as f64 * std::f64::consts::TAU / 256.0;
    ((t.sin() * 16384.0).round() as i32, (t.cos() * 16384.0).round() as i32)
}

fn bg_affine_set(bus: &mut Bus, mut src: u32, mut dst: u32, count: u32) {
    for _ in 0..count {
        let ox = bus.read32_raw(src) as i32;
        let oy = bus.read32_raw(src + 4) as i32;
        let dx = bus.read16_raw(src + 8) as i16 as i32;
        let dy = bus.read16_raw(src + 10) as i16 as i32;
        let sx = bus.read16_raw(src + 12) as i16 as i32;
        let sy = bus.read16_raw(src + 14) as i16 as i32;
        let (sin, cos) = sin_cos(bus.read16_raw(src + 16));
        let pa = (cos * sx) >> 14;
        let pb = -((sin * sx) >> 14);
        let pc = (sin * sy) >> 14;
        let pd = (cos * sy) >> 14;
        bus.write16_raw(dst, pa as u16);
        bus.write16_raw(dst + 2, pb as u16);
        bus.write16_raw(dst + 4, pc as u16);
        bus.write16_raw(dst + 6, pd as u16);
        bus.write32_raw(dst + 8, (ox - (pa * dx + pb * dy)) as u32);
        bus.write32_raw(dst + 12, (oy - (pc * dx + pd * dy)) as u32);
        src += 20;
        dst += 16;
    }
}

fn obj_affine_set(bus: &mut Bus, mut src: u32, mut dst: u32, count: u32, stride: u32) {
    for _ in 0..count {
        let sx = bus.read16_raw(src) as i16 as i32;
        let sy = bus.read16_raw(src + 2) as i16 as i32;
        let (sin, cos) = sin_cos(bus.read16_raw(src + 4));
        let p = [(cos * sx) >> 14, -((sin * sx) >> 14), (sin * sy) >> 14, (cos * sy) >> 14];
        for (k, v) in p.iter().enumerate() {
            bus.write16_raw(dst + k as u32 * stride, *v as u16);
        }
        src += 8;
        dst += 4 * stride;
    }
}

fn bit_unpack(bus: &mut Bus, src: u32, dst: u32, info: u32) {
    let len = bus.read16_raw(info) as u32;
    let sw = bus.read8_raw(info + 2) as u32;
    let dw = bus.read8_raw(info + 3) as u32;
    let off = bus.read32_raw(info + 4);
    let (base, zero_too) = (off & 0x7FFF_FFFF, off & 0x8000_0000 != 0);
    if !matches!(sw, 1 | 2 | 4 | 8) || !matches!(dw, 1 | 2 | 4 | 8 | 16 | 32) {
        return;
    }
    let (mut acc, mut bits, mut d) = (0u32, 0u32, dst & !3);
    for i in 0..len {
        let byte = bus.read8_raw(src + i) as u32;
        for k in (0..8).step_by(sw as usize) {
            let mut u = (byte >> k) & ((1 << sw) - 1);
            if u != 0 || zero_too {
                u = u.wrapping_add(base);
            }
            let m = if dw == 32 { u32::MAX } else { (1 << dw) - 1 };
            acc |= (u & m) << bits;
            bits += dw;
            if bits >= 32 {
                bus.write32_raw(d, acc);
                d += 4;
                acc = 0;
                bits = 0;
            }
        }
    }
}

fn header(bus: &mut Bus, src: u32) -> (u32, u32) {
    let h = bus.read32_raw(src & !3);
    (h & 0xFF, h >> 8)
}

fn lz77(bus: &mut Bus, src: u32) -> Vec<u8> {
    let (_, size) = header(bus, src);
    let size = size as usize;
    let mut out = Vec::with_capacity(size);
    let mut p = (src & !3) + 4;
    while out.len() < size {
        let flags = bus.read8_raw(p);
        p += 1;
        for k in (0..8).rev() {
            if out.len() >= size {
                break;
            }
            if flags >> k & 1 == 0 {
                out.push(bus.read8_raw(p));
                p += 1;
            } else {
                let b0 = bus.read8_raw(p) as usize;
                let b1 = bus.read8_raw(p + 1) as usize;
                p += 2;
                let n = (b0 >> 4) + 3;
                let disp = ((b0 & 0xF) << 8 | b1) + 1;
                for _ in 0..n {
                    let v = if disp <= out.len() { out[out.len() - disp] } else { 0 };
                    out.push(v);
                }
            }
        }
    }
    out.truncate(size);
    out
}

fn huffman(bus: &mut Bus, src: u32) -> Vec<u8> {
    let (h, size) = header(bus, src);
    let width = (h & 0xF) as u32;
    let size = size as usize;
    let src = src & !3;
    let tree_size = bus.read8_raw(src + 4) as u32;
    let root = src + 5;
    let mut stream = src + 4 + (tree_size + 1) * 2;
    let mut out = Vec::with_capacity(size + 4);
    let (mut acc, mut accbits) = (0u32, 0u32);
    let mut node = root;
    let mut node_v = bus.read8_raw(node) as u32;
    while out.len() < size && width > 0 {
        let word = bus.read32_raw(stream);
        stream += 4;
        for bit in (0..32).rev() {
            let dir = (word >> bit) & 1;
            let child = (node & !1) + (node_v & 0x3F) * 2 + 2 + dir;
            let leaf = node_v & (0x80 >> dir) != 0;
            if leaf {
                let v = bus.read8_raw(child) as u32;
                acc |= (v & ((1 << width) - 1)) << accbits;
                accbits += width;
                if accbits >= 8 {
                    let mut b = (acc & 0xFF) as u8;
                    // Units narrower than a byte fill it from bit 0 up.
                    if width >= 8 {
                        b = acc as u8;
                    }
                    out.push(b);
                    acc >>= 8;
                    accbits -= 8;
                }
                node = root;
                node_v = bus.read8_raw(root) as u32;
            } else {
                node = child;
                node_v = bus.read8_raw(child) as u32;
            }
            if out.len() >= size {
                break;
            }
        }
    }
    out.truncate(size);
    out
}

fn run_length(bus: &mut Bus, src: u32) -> Vec<u8> {
    let (_, size) = header(bus, src);
    let size = size as usize;
    let mut out = Vec::with_capacity(size);
    let mut p = (src & !3) + 4;
    while out.len() < size {
        let f = bus.read8_raw(p);
        p += 1;
        if f & 0x80 != 0 {
            let n = (f & 0x7F) as usize + 3;
            let v = bus.read8_raw(p);
            p += 1;
            out.extend(std::iter::repeat_n(v, n));
        } else {
            for _ in 0..(f & 0x7F) as usize + 1 {
                out.push(bus.read8_raw(p));
                p += 1;
            }
        }
    }
    out.truncate(size);
    out
}

fn diff_unfilter(bus: &mut Bus, src: u32) -> Vec<u8> {
    let (h, size) = header(bus, src);
    let size = size as usize;
    let p = (src & !3) + 4;
    let mut out = Vec::with_capacity(size);
    if h & 0xF == 2 {
        let mut acc = 0u16;
        for i in (0..size).step_by(2) {
            acc = acc.wrapping_add(bus.read16_raw(p + i as u32));
            out.extend_from_slice(&acc.to_le_bytes());
        }
    } else {
        let mut acc = 0u8;
        for i in 0..size {
            acc = acc.wrapping_add(bus.read8_raw(p + i as u32));
            out.push(acc);
        }
    }
    out.truncate(size);
    out
}

/// Store decompressed bytes: 8-bit writes (WRAM variants) or 16-bit
/// (VRAM variants and the functions that write whole words).
fn write_out(bus: &mut Bus, dst: u32, data: &[u8], wide: bool) {
    if wide {
        let d = dst & !1;
        for (i, c) in data.chunks(2).enumerate() {
            let v = c[0] as u16 | (*c.get(1).unwrap_or(&0) as u16) << 8;
            bus.write16_raw(d + 2 * i as u32, v);
        }
    } else {
        for (i, &b) in data.iter().enumerate() {
            bus.write8_raw(dst + i as u32, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vblank_intr_wait_keeps_the_flag_set_while_waiting() {
        use crate::gba::cart::Cart;
        let mut rom = vec![0u8; 0x400];
        rom[0xB2] = 0x96;
        let mut bus = Bus::new(Cart::new(rom).unwrap());
        let mut r = [0u32; 4];
        // A stale flag is discarded: the first call waits.
        bus.write16_raw(BIOS_IF, 1);
        assert_eq!(swi(&mut bus, 0x05, &mut r), Swi::Repeat);
        assert!(bus.halted);
        // The game's IRQ handler sets the flag; the repeated SWI (which
        // sets r0 = 1 again) must see it, not discard it.
        bus.halted = false;
        bus.write16_raw(BIOS_IF, 1);
        assert_eq!(swi(&mut bus, 0x05, &mut r), Swi::Done);
        assert_eq!(bus.read16_raw(BIOS_IF), 0, "acknowledged");
        // The next call starts a new wait.
        bus.write16_raw(BIOS_IF, 1);
        assert_eq!(swi(&mut bus, 0x05, &mut r), Swi::Repeat);
    }

    #[test]
    fn division_signs_follow_gbatek() {
        let mut r = [0u32; 4];
        div(&mut r, -1234, 10);
        assert_eq!((r[0] as i32, r[1] as i32, r[3]), (-123, -4, 123));
    }

    #[test]
    fn square_roots_are_floored() {
        assert_eq!(isqrt(2), 1);
        assert_eq!(isqrt(u32::MAX), 65535);
        assert_eq!(isqrt(144), 12);
    }

    #[test]
    fn irq_vector_reaches_the_dispatcher() {
        let b = image();
        let w = u32::from_le_bytes(b[0x18..0x1C].try_into().unwrap());
        // B offset: (target - (pc + 8)) / 4.
        assert_eq!(0x18 + 8 + ((w & 0xFF_FFFF) << 2), 0x128);
    }
}
