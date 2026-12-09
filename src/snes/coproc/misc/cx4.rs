//! Capcom Cx4 (Hitachi HG51B169, Mega Man X2/X3). A 24-bit RISC CPU
//! running 16-bit opcodes from the cartridge ROM in 256-word pages,
//! with 3 KiB of RAM at $6000-$6BFF, a 1024-entry 24-bit constant ROM
//! (sine / divide / square-root tables, "cx4.rom") and its control
//! ports at $7F40-$7FAF (banks 00-3F/80-BF).

use super::super::{CartMem, Coprocessor, Firmware};
use crate::snes::cart::Cart;
use aruan_snap::{Reader, Result, Writer};

const MASTER_HZ: u64 = 21_477_272;
const CLOCK_HZ: u64 = 20_000_000;
const MASK: u32 = 0xFF_FFFF;
const RAM: usize = 0xC00;
const ROM_FILE: &str = "cx4.rom";

/// Constants readable as operands 50h-5Fh.
const CONSTANTS: [u32; 16] = [
    0x000000, 0xFFFFFF, 0x00FF00, 0xFF0000, 0x00FFFF, 0xFFFF00, 0x800000, 0x7FFFFF, 0x008000,
    0x007FFF, 0xFF7FFF, 0xFFFF7F, 0x010000, 0xFEFFFF, 0x000100, 0x00FEFF,
];

pub struct Cx4 {
    drom: Vec<u32>,
    ram: Vec<u8>,
    /// $7F40-$7F7F as written (DMA, program base/page, vectors).
    io: [u8; 0x40],
    r: [u32; 16],
    a: u32,
    /// Product, sign-extended 48 bits.
    mul: i64,
    ext_dta: u32,
    rom_dta: u32,
    ram_dta: u32,
    ext_ptr: u32,
    ram_ptr: u32,
    /// Page register (operand of far jumps) and the executing page / PC.
    p: u16,
    page: u16,
    pc: u8,
    n: bool,
    z: bool,
    c: bool,
    v: bool,
    stack: [(u16, u8); 8],
    sp: u8,
    busy: bool,
    last: Option<u64>,
    frac: u64,
}

fn sext24(v: u32) -> i64 {
    ((v << 8) as i32 >> 8) as i64
}

fn lorom(addr: u32, len: usize) -> usize {
    let off = ((addr as usize >> 16) & 0x7F) << 15 | (addr as usize & 0x7FFF);
    if len == 0 { 0 } else { off % len }
}

impl Cx4 {
    pub fn new(cart: &Cart, fw: &Firmware) -> std::result::Result<Cx4, String> {
        // Taken from the host's files, or appended to the cartridge image.
        let len = cart.rom.len();
        let tail = (len % 0x8000 == RAM && len > RAM).then(|| &cart.rom[len - RAM..]);
        let img = fw
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(ROM_FILE))
            .map(|(_, v)| v.as_slice())
            .or(tail)
            .ok_or_else(|| format!("Cx4 cartridge needs the chip's data ROM: supply {ROM_FILE}"))?;
        if img.len() != 3072 {
            return Err(format!("{ROM_FILE}: {} bytes, expected 3072", img.len()));
        }
        Ok(Cx4::with_rom(
            img.chunks_exact(3)
                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], 0]))
                .collect(),
        ))
    }

    fn with_rom(drom: Vec<u32>) -> Cx4 {
        Cx4 {
            drom,
            ram: vec![0; RAM],
            io: [0; 0x40],
            r: [0; 16],
            a: 0,
            mul: 0,
            ext_dta: 0,
            rom_dta: 0,
            ram_dta: 0,
            ext_ptr: 0,
            ram_ptr: 0,
            p: 0,
            page: 0,
            pc: 0,
            n: false,
            z: false,
            c: false,
            v: false,
            stack: [(0, 0); 8],
            sp: 0,
            busy: false,
            last: None,
            frac: 0,
        }
    }

    fn io24(&self, at: usize) -> u32 {
        u32::from_le_bytes([self.io[at], self.io[at + 1], self.io[at + 2], 0])
    }

    /// SNES-space byte as the chip's bus sees it (ROM, or its own RAM).
    fn bus(&self, addr: u32, rom: &[u8]) -> u8 {
        let a = addr as u16;
        if a >= 0x8000 || (addr >> 16) & 0x40 != 0 {
            rom.get(lorom(addr, rom.len())).copied().unwrap_or(0)
        } else if (0x6000..0x6C00).contains(&a) {
            self.ram[a as usize - 0x6000]
        } else {
            0
        }
    }

    /// $7F47: copy from SNES ROM into the chip's RAM.
    fn dma(&mut self, rom: &[u8]) {
        let src = self.io24(0x00);
        let len = u16::from_le_bytes([self.io[0x03], self.io[0x04]]) as u32;
        let dst = u16::from_le_bytes([self.io[0x05], self.io[0x06]]) as u32;
        for i in 0..len {
            let b = self.bus((src & 0xFF_0000) | (src.wrapping_add(i) & 0xFFFF), rom);
            let d = (dst.wrapping_add(i) as usize).wrapping_sub(0x6000) % RAM;
            self.ram[d] = b;
        }
    }

    fn fetch(&self, rom: &[u8]) -> u16 {
        let base = lorom(self.io24(0x09), usize::MAX);
        let at = base + (self.page as usize * 256 + self.pc as usize) * 2;
        let len = rom.len().max(1);
        u16::from_le_bytes([
            rom.get(at % len).copied().unwrap_or(0),
            rom.get((at + 1) % len).copied().unwrap_or(0),
        ])
    }

    fn advance(&mut self) {
        self.pc = self.pc.wrapping_add(1);
        if self.pc == 0 {
            self.page = self.page.wrapping_add(1);
        }
    }

    fn reg(&self, op: u8, rom: &[u8]) -> u32 {
        match op {
            0x00 => self.a,
            0x01 => (self.mul >> 24) as u32 & MASK,
            0x02 => self.mul as u32 & MASK,
            0x03 => self.ext_dta,
            0x08 => self.rom_dta,
            0x0C => self.ram_dta,
            0x13 => self.ext_ptr,
            0x1C => self.ram_ptr,
            0x2E => self.bus(self.ext_ptr, rom) as u32,
            0x50..=0x5F => CONSTANTS[op as usize - 0x50],
            0x60..=0x6F => self.r[op as usize - 0x60],
            _ => 0,
        }
    }

    fn set_reg(&mut self, op: u8, v: u32) {
        let v = v & MASK;
        match op {
            0x00 => self.a = v,
            0x01 => self.mul = (sext24(v) << 24) | (self.mul & MASK as i64),
            0x02 => self.mul = (self.mul & !(MASK as i64)) | v as i64,
            0x03 => self.ext_dta = v,
            0x08 => self.rom_dta = v,
            0x0C => self.ram_dta = v,
            0x13 => self.ext_ptr = v,
            0x1C => self.ram_ptr = v,
            0x60..=0x6F => self.r[op as usize - 0x60] = v,
            _ => {}
        }
    }

    fn ram_byte(&self, addr: u32) -> u8 {
        self.ram.get(addr as usize & 0xFFF).copied().unwrap_or(0)
    }

    fn set_nz(&mut self, v: u32) {
        self.n = v & 0x80_0000 != 0;
        self.z = v & MASK == 0;
    }

    /// x - y with carry = no borrow.
    fn sub(&mut self, x: u32, y: u32) -> u32 {
        let r = x.wrapping_sub(y) & MASK;
        self.c = x >= y;
        self.v = ((x ^ y) & (x ^ r)) & 0x80_0000 != 0;
        self.set_nz(r);
        r
    }

    fn jump(&mut self, far: bool, to: u8) {
        if far {
            self.page = self.p;
        }
        self.pc = to;
    }

    fn step(&mut self, rom: &[u8]) {
        let op = self.fetch(rom);
        self.advance();
        let lo = op as u8;
        let mid = ((op >> 8) & 3) as u8;
        let far = op & 0x200 != 0;
        let shifted = |a: u32| (a << [0, 1, 8, 16][mid as usize]) & MASK;
        // Operand: register / constant, or the 8-bit immediate (odd groups).
        let val = |s: &Self| {
            if op & 0x400 != 0 {
                lo as u32
            } else {
                s.reg(lo, rom)
            }
        };
        match op >> 10 {
            0x02 => self.jump(far, lo),
            0x03 if self.z => self.jump(far, lo),
            0x04 if self.c => self.jump(far, lo),
            0x05 if self.n => self.jump(far, lo),
            0x06 if self.v => self.jump(far, lo),
            0x09 => {
                let flag = [self.v, self.c, self.z, self.n][mid as usize];
                if flag == (lo & 1 != 0) {
                    self.advance();
                }
            }
            0x0A..=0x0E => {
                let take = match op >> 10 {
                    0x0A => true,
                    0x0B => self.z,
                    0x0C => self.c,
                    0x0D => self.n,
                    _ => self.v,
                };
                if take {
                    self.stack[self.sp as usize] = (self.page, self.pc);
                    self.sp = (self.sp + 1) & 7;
                    self.jump(far, lo);
                }
            }
            0x0F => {
                self.sp = (self.sp + 7) & 7;
                (self.page, self.pc) = self.stack[self.sp as usize];
            }
            0x10 => self.ext_ptr = (self.ext_ptr + 1) & MASK,
            0x12 | 0x13 => {
                let v = val(self);
                self.sub(v, shifted(self.a));
            }
            0x14 | 0x15 => {
                let v = val(self);
                self.sub(shifted(self.a), v);
            }
            0x16 => {
                self.a = match mid {
                    1 => self.a as u8 as i8 as i32 as u32 & MASK,
                    2 => self.a as u16 as i16 as i32 as u32 & MASK,
                    _ => self.a,
                };
                self.set_nz(self.a);
            }
            0x18 | 0x19 => {
                let v = val(self);
                match mid {
                    0 => self.a = v,
                    1 => self.ext_dta = v,
                    2 => self.ram_ptr = v,
                    _ => self.p = v as u16,
                }
            }
            0x1A | 0x1B => {
                let addr = if op >> 10 == 0x1A {
                    self.reg(lo, rom)
                } else {
                    self.ram_ptr + lo as u32
                };
                let sh = mid.min(2) * 8;
                self.ram_dta = (self.ram_dta & !(0xFF << sh)) | (self.ram_byte(addr) as u32) << sh;
            }
            0x1C => self.rom_dta = self.drom[self.reg(lo, rom) as usize & 0x3FF],
            0x1E | 0x1F => {
                let v = val(self) as u8 as u16;
                self.p = if mid & 1 != 0 {
                    (self.p & 0x00FF) | v << 8
                } else {
                    (self.p & 0xFF00) | v
                };
            }
            0x20 | 0x21 => {
                let (x, y) = (shifted(self.a), val(self));
                let r = x + y;
                self.c = r > MASK;
                self.v = (!(x ^ y) & (x ^ r)) & 0x80_0000 != 0;
                self.a = r & MASK;
                self.set_nz(self.a);
            }
            0x22 | 0x23 => {
                let v = val(self);
                self.a = self.sub(v, shifted(self.a));
            }
            0x24 | 0x25 => {
                let v = val(self);
                self.a = self.sub(shifted(self.a), v);
            }
            0x26 | 0x27 => {
                let v = val(self);
                self.mul = sext24(self.a) * sext24(v);
            }
            0x2A..=0x2F => {
                let (x, y) = (shifted(self.a), val(self));
                self.a = match (op >> 11) & 3 {
                    1 => x ^ y,
                    2 => x & y,
                    _ => x | y,
                } & MASK;
                self.set_nz(self.a);
            }
            0x30..=0x37 => {
                let s = val(self) & 0x1F;
                let a = self.a;
                self.a = match (op >> 11) & 3 {
                    0 => a.checked_shr(s).unwrap_or(0),
                    1 => (sext24(a) >> s.min(23)) as u32,
                    2 => {
                        let s = s % 24;
                        (a >> s | a << (24 - s)) & MASK
                    }
                    _ => a.checked_shl(s).unwrap_or(0),
                } & MASK;
                self.set_nz(self.a);
            }
            0x38 => self.set_reg(lo, self.a),
            0x3A | 0x3B => {
                let addr = if op >> 10 == 0x3A {
                    self.reg(lo, rom)
                } else {
                    self.ram_ptr + lo as u32
                };
                let i = addr as usize & 0xFFF;
                if i < RAM {
                    self.ram[i] = (self.ram_dta >> (mid.min(2) * 8)) as u8;
                }
            }
            0x3C => {
                let t = self.reg(lo, rom);
                self.set_reg(lo, self.a);
                self.a = t;
            }
            0x3F => self.busy = false,
            // nop, the bus wait (1C00h), and unassigned encodings
            _ => {}
        }
    }

    fn run(&mut self, n: u64, rom: &[u8]) {
        for _ in 0..n {
            if !self.busy {
                return;
            }
            self.step(rom);
        }
    }
}

impl Coprocessor for Cx4 {
    fn read(&mut self, addr: u32, _mem: &mut CartMem) -> Option<u8> {
        let bank = (addr >> 16) as u8 & 0x7F;
        let a = addr as u16;
        if (0x70..0x78).contains(&bank) && a < 0x8000 {
            return Some(0); // no SRAM fitted
        }
        if bank >= 0x40 || !(0x6000..0x8000).contains(&a) {
            return None;
        }
        Some(match a {
            0x6000..=0x6BFF => self.ram[a as usize - 0x6000],
            0x7F5E => (self.busy as u8) << 6,
            0x7F40..=0x7F7F => self.io[a as usize - 0x7F40],
            0x7F80..=0x7FAF => {
                let k = a as usize - 0x7F80;
                (self.r[k / 3] >> (k % 3 * 8)) as u8
            }
            _ => 0,
        })
    }

    fn write(&mut self, addr: u32, v: u8, mem: &mut CartMem) -> bool {
        let bank = (addr >> 16) as u8 & 0x7F;
        let a = addr as u16;
        if bank >= 0x40 || !(0x6000..0x8000).contains(&a) {
            return false;
        }
        match a {
            0x6000..=0x6BFF => self.ram[a as usize - 0x6000] = v,
            0x7F40..=0x7F7F => {
                self.io[a as usize - 0x7F40] = v;
                match a {
                    0x7F47 => self.dma(mem.rom),
                    0x7F4F => {
                        self.page = u16::from_le_bytes([self.io[0x0D], self.io[0x0E]]);
                        self.pc = v;
                        self.busy = true;
                    }
                    0x7F52 | 0x7F53 => self.busy = false,
                    _ => {}
                }
            }
            0x7F80..=0x7FAF => {
                let k = a as usize - 0x7F80;
                let sh = k % 3 * 8;
                self.r[k / 3] = (self.r[k / 3] & !(0xFF << sh)) | (v as u32) << sh;
            }
            _ => {}
        }
        true
    }

    fn catch_up(&mut self, master: u64, mem: &mut CartMem) {
        let last = self.last.unwrap_or(master);
        self.last = Some(master);
        let delta = master.saturating_sub(last).min(MASTER_HZ);
        self.frac += delta * CLOCK_HZ;
        let n = self.frac / MASTER_HZ;
        self.frac %= MASTER_HZ;
        self.run(n, mem.rom);
    }

    fn reset(&mut self) {
        self.busy = false;
        self.sp = 0;
    }

    fn save(&self, w: &mut Writer) {
        w.bytes(&self.ram);
        w.bytes(&self.io);
        w.u32s(&self.r);
        for v in [
            self.a,
            self.ext_dta,
            self.rom_dta,
            self.ram_dta,
            self.ext_ptr,
            self.ram_ptr,
        ] {
            w.u32(v);
        }
        w.u64(self.mul as u64);
        w.u16(self.p);
        w.u16(self.page);
        w.u8(self.pc);
        w.u8((self.n as u8)
            | (self.z as u8) << 1
            | (self.c as u8) << 2
            | (self.v as u8) << 3
            | (self.busy as u8) << 4);
        for &(pg, pc) in &self.stack {
            w.u16(pg);
            w.u8(pc);
        }
        w.u8(self.sp);
        w.opt(self.last.map(|v| v as usize));
        w.u64(self.frac);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        r.bytes_into(&mut self.ram)?;
        r.bytes_into(&mut self.io)?;
        let regs = r.u32s()?;
        if regs.len() != 16 {
            return Err("savestate size mismatch".into());
        }
        self.r.copy_from_slice(&regs);
        let mut v = [0u32; 6];
        for x in v.iter_mut() {
            *x = r.u32()? & MASK;
        }
        [
            self.a,
            self.ext_dta,
            self.rom_dta,
            self.ram_dta,
            self.ext_ptr,
            self.ram_ptr,
        ] = v;
        self.mul = r.u64()? as i64;
        self.p = r.u16()?;
        self.page = r.u16()?;
        self.pc = r.u8()?;
        let f = r.u8()?;
        (self.n, self.z, self.c, self.v, self.busy) =
            (f & 1 != 0, f & 2 != 0, f & 4 != 0, f & 8 != 0, f & 16 != 0);
        for s in self.stack.iter_mut() {
            *s = (r.u16()?, r.u8()?);
        }
        self.sp = r.u8()? & 7;
        self.last = r.opt()?.map(|v| v as u64);
        self.frac = r.u64()? % MASTER_HZ;
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "Cx4 (page {:04X} pc {:02X}{})",
            self.page,
            self.pc,
            if self.busy { ", running" } else { "" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ROM holding `prog` at LoROM 02:8000 (offset 10000h), and a Cx4
    /// pointed at it.
    fn setup(prog: &[u16]) -> (Cx4, Vec<u8>) {
        let mut rom = vec![0u8; 0x20000];
        for (i, w) in prog.iter().enumerate() {
            rom[0x10000 + i * 2..0x10000 + i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        rom[0x18000] = 0xAB; // 03:8000
        let drom = (0..1024u32).map(|i| i * 0x10101).collect();
        (Cx4::with_rom(drom), rom)
    }

    fn start(c: &mut Cx4, rom: &[u8]) {
        let mut sram = vec![];
        let mut mem = CartMem {
            rom,
            sram: &mut sram,
        };
        for (a, v) in [
            (0x7F49, 0x00),
            (0x7F4A, 0x80),
            (0x7F4B, 0x02),
            (0x7F4D, 0),
            (0x7F4E, 0),
        ] {
            c.write(a, v, &mut mem);
        }
        c.write(0x7F4F, 0, &mut mem);
        assert_eq!(c.read(0x7F5E, &mut mem), Some(0x40));
        c.catch_up(0, &mut mem);
        c.catch_up(100_000, &mut mem);
        assert_eq!(c.read(0x7F5E, &mut mem), Some(0), "stopped");
    }

    #[test]
    fn arithmetic_and_registers() {
        let prog = [
            0x6412, // mov a, 12h
            0x8410, // add a, a, 10h      -> 22h
            0x8530, // add a, a*2, 30h    -> 74h
            0xE060, // mov r0, a
            0x6451, // mov a, 51h (imm)
            0x6051, // mov a, FFFFFFh
            0xE061, // mov r1, a
            0x6405, // mov a, 5
            0x9C03, // smul a, 3
            0x0000, // nop
            0x6002, // mov a, ml
            0xE062, // mov r2, a
            0x6401, // mov a, 1
            0xDC04, // shl a, 4
            0xE063, // mov r3, a
            0x6056, // mov a, 800000h
            0xCC04, // sar a, 4
            0xE064, // mov r4, a
            0x6402, // mov a, 2
            0x9403, // sub a, a, 3        -> FFFFFF, carry clear (borrow)
            0xE065, // mov r5, a
            0xFC00, // stop
        ];
        let (mut c, rom) = setup(&prog);
        start(&mut c, &rom);
        assert_eq!(&c.r[..6], &[0x74, 0xFFFFFF, 15, 0x10, 0xF80000, 0xFFFFFF]);
        assert!(!c.c && c.n);
        // Registers read back through the ports.
        let mut sram = vec![];
        let mut mem = CartMem {
            rom: &rom,
            sram: &mut sram,
        };
        assert_eq!(c.read(0x7F80, &mut mem), Some(0x74));
        assert_eq!(c.read(0x7F85, &mut mem), Some(0xFF));
    }

    #[test]
    fn branches_calls_and_skips() {
        let prog = [
            0x6400, // 00 mov a, 0
            0x5400, // 01 cmp a, 0         -> Z
            0x0C05, // 02 jz 05
            0x6477, // 03 mov a, 77h (skipped)
            0xFC00, // 04
            0x2810, // 05 call 10h
            0xE060, // 06 mov r0, a
            0x2601, // 07 skip if Z set (Z still from the cmp: callee sets nothing)
            0x6455, // 08 (skipped)
            0xE061, // 09 mov r1, a
            0xFC00, // 0A stop
            0, 0, 0, 0, 0,      //
            0x6442, // 10 mov a, 42h
            0x3C00, // 11 ret
        ];
        let (mut c, rom) = setup(&prog);
        start(&mut c, &rom);
        assert_eq!((c.r[0], c.r[1]), (0x42, 0x42));
    }

    #[test]
    fn memories_and_dma() {
        let prog = [
            0x6403, // mov a, 3
            0x7000, // mov rom_dta, cx4rom[a]
            0x6008, // mov a, rom_dta
            0xE060, // mov r0, a
            0x6610, // mov ram_ptr, 10h
            0x6C02, // movb ram_dta.lsb, ram[ram_ptr+2]  (the DMA'd byte)
            0x600C, // mov a, ram_dta
            0xE061, // mov r1, a
            0xEC05, // movb ram[ram_ptr+5], ram_dta.lsb
            0x6403, // mov a, 3
            0xDC08, // shl a, 8
            0xBC80, // or a, a, 80h
            0xDC08, // shl a, 8           -> 038000h
            0xE013, // mov ext_ptr, a
            0x612E, // movb ext_dta, [ext_ptr]
            0x4000, // inc ext_ptr
            0x1C00, // finish ext_dta
            0x6003, // mov a, ext_dta
            0xE062, // mov r2, a
            0xFC00,
        ];
        let (mut c, rom) = setup(&prog);
        let mut sram = vec![];
        let mut mem = CartMem {
            rom: &rom,
            sram: &mut sram,
        };
        // DMA 4 bytes from 03:8000 to $6012.
        for (a, v) in [
            (0x7F40, 0x00),
            (0x7F41, 0x80),
            (0x7F42, 0x03),
            (0x7F43, 4),
            (0x7F44, 0),
            (0x7F45, 0x12),
            (0x7F46, 0x60),
        ] {
            c.write(a, v, &mut mem);
        }
        c.write(0x7F47, 0, &mut mem);
        assert_eq!(c.read(0x6012, &mut mem), Some(0xAB));
        start(&mut c, &rom);
        assert_eq!(c.r[0], 3 * 0x10101);
        assert_eq!(c.r[1], 0xAB);
        assert_eq!(c.ram[0x15], 0xAB);
        assert_eq!((c.r[2], c.ext_ptr), (0xAB, 0x038001));
        let mut w = Writer::new();
        c.save(&mut w);
        let (mut d, _) = setup(&[]);
        d.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!((d.r, d.ram[0x15]), (c.r, 0xAB));
    }

    #[test]
    fn needs_the_data_rom() {
        let c = Cart::parse(
            &crate::snes::cart::test_image(crate::snes::cart::Map::LoRom, 0x10_0000, 0xF3, 0),
            "x.sfc",
        )
        .unwrap();
        let e = Cx4::new(&c, &Firmware::new()).err().unwrap();
        assert!(e.contains("cx4.rom"), "{e}");
        let mut fw = Firmware::new();
        fw.insert("cx4.rom".into(), vec![0; 3072]);
        assert!(Cx4::new(&c, &fw).is_ok());
    }
}
