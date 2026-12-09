//! NEC uPD77C25 (DSP-n) and uPD96050 (ST010/ST011) signal processors.
//!
//! 24-bit instruction words: ALU/RT (bit 23 = 0), JP (10), LD (11).
//! One instruction per clock. The K*L product is formed after every
//! instruction and read back through the ALU's P input (M / N).

use aruan_snap::{Reader, Result, Writer};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Model {
    Upd7725,
    Upd96050,
}

// Accumulator flag bits.
const OV0: u8 = 0x01;
const OV1: u8 = 0x02;
const ZF: u8 = 0x04;
const CY: u8 = 0x08;
const S0: u8 = 0x10;
const S1: u8 = 0x20;

// Status register.
pub const RQM: u16 = 0x8000;
pub const DRS: u16 = 0x1000;
pub const DRC: u16 = 0x0400;
/// SR bits the program may write (USF1-0, DMA, DRC, SOC, SIC, EI, P1-0).
const SR_WRITABLE: u16 = 0x6F83;

pub struct Upd {
    pub model: Model,
    pub prog: Vec<u32>,
    pub drom: Vec<u16>,
    pub ram: Vec<u16>,
    pub pc: u16,
    stack: [u16; 8],
    sp: u8,
    pub rp: u16,
    pub dp: u16,
    pub k: u16,
    pub l: u16,
    pub m: u16,
    pub n: u16,
    pub a: u16,
    pub b: u16,
    pub fa: u8,
    pub fb: u8,
    pub tr: u16,
    pub trb: u16,
    pub sr: u16,
    pub dr: u16,
    pub so: u16,
    pc_mask: u16,
    dp_mask: u16,
    rp_mask: u16,
    depth: u8,
}

impl Upd {
    pub fn new(model: Model, prog: Vec<u32>, drom: Vec<u16>) -> Upd {
        let (pc_mask, dp_mask, rp_mask, depth, ram) = match model {
            Model::Upd7725 => (0x7FF, 0xFF, 0x3FF, 4, 256),
            Model::Upd96050 => (0x3FFF, 0x7FF, 0x7FF, 8, 2048),
        };
        let mut u = Upd {
            model,
            prog,
            drom,
            ram: vec![0; ram],
            pc: 0,
            stack: [0; 8],
            sp: 0,
            rp: 0,
            dp: 0,
            k: 0,
            l: 0,
            m: 0,
            n: 0,
            a: 0,
            b: 0,
            fa: 0,
            fb: 0,
            tr: 0,
            trb: 0,
            sr: 0,
            dr: 0,
            so: 0,
            pc_mask,
            dp_mask,
            rp_mask,
            depth,
        };
        u.reset();
        u
    }

    /// RST: PC, flags and SR cleared, RP all ones; RAM and the rest kept.
    pub fn reset(&mut self) {
        self.pc = 0;
        self.fa = 0;
        self.fb = 0;
        self.sr = 0;
        self.rp = self.rp_mask;
    }

    fn ram_at(&self, i: u16) -> u16 {
        self.ram[i as usize & (self.ram.len() - 1)]
    }

    fn rom_at(&self, i: u16) -> u16 {
        self.drom
            .get(i as usize & (self.drom.len().max(1) - 1))
            .copied()
            .unwrap_or(0)
    }

    fn push(&mut self, v: u16) {
        self.stack[self.sp as usize] = v;
        self.sp = (self.sp + 1) % self.depth;
    }

    fn pop(&mut self) -> u16 {
        self.sp = (self.sp + self.depth - 1) % self.depth;
        self.stack[self.sp as usize]
    }

    /// Run up to `n` instructions. Stops early when the program spins on
    /// a JRQM/JNRQM to itself: only a host access can change RQM, and
    /// the bus catches the chip up before each one.
    pub fn run(&mut self, n: u64) {
        for _ in 0..n {
            let op = self.prog.get(self.pc as usize).copied().unwrap_or(0);
            if op >> 22 == 2 {
                let brch = (op >> 13) & 0x1FF;
                if (brch == 0x0BC || brch == 0x0BE)
                    && self.target(op, self.pc) == self.pc
                    && self.cond(brch)
                {
                    return;
                }
            }
            self.step();
        }
    }

    pub fn step(&mut self) {
        let at = self.pc;
        let op = self.prog.get(at as usize).copied().unwrap_or(0);
        self.pc = (self.pc + 1) & self.pc_mask;
        match op >> 22 {
            0 | 1 => self.alu_op(op),
            2 => self.jump(op, at),
            _ => self.store((op & 0xF) as u8, (op >> 6) as u16),
        }
        let p = (self.k as i16 as i32)
            .wrapping_mul(self.l as i16 as i32)
            .wrapping_mul(2);
        self.m = (p >> 16) as u16;
        self.n = p as u16;
    }

    fn alu_op(&mut self, op: u32) {
        let idb = self.load(((op >> 4) & 0xF) as u8);
        let func = (op >> 16) & 0xF;
        if func != 0 {
            let p = match (op >> 20) & 3 {
                0 => self.ram_at(self.dp),
                1 => idb,
                2 => self.m,
                _ => self.n,
            };
            self.alu(func, p, op & 0x8000 != 0);
        }
        self.store((op & 0xF) as u8, idb);
        let lo = match (op >> 13) & 3 {
            1 => (self.dp + 1) & 0xF,
            2 => self.dp.wrapping_sub(1) & 0xF,
            3 => 0,
            _ => self.dp & 0xF,
        };
        self.dp = ((self.dp & !0xF) | lo) ^ (((op >> 9) & 0xF) << 4) as u16;
        self.dp &= self.dp_mask;
        if op & 0x100 != 0 {
            self.rp = self.rp.wrapping_sub(1) & self.rp_mask;
        }
        if op & 0x40_0000 != 0 {
            self.pc = self.pop() & self.pc_mask;
        }
    }

    fn alu(&mut self, func: u32, p: u16, use_b: bool) {
        let (q, other) = if use_b {
            (self.b, self.fa)
        } else {
            (self.a, self.fb)
        };
        let oc = (other & CY != 0) as u32;
        let flags = if use_b { self.fb } else { self.fa };
        let (q32, p32) = (q as u32, p as u32);
        let arith = |r: u32, sub: bool| {
            let r16 = r as u16;
            let ov = if sub {
                (q ^ p) & (q ^ r16)
            } else {
                !(q ^ p) & (q ^ r16)
            } & 0x8000
                != 0;
            (r16, r > 0xFFFF, ov)
        };
        let (r, f) = match func {
            4..=9 => {
                let (r, c, ov) = match func {
                    4 => arith(q32.wrapping_sub(p32), true),
                    5 => arith(q32 + p32, false),
                    6 => arith(q32.wrapping_sub(p32).wrapping_sub(oc), true),
                    7 => arith(q32 + p32 + oc, false),
                    8 => {
                        let r = q.wrapping_sub(1);
                        (r, q == 0, q == 0x8000)
                    }
                    _ => {
                        let r = q.wrapping_add(1);
                        (r, q == 0xFFFF, q == 0x7FFF)
                    }
                };
                let mut f = flags & (S1 | OV1);
                if r & 0x8000 != 0 {
                    f |= S0;
                }
                if r == 0 {
                    f |= ZF;
                }
                if c {
                    f |= CY;
                }
                if ov {
                    f |= OV0;
                    f = (f & !S1) | if r & 0x8000 != 0 { S1 } else { 0 };
                    f ^= OV1;
                }
                (r, f)
            }
            _ => {
                let mut c = false;
                let r = match func {
                    1 => q | p,
                    2 => q & p,
                    3 => q ^ p,
                    0xA => !q,
                    0xB => {
                        c = q & 1 != 0;
                        (q >> 1) | (q & 0x8000)
                    }
                    0xC => {
                        c = q & 0x8000 != 0;
                        (q << 1) | oc as u16
                    }
                    0xD => (q << 2) | 3,
                    0xE => (q << 4) | 15,
                    _ => q.rotate_left(8),
                };
                let mut f = 0;
                if r & 0x8000 != 0 {
                    f |= S0 | S1;
                }
                if r == 0 {
                    f |= ZF;
                }
                if c {
                    f |= CY;
                }
                (r, f)
            }
        };
        if use_b {
            self.b = r;
            self.fb = f;
        } else {
            self.a = r;
            self.fa = f;
        }
    }

    fn load(&mut self, src: u8) -> u16 {
        match src {
            0 => self.trb,
            1 => self.a,
            2 => self.b,
            3 => self.tr,
            4 => self.dp,
            5 => self.rp,
            6 => self.rom_at(self.rp),
            7 => 0x8000 - ((self.fa & S1 != 0) as u16),
            8 => {
                self.sr |= RQM;
                self.dr
            }
            9 => self.dr,
            0xA => self.sr,
            0xB | 0xC => 0,
            0xD => self.k,
            0xE => self.l,
            _ => self.ram_at(self.dp),
        }
    }

    fn store(&mut self, dst: u8, v: u16) {
        match dst {
            1 => self.a = v,
            2 => self.b = v,
            3 => self.tr = v,
            4 => self.dp = v & self.dp_mask,
            5 => self.rp = v & self.rp_mask,
            6 => {
                self.dr = v;
                self.sr |= RQM;
            }
            7 => self.sr = (self.sr & !SR_WRITABLE) | (v & SR_WRITABLE),
            8 | 9 => self.so = v,
            0xA => self.k = v,
            0xB => {
                self.k = v;
                self.l = self.rom_at(self.rp);
            }
            0xC => {
                self.l = v;
                self.k = self.ram_at((self.dp | 0x40) & self.dp_mask);
            }
            0xD => self.l = v,
            0xE => self.trb = v,
            0xF => {
                let i = self.dp as usize & (self.ram.len() - 1);
                self.ram[i] = v;
            }
            _ => {}
        }
    }

    /// A conditional jump's destination: PC.13 stays, NA replaces the rest.
    fn target(&self, op: u32, at: u16) -> u16 {
        let mut na = ((op >> 2) & 0x7FF) as u16;
        if self.model == Model::Upd96050 {
            na |= ((op & 3) << 11) as u16;
        }
        ((at & 0x2000) | na) & self.pc_mask
    }

    fn jump(&mut self, op: u32, at: u16) {
        let brch = (op >> 13) & 0x1FF;
        let t = self.target(op, at);
        let base = t & 0x1FFF;
        match brch {
            0x000 if self.model == Model::Upd96050 => self.pc = self.so & self.pc_mask,
            0x100 => self.pc = base,
            0x101 => self.pc = (base | 0x2000) & self.pc_mask,
            0x140 | 0x141 => {
                self.push(self.pc);
                self.pc = if brch & 1 != 0 {
                    (base | 0x2000) & self.pc_mask
                } else {
                    base
                };
            }
            _ => {
                if self.cond(brch) {
                    self.pc = t;
                }
            }
        }
    }

    fn cond(&self, brch: u32) -> bool {
        match brch {
            0x080..=0x0AF => {
                let f = if brch & 4 != 0 { self.fb } else { self.fa };
                let bit = [CY, ZF, OV0, OV1, S0, S1][((brch >> 3) & 7) as usize];
                (f & bit != 0) == (brch & 2 != 0)
            }
            0x0B0 => self.dp & 0xF == 0,
            0x0B1 => self.dp & 0xF != 0,
            0x0B2 => self.dp & 0xF == 0xF,
            0x0B3 => self.dp & 0xF != 0xF,
            // Serial ports are unconnected: no acknowledges ever arrive.
            0x0B4 | 0x0B8 => true,
            0x0B6 | 0x0BA => false,
            0x0BC => self.sr & RQM == 0,
            0x0BE => self.sr & RQM != 0,
            _ => false,
        }
    }

    // ---- host (S-CPU) side ----

    pub fn read_sr(&self) -> u8 {
        (self.sr >> 8) as u8
    }

    /// DR read: 8-bit mode completes at once; 16-bit mode LSB then MSB.
    pub fn read_dr(&mut self) -> u8 {
        if self.sr & DRC != 0 {
            self.sr &= !RQM;
            self.dr as u8
        } else if self.sr & DRS == 0 {
            self.sr |= DRS;
            self.dr as u8
        } else {
            self.sr &= !(DRS | RQM);
            (self.dr >> 8) as u8
        }
    }

    pub fn write_dr(&mut self, v: u8) {
        if self.sr & DRC != 0 {
            self.dr = (self.dr & 0xFF00) | v as u16;
            self.sr &= !RQM;
        } else if self.sr & DRS == 0 {
            self.dr = (self.dr & 0xFF00) | v as u16;
            self.sr |= DRS;
        } else {
            self.dr = (self.dr & 0x00FF) | (v as u16) << 8;
            self.sr &= !(DRS | RQM);
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u16s(&self.ram);
        w.u16(self.pc);
        w.u16s(&self.stack);
        w.u8(self.sp);
        for v in [
            self.rp, self.dp, self.k, self.l, self.m, self.n, self.a, self.b, self.tr, self.trb,
            self.sr, self.dr, self.so,
        ] {
            w.u16(v);
        }
        w.u8(self.fa);
        w.u8(self.fb);
    }

    pub fn load_state(&mut self, r: &mut Reader) -> Result<()> {
        r.u16s_into(&mut self.ram)?;
        self.pc = r.u16()? & self.pc_mask;
        r.u16s_into(&mut self.stack)?;
        self.sp = r.u8()? % self.depth;
        let mut v = [0u16; 13];
        for x in v.iter_mut() {
            *x = r.u16()?;
        }
        [
            self.rp, self.dp, self.k, self.l, self.m, self.n, self.a, self.b, self.tr, self.trb,
            self.sr, self.dr, self.so,
        ] = v;
        self.rp &= self.rp_mask;
        self.dp &= self.dp_mask;
        self.fa = r.u8()?;
        self.fb = r.u8()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Instruction builders.
    fn alu(p: u32, func: u32, b: bool, src: u32, dst: u32) -> u32 {
        (p << 20) | (func << 16) | ((b as u32) << 15) | (src << 4) | dst
    }
    fn ld(v: u16, dst: u32) -> u32 {
        0xC0_0000 | (v as u32) << 6 | dst
    }
    fn jp(brch: u32, na: u32) -> u32 {
        0x80_0000 | brch << 13 | na << 2
    }

    fn run(prog: &[u32], n: u64) -> Upd {
        let mut p = prog.to_vec();
        p.resize(2048, 0);
        let mut u = Upd::new(Model::Upd7725, p, (0..1024u16).map(|i| i * 3).collect());
        for _ in 0..n {
            u.step();
        }
        u
    }

    #[test]
    fn load_add_and_flags() {
        // A = 7FFFh; TR = 1; A += TR (overflow, sign flips)
        let u = run(&[ld(0x7FFF, 1), ld(1, 3), alu(1, 5, false, 3, 0)], 3);
        assert_eq!(u.a, 0x8000);
        assert_eq!(u.fa & (OV0 | OV1 | S0 | S1 | ZF | CY), OV0 | OV1 | S0 | S1);
        // SGN after an overflow toward +: 8000h - SA1 = 7FFFh
        let u = run(
            &[
                ld(0x7FFF, 1),
                ld(1, 3),
                alu(1, 5, false, 3, 0),
                alu(0, 0, false, 7, 2),
            ],
            4,
        );
        assert_eq!(u.b, 0x7FFF);
        // B: FFFFh + 1 = 0 with carry, zero, no overflow
        let u = run(&[ld(0xFFFF, 2), alu(0, 9, true, 0, 0)], 2);
        assert_eq!((u.b, u.fb & (ZF | CY | OV0)), (0, ZF | CY));
    }

    #[test]
    fn adc_takes_the_other_carry() {
        // A = FFFFh + 1 (CA=1), B = 0 + 0 + CA = 1
        let u = run(
            &[
                ld(0xFFFF, 1),
                alu(0, 9, false, 0, 0),
                ld(0, 2),
                ld(0, 3),
                alu(1, 7, true, 3, 0),
            ],
            5,
        );
        assert_eq!(u.b, 1);
    }

    #[test]
    fn shifts_and_exchange() {
        let u = run(&[ld(0x8001, 1), alu(0, 0xB, false, 0, 0)], 2);
        assert_eq!((u.a, u.fa & CY != 0), (0xC000, true));
        let u = run(&[ld(0x0001, 1), alu(0, 0xD, false, 0, 0)], 2);
        assert_eq!(u.a, 0x0007);
        let u = run(&[ld(0x0001, 1), alu(0, 0xE, false, 0, 0)], 2);
        assert_eq!(u.a, 0x001F);
        let u = run(&[ld(0x1234, 1), alu(0, 0xF, false, 0, 0)], 2);
        assert_eq!(u.a, 0x3412);
        let u = run(&[ld(0x1234, 1), alu(0, 0xA, false, 0, 0)], 2);
        assert_eq!(u.a, 0xEDCB);
    }

    #[test]
    fn multiplier_feeds_m_and_n() {
        // K = 4000h (0.5), L = 4000h: K*L*2 = 20000000h
        let u = run(
            &[
                ld(0x4000, 0xA),
                ld(0x4000, 0xD),
                alu(2, 5, false, 0, 0),
                alu(3, 5, true, 0, 0),
            ],
            4,
        );
        assert_eq!((u.a, u.b), (0x2000, 0x0000));
        // -1 * 3 * 2 = -6
        let u = run(
            &[
                ld(0xFFFF, 0xA),
                ld(3, 0xD),
                alu(2, 5, false, 0, 0),
                alu(3, 5, true, 0, 0),
            ],
            4,
        );
        assert_eq!((u.a, u.b), (0xFFFF, 0xFFFA));
    }

    #[test]
    fn data_pointers_and_memory() {
        // DP = 1Fh; MEM = 5555h; DPINC wraps the low nibble; DPH xor
        let prog = [
            ld(0x1F, 4),
            ld(0x5555, 0xF),
            alu(0, 0, false, 0, 0) | 1 << 13,
            alu(0, 0, false, 0, 0) | 3 << 9,
        ];
        let u = run(&prog, 4);
        assert_eq!(u.ram[0x1F], 0x5555);
        assert_eq!(u.dp, 0x10 ^ 0x30);
        // RO reads data ROM at RP, RPDEC afterwards
        let u = run(&[ld(10, 5), alu(0, 0, false, 6, 1) | 0x100], 2);
        assert_eq!((u.a, u.rp), (30, 9));
        // KLR: K = idb, L = ROM[RP]
        let u = run(&[ld(4, 5), ld(0x1234, 0xB)], 2);
        assert_eq!((u.k, u.l), (0x1234, 12));
    }

    #[test]
    fn jumps_calls_and_returns() {
        // 0: CALL 4; 1: LD A=1; 2: JMP 2; 4: LD B=2 + RT (via ALU NOP with RT)
        let mut prog = vec![jp(0x140, 4), ld(1, 1), jp(0x100, 2), 0, ld(2, 2), 0x40_0000];
        prog.resize(8, 0);
        let u = run(&prog, 6);
        assert_eq!((u.a, u.b, u.pc), (1, 2, 2));
        // JZA taken when A = 0, JNZA not
        let u = run(&[alu(0, 3, false, 1, 0), jp(0x088, 7), jp(0x08A, 9)], 3);
        assert_eq!(u.pc, 9);
        // JDPLF / JDPLN0
        let u = run(&[ld(0x0F, 4), jp(0x0B2, 0x20)], 2);
        assert_eq!(u.pc, 0x20);
    }

    #[test]
    fn host_handshake() {
        // Program: set DRC (8-bit), wait for a byte, echo it +1 in 16-bit mode.
        let prog = [
            ld(DRC, 7),             // 0: SR.DRC = 8-bit
            alu(0, 0, false, 8, 0), // 1: dummy DR read: RQM = request
            jp(0x0BE, 2),           // 2: JRQM $ (until the host writes)
            alu(0, 0, false, 8, 1), // 3: A = DR
            ld(0, 7),               // 4: 16-bit mode
            alu(0, 9, false, 0, 0), // 5: A += 1
            alu(0, 0, false, 1, 6), // 6: DR = A (RQM)
            jp(0x0BE, 7),           // 7: wait for the host to read it
            jp(0x100, 8),
        ];
        let mut p = prog.to_vec();
        p.resize(2048, 0);
        let mut u = Upd::new(Model::Upd7725, p, vec![0; 1024]);
        u.run(10);
        assert_eq!((u.pc, u.read_sr()), (2, 0x84));
        u.write_dr(0x41);
        u.run(20);
        assert_eq!(u.pc, 7);
        assert_eq!(u.read_dr(), 0x42);
        assert_eq!(u.read_sr() & 0x90, 0x90);
        assert_eq!(u.read_dr(), 0x00);
        assert_eq!(u.sr & RQM, 0);
        u.run(5);
        assert_eq!(u.pc, 8);
    }
}
