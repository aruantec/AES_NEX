//! Boards built from latches and logic chips: one or two registers
//! picking PRG / CHR banks (and sometimes mirroring).

use super::{board_common, Board, Fetch, Mapper};
use crate::nes::cart::{Cart, Mirroring};
use aruan_snap::{Reader, Result, Writer};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Nrom,
    Uxrom,
    /// UxROM with the switchable bank at 0xC000 (mapper 180).
    UxromHigh,
    /// UNROM 512: 32 KiB CHR RAM banks + one-screen select.
    Unrom512,
    Cnrom,
    Axrom,
    ColorDreams,
    Cprom,
    /// BNROM (no CHR ROM) or NINA-001 (CHR ROM, regs at 0x7FFD-F).
    Bnrom,
    Nina001,
    Gxrom,
    Camerica,
    /// NINA-03/06 and clones: register at 0x4100-0x5FFF (A8 set).
    Nina,
    Mapper87,
    Mapper140,
    Mapper15,
    Mapper41,
    Mapper70,
    Mapper78,
    Mapper89,
    Mapper93,
    Mapper94,
    Mapper97,
    Mapper152,
    Mapper184,
    Mapper185,
    /// Camerica Quattro multicart.
    Mapper232,
    /// Action 52 / Cheetahmen II.
    Mapper228,
    Mapper225,
    Mapper226,
    Mapper58,
    Mapper200,
    Mapper201,
    Mapper202,
    Mapper203,
    Mapper212,
    Mapper213,
    Mapper229,
    Mapper231,
    Mapper242,
    Mapper240,
    Mapper241,
    Mapper38,
    Mapper86,
    Mapper107,
    Mapper113,
}

pub struct Discrete {
    b: Board,
    kind: Kind,
    id: u16,
    regs: [u8; 4],
    bus_conflicts: bool,
    /// 4 KiB of RAM some multicarts expose (228's 4 nibbles).
    small_ram: [u8; 4],
}

pub fn create(id: u16, c: &Cart) -> Option<Box<dyn Mapper>> {
    let kind = match id {
        0 => Kind::Nrom,
        2 => Kind::Uxrom,
        180 => Kind::UxromHigh,
        30 => Kind::Unrom512,
        3 => Kind::Cnrom,
        7 => Kind::Axrom,
        11 => Kind::ColorDreams,
        13 => Kind::Cprom,
        34 if c.chr.len() > 0x2000 || (!c.chr_ram && c.submapper == 1) => Kind::Nina001,
        34 => Kind::Bnrom,
        66 => Kind::Gxrom,
        71 => Kind::Camerica,
        79 | 146 => Kind::Nina,
        87 => Kind::Mapper87,
        140 => Kind::Mapper140,
        15 => Kind::Mapper15,
        41 => Kind::Mapper41,
        70 => Kind::Mapper70,
        78 => Kind::Mapper78,
        89 => Kind::Mapper89,
        93 => Kind::Mapper93,
        94 => Kind::Mapper94,
        97 => Kind::Mapper97,
        152 => Kind::Mapper152,
        184 => Kind::Mapper184,
        185 => Kind::Mapper185,
        232 => Kind::Mapper232,
        228 => Kind::Mapper228,
        225 | 255 => Kind::Mapper225,
        226 => Kind::Mapper226,
        58 => Kind::Mapper58,
        200 => Kind::Mapper200,
        201 => Kind::Mapper201,
        202 => Kind::Mapper202,
        203 => Kind::Mapper203,
        212 => Kind::Mapper212,
        213 => Kind::Mapper213,
        229 => Kind::Mapper229,
        231 => Kind::Mapper231,
        242 => Kind::Mapper242,
        240 => Kind::Mapper240,
        241 => Kind::Mapper241,
        38 => Kind::Mapper38,
        86 => Kind::Mapper86,
        107 => Kind::Mapper107,
        113 => Kind::Mapper113,
        _ => return None,
    };
    let mut m = Discrete {
        b: Board::new(c),
        kind,
        id,
        regs: [0; 4],
        // NES 2.0 submapper 2 = bus conflicts; unknown boards are
        // treated as conflict-free (unlicensed carts rely on it).
        bus_conflicts: matches!(kind, Kind::Uxrom | Kind::Cnrom | Kind::Axrom) && c.submapper == 2,
        small_ram: [0; 4],
    };
    m.apply();
    Some(Box::new(m))
}

impl Discrete {
    fn apply(&mut self) {
        let r = self.regs;
        let b = &mut self.b;
        match self.kind {
            Kind::Nrom => {}
            Kind::Uxrom => {
                b.set_prg(0, 16, r[0] as i32);
                b.set_prg(2, 16, -1);
            }
            Kind::UxromHigh => {
                b.set_prg(0, 16, 0);
                b.set_prg(2, 16, (r[0] & 7) as i32);
            }
            Kind::Unrom512 => {
                b.set_prg(0, 16, (r[0] & 0x1F) as i32);
                b.set_prg(2, 16, -1);
                b.set_chr(0, 8, ((r[0] >> 5) & 3) as i32);
                if b.mirroring != Mirroring::Horizontal && b.mirroring != Mirroring::Vertical {
                    b.mirroring = if r[0] & 0x80 != 0 { Mirroring::SingleB } else { Mirroring::SingleA };
                }
            }
            Kind::Cnrom => b.set_chr(0, 8, r[0] as i32),
            Kind::Axrom => {
                b.set_prg(0, 32, (r[0] & 0x0F) as i32);
                b.mirroring = if r[0] & 0x10 != 0 { Mirroring::SingleB } else { Mirroring::SingleA };
            }
            Kind::ColorDreams => {
                b.set_prg(0, 32, (r[0] & 3) as i32);
                b.set_chr(0, 8, (r[0] >> 4) as i32);
            }
            Kind::Cprom => {
                b.set_chr(0, 4, 0);
                b.set_chr(4, 4, (r[0] & 3) as i32);
            }
            Kind::Bnrom => b.set_prg(0, 32, r[0] as i32),
            Kind::Nina001 => {
                b.set_prg(0, 32, (r[0] & 1) as i32);
                b.set_chr(0, 4, (r[1] & 0x0F) as i32);
                b.set_chr(4, 4, (r[2] & 0x0F) as i32);
            }
            Kind::Gxrom => {
                b.set_prg(0, 32, ((r[0] >> 4) & 3) as i32);
                b.set_chr(0, 8, (r[0] & 3) as i32);
            }
            Kind::Camerica => {
                b.set_prg(0, 16, r[0] as i32);
                b.set_prg(2, 16, -1);
            }
            Kind::Nina | Kind::Mapper113 => {
                let prg = ((r[0] >> 3) & 7) as i32;
                let mut chr = (r[0] & 7) as i32;
                if self.kind == Kind::Mapper113 {
                    chr |= ((r[0] >> 3) & 8) as i32;
                    b.mirroring = if r[0] & 0x80 != 0 { Mirroring::Vertical } else { Mirroring::Horizontal };
                }
                b.set_prg(0, 32, prg);
                b.set_chr(0, 8, chr);
            }
            Kind::Mapper87 => b.set_chr(0, 8, (((r[0] & 1) << 1) | ((r[0] >> 1) & 1)) as i32),
            Kind::Mapper140 => {
                b.set_prg(0, 32, ((r[0] >> 4) & 3) as i32);
                b.set_chr(0, 8, (r[0] & 0x0F) as i32);
            }
            Kind::Mapper15 => {
                let mode = r[1] & 3;
                let bank = (r[0] & 0x3F) as i32;
                let sub = (r[0] >> 7) as i32;
                b.mirroring = if r[0] & 0x40 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
                match mode {
                    0 => {
                        b.set_prg(0, 16, bank & !1);
                        b.set_prg(2, 16, bank | 1);
                    }
                    1 => {
                        b.set_prg(0, 16, bank);
                        b.set_prg(2, 16, bank | 7);
                    }
                    2 => {
                        let k = bank * 2 + sub;
                        for s in 0..4 {
                            b.set_prg(s, 8, k);
                        }
                    }
                    _ => {
                        b.set_prg(0, 16, bank);
                        b.set_prg(2, 16, bank);
                    }
                }
            }
            Kind::Mapper41 => {
                b.set_prg(0, 32, (r[0] & 7) as i32);
                b.mirroring = if r[0] & 0x20 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
                let chr = (((r[0] >> 1) & 0x0C) | (r[1] & 3)) as i32;
                b.set_chr(0, 8, chr);
            }
            Kind::Mapper70 | Kind::Mapper152 => {
                b.set_prg(0, 16, ((r[0] >> 4) & 7) as i32);
                b.set_prg(2, 16, -1);
                b.set_chr(0, 8, (r[0] & 0x0F) as i32);
                if self.kind == Kind::Mapper152 {
                    b.mirroring = if r[0] & 0x80 != 0 { Mirroring::SingleB } else { Mirroring::SingleA };
                }
            }
            Kind::Mapper78 => {
                b.set_prg(0, 16, (r[0] & 7) as i32);
                b.set_prg(2, 16, -1);
                b.set_chr(0, 8, (r[0] >> 4) as i32);
                // Submapper 3 (Holy Diver): H/V; otherwise one-screen.
                b.mirroring = if b.submapper == 3 {
                    if r[0] & 8 != 0 { Mirroring::Vertical } else { Mirroring::Horizontal }
                } else if r[0] & 8 != 0 {
                    Mirroring::SingleB
                } else {
                    Mirroring::SingleA
                };
            }
            Kind::Mapper89 => {
                b.set_prg(0, 16, ((r[0] >> 4) & 7) as i32);
                b.set_prg(2, 16, -1);
                b.set_chr(0, 8, ((r[0] & 7) | ((r[0] >> 4) & 8)) as i32);
                b.mirroring = if r[0] & 8 != 0 { Mirroring::SingleB } else { Mirroring::SingleA };
            }
            Kind::Mapper93 => {
                b.set_prg(0, 16, ((r[0] >> 4) & 7) as i32);
                b.set_prg(2, 16, -1);
            }
            Kind::Mapper94 => {
                b.set_prg(0, 16, ((r[0] >> 2) & 7) as i32);
                b.set_prg(2, 16, -1);
            }
            Kind::Mapper97 => {
                b.set_prg(0, 16, -1);
                b.set_prg(2, 16, (r[0] & 0x1F) as i32);
                b.mirroring = if r[0] & 0x80 != 0 { Mirroring::Vertical } else { Mirroring::Horizontal };
            }
            Kind::Mapper184 => {
                b.set_chr(0, 4, (r[0] & 7) as i32);
                b.set_chr(4, 4, (((r[0] >> 4) & 7) | 4) as i32);
            }
            Kind::Mapper185 => {}
            Kind::Mapper232 => {
                let outer = ((r[0] >> 3) & 3) as i32 * 4;
                b.set_prg(0, 16, outer | (r[1] & 3) as i32);
                b.set_prg(2, 16, outer | 3);
            }
            Kind::Mapper228 => {
                // r[0..2] = address bits 0-13 of the last write, r[2] data.
                let a = u16::from_le_bytes([r[0], r[1]]);
                let mut chip = ((a >> 11) & 3) as i32;
                if chip == 3 {
                    chip = 2;
                }
                let page = ((a >> 6) & 0x1F) as i32 | (chip << 5);
                if a & 0x20 != 0 {
                    b.set_prg(0, 16, page);
                    b.set_prg(2, 16, page);
                } else {
                    b.set_prg(0, 32, page >> 1);
                }
                b.set_chr(0, 8, (((a & 0x0F) << 2) | (r[2] as u16 & 3)) as i32);
                b.mirroring = if a & 0x2000 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper225 => {
                let a = u16::from_le_bytes([r[0], r[1]]);
                let hi = ((a >> 14) & 1) as i32;
                let prg = ((a >> 6) & 0x3F) as i32 | (hi << 6);
                if a & 0x1000 != 0 {
                    b.set_prg(0, 16, prg);
                    b.set_prg(2, 16, prg);
                } else {
                    b.set_prg(0, 32, prg >> 1);
                }
                b.set_chr(0, 8, ((a & 0x3F) as i32) | (hi << 6));
                b.mirroring = if a & 0x2000 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper226 => {
                let prg = ((r[0] & 0x1F) | ((r[0] >> 2) & 0x20) | ((r[1] & 1) << 6)) as i32;
                if r[0] & 0x20 != 0 {
                    b.set_prg(0, 16, prg);
                    b.set_prg(2, 16, prg);
                } else {
                    b.set_prg(0, 32, prg >> 1);
                }
                b.mirroring = if r[0] & 0x40 != 0 { Mirroring::Vertical } else { Mirroring::Horizontal };
            }
            Kind::Mapper58 | Kind::Mapper213 => {
                let a = u16::from_le_bytes([r[0], r[1]]);
                let prg = (a & 7) as i32;
                if a & 0x40 != 0 {
                    b.set_prg(0, 16, prg);
                    b.set_prg(2, 16, prg);
                } else {
                    b.set_prg(0, 32, prg >> 1);
                }
                b.set_chr(0, 8, ((a >> 3) & 7) as i32);
                b.mirroring = if a & 0x80 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper200 => {
                let a = (r[0] & 7) as i32;
                b.set_prg(0, 16, a);
                b.set_prg(2, 16, a);
                b.set_chr(0, 8, a);
                b.mirroring = if r[0] & 8 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper201 => {
                let a = (r[0] & 0xFF) as i32;
                b.set_prg(0, 32, a);
                b.set_chr(0, 8, a);
            }
            Kind::Mapper202 => {
                let a = u16::from_le_bytes([r[0], r[1]]);
                let bank = ((a >> 1) & 7) as i32;
                if a & 0x09 == 0x09 {
                    b.set_prg(0, 32, bank >> 1);
                } else {
                    b.set_prg(0, 16, bank);
                    b.set_prg(2, 16, bank);
                }
                b.set_chr(0, 8, bank);
                b.mirroring = if a & 1 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper203 => {
                let p = (r[0] >> 2) as i32;
                b.set_prg(0, 16, p);
                b.set_prg(2, 16, p);
                b.set_chr(0, 8, (r[0] & 3) as i32);
            }
            Kind::Mapper212 => {
                let a = u16::from_le_bytes([r[0], r[1]]);
                let p = (a & 7) as i32;
                if a & 0x4000 != 0 {
                    b.set_prg(0, 32, p >> 1);
                } else {
                    b.set_prg(0, 16, p);
                    b.set_prg(2, 16, p);
                }
                b.set_chr(0, 8, p);
                b.mirroring = if a & 8 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper229 => {
                let a = u16::from_le_bytes([r[0], r[1]]);
                let p = (a & 0x1F) as i32;
                if p == 0 {
                    b.set_prg(0, 32, 0);
                } else {
                    b.set_prg(0, 16, p);
                    b.set_prg(2, 16, p);
                }
                b.set_chr(0, 8, (a & 0xFF) as i32);
                b.mirroring = if a & 0x20 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper231 => {
                let a = u16::from_le_bytes([r[0], r[1]]);
                let p = (((a >> 5) & 1) | (a & 0x1E)) as i32;
                b.set_prg(0, 16, p & 0x1E);
                b.set_prg(2, 16, p);
                b.mirroring = if a & 0x80 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper242 => {
                let a = u16::from_le_bytes([r[0], r[1]]);
                b.set_prg(0, 32, ((a >> 3) & 0x0F) as i32);
                b.mirroring = if a & 2 != 0 { Mirroring::Horizontal } else { Mirroring::Vertical };
            }
            Kind::Mapper240 => {
                b.set_prg(0, 32, (r[0] >> 4) as i32);
                b.set_chr(0, 8, (r[0] & 0x0F) as i32);
            }
            Kind::Mapper241 => b.set_prg(0, 32, r[0] as i32),
            Kind::Mapper38 => {
                b.set_prg(0, 32, (r[0] & 3) as i32);
                b.set_chr(0, 8, ((r[0] >> 2) & 3) as i32);
            }
            Kind::Mapper86 => {
                b.set_prg(0, 32, ((r[0] >> 4) & 3) as i32);
                b.set_chr(0, 8, ((r[0] & 3) | ((r[0] >> 4) & 4)) as i32);
            }
            Kind::Mapper107 => {
                b.set_prg(0, 32, (r[0] >> 1) as i32);
                b.set_chr(0, 8, r[0] as i32);
            }
        }
    }

    /// Writes that land on ROM: with bus conflicts the ROM drives the
    /// bus too and the latch sees the AND of both.
    fn rom_write(&mut self, addr: u16, mut v: u8) {
        if self.bus_conflicts {
            v &= self.b.read_prg(addr);
        }
        let lo = addr as u8;
        let hi = (addr >> 8) as u8;
        match self.kind {
            Kind::Nina001 | Kind::Nina | Kind::Mapper113 => return,
            Kind::Camerica => {
                // Fire Hawk's board: 0x8000-0x9FFF selects one-screen.
                if addr < 0xA000 {
                    if addr >= 0x9000 {
                        self.b.mirroring = if v & 0x10 != 0 { Mirroring::SingleB } else { Mirroring::SingleA };
                    }
                    return;
                }
                if addr >= 0xC000 {
                    self.regs[0] = v;
                }
            }
            Kind::Mapper232 => {
                if addr < 0xC000 {
                    self.regs[0] = v;
                } else {
                    self.regs[1] = v;
                }
            }
            Kind::Mapper15 => {
                self.regs[0] = v;
                self.regs[1] = lo & 3;
            }
            Kind::Mapper41 => {
                // Inner CHR bank only while the outer register allows it.
                if self.regs[0] & 4 != 0 {
                    self.regs[1] = v & 3;
                }
            }
            Kind::Mapper228 | Kind::Mapper225 | Kind::Mapper58 | Kind::Mapper202 | Kind::Mapper212
            | Kind::Mapper213 | Kind::Mapper229 | Kind::Mapper231 | Kind::Mapper242 => {
                self.regs[0] = lo;
                self.regs[1] = hi & 0x7F;
                self.regs[2] = v;
            }
            Kind::Mapper200 | Kind::Mapper201 | Kind::Mapper203 => {
                self.regs[0] = if self.kind == Kind::Mapper203 { v } else { lo };
            }
            Kind::Mapper226 => {
                self.regs[(addr & 1) as usize] = v;
            }
            Kind::Mapper185 => {
                self.regs[0] = v;
            }
            // These latch below 0x8000 (see `cpu_write`).
            Kind::Mapper140 | Kind::Mapper240 | Kind::Mapper241 | Kind::Mapper38 | Kind::Mapper86 | Kind::Mapper184
            | Kind::Mapper87 => return,
            _ => self.regs[0] = v,
        }
        self.apply();
    }
}

impl Mapper for Discrete {
    fn cpu_read(&mut self, addr: u16) -> Option<u8> {
        self.cpu_peek(addr)
    }

    fn cpu_peek(&self, addr: u16) -> Option<u8> {
        match addr {
            0x8000..=0xFFFF => Some(self.b.read_prg(addr)),
            0x6000..=0x7FFF => {
                if self.kind == Kind::Mapper228 {
                    return None;
                }
                self.b.read_wram(addr)
            }
            0x5800..=0x5FFF if self.kind == Kind::Mapper228 => Some(self.small_ram[addr as usize & 3] & 0x0F),
            _ => None,
        }
    }

    fn cpu_write(&mut self, addr: u16, v: u8) {
        match addr {
            0x8000..=0xFFFF => self.rom_write(addr, v),
            0x6000..=0x7FFF => {
                match self.kind {
                    Kind::Nina001 => {
                        match addr {
                            0x7FFD => self.regs[0] = v,
                            0x7FFE => self.regs[1] = v,
                            0x7FFF => self.regs[2] = v,
                            _ => {}
                        }
                        self.b.write_wram(addr, v);
                        self.apply();
                    }
                    Kind::Mapper87 | Kind::Mapper140 | Kind::Mapper38 | Kind::Mapper86 | Kind::Mapper184 => {
                        self.regs[0] = v;
                        self.apply();
                    }
                    Kind::Mapper41 if addr < 0x6800 => {
                        self.regs[0] = addr as u8 & 0x3F;
                        self.apply();
                    }
                    _ => self.b.write_wram(addr, v),
                }
            }
            0x4020..=0x5FFF => match self.kind {
                Kind::Nina | Kind::Mapper113 if addr & 0x100 != 0 => {
                    self.regs[0] = v;
                    self.apply();
                }
                Kind::Mapper228 if addr >= 0x5800 => self.small_ram[addr as usize & 3] = v & 0x0F,
                Kind::Mapper240 | Kind::Mapper241 if addr >= 0x4100 => {
                    self.regs[0] = v;
                    self.apply();
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn ppu_read(&mut self, addr: u16, _kind: Fetch, ciram: &[u8; 0x800]) -> u8 {
        if self.kind == Kind::Mapper185 && addr < 0x2000 {
            // CHR is enabled only for the "right" latch value; games
            // probe it with a disabled read (returns open-bus-ish 0xFF).
            let r = self.regs[0];
            let on = match self.b.submapper {
                4..=7 => r & 3 == self.b.submapper - 4,
                _ => r & 3 != 0 && r != 0x13,
            };
            if !on {
                return 0xFF;
            }
        }
        self.b.ppu_read(addr, ciram)
    }

    fn ppu_write(&mut self, addr: u16, v: u8, ciram: &mut [u8; 0x800]) {
        self.b.ppu_write(addr, v, ciram)
    }

    fn reset(&mut self) {
        if matches!(self.kind, Kind::Mapper228 | Kind::Mapper225 | Kind::Mapper58 | Kind::Mapper232) {
            self.regs = [0; 4];
            self.apply();
        }
    }

    board_common!();

    fn save(&self, w: &mut Writer) {
        self.b.save(w);
        w.bytes(&self.regs);
        w.bytes(&self.small_ram);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.b.load(r)?;
        r.bytes_into(&mut self.regs)?;
        r.bytes_into(&mut self.small_ram)?;
        self.apply();
        Ok(())
    }

    fn describe(&self) -> String {
        format!("mapper {} ({:?}) regs {:02X?}", self.id, self.kind, self.regs)
    }
}
