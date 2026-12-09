//! NEC signal-processor carts: DSP-1/1A/1B/2/3/4 (uPD77C25) and Seta
//! ST010/ST011 (uPD96050). The chip runs its own firmware when it is
//! available (host-supplied or appended to the cartridge image); DSP-1
//! carts fall back to a built-in implementation of its command set.

mod dsp1;
mod upd;

use super::{CartMem, Coprocessor, Firmware};
use crate::snes::cart::{Cart, Chip, Map};
use aruan_snap::{Reader, Result, Writer};
use upd::{Model, Upd};

const MASTER_HZ: u64 = 21_477_272;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Dsp1,
    Dsp2,
    Dsp3,
    Dsp4,
    St010,
    St011,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Dsp1 => "DSP-1",
            Kind::Dsp2 => "DSP-2",
            Kind::Dsp3 => "DSP-3",
            Kind::Dsp4 => "DSP-4",
            Kind::St010 => "ST010",
            Kind::St011 => "ST011",
        }
    }
    /// Firmware file names, preferred first.
    fn files(self) -> &'static [&'static str] {
        match self {
            Kind::Dsp1 => &["dsp1b.rom", "dsp1.rom", "dsp1a.rom"],
            Kind::Dsp2 => &["dsp2.rom"],
            Kind::Dsp3 => &["dsp3.rom"],
            Kind::Dsp4 => &["dsp4.rom"],
            Kind::St010 => &["st010.rom"],
            Kind::St011 => &["st011.rom"],
        }
    }
    fn model(self) -> Model {
        match self {
            Kind::St010 | Kind::St011 => Model::Upd96050,
            _ => Model::Upd7725,
        }
    }
    /// Instruction clock.
    fn hz(self) -> u64 {
        match self {
            Kind::St010 => 11_000_000,
            Kind::St011 => 15_000_000,
            _ => 7_600_000,
        }
    }
}

/// Program words, data words, and the image size in the plain 24-bit format.
fn geometry(model: Model) -> (usize, usize, usize) {
    match model {
        Model::Upd7725 => (2048, 1024, 2048 * 3 + 1024 * 2),
        Model::Upd96050 => (16384, 2048, 16384 * 3 + 2048 * 2),
    }
}

/// The header gives no DSP number; the few non-DSP-1 games go by title.
fn identify(cart: &Cart) -> std::result::Result<Kind, String> {
    let t = cart.title.to_uppercase();
    if cart.chip == Chip::St01x {
        // Extended header chip sub-type: 01h = ST010/ST011, 02h = ST018.
        let sub = cart.rom.get(0x7FBF).copied().unwrap_or(0);
        if sub == 0x02 {
            return Err("ST018 (ARM) coprocessor carts are not supported".into());
        }
        return Ok(
            if t.contains("MORITA") || t.contains("SHOGI") || t.contains("SHOUGI") {
                Kind::St011
            } else {
                Kind::St010
            },
        );
    }
    Ok(if t.contains("DUNGEON MASTER") {
        Kind::Dsp2
    } else if t.starts_with("SD") && t.ends_with("GX") {
        Kind::Dsp3
    } else if t.contains("TOP GEAR 3000") || t.contains("PLANETS CHAMP") || t.contains("TG3000") {
        Kind::Dsp4
    } else {
        Kind::Dsp1
    })
}

/// Whether the first four program words hold the "JRQM $" every
/// original image starts with: Some(true) little-endian, Some(false) big.
fn sniff(img: &[u8], stride: usize) -> Option<bool> {
    for i in 0..4 {
        let w = img.get(i * stride..i * stride + 3)?;
        if w[2] == 0x97 && w[1] == 0xC0 && w[0] & 0xF3 == 0 {
            return Some(true);
        }
        if w[0] == 0x97 && w[1] == 0xC0 && w[2] & 0xF3 == 0 {
            return Some(false);
        }
    }
    None
}

/// Split a firmware image into program and data ROM. Accepts the
/// little- or big-endian 24-bit dumps and the old 32-bit-padded one.
fn parse_firmware(
    img: &[u8],
    model: Model,
    name: &str,
) -> std::result::Result<(Vec<u32>, Vec<u16>), String> {
    let (pw, dw, size) = geometry(model);
    let (stride, le) = if img.len() == size {
        (3, sniff(img, 3).unwrap_or(true))
    } else if model == Model::Upd7725 && img.len() == pw * 4 + dw * 2 {
        (4, false)
    } else {
        return Err(format!("{name}: {} bytes, expected {size}", img.len()));
    };
    let prog = (0..pw)
        .map(|i| {
            let w = &img[i * stride..i * stride + 3];
            if le {
                u32::from_le_bytes([w[0], w[1], w[2], 0])
            } else {
                u32::from_be_bytes([0, w[0], w[1], w[2]])
            }
        })
        .collect();
    let base = pw * stride;
    let data = (0..dw)
        .map(|i| {
            let w = [img[base + i * 2], img[base + i * 2 + 1]];
            if le {
                u16::from_le_bytes(w)
            } else {
                u16::from_be_bytes(w)
            }
        })
        .collect();
    Ok((prog, data))
}

/// Firmware appended after the game data, if the image carries it.
fn appended(cart: &Cart, model: Model) -> Option<&[u8]> {
    let (_, _, size) = geometry(model);
    let len = cart.rom.len();
    if len < size + 0x8000 || !(len - size).is_multiple_of(0x8000) {
        return None;
    }
    let tail = &cart.rom[len - size..];
    sniff(tail, 3).map(|_| tail)
}

fn find<'a>(fw: &'a Firmware, names: &[&str]) -> Option<(&'a str, &'a [u8])> {
    names.iter().find_map(|want| {
        fw.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(want))
            .map(|(k, v)| (k.as_str(), v.as_slice()))
    })
}

/// What a decoded address reaches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Port {
    Dr,
    Sr,
    /// ST01x on-chip RAM, byte index.
    Ram(u16),
}

/// The DR/SR (and RAM) windows a board decodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Board {
    /// LoROM, banks lo..=hi (and mirrors) $8000-$BFFF DR, $C000-$FFFF SR.
    LoRom(u8, u8),
    /// LoROM 2 MB: banks 60-6F $0000-$3FFF DR, $4000-$7FFF SR.
    LoRom2M,
    /// HiROM: banks 00-1F $6000-$6FFF DR, $7000-$7FFF SR.
    HiRom,
    /// ST010/ST011: 60-67:0000 DR, :0001 SR; 68-6F:0000-0FFF RAM.
    Seta,
}

impl Board {
    fn for_cart(cart: &Cart, kind: Kind, game_len: usize) -> Board {
        match kind {
            Kind::St010 | Kind::St011 => Board::Seta,
            _ if cart.map != Map::LoRom => Board::HiRom,
            Kind::Dsp1 | Kind::Dsp4 if game_len > 0x10_0000 => Board::LoRom2M,
            Kind::Dsp1 | Kind::Dsp4 if cart.sram == 0 => Board::LoRom(0x30, 0x3F),
            _ => Board::LoRom(0x20, 0x3F),
        }
    }

    fn decode(self, addr: u32) -> Option<Port> {
        let bank = ((addr >> 16) as u8) & 0x7F;
        let a = addr as u16;
        match self {
            Board::LoRom(lo, hi) => ((lo..=hi).contains(&bank) && a >= 0x8000)
                .then_some(if a < 0xC000 { Port::Dr } else { Port::Sr }),
            Board::LoRom2M => ((0x60..=0x6F).contains(&bank) && a < 0x8000)
                .then_some(if a < 0x4000 { Port::Dr } else { Port::Sr }),
            Board::HiRom => (bank < 0x20 && (0x6000..0x8000).contains(&a))
                .then_some(if a < 0x7000 { Port::Dr } else { Port::Sr }),
            Board::Seta => match bank {
                0x60..=0x67 if a < 0x1000 => Some(if a & 1 == 0 { Port::Dr } else { Port::Sr }),
                0x68..=0x6F if a < 0x1000 => Some(Port::Ram(a)),
                _ => None,
            },
        }
    }
}

pub fn create(cart: &Cart, fw: &Firmware) -> std::result::Result<Box<dyn Coprocessor>, String> {
    let kind = identify(cart)?;
    let model = kind.model();
    let (image, source, game_len) = match appended(cart, model) {
        Some(img) => (
            Some(img),
            "cartridge image".to_string(),
            cart.rom.len() - img.len(),
        ),
        None => match find(fw, kind.files()) {
            Some((name, img)) => (Some(img), name.to_string(), cart.rom.len()),
            None => (None, String::new(), cart.rom.len()),
        },
    };
    let board = Board::for_cart(cart, kind, game_len);
    match image {
        Some(img) => {
            let (prog, data) = parse_firmware(img, model, &source)?;
            Ok(Box::new(NecDsp {
                kind,
                board,
                core: Upd::new(model, prog, data),
                last: None,
                frac: 0,
                source,
            }))
        }
        None if kind == Kind::Dsp1 => Ok(Box::new(Dsp1Hle {
            board,
            dsp: dsp1::Dsp1::new(),
        })),
        None => Err(format!(
            "{} cartridge needs the chip's firmware: supply {}",
            kind.name(),
            kind.files()[0]
        )),
    }
}

/// Firmware-driven chip.
struct NecDsp {
    kind: Kind,
    board: Board,
    core: Upd,
    /// Master clock the chip has run up to (None until the first catch-up).
    last: Option<u64>,
    /// Fractional instruction clocks (in master-clock * rate units).
    frac: u64,
    source: String,
}

impl Coprocessor for NecDsp {
    fn read(&mut self, addr: u32, _mem: &mut CartMem) -> Option<u8> {
        Some(match self.board.decode(addr)? {
            Port::Dr => self.core.read_dr(),
            Port::Sr => self.core.read_sr(),
            Port::Ram(a) => {
                let w = self.core.ram[(a as usize >> 1) & (self.core.ram.len() - 1)];
                if a & 1 == 0 { w as u8 } else { (w >> 8) as u8 }
            }
        })
    }

    fn write(&mut self, addr: u32, v: u8, _mem: &mut CartMem) -> bool {
        match self.board.decode(addr) {
            Some(Port::Dr) => self.core.write_dr(v),
            Some(Port::Sr) => {}
            Some(Port::Ram(a)) => {
                let i = (a as usize >> 1) & (self.core.ram.len() - 1);
                let w = &mut self.core.ram[i];
                *w = if a & 1 == 0 {
                    (*w & 0xFF00) | v as u16
                } else {
                    (*w & 0x00FF) | (v as u16) << 8
                };
            }
            None => return false,
        }
        true
    }

    fn catch_up(&mut self, master: u64, _mem: &mut CartMem) {
        let last = self.last.unwrap_or(master);
        self.last = Some(master);
        // At most one second at a time (a fresh start or a restored clock).
        let delta = master.saturating_sub(last).min(MASTER_HZ);
        self.frac += delta * self.kind.hz();
        let n = self.frac / MASTER_HZ;
        self.frac %= MASTER_HZ;
        self.core.run(n);
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn battery(&self) -> Option<Vec<u8>> {
        (self.board == Board::Seta)
            .then(|| self.core.ram.iter().flat_map(|w| w.to_le_bytes()).collect())
    }

    fn set_battery(&mut self, data: &[u8]) {
        if self.board == Board::Seta {
            for (w, b) in self.core.ram.iter_mut().zip(data.chunks_exact(2)) {
                *w = u16::from_le_bytes([b[0], b[1]]);
            }
        }
    }

    fn save(&self, w: &mut Writer) {
        self.core.save(w);
        w.opt(self.last.map(|v| v as usize));
        w.u64(self.frac);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.core.load_state(r)?;
        self.last = r.opt()?.map(|v| v as u64);
        self.frac = r.u64()? % MASTER_HZ;
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "{} ({:?}, firmware from {}, pc {:03X})",
            self.kind.name(),
            self.core.model,
            self.source,
            self.core.pc
        )
    }
}

/// DSP-1 without firmware: the command set computed directly.
struct Dsp1Hle {
    board: Board,
    dsp: dsp1::Dsp1,
}

impl Coprocessor for Dsp1Hle {
    fn read(&mut self, addr: u32, _mem: &mut CartMem) -> Option<u8> {
        match self.board.decode(addr)? {
            Port::Dr => Some(self.dsp.read_dr()),
            Port::Sr => Some(self.dsp.read_sr()),
            Port::Ram(_) => None,
        }
    }

    fn write(&mut self, addr: u32, v: u8, _mem: &mut CartMem) -> bool {
        match self.board.decode(addr) {
            Some(Port::Dr) => self.dsp.write_dr(v),
            Some(Port::Sr) => {}
            _ => return false,
        }
        true
    }

    fn catch_up(&mut self, _master: u64, _mem: &mut CartMem) {}

    fn reset(&mut self) {
        self.dsp.reset();
    }

    fn save(&self, w: &mut Writer) {
        self.dsp.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<()> {
        self.dsp.load(r)
    }

    fn describe(&self) -> String {
        let used = &self.dsp.used;
        let mut s = format!(
            "DSP-1 (built-in command set, no firmware; {} commands",
            used.iter().sum::<u64>()
        );
        for (c, n) in used.iter().enumerate().filter(|(_, n)| **n > 0) {
            s += &format!(" {c:02X}h:{n}");
        }
        s + ")"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snes::cart::test_image;

    fn cart(map: Map, size: usize, kind: u8, ram: u8) -> Cart {
        Cart::parse(&test_image(map, size, kind, ram), "x.sfc").unwrap()
    }

    #[test]
    fn board_windows() {
        let c = cart(Map::HiRom, 0x8_0000, 0x05, 0x01);
        assert_eq!(Board::for_cart(&c, Kind::Dsp1, c.rom.len()), Board::HiRom);
        assert_eq!(Board::HiRom.decode(0x00_6000), Some(Port::Dr));
        assert_eq!(Board::HiRom.decode(0x9F_7FFF), Some(Port::Sr));
        assert_eq!(Board::HiRom.decode(0x20_6000), None, "SRAM banks");
        let c = cart(Map::LoRom, 0x8_0000, 0x03, 0x00);
        let b = Board::for_cart(&c, Kind::Dsp1, c.rom.len());
        assert_eq!(b, Board::LoRom(0x30, 0x3F));
        assert_eq!(b.decode(0xB0_8000), Some(Port::Dr));
        assert_eq!(b.decode(0x3F_C000), Some(Port::Sr));
        assert_eq!(b.decode(0x2F_8000), None);
        assert_eq!(Board::LoRom2M.decode(0x60_3FFF), Some(Port::Dr));
        assert_eq!(Board::LoRom2M.decode(0xEF_4000), Some(Port::Sr));
        assert_eq!(Board::Seta.decode(0x60_0001), Some(Port::Sr));
        assert_eq!(Board::Seta.decode(0x68_0FFF), Some(Port::Ram(0xFFF)));
    }

    #[test]
    fn firmware_formats() {
        // JRQM $ at 0, then a recognisable word.
        let mut le = vec![0u8; 8192];
        le[0..3].copy_from_slice(&[0x00, 0xC0, 0x97]);
        le[3..6].copy_from_slice(&[0x56, 0x34, 0x12]);
        le[6144..6146].copy_from_slice(&[0xCD, 0xAB]);
        let (p, d) = parse_firmware(&le, Model::Upd7725, "t").unwrap();
        assert_eq!((p[0], p[1], d[0]), (0x97C000, 0x123456, 0xABCD));
        let mut be = vec![0u8; 8192];
        be[0..3].copy_from_slice(&[0x97, 0xC0, 0x00]);
        be[3..6].copy_from_slice(&[0x12, 0x34, 0x56]);
        be[6144..6146].copy_from_slice(&[0xAB, 0xCD]);
        let (p, d) = parse_firmware(&be, Model::Upd7725, "t").unwrap();
        assert_eq!((p[0], p[1], d[0]), (0x97C000, 0x123456, 0xABCD));
        assert!(
            parse_firmware(&[0; 100], Model::Upd7725, "t")
                .unwrap_err()
                .contains("expected 8192")
        );
    }

    #[test]
    fn creates_hle_or_asks_for_firmware() {
        let c = cart(Map::HiRom, 0x8_0000, 0x05, 0x01);
        let fw = Firmware::new();
        assert!(create(&c, &fw).unwrap().describe().contains("built-in"));
        let mut c2 = cart(Map::LoRom, 0x8_0000, 0x05, 0x05);
        c2.title = "DUNGEON MASTER".into();
        assert!(create(&c2, &fw).err().unwrap().contains("dsp2.rom"));
        // Appended firmware is picked up.
        let mut img = test_image(Map::HiRom, 0x8_0000, 0x05, 0x01);
        let mut f = vec![0u8; 8192];
        f[0..3].copy_from_slice(&[0x00, 0xC0, 0x97]);
        img.extend_from_slice(&f);
        let c3 = Cart::parse(&img, "x.sfc").unwrap();
        assert!(
            create(&c3, &fw)
                .unwrap()
                .describe()
                .contains("cartridge image")
        );
        // Host-supplied, any case.
        let mut fw = Firmware::new();
        fw.insert("DSP1B.ROM".into(), f);
        assert!(create(&c, &fw).unwrap().describe().contains("DSP1B.ROM"));
    }

    /// A tiny program through the S-CPU ports: echo each byte written + 1.
    #[test]
    fn lle_runs_on_the_master_clock() {
        let ld = |v: u32, dst: u32| 0xC0_0000 | v << 6 | dst;
        let mut prog = vec![
            ld(0x0400, 7),                    // 8-bit DR
            0x80,                             // dummy DR read (RQM)
            0x80_0000 | 0x0BE << 13 | 2 << 2, // JRQM $
            0x80 | 1,                         // A = DR
            0x09_0000,                        // A += 1
            0x16,                             // DR = A
            0x80_0000 | 0x0BE << 13 | 6 << 2, // JRQM $
            0x80_0000 | 0x100 << 13 | 1 << 2, // JMP 1
        ];
        prog.resize(2048, 0);
        let core = Upd::new(Model::Upd7725, prog, vec![0; 1024]);
        let mut d = NecDsp {
            kind: Kind::Dsp1,
            board: Board::HiRom,
            core,
            last: None,
            frac: 0,
            source: "test".into(),
        };
        let mut sram = vec![];
        let mut mem = CartMem {
            rom: &[],
            sram: &mut sram,
        };
        d.catch_up(0, &mut mem);
        d.catch_up(1000, &mut mem);
        assert_eq!(d.read(0x7000, &mut mem), Some(0x84));
        assert!(d.write(0x6000, 0x10, &mut mem));
        d.catch_up(2000, &mut mem);
        assert_eq!(d.read(0x6000, &mut mem), Some(0x11));
        d.catch_up(3000, &mut mem);
        let mut w = Writer::new();
        d.save(&mut w);
        assert!(d.write(0x6000, 0x20, &mut mem));
        d.catch_up(4000, &mut mem);
        assert_eq!(d.read(0x6000, &mut mem), Some(0x21));
        // Restore to before the second byte and replay it.
        d.load(&mut Reader::new(&w.buf)).unwrap();
        assert!(d.write(0x6000, 0x30, &mut mem));
        d.catch_up(4000, &mut mem);
        assert_eq!(d.read(0x6000, &mut mem), Some(0x31));
    }
}
