//! "cfg:u" / "cfg:s" / "cfg:i" — system settings from the config save
//! (3dbrew "Config Savegame"), with fixed defaults matching the game's
//! region.

use super::{Ctx, Service};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::state::Kernel;
use std::any::Any;

/// System region values (SecureInfoGetRegion).
pub mod region {
    pub const JPN: u8 = 0;
    pub const USA: u8 = 1;
    pub const EUR: u8 = 2;
    pub const AUS: u8 = 3;
    pub const CHN: u8 = 4;
    pub const KOR: u8 = 5;
    pub const TWN: u8 = 6;
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub region: u8,
    /// 0 JP, 1 EN, 2 FR, 3 DE, 4 IT, 5 ES, 6 ZH, 7 KO, 8 NL, 9 PT, 10 RU, 11 TW.
    pub language: u8,
    pub country: u8,
    pub model: u8,
    pub user_name: String,
    pub birthday: (u8, u8),
}

/// SMDH region-lockout bit of each region, in the order a default is
/// picked from the bits.
const REGION_BITS: [(u32, u8); 7] = [
    (1, region::USA),
    (2, region::EUR),
    (0, region::JPN),
    (3, region::AUS),
    (4, region::CHN),
    (5, region::KOR),
    (6, region::TWN),
];

/// The single sales region named by a product code's region letter
/// (`CTR-P-AJRP` -> P; 3dbrew "Serials"), None for multi-region / all.
fn product_code_region(code: &str) -> Option<u8> {
    let game = code.split('-').nth(2)?;
    Some(match game.as_bytes().get(3)? {
        b'E' => region::USA,
        b'P' => region::EUR,
        b'J' => region::JPN,
        b'K' => region::KOR,
        b'C' => region::CHN,
        b'W' => region::TWN,
        _ => return None,
    })
}

impl Settings {
    /// Defaults for a game allowed in the SMDH regions `bits` with
    /// product code `code`. A game allowed in several regions runs as the
    /// region its product code names (when allowed): region-free patched
    /// releases only carry the data of the region they were made for
    /// (MM3D `CTR-P-AJRP` has only EU_* layouts and crashed as USA).
    pub fn for_title(bits: u32, code: &str) -> Settings {
        let allowed = |r: u8| {
            bits == 0
                || REGION_BITS
                    .iter()
                    .any(|&(b, x)| x == r && bits & (1 << b) != 0)
        };
        match product_code_region(code).filter(|&r| allowed(r)) {
            Some(r) => Self::for_region(r),
            None => Self::for_regions(bits),
        }
    }

    /// Defaults for a game allowed in the SMDH regions `bits`.
    pub fn for_regions(bits: u32) -> Settings {
        let region = REGION_BITS
            .iter()
            .find(|(b, _)| bits & (1 << b) != 0)
            .map_or(region::USA, |&(_, r)| r);
        Self::for_region(region)
    }

    fn for_region(region: u8) -> Settings {
        let (language, country) = match region {
            region::JPN => (0, 1),
            region::EUR => (1, 110),
            region::AUS => (1, 65),
            region::CHN => (6, 160),
            region::KOR => (7, 136),
            region::TWN => (11, 128),
            _ => (1, 49),
        };
        Settings {
            region,
            language,
            country,
            model: 0,
            user_name: "Player".into(),
            birthday: (1, 1),
        }
    }
}

#[derive(Default)]
pub struct Cfg {
    pub settings: Option<Settings>,
}

fn utf16(s: &str, len: usize) -> Vec<u8> {
    let mut v: Vec<u8> = s.encode_utf16().flat_map(|c| c.to_le_bytes()).collect();
    v.resize(len, 0);
    v
}

impl Cfg {
    fn settings(&mut self, k: &Kernel) -> Settings {
        self.settings
            .get_or_insert_with(|| Settings::for_title(k.info.region_bits, &k.info.product_code))
            .clone()
    }

    /// Contents of config block `id` (exactly `size` bytes), None when
    /// the block is unknown (zeros are returned then).
    pub fn block(&mut self, k: &Kernel, id: u32, size: usize) -> Option<Vec<u8>> {
        let s = self.settings(k);
        let mut v = match id {
            // User name (UTF-16, 10 chars + terminator), NG flag, version.
            0x000A_0000 => utf16(&s.user_name, 0x1C),
            0x000A_0001 => vec![s.birthday.0, s.birthday.1],
            0x000A_0002 => vec![s.language],
            // CountryInfo: [?, ?, state, country].
            0x000B_0000 => vec![0, 0, 2, s.country],
            0x000B_0001 | 0x000B_0002 => {
                let name = if id == 0x000B_0001 {
                    "Country"
                } else {
                    "State"
                };
                (0..16).flat_map(|_| utf16(name, 0x80)).collect()
            }
            0x000B_0003 => vec![0; 4],
            // Sound output: stereo.
            0x0007_0001 => vec![1],
            // Parental controls / COPPACS: nothing restricted.
            0x000C_0000 | 0x000C_0001 | 0x000C_0002 => vec![0; size],
            // EULA version agreed / latest.
            0x000D_0000 => vec![0xFF, 0xFF, 0xFF, 0xFF],
            // System model.
            0x000F_0004 => vec![s.model, 0, 0, 0],
            // Home Menu button not disabled, network updates off.
            0x000F_0003 | 0x000F_0005 => vec![0; size],
            // Stereo display settings (cfg defaults).
            0x0005_0005 => [62.0f32, 289.0, 76.80, 46.08, 10.0, 5.0, 55.58, 21.57]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect(),
            // Touch calibration (3dbrew "Hardware calibration"): two raw
            // ADC / pixel point pairs at 25% and 75% of the screen, the
            // same 4096 -> 320x240 mapping HID's raw touch entry uses.
            0x0004_0000 => [1024i16, 1024, 80, 60, 3072, 3072, 240, 180]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            // Backlight: power saving off, brightness 3.
            0x0005_0001 => vec![0, 3],
            // User time offset, RTC adjustments.
            0x0003_0001 | 0x0003_0002 => vec![0; 8],
            // Local friend code / base value / counter.
            0x0009_0000 | 0x0009_0001 => 0x0123_4567_89AB_CDEFu64.to_le_bytes().to_vec(),
            0x0009_0002 => vec![0x34, 0x12, 0, 0],
            // System setup done.
            0x0011_0000 => vec![1, 0, 0, 0],
            0x0013_0000 | 0x0016_0000 | 0x0017_0000 | 0x0015_0002 => vec![0; 4],
            0x000E_0000 => vec![0],
            _ => return None,
        };
        v.resize(size, 0);
        Some(v)
    }
}

impl Service for Cfg {
    fn name(&self) -> &str {
        "cfg"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        let s = self.settings(ctx.k);
        match req.command() {
            // GetConfigInfoBlk2 / GetConfigInfoBlk8 (cfg:s / cfg:i)
            0x0001 | 0x0401 | 0x0801 => {
                let (size, id) = (req.p(0) as usize, req.p(1));
                let data = match self.block(ctx.k, id, size.min(0x1000)) {
                    Some(d) => d,
                    None => {
                        ctx.k.trace.note(format!(
                            "cfg: unknown config block {id:08X} ({size:#x} bytes), zeros"
                        ));
                        vec![0; size.min(0x1000)]
                    }
                };
                if let Some((addr, _)) = req.mapped_buf(0) {
                    ctx.k.mem.write_bytes(addr, &data);
                }
            }
            // SetConfigInfoBlk4
            0x0402 | 0x0802 => {}
            // UpdateConfigNANDSavegame
            0x0403 | 0x0803 => {}
            // SecureInfoGetRegion
            0x0002 | 0x0406 | 0x0816 => {
                r.push(s.region as u32);
            }
            // GenHashConsoleUnique
            0x0003 => {
                r.push(0x1234_5678).push(0x0000_9ABC);
            }
            // GetRegionCanadaUSA
            0x0004 => {
                r.push((s.region == region::USA) as u32);
            }
            // GetSystemModel
            0x0005 => {
                r.push(s.model as u32);
            }
            // GetModelNintendo2DS: 1 = not a 2DS.
            0x0006 => {
                r.push((s.model != 3) as u32);
            }
            // GetCountryCodeString / GetCountryCodeID
            0x0009 => {
                r.push(u16::from_le_bytes(*b"US") as u32);
            }
            0x000A => {
                r.push(s.country as u32);
            }
            // IsFangateSupported
            0x000B => {
                r.push(1);
            }
            // SecureInfoGetByte101
            0x0407 | 0x0817 => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_defaults_follow_the_smdh() {
        assert_eq!(Settings::for_regions(1 << 2).region, region::EUR);
        assert_eq!(
            Settings::for_regions(1).language,
            0,
            "Japan-only game: Japanese"
        );
        assert_eq!(
            Settings::for_regions(0x7FFF_FFFF).region,
            region::USA,
            "region free"
        );
        // Region-free patched releases run as their product code's region.
        assert_eq!(
            Settings::for_title(0x7FFF_FFFF, "CTR-P-AJRP").region,
            region::EUR,
            "MM3D (EUR) with a region-free SMDH"
        );
        assert_eq!(
            Settings::for_title(0x7FFF_FFFF, "CTR-P-AT3A").region,
            region::USA
        );
        assert_eq!(
            Settings::for_title(1 << 1, "CTR-P-AQEE").region,
            region::USA
        );
        assert_eq!(
            Settings::for_title(1 << 1, "CTR-P-AJRP").region,
            region::USA,
            "SMDH lockout wins over the code"
        );
        let k = Kernel::new(false, 0);
        let mut c = Cfg::default();
        assert_eq!(c.block(&k, 0x000A_0002, 1), Some(vec![1]));
        assert_eq!(c.block(&k, 0x000B_0000, 4).unwrap()[3], 49);
        assert_eq!(
            c.block(&k, 0x000A_0000, 0x1C).unwrap()[..4],
            [b'P', 0, b'l', 0]
        );
        assert!(c.block(&k, 0x0099_0000, 4).is_none());
        let t = c.block(&k, 0x0004_0000, 0x10).unwrap();
        assert_eq!(
            &t[..8],
            &[0, 4, 0, 4, 80, 0, 60, 0],
            "raw 1024 -> pixel (80, 60)"
        );
    }
}
