//! SMDH: the icon file of a title (ExeFS `icon`, the CIA meta block or a
//! 3DSX extended header). Titles in 16 language slots, age ratings,
//! region lockout, flags and two RGB565 icons.

use super::source::{u16le, u32le, u64le, utf16le};

pub const SMDH_SIZE: usize = 0x36C0;

/// Language slots in file order (the last four are unused).
pub const LANGUAGES: [&str; 16] = [
    "Japanese",
    "English",
    "French",
    "German",
    "Italian",
    "Spanish",
    "Simplified Chinese",
    "Korean",
    "Dutch",
    "Portuguese",
    "Russian",
    "Traditional Chinese",
    "(unused 12)",
    "(unused 13)",
    "(unused 14)",
    "(unused 15)",
];

pub const LANG_JAPANESE: usize = 0;
pub const LANG_ENGLISH: usize = 1;

/// Rating boards by slot in the 16-byte rating array.
pub const RATING_BOARDS: [&str; 16] = [
    "CERO",
    "ESRB",
    "",
    "USK",
    "PEGI GEN",
    "",
    "PEGI PRT",
    "PEGI BBFC",
    "COB",
    "GRB",
    "CGSRR",
    "",
    "",
    "",
    "",
    "",
];

/// Region lockout bits.
pub mod region {
    pub const JAPAN: u32 = 1 << 0;
    pub const NORTH_AMERICA: u32 = 1 << 1;
    pub const EUROPE: u32 = 1 << 2;
    pub const AUSTRALIA: u32 = 1 << 3;
    pub const CHINA: u32 = 1 << 4;
    pub const KOREA: u32 = 1 << 5;
    pub const TAIWAN: u32 = 1 << 6;
    pub const REGION_FREE: u32 = 0x7FFF_FFFF;
}

/// Flag bits.
pub mod flag {
    pub const VISIBLE: u32 = 0x0001;
    pub const AUTO_BOOT: u32 = 0x0002;
    pub const ALLOW_3D: u32 = 0x0004;
    pub const REQUIRE_EULA: u32 = 0x0008;
    pub const AUTOSAVE_ON_EXIT: u32 = 0x0010;
    pub const EXTENDED_BANNER: u32 = 0x0020;
    pub const RATING_REQUIRED: u32 = 0x0040;
    pub const USES_SAVE_DATA: u32 = 0x0080;
    pub const RECORD_USAGE: u32 = 0x0100;
    pub const NO_SAVE_BACKUPS: u32 = 0x0400;
    pub const NEW_3DS_ONLY: u32 = 0x1000;
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AppTitle {
    pub short: String,
    pub long: String,
    pub publisher: String,
}

/// One rating byte: bit 7 = the board's rating applies, bit 6 = pending,
/// bit 5 = no age restriction, bits 0..4 = minimum age.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rating(pub u8);

impl Rating {
    pub fn active(self) -> bool {
        self.0 & 0x80 != 0
    }
    pub fn pending(self) -> bool {
        self.0 & 0x40 != 0
    }
    pub fn all_ages(self) -> bool {
        self.0 & 0x20 != 0
    }
    pub fn age(self) -> u8 {
        self.0 & 0x1F
    }
}

#[derive(Clone, Debug)]
pub struct Smdh {
    pub version: u16,
    pub titles: [AppTitle; 16],
    pub ratings: [Rating; 16],
    pub region_lockout: u32,
    pub matchmaker_id: u32,
    pub matchmaker_bit_id: u64,
    pub flags: u32,
    pub eula_version: (u8, u8),
    pub default_frame: f32,
    pub streetpass_id: u32,
    /// Raw RGB565 icons, tiled as stored.
    pub small_icon_raw: Vec<u8>,
    pub large_icon_raw: Vec<u8>,
}

impl Smdh {
    pub fn parse(b: &[u8]) -> Result<Smdh, String> {
        if b.len() < SMDH_SIZE || &b[0..4] != b"SMDH" {
            return Err("not an SMDH".into());
        }
        let titles = std::array::from_fn(|i| {
            let t = &b[0x08 + i * 0x200..0x08 + (i + 1) * 0x200];
            AppTitle {
                short: utf16le(&t[0..0x80]),
                long: utf16le(&t[0x80..0x180]),
                publisher: utf16le(&t[0x180..0x200]),
            }
        });
        let s = &b[0x2008..0x2038];
        Ok(Smdh {
            version: u16le(b, 4),
            titles,
            ratings: std::array::from_fn(|i| Rating(s[i])),
            region_lockout: u32le(s, 0x10),
            matchmaker_id: u32le(s, 0x14),
            matchmaker_bit_id: u64le(s, 0x18),
            flags: u32le(s, 0x20),
            eula_version: (s[0x25], s[0x24]),
            default_frame: f32::from_bits(u32le(s, 0x28)),
            streetpass_id: u32le(s, 0x2C),
            small_icon_raw: b[0x2040..0x24C0].to_vec(),
            large_icon_raw: b[0x24C0..0x36C0].to_vec(),
        })
    }

    /// The title in `lang`, falling back to English, then to the first
    /// non-empty slot.
    pub fn title(&self, lang: usize) -> &AppTitle {
        let ok = |t: &AppTitle| !t.short.is_empty() || !t.long.is_empty();
        if let Some(t) = self.titles.get(lang).filter(|t| ok(t)) {
            return t;
        }
        if ok(&self.titles[LANG_ENGLISH]) {
            return &self.titles[LANG_ENGLISH];
        }
        self.titles
            .iter()
            .find(|t| ok(t))
            .unwrap_or(&self.titles[LANG_ENGLISH])
    }

    pub fn region_free(&self) -> bool {
        self.region_lockout == region::REGION_FREE
    }

    /// The 48x48 icon as RGBA8 (row-major, 48*48*4 bytes).
    pub fn large_icon_rgba(&self) -> Vec<u8> {
        decode_icon(&self.large_icon_raw, 48)
    }

    /// The 24x24 icon as RGBA8.
    pub fn small_icon_rgba(&self) -> Vec<u8> {
        decode_icon(&self.small_icon_raw, 24)
    }
}

/// Position inside an 8x8 tile of the `i`-th stored pixel: the index
/// interleaves the coordinate bits, x in the even bits and y in the odd.
pub fn tile_xy(i: usize) -> (usize, usize) {
    let x = (i & 1) | (i >> 1 & 2) | (i >> 2 & 4);
    let y = (i >> 1 & 1) | (i >> 2 & 2) | (i >> 3 & 4);
    (x, y)
}

/// Decode a square RGB565 image stored in 8x8 tiles (tiles row-major,
/// pixels inside a tile in Z-order) into RGBA8.
pub fn decode_icon(raw: &[u8], side: usize) -> Vec<u8> {
    let mut out = vec![0u8; side * side * 4];
    let tiles_x = side / 8;
    for (n, px) in raw.chunks_exact(2).take(side * side).enumerate() {
        let tile = n / 64;
        let (x, y) = tile_xy(n % 64);
        let x = (tile % tiles_x) * 8 + x;
        let y = (tile / tiles_x) * 8 + y;
        let c = u16::from_le_bytes([px[0], px[1]]);
        let r = (c >> 11 & 0x1F) as u8;
        let g = (c >> 5 & 0x3F) as u8;
        let b = (c & 0x1F) as u8;
        let o = (y * side + x) * 4;
        out[o] = r << 3 | r >> 2;
        out[o + 1] = g << 2 | g >> 4;
        out[o + 2] = b << 3 | b >> 2;
        out[o + 3] = 0xFF;
    }
    out
}

#[cfg(test)]
pub(crate) fn build_for_tests(
    short: &str,
    long: &str,
    publisher: &str,
    large: &dyn Fn(usize, usize) -> u16,
) -> Vec<u8> {
    let mut b = vec![0u8; SMDH_SIZE];
    b[0..4].copy_from_slice(b"SMDH");
    let put = |b: &mut Vec<u8>, at: usize, s: &str| {
        for (k, u) in s.encode_utf16().enumerate() {
            b[at + k * 2..at + k * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
    };
    let base = 0x08 + LANG_ENGLISH * 0x200;
    put(&mut b, base, short);
    put(&mut b, base + 0x80, long);
    put(&mut b, base + 0x180, publisher);
    for n in 0..48 * 48 {
        let tile = n / 64;
        let (x, y) = tile_xy(n % 64);
        let c = large((tile % 6) * 8 + x, (tile / 6) * 8 + y);
        b[0x24C0 + n * 2..0x24C0 + n * 2 + 2].copy_from_slice(&c.to_le_bytes());
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_order_inside_a_tile() {
        assert_eq!(tile_xy(0), (0, 0));
        assert_eq!(tile_xy(1), (1, 0));
        assert_eq!(tile_xy(2), (0, 1));
        assert_eq!(tile_xy(3), (1, 1));
        assert_eq!(tile_xy(4), (2, 0));
        assert_eq!(tile_xy(8), (0, 2));
        assert_eq!(tile_xy(63), (7, 7));
        let mut seen = [false; 64];
        for i in 0..64 {
            let (x, y) = tile_xy(i);
            assert!(!seen[y * 8 + x]);
            seen[y * 8 + x] = true;
        }
    }

    #[test]
    fn icon_decodes_to_rgba_in_place() {
        // Pixel colour encodes its own position: red = x (0..47 -> 5 bits
        // via x*31/47), blue = y, green = 63 on tile borders.
        let colour = |x: usize, y: usize| -> u16 {
            let r = (x * 31 / 47) as u16;
            let b = (y * 31 / 47) as u16;
            let g = if x % 8 == 0 || y % 8 == 0 { 63 } else { 0 };
            r << 11 | g << 5 | b
        };
        let raw = build_for_tests("Short", "A long title", "Maker", &colour);
        let s = Smdh::parse(&raw).unwrap();
        let rgba = s.large_icon_rgba();
        assert_eq!(rgba.len(), 48 * 48 * 4);
        for y in 0..48 {
            for x in 0..48 {
                let o = (y * 48 + x) * 4;
                let r5 = (x * 31 / 47) as u8;
                let b5 = (y * 31 / 47) as u8;
                assert_eq!(rgba[o], r5 << 3 | r5 >> 2, "r at {x},{y}");
                assert_eq!(rgba[o + 1], if x % 8 == 0 || y % 8 == 0 { 255 } else { 0 });
                assert_eq!(rgba[o + 2], b5 << 3 | b5 >> 2);
                assert_eq!(rgba[o + 3], 255);
            }
        }
        // the stored second pixel is (1, 0), the third (0, 1)
        assert_eq!(u16le(&raw, 0x24C0 + 2), colour(1, 0));
        assert_eq!(u16le(&raw, 0x24C0 + 4), colour(0, 1));
        // the second tile starts at x = 8
        assert_eq!(u16le(&raw, 0x24C0 + 128), colour(8, 0));
    }

    #[test]
    fn fields() {
        let mut raw = build_for_tests("Short", "A long title", "Maker", &|_, _| 0);
        raw[0x2008 + 1] = 0x80 | 13; // ESRB active, 13+
        raw[0x2008..][0x10..0x14].copy_from_slice(&region::NORTH_AMERICA.to_le_bytes());
        raw[0x2008..][0x20..0x24].copy_from_slice(&(flag::VISIBLE | flag::ALLOW_3D).to_le_bytes());
        raw[0x2008 + 0x24] = 3;
        raw[0x2008 + 0x25] = 1;
        let s = Smdh::parse(&raw).unwrap();
        assert_eq!(s.title(LANG_ENGLISH).short, "Short");
        assert_eq!(s.title(LANG_ENGLISH).long, "A long title");
        assert_eq!(s.title(LANG_ENGLISH).publisher, "Maker");
        // Japanese slot is empty -> English fallback
        assert_eq!(s.title(LANG_JAPANESE).short, "Short");
        assert!(s.ratings[1].active());
        assert_eq!(s.ratings[1].age(), 13);
        assert!(!s.ratings[0].active());
        assert_eq!(s.region_lockout, region::NORTH_AMERICA);
        assert!(!s.region_free());
        assert_eq!(s.flags, flag::VISIBLE | flag::ALLOW_3D);
        assert_eq!(s.eula_version, (1, 3));
        assert!(Smdh::parse(&raw[..100]).is_err());
    }
}
