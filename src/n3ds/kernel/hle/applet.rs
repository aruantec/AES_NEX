//! Library applets in HLE: the software keyboard (swkbd, AppID 0x401),
//! the Mii selector (appletEd, 0x402) and the error display (0x406).
//! No applet code runs: when the application starts one, the applet
//! "closes" at once with an answer built here, which APT hands back as
//! the applet's parameter (3dbrew "NS and APT Services", "Mii Selector").
//!
//! The software keyboard's parameter block is not described on 3dbrew;
//! its layout comes from the published libctru API reference
//! (`SwkbdState`, 0x400 bytes, ARM EABI alignment). Offsets used here:
//! 0x04 button count - 1, 0x08 accepted input, 0x20 max text length
//! (UTF-16 units), 0x120 initial text offset, 0x130 shared memory size,
//! 0x138 result, 0x13C status offset, 0x140 learning offset, 0x144 text
//! offset, 0x148 text length. Offsets are into the shared memory block
//! the application passes with StartLibraryApplet; -1 = none.

/// AppIDs of the library applets (3dbrew "NS and APT Services", AppIDs).
pub const APPID_SWKBD: u32 = 0x401;
pub const APPID_MII_SELECTOR: u32 = 0x402;
pub const APPID_ERROR: u32 = 0x406;

/// Text the keyboard returns when the front end set none and the
/// application gave no initial text.
pub const DEFAULT_TEXT: &str = "Player";

/// Size of the software keyboard's parameter block.
pub const SWKBD_CONFIG_SIZE: usize = 0x400;

mod swkbd {
    pub const NUM_BUTTONS_M1: usize = 0x04;
    pub const VALID_INPUT: usize = 0x08;
    pub const MAX_TEXT_LEN: usize = 0x20;
    pub const INITIAL_TEXT_OFFSET: usize = 0x120;
    pub const SHARED_MEMORY_SIZE: usize = 0x130;
    pub const INITIAL_STATUS_OFFSET: usize = 0x128;
    pub const INITIAL_LEARNING_OFFSET: usize = 0x12C;
    pub const RESULT: usize = 0x138;
    pub const STATUS_OFFSET: usize = 0x13C;
    pub const LEARNING_OFFSET: usize = 0x140;
    pub const TEXT_OFFSET: usize = 0x144;
    pub const TEXT_LENGTH: usize = 0x148;
    /// Accepted input "fixed length" (the text must be max_text_len long).
    pub const FIXED_LEN: u32 = 4;
    /// Results for the rightmost (confirm) button of 1/2/3-button dialogs.
    pub const CONFIRM: [u32; 3] = [0, 2, 5];
}

/// Error display parameter block (libctru `errorConf`): return code at
/// 0xF0C; 1 = success (the user acknowledged the message).
const ERROR_RETURN_CODE: usize = 0xF0C;
const ERROR_SUCCESS: u32 = 1;

fn rd32(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4)
        .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd16(b: &[u8], o: usize) -> u16 {
    b.get(o..o + 2)
        .map_or(0, |s| u16::from_le_bytes([s[0], s[1]]))
}

fn wr32(b: &mut [u8], o: usize, v: u32) {
    if let Some(s) = b.get_mut(o..o + 4) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}

fn wr16(b: &mut [u8], o: usize, v: u16) {
    if let Some(s) = b.get_mut(o..o + 2) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}

/// Access to the shared memory block the application passed (offsets
/// within the block).
pub trait SharedBlock {
    fn size(&self) -> u32;
    fn read16(&self, off: u32) -> u16;
    fn write16(&mut self, off: u32, v: u16);
}

/// What a finished applet hands back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    /// Parameter data for the application.
    pub data: Vec<u8>,
    /// Text written (swkbd), for the trace.
    pub text: Option<String>,
}

/// The keyboard: writes the text into the shared block and answers with
/// the parameter block, result = the confirm ("OK") button.
/// `text` = the front end's text; None = the application's initial text,
/// else [`DEFAULT_TEXT`].
pub fn software_keyboard(
    config: &[u8],
    shm: Option<&mut dyn SharedBlock>,
    text: Option<&str>,
) -> Answer {
    let mut out = config.to_vec();
    if out.len() < SWKBD_CONFIG_SIZE {
        out.resize(SWKBD_CONFIG_SIZE, 0);
    }
    let buttons_m1 = rd32(&out, swkbd::NUM_BUTTONS_M1).min(2) as usize;
    let max_len = match rd16(&out, swkbd::MAX_TEXT_LEN) {
        0 => usize::MAX,
        n => n as usize,
    };
    let fixed = rd32(&out, swkbd::VALID_INPUT) == swkbd::FIXED_LEN;
    wr32(&mut out, swkbd::RESULT, swkbd::CONFIRM[buttons_m1]);
    // Status / learning data: hand back what the application gave.
    let st = rd32(&out, swkbd::INITIAL_STATUS_OFFSET);
    let le = rd32(&out, swkbd::INITIAL_LEARNING_OFFSET);
    wr32(&mut out, swkbd::STATUS_OFFSET, st);
    wr32(&mut out, swkbd::LEARNING_OFFSET, le);
    let Some(shm) = shm else {
        wr32(&mut out, swkbd::TEXT_OFFSET, u32::MAX);
        wr16(&mut out, swkbd::TEXT_LENGTH, 0);
        return Answer {
            data: out,
            text: None,
        };
    };
    let block = shm.size().min(match rd32(&out, swkbd::SHARED_MEMORY_SIZE) {
        0 => u32::MAX,
        n => n,
    });
    let initial = || -> String {
        let off = rd32(&out, swkbd::INITIAL_TEXT_OFFSET);
        if off == u32::MAX || off >= block {
            return String::new();
        }
        let units: Vec<u16> = (0..)
            .map(|i: u32| off + i * 2)
            .take_while(|&o| o + 1 < block)
            .map(|o| shm.read16(o))
            .take_while(|&c| c != 0)
            .take(max_len.min(0x1000))
            .collect();
        String::from_utf16_lossy(&units)
    };
    let chosen = match text {
        Some(t) => t.to_string(),
        None => {
            let t = initial();
            if t.trim().is_empty() {
                DEFAULT_TEXT.to_string()
            } else {
                t
            }
        }
    };
    let mut units: Vec<u16> = chosen.encode_utf16().collect();
    // Room in the block for the text and its terminator.
    let room = (block / 2).saturating_sub(1) as usize;
    units.truncate(max_len.min(room));
    if fixed && max_len != usize::MAX {
        // A fixed-length field must be filled: pad with spaces.
        while units.len() < max_len.min(room) {
            units.push(b' ' as u16);
        }
    }
    let off = 0u32;
    for (i, &u) in units.iter().enumerate() {
        shm.write16(off + i as u32 * 2, u);
    }
    shm.write16(off + units.len() as u32 * 2, 0);
    wr32(&mut out, swkbd::TEXT_OFFSET, off);
    wr16(&mut out, swkbd::TEXT_LENGTH, units.len() as u16);
    Answer {
        data: out,
        text: Some(String::from_utf16_lossy(&units)),
    }
}

/// Mii selector (3dbrew "Mii Selector"): the 0x84-byte return block.
/// With the cancel button enabled the selection is cancelled; otherwise
/// the first guest Mii is picked (zeroed Mii data, CRC-16/XMODEM over
/// the 0x5E bytes before it, big-endian — 3dbrew "Mii", Checksum).
pub fn mii_selector(config: &[u8]) -> Answer {
    let mut out = vec![0u8; config.len().max(0x84)];
    out[..config.len()].copy_from_slice(config);
    out[..0x84].fill(0);
    let cancel = config.first().copied().unwrap_or(0) != 0;
    if cancel {
        wr32(&mut out, 0, 1);
        wr32(&mut out, 8, u32::MAX);
    } else {
        wr32(&mut out, 0, 0);
        wr32(&mut out, 4, 1);
        wr32(&mut out, 8, 0);
        let crc = crc16_xmodem(&out[0x0C..0x6A]);
        out[0x6A..0x6C].copy_from_slice(&crc.to_be_bytes());
    }
    Answer {
        data: out,
        text: None,
    }
}

/// Error display: the message is acknowledged ("OK").
pub fn error_display(config: &[u8]) -> Answer {
    let mut out = config.to_vec();
    if out.len() >= ERROR_RETURN_CODE + 4 {
        wr32(&mut out, ERROR_RETURN_CODE, ERROR_SUCCESS);
    }
    Answer {
        data: out,
        text: None,
    }
}

/// CRC-16/XMODEM (poly 0x1021, init 0), as 3dbrew "Mii" gives it.
pub fn crc16_xmodem(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Block(Vec<u8>);
    impl SharedBlock for Block {
        fn size(&self) -> u32 {
            self.0.len() as u32
        }
        fn read16(&self, off: u32) -> u16 {
            rd16(&self.0, off as usize)
        }
        fn write16(&mut self, off: u32, v: u16) {
            wr16(&mut self.0, off as usize, v)
        }
    }

    fn config(buttons: u32, max_len: u16, initial_off: u32) -> Vec<u8> {
        let mut c = vec![0u8; SWKBD_CONFIG_SIZE];
        wr32(&mut c, swkbd::NUM_BUTTONS_M1, buttons - 1);
        wr16(&mut c, swkbd::MAX_TEXT_LEN, max_len);
        wr32(&mut c, swkbd::INITIAL_TEXT_OFFSET, initial_off);
        wr32(&mut c, swkbd::SHARED_MEMORY_SIZE, 0x1000);
        wr32(&mut c, swkbd::INITIAL_STATUS_OFFSET, u32::MAX);
        wr32(&mut c, swkbd::INITIAL_LEARNING_OFFSET, u32::MAX);
        c
    }

    fn text_at(b: &Block, off: u32, len: u16) -> String {
        let u: Vec<u16> = (0..len as u32).map(|i| b.read16(off + i * 2)).collect();
        String::from_utf16_lossy(&u)
    }

    #[test]
    fn keyboard_writes_the_front_end_text_and_presses_ok() {
        let mut shm = Block(vec![0xAA; 0x1000]);
        let a = software_keyboard(&config(2, 8, u32::MAX), Some(&mut shm), Some("Zelda"));
        assert_eq!(rd32(&a.data, swkbd::RESULT), 2, "right button of two");
        let off = rd32(&a.data, swkbd::TEXT_OFFSET);
        let len = rd16(&a.data, swkbd::TEXT_LENGTH);
        assert_eq!(len, 5);
        assert_eq!(text_at(&shm, off, len), "Zelda");
        assert_eq!(shm.read16(off + 10), 0, "terminated");
        // Truncated to max_text_len, one/three-button confirm codes.
        let a = software_keyboard(&config(3, 3, u32::MAX), Some(&mut shm), Some("Zelda"));
        assert_eq!(rd32(&a.data, swkbd::RESULT), 5);
        assert_eq!(rd16(&a.data, swkbd::TEXT_LENGTH), 3);
        let a = software_keyboard(&config(1, 8, u32::MAX), Some(&mut shm), Some("x"));
        assert_eq!(rd32(&a.data, swkbd::RESULT), 0);
    }

    #[test]
    fn keyboard_defaults_to_the_initial_text_then_player() {
        let mut shm = Block(vec![0; 0x1000]);
        for (i, c) in "Hero".encode_utf16().enumerate() {
            shm.write16(0x200 + i as u32 * 2, c);
        }
        let a = software_keyboard(&config(2, 10, 0x200), Some(&mut shm), None);
        let len = rd16(&a.data, swkbd::TEXT_LENGTH);
        assert_eq!(
            text_at(&shm, rd32(&a.data, swkbd::TEXT_OFFSET), len),
            "Hero"
        );
        let mut shm = Block(vec![0; 0x1000]);
        let a = software_keyboard(&config(2, 10, u32::MAX), Some(&mut shm), None);
        assert_eq!(a.text.as_deref(), Some(DEFAULT_TEXT));
    }

    #[test]
    fn mii_selector_cancels_when_allowed_else_picks_a_guest() {
        let mut c = vec![0u8; 0x104];
        c[0] = 1;
        let a = mii_selector(&c);
        assert_eq!(rd32(&a.data, 0), 1, "cancelled");
        c[0] = 0;
        let a = mii_selector(&c);
        assert_eq!(
            (rd32(&a.data, 0), rd32(&a.data, 4), rd32(&a.data, 8)),
            (0, 1, 0)
        );
        assert_eq!(crc16_xmodem(b"123456789"), 0x31C3);
    }

    #[test]
    fn error_display_is_acknowledged() {
        let a = error_display(&vec![0u8; 0xF14]);
        assert_eq!(rd32(&a.data, ERROR_RETURN_CODE), ERROR_SUCCESS);
    }
}
