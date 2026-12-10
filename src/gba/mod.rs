//! Game Boy Advance: ARM7TDMI (`aruan_arm7`), the system bus (`bus`),
//! picture (`ppu`) and sound (`apu`) units, Game Pak with backup memory
//! and RTC, and our own BIOS (`bios`) — no Nintendo BIOS needed.

pub mod apu;
pub mod bios;
pub mod bus;
pub mod cart;
pub mod ppu;
pub mod rtc;
pub mod save;

use std::path::Path;

use aruan_arm7::Arm7;
use aruan_snap::{Reader, Writer};

pub use apu::AUDIO_HZ;
use bus::{Bus, LINE_CYCLES, LINES};
use cart::Cart;
pub use ppu::{HEIGHT, WIDTH};

/// Buttons, bit positions as in KEYINPUT (set = pressed).
pub mod button {
    pub const A: u16 = 1 << 0;
    pub const B: u16 = 1 << 1;
    pub const SELECT: u16 = 1 << 2;
    pub const START: u16 = 1 << 3;
    pub const RIGHT: u16 = 1 << 4;
    pub const LEFT: u16 = 1 << 5;
    pub const UP: u16 = 1 << 6;
    pub const DOWN: u16 = 1 << 7;
    pub const R: u16 = 1 << 8;
    pub const L: u16 = 1 << 9;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Inputs {
    /// `button::*` bits held.
    pub keys: u16,
}

/// Frames per second: 2^24 Hz / 280896 cycles.
pub const REFRESH_HZ: f64 = 16_777_216.0 / (LINE_CYCLES * LINES) as f64;

const STATE_MAGIC: &[u8; 8] = b"AXGBAS01";

pub struct Gba {
    pub cpu: Arm7,
    pub bus: Bus,
    frames: u64,
}

impl Gba {
    /// A ROM image (.gba) or a zip holding one.
    pub fn load(path: &Path) -> Result<Gba, String> {
        Ok(Gba::new(Cart::load(path)?))
    }

    pub fn new(cart: Cart) -> Gba {
        let mut g = Gba {
            cpu: Arm7::new(),
            bus: Bus::new(cart),
            frames: 0,
        };
        g.cpu.skip_bios(0x0800_0000);
        g
    }

    /// Power cycle (backup memory and RTC offset kept).
    pub fn reset(&mut self) {
        let rom = std::mem::take(&mut self.bus.cart.rom);
        let mut cart = Cart::new(rom).expect("the loaded ROM stays valid");
        cart.backup = std::mem::replace(&mut self.bus.cart.backup, save::Backup::new(save::Kind::None));
        if let (Some(new), Some(old)) = (cart.rtc.as_mut(), self.bus.cart.rtc.as_ref()) {
            new.offset = old.offset;
        }
        *self = Gba::new(cart);
    }

    pub fn title(&self) -> &str {
        &self.bus.cart.title
    }

    pub fn refresh_rate(&self) -> f64 {
        REFRESH_HZ
    }

    pub fn set_inputs(&mut self, i: Inputs) {
        self.bus.set_keys(i.keys & 0x3FF);
    }

    /// Seconds added to the host clock for the cartridge RTC (e.g. the
    /// local time zone's offset from UTC).
    pub fn set_rtc_offset(&mut self, secs: i64) {
        if let Some(r) = self.bus.cart.rtc.as_mut() {
            r.offset = secs;
        }
    }

    /// Run until the next V-blank starts (one frame).
    pub fn run_frame(&mut self) {
        self.bus.frame_done = false;
        while !self.bus.frame_done {
            if self.bus.halted {
                self.bus.idle_until_irq();
                continue;
            }
            self.cpu.step(&mut self.bus);
            self.bus.advance();
        }
        self.frames += 1;
    }

    /// The picture, 240x160, 0x00RRGGBB.
    pub fn framebuffer(&self) -> (&[u32], usize, usize) {
        (&self.bus.ppu.frame, WIDTH, HEIGHT)
    }

    /// Interleaved stereo samples at `AUDIO_HZ` since the last call.
    pub fn take_audio(&mut self) -> Vec<i16> {
        let mut out = Vec::new();
        self.bus.apu.take_audio(&mut out);
        out
    }

    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    /// The backup memory (save file contents), None without one.
    pub fn nvram(&self) -> Option<Vec<u8>> {
        (self.bus.cart.backup.kind != save::Kind::None).then(|| self.bus.cart.backup.mem.clone())
    }

    pub fn set_nvram(&mut self, data: &[u8]) {
        if self.bus.cart.backup.kind == save::Kind::None {
            // A save file for a game without an ID string: the size tells
            // the chip.
            let kind = match data.len() {
                0x200 => save::Kind::Eeprom(Some(6)),
                0x2000 => save::Kind::Eeprom(Some(14)),
                0x8000 => save::Kind::Sram,
                0x10000 => save::Kind::Flash64,
                0x20000 => save::Kind::Flash128,
                _ => return,
            };
            self.bus.cart.backup = save::Backup::new(kind);
        }
        self.bus.cart.backup.set(data);
    }

    pub fn save_state(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.buf.extend_from_slice(STATE_MAGIC);
        w.u64(self.frames);
        self.cpu.save(&mut w);
        self.bus.save(&mut w);
        w.buf
    }

    /// Load a state; on a malformed one the machine is left as it was.
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 8 || &data[..8] != STATE_MAGIC {
            return Err("not a GBA savestate".into());
        }
        let backup = self.save_state();
        let res = self.load_inner(&data[8..]);
        if res.is_err() {
            let _ = self.load_inner(&backup[8..]);
        }
        res
    }

    fn load_inner(&mut self, data: &[u8]) -> Result<(), String> {
        let mut r = Reader::new(data);
        self.frames = r.u64()?;
        self.cpu.load(&mut r)?;
        self.bus.load(&mut r)
    }

    pub fn debug_report(&self) -> String {
        let b = &self.bus;
        let mut s = format!(
            "GBA \"{}\" {} backup {:?} rtc {}\n",
            b.cart.title,
            b.cart.code,
            b.cart.backup.kind,
            b.cart.rtc.is_some()
        );
        s += &format!(
            "CPU pc {:08X} cpsr {:08X} {} | r0-r3 {:08X} {:08X} {:08X} {:08X} sp {:08X} lr {:08X}\n",
            self.cpu.pc(),
            self.cpu.cpsr(),
            if self.cpu.thumb() { "Thumb" } else { "ARM" },
            self.cpu.reg(0),
            self.cpu.reg(1),
            self.cpu.reg(2),
            self.cpu.reg(3),
            self.cpu.reg(13),
            self.cpu.reg(14)
        );
        s += &format!(
            "IE {:04X} IF {:04X} IME {} halted {} | DISPSTAT {:04X} VCOUNT {} | WAITCNT {:04X} | frame {}\n",
            b.ie, b.iflag, b.ime, b.halted, b.dispstat, b.vcount, b.waitcnt, self.frames
        );
        for (i, d) in b.dma.iter().enumerate() {
            s += &format!("DMA{i} {:08X} -> {:08X} n {:04X} ctl {:04X}  ", d.sad, d.dad, d.cnt_l, d.cnt_h);
        }
        s += "\n";
        for (i, t) in b.timers.iter().enumerate() {
            s += &format!("TM{i} {:04X} reload {:04X} ctl {:02X}  ", t.counter, t.reload, t.ctl);
        }
        s + "\n"
    }

    /// Debug pictures: the palette (512 colours as 8x8 swatches).
    pub fn debug_views(&self) -> Vec<(&'static str, usize, usize, Vec<u32>)> {
        let pal = &self.bus.ppu.pal;
        let mut px = vec![0u32; 128 * 256];
        for i in 0..512 {
            let c = u16::from_le_bytes([pal[i * 2], pal[i * 2 + 1]]) as u32;
            let w = |v: u32| (v << 3) | (v >> 2);
            let rgb = w(c & 31) << 16 | w((c >> 5) & 31) << 8 | w((c >> 10) & 31);
            let (x0, y0) = ((i % 16) * 8, (i / 16) * 8);
            for y in 0..8 {
                for x in 0..8 {
                    px[(y0 + y) * 128 + x0 + x] = rgb;
                }
            }
        }
        vec![("palette", 128, 256, px)]
    }
}
