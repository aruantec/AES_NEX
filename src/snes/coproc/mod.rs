//! Cartridge coprocessors. The bus offers every cartridge-space access
//! (and the $2200-$5FFF I/O gaps the base system doesn't use) to the
//! chip first; `None` / `false` falls through to the plain cartridge
//! map. Chips run on their own clocks and are caught up lazily: on each
//! access the bus forwards, and at every scanline end.

use super::cart::{Cart, Chip};
use aruan_snap::{Reader, Result, Writer};
use std::collections::HashMap;

pub mod dsp;
pub mod gsu;
pub mod misc;
pub mod sa1;
pub mod sdd1;
pub mod spc7110;

/// Memory the cartridge owns, lent to the chip on each call.
pub struct CartMem<'a> {
    pub rom: &'a [u8],
    pub sram: &'a mut [u8],
}

pub trait Coprocessor: Send {
    /// S-CPU read of `addr` (24-bit). `None` = not the chip's.
    fn read(&mut self, addr: u32, mem: &mut CartMem) -> Option<u8>;
    /// S-CPU write; `true` when the chip took it.
    fn write(&mut self, addr: u32, v: u8, mem: &mut CartMem) -> bool;
    /// Run the chip up to S-CPU master clock `master`.
    fn catch_up(&mut self, master: u64, mem: &mut CartMem);
    /// The chip's /IRQ to the S-CPU.
    fn irq(&self) -> bool {
        false
    }
    /// A general DMA is starting on these channels (S-DD1 watches it).
    fn dma_start(&mut self, _channels: u8) {}
    /// A DMA read from cartridge space on channel `ch`: the chip may
    /// supply the byte instead (S-DD1 decompression).
    fn dma_read(&mut self, _ch: usize, _addr: u32, _mem: &mut CartMem) -> Option<u8> {
        None
    }
    fn reset(&mut self) {}
    /// Battery-backed memory the chip keeps itself (beyond cart SRAM).
    fn battery(&self) -> Option<Vec<u8>> {
        None
    }
    fn set_battery(&mut self, _data: &[u8]) {}
    fn save(&self, w: &mut Writer);
    fn load(&mut self, r: &mut Reader) -> Result<()>;
    fn describe(&self) -> String;
}

/// Firmware images for chips with internal program/data ROMs, by file
/// name (e.g. "dsp1b.rom", "cx4.rom", "st010.rom") — supplied by the
/// host from the user's files, or found appended to the cartridge image.
pub type Firmware = HashMap<String, Vec<u8>>;

/// Build the chip for a cartridge. `Err` names what is missing (an
/// unsupported chip, or its firmware).
pub fn create(cart: &Cart, fw: &Firmware) -> std::result::Result<Option<Box<dyn Coprocessor>>, String> {
    Ok(match cart.chip {
        Chip::None => None,
        Chip::SuperFx => Some(gsu::create(cart)?),
        Chip::Sa1 => Some(sa1::create(cart)?),
        Chip::Sdd1 => Some(sdd1::create(cart)?),
        Chip::Dsp | Chip::St01x => Some(dsp::create(cart, fw)?),
        Chip::Spc7110 => Some(spc7110::create(cart)?),
        Chip::Cx4 | Chip::Obc1 | Chip::Srtc | Chip::Other(_) => Some(misc::create(cart, fw)?),
    })
}
