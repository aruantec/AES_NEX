//! Small cartridge chips: Capcom Cx4 (HG51B169), OBC1 and S-RTC.

mod cx4;
mod obc1;
mod srtc;

use super::Coprocessor;
use crate::snes::cart::{Cart, Chip};

pub fn create(cart: &Cart, fw: &super::Firmware) -> Result<Box<dyn Coprocessor>, String> {
    match cart.chip {
        Chip::Cx4 => Ok(Box::new(cx4::Cx4::new(cart, fw)?)),
        Chip::Obc1 => Ok(Box::new(obc1::Obc1::new())),
        Chip::Srtc => Ok(Box::new(srtc::Srtc::new())),
        Chip::Other(id) => Err(format!(
            "unsupported cartridge coprocessor (chip id {id:02X}h)"
        )),
        other => Err(format!("unsupported cartridge coprocessor {other:?}")),
    }
}
