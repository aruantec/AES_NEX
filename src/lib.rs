//! AruanNEX — Nintendo console emulator cores. Each console is its own
//! module; the NES (Famicom) is the first.

pub mod gba;
#[cfg(feature = "host-gpu")]
pub mod hostgpu;
pub mod n3ds;
pub mod n64;
pub mod nes;
pub mod snes;

#[cfg(feature = "host-gpu")]
pub mod present;
