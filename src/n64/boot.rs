//! Power-on / reset boot without the PIF's ROM.
//!
//! The PIF's IPL1 and IPL2 are documented to: set the CPU's Status and
//! Config, take the boot info (console type, CIC seed) the PIF gathered
//! from the CIC, configure PI domain 1 from cartridge header word 0,
//! copy the cartridge's IPL3 (ROM 0x40..0x1000) into SP DMEM and jump to
//! it with the boot info in s3..s7 and the stack at the top of IMEM.
//! `hle_ipl2` does the copying and register setup on the system side;
//! `stub` is our own short program at the reset vector that loads the
//! CPU registers and jumps.

use super::bus::Bus;
use super::cart::{Cic, Tv};

/// MIPS encodings for the few instructions the stub needs.
fn lui(rt: u32, imm: u32) -> u32 {
    (0x0F << 26) | (rt << 16) | (imm & 0xFFFF)
}
fn ori(rt: u32, rs: u32, imm: u32) -> u32 {
    (0x0D << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
fn mtc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (0x04 << 21) | (rt << 16) | (rd << 11)
}
fn jr(rs: u32) -> u32 {
    (rs << 21) | 0x08
}

/// Load a 32-bit constant (sign-extended, like the hardware's lui).
fn li(code: &mut Vec<u32>, rt: u32, v: u32) {
    code.push(lui(rt, v >> 16));
    code.push(ori(rt, rt, v & 0xFFFF));
}

const T0: u32 = 8;
const T3: u32 = 11;
const S3: u32 = 19;
const S4: u32 = 20;
const S5: u32 = 21;
const S6: u32 = 22;
const S7: u32 = 23;
const SP: u32 = 29;
const RA: u32 = 31;

/// Where IPL2 enters the IPL3: DMEM + 0x40, past the header.
pub const IPL3_ENTRY: u32 = 0xA400_0040;

/// The reset-vector program: CPU state at IPL3 entry, then the jump.
pub fn stub(tv: Tv, cic: Cic, nmi: bool) -> Vec<u32> {
    let mut c = Vec::new();
    // Status as a 6102-booted console reads it in the game (krom's
    // exception tests check it): CU1, FR, SR, KX/SX/UX. Config:
    // big-endian, the kseg0 cache mode and EP as the boot ROM leaves them.
    li(&mut c, T0, 0x2410_00E0);
    c.push(mtc0(T0, 12));
    li(&mut c, T0, 0x0006_E463);
    c.push(mtc0(T0, 16));
    // Boot info: ROM type (cartridge), console type, reset type, the
    // CIC's IPL3 seed, PIF version.
    li(&mut c, S3, 0);
    li(&mut c, S4, tv as u32);
    li(&mut c, S5, nmi as u32);
    li(&mut c, S6, cic.seed() as u32);
    li(&mut c, S7, 0);
    li(&mut c, SP, 0xA400_1FF0);
    li(&mut c, T3, IPL3_ENTRY);
    li(&mut c, RA, 0xA400_1550);
    c.push(jr(T3));
    c.push(0);
    c
}

/// IPL2's work on the system side: IPL3 into DMEM, PI domain 1 timing,
/// the CPU program at the reset vector.
pub fn hle_ipl2(b: &mut Bus, nmi: bool) {
    b.rdp.sync();
    let rom = &b.cart.rom;
    b.rsp.dmem[0x40..0x1000].copy_from_slice(&rom[0x40..0x1000]);
    let w = b.cart.pi_config;
    b.pi_dom[0] = [
        w & 0xFF,
        (w >> 8) & 0xFF,
        (w >> 16) & 0x0F,
        (w >> 20) & 0x03,
    ];
    b.pif_rom = stub(b.cart.tv, b.cart.cic, nmi);
    b.boot_rsp_hle = b.cart.cic == Cic::Nus6105;
}

/// Where the 6105 boot leaves its copy of the IPL3 in RDRAM.
pub const CIC6105_COPY: usize = 0x002F_DA70;

/// The second word the 6105 boot's RSP program leaves in RDRAM, and its
/// value. It comes from the boot program in IMEM, which we don't have;
/// the games' own checks give it: Banjo-Tooie compares it against
/// 0xAD090010 and sets its anti-piracy flag on a mismatch (its intro
/// then never leaves the Spiral Mountain river shot), Ocarina of Time
/// and Majora's Mask save it for a later check.
pub const CIC6105_MARK: (usize, u32) = (0x002F_B1F4, 0xAD09_0010);

/// The 6105 IPL3 builds a short RSP program by XORing its own data with
/// what IPL2 left in IMEM (the PIF's code, which we never have), starts
/// the RSP on it and goes on booting. Games check the program's result
/// later: Donkey Kong 64 locks up unless RDRAM 0x2FE1C0 holds the IPL3
/// word at ROM 0x750, i.e. the IPL3 image (DMEM) sits at 0x2FDA70, and
/// Banjo-Tooie / the Zelda games also read `CIC6105_MARK`. Those writes
/// are what we do in place of the program; the RSP stays halted.
pub fn cic6105_rsp_task(b: &mut Bus) {
    b.rdp.sync();
    let d = *b.rsp.dmem;
    b.rdram.mem[CIC6105_COPY..CIC6105_COPY + 0x1000].copy_from_slice(&d);
    b.rdram.dma_wrote(CIC6105_COPY as u32, 0x1000);
    let (at, word) = CIC6105_MARK;
    b.rdram.mem[at..at + 4].copy_from_slice(&word.to_be_bytes());
    b.rdram.dma_wrote(at as u32, 4);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_encodings() {
        assert_eq!(lui(8, 0x3400), 0x3C08_3400);
        assert_eq!(ori(8, 8, 0xE463), 0x3508_E463);
        assert_eq!(mtc0(8, 12), 0x4088_6000);
        assert_eq!(jr(11), 0x0160_0008);
        let s = stub(Tv::Ntsc, Cic::Nus6105, false);
        assert!(s.contains(&ori(S6, S6, 0x91)));
    }

    /// Donkey Kong 64 spins forever at boot unless the 6105 boot's RSP
    /// task left the IPL3 word from ROM 0x750 at RDRAM 0x2FE1C0.
    #[test]
    fn cic6105_boot_task_copies_the_ipl3() {
        use crate::n64::cart::Cart;
        use crate::n64::save::{SaveMem, SaveType};
        let mut img = crate::n64::cart::test_image(0x101000);
        img[0x750..0x754].copy_from_slice(&0xAD17_0014u32.to_be_bytes());
        let mut cart = Cart::parse(img, "t").unwrap();
        cart.cic = Cic::Nus6105;
        let mut b = Bus::new(cart, SaveMem::new(SaveType::None));
        hle_ipl2(&mut b, false);
        // The IPL3 starts the RSP (SP_STATUS: clear halt).
        b.write_word(0x0404_0010, 0x0000_00AD, !0);
        let w = u32::from_be_bytes(b.rdram.mem[0x2F_E1C0..0x2F_E1C4].try_into().unwrap());
        assert_eq!(w, 0xAD17_0014);
        // Banjo-Tooie's anti-piracy check reads this one too.
        let w = u32::from_be_bytes(b.rdram.mem[0x2F_B1F4..0x2F_B1F8].try_into().unwrap());
        assert_eq!(w, 0xAD09_0010);
        // Only the boot's first start is replaced.
        assert!(!b.boot_rsp_hle);
    }
}
