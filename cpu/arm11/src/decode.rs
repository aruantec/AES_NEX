//! Instruction decoding into handler kinds.
//!
//! ARM instructions are classified once per cached block. Thumb
//! instructions are translated into the equivalent ARM encoding wherever
//! one exists (same flags, same register semantics — r15 reads as the
//! Thumb PC because the interpreter keeps r15 = instruction + 4 in Thumb
//! state) and share the ARM handlers; only the Thumb-specific forms
//! (16-bit branches, the BL halves, PC-relative addressing) have kinds of
//! their own.

use crate::cache::Inst;

/// Handler kinds. 0..96 are data-processing forms:
/// `shape * 32 + s * 16 + opcode`, shape 0 = immediate, 1 = register
/// shifted by immediate, 2 = register shifted by register.
pub(crate) mod k {
    pub const B: u8 = 96;
    pub const BL: u8 = 97;
    pub const BX: u8 = 98;
    pub const BLX_REG: u8 = 99;
    pub const BLX_IMM: u8 = 100;
    pub const MRS: u8 = 101;
    pub const MSR_REG: u8 = 102;
    pub const MSR_IMM: u8 = 103;
    pub const HINT: u8 = 104;
    pub const CLZ: u8 = 105;
    pub const QADDSUB: u8 = 106;
    pub const BKPT: u8 = 107;
    pub const SMLAXY: u8 = 108;
    pub const MUL: u8 = 109;
    pub const MULL: u8 = 110;
    pub const UMAAL: u8 = 111;
    pub const SWP: u8 = 112;
    pub const LDREX: u8 = 113;
    pub const STREX: u8 = 114;
    pub const LDRH: u8 = 115;
    pub const STRH: u8 = 116;
    pub const LDRSB: u8 = 117;
    pub const LDRSH: u8 = 118;
    pub const LDRD: u8 = 119;
    pub const STRD: u8 = 120;
    pub const LDR_IMM: u8 = 121;
    pub const STR_IMM: u8 = 122;
    pub const LDRB_IMM: u8 = 123;
    pub const STRB_IMM: u8 = 124;
    pub const LDR_REG: u8 = 125;
    pub const STR_REG: u8 = 126;
    pub const LDRB_REG: u8 = 127;
    pub const STRB_REG: u8 = 128;
    pub const LDM: u8 = 129;
    pub const STM: u8 = 130;
    pub const SVC: u8 = 131;
    pub const CP15: u8 = 132;
    pub const CP15_64: u8 = 133;
    pub const VFP_DP: u8 = 134;
    pub const VFP_REG: u8 = 135;
    pub const VFP_LS: u8 = 136;
    pub const VFP_MOV2: u8 = 137;
    pub const CPS: u8 = 138;
    pub const SETEND: u8 = 139;
    pub const CLREX: u8 = 140;
    pub const NOP: u8 = 141;
    pub const RFE: u8 = 142;
    pub const SRS: u8 = 143;
    pub const PAR: u8 = 144;
    pub const PKH: u8 = 145;
    pub const EXTEND: u8 = 146;
    pub const SEL: u8 = 147;
    pub const SAT: u8 = 148;
    pub const SAT16: u8 = 149;
    pub const REV: u8 = 150;
    pub const SMLAD: u8 = 151;
    pub const SMLALD: u8 = 152;
    pub const SMMUL: u8 = 153;
    pub const USAD8: u8 = 154;
    pub const T_BCOND: u8 = 155;
    pub const T_B: u8 = 156;
    pub const T_BL_HI: u8 = 157;
    pub const T_BL_LO: u8 = 158;
    pub const T_BLX_LO: u8 = 159;
    pub const T_LDR_PC: u8 = 160;
    pub const T_ADD_PC: u8 = 161;
    pub const UNDEF: u8 = 162;
}

const AL: u8 = 14;

/// Decode an ARM instruction. The flag is true when decoding of the
/// block should stop after it (unconditional control flow, undefined).
pub(crate) fn arm(op: u32) -> (Inst, bool) {
    let cond = op >> 28;
    if cond == 0xF {
        let kind = unconditional(op);
        let end = matches!(kind, k::BLX_IMM | k::RFE | k::UNDEF);
        return (Inst { op, kind, cond: AL }, end);
    }
    let (kind, flow) = arm_kind(op);
    let end = kind == k::UNDEF || (cond == 14 && flow);
    (
        Inst {
            op,
            kind,
            cond: cond as u8,
        },
        end,
    )
}

/// Kind of a conditional-space ARM instruction, and whether it always
/// changes the flow of control when executed.
pub(crate) fn arm_kind(op: u32) -> (u8, bool) {
    let rd15 = (op >> 12) & 15 == 15;
    match (op >> 25) & 7 {
        0 => {
            if op & 0x90 == 0x90 {
                if op & 0x60 == 0 {
                    if op & (1 << 24) == 0 {
                        match (op >> 21) & 7 {
                            0 | 1 => (k::MUL, false),
                            2 if op & (1 << 20) == 0 => (k::UMAAL, false),
                            4..=7 => (k::MULL, false),
                            _ => (k::UNDEF, true),
                        }
                    } else {
                        match (op >> 20) & 0xF {
                            0x0 | 0x4 if op & 0xF00 == 0 => (k::SWP, rd15),
                            0x8 | 0xA | 0xC | 0xE => (k::STREX, false),
                            0x9 | 0xB | 0xD | 0xF => (k::LDREX, false),
                            _ => (k::UNDEF, true),
                        }
                    }
                } else {
                    let load = op & (1 << 20) != 0;
                    let kind = match ((op >> 5) & 3, load) {
                        (1, false) => k::STRH,
                        (1, true) => k::LDRH,
                        (2, false) => k::LDRD,
                        (2, true) => k::LDRSB,
                        (3, false) => k::STRD,
                        _ => k::LDRSH,
                    };
                    (kind, load && rd15 && kind != k::LDRD)
                }
            } else if op & 0x0190_0000 == 0x0100_0000 {
                misc(op)
            } else {
                dp(op, if op & 0x10 != 0 { 2 } else { 1 })
            }
        }
        1 => {
            if op & 0x0190_0000 == 0x0100_0000 {
                if op & (1 << 21) == 0 {
                    // MOVW / MOVT are ARMv6T2.
                    (k::UNDEF, true)
                } else if op & 0x004F_0000 == 0 {
                    // MSR CPSR with an empty field mask: the hint space.
                    (k::HINT, false)
                } else {
                    (k::MSR_IMM, false)
                }
            } else {
                dp(op, 0)
            }
        }
        2 => {
            let kind = match (op >> 20) & 5 {
                0 => k::STR_IMM,
                1 => k::LDR_IMM,
                4 => k::STRB_IMM,
                _ => k::LDRB_IMM,
            };
            (kind, kind == k::LDR_IMM && rd15)
        }
        3 => {
            if op & 0x10 != 0 {
                (media(op), false)
            } else {
                let kind = match (op >> 20) & 5 {
                    0 => k::STR_REG,
                    1 => k::LDR_REG,
                    4 => k::STRB_REG,
                    _ => k::LDRB_REG,
                };
                (kind, kind == k::LDR_REG && rd15)
            }
        }
        4 => {
            if op & (1 << 20) != 0 {
                (k::LDM, op & 0x8000 != 0)
            } else {
                (k::STM, false)
            }
        }
        5 => (if op & (1 << 24) != 0 { k::BL } else { k::B }, true),
        6 => {
            let cp = (op >> 8) & 15;
            let two_reg = op & 0x0FE0_0000 == 0x0C40_0000;
            match cp {
                10 | 11 => (if two_reg { k::VFP_MOV2 } else { k::VFP_LS }, false),
                15 if two_reg => (k::CP15_64, false),
                _ => (k::UNDEF, true),
            }
        }
        _ => {
            if op & (1 << 24) != 0 {
                return (k::SVC, true);
            }
            let cp = (op >> 8) & 15;
            let xfer = op & 0x10 != 0;
            match cp {
                10 | 11 => (if xfer { k::VFP_REG } else { k::VFP_DP }, false),
                15 if xfer => (k::CP15, false),
                _ => (k::UNDEF, true),
            }
        }
    }
}

fn dp(op: u32, shape: u32) -> (u8, bool) {
    let opc = (op >> 21) & 15;
    let s = (op >> 20) & 1;
    let kind = (shape * 32 + s * 16 + opc) as u8;
    // Compares never write Rd.
    let writes = !(8..=11).contains(&opc);
    (kind, writes && (op >> 12) & 15 == 15)
}

/// The miscellaneous instructions of the data-processing space
/// (opcode 10xx with S = 0).
fn misc(op: u32) -> (u8, bool) {
    if op & 0x80 != 0 {
        return (k::SMLAXY, false);
    }
    let o = (op >> 21) & 3;
    match ((op >> 4) & 7, o) {
        (0, 0) | (0, 2) => (k::MRS, false),
        (0, _) => (k::MSR_REG, false),
        (1, 1) | (2, 1) => (k::BX, true),
        (1, 3) => (k::CLZ, false),
        (3, 1) => (k::BLX_REG, true),
        (5, _) => (k::QADDSUB, false),
        (7, 1) => (k::BKPT, true),
        _ => (k::UNDEF, true),
    }
}

/// ARMv6 media instructions (bits 27:25 = 011, bit 4 = 1).
fn media(op: u32) -> u8 {
    let op1 = (op >> 20) & 7;
    let op2 = (op >> 5) & 7;
    match (op >> 23) & 3 {
        0 => {
            if matches!(op1, 1 | 2 | 3 | 5 | 6 | 7) && matches!(op2, 0 | 1 | 2 | 3 | 4 | 7) {
                k::PAR
            } else {
                k::UNDEF
            }
        }
        1 => {
            if op2 & 1 == 0 {
                return match op1 {
                    0 => k::PKH,
                    2 | 3 | 6 | 7 => k::SAT,
                    _ => k::UNDEF,
                };
            }
            match (op1, op2) {
                (0, 3) | (2, 3) | (3, 3) | (4, 3) | (6, 3) | (7, 3) => k::EXTEND,
                (0, 5) => k::SEL,
                (2, 1) | (6, 1) => k::SAT16,
                (3, 1) | (3, 5) | (7, 5) => k::REV,
                _ => k::UNDEF,
            }
        }
        2 => match (op1, op2) {
            (0, 0..=3) => k::SMLAD,
            (4, 0..=3) => k::SMLALD,
            (5, 0 | 1 | 6 | 7) => k::SMMUL,
            _ => k::UNDEF,
        },
        _ => {
            if op1 == 0 && op2 == 0 {
                k::USAD8
            } else {
                k::UNDEF
            }
        }
    }
}

/// The unconditional space (cond = 1111).
fn unconditional(op: u32) -> u8 {
    if op & 0xFFF1_FE20 == 0xF100_0000 {
        k::CPS
    } else if op & 0xFFFF_FDFF == 0xF101_0000 {
        k::SETEND
    } else if op & 0xFD70_F000 == 0xF550_F000 {
        // PLD: a hint without architectural effect.
        k::NOP
    } else if op == 0xF57F_F01F {
        k::CLREX
    } else if op & 0xFE50_FFFF == 0xF810_0A00 {
        k::RFE
    } else if op & 0xFE5F_FFE0 == 0xF84D_0500 {
        k::SRS
    } else if op & 0xFE00_0000 == 0xFA00_0000 {
        k::BLX_IMM
    } else {
        k::UNDEF
    }
}

#[inline]
fn al(op: u32) -> (Inst, bool) {
    let (kind, end) = arm_kind(op);
    (Inst { op, kind, cond: AL }, end || kind == k::UNDEF)
}

#[inline]
fn special(kind: u8, op: u32, end: bool) -> (Inst, bool) {
    (Inst { op, kind, cond: AL }, end)
}

fn undef(h: u32) -> (Inst, bool) {
    special(k::UNDEF, h, true)
}

/// Decode a Thumb instruction (ARMv6: 16-bit encodings only).
pub(crate) fn thumb(h: u32) -> (Inst, bool) {
    let rd = h & 7;
    let rn = (h >> 3) & 7;
    let rm = (h >> 6) & 7;
    match h >> 11 {
        // LSL / LSR / ASR #imm -> MOVS Rd, Rm, <shift> #imm
        0..=2 => {
            let kind = (h >> 11) & 3;
            let imm = (h >> 6) & 31;
            al(0xE1B0_0000 | rd << 12 | imm << 7 | kind << 5 | rn)
        }
        3 => {
            let imm = h & (1 << 10) != 0;
            let sub = h & (1 << 9) != 0;
            let base = match (imm, sub) {
                (false, false) => 0xE090_0000,
                (false, true) => 0xE050_0000,
                (true, false) => 0xE290_0000,
                (true, true) => 0xE250_0000,
            };
            al(base | rn << 16 | rd << 12 | rm)
        }
        4..=7 => {
            let r = (h >> 8) & 7;
            let imm = h & 0xFF;
            match (h >> 11) & 3 {
                0 => al(0xE3B0_0000 | r << 12 | imm),
                1 => al(0xE350_0000 | r << 16 | imm),
                2 => al(0xE290_0000 | r << 16 | r << 12 | imm),
                _ => al(0xE250_0000 | r << 16 | r << 12 | imm),
            }
        }
        8 => {
            if h & (1 << 10) == 0 {
                thumb_alu(h)
            } else {
                thumb_hi(h)
            }
        }
        9 => special(k::T_LDR_PC, ((h >> 8) & 7) << 16 | (h & 0xFF) << 2, false),
        10 | 11 => {
            let base = match (h >> 9) & 7 {
                0 => 0xE780_0000, // STR
                1 => 0xE180_00B0, // STRH
                2 => 0xE7C0_0000, // STRB
                3 => 0xE190_00D0, // LDRSB
                4 => 0xE790_0000, // LDR
                5 => 0xE190_00B0, // LDRH
                6 => 0xE7D0_0000, // LDRB
                _ => 0xE190_00F0, // LDRSH
            };
            al(base | rn << 16 | rd << 12 | rm)
        }
        12..=15 => {
            let imm = (h >> 6) & 31;
            let (base, off) = match (h >> 11) & 3 {
                0 => (0xE580_0000, imm << 2),
                1 => (0xE590_0000, imm << 2),
                2 => (0xE5C0_0000, imm),
                _ => (0xE5D0_0000, imm),
            };
            al(base | rn << 16 | rd << 12 | off)
        }
        16 | 17 => {
            let off = imm5_half(h);
            let base = if h & (1 << 11) != 0 {
                0xE1D0_00B0
            } else {
                0xE1C0_00B0
            };
            al(base | rn << 16 | rd << 12 | (off >> 4) << 8 | (off & 15))
        }
        18 | 19 => {
            let r = (h >> 8) & 7;
            let base = if h & (1 << 11) != 0 {
                0xE59D_0000
            } else {
                0xE58D_0000
            };
            al(base | r << 12 | (h & 0xFF) << 2)
        }
        20 => special(k::T_ADD_PC, ((h >> 8) & 7) << 16 | (h & 0xFF) << 2, false),
        // ADD Rd, SP, #imm8 * 4 (immediate rotated right by 30).
        21 => al(0xE28D_0F00 | ((h >> 8) & 7) << 12 | (h & 0xFF)),
        22 | 23 => thumb_misc(h),
        24 => {
            let list = h & 0xFF;
            if list == 0 {
                return undef(h);
            }
            al(0xE8A0_0000 | ((h >> 8) & 7) << 16 | list)
        }
        25 => {
            let n = (h >> 8) & 7;
            let list = h & 0xFF;
            if list == 0 {
                return undef(h);
            }
            let wb = if list & (1 << n) == 0 { 1 << 21 } else { 0 };
            al(0xE890_0000 | wb | n << 16 | list)
        }
        26 | 27 => {
            let c = (h >> 8) & 15;
            match c {
                14 => undef(h),
                15 => al(0xEF00_0000 | (h & 0xFF)),
                _ => (
                    Inst {
                        op: ((h & 0xFF) as i8 as i32 as u32) << 1,
                        kind: k::T_BCOND,
                        cond: c as u8,
                    },
                    false,
                ),
            }
        }
        28 => special(k::T_B, (((h & 0x7FF) << 21) as i32 >> 20) as u32, true),
        29 => {
            if h & 1 != 0 {
                undef(h)
            } else {
                special(k::T_BLX_LO, (h & 0x7FF) << 1, true)
            }
        }
        30 => special(k::T_BL_HI, (((h & 0x7FF) << 21) as i32 >> 9) as u32, false),
        _ => special(k::T_BL_LO, (h & 0x7FF) << 1, true),
    }
}

fn imm5_half(h: u32) -> u32 {
    ((h >> 6) & 31) << 1
}

/// Format 4: ALU operations on low registers.
fn thumb_alu(h: u32) -> (Inst, bool) {
    let d = h & 7;
    let m = (h >> 3) & 7;
    let op = match (h >> 6) & 15 {
        0x0 => 0xE010_0000 | d << 16 | d << 12 | m, // ANDS
        0x1 => 0xE030_0000 | d << 16 | d << 12 | m, // EORS
        0x2 => 0xE1B0_0010 | d << 12 | m << 8 | d,  // LSLS reg
        0x3 => 0xE1B0_0030 | d << 12 | m << 8 | d,  // LSRS reg
        0x4 => 0xE1B0_0050 | d << 12 | m << 8 | d,  // ASRS reg
        0x5 => 0xE0B0_0000 | d << 16 | d << 12 | m, // ADCS
        0x6 => 0xE0D0_0000 | d << 16 | d << 12 | m, // SBCS
        0x7 => 0xE1B0_0070 | d << 12 | m << 8 | d,  // RORS reg
        0x8 => 0xE110_0000 | d << 16 | m,           // TST
        0x9 => 0xE270_0000 | m << 16 | d << 12,     // RSBS Rd, Rm, #0
        0xA => 0xE150_0000 | d << 16 | m,           // CMP
        0xB => 0xE170_0000 | d << 16 | m,           // CMN
        0xC => 0xE190_0000 | d << 16 | d << 12 | m, // ORRS
        0xD => 0xE010_0090 | d << 16 | d << 8 | m,  // MULS Rd, Rm, Rd
        0xE => 0xE1D0_0000 | d << 16 | d << 12 | m, // BICS
        _ => 0xE1F0_0000 | d << 12 | m,             // MVNS
    };
    al(op)
}

/// Format 5: high-register operations and BX / BLX.
fn thumb_hi(h: u32) -> (Inst, bool) {
    let d = (h & 7) | (h >> 4) & 8;
    let m = (h >> 3) & 15;
    match (h >> 8) & 3 {
        0 => al(0xE080_0000 | d << 16 | d << 12 | m),
        1 => al(0xE150_0000 | d << 16 | m),
        2 => al(0xE1A0_0000 | d << 12 | m),
        _ => {
            if h & 7 != 0 {
                return undef(h);
            }
            if h & 0x80 != 0 {
                al(0xE12F_FF30 | m)
            } else {
                al(0xE12F_FF10 | m)
            }
        }
    }
}

/// 1011 xxxx: SP adjust, extends, push / pop, SETEND, CPS, REV, BKPT.
fn thumb_misc(h: u32) -> (Inst, bool) {
    let d = h & 7;
    let m = (h >> 3) & 7;
    match (h >> 8) & 15 {
        0x0 => {
            let imm = h & 0x7F;
            if h & 0x80 != 0 {
                al(0xE24D_DF00 | imm)
            } else {
                al(0xE28D_DF00 | imm)
            }
        }
        0x2 => {
            let base = match (h >> 6) & 3 {
                0 => 0xE6BF_0070, // SXTH
                1 => 0xE6AF_0070, // SXTB
                2 => 0xE6FF_0070, // UXTH
                _ => 0xE6EF_0070, // UXTB
            };
            al(base | d << 12 | m)
        }
        0x4 | 0x5 => {
            let mut list = h & 0xFF;
            if h & 0x100 != 0 {
                list |= 1 << 14;
            }
            if list == 0 {
                return undef(h);
            }
            al(0xE92D_0000 | list)
        }
        0xC | 0xD => {
            let mut list = h & 0xFF;
            if h & 0x100 != 0 {
                list |= 1 << 15;
            }
            if list == 0 {
                return undef(h);
            }
            al(0xE8BD_0000 | list)
        }
        0x6 => {
            if h & 0xFFF7 == 0xB650 {
                special(k::SETEND, 0xF101_0000 | (h & 8) << 6, false)
            } else if h & 0xFFE8 == 0xB660 {
                let imod = if h & 0x10 != 0 { 3 } else { 2 };
                special(k::CPS, 0xF100_0000 | imod << 18 | (h & 7) << 6, false)
            } else {
                undef(h)
            }
        }
        0xA => match (h >> 6) & 3 {
            0 => al(0xE6BF_0F30 | d << 12 | m), // REV
            1 => al(0xE6BF_0FB0 | d << 12 | m), // REV16
            3 => al(0xE6FF_0FB0 | d << 12 | m), // REVSH
            _ => undef(h),
        },
        0xE => {
            let imm = h & 0xFF;
            al(0xE120_0070 | (imm >> 4) << 8 | (imm & 15))
        }
        _ => undef(h),
    }
}
