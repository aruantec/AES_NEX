//! A compact MIPS III / VR4300 disassembler for traces.

const GPR: [&str; 32] = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
    "t7", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp",
    "ra",
];

const COP0: [&str; 32] = [
    "Index", "Random", "EntryLo0", "EntryLo1", "Context", "PageMask", "Wired", "$7", "BadVAddr",
    "Count", "EntryHi", "Compare", "Status", "Cause", "EPC", "PRId", "Config", "LLAddr", "WatchLo",
    "WatchHi", "XContext", "$21", "$22", "$23", "$24", "$25", "PErr", "CacheErr", "TagLo", "TagHi",
    "ErrorEPC", "$31",
];

const CONDS: [&str; 16] = [
    "f", "un", "eq", "ueq", "olt", "ult", "ole", "ule", "sf", "ngle", "seq", "ngl", "lt", "nge",
    "le", "ngt",
];

/// Disassemble `word` located at `pc` (used for branch targets).
pub fn disasm(word: u32, pc: u64) -> String {
    let w = word;
    let op = w >> 26;
    let rs = GPR[((w >> 21) & 31) as usize];
    let rt = GPR[((w >> 16) & 31) as usize];
    let rd = GPR[((w >> 11) & 31) as usize];
    let sa = (w >> 6) & 31;
    let imm = w as u16;
    let simm = w as i16;
    let btarget = pc.wrapping_add(4).wrapping_add(((simm as i64) << 2) as u64) as u32;
    let mem = |name: &str, r: &str| format!("{name:<8}{r}, {simm}({rs})");
    let i_s = |name: &str| format!("{name:<8}{rt}, {rs}, {simm}");
    let i_u = |name: &str| format!("{name:<8}{rt}, {rs}, 0x{imm:04x}");
    match op {
        0x00 => {
            if w == 0 {
                return "nop".into();
            }
            let r3 = |n: &str| format!("{n:<8}{rd}, {rs}, {rt}");
            let sh = |n: &str| format!("{n:<8}{rd}, {rt}, {sa}");
            let shv = |n: &str| format!("{n:<8}{rd}, {rt}, {rs}");
            let md = |n: &str| format!("{n:<8}{rs}, {rt}");
            match w & 0x3F {
                0x00 => sh("sll"),
                0x02 => sh("srl"),
                0x03 => sh("sra"),
                0x04 => shv("sllv"),
                0x06 => shv("srlv"),
                0x07 => shv("srav"),
                0x08 => format!("{:<8}{rs}", "jr"),
                0x09 => format!("{:<8}{rd}, {rs}", "jalr"),
                0x0C => "syscall".into(),
                0x0D => "break".into(),
                0x0F => "sync".into(),
                0x10 => format!("{:<8}{rd}", "mfhi"),
                0x11 => format!("{:<8}{rs}", "mthi"),
                0x12 => format!("{:<8}{rd}", "mflo"),
                0x13 => format!("{:<8}{rs}", "mtlo"),
                0x14 => shv("dsllv"),
                0x16 => shv("dsrlv"),
                0x17 => shv("dsrav"),
                0x18 => md("mult"),
                0x19 => md("multu"),
                0x1A => md("div"),
                0x1B => md("divu"),
                0x1C => md("dmult"),
                0x1D => md("dmultu"),
                0x1E => md("ddiv"),
                0x1F => md("ddivu"),
                0x20 => r3("add"),
                0x21 => r3("addu"),
                0x22 => r3("sub"),
                0x23 => r3("subu"),
                0x24 => r3("and"),
                0x25 => r3("or"),
                0x26 => r3("xor"),
                0x27 => r3("nor"),
                0x2A => r3("slt"),
                0x2B => r3("sltu"),
                0x2C => r3("dadd"),
                0x2D => r3("daddu"),
                0x2E => r3("dsub"),
                0x2F => r3("dsubu"),
                0x30 => md("tge"),
                0x31 => md("tgeu"),
                0x32 => md("tlt"),
                0x33 => md("tltu"),
                0x34 => md("teq"),
                0x36 => md("tne"),
                0x38 => sh("dsll"),
                0x3A => sh("dsrl"),
                0x3B => sh("dsra"),
                0x3C => sh("dsll32"),
                0x3E => sh("dsrl32"),
                0x3F => sh("dsra32"),
                _ => format!(".word   0x{w:08x}"),
            }
        }
        0x01 => {
            let b = |n: &str| format!("{n:<8}{rs}, 0x{btarget:08x}");
            let t = |n: &str| format!("{n:<8}{rs}, {simm}");
            match (w >> 16) & 31 {
                0x00 => b("bltz"),
                0x01 => b("bgez"),
                0x02 => b("bltzl"),
                0x03 => b("bgezl"),
                0x08 => t("tgei"),
                0x09 => t("tgeiu"),
                0x0A => t("tlti"),
                0x0B => t("tltiu"),
                0x0C => t("teqi"),
                0x0E => t("tnei"),
                0x10 => b("bltzal"),
                0x11 => b("bgezal"),
                0x12 => b("bltzall"),
                0x13 => b("bgezall"),
                _ => format!(".word   0x{w:08x}"),
            }
        }
        0x02 | 0x03 => {
            let t = ((pc.wrapping_add(4) as u32) & 0xF000_0000) | ((w & 0x03FF_FFFF) << 2);
            format!("{:<8}0x{t:08x}", if op == 2 { "j" } else { "jal" })
        }
        0x04 | 0x05 | 0x14 | 0x15 => {
            let n = ["beq", "bne", "beql", "bnel"][((op & 1) | ((op >> 3) & 2)) as usize];
            format!("{n:<8}{rs}, {rt}, 0x{btarget:08x}")
        }
        0x06 | 0x07 | 0x16 | 0x17 => {
            let n = ["blez", "bgtz", "blezl", "bgtzl"][((op & 1) | ((op >> 3) & 2)) as usize];
            format!("{n:<8}{rs}, 0x{btarget:08x}")
        }
        0x08 => i_s("addi"),
        0x09 => i_s("addiu"),
        0x0A => i_s("slti"),
        0x0B => i_s("sltiu"),
        0x0C => i_u("andi"),
        0x0D => i_u("ori"),
        0x0E => i_u("xori"),
        0x0F => format!("{:<8}{rt}, 0x{imm:04x}", "lui"),
        0x10 => {
            let c0 = COP0[((w >> 11) & 31) as usize];
            match (w >> 21) & 31 {
                0x00 => format!("{:<8}{rt}, {c0}", "mfc0"),
                0x01 => format!("{:<8}{rt}, {c0}", "dmfc0"),
                0x04 => format!("{:<8}{rt}, {c0}", "mtc0"),
                0x05 => format!("{:<8}{rt}, {c0}", "dmtc0"),
                0x10..=0x1F => match w & 0x3F {
                    0x01 => "tlbr".into(),
                    0x02 => "tlbwi".into(),
                    0x06 => "tlbwr".into(),
                    0x08 => "tlbp".into(),
                    0x18 => "eret".into(),
                    _ => format!(".word   0x{w:08x}"),
                },
                _ => format!(".word   0x{w:08x}"),
            }
        }
        0x11 => cop1(w, rt, btarget),
        0x18 => i_s("daddi"),
        0x19 => i_s("daddiu"),
        0x1A => mem("ldl", rt),
        0x1B => mem("ldr", rt),
        0x20 => mem("lb", rt),
        0x21 => mem("lh", rt),
        0x22 => mem("lwl", rt),
        0x23 => mem("lw", rt),
        0x24 => mem("lbu", rt),
        0x25 => mem("lhu", rt),
        0x26 => mem("lwr", rt),
        0x27 => mem("lwu", rt),
        0x28 => mem("sb", rt),
        0x29 => mem("sh", rt),
        0x2A => mem("swl", rt),
        0x2B => mem("sw", rt),
        0x2C => mem("sdl", rt),
        0x2D => mem("sdr", rt),
        0x2E => mem("swr", rt),
        0x2F => format!("{:<8}0x{:02x}, {simm}({rs})", "cache", (w >> 16) & 31),
        0x30 => mem("ll", rt),
        0x34 => mem("lld", rt),
        0x37 => mem("ld", rt),
        0x38 => mem("sc", rt),
        0x3C => mem("scd", rt),
        0x3F => mem("sd", rt),
        0x31 | 0x35 | 0x39 | 0x3D => {
            let n = match op {
                0x31 => "lwc1",
                0x35 => "ldc1",
                0x39 => "swc1",
                _ => "sdc1",
            };
            format!("{n:<8}f{}, {simm}({rs})", (w >> 16) & 31)
        }
        _ => format!(".word   0x{w:08x}"),
    }
}

fn cop1(w: u32, rt: &str, btarget: u32) -> String {
    let ft = (w >> 16) & 31;
    let fs = (w >> 11) & 31;
    let fd = (w >> 6) & 31;
    let fmt = (w >> 21) & 31;
    match fmt {
        0x00 => format!("{:<8}{rt}, f{fs}", "mfc1"),
        0x01 => format!("{:<8}{rt}, f{fs}", "dmfc1"),
        0x02 => format!("{:<8}{rt}, fcr{fs}", "cfc1"),
        0x04 => format!("{:<8}{rt}, f{fs}", "mtc1"),
        0x05 => format!("{:<8}{rt}, f{fs}", "dmtc1"),
        0x06 => format!("{:<8}{rt}, fcr{fs}", "ctc1"),
        0x08 => {
            let n = ["bc1f", "bc1t", "bc1fl", "bc1tl"][(ft & 3) as usize];
            format!("{n:<8}0x{btarget:08x}")
        }
        0x10 | 0x11 | 0x14 | 0x15 => {
            let suffix = match fmt {
                0x10 => "s",
                0x11 => "d",
                0x14 => "w",
                _ => "l",
            };
            let f = w & 0x3F;
            let two = |n: &str| format!("{:<8}f{fd}, f{fs}", format!("{n}.{suffix}"));
            let three = |n: &str| format!("{:<8}f{fd}, f{fs}, f{ft}", format!("{n}.{suffix}"));
            match f {
                0x00 => three("add"),
                0x01 => three("sub"),
                0x02 => three("mul"),
                0x03 => three("div"),
                0x04 => two("sqrt"),
                0x05 => two("abs"),
                0x06 => two("mov"),
                0x07 => two("neg"),
                0x08 => two("round.l"),
                0x09 => two("trunc.l"),
                0x0A => two("ceil.l"),
                0x0B => two("floor.l"),
                0x0C => two("round.w"),
                0x0D => two("trunc.w"),
                0x0E => two("ceil.w"),
                0x0F => two("floor.w"),
                0x20 => two("cvt.s"),
                0x21 => two("cvt.d"),
                0x24 => two("cvt.w"),
                0x25 => two("cvt.l"),
                0x30..=0x3F => format!(
                    "{:<8}f{fs}, f{ft}",
                    format!("c.{}.{suffix}", CONDS[(f & 15) as usize])
                ),
                _ => format!(".word   0x{w:08x}"),
            }
        }
        _ => format!(".word   0x{w:08x}"),
    }
}
