//! N64 test ROMs under %LOCALAPPDATA%/AruanNEX/testdata/n64 (or
//! `N64_TEST_ROMS`); every test skips when its data is absent.
//!
//! - `dillon/*.z64` (Dillonb/n64-tests): r30 becomes -1 on a pass, the
//!   failing test's number otherwise. They boot through the normal
//!   IPL3 path.
//! - `krom/N64-master` (PeterLemon/N64): CPUTest / RSPTest ROMs draw a
//!   "Test Result" column of green PASS / red FAIL boxes; a ROM passes
//!   when the column has green and no red. (Their reference PNGs are
//!   not usable pixel for pixel: the VI's 0.5-line Y offset blends line
//!   pairs on our output.)

use aruannex::n64::N64;
use std::path::PathBuf;

fn data() -> Option<PathBuf> {
    let p = std::env::var_os("N64_TEST_ROMS")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA").map(|l| PathBuf::from(l).join("AruanNEX/testdata/n64"))
        })?;
    p.is_dir().then_some(p)
}

/// Run a Dillonb test until r30 changes after the boot code handed
/// over to the test: Some(-1) = pass.
fn run_dillon(path: &std::path::Path) -> Option<i64> {
    let mut n = N64::load(path).unwrap();
    let entry = n.bus.cart.boot_address as u64;
    let mut steps = 0u64;
    while n.cpu.pc as u32 as u64 != entry {
        n.step();
        steps += 1;
        if steps > 200_000_000 {
            return None;
        }
    }
    let mut last = n.cpu.gpr[30];
    for _ in 0..400_000_000u64 {
        n.step();
        let r = n.cpu.gpr[30];
        if r != last && r != 0 {
            return Some(r as i64);
        }
        last = r;
    }
    None
}

/// Every Dillonb test listed here passes.
const DILLON_PASS: &[&str] = &[
    "addiu", "addu", "and", "andi", "basic", "daddiu", "dsll", "dsll32", "dsllv", "dsra32", "nor",
    "or", "ori", "sll", "sllv", "slt", "slti", "sltiu", "sltu", "sra", "srav", "srl", "srlv",
    "subu", "xor", "xori",
];

#[test]
fn dillon_cpu_tests_pass() {
    let Some(dir) = data().map(|d| d.join("dillon")) else {
        eprintln!("skipped: test data not found");
        return;
    };
    if !dir.is_dir() {
        eprintln!("skipped: {} not found", dir.display());
        return;
    }
    let mut failed = Vec::new();
    for name in DILLON_PASS {
        let p = dir.join(format!("{name}.z64"));
        if !p.exists() {
            continue;
        }
        let r = run_dillon(&p);
        if r != Some(-1) {
            failed.push(format!("{name}: {r:?}"));
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

/// (green, red) pixel counts in the krom result column.
fn result_boxes(px: &[u32], w: usize, h: usize) -> (usize, usize) {
    let (mut g, mut r) = (0, 0);
    for y in 24..h.min(470) {
        for x in 500..w {
            let p = px[y * w + x];
            let (cr, cg, cb) = ((p >> 16) & 255, (p >> 8) & 255, p & 255);
            if cg >= 100 && cr < 60 && cb < 60 {
                g += 1;
            }
            if cr >= 100 && cg < 60 && cb < 60 {
                r += 1;
            }
        }
    }
    (g, r)
}

/// Every krom test listed here passes. Known failures (not listed):
/// FPUCompare-c.*.s and the Exceptions suite (Cause.CE after boot,
/// CPU side), CPU/CP1 TIMINGNTSC, DMAAlignment-PI-cart (the post-boot
/// PI_CART_ADDR value and the 6-byte hole of a misaligned full block),
/// RSP V073/VACC/VEXT*/VSAC (n64-systemtest's hardware results win),
/// RSPSORT, RSPIMEM, RSPXBUSRDP.
const KROM_PASS: &[&str] = &[
    "CPUTest/CP0/COP0Cause/COP0Cause.N64",
    "CPUTest/CP0/COP0Register/COP0Register.N64",
    "CPUTest/CP1/ABS/CP1ABS.N64",
    "CPUTest/CP1/ADD/CP1ADD.N64",
    "CPUTest/CP1/C/EQ/CP1CEQ.N64",
    "CPUTest/CP1/C/F/CP1CF.N64",
    "CPUTest/CP1/C/FPUCompare/FPUCompare-c.le.s.N64",
    "CPUTest/CP1/C/FPUCompare/FPUCompare-c.ngt.s.N64",
    "CPUTest/CP1/C/FPUCompare/FPUCompare-c.ule.s.N64",
    "CPUTest/CP1/C/LE/CP1CLE.N64",
    "CPUTest/CP1/C/LT/CP1CLT.N64",
    "CPUTest/CP1/C/NGE/CP1CNGE.N64",
    "CPUTest/CP1/C/NGL/CP1CNGL.N64",
    "CPUTest/CP1/C/NGLE/CP1CNGLE.N64",
    "CPUTest/CP1/C/NGT/CP1CNGT.N64",
    "CPUTest/CP1/C/OLE/CP1COLE.N64",
    "CPUTest/CP1/C/OLT/CP1COLT.N64",
    "CPUTest/CP1/C/SEQ/CP1CSEQ.N64",
    "CPUTest/CP1/C/SF/CP1CSF.N64",
    "CPUTest/CP1/C/UEQ/CP1CUEQ.N64",
    "CPUTest/CP1/C/ULE/CP1CULE.N64",
    "CPUTest/CP1/C/ULT/CP1CULT.N64",
    "CPUTest/CP1/C/UN/CP1CUN.N64",
    "CPUTest/CP1/CEIL/CP1CEIL.N64",
    "CPUTest/CP1/CVT/CP1CVT.N64",
    "CPUTest/CP1/DIV/CP1DIV.N64",
    "CPUTest/CP1/FLOOR/CP1FLOOR.N64",
    "CPUTest/CP1/MUL/CP1MUL.N64",
    "CPUTest/CP1/NEG/CP1NEG.N64",
    "CPUTest/CP1/ROUND/CP1ROUND.N64",
    "CPUTest/CP1/SQRT/CP1SQRT.N64",
    "CPUTest/CP1/SUB/CP1SUB.N64",
    "CPUTest/CP1/TRUNC/CP1TRUNC.N64",
    "CPUTest/CPU/ADD/CPUADD.N64",
    "CPUTest/CPU/ADDU/CPUADDU.N64",
    "CPUTest/CPU/AND/CPUAND.N64",
    "CPUTest/CPU/DADD/CPUDADD.N64",
    "CPUTest/CPU/DADDU/CPUDADDU.N64",
    "CPUTest/CPU/DDIV/CPUDDIV.N64",
    "CPUTest/CPU/DDIVU/CPUDDIVU.N64",
    "CPUTest/CPU/DIV/CPUDIV.N64",
    "CPUTest/CPU/DIVU/CPUDIVU.N64",
    "CPUTest/CPU/DMULT/CPUDMULT.N64",
    "CPUTest/CPU/DMULTU/CPUDMULTU.N64",
    "CPUTest/CPU/DSUB/CPUDSUB.N64",
    "CPUTest/CPU/DSUBU/CPUDSUBU.N64",
    "CPUTest/CPU/LOADSTORE/LB/CPULB.N64",
    "CPUTest/CPU/LOADSTORE/LD/CPULD.N64",
    "CPUTest/CPU/LOADSTORE/LH/CPULH.N64",
    "CPUTest/CPU/LOADSTORE/LL_LLD_SC_SCD/LL_LLD_SC_SCD.N64",
    "CPUTest/CPU/LOADSTORE/LW/CPULW.N64",
    "CPUTest/CPU/LOADSTORE/SB/CPUSB.N64",
    "CPUTest/CPU/LOADSTORE/SD/CPUSD.N64",
    "CPUTest/CPU/LOADSTORE/SH/CPUSH.N64",
    "CPUTest/CPU/LOADSTORE/SW/CPUSW.N64",
    "CPUTest/CPU/MULT/CPUMULT.N64",
    "CPUTest/CPU/MULTU/CPUMULTU.N64",
    "CPUTest/CPU/NOR/CPUNOR.N64",
    "CPUTest/CPU/OR/CPUOR.N64",
    "CPUTest/CPU/SHIFT/DSLL/CPUDSLL.N64",
    "CPUTest/CPU/SHIFT/DSLL32/CPUDSLL32.N64",
    "CPUTest/CPU/SHIFT/DSLLV/CPUDSLLV.N64",
    "CPUTest/CPU/SHIFT/DSRA/CPUDSRA.N64",
    "CPUTest/CPU/SHIFT/DSRA32/CPUDSRA32.N64",
    "CPUTest/CPU/SHIFT/DSRAV/CPUDSRAV.N64",
    "CPUTest/CPU/SHIFT/DSRL/CPUDSRL.N64",
    "CPUTest/CPU/SHIFT/DSRL32/CPUDSRL32.N64",
    "CPUTest/CPU/SHIFT/DSRLV/CPUDSRLV.N64",
    "CPUTest/CPU/SHIFT/SLL/CPUSLL.N64",
    "CPUTest/CPU/SHIFT/SLLV/CPUSLLV.N64",
    "CPUTest/CPU/SHIFT/SRA/CPUSRA.N64",
    "CPUTest/CPU/SHIFT/SRAV/CPUSRAV.N64",
    "CPUTest/CPU/SHIFT/SRL/CPUSRL.N64",
    "CPUTest/CPU/SHIFT/SRLV/CPUSRLV.N64",
    "CPUTest/CPU/SUB/CPUSUB.N64",
    "CPUTest/CPU/SUBU/CPUSUBU.N64",
    "CPUTest/CPU/XOR/CPUXOR.N64",
    "CPUTest/Exceptions/Compare/ExceptionCompareDisabled.n64",
    "CPUTest/Exceptions/VIIntr/ExceptionVIIntrDisabled.n64",
    "RSPTest/CP2/LOADSTORE/LTV/RSPCP2LTV.N64",
    "RSPTest/CP2/LOADSTORE/LWV/RSPCP2LWV.N64",
    "RSPTest/CP2/LOADSTORE/TransposeMatrix/RSPTransposeMatrix.N64",
    "RSPTest/CP2/LOADSTORE/TransposeMatrixVMOV/RSPTransposeMatrixVMOV.N64",
    "RSPTest/CP2/RESERVED/V056/RSPCP2V056.N64",
    "RSPTest/CP2/RESERVED/VADDB/RSPCP2VADDB.N64",
    "RSPTest/CP2/RESERVED/VMULQ/RSPCP2VMULQ.N64",
    "RSPTest/CP2/RESERVED/VRNDP/RSPCP2VRNDP.N64",
    "RSPTest/CP2/RESERVED/VSUBB/RSPCP2VSUBB.N64",
    "RSPTest/CP2/RESERVED/VSUT/RSPCP2VSUT.N64",
    "RSPTest/CP2/VABS/RSPCP2VABS.N64",
    "RSPTest/CP2/VADD/RSPCP2VADD.N64",
    "RSPTest/CP2/VAND/RSPCP2VAND.N64",
    "RSPTest/CP2/VCL/RSPCP2VCL.N64",
    "RSPTest/CP2/VCR/RSPCP2VCR.N64",
    "RSPTest/CP2/VEQ/RSPCP2VEQ.N64",
    "RSPTest/CP2/VLT/RSPCP2VLT.N64",
    "RSPTest/CP2/VMACF/RSPCP2VMACF.N64",
    "RSPTest/CP2/VMADL/RSPCP2VMADL.N64",
    "RSPTest/CP2/VMADN/RSPCP2VMADN.N64",
    "RSPTest/CP2/VMUDL/RSPCP2VMUDL.N64",
    "RSPTest/CP2/VMUDN/RSPCP2VMUDN.N64",
    "RSPTest/CP2/VMULF/RSPCP2VMULF.N64",
    "RSPTest/CP2/VNOP/RSPCP2VNOP.N64",
    "RSPTest/CP2/VOR/RSPCP2VOR.N64",
    "RSPTest/CP2/VRCP/RSPCP2VRCP.N64",
    "RSPTest/CP2/VRCPH/RSPCP2VRCPH.N64",
    "RSPTest/CP2/VRCPL/RSPCP2VRCPL.N64",
    "RSPTest/CP2/VSAR/RSPCP2VSAR.N64",
    "RSPTest/CP2/VSUB/RSPCP2VSUB.N64",
    "RSPTest/CP2/VXOR/RSPCP2VXOR.N64",
    "RSPTest/CPU/ADD/RSPCPUADD.N64",
    "RSPTest/CPU/ADDU/RSPCPUADDU.N64",
    "RSPTest/CPU/AND/RSPCPUAND.N64",
    "RSPTest/CPU/NOR/RSPCPUNOR.N64",
    "RSPTest/CPU/OR/RSPCPUOR.N64",
    "RSPTest/CPU/SHIFT/SLL/RSPCPUSLL.N64",
    "RSPTest/CPU/SHIFT/SLLV/RSPCPUSLLV.N64",
    "RSPTest/CPU/SHIFT/SRA/RSPCPUSRA.N64",
    "RSPTest/CPU/SHIFT/SRAV/RSPCPUSRAV.N64",
    "RSPTest/CPU/SHIFT/SRL/RSPCPUSRL.N64",
    "RSPTest/CPU/SHIFT/SRLV/RSPCPUSRLV.N64",
    "RSPTest/CPU/SUB/RSPCPUSUB.N64",
    "RSPTest/CPU/SUBU/RSPCPUSUBU.N64",
    "RSPTest/CPU/XOR/RSPCPUXOR.N64",
    "RSPTest/DMAAlignment-SP/DMAAlignment-SP-FROM.N64",
    "RSPTest/DMAAlignment-SP/DMAAlignment-SP-TO.N64",
];

#[test]
fn krom_cpu_and_rsp_tests_pass() {
    let Some(dir) = data().map(|d| d.join("krom/N64-master")) else {
        eprintln!("skipped: test data not found");
        return;
    };
    if !dir.is_dir() {
        eprintln!("skipped: {} not found", dir.display());
        return;
    }
    let mut failed = Vec::new();
    for name in KROM_PASS {
        let p = dir.join(name);
        if !p.exists() {
            continue;
        }
        let mut n = N64::load(&p).unwrap();
        for _ in 0..90 {
            n.run_frame();
        }
        let (px, w, h) = n.framebuffer();
        let (g, r) = result_boxes(px, w, h);
        if g == 0 || r != 0 {
            failed.push(format!("{name}: green {g} red {r}"));
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}
