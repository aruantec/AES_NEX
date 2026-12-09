//! Interrupt polling, WAI/STP, block-move interruptibility and
//! savestate round trips.

use aruan_snap::{Reader, Writer};
use aruannex_65816::{Bus, Cpu, flag};

struct Sys {
    mem: Vec<u8>,
    cycle: u64,
    nmi: bool,
    irq: bool,
    /// Raise NMI once this many cycles have run.
    nmi_at: Option<u64>,
}

impl Sys {
    fn new() -> Self {
        let mut s = Self {
            mem: vec![0xEA; 1 << 24],
            cycle: 0,
            nmi: false,
            irq: false,
            nmi_at: None,
        };
        // Vectors: native NMI/IRQ, emulation IRQ/NMI/reset.
        s.vec(0xFFEA, 0x9000);
        s.vec(0xFFEE, 0xA000);
        s.vec(0xFFFA, 0xB000);
        s.vec(0xFFFE, 0xC000);
        s.vec(0xFFFC, 0x8000);
        s
    }
    fn vec(&mut self, at: usize, to: u16) {
        self.mem[at] = to as u8;
        self.mem[at + 1] = (to >> 8) as u8;
    }
    fn tick(&mut self) {
        self.cycle += 1;
        if self.nmi_at == Some(self.cycle) {
            self.nmi = true;
        }
    }
}

impl Bus for Sys {
    fn read(&mut self, addr: u32) -> u8 {
        self.tick();
        self.mem[addr as usize]
    }
    fn write(&mut self, addr: u32, value: u8) {
        self.tick();
        self.mem[addr as usize] = value;
    }
    fn idle(&mut self) {
        self.tick();
    }
    fn nmi_line(&self) -> bool {
        self.nmi
    }
    fn irq_line(&self) -> bool {
        self.irq
    }
}

/// Reset into emulation mode at 00:8000, then optionally switch to
/// native mode with CLC/XCE.
fn boot(native: bool) -> (Cpu, Sys) {
    let mut sys = Sys::new();
    let mut cpu = Cpu::new();
    if native {
        sys.mem[0x8000] = 0x18; // CLC
        sys.mem[0x8001] = 0xFB; // XCE
    }
    cpu.reset(&mut sys);
    assert_eq!(cpu.pc, 0x8000);
    if native {
        cpu.step(&mut sys);
        cpu.step(&mut sys);
        assert!(!cpu.e);
    }
    cpu.s = 0x01FF;
    (cpu, sys)
}

#[test]
fn nmi_is_edge_triggered() {
    let (mut cpu, mut sys) = boot(true);
    cpu.p |= flag::I; // NMI ignores I
    sys.nmi = true;
    let mut entered = 0;
    for _ in 0..200 {
        let before = cpu.pc;
        cpu.step(&mut sys);
        if cpu.pc == 0x9000 && before != 0x9000 {
            entered += 1;
        }
    }
    // The line stays high: only the rising edge counts.
    assert_eq!(entered, 1);
    // Native mode pushed PB, PCH, PCL, P.
    assert_eq!(cpu.s, 0x01FF - 4);
    assert!(cpu.p & flag::I != 0 && cpu.p & flag::D == 0);
}

#[test]
fn irq_is_level_and_masked_by_i() {
    let (mut cpu, mut sys) = boot(true);
    cpu.p |= flag::I;
    sys.irq = true;
    for _ in 0..50 {
        cpu.step(&mut sys);
    }
    assert!((0x8002..0x9000).contains(&cpu.pc), "masked IRQ taken");
    // CLI: the IRQ is taken after the following instruction.
    let at = cpu.pc as usize;
    sys.mem[at] = 0x58;
    cpu.step(&mut sys);
    cpu.step(&mut sys); // NOP still runs (polled before CLI's last cycle)
    assert_eq!(cpu.pc as usize, at + 2);
    cpu.step(&mut sys);
    assert_eq!(cpu.pc, 0xA000);
    let ret = u16::from_le_bytes([sys.mem[0x01FD], sys.mem[0x01FE]]);
    assert_eq!(ret as usize, at + 2);
}

#[test]
fn emulation_irq_pushes_b_clear() {
    let (mut cpu, mut sys) = boot(false);
    cpu.p &= !flag::I;
    sys.irq = true;
    cpu.step(&mut sys); // NOP
    cpu.step(&mut sys); // IRQ
    assert_eq!(cpu.pc, 0xC000);
    let pushed = sys.mem[0x0100 | (cpu.s as usize + 1) & 0xFF];
    assert_eq!(pushed & flag::B, 0);
    assert_eq!(cpu.s & 0xFF00, 0x0100);
}

#[test]
fn wai_wakes_on_masked_irq_without_taking_it() {
    let (mut cpu, mut sys) = boot(true);
    cpu.p |= flag::I;
    sys.mem[0x8002] = 0xCB; // WAI
    cpu.step(&mut sys);
    assert!(cpu.waiting);
    for _ in 0..10 {
        assert_eq!(cpu.step(&mut sys), 1);
    }
    assert!(cpu.waiting);
    sys.irq = true;
    cpu.step(&mut sys);
    assert!(!cpu.waiting);
    cpu.step(&mut sys);
    assert_eq!(cpu.pc, 0x8004, "resumes after WAI without vectoring");
}

#[test]
fn wai_wakes_into_unmasked_irq() {
    let (mut cpu, mut sys) = boot(true);
    cpu.p &= !flag::I;
    sys.mem[0x8002] = 0xCB;
    cpu.step(&mut sys);
    cpu.step(&mut sys);
    sys.irq = true;
    cpu.step(&mut sys);
    cpu.step(&mut sys);
    assert_eq!(cpu.pc, 0xA000);
    let ret = u16::from_le_bytes([sys.mem[0x01FD], sys.mem[0x01FE]]);
    assert_eq!(ret, 0x8003);
}

#[test]
fn stp_halts_until_reset() {
    let (mut cpu, mut sys) = boot(true);
    sys.mem[0x8002] = 0xDB;
    cpu.step(&mut sys);
    sys.irq = true;
    sys.nmi = true;
    for _ in 0..20 {
        cpu.step(&mut sys);
    }
    assert!(cpu.stopped);
    assert_eq!(cpu.pc, 0x8003);
    cpu.reset(&mut sys);
    assert!(!cpu.stopped && cpu.e);
    assert_eq!(cpu.pc, 0x8000);
}

#[test]
fn block_move_is_interruptible_between_bytes() {
    let (mut cpu, mut sys) = boot(true);
    // MVN 7E,7F at 00:8002; NMI handler at 9000 is RTI.
    sys.mem[0x8002..0x8005].copy_from_slice(&[0x54, 0x7E, 0x7F]);
    sys.mem[0x9000] = 0x40;
    for i in 0..16 {
        sys.mem[0x7F_1000 + i] = 0x40 + i as u8;
    }
    cpu.a = 15; // 16 bytes
    cpu.x = 0x1000;
    cpu.y = 0x2000;
    cpu.p &= !(flag::M | flag::X);
    sys.nmi_at = Some(sys.cycle + 7 * 5 + 3);
    let mut took_nmi_mid_move = false;
    let mut steps = 0;
    while cpu.pc != 0x8005 {
        let before = cpu.pc;
        cpu.step(&mut sys);
        if cpu.pc == 0x9000 {
            assert_eq!(before, 0x8002);
            assert_ne!(cpu.a, 0xFFFF);
            took_nmi_mid_move = true;
        }
        steps += 1;
        assert!(steps < 100);
    }
    assert!(took_nmi_mid_move);
    assert_eq!(cpu.a, 0xFFFF);
    assert_eq!((cpu.x, cpu.y, cpu.db), (0x1010, 0x2010, 0x7E));
    for i in 0..16 {
        assert_eq!(sys.mem[0x7E_2000 + i], 0x40 + i as u8);
    }
}

#[test]
fn savestate_round_trip() {
    let (mut cpu, mut sys) = boot(true);
    cpu.a = 0x1234;
    cpu.d = 0x0300;
    cpu.db = 0x7E;
    sys.irq = true;
    cpu.p &= !flag::I;
    cpu.step(&mut sys); // decides to take the IRQ next
    let mut w = Writer::new();
    cpu.save(&mut w);
    let bytes = w.buf;
    let mut copy = Cpu::new();
    copy.load(&mut Reader::new(&bytes)).unwrap();
    assert_eq!(format!("{cpu:?}"), format!("{copy:?}"));
    let mut sys2 = Sys {
        mem: sys.mem.clone(),
        cycle: sys.cycle,
        nmi: sys.nmi,
        irq: sys.irq,
        nmi_at: None,
    };
    for _ in 0..5 {
        cpu.step(&mut sys);
        copy.step(&mut sys2);
    }
    assert_eq!(format!("{cpu:?}"), format!("{copy:?}"));
    assert_eq!(cpu.pc, 0xA000 + 4);
    assert!(
        Cpu::new()
            .load(&mut Reader::new(&bytes[..bytes.len() - 1]))
            .is_err()
    );
}
