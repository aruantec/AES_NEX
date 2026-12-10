//! Idle loops: the CPU spinning until an interrupt or an event changes
//! something (`b self`, polling a variable an interrupt handler sets,
//! waiting on an RCP status bit).
//!
//! Between two points where the run loop catches up the RSP or fires an
//! event, nothing but the CPU itself changes memory or the RCP's
//! registers. So when one pass through a short loop stores nothing,
//! loads only from places whose value holds until then
//! (`Bus::stable_load`) and leaves every bit of CPU state as it found
//! it, every later pass does exactly the same — until the slice ends or
//! the Count/Compare timer fires. Those passes are not executed; their
//! cycles and retired instructions are accounted at once, which leaves
//! the machine in the state the interpreter would have reached.

use super::bus::{Bus, Probe};
use aruan_vr4300::{LoopSnapshot, Vr4300};

/// Watched pass that fails: retry after this many landings (a loop that
/// changes registers each pass: copies, counters).
const COLD_CHANGED: u32 = 16;
/// Pass that stores or reads time-varying registers.
const COLD_SPOILED: u32 = 256;
/// A watch older than this many instructions is dropped.
const MAX_PASS: u64 = 64;

struct Watch {
    head: u64,
    gpr: [u64; 32],
    snap: LoopSnapshot,
    cycles: u64,
    instret: u64,
    now: u64,
}

pub(super) struct Memo {
    watching: bool,
    watch: Watch,
    /// (loop head, landings left before it is watched again).
    cold: [(u64, u32); 64],
    /// Statistics: passes skipped.
    pub skipped: u64,
}

impl Default for Memo {
    fn default() -> Self {
        Memo {
            watching: false,
            watch: Watch {
                head: 0,
                gpr: [0; 32],
                snap: Vr4300::new().loop_snapshot(),
                cycles: 0,
                instret: 0,
                now: 0,
            },
            cold: [(0, 0); 64],
            skipped: 0,
        }
    }
}

impl Memo {
    /// Forget the current watch (an event or the RSP may change what the
    /// loop sees).
    pub(super) fn reset(&mut self, b: &mut Bus) {
        self.watching = false;
        b.probe = Probe::Off;
    }

    fn chill(&mut self, head: u64, n: u32) {
        self.cold[((head >> 2) & 63) as usize] = (head, n);
    }
}

/// The CPU just jumped back a short way to `cpu.pc`, outside a delay
/// slot. `target` is the end of the current slice.
pub(super) fn probe(cpu: &mut Vr4300, b: &mut Bus, m: &mut Memo, target: u64) {
    let head = cpu.pc;
    if m.watching {
        m.watching = false;
        let w = &m.watch;
        let spoiled = b.probe != Probe::Watching;
        b.probe = Probe::Off;
        if w.head == head && cpu.instret - w.instret <= MAX_PASS {
            if spoiled {
                m.chill(head, COLD_SPOILED);
                return;
            }
            let mut count = None;
            if cpu.loop_snapshot() != w.snap {
                // A spin that counts its passes (a CPU load meter).
                count = counting_loop(cpu, b, head).filter(|c| {
                    let mut g = w.gpr;
                    g[c.reg] = c.apply(g[c.reg], 1);
                    if g != cpu.gpr {
                        return false;
                    }
                    let now = cpu.gpr[c.reg];
                    cpu.gpr[c.reg] = w.gpr[c.reg];
                    let same = cpu.loop_snapshot() == w.snap;
                    cpu.gpr[c.reg] = now;
                    same
                });
                if count.is_none() {
                    m.chill(head, COLD_CHANGED);
                    return;
                }
            }
            let period = cpu.cycles - w.cycles;
            debug_assert_eq!(period, b.now - w.now);
            let instrs = cpu.instret - w.instret;
            let room = (target - 1)
                .saturating_sub(b.now)
                .min(cpu.cycles_to_timer().saturating_sub(1));
            let n = room / period;
            if n > 0 {
                cpu.skip(n * period, n * instrs);
                b.now += n * period;
                m.skipped += n;
                if let Some(c) = count {
                    cpu.gpr[c.reg] = c.apply(cpu.gpr[c.reg], n);
                }
            }
            return;
        }
        if w.head != head {
            let h = w.head;
            m.chill(h, COLD_CHANGED);
        }
    }
    let c = &mut m.cold[((head >> 2) & 63) as usize];
    if c.0 == head && c.1 > 0 {
        c.1 -= 1;
        return;
    }
    m.watch = Watch {
        head,
        gpr: cpu.gpr,
        snap: cpu.loop_snapshot(),
        cycles: cpu.cycles,
        instret: cpu.instret,
        now: b.now,
    };
    m.watching = true;
    b.probe = Probe::Watching;
}

/// The register a counting spin adds to each pass.
struct Counter {
    reg: usize,
    imm: u64,
    /// DADDIU (64-bit) rather than ADDIU (32-bit, sign-extended).
    wide: bool,
}

impl Counter {
    /// The register after `n` more passes.
    fn apply(&self, v: u64, n: u64) -> u64 {
        let d = self.imm.wrapping_mul(n);
        if self.wide {
            v.wrapping_add(d)
        } else {
            (v as u32).wrapping_add(d as u32) as i32 as i64 as u64
        }
    }
}

/// The loop at `head` is `b self` (BEQ r0, r0 or J to itself) with an
/// ADDIU / DADDIU of a register to itself in the delay slot: it ends
/// only by an interrupt, and every pass adds the same constant (neither
/// instruction traps; the caller checks one pass did exactly that).
fn counting_loop(cpu: &Vr4300, b: &mut Bus, head: u64) -> Option<Counter> {
    let pa = cpu.virt_to_phys(head)?;
    if pa as usize + 8 > crate::n64::mem::RDRAM_SIZE {
        return None;
    }
    let br = b.read_word(pa);
    let ds = b.read_word(pa + 4);
    let jump_self = 0x0800_0000 | ((head as u32 >> 2) & 0x03FF_FFFF);
    if br != 0x1000_FFFF && br != jump_self {
        return None;
    }
    let (op, rs, rt) = (ds >> 26, (ds >> 21) & 31, (ds >> 16) & 31);
    if rs != rt || rt == 0 || (op != 0x09 && op != 0x19) {
        return None;
    }
    Some(Counter {
        reg: rt as usize,
        imm: ds as i16 as i64 as u64,
        wide: op == 0x19,
    })
}

#[cfg(test)]
mod tests {
    use crate::n64::N64;

    /// A machine running `code` from RDRAM 0x1000 (KSEG0), interrupts
    /// masked.
    fn machine(code: &[u32], skip: bool) -> N64 {
        let mut n = N64::from_bytes(crate::n64::cart::test_image(0x101000)).unwrap();
        for (i, w) in code.iter().enumerate() {
            let a = 0x1000 + i * 4;
            n.bus.rdram.mem[a..a + 4].copy_from_slice(&w.to_be_bytes());
        }
        n.cpu.pc = 0xFFFF_FFFF_8000_1000;
        n.cpu.next_pc = n.cpu.pc + 4;
        n.cpu.delay_slot = false;
        n.idle_skip = skip;
        n
    }

    /// Skipping gives the machine state executing gives, and skips.
    fn same_with_and_without(code: &[u32], expect_skips: bool) {
        let mut a = machine(code, false);
        let mut b = machine(code, true);
        for _ in 0..3 {
            a.run_frame();
            b.run_frame();
        }
        assert_eq!(a.cpu.gpr, b.cpu.gpr);
        assert_eq!(a.cpu.pc, b.cpu.pc);
        assert_eq!(a.save_state(), b.save_state());
        // The recompiler skips the simplest loops itself.
        let skipped = b.idle.skipped + b.cpu.jit_stats().idle_passes;
        assert_eq!(skipped > 0, expect_skips, "skipped {skipped}");
    }

    #[test]
    fn spin_loop_is_skipped_exactly() {
        // b self; nop
        same_with_and_without(&[0x1000_FFFF, 0], true);
    }

    #[test]
    fn counting_spin_is_skipped_exactly() {
        // b self; addiu a0, a0, 3
        same_with_and_without(&[0x1000_FFFF, 0x2484_0003], true);
        // j self; daddiu v1, v1, -1
        same_with_and_without(&[0x0800_0400, 0x6463_FFFF], true);
    }

    #[test]
    fn polling_memory_is_skipped_exactly() {
        // lui t0, 0x8000; loop: lw t1, 0x100(t0); beq t1, zero, loop; nop
        same_with_and_without(&[0x3C08_8000, 0x8D09_0100, 0x1120_FFFE, 0], true);
    }

    #[test]
    fn loops_that_change_state_run() {
        // loop: addiu t2, t2, 1; bne t2, zero, loop; sll t3, t2, 1
        same_with_and_without(&[0x254A_0001, 0x1540_FFFE, 0x000A_5840], false);
        // A store in the loop body.
        // lui t0, 0x8000; loop: sw t1, 0x200(t0); b loop; addiu t1, t1, 1
        same_with_and_without(&[0x3C08_8000, 0xAD09_0200, 0x1000_FFFE, 0x2529_0001], false);
    }
}
