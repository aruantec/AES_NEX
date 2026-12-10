//! Straight-line blocks of microcode with pre-selected handlers, and the
//! cycle model evaluated once per block and entry state.
//!
//! A block starts at any PC outside a delay slot and runs to the delay
//! slot of the first branch, to a COP0 write or BREAK (they may start a
//! DMA or halt the RSP), or to `MAX_LEN` instructions.
//!
//! The cycle model (`timing.rs`) of a block depends on the pipeline state
//! at entry only through a handful of values: whether the first
//! instruction dual-issues with the one before, whether it follows a
//! delay slot, the distance to the last DMEM load, and how far from ready
//! the registers read in the block's first cycles are (a register the
//! block reads only after it is sure to have spent `slack` cycles can't
//! stall it when it becomes ready within `slack`). Those values form a
//! key; for each key seen the block is run through the same model once
//! (`Memo`), and entering the block again applies the stored issue
//! cycles and register ready times instead of modeling each instruction.
//!
//! Each memo also gets compiled code (`jit.rs`, a "variant"). After a
//! variant the model's state that the next block's key reads is often
//! fixed by the variant alone; then the variant links straight to the
//! next block's variant for that key, and runs of microcode execute
//! without returning here (`Blocks::link`). Blocks and variants are found
//! again by content when microcode is uploaded anew.

// Without a compiler the linking side goes unused.
#![cfg_attr(
    not(all(target_arch = "x86_64", any(windows, target_os = "linux"))),
    allow(dead_code)
)]

use super::timing::{self, Info, Lead, Timing};
use super::{RcpCtx, Rsp};
use std::collections::HashMap;

/// C ABI so compiled blocks can call them too.
pub type Handler = extern "C" fn(&mut Rsp, u32, u32, &mut RcpCtx);

/// Longest block in instructions.
const MAX_LEN: usize = 64;
/// Cycle-model results kept per block.
const MEMOS: usize = 4;
/// Key bits per register.
const KEY_BITS: u32 = 3;
/// Registers that fit the key after its four state bits.
const MAX_KEYS: usize = 20;

#[derive(Clone, Copy)]
pub struct Op {
    pub f: Handler,
    pub w: u32,
}

/// A register whose ready time at entry can delay the block.
#[derive(Clone, Copy)]
struct KeyReg {
    vector: bool,
    r: u8,
    /// Cycles the block spends at least before it first reads `r`.
    slack: u8,
}

/// A jump from one compiled variant straight into another: taken when
/// the block ends at `pc` and `generation` is still current.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Link {
    pub generation: u64,
    pub body: u64,
    pub pc: u32,
}

const NO_LINK: Link = Link {
    generation: u64::MAX,
    body: 0,
    pc: u32::MAX,
};

/// The cycle model's result for one entry key, and the block compiled
/// for it (a variant). The linked fields lead: compiled code reads them.
#[repr(C)]
pub struct Memo {
    pub links: [Link; 2],
    /// Compiled variant (0 = none), and its entry that first checks the
    /// key's register distances.
    pub code: u64,
    pub guarded: u64,
    /// Issue cycle of the last instruction.
    pub total: u32,
    /// Every instruction starts, and every SP register read and COP0
    /// write issues, before this many cycles after entry (the run window
    /// and the next DMA event must lie beyond it: then no DMA row
    /// completes while compiled code runs, and IMEM stays as it was).
    pub budget: u32,
    key: u64,
    /// Issue cycle of each instruction, relative to the entry `last`.
    pub at: Box<[u32]>,
    /// Ready times of the registers the block writes (relative).
    gw: Box<[(u8, u32)]>,
    vw: Box<[(u8, u32)]>,
    mem_load: Option<u32>,
    can_lead: bool,
    exit_lead: Lead,
    exit_after_delay: bool,
    /// Registers whose ready time after the block follows from the block
    /// and this memo alone: written, read (an unkeyed read was ready by
    /// the time it was read, a keyed one is known), or any once the
    /// block outlasts the longest latency. Likewise the distance to the
    /// last DMEM load.
    gknown: u32,
    vknown: u32,
    lm_known: bool,
}

impl Memo {
    /// After compiled code ran this variant last (its ready times are
    /// stored already): the rest of the model's state.
    #[inline(always)]
    pub fn apply_exit(&self, last: u64, t: &mut Timing) {
        t.last = last;
        t.prev = self.exit_lead;
        t.prev_can_lead = self.can_lead;
        t.after_delay = self.exit_after_delay;
    }

    /// Leave `t` as modeling the block from an entry `last` of `base`
    /// would.
    #[inline(always)]
    pub fn apply(&self, base: u64, t: &mut Timing) {
        for &(r, off) in self.gw.iter() {
            t.gready[(r & 63) as usize] = base + off as u64;
        }
        for &(r, off) in self.vw.iter() {
            t.vready[(r & 63) as usize] = base + off as u64;
        }
        if let Some(off) = self.mem_load {
            t.last_mem_load = base + off as u64;
        }
        t.last = base + self.total as u64;
        t.prev = self.exit_lead;
        t.prev_can_lead = self.can_lead;
        t.after_delay = self.exit_after_delay;
    }
}

pub struct Block {
    pc: u32,
    /// IMEM bytes `scan` covered: equal bytes at the same PC give the
    /// same block, so blocks are reused when microcode comes back.
    scan: Box<[u8]>,
    /// `Rsp::imem_gen` when the block last matched IMEM.
    checked: u64,
    bytes: Box<[u8]>,
    pub ops: Box<[Op]>,
    pub infos: Box<[Info]>,
    keys: Box<[KeyReg]>,
    /// The distance to the last DMEM load at entry can matter.
    lm_key: bool,
    gwrites: u32,
    vwrites: u32,
    /// Registers read anywhere in the block, and those in the key.
    greads: u32,
    vreads: u32,
    gkeys: u32,
    vkeys: u32,
    has_load: bool,
    polls: bool,
    exit_lead: Lead,
    exit_after_delay: bool,
    /// Boxed: compiled code holds their addresses.
    #[allow(clippy::vec_box)]
    pub memos: Vec<Box<Memo>>,
    next_memo: usize,
}

// --- handlers -------------------------------------------------------------

extern "C" fn prim<const OP: u32>(r: &mut Rsp, w: u32, pc: u32, ctx: &mut RcpCtx) {
    r.exec_with(OP, w & 63, w, pc, ctx)
}

extern "C" fn spec<const F: u32>(r: &mut Rsp, w: u32, pc: u32, ctx: &mut RcpCtx) {
    r.exec_with(0, F, w, pc, ctx)
}

extern "C" fn vop<const F: u32, const E: u32>(r: &mut Rsp, w: u32, _pc: u32, _ctx: &mut RcpCtx) {
    r.vu.exec_with_e(F, E, w)
}

macro_rules! vrow {
    ($f:literal) => {
        [
            vop::<$f, 0> as Handler,
            vop::<$f, 1>,
            vop::<$f, 2>,
            vop::<$f, 3>,
            vop::<$f, 4>,
            vop::<$f, 5>,
            vop::<$f, 6>,
            vop::<$f, 7>,
            vop::<$f, 8>,
            vop::<$f, 9>,
            vop::<$f, 10>,
            vop::<$f, 11>,
            vop::<$f, 12>,
            vop::<$f, 13>,
            vop::<$f, 14>,
            vop::<$f, 15>,
        ]
    };
}

macro_rules! vtable {
    ($($f:literal)*) => {
        [$(vrow!($f),)*]
    };
}

macro_rules! table {
    ($f:ident) => {
        table!($f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
            24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46
            47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    };
    ($f:ident; $($n:literal)*) => {
        [$($f::<$n> as Handler,)*]
    };
}

static PRIM: [Handler; 64] = table!(prim);
static SPEC: [Handler; 64] = table!(spec);
/// Vector ops by function and element.
static VOP: [[Handler; 16]; 64] = vtable!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
    21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50
    51 52 53 54 55 56 57 58 59 60 61 62 63);

/// The handler executing instruction word `w`.
pub fn handler(w: u32) -> Handler {
    let op = w >> 26;
    let f = (w & 63) as usize;
    if op == 0 {
        SPEC[f]
    } else if op == 18 && w & (1 << 25) != 0 {
        VOP[f][((w >> 21) & 15) as usize]
    } else {
        PRIM[op as usize]
    }
}

// --- building -------------------------------------------------------------

fn word(imem: &[u8; 4096], a: u32) -> u32 {
    let a = a as usize;
    u32::from_be_bytes(imem[a..a + 4].try_into().unwrap())
}

/// Reads of the SP registers: they sync the DMA engine to their issue
/// cycle and otherwise only write a scalar register.
pub fn sp_read(w: u32) -> bool {
    w >> 26 == 16 && (w >> 21) & 31 == 0 && (w >> 11) & 15 < 8
}

/// COP0 writes (they may start a DMA, halt the RSP or reach the RDP).
pub fn cop0_write(w: u32) -> bool {
    w >> 26 == 16 && (w >> 21) & 31 == 4
}

fn is_break(w: u32) -> bool {
    w >> 26 == 0 && w & 63 == 0x0D
}

/// COP0 writes and BREAK end a block (after them).
fn ends_block(w: u32) -> bool {
    cop0_write(w) || is_break(w)
}

fn lead(i: &Info) -> Lead {
    Lead {
        vdst: i.vdst,
        flags: i.flags,
        ctrl: i.ctrl,
    }
}

fn read_masks(i: &Info) -> (u32, u32) {
    (i.gsrc & !1, i.vsrc)
}

fn write_masks(i: &Info) -> (u32, u32) {
    let g = if i.gdst != 0 { 1u32 << i.gdst } else { 0 };
    (g, i.vdst)
}

impl Block {
    /// The instructions a block at `pc` spans (before `analyze` may cut
    /// it); they decide everything about the block.
    pub fn scan(pc: u32, imem: &[u8; 4096]) -> Vec<Info> {
        let mut infos: Vec<Info> = Vec::new();
        let mut a = pc;
        while infos.len() < MAX_LEN && a < 0x1000 {
            let info = timing::decode(word(imem, a));
            if info.flags & timing::BRANCH != 0 {
                // The branch and its delay slot go in together; a branch
                // in the delay slot or past the end of IMEM is left to
                // the interpreter.
                if a + 4 >= 0x1000 || infos.len() + 2 > MAX_LEN {
                    break;
                }
                let slot = timing::decode(word(imem, a + 4));
                if slot.flags & timing::BRANCH != 0 {
                    break;
                }
                infos.push(info);
                infos.push(slot);
                break;
            }
            infos.push(info);
            a += 4;
            if ends_block(info.word) {
                break;
            }
        }
        infos
    }

    /// The block starting at `pc` (outside a delay slot) from its `scan`. An empty
    /// block means: interpret this instruction on its own.
    pub fn from_scan(pc: u32, imem: &[u8; 4096], mut infos: Vec<Info>) -> Block {
        let start = pc as usize;
        let mut b = Block {
            pc,
            scan: imem[start..start + 4 * infos.len()].into(),
            checked: u64::MAX,
            bytes: Box::new([]),
            ops: Box::new([]),
            infos: Box::new([]),
            keys: Box::new([]),
            lm_key: false,
            gwrites: 0,
            vwrites: 0,
            greads: 0,
            vreads: 0,
            gkeys: 0,
            vkeys: 0,
            has_load: false,
            polls: false,
            exit_lead: Lead::default(),
            exit_after_delay: false,
            memos: Vec::new(),
            next_memo: 0,
        };
        let keep = Self::analyze(pc, &infos, &mut b);
        if keep < infos.len() {
            infos.truncate(keep);
            Self::analyze(pc, &infos, &mut b);
        }
        let n = infos.len();
        b.bytes = imem[start..start + 4 * n].into();
        b.ops = infos
            .iter()
            .map(|i| Op {
                f: handler(i.word),
                w: i.word,
            })
            .collect();
        b.polls = infos
            .iter()
            .any(|i| sp_read(i.word) && (i.word >> 11) & 15 >= 4);
        if let Some(last) = infos.last() {
            b.exit_lead = lead(last);
            b.exit_after_delay = n >= 2 && infos[n - 2].flags & timing::BRANCH != 0;
        }
        b.infos = infos.into_boxed_slice();
        b
    }

    /// Fill in the key description and write sets; returns how many
    /// instructions fit `MAX_KEYS` key registers.
    fn analyze(pc: u32, infos: &[Info], b: &mut Block) -> usize {
        // Cycles spent at least up to and including each instruction,
        // the minimum over the four (paired, after-delay) entry states.
        let n = infos.len();
        let mut slack = vec![u32::MAX; n];
        for combo in 0..4u32 {
            let paired0 = combo & 1 != 0;
            let target0 = combo & 2 != 0;
            let mut sum = 0u32;
            let mut can_lead = false;
            for (k, info) in infos.iter().enumerate() {
                let delay = k > 0 && infos[k - 1].flags & timing::BRANCH != 0;
                let paired = if k == 0 {
                    paired0
                } else {
                    can_lead && !delay && timing::pairs(&lead(&infos[k - 1]), info)
                };
                sum += (!paired) as u32 + (k == 0 && target0) as u32;
                slack[k] = slack[k].min(sum);
                can_lead = !paired
                    && !delay
                    && info.flags & timing::BRANCH == 0
                    && !(k == 0 && target0 && pc & 7 != 0);
            }
        }
        let mut keys = Vec::new();
        let (mut gw, mut vw) = (0u32, 0u32);
        let mut lm_key = false;
        let mut loaded = false;
        let mut has_load = false;
        let mut keep = n;
        for (k, info) in infos.iter().enumerate() {
            // Before the cycle model's first stall check the block has
            // spent `slack[k]` cycles minus this instruction's own one.
            let s = slack[k];
            let (gr, vr) = read_masks(info);
            let mut fresh = Vec::new();
            let mut m = gr & !gw;
            while m != 0 {
                let r = m.trailing_zeros();
                m &= m - 1;
                if s < 3 {
                    fresh.push(KeyReg {
                        vector: false,
                        r: r as u8,
                        slack: s as u8,
                    });
                }
            }
            let mut m = vr & !vw;
            while m != 0 {
                let r = m.trailing_zeros();
                m &= m - 1;
                if s < 4 {
                    fresh.push(KeyReg {
                        vector: true,
                        r: r as u8,
                        slack: s as u8,
                    });
                }
            }
            // Registers read again later already sit in the key.
            fresh.retain(|f| {
                !keys
                    .iter()
                    .any(|x: &KeyReg| x.vector == f.vector && x.r == f.r)
            });
            if keys.len() + fresh.len() > MAX_KEYS {
                // Cut before this instruction (and before a branch whose
                // delay slot this is).
                keep = if k > 0 && infos[k - 1].flags & timing::BRANCH != 0 {
                    k - 1
                } else {
                    k
                };
                break;
            }
            keys.extend(fresh);
            if info.flags & timing::STORE != 0 && !loaded && s <= 2 {
                lm_key = true;
            }
            if info.flags & timing::LOAD != 0 {
                loaded = true;
                has_load = true;
            }
            let (g, v) = write_masks(info);
            gw |= g;
            vw |= v;
        }
        b.gkeys = keys
            .iter()
            .filter(|k| !k.vector)
            .fold(0, |m, k| m | 1 << k.r);
        b.vkeys = keys
            .iter()
            .filter(|k| k.vector)
            .fold(0, |m, k| m | 1 << k.r);
        b.greads = infos.iter().fold(0, |m, i| m | read_masks(i).0);
        b.vreads = infos.iter().fold(0, |m, i| m | read_masks(i).1);
        b.keys = keys.into_boxed_slice();
        b.lm_key = lm_key;
        b.gwrites = gw & !1;
        b.vwrites = vw;
        b.has_load = has_load;
        keep
    }

    /// The block still matches IMEM.
    #[inline(always)]
    pub fn valid(&self, imem: &[u8; 4096]) -> bool {
        let s = self.pc as usize;
        imem[s..s + self.bytes.len()] == self.bytes[..]
    }

    /// Instructions `k..` still match IMEM.
    pub fn valid_from(&self, k: usize, imem: &[u8; 4096]) -> bool {
        let s = self.pc as usize + 4 * k;
        imem[s..self.pc as usize + self.bytes.len()] == self.bytes[4 * k..]
    }

    // --- the cycle model ----------------------------------------------

    #[inline(always)]
    fn key(&self, t: &Timing) -> u64 {
        let paired0 = t.prev_can_lead && timing::pairs(&t.prev, &self.infos[0]);
        let mut key = paired0 as u64 | (t.after_delay as u64) << 1;
        if self.lm_key {
            key |= t.last.wrapping_sub(t.last_mem_load).min(3) << 2;
        }
        let mut sh = 4;
        for kr in self.keys.iter() {
            let ready = if kr.vector {
                t.vready[(kr.r & 63) as usize]
            } else {
                t.gready[(kr.r & 63) as usize]
            };
            let d = ready.saturating_sub(t.last);
            let d = if d > kr.slack as u64 { d } else { 0 };
            key |= d.min(7) << sh;
            sh += KEY_BITS;
        }
        key
    }

    /// Run the cycle model for entry `key` (memo not yet stored).
    #[cold]
    #[inline(never)]
    fn model(&self, key: u64) -> Box<Memo> {
        const BASE: u64 = 64;
        let mut t = Timing {
            last: BASE,
            after_delay: key & 2 != 0,
            last_mem_load: BASE - ((key >> 2) & 3).max(if self.lm_key { 0 } else { 3 }),
            ..Timing::default()
        };
        for (i, kr) in self.keys.iter().enumerate() {
            let d = (key >> (4 + KEY_BITS * i as u32)) & 7;
            if kr.vector {
                t.vready[kr.r as usize] = BASE + d;
            } else {
                t.gready[kr.r as usize] = BASE + d;
            }
        }
        let mut at = Vec::with_capacity(self.infos.len());
        for (k, info) in self.infos.iter().enumerate() {
            let pc = (self.pc + 4 * k as u32) & 0xFFC;
            if k == 0 {
                t.issue_paired(info, pc, false, key & 1 != 0);
            } else {
                let delay = self.infos[k - 1].flags & timing::BRANCH != 0;
                t.issue(info, pc, delay);
            }
            at.push((t.last - BASE) as u32);
        }
        let list = |mask: u32, ready: &[u64; 64]| -> Box<[(u8, u32)]> {
            let mut v = Vec::new();
            let mut m = mask;
            while m != 0 {
                let r = m.trailing_zeros();
                m &= m - 1;
                v.push((r as u8, (ready[r as usize] - BASE) as u32));
            }
            v.into_boxed_slice()
        };
        let n = at.len();
        let total = at[n - 1];
        Box::new(Memo {
            links: [NO_LINK; 2],
            code: 0,
            guarded: 0,
            total,
            budget: self.budget(&at),
            key,
            at: at.into_boxed_slice(),
            gw: list(self.gwrites, &t.gready),
            vw: list(self.vwrites, &t.vready),
            mem_load: self.has_load.then(|| (t.last_mem_load - BASE) as u32),
            can_lead: t.prev_can_lead,
            exit_lead: self.exit_lead,
            exit_after_delay: self.exit_after_delay,
            gknown: if total >= 3 {
                !0
            } else {
                self.gwrites | self.greads
            },
            vknown: if total >= 4 {
                !0
            } else {
                self.vwrites | self.vreads
            },
            lm_known: self.has_load || self.lm_key || total >= 3,
        })
    }

    fn budget(&self, at: &[u32]) -> u32 {
        let n = at.len();
        let mut b = if n >= 2 { at[n - 2] } else { 0 };
        for (k, i) in self.infos.iter().enumerate() {
            if sp_read(i.word) || cop0_write(i.word) {
                b = b.max(at[k]);
            }
        }
        b
    }

    /// Store a new memo; true if it replaced (freed) another.
    fn store(&mut self, m: Box<Memo>) -> (usize, bool) {
        if self.memos.len() < MEMOS {
            self.memos.push(m);
            (self.memos.len() - 1, false)
        } else {
            let i = self.next_memo;
            self.next_memo = (i + 1) % MEMOS;
            self.memos[i] = m;
            (i, true)
        }
    }

    /// Whether compiled code must return after this block (it reaches
    /// outside the RSP or halts).
    pub fn ends_chain(&self) -> bool {
        self.infos.last().is_some_and(|i| is_break(i.word))
    }

    /// Ends in a COP0 write: compiled code rechecks its limits after it.
    pub fn ends_in_write(&self) -> bool {
        self.infos.last().is_some_and(|i| cop0_write(i.word))
    }

    /// Reads SP status: maybe the head of a poll loop.
    #[inline(always)]
    pub fn polls(&self) -> bool {
        self.polls
    }

    #[inline(always)]
    pub fn memos_at(&self, memo: usize, k: usize) -> u64 {
        self.memos[memo].at[k] as u64
    }

    /// Leave `t` as modeling the whole block from its entry state would.
    #[inline(always)]
    pub fn apply(&self, memo: usize, t: &mut Timing) {
        self.memos[memo].apply(t.last, t);
    }

    /// Model instructions `..k` one by one (leaving a block early).
    pub fn issue_prefix(&self, k: usize, t: &mut Timing) {
        for (i, info) in self.infos[..k].iter().enumerate() {
            let pc = (self.pc + 4 * i as u32) & 0xFFC;
            let delay = i > 0 && self.infos[i - 1].flags & timing::BRANCH != 0;
            t.issue(info, pc, delay);
        }
    }
}

/// Blocks built so far, found by start PC (the current one per IMEM
/// word) and by content (microcode uploaded again reuses its blocks,
/// cycle-model memos and compiled code).
#[derive(Default)]
pub struct Blocks {
    /// Arena index per IMEM word (`NONE` = none yet).
    slots: Vec<u32>,
    /// Boxed: memos inside must not move.
    #[allow(clippy::vec_box)]
    pub arena: Vec<Box<Block>>,
    by_content: HashMap<u64, Vec<u32>>,
    /// Links carry this; it changes whenever a link target may have gone
    /// stale (IMEM changed, a memo was replaced, the cache was cleared).
    pub link_gen: u64,
    imem_gen_seen: u64,
    /// The last variant compiled code finished (for linking to the next
    /// block) and the `link_gen` it was valid under.
    pub link_from: Option<(*mut Memo, u64)>,
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    pub jit: Option<super::jit::Jit>,
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    jit_tried: bool,
    /// Code space ran out: start over before the next block.
    full: bool,
}

// SAFETY: the raw memo pointer in `link_from` points into `arena`,
// which the cache owns; it moves between threads only with it.
unsafe impl Send for Blocks {}

const NONE: u32 = u32::MAX;
/// Blocks kept before the cache starts over.
const MAX_BLOCKS: usize = 1 << 15;

fn content_hash(pc: u32, bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ pc as u64;
    for c in bytes.chunks_exact(4) {
        let w = u32::from_ne_bytes(c.try_into().unwrap()) as u64;
        h = (h ^ w).wrapping_mul(0x100_0000_01B3).rotate_left(29);
    }
    h
}

impl Blocks {
    /// Arena index of the block starting at `pc` for the current IMEM.
    #[inline(always)]
    pub fn get(&mut self, pc: u32, imem: &[u8; 4096], generation: u64) -> usize {
        if generation != self.imem_gen_seen || self.full {
            self.imem_changed(generation);
        }
        let slot = (pc >> 2) as usize & 1023;
        if let Some(&i) = self.slots.get(slot)
            && i != NONE
        {
            let b = &mut self.arena[i as usize];
            if b.checked == generation {
                return i as usize;
            }
            if b.valid(imem) {
                b.checked = generation;
                return i as usize;
            }
        }
        let i = self.find(slot, pc, imem);
        self.arena[i].checked = generation;
        i
    }

    #[cold]
    fn imem_changed(&mut self, generation: u64) {
        self.imem_gen_seen = generation;
        self.link_gen += 1;
        if self.full {
            self.full = false;
            self.clear();
        }
    }

    #[cold]
    #[inline(never)]
    fn find(&mut self, slot: usize, pc: u32, imem: &[u8; 4096]) -> usize {
        if self.slots.is_empty() {
            self.slots = vec![NONE; 1024];
        }
        let infos = Block::scan(pc, imem);
        let start = pc as usize;
        let bytes = &imem[start..start + 4 * infos.len()];
        let h = content_hash(pc, bytes);
        if let Some(list) = self.by_content.get(&h) {
            for &i in list {
                let b = &self.arena[i as usize];
                if b.pc == pc && b.scan[..] == *bytes {
                    self.slots[slot] = i;
                    return i as usize;
                }
            }
        }
        if self.arena.len() >= MAX_BLOCKS {
            self.clear();
        }
        let b = Box::new(Block::from_scan(pc, imem, infos));
        let i = self.arena.len() as u32;
        self.arena.push(b);
        self.by_content.entry(h).or_default().push(i);
        self.slots[slot] = i;
        i as usize
    }

    /// Forget every block (and its code).
    fn clear(&mut self) {
        self.arena.clear();
        self.by_content.clear();
        self.slots.fill(NONE);
        self.link_gen += 1;
        self.link_from = None;
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        if let Some(j) = self.jit.as_mut() {
            j.reset();
        }
    }

    /// The memo of block `i` for the entry state `t` (modeled and
    /// compiled now if new).
    #[inline(always)]
    pub fn memo(&mut self, i: usize, t: &Timing) -> usize {
        let b = &self.arena[i];
        let key = b.key(t);
        if let Some(m) = b.memos.iter().position(|m| m.key == key) {
            return m;
        }
        self.new_memo(i, key)
    }

    #[cold]
    #[inline(never)]
    fn new_memo(&mut self, i: usize, key: u64) -> usize {
        #[allow(unused_mut)]
        let mut m = self.arena[i].model(key);
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        self.compile(i, &mut m);
        let (k, replaced) = self.arena[i].store(m);
        if replaced {
            // Links into the old memo's code must not be followed.
            self.link_gen += 1;
            self.link_from = None;
        }
        k
    }

    /// Compile the variant of block `i` for memo `m`.
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    fn compile(&mut self, i: usize, m: &mut Box<Memo>) {
        if !self.jit_tried {
            self.jit_tried = true;
            self.jit = super::jit::Jit::new();
        }
        let b = &self.arena[i];
        let Some(jit) = self.jit.as_mut() else { return };
        if b.infos.is_empty() {
            return;
        }
        let words: Vec<u32> = b.infos.iter().map(|i| i.word).collect();
        let var = &mut **m as *mut Memo as u64;
        let writes = (&m.gw[..], &m.vw[..], m.mem_load);
        let end = if b.ends_chain() {
            super::jit::End::Stop
        } else if b.ends_in_write() {
            super::jit::End::Recheck
        } else {
            super::jit::End::Link
        };
        let guards: Vec<super::jit::Guard> = b
            .keys
            .iter()
            .enumerate()
            .map(|(k, kr)| super::jit::Guard {
                vector: kr.vector,
                r: kr.r,
                slack: kr.slack,
                expected: ((m.key >> (4 + KEY_BITS * k as u32)) & 7) as u8,
            })
            .collect();
        match jit.body(b.pc, &words, &m.at, m.budget, end, var, writes, &guards) {
            Some((guarded, code)) => {
                m.guarded = guarded;
                m.code = code;
            }
            None => self.full = true,
        }
    }

    /// Let the variant that just finished jump straight to memo `to` of
    /// block `i` (at `pc`) next time — if that memo follows from the
    /// finished variant alone (its key's inputs are known after it).
    pub fn link(&mut self, pc: u32, i: usize, to: usize) {
        let Some((from, g)) = self.link_from.take() else {
            return;
        };
        let b = &self.arena[i];
        let body = b.memos[to].code;
        if g != self.link_gen || body == 0 {
            return;
        }
        // SAFETY: `from` is alive: `link_gen` is unchanged since it was
        // recorded, and replacing or dropping a memo changes it.
        let f = unsafe { &mut *from };
        if b.lm_key && !f.lm_known {
            return;
        }
        // Key registers the source can't vouch for are checked on entry.
        let body = if b.gkeys & !f.gknown != 0 || b.vkeys & !f.vknown != 0 {
            b.memos[to].guarded
        } else {
            body
        };
        let links = &mut f.links;
        let lg = self.link_gen;
        let s = links
            .iter()
            .position(|l| l.pc == pc || l.generation != lg)
            .unwrap_or((pc as usize >> 2) & 1);
        links[s] = Link {
            generation: lg,
            body,
            pc,
        };
    }
}
