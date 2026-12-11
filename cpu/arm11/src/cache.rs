//! Decoded-block cache.
//!
//! A block is a straight-line run of decoded instructions starting at a
//! key address (bit 0 = Thumb) and never crossing a 4 KiB page. Blocks
//! are looked up through a small direct-mapped table in front of a hash
//! map. Every page holding cached code has a bit in `code_bits`, which
//! the store paths test to catch self-modifying code.
//!
//! Invalidation is deferred: requests are queued and applied by
//! `apply_pending` between blocks, so the block being executed is never
//! freed under the interpreter.

use std::collections::HashMap;

/// One decoded instruction: the encoding (ARM, or the ARM equivalent of
/// a Thumb instruction), the handler kind and the condition (14 = always).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Inst {
    pub op: u32,
    pub kind: u8,
    pub cond: u8,
}

struct Block {
    key: u32,
    insts: Box<[Inst]>,
    /// Compiled code (recompiler), 0 = none.
    code: u64,
}

const FAST_BITS: u32 = 12;
const FAST_SIZE: usize = 1 << FAST_BITS;

pub(crate) struct Cache {
    /// Direct-mapped (key, slot + 1); slot + 1 = 0 is empty.
    fast: Box<[(u32, u32)]>,
    map: HashMap<u32, u32>,
    blocks: Vec<Option<Block>>,
    free: Vec<u32>,
    /// Page number -> slots of blocks in that page.
    pages: HashMap<u32, Vec<u32>>,
    /// One bit per 4 KiB page of the address space: holds cached code.
    code_bits: Box<[u64]>,
    pending: Vec<u32>,
    pending_all: bool,
    /// Self-modifying-code detection on stores.
    pub smc: bool,
    /// Keys of blocks dropped since the recompiler last looked, and
    /// whether everything was dropped (`take_dropped`).
    dropped: Vec<u32>,
    dropped_all: bool,
}

#[inline(always)]
fn hash(key: u32) -> usize {
    ((key >> 1) ^ (key >> (FAST_BITS + 1))) as usize & (FAST_SIZE - 1)
}

impl Cache {
    pub fn new() -> Self {
        Cache {
            fast: vec![(0, 0); FAST_SIZE].into_boxed_slice(),
            map: HashMap::new(),
            blocks: Vec::new(),
            free: Vec::new(),
            pages: HashMap::new(),
            code_bits: vec![0u64; 1 << 14].into_boxed_slice(),
            pending: Vec::new(),
            pending_all: false,
            smc: true,
            dropped: Vec::new(),
            dropped_all: false,
        }
    }

    #[inline(always)]
    pub fn lookup(&mut self, key: u32) -> Option<usize> {
        let h = hash(key);
        let (k, s) = self.fast[h];
        if s != 0 && k == key {
            return Some(s as usize - 1);
        }
        let s = *self.map.get(&key)?;
        self.fast[h] = (key, s + 1);
        Some(s as usize)
    }

    /// Pointer and length of a block's instructions.
    #[inline(always)]
    pub fn block(&self, slot: usize) -> (*const Inst, usize) {
        let b = self.blocks[slot].as_ref().expect("live block");
        (b.insts.as_ptr(), b.insts.len())
    }

    pub fn insert(&mut self, key: u32, insts: Vec<Inst>) -> usize {
        let block = Block {
            key,
            insts: insts.into_boxed_slice(),
            code: 0,
        };
        let slot = match self.free.pop() {
            Some(s) => {
                self.blocks[s as usize] = Some(block);
                s
            }
            None => {
                self.blocks.push(Some(block));
                (self.blocks.len() - 1) as u32
            }
        };
        self.map.insert(key, slot);
        self.fast[hash(key)] = (key, slot + 1);
        let page = key >> 12;
        self.pages.entry(page).or_default().push(slot);
        self.code_bits[(page >> 6) as usize] |= 1 << (page & 63);
        slot as usize
    }

    /// Start address and length of a block (recompiler).
    pub fn key_len(&self, slot: usize) -> (u32, usize) {
        let b = self.blocks[slot].as_ref().expect("live block");
        (b.key, b.insts.len())
    }

    /// Compiled code of a block (0 = none).
    #[inline(always)]
    pub fn code(&self, slot: usize) -> u64 {
        self.blocks[slot].as_ref().map_or(0, |b| b.code)
    }

    pub fn set_code(&mut self, slot: usize, code: u64) {
        if let Some(b) = self.blocks[slot].as_mut() {
            b.code = code;
        }
    }

    /// The code-page bitmap (one bit per 4 KiB page; the box never moves).
    pub fn code_bits_ptr(&self) -> *const u64 {
        self.code_bits.as_ptr()
    }

    /// Blocks dropped since the last call: (everything, keys).
    pub fn take_dropped(&mut self) -> (bool, Vec<u32>) {
        let all = std::mem::take(&mut self.dropped_all);
        (all, std::mem::take(&mut self.dropped))
    }

    /// Anything dropped since the last `take_dropped`?
    #[inline(always)]
    pub fn has_dropped(&self) -> bool {
        self.dropped_all || !self.dropped.is_empty()
    }

    /// Does the page of `addr` hold cached code?
    #[inline(always)]
    pub fn is_code(&self, addr: u32) -> bool {
        let page = addr >> 12;
        self.code_bits[(page >> 6) as usize] & (1 << (page & 63)) != 0
    }

    /// Queue the page of `addr` for invalidation (a store hit it).
    #[cold]
    pub fn queue_page(&mut self, addr: u32) {
        let page = addr >> 12;
        // Stop further hits on the same page until it is dropped.
        self.code_bits[(page >> 6) as usize] &= !(1 << (page & 63));
        self.pending.push(page);
    }

    pub fn invalidate_range(&mut self, addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        let first = addr >> 12;
        let last = addr.wrapping_add(len - 1) >> 12;
        if last < first || last - first > 0x4000 {
            self.pending_all = true;
            return;
        }
        for p in first..=last {
            if self.pages.contains_key(&p) {
                self.pending.push(p);
            }
        }
    }

    pub fn invalidate_all(&mut self) {
        self.pending_all = true;
    }

    /// Apply queued invalidations (between blocks only).
    #[inline(always)]
    pub fn apply_pending(&mut self) {
        if self.pending_all || !self.pending.is_empty() {
            self.apply_slow();
        }
    }

    #[cold]
    fn apply_slow(&mut self) {
        if self.pending_all {
            self.pending_all = false;
            self.pending.clear();
            self.fast.fill((0, 0));
            self.map.clear();
            self.blocks.clear();
            self.free.clear();
            self.pages.clear();
            self.code_bits.fill(0);
            self.dropped.clear();
            self.dropped_all = true;
            return;
        }
        let pages = std::mem::take(&mut self.pending);
        for page in pages {
            self.code_bits[(page >> 6) as usize] &= !(1 << (page & 63));
            let Some(slots) = self.pages.remove(&page) else {
                continue;
            };
            for s in slots {
                if let Some(b) = self.blocks[s as usize].take() {
                    self.map.remove(&b.key);
                    if b.code != 0 {
                        self.dropped.push(b.key);
                    }
                    let h = hash(b.key);
                    if self.fast[h].0 == b.key {
                        self.fast[h] = (0, 0);
                    }
                    self.free.push(s);
                }
            }
        }
    }
}
