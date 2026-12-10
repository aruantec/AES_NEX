//! Hosts without the recompiler: `run_jit` interprets.

use crate::{Bus, Vr4300};

/// Why `Vr4300::run_jit` returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitExit {
    Budget,
    Io,
    Loop,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct JitStats {
    pub blocks: u64,
    pub flushes: u64,
    pub invalidations: u64,
    /// DMA writes that dropped compiled code.
    pub dma_invalidations: u64,
    pub entries: u64,
    pub steps: u64,
    pub helper_calls: u64,
    pub runs: u64,
    pub idle_passes: u64,
}

pub(crate) struct Jit {
    pub(crate) stats: JitStats,
    pub(crate) max_instrs: usize,
}

impl Jit {
    pub(crate) fn new() -> Option<Box<Jit>> {
        None
    }

    pub(crate) fn flush(&mut self) {}

    pub(crate) fn run<B: Bus>(&mut self, _: &mut Vr4300, _: &mut B, _: u64, _: u64) -> JitExit {
        unreachable!()
    }

    pub(crate) fn take_panic(&mut self) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }
}
