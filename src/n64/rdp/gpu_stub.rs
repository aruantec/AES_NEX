//! Stand-in for the host-GPU shadow drawing when the `host-gpu` feature
//! is off: it never opens, so the software drawing stays.

use super::hires::{ScanJob, Shared, View};
use super::raster::Raster;
use super::tmem::Texels;
use std::sync::Arc;

pub enum Core {}

pub(crate) fn open() -> Result<Arc<Core>, String> {
    Err("built without the host-gpu feature".into())
}

pub(crate) fn adapter_name(c: &Core) -> String {
    match *c {}
}

/// Nothing is kept without the feature.
pub fn set_cache_dir(_dir: Option<std::path::PathBuf>) {}

/// Time the kernels took to build: never built without the feature.
pub fn pipeline_time() -> Option<std::time::Duration> {
    None
}

/// Nothing to prepare without the feature.
pub fn warm_up() -> Result<String, String> {
    Err("built without the host-gpu feature".into())
}

pub enum GpuEngine {}

impl GpuEngine {
    pub(super) fn new(
        core: Arc<Core>,
        _native: &Raster,
        _n: u32,
        _shared: Arc<Shared>,
        _helpers: usize,
    ) -> GpuEngine {
        match *core {}
    }
    pub(super) fn command(&mut self, _cs: u8, _zs: u8, _cmd: &[u64], _tex: Option<&Texels>) {
        match *self {}
    }
    pub(super) fn seed(&mut self, _slot: usize, _off: u32, _mem: &[u8], _hid: &[u8]) {
        match *self {}
    }
    pub(super) fn bind(&mut self, _slot: usize, _addr: u32, _width: u32, _sz: u8, _rows: u32) {
        match *self {}
    }
    pub(super) fn drop_slot(&mut self, _slot: usize) {
        match *self {}
    }
    pub(super) fn run_batches(&mut self, _batches: &[Vec<u64>]) {
        match *self {}
    }
    pub(super) fn scan(&mut self, _view: &View, _job: ScanJob) {
        match *self {}
    }
}
