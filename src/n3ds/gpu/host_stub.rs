//! Stand-in for the host-GPU renderer when the `host-gpu` feature is off:
//! it never opens, so `Pica` keeps the software renderer.

use super::fb::MemRaw;
use super::hires::Key;
use super::raster::Batch;
use super::texture::{Decoded, TexKey};
use super::transfer::{Shape, Transfer};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default)]
pub struct HostStats {
    pub native_transfers: u64,
}

pub enum HostGpu {}

/// No GPU renderer: nothing to cache.
pub fn set_gpu_cache_dir(_dir: Option<std::path::PathBuf>) -> bool {
    false
}

/// No GPU renderer: nothing to prepare.
pub fn begin_title(_program_id: u64) {}

/// No GPU renderer: no GPU geometry.
pub fn wait_geometry(_timeout: std::time::Duration) -> bool {
    false
}

impl HostGpu {
    pub fn new(_k: u32) -> Result<HostGpu, String> {
        Err("built without the host-gpu feature".into())
    }
    pub fn adapter(&self) -> &str {
        match *self {}
    }
    pub fn stats(&self) -> HostStats {
        match *self {}
    }
    pub fn count_native_transfer(&mut self) {
        match *self {}
    }
    pub fn geometry_ready(&self) -> bool {
        match *self {}
    }
    pub fn check(&self) -> Result<(), String> {
        match *self {}
    }
    pub fn scale(&self) -> u32 {
        match *self {}
    }
    pub fn surfaces(&self) -> usize {
        match *self {}
    }
    pub fn set_scale(&mut self, _raw: &MemRaw, _k: u32) {
        match *self {}
    }
    pub fn clear(&mut self) {
        match *self {}
    }
    pub fn resolve_range(&mut self, _raw: &MemRaw, _s: u32, _e: u32) -> Vec<(u32, u32)> {
        match *self {}
    }
    pub fn end_frame(&mut self, _raw: &MemRaw, _keep: &[u32]) {
        match *self {}
    }
    pub fn texture(&mut self, _raw: &MemRaw, _key: TexKey) -> Option<Arc<Decoded>> {
        match *self {}
    }
    pub fn draw(&mut self, _raw: &MemRaw, _b: &Batch, _c: Key, _d: Option<Key>) {
        match *self {}
    }
    pub fn before_fill(&mut self, _raw: &MemRaw, _s: u32, _e: u32) -> Vec<u64> {
        match *self {}
    }
    pub fn after_fill(&mut self, _raw: &MemRaw, _ids: &[u64]) {
        match *self {}
    }
    pub fn transfer(&mut self, _raw: &MemRaw, _t: &Transfer, _sh: &Shape) -> bool {
        match *self {}
    }
    pub fn copy(&mut self, _raw: &MemRaw, _i: u32, _o: u32, _s: u32, _a: u32, _b: u32) -> bool {
        match *self {}
    }
    pub fn prefetch_screens(&mut self, _m: &crate::n3ds::mem::PhysMem, _r: [&[u32]; 2]) {
        match *self {}
    }
    pub fn screens(&mut self, _m: &crate::n3ds::mem::PhysMem, _r: [&[u32]; 2]) -> [Vec<u32>; 2] {
        match *self {}
    }
}
