//! The driver's compiled pipelines kept on disk (`wgpu::PipelineCache`,
//! Vulkan only in wgpu), for drivers that leave pipeline caching to the
//! application or key their own cache per executable.
//!
//! Measured on an RX 7900 XTX (Windows, AMD Vulkan driver): no gain. The
//! driver accepts the saved data but still compiles every pipeline cold
//! from a new executable path (~0.9 s each), and the data grows with each
//! run (4.4 -> 9 MB after two). The 3DS renderer therefore uses it only
//! on request (`HOSTGPU_PIPELINE_CACHE=1`); files over `MAX_BYTES` are
//! neither loaded nor written.

use super::{fnv64, write_atomic};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const MAGIC: &[u8; 8] = b"AXPCACH1";

/// Largest cache file kept.
pub const MAX_BYTES: usize = 64 << 20;

/// Whether `HOSTGPU_PIPELINE_CACHE` asks for disk caches.
pub fn wanted() -> bool {
    std::env::var("HOSTGPU_PIPELINE_CACHE").is_ok_and(|v| v != "0")
}

/// A pipeline cache backed by a file in the renderer's cache dir.
pub struct DiskCache {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    /// Checksum of what the file holds.
    saved: Mutex<u64>,
}

/// The cache data in a file written by `wrap` (None when it is not one,
/// is cut short or does not match its checksum).
fn unwrap(file: &[u8]) -> Option<&[u8]> {
    let head = file.get(..24)?;
    if &head[..8] != MAGIC {
        return None;
    }
    let len = u64::from_le_bytes(head[8..16].try_into().ok()?) as usize;
    let sum = u64::from_le_bytes(head[16..24].try_into().ok()?);
    let data = file.get(24..)?;
    (data.len() == len && fnv64(data) == sum).then_some(data)
}

fn wrap(data: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(data.len() + 24);
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(&(data.len() as u64).to_le_bytes());
    v.extend_from_slice(&fnv64(data).to_le_bytes());
    v.extend_from_slice(data);
    v
}

impl DiskCache {
    /// The device feature `open` needs, when the adapter has it (request
    /// it with the device).
    pub fn feature(adapter: &wgpu::Adapter) -> wgpu::Features {
        adapter.features() & wgpu::Features::PIPELINE_CACHE
    }

    /// The cache of renderer `name` for this device in `dir`, filled from
    /// its file when that was written for the same adapter and driver
    /// (wgpu checks; anything else starts empty). None when the device
    /// has no pipeline-cache support (DX12, Metal, GL).
    pub fn open(
        device: &wgpu::Device,
        info: &wgpu::AdapterInfo,
        dir: &Path,
        name: &str,
    ) -> Option<DiskCache> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let key = wgpu::util::pipeline_cache_key(info)?;
        let path = dir.join(format!("{name}-{key}.bin"));
        let mut file = std::fs::read(&path).unwrap_or_default();
        if file.len() > MAX_BYTES + 24 {
            file.clear();
        }
        let data = unwrap(&file);
        // SAFETY: `data` is exactly what `PipelineCache::get_data` returned
        // for a cache of this key (checksummed by `wrap`); wgpu validates
        // its header against the adapter and driver, and `fallback` makes
        // anything it rejects an empty cache.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some(name),
                data,
                fallback: true,
            })
        };
        if std::env::var_os("HOSTGPU_LOG").is_some() {
            eprintln!(
                "pipeline cache {}: {} bytes on disk, {} in use",
                path.display(),
                data.map_or(0, <[u8]>::len),
                cache.get_data().map_or(0, |d| d.len())
            );
        }
        let saved = data.map_or(0, fnv64);
        Some(DiskCache {
            cache,
            path,
            saved: Mutex::new(saved),
        })
    }

    /// For pipeline descriptors' `cache`.
    pub fn cache(&self) -> &wgpu::PipelineCache {
        &self.cache
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes the cache when it changed since it was loaded or saved
    /// (true when written). Call it while no pipeline is being made with
    /// it (`Pipelines::set_idle_hook` does).
    pub fn save(&self) -> std::io::Result<bool> {
        let Some(data) = self.cache.get_data() else {
            return Ok(false);
        };
        let sum = fnv64(&data);
        let mut saved = self.saved.lock().unwrap_or_else(|p| p.into_inner());
        if data.is_empty() || data.len() > MAX_BYTES || *saved == sum {
            return Ok(false);
        }
        write_atomic(&self.path, &wrap(&data))?;
        *saved = sum;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_files_are_checked_before_use() {
        let data = vec![7u8; 1000];
        let f = wrap(&data);
        assert_eq!(unwrap(&f), Some(&data[..]));
        let mut bad = f.clone();
        bad[500] ^= 1;
        assert_eq!(unwrap(&bad), None, "corrupted");
        assert_eq!(unwrap(&f[..f.len() - 1]), None, "cut short");
        assert_eq!(unwrap(b"AXPCACH1"), None);
        assert_eq!(unwrap(&[]), None);
    }
}
