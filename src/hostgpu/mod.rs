//! Shared machinery of the host-GPU (wgpu) renderers: render pipelines
//! made off the draw thread so a compile never stalls a frame.
//!
//! - [`Pipelines`]: a pipeline set keyed by the renderer's fixed-function
//!   state. Missing pipelines are compiled on worker threads (below normal
//!   priority, leaving [`RESERVED_CORES`] to the front end); the draw
//!   thread asks with a time budget ([`Pipelines::lookup`]) and gets the
//!   pipeline, a ready stand-in ([`PipeKey::distance`]) or nothing — it
//!   never waits for a compile beyond the budget.
//! - [`KeyLog`]: every key a game uses, recorded per title and as a union
//!   of all titles in a small text file, so the next start compiles them
//!   in the background while the game boots ([`Pipelines::begin_title`]).
//! - [`DiskCache`]: the driver's compiled pipelines persisted in a
//!   `wgpu::PipelineCache` (Vulkan), for drivers that leave caching to the
//!   application. Opt-in (`HOSTGPU_PIPELINE_CACHE=1`): the AMD Windows
//!   driver gains nothing from it (see the module).
//!
//! A renderer makes one `Pipelines<MyKey, wgpu::RenderPipeline>` with a
//! factory that builds a pipeline from a key (passing
//! `DiskCache::cache()` as the descriptor's `cache`) and calls
//! `DiskCache::save` from the set's idle hook.

mod disk_cache;
mod keylog;
mod pipes;

pub use disk_cache::{DiskCache, wanted as disk_cache_wanted};
pub use keylog::KeyLog;
pub use pipes::{Lookup, Options, PipeStats, Pipelines, Prio};

use std::fmt::Debug;
use std::hash::Hash;

/// Logical cores compile threads leave to the front end (its UI thread
/// and audio callback), as the drawing pools do.
pub const RESERVED_CORES: usize = 2;

/// Most compile threads by default: more only contend with the game's
/// own threads while it boots.
const MAX_COMPILE_THREADS: usize = 8;

/// Compile threads for a machine with `cores` logical cores.
pub fn compile_threads(cores: usize) -> usize {
    cores
        .saturating_sub(RESERVED_CORES)
        .clamp(1, MAX_COMPILE_THREADS)
}

/// The fixed-function state a renderer makes pipelines from.
pub trait PipeKey: Copy + Eq + Hash + Debug + Send + Sync + 'static {
    /// Changes whenever `encode` changes meaning: recorded keys of another
    /// format are ignored.
    const FORMAT: u32;

    /// Appends the key's bytes.
    fn encode(&self, out: &mut Vec<u8>);

    /// The key `encode` wrote (None for bytes no key encodes to).
    fn decode(bytes: &[u8]) -> Option<Self>;

    /// How far drawing with `other`'s pipeline is from drawing with this
    /// key's (0 = the same picture); None when `other` can't stand in
    /// (another attachment layout). Used only while this key's pipeline
    /// is still compiling.
    fn distance(&self, _other: &Self) -> Option<u32> {
        None
    }
}

/// Runs the calling thread below normal priority (Windows; elsewhere a
/// no-op), as the drawing pools' helpers.
pub(crate) fn below_normal_priority() {
    crate::n64::threads::below_normal_priority();
}

/// FNV-1a over `b` (file checksums).
pub(crate) fn fnv64(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Writes `bytes` to `path` through a temporary file and a rename, so a
/// reader never sees half a file.
pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", std::process::id()));
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_threads_leave_two_cores() {
        assert_eq!(compile_threads(1), 1);
        assert_eq!(compile_threads(2), 1);
        assert_eq!(compile_threads(4), 2);
        assert_eq!(compile_threads(16), 8);
        for c in 3..64 {
            assert!(compile_threads(c) + RESERVED_CORES <= c, "{c}");
        }
    }

    #[test]
    fn atomic_writes_replace_the_file() {
        let d = std::env::temp_dir().join(format!("hostgpu-atomic-{}", std::process::id()));
        let p = d.join("sub").join("f.bin");
        write_atomic(&p, b"one").unwrap();
        write_atomic(&p, b"two!").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"two!");
        assert_eq!(std::fs::read_dir(p.parent().unwrap()).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }
}
