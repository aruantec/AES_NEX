//! Without a usable GPU (`N3DS_GPU=off` stands in for "no adapter") the
//! GPU renderer refuses to start and the software renderer keeps
//! drawing. Its own test binary: the variable is process-wide.

use aruannex::n3ds::gpu::{Pica, Renderer};
use aruannex::n3ds::mem::PhysMem;

#[test]
fn software_renderer_stays_without_a_gpu() {
    // SAFETY: the only test of this binary; no other thread reads the
    // environment yet.
    unsafe { std::env::set_var("N3DS_GPU", "off") };
    let mut mem = PhysMem::new(false);
    let mut p = Pica::with_threads(2);
    p.set_scale(&mut mem, 2);
    let e = p.set_renderer(&mut mem, Renderer::Gpu).unwrap_err();
    assert!(e.contains("N3DS_GPU"), "{e}");
    assert_eq!(p.renderer(), Renderer::Software);
    assert_eq!(p.scale(), 2, "the scale is kept");
    assert!(p.gpu_adapter().is_none() && p.host_stats().is_none());
    // Still draws (screens at the scale from memory).
    let s = p.screens(&mem);
    assert_eq!(s.top.len(), 400 * 240 * 4);
}
