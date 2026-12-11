//! Without a usable GPU (`N64_GPU=off` stands in for "no adapter") the
//! N64's GPU renderer refuses to start and the software shadows keep
//! drawing. Its own test binary: the variable is process-wide.

use aruannex::n64::{N64, Renderer};

/// A cartridge image the loader accepts: header, boot code, and a
/// program that loops forever.
fn rom() -> Vec<u8> {
    let mut r = vec![0u8; 0x10_1000];
    r[0..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
    r[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
    r
}

#[test]
fn software_renderer_stays_without_a_gpu() {
    // SAFETY: the only test of this binary; no other thread reads the
    // environment yet.
    unsafe { std::env::set_var("N64_GPU", "off") };
    let mut n = N64::from_bytes(rom()).unwrap();
    n.set_upscale(2);
    let e = n.set_renderer(Renderer::Gpu).unwrap_err();
    assert!(e.contains("N64_GPU"), "{e}");
    assert_eq!(n.renderer(), Renderer::Software);
    assert!(n.gpu_adapter().is_none());
    assert_eq!(n.upscale(), 2, "the scale is kept");
    // Still runs and shows a picture at the scale.
    for _ in 0..3 {
        n.run_frame();
    }
    let (_, w, h) = n.framebuffer();
    assert_eq!((w, h), (1280, 960));
}
