//! The whole console: the HLE kernel and services (`kernel`) with the
//! PICA200 (`gpu`) behind the GSP service.

use std::path::Path;

use super::gpu::{Pica, Screens};
use super::kernel::gx::{Fill, FrameBuffer, GxBackend, Screen, TexCopy, Transfer, copy_phys};
use super::kernel::{BootOptions, Inputs, System};
use super::loader;
use super::mem::PhysMem;

/// The GSP's GPU: every call runs on the PICA200 and has finished when it
/// returns (the GSP raises the matching interrupt right after).
pub struct PicaGx {
    pub pica: Pica,
}

impl GxBackend for PicaGx {
    fn process_command_list(&mut self, mem: &mut PhysMem, paddr: u32, size: u32) {
        self.pica.process_command_list(mem, paddr, size);
    }

    fn memory_fill(&mut self, mem: &mut PhysMem, fills: [Option<Fill>; 2]) {
        for f in fills.into_iter().flatten() {
            self.pica.memory_fill(mem, f.start, f.end, f.value, f.control as u32);
        }
    }

    fn display_transfer(&mut self, mem: &mut PhysMem, t: &Transfer) {
        self.pica.display_transfer(mem, t.src, t.dst, t.in_dim, t.out_dim, t.flags);
    }

    fn texture_copy(&mut self, mem: &mut PhysMem, t: &TexCopy) {
        self.pica.texture_copy(mem, t.src, t.dst, t.size, t.in_line, t.out_line);
    }

    fn dma(&mut self, mem: &mut PhysMem, src: u32, dst: u32, size: u32) {
        // Pictures drawn at the internal scale reach memory first.
        self.pica.resolve_range(mem, src, src.saturating_add(size));
        self.pica.resolve_range(mem, dst, dst.saturating_add(size));
        copy_phys(mem, src, dst, size);
    }

    fn vblank(&mut self, mem: &mut PhysMem) {
        self.pica.end_frame(mem);
    }

    fn write_reg(&mut self, mem: &mut PhysMem, offset: u32, value: u32) {
        let _ = self.pica.write_hw(mem, offset, value);
    }

    fn read_reg(&mut self, offset: u32) -> u32 {
        self.pica.read_hw(offset)
    }

    fn present(&mut self, _mem: &mut PhysMem, screen: Screen, fb: &FrameBuffer) {
        let s = match screen {
            Screen::Top => 0,
            Screen::Bottom => 1,
        };
        self.pica.set_lcd_framebuffer(s, fb.left, fb.right, fb.stride, fb.format, fb.select);
    }
}

/// A 3DS running one title.
pub struct N3ds {
    pub sys: System<PicaGx>,
    /// Touch point set by [`N3ds::set_touch`].
    pub(super) touch: Option<(u16, u16)>,
}

impl N3ds {
    /// A decrypted game image (.3ds / .cci / .cxi / .cia / .3dsx).
    pub fn load(path: &Path, opts: BootOptions) -> Result<N3ds, String> {
        let title = loader::open(path)?;
        // The GPU renderer (when open or opening) compiles the pipelines
        // this game used before while it boots.
        super::gpu::host::begin_title(title.program_id);
        let sys = System::boot_with(&title, opts, PicaGx { pica: Pica::new() })?;
        Ok(N3ds { sys, touch: None })
    }

    /// Buttons, circle pad, motion; `i.touch` None keeps the point given
    /// to [`N3ds::set_touch`].
    pub fn set_inputs(&mut self, mut i: Inputs) {
        i.touch = i.touch.or(self.touch);
        self.sys.set_inputs(i);
    }

    /// Touch the bottom screen at pixel (x, y) (0..320, 0..240, origin
    /// top-left; clamped), or release it with None. Stays until changed.
    pub fn set_touch(&mut self, touch: Option<(u16, u16)>) {
        self.touch = touch.map(|(x, y)| (x.min(319), y.min(239)));
        self.sys.inputs.touch = self.touch;
    }

    /// Text the software keyboard applet answers with (confirmed with
    /// its "OK" button) whenever the game opens it. Until set, it answers
    /// with the game's own initial text, else "Player".
    pub fn set_keyboard_text(&mut self, text: &str) {
        let i = self.sys.services.apt;
        let apt: &mut crate::n3ds::kernel::hle::apt::Apt = self.sys.services.get_mut(i);
        apt.keyboard_text = Some(text.to_string());
    }

    /// One 59.83 Hz frame of emulated time. Memory holds every picture at
    /// its native size afterwards (savestates, debug dumps).
    pub fn run_frame(&mut self) {
        self.sys.run_frame();
        self.sys
            .gx
            .pica
            .resolve_range(&mut self.sys.k.mem.phys, 0, u32::MAX);
        // The GPU renderer reads the screens back while the caller does
        // its audio and pacing; `screens()` then finds them ready.
        self.sys.gx.pica.prefetch_screens(&self.sys.k.mem.phys);
    }

    /// Internal resolution of the 3D drawing: `k` x `k` pixels per screen
    /// pixel (1 = native; at most `gpu::hires::MAX_SCALE`). May change
    /// between any two frames; `screens()` grows with it.
    pub fn set_scale(&mut self, k: u32) {
        self.sys.gx.pica.set_scale(&mut self.sys.k.mem.phys, k);
    }

    pub fn scale(&self) -> u32 {
        self.sys.gx.pica.scale()
    }

    /// Draws on the host GPU or in software (`gpu::Renderer`); may change
    /// between any two frames. Err (software stays) when the GPU
    /// renderer cannot start (no hardware adapter, or built without the
    /// `host-gpu` feature).
    pub fn set_renderer(&mut self, r: super::gpu::Renderer) -> Result<(), String> {
        if r == super::gpu::Renderer::Gpu {
            super::gpu::host::begin_title(self.sys.k.info.program_id);
        }
        self.sys.gx.pica.set_renderer(&mut self.sys.k.mem.phys, r)
    }

    pub fn renderer(&self) -> super::gpu::Renderer {
        self.sys.gx.pica.renderer()
    }

    /// With the GPU renderer: vertex shading, clipping and triangle setup
    /// on the GPU where possible (default on, `N3DS_GPU_VERTEX=0` = off).
    /// Off = the CPU does all geometry (A/B checks).
    pub fn set_gpu_geometry(&mut self, on: bool) {
        self.sys
            .gx
            .pica
            .set_gpu_geometry(&mut self.sys.k.mem.phys, on);
    }

    /// The two screens as shown: top 400x240, bottom 320x240 times the
    /// internal scale (RGBA, red in the low byte).
    pub fn screens(&self) -> Screens {
        self.sys.gx.pica.screens(&self.sys.k.mem.phys)
    }

    /// Interleaved stereo i16 at `AUDIO_HZ` since the last call (the
    /// DSP's mix; at most one second is kept between calls).
    pub fn take_audio(&mut self) -> Vec<i16> {
        let i = self.sys.services.dsp;
        let dsp: &mut crate::n3ds::kernel::hle::dsp::Dsp = self.sys.services.get_mut(i);
        std::mem::take(&mut dsp.out)
    }

    /// The output rate of `take_audio`: `AUDIO_HZ`.
    pub fn audio_rate() -> u32 {
        AUDIO_HZ
    }
}

/// The DSP's output rate (160 samples per audio frame).
pub const AUDIO_HZ: u32 = crate::n3ds::kernel::hle::dsp::mix::RATE;
