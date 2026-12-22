//! PICA200 GPU (3dbrew "GPU", "GPU/Internal Registers", "GPU/External
//! Registers", "GPU/Shader Instruction Set", "LCD Registers").
//!
//! `Pica` is driven by the GSP service: command lists
//! (`process_command_list`), the memory fill / display transfer /
//! texture copy engines and the LCD framebuffer registers, either
//! through `write_hw` (the external register block at 0x10400000) or the
//! direct calls. All addresses are physical.
//!
//! Layout: `shader` (decode + interpreter), `geometry` (attribute
//! loader, output map, primitive assembly, clipping), `state` (per-draw
//! snapshot of the fragment pipeline), `raster` (setup + banded
//! multi-threaded rasterizer + per-fragment pipeline), `texture`,
//! `lighting`, `combiner`, `fragment`, `proctex`, `fb` (formats,
//! tiling), `transfer`, `lcd`, `pool`. Command processing and state live
//! apart from drawing, so a host-GPU backend can replace `raster`.

pub mod combiner;
pub mod fb;
pub mod fragment;
pub mod geometry;
pub mod geoqueue;
pub mod hires;
#[cfg(feature = "host-gpu")]
pub mod host;
#[cfg(not(feature = "host-gpu"))]
#[path = "host_stub.rs"]
pub mod host;
pub mod lcd;
pub mod lighting;
pub mod num;
pub mod pool;
pub mod proctex;
pub mod raster;
pub mod regs;
pub mod shader;
pub mod simd;
pub mod state;
pub mod texture;
pub mod transfer;

use crate::n3ds::mem::PhysMem;
use fb::{ColorFmt, DepthFmt, MemRaw};
use geometry::{Assembler, Loader, OutMap, OutVert, POLY_MAX};
use geoqueue::{GeoDraw, GeoQueue, setup_triangle};
use lighting::LightLuts;
use proctex::ProcTexLuts;
use raster::{Batch, Target, WinVert, draw_batch, draw_batch_into, drawn_rows};
use regs::*;
use shader::{Emitter, IntUniforms, Program, ShaderSetup, Unit};
use state::{DrawState, Tables, Viewport};
use std::sync::Arc;
use texture::TexCache;

/// GPU interrupts the engines raise (3dbrew GSP interrupt numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interrupt {
    Psc0 = 0,
    Psc1 = 1,
    Pdc0 = 2,
    Pdc1 = 3,
    Ppf = 4,
    P3d = 5,
}

/// Result of a command list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListResult {
    /// GPUREG_FINALIZE was written (the P3D interrupt fires).
    pub finalized: bool,
    /// Command words read (all buffers, jumps included).
    pub words: usize,
}

/// Counters for profiling.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub draws: u64,
    pub vertices: u64,
    pub triangles_in: u64,
    pub triangles_drawn: u64,
    pub batches: u64,
    pub texture_decodes: u64,
    /// Texture content hashes (a decoded texture is re-validated once
    /// per epoch).
    pub texture_hashes: u64,
    /// Wall time spent shading vertices (geometry shader included).
    pub vertex_ns: u64,
    /// Wall time spent drawing batches.
    pub raster_ns: u64,
    /// Wall time spent clipping and setting up triangles (non-GS draws).
    pub setup_ns: u64,
    /// Wall time spent building draw states (texture lookups included).
    pub state_ns: u64,
}

const SAVE_VERSION: u32 = 2;

/// Triangles queued before a batch is drawn regardless.
const MAX_BATCH: usize = 1 << 16;
/// Indices queued for deferred geometry before it runs regardless.
const MAX_GEO: usize = 1 << 16;
/// Input triangles / shaded vertices of host-GPU draws a batch takes
/// before it is drawn regardless (`host::geo` sizes its buffers by them).
const MAX_GPU_TRIS: usize = 1 << 18;
const MAX_GPU_VERTS: usize = 1 << 19;

/// Screens in display orientation (RGBA, red in the low byte): top
/// 400k x 240k, bottom 320k x 240k pixels at internal scale k.
pub struct Screens {
    pub top: Vec<u32>,
    pub bottom: Vec<u32>,
    pub scale: u32,
}

impl Screens {
    /// (width, height) of the top screen.
    pub fn top_size(&self) -> (usize, usize) {
        let k = self.scale as usize;
        (lcd::TOP_W * k, lcd::SCREEN_H * k)
    }
    /// (width, height) of the bottom screen.
    pub fn bottom_size(&self) -> (usize, usize) {
        let k = self.scale as usize;
        (lcd::BOTTOM_W * k, lcd::SCREEN_H * k)
    }
}

pub struct Pica {
    regs: Box<[u32; NUM_REGS]>,
    vs: ShaderSetup,
    gs: ShaderSetup,
    unit: Box<Unit>,
    gs_unit: Box<Unit>,
    fixed: [[f32; 4]; 12],
    fixed_words: [u32; 3],
    fixed_n: usize,
    fixed_index: usize,
    immediate: bool,
    imm_attrs: Vec<[f32; 4]>,
    imm_asm: Assembler<OutVert>,
    light_luts: Arc<LightLuts>,
    fog_lut: Arc<[u32; 128]>,
    proc_luts: Arc<ProcTexLuts>,
    gas_lut: [u32; 16],
    tex_cache: TexCache,
    epoch: u64,
    state: Option<Arc<DrawState>>,
    state_dirty: bool,
    state_epoch: u64,
    batch: Batch,
    pool: pool::Pool,
    /// External registers 0x10400000..0x10402000 (word index).
    ext: Box<[u32; 0x800]>,
    indices: Vec<u32>,
    gs_in: Vec<[f32; 4]>,
    poly: Option<Box<[WinVert; POLY_MAX]>>,
    /// Draws whose vertices are shaded at the next flush.
    geo: GeoQueue,
    /// The vertex uniforms the last queued draw used.
    uni_snapshot: Option<Arc<[[f32; 4]; 96]>>,
    /// Surfaces of the internal resolution (scale 1 = none).
    hires: hires::Hires,
    /// The host-GPU renderer when drawing there (`set_renderer`); the
    /// mutex only lets `screens(&self)` read it back.
    host: Option<std::sync::Mutex<host::HostGpu>>,
    /// Let the host GPU run the geometry of the draws it can
    /// (`set_gpu_geometry`).
    gpu_geometry: bool,
    pub stats: Stats,
}

/// Which renderer draws the batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Renderer {
    /// The multi-threaded software rasterizer (the reference).
    Software,
    /// The host GPU (`host`, wgpu).
    Gpu,
}

/// Most drawing threads by default. SMT siblings still pay off: on an
/// 8-core / 16-thread CPU, 12 threads drew ALBW's heaviest scene ~25%
/// faster than 8 (helpers sleep between batches after a short spin).
const MAX_DEFAULT_THREADS: usize = 12;

/// Logical cores the drawing threads (the calling thread included) leave
/// to everything else: a front end's UI thread and its audio callback.
/// The helpers also run below normal priority (`pool`).
pub const RESERVED_CORES: usize = 2;

/// Drawing threads for a machine with `cores` logical cores.
pub fn threads_for(cores: usize) -> usize {
    cores.saturating_sub(RESERVED_CORES).clamp(1, MAX_DEFAULT_THREADS)
}

fn default_threads() -> usize {
    if let Some(n) = std::env::var("N3DS_GPU_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        return n.max(1);
    }
    threads_for(std::thread::available_parallelism().map_or(1, |n| n.get()))
}

impl Default for Pica {
    fn default() -> Self {
        Pica::new()
    }
}

impl Pica {
    /// Uses `N3DS_GPU_THREADS` or hardware threads - 2 (1..=12).
    pub fn new() -> Pica {
        Pica::with_threads(default_threads())
    }

    /// `threads` drawing threads in total (1 = no helpers).
    pub fn with_threads(threads: usize) -> Pica {
        Pica {
            regs: Box::new([0; NUM_REGS]),
            vs: ShaderSetup::default(),
            gs: ShaderSetup::default(),
            unit: Box::default(),
            gs_unit: Box::default(),
            fixed: [[0.0; 4]; 12],
            fixed_words: [0; 3],
            fixed_n: 0,
            fixed_index: 0,
            immediate: false,
            imm_attrs: Vec::new(),
            imm_asm: Assembler::new(0),
            light_luts: Arc::default(),
            fog_lut: Arc::new([0; 128]),
            proc_luts: Arc::default(),
            gas_lut: [0; 16],
            tex_cache: TexCache::default(),
            epoch: 1,
            state: None,
            state_dirty: true,
            state_epoch: 0,
            batch: Batch::default(),
            pool: pool::Pool::new(threads.max(1) - 1),
            ext: Box::new([0; 0x800]),
            indices: Vec::new(),
            gs_in: Vec::new(),
            poly: None,
            geo: GeoQueue::default(),
            uni_snapshot: None,
            hires: hires::Hires::default(),
            host: None,
            gpu_geometry: !std::env::var("N3DS_GPU_VERTEX").is_ok_and(|v| v == "0"),
            stats: Stats::default(),
        }
    }

    /// With the host-GPU renderer: vertex fetch, shading, clipping and
    /// triangle setup of the draws it can take run on the GPU (default
    /// on; `N3DS_GPU_VERTEX=0` turns it off). Off = all geometry on the
    /// CPU, as with the software renderer.
    pub fn set_gpu_geometry(&mut self, mem: &mut PhysMem, on: bool) {
        self.flush(mem);
        self.gpu_geometry = on;
    }

    pub fn gpu_geometry(&self) -> bool {
        self.gpu_geometry
    }

    /// Draws with the reference paths (the per-fragment pipeline, one
    /// vertex per shader run) instead of the span / four-lane ones. Both
    /// give the same pixels; this is for checking that.
    pub fn set_reference(&mut self, on: bool) {
        self.batch.reference = on;
        self.geo.reference = on;
    }

    /// Changes the number of drawing threads.
    pub fn set_threads(&mut self, threads: usize) {
        self.pool = pool::Pool::new(threads.max(1) - 1);
    }

    pub fn threads(&self) -> usize {
        self.pool.helpers() + 1
    }

    /// Internal resolution: render targets drawn at `k` x `k` pixels per
    /// pixel (1..=`hires::MAX_SCALE`; 1 = native, drawn into memory).
    /// Takes effect at once (between frames is best): memory gets the
    /// current picture, then every surface is dropped.
    pub fn set_scale(&mut self, mem: &mut PhysMem, k: u32) {
        let k = k.clamp(1, hires::MAX_SCALE);
        if k == self.scale() {
            return;
        }
        self.flush(mem);
        if let Some(h) = self.host_mut() {
            h.set_scale(&MemRaw::new(mem), k);
        } else {
            self.hires.resolve_all(&MemRaw::new(mem), &self.pool);
            self.hires.set_scale(k);
        }
        self.tex_cache.clear();
        self.state_dirty = true;
        self.epoch += 1;
    }

    pub fn scale(&self) -> u32 {
        match &self.host {
            Some(h) => lock(h).scale(),
            None => self.hires.scale(),
        }
    }

    fn host_mut(&mut self) -> Option<&mut host::HostGpu> {
        self.host
            .as_mut()
            .map(|h| h.get_mut().unwrap_or_else(|p| p.into_inner()))
    }

    /// Switches the renderer (between frames is best). The GPU one needs
    /// a hardware adapter: Err (and the software renderer stays) when
    /// there is none. Memory holds every picture across the switch.
    pub fn set_renderer(&mut self, mem: &mut PhysMem, r: Renderer) -> Result<(), String> {
        if r == self.renderer() {
            return Ok(());
        }
        self.flush(mem);
        let k = self.scale();
        let raw = MemRaw::new(mem);
        match r {
            Renderer::Gpu => {
                let h = host::HostGpu::new(k)?;
                self.hires.resolve_all(&raw, &self.pool);
                self.hires.set_scale(1);
                self.host = Some(std::sync::Mutex::new(h));
            }
            Renderer::Software => {
                if let Some(h) = &self.host {
                    lock(h).resolve_range(&raw, 0, u32::MAX);
                }
                self.host = None;
                self.hires.set_scale(k);
            }
        }
        self.tex_cache.clear();
        self.state_dirty = true;
        self.epoch += 1;
        Ok(())
    }

    pub fn renderer(&self) -> Renderer {
        if self.host.is_some() {
            Renderer::Gpu
        } else {
            Renderer::Software
        }
    }

    /// The GPU adapter drawing (None: the software renderer).
    pub fn gpu_adapter(&self) -> Option<String> {
        self.host.as_ref().map(|h| lock(h).adapter().to_string())
    }

    /// Counters of the host-GPU renderer.
    pub fn host_stats(&self) -> Option<host::HostStats> {
        self.host.as_ref().map(|h| lock(h).stats())
    }

    /// Falls back to the software renderer when the GPU reported an
    /// error (device lost, validation): the frame in flight may miss
    /// pictures, the next ones are drawn again.
    fn check_host(&mut self) {
        let err = match &self.host {
            Some(h) => lock(h).check().err(),
            None => None,
        };
        if let Some(e) = err {
            eprintln!("n3ds: GPU renderer stopped ({e}); drawing in software");
            let k = self.scale();
            self.host = None;
            self.hires.set_scale(k);
            self.tex_cache.clear();
            self.state_dirty = true;
            self.epoch += 1;
        }
    }

    /// Counters of the internal resolution surfaces.
    pub fn hires_stats(&self) -> hires::HiStats {
        self.hires.stats
    }

    /// Surfaces currently held.
    pub fn hires_surfaces(&self) -> usize {
        self.hires.surfaces()
    }

    /// Writes everything drawn at the internal scale back into memory
    /// (averaged down) for `start..end`, so other readers see it. The GPU's
    /// own engines do this themselves; call it before a DMA.
    pub fn resolve_range(&mut self, mem: &mut PhysMem, start: u32, end: u32) {
        if self.host.is_some() {
            self.flush(mem);
            let raw = MemRaw::new(mem);
            let written = self.host_mut().unwrap().resolve_range(&raw, start, end);
            for &(a, b) in &written {
                self.tex_cache.invalidate(a, b);
            }
            if !written.is_empty() {
                self.epoch += 1;
            }
            self.check_host();
            return;
        }
        if self.hires.active() {
            self.flush(mem);
            // Only the buffers written back: evicting all of `start..end`
            // (the whole memory at every frame end) re-decoded every
            // texture each frame at scales above 1.
            let written = self.hires.dirty_ranges(start, end);
            if self
                .hires
                .resolve_range(&MemRaw::new(mem), &self.pool, start, end)
            {
                for (a, b) in written {
                    self.tex_cache.invalidate(a, b);
                }
                self.epoch += 1;
            }
        }
    }

    /// End of a frame: memory holds every picture at its native size
    /// (savestates, the CPU), surfaces unused for a while are dropped.
    pub fn end_frame(&mut self, mem: &mut PhysMem) {
        if self.host.is_some() {
            self.flush(mem);
            let keep: Vec<u32> = (0..2)
                .flat_map(|s| {
                    let pdc = lcd::Pdc(self.lcd_regs(s));
                    [pdc.addr(false), pdc.addr(true)]
                })
                .collect();
            let raw = MemRaw::new(mem);
            self.host_mut().unwrap().end_frame(&raw, &keep);
            self.epoch += 1;
            self.check_host();
            return;
        }
        if self.hires.active() {
            self.flush(mem);
            // The LCD's buffers stay while shown, transferred or not.
            for screen in 0..2 {
                let addrs = {
                    let pdc = lcd::Pdc(self.lcd_regs(screen));
                    [pdc.addr(false), pdc.addr(true)]
                };
                for a in addrs {
                    self.hires.keep(a);
                }
            }
            self.hires.end_frame(&MemRaw::new(mem), &self.pool);
            self.epoch += 1;
        }
    }

    /// Reads an internal register.
    pub fn read_reg(&self, id: u16) -> u32 {
        self.regs.get(id as usize).copied().unwrap_or(0)
    }

    /// Writes an internal register through the command processor path
    /// (`mask` = bits to change). Drawing triggers run immediately.
    pub fn write_reg(&mut self, mem: &mut PhysMem, id: u16, value: u32, mask: u32) {
        // The CPU ran since the last list: memory may have changed.
        self.epoch += 1;
        let _ = self.write(mem, id as usize, value, mask);
        self.flush(mem);
    }

    /// Runs a command list (`size` bytes at `paddr`; the low 3 bits of
    /// the size are ignored). Ends at GPUREG_FINALIZE or the end of the
    /// buffer; GPUREG_CMDBUF_JUMP0/1 continue in the other buffer.
    pub fn process_command_list(&mut self, mem: &mut PhysMem, paddr: u32, size: u32) -> ListResult {
        self.epoch += 1;
        let mut res = ListResult::default();
        let mut addr = paddr & !7;
        let mut end = addr.wrapping_add(size & !7);
        let mut jumps = 0;
        'outer: while addr < end {
            let param = mem.read32(addr);
            let header = mem.read32(addr + 4);
            let id = (header & 0xFFFF) as usize;
            let mask = byte_mask((header >> 16) & 0xF);
            let extra = (header >> 20) & 0xFF;
            let consecutive = header >> 31 != 0;
            res.words += 2;
            let mut flow = self.write(mem, id, param, mask);
            let mut cur = id;
            let mut p = addr + 8;
            for _ in 0..extra {
                if p >= end {
                    break;
                }
                if consecutive {
                    cur += 1;
                }
                let v = mem.read32(p);
                p += 4;
                res.words += 1;
                if flow == Flow::Continue {
                    flow = self.write(mem, cur, v, mask);
                }
            }
            // Commands are 8-byte aligned.
            addr = (p + 7) & !7;
            match flow {
                Flow::Continue => {}
                Flow::End => {
                    res.finalized = true;
                    break 'outer;
                }
                Flow::Jump(a, s) => {
                    jumps += 1;
                    if jumps > 4096 {
                        break 'outer;
                    }
                    addr = a;
                    end = a.wrapping_add(s);
                }
            }
        }
        self.flush(mem);
        res
    }

    fn write(&mut self, mem: &mut PhysMem, id: usize, value: u32, mask: u32) -> Flow {
        let id = id & 0x3FF;
        if id >= NUM_REGS {
            return Flow::Continue;
        }
        let old = self.regs[id];
        let new = (old & !mask) | (value & mask);
        if (DEPTHBUFFER_FORMAT..=FRAMEBUFFER_DIM).contains(&id)
            && new != old
            && !self.batch.tris.is_empty()
        {
            self.flush(mem);
        }
        self.regs[id] = new;
        if (0x040..0x200).contains(&id) {
            self.state_dirty = true;
        }
        match id {
            FINALIZE => return Flow::End,
            TEXUNIT_CONFIG => {
                // "Clear texture cache" (bit 16): games set it on nearly
                // every draw. Decoded textures are re-validated by content
                // hash once per epoch, and a command list is one epoch:
                // it runs whole between two CPU slices, so only the GPU's
                // own drawing changes memory meanwhile, and that drops the
                // textures it overlaps (`draw_queued`, write-backs). A new
                // epoch per draw re-hashed every texture of every draw
                // (SF64's Corneria: ~4% of the emulation thread). Writes
                // from outside a list start an epoch in `write_reg`.
            }
            // LUT data. Games upload their tables before nearly every
            // draw, mostly unchanged (SF64's Corneria: 2 of 3 lighting
            // LUT writes). Draw states share the tables by `Arc` (and the
            // host renderer packs each distinct `Arc` once per batch), so
            // an unchanged value must not copy them.
            0x0B0..=0x0B7 => {
                let l = self.regs[PROCTEX_LUT];
                let (index, table) = (l & 0xFF, (l >> 8) & 15);
                if self.proc_luts.read(table, index).is_some_and(|v| v != new) {
                    Arc::make_mut(&mut self.proc_luts).write(table, index, new);
                }
                self.regs[PROCTEX_LUT] = (l & !0xFF) | ((index + 1) & 0xFF);
            }
            0x0E8..=0x0EF => {
                let i = self.regs[FOG_LUT_INDEX] as usize;
                if self.fog_lut[i & 127] != new & 0xFF_FFFF {
                    Arc::make_mut(&mut self.fog_lut)[i & 127] = new & 0xFF_FFFF;
                }
                self.regs[FOG_LUT_INDEX] = (i as u32 + 1) & 0xFFFF;
            }
            GAS_LUT_DATA => {
                let i = self.regs[GAS_LUT_INDEX] as usize;
                self.gas_lut[i & 15] = new;
                self.regs[GAS_LUT_INDEX] = (i as u32 + 1) & 0xFFFF;
            }
            0x1C8..=0x1CF => {
                let l = self.regs[LIGHTING_LUT_INDEX];
                let (index, table) = ((l & 0xFF) as usize, ((l >> 8) & 31) as usize);
                if table < 24 && self.light_luts.t[table][index] != new & 0xFF_FFFF {
                    Arc::make_mut(&mut self.light_luts).t[table][index] = new & 0xFF_FFFF;
                }
                self.regs[LIGHTING_LUT_INDEX] = (l & !0xFF) | ((index as u32 + 1) & 0xFF);
            }
            FIXEDATTRIB_INDEX => {
                self.fixed_n = 0;
                self.fixed_index = (new & 15) as usize;
                self.immediate = new & 15 == 15;
                if self.immediate {
                    self.imm_attrs.clear();
                    self.imm_asm = Assembler::new(bits(self.regs[PRIMITIVE_CONFIG], 8, 9) as u8);
                }
            }
            FIXEDATTRIB_DATA0..=FIXEDATTRIB_DATA2 => {
                self.fixed_words[self.fixed_n] = new;
                self.fixed_n += 1;
                if self.fixed_n == 3 {
                    self.fixed_n = 0;
                    let v = num::unpack_f24x4(self.fixed_words);
                    if self.immediate {
                        self.imm_attrs.push(v);
                        let n = (self.regs[VSH_NUM_ATTR] & 15) as usize + 1;
                        if self.imm_attrs.len() >= n {
                            self.immediate_vertex(mem);
                            self.imm_attrs.clear();
                        }
                    } else if self.fixed_index < 12 {
                        self.fixed[self.fixed_index] = v;
                        self.fixed_index += 1;
                    }
                }
            }
            DRAWARRAYS => self.draw(mem, false),
            DRAWELEMENTS => self.draw(mem, true),
            RESTART_PRIMITIVE => self.imm_asm.reset(),
            CMDBUF_JUMP0 | CMDBUF_JUMP1 => {
                let k = id - CMDBUF_JUMP0;
                let a = (self.regs[CMDBUF_ADDR0 + k] & 0x1FFF_FFFF) << 3;
                let s = (self.regs[CMDBUF_SIZE0 + k] & 0x1F_FFFF) << 3;
                return Flow::Jump(a, s);
            }
            0x280..=0x2DF => self.shader_write(id, new),
            _ => {}
        }
        Flow::Continue
    }

    fn shader_write(&mut self, id: usize, v: u32) {
        let vertex = id >= VSH_BASE;
        let off = id - if vertex { VSH_BASE } else { GSH_BASE };
        // With the shared configuration, vertex shader uploads reach
        // the geometry unit too.
        let mirror = vertex && self.regs[VSH_COM_MODE] & 1 == 0;
        let apply = |s: &mut ShaderSetup| match off {
            SH_FLOATUNIFORM_INDEX => s.set_uniform_index(v),
            0x11..=0x18 => s.push_uniform(v),
            SH_CODETRANSFER_INDEX => s.set_code_index(v),
            0x1C..=0x23 => s.push_code(v),
            SH_OPDESCS_INDEX => s.set_opdesc_index(v),
            0x26..=0x2D => s.push_opdesc(v),
            _ => {}
        };
        if vertex {
            apply(&mut self.vs);
            if mirror {
                apply(&mut self.gs);
                if matches!(off, SH_BOOLUNIFORM | 0x01..=0x04 | SH_OUTMAP_MASK) {
                    self.regs[GSH_BASE + off] = v;
                }
            }
        } else {
            apply(&mut self.gs);
        }
    }

    fn int_uniforms(&self, base: usize) -> IntUniforms {
        IntUniforms {
            bools: self.regs[base + SH_BOOLUNIFORM] as u16,
            ints: std::array::from_fn(|i| self.regs[base + SH_INTUNIFORM + i].to_le_bytes()),
        }
    }

    /// The render target from the framebuffer registers, at the internal
    /// scale.
    fn target(&self) -> Target {
        let r = &self.regs;
        let dim = r[FRAMEBUFFER_DIM];
        let k = self.scale();
        Target {
            color: (r[COLORBUFFER_LOC] & 0x0FFF_FFFF) << 3,
            depth: (r[DEPTHBUFFER_LOC] & 0x0FFF_FFFF) << 3,
            width: bits(dim, 0, 10) * k,
            height: (bits(dim, 12, 21) + 1) * k,
            cfmt: ColorFmt::from_internal(bits(r[COLORBUFFER_FORMAT], 16, 18)),
            dfmt: DepthFmt::from_reg(r[DEPTHBUFFER_FORMAT]),
            block32: r[FRAMEBUFFER_BLOCK32] & 1 != 0,
            flip: dim >> 24 & 1 != 0,
            scale: k,
        }
    }

    /// The surface keys (colour, depth) of a target drawn at a scale.
    fn target_keys(t: &Target) -> (hires::Key, hires::Key) {
        let k = t.scale.max(1);
        let layout = if t.block32 {
            hires::Layout::Block32
        } else {
            hires::Layout::Tiled
        };
        let key = |addr, kind| hires::Key {
            addr,
            w: t.width / k,
            h: t.height / k,
            layout,
            kind,
        };
        (
            key(t.color, hires::Kind::Color(t.cfmt)),
            key(t.depth, hires::Kind::Depth(t.dfmt)),
        )
    }

    /// Makes the batch target the current one; returns the state index.
    fn prepare_draw(&mut self, mem: &mut PhysMem) -> u32 {
        let t = self.target();
        if self.batch.target != Some(t) {
            self.flush(mem);
            self.batch.target = Some(t);
        }
        if self.state_dirty || self.state_epoch != self.epoch || self.state.is_none() {
            let ts = std::time::Instant::now();
            let raw = MemRaw::new(mem);
            let tables = Tables {
                light: self.light_luts.clone(),
                fog: self.fog_lut.clone(),
                proc: self.proc_luts.clone(),
            };
            let scale = self.scale();
            let (cache, hi, pool, epoch) =
                (&mut self.tex_cache, &mut self.hires, &self.pool, self.epoch);
            let mut gpu = self
                .host
                .as_mut()
                .map(|h| h.get_mut().unwrap_or_else(|p| p.into_inner()));
            let mut fetch = |key: texture::TexKey| {
                if let Some(h) = gpu.as_deref_mut() {
                    if let Some(t) = h.texture(&raw, key) {
                        return Some(t);
                    }
                    let end = key.addr.saturating_add(key.bytes() as u32);
                    for (a, b) in h.resolve_range(&raw, key.addr, end) {
                        cache.invalidate(a, b);
                    }
                } else if hi.active() {
                    if let Some(t) = hi.texture(&raw, pool, key) {
                        return Some(t);
                    }
                    // Read from memory: bring drawing there up to date.
                    let end = key.addr.saturating_add(key.bytes() as u32);
                    if hi.resolve_range(&raw, pool, key.addr, end) {
                        cache.invalidate(key.addr, end);
                    }
                }
                cache.get(&raw, key, epoch)
            };
            let st = DrawState::build_with(&self.regs[..], &tables, &mut fetch, scale);
            self.state = Some(Arc::new(st));
            self.state_dirty = false;
            self.state_epoch = self.epoch;
            self.stats.state_ns += ts.elapsed().as_nanos() as u64;
        }
        let st = self.state.as_ref().unwrap();
        let same = self.batch.states.last().is_some_and(|s| Arc::ptr_eq(s, st));
        if !same {
            self.batch.states.push(st.clone());
        }
        (self.batch.states.len() - 1) as u32
    }

    fn draw(&mut self, mem: &mut PhysMem, indexed: bool) {
        self.stats.draws += 1;
        let sidx = self.prepare_draw(mem);
        let k = self.batch.target.map_or(1, |t| t.scale);
        let raw = MemRaw::new(mem);
        let r = &self.regs;
        let count = r[NUMVERTICES] as usize;
        let mode = bits(r[PRIMITIVE_CONFIG], 8, 9) as u8;
        let gs_on = r[GEOSTAGE_CONFIG] & 3 == 2;
        let mut loader = Loader::from_regs(&r[..], &self.fixed);
        let vp = Viewport::from_regs(&r[..]).scaled(k);
        // Indices.
        self.indices.clear();
        if indexed {
            let base = (r[ATTRIBBUFFERS_LOC] & 0x1FFF_FFFE) << 3;
            let cfg = r[INDEXBUFFER_CONFIG];
            let addr = base.wrapping_add(cfg & 0x0FFF_FFFF);
            let wide = cfg >> 31 != 0;
            let len = count * if wide { 2 } else { 1 };
            if let Some(b) = mem.slice(addr, len) {
                if wide {
                    self.indices.extend(
                        b.chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32),
                    );
                } else {
                    self.indices.extend(b.iter().map(|&x| x as u32));
                }
            }
        } else {
            let off = r[VERTEX_OFFSET];
            self.indices
                .extend((0..count as u32).map(|i| off.wrapping_add(i)));
        }
        if self.indices.is_empty() {
            return;
        }
        let prog = self.vs.program();
        let r = &self.regs;
        let entry = (r[VSH_BASE + SH_ENTRYPOINT] & 0xFFFF) as usize;
        let iu = self.int_uniforms(VSH_BASE);
        let vs_mask = r[VSH_BASE + SH_OUTMAP_MASK];
        let outmap = OutMap::from_regs(
            &r[..],
            if gs_on {
                r[GSH_BASE + SH_OUTMAP_MASK]
            } else {
                vs_mask
            },
        );
        let lo = *self.indices.iter().min().unwrap();
        let hi = *self.indices.iter().max().unwrap();
        let span = (hi - lo) as usize + 1;
        loader.bind(&raw, lo, hi);
        self.stats.vertices += self.indices.len() as u64;
        if gs_on {
            self.flush_geometry(mem);
            let t0 = std::time::Instant::now();
            self.draw_with_gs(mem, sidx, &loader, &vp, &prog, entry, &iu, vs_mask, &outmap);
            self.stats.vertex_ns += t0.elapsed().as_nanos() as u64;
            return;
        }
        // Queued: shaded (in parallel with the other queued draws) and set
        // up at the next flush. Dense index ranges shade every vertex of
        // the range once; sparse ones shade per index.
        let dense = span <= self.indices.len() * 4 + 256;
        let uniforms = match &self.uni_snapshot {
            Some(u) if same_bits(u, &self.vs.uniforms) => u.clone(),
            _ => {
                let u = Arc::new(*self.vs.uniforms);
                self.uni_snapshot = Some(u.clone());
                u
            }
        };
        let first = self.geo.indices.len();
        self.geo.indices.extend_from_slice(&self.indices);
        self.geo.pending += self.indices.len();
        self.geo.draws.push(GeoDraw {
            sidx,
            loader,
            vp,
            outmap,
            prog,
            entry,
            iu,
            uniforms,
            mode,
            idx: (first, self.geo.indices.len()),
            lo,
            span,
            dense,
        });
        if self.geo.pending >= MAX_GEO {
            self.flush_geometry(mem);
            if self.batch.tris.len() >= MAX_BATCH {
                // Keep the states: queued draws may still refer to them.
                self.draw_queued(mem, false);
            }
        }
    }

    /// The batch's host-GPU draws reached their limits.
    fn gpu_batch_full(&self) -> bool {
        self.batch.gpu.tris_in >= MAX_GPU_TRIS || self.batch.gpu.verts >= MAX_GPU_VERTS
    }

    /// Shades and sets up the queued draws (their triangles join the
    /// batch in order).
    fn flush_geometry(&mut self, mem: &mut PhysMem) {
        if self.geo.is_empty() {
            return;
        }
        let raw = MemRaw::new(mem);
        let gpu = self.gpu_geometry
            && self
                .host
                .as_ref()
                .is_some_and(|h| lock(h).geometry_ready());
        let rs = self.geo.run(
            &self.pool,
            &raw,
            &mut self.unit,
            &self.batch.states,
            self.batch.target,
            &mut self.batch.tris,
            gpu.then_some(&mut self.batch.gpu),
        );
        self.stats.vertex_ns += rs.vertex_ns;
        self.stats.setup_ns += rs.setup_ns;
        self.stats.triangles_in += rs.triangles_in;
        self.stats.triangles_drawn += rs.triangles_drawn;
        if self.gpu_batch_full() {
            // Keep the states: queued draws may still refer to them.
            self.draw_queued(mem, false);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_with_gs(
        &mut self,
        mem: &mut PhysMem,
        sidx: u32,
        loader: &Loader,
        vp: &Viewport,
        prog: &Arc<Program>,
        entry: usize,
        iu: &IntUniforms,
        vs_mask: u32,
        outmap: &OutMap,
    ) {
        let raw = MemRaw::new(mem);
        let gprog = self.gs.program();
        let gentry = (self.regs[GSH_BASE + SH_ENTRYPOINT] & 0xFFFF) as usize;
        let giu = self.int_uniforms(GSH_BASE);
        let need = (self.regs[GSH_BASE + SH_INPUTBUFFER_CONFIG] & 15) as usize + 1;
        let p = self.regs[GSH_BASE + SH_PERMUTATION_LOW] as u64
            | (self.regs[GSH_BASE + SH_PERMUTATION_HIGH] as u64) << 32;
        self.unit.load_uniforms(&self.vs.uniforms);
        self.gs_unit.load_uniforms(&self.gs.uniforms);
        self.gs_in.clear();
        let indices = std::mem::take(&mut self.indices);
        let mut sink = GsSink {
            slots: [[[0.0; 4]; 16]; 4],
            tris: Vec::new(),
            outmap: *outmap,
        };
        for &i in &indices {
            loader.load(&raw, i, &mut self.unit.regs[..16]);
            self.unit.run(prog, entry, iu, None);
            for o in 0..16 {
                if vs_mask >> o & 1 != 0 {
                    self.gs_in.push(self.unit.outputs()[o]);
                }
            }
            while self.gs_in.len() >= need {
                for k in 0..need.min(16) {
                    let reg = ((p >> (4 * k)) & 15) as usize;
                    self.gs_unit.regs[reg] = self.gs_in[k];
                }
                self.gs_in.drain(..need);
                self.gs_unit.run(&gprog, gentry, &giu, Some(&mut sink));
            }
        }
        self.indices = indices;
        let tris = std::mem::take(&mut sink.tris);
        for t in &tris {
            self.triangle(mem, sidx, vp, [&t[0], &t[1], &t[2]]);
        }
    }

    /// One immediate-mode vertex (all attributes written).
    fn immediate_vertex(&mut self, mem: &mut PhysMem) {
        let sidx = self.prepare_draw(mem);
        let k = self.batch.target.map_or(1, |t| t.scale);
        self.flush_geometry(mem);
        let prog = self.vs.program();
        let r = &self.regs;
        let loader = Loader::from_regs(&r[..], &self.fixed);
        let vp = Viewport::from_regs(&r[..]).scaled(k);
        let entry = (r[VSH_BASE + SH_ENTRYPOINT] & 0xFFFF) as usize;
        let iu = self.int_uniforms(VSH_BASE);
        let outmap = OutMap::from_regs(&r[..], r[VSH_BASE + SH_OUTMAP_MASK]);
        self.unit.load_uniforms(&self.vs.uniforms);
        loader.place(&self.imm_attrs, &mut self.unit.regs[..16]);
        self.unit.run(&prog, entry, &iu, None);
        let v = outmap.map(self.unit.outputs());
        self.stats.vertices += 1;
        if let Some(t) = self.imm_asm.push(v) {
            self.triangle(mem, sidx, &vp, [&t[0], &t[1], &t[2]]);
        }
    }

    /// Clips, sets up and queues one triangle.
    fn triangle(&mut self, mem: &mut PhysMem, sidx: u32, vp: &Viewport, t: [&OutVert; 3]) {
        self.stats.triangles_in += 1;
        let Some(target) = self.batch.target else {
            return;
        };
        let mut poly = self.poly.take().unwrap_or_else(|| {
            Box::new(
                [WinVert {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    inv_w: 0.0,
                    attr: [0.0; state::NSLOT],
                }; POLY_MAX],
            )
        });
        let st = &self.batch.states[sidx as usize];
        self.stats.triangles_drawn +=
            setup_triangle(st, sidx, vp, t, &target, &mut poly, &mut self.batch.tris);
        self.poly = Some(poly);
        if self.batch.tris.len() >= MAX_BATCH {
            // Keep the states: the running draw still refers to `sidx`.
            self.draw_queued(mem, false);
        }
    }

    /// Draws everything queued. Called at the end of every command list
    /// and before anything reads or writes memory the GPU may draw to.
    pub fn flush(&mut self, mem: &mut PhysMem) {
        self.draw_queued(mem, true);
    }

    fn draw_queued(&mut self, mem: &mut PhysMem, clear_states: bool) {
        self.flush_geometry(mem);
        if self.batch.is_empty() {
            return;
        }
        let raw = MemRaw::new(mem);
        let t0 = std::time::Instant::now();
        let on_gpu = self.host.is_some();
        if !on_gpu && !self.batch.gpu.draws.is_empty() {
            // The GPU went away with draws it was to run: the CPU does.
            let b = &mut self.batch;
            b.gpu
                .run_on_cpu(&self.pool, &raw, &b.states, b.target, &mut b.tris);
        }
        match self.batch.target {
            Some(t) if on_gpu => {
                let (ck, dk) = Self::target_keys(&t);
                let dk = raw.ptr(dk.addr, dk.len()).map(|_| dk);
                let batch = &self.batch;
                let h = self.host.as_mut().unwrap();
                h.get_mut()
                    .unwrap_or_else(|p| p.into_inner())
                    .draw(&raw, batch, ck, dk);
            }
            Some(t) if t.scale > 1 => {
                let (ck, dk) = Self::target_keys(&t);
                // A depth buffer outside memory is not drawn (as natively).
                let dk = raw.ptr(dk.addr, dk.len()).map(|_| dk);
                if let Some((c, d)) = self.hires.bind_target(&raw, &self.pool, ck, dk) {
                    let rows = drawn_rows(&self.batch);
                    draw_batch_into(&self.pool, c, d, &mut self.batch);
                    if let Some((a, b)) = rows {
                        let keys: Vec<hires::Key> = [Some(ck), dk.filter(|_| d.is_some())]
                            .into_iter()
                            .flatten()
                            .collect();
                        self.hires.drawn(&keys, (a / t.scale, b / t.scale));
                    }
                }
            }
            _ => draw_batch(&self.pool, raw, &mut self.batch),
        }
        self.stats.raster_ns += t0.elapsed().as_nanos() as u64;
        self.stats.batches += 1;
        if let Some(t) = self.batch.target {
            self.tex_cache.invalidate(
                t.color,
                t.color.saturating_add(t.native_color_bytes() as u32),
            );
            self.tex_cache.invalidate(
                t.depth,
                t.depth.saturating_add(t.native_depth_bytes() as u32),
            );
        }
        self.stats.texture_decodes = self.tex_cache.decodes;
        self.stats.texture_hashes = self.tex_cache.hashes;
        self.batch.tris.clear();
        self.batch.gpu.clear();
        if clear_states {
            self.state_dirty = true;
            self.batch.states.clear();
        }
        if on_gpu {
            self.check_host();
        }
    }

    /// Memory fill (PSC0 / PSC1): `start..end` physical, control bits
    /// 8-9 = width (0 16-bit, 1 / 3 24-bit, 2 32-bit).
    pub fn memory_fill(
        &mut self,
        mem: &mut PhysMem,
        start: u32,
        end: u32,
        value: u32,
        control: u32,
    ) {
        self.flush(mem);
        if self.host.is_some() {
            let raw = MemRaw::new(mem);
            let ids = self.host_mut().unwrap().before_fill(&raw, start, end);
            transfer::memory_fill(mem, start, end, value, (control >> 8) & 3);
            let raw = MemRaw::new(mem);
            self.host_mut().unwrap().after_fill(&raw, &ids);
            self.tex_cache.invalidate(start, end);
            self.epoch += 1;
            self.check_host();
            return;
        }
        let whole = if self.hires.active() {
            self.hires
                .before_fill(&MemRaw::new(mem), &self.pool, start, end)
        } else {
            Vec::new()
        };
        transfer::memory_fill(mem, start, end, value, (control >> 8) & 3);
        if !whole.is_empty() {
            self.hires
                .after_fill(&MemRaw::new(mem), &whole, start, value, (control >> 8) & 3);
        }
        self.tex_cache.invalidate(start, end);
        self.epoch += 1;
    }

    /// Display transfer: physical addresses, dims = width | height << 16,
    /// the transfer flags (3dbrew "Transfer Engine"). Flag bit 3 (texture
    /// copy) is ignored here; see `texture_copy`.
    pub fn display_transfer(
        &mut self,
        mem: &mut PhysMem,
        input: u32,
        output: u32,
        in_dim: u32,
        out_dim: u32,
        flags: u32,
    ) {
        self.flush(mem);
        let t = transfer::Transfer::from_regs(input >> 3, output >> 3, in_dim, out_dim, flags);
        let shape = transfer::Shape::of(&t);
        if self.host.is_some() {
            let out_len = (t.out_w * t.out_h * 4).max(1);
            let raw = MemRaw::new(mem);
            let h = self.host_mut().unwrap();
            let on_gpu = shape.as_ref().is_some_and(|sh| h.transfer(&raw, &t, sh));
            if !on_gpu {
                if let Some(sh) = &shape {
                    h.resolve_range(&raw, t.input, t.input.saturating_add(sh.in_len as u32));
                    h.resolve_range(&raw, t.output, t.output.saturating_add(sh.out_len as u32));
                }
                h.count_native_transfer();
                transfer::display_transfer_on(&self.pool, mem, &t);
            }
            self.tex_cache
                .invalidate(t.output, t.output.saturating_add(out_len));
            self.epoch += 1;
            self.check_host();
            return;
        }
        if self.hires.active() {
            if let Some(sh) = &shape {
                let raw = MemRaw::new(mem);
                let out_end = t.output.saturating_add(sh.out_len as u32);
                self.hires.resolve_range(
                    &raw,
                    &self.pool,
                    t.input,
                    t.input.saturating_add(sh.in_len as u32),
                );
                self.hires
                    .resolve_range(&raw, &self.pool, t.output, out_end);
            }
        }
        transfer::display_transfer_on(&self.pool, mem, &t);
        if let (true, Some(sh)) = (self.hires.active(), shape) {
            self.transfer_hires(mem, &t, &sh);
        }
        let out_len = (t.out_w * t.out_h * 4).max(1);
        self.tex_cache
            .invalidate(t.output, t.output.saturating_add(out_len));
        self.epoch += 1;
    }

    /// A display transfer whose input is a surface, done again at the
    /// internal scale into the output's surface.
    fn transfer_hires(&mut self, mem: &mut PhysMem, t: &transfer::Transfer, sh: &transfer::Shape) {
        let raw = MemRaw::new(mem);
        let k = self.hires.scale();
        let in_layout = match (sh.in_tiled, sh.block32) {
            (false, _) => hires::Layout::Linear,
            (true, false) => hires::Layout::Tiled,
            (true, true) => hires::Layout::Block32,
        };
        let Some((_, src)) = self.hires.source(
            &raw,
            &self.pool,
            t.input,
            t.in_w,
            t.in_h,
            sh.fin.bytes(),
            in_layout,
        ) else {
            self.hires.stats.native_transfers += 1;
            return;
        };
        let ts = transfer::Transfer {
            in_w: t.in_w * k,
            in_h: t.in_h * k,
            out_w: t.out_w * k,
            out_h: t.out_h * k,
            ..*t
        };
        let Some(hs) = transfer::Shape::of(&ts) else {
            return;
        };
        let key = hires::Key {
            addr: t.output,
            w: sh.out_stride,
            h: sh.out_rows,
            layout: match (sh.out_tiled, sh.block32) {
                (false, _) => hires::Layout::Linear,
                (true, false) => hires::Layout::Tiled,
                (true, true) => hires::Layout::Block32,
            },
            kind: hires::Kind::Color(sh.fout),
        };
        // Output pixels the transfer does not write keep their content.
        let full = sh.ow == sh.out_stride && sh.oh == sh.out_rows;
        let Some(mut dst) = self.hires.take(&raw, &self.pool, key, full) else {
            return;
        };
        if dst.len() == hs.out_len {
            transfer::display_transfer_buffers(&self.pool, &ts, &src, &mut dst);
        }
        self.hires.store(&raw, &self.pool, key, dst);
    }

    /// A contiguous texture copy of whole row bands of a surface, done
    /// again on the surfaces (gapped copies stay native).
    fn copy_hires(
        &mut self,
        mem: &mut PhysMem,
        input: u32,
        output: u32,
        size: u32,
        in_line_gap: u32,
        out_line_gap: u32,
    ) {
        let unit = |v: u32| (v & 0xFFFF) * 16;
        let size = size & !15;
        let flat = |lg: u32| {
            let (l, g) = (unit(lg), unit(lg >> 16));
            l == 0 || g == 0 || l >= size
        };
        if size == 0 {
            return;
        }
        let raw = MemRaw::new(mem);
        if !(flat(in_line_gap) && flat(out_line_gap)) {
            self.hires.stats.native_transfers += 1;
            return;
        }
        let Some((sub, src)) = self.hires.band_source(&raw, &self.pool, input, size) else {
            self.hires.stats.native_transfers += 1;
            return;
        };
        let key = hires::Key {
            addr: output,
            ..sub
        };
        let Some(mut dst) = self.hires.take(&raw, &self.pool, key, true) else {
            return;
        };
        if dst.len() == src.len() {
            dst.copy_from_slice(&src);
        }
        self.hires.store(&raw, &self.pool, key, dst);
    }

    /// Texture copy: `size` bytes; line / gap words = width | gap << 16
    /// in 16-byte units.
    pub fn texture_copy(
        &mut self,
        mem: &mut PhysMem,
        input: u32,
        output: u32,
        size: u32,
        in_line_gap: u32,
        out_line_gap: u32,
    ) {
        self.flush(mem);
        let out_line = (out_line_gap & 0xFFFF) * 16;
        let gap = (out_line_gap >> 16) * 16;
        let span = if out_line == 0 {
            size
        } else {
            (size / out_line + 1) * (out_line + gap)
        };
        if self.host.is_some() {
            let in_line = (in_line_gap & 0xFFFF) * 16;
            let in_gap = (in_line_gap >> 16) * 16;
            let in_span = if in_line == 0 {
                size
            } else {
                (size / in_line + 1) * (in_line + in_gap)
            };
            let raw = MemRaw::new(mem);
            let h = self.host_mut().unwrap();
            if !h.copy(&raw, input, output, size, in_line_gap, out_line_gap) {
                h.resolve_range(&raw, input, input.saturating_add(in_span));
                h.resolve_range(&raw, output, output.saturating_add(span));
                h.count_native_transfer();
                transfer::texture_copy(mem, input, output, size, in_line_gap, out_line_gap);
            }
            self.tex_cache
                .invalidate(output, output.saturating_add(span));
            self.epoch += 1;
            self.check_host();
            return;
        }
        if self.hires.active() {
            let in_line = (in_line_gap & 0xFFFF) * 16;
            let in_gap = (in_line_gap >> 16) * 16;
            let in_span = if in_line == 0 {
                size
            } else {
                (size / in_line + 1) * (in_line + in_gap)
            };
            let raw = MemRaw::new(mem);
            self.hires
                .resolve_range(&raw, &self.pool, input, input.saturating_add(in_span));
            self.hires
                .resolve_range(&raw, &self.pool, output, output.saturating_add(span));
        }
        transfer::texture_copy(mem, input, output, size, in_line_gap, out_line_gap);
        if self.hires.active() {
            self.copy_hires(mem, input, output, size, in_line_gap, out_line_gap);
        }
        self.tex_cache
            .invalidate(output, output.saturating_add(span));
        self.epoch += 1;
    }

    /// Saves the GPU state (registers, shader units, tables). Drawing is
    /// never pending between calls, so memory holds every result.
    pub fn save(&self, w: &mut aruan_snap::Writer) {
        w.u32(SAVE_VERSION);
        w.u32s(&self.regs[..]);
        w.u32s(&self.ext[..]);
        self.vs.save(w);
        self.gs.save(w);
        let f: Vec<u32> = self.fixed.iter().flatten().map(|v| v.to_bits()).collect();
        w.u32s(&f);
        w.u32s(&self.fixed_words);
        w.u32(self.fixed_n as u32);
        w.u32(self.fixed_index as u32);
        w.bool(self.immediate);
        let ia: Vec<u32> = self
            .imm_attrs
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect();
        w.u32s(&ia);
        for t in self.light_luts.t.iter() {
            w.u32s(t);
        }
        w.u32s(&self.fog_lut[..]);
        let p = &*self.proc_luts;
        for t in [
            &p.noise[..],
            &p.rgb_map[..],
            &p.alpha_map[..],
            &p.color[..],
            &p.color_diff[..],
        ] {
            w.u32s(t);
        }
        w.u32s(&self.gas_lut);
        // Version 2: the immediate-mode primitive in progress and the
        // shader units' registers (temporaries carry over between runs).
        let (buf, n, odd) = self.imm_asm.pending();
        w.u8(self.imm_asm.mode);
        w.u32(n as u32);
        w.bool(odd);
        for v in buf {
            w.bool(v.is_some());
            let v = v.unwrap_or([0.0; 24]);
            w.u32s(&v.map(f32::to_bits));
        }
        for u in [&self.unit, &self.gs_unit] {
            let regs: Vec<u32> = u.regs.iter().flatten().map(|f| f.to_bits()).collect();
            w.u32s(&regs);
            w.i32(u.a0[0]);
            w.i32(u.a0[1]);
            w.i32(u.al);
            w.bool(u.cmp[0]);
            w.bool(u.cmp[1]);
        }
    }

    pub fn load(&mut self, r: &mut aruan_snap::Reader) -> aruan_snap::Result<()> {
        let fill = |dst: &mut [u32], src: Vec<u32>| {
            let n = dst.len().min(src.len());
            dst[..n].copy_from_slice(&src[..n]);
        };
        if r.u32()? != SAVE_VERSION {
            return Err("unsupported GPU state version".into());
        }
        fill(&mut self.regs[..], r.u32s()?);
        fill(&mut self.ext[..], r.u32s()?);
        self.vs.load(r)?;
        self.gs.load(r)?;
        let f = r.u32s()?;
        for (i, b) in f.iter().enumerate().take(48) {
            self.fixed[i / 4][i % 4] = f32::from_bits(*b);
        }
        fill(&mut self.fixed_words, r.u32s()?);
        self.fixed_n = (r.u32()? as usize).min(2);
        self.fixed_index = r.u32()? as usize;
        self.immediate = r.bool()?;
        let ia = r.u32s()?;
        self.imm_attrs = ia
            .chunks_exact(4)
            .map(|c| [0, 1, 2, 3].map(|k| f32::from_bits(c[k])))
            .collect();
        let mut l = LightLuts::default();
        for t in l.t.iter_mut() {
            fill(t, r.u32s()?);
        }
        self.light_luts = Arc::new(l);
        let mut fog = [0u32; 128];
        fill(&mut fog, r.u32s()?);
        self.fog_lut = Arc::new(fog);
        let mut p = ProcTexLuts::default();
        for t in [
            &mut p.noise[..],
            &mut p.rgb_map[..],
            &mut p.alpha_map[..],
            &mut p.color[..],
            &mut p.color_diff[..],
        ] {
            fill(t, r.u32s()?);
        }
        self.proc_luts = Arc::new(p);
        fill(&mut self.gas_lut, r.u32s()?);
        let mode = r.u8()?;
        let n = r.u32()? as usize;
        let odd = r.bool()?;
        let mut buf = [None, None];
        for b in buf.iter_mut() {
            let some = r.bool()?;
            let mut v = [0.0f32; 24];
            for (d, s) in v.iter_mut().zip(r.u32s()?) {
                *d = f32::from_bits(s);
            }
            *b = some.then_some(v);
        }
        self.imm_asm = Assembler::with_pending(mode, buf, n, odd);
        // Memory is the state's; surfaces are drawn anew from it.
        self.hires.clear();
        if let Some(h) = self.host_mut() {
            h.clear();
        }
        for u in [&mut self.unit, &mut self.gs_unit] {
            let regs = r.u32s()?;
            for (d, s) in u.regs.iter_mut().flatten().zip(regs) {
                *d = f32::from_bits(s);
            }
            u.a0 = [r.i32()?, r.i32()?];
            u.al = r.i32()?;
            u.cmp = [r.bool()?, r.bool()?];
        }
        self.tex_cache.clear();
        self.state = None;
        self.state_dirty = true;
        self.batch = Batch::default();
        self.epoch += 1;
        Ok(())
    }

    /// Reads an external register (`offset` from 0x10400000).
    pub fn read_hw(&self, offset: u32) -> u32 {
        let o = (offset & 0x1FFC) as usize;
        if (0x1000..0x1C00).contains(&o) {
            return self.read_reg(((o - 0x1000) / 4) as u16);
        }
        self.ext[o / 4]
    }

    /// Writes an external register (`offset` from 0x10400000): memory
    /// fill, transfer engine, LCD framebuffer setup, the command list
    /// kick and the internal register window. Returns the interrupt an
    /// engine raised by finishing.
    pub fn write_hw(&mut self, mem: &mut PhysMem, offset: u32, value: u32) -> Option<Interrupt> {
        let o = (offset & 0x1FFC) as usize;
        if (0x1000..0x1C00).contains(&o) {
            // The internal registers; GPUREG_CMDBUF_JUMP0/1 (0x18F0 /
            // 0x18F4) start the command list in CMDBUF_ADDR / SIZE.
            let flow = self.write(mem, (o - 0x1000) / 4, value, !0);
            if let Flow::Jump(a, s) = flow {
                let r = self.process_command_list(mem, a, s);
                return r.finalized.then_some(Interrupt::P3d);
            }
            self.flush(mem);
            return None;
        }
        self.ext[o / 4] = value;
        match o {
            0x1C | 0x2C => {
                if value & 1 == 0 {
                    return None;
                }
                let b = (o - 0xC) / 4;
                let start = self.ext[b] << 3;
                let end = self.ext[b + 1] << 3;
                let fill = self.ext[b + 2];
                self.memory_fill(mem, start, end, fill, value);
                self.ext[o / 4] = (value & !1) | 2;
                Some(if o == 0x1C {
                    Interrupt::Psc0
                } else {
                    Interrupt::Psc1
                })
            }
            0xC18 => {
                if value & 1 == 0 {
                    return None;
                }
                let e = &self.ext;
                let (input, output) = (e[0xC00 / 4] << 3, e[0xC04 / 4] << 3);
                let flags = e[0xC10 / 4];
                if flags & 8 != 0 {
                    let (size, il, ol) = (e[0xC20 / 4], e[0xC24 / 4], e[0xC28 / 4]);
                    self.texture_copy(mem, input, output, size, il, ol);
                } else {
                    let (od, id) = (e[0xC08 / 4], e[0xC0C / 4]);
                    self.display_transfer(mem, input, output, id, od, flags);
                }
                self.ext[0xC18 / 4] = (value & !1) | 0x100;
                Some(Interrupt::Ppf)
            }
            _ => None,
        }
    }

    /// Sets a screen's framebuffer (top 0 / bottom 1) like the GSP does
    /// at V-blank: left / right eye addresses (physical), stride in
    /// bytes, the LCD format word (3dbrew "Framebuffer format") and the
    /// buffer select bit. Both address slots get the same buffer.
    pub fn set_lcd_framebuffer(
        &mut self,
        screen: usize,
        left: u32,
        right: u32,
        stride: u32,
        format: u32,
        select: u32,
    ) {
        let b = if screen == 0 { 0x400 / 4 } else { 0x500 / 4 };
        let e = &mut self.ext;
        e[b + 0x68 / 4] = left;
        e[b + 0x6C / 4] = left;
        e[b + 0x94 / 4] = right;
        e[b + 0x98 / 4] = right;
        e[b + 0x70 / 4] = format;
        e[b + 0x90 / 4] = stride;
        e[b + 0x78 / 4] = (e[b + 0x78 / 4] & !1) | (select & 1);
    }

    /// The framebuffer setup registers of the top (0) or bottom (1)
    /// screen (word index = register offset / 4).
    pub fn lcd_regs(&self, screen: usize) -> &[u32] {
        let b = if screen == 0 { 0x400 / 4 } else { 0x500 / 4 };
        &self.ext[b..b + 0x40]
    }

    /// Both screens in display orientation: top 400x240 (left eye),
    /// bottom 320x240, times the internal scale; RGBA with red in the low
    /// byte.
    /// Starts reading the screens back on the GPU renderer (a no-op in
    /// software), so a `screens` call soon after does not wait for it.
    pub fn prefetch_screens(&mut self, mem: &PhysMem) {
        if self.host.is_some() {
            let regs = [self.lcd_regs(0).to_vec(), self.lcd_regs(1).to_vec()];
            self.host_mut().unwrap().prefetch_screens(mem, [&regs[0], &regs[1]]);
        }
    }

    /// Consume the current frame's GPU prefetch, if still valid. The
    /// returned snapshot no longer borrows PICA or guest memory.
    #[cfg(feature = "host-gpu")]
    pub fn take_prefetched_screens(&self) -> Option<host::PendingScreens> {
        lock(self.host.as_ref()?).take_prefetched([self.lcd_regs(0), self.lcd_regs(1)])
    }

    pub fn screens(&self, mem: &PhysMem) -> Screens {
        if let Some(h) = &self.host {
            let mut h = lock(h);
            let [top, bottom] = h.screens(mem, [self.lcd_regs(0), self.lcd_regs(1)]);
            return Screens {
                top,
                bottom,
                scale: h.scale(),
            };
        }
        let k = self.hires.scale() as usize;
        let mut top = vec![0; lcd::TOP_W * lcd::SCREEN_H * k * k];
        let mut bottom = vec![0; lcd::BOTTOM_W * lcd::SCREEN_H * k * k];
        if k == 1 {
            self.render_screen(mem, 0, false, &mut top);
            self.render_screen(mem, 1, false, &mut bottom);
        } else {
            self.render_screen_scaled(mem, 0, &mut top);
            self.render_screen_scaled(mem, 1, &mut bottom);
        }
        Screens {
            top,
            bottom,
            scale: k as u32,
        }
    }

    /// One screen (left eye) at the internal scale k: from the surface
    /// the framebuffer was transferred into where memory still holds what
    /// the surface was made from, else memory's pixel enlarged.
    fn render_screen_scaled(&self, mem: &PhysMem, screen: usize, out: &mut [u32]) {
        let k = self.hires.scale() as usize;
        let w = if screen == 0 {
            lcd::TOP_W
        } else {
            lcd::BOTTOM_W
        };
        let pdc = lcd::Pdc(self.lcd_regs(screen));
        let fmt = ColorFmt::from_external(pdc.format());
        let bpp = fmt.bytes();
        let addr = pdc.addr(false);
        let stride = match pdc.stride() as usize {
            0 => lcd::SCREEN_H * bpp,
            s => s,
        };
        let src = self.hires.lcd(addr, stride, w as u32, bpp);
        let (ow, oh) = (w * k, lcd::SCREEN_H * k);
        #[derive(Clone, Copy)]
        struct Out(*mut u32);
        // SAFETY: each task writes the output columns of its own stored
        // rows only.
        unsafe impl Send for Out {}
        unsafe impl Sync for Out {}
        let o = Out(out.as_mut_ptr());
        let n = out.len();
        let column = |x: usize| {
            let o = o;
            let put = |xx: usize, yy: usize, c: u32| {
                let i = yy * ow + xx;
                assert!(i < n);
                // SAFETY: in bounds; column xx belongs to this task.
                unsafe { *o.0.add(i) = c };
            };
            let Some(col) = mem.slice(addr.wrapping_add((x * stride) as u32), lcd::SCREEN_H * bpp)
            else {
                for dx in 0..k {
                    for yy in 0..oh {
                        put(x * k + dx, yy, 0xFF00_0000);
                    }
                }
                return;
            };
            for i in 0..lcd::SCREEN_H {
                let p = &col[i * bpp..(i + 1) * bpp];
                let hi = src
                    .as_ref()
                    .filter(|s| &s.snap[x * stride + i * bpp..x * stride + (i + 1) * bpp] == p);
                for dx in 0..k {
                    for di in 0..k {
                        let c = match hi {
                            Some(s) => {
                                fmt.decode(&s.hi[(x * k + dx) * s.hi_stride + (i * k + di) * bpp..])
                            }
                            None => fmt.decode(p),
                        };
                        let yy = oh - 1 - (i * k + di);
                        put(x * k + dx, yy, u32::from_le_bytes([c[0], c[1], c[2], 255]));
                    }
                }
            }
        };
        self.pool.run(w, &column);
    }

    /// One screen into `out` (`width * 240` pixels: 400 top, 320
    /// bottom); `right` = the right-eye buffer of the top screen.
    pub fn render_screen(&self, mem: &PhysMem, screen: usize, right: bool, out: &mut [u32]) {
        let w = if screen == 0 {
            lcd::TOP_W
        } else {
            lcd::BOTTOM_W
        };
        lcd::Pdc(self.lcd_regs(screen)).render(mem, w, right, out);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Flow {
    Continue,
    End,
    Jump(u32, u32),
}

/// Collects geometry shader triangles.
struct GsSink {
    slots: [[[f32; 4]; 16]; 4],
    tris: Vec<[OutVert; 3]>,
    outmap: OutMap,
}

impl Emitter for GsSink {
    fn emit(&mut self, out: &[[f32; 4]], vtxid: usize, winding: bool, primitive: bool) {
        self.slots[vtxid & 3].copy_from_slice(&out[..16]);
        if primitive {
            let m = |s: &[[f32; 4]; 16]| self.outmap.map(s);
            let (a, b, c) = (m(&self.slots[0]), m(&self.slots[1]), m(&self.slots[2]));
            self.tris.push(if winding { [a, c, b] } else { [a, b, c] });
        }
    }
}

fn lock(h: &std::sync::Mutex<host::HostGpu>) -> std::sync::MutexGuard<'_, host::HostGpu> {
    h.lock().unwrap_or_else(|p| p.into_inner())
}

/// Bit-exact equality of two uniform files (-0.0 and NaNs included).
fn same_bits(a: &[[f32; 4]; 96], b: &[[f32; 4]; 96]) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Games re-upload their LUTs before nearly every draw, mostly with
    /// the same values. Draw states hold the tables by `Arc`; an unchanged
    /// upload must leave them shared (a changed one copies them, leaving
    /// the held tables as they were).
    #[test]
    fn unchanged_lut_uploads_keep_the_tables_shared() {
        let mut mem = PhysMem::new(false);
        let mut p = Pica::with_threads(1);
        let upload = |p: &mut Pica, mem: &mut PhysMem, v: u32| {
            p.write_reg(mem, LIGHTING_LUT_INDEX as u16, 3 << 8, !0);
            for i in 0..256 {
                p.write_reg(mem, 0x1C8, v + i, !0);
            }
            p.write_reg(mem, FOG_LUT_INDEX as u16, 0, !0);
            for i in 0..128 {
                p.write_reg(mem, 0x0E8, v + i, !0);
            }
            p.write_reg(mem, PROCTEX_LUT as u16, 4 << 8, !0);
            for i in 0..256 {
                p.write_reg(mem, 0x0B0, v + i, !0);
            }
        };
        upload(&mut p, &mut mem, 5);
        // What a draw state built now holds.
        let held = (p.light_luts.clone(), p.fog_lut.clone(), p.proc_luts.clone());
        upload(&mut p, &mut mem, 5);
        assert!(Arc::ptr_eq(&held.0, &p.light_luts), "lighting LUTs copied");
        assert!(Arc::ptr_eq(&held.1, &p.fog_lut), "fog LUT copied");
        assert!(Arc::ptr_eq(&held.2, &p.proc_luts), "procedural LUTs copied");
        upload(&mut p, &mut mem, 6);
        assert!(!Arc::ptr_eq(&held.0, &p.light_luts));
        assert!(!Arc::ptr_eq(&held.1, &p.fog_lut));
        assert!(!Arc::ptr_eq(&held.2, &p.proc_luts));
        assert_eq!((held.0.t[3][7], p.light_luts.t[3][7]), (12, 13));
        assert_eq!((held.1[7], p.fog_lut[7]), (12, 13));
        assert_eq!((held.2.color[7], p.proc_luts.color[7]), (12, 13));
    }
}
