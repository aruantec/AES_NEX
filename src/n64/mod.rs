//! Nintendo 64.
//!
//! `N64` couples the VR4300 (93.75 MHz) to the RCP (62.5 MHz: the RSP,
//! the RDP and the interface units in `bus`). Time is counted in CPU
//! cycles; the CPU runs instruction by instruction between scheduled
//! events (VI lines, AI / PI / SI DMA completion) and the RSP is caught
//! up in slices. A frame is one VI field.
//!
//! Boot: the PIF's IPL1/IPL2 are not Nintendo code here — `boot` does
//! what they are documented to do (hand the cartridge's IPL3, ROM
//! 0x40..0x1000, to SP DMEM, set the PI timing from header word 0) and a
//! few instructions of our own at the reset vector load the CPU state
//! the IPL3 expects (Status, Config, the CIC seed and console type in
//! s3..s7, the stack) before jumping to it. The cartridge's own IPL3
//! then initialises RDRAM, loads the game and starts it.

pub mod ai;
pub mod boot;
pub mod bus;
pub mod cart;
mod idle;
pub mod mem;
pub mod pif;
pub mod rdp;
pub mod ri;
pub mod rsp;
pub mod save;
pub mod threads;
pub mod vi;

pub use ai::AUDIO_HZ;
pub use cart::{Cart, Cic, Tv};
pub use pif::{Accessory, Inputs, Pad, button};
pub use rdp::Renderer;
pub use save::SaveType;

use aruan_snap::{Reader, Writer};
use aruan_vr4300::Vr4300;
use bus::{Bus, CPU_HZ, Ev};
use save::{MEMPAK_SIZE, SaveMem};
use std::path::Path;

const STATE_MAGIC: &[u8; 8] = b"AXN64S01";

/// CPU cycles between RSP catch-ups (and the longest CPU batch).
const SLICE: u64 = 1500;

/// Longest loop body (bytes) the idle-loop check looks at.
const IDLE_SPAN: u64 = 128;

/// Pre-NMI → NMI delay of the reset button (0.5 s).
const PRE_NMI_CYCLES: u64 = (CPU_HZ / 2.0) as u64;

/// Kinds of save data `import_save` accepts (raw, big-endian, as the
/// chip holds it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveKind {
    Eeprom,
    Sram,
    Flash,
    ControllerPak(usize),
}

impl SaveKind {
    /// By file extension: .eep/.eeprom, .sra/.ram, .fla/.flash,
    /// .mpk/.pak (port 1).
    pub fn from_extension(ext: &str) -> Option<SaveKind> {
        Some(match ext.to_ascii_lowercase().as_str() {
            "eep" | "eeprom" => SaveKind::Eeprom,
            "sra" | "ram" | "srm" => SaveKind::Sram,
            "fla" | "flash" => SaveKind::Flash,
            "mpk" | "pak" => SaveKind::ControllerPak(0),
            _ => return None,
        })
    }
}

pub struct N64 {
    pub cpu: Vr4300,
    pub bus: Bus,
    rom_hash: u64,
    frames: u64,
    /// Interrupt lines last given to the CPU.
    ip: u8,
    /// Reset button: pre-NMI asserted, NMI due at this time.
    nmi_at: Option<u64>,
    /// CPU cycles the last frame took (stats).
    pub last_frame_cycles: u64,
    /// Debug: the CPU's PC at every slice start (`examples/n64hot`).
    pub pc_samples: Option<Vec<u64>>,
    /// Skip provably idle CPU loops (same results, less host time).
    pub idle_skip: bool,
    idle: idle::Memo,
}

impl N64 {
    pub fn load(path: &Path) -> Result<N64, String> {
        N64::new(Cart::load(path)?)
    }

    /// Build from raw image bytes (any byte order).
    pub fn from_bytes(rom: Vec<u8>) -> Result<N64, String> {
        N64::new(Cart::parse(rom, "rom")?)
    }

    pub fn new(cart: Cart) -> Result<N64, String> {
        let save = SaveMem::new(cart.save);
        let rom_hash = fnv(&cart.rom);
        let mut n = N64 { cpu: Vr4300::new(), bus: Bus::new(cart, save), rom_hash, frames: 0, ip: 0, nmi_at: None, last_frame_cycles: 0, pc_samples: None, idle_skip: true, idle: idle::Memo::default() };
        n.bus.set_rdp_threaded(true);
        n.power_on();
        Ok(n)
    }

    /// Replace the detected save chip (call before running; the save
    /// memory starts blank).
    pub fn set_save_type(&mut self, t: SaveType) {
        self.bus.cart.save = t;
        self.bus.save = SaveMem::new(t);
    }

    pub fn save_type(&self) -> SaveType {
        self.bus.save.kind
    }

    /// Cold boot.
    fn power_on(&mut self) {
        self.cpu.reset();
        let b = &mut self.bus;
        b.mi_intr = 0;
        b.mi_mask = 0;
        b.now = 0;
        b.events = [u64::MAX; bus::EVENTS];
        b.pif.power_on(b.cart.cic.seed());
        boot::hle_ipl2(b, false);
        let lc = b.line_cycles();
        b.schedule(Ev::Line, lc);
        self.ip = 0;
        self.cpu.set_ip(0);
        self.nmi_at = None;
    }

    /// The reset button: pre-NMI interrupt now, NMI half a second later
    /// (the game gets to save state in between).
    pub fn reset(&mut self) {
        if self.nmi_at.is_none() {
            self.nmi_at = Some(self.bus.now + PRE_NMI_CYCLES);
        }
    }

    /// Power cycle (save memory and Controller Paks are kept).
    pub fn hard_reset(&mut self) {
        let t = self.bus.save.kind;
        let save = std::mem::replace(&mut self.bus.save, SaveMem::new(t));
        let paks = std::mem::take(&mut self.bus.pif.paks);
        let pads = self.bus.pif.pads;
        let acc = self.bus.pif.accessory;
        let cart = self.bus.cart.clone();
        let threaded = self.bus.rdp.threaded();
        let threads = self.bus.rdp.threads();
        let renderer = self.bus.rdp.renderer();
        let (scale, filters, pipelined) = (
            self.bus.vi.scale,
            self.bus.vi.filters,
            self.bus.vi.pipelined,
        );
        self.bus = Bus::new(cart, save);
        self.bus.rdp.set_threads(threads, &mut self.bus.rdram);
        self.bus.set_rdp_threaded(threaded);
        if renderer != Renderer::Software {
            let _ = self.bus.rdp.set_renderer(renderer);
        }
        self.set_upscale(scale);
        self.bus.vi.filters = filters;
        self.bus.vi.pipelined = pipelined;
        self.bus.pif.paks = paks;
        self.bus.pif.pads = pads;
        self.bus.pif.accessory = acc;
        self.cpu = Vr4300::new();
        self.power_on();
    }

    fn nmi(&mut self) {
        self.nmi_at = None;
        boot::hle_ipl2(&mut self.bus, true);
        self.cpu.nmi();
    }

    pub fn pal(&self) -> bool {
        self.bus.cart.tv == Tv::Pal
    }

    /// Fields per second.
    pub fn refresh_rate(&self) -> f64 {
        let vi = &self.bus.vi;
        let lines = if vi.interlaced() { vi.field_lines() as f64 + 0.5 - vi.field as u32 as f64 } else { vi.field_lines() as f64 };
        vi.vi_hz(self.bus.mpal) / (vi.line_clocks() as f64 * lines)
    }

    pub fn set_inputs(&mut self, i: Inputs) {
        self.bus.pif.pads = i.pads;
    }

    /// Plug an accessory into controller port `port` (0-3), live: the
    /// game sees the new pak as just inserted on its next status poll and
    /// identifies it again. The Controller Pak's contents are kept while
    /// another accessory is in (they stay in `nvram`).
    pub fn set_accessory(&mut self, port: usize, a: Accessory) {
        let now = self.bus.now;
        self.bus.pif.set_accessory(port, a, now);
        // Before the first frame it was in at power-on, not inserted.
        if self.frames == 0 {
            self.bus.pif.settle(port);
        }
    }

    pub fn accessory(&self, port: usize) -> Accessory {
        self.bus.pif.accessory.get(port).copied().unwrap_or(Accessory::None)
    }

    /// Rumble motor state per controller.
    pub fn rumble(&self) -> [bool; 4] {
        self.bus.pif.rumble
    }

    /// Share of the last frame the port's Rumble Pak motor ran (0..1):
    /// games drive it with on/off patterns, this is their strength.
    pub fn rumble_duty(&self, port: usize) -> f32 {
        self.bus.pif.rumble_duty(port)
    }

    /// Debug counters of the port's Rumble Pak: how often the game
    /// unlocked it (its identify sequence) and started the motor.
    pub fn rumble_counters(&self, port: usize) -> (u32, u32) {
        let p = &self.bus.pif;
        (p.unlocks.get(port).copied().unwrap_or(0), p.motor_starts.get(port).copied().unwrap_or(0))
    }

    /// The port's Controller Pak holds notes (game saves).
    pub fn pak_in_use(&self, port: usize) -> bool {
        self.bus.pif.paks.get(port).is_some_and(|p| save::mempak_in_use(p))
    }

    /// Rasterize on a worker thread (default) or in line. The results
    /// are bit-identical; in line is the reference.
    pub fn set_rdp_threaded(&mut self, on: bool) {
        self.bus.set_rdp_threaded(on);
    }

    /// Wait for the RDP worker: call before reading `bus.rdram`
    /// directly (the public API does this itself).
    pub fn sync_rdp(&mut self) {
        self.bus.rdp.sync();
    }

    /// Run until the VI finishes the next field.
    pub fn run_frame(&mut self) {
        let start = self.bus.now;
        self.bus.frame_done = false;
        let limit = start + 4 * 1_600_000;
        while !self.bus.frame_done && self.bus.now < limit {
            self.run_slice(SLICE);
        }
        self.last_frame_cycles = self.bus.now - start;
        self.bus.pif.end_frame(self.bus.now);
        self.frames += 1;
    }

    /// Execute one CPU instruction (debug tracing); the RSP and events
    /// are caught up as in `run_frame`.
    pub fn step(&mut self) {
        self.run_slice(1);
    }

    /// Run the CPU for up to `max` cycles (stopping at the next event),
    /// then catch the RSP up and fire due events.
    fn run_slice(&mut self, max: u64) {
        let b = &mut self.bus;
        let mut target = b.next_event().min(b.now + max);
        if let Some(t) = self.nmi_at {
            target = target.min(t);
        }
        let begin = b.now;
        if let Some(v) = self.pc_samples.as_mut() {
            v.push(self.cpu.pc);
        }
        let ip = b.rcp_irq() as u8 | if self.nmi_at.is_some() { 4 } else { 0 };
        if ip != self.ip {
            self.ip = ip;
            self.cpu.set_ip(ip);
        }
        let skip = self.idle_skip && b.io_trace.is_none();
        self.idle.reset(b);
        // The recompiler: same results; it returns after device stores
        // (interrupt lines) and, when idle loops are skipped, on short
        // backward jumps.
        while self.cpu.jit_enabled() && b.now < target {
            let span = if skip { IDLE_SPAN } else { 0 };
            let exit = self.cpu.run_jit(b, target - b.now, span);
            let ip = b.rcp_irq() as u8 | if self.nmi_at.is_some() { 4 } else { 0 };
            if ip != self.ip {
                self.ip = ip;
                self.cpu.set_ip(ip);
            }
            if exit == aruan_vr4300::JitExit::Loop && skip {
                idle::probe(&mut self.cpu, b, &mut self.idle, target);
            }
        }
        while b.now < target {
            let pc = self.cpu.pc;
            b.now += self.cpu.step(b) as u64;
            if b.stall != 0 {
                self.cpu.stall(b.stall);
                b.now += b.stall as u64;
                b.stall = 0;
            }
            // Only CPU stores move the RCP's interrupt lines between
            // events (MI mask, acknowledges, SP/DP writes).
            let ip = b.rcp_irq() as u8 | if self.nmi_at.is_some() { 4 } else { 0 };
            if ip != self.ip {
                self.ip = ip;
                self.cpu.set_ip(ip);
            }
            // A short backward jump just landed: maybe an idle loop.
            let to = self.cpu.pc;
            if skip && to < pc && pc - to <= IDLE_SPAN && !self.cpu.delay_slot {
                idle::probe(&mut self.cpu, b, &mut self.idle, target);
            }
        }
        if b.profile {
            let t0 = std::time::Instant::now();
            b.catch_up_rsp(b.now - begin);
            let t1 = std::time::Instant::now();
            b.run_events();
            b.rdp.poll();
            let t2 = std::time::Instant::now();
            b.prof[0] += (t1 - t0).as_nanos() as u64;
            b.prof[1] += (t2 - t1).as_nanos() as u64;
        } else {
            b.catch_up_rsp(b.now - begin);
            b.run_events();
            b.rdp.poll();
        }
        if self.nmi_at.is_some_and(|t| b.now >= t) {
            self.nmi();
        }
    }

    /// The finished picture: 0x00RRGGBB, (pixels, width, height):
    /// 640 x 480 (576 PAL), times the upscale factor.
    pub fn framebuffer(&self) -> (&[u32], usize, usize) {
        self.bus.vi.picture()
    }

    #[cfg(feature = "host-gpu")]
    pub fn display_buffer(&self) -> Option<(std::sync::Arc<wgpu::Buffer>, usize, usize)> {
        self.bus.vi.gpu_frame()
    }

    /// Internal resolution: draw every frame buffer a second time at `n`
    /// times the native resolution (1 = off, the exact native picture;
    /// 2..=8) and show that. Emulation is unchanged: games still see
    /// the native frame buffers in RDRAM.
    pub fn set_upscale(&mut self, n: u32) {
        let n = n.clamp(1, 8);
        self.bus.rdp.set_upscale(n);
        self.bus.vi.set_scale(n);
        self.bus.vi.threads = threads::split(self.bus.rdp.threads(), n).vi;
    }

    pub fn upscale(&self) -> u32 {
        self.bus.vi.scale
    }

    /// Draw the upscaled pictures on the host GPU (`Renderer::Gpu`) or in
    /// software (the default; the reference). RDRAM is drawn by the
    /// software rasterizer either way, so emulation and savestates are
    /// identical. Err, and software stays, without a usable GPU
    /// (`N64_GPU=off` simulates that); a device error later goes back to
    /// software by itself. At 1x nothing is upscaled: both are the native
    /// picture.
    pub fn set_renderer(&mut self, r: Renderer) -> Result<(), String> {
        self.bus.rdp.set_renderer(r)?;
        self.bus.vi.threads = threads::split(self.bus.rdp.threads(), self.upscale()).vi;
        Ok(())
    }

    /// The renderer of the upscaled pictures (`set_renderer`; it falls back
    /// to software after a device error).
    pub fn renderer(&self) -> Renderer {
        self.bus.rdp.renderer()
    }

    /// The GPU adapter while the GPU renderer is on.
    pub fn gpu_adapter(&self) -> Option<String> {
        self.bus.rdp.gpu_adapter()
    }

    /// Host threads the core may keep busy, the emulation thread
    /// included: the RDP worker's band helpers, the upscaled drawing and
    /// the VI scan-out share them (`threads::split`). 0 = the default:
    /// `N64_THREADS` from the environment, else the hardware threads
    /// less one (left to the front end).
    pub fn set_threads(&mut self, n: usize) {
        self.bus.rdp.set_threads(n, &mut self.bus.rdram);
        self.bus.vi.threads = threads::split(self.bus.rdp.threads(), self.upscale()).vi;
    }

    /// Upscaled pictures: scan field N out on the drawing threads while
    /// the emulation runs on, showing it from the end of field N + 1
    /// (default; one field of extra latency for a steadier frame rate),
    /// or wait for each scan-out at once (off). The native path is
    /// unaffected.
    pub fn set_pipelined_scan_out(&mut self, on: bool) {
        self.bus.vi.pipelined = on;
        if !on {
            self.bus.vi.finish_pending(&self.bus.rdp);
        }
    }

    /// The thread budget in use (`set_threads`).
    pub fn threads(&self) -> usize {
        self.bus.rdp.threads()
    }

    /// The VI's anti-alias, divot and de-dither filters (default on, as
    /// the console does; off gives a crisper picture).
    pub fn set_vi_filters(&mut self, on: bool) {
        self.bus.vi.filters = on;
    }

    /// Interleaved stereo i16 at `AUDIO_HZ` since the last call.
    pub fn take_audio(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.bus.ai.out)
    }

    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    /// Text the game wrote to the IS-Viewer debug port.
    pub fn take_log(&mut self) -> String {
        std::mem::take(&mut self.bus.log)
    }

    /// Battery-backed memory, one blob: the cartridge save chip's bytes
    /// (`SaveType::size`, raw big-endian — EEPROM 512/2048, SRAM 32 KiB,
    /// FlashRAM 128 KiB; `Auto` = 2 KiB EEPROM then 128 KiB) followed by
    /// the four Controller Paks (32 KiB each, ports 1-4).
    pub fn nvram(&self) -> Option<Vec<u8>> {
        let mut v = self.bus.save.blob();
        for p in &self.bus.pif.paks {
            v.extend_from_slice(p);
        }
        Some(v)
    }

    pub fn set_nvram(&mut self, data: &[u8]) {
        let n = self.bus.save.kind.size().min(data.len());
        self.bus.save.set_blob(&data[..n]);
        let mut rest = &data[n..];
        for p in self.bus.pif.paks.iter_mut() {
            if rest.len() < MEMPAK_SIZE {
                break;
            }
            p.copy_from_slice(&rest[..MEMPAK_SIZE]);
            rest = &rest[MEMPAK_SIZE..];
        }
    }

    /// Load a save file in its raw (big-endian) form, e.g. a `.eeprom`
    /// of 512/2048 bytes, a 32 KiB `.ram` SRAM, a 128 KiB FlashRAM, or a
    /// 32 KiB Controller Pak.
    pub fn import_save(&mut self, kind: SaveKind, data: &[u8]) -> Result<(), String> {
        match kind {
            SaveKind::Eeprom => {
                let want = if data.len() > 512 { SaveType::Eeprom16k } else { SaveType::Eeprom4k };
                if self.bus.save.eeprom.len() < data.len().min(2048) && self.bus.save.kind != SaveType::Auto {
                    self.set_save_type(want);
                }
                let s = &mut self.bus.save;
                let n = s.eeprom.len().min(data.len());
                s.eeprom[..n].copy_from_slice(&data[..n]);
            }
            SaveKind::Sram | SaveKind::Flash => {
                let flash = kind == SaveKind::Flash || data.len() == 0x20000;
                let ok = match self.bus.save.kind {
                    SaveType::Auto => true,
                    SaveType::Flash => flash,
                    SaveType::Sram | SaveType::Sram3 => !flash,
                    _ => false,
                };
                if !ok {
                    self.set_save_type(if flash { SaveType::Flash } else { SaveType::Sram });
                }
                let s = &mut self.bus.save;
                if flash && s.kind == SaveType::Auto {
                    s.flash_seen = true;
                }
                let n = s.sram.len().min(data.len());
                s.sram[..n].copy_from_slice(&data[..n]);
            }
            SaveKind::ControllerPak(port) => {
                let p = self.bus.pif.paks.get_mut(port).ok_or("no such controller port")?;
                if data.len() != MEMPAK_SIZE {
                    return Err(format!("a Controller Pak image is {MEMPAK_SIZE} bytes"));
                }
                p.copy_from_slice(data);
            }
        }
        Ok(())
    }

    /// Load a save file by its extension (`SaveKind::from_extension`).
    pub fn import_save_file(&mut self, path: &Path) -> Result<(), String> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let kind = SaveKind::from_extension(ext).ok_or_else(|| format!("{}: unknown save type", path.display()))?;
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.import_save(kind, &data)
    }

    /// Physical-address read as the CPU would see it (debug, tests).
    pub fn peek32(&mut self, paddr: u32) -> u32 {
        self.bus.read_word(paddr)
    }

    pub fn save_state(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.buf.extend_from_slice(STATE_MAGIC);
        w.u64(self.rom_hash);
        self.cpu.save(&mut w);
        self.bus.save(&mut w);
        w.u64(self.frames);
        w.u8(self.ip);
        w.u64(self.nmi_at.unwrap_or(u64::MAX));
        w.bool(self.bus.boot_rsp_hle);
        self.bus.pif.save_ext(&mut w);
        w.buf
    }

    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 16 || &data[..8] != STATE_MAGIC {
            return Err("not an N64 savestate".into());
        }
        let mut r = Reader::new(&data[8..]);
        if r.u64()? != self.rom_hash {
            return Err("savestate is from another game".into());
        }
        let backup = self.save_state();
        let res = self.load_inner(&mut r);
        if res.is_err() {
            let mut r = Reader::new(&backup[16..]);
            let _ = self.load_inner(&mut r);
        }
        res
    }

    fn load_inner(&mut self, r: &mut Reader) -> Result<(), String> {
        self.cpu.load(r)?;
        self.bus.load(r)?;
        self.frames = r.u64()?;
        self.ip = r.u8()?;
        self.cpu.set_ip(self.ip);
        let t = r.u64()?;
        self.nmi_at = (t != u64::MAX).then_some(t);
        // The 6105 boot stand-in waits for the first RSP start after a
        // boot; a state from later must not leave it armed (this
        // instance's own power-on armed it): the game's next RSP task
        // went to it instead and never ran, so 6105 games (Majora's
        // Mask, Conker) froze after a load. States from before the flag
        // was saved come from running games.
        self.bus.boot_rsp_hle = r.remaining() > 0 && r.bool()?;
        // Accessories and the motor bookkeeping came later still.
        if r.remaining() > 0 {
            self.bus.pif.load_ext(r)?;
        } else {
            self.bus.pif.reset_ext(self.bus.now);
        }
        Ok(())
    }

    pub fn debug_report(&self) -> String {
        self.bus.rdp.wait();
        let c = &self.cpu;
        let b = &self.bus;
        let cart = &b.cart;
        let mut s = format!(
            "N64 \"{}\" {} v{} {:?} CIC {} save {:?}\nCPU pc {:016X} ra {:016X} sp {:016X} cycles {}\n",
            cart.title,
            String::from_utf8_lossy(&cart.game_code),
            cart.version,
            cart.tv,
            cart.cic.name(),
            b.save.kind,
            c.pc,
            c.gpr[31],
            c.gpr[29],
            c.cycles
        );
        s.push_str(&format!(
            "MI mode {:03X} intr {:02X} mask {:02X} | frame {} fields {} line {} field {}\n",
            b.mi_mode, b.mi_intr, b.mi_mask, self.frames, b.vi.fields, b.vi.line, b.vi.field as u8
        ));
        let v = &b.vi.regs;
        s.push_str(&format!(
            "VI ctrl {:05X} origin {:06X} width {} vintr {} vsync {} hsync {:X} h {:08X} v {:08X} xs {:08X} ys {:08X}\n",
            v[0], v[1], v[2], v[3], v[6], v[7], v[9], v[10], v[12], v[13]
        ));
        s.push_str(&format!(
            "AI dac {} queued {} enabled {} | PI status {:X} dom1 {:?} | SI status {:X}\n",
            b.ai.dacrate, b.ai.count, b.ai.enabled, b.pi_status, b.pi_dom[0], b.si_status
        ));
        let st = &b.stats;
        s.push_str(&format!(
            "stats: pi {} si {} ai {} vi-intr {} sp-start {} dp-writes {} | last frame {} cycles\n",
            st.pi_dmas, st.si_dmas, st.ai_buffers, st.vi_intrs, st.sp_starts, st.dp_writes, self.last_frame_cycles
        ));
        s.push_str(&format!(
            "osTvType {} osMemSize {:08X} | CIC challenges {}\n",
            rd32(&b.rdram.mem, 0x300),
            rd32(&b.rdram.mem, 0x318),
            b.pif.challenges
        ));
        s
    }

    /// Debug pictures: the raw frame buffer as VI_ORIGIN / VI_WIDTH say.
    pub fn debug_views(&mut self) -> Vec<(&'static str, usize, usize, Vec<u32>)> {
        self.bus.rdp.sync();
        let b = &self.bus;
        let w = (b.vi.regs[vi::WIDTH] & 0xFFF) as usize;
        let origin = (b.vi.regs[vi::ORIGIN] & 0xFF_FFFF) as usize;
        let bpp32 = b.vi.regs[vi::CTRL] & 3 == 3;
        let mut out = Vec::new();
        if w > 0 && w <= 1024 {
            let h = (w * 3 / 4).max(1);
            let mut px = vec![0u32; w * h];
            for (i, p) in px.iter_mut().enumerate() {
                if bpp32 {
                    let a = (origin + i * 4) & (mem::RDRAM_SIZE - 4);
                    *p = rd32(&b.rdram.mem, a) >> 8;
                } else {
                    let a = (origin + i * 2) & (mem::RDRAM_SIZE - 2);
                    let v = u16::from_be_bytes([b.rdram.mem[a], b.rdram.mem[a + 1]]) as u32;
                    let e = |c: u32| ((c & 31) << 3) | ((c & 31) >> 2);
                    *p = (e(v >> 11) << 16) | (e(v >> 6) << 8) | e(v >> 1);
                }
            }
            out.push(("framebuffer", w, h, px));
        }
        // TMEM, one grey pixel per byte, 64 bytes per row.
        let t = &b.rdp.raster().tmem.bytes;
        out.push(("tmem", 64, t.len() / 64, t.iter().map(|&v| (v as u32) * 0x01_0101).collect()));
        out
    }
}

fn rd32(m: &[u8], a: usize) -> u32 {
    u32::from_be_bytes([m[a], m[a + 1], m[a + 2], m[a + 3]])
}

/// FNV-1a: ties savestates to the game they came from.
fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> N64 {
        N64::from_bytes(cart::test_image(0x101000)).unwrap()
    }

    /// The 6105 boot stand-in is armed by power-on until the first RSP
    /// start. A state saved after that, loaded into a freshly booted
    /// 6105 game, must disarm it: it took the game's next RSP task and
    /// the game froze (Majora's Mask and Conker states never resumed).
    #[test]
    fn loading_a_state_restores_the_boot_rsp_stand_in() {
        let mut a = machine();
        a.bus.boot_rsp_hle = false;
        let s = a.save_state();
        let mut b = machine();
        b.bus.boot_rsp_hle = true;
        b.load_state(&s).unwrap();
        assert!(!b.bus.boot_rsp_hle);
        // A state from before that start keeps it armed.
        a.bus.boot_rsp_hle = true;
        let s = a.save_state();
        b.load_state(&s).unwrap();
        assert!(b.bus.boot_rsp_hle);
    }

    /// A loaded state shows the frame that was on screen when it was
    /// saved, and the run continues identically from it.
    #[test]
    fn savestate_restores_frame_and_replays() {
        let mut n = machine();
        for _ in 0..3 {
            n.run_frame();
        }
        n.bus.vi.frame.iter_mut().enumerate().for_each(|(i, p)| *p = i as u32 & 0xFF_FFFF);
        let st = n.save_state();
        let shown: Vec<u32> = n.framebuffer().0.to_vec();
        n.run_frame();
        n.run_frame();
        let after = n.save_state();
        n.bus.vi.frame.fill(0);
        n.load_state(&st).unwrap();
        assert_eq!(n.framebuffer().0, &shown[..]);
        n.run_frame();
        n.run_frame();
        assert_eq!(n.save_state(), after);
    }

    /// Upscaled: savestates carry the native-size picture (no shadow
    /// state); a load shows the saved frame at the upscaled size, and
    /// the run continues as the unscaled one does.
    #[test]
    fn upscaled_savestate_shows_the_saved_frame() {
        let mut n = machine();
        n.set_upscale(2);
        for _ in 0..3 {
            n.run_frame();
        }
        let (w, h) = (n.framebuffer().1, n.framebuffer().2);
        assert_eq!((w, h), (1280, 960));
        let v = &mut n.bus.vi;
        v.hi_frame.iter_mut().enumerate().for_each(|(i, p)| {
            // A picture of 2x2 blocks: averages back exactly.
            let (x, y) = (i % 1280 / 2, i / 1280 / 2);
            *p = ((x + y * 640) as u32) & 0xFF_FFFF;
        });
        let st = n.save_state();
        let shown = n.framebuffer().0.to_vec();
        n.run_frame();
        n.load_state(&st).unwrap();
        assert_eq!(n.framebuffer().0, &shown[..]);
        assert_eq!(n.upscale(), 2);
        // The same state runs on identically with upscaling off.
        let mut m = machine();
        m.load_state(&st).unwrap();
        n.run_frame();
        m.run_frame();
        n.sync_rdp();
        m.sync_rdp();
        assert_eq!(n.bus.rdram.mem, m.bus.rdram.mem);
    }

    #[test]
    fn savestate_rejects_other_games() {
        let n = machine();
        let st = n.save_state();
        let mut img = cart::test_image(0x101000);
        img[0x2000] = 1;
        let mut m = N64::from_bytes(img).unwrap();
        assert!(m.load_state(&st).is_err());
        assert!(m.load_state(b"garbage!").is_err());
    }

    /// nvram = save chip bytes, then four 32 KiB Controller Paks.
    #[test]
    fn nvram_layout_round_trips() {
        let mut n = machine();
        n.set_save_type(SaveType::Eeprom4k);
        n.import_save(SaveKind::Eeprom, &[0xAB; 512]).unwrap();
        n.import_save(SaveKind::ControllerPak(2), &vec![0x5A; MEMPAK_SIZE]).unwrap();
        let blob = n.nvram().unwrap();
        assert_eq!(blob.len(), 512 + 4 * MEMPAK_SIZE);
        assert_eq!(blob[0], 0xAB);
        assert_eq!(blob[512 + 2 * MEMPAK_SIZE], 0x5A);
        let mut m = machine();
        m.set_save_type(SaveType::Eeprom4k);
        m.set_nvram(&blob);
        assert_eq!(m.nvram().unwrap(), blob);
    }

    /// Savestates carry the accessories and the motor; states without
    /// that part (the earlier format) still load and keep the host's
    /// choice.
    #[test]
    fn savestate_carries_accessories() {
        let mut n = machine();
        n.set_accessory(0, Accessory::RumblePak);
        n.set_accessory(1, Accessory::None);
        n.bus.pif.rumble[0] = true;
        let st = n.save_state();
        let mut m = machine();
        m.load_state(&st).unwrap();
        assert_eq!(m.accessory(0), Accessory::RumblePak);
        assert_eq!(m.accessory(1), Accessory::None);
        assert!(m.rumble()[0]);
        m.run_frame();
        assert_eq!(m.rumble_duty(0), 1.0);
        assert_eq!(m.save_state().len(), st.len());

        // The earlier format: everything up to the boot flag.
        let old = &st[..st.len() - (4 * 23 + 8)];
        let mut m = machine();
        m.set_accessory(0, Accessory::ControllerPak);
        m.load_state(old).unwrap();
        assert_eq!(m.accessory(0), Accessory::ControllerPak);
        assert!(!m.rumble()[0]);
        m.run_frame();
        assert_eq!(m.rumble_duty(0), 0.0);
    }

    /// A 16 Kbit .eeprom file on an unknown game picks the 16K chip; a
    /// 32 KiB .ram file is SRAM.
    #[test]
    fn import_picks_the_chip_by_size() {
        let mut n = machine();
        n.set_save_type(SaveType::None);
        n.import_save(SaveKind::Eeprom, &[1; 2048]).unwrap();
        assert_eq!(n.save_type(), SaveType::Eeprom16k);
        n.import_save(SaveKind::Sram, &[2; 0x8000]).unwrap();
        assert_eq!(n.save_type(), SaveType::Sram);
        assert_eq!(n.bus.save.sram[0], 2);
    }
}
