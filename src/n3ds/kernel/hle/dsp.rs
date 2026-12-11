//! "dsp::DSP" — the audio DSP interface (3dbrew "DSP Services"). The
//! DSP firmware is not run: components "load", the semaphore and
//! interrupt events exist, the audio pipe answers with the structure
//! address table (3dbrew "DSP Memory Region"), and every audio frame the
//! HLE mixer (`mix`) plays the sources the application configured in the
//! shared regions before the audio-frame interrupt is raised.

pub mod mix;

use super::{Ctx, Service};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::object::{ObjId, ResetType, read_obj, write_obj};
use aruan_snap::{Reader, Writer};
use std::any::Any;

/// DSP word addresses of the two shared regions the application and the
/// DSP alternate between (process addresses `(addr << 1) + 0x1FF40000`:
/// 0x1FF50000 and 0x1FF58000). The structure addresses are whatever the
/// pipe reports, so both regions are placed inside the 16-bit window.
/// The titles seen so far ignore region 1's entries and use 0x1FF70000
/// (3dbrew's address); the mixer follows whichever one is in use.
const REGION0: u16 = 0x8000;
const REGION1: u16 = 0xC000;
/// Byte offsets of the 15 structures inside a region, in pipe order:
/// frame count, input configs (24 x 192), input status (24 x 12), ADPCM
/// coefficients (24 x 32), DSP configuration, DSP status, output
/// samples, intermediate mix samples, compressor table, debug
/// statistics, three coefficient tables, two surround filters.
const LAYOUT: [u16; 15] = [
    0x0000, 0x0010, 0x1210, 0x1330, 0x1630, 0x1A30, 0x1A70, 0x1F70, 0x4770, 0x6770, 0x6970, 0x6B70,
    0x6D70, 0x6F70, 0x6F90,
];
/// One audio frame: 160 samples at 32728 Hz.
pub const FRAME_TICKS: u64 = crate::n3ds::kernel::TICKS_PER_SEC * 160 / 32728;

#[derive(Default)]
pub struct Dsp {
    semaphore_event: Option<ObjId>,
    /// (interrupt, channel) -> event.
    interrupts: Vec<((u32, u32), ObjId)>,
    /// Bytes waiting in the audio pipe (DSP -> ARM).
    pipe: Vec<u8>,
    loaded: bool,
    semaphore_mask: u32,
    /// The audio pipe was started: audio frames tick.
    pub running: bool,
    pub frames: u64,
    pub mixer: mix::Mixer,
    /// Mixed output not yet taken: interleaved stereo at `mix::RATE`.
    pub out: Vec<i16>,
}

/// Output kept when nobody takes it (one second).
const OUT_CAP: usize = mix::RATE as usize * 2;

impl Dsp {
    /// The address table the audio pipe returns after the DSP starts:
    /// the structure count, then the DSP addresses of the structures in
    /// region 0 and in region 1.
    fn address_table() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&(LAYOUT.len() as u16).to_le_bytes());
        for base in [REGION0, REGION1] {
            for off in LAYOUT {
                v.extend_from_slice(&(base + off / 2).to_le_bytes());
            }
        }
        v
    }

    /// One audio frame: mix 160 samples from the shared regions, then
    /// raise the interrupt the sound thread waits for.
    pub fn frame(&mut self, k: &mut crate::n3ds::kernel::state::Kernel) {
        if !self.running {
            return;
        }
        self.frames += 1;
        let samples = self.mixer.frame(&mut k.mem.phys);
        if self.out.len() + samples.len() * 2 > OUT_CAP {
            let drop = (self.out.len() + samples.len() * 2 - OUT_CAP).min(self.out.len());
            self.out.drain(..drop);
        }
        self.out.extend(samples.iter().flatten());
        for &((i, c), ev) in &self.interrupts {
            if i == 2 && c == 2 {
                k.signal_event(ev);
            }
        }
    }

    fn signal(&self, ctx: &mut Ctx, interrupt: u32, channel: u32) {
        for &((i, c), ev) in &self.interrupts {
            if i == interrupt && c == channel {
                ctx.k.signal_event(ev);
            }
        }
    }
}

impl Service for Dsp {
    fn name(&self) -> &str {
        "dsp::DSP"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // RecvData: the DSP's reply register (1 = ready / started).
            0x0001 => {
                r.push(1);
            }
            // RecvDataIsReady
            0x0002 => {
                r.push(1);
            }
            // SendData / SendDataIsEmpty
            0x0003 => {}
            0x0004 => {
                r.push(1);
            }
            // SetSemaphore / GetSemaphore / ClearSemaphore / MaskSemaphore
            0x0007 | 0x0009 | 0x000A => {}
            0x0008 => {
                r.push(0);
            }
            // CheckSemaphoreRequest
            0x000B => {
                r.push(0);
            }
            // ConvertProcessAddressFromDspDram
            0x000C => {
                r.push((req.p(0) << 1) + 0x1FF4_0000);
            }
            // WriteProcessPipe: on the audio pipe a state change; the DSP
            // answers with the structure addresses.
            0x000D => {
                let channel = req.p(0);
                if channel == 2 {
                    // The first halfword is the state change: 0 start,
                    // 1 stop, others sleep / wakeup (observed: games write
                    // 0 to start, 1 before a restart; the second halfword
                    // varies per game).
                    let buf = req
                        .static_buf(0)
                        .and_then(|(a, n)| ctx.k.mem.read_vec(a, n.min(16) as usize))
                        .unwrap_or_default();
                    let state = buf.first().copied().unwrap_or(0);
                    match state {
                        0 => {
                            self.pipe = Self::address_table();
                            self.running = true;
                            self.mixer = mix::Mixer::default();
                        }
                        1 => self.running = false,
                        _ => {}
                    }
                    self.signal(ctx, 2, 2);
                }
            }
            // ReadPipe / ReadPipeIfPossible
            0x000E | 0x0010 => {
                let (channel, size) = (req.p(0), req.p(2) as usize & 0xFFFF);
                let mut out = Vec::new();
                if channel == 2 {
                    let n = size.min(self.pipe.len());
                    out = self.pipe.drain(..n).collect();
                }
                if req.command() == 0x0010 {
                    r.push(out.len() as u32);
                }
                r.static_buf(0, out);
            }
            // GetPipeReadableSize
            0x000F => {
                let n = if req.p(0) == 2 { self.pipe.len() } else { 0 };
                r.push(n as u32);
            }
            // LoadComponent
            0x0011 => {
                self.loaded = true;
                r.push(1);
                if let Some((addr, size)) = req.mapped_buf(0) {
                    r.mapped(1, addr, size);
                }
            }
            // UnloadComponent
            0x0012 => self.loaded = false,
            // FlushDataCache / InvalidateDCache
            0x0013 | 0x0014 => {}
            // RegisterInterruptEvents
            0x0015 => {
                let key = (req.p(0), req.p(1));
                if let Some(pos) = self.interrupts.iter().position(|(k, _)| *k == key) {
                    let (_, old) = self.interrupts.remove(pos);
                    ctx.k.release(old);
                }
                if let Some(ev) = req.handle(0) {
                    ctx.k.objects.retain(ev);
                    self.interrupts.push((key, ev));
                }
            }
            // GetSemaphoreEventHandle
            0x0016 => {
                let ev = *self
                    .semaphore_event
                    .get_or_insert_with(|| ctx.k.new_event(ResetType::OneShot, "dsp semaphore"));
                r.copy(vec![ev]);
            }
            // SetSemaphoreMask
            0x0017 => self.semaphore_mask = req.p(0),
            // GetHeadphoneStatus
            0x001F => {
                r.push(0);
            }
            // ForceHeadphoneOut
            0x0020 => {}
            // GetIsDspOccupied
            0x0021 => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn save(&self, w: &mut Writer, _k: &crate::n3ds::kernel::state::Kernel) {
        write_obj(w, self.semaphore_event);
        w.u32(self.interrupts.len() as u32);
        for &((i, c), e) in &self.interrupts {
            w.u32(i);
            w.u32(c);
            w.u32(e);
        }
        w.bytes(&self.pipe);
        w.bool(self.loaded);
        w.u32(self.semaphore_mask);
        w.bool(self.running);
        w.u64(self.frames);
        self.mixer.save(w);
    }

    fn load(
        &mut self,
        r: &mut Reader,
        _k: &crate::n3ds::kernel::state::Kernel,
    ) -> aruan_snap::Result<()> {
        self.semaphore_event = read_obj(r)?;
        let n = r.u32()? as usize;
        if n > r.remaining() / 12 {
            return Err("savestate truncated".into());
        }
        self.interrupts = (0..n)
            .map(|_| Ok(((r.u32()?, r.u32()?), r.u32()?)))
            .collect::<aruan_snap::Result<_>>()?;
        self.pipe = r.bytes()?;
        self.loaded = r.bool()?;
        self.semaphore_mask = r.u32()?;
        self.running = r.bool()?;
        self.frames = r.u64()?;
        self.mixer.load(r)?;
        self.out.clear();
        Ok(())
    }
}
