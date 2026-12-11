//! "gsp::Gpu" — the GPU service (3dbrew "GSP Services", "GSP Shared
//! Memory"): the interrupt relay queue, framebuffer info, the GX command
//! queue and register access, handed to a `GxBackend`.

use super::{Ctx, Service};
use crate::n3ds::kernel::gx::{Fill, FrameBuffer, GxBackend, Screen, TexCopy, Transfer};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::object::{ObjId, read_obj, write_obj};
use crate::n3ds::kernel::state::Kernel;
use crate::n3ds::kernel::vm::perm;
use aruan_snap::{Reader, Writer};
use std::any::Any;

/// Interrupt ids of the relay queue.
pub mod irq {
    pub const PSC0: u8 = 0;
    pub const PSC1: u8 = 1;
    pub const PDC0: u8 = 2;
    pub const PDC1: u8 = 3;
    pub const PPF: u8 = 4;
    pub const P3D: u8 = 5;
    pub const DMA: u8 = 6;
}

const QUEUE: u32 = 0x800;
const RESULT_FIRST_INIT: u32 = 0x2A07;

#[derive(Default)]
pub struct Gsp {
    pub shm: Option<ObjId>,
    pub event: Option<ObjId>,
    pub rights: bool,
    registered: bool,
    pub lcd_black: bool,
    /// Current framebuffer per screen (physical addresses).
    pub fb: [Option<FrameBuffer>; 2],
    /// The (left, right) framebuffer VAs the client gave, per screen
    /// (ImportDisplayCaptureInfo returns VAs, `fb` holds physical ones).
    fb_va: [(u32, u32); 2],
    pub commands: u64,
    pub interrupts: u64,
}

fn screen(i: usize) -> Screen {
    if i == 0 { Screen::Top } else { Screen::Bottom }
}

impl Gsp {
    /// Push an interrupt into the client's queue and signal its event.
    pub fn interrupt(&mut self, k: &mut Kernel, id: u8) {
        let (Some(shm), Some(ev)) = (self.shm, self.event) else {
            return;
        };
        let base = 0; // client 0
        let offset = k.shm_read8(shm, base) as u32;
        let count = k.shm_read8(shm, base + 1) as u32;
        let flags = k.shm_read8(shm, base + 3);
        let pdc = id == irq::PDC0 || id == irq::PDC1;
        if pdc {
            if flags & 1 != 0 {
                return;
            }
            if count >= 0x20 {
                let at = base + if id == irq::PDC0 { 4 } else { 8 };
                let n = k.shm_read32(shm, at);
                k.shm_write32(shm, at, n.wrapping_add(1));
                return;
            }
        } else if count >= 0x34 {
            k.shm_write8(shm, base + 2, 1);
            return;
        }
        let slot = (offset + count) % 0x34;
        k.shm_write8(shm, base + 0xC + slot, id);
        k.shm_write8(shm, base + 1, (count + 1) as u8);
        self.interrupts += 1;
        k.signal_event(ev);
    }

    /// Top and bottom V-blank: apply new framebuffer info, PDC0/PDC1.
    pub fn vblank(&mut self, k: &mut Kernel, gx: &mut dyn GxBackend) {
        self.update_framebuffers(k, gx);
        gx.vblank(&mut k.mem.phys);
        k.trace.vblanks += 1;
        self.interrupt(k, irq::PDC0);
        self.interrupt(k, irq::PDC1);
    }

    fn update_framebuffers(&mut self, k: &mut Kernel, gx: &mut dyn GxBackend) {
        let Some(shm) = self.shm else {
            return;
        };
        for s in 0..2 {
            let info = 0x200 + s as u32 * 0x40;
            let flag = k.shm_read8(shm, info + 1);
            if flag & 1 == 0 {
                continue;
            }
            let idx = k.shm_read8(shm, info) as u32 & 1;
            let e = info + 4 + idx * 0x1C;
            let w: Vec<u32> = (0..7).map(|i| k.shm_read32(shm, e + i * 4)).collect();
            k.shm_write8(shm, info + 1, 0);
            self.set_framebuffer(k, gx, s, &w);
        }
    }

    /// Make a framebuffer info entry (7 words) current for screen `s`.
    fn set_framebuffer(&mut self, k: &mut Kernel, gx: &mut dyn GxBackend, s: usize, w: &[u32]) {
        let pa = |va: u32| k.mem.paddr(va).unwrap_or(0);
        let fb = FrameBuffer {
            active: w[0],
            left: pa(w[1]),
            right: pa(w[2]),
            stride: w[3],
            format: w[4],
            select: w[5],
        };
        self.fb[s] = Some(fb);
        self.fb_va[s] = (w[1], w[2]);
        k.trace.buffer_swaps += 1;
        gx.present(&mut k.mem.phys, screen(s), &fb);
    }

    /// Run the client's GX command queue.
    pub fn run_queue(&mut self, k: &mut Kernel, gx: &mut dyn GxBackend) {
        let Some(shm) = self.shm else {
            return;
        };
        for _ in 0..15 {
            let idx = k.shm_read8(shm, QUEUE) as u32;
            let count = k.shm_read8(shm, QUEUE + 1);
            let halt = k.shm_read8(shm, QUEUE + 3) & 1 != 0;
            if count == 0 || halt {
                break;
            }
            let at = QUEUE + 0x20 + (idx % 15) * 0x20;
            let cmd: Vec<u32> = (0..8).map(|i| k.shm_read32(shm, at + i * 4)).collect();
            k.shm_write8(shm, QUEUE, ((idx + 1) % 15) as u8);
            k.shm_write8(shm, QUEUE + 1, count - 1);
            self.execute(k, gx, &cmd);
            if (cmd[0] >> 16) & 1 != 0 {
                break;
            }
        }
    }

    /// Execute one GX command (8 words).
    pub fn execute(&mut self, k: &mut Kernel, gx: &mut dyn GxBackend, c: &[u32]) {
        self.commands += 1;
        let pa = |k: &Kernel, va: u32| k.mem.paddr(va);
        match c[0] & 0xFF {
            0 => {
                k.trace.gx("RequestDma");
                if let (Some(s), Some(d)) = (pa(k, c[1]), pa(k, c[2])) {
                    gx.dma(&mut k.mem.phys, s, d, c[3]);
                }
                self.interrupt(k, irq::DMA);
            }
            1 => {
                k.trace.gx("ProcessCommandList");
                if let Some(p) = pa(k, c[1]) {
                    gx.process_command_list(&mut k.mem.phys, p, c[2]);
                }
                self.interrupt(k, irq::P3D);
            }
            2 => {
                k.trace.gx("MemoryFill");
                let fill = |k: &Kernel, s: u32, v: u32, e: u32, ctl: u16| -> Option<Fill> {
                    if s == 0 {
                        return None;
                    }
                    Some(Fill {
                        start: pa(k, s)?,
                        end: pa(k, e.saturating_sub(1))? + 1,
                        value: v,
                        control: ctl,
                    })
                };
                let f0 = fill(k, c[1], c[2], c[3], c[7] as u16);
                let f1 = fill(k, c[4], c[5], c[6], (c[7] >> 16) as u16);
                gx.memory_fill(&mut k.mem.phys, [f0, f1]);
                if c[1] != 0 {
                    self.interrupt(k, irq::PSC0);
                } else if c[4] != 0 {
                    self.interrupt(k, irq::PSC1);
                }
            }
            3 => {
                k.trace.gx("DisplayTransfer");
                if let (Some(s), Some(d)) = (pa(k, c[1]), pa(k, c[2])) {
                    gx.display_transfer(
                        &mut k.mem.phys,
                        &Transfer {
                            src: s,
                            dst: d,
                            in_dim: c[3],
                            out_dim: c[4],
                            flags: c[5],
                        },
                    );
                }
                self.update_framebuffers(k, gx);
                self.interrupt(k, irq::PPF);
            }
            4 => {
                k.trace.gx("TextureCopy");
                if let (Some(s), Some(d)) = (pa(k, c[1]), pa(k, c[2])) {
                    gx.texture_copy(
                        &mut k.mem.phys,
                        &TexCopy {
                            src: s,
                            dst: d,
                            size: c[3],
                            in_line: c[4],
                            out_line: c[5],
                            flags: c[6],
                        },
                    );
                }
                self.update_framebuffers(k, gx);
                self.interrupt(k, irq::PPF);
            }
            5 => {
                k.trace.gx("FlushCacheRegions");
                for i in 0..3 {
                    let (a, n) = (c[1 + i * 2], c[2 + i * 2]);
                    if n == 0 {
                        break;
                    }
                    if let Some(p) = pa(k, a) {
                        gx.flush(&mut k.mem.phys, p, n);
                    }
                }
            }
            other => {
                k.trace.note(format!("unknown GX command {other:#x}"));
            }
        }
    }
}

impl Service for Gsp {
    fn name(&self) -> &str {
        "gsp::Gpu"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // WriteHWRegs
            0x0001 => {
                let (base, size) = (req.p(0), req.p(1).min(0x80));
                if let Some((addr, _)) = req.static_buf(0) {
                    for i in 0..size / 4 {
                        let v = ctx.k.mem.read32(addr + i * 4).unwrap_or(0);
                        ctx.gx.write_reg(&mut ctx.k.mem.phys, base + i * 4, v);
                    }
                }
            }
            // WriteHWRegsWithMask
            0x0002 => {
                let (base, size) = (req.p(0), req.p(1).min(0x80));
                if let (Some((d, _)), Some((m, _))) = (req.static_buf(0), req.static_buf(1)) {
                    for i in 0..size / 4 {
                        let v = ctx.k.mem.read32(d + i * 4).unwrap_or(0);
                        let mask = ctx.k.mem.read32(m + i * 4).unwrap_or(0);
                        let old = ctx.gx.read_reg(base + i * 4);
                        ctx.gx.write_reg(
                            &mut ctx.k.mem.phys,
                            base + i * 4,
                            (old & !mask) | (v & mask),
                        );
                    }
                }
            }
            // WriteHWRegRepeat
            0x0003 => {
                let (reg, size) = (req.p(0), req.p(1).min(0x80));
                if let Some((addr, _)) = req.static_buf(0) {
                    for i in 0..size / 4 {
                        let v = ctx.k.mem.read32(addr + i * 4).unwrap_or(0);
                        ctx.gx.write_reg(&mut ctx.k.mem.phys, reg, v);
                    }
                }
            }
            // ReadHWRegs
            0x0004 => {
                let (base, size) = (req.p(0), req.p(1).min(0x80));
                let mut data = Vec::with_capacity(size as usize);
                for i in 0..size / 4 {
                    data.extend_from_slice(&ctx.gx.read_reg(base + i * 4).to_le_bytes());
                }
                r.static_buf(0, data);
            }
            // SetBufferSwap
            0x0005 => {
                let s = (req.p(0) & 1) as usize;
                let w: Vec<u32> = (1..8).map(|i| req.p(i)).collect();
                self.set_framebuffer(ctx.k, ctx.gx, s, &w);
            }
            // FlushDataCache / InvalidateDataCache / StoreDataCache
            0x0008 | 0x0009 | 0x001F => {
                if let Some(p) = ctx.k.mem.paddr(req.p(0)) {
                    ctx.gx.flush(&mut ctx.k.mem.phys, p, req.p(1));
                }
            }
            // RegisterInterruptEvents (stub)
            0x000A => {}
            // SetLcdForceBlack
            0x000B => self.lcd_black = req.p(0) & 0xFF != 0,
            // TriggerCmdReqQueue
            0x000C => self.run_queue(ctx.k, ctx.gx),
            // SetDisplayTransfer / SetTextureCopy / SetMemoryFill
            0x000D => {
                let c = [3, req.p(0), req.p(1), req.p(2), req.p(3), req.p(4), 0, 0];
                self.execute(ctx.k, ctx.gx, &c);
            }
            0x000E => {
                let c = [
                    4,
                    req.p(0),
                    req.p(1),
                    req.p(2),
                    req.p(3),
                    req.p(4),
                    req.p(5),
                    0,
                ];
                self.execute(ctx.k, ctx.gx, &c);
            }
            0x000F => {
                let c = [
                    2,
                    req.p(0),
                    req.p(1),
                    req.p(2),
                    req.p(3),
                    req.p(4),
                    req.p(5),
                    req.p(6) & 0xFFFF | req.p(7) << 16,
                ];
                self.execute(ctx.k, ctx.gx, &c);
            }
            // SetAxiConfigQoSMode / SetPerfLogMode
            0x0010 | 0x0011 => {}
            // GetPerfLog
            0x0012 => {
                for _ in 0..0x10 {
                    r.push(0);
                }
            }
            // RegisterInterruptRelayQueue
            0x0013 => {
                if let Some(ev) = req.handle(0) {
                    ctx.k.objects.retain(ev);
                    if let Some(old) = self.event.replace(ev) {
                        ctx.k.release(old);
                    }
                }
                let shm = match self.shm {
                    Some(s) => s,
                    None => {
                        let Some(s) = ctx.k.new_shared_memory(0x1000, perm::RW, "gsp") else {
                            return Some(Reply::new(req, 0xC860_180A));
                        };
                        self.shm = Some(s);
                        s
                    }
                };
                let first = !self.registered;
                self.registered = true;
                r.set_result(if first { RESULT_FIRST_INIT } else { 0 });
                r.push(0).copy(vec![shm]);
            }
            // UnregisterInterruptRelayQueue
            0x0014 => {
                if let Some(ev) = self.event.take() {
                    ctx.k.release(ev);
                }
            }
            // TryAcquireRight / AcquireRight / ReleaseRight
            0x0015 | 0x0016 => self.rights = true,
            0x0017 => self.rights = false,
            // ImportDisplayCaptureInfo
            0x0018 => {
                for s in 0..2 {
                    let fb = self.fb[s].unwrap_or(FrameBuffer {
                        active: 0,
                        left: 0,
                        right: 0,
                        stride: 0,
                        format: 0,
                        select: 0,
                    });
                    let (left, right) = self.fb_va[s];
                    r.push(left).push(right).push(fb.format).push(fb.stride);
                }
            }
            // SaveVramSysArea / RestoreVramSysArea / ResetGpuCore
            0x0019..=0x001B => {}
            // SetLedForceOff / SetTestCommand / SetInternalPriorities
            0x001C..=0x001E => {}
            _ => return None,
        }
        Some(r)
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        write_obj(w, self.shm);
        write_obj(w, self.event);
        w.bool(self.rights);
        w.bool(self.registered);
        w.bool(self.lcd_black);
        for fb in &self.fb {
            w.bool(fb.is_some());
            let f = fb.unwrap_or(FrameBuffer {
                active: 0,
                left: 0,
                right: 0,
                stride: 0,
                format: 0,
                select: 0,
            });
            w.u32s(&[f.active, f.left, f.right, f.stride, f.format, f.select]);
        }
        for (l, r) in self.fb_va {
            w.u32(l);
            w.u32(r);
        }
        w.u64(self.commands);
        w.u64(self.interrupts);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.shm = read_obj(r)?;
        self.event = read_obj(r)?;
        self.rights = r.bool()?;
        self.registered = r.bool()?;
        self.lcd_black = r.bool()?;
        for s in 0..2 {
            let some = r.bool()?;
            let v = r.u32s()?;
            if v.len() != 6 {
                return Err("savestate: bad framebuffer".into());
            }
            self.fb[s] = some.then_some(FrameBuffer {
                active: v[0],
                left: v[1],
                right: v[2],
                stride: v[3],
                format: v[4],
                select: v[5],
            });
        }
        for s in 0..2 {
            self.fb_va[s] = (r.u32()?, r.u32()?);
        }
        self.commands = r.u64()?;
        self.interrupts = r.u64()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::gx::{GxEvent, RecordingGx};
    use crate::n3ds::kernel::hle::testing::{call, scratch};
    use crate::n3ds::kernel::ipc::{Out, header};
    use crate::n3ds::kernel::object::ResetType;

    #[test]
    fn command_queue_runs_and_relays_interrupts() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut g = Gsp::default();
        let ev = k.new_event(ResetType::OneShot, "gsp");
        let h = k.handles.insert(ev);
        let r = call(&mut g, &mut k, &mut gx, 0, &[header(0x13, 1, 2), 1, 0, h]);
        assert_eq!(r.result(), RESULT_FIRST_INIT);
        assert!(matches!(&r.translate[0], Out::Copy(v) if v.len() == 1));
        let shm = g.shm.unwrap();
        let buf = scratch(&mut k, 0x1000);
        let pa = k.mem.paddr(buf).unwrap();
        // Two commands: a command list, then a fill of the same buffer.
        let cmds = [
            [1, buf, 0x100, 0, 0, 0, 0, 1],
            [2, buf, 0xAABB_CCDD, buf + 0x10, 0, 0, 0, 0x201],
        ];
        for (i, c) in cmds.iter().enumerate() {
            for (j, w) in c.iter().enumerate() {
                k.shm_write32(shm, QUEUE + 0x20 + i as u32 * 0x20 + j as u32 * 4, *w);
            }
        }
        k.shm_write8(shm, QUEUE + 1, 2);
        call(&mut g, &mut k, &mut gx, 0, &[header(0xC, 0, 0)]);
        assert_eq!(k.shm_read8(shm, QUEUE), 2, "index advanced");
        assert_eq!(k.shm_read8(shm, QUEUE + 1), 0, "queue drained");
        assert_eq!(
            gx.events[0],
            GxEvent::CommandList {
                paddr: pa,
                size: 0x100
            }
        );
        assert_eq!(
            k.mem.read32(buf + 8),
            Some(0xAABB_CCDD),
            "fill reached memory"
        );
        // Interrupt queue: P3D then PSC0.
        assert_eq!(k.shm_read8(shm, 1), 2);
        assert_eq!(k.shm_read8(shm, 0xC), irq::P3D);
        assert_eq!(k.shm_read8(shm, 0xD), irq::PSC0);
        assert!(k.signaled(ev, 0));
        // V-blank: PDC0 / PDC1 and a pending framebuffer swap.
        k.shm_write32(shm, 0x200, 0x0000_0100); // index 0, new data
        k.shm_write32(shm, 0x204, 1);
        k.shm_write32(shm, 0x208, buf);
        g.vblank(&mut k, &mut gx);
        assert_eq!(k.shm_read8(shm, 1), 4);
        assert_eq!(k.shm_read8(shm, 0x201), 0, "framebuffer flag consumed");
        assert_eq!(g.fb[0].unwrap().left, pa);
        assert!(matches!(gx.events.back(), Some(GxEvent::Present(..))));
    }

    #[test]
    fn display_capture_info_returns_virtual_addresses() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut g = Gsp::default();
        let buf = scratch(&mut k, 0x1000);
        // SetBufferSwap(top, active 0, left, right, stride, format, select, attr)
        call(
            &mut g,
            &mut k,
            &mut gx,
            0,
            &[header(5, 8, 0), 0, 0, buf, buf + 0x800, 0x2D0, 0x121, 0, 0],
        );
        let r = call(&mut g, &mut k, &mut gx, 0, &[header(0x18, 0, 0)]);
        assert_eq!(&r.normal[1..5], &[buf, buf + 0x800, 0x121, 0x2D0]);
    }

    #[test]
    fn interrupt_queue_limits() {
        let mut k = Kernel::new(false, 0);
        let mut g = Gsp {
            shm: k.new_shared_memory(0x1000, 3, "gsp"),
            event: Some(k.new_event(ResetType::OneShot, "gsp")),
            ..Default::default()
        };
        let shm = g.shm.unwrap();
        for _ in 0..0x40 {
            g.interrupt(&mut k, irq::PDC0);
        }
        assert_eq!(k.shm_read8(shm, 1), 0x20, "PDC stops at 0x20");
        assert_eq!(k.shm_read32(shm, 4), 0x20, "missed PDC0 counted");
        for _ in 0..0x20 {
            g.interrupt(&mut k, irq::PPF);
        }
        assert_eq!(k.shm_read8(shm, 1), 0x34);
        assert_eq!(k.shm_read8(shm, 2), 1, "overflow flag");
    }
}
