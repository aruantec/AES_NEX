//! "APT:U" / "APT:A" / "APT:S" — the applet manager (3dbrew "NS and APT
//! Services"). The application gets the wakeup parameter after Enable and
//! is never asked to sleep or close. Library applets (`applet.rs`) run in
//! HLE: PrepareToStartLibraryApplet registers the applet,
//! StartLibraryApplet runs it to completion at once, and its answer comes
//! back as a parameter (sender = the applet, COMMAND_WAKEUP_BY_EXIT, the
//! output block, the shared memory handle the application passed) with
//! the parameter event signalled — the application's ReceiveParameter
//! loop then resumes as if the applet had closed.

use super::applet::{self, SharedBlock};
use super::{Ctx, Service};
use crate::n3ds::kernel::ipc::{Out, Reply, Request};
use crate::n3ds::kernel::object::{KObject, Mutex, ObjId, ResetType, read_obj, write_obj};
use crate::n3ds::kernel::state::Kernel;
use crate::n3ds::kernel::vm::perm;
use aruan_snap::{Reader, Writer};
use std::any::Any;

pub const APPID_HOMEMENU: u32 = 0x101;
pub const APPID_APPLICATION: u32 = 0x300;
pub const COMMAND_WAKEUP: u32 = 1;
pub const COMMAND_REQUEST: u32 = 2;
pub const COMMAND_RESPONSE: u32 = 3;
pub const COMMAND_WAKEUP_BY_EXIT: u32 = 10;
/// Most a parameter may carry (3dbrew: "max is 0x1000").
pub const PARAMETER_MAX: usize = 0x1000;
/// Largest screen-capture block handed out (both screens, 3D, RGBA8).
const CAPTURE_MAX: u32 = 0x0020_0000;
pub const SHARED_FONT_SIZE: u32 = 0x0033_2000;

/// A parameter waiting for ReceiveParameter.
#[derive(Clone, Debug)]
pub struct Parameter {
    pub sender: u32,
    pub command: u32,
    pub data: Vec<u8>,
    /// Handle parameter (APT holds one reference while it waits).
    pub handle: Option<ObjId>,
}

#[derive(Default)]
pub struct Apt {
    lock: Option<ObjId>,
    notification: Option<ObjId>,
    resume: Option<ObjId>,
    font: Option<ObjId>,
    pub parameter: Option<Parameter>,
    cpu_limit: u32,
    preparation: u32,
    screen_capture: u32,
    /// Library applet prepared / preloaded and not finished yet.
    library: Option<u32>,
    /// Text the software keyboard answers with (None = the application's
    /// initial text, else `applet::DEFAULT_TEXT`).
    pub keyboard_text: Option<String>,
    /// SendCaptureBufferInfo data, for ReceiveCaptureBufferInfo.
    capture_info: Vec<u8>,
    /// Screen-capture memory block for library applets (id, size).
    capture: Option<(ObjId, u32)>,
}

/// A memory block passed to an applet, seen through the kernel.
struct KernelBlock<'a> {
    k: &'a mut Kernel,
    id: ObjId,
}

impl SharedBlock for KernelBlock<'_> {
    fn size(&self) -> u32 {
        self.k.shared(self.id).map_or(0, |s| s.size)
    }
    fn read16(&self, off: u32) -> u16 {
        let lo = self.k.shm_read8(self.id, off) as u16;
        lo | (self.k.shm_read8(self.id, off + 1) as u16) << 8
    }
    fn write16(&mut self, off: u32, v: u16) {
        self.k.shm_write8(self.id, off, v as u8);
        self.k.shm_write8(self.id, off + 1, (v >> 8) as u8);
    }
}

impl Apt {
    fn events(&mut self, ctx: &mut Ctx) -> (ObjId, ObjId) {
        let n = *self
            .notification
            .get_or_insert_with(|| ctx.k.new_event(ResetType::OneShot, "apt notification"));
        let r = *self
            .resume
            .get_or_insert_with(|| ctx.k.new_event(ResetType::OneShot, "apt parameter"));
        (n, r)
    }

    fn param_reply(&mut self, req: &Request, clear: bool, moved: bool) -> Reply {
        let max = req.p(1) as usize;
        let Some(p) = self.parameter.clone() else {
            // No parameter pending.
            return Reply::new(req, 0xC8A0_CFF0);
        };
        if clear {
            self.parameter = None;
        }
        let mut data = p.data;
        data.truncate(max);
        let mut r = Reply::ok(req);
        r.push(p.sender).push(p.command).push(data.len() as u32);
        match (p.handle, moved) {
            // Received: the parameter's reference goes to the application.
            (Some(h), true) => {
                r.moved(vec![h]);
            }
            (Some(h), false) => {
                r.copy(vec![h]);
            }
            (None, _) => r.translate.push(Out::Raw(if moved { 0x10 } else { 0 }, 0)),
        }
        r.static_buf(0, data);
        r
    }

    /// Queue a parameter for the application and signal its event.
    fn send_to_app(&mut self, ctx: &mut Ctx, p: Parameter) {
        let (_, res) = self.events(ctx);
        if let Some(old) = self.parameter.replace(p).and_then(|o| o.handle) {
            ctx.k.release(old);
        }
        ctx.k.signal_event(res);
    }

    /// StartLibraryApplet: run the applet `id` on `data` and hand its
    /// answer back as the parameter of an applet that just closed.
    fn run_library_applet(&mut self, ctx: &mut Ctx, id: u32, data: Vec<u8>, handle: Option<ObjId>) {
        let answer = match id & 0xFF {
            // 0x401 swkbd / 0x201 its system-library id.
            0x01 => {
                let text = self.keyboard_text.clone();
                let mut block = handle.map(|h| KernelBlock {
                    k: &mut *ctx.k,
                    id: h,
                });
                applet::software_keyboard(
                    &data,
                    block.as_mut().map(|b| b as &mut dyn SharedBlock),
                    text.as_deref(),
                )
            }
            0x02 => applet::mii_selector(&data),
            0x06 => applet::error_display(&data),
            // Anything else closes without touching its parameter.
            _ => applet::Answer { data, text: None },
        };
        ctx.k.trace.note(format!(
            "APT library applet {id:#x} ran in HLE{}",
            answer
                .text
                .as_ref()
                .map(|t| format!(", text {t:?}"))
                .unwrap_or_default()
        ));
        if let Some(h) = handle {
            ctx.k.objects.retain(h);
        }
        self.library = None;
        let mut data = answer.data;
        data.truncate(PARAMETER_MAX);
        self.send_to_app(
            ctx,
            Parameter {
                sender: id,
                command: COMMAND_WAKEUP_BY_EXIT,
                data,
                handle,
            },
        );
    }

    /// The screen-capture block handed to applet clients: at least
    /// `size` bytes, made once and kept (APT holds a reference).
    fn capture_block(&mut self, ctx: &mut Ctx, size: u32) -> Option<ObjId> {
        let size = size.clamp(0x1000, CAPTURE_MAX).next_multiple_of(0x1000);
        if let Some((id, have)) = self.capture {
            if have >= size {
                return Some(id);
            }
            ctx.k.release(id);
            self.capture = None;
        }
        let id = ctx
            .k
            .new_shared_memory(size, perm::RW, "apt capture")
            .or_else(|| {
                ctx.k
                    .new_system_shared_memory(size, perm::RW, "apt capture")
            })?;
        self.capture = Some((id, size));
        Some(id)
    }

    fn registered(&self, id: u32) -> bool {
        id == APPID_APPLICATION || id == APPID_HOMEMENU || self.library == Some(id)
    }
}

impl Service for Apt {
    fn name(&self) -> &str {
        "APT"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetLockHandle
            0x0001 => {
                let lock = *self.lock.get_or_insert_with(|| {
                    ctx.k.objects.create(KObject::Mutex(Mutex {
                        owner: None,
                        count: 0,
                    }))
                });
                r.push(0).push(0).copy(vec![lock]);
            }
            // Initialize
            0x0002 => {
                let (n, res) = self.events(ctx);
                r.copy(vec![n, res]);
            }
            // Enable: the application gets its wakeup parameter.
            0x0003 => {
                self.send_to_app(
                    ctx,
                    Parameter {
                        sender: APPID_HOMEMENU,
                        command: COMMAND_WAKEUP,
                        data: Vec::new(),
                        handle: None,
                    },
                );
            }
            // Finalize
            0x0004 => {}
            // GetAppletManInfo
            0x0005 => {
                r.push(req.p(0) & 0xFF)
                    .push(APPID_APPLICATION)
                    .push(APPID_HOMEMENU)
                    .push(APPID_APPLICATION);
            }
            // GetAppletInfo
            0x0006 => {
                let id = req.p(0);
                if self.registered(id) {
                    let tid = match id {
                        APPID_APPLICATION => ctx.k.info.program_id,
                        APPID_HOMEMENU => 0x0004_0030_0000_8F02,
                        // 3dbrew "Title list", USA column.
                        applet::APPID_SWKBD => 0x0004_0030_0000_C802,
                        applet::APPID_MII_SELECTOR => 0x0004_0030_0000_C902,
                        applet::APPID_ERROR => 0x0004_0030_0000_C502,
                        _ => 0x0004_0030_0000_0000 | (id as u64) << 8,
                    };
                    // Library applets are NAND titles (media type 0).
                    let media = if id == APPID_APPLICATION { 2 } else { 0 };
                    r.push64(tid).push(media).push(1).push(1).push(0);
                } else {
                    r = Reply::new(req, 0xC880_CFFA);
                }
            }
            // GetLastSignaledAppletId
            0x0007 => {
                r.push(APPID_HOMEMENU);
            }
            // CountRegisteredApplet
            0x0008 => {
                r.push(2);
            }
            // IsRegistered
            0x0009 => {
                r.push(self.registered(req.p(0)) as u32);
            }
            // GetAttribute
            0x000A => {
                r.push(0);
            }
            // InquireNotification
            0x000B => {
                r.push(0);
            }
            // SendParameter(source, destination, command, size, handle,
            // data). A library applet being started answers a
            // COMMAND_REQUEST with COMMAND_RESPONSE (it is ready to run);
            // nothing else reads parameters sent by the application.
            0x000C => {
                let (dst, cmd) = (req.p(1), req.p(2));
                let data = req
                    .static_buf(0)
                    .and_then(|(addr, n)| {
                        ctx.k
                            .mem
                            .read_vec(addr, (req.p(3) as usize).min(n as usize).min(PARAMETER_MAX))
                    })
                    .unwrap_or_default();
                ctx.k.trace.note(format!(
                    "APT SendParameter {:#x} -> {dst:#x} command {cmd} handle {:?} data {:02x?}",
                    req.p(0),
                    req.handle(0),
                    &data[..data.len().min(0x40)]
                ));
                if cmd == COMMAND_REQUEST && self.library == Some(dst) {
                    // The request carries the screen-capture layout (word 0
                    // = total size); the applet answers with a memory block
                    // that size, which the application maps and copies its
                    // screens into before StartLibraryApplet.
                    let size = data
                        .get(..4)
                        .map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
                    let handle = self.capture_block(ctx, size);
                    if let Some(h) = handle {
                        ctx.k.objects.retain(h);
                    }
                    self.send_to_app(
                        ctx,
                        Parameter {
                            sender: dst,
                            command: COMMAND_RESPONSE,
                            data: Vec::new(),
                            handle,
                        },
                    );
                }
            }
            // ReceiveParameter / GlanceParameter
            0x000D => return Some(self.param_reply(req, true, true)),
            0x000E => return Some(self.param_reply(req, false, false)),
            // CancelParameter
            0x000F => {
                let old = self.parameter.take();
                r.push(old.is_some() as u32);
                if let Some(h) = old.and_then(|o| o.handle) {
                    ctx.k.release(h);
                }
            }
            // GetPreparationState / SetPreparationState
            0x0013 => {
                r.push(self.preparation);
            }
            0x0014 => self.preparation = req.p(0),
            // PreloadLibraryApplet / PrepareToStartLibraryApplet: the
            // applet counts as registered (IsRegistered) from here on.
            0x0016 | 0x0018 => {
                self.library = Some(req.p(0));
            }
            // FinishPreloadingLibraryApplet
            0x0017 => {}
            // StartLibraryApplet(AppID, size, handle, parameter)
            0x001E => {
                let id = req.p(0);
                let size = (req.p(1) as usize).min(PARAMETER_MAX);
                let data = req
                    .static_buf(0)
                    .and_then(|(addr, n)| ctx.k.mem.read_vec(addr, size.min(n as usize)))
                    .unwrap_or_default();
                self.run_library_applet(ctx, id, data, req.handle(0));
            }
            // PrepareToCloseLibraryApplet / CloseLibraryApplet (the
            // applet's side) / CancelLibraryApplet
            0x0025 | 0x0028 | 0x003B => {
                self.library = None;
            }
            // PrepareToJumpToHomeMenu / JumpToHomeMenu / PrepareToLeave...
            0x002B..=0x002E => {}
            // ReplySleepQuery / ReplySleepNotificationComplete
            0x003E | 0x003F => {}
            // SendCaptureBufferInfo / ReceiveCaptureBufferInfo
            0x0040 => {
                let size = (req.p(0) as usize).min(PARAMETER_MAX);
                self.capture_info = req
                    .static_buf(0)
                    .and_then(|(addr, n)| ctx.k.mem.read_vec(addr, size.min(n as usize)))
                    .unwrap_or_default();
            }
            0x0041 => {
                let mut d = self.capture_info.clone();
                d.truncate(req.p(0) as usize);
                r.push(d.len() as u32);
                r.static_buf(0, d);
            }
            // NotifyToWait
            0x0043 => {}
            // GetSharedFont
            0x0044 => {
                let font = match self.font {
                    Some(f) => f,
                    None => {
                        let Some(f) = ctx.k.new_system_shared_memory(
                            SHARED_FONT_SIZE,
                            perm::R,
                            "shared font",
                        ) else {
                            return Some(Reply::new(req, 0xC860_180A));
                        };
                        // Header: status "loaded", region, size of the
                        // font data at +0x80 — our own font (`n3ds::font`),
                        // its offsets made absolute for the block's address.
                        let pa = ctx.k.shm_pa(f, 0).unwrap_or(0);
                        let addr = Kernel::linear_old_address(pa);
                        let data = crate::n3ds::font::shared_font(addr);
                        if let Some(s) = ctx.k.mem.phys.slice_mut(pa + 0x80, data.len()) {
                            s.copy_from_slice(&data);
                        }
                        ctx.k.shm_write32(f, 0, 2);
                        ctx.k.shm_write32(f, 4, 1);
                        ctx.k.shm_write32(f, 8, data.len() as u32);
                        self.font = Some(f);
                        f
                    }
                };
                // The block's place in the original LINEAR mapping, where
                // MapMemoryBlock(addr 0) puts it.
                let pa = ctx.k.shm_pa(font, 0).unwrap_or(0);
                r.push(Kernel::linear_old_address(pa)).copy(vec![font]);
            }
            // GetWirelessRebootInfo
            0x0045 => {
                r.static_buf(0, vec![0; req.p(0).min(0x10) as usize]);
            }
            // AppletUtility
            0x004B => {
                r.push(0);
                r.static_buf(0, vec![0; req.p(2).min(0x1000) as usize]);
            }
            // SetFatalErrDispMode
            0x004C => {}
            // SetApplicationCpuTimeLimit / GetApplicationCpuTimeLimit
            0x004F => self.cpu_limit = req.p(1),
            0x0050 => {
                r.push(self.cpu_limit);
            }
            // GetStartupArgument
            0x0051 => {
                r.push(0);
                let size = req.p(0).min(0x1000) as usize;
                r.static_buf(0, vec![0; size]);
            }
            // SetScreenCapturePostPermission / Get
            0x0055 => self.screen_capture = req.p(0),
            0x0056 => {
                r.push(self.screen_capture);
            }
            // GetProgramID
            0x0058 => {
                r.push64(ctx.k.info.program_id);
            }
            // GetTargetPlatform
            0x0101 => {
                r.push(ctx.k.new_3ds as u32);
            }
            // CheckNew3DS
            0x0102 => {
                r.push(ctx.k.new_3ds as u32);
            }
            // GetApplicationRunningMode
            0x0103 => {
                r.push(if ctx.k.new_3ds { 2 } else { 0 });
            }
            // IsStandardMemoryLayout
            0x0104 => {
                r.push(1);
            }
            _ => return None,
        }
        Some(r)
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        for o in [self.lock, self.notification, self.resume, self.font] {
            write_obj(w, o);
        }
        w.bool(self.parameter.is_some());
        if let Some(p) = &self.parameter {
            w.u32(p.sender);
            w.u32(p.command);
            w.bytes(&p.data);
            write_obj(w, p.handle);
        }
        w.u32(self.cpu_limit);
        w.u32(self.preparation);
        w.u32(self.screen_capture);
        w.opt(self.library.map(|l| l as usize));
        w.bytes(&self.capture_info);
        write_obj(w, self.capture.map(|c| c.0));
        w.u32(self.capture.map_or(0, |c| c.1));
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.lock = read_obj(r)?;
        self.notification = read_obj(r)?;
        self.resume = read_obj(r)?;
        self.font = read_obj(r)?;
        self.parameter = if r.bool()? {
            Some(Parameter {
                sender: r.u32()?,
                command: r.u32()?,
                data: r.bytes()?,
                handle: read_obj(r)?,
            })
        } else {
            None
        };
        self.cpu_limit = r.u32()?;
        self.preparation = r.u32()?;
        self.screen_capture = r.u32()?;
        self.library = r.opt()?.map(|l| l as u32);
        self.capture_info = r.bytes()?;
        let id = read_obj(r)?;
        let size = r.u32()?;
        self.capture = id.map(|id| (id, size));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::gx::RecordingGx;
    use crate::n3ds::kernel::hle::testing::call;
    use crate::n3ds::kernel::ipc::{Out, header};

    #[test]
    fn wakeup_parameter_after_enable() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut a = Apt::default();
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(2, 2, 0), APPID_APPLICATION, 0],
        );
        let Out::Copy(ev) = &r.translate[0] else {
            panic!()
        };
        let resume = ev[1];
        assert!(!k.signaled(resume, 0));
        // No parameter before Enable.
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xD, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_ne!(r.result(), 0);
        call(&mut a, &mut k, &mut gx, 0, &[header(3, 1, 0), 0]);
        assert!(k.signaled(resume, 0), "parameter event signalled");
        let g = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xE, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_eq!(g.normal, vec![0, APPID_HOMEMENU, COMMAND_WAKEUP, 0]);
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xD, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_eq!(r.normal[2], COMMAND_WAKEUP);
        assert_eq!(r.translate[0], Out::Raw(0x10, 0), "move-handle descriptor");
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xD, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_ne!(r.result(), 0, "received once");
    }

    fn param_data(r: &Reply) -> Vec<u8> {
        r.translate
            .iter()
            .find_map(|t| match t {
                Out::Static { data, .. } => Some(data.clone()),
                _ => None,
            })
            .unwrap()
    }

    #[test]
    fn software_keyboard_runs_through_the_library_applet_flow() {
        use crate::n3ds::kernel::hle::testing::scratch;
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut a = Apt::default();
        a.keyboard_text = Some("Kafei".into());
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(2, 2, 0), APPID_APPLICATION, 0],
        );
        let Out::Copy(ev) = &r.translate[0] else {
            panic!()
        };
        let param_event = ev[1];
        let sw = applet::APPID_SWKBD;
        let is_registered = |a: &mut Apt, k: &mut Kernel, gx: &mut RecordingGx| {
            call(a, k, gx, 0, &[header(9, 1, 0), sw]).normal[1]
        };
        assert_eq!(is_registered(&mut a, &mut k, &mut gx), 0);
        call(&mut a, &mut k, &mut gx, 0, &[header(0x18, 1, 0), sw]);
        assert_eq!(
            is_registered(&mut a, &mut k, &mut gx),
            1,
            "registered once prepared"
        );

        // COMMAND_REQUEST with the capture layout -> COMMAND_RESPONSE
        // carrying a memory block of that size.
        let buf = scratch(&mut k, 0x3000);
        k.mem.write32(buf, 0x9C000);
        call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[
                header(0xC, 4, 4),
                APPID_APPLICATION,
                sw,
                COMMAND_REQUEST,
                0x20,
                0,
                0,
                0x20 << 14 | 2,
                buf,
            ],
        );
        assert!(k.signaled(param_event, 0));
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xD, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_eq!(&r.normal[..3], &[0, sw, COMMAND_RESPONSE]);
        let Out::Move(h) = &r.translate[0] else {
            panic!("capture block handle moved: {:?}", r.translate)
        };
        assert!(k.shared(h[0]).unwrap().size >= 0x9C000);

        // StartLibraryApplet(config, shared memory) -> the applet's exit.
        let cfg = buf + 0x1000;
        let shm_va = buf + 0x2000;
        k.mem.write32(cfg + 0x04, 1); // two buttons
        k.mem.write16(cfg + 0x20, 8); // max text length
        k.mem.write32(cfg + 0x120, u32::MAX); // no initial text
        k.mem.write32(cfg + 0x128, u32::MAX);
        k.mem.write32(cfg + 0x12C, u32::MAX);
        k.mem.write32(cfg + 0x130, 0x1000);
        let shm = k.create_memory_block(shm_va, 0x1000, 3, 3).unwrap();
        let hv = k.add_handle(shm);
        call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0x1E, 2, 4), sw, 0x400, 0, hv, 0x400 << 14 | 2, cfg],
        );
        assert!(k.signaled(param_event, 0), "the applet's answer is waiting");
        assert_eq!(
            is_registered(&mut a, &mut k, &mut gx),
            0,
            "the applet closed"
        );
        let g = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xE, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_eq!(&g.normal[..4], &[0, sw, COMMAND_WAKEUP_BY_EXIT, 0x400]);
        assert_eq!(
            g.translate[0],
            Out::Copy(vec![shm]),
            "glance copies the handle"
        );
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xD, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_eq!(r.translate[0], Out::Move(vec![shm]), "receive moves it");
        let out = param_data(&r);
        let word = |o: usize| u32::from_le_bytes(out[o..o + 4].try_into().unwrap());
        assert_eq!(word(0x138), 2, "OK = right button of two");
        let off = word(0x144);
        let len = u16::from_le_bytes([out[0x148], out[0x149]]);
        assert_eq!(len, 5);
        let text: Vec<u16> = (0..len as u32)
            .map(|i| k.mem.read16(shm_va + off + i * 2).unwrap())
            .collect();
        assert_eq!(String::from_utf16_lossy(&text), "Kafei");
        let r = call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(0xD, 2, 0), APPID_APPLICATION, 0x1000],
        );
        assert_ne!(r.result(), 0, "received once");
    }

    #[test]
    fn error_display_and_mii_selector_close_with_an_answer() {
        use crate::n3ds::kernel::hle::testing::scratch;
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut a = Apt::default();
        call(
            &mut a,
            &mut k,
            &mut gx,
            0,
            &[header(2, 2, 0), APPID_APPLICATION, 0],
        );
        let buf = scratch(&mut k, 0x1000);
        for (id, size, check) in [
            (applet::APPID_ERROR, 0xF14u32, (0xF0C, 1u32)),
            (applet::APPID_MII_SELECTOR, 0x104, (0, 1)),
        ] {
            k.mem.write8(buf, 1); // Mii selector: cancel button enabled
            call(&mut a, &mut k, &mut gx, 0, &[header(0x18, 1, 0), id]);
            call(
                &mut a,
                &mut k,
                &mut gx,
                0,
                &[header(0x1E, 2, 4), id, size, 0, 0, size << 14 | 2, buf],
            );
            let r = call(
                &mut a,
                &mut k,
                &mut gx,
                0,
                &[header(0xD, 2, 0), APPID_APPLICATION, 0x1000],
            );
            assert_eq!(&r.normal[..3], &[0, id, COMMAND_WAKEUP_BY_EXIT]);
            let out = param_data(&r);
            let o = check.0;
            assert_eq!(
                u32::from_le_bytes(out[o..o + 4].try_into().unwrap()),
                check.1
            );
        }
    }

    #[test]
    fn shared_font_maps_at_its_linear_address() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut a = Apt::default();
        let r = call(&mut a, &mut k, &mut gx, 0, &[header(0x44, 0, 0)]);
        assert_eq!(
            r.normal[1], 0x1800_0000,
            "SYSTEM region start with a 64 MiB app region"
        );
        let Out::Copy(f) = &r.translate[0] else {
            panic!()
        };
        assert_eq!(k.map_memory_block(f[0], 0, 1), Ok(0x1800_0000));
        assert_eq!(k.mem.read32(0x1800_0000), Some(2));
        // The font follows at +0x80 as CFNU with absolute offsets.
        let cfnu = u32::from_le_bytes(*b"CFNU");
        assert_eq!(k.mem.read32(0x1800_0080), Some(cfnu));
        let size = k.mem.read32(0x1800_0008).unwrap();
        assert_eq!(size as usize, crate::n3ds::font::cfnt().len());
        let tglp = k.mem.read32(0x1800_0080 + 0x14 + 8 + 8).unwrap();
        assert_eq!(k.mem.read32(tglp - 8), Some(u32::from_le_bytes(*b"TGLP")));
    }
}
