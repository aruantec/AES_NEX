//! Smaller services: power (ptm), network (ac, ndm, frd, nwm), title
//! management (am, ns), infrared, sound (csnd),
//! camera, microphone, StreetPass (cecd), SpotPass (boss), news and CRO
//! loading (ldr:ro). Most answer with fixed "nothing there" results.

use super::{Ctx, Service};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::object::{KObject, Mutex, ObjId, ResetType, read_obj, write_obj};
use crate::n3ds::kernel::state::Kernel;
use crate::n3ds::kernel::vm::perm;
use aruan_snap::{Reader, Writer};
use std::any::Any;

macro_rules! any {
    () => {
        fn as_any(&mut self) -> &mut dyn Any {
            self
        }
    };
}

/// "err:f" — ErrDisp's fatal error port: the error is recorded and the
/// process stops (except "logged" errors).
pub struct ErrF;

impl Service for ErrF {
    fn name(&self) -> &str {
        "err:f"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        match req.command() {
            // Throw(FatalErrInfo)
            0x0001 => {
                let ty = req.p(0) & 0xFF;
                let kind = [
                    "generic",
                    "corrupted",
                    "card removed",
                    "exception",
                    "result failure",
                    "logged",
                ]
                .get(ty as usize)
                .copied()
                .unwrap_or("?");
                let msg = format!(
                    "err:f fatal error ({kind}): result {:08X} at pc {:#010x}",
                    req.p(1),
                    req.p(2)
                );
                ctx.k.trace.note(msg.clone());
                if ty != 5 {
                    ctx.k.proc.stop = Some(msg);
                }
                Some(Reply::ok(req))
            }
            // SetUserString
            0x0002 => Some(Reply::ok(req)),
            _ => None,
        }
    }
    any!();
}

/// "ptm:*" — battery, shell, pedometer.
pub struct Ptm;

impl Service for Ptm {
    fn name(&self) -> &str {
        "ptm"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetAdapterState / GetShellState (open)
            0x0005 | 0x0006 => {
                r.push(1);
            }
            // GetBatteryLevel (0..5) / GetBatteryChargeState
            0x0007 => {
                r.push(5);
            }
            0x0008 => {
                r.push(1);
            }
            // GetPedometerState
            0x0009 => {
                r.push(0);
            }
            // GetStepHistory: zero steps.
            0x000B => {
                if let Some((a, n)) = req.mapped_buf(0) {
                    ctx.k.mem.fill(a, n as usize, 0);
                }
            }
            // GetTotalStepCount
            0x000C => {
                r.push(0);
            }
            // GetSoftwareClosedFlag / CheckNew3DS
            0x080F | 0x040A => {
                r.push(if req.command() == 0x040A {
                    ctx.k.new_3ds as u32
                } else {
                    0
                });
            }
            _ => return None,
        }
        Some(r)
    }
    any!();
}

/// "ac:u" — wireless connection: never connected.
#[derive(Default)]
pub struct Ac {
    close_event: Option<ObjId>,
}

impl Service for Ac {
    fn name(&self) -> &str {
        "ac:u"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // CreateDefaultConfig
            0x0001 => {
                r.static_buf(0, vec![0; 0x200]);
            }
            // ConnectAsync: fails at once (signal the caller's event).
            0x0004 => {
                if let Some(ev) = req.handle(0) {
                    ctx.k.signal_event(ev);
                }
            }
            // GetConnectResult
            0x0005 => return Some(Reply::new(req, 0xE0A0_9D2E)),
            // CloseAsync
            0x0008 => {
                if let Some(ev) = req.handle(0) {
                    ctx.k.signal_event(ev);
                }
            }
            0x0009 => {}
            // GetLastErrorCode
            0x000A => {
                r.push(0);
            }
            // GetStatus / GetWifiStatus
            0x000C | 0x000D => {
                r.push(0);
            }
            // GetInfraPriority / SetRequestEulaVersion
            0x0027 | 0x002D => {
                r.push(0);
            }
            // RegisterDisconnectEvent
            0x0030 => {
                if let Some(ev) = req.handle(0) {
                    ctx.k.objects.retain(ev);
                    if let Some(old) = self.close_event.replace(ev) {
                        ctx.k.release(old);
                    }
                }
            }
            // IsConnected
            0x003E => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        write_obj(w, self.close_event);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.close_event = read_obj(r)?;
        Ok(())
    }
}

/// "ndm:u" — daemon control.
pub struct Ndm;

impl Service for Ndm {
    fn name(&self) -> &str {
        "ndm:u"
    }
    fn handle(&mut self, _ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // EnterExclusiveState, LeaveExclusiveState, SuspendDaemons,
            // ResumeDaemons, SuspendScheduler, ResumeScheduler, ...
            0x0001 | 0x0002 | 0x0004..=0x000A | 0x000E..=0x0011 => {}
            // QueryExclusiveMode / GetCurrentState / QueryStatus
            0x0003 | 0x000B | 0x000C | 0x000D => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }
    any!();
}

/// "frd:u" — friends: offline.
pub struct Frd;

impl Service for Frd {
    fn name(&self) -> &str {
        "frd"
    }
    fn handle(&mut self, _ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // HasLoggedIn / IsOnline
            0x0001 | 0x0002 => {
                r.push(0);
            }
            // Login: fails (offline), Logout
            0x0003 => return Some(Reply::new(req, 0xC960_0102)),
            0x0004 => {}
            // GetMyFriendKey: principal id, friend code
            0x0005 => {
                r.push(0x1234_5678).push(0).push64(0);
            }
            // GetMyPreference / GetMyProfile / GetMyPresence
            0x0006..=0x0008 => {
                for _ in 0..4 {
                    r.push(0);
                }
            }
            // GetMyScreenName
            0x0009 => {
                let name: Vec<u8> = "Player"
                    .encode_utf16()
                    .flat_map(|c| c.to_le_bytes())
                    .collect();
                let mut w = name;
                w.resize(0x18, 0);
                for c in w.chunks(4) {
                    r.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            // GetMyMii etc.: zeros.
            0x000A..=0x0010 => {
                for _ in 0..8 {
                    r.push(0);
                }
            }
            // GetFriendKeyList: no friends.
            0x0011 => {
                r.push(0);
            }
            // AttachToEventNotification
            0x0020 => {}
            // SetClientSdkVersion
            0x0032 => {}
            _ => return None,
        }
        Some(r)
    }
    any!();
}

/// "ir:rst" / "ir:USER" — Circle Pad Pro: absent.
#[derive(Default)]
pub struct Ir {
    shm: Option<ObjId>,
    event: Option<ObjId>,
}

impl Service for Ir {
    fn name(&self) -> &str {
        "ir"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // ir:rst GetHandles: shared memory + update event.
            0x0001 if req.normal.is_empty() => {
                let shm = match self.shm {
                    Some(s) => s,
                    None => {
                        let s = ctx.k.new_shared_memory(0x1000, perm::R, "ir:rst")?;
                        self.shm = Some(s);
                        s
                    }
                };
                let ev = *self
                    .event
                    .get_or_insert_with(|| ctx.k.new_event(ResetType::OneShot, "ir:rst"));
                r.copy(vec![shm, ev]);
            }
            // Initialize / Shutdown
            0x0002 | 0x0003 => {}
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        write_obj(w, self.shm);
        write_obj(w, self.event);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.shm = read_obj(r)?;
        self.event = read_obj(r)?;
        Ok(())
    }
}

/// "ir:USER" — infrared to the Circle Pad Pro / other consoles (3dbrew
/// "IR Services"). Nothing is ever connected: the events exist (games
/// wait on them) but never fire, sends vanish, receives are empty.
#[derive(Default)]
pub struct IrUser {
    events: [Option<ObjId>; 3],
}

impl Service for IrUser {
    fn name(&self) -> &str {
        "ir:USER"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // InitializeIrnop / FinalizeIrnop / ClearReceiveBuffer /
            // ClearSendBuffer / WaitConnection / RequireConnection /
            // AutoConnection / AnyConnection / Disconnect
            0x0001..=0x0009 => {}
            // GetReceiveEvent / GetSendEvent / GetConnectionStatusEvent
            0x000A..=0x000C => {
                let i = (req.command() - 0x000A) as usize;
                let ev = *self.events[i]
                    .get_or_insert_with(|| ctx.k.new_event(ResetType::OneShot, "ir:USER"));
                r.copy(vec![ev]);
            }
            // SendIrnop / SendIrnopLarge / ReceiveIrnop / ReceiveIrnopLarge
            0x000D..=0x0010 => {}
            // GetConnectionStatus: 0 = stopped (not connected)
            0x0013 => {
                r.push(0);
            }
            // InitializeIrnopShared / ReleaseReceivedData / SetOwnMachineId
            0x0018..=0x001A => {}
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        for e in self.events {
            write_obj(w, e);
        }
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        for e in self.events.iter_mut() {
            *e = read_obj(r)?;
        }
        Ok(())
    }
}

/// "csnd:SND" — the CSND sound channels.
#[derive(Default)]
pub struct Csnd {
    mutex: Option<ObjId>,
    shm: Option<ObjId>,
}

impl Service for Csnd {
    fn name(&self) -> &str {
        "csnd:SND"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // Initialize(size, offsets...): mutex + shared memory.
            0x0001 => {
                let size = req.p(0).max(0x1000);
                let m = *self.mutex.get_or_insert_with(|| {
                    ctx.k.objects.create(KObject::Mutex(Mutex {
                        owner: None,
                        count: 0,
                    }))
                });
                let s = match self.shm {
                    Some(s) => s,
                    None => {
                        let s = ctx.k.new_shared_memory(size, perm::RW, "csnd")?;
                        self.shm = Some(s);
                        s
                    }
                };
                r.copy(vec![m, s]);
            }
            // Shutdown / ExecuteCommands
            0x0002 | 0x0003 => {}
            // AcquireSoundChannels: none granted
            0x0005 => {
                r.push(0);
            }
            0x0006 | 0x0007 | 0x0008 => {}
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        write_obj(w, self.mutex);
        write_obj(w, self.shm);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.mutex = read_obj(r)?;
        self.shm = read_obj(r)?;
        Ok(())
    }
}

/// "ns:s" — title launching (nothing to launch).
pub struct Ns;

impl Service for Ns {
    fn name(&self) -> &str {
        "ns"
    }
    fn handle(&mut self, _ctx: &mut Ctx, _req: &Request) -> Option<Reply> {
        None
    }
    any!();
}

/// "am:*" — title management.
pub struct Am;

impl Service for Am {
    fn name(&self) -> &str {
        "am"
    }
    fn handle(&mut self, _ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetNumPrograms / GetDLCContentInfoCount / GetNumTickets ...
            0x0001 | 0x1001 | 0x0008 => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }
    any!();
}

/// "cecd:u" — StreetPass.
#[derive(Default)]
pub struct Cecd {
    events: Vec<ObjId>,
}

impl Service for Cecd {
    fn name(&self) -> &str {
        "cecd"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetCecStateAbbreviated
            0x000E => {
                r.push(1);
            }
            // GetCecInfoEventHandle / GetChangeStateEventHandle
            0x000F | 0x0010 => {
                let ev = ctx.k.new_event(ResetType::OneShot, "cecd");
                self.events.push(ev);
                ctx.k.objects.retain(ev);
                r.copy(vec![ev]);
            }
            // OpenRawFile / ReadRawFile / Open...: nothing stored.
            0x0001 | 0x0002 | 0x0003 | 0x0004 => return Some(Reply::new(req, 0xC880_4478)),
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        w.u32s(&self.events);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.events = r.u32s()?;
        Ok(())
    }
}

/// "boss:U" — SpotPass.
#[derive(Default)]
pub struct Boss {
    events: Vec<ObjId>,
}

impl Service for Boss {
    fn name(&self) -> &str {
        "boss"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // InitializeSession / SetStorageInfo / UnregisterStorage
            0x0001..=0x0004 => {}
            // GetNewArrivalFlag / GetOptoutFlag
            0x0007 | 0x000A => {
                r.push(0);
            }
            // RegisterNewArrivalEvent
            0x0008 => {
                if let Some(ev) = req.handle(0) {
                    ctx.k.objects.retain(ev);
                    self.events.push(ev);
                }
            }
            // GetTaskIdList / GetNsDataIdList*: empty
            0x000E | 0x0010..=0x0013 => {
                r.push(0).push(0);
            }
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        w.u32s(&self.events);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.events = r.u32s()?;
        Ok(())
    }
}

/// "ldr:ro" — CRO dynamic modules. Not implemented: loading fails with a
/// note (games that need CROs stop here).
pub struct Ldr;

impl Service for Ldr {
    fn name(&self) -> &str {
        "ldr:ro"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let r = Reply::ok(req);
        match req.command() {
            // Initialize
            0x0001 => {}
            // LoadCRR / UnloadCRR
            0x0002 | 0x0003 => {}
            // LoadCRO / LoadCRO_New
            0x0004 | 0x0009 => {
                ctx.k
                    .trace
                    .note("BLOCKER: ldr:ro LoadCRO — dynamic modules are not supported yet".into());
                return Some(Reply::new(req, 0xD900_1830));
            }
            _ => return None,
        }
        Some(r)
    }
    any!();
}

/// "mic:u".
#[derive(Default)]
pub struct Mic {
    event: Option<ObjId>,
}

impl Service for Mic {
    fn name(&self) -> &str {
        "mic:u"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetBufferFullEvent
            0x0007 => {
                let ev = *self
                    .event
                    .get_or_insert_with(|| ctx.k.new_event(ResetType::OneShot, "mic"));
                r.copy(vec![ev]);
            }
            // IsSampling / GetGain / GetPower / IsMicBiasEnabled ...
            0x0006 | 0x0009 | 0x000B | 0x000D => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        write_obj(w, self.event);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.event = read_obj(r)?;
        Ok(())
    }
}

/// "cam:u".
#[derive(Default)]
pub struct Cam {
    events: Vec<ObjId>,
}

impl Service for Cam {
    fn name(&self) -> &str {
        "cam:u"
    }
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetBufferErrorInterruptEvent / GetVsyncInterruptEvent
            0x0006 | 0x0005 | 0x0004 => {
                let ev = ctx.k.new_event(ResetType::OneShot, "cam");
                self.events.push(ev);
                ctx.k.objects.retain(ev);
                r.copy(vec![ev]);
            }
            // IsBusy / IsFinishedReceiving
            0x0003 | 0x0007 => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }
    any!();

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        w.u32s(&self.events);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.events = r.u32s()?;
        Ok(())
    }
}

/// "news:u".
pub struct News;

impl Service for News {
    fn name(&self) -> &str {
        "news"
    }
    fn handle(&mut self, _ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        match req.command() {
            // GetTotalNotifications
            0x0005 => {
                r.push(0);
            }
            _ => return None,
        }
        Some(r)
    }
    any!();
}

/// "nwm::UDS" — local wireless: unavailable.
pub struct Nwm;

impl Service for Nwm {
    fn name(&self) -> &str {
        "nwm"
    }
    fn handle(&mut self, _ctx: &mut Ctx, _req: &Request) -> Option<Reply> {
        None
    }
    any!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::gx::RecordingGx;
    use crate::n3ds::kernel::hle::testing::call;
    use crate::n3ds::kernel::ipc::{Out, header};
    use crate::n3ds::kernel::state::Kernel;

    #[test]
    fn ir_user_hands_out_real_events() {
        // MM3D threw err:f (invalid handle) when GetConnectionStatusEvent
        // answered with a zero handle.
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut ir = IrUser::default();
        let mut evs = Vec::new();
        for cmd in 0xA..=0xC {
            let r = call(&mut ir, &mut k, &mut gx, 0, &[header(cmd, 0, 0)]);
            let Out::Copy(v) = &r.translate[0] else {
                panic!()
            };
            assert!(k.objects.get(v[0]).is_some());
            evs.push(v[0]);
        }
        evs.dedup();
        assert_eq!(evs.len(), 3, "one event each");
        let r = call(&mut ir, &mut k, &mut gx, 0, &[header(0x13, 0, 0)]);
        assert_eq!(r.normal, vec![0, 0], "not connected");
    }
}
