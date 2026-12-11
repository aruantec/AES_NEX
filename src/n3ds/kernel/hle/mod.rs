//! High-level emulated system services. Each service is a Rust struct
//! implementing [`Service`]; the srv: port hands out sessions to them by
//! name, and `SendSyncRequest` on a session calls `handle` with the
//! decoded request.

pub mod applet;
pub mod apt;
pub mod cfg;
pub mod dsp;
pub mod fs;
pub mod gsp;
pub mod hid;
pub mod misc;
pub mod srv;
pub mod sysdata;
pub mod y2r;

use super::gx::GxBackend;
use super::ipc::{Reply, Request};
use super::object::{self, KObject, ObjId, SessionTarget};
use super::state::Kernel;
use aruan_snap::{Reader, Writer};
use std::any::Any;
use std::collections::HashMap;

/// What a service call can reach.
pub struct Ctx<'a> {
    pub k: &'a mut Kernel,
    pub gx: &'a mut dyn GxBackend,
    /// The session the request came through.
    pub target: SessionTarget,
    /// Calling thread slot.
    pub thread: usize,
    /// Service names -> index (srv: needs it).
    pub registry: &'a mut Registry,
}

impl Ctx<'_> {
    /// A new session to this service with per-session value `sub`.
    pub fn new_session(&mut self, sub: u32) -> ObjId {
        let service = self.target.service;
        self.k
            .objects
            .create(KObject::ClientSession(SessionTarget { service, sub }))
    }

    pub fn tick(&self) -> u64 {
        self.k.time
    }
}

pub trait Service: Any {
    fn name(&self) -> &str;
    /// Handle a request; `None` = unknown command (the caller logs it and
    /// replies success with zeroed output).
    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply>;
    /// The last handle to a session with this `sub` was closed.
    fn session_closed(&mut self, _ctx: &mut Ctx, _sub: u32) {}
    fn as_any(&mut self) -> &mut dyn Any;
    /// Savestate: the service's state (none by default).
    fn save(&self, _w: &mut Writer, _k: &Kernel) {}
    /// Reads what `save` wrote into this freshly created service; `k` is
    /// the kernel being restored (title info for reopening files).
    fn load(&mut self, _r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        Ok(())
    }
}

/// A service that answers everything with success and zeros (logging
/// each command once).
pub struct Generic {
    pub name: String,
}

impl Service for Generic {
    fn name(&self) -> &str {
        &self.name
    }
    fn handle(&mut self, _ctx: &mut Ctx, _req: &Request) -> Option<Reply> {
        None
    }
    fn as_any(&mut self) -> &mut dyn Any {
        self
    }
}

/// Service names -> index in the service table, plus requests for
/// services not created yet.
#[derive(Default)]
pub struct Registry {
    pub names: HashMap<String, usize>,
    /// Names asked for that have no implementation: the system creates a
    /// `Generic` for each after the call.
    pub pending: Vec<String>,
    /// Next index a pending service will get.
    pub next_index: usize,
}

impl Registry {
    /// Index of `name`, creating a placeholder index for an unknown name.
    pub fn lookup_or_stub(&mut self, name: &str) -> (usize, bool) {
        if let Some(&i) = self.names.get(name) {
            return (i, true);
        }
        let i = self.next_index;
        self.next_index += 1;
        self.names.insert(name.to_string(), i);
        self.pending.push(name.to_string());
        (i, false)
    }
}

/// The service table.
pub struct Services {
    pub list: Vec<Box<dyn Service>>,
    pub registry: Registry,
    pub srv: usize,
    pub apt: usize,
    pub gsp: usize,
    pub hid: usize,
    pub dsp: usize,
    pub fs: usize,
}

impl Services {
    pub fn new() -> Services {
        let mut s = Services {
            list: Vec::new(),
            registry: Registry::default(),
            srv: 0,
            apt: 0,
            gsp: 0,
            hid: 0,
            dsp: 0,
            fs: 0,
        };
        s.srv = s.add(Box::new(srv::Srv::default()), &["srv:"]);
        s.apt = s.add(Box::new(apt::Apt::default()), &["APT:U", "APT:A", "APT:S"]);
        s.fs = s.add(Box::new(fs::Fs::default()), &["fs:USER", "fs:LDR"]);
        s.gsp = s.add(Box::new(gsp::Gsp::default()), &["gsp::Gpu"]);
        s.hid = s.add(Box::new(hid::Hid::default()), &["hid:USER", "hid:SPVR"]);
        s.add(Box::new(cfg::Cfg::default()), &["cfg:u", "cfg:s", "cfg:i"]);
        s.dsp = s.add(Box::new(dsp::Dsp::default()), &["dsp::DSP"]);
        s.add(
            Box::new(misc::Ptm),
            &[
                "ptm:u", "ptm:sysm", "ptm:play", "ptm:s", "ptm:gets", "ptm:sets",
            ],
        );
        s.add(Box::new(misc::Ac::default()), &["ac:u", "ac:i"]);
        s.add(Box::new(misc::Ndm), &["ndm:u"]);
        s.add(Box::new(misc::Frd), &["frd:u", "frd:a", "frd:n"]);
        s.add(Box::new(misc::Ir::default()), &["ir:rst", "ir:u"]);
        s.add(Box::new(misc::IrUser::default()), &["ir:USER"]);
        s.add(Box::new(y2r::Y2r::default()), &["y2r:u"]);
        s.add(Box::new(misc::Csnd::default()), &["csnd:SND"]);
        s.add(Box::new(misc::Ns), &["ns:s", "ns:p", "ns:c"]);
        s.add(Box::new(misc::Am), &["am:app", "am:u", "am:net", "am:sys"]);
        s.add(Box::new(misc::Cecd::default()), &["cecd:u", "cecd:s"]);
        s.add(Box::new(misc::Boss::default()), &["boss:U", "boss:P"]);
        s.add(Box::new(misc::Ldr), &["ldr:ro"]);
        s.add(Box::new(misc::Mic::default()), &["mic:u"]);
        s.add(Box::new(misc::Cam::default()), &["cam:u"]);
        s.add(Box::new(misc::News), &["news:u", "news:s"]);
        s.add(Box::new(misc::Nwm), &["nwm::UDS", "nwm::EXT", "nwm::INF"]);
        s.add(Box::new(misc::ErrF), &["err:f"]);
        s
    }

    fn add(&mut self, svc: Box<dyn Service>, names: &[&str]) -> usize {
        let i = self.list.len();
        self.list.push(svc);
        for n in names {
            self.registry.names.insert((*n).to_string(), i);
        }
        self.registry.next_index = self.list.len();
        i
    }

    /// Create `Generic` services for names srv: handed out without an
    /// implementation.
    pub fn materialize(&mut self) {
        for name in std::mem::take(&mut self.registry.pending) {
            self.list.push(Box::new(Generic { name }));
        }
        self.registry.next_index = self.list.len();
    }

    /// Savestate: the service table (names of the placeholder services,
    /// the registry) and every service's state.
    pub fn save(&self, w: &mut Writer, k: &Kernel) {
        let base = Services::new().list.len();
        w.u32(self.list.len() as u32);
        for s in &self.list[base.min(self.list.len())..] {
            object::write_str(w, s.name());
        }
        let mut names: Vec<(&String, &usize)> = self.registry.names.iter().collect();
        names.sort();
        w.u32(names.len() as u32);
        for (n, &i) in names {
            object::write_str(w, n);
            w.u32(i as u32);
        }
        w.u32(self.registry.pending.len() as u32);
        for n in &self.registry.pending {
            object::write_str(w, n);
        }
        w.u32(self.registry.next_index as u32);
        for s in &self.list {
            let mut sw = Writer::new();
            s.save(&mut sw, k);
            w.bytes(&sw.buf);
        }
    }

    /// A service table from `save`'s output (the current one is untouched).
    pub fn load(r: &mut Reader, k: &Kernel) -> aruan_snap::Result<Services> {
        let mut s = Services::new();
        let base = s.list.len();
        let n = r.u32()? as usize;
        if n < base || n - base > r.remaining() {
            return Err("savestate: bad service table".into());
        }
        for _ in base..n {
            let name = object::read_str(r)?;
            s.list.push(Box::new(Generic { name }));
        }
        let m = r.u32()? as usize;
        if m > r.remaining() {
            return Err("savestate truncated".into());
        }
        s.registry.names.clear();
        for _ in 0..m {
            let name = object::read_str(r)?;
            s.registry.names.insert(name, r.u32()? as usize);
        }
        let p = r.u32()? as usize;
        if p > r.remaining() {
            return Err("savestate truncated".into());
        }
        s.registry.pending = (0..p)
            .map(|_| object::read_str(r))
            .collect::<aruan_snap::Result<_>>()?;
        s.registry.next_index = r.u32()? as usize;
        for svc in s.list.iter_mut() {
            let data = r.bytes()?;
            let mut sr = Reader::new(&data);
            svc.load(&mut sr, k)?;
            if sr.remaining() != 0 {
                return Err(format!("savestate: {} state has extra bytes", svc.name()));
            }
        }
        Ok(s)
    }

    pub fn get_mut<T: 'static>(&mut self, i: usize) -> &mut T {
        self.list[i]
            .as_any()
            .downcast_mut::<T>()
            .expect("service type")
    }
}

impl Default for Services {
    fn default() -> Self {
        Self::new()
    }
}

/// Helpers for services.
pub fn read_path(k: &Kernel, ty: u32, addr: u32, size: u32) -> Option<String> {
    let size = size.min(0x400);
    match ty {
        1 => Some(String::new()),
        3 => {
            let b = k.mem.read_vec(addr, size as usize)?;
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            Some(String::from_utf8_lossy(&b[..end]).into_owned())
        }
        4 => {
            let b = k.mem.read_vec(addr, size as usize)?;
            let u: Vec<u16> = b
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .take_while(|&c| c != 0)
                .collect();
            Some(String::from_utf16_lossy(&u))
        }
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::n3ds::kernel::gx::RecordingGx;
    use crate::n3ds::kernel::ipc;

    /// Linear memory for test buffers.
    pub fn scratch(k: &mut Kernel, size: u32) -> u32 {
        k.control_memory(0x10003, 0, 0, size, 3).unwrap()
    }

    /// Call `svc` with raw command words (header first).
    pub fn call(
        svc: &mut dyn Service,
        k: &mut Kernel,
        gx: &mut RecordingGx,
        sub: u32,
        words: &[u32],
    ) -> Reply {
        let mut raw = [0u32; 64];
        raw[..words.len()].copy_from_slice(words);
        let req = ipc::decode(raw, 0x26, |h| k.handles.get(h));
        let mut registry = Registry::default();
        let mut ctx = Ctx {
            k,
            gx,
            target: SessionTarget { service: 0, sub },
            thread: 0,
            registry: &mut registry,
        };
        svc.handle(&mut ctx, &req).expect("known command")
    }
}
