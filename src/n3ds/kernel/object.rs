//! Kernel objects and the process handle table.

use std::collections::BTreeMap;

/// Kernel object id (index into `Objects`, never 0).
pub type ObjId = u32;

/// Reset type of events and timers (3dbrew SVC "enum ResetType").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetType {
    OneShot,
    Sticky,
    Pulse,
}

impl ResetType {
    pub fn from_u32(v: u32) -> Option<ResetType> {
        match v {
            0 => Some(ResetType::OneShot),
            1 => Some(ResetType::Sticky),
            2 => Some(ResetType::Pulse),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct Event {
    pub signaled: bool,
    pub reset: ResetType,
    /// Diagnostic name (HLE events say what they are).
    pub name: &'static str,
}

#[derive(Debug)]
pub struct Mutex {
    /// Owning thread slot.
    pub owner: Option<usize>,
    pub count: u32,
}

#[derive(Debug)]
pub struct Semaphore {
    pub count: i32,
    pub max: i32,
}

#[derive(Debug)]
pub struct Timer {
    pub signaled: bool,
    pub reset: ResetType,
    /// Bumped by SetTimer / CancelTimer so stale queue entries are ignored.
    pub generation: u32,
    pub interval: u64,
    pub armed: bool,
}

/// A memory block (svcCreateMemoryBlock or one made by an HLE service).
#[derive(Debug)]
pub struct SharedMem {
    /// Physical address of every page.
    pub pages: Vec<u32>,
    pub size: u32,
    pub owner_perm: u8,
    pub other_perm: u8,
    /// Where the block is mapped in the application (when it is).
    pub mapped_at: Option<u32>,
    pub name: &'static str,
}

impl SharedMem {
    /// Physical address of byte `off`.
    pub fn paddr(&self, off: u32) -> Option<u32> {
        self.pages
            .get((off >> 12) as usize)
            .map(|p| p | (off & 0xFFF))
    }
}

/// What a client session talks to: an HLE service (index into the
/// service table) and a per-session value the service chose (0 for the
/// service itself, e.g. a file id for an fs file session).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionTarget {
    pub service: usize,
    pub sub: u32,
}

#[derive(Debug)]
pub enum KObject {
    Event(Event),
    Mutex(Mutex),
    Semaphore(Semaphore),
    Timer(Timer),
    /// Thread slot in `Kernel::threads`.
    Thread(usize),
    Process,
    AddressArbiter,
    SharedMemory(SharedMem),
    ClientSession(SessionTarget),
    /// A named port (only "srv:" and "err:f" exist) — connecting yields a
    /// session to the service at that index.
    ClientPort(usize),
    ResourceLimit,
}

impl KObject {
    pub fn kind(&self) -> &'static str {
        match self {
            KObject::Event(_) => "event",
            KObject::Mutex(_) => "mutex",
            KObject::Semaphore(_) => "semaphore",
            KObject::Timer(_) => "timer",
            KObject::Thread(_) => "thread",
            KObject::Process => "process",
            KObject::AddressArbiter => "arbiter",
            KObject::SharedMemory(_) => "shared memory",
            KObject::ClientSession(_) => "session",
            KObject::ClientPort(_) => "port",
            KObject::ResourceLimit => "resource limit",
        }
    }
}

struct Slot {
    obj: KObject,
    refs: u32,
}

/// Every live object with a reference count (handles plus kernel-held
/// references such as a running thread or a service's registered event).
#[derive(Default)]
pub struct Objects {
    slots: Vec<Option<Slot>>,
    free: Vec<usize>,
}

impl Objects {
    /// A new object with one reference.
    pub fn create(&mut self, obj: KObject) -> ObjId {
        let slot = Some(Slot { obj, refs: 1 });
        let i = match self.free.pop() {
            Some(i) => {
                self.slots[i] = slot;
                i
            }
            None => {
                self.slots.push(slot);
                self.slots.len() - 1
            }
        };
        i as ObjId + 1
    }

    pub fn get(&self, id: ObjId) -> Option<&KObject> {
        self.slots
            .get((id as usize).wrapping_sub(1))?
            .as_ref()
            .map(|s| &s.obj)
    }

    pub fn get_mut(&mut self, id: ObjId) -> Option<&mut KObject> {
        self.slots
            .get_mut((id as usize).wrapping_sub(1))?
            .as_mut()
            .map(|s| &mut s.obj)
    }

    pub fn retain(&mut self, id: ObjId) {
        if let Some(Some(s)) = self.slots.get_mut((id as usize).wrapping_sub(1)) {
            s.refs += 1;
        }
    }

    /// Drop one reference; returns the object when it was the last.
    pub fn release(&mut self, id: ObjId) -> Option<KObject> {
        let i = (id as usize).wrapping_sub(1);
        let s = self.slots.get_mut(i)?.as_mut()?;
        s.refs -= 1;
        if s.refs == 0 {
            self.free.push(i);
            return self.slots[i].take().map(|s| s.obj);
        }
        None
    }

    pub fn refs(&self, id: ObjId) -> u32 {
        self.slots
            .get((id as usize).wrapping_sub(1))
            .and_then(|s| s.as_ref())
            .map_or(0, |s| s.refs)
    }

    pub fn live(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Ids of live objects.
    pub fn ids(&self) -> impl Iterator<Item = ObjId> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_some())
            .map(|(i, _)| i as ObjId + 1)
    }
}

pub const CURRENT_THREAD: u32 = 0xFFFF_8000;
pub const CURRENT_PROCESS: u32 = 0xFFFF_8001;

/// The process handle table: handle value -> object. Values are
/// `index | generation << 15` like a slot table, never 0 or a pseudo
/// handle.
#[derive(Default)]
pub struct HandleTable {
    map: BTreeMap<u32, ObjId>,
    next: u32,
    pub peak: usize,
}

impl HandleTable {
    pub fn new() -> HandleTable {
        HandleTable {
            map: BTreeMap::new(),
            next: 0,
            peak: 0,
        }
    }

    /// Insert `obj` (the caller already holds the reference it gives the
    /// table).
    pub fn insert(&mut self, obj: ObjId) -> u32 {
        loop {
            self.next = self.next.wrapping_add(1);
            let idx = self.next & 0x3FF;
            let generation = (self.next >> 10) & 0x7FFF;
            let h = (generation << 15) | idx;
            if idx == 0 || h == 0 || h >= 0xFFFF_8000 || self.map.contains_key(&h) {
                continue;
            }
            self.map.insert(h, obj);
            self.peak = self.peak.max(self.map.len());
            return h;
        }
    }

    pub fn get(&self, h: u32) -> Option<ObjId> {
        self.map.get(&h).copied()
    }

    pub fn remove(&mut self, h: u32) -> Option<ObjId> {
        self.map.remove(&h)
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, ObjId)> + '_ {
        self.map.iter().map(|(&h, &o)| (h, o))
    }
}

// ---- savestates ----

use aruan_snap::{Reader, Result as SnapResult, Writer};

/// A `&'static str` for a name read back from a savestate (object names
/// come from a small fixed set; each distinct one is kept once).
pub fn intern(s: &str) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(n) = names.iter().find(|n| **n == s) {
        return n;
    }
    let n: &'static str = Box::leak(s.to_string().into_boxed_str());
    names.push(n);
    n
}

pub(crate) fn write_str(w: &mut Writer, s: &str) {
    w.bytes(s.as_bytes());
}

pub(crate) fn read_str(r: &mut Reader) -> SnapResult<String> {
    String::from_utf8(r.bytes()?).map_err(|_| "savestate string is not UTF-8".to_string())
}

/// `Option<ObjId>` as one word (ids are never 0).
pub(crate) fn write_obj(w: &mut Writer, o: Option<ObjId>) {
    w.u32(o.unwrap_or(0));
}

pub(crate) fn read_obj(r: &mut Reader) -> SnapResult<Option<ObjId>> {
    Ok(Some(r.u32()?).filter(|&o| o != 0))
}

fn reset_code(t: ResetType) -> u8 {
    match t {
        ResetType::OneShot => 0,
        ResetType::Sticky => 1,
        ResetType::Pulse => 2,
    }
}

fn read_reset(r: &mut Reader) -> SnapResult<ResetType> {
    ResetType::from_u32(r.u8()? as u32).ok_or_else(|| "savestate: bad reset type".to_string())
}

impl KObject {
    fn save(&self, w: &mut Writer) {
        match self {
            KObject::Event(e) => {
                w.u8(0);
                w.bool(e.signaled);
                w.u8(reset_code(e.reset));
                write_str(w, e.name);
            }
            KObject::Mutex(m) => {
                w.u8(1);
                w.opt(m.owner);
                w.u32(m.count);
            }
            KObject::Semaphore(s) => {
                w.u8(2);
                w.i32(s.count);
                w.i32(s.max);
            }
            KObject::Timer(t) => {
                w.u8(3);
                w.bool(t.signaled);
                w.u8(reset_code(t.reset));
                w.u32(t.generation);
                w.u64(t.interval);
                w.bool(t.armed);
            }
            KObject::Thread(t) => {
                w.u8(4);
                w.u32(*t as u32);
            }
            KObject::Process => w.u8(5),
            KObject::AddressArbiter => w.u8(6),
            KObject::SharedMemory(s) => {
                w.u8(7);
                w.u32s(&s.pages);
                w.u32(s.size);
                w.u8(s.owner_perm);
                w.u8(s.other_perm);
                w.opt(s.mapped_at.map(|a| a as usize));
                write_str(w, s.name);
            }
            KObject::ClientSession(t) => {
                w.u8(8);
                w.u32(t.service as u32);
                w.u32(t.sub);
            }
            KObject::ClientPort(i) => {
                w.u8(9);
                w.u32(*i as u32);
            }
            KObject::ResourceLimit => w.u8(10),
        }
    }

    fn load(r: &mut Reader) -> SnapResult<KObject> {
        Ok(match r.u8()? {
            0 => KObject::Event(Event {
                signaled: r.bool()?,
                reset: read_reset(r)?,
                name: intern(&read_str(r)?),
            }),
            1 => KObject::Mutex(Mutex {
                owner: r.opt()?,
                count: r.u32()?,
            }),
            2 => KObject::Semaphore(Semaphore {
                count: r.i32()?,
                max: r.i32()?,
            }),
            3 => KObject::Timer(Timer {
                signaled: r.bool()?,
                reset: read_reset(r)?,
                generation: r.u32()?,
                interval: r.u64()?,
                armed: r.bool()?,
            }),
            4 => KObject::Thread(r.u32()? as usize),
            5 => KObject::Process,
            6 => KObject::AddressArbiter,
            7 => KObject::SharedMemory(SharedMem {
                pages: r.u32s()?,
                size: r.u32()?,
                owner_perm: r.u8()?,
                other_perm: r.u8()?,
                mapped_at: r.opt()?.map(|a| a as u32),
                name: intern(&read_str(r)?),
            }),
            8 => KObject::ClientSession(SessionTarget {
                service: r.u32()? as usize,
                sub: r.u32()?,
            }),
            9 => KObject::ClientPort(r.u32()? as usize),
            10 => KObject::ResourceLimit,
            _ => return Err("savestate: unknown kernel object".into()),
        })
    }

    /// Thread slots and service indices this object refers to, for
    /// validating a loaded state.
    pub(crate) fn refs_ok(&self, threads: usize, services: usize) -> bool {
        match self {
            KObject::Mutex(m) => m.owner.is_none_or(|t| t < threads),
            KObject::Thread(t) => *t < threads,
            KObject::ClientSession(t) => t.service < services,
            KObject::ClientPort(i) => *i < services,
            _ => true,
        }
    }
}

impl Objects {
    pub fn save(&self, w: &mut Writer) {
        w.u32(self.slots.len() as u32);
        for s in &self.slots {
            match s {
                None => w.bool(false),
                Some(s) => {
                    w.bool(true);
                    w.u32(s.refs);
                    s.obj.save(w);
                }
            }
        }
        w.u32(self.free.len() as u32);
        for &f in &self.free {
            w.u32(f as u32);
        }
    }

    pub fn load(r: &mut Reader) -> SnapResult<Objects> {
        let n = r.u32()? as usize;
        if n > r.remaining() {
            return Err("savestate truncated".into());
        }
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(if r.bool()? {
                let refs = r.u32()?;
                Some(Slot {
                    obj: KObject::load(r)?,
                    refs,
                })
            } else {
                None
            });
        }
        let m = r.u32()? as usize;
        if m > r.remaining() / 4 {
            return Err("savestate truncated".into());
        }
        let mut free = Vec::with_capacity(m);
        for _ in 0..m {
            let f = r.u32()? as usize;
            if slots.get(f).is_none_or(|s| s.is_some()) {
                return Err("savestate: bad object free list".into());
            }
            free.push(f);
        }
        Ok(Objects { slots, free })
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &KObject> + '_ {
        self.slots.iter().flatten().map(|s| &s.obj)
    }
}

impl HandleTable {
    pub fn save(&self, w: &mut Writer) {
        w.u32(self.next);
        w.u64(self.peak as u64);
        w.u32(self.map.len() as u32);
        for (&h, &o) in &self.map {
            w.u32(h);
            w.u32(o);
        }
    }

    pub fn load(r: &mut Reader) -> SnapResult<HandleTable> {
        let next = r.u32()?;
        let peak = r.u64()? as usize;
        let n = r.u32()? as usize;
        if n > r.remaining() / 8 {
            return Err("savestate truncated".into());
        }
        let mut map = BTreeMap::new();
        for _ in 0..n {
            let h = r.u32()?;
            map.insert(h, r.u32()?);
        }
        Ok(HandleTable { map, next, peak })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev() -> KObject {
        KObject::Event(Event {
            signaled: false,
            reset: ResetType::OneShot,
            name: "test",
        })
    }

    #[test]
    fn refcounts_free_and_reuse_slots() {
        let mut o = Objects::default();
        let a = o.create(ev());
        let b = o.create(ev());
        assert_ne!(a, 0);
        o.retain(a);
        assert!(o.release(a).is_none());
        assert!(o.release(a).is_some());
        assert!(o.get(a).is_none());
        let c = o.create(KObject::Process);
        assert_eq!(c, a, "freed slot reused");
        assert_eq!(o.get(b).unwrap().kind(), "event");
        assert_eq!(o.live(), 2);
    }

    #[test]
    fn handles_are_unique_and_never_pseudo() {
        let mut t = HandleTable::new();
        let mut seen = std::collections::HashSet::new();
        for i in 0..5000 {
            let h = t.insert(i + 1);
            assert!(h != 0 && h < CURRENT_THREAD);
            assert!(seen.insert(h));
            if i % 2 == 0 {
                t.remove(h);
            }
        }
        assert_eq!(t.len(), 2500);
    }
}
