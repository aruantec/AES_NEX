//! "srv:" — the service manager port (3dbrew "Services API").

use super::{Ctx, Service};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::object::{KObject, ObjId, Semaphore, read_obj, write_obj};
use crate::n3ds::kernel::state::Kernel;
use aruan_snap::{Reader, Writer};
use std::any::Any;

#[derive(Default)]
pub struct Srv {
    notification: Option<ObjId>,
    subscribed: Vec<u32>,
    pending: std::collections::VecDeque<u32>,
}

/// The service name in words 1-2 with its length in word 3.
pub fn service_name(req: &Request) -> String {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&req.p(0).to_le_bytes());
    b[4..].copy_from_slice(&req.p(1).to_le_bytes());
    let len = (req.p(2) as usize).min(8);
    let end = b[..len].iter().position(|&c| c == 0).unwrap_or(len);
    String::from_utf8_lossy(&b[..end]).into_owned()
}

impl Service for Srv {
    fn name(&self) -> &str {
        "srv:"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        Some(match req.command() {
            // RegisterClient
            0x0001 => Reply::ok(req),
            // EnableNotification: a semaphore signalled per notification.
            0x0002 => {
                let sem = *self.notification.get_or_insert_with(|| {
                    ctx.k
                        .objects
                        .create(KObject::Semaphore(Semaphore { count: 0, max: 64 }))
                });
                let mut r = Reply::ok(req);
                r.copy(vec![sem]);
                r
            }
            // GetServiceHandle
            0x0005 => {
                let name = service_name(req);
                let (index, known) = ctx.registry.lookup_or_stub(&name);
                ctx.k.trace.services_opened.push(name.clone());
                if !known {
                    ctx.k
                        .trace
                        .note(format!("service {name} has no implementation (stubbed)"));
                }
                if !ctx.k.info.services.is_empty()
                    && !ctx.k.info.services.iter().any(|s| s == &name)
                {
                    ctx.k
                        .trace
                        .note(format!("service {name} is not in the ExHeader access list"));
                }
                let obj = ctx.k.objects.create(KObject::ClientSession(
                    crate::n3ds::kernel::object::SessionTarget {
                        service: index,
                        sub: 0,
                    },
                ));
                let mut r = Reply::ok(req);
                r.moved(vec![obj]);
                r
            }
            // Subscribe / Unsubscribe
            0x0009 => {
                self.subscribed.push(req.p(0));
                Reply::ok(req)
            }
            0x000A => {
                let id = req.p(0);
                self.subscribed.retain(|&s| s != id);
                Reply::ok(req)
            }
            // ReceiveNotification
            0x000B => {
                let mut r = Reply::ok(req);
                r.push(self.pending.pop_front().unwrap_or(0));
                r
            }
            // PublishToSubscriber
            0x000C => Reply::ok(req),
            // IsServiceRegistered
            0x000E => {
                let mut b = [0u8; 8];
                b[..4].copy_from_slice(&req.p(0).to_le_bytes());
                b[4..].copy_from_slice(&req.p(1).to_le_bytes());
                let n = String::from_utf8_lossy(&b[..(req.p(2) as usize).min(8)]).into_owned();
                let mut r = Reply::ok(req);
                r.push(ctx.registry.names.contains_key(n.trim_end_matches('\0')) as u32);
                r
            }
            _ => return None,
        })
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn save(&self, w: &mut Writer, _k: &Kernel) {
        write_obj(w, self.notification);
        w.u32s(&self.subscribed);
        let pending: Vec<u32> = self.pending.iter().copied().collect();
        w.u32s(&pending);
    }

    fn load(&mut self, r: &mut Reader, _k: &Kernel) -> aruan_snap::Result<()> {
        self.notification = read_obj(r)?;
        self.subscribed = r.u32s()?;
        self.pending = r.u32s()?.into();
        Ok(())
    }
}

impl Srv {
    /// Post a notification to the application (if subscribed).
    pub fn notify(&mut self, k: &mut crate::n3ds::kernel::state::Kernel, id: u32) -> bool {
        if !self.subscribed.contains(&id) {
            return false;
        }
        self.pending.push_back(id);
        if let Some(s) = self.notification {
            let _ = k.release_semaphore(s, 1);
        }
        true
    }
}
