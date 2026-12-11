//! Debugging record of what the application asked the kernel for: SVC
//! counts, service calls, unknown commands, debug output, faults.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Names of the SVCs applications use (3dbrew "SVC").
pub fn svc_name(n: u32) -> &'static str {
    match n {
        0x01 => "ControlMemory",
        0x02 => "QueryMemory",
        0x03 => "ExitProcess",
        0x04 => "GetProcessAffinityMask",
        0x05 => "SetProcessAffinityMask",
        0x06 => "GetProcessIdealProcessor",
        0x07 => "SetProcessIdealProcessor",
        0x08 => "CreateThread",
        0x09 => "ExitThread",
        0x0A => "SleepThread",
        0x0B => "GetThreadPriority",
        0x0C => "SetThreadPriority",
        0x0D => "GetThreadAffinityMask",
        0x0E => "SetThreadAffinityMask",
        0x0F => "GetThreadIdealProcessor",
        0x10 => "SetThreadIdealProcessor",
        0x11 => "GetCurrentProcessorNumber",
        0x12 => "Run",
        0x13 => "CreateMutex",
        0x14 => "ReleaseMutex",
        0x15 => "CreateSemaphore",
        0x16 => "ReleaseSemaphore",
        0x17 => "CreateEvent",
        0x18 => "SignalEvent",
        0x19 => "ClearEvent",
        0x1A => "CreateTimer",
        0x1B => "SetTimer",
        0x1C => "CancelTimer",
        0x1D => "ClearTimer",
        0x1E => "CreateMemoryBlock",
        0x1F => "MapMemoryBlock",
        0x20 => "UnmapMemoryBlock",
        0x21 => "CreateAddressArbiter",
        0x22 => "ArbitrateAddress",
        0x23 => "CloseHandle",
        0x24 => "WaitSynchronization1",
        0x25 => "WaitSynchronizationN",
        0x26 => "SignalAndWait",
        0x27 => "DuplicateHandle",
        0x28 => "GetSystemTick",
        0x29 => "GetHandleInfo",
        0x2A => "GetSystemInfo",
        0x2B => "GetProcessInfo",
        0x2C => "GetThreadInfo",
        0x2D => "ConnectToPort",
        0x32 => "SendSyncRequest",
        0x33 => "OpenProcess",
        0x34 => "OpenThread",
        0x35 => "GetProcessId",
        0x36 => "GetProcessIdOfThread",
        0x37 => "GetThreadId",
        0x38 => "GetResourceLimit",
        0x39 => "GetResourceLimitLimitValues",
        0x3A => "GetResourceLimitCurrentValues",
        0x3B => "GetThreadContext",
        0x3C => "Break",
        0x3D => "OutputDebugString",
        0x3E => "ControlPerformanceCounter",
        0x47 => "CreatePort",
        0x48 => "CreateSessionToPort",
        0x49 => "CreateSession",
        0x4A => "AcceptSession",
        0x4F => "ReplyAndReceive",
        0x50 => "BindInterrupt",
        0x51 => "UnbindInterrupt",
        0x52 => "InvalidateProcessDataCache",
        0x53 => "StoreProcessDataCache",
        0x54 => "FlushProcessDataCache",
        0x70 => "ControlProcessMemory",
        0x71 => "MapProcessMemory",
        0x72 => "UnmapProcessMemory",
        0x7C => "KernelSetState",
        0x7D => "QueryProcessMemory",
        _ => "?",
    }
}

#[derive(Default)]
pub struct Trace {
    pub svc_counts: BTreeMap<u32, u64>,
    /// (service, command header) -> count.
    pub calls: BTreeMap<(String, u32), u64>,
    /// Commands a service did not know (logged once each).
    pub unknown: BTreeSet<(String, u32)>,
    /// Services the application asked srv: for, in order.
    pub services_opened: Vec<String>,
    /// Last service calls ("tick service cmd").
    pub recent: VecDeque<String>,
    pub debug_output: Vec<String>,
    /// Notable events: faults, breaks, unknown SVCs, blockers.
    pub notes: Vec<String>,
    /// Print every service call and note to stderr.
    pub verbose: bool,
    pub gx_commands: BTreeMap<&'static str, u64>,
    pub buffer_swaps: u64,
    pub vblanks: u64,
}

const RECENT: usize = 64;

impl Trace {
    pub fn svc(&mut self, n: u32) {
        *self.svc_counts.entry(n).or_default() += 1;
    }

    pub fn call(&mut self, tick: u64, service: &str, header: u32, detail: &str) {
        *self.calls.entry((service.to_string(), header)).or_default() += 1;
        let line = format!("{tick:>12} {service:<10} {header:08X} {detail}");
        if self.verbose {
            eprintln!("[ipc] {line}");
        }
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(line);
    }

    /// Returns true the first time a (service, header) pair is unknown.
    pub fn unknown(&mut self, service: &str, header: u32) -> bool {
        let new = self.unknown.insert((service.to_string(), header));
        if new {
            self.note(format!("unknown command {service} {header:08X}"));
        }
        new
    }

    pub fn note(&mut self, s: String) {
        if self.verbose {
            eprintln!("[note] {s}");
        }
        if self.notes.len() < 4096 {
            self.notes.push(s);
        }
    }

    pub fn debug(&mut self, s: String) {
        if self.verbose {
            eprintln!("[debug] {s}");
        }
        if self.debug_output.len() < 4096 {
            self.debug_output.push(s);
        }
    }

    pub fn gx(&mut self, what: &'static str) {
        *self.gx_commands.entry(what).or_default() += 1;
    }

    pub fn calls_to(&self, service: &str) -> u64 {
        self.calls
            .iter()
            .filter(|((s, _), _)| s == service)
            .map(|(_, n)| n)
            .sum()
    }
}
