//! The NCCH extended header: how to load and run the executable
//! (system control info) and what it is allowed to do (access control
//! info: ARM11 local capabilities, the service list, ARM11 kernel
//! capability descriptors, ARM9 access).
//!
//! Layout (0x800 bytes): 0x000 system control info (0x200), 0x200 access
//! control info (0x200), 0x400 the signed access descriptor (signature,
//! NCCH public key, and a second access control info holding the limits).

use super::source::{ascii, u16le, u32le, u64le};

pub const EXHEADER_SIZE: usize = 0x800;
/// Bytes covered by the NCCH header's ExHeader hash.
pub const EXHEADER_HASHED: usize = 0x400;

/// One of the three code segments of `.code`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodeSetInfo {
    /// Virtual load address.
    pub address: u32,
    /// Size in 4 KiB pages reserved for it.
    pub pages: u32,
    /// Size in bytes.
    pub size: u32,
}

impl CodeSetInfo {
    fn parse(b: &[u8]) -> CodeSetInfo {
        CodeSetInfo {
            address: u32le(b, 0),
            pages: u32le(b, 4),
            size: u32le(b, 8),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemControlInfo {
    pub title: String,
    /// Bit 0 = `.code` is compressed, bit 1 = SD application.
    pub flags: u8,
    pub remaster_version: u16,
    pub text: CodeSetInfo,
    pub stack_size: u32,
    pub ro: CodeSetInfo,
    pub data: CodeSetInfo,
    pub bss_size: u32,
    /// Title ids of the system modules it depends on (zeros removed).
    pub dependencies: Vec<u64>,
    pub save_data_size: u64,
    pub jump_id: u64,
}

impl SystemControlInfo {
    pub fn code_compressed(&self) -> bool {
        self.flags & 1 != 0
    }
    pub fn sd_application(&self) -> bool {
        self.flags & 2 != 0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageInfo {
    pub extdata_id: u64,
    pub system_savedata_ids: [u32; 2],
    pub accessible_unique_ids: u64,
    /// 56-bit filesystem access mask.
    pub fs_access: u64,
    /// Bit 0 = no RomFS, bit 1 = extended savedata access.
    pub other_attributes: u8,
}

impl StorageInfo {
    pub fn no_romfs(&self) -> bool {
        self.other_attributes & 1 != 0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arm11LocalCaps {
    pub program_id: u64,
    pub core_version: u32,
    /// New 3DS: bit 0 = L2 cache, bit 1 = 804 MHz.
    pub n3ds_flags: u8,
    /// New 3DS system mode (bits 0..3 of the second flag byte).
    pub n3ds_system_mode: u8,
    pub ideal_processor: u8,
    pub affinity_mask: u8,
    /// Old 3DS system mode (memory layout), bits 4..7 of flag byte 0.
    pub system_mode: u8,
    pub priority: u8,
    /// 16 resource limit descriptors; the first is the maximum CPU time.
    pub resource_limits: [u16; 16],
    pub storage: StorageInfo,
    /// Services the process may open (`srv:GetServiceHandle`).
    pub services: Vec<String>,
    pub resource_limit_category: u8,
}

/// A decoded ARM11 kernel capability descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelCap {
    /// Up to four interrupt numbers the process may bind (7 bits each).
    Interrupts([u8; 4]),
    /// 24 consecutive SVC numbers starting at `24 * table`; bit n allows
    /// SVC `24 * table + n`.
    SvcMask {
        table: u8,
        mask: u32,
    },
    KernelVersion {
        major: u8,
        minor: u8,
    },
    HandleTableSize(u32),
    KernelFlags(KernelFlags),
    /// A mapped range from a start/end descriptor pair. `static_mem` =
    /// static memory (else I/O registers).
    MapRange {
        start: u32,
        end: u32,
        read_only: bool,
        static_mem: bool,
    },
    /// A single mapped 4 KiB I/O page.
    MapPage {
        address: u32,
    },
    /// Descriptor with an unknown prefix.
    Unknown(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelFlags(pub u32);

impl KernelFlags {
    pub fn allow_debug(self) -> bool {
        self.0 & 1 != 0
    }
    pub fn force_debug(self) -> bool {
        self.0 & 2 != 0
    }
    pub fn allow_non_alphanum(self) -> bool {
        self.0 & 4 != 0
    }
    pub fn shared_page_writing(self) -> bool {
        self.0 & 8 != 0
    }
    pub fn privilege_priority(self) -> bool {
        self.0 & 0x10 != 0
    }
    pub fn allow_main_args(self) -> bool {
        self.0 & 0x20 != 0
    }
    pub fn shared_device_memory(self) -> bool {
        self.0 & 0x40 != 0
    }
    pub fn runnable_on_sleep(self) -> bool {
        self.0 & 0x80 != 0
    }
    /// 1 = application, 2 = system, 3 = base.
    pub fn memory_type(self) -> u8 {
        (self.0 >> 8 & 0xF) as u8
    }
    pub fn special_memory(self) -> bool {
        self.0 & 0x1000 != 0
    }
    pub fn access_core2(self) -> bool {
        self.0 & 0x2000 != 0
    }
}

/// Everything the kernel descriptors grant, gathered.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelCaps {
    pub descriptors: Vec<KernelCap>,
    /// Allowed SVC numbers as a bit set (bit n of word n / 64).
    pub svcs: [u64; 4],
    pub interrupts: Vec<u8>,
    pub kernel_version: Option<(u8, u8)>,
    pub handle_table_size: Option<u32>,
    pub flags: Option<KernelFlags>,
}

pub fn decode_kernel_caps(words: &[u32]) -> Vec<KernelCap> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let w = words[i];
        i += 1;
        let ones = w.leading_ones();
        let cap = match ones {
            32 => continue, // unused slot
            3 => KernelCap::Interrupts([
                (w & 0x7F) as u8,
                (w >> 7 & 0x7F) as u8,
                (w >> 14 & 0x7F) as u8,
                (w >> 21 & 0x7F) as u8,
            ]),
            4 => KernelCap::SvcMask {
                table: (w >> 24 & 7) as u8,
                mask: w & 0x00FF_FFFF,
            },
            6 => KernelCap::KernelVersion {
                major: (w >> 8) as u8,
                minor: w as u8,
            },
            7 => KernelCap::HandleTableSize(w & 0x7FFFF),
            8 => KernelCap::KernelFlags(KernelFlags(w & 0x7FFFFF)),
            9 => {
                // range: a start descriptor followed by an end descriptor
                // with the same prefix
                let start = w;
                match words.get(i) {
                    Some(&end) if end.leading_ones() == 9 => {
                        i += 1;
                        KernelCap::MapRange {
                            start: (start & 0xFFFFF) << 12,
                            end: (end & 0xFFFFF) << 12,
                            read_only: start >> 20 & 1 != 0,
                            static_mem: end >> 20 & 1 != 0,
                        }
                    }
                    _ => KernelCap::Unknown(start),
                }
            }
            11 => KernelCap::MapPage {
                address: (w & 0xFFFFF) << 12,
            },
            _ => KernelCap::Unknown(w),
        };
        out.push(cap);
    }
    out
}

impl KernelCaps {
    pub fn parse(words: &[u32]) -> KernelCaps {
        let descriptors = decode_kernel_caps(words);
        let mut k = KernelCaps {
            descriptors: descriptors.clone(),
            ..Default::default()
        };
        for d in descriptors {
            match d {
                KernelCap::Interrupts(v) => {
                    for n in v {
                        // all-ones = unused slot
                        if n != 0x7F && !k.interrupts.contains(&n) {
                            k.interrupts.push(n);
                        }
                    }
                }
                KernelCap::SvcMask { table, mask } => {
                    for bit in 0..24 {
                        let n = table as usize * 24 + bit;
                        if mask >> bit & 1 != 0 {
                            k.svcs[n / 64] |= 1 << (n % 64);
                        }
                    }
                }
                KernelCap::KernelVersion { major, minor } => {
                    k.kernel_version = Some((major, minor))
                }
                KernelCap::HandleTableSize(n) => k.handle_table_size = Some(n),
                KernelCap::KernelFlags(f) => k.flags = Some(f),
                _ => {}
            }
        }
        k
    }

    pub fn svc_allowed(&self, n: u8) -> bool {
        self.svcs[n as usize / 64] >> (n % 64) & 1 != 0
    }

    pub fn mappings(&self) -> impl Iterator<Item = &KernelCap> {
        self.descriptors
            .iter()
            .filter(|d| matches!(d, KernelCap::MapRange { .. } | KernelCap::MapPage { .. }))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessControlInfo {
    pub arm11_local: Arm11LocalCaps,
    pub kernel_words: [u32; 28],
    pub kernel: KernelCaps,
    pub arm9_descriptors: [u8; 15],
    pub arm9_version: u8,
}

impl AccessControlInfo {
    pub fn parse(b: &[u8]) -> AccessControlInfo {
        let l = &b[0..0x170];
        let flag0 = l[0xE];
        let storage = &l[0x30..0x50];
        let mut fs = [0u8; 8];
        fs[..7].copy_from_slice(&storage[0x18..0x1F]);
        let mut services = Vec::new();
        for slot in l[0x50..0x160].chunks_exact(8) {
            let name = ascii(slot);
            if !name.is_empty() {
                services.push(name);
            }
        }
        let arm11_local = Arm11LocalCaps {
            program_id: u64le(l, 0),
            core_version: u32le(l, 8),
            n3ds_flags: l[0xC],
            n3ds_system_mode: l[0xD] & 0xF,
            ideal_processor: flag0 & 3,
            affinity_mask: flag0 >> 2 & 3,
            system_mode: flag0 >> 4,
            priority: l[0xF],
            resource_limits: std::array::from_fn(|i| u16le(l, 0x10 + i * 2)),
            storage: StorageInfo {
                extdata_id: u64le(storage, 0),
                system_savedata_ids: [u32le(storage, 8), u32le(storage, 0xC)],
                accessible_unique_ids: u64le(storage, 0x10),
                fs_access: u64::from_le_bytes(fs),
                other_attributes: storage[0x1F],
            },
            services,
            resource_limit_category: l[0x16F],
        };
        let kernel_words: [u32; 28] = std::array::from_fn(|i| u32le(b, 0x170 + i * 4));
        AccessControlInfo {
            arm11_local,
            kernel: KernelCaps::parse(&kernel_words),
            kernel_words,
            arm9_descriptors: b[0x1F0..0x1FF].try_into().unwrap(),
            arm9_version: b[0x1FF],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExHeader {
    pub sci: SystemControlInfo,
    pub aci: AccessControlInfo,
    /// The limits copy from the signed access descriptor.
    pub aci_limits: AccessControlInfo,
}

impl ExHeader {
    pub fn parse(b: &[u8]) -> Result<ExHeader, String> {
        if b.len() < EXHEADER_SIZE {
            return Err("ExHeader too short".into());
        }
        let deps = (0..48)
            .map(|i| u64le(b, 0x40 + i * 8))
            .filter(|&d| d != 0)
            .collect();
        let sci = SystemControlInfo {
            title: ascii(&b[0..8]),
            flags: b[0xD],
            remaster_version: u16le(b, 0xE),
            text: CodeSetInfo::parse(&b[0x10..0x1C]),
            stack_size: u32le(b, 0x1C),
            ro: CodeSetInfo::parse(&b[0x20..0x2C]),
            data: CodeSetInfo::parse(&b[0x30..0x3C]),
            bss_size: u32le(b, 0x3C),
            dependencies: deps,
            save_data_size: u64le(b, 0x1C0),
            jump_id: u64le(b, 0x1C8),
        };
        Ok(ExHeader {
            sci,
            aci: AccessControlInfo::parse(&b[0x200..0x400]),
            aci_limits: AccessControlInfo::parse(&b[0x600..0x800]),
        })
    }

    pub fn program_id(&self) -> u64 {
        self.aci.arm11_local.program_id
    }
    pub fn services(&self) -> &[String] {
        &self.aci.arm11_local.services
    }
}

#[cfg(test)]
pub(crate) fn build_for_tests(
    text: CodeSetInfo,
    ro: CodeSetInfo,
    data: CodeSetInfo,
    bss: u32,
    compressed: bool,
) -> Vec<u8> {
    let mut b = vec![0u8; EXHEADER_SIZE];
    b[0..8].copy_from_slice(b"TestApp\0");
    b[0xD] = compressed as u8;
    let put = |b: &mut Vec<u8>, at: usize, c: CodeSetInfo| {
        b[at..at + 4].copy_from_slice(&c.address.to_le_bytes());
        b[at + 4..at + 8].copy_from_slice(&c.pages.to_le_bytes());
        b[at + 8..at + 12].copy_from_slice(&c.size.to_le_bytes());
    };
    put(&mut b, 0x10, text);
    b[0x1C..0x20].copy_from_slice(&0x4000u32.to_le_bytes());
    put(&mut b, 0x20, ro);
    put(&mut b, 0x30, data);
    b[0x3C..0x40].copy_from_slice(&bss.to_le_bytes());
    b[0x40..0x48].copy_from_slice(&0x0004_0130_0000_2F02u64.to_le_bytes());
    b[0x48..0x50].copy_from_slice(&0x0004_0130_0000_1702u64.to_le_bytes());
    b[0x1C0..0x1C8].copy_from_slice(&0x80000u64.to_le_bytes());
    let aci = 0x200;
    b[aci..aci + 8].copy_from_slice(&0x0004_0000_0003_3500u64.to_le_bytes());
    b[aci + 8..aci + 12].copy_from_slice(&2u32.to_le_bytes());
    b[aci + 0xE] = 0b0000_0100; // affinity 1, ideal 0, mode 0
    b[aci + 0xF] = 0x30;
    b[aci + 0x10..aci + 0x12].copy_from_slice(&25u16.to_le_bytes());
    for (k, s) in ["fs:USER", "gsp::Gpu", "hid:USER", "APT:U"]
        .iter()
        .enumerate()
    {
        b[aci + 0x50 + k * 8..aci + 0x50 + k * 8 + s.len()].copy_from_slice(s.as_bytes());
    }
    b[aci + 0x30 + 0x1F] = 0; // uses RomFS
    let kw: [u32; 6] = [
        0xF0FF_FFFF & 0xF000_0000 | 0x0000_0001 | 0x0000_0004, // svc table 0: SVC 0 and 2
        0xF100_0000 | 1 << 5,                                  // svc table 1: SVC 29
        0xFE00_0000 | 0x200,                                   // handle table 512
        0xFF00_0000 | 0x100 | 0x20,                            // flags: memory type 1, main args
        0xFC00_0000 | 0x0229,                                  // kernel 2.41
        0xFFE0_0000 | 0x1EC00,                                 // map page 0x1EC00000
    ];
    for k in 0..28 {
        let w = kw.get(k).copied().unwrap_or(0xFFFF_FFFF);
        b[aci + 0x170 + k * 4..aci + 0x174 + k * 4].copy_from_slice(&w.to_le_bytes());
    }
    let (lo, hi) = b.split_at_mut(0x600);
    hi[..0x200].copy_from_slice(&lo[0x200..0x400]);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_offsets() {
        let text = CodeSetInfo {
            address: 0x0010_0000,
            pages: 0x10,
            size: 0xF123,
        };
        let ro = CodeSetInfo {
            address: 0x0011_0000,
            pages: 2,
            size: 0x1100,
        };
        let data = CodeSetInfo {
            address: 0x0011_2000,
            pages: 1,
            size: 0x0800,
        };
        let raw = build_for_tests(text, ro, data, 0x3000, true);
        let e = ExHeader::parse(&raw).unwrap();
        assert_eq!(e.sci.title, "TestApp");
        assert!(e.sci.code_compressed());
        assert_eq!(e.sci.text, text);
        assert_eq!(e.sci.ro, ro);
        assert_eq!(e.sci.data, data);
        assert_eq!(e.sci.stack_size, 0x4000);
        assert_eq!(e.sci.bss_size, 0x3000);
        assert_eq!(
            e.sci.dependencies,
            vec![0x0004_0130_0000_2F02, 0x0004_0130_0000_1702]
        );
        assert_eq!(e.sci.save_data_size, 0x80000);
        let l = &e.aci.arm11_local;
        assert_eq!(l.program_id, 0x0004_0000_0003_3500);
        assert_eq!(e.program_id(), 0x0004_0000_0003_3500);
        assert_eq!(l.core_version, 2);
        assert_eq!(
            (l.ideal_processor, l.affinity_mask, l.system_mode),
            (0, 1, 0)
        );
        assert_eq!(l.priority, 0x30);
        assert_eq!(l.resource_limits[0], 25);
        assert_eq!(e.services(), &["fs:USER", "gsp::Gpu", "hid:USER", "APT:U"]);
        assert!(!l.storage.no_romfs());
        assert_eq!(e.aci_limits, e.aci);
    }

    #[test]
    fn kernel_descriptors() {
        let raw = build_for_tests(
            CodeSetInfo::default(),
            CodeSetInfo::default(),
            CodeSetInfo::default(),
            0,
            false,
        );
        let k = &ExHeader::parse(&raw).unwrap().aci.kernel;
        assert!(k.svc_allowed(0));
        assert!(!k.svc_allowed(1));
        assert!(k.svc_allowed(2));
        assert!(k.svc_allowed(29));
        assert!(!k.svc_allowed(28));
        assert_eq!(k.handle_table_size, Some(0x200));
        let f = k.flags.unwrap();
        assert_eq!(f.memory_type(), 1);
        assert!(f.allow_main_args());
        assert!(!f.allow_debug());
        assert_eq!(k.kernel_version, Some((2, 0x29)));
        let maps: Vec<_> = k.mappings().cloned().collect();
        assert_eq!(
            maps,
            vec![KernelCap::MapPage {
                address: 0x1EC0_0000
            }]
        );
    }

    #[test]
    fn range_and_interrupt_descriptors() {
        let words = [
            0xE000_0000 | 0x7F << 21 | 0x7F << 14 | 0x28 << 7 | 0x0F, // interrupts 15 and 40
            0xFF80_0000 | 0x1F000,                                    // start, writable
            0xFF80_0000 | 1 << 20 | 0x1F600,                          // end, static
            0xFFFF_FFFF,
            0x1234_5678,
        ];
        let d = decode_kernel_caps(&words);
        assert_eq!(d.len(), 3);
        assert_eq!(
            d[1],
            KernelCap::MapRange {
                start: 0x1F00_0000,
                end: 0x1F60_0000,
                read_only: false,
                static_mem: true
            }
        );
        assert_eq!(d[2], KernelCap::Unknown(0x1234_5678));
        let k = KernelCaps::parse(&words);
        assert_eq!(k.interrupts, vec![0x0F, 0x28]);
    }
}
