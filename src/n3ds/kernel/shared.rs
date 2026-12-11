//! Configuration memory (0x1FF80000) and the shared page (0x1FF81000),
//! per 3dbrew "Configuration Memory".

use super::state::Kernel;

/// Reported kernel / FIRM version: 2.55-0 (an 11.x system).
pub const KERNEL_MAJOR: u8 = 2;
pub const KERNEL_MINOR: u8 = 55;
pub const KERNEL_REVISION: u8 = 0;

/// Milliseconds between 1900-01-01 and 1970-01-01.
const EPOCH_1900_MS: u64 = 2_208_988_800_000;

pub fn write_config_memory(k: &mut Kernel) {
    let pa = k.config_pa;
    let m = &mut k.mem.phys;
    m.write8(pa, 0);
    m.write8(pa + 1, KERNEL_REVISION);
    m.write8(pa + 2, KERNEL_MINOR);
    m.write8(pa + 3, KERNEL_MAJOR);
    m.write32(pa + 0x04, 0); // UPDATEFLAG
    m.write32(pa + 0x08, 0x0000_8002); // NSTID
    m.write32(pa + 0x0C, 0x0004_0130);
    m.write32(pa + 0x10, 2); // SYSCOREVER
    m.write8(pa + 0x14, 1); // ENVINFO: retail
    m.write8(pa + 0x15, 0); // UNITINFO: product
    m.write8(pa + 0x16, 0); // PREV_FIRM: cold boot
    m.write32(pa + 0x18, 0x0000_F297); // KERNEL_CTRSDKVERSION
    m.write32(pa + 0x30, k.app_mem_type);
    let app = k.app_heap.size();
    let base = k.sys_heap.size();
    let total = k.mem.phys.fcram.len() as u32;
    let m = &mut k.mem.phys;
    m.write32(pa + 0x40, app);
    m.write32(pa + 0x44, total - app - base);
    m.write32(pa + 0x48, base);
    m.write8(pa + 0x60, 0);
    m.write8(pa + 0x61, KERNEL_REVISION);
    m.write8(pa + 0x62, KERNEL_MINOR);
    m.write8(pa + 0x63, KERNEL_MAJOR);
    m.write32(pa + 0x64, 2);
    m.write32(pa + 0x68, 0x0000_F297);
}

/// Wall clock in milliseconds since 1900 at emulated tick `tick`, from the
/// host clock captured at boot.
pub fn clock_ms(boot_unix_ms: u64, tick: u64) -> u64 {
    boot_unix_ms + EPOCH_1900_MS + tick / (super::TICKS_PER_SEC / 1000)
}

/// Refresh the shared page (date/time, hardware state).
pub fn update_shared_page(k: &mut Kernel) {
    let pa = k.shared_page_pa;
    let tick = k.time;
    let ms = clock_ms(k.boot_unix_ms, tick);
    let m = &mut k.mem.phys;
    // Alternate the two date/time slots like the system does, so a
    // reader never sees a half-written entry.
    let sel = m.read32(pa) & 1;
    let next = sel ^ 1;
    let slot = pa + 0x20 + next * 0x20;
    m.write32(slot, ms as u32);
    m.write32(slot + 4, (ms >> 32) as u32);
    m.write32(slot + 8, tick as u32);
    m.write32(slot + 12, (tick >> 32) as u32);
    m.write32(slot + 16, 0x0FFB_0FF0);
    m.write32(slot + 20, 0);
    m.write32(slot + 24, 0);
    m.write32(slot + 28, 0);
    m.write32(pa, next);
    m.write8(pa + 0x04, 1); // RUNNING_HW: product
    m.write8(pa + 0x05, 0); // MCU_HW_INFO
    for (i, b) in [0x40u8, 0xF4, 0x07, 0x12, 0x34, 0x56].iter().enumerate() {
        m.write8(pa + 0x60 + i as u32, *b); // WIFI_MACADDR
    }
    m.write8(pa + 0x66, 0); // WIFI_LINKLEVEL
    m.write8(pa + 0x67, 7); // NETWORK_STATE: disabled
    m.write32(pa + 0x80, 0); // 3D slider 0.0f
    m.write8(pa + 0x84, 0);
    m.write8(pa + 0x85, 1 | (5 << 2)); // adapter connected, full battery
    m.write8(pa + 0x86, 1);
    m.write32(pa + 0xA0, 0x0000_8F02); // MENUTID
    m.write32(pa + 0xA4, 0x0004_0030);
    m.write32(pa + 0xA8, 0x0000_8F02);
    m.write32(pa + 0xAC, 0x0004_0030);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::state::{CONFIG_VA, SHARED_PAGE_VA};

    #[test]
    fn config_memory_and_shared_page_layout() {
        let mut k = Kernel::new(false, 0);
        assert_eq!(k.mem.read8(CONFIG_VA + 3), Some(KERNEL_MAJOR));
        assert_eq!(
            k.mem.read32(CONFIG_VA + 0x40),
            Some(0x0400_0000),
            "64 MiB app region"
        );
        let total = k.mem.read32(CONFIG_VA + 0x40).unwrap()
            + k.mem.read32(CONFIG_VA + 0x44).unwrap()
            + k.mem.read32(CONFIG_VA + 0x48).unwrap();
        assert_eq!(total, 0x0800_0000);
        k.boot_unix_ms = 1_000;
        k.time = 268_111_856; // one second
        update_shared_page(&mut k);
        let sel = k.mem.read32(SHARED_PAGE_VA).unwrap() & 1;
        let slot = SHARED_PAGE_VA + 0x20 + sel * 0x20;
        let ms =
            k.mem.read32(slot).unwrap() as u64 | (k.mem.read32(slot + 4).unwrap() as u64) << 32;
        assert_eq!(ms, EPOCH_1900_MS + 1_000 + 1_000);
        assert_eq!(k.mem.read32(slot + 8), Some(268_111_856));
        assert!(
            k.mem.fastmem().write_page(SHARED_PAGE_VA) == 0,
            "read-only for the app"
        );
    }
}
