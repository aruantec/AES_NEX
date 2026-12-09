//! The test-ROM suites that report through 0x6000 — every one listed
//! here passes; a failure is a regression.

mod common;

const PASSING: &[&str] = &[
    "instr_test-v5/rom_singles/01-basics.nes",
    "instr_test-v5/rom_singles/02-implied.nes",
    "instr_test-v5/rom_singles/03-immediate.nes",
    "instr_test-v5/rom_singles/04-zero_page.nes",
    "instr_test-v5/rom_singles/05-zp_xy.nes",
    "instr_test-v5/rom_singles/06-absolute.nes",
    "instr_test-v5/rom_singles/07-abs_xy.nes",
    "instr_test-v5/rom_singles/08-ind_x.nes",
    "instr_test-v5/rom_singles/09-ind_y.nes",
    "instr_test-v5/rom_singles/10-branches.nes",
    "instr_test-v5/rom_singles/11-stack.nes",
    "instr_test-v5/rom_singles/12-jmp_jsr.nes",
    "instr_test-v5/rom_singles/13-rts.nes",
    "instr_test-v5/rom_singles/14-rti.nes",
    "instr_test-v5/rom_singles/15-brk.nes",
    "instr_test-v5/rom_singles/16-special.nes",
    "instr_misc/rom_singles/01-abs_x_wrap.nes",
    "instr_misc/rom_singles/02-branch_wrap.nes",
    "instr_misc/rom_singles/03-dummy_reads.nes",
    "instr_misc/rom_singles/04-dummy_reads_apu.nes",
    "instr_timing/rom_singles/1-instr_timing.nes",
    "instr_timing/rom_singles/2-branch_timing.nes",
    "cpu_dummy_writes/cpu_dummy_writes_oam.nes",
    "cpu_dummy_writes/cpu_dummy_writes_ppumem.nes",
    "cpu_exec_space/test_cpu_exec_space_apu.nes",
    "cpu_exec_space/test_cpu_exec_space_ppuio.nes",
    "cpu_interrupts_v2/rom_singles/1-cli_latency.nes",
    "cpu_interrupts_v2/rom_singles/2-nmi_and_brk.nes",
    "cpu_interrupts_v2/rom_singles/3-nmi_and_irq.nes",
    "cpu_interrupts_v2/rom_singles/4-irq_and_dma.nes",
    "cpu_interrupts_v2/rom_singles/5-branch_delays_irq.nes",
    "cpu_reset/ram_after_reset.nes",
    "cpu_reset/registers.nes",
    "ppu_vbl_nmi/rom_singles/01-vbl_basics.nes",
    "ppu_vbl_nmi/rom_singles/02-vbl_set_time.nes",
    "ppu_vbl_nmi/rom_singles/03-vbl_clear_time.nes",
    "ppu_vbl_nmi/rom_singles/04-nmi_control.nes",
    "ppu_vbl_nmi/rom_singles/05-nmi_timing.nes",
    "ppu_vbl_nmi/rom_singles/06-suppression.nes",
    "ppu_vbl_nmi/rom_singles/07-nmi_on_timing.nes",
    "ppu_vbl_nmi/rom_singles/08-nmi_off_timing.nes",
    "ppu_vbl_nmi/rom_singles/09-even_odd_frames.nes",
    "ppu_vbl_nmi/rom_singles/10-even_odd_timing.nes",
    "ppu_open_bus/ppu_open_bus.nes",
    "ppu_read_buffer/test_ppu_read_buffer.nes",
    "oam_read/oam_read.nes",
    "oam_stress/oam_stress.nes",
    "apu_test/rom_singles/1-len_ctr.nes",
    "apu_test/rom_singles/2-len_table.nes",
    "apu_test/rom_singles/3-irq_flag.nes",
    "apu_test/rom_singles/4-jitter.nes",
    "apu_test/rom_singles/5-len_timing.nes",
    "apu_test/rom_singles/6-irq_flag_timing.nes",
    "apu_test/rom_singles/7-dmc_basics.nes",
    "apu_test/rom_singles/8-dmc_rates.nes",
    "apu_reset/4015_cleared.nes",
    "apu_reset/4017_timing.nes",
    "apu_reset/irq_flag_cleared.nes",
    "apu_reset/len_ctrs_enabled.nes",
    "apu_reset/works_immediately.nes",
    "mmc3_test_2/rom_singles/1-clocking.nes",
    "mmc3_test_2/rom_singles/2-details.nes",
    "mmc3_test_2/rom_singles/3-A12_clocking.nes",
    "mmc3_test_2/rom_singles/4-scanline_timing.nes",
    "mmc3_test_2/rom_singles/5-MMC3.nes",
];

#[test]
fn test_roms_pass() {
    let Some(dir) = common::roms() else {
        eprintln!("skipped: test ROMs not found");
        return;
    };
    let failed: Vec<String> = std::thread::scope(|s| {
        let jobs: Vec<_> = PASSING
            .chunks(PASSING.len().div_ceil(8))
            .map(|chunk| {
                let dir = &dir;
                s.spawn(move || {
                    chunk
                        .iter()
                        .filter_map(|rom| match common::run_6000(&dir.join(rom), 3000) {
                            (Some(0), _) => None,
                            (st, text) => Some(format!("{rom}: {st:?} {}", text.trim())),
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    assert!(failed.is_empty(), "failing test ROMs:\n{}", failed.join("\n"));
}
