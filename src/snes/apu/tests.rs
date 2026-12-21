use super::dsp::{Phase, brr_decode};
use super::*;

/// Drives the APU from the S-CPU side with a running master clock.
struct Host {
    apu: Apu,
    master: u64,
}

impl Host {
    fn new() -> Self {
        Self {
            apu: Apu::new(),
            master: 0,
        }
    }

    fn run(&mut self, master: u64) {
        self.master += master;
        self.apu.catch_up(self.master);
    }

    fn read(&mut self, port: u8) -> u8 {
        self.apu.catch_up(self.master);
        self.apu.cpu_read(port)
    }

    fn write(&mut self, port: u8, v: u8) {
        self.run(8);
        self.apu.cpu_write(port, v);
    }

    fn wait(&mut self, port: u8, v: u8) {
        for _ in 0..2_000_000 {
            if self.read(port) == v {
                return;
            }
            self.run(6);
        }
        panic!(
            "port {port} never became {v:02X}\n{}",
            self.apu.debug_report()
        );
    }

    /// The documented upload sequence, as a game's loader runs it.
    fn upload(&mut self, blocks: &[(u16, &[u8])], entry: u16) {
        self.wait(0, 0xAA);
        self.wait(1, 0xBB);
        let mut kick = 0xCCu8;
        for &(addr, data) in blocks {
            self.write(2, addr as u8);
            self.write(3, (addr >> 8) as u8);
            self.write(1, 1);
            self.write(0, kick);
            self.wait(0, kick);
            for (i, &b) in data.iter().enumerate() {
                self.write(1, b);
                self.write(0, i as u8);
                self.wait(0, i as u8);
            }
            kick = ((data.len() + 2) as u8) | 1;
        }
        self.write(2, entry as u8);
        self.write(3, (entry >> 8) as u8);
        self.write(1, 0);
        self.write(0, kick);
        self.wait(0, kick);
    }
}

#[test]
fn boot_program_layout() {
    assert_eq!(ipl::BOOT.len(), 64);
    assert_eq!(&ipl::BOOT[62..], &[0xC0, 0xFF]);
}

#[test]
fn ipl_upload_runs_program() {
    let mut h = Host::new();
    let mut code = vec![0x00; 16]; // NOPs: keep the entry ack visible
    code.extend_from_slice(&[
        0x8F, 0xA5, 0xF5, // mov $F5,#$A5
        0xE5, 0x00, 0x04, // mov a,$0400
        0xC4, 0xF6, //       mov $F6,a
        0xE5, 0x2B, 0x05, // mov a,$052B
        0xC4, 0xF7, //       mov $F7,a
        0x8F, 0x5A, 0xF4, // mov $F4,#$5A
        0x2F, 0xFE, //       bra *
    ]);
    let data: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    h.upload(&[(0x0300, &code), (0x0400, &data)], 0x0300);
    h.wait(0, 0x5A);
    assert_eq!(h.read(1), 0xA5);
    assert_eq!(h.read(2), data[0]);
    assert_eq!(h.read(3), data[299]);
    assert_eq!(&h.apu.board.ram[0x400..0x400 + 300], &data[..]);
    // Boot program side effects software relies on.
    assert_eq!(&h.apu.board.ram[0..2], &[0x00, 0x03]);
    assert!(h.apu.board.ram[2..0xF0].iter().all(|&b| b == 0));
}

#[test]
fn ipl_ready_signature_after_reset() {
    let mut h = Host::new();
    h.wait(0, 0xAA);
    assert_eq!(h.read(1), 0xBB);
    // Restart after a session: reset line brings the handshake back.
    h.apu.cpu_write(0, 0x12);
    h.apu.reset();
    h.wait(1, 0xBB);
    assert_eq!(h.read(0), 0xAA);
}

#[test]
fn port_latches_are_separate() {
    let mut a = Apu::new();
    a.cpu_write(1, 0x77);
    a.cpu_write(2, 0x99);
    assert_eq!(a.board.read(0xF5), 0x77);
    a.board.write(0xF5, 0x31);
    assert_eq!(a.cpu_read(1), 0x31);
    assert_eq!(a.board.read(0xF5), 0x77);
    // CONTROL bit 4 clears the input latches of ports 0/1 only.
    a.board.write(0xF1, 0x10);
    assert_eq!(a.board.read(0xF5), 0x00);
    assert_eq!(a.board.read(0xF6), 0x99);
    a.board.write(0xF1, 0x20);
    assert_eq!(a.board.read(0xF6), 0x00);
    assert_eq!(a.cpu_read(1), 0x31);
}

#[test]
fn timers_count_and_clear_on_read() {
    let mut a = Apu::new();
    let b = &mut a.board;
    b.write(0xFA, 4); // timer 0: 8 kHz / 4
    b.write(0xFC, 0); // timer 2: 64 kHz / 256
    b.write(0xF1, 0x01);
    for _ in 0..128 * 4 * 3 {
        b.idle();
    }
    assert_eq!(b.read(0xFD), 3);
    assert_eq!(b.read(0xFD), 0);
    for _ in 0..128 * 4 * 20 {
        b.idle();
    }
    assert_eq!(b.read(0xFD), 20 & 15, "4-bit output wraps");
    // Enabling timer 2 leaves the running timer 0 alone.
    b.write(0xF1, 0x05);
    for _ in 0..16 * 256 * 2 {
        b.idle();
    }
    assert_eq!(b.read(0xFF), 2);
    assert_eq!(b.read(0xFD), 16 & 15);
    assert_eq!(b.read(0xFE), 0, "timer 1 never enabled");
    // TEST bit 3 clear stops the timers.
    b.write(0xF0, 0x02);
    for _ in 0..128 * 4 * 4 {
        b.idle();
    }
    assert_eq!(b.read(0xFD), 0);
}

#[test]
fn boot_rom_overlay_and_ram_underneath() {
    let mut a = Apu::new();
    assert_eq!(a.board.read(0xFFFE), 0xC0);
    a.board.write(0xFFFE, 0x12);
    assert_eq!(a.board.read(0xFFFE), 0xC0);
    a.board.write(0xF1, 0x00);
    assert_eq!(a.board.read(0xFFFE), 0x12);
}

#[test]
fn master_clock_conversion_does_not_drift() {
    let mut a = Apu::new();
    let mut m = 0u64;
    // Many small odd steps adding up to one second.
    let total = NTSC_MASTER_HZ as u64;
    while m < total {
        m = (m + 1363).min(total);
        a.catch_up(m);
    }
    let ran = a.board.cycles;
    assert!((1_024_000..1_024_012).contains(&ran), "{ran}");
    let s = a.take_samples();
    assert!((63_990..64_010).contains(&s.len()), "{}", s.len());
}

#[test]
fn brr_decoding() {
    // Shift 12, filter 0.
    assert_eq!(brr_decode(7, 0xC0, 0, 0), 0x3800);
    assert_eq!(brr_decode(8, 0xC0, 0, 0), -0x4000);
    // Shift 0 drops the low bit.
    assert_eq!(brr_decode(1, 0x00, 0, 0), 0);
    assert_eq!(brr_decode(0xF, 0x00, 0, 0), -1);
    // Reserved shifts act like shift 12 of nibble >> 3.
    assert_eq!(brr_decode(7, 0xD0, 0, 0), 0);
    assert_eq!(brr_decode(0xF, 0xF0, 0, 0), -2048);
    // Filters on old/older.
    assert_eq!(brr_decode(0, 0x04, 1000, 0), 1000 - 63);
    assert_eq!(brr_decode(0, 0x08, 1000, 500), 2000 - 94 - 500 + 31);
    assert_eq!(brr_decode(0, 0x0C, 1000, 500), 2000 - 204 - 500 + 93);
    // Past 15 bits the value wraps (sign lost).
    assert_eq!(brr_decode(7, 0xC4, 0x3000, 0), -0x1B00);
    // 16-bit clamp happens before the wrap.
    assert_eq!(brr_decode(7, 0xC8, 0x3FFF, -0x4000), -1);
}

/// DSP + RAM with one looping BRR square wave at $0300 (DIR = $02).
fn voice_rig() -> (Dsp, Vec<u8>) {
    let mut ram = vec![0u8; 0x10000];
    ram[0x200..0x204].copy_from_slice(&[0x00, 0x03, 0x00, 0x03]);
    ram[0x300] = 0xB3; // shift 11, filter 0, end + loop
    ram[0x301..0x305].fill(0x77);
    ram[0x305..0x309].fill(0x99);
    let mut d = Dsp::new();
    d.write(0x6C, 0x20); // FLG: run, unmuted, echo writes off
    d.write(0x5D, 0x02);
    d.write(0x0C, 0x7F);
    d.write(0x1C, 0x7F);
    d.write(0x00, 0x7F);
    d.write(0x01, 0x7F);
    d.write(0x02, 0x00);
    d.write(0x03, 0x10);
    (d, ram)
}

fn key_on(d: &mut Dsp, ram: &mut [u8], bits: u8) {
    d.write(0x4C, bits);
    d.sample(ram);
    d.sample(ram);
    d.write(0x4C, 0);
}

#[test]
fn adsr_fast_attack_and_kon_delay() {
    let (mut d, mut ram) = voice_rig();
    d.write(0x05, 0x8F); // ADSR on, AR = 15
    d.write(0x06, 0xE0); // SL = 7, SR = 0
    key_on(&mut d, &mut ram, 1);
    let mut levels = Vec::new();
    for _ in 0..8 {
        levels.push(d.voices[0].env);
        d.sample(&mut ram);
    }
    // Key-on delay of 5 samples, then +1024 per sample to the clamp.
    let first = levels.iter().position(|&e| e > 0).unwrap();
    assert!((3..=5).contains(&first), "{levels:?}");
    assert_eq!(levels[first], 1024);
    assert_eq!(levels[first + 1], 0x7FF);
    assert_eq!(d.read(0x08), 0x7F);
    // SL = 7: one decay step lands in sustain; SR = 0 holds the level.
    for _ in 0..100 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].phase, Phase::Sustain);
    let held = d.voices[0].env;
    assert!(held >= 0x700, "{held:X}");
    for _ in 0..3000 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].env, held);
}

#[test]
fn interpolation_kernel_preserves_all_phases() {
    let weights = super::dsp::GAUSS;
    // Fingerprint of the original quantised response, in increasing tap order.
    let fingerprint = weights
        .iter()
        .fold(0u64, |h, &w| h.wrapping_mul(31).wrapping_add(w as u64));
    assert_eq!(fingerprint, 0xda33_bc10_db64_cdf0);
    for i in 0..256 {
        let gain = weights[i] + weights[255 - i] + weights[256 + i] + weights[511 - i];
        assert!((2047..=2049).contains(&gain));
    }
}

#[test]
fn adsr_attack_rate_period() {
    let (mut d, mut ram) = voice_rig();
    d.write(0x05, 0x8A); // AR = 10 -> rate 21 -> every 20 samples, +32
    d.write(0x06, 0xE0);
    key_on(&mut d, &mut ram, 1);
    let mut n = 0;
    while d.voices[0].phase == Phase::Attack {
        d.sample(&mut ram);
        n += 1;
        assert!(n < 5000);
    }
    // 0x7E0 / 32 = 63 steps.
    assert!((62 * 20..=64 * 20 + 6).contains(&n), "{n}");
}

#[test]
fn decay_to_sustain_level_then_release() {
    let (mut d, mut ram) = voice_rig();
    d.write(0x05, 0xFF); // AR 15, DR 7 (rate 30)
    d.write(0x06, 0x40); // SL = 2, SR = 0
    key_on(&mut d, &mut ram, 1);
    for _ in 0..2000 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].phase, Phase::Sustain);
    assert_eq!(d.voices[0].env >> 8, 2);
    let held = d.voices[0].env;
    // KOFF: -8 per sample regardless of settings.
    d.write(0x5C, 1);
    d.sample(&mut ram);
    d.sample(&mut ram);
    let e0 = d.voices[0].env;
    assert!(e0 < held);
    d.sample(&mut ram);
    assert_eq!(d.voices[0].env, (e0 - 8).max(0));
    for _ in 0..200 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].env, 0);
}

#[test]
fn gain_modes() {
    let (mut d, mut ram) = voice_rig();
    d.write(0x05, 0x00);
    d.write(0x07, 0x40); // direct: 0x40 * 16
    key_on(&mut d, &mut ram, 1);
    for _ in 0..8 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].env, 0x400);
    assert_eq!(d.read(0x08), 0x40);
    // Linear decrease at rate 31: -32 per sample down to 0.
    d.write(0x07, 0x9F);
    d.sample(&mut ram);
    assert_eq!(d.voices[0].env, 0x400 - 32);
    for _ in 0..40 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].env, 0);
    // Bent increase: +32 below 0x600, +8 above.
    d.write(0x07, 0xFF);
    for _ in 0..48 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].env, 0x600);
    d.sample(&mut ram);
    assert_eq!(d.voices[0].env, 0x608);
}

#[test]
fn voice_output_endx_and_mute() {
    let (mut d, mut ram) = voice_rig();
    d.write(0x05, 0x8F);
    d.write(0x06, 0xE0);
    d.write(0x7C, 0); // ack ENDX
    key_on(&mut d, &mut ram, 1);
    d.out.clear();
    for _ in 0..64 {
        d.sample(&mut ram);
    }
    let peak = d.out.iter().map(|&s| (s as i32).abs()).max().unwrap();
    assert!(peak > 0x2000, "peak {peak}");
    assert_eq!(d.read(0x7C) & 1, 1, "looping block sets ENDX");
    assert_ne!(d.read(0x09), 0);
    // Left and right equal for equal volumes.
    assert!(d.out.chunks(2).all(|p| p[0] == p[1]));
    d.write(0x6C, 0x60);
    d.out.clear();
    d.sample(&mut ram);
    assert_eq!(d.out, vec![0, 0]);
    // Soft reset silences every voice.
    d.write(0x6C, 0xA0);
    d.sample(&mut ram);
    assert_eq!(d.voices[0].env, 0);
}

#[test]
fn end_without_loop_bit_mutes_voice() {
    let (mut d, mut ram) = voice_rig();
    ram[0x300] = 0xB1; // end, no loop
    d.write(0x05, 0x8F);
    d.write(0x06, 0xE0);
    key_on(&mut d, &mut ram, 1);
    for _ in 0..40 {
        d.sample(&mut ram);
    }
    assert_eq!(d.voices[0].phase, Phase::Release);
    assert_eq!(d.voices[0].env, 0);
}

#[test]
fn pitch_modulation_follows_previous_voice() {
    let (mut d, mut ram) = voice_rig();
    for v in 0..2 {
        d.write(v << 4 | 5, 0x00);
        d.write(v << 4 | 7, 0x7F);
        d.write(v << 4 | 2, 0x00);
        d.write(v << 4 | 3, 0x08);
    }
    d.write(0x2D, 0x02);
    key_on(&mut d, &mut ram, 3);
    for _ in 0..10 {
        d.sample(&mut ram);
    }
    // Voice 0 outputs a square of +-; voice 1's counter runs at a
    // different speed than voice 0's.
    let mut differs = false;
    for _ in 0..64 {
        d.sample(&mut ram);
        differs |= d.voices[0].out != d.voices[1].out;
    }
    assert!(differs);
}

#[test]
fn noise_lfsr_period() {
    let mut n: u16 = 0x4000;
    let start = n;
    let mut period = 0;
    loop {
        n = (n >> 1) | ((n ^ n >> 1) & 1) << 14;
        period += 1;
        if n == start {
            break;
        }
    }
    assert_eq!(period, 32767);
}

#[test]
fn echo_buffer_round_trip() {
    let (mut d, mut ram) = voice_rig();
    d.write(0x05, 0x00);
    d.write(0x07, 0x7F);
    d.write(0x6D, 0x80); // ESA = $8000
    d.write(0x7D, 0x01); // 2 KiB = 512 samples
    d.write(0x0F, 0x7F); // FIR0
    d.write(0x4D, 0x01); // EON voice 0
    d.write(0x2C, 0x7F);
    d.write(0x3C, 0x7F);
    d.write(0x0C, 0x00); // dry path off
    d.write(0x1C, 0x00);
    d.write(0x6C, 0x00); // echo writes on
    key_on(&mut d, &mut ram, 1);
    d.out.clear();
    for _ in 0..400 {
        d.sample(&mut ram);
    }
    assert!(d.out.iter().all(|&s| s == 0), "nothing before the delay");
    assert!(ram[0x8000..0x8800].iter().any(|&b| b != 0), "echo written");
    for _ in 0..400 {
        d.sample(&mut ram);
    }
    assert!(d.out.iter().any(|&s| s != 0), "echo comes back");
    // Echo writes disabled: buffer untouched.
    let snap = ram[0x8000..0x8800].to_vec();
    d.write(0x6C, 0x20);
    for _ in 0..600 {
        d.sample(&mut ram);
    }
    assert_eq!(&ram[0x8000..0x8800], &snap[..]);
}

#[test]
fn savestate_round_trip() {
    let mut h = Host::new();
    let code = [
        0x8F, 0x6C, 0xF2, // mov $F2,#$6C
        0x8F, 0x00, 0xF3, // mov $F3,#$00 (FLG run)
        0x8F, 0x07, 0xF1, // timers on
        0x8F, 0x20, 0xFA, // T0 target
        0xE4, 0xFD, //       loop: mov a,$FD
        0xC4, 0xF5, //       mov $F5,a
        0xBC, //             inc a
        0xC4, 0xF4, //       mov $F4,a
        0x2F, 0xF7, //       bra loop
    ];
    h.upload(&[(0x0400, &code)], 0x0400);
    h.run(500_000);
    let mut w = Writer::new();
    h.apu.save(&mut w);
    let mut other = Apu::new();
    other.load(&mut Reader::new(&w.buf)).unwrap();
    let mut h2 = Host {
        apu: other,
        master: h.master,
    };
    h.apu.take_samples();
    h2.apu.take_samples();
    for _ in 0..50 {
        h.run(10_007);
        h2.run(10_007);
        assert_eq!(h.read(0), h2.read(0));
        assert_eq!(h.read(1), h2.read(1));
    }
    assert_eq!(h.apu.take_samples(), h2.apu.take_samples());
    assert_eq!(h.apu.board.ram[..], h2.apu.board.ram[..]);
    assert_eq!(h.apu.cpu.pc, h2.apu.cpu.pc);
    assert_eq!(h.apu.board.cycles, h2.apu.board.cycles);
    assert!(
        Apu::new()
            .load(&mut Reader::new(&w.buf[..w.buf.len() - 3]))
            .is_err()
    );
}

#[test]
fn spc_snapshot_loads() {
    let mut f = vec![0u8; 0x10200];
    f[..33].copy_from_slice(b"SNES-SPC700 Sound File Data v0.30");
    f[0x25..0x2C].copy_from_slice(&[0x00, 0x05, 0x11, 0x22, 0x33, 0x02, 0xEF]);
    // Program at $0500: mov $F4,#$42 ; bra *
    f[0x100 + 0x500..0x100 + 0x505].copy_from_slice(&[0x8F, 0x42, 0xF4, 0x2F, 0xFE]);
    f[0x100 + 0xF1] = 0x01; // timer 0 on, boot ROM off
    f[0x100 + 0xFA] = 0x10;
    f[0x10100 + 0x6C] = 0x20;
    let mut a = Apu::new();
    assert!(a.load_spc(&f[..100]).is_err());
    a.load_spc(&f).unwrap();
    assert_eq!((a.cpu.a, a.cpu.x, a.cpu.y), (0x11, 0x22, 0x33));
    assert!(a.board.timers[0].enabled);
    a.catch_up(2000);
    assert_eq!(a.cpu_read(0), 0x42);
    assert_eq!(a.board.dsp.regs[0x6C], 0x20);
    assert!(a.debug_report().contains("APU pc"));
}
