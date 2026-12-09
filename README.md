# AruanNEX

AES Oxide - Nintendo console emulator cores in Rust: NES / Famicom and
SNES / Super Famicom

A standalone library crate. The host loads a cartridge image, drives
`Nes::run_frame`, pulls the 256x240 framebuffer and 48 kHz stereo
audio, and feeds controller input back in.

Implemented clean-room from public hardware documentation and observed
behavior. No per-game tables: the cartridge board comes from the iNES /
NES 2.0 header.

## Features

- **CPU** (`aruan-6502` crate): cycle-stepped 6502 / 2A03 with every
  bus access on its real cycle (dummy reads and writes, page-cross
  cycles), interrupt polling before the last cycle, the taken-branch
  delay, NMI taking over BRK/IRQ, and all unofficial opcodes.
- **PPU**: dot-stepped, with the real background fetch pipeline and
  sprite fetch pattern (mid-line effects and mapper scanline counters
  land where they do on hardware), sprite-0 hit, sprite overflow with
  its hardware bug, the VBL/NMI race windows, the odd-frame short line,
  PPUDATA buffering, and open-bus decay.
- **APU**: both pulses, triangle, noise and DMC, the frame counter with
  its exact timings, length-counter races, DMC DMA, and the console's
  output filters.
- **Timing**: one master clock for NTSC, PAL and Dendy. OAM and DMC DMA
  steal cycles like the hardware, including the extra controller and
  PPUDATA reads they cause.
- **Colours**: the palette is generated from the composite video
  signal, including the emphasis bits.
- **Cartridges**: iNES and NES 2.0 images, plain or zipped, with
  battery RAM and the board EEPROMs.
- **Boards**:
  - NROM, MMC1, UxROM, CNROM, AxROM and MMC3 with its variants (TxSROM,
    TQROM, MMC6, the Namco 108 family, RAMBO-1).
  - MMC5 with ExRAM, split screen and audio; MMC2 / MMC4.
  - Konami VRC1/2/3/4/6/7 (VRC6 and VRC7 audio), Namco 163 (audio),
    Sunsoft 3/4/FME-7 (5B audio).
  - Bandai FCG / LZ93D50 with EEPROM, Jaleco SS88006, Irem, Taito, and
    many discrete-logic boards and multicarts.
- Savestates (they carry the frame on screen when saved), debug
  reports, and debug views of nametables, pattern tables and sprites.

## SNES

- **CPU** (`aruannex-65816` crate): cycle-stepped 65C816 with every bus
  cycle in place, emulation-mode wrapping quirks, decimal mode, block
  moves interruptible between bytes, WAI/STP. Passes all SingleStepTests
  65816 vectors and the snes-tests cputest suite (1610 tests).
- **System**: one master clock with 6/8/12-clock access regions and
  FastROM, the DRAM refresh stall, DMA and HDMA (direct and indirect, all
  transfer modes), H/V timer IRQ, NMI, auto-joypad, math registers, WRAM
  port, open bus; LoROM, HiROM and ExHiROM with battery RAM.
- **PPU**: modes 0-7 incl. Mode 7 EXTBG, offset-per-tile, hi-res and
  pseudo-hires (512 px), interlace (448/478 lines), overscan, direct
  colour, main/sub screens with colour math, both windows with all logic
  ops, mosaic, all OBJ sizes with the 32-sprite / 34-sliver limits and
  priority rotation, write-twice latches, VRAM address translation and
  read prefetch, PPU1/PPU2 open bus, and catch-up rendering so mid-line
  register writes land at the right pixel.
- **Audio**: SPC700 (`aruannex-spc700` crate, passes all SingleStepTests
  vectors and the snes-tests spctest suite) with timers and its own boot
  program implementing the documented upload protocol; the S-DSP with
  BRR, Gaussian interpolation, ADSR/GAIN, noise, pitch modulation and
  echo with the FIR filter; resampled to 48 kHz.
- Coprocessors: SuperFX, SA-1, S-DD1, SPC7110, DSP-1/2/3/4, ST010/011,
  Cx4, OBC1 and S-RTC. Chips with an internal program ROM need its image:
  the host passes them by file name (`dsp1b.rom`, `dsp2.rom`, `dsp3.rom`,
  `dsp4.rom`, `st010.rom`, `st011.rom`, `cx4.rom`) through
  `Snes::load_with_firmware`, or the cartridge image carries it appended.
  No firmware is included. DSP-1 games also run without it.

## Usage

```rust
use aruannex::nes::{button, Inputs, Nes};

let mut nes = Nes::load("game.nes".as_ref())?;
nes.set_inputs(Inputs { p1: button::START, p2: 0 });
nes.run_frame();
let picture = nes.framebuffer();   // 256x240, 0x00RRGGBB
let audio = nes.take_audio();      // interleaved stereo i16, 48 kHz
let state = nes.save_state();      // nes.load_state(&state)

let mut snes = aruannex::snes::Snes::load("game.sfc".as_ref())?;
snes.run_frame();
let (pixels, width, height) = snes.framebuffer(); // 256/512 x 224/239 (x2 interlaced)
```

`raw_frame()` gives palette indices with the emphasis bits, for hosts
that apply their own NTSC filter. `nvram()` / `set_nvram()` carry
battery saves. `refresh_rate()` gives the region's frame rate.

## Building

```sh
cargo build --release
cargo test --release
cargo run --release --example testrom -- <test.nes>...
cargo run --release --example shot -- <game.nes> 600 out.png start@300
```

The test-ROM suites run when the public nes-test-roms collection is
present (`NES_TEST_ROMS`, or `%LOCALAPPDATA%/AruanNEX/testdata`), and
are skipped otherwise. nestest matches its reference log
instruction-for-instruction, including CPU cycles and PPU position.
Passing suites:
- **CPU:** instr_test, instr_timing, instr_misc, cpu_interrupts_v2,
  cpu_dummy_reads/writes, cpu_exec_space.
- **PPU:** ppu_vbl_nmi, ppu_open_bus, ppu_read_buffer, oam_read,
  oam_stress, sprite_hit_tests.
- **APU and DMA:** apu_test, the dmc_dma_during_read tests.
- **Mappers:** mmc3_test_2 (MMC3B).

Known gaps:
- One sprite-overflow timing case and one APU reset case
  (`4017_written`) still fail.
- VRC7 FM synthesis is approximate.
- FDS and a handful of rare boards are not emulated yet.

## License

MIT. No ROMs are included.
