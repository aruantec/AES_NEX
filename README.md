# AruanNEX

AES Oxide - Nintendo console emulator cores in Rust: NES / Famicom,
SNES / Super Famicom, Nintendo 64, Game Boy Advance and Nintendo 3DS

A standalone library crate. The host loads a game image, drives
`run_frame`, pulls the picture and stereo audio, and feeds controller
input back in.

Implemented clean-room from public hardware documentation and observed
behavior. No per-game tables: the NES cartridge board comes from the
iNES / NES 2.0 header, the other systems' settings from the game image
itself.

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

## Nintendo 64

- **System**: VR4300 (`aruannex-vr4300` crate) at 93.75 MHz with the
  RSP and RDP; MI, VI, AI, PI, SI and RI with DMA timing and
  interrupts; 8 MiB RDRAM (Expansion Pak) initialised by the game's own
  boot code. The PIF boot ROM is never needed: its documented work is
  done in its place.
- **Cartridges**: .z64 / .v64 / .n64, plain or zipped; CIC chip from the
  boot code; NTSC / PAL / MPAL from the region code.
- **Video**: frame buffers in 16 and 32 bit, scaled and resampled to
  640x480 (640x576 PAL), with the VI's anti-alias, divot, de-dither and
  gamma filters and interlaced output.
- **Audio**: AI double buffering, resampled to 48 kHz stereo.
- **Controllers and saves**: four controllers, each with a Controller
  Pak, a Rumble Pak or nothing (`set_accessory`, switchable while the
  game runs: the game sees the pak being swapped). The Rumble Pak's
  motor comes back as the share of the last frame it ran
  (`rumble_duty`), so short pulses still reach the host. EEPROM 4/16
  Kbit, SRAM, FlashRAM. `import_save` loads raw save files (`.eeprom`,
  `.ram`/`.sra`, `.fla`, `.pak`/`.mpk`).
- **Upscaling**: `set_upscale(1..=4)` draws a sharper copy of every
  frame for the screen while the game's own frame buffers stay
  bit-exact at native resolution, so effects that read them back keep
  working. The copy is drawn by the software renderer or, with the
  `host-gpu` feature, on the GPU (`set_renderer(Renderer::Gpu)`,
  wgpu): its cost then barely grows with the scale. Without a usable
  GPU it stays on the software renderer.
- Savestates carry the frame on screen and the plugged-in accessories;
  soft reset goes through the pre-NMI warning like the console's button.

## Game Boy Advance

- **System**: ARM7TDMI (`aruannex-arm7` crate, ARM and Thumb) at
  16.78 MHz with the memory map's wait states and the Game Pak prefetch
  buffer, four DMA channels (sound FIFO and video capture modes), four
  timers with cascade, interrupts and the keypad.
- **No BIOS dump needed**: the BIOS area holds our own short program
  (exception vectors and the IRQ dispatcher) and the BIOS functions
  (arithmetic, memory copy, decompression, affine set-up, halt / wait)
  are implemented from their documentation.
- **Video**: all six display modes — tiled, affine and bitmap
  backgrounds, regular and affine sprites, windows, mosaic, alpha
  blending and brightness effects; 240x160.
- **Audio**: the four tone / wave / noise channels and the two
  direct-sound FIFOs, mixed at the console's PWM rate and resampled
  to 48 kHz stereo.
- **Cartridges**: .gba plain or zipped; backup memory detected from the
  game — SRAM, Flash 64 / 128 KiB, EEPROM 512 B / 8 KiB — and the
  cartridge real-time clock.

## Nintendo 3DS

- **CPU** (`aruannex-arm11` crate): ARM11 MPCore with ARM, Thumb and
  VFPv2, an interpreter plus a recompiler to x86-64 that runs the same
  instructions bit for bit (floating point included: rounding modes,
  flush-to-zero, default NaN and the exception flags).
- **System**: the kernel and system services run in place of the
  console's firmware (high-level emulation): threads and scheduling,
  memory, IPC, timers, the file system with save data and extdata, the
  GPU service, HID (buttons, circle pad, touch screen, motion), the DSP
  (audio decoding and mixing), Y2R (video colour conversion), applets
  (software keyboard and friends), the configuration and the system
  font, written from public documentation. No system files or console
  keys are needed.
- **Games**: decrypted images only: card images (`.3ds` / `.cci`),
  bare NCCH (`.cxi` / `.cfa`), CIA archives and `.3dsx` homebrew.
- **Video**: the PICA200 with vertex and geometry shaders, clipping,
  texture formats incl. ETC1, the six-stage texture combiner, fragment
  lighting with its lookup tables, procedural textures, fog, stencil,
  depth and blending. Both screens come back as pictures (400x240 and
  320x240) at an internal resolution of 1x to 4x (`set_scale`).
- **Two renderers**: a multi-threaded software renderer (the reference)
  and, with the `host-gpu` feature, a wgpu renderer used through
  `set_renderer(Renderer::Gpu)`. On the GPU, vertex fetch, the game's
  vertex programs, clipping and triangle setup run in compute shaders
  and every pixel is drawn there too, so higher resolutions cost almost
  nothing extra. Pipelines the game needs are compiled in the
  background and remembered per game (`set_gpu_cache_dir`), so a frame
  never waits for a shader compile. No usable GPU or a device error:
  the software renderer takes over by itself.
- **Audio**: the DSP's mix at 32728 Hz stereo (`take_audio`).
- **Input**: buttons, circle pad, touch screen (`set_touch`) and the
  software keyboard's text (`set_keyboard_text`).
- Savestates carry both screens; debug reports for the kernel, threads
  and services.

Known gaps: logic operations that read the destination and blending into
targets below 8 bits per channel are approximated on the GPU renderer;
gas rendering and shadow maps are not emulated yet; encrypted game images
are not supported.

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

use aruannex::n64::{button as n64b, Inputs as N64Inputs, Pad, N64};
let mut n64 = N64::load("game.z64".as_ref())?;
let mut i = N64Inputs::default();
i.pads[0] = Pad { buttons: n64b::A, x: 0, y: 64, connected: true };
n64.set_inputs(i);
n64.run_frame();
let (pixels, width, height) = n64.framebuffer(); // 640x480 (640x576 PAL)

use aruannex::gba::{button as gbab, Gba, Inputs as GbaInputs};
let mut gba = Gba::load("game.gba".as_ref())?;
gba.set_inputs(GbaInputs { keys: gbab::A | gbab::START });
gba.run_frame();
let (pixels, width, height) = gba.framebuffer(); // 240x160

use aruannex::n3ds::console::N3ds;
use aruannex::n3ds::gpu::Renderer;
use aruannex::n3ds::kernel::{button as ctrb, BootOptions, Inputs as CtrInputs};
let opts = BootOptions { save_root: "saves/3ds".into(), ..Default::default() };
let mut ctr = N3ds::load("game.cci".as_ref(), opts)?;
let _ = ctr.set_renderer(Renderer::Gpu);   // keeps the software renderer without a GPU
ctr.set_scale(2);                          // internal resolution 1..=4
ctr.set_inputs(CtrInputs { buttons: ctrb::A, circle: (0, 0x9C), ..Default::default() });
ctr.set_touch(Some((160, 120)));           // bottom-screen pixel, None = released
ctr.run_frame();
let screens = ctr.screens();               // top 400x240, bottom 320x240 (x scale)
let audio = ctr.take_audio();              // interleaved stereo i16, N3ds::audio_rate()

use aruannex::n64::Accessory;
n64.set_accessory(0, Accessory::RumblePak);
let motor = n64.rumble_duty(0);            // 0.0..1.0 of the last frame
```

`raw_frame()` gives palette indices with the emphasis bits, for hosts
that apply their own NTSC filter. `nvram()` / `set_nvram()` carry
battery saves. `refresh_rate()` gives the region's frame rate.

## Building

The `host-gpu` feature (on by default) adds the wgpu renderers for the
3DS and N64; `--no-default-features` builds the software renderers only.

```sh
cargo build --release
cargo test --release
cargo run --release --example testrom -- <test.nes>...
cargo run --release --example shot -- <game.nes> 600 out.png start@300
cargo run --release --example gbashot -- <game.gba> 600 out.png start@300
```

The GBA test ROMs (jsmolka's gba-tests and FuzzARM) run when present in
`%LOCALAPPDATA%/AruanNEX/testdata/gba` (`GBA_TEST_DATA`): the ARM, Thumb,
memory, BIOS, save-type and FuzzARM suites all pass.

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
- VRC7 FM synthesis uses 15 original approximations of the built-in
  instruments. Games can still program instrument 0 directly.
- FDS and a handful of rare boards are not emulated yet.

## License

Copyright (c) 2026 aruantec

The original code in this revision is available under the
[PolyForm Noncommercial License 1.0.0](LICENSE). You can use, modify
and share it for noncommercial purposes under those terms. Include the
[license text or its URL](https://polyformproject.org/licenses/noncommercial/1.0.0)
and any required notices when sharing copies.

For commercial use outside the license, contact [aruantec](https://www.aruantec.com/).
Earlier releases retain their original terms. Third-party material remains
under its own licenses.

No ROMs are included.
