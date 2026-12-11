//! Audio probe for a 3DS title: `n3dsdsp <rom> [seconds] [out.wav]` runs
//! it headless, prints per second the peak / RMS of the DSP mix and the
//! sources playing, and optionally writes the mix as a WAV file.
//!
//! `MASKS=1` instead watches the shared regions (the HLE mixer still
//! runs, so dirty flags are consumed) and prints every input-config dirty
//! mask the title writes with the bytes that changed with it — the way
//! the dirty-bit meanings in `kernel/hle/dsp/mix.rs` were worked out.

use aruannex::n3ds::console::{AUDIO_HZ, N3ds};
use aruannex::n3ds::kernel::BootOptions;
use aruannex::n3ds::kernel::hle::dsp::Dsp;
use aruannex::n3ds::kernel::hle::dsp::mix::{COEFS, CONFIGS, REGION0, REGION1};
use std::collections::BTreeMap;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(rom) = args.get(1) else {
        eprintln!("usage: n3dsdsp <rom> [seconds] [out.wav]");
        std::process::exit(2);
    };
    let secs: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let mut n = N3ds::load(Path::new(rom), BootOptions::default()).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    if std::env::var_os("MASKS").is_some() {
        masks(&mut n, secs);
        return;
    }
    let mut all = Vec::new();
    for s in 0..secs {
        let mut sec = Vec::new();
        for _ in 0..60 {
            n.run_frame();
            sec.extend(n.take_audio());
        }
        let peak = sec.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let rms =
            (sec.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / sec.len().max(1) as f64).sqrt();
        let i = n.sys.services.dsp;
        let dsp: &mut Dsp = n.sys.services.get_mut(i);
        let src = &dsp.mixer.sources;
        let playing: Vec<usize> = (0..src.len()).filter(|&k| src[k].playing()).collect();
        if std::env::var_os("VOICES").is_some() {
            for k in &playing {
                let v = &src[*k];
                let q: Vec<(u16, u32, bool)> =
                    v.queue.iter().map(|b| (b.id, b.len, b.looping)).collect();
                let c = v.cur.unwrap();
                println!(
                    "    src {k}: {:?} {}ch rate {:.3} g {:?} cur id {} @{:08x} len {} loop {} pos {} queue {q:?}",
                    v.codec,
                    1 + v.stereo as u8,
                    v.rate,
                    v.gains,
                    c.id,
                    c.addr,
                    c.len,
                    c.looping,
                    v.pos
                );
            }
        }
        println!(
            "{s:3}s: {} samples, peak {peak:5}, rms {rms:8.1}, playing {playing:?}",
            sec.len() / 2
        );
        all.extend(sec);
    }
    if let Some(out) = args.get(3) {
        std::fs::write(out, wav(&all)).expect("write wav");
        println!("wrote {out}");
    }
}

fn wav(s: &[i16]) -> Vec<u8> {
    let data = (s.len() * 2) as u32;
    let mut v = Vec::with_capacity(44 + data as usize);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&AUDIO_HZ.to_le_bytes());
    v.extend_from_slice(&(AUDIO_HZ * 4).to_le_bytes());
    v.extend_from_slice(&4u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data.to_le_bytes());
    for x in s {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

/// Step 1 ms at a time; whenever a region's frame count changes, record
/// each source's dirty mask (+ queue bitmap) and the config / ADPCM
/// coefficient halfwords that changed since that region's last write.
fn masks(n: &mut N3ds, secs: u64) {
    const DSP: u32 = 0x1FF0_0000;
    let regions = [REGION0, REGION1];
    let mut last = [0u16; 2];
    let mut snap = vec![vec![vec![0u8; 224]; 24]; 2];
    let mut seen: BTreeMap<(u32, u16), u32> = BTreeMap::new();
    // Per changed halfword: AND / OR of the masks it changed with.
    let mut and = [u32::MAX; 112];
    let mut or = [0u32; 112];
    let mut count = [0u32; 112];
    for _ in 0..secs * 1000 {
        n.sys.run_ms(1);
        for (ri, &r) in regions.iter().enumerate() {
            let base = DSP + r;
            let fc = n.sys.k.mem.read16(base).unwrap_or(0);
            if fc == last[ri] {
                continue;
            }
            last[ri] = fc;
            for s in 0..24usize {
                let a = base + CONFIGS + s as u32 * 192;
                let mut v = n.sys.k.mem.read_vec(a, 192).unwrap_or_default();
                v.extend(
                    n.sys
                        .k
                        .mem
                        .read_vec(base + COEFS + s as u32 * 32, 32)
                        .unwrap_or_default(),
                );
                let d = (u16::from_le_bytes([v[0], v[1]]) as u32) << 16
                    | u16::from_le_bytes([v[2], v[3]]) as u32;
                let bm = u16::from_le_bytes([v[74], v[75]]);
                if d != 0 || bm != 0 {
                    *seen.entry((d, bm)).or_default() += 1;
                }
                for i in 2..112 {
                    if i != 37 && v[i * 2..i * 2 + 2] != snap[ri][s][i * 2..i * 2 + 2] {
                        and[i] &= d;
                        or[i] |= d;
                        count[i] += 1;
                    }
                }
                snap[ri][s] = v;
            }
        }
    }
    for ((d, bm), k) in &seen {
        println!("mask {d:08x} queue bitmap {bm:x}: {k}x");
    }
    for i in 2..112 {
        if count[i] > 0 {
            let at = if i < 96 {
                format!("config +{:3}", i * 2)
            } else {
                format!("coefs  +{:3}", i * 2 - 192)
            };
            println!(
                "{at}: changed {:6}x, always with {:08x}, any {:08x}",
                count[i], and[i], or[i]
            );
        }
    }
}
