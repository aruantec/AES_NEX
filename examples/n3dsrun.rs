//! Run a 3DS title headless on the HLE kernel and report how far it got.
//!
//! `n3dsrun <rom> [frames]` — prints the kernel report (threads, SVC
//! counts, service calls, notes, debug output) and the GX submissions.
//! `N3DS_TRACE=1` logs every service call as it happens;
//! `N3DS_SAVES=<dir>` sets the save-data root; `N3DS_CPI` / `N3DS_SLICE`
//! override the timing; `PEEK=<hex addr>,<hex len>` dumps memory at the end.

use aruannex::n3ds::kernel::{BootOptions, System, TICKS_PER_SEC};
use aruannex::n3ds::loader;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: n3dsrun <rom> [frames]");
        std::process::exit(2);
    };
    let frames: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(600);
    let title = loader::open(path).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let mut opts = BootOptions::default();
    if let Some(d) = std::env::var_os("N3DS_SAVES") {
        opts.save_root = d.into();
    }
    // N3DS_CPI=<ticks per instruction>, N3DS_SLICE=<instructions>.
    if let Some(v) = std::env::var("N3DS_CPI").ok().and_then(|v| v.parse().ok()) {
        opts.ticks_per_instruction = v;
    }
    if let Some(v) = std::env::var("N3DS_SLICE")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        opts.slice = v;
    }
    let mut sys = System::boot(&title, opts).unwrap_or_else(|e| {
        eprintln!("boot: {e}");
        std::process::exit(1)
    });
    sys.set_verbose(std::env::var_os("N3DS_TRACE").is_some());
    println!(
        "{} ({}, {:016X})",
        title.name(1),
        title.product_code,
        title.program_id
    );
    let t0 = Instant::now();
    let mut first_swap = None;
    let mut first_cmdlist = None;
    for f in 0..frames {
        sys.run_frame();
        if first_cmdlist.is_none() && sys.gx.command_lists > 0 {
            first_cmdlist = Some(f);
        }
        if first_swap.is_none() && sys.k.trace.buffer_swaps > 0 {
            first_swap = Some(f);
        }
        if !sys.running() {
            break;
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let emu = sys.now as f64 / TICKS_PER_SEC as f64;
    println!("{}", sys.report());
    let g = &sys.gx;
    println!(
        "GX backend: {} command lists ({} bytes), {} fills, {} display transfers, {} texture copies, {} DMAs, {} presents",
        g.command_lists, g.command_list_bytes, g.fills, g.transfers, g.copies, g.dmas, g.presents
    );
    println!(
        "first command list in frame {first_cmdlist:?}, first buffer swap in frame {first_swap:?}"
    );
    println!("last GX events:");
    for e in g.events.iter().rev().take(12).rev() {
        println!("  {e:?}");
    }
    // PEEK=<addr>,<len>: dump guest memory (hex words) after the run.
    if let Ok(p) = std::env::var("PEEK") {
        let mut it = p
            .split(',')
            .map(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap_or(0));
        let (a, n) = (it.next().unwrap_or(0) & !3, it.next().unwrap_or(0x40));
        for row in (0..n).step_by(16) {
            let words: Vec<String> = (0..4)
                .map(|i| match sys.k.mem.read32(a + row + i * 4) {
                    Some(w) => format!("{w:08x}"),
                    None => "--------".into(),
                })
                .collect();
            println!("  {:08x}: {}", a + row, words.join(" "));
        }
    }
    println!(
        "emulated {emu:.2} s in {wall:.2} s ({:.2}x real time, {:.0} MIPS)",
        emu / wall.max(1e-9),
        sys.instructions as f64 / wall.max(1e-9) / 1e6
    );
}
