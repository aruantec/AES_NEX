//! Rumble Pak on real games (local collection, `N64_GAMES`, default
//! F:\Games\Consoles\Nintendo\N64; ROMs are only read): with a Rumble
//! Pak in port 1 the game must identify it and drive its motor.
//! `cargo test --release --test n64_rumble -- --ignored --nocapture`

use aruannex::n64::{Accessory, Inputs, N64, Pad, button};
use std::path::PathBuf;

fn games() -> Option<PathBuf> {
    let p = std::env::var_os("N64_GAMES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"F:\Games\Consoles\Nintendo\N64"));
    p.is_dir().then_some(p)
}

/// Run `frames` frames pressing Start then A in a slow rhythm (enough
/// to get through title screens), and report (unlocks, motor starts,
/// frames with the motor on).
fn run(name: &str, frames: u64, press: impl Fn(u64) -> u16) -> Option<(u32, u32, u64)> {
    let dir = games()?;
    let p = dir.join(name);
    if !p.exists() {
        eprintln!("skipped: {name} not found");
        return None;
    }
    let mut n = N64::load(&p).unwrap();
    n.set_accessory(0, Accessory::RumblePak);
    let mut on = 0u64;
    for f in 0..frames {
        let mut i = Inputs::default();
        i.pads[0] = Pad {
            buttons: press(f),
            connected: true,
            ..Pad::default()
        };
        n.set_inputs(i);
        n.run_frame();
        n.take_audio();
        if n.rumble_duty(0) > 0.0 {
            on += 1;
        }
    }
    let (u, m) = n.rumble_counters(0);
    eprintln!("{name}: unlocks {u}, motor starts {m}, frames with the motor on {on}");
    Some((u, m, on))
}

/// Start for a few frames every second, A in between.
fn menus(f: u64) -> u16 {
    match f % 60 {
        0..=4 => button::START,
        30..=34 => button::A,
        _ => 0,
    }
}

/// Menus first, then play: A held, steering left and right, Z now and
/// then (enough to fly into Corneria / walk around in Kokiri Forest).
fn play(f: u64) -> u16 {
    if f < 2400 {
        return menus(f);
    }
    let steer = if (f / 90) % 2 == 0 { button::D_LEFT } else { 0 };
    let z = if f % 300 < 3 { button::Z } else { 0 };
    button::A | steer | z
}

fn check(name: &str, frames: u64) {
    let Some((unlocks, starts, on)) = run(name, frames, play) else {
        return;
    };
    assert!(
        unlocks > 0,
        "{name}: the game never identified the Rumble Pak"
    );
    assert!(starts > 0 && on > 0, "{name}: the game never ran the motor");
}

#[test]
#[ignore]
fn star_fox_64_detects_and_drives_the_rumble_pak() {
    check("Star Fox 64.zip", 6000);
}

#[test]
#[ignore]
fn ocarina_of_time_detects_and_drives_the_rumble_pak() {
    check("Legend of Zelda, The - Ocarina of Time (USA).zip", 5000);
}
