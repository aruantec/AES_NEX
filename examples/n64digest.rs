//! `n64digest <dir|rom> [frames] [every]`: run each game (fast
//! configuration, Start pressed now and then to get past title
//! screens) and print a hash of the picture and of the savestate every
//! `every` frames — diff the output of two builds to show a change
//! leaves emulation bit-exact. `UPSCALE=<n>` hashes the upscaled
//! picture too (`PIPELINED=0`: shown at once, as before pipelining).
//! `SHOTS=<dir>` also writes each hashed picture as a PNG there,
//! `STATES=<dir>` a savestate (for `n64state`).
use aruannex::n64::{Inputs, N64, Pad, button};
use std::path::PathBuf;

fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(900);
    let every: u64 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(150);
    let root = PathBuf::from(&a[1]);
    let mut roms: Vec<PathBuf> = if root.is_dir() {
        std::fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("z64"))
            })
            .collect()
    } else {
        vec![root]
    };
    roms.sort();
    let up: u32 = std::env::var("UPSCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    for p in roms {
        let mut n = match N64::load(&p) {
            Ok(n) => n,
            Err(e) => {
                println!("{}: {e}", p.display());
                continue;
            }
        };
        n.set_upscale(up);
        if std::env::var("RENDERER").is_ok_and(|v| v.eq_ignore_ascii_case("gpu")) {
            n.set_renderer(aruannex::n64::Renderer::Gpu)
                .unwrap_or_else(|e| panic!("{e}"));
        }

        if std::env::var("PIPELINED").is_ok_and(|v| v == "0") {
            n.set_pipelined_scan_out(false);
        }
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        for f in 1..=frames {
            let mut i = Inputs::default();
            i.pads[0] = Pad {
                buttons: if f % 120 >= 100 {
                    button::START | button::A
                } else {
                    0
                },
                x: 0,
                y: 0,
                connected: true,
            };
            n.set_inputs(i);
            n.run_frame();
            n.take_audio();
            if f % every == 0 {
                let (px, w, h) = n.framebuffer();
                if let Ok(dir) = std::env::var("STATES") {
                    std::fs::write(format!("{dir}/{name}_{f}.state"), n.save_state()).unwrap();
                }
                if let Ok(dir) = std::env::var("SHOTS") {
                    let path = format!("{dir}/{name}_{f}.png");
                    let file = std::fs::File::create(path).unwrap();
                    let mut e =
                        png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
                    e.set_color(png::ColorType::Rgb);
                    e.set_depth(png::BitDepth::Eight);
                    let data: Vec<u8> = px[..w * h]
                        .iter()
                        .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
                        .collect();
                    e.write_header().unwrap().write_image_data(&data).unwrap();
                }
                let bytes: Vec<u8> = px.iter().flat_map(|p| p.to_le_bytes()).collect();
                let [hi, lo] = n.bus.vi.hi_fields;
                let fields = if up > 1 {
                    let st = n.bus.rdp.hi_stats();
                    format!(
                        " shadow {hi} native {lo} seeded {} reseeded-px {} fb-loads {}",
                        st.seeded_rows, st.reseeded_px, st.fb_loads
                    )
                } else {
                    String::new()
                };
                println!(
                    "{name} {f} {:016X} {:016X}{fields}",
                    fnv(&bytes),
                    fnv(&n.save_state())
                );
            }
        }
    }
}
