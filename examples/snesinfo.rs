//! `snesinfo <rom or dir>...`: what the cartridge parser makes of SNES
//! images (title, map, RAM, region, coprocessor).
use aruannex::snes::cart::Cart;

fn main() {
    for arg in std::env::args().skip(1) {
        let p = std::path::Path::new(&arg);
        let files: Vec<_> = if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(p).unwrap().flatten().map(|e| e.path()).collect();
            v.sort();
            v
        } else {
            vec![p.to_path_buf()]
        };
        for f in files {
            let ext = f.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if !["zip", "sfc", "smc", "swc", "fig"].contains(&ext.as_str()) {
                continue;
            }
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            match Cart::load(&f) {
                Ok(c) => println!(
                    "{:<22} {:8?} {:5}K sram {:6} {} {} {:?}  <- {name}",
                    c.title,
                    c.map,
                    c.rom.len() / 1024,
                    c.sram,
                    if c.pal { "PAL " } else { "NTSC" },
                    if c.fast_rom { "fast" } else { "slow" },
                    c.chip
                ),
                Err(e) => println!("ERROR {e}  <- {name}"),
            }
        }
    }
}
