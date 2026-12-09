//! Colours from the composite signal: each palette entry is a square
//! wave between two voltage levels over the 12 phases of the colour
//! subcarrier; decoding it as YIQ gives the RGB a TV shows. Emphasis
//! bits attenuate the signal during their phase windows.

/// Signal levels (volts) for luma 0-3, low and high halves of the wave.
const LOW: [f32; 4] = [0.350, 0.518, 0.962, 1.550];
const HIGH: [f32; 4] = [1.094, 1.506, 1.962, 1.962];
const BLACK: f32 = 0.518;
const WHITE: f32 = 1.962;
/// Attenuation while an emphasis bit is active.
const ATTEN: f32 = 0.746;
/// Hue rotation (in subcarrier phases) to line up with a TV's decoder.
const HUE: f32 = 4.0;

fn in_phase(colour: usize, phase: usize) -> bool {
    (colour + phase) % 12 < 6
}

fn level(entry: usize, emphasis: usize, phase: usize, pal: bool) -> f32 {
    let colour = entry & 0x0F;
    let luma = (entry >> 4) & 3;
    let (lo, hi) = (LOW[luma], HIGH[luma]);
    let mut v = match colour {
        0 => hi,
        13 => lo,
        14 | 15 => BLACK,
        c => {
            if in_phase(c, phase) {
                hi
            } else {
                lo
            }
        }
    };
    if colour < 14 {
        // Emphasis bits: red, green, blue on NTSC (PAL swaps red and
        // green); each is active in the phase window of one hue.
        let (r, g) = if pal { (2, 1) } else { (1, 2) };
        let windows = [(r, 0x0C), (g, 0x04), (4, 0x08)];
        for (bit, hue) in windows {
            if emphasis & bit != 0 && in_phase(hue, phase) {
                v *= ATTEN;
            }
        }
    }
    v
}

/// 512 entries: palette index (6 bits) | emphasis (3 bits) << 6, as
/// 0x00RRGGBB.
pub fn generate(pal: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(512);
    for e in 0..8 {
        for entry in 0..64 {
            let (mut y, mut i, mut q) = (0f32, 0f32, 0f32);
            for p in 0..12 {
                let s = (level(entry, e, p, pal) - BLACK) / (WHITE - BLACK);
                let a = std::f32::consts::PI * (p as f32 + HUE) / 6.0;
                y += s;
                i += s * a.cos();
                q += s * a.sin();
            }
            y /= 12.0;
            i /= 12.0;
            q /= 12.0;
            let r = y + 0.946882 * i + 0.623557 * q;
            let g = y - 0.274788 * i - 0.635691 * q;
            let b = y - 1.108545 * i + 1.709007 * q;
            let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
            out.push(c(r) << 16 | c(g) << 8 | c(b));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb(c: u32) -> (u32, u32, u32) {
        (c >> 16, (c >> 8) & 0xFF, c & 0xFF)
    }

    /// The hues land where games expect them: 0x16 red, 0x1A green,
    /// 0x12 blue, 0x30 white, 0x0F black.
    #[test]
    fn hues_line_up() {
        let p = generate(false);
        let (r, g, b) = rgb(p[0x16]);
        assert!(r > g + 60 && r > b + 60, "0x16 {:?}", rgb(p[0x16]));
        let (r, g, b) = rgb(p[0x1A]);
        assert!(g > r + 40 && g > b + 40, "0x1A {:?}", rgb(p[0x1A]));
        let (r, g, b) = rgb(p[0x12]);
        assert!(b > r + 60 && b > g + 30, "0x12 {:?}", rgb(p[0x12]));
        assert!(rgb(p[0x30]).0 > 240 && rgb(p[0x30]).2 > 240);
        assert_eq!(p[0x0F], 0);
        // Red emphasis darkens blue more than red.
        let e = generate(false);
        let (r0, _, b0) = rgb(e[0x30]);
        let (r1, _, b1) = rgb(e[0x30 | 1 << 6]);
        assert!(b0 - b1 > r0 - r1);
    }
}
