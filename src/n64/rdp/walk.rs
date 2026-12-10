//! Edge walker: turns the triangle edge coefficients into spans.
//!
//! Y is walked in quarter-line steps (four sub-lines per scanline,
//! YH/YM/YL are 11.2). The major edge H runs from YH to YL; the minor
//! edge is M above YM and L from YM down. XH and XM are the edge
//! positions at the top of YH's scanline, XL is the L edge at YM. Each
//! sub-line yields a [left, right) interval; coverage samples two
//! points per sub-line (columns 0/2 on even sub-lines, 1/3 on odd
//! ones, at quarter-pixel centres), eight per pixel.
//!
//! Attributes are planes: the value at the start of a scanline is
//! `base + DaDe * lines`, taken where the major edge crosses the top
//! of that scanline, and moves by DaDx per pixel from there.

use super::Target;
use super::raster::{Raster, fill_pixel};
use super::state::cycle;

/// Per-pixel interpolated values, all s15.16. Colours hold 8-bit
/// channels in the integer part, S/T are s10.5 texel coordinates in
/// the integer part, W is the normalized 1/w, Z is 15.16 (18 bits used).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Attr {
    pub r: i32,
    pub g: i32,
    pub b: i32,
    pub a: i32,
    pub s: i32,
    pub t: i32,
    pub w: i32,
    pub z: i32,
}

impl Attr {
    #[inline]
    pub fn add(&mut self, d: &Attr) {
        self.r = self.r.wrapping_add(d.r);
        self.g = self.g.wrapping_add(d.g);
        self.b = self.b.wrapping_add(d.b);
        self.a = self.a.wrapping_add(d.a);
        self.s = self.s.wrapping_add(d.s);
        self.t = self.t.wrapping_add(d.t);
        self.w = self.w.wrapping_add(d.w);
        self.z = self.z.wrapping_add(d.z);
    }

    /// `self + d * n` where `n` is 16.16 fixed point.
    #[inline]
    pub fn stepped(&self, d: &Attr, n: i64) -> Attr {
        let f = |a: i32, d: i32| a.wrapping_add(((d as i64 * n) >> 16) as i32);
        Attr {
            r: f(self.r, d.r),
            g: f(self.g, d.g),
            b: f(self.b, d.b),
            a: f(self.a, d.a),
            s: f(self.s, d.s),
            t: f(self.t, d.t),
            w: f(self.w, d.w),
            z: f(self.z, d.z),
        }
    }
}

/// A primitive ready to walk (triangle, or a rectangle expressed as
/// one).
#[derive(Clone, Copy, Default, Debug)]
pub struct Walk {
    /// Major edge on the left.
    pub lft: bool,
    /// Highest mip level (triangle `level` field).
    pub levels: u8,
    pub tile: u8,
    pub yh: i32,
    pub ym: i32,
    pub yl: i32,
    pub xh: i32,
    pub xm: i32,
    pub xl: i32,
    pub dxhdy: i32,
    pub dxmdy: i32,
    pub dxldy: i32,
    pub base: Attr,
    pub dx: Attr,
    pub de: Attr,
    pub dy: Attr,
    pub shade: bool,
    pub tex: bool,
    /// Rectangles: no shade, no perspective, origin on the pixel grid.
    pub rect: bool,
    pub int_origin: bool,
    /// Upscaled rectangles: S/T stay inside `clamp_st` (s min, s max,
    /// t min, t max; s10.5), the range the native rectangle samples.
    pub clamped: bool,
    pub clamp_st: [i32; 4],
}

/// Covered samples of pixel `x` given each sub-line's [lo, hi) range
/// of quarter-pixel sample indices.
#[inline]
pub fn pixel_coverage(lo: &[i32; 4], hi: &[i32; 4], x: i32) -> u32 {
    let mut n = 0;
    for k in 0..4 {
        let c = x * 4 + (k as i32 & 1);
        n += (c >= lo[k] && c < hi[k]) as u32;
        n += (c + 2 >= lo[k] && c + 2 < hi[k]) as u32;
    }
    n
}

/// Coverage of pixel `x` as the pipeline sees it: without
/// anti-aliasing a pixel is drawn only when the coverage mask's lowest
/// bit, its top-left sample (first sub-line, first column), is covered
/// — two primitives sharing an edge then never both draw a pixel there
/// (each sample belongs to exactly one of them). The count itself still
/// feeds the coverage arithmetic. 0 = not drawn.
#[inline]
pub fn drawn_coverage(lo: &[i32; 4], hi: &[i32; 4], x: i32, aa: bool) -> u32 {
    if !aa {
        let c = x * 4;
        if c < lo[0] || c >= hi[0] {
            return 0;
        }
    }
    pixel_coverage(lo, hi, x)
}

/// First sample index whose position `(2n + 1) / 8` px is at or past
/// `x` (16.16).
#[inline]
fn first_sample(x: i64) -> i32 {
    (((x + 8191) >> 13) >> 1) as i32
}

/// One scanline of a primitive: each sub-line's [lo, hi) sample range
/// and the pixels it spans.
#[derive(Clone, Copy, Default)]
pub struct Line {
    y: i32,
    lo: [i32; 4],
    hi: [i32; 4],
    xs: i32,
    xe: i32,
}

/// Primitives with at least this many pixels are drawn in bands of rows
/// on the helper threads (when there are any).
const BAND_PIXELS: u64 = 1024;
const MIN_ROWS: usize = 4;
/// The same for upscaled shadows (their own helpers, nothing else to
/// keep busy: smaller primitives pay off).
const HI_BAND_PIXELS: u64 = 256;

/// The noise generator (xorshift32) advanced `n` steps, by way of its
/// matrix over GF(2) raised to powers of two.
pub fn noise_jump(mut v: u32, mut n: u64) -> u32 {
    static POW: std::sync::OnceLock<Vec<[u32; 32]>> = std::sync::OnceLock::new();
    let pow = POW.get_or_init(|| {
        let step = |mut r: u32| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r
        };
        let apply = |m: &[u32; 32], v: u32| {
            let mut o = 0;
            for (i, c) in m.iter().enumerate() {
                if v >> i & 1 != 0 {
                    o ^= c;
                }
            }
            o
        };
        let mut out = Vec::with_capacity(64);
        let mut m = [0u32; 32];
        for (i, c) in m.iter_mut().enumerate() {
            *c = step(1 << i);
        }
        for _ in 0..64 {
            out.push(m);
            let mut sq = [0u32; 32];
            for (i, c) in sq.iter_mut().enumerate() {
                *c = apply(&m, m[i]);
            }
            m = sq;
        }
        out
    });
    let mut k = 0;
    while n != 0 {
        if n & 1 != 0 {
            let m = &pow[k];
            let mut o = 0;
            for (i, c) in m.iter().enumerate() {
                if v >> i & 1 != 0 {
                    o ^= c;
                }
            }
            v = o;
        }
        n >>= 1;
        k += 1;
    }
    v
}

/// Byte range `[lo, hi)` of rows `y0..=y1` of an image at `addr` with
/// `width` pixels of `bpp` bytes; None when it wraps around RDRAM.
fn rows_span(addr: u32, width: u32, bpp: u64, y0: i32, y1: i32) -> Option<(u64, u64)> {
    let base = (addr & 0x7F_FFFF) as u64;
    let lo = base + y0 as u64 * width as u64 * bpp;
    let hi = base + (y1 as u64 + 1) * width as u64 * bpp;
    (hi <= 0x80_0000).then_some((lo, hi))
}

impl Raster {
    /// The coverage of scanline `line`, None when it covers nothing.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn line_span(
        &self,
        w: &Walk,
        line: i32,
        ystart: i32,
        y_lo: i32,
        y_hi: i32,
        clip: (i64, i64),
        xmax: i32,
    ) -> Option<Line> {
        let mut lo = [0i32; 4];
        let mut hi = [0i32; 4];
        let mut xs = i32::MAX;
        let mut xe = i32::MIN;
        for k in 0..4 {
            let ys = line * 4 + k as i32;
            if ys < y_lo || ys >= y_hi {
                continue;
            }
            let d = (ys - ystart) as i64;
            let xmaj = w.xh as i64 + ((w.dxhdy as i64 * d) >> 2);
            let xmin = if ys < w.ym {
                w.xm as i64 + ((w.dxmdy as i64 * d) >> 2)
            } else {
                w.xl as i64 + ((w.dxldy as i64 * (ys - w.ym) as i64) >> 2)
            };
            let (l, r) = if w.lft { (xmaj, xmin) } else { (xmin, xmaj) };
            let (l, r) = (l.max(clip.0), r.min(clip.1));
            if l >= r {
                continue;
            }
            let (n0, n1) = (first_sample(l), first_sample(r));
            if n0 >= n1 {
                continue;
            }
            lo[k] = n0;
            hi[k] = n1;
            xs = xs.min(n0 >> 2);
            xe = xe.max((n1 - 1) >> 2);
        }
        if xs > xe {
            return None;
        }
        Some(Line {
            y: line,
            lo,
            hi,
            xs: xs.max(0),
            xe: xe.min(xmax),
        })
    }

    /// Draw one scanline; returns the pixels written.
    #[inline]
    fn draw_line<T: Target>(
        &self,
        w: &Walk,
        rd: &mut T,
        l: &Line,
        ystart: i32,
        fill: bool,
        rng: &mut u32,
    ) -> u64 {
        let img = self.color_image;
        let mut drawn = 0;
        let line = l.y;
        if fill {
            let row = (line as u32).wrapping_mul(img.width);
            for x in l.xs..=l.xe {
                if pixel_coverage(&l.lo, &l.hi, x) != 0 {
                    // The fill pattern's lane follows the native column.
                    let lane = if T::HI {
                        x as u32 / self.hi_n
                    } else {
                        x as u32
                    };
                    fill_pixel(rd, &img, row.wrapping_add(x as u32), lane, self.fill);
                    drawn += 1;
                }
            }
            return drawn;
        }
        let lines = (line - (ystart >> 2)) as i64;
        let at_line = w.base.stepped(&w.de, lines << 16);
        let xmaj_line = w.xh as i64 + w.dxhdy as i64 * lines;
        let origin = if w.int_origin {
            xmaj_line & !0xFFFF
        } else {
            xmaj_line
        };
        let mut cur = at_line.stepped(&w.dx, ((l.xs as i64) << 16) - origin);
        let aa = self.modes.aa;
        let mut taps = super::tex::Taps::new(T::HI);
        for x in l.xs..=l.xe {
            let cvg = drawn_coverage(&l.lo, &l.hi, x, aa);
            if cvg != 0 && self.pixel(rd, w, x, line, cvg, &cur, rng, &mut taps) {
                drawn += 1;
            }
            cur.add(&w.dx);
        }
        drawn
    }

    /// Noise steps per drawn-to pixel when that number does not depend
    /// on the pixel's data (None: noise dither of a 16-bit image, which
    /// draws one more only for pixels that pass every test).
    fn noise_per_pixel(&self, fill: bool) -> Option<u64> {
        let m = &self.modes;
        if fill {
            return Some(0);
        }
        if m.rgb_dither == 2 && self.color_image.size == super::state::size::B16 {
            return None;
        }
        Some(1 + (m.alpha_compare && m.dither_alpha) as u64)
    }

    /// Rows of the primitive can be drawn at once: no two rows share a
    /// byte of the color or Z image, and the two images do not overlap.
    fn rows_apart(&self, lines: &[Line], fill: bool) -> bool {
        use super::state::size;
        let img = &self.color_image;
        if img.width == 0 || lines.iter().any(|l| l.xe as u32 >= img.width) {
            return false;
        }
        let (y0, y1) = (lines[0].y, lines[lines.len() - 1].y);
        let bpp = match img.size {
            size::B8 => 1,
            size::B16 => 2,
            size::B32 => 4,
            _ => 0,
        };
        let Some(c) = rows_span(img.addr, img.width, bpp.max(1), y0, y1) else {
            return false;
        };
        let m = &self.modes;
        if !fill && (m.z_compare || m.z_update) {
            let Some(z) = rows_span(self.z_image, img.width, 2, y0, y1) else {
                return false;
            };
            if bpp != 0 && z.0 < c.1 && c.0 < z.1 {
                return false;
            }
        }
        true
    }

    pub(super) fn walk<T: Target>(&mut self, w: &Walk, rd: &mut T) {
        let m = self.modes;
        if m.cycle == cycle::COPY {
            // Copy mode only draws rectangles.
            return;
        }
        let fill = m.cycle == cycle::FILL;
        let sc = self.scissor;
        let ystart = w.yh & !3;
        let y_lo = w.yh.max(sc.yh);
        let y_hi = w.yl.min(sc.yl);
        if y_lo >= y_hi {
            return;
        }
        let clip = ((sc.xh as i64) << 14, (sc.xl as i64) << 14);
        // A shadow's rows end at its width (no wrap into the next row).
        let xmax = if T::HI {
            self.color_image.width as i32 - 1
        } else {
            0xFFF
        };
        let mut lines = std::mem::take(&mut self.lines);
        lines.clear();
        let mut pixels = 0u64;
        for line in (y_lo >> 2)..=((y_hi - 1) >> 2) {
            let kept = if T::HI {
                self.hi_owns(line) && self.line_kept(line / self.hi_n as i32)
            } else {
                self.line_kept(line)
            };
            if !kept {
                continue;
            }
            if let Some(l) = self.line_span(w, line, ystart, y_lo, y_hi, clip, xmax) {
                if T::HI && l.xs > l.xe {
                    continue;
                }
                pixels += (l.xe - l.xs + 1) as u64;
                lines.push(l);
            }
        }
        // A shadow's colour and Z rows never alias, and its noise need
        // not match the native picture's.
        let noise = match self.noise_per_pixel(fill) {
            None if T::HI => Some(1),
            k => k,
        };
        let banded = match (&self.pool, noise) {
            (Some(_), Some(k))
                if pixels >= if T::HI { HI_BAND_PIXELS } else { BAND_PIXELS }
                    && lines.len() >= MIN_ROWS
                    && (T::HI || self.rows_apart(&lines, fill)) =>
            {
                Some(k)
            }
            _ => None,
        };
        let drawn = match banded {
            Some(k) => self.walk_bands(w, rd, &lines, ystart, fill, k),
            None => {
                let mut rng = self.rng;
                let mut drawn = 0;
                for l in &lines {
                    drawn += self.draw_line(w, rd, l, ystart, fill, &mut rng);
                }
                self.rng = rng;
                drawn
            }
        };
        self.lines = lines;
        self.stats.pixels += drawn;
        // Fill mode stores 64 bits per clock; 2-cycle spends two clocks
        // per pixel.
        let clocks = if fill {
            drawn / 4
        } else if m.cycle == cycle::TWO {
            drawn * 2
        } else {
            drawn
        };
        self.work = self.work.saturating_add(clocks as u32 + 8);
    }

    /// Draw `lines` in bands on the helper threads. Each band starts the
    /// noise generator where drawing the rows above it would have left
    /// it (`k` steps per covered pixel), so the result is the in-order
    /// one; `rows_apart` keeps the bands' memory apart.
    fn walk_bands<T: Target>(
        &mut self,
        w: &Walk,
        rd: &mut T,
        lines: &[Line],
        ystart: i32,
        fill: bool,
        k: u64,
    ) -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        let pool = self.pool.clone().expect("checked by the caller");
        // Drawn pixels per line, then bands of about equal work.
        let aa = fill || self.modes.aa;
        let counts: Vec<u64> = lines
            .iter()
            .map(|l| {
                (l.xs..=l.xe)
                    .filter(|&x| drawn_coverage(&l.lo, &l.hi, x, aa) != 0)
                    .count() as u64
            })
            .collect();
        let total: u64 = counts.iter().sum();
        let nb = (pool.width() * 2).min(lines.len());
        let mut bands = Vec::with_capacity(nb);
        let (mut start, mut acc, mut before) = (0, 0u64, 0u64);
        for (i, &c) in counts.iter().enumerate() {
            acc += c;
            if acc * nb as u64 >= total * (bands.len() as u64 + 1) || i + 1 == lines.len() {
                bands.push((start, i + 1, before));
                before = acc;
                start = i + 1;
            }
        }
        let rng0 = self.rng;
        let drawn = AtomicU64::new(0);
        let parts = rd.parts();
        let this: &Raster = self;
        pool.run(bands.len(), &|b| {
            let (from, to, before) = bands[b];
            // SAFETY: the bands write disjoint rows (`rows_apart`), and
            // the caller's view is not used until `run` returns.
            let mut view = unsafe { T::from_parts(parts) };
            let mut rng = noise_jump(rng0, k * before);
            let mut n = 0;
            for l in &lines[from..to] {
                n += this.draw_line(w, &mut view, l, ystart, fill, &mut rng);
            }
            drawn.fetch_add(n, Ordering::Relaxed);
        });
        self.rng = noise_jump(rng0, k * total);
        drawn.into_inner()
    }
}
