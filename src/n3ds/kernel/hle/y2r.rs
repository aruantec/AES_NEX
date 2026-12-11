//! "y2r:u" — the YUV -> RGB conversion engine (3dbrew "Camera Services"
//! y2r:u section, "Y2R Registers").
//!
//! The game sets up the conversion (input / output format, rotation,
//! block alignment, line width and count, coefficients, alpha), points
//! the engine at its source planes (SetSendingY/U/V or the interleaved
//! SetSendingYUYV) and its destination (SetReceiving), each with a
//! transfer unit and gap, and starts it. The conversion is done at once
//! in StartConversion: the planes are read from the process's memory,
//! converted, and the output is written to the destination; then the
//! transfer-end event is signalled (when the interrupt is enabled).
//!
//! Fixed choices where 3dbrew gives only names:
//! - Coefficients: multipliers (Y_A, R_V, G_V, G_U, B_U) are unsigned
//!   with 8 fraction bits; the offsets are signed with 4 fraction bits,
//!   added after the products (G_V and G_U are subtracted):
//!   R = Y_A*Y + R_V*V + R_Off, G = Y_A*Y - G_V*V - G_U*U + G_Off,
//!   B = Y_A*Y + B_U*U + B_Off; rounded and clamped to 0..255. The
//!   standard tables come from the ITU-R BT.601 / BT.709 equations: the
//!   plain ones take full-range YUV, the "scaling" ones studio range
//!   (Y 16..235, chroma 16..240) and stretch it to 0..255.
//! - 16-bit input samples use their low byte.
//! - Rotation turns the whole picture; the rotated picture is sent out
//!   in strips of 8 rows (row-major lines, or 8x8 tiles in the PICA's
//!   Morton order for BLOCK_8_BY_8).
//! - RGB5A1 takes the alpha bit from bit 7 of the alpha value.
//! - Spatial / temporal dithering are accepted and ignored.

use super::{Ctx, Service};
use crate::n3ds::kernel::ipc::{Reply, Request};
use crate::n3ds::kernel::object::{ObjId, ResetType, read_obj, write_obj};
use crate::n3ds::kernel::vm::Memory;
use aruan_snap::{Reader, Writer};
use std::any::Any;

/// Input formats.
pub mod input {
    pub const YUV422_INDIV_8: u8 = 0;
    pub const YUV420_INDIV_8: u8 = 1;
    pub const YUV422_INDIV_16: u8 = 2;
    pub const YUV420_INDIV_16: u8 = 3;
    pub const YUV422_BATCH: u8 = 4;
}

/// Output formats.
pub mod output {
    pub const RGB_32: u8 = 0;
    pub const RGB_24: u8 = 1;
    pub const RGB_16_555: u8 = 2;
    pub const RGB_16_565: u8 = 3;
}

/// Coefficients: Y_A, R_V, G_V, G_U, B_U, R_Offset, G_Offset, B_Offset
/// (see the module notes for the fixed-point layout).
pub type Coefficients = [u16; 8];

/// The standard coefficient table `i` (0 BT.601, 1 BT.709, 2 BT.601
/// scaling, 3 BT.709 scaling).
pub fn standard_coefficients(i: u8) -> Coefficients {
    // (Kr, Kb) of the two standards.
    let (kr, kb) = if i & 1 == 0 {
        (0.299f64, 0.114f64)
    } else {
        (0.2126, 0.0722)
    };
    let kg = 1.0 - kr - kb;
    let scaling = i & 2 != 0;
    let (ys, cs, ybias) = if scaling {
        (255.0 / 219.0, 255.0 / 224.0, 16)
    } else {
        (1.0, 1.0, 0)
    };
    let r_v = 2.0 * (1.0 - kr) * cs;
    let b_u = 2.0 * (1.0 - kb) * cs;
    let g_v = 2.0 * (1.0 - kr) * kr / kg * cs;
    let g_u = 2.0 * (1.0 - kb) * kb / kg * cs;
    let q = |f: f64| (f * 256.0).round() as i32;
    let (y_a, r_v, g_v, g_u, b_u) = (q(ys), q(r_v), q(g_v), q(g_u), q(b_u));
    // Offsets in 1/16 units: -(ybias * Y_A + 128 * chroma) / 256 * 16.
    let ybase = ybias * y_a / 16;
    let r_off = -ybase - 8 * r_v;
    let g_off = -ybase + 8 * (g_v + g_u);
    let b_off = -ybase - 8 * b_u;
    [
        y_a as u16,
        r_v as u16,
        g_v as u16,
        g_u as u16,
        b_u as u16,
        r_off as i16 as u16,
        g_off as i16 as u16,
        b_off as i16 as u16,
    ]
}

/// One pixel: (R, G, B).
pub fn yuv_to_rgb(c: &Coefficients, y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let (y, u, v) = (y as i32, u as i32, v as i32);
    let m = |i: usize| c[i] as i32;
    let off = |i: usize| (c[i] as i16 as i32) * 16;
    let ch = |acc: i32| ((acc + 128) >> 8).clamp(0, 255) as u8;
    let yy = m(0) * y;
    (
        ch(yy + m(1) * v + off(5)),
        ch(yy - m(2) * v - m(3) * u + off(6)),
        ch(yy + m(4) * u + off(7)),
    )
}

/// Index of pixel (x, y) inside an 8x8 tile in the PICA's Morton order.
pub fn morton8(x: usize, y: usize) -> usize {
    (x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2 | (x & 4) << 2 | (y & 4) << 3
}

/// Bytes per output pixel.
pub fn output_bpp(format: u8) -> usize {
    match format {
        output::RGB_32 => 4,
        output::RGB_24 => 3,
        _ => 2,
    }
}

/// A source or destination: address, total size, transfer unit and gap
/// (bytes skipped after each unit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dma {
    pub addr: u32,
    pub size: u32,
    pub unit: i16,
    pub gap: i16,
}

impl Dma {
    fn from_req(req: &Request) -> Dma {
        Dma {
            addr: req.p(0),
            size: req.p(1),
            unit: req.p(2) as i16,
            gap: req.p(3) as i16,
        }
    }

    /// (start offset, length) of each unit covering `len` payload bytes.
    fn chunks(&self, len: usize) -> Vec<(u32, usize)> {
        let unit = if self.unit > 0 {
            self.unit as usize
        } else {
            len.max(1)
        };
        let step = (unit as i64 + self.gap.max(0) as i64) as u32;
        let mut out = Vec::new();
        let (mut done, mut off) = (0usize, 0u32);
        while done < len {
            let n = unit.min(len - done);
            out.push((off, n));
            done += n;
            off = off.wrapping_add(step);
        }
        out
    }

    /// Read `len` payload bytes (zeros past `size` or unmapped memory).
    pub fn gather(&self, mem: &Memory, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let avail = (self.size as usize).min(len);
        let mut pos = 0usize;
        for (off, n) in self.chunks(avail) {
            let a = self.addr.wrapping_add(off);
            if !mem.read_bytes(a, &mut out[pos..pos + n]) {
                for (i, b) in out[pos..pos + n].iter_mut().enumerate() {
                    *b = mem.read8(a.wrapping_add(i as u32)).unwrap_or(0);
                }
            }
            pos += n;
        }
        out
    }

    /// Write `data` as payload (no more than `size` bytes).
    pub fn scatter(&self, mem: &mut Memory, data: &[u8]) {
        let len = (self.size as usize).min(data.len());
        let mut pos = 0usize;
        for (off, n) in self.chunks(len) {
            let a = self.addr.wrapping_add(off);
            if !mem.write_bytes(a, &data[pos..pos + n]) {
                for (i, &b) in data[pos..pos + n].iter().enumerate() {
                    mem.write8(a.wrapping_add(i as u32), b);
                }
            }
            pos += n;
        }
    }
}

/// Conversion parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub input: u8,
    pub output: u8,
    pub rotation: u8,
    /// 0 = lines, 1 = 8x8 blocks.
    pub block: u8,
    pub line_width: u16,
    pub lines: u16,
    pub coeff: Coefficients,
    pub alpha: u16,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            input: 0,
            output: 0,
            rotation: 0,
            block: 0,
            line_width: 0,
            lines: 0,
            coeff: standard_coefficients(0),
            alpha: 0xFF,
        }
    }
}

/// The input planes, already gathered.
pub enum Planes {
    /// Y, U, V planes (one byte per sample).
    Indiv(Vec<u8>, Vec<u8>, Vec<u8>),
    /// Interleaved Y0 U Y1 V.
    Yuyv(Vec<u8>),
}

impl Params {
    fn size(&self) -> (usize, usize) {
        (self.line_width as usize, self.lines as usize)
    }

    /// Bytes each plane needs: (Y, U and V each) or (YUYV, 0).
    pub fn plane_sizes(&self) -> (usize, usize) {
        let (w, h) = self.size();
        match self.input {
            input::YUV422_BATCH => (w * h * 2, 0),
            f => {
                let bs = if f >= input::YUV422_INDIV_16 { 2 } else { 1 };
                let ch = if f & 1 == 0 { h } else { h.div_ceil(2) };
                (w * h * bs, (w / 2) * ch * bs)
            }
        }
    }

    /// Convert `planes` to the output byte stream.
    pub fn convert(&self, planes: &Planes) -> Vec<u8> {
        let (w, h) = self.size();
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let wide = self.input == input::YUV422_INDIV_16 || self.input == input::YUV420_INDIV_16;
        let sample = |p: &[u8], i: usize| -> u8 {
            if wide {
                p.get(i * 2).copied().unwrap_or(0)
            } else {
                p.get(i).copied().unwrap_or(0)
            }
        };
        let cw = w / 2;
        let half_v = self.input & 1 == 1 && self.input != input::YUV422_BATCH;
        let mut rgb = vec![(0u8, 0u8, 0u8); w * h];
        for y in 0..h {
            for x in 0..w {
                let (yy, u, v) = match planes {
                    Planes::Indiv(py, pu, pv) => {
                        let cy = if half_v { y / 2 } else { y };
                        let ci = cy * cw + x / 2;
                        (sample(py, y * w + x), sample(pu, ci), sample(pv, ci))
                    }
                    Planes::Yuyv(p) => {
                        let row = y * w * 2;
                        let pair = row + (x & !1) * 2;
                        let g = |i: usize| p.get(i).copied().unwrap_or(0);
                        (g(row + x * 2), g(pair + 1), g(pair + 3))
                    }
                };
                rgb[y * w + x] = yuv_to_rgb(&self.coeff, yy, u, v);
            }
        }
        // Rotate clockwise.
        let (ow, oh) = if self.rotation & 1 == 1 {
            (h, w)
        } else {
            (w, h)
        };
        let at = |x: usize, y: usize| -> (u8, u8, u8) {
            match self.rotation & 3 {
                0 => rgb[y * w + x],
                1 => rgb[(h - 1 - x) * w + y],
                2 => rgb[(h - 1 - y) * w + (w - 1 - x)],
                _ => rgb[x * w + (w - 1 - y)],
            }
        };
        let bpp = output_bpp(self.output);
        let a = self.alpha as u8;
        let put = |out: &mut Vec<u8>, (r, g, b): (u8, u8, u8)| match self.output {
            output::RGB_32 => out.extend_from_slice(&[a, b, g, r]),
            output::RGB_24 => out.extend_from_slice(&[b, g, r]),
            output::RGB_16_555 => {
                let v = (r as u16 >> 3) << 11
                    | (g as u16 >> 3) << 6
                    | (b as u16 >> 3) << 1
                    | (a >> 7) as u16;
                out.extend_from_slice(&v.to_le_bytes());
            }
            _ => {
                let v = (r as u16 >> 3) << 11 | (g as u16 >> 2) << 5 | b as u16 >> 3;
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        let mut out = Vec::with_capacity(ow * oh.next_multiple_of(8) * bpp);
        if self.block == 0 {
            for y in 0..oh {
                for x in 0..ow {
                    put(&mut out, at(x, y));
                }
            }
        } else {
            for ty in (0..oh).step_by(8) {
                for tx in (0..ow).step_by(8) {
                    let mut tile = [(0u8, 0u8, 0u8); 64];
                    for yy in 0..8 {
                        for xx in 0..8 {
                            let (x, y) = (tx + xx, ty + yy);
                            if x < ow && y < oh {
                                tile[morton8(xx, yy)] = at(x, y);
                            }
                        }
                    }
                    for p in tile {
                        put(&mut out, p);
                    }
                }
            }
        }
        out
    }
}

#[derive(Default)]
pub struct Y2r {
    pub params: Params,
    pub send_y: Dma,
    pub send_u: Dma,
    pub send_v: Dma,
    pub send_yuyv: Dma,
    pub receive: Dma,
    transfer_end_irq: bool,
    spacial_dither: bool,
    temporal_dither: bool,
    dither_weights: [u32; 8],
    done: Option<ObjId>,
    pub conversions: u64,
}

impl Y2r {
    /// Run the configured conversion on `mem`.
    pub fn run(&mut self, mem: &mut Memory) {
        let p = &self.params;
        let (ys, cs) = p.plane_sizes();
        let planes = if p.input == input::YUV422_BATCH {
            Planes::Yuyv(self.send_yuyv.gather(mem, ys))
        } else {
            Planes::Indiv(
                self.send_y.gather(mem, ys),
                self.send_u.gather(mem, cs),
                self.send_v.gather(mem, cs),
            )
        };
        let out = p.convert(&planes);
        self.receive.scatter(mem, &out);
        self.conversions += 1;
    }
}

impl Service for Y2r {
    fn name(&self) -> &str {
        "y2r:u"
    }

    fn handle(&mut self, ctx: &mut Ctx, req: &Request) -> Option<Reply> {
        let mut r = Reply::ok(req);
        let p = &mut self.params;
        let byte = req.p(0) as u8;
        match req.command() {
            0x0001 => p.input = byte,
            0x0002 => {
                r.push(p.input as u32);
            }
            0x0003 => p.output = byte,
            0x0004 => {
                r.push(p.output as u32);
            }
            0x0005 => p.rotation = byte & 3,
            0x0006 => {
                r.push(p.rotation as u32);
            }
            0x0007 => p.block = byte & 1,
            0x0008 => {
                r.push(p.block as u32);
            }
            0x0009 => self.spacial_dither = byte != 0,
            0x000A => {
                r.push(self.spacial_dither as u32);
            }
            0x000B => self.temporal_dither = byte != 0,
            0x000C => {
                r.push(self.temporal_dither as u32);
            }
            0x000D => self.transfer_end_irq = byte != 0,
            0x000E => {
                r.push(self.transfer_end_irq as u32);
            }
            // GetTransferEndEvent
            0x000F => {
                let ev = *self
                    .done
                    .get_or_insert_with(|| ctx.k.new_event(ResetType::OneShot, "y2r end"));
                r.copy(vec![ev]);
            }
            0x0010 => self.send_y = Dma::from_req(req),
            0x0011 => self.send_u = Dma::from_req(req),
            0x0012 => self.send_v = Dma::from_req(req),
            0x0013 => self.send_yuyv = Dma::from_req(req),
            // IsFinishedSending* / IsFinishedReceiving: always done.
            0x0014..=0x0017 | 0x0019 => {
                r.push(1);
            }
            0x0018 => self.receive = Dma::from_req(req),
            0x001A => p.line_width = req.p(0) as u16,
            0x001B => {
                r.push(p.line_width as u32);
            }
            0x001C => p.lines = req.p(0) as u16,
            0x001D => {
                r.push(p.lines as u32);
            }
            // SetCoefficientParams
            0x001E => {
                for i in 0..4 {
                    let w = req.p(i);
                    p.coeff[i * 2] = w as u16;
                    p.coeff[i * 2 + 1] = (w >> 16) as u16;
                }
            }
            // GetCoefficientParams / GetStandardCoefficientParams
            0x001F | 0x0021 => {
                let c = if req.command() == 0x001F {
                    p.coeff
                } else {
                    standard_coefficients(byte & 3)
                };
                for i in 0..4 {
                    r.push(c[i * 2] as u32 | (c[i * 2 + 1] as u32) << 16);
                }
            }
            0x0020 => p.coeff = standard_coefficients(byte & 3),
            0x0022 => p.alpha = req.p(0) as u16,
            0x0023 => {
                r.push(p.alpha as u32);
            }
            // SetDitheringWeightParams / Get
            0x0024 => {
                for i in 0..8 {
                    self.dither_weights[i] = req.p(i);
                }
            }
            0x0025 => {
                for w in self.dither_weights {
                    r.push(w);
                }
            }
            // StartConversion
            0x0026 => {
                if self.conversions == 0 {
                    ctx.k.trace.note(format!(
                        "y2r: first conversion {:?} from {:?} to {:?}",
                        self.params, self.send_y, self.receive
                    ));
                }
                self.run(&mut ctx.k.mem);
                if self.transfer_end_irq
                    && let Some(ev) = self.done
                {
                    ctx.k.signal_event(ev);
                }
            }
            // StopConversion
            0x0027 => {}
            // IsBusyConversion
            0x0028 => {
                r.push(0);
            }
            // SetPackageParameter
            0x0029 => {
                let (w0, w1, w2) = (req.p(0), req.p(1), req.p(2));
                p.input = w0 as u8;
                p.output = (w0 >> 8) as u8;
                p.rotation = (w0 >> 16) as u8 & 3;
                p.block = (w0 >> 24) as u8 & 1;
                p.line_width = w1 as u16;
                p.lines = (w1 >> 16) as u16;
                p.coeff = standard_coefficients(w2 as u8 & 3);
                p.alpha = (w2 >> 16) as u16;
            }
            // PingProcess
            0x002A => {
                r.push(0);
            }
            // DriverInitialize / DriverFinalize
            0x002B | 0x002C => {}
            // GetPackageParameter (the standard coefficient is not kept:
            // reported as the one the coefficients match, else 0).
            0x002D => {
                let std = (0..4u8)
                    .find(|&i| standard_coefficients(i) == p.coeff)
                    .unwrap_or(0);
                r.push(
                    p.input as u32
                        | (p.output as u32) << 8
                        | (p.rotation as u32) << 16
                        | (p.block as u32) << 24,
                );
                r.push(p.line_width as u32 | (p.lines as u32) << 16);
                r.push(std as u32 | (p.alpha as u32) << 16);
            }
            _ => return None,
        }
        Some(r)
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn save(&self, w: &mut Writer, _k: &crate::n3ds::kernel::state::Kernel) {
        let p = &self.params;
        for v in [p.input, p.output, p.rotation, p.block] {
            w.u8(v);
        }
        w.u16(p.line_width);
        w.u16(p.lines);
        w.u16s(&p.coeff);
        w.u16(p.alpha);
        for d in [
            &self.send_y,
            &self.send_u,
            &self.send_v,
            &self.send_yuyv,
            &self.receive,
        ] {
            w.u32(d.addr);
            w.u32(d.size);
            w.u16(d.unit as u16);
            w.u16(d.gap as u16);
        }
        w.bool(self.transfer_end_irq);
        w.bool(self.spacial_dither);
        w.bool(self.temporal_dither);
        w.u32s(&self.dither_weights);
        write_obj(w, self.done);
        w.u64(self.conversions);
    }

    fn load(
        &mut self,
        r: &mut Reader,
        _k: &crate::n3ds::kernel::state::Kernel,
    ) -> aruan_snap::Result<()> {
        let p = &mut self.params;
        p.input = r.u8()?;
        p.output = r.u8()?;
        p.rotation = r.u8()?;
        p.block = r.u8()?;
        p.line_width = r.u16()?;
        p.lines = r.u16()?;
        r.u16s_into(&mut p.coeff)?;
        p.alpha = r.u16()?;
        for d in [
            &mut self.send_y,
            &mut self.send_u,
            &mut self.send_v,
            &mut self.send_yuyv,
            &mut self.receive,
        ] {
            d.addr = r.u32()?;
            d.size = r.u32()?;
            d.unit = r.u16()? as i16;
            d.gap = r.u16()? as i16;
        }
        self.transfer_end_irq = r.bool()?;
        self.spacial_dither = r.bool()?;
        self.temporal_dither = r.bool()?;
        let dw = r.u32s()?;
        if dw.len() != 8 {
            return Err("savestate size mismatch".into());
        }
        self.dither_weights.copy_from_slice(&dw);
        self.done = read_obj(r)?;
        self.conversions = r.u64()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n3ds::kernel::gx::RecordingGx;
    use crate::n3ds::kernel::hle::testing::{call, scratch};
    use crate::n3ds::kernel::ipc::{Out, header};
    use crate::n3ds::kernel::object::KObject;
    use crate::n3ds::kernel::state::Kernel;

    #[test]
    fn standard_tables_follow_the_equations() {
        let c = standard_coefficients(0);
        assert_eq!(c[0], 256, "Y_A = 1.0");
        assert_eq!(c[1], 359, "R_V = 1.402");
        assert_eq!(c[4], 454, "B_U = 1.772");
        // Mid grey stays grey, extremes stay extremes (full range).
        assert_eq!(yuv_to_rgb(&c, 128, 128, 128), (128, 128, 128));
        assert_eq!(yuv_to_rgb(&c, 255, 128, 128), (255, 255, 255));
        assert_eq!(yuv_to_rgb(&c, 0, 128, 128), (0, 0, 0));
        // Pure red in BT.601: Y 76, U 85, V 255.
        let (r, g, b) = yuv_to_rgb(&c, 76, 85, 255);
        assert!(r >= 253 && g <= 2 && b <= 2, "{r} {g} {b}");
        // Studio range: 16 -> black, 235 -> white.
        for i in [2, 3] {
            let c = standard_coefficients(i);
            assert_eq!(yuv_to_rgb(&c, 16, 128, 128), (0, 0, 0), "table {i}");
            assert_eq!(yuv_to_rgb(&c, 235, 128, 128), (255, 255, 255), "table {i}");
        }
        // BT.709 green (full range): Y 182, U 30, V 12.
        let (r, g, b) = yuv_to_rgb(&standard_coefficients(1), 182, 30, 12);
        assert!(r <= 3 && g >= 252 && b <= 3, "{r} {g} {b}");
    }

    #[test]
    fn morton_order_of_a_tile() {
        let order: Vec<usize> = (0..4).map(|i| morton8(i & 1, i >> 1)).collect();
        assert_eq!(order, [0, 1, 2, 3]);
        assert_eq!(morton8(2, 0), 4);
        assert_eq!(morton8(0, 2), 8);
        assert_eq!(morton8(7, 7), 63);
        let mut seen = [false; 64];
        for y in 0..8 {
            for x in 0..8 {
                seen[morton8(x, y)] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    /// A 16x8 picture whose Y = x + 16 * y, U = V = 128 (greys).
    fn grey_ramp(p: &Params) -> Planes {
        let y: Vec<u8> = (0..128).map(|i| i as u8).collect();
        let (_, cs) = p.plane_sizes();
        Planes::Indiv(y, vec![128; cs], vec![128; cs])
    }

    fn params(output: u8, block: u8, rotation: u8) -> Params {
        Params {
            input: input::YUV422_INDIV_8,
            output,
            rotation,
            block,
            line_width: 16,
            lines: 8,
            ..Default::default()
        }
    }

    #[test]
    fn line_and_block_output_order() {
        let p = params(output::RGB_24, 0, 0);
        let out = p.convert(&grey_ramp(&p));
        assert_eq!(out.len(), 16 * 8 * 3);
        // Line order: pixel (x, y) at (y * 16 + x) * 3.
        assert_eq!(out[(3 * 16 + 5) * 3], 3 * 16 + 5);
        let p = params(output::RGB_24, 1, 0);
        let out = p.convert(&grey_ramp(&p));
        // Block order: tile (1, 0), pixel (2, 1) -> 64 + morton(2, 1) = 64 + 6.
        assert_eq!(out[(64 + 6) * 3], (16 + 10) as u8);
        assert_eq!(out[0], 0);
        assert_eq!(out[3], 1, "second pixel of the first tile is (1, 0)");
        assert_eq!(out[2 * 3], 16, "third is (0, 1)");
    }

    #[test]
    fn output_formats_and_rotation() {
        let mut p = params(output::RGB_32, 0, 0);
        p.alpha = 0x80;
        let out = p.convert(&grey_ramp(&p));
        assert_eq!(&out[4 * 7..4 * 8], &[0x80, 7, 7, 7], "A B G R bytes");
        // 565 / 5551 of white.
        let white = Planes::Indiv(vec![255; 128], vec![128; 64], vec![128; 64]);
        assert_eq!(
            &params(output::RGB_16_565, 0, 0).convert(&white)[..2],
            &[0xFF, 0xFF]
        );
        let mut q = params(output::RGB_16_555, 0, 0);
        q.alpha = 0;
        assert_eq!(&q.convert(&white)[..2], &[0xFE, 0xFF], "alpha bit clear");
        // 90 degrees clockwise: 8x16, first row = the input's first
        // column read bottom-up.
        let p = params(output::RGB_24, 0, 1);
        let out = p.convert(&grey_ramp(&p));
        assert_eq!(out.len(), 8 * 16 * 3);
        assert_eq!(out[0], 7 * 16, "top-left = input bottom-left");
        assert_eq!(out[7 * 3], 0, "top-right = input top-left");
        let p = params(output::RGB_24, 0, 2);
        assert_eq!(p.convert(&grey_ramp(&p))[0], 127, "180 degrees");
        let p = params(output::RGB_24, 0, 3);
        assert_eq!(
            p.convert(&grey_ramp(&p))[0],
            15,
            "270: top-left = input top-right"
        );
    }

    #[test]
    fn chroma_layouts() {
        // 420: one U/V row serves two lines; batch YUYV pairs.
        let mut p = params(output::RGB_24, 0, 0);
        p.input = input::YUV420_INDIV_8;
        p.coeff = standard_coefficients(0);
        assert_eq!(p.plane_sizes(), (128, 32));
        let mut v = vec![128u8; 32];
        v[8] = 255; // chroma row 1 = lines 2..3, column 0 = pixels 0..1
        let out = p.convert(&Planes::Indiv(vec![128; 128], vec![128; 32], v));
        let red = |x: usize, y: usize| out[(y * 16 + x) * 3 + 2];
        assert!(red(0, 2) > 200 && red(1, 3) > 200 && red(2, 2) == 128 && red(0, 1) == 128);
        p.input = input::YUV422_BATCH;
        assert_eq!(p.plane_sizes(), (256, 0));
        let mut yuyv = vec![128u8; 256];
        yuyv[2 * 2 + 3] = 255; // V of pixels 2..3 on line 0
        let out = p.convert(&Planes::Yuyv(yuyv));
        assert!(out[2 * 3 + 2] > 200 && out[3 * 3 + 2] > 200 && out[2] == 128);
    }

    #[test]
    fn transfer_units_and_gaps() {
        let mut k = Kernel::new(false, 0);
        let a = scratch(&mut k, 0x1000);
        k.mem.write_bytes(a, &[1, 2, 9, 9, 3, 4, 9, 9, 5, 6]);
        let d = Dma {
            addr: a,
            size: 6,
            unit: 2,
            gap: 2,
        };
        assert_eq!(d.gather(&k.mem, 6), [1, 2, 3, 4, 5, 6]);
        assert_eq!(
            d.gather(&k.mem, 8),
            [1, 2, 3, 4, 5, 6, 0, 0],
            "past size: zeros"
        );
        let o = Dma {
            addr: a + 0x100,
            size: 4,
            unit: 1,
            gap: 3,
        };
        o.scatter(&mut k.mem, &[7, 8, 9, 10, 11]);
        let got = k.mem.read_vec(a + 0x100, 16).unwrap();
        assert_eq!(got, [7, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0]);
    }

    #[test]
    fn service_converts_into_the_destination() {
        let mut k = Kernel::new(false, 0);
        let mut gx = RecordingGx::default();
        let mut s = Y2r::default();
        let buf = scratch(&mut k, 0x4000);
        let (ya, ua, va, dst) = (buf, buf + 0x400, buf + 0x800, buf + 0x1000);
        k.mem.write_bytes(ya, &[200; 128]);
        k.mem.write_bytes(ua, &[128; 64]);
        k.mem.write_bytes(va, &[128; 64]);
        let set = |s: &mut Y2r, k: &mut Kernel, gx: &mut RecordingGx, cmd: u16, v: u32| {
            call(s, k, gx, 0, &[header(cmd, 1, 0), v]);
        };
        set(&mut s, &mut k, &mut gx, 0x01, input::YUV422_INDIV_8 as u32);
        set(&mut s, &mut k, &mut gx, 0x03, output::RGB_32 as u32);
        set(&mut s, &mut k, &mut gx, 0x07, 1);
        set(&mut s, &mut k, &mut gx, 0x0D, 1);
        set(&mut s, &mut k, &mut gx, 0x1A, 16);
        set(&mut s, &mut k, &mut gx, 0x1C, 8);
        set(&mut s, &mut k, &mut gx, 0x20, 0);
        set(&mut s, &mut k, &mut gx, 0x22, 0xFF);
        for (cmd, addr, size, unit) in [
            (0x10, ya, 128, 16),
            (0x11, ua, 64, 8),
            (0x12, va, 64, 8),
            (0x18, dst, 512, 512),
        ] {
            call(
                &mut s,
                &mut k,
                &mut gx,
                0,
                &[header(cmd, 4, 2), addr, size, unit, 0, 0, 0xFFFF_8001],
            );
        }
        let r = call(&mut s, &mut k, &mut gx, 0, &[header(0x0F, 0, 0)]);
        let Out::Copy(ev) = &r.translate[0] else {
            panic!("event handle")
        };
        let ev = ev[0];
        call(&mut s, &mut k, &mut gx, 0, &[header(0x26, 0, 0)]);
        assert_eq!(s.conversions, 1);
        let px = k.mem.read_vec(dst, 512).unwrap();
        assert!(px.chunks(4).all(|p| p == [0xFF, 200, 200, 200]));
        assert!(
            matches!(k.objects.get_mut(ev), Some(KObject::Event(e)) if e.signaled),
            "transfer end signalled"
        );
        // Package parameter round trip.
        call(
            &mut s,
            &mut k,
            &mut gx,
            0,
            &[
                header(0x29, 3, 0),
                4 | 1 << 8 | 2 << 16 | 1 << 24,
                64 | 32 << 16,
                3 | 0x40 << 16,
            ],
        );
        let r = call(&mut s, &mut k, &mut gx, 0, &[header(0x2D, 0, 0)]);
        assert_eq!(
            r.normal,
            vec![
                0,
                4 | 1 << 8 | 2 << 16 | 1 << 24,
                64 | 32 << 16,
                3 | 0x40 << 16
            ]
        );
    }
}
