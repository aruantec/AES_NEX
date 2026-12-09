//! Register report and debug pictures.

use super::{ObjPx, Ppu, Px};
use std::fmt::Write as _;

impl Ppu {
    /// Every register, the mode and the layer configuration.
    pub fn debug_report(&self) -> String {
        let mut s = String::new();
        let mode = self.bgmode & 7;
        let _ = writeln!(
            s,
            "INIDISP forced_blank={} brightness={}  line={} x={} vblank={} field={}",
            self.forced_blank,
            self.brightness,
            self.cur_line,
            self.cur_x,
            self.in_vblank,
            self.field as u8
        );
        let _ = writeln!(
            s,
            "BGMODE ${:02X}: mode {} bg3_prio={} tile16=[{}{}{}{}]  MOSAIC ${:02X} (size {}, bgs {:04b})",
            self.bgmode,
            mode,
            self.bgmode >> 3 & 1,
            self.bgmode >> 4 & 1,
            self.bgmode >> 5 & 1,
            self.bgmode >> 6 & 1,
            self.bgmode >> 7 & 1,
            self.mosaic,
            (self.mosaic >> 4) + 1,
            self.mosaic & 15
        );
        for n in 0..4 {
            let sc = self.bg_sc[n];
            let _ = writeln!(
                s,
                "BG{} SC=${:02X} (map ${:04X} {}x{}) chr ${:04X} hofs={} vofs={}",
                n + 1,
                sc,
                (sc as u16 & 0xFC) << 8,
                if sc & 1 != 0 { 64 } else { 32 },
                if sc & 2 != 0 { 64 } else { 32 },
                (((self.bg_nba[n >> 1] >> (4 * (n & 1))) & 15) as u16) << 12,
                self.bg_hofs[n],
                self.bg_vofs[n]
            );
        }
        let _ = writeln!(
            s,
            "M7SEL ${:02X} A={} B={} C={} D={} X={} Y={} HOFS={} VOFS={}",
            self.m7sel,
            self.m7[0],
            self.m7[1],
            self.m7[2],
            self.m7[3],
            self.m7x,
            self.m7y,
            self.m7hofs,
            self.m7vofs
        );
        let _ = writeln!(
            s,
            "OBSEL ${:02X} (sizes {:?}, base ${:04X}, gap {})  OAMADD ${:03X} prio={} addr=${:03X}",
            self.obsel,
            super::render::OBJ_SIZES[(self.obsel >> 5) as usize],
            ((self.obsel & 7) as u16) << 13,
            (self.obsel >> 3) & 3,
            self.oam_reload,
            self.oam_prio,
            self.oam_addr
        );
        let _ = writeln!(
            s,
            "VMAIN ${:02X} VMADD ${:04X} buf ${:04X}  CGADD ${:02X}",
            self.vmain, self.vaddr, self.vbuf, self.cg_addr
        );
        let _ = writeln!(
            s,
            "TM ${:02X} TS ${:02X} TMW ${:02X} TSW ${:02X}  W12SEL ${:02X} W34SEL ${:02X} WOBJSEL ${:02X} WBGLOG ${:02X} WOBJLOG ${:02X}",
            self.tm,
            self.ts,
            self.tmw,
            self.tsw,
            self.wsel[0],
            self.wsel[1],
            self.wsel[2],
            self.wbglog,
            self.wobjlog
        );
        let _ = writeln!(
            s,
            "WH0-3 {} {} {} {}  CGWSEL ${:02X} CGADSUB ${:02X} COLDATA ${:04X}  SETINI ${:02X}",
            self.wh[0],
            self.wh[1],
            self.wh[2],
            self.wh[3],
            self.cgwsel,
            self.cgadsub,
            self.fixed,
            self.setini
        );
        let _ = writeln!(
            s,
            "MPY {:06X}  latch H={} V={} flag={}  range_over={} time_over={}  frame {}x{}",
            self.mpy & 0xFF_FFFF,
            self.hlatch,
            self.vlatch,
            self.latched,
            self.range_over,
            self.time_over,
            self.frame_w,
            self.frame_h
        );
        s
    }

    /// Each BG alone, OBJ alone, the VRAM tile sheet and CGRAM — all
    /// with the current register state (no mid-frame changes).
    pub fn debug_views(&mut self) -> Vec<(&'static str, usize, usize, Vec<u32>)> {
        let saved_line = (self.cur_line, self.cur_x, self.line_active, self.mos_line);
        let saved_flags = (self.range_over, self.time_over);
        let saved_bg = self.bg_buf.clone();
        let saved_obj = self.obj_line.clone();
        let h = self.visible_lines() as usize;
        let names = ["bg1", "bg2", "bg3", "bg4"];
        let mut out = Vec::new();
        let full = |c: u16| {
            let e = |v: u16| ((v << 3) | (v >> 2)) as u32;
            e(c & 31) << 16 | e((c >> 5) & 31) << 8 | e((c >> 10) & 31)
        };
        let hires = matches!(self.bgmode & 7, 5 | 6);
        let w = if hires { 512 } else { 256 };
        for n in 0..self.bg_count() {
            let mut pix = vec![0u32; w * h];
            for y in 0..h {
                self.cur_line = y as u16 + 1;
                self.mos_line = self.cur_line;
                self.render_bg_layer(n, 0, 256);
                for x in 0..w {
                    let p: Px = self.bg_buf[n][x];
                    pix[y * w + x] = if p.z == 0 { 0 } else { full(p.color) };
                }
            }
            out.push((names[n], w, h, pix));
        }
        let mut pix = vec![0u32; 256 * h];
        for y in 0..h {
            self.eval_obj(y as u16 + 1);
            for x in 0..256 {
                let o: ObjPx = self.obj_line[x];
                if o.opaque {
                    pix[y * 256 + x] = full(self.cgram[o.cg as usize]);
                }
            }
        }
        out.push(("obj", 256, h, pix));
        // 4bpp tile sheet, 32 tiles wide, grey ramp.
        let (tw, th) = (32 * 8, 64 * 8);
        let mut pix = vec![0u32; tw * th];
        for t in 0..2048 {
            let (tx, ty) = ((t % 32) * 8, (t / 32) * 8);
            for r in 0..8 {
                let row = self.decode_row(t * 16 + r, 4);
                for (c, &i) in row.iter().enumerate() {
                    let g = i as u32 * 17;
                    pix[(ty + r) * tw + tx + c] = g << 16 | g << 8 | g;
                }
            }
        }
        out.push(("vram", tw, th, pix));
        let mut pix = vec![0u32; 128 * 128];
        for (i, &c) in self.cgram.iter().enumerate() {
            let (cx, cy) = ((i % 16) * 8, (i / 16) * 8);
            for y in 0..8 {
                for x in 0..8 {
                    pix[(cy + y) * 128 + cx + x] = full(c);
                }
            }
        }
        out.push(("cgram", 128, 128, pix));
        (self.cur_line, self.cur_x, self.line_active, self.mos_line) = saved_line;
        (self.range_over, self.time_over) = saved_flags;
        self.bg_buf = saved_bg;
        self.obj_line = saved_obj;
        out
    }
}
