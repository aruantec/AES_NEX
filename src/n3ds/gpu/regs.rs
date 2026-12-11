//! Internal register ids (3dbrew "GPU/Internal Registers").

pub const NUM_REGS: usize = 0x300;

pub const FINALIZE: usize = 0x010;

pub const FACECULLING_CONFIG: usize = 0x040;
pub const VIEWPORT_WIDTH: usize = 0x041;
pub const VIEWPORT_HEIGHT: usize = 0x043;
pub const FRAGOP_CLIP: usize = 0x047;
pub const FRAGOP_CLIP_DATA0: usize = 0x048;
pub const DEPTHMAP_ENABLE: usize = 0x04C;
pub const DEPTHMAP_SCALE: usize = 0x04D;
pub const DEPTHMAP_OFFSET: usize = 0x04E;
pub const SH_OUTMAP_TOTAL: usize = 0x04F;
pub const SH_OUTMAP_O0: usize = 0x050;
pub const FLAT_SHADING: usize = 0x058;
pub const RASTER_PIXEL_MASK: usize = 0x060;
pub const EARLYDEPTH_CLEAR: usize = 0x063;
pub const TEXUNIT_LOD_ENABLE: usize = 0x064;
pub const SCISSORTEST_MODE: usize = 0x065;
pub const SCISSORTEST_POS: usize = 0x066;
pub const SCISSORTEST_DIM: usize = 0x067;
pub const VIEWPORT_XY: usize = 0x068;
pub const DEPTHMAP_MODE: usize = 0x06D;

pub const TEXUNIT_CONFIG: usize = 0x080;
/// Base of each regular texture unit's block: border, dim, param, lod,
/// addr (addr1..6 for unit 0), shadow (unit 0), type.
pub const TEXUNIT_BASE: [usize; 3] = [0x081, 0x091, 0x099];
pub const TEX0_SHADOW: usize = 0x08B;
pub const TEX0_TYPE: usize = 0x08E;
pub const TEX1_TYPE: usize = 0x096;
pub const TEX2_TYPE: usize = 0x09E;
pub const LIGHTING_ENABLE0: usize = 0x08F;
pub const PROCTEX0: usize = 0x0A8;
pub const PROCTEX_LUT: usize = 0x0AF;
pub const PROCTEX_LUT_DATA0: usize = 0x0B0;

/// TEXENV stage register blocks (source, operand, combiner, color, scale).
pub const TEXENV_BASE: [usize; 6] = [0x0C0, 0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8];
pub const TEXENV_UPDATE_BUFFER: usize = 0x0E0;
pub const FOG_COLOR: usize = 0x0E1;
pub const FOG_LINEAR_SLOPE: usize = 0x0E2;
pub const FOG_LINEAR_OFFSET: usize = 0x0E3;
pub const FOG_LUT_INDEX: usize = 0x0E6;
pub const FOG_LUT_DATA0: usize = 0x0E8;
pub const TEXENV_BUFFER_COLOR: usize = 0x0FD;

pub const COLOR_OPERATION: usize = 0x100;
pub const BLEND_FUNC: usize = 0x101;
pub const LOGIC_OP: usize = 0x102;
pub const BLEND_COLOR: usize = 0x103;
pub const FRAGOP_ALPHA_TEST: usize = 0x104;
pub const STENCIL_TEST: usize = 0x105;
pub const STENCIL_OP: usize = 0x106;
pub const DEPTH_COLOR_MASK: usize = 0x107;
pub const FRAMEBUFFER_INVALIDATE: usize = 0x110;
pub const FRAMEBUFFER_FLUSH: usize = 0x111;
pub const COLORBUFFER_READ: usize = 0x112;
pub const COLORBUFFER_WRITE: usize = 0x113;
pub const DEPTHBUFFER_READ: usize = 0x114;
pub const DEPTHBUFFER_WRITE: usize = 0x115;
pub const DEPTHBUFFER_FORMAT: usize = 0x116;
pub const COLORBUFFER_FORMAT: usize = 0x117;
pub const FRAMEBUFFER_BLOCK32: usize = 0x11B;
pub const DEPTHBUFFER_LOC: usize = 0x11C;
pub const COLORBUFFER_LOC: usize = 0x11D;
pub const FRAMEBUFFER_DIM: usize = 0x11E;
pub const GAS_LUT_INDEX: usize = 0x123;
pub const GAS_LUT_DATA: usize = 0x124;
pub const FRAGOP_SHADOW: usize = 0x130;

pub const LIGHT0: usize = 0x140;
pub const LIGHTING_AMBIENT: usize = 0x1C0;
pub const LIGHTING_NUM_LIGHTS: usize = 0x1C2;
pub const LIGHTING_CONFIG0: usize = 0x1C3;
pub const LIGHTING_CONFIG1: usize = 0x1C4;
pub const LIGHTING_LUT_INDEX: usize = 0x1C5;
pub const LIGHTING_ENABLE1: usize = 0x1C6;
pub const LIGHTING_LUT_DATA0: usize = 0x1C8;
pub const LIGHTING_LUTINPUT_ABS: usize = 0x1D0;
pub const LIGHTING_LUTINPUT_SELECT: usize = 0x1D1;
pub const LIGHTING_LUTINPUT_SCALE: usize = 0x1D2;
pub const LIGHTING_LIGHT_PERMUTATION: usize = 0x1D9;

pub const ATTRIBBUFFERS_LOC: usize = 0x200;
pub const ATTRIBBUFFERS_FORMAT_LOW: usize = 0x201;
pub const ATTRIBBUFFERS_FORMAT_HIGH: usize = 0x202;
pub const ATTRIBBUFFER0_OFFSET: usize = 0x203;
pub const INDEXBUFFER_CONFIG: usize = 0x227;
pub const NUMVERTICES: usize = 0x228;
pub const GEOSTAGE_CONFIG: usize = 0x229;
pub const VERTEX_OFFSET: usize = 0x22A;
pub const DRAWARRAYS: usize = 0x22E;
pub const DRAWELEMENTS: usize = 0x22F;
pub const VTX_FUNC: usize = 0x231;
pub const FIXEDATTRIB_INDEX: usize = 0x232;
pub const FIXEDATTRIB_DATA0: usize = 0x233;
pub const FIXEDATTRIB_DATA2: usize = 0x235;
pub const CMDBUF_SIZE0: usize = 0x238;
pub const CMDBUF_SIZE1: usize = 0x239;
pub const CMDBUF_ADDR0: usize = 0x23A;
pub const CMDBUF_ADDR1: usize = 0x23B;
pub const CMDBUF_JUMP0: usize = 0x23C;
pub const CMDBUF_JUMP1: usize = 0x23D;
pub const VSH_NUM_ATTR: usize = 0x242;
pub const VSH_COM_MODE: usize = 0x244;
pub const START_DRAW_FUNC0: usize = 0x245;
pub const GSH_MISC0: usize = 0x252;
pub const GEOSTAGE_CONFIG2: usize = 0x253;
pub const PRIMITIVE_CONFIG: usize = 0x25E;
pub const RESTART_PRIMITIVE: usize = 0x25F;

/// Shader unit register blocks: geometry at 0x280, vertex at 0x2B0.
pub const GSH_BASE: usize = 0x280;
pub const VSH_BASE: usize = 0x2B0;
// Offsets inside a shader block.
pub const SH_BOOLUNIFORM: usize = 0x00;
pub const SH_INTUNIFORM: usize = 0x01;
pub const SH_INPUTBUFFER_CONFIG: usize = 0x09;
pub const SH_ENTRYPOINT: usize = 0x0A;
pub const SH_PERMUTATION_LOW: usize = 0x0B;
pub const SH_PERMUTATION_HIGH: usize = 0x0C;
pub const SH_OUTMAP_MASK: usize = 0x0D;
pub const SH_CODETRANSFER_END: usize = 0x0F;
pub const SH_FLOATUNIFORM_INDEX: usize = 0x10;
pub const SH_FLOATUNIFORM_DATA: usize = 0x11; // ..=0x18
pub const SH_CODETRANSFER_INDEX: usize = 0x1B;
pub const SH_CODETRANSFER_DATA: usize = 0x1C; // ..=0x23
pub const SH_OPDESCS_INDEX: usize = 0x25;
pub const SH_OPDESCS_DATA: usize = 0x26; // ..=0x2D

/// Bits `lo..=hi` of `v`.
#[inline]
pub fn bits(v: u32, lo: u32, hi: u32) -> u32 {
    (v >> lo) & (((1u64 << (hi - lo + 1)) - 1) as u32)
}

/// Expands the 4-bit byte-enable mask of a command header.
#[inline]
pub fn byte_mask(m: u32) -> u32 {
    let mut out = 0;
    for i in 0..4 {
        if m & (1 << i) != 0 {
            out |= 0xFF << (i * 8);
        }
    }
    out
}
