// SPDX-License-Identifier: Apache-2.0
//! nanoWall Talon NPU path (RK3588). Matmul runs as a 1x1 int8 convolution (docs/rknpu.md).
//! Register sequence follows Mesa's rocket driver (MIT); the ABI is the vendor rknpu 0.9.8 DRM driver.

pub mod dev;
// Only the aarch64 attention path calls it.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub mod gemm;
pub mod linear;
pub mod linear4;
pub mod regs;

use anyhow::{bail, Result};
use dev::{Buffer, Device, Submit, Task};
use regs::*;
use std::time::Instant;

const CBUF_BANKS: u32 = 12;
const CBUF_ENTRIES_PER_BANK: u32 = 256;
const CBUF_ENTRY_SIZE: u32 = 128;

fn f(field: Field, v: u32) -> u32 {
    let (lo, hi) = field;
    let width = hi - lo + 1;
    let mask = if width == 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    (v & mask) << lo
}

struct Cmd(Vec<u64>);

impl Cmd {
    fn raw(&mut self, target: u32, reg: u16, value: u32) {
        self.0
            .push(((target as u64) << 48) | ((value as u64) << 16) | reg as u64);
    }
    fn emit(&mut self, r: Reg, value: u32) {
        self.raw(r.1, r.0, value);
    }
}

/// Shape of one matmul task: Y[M,N] = X[M,K] * W[N,K]^T, tokens laid out as a W x H image.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub w: u32,
    pub h: u32,
    /// int4 x int4 datapath (CNA/CORE precision 6): nibble input [K/32][M][32], weights [N/64][K/32][64][32].
    pub int4: bool,
}

impl Shape {
    pub fn new(m: u32, k: u32, n: u32, w: u32) -> Result<Self> {
        if k % 32 != 0 || n % 32 != 0 || m % w != 0 {
            bail!("need K%32==0, N%32==0, M%W==0 (M={m} K={k} N={n} W={w})");
        }
        Ok(Shape {
            m,
            k,
            n,
            w,
            h: m / w,
            int4: false,
        })
    }
    pub fn new4(m: u32, k: u32, n: u32, w: u32) -> Result<Self> {
        if k % 32 != 0 || n % 64 != 0 || m % w != 0 {
            bail!("int4 needs K%32==0, N%64==0, M%W==0 (M={m} K={k} N={n} W={w})");
        }
        Ok(Shape {
            m,
            k,
            n,
            w,
            h: m / w,
            int4: true,
        })
    }
    pub fn in_bytes(&self) -> usize {
        (self.k * self.m) as usize >> self.int4 as u32
    }
    pub fn w_bytes(&self) -> usize {
        (self.k * self.n) as usize >> self.int4 as u32
    }
    pub fn out_bytes(&self, elem: u32) -> usize {
        (self.n * self.m * elem) as usize
    }
    pub fn banks(&self) -> Result<(u32, u32)> {
        if self.int4 || std::env::var_os("TALON_STREAM_W").is_some() {
            // Feature data resident, weights streamed through the remaining banks.
            let in_banks = (self.in_bytes() as u32)
                .div_ceil(CBUF_ENTRY_SIZE * CBUF_ENTRIES_PER_BANK)
                .max(1);
            if in_banks > CBUF_BANKS - 1 {
                bail!("shape {self:?} input needs {in_banks} CBUF banks; tile it");
            }
            return Ok((in_banks, CBUF_BANKS - in_banks));
        }
        let total_c = self.k / 16;
        let int_c = (total_c / 8) * self.w;
        let last = total_c % 8;
        let frac = if last == 3 {
            self.w
        } else {
            (last * self.w).div_ceil(8)
        };
        let per_slice = int_c + frac;
        let in_banks = (per_slice * self.h).div_ceil(CBUF_ENTRIES_PER_BANK);
        let w_banks = (self.k * self.n)
            .div_ceil(CBUF_ENTRY_SIZE)
            .div_ceil(CBUF_ENTRIES_PER_BANK)
            + 1;
        if in_banks + w_banks > CBUF_BANKS {
            bail!("shape {self:?} needs {in_banks}+{w_banks} CBUF banks > 12; tile it");
        }
        Ok((in_banks, CBUF_BANKS - in_banks))
    }
}

/// Knobs probed on hardware beyond Mesa's int8 setup.
#[derive(Clone, Copy, Debug)]
pub struct OutCfg {
    pub cvt_offset: u32,
    pub cvt_scale: u32,
    pub cvt_shift: u32,
    pub out_precision: u32,
    pub proc_precision: u32,
    pub output_mode: u32,
    pub fp32tofp16: bool,
    /// Probe overrides (None = Mesa value).
    pub wdma_ch: Option<u32>,
    pub size_c: u32,
    pub surf_add: Option<u32>,
    pub surf_len: u32,
    pub cube_ch: Option<u32>,
    pub rdma_ch: Option<u32>,
    pub dpu_proc: u32,
    pub dpu_in: u32,
    pub size_e: u32,
    pub bs_bypass: bool,
    pub od_bypass: bool,
}

impl OutCfg {
    /// Mesa's per-tensor requant for a real ratio r = s_in*s_w/s_out (int8 out).
    pub fn int8(r: f32) -> Self {
        let bits = r.to_bits();
        let shift = 127 + 31 - 32 - (bits >> 23) as i32 + 16;
        let mut scale = ((bits >> 9) & 0x7fff) + 1;
        if scale < 1 << 14 {
            scale |= 1 << 14;
        }
        OutCfg {
            cvt_offset: 0,
            cvt_scale: scale,
            cvt_shift: (shift - 1) as u32,
            out_precision: 0,
            proc_precision: 0,
            output_mode: 2,
            fp32tofp16: false,
            wdma_ch: None,
            size_c: 0,
            surf_add: None,
            surf_len: 0,
            cube_ch: None,
            rdma_ch: None,
            dpu_proc: 0,
            dpu_in: 0,
            size_e: 1,
            bs_bypass: false,
            od_bypass: false,
        }
    }
}

impl OutCfg {
    /// Raw int32 accumulator written as fp32 (verified on an RK3588S): OUT_PRECISION=5, identity
    /// OUT_CVT, BS_OW_CFG.SIZE_E=7 (8 four-channel atoms per 32-channel group), SURFACE_ADD = 8 surfaces.
    /// Output layout [N/4][M][4] f32. Exact while |acc| < 2^24.
    pub fn acc_fp32(s: &Shape) -> Self {
        let mut o = OutCfg::int8(1.0);
        o.cvt_scale = 1;
        o.cvt_shift = 0;
        o.out_precision = 5;
        o.size_e = 7;
        o.surf_add = Some(s.w * s.h * 8);
        o.bs_bypass = std::env::var_os("TALON_BS_ALU").is_none();
        o
    }

    /// int4 x int4 raw accumulator, int16 out [N/8][M][8] (bias stage bypassed).
    pub fn acc_i4(s: &Shape) -> Self {
        let mut o = OutCfg::acc_fp32(s);
        o.out_precision = 1;
        o.proc_precision = 6;
        o.dpu_in = 6;
        o.dpu_proc = 6;
        o.bs_bypass = true;
        o.od_bypass = true;
        o
    }
}

pub struct Addrs {
    pub input: u32,
    pub weights: u32,
    pub bias: u32,
    pub output: u32,
}

/// Register list for one 1x1-conv task (words before the 4-word tail), then the tail.
fn conv_regcmd(s: &Shape, a: &Addrs, o: &OutCfg) -> Result<(Vec<u64>, u32)> {
    let (in_banks, w_banks) = s.banks()?;
    let mut c = Cmd(Vec::with_capacity(128));
    let con0 = f(CNA_CBUF_CON0__WEIGHT_BANK, w_banks) | f(CNA_CBUF_CON0__DATA_BANK, in_banks);
    c.emit(CNA_CBUF_CON0, con0);
    c.emit(CNA_DCOMP_REGNUM, 0);
    c.emit(CNA_DCOMP_CTRL, 0);
    let con1 = if s.int4 {
        f(CNA_CONV_CON1__IN_PRECISION, 6) | f(CNA_CONV_CON1__PROC_PRECISION, 6)
    } else {
        0
    };
    c.emit(CNA_CONV_CON1, con1);
    let pp = 0xE; // POINTER_PP_MODE | EXECUTER_PP_EN | POINTER_PP_EN
    c.emit(DPU_S_POINTER, pp);
    c.emit(DPU_RDMA_RDMA_S_POINTER, pp);
    c.emit(CNA_CONV_CON1, con1);
    c.emit(CNA_CONV_CON2, f(CNA_CONV_CON2__FEATURE_GRAINS, 50 + 1 + 1));
    c.emit(
        CNA_CONV_CON3,
        f(CNA_CONV_CON3__CONV_X_STRIDE, 1) | f(CNA_CONV_CON3__CONV_Y_STRIDE, 1),
    );
    c.emit(
        CNA_DATA_SIZE0,
        f(CNA_DATA_SIZE0__DATAIN_WIDTH, s.w) | f(CNA_DATA_SIZE0__DATAIN_HEIGHT, s.h),
    );
    c.emit(
        CNA_DATA_SIZE1,
        f(CNA_DATA_SIZE1__DATAIN_CHANNEL_REAL, s.k - 1) | f(CNA_DATA_SIZE1__DATAIN_CHANNEL, s.k),
    );
    c.emit(CNA_DATA_SIZE2, f(CNA_DATA_SIZE2__DATAOUT_WIDTH, s.w));
    c.emit(
        CNA_DATA_SIZE3,
        f(CNA_DATA_SIZE3__DATAOUT_ATOMICS, s.w * s.h),
    );
    c.emit(CNA_WEIGHT_SIZE0, s.w_bytes() as u32);
    c.emit(CNA_WEIGHT_SIZE1, s.k >> s.int4 as u32);
    c.emit(
        CNA_WEIGHT_SIZE2,
        f(CNA_WEIGHT_SIZE2__WEIGHT_WIDTH, 1)
            | f(CNA_WEIGHT_SIZE2__WEIGHT_HEIGHT, 1)
            | f(CNA_WEIGHT_SIZE2__WEIGHT_KERNELS, s.n),
    );
    c.emit(CNA_CBUF_CON0, con0);
    let entries = if s.int4 {
        s.w * s.k.div_ceil(128)
    } else {
        (s.w * 2 * (s.k / 16)).div_ceil(8)
    };
    c.emit(CNA_CBUF_CON1, f(CNA_CBUF_CON1__DATA_ENTRIES, entries));
    c.emit(
        CNA_CVT_CON0,
        f(CNA_CVT_CON0__DATA_SIGN, 1)
            | f(CNA_CVT_CON0__CVT_TYPE, 1)
            | f(CNA_CVT_CON0__CVT_BYPASS, 1),
    );
    c.emit(CNA_CVT_CON1, f(CNA_CVT_CON1__CVT_SCALE0, 1));
    c.emit(CNA_CVT_CON2, f(CNA_CVT_CON2__CVT_SCALE1, 1));
    c.emit(CNA_CVT_CON3, f(CNA_CVT_CON3__CVT_SCALE2, 1));
    c.emit(CNA_CVT_CON4, f(CNA_CVT_CON4__CVT_SCALE3, 1));
    c.emit(CNA_FC_CON0, 0);
    c.emit(CNA_FC_CON1, 0);
    c.emit(CNA_PAD_CON0, 0);
    c.emit(CNA_FEATURE_DATA_ADDR, a.input);
    c.emit(CNA_FC_CON2, 0);
    c.emit(
        CNA_DMA_CON0,
        f(CNA_DMA_CON0__WEIGHT_BURST_LEN, 15) | f(CNA_DMA_CON0__DATA_BURST_LEN, 15),
    );
    let line_stride = s.w * 16 / 4;
    let surf_stride = (line_stride as f32 * (s.h as f32 / 4.0 - 1.0)) as i32;
    c.emit(CNA_DMA_CON1, f(CNA_DMA_CON1__LINE_STRIDE, line_stride));
    c.emit(
        CNA_DMA_CON2,
        f(CNA_DMA_CON2__SURF_STRIDE, surf_stride as u32),
    );
    c.emit(
        CNA_FC_DATA_SIZE0,
        f(CNA_FC_DATA_SIZE0__DMA_WIDTH, s.w) | f(CNA_FC_DATA_SIZE0__DMA_HEIGHT, s.h),
    );
    c.emit(CNA_FC_DATA_SIZE1, f(CNA_FC_DATA_SIZE1__DMA_CHANNEL, s.k));
    c.emit(CNA_DCOMP_CTRL, 0);
    c.emit(CNA_DCOMP_REGNUM, 0);
    c.emit(CNA_DCOMP_ADDR0, a.weights);
    for r in [
        CNA_DCOMP_AMOUNT0,
        CNA_DCOMP_AMOUNT1,
        CNA_DCOMP_AMOUNT2,
        CNA_DCOMP_AMOUNT3,
        CNA_DCOMP_AMOUNT4,
        CNA_DCOMP_AMOUNT5,
        CNA_DCOMP_AMOUNT6,
        CNA_DCOMP_AMOUNT7,
        CNA_DCOMP_AMOUNT8,
        CNA_DCOMP_AMOUNT9,
        CNA_DCOMP_AMOUNT10,
        CNA_DCOMP_AMOUNT11,
        CNA_DCOMP_AMOUNT12,
        CNA_DCOMP_AMOUNT13,
        CNA_DCOMP_AMOUNT14,
        CNA_DCOMP_AMOUNT15,
    ] {
        c.emit(r, 0);
    }
    c.emit(CNA_CVT_CON5, 0);
    c.emit(CNA_PAD_CON1, 0);

    c.emit(
        CORE_MISC_CFG,
        f(CORE_MISC_CFG__QD_EN, 1) | f(CORE_MISC_CFG__PROC_PRECISION, o.proc_precision),
    );
    c.emit(
        CORE_DATAOUT_SIZE_0,
        f(CORE_DATAOUT_SIZE_0__DATAOUT_HEIGHT, s.h - 1)
            | f(CORE_DATAOUT_SIZE_0__DATAOUT_WIDTH, s.w - 1),
    );
    c.emit(
        CORE_DATAOUT_SIZE_1,
        f(CORE_DATAOUT_SIZE_1__DATAOUT_CHANNEL, s.n - 1),
    );
    c.emit(CORE_CLIP_TRUNCATE, 0);
    c.raw(CORE_MISC_CFG.1, 0x3030, 0);

    c.emit(
        DPU_FEATURE_MODE_CFG,
        f(DPU_FEATURE_MODE_CFG__BURST_LEN, 15)
            | f(DPU_FEATURE_MODE_CFG__OUTPUT_MODE, o.output_mode)
            | f(DPU_FEATURE_MODE_CFG__SURF_LEN, o.surf_len),
    );
    c.emit(
        DPU_DATA_FORMAT,
        f(DPU_DATA_FORMAT__OUT_PRECISION, o.out_precision)
            | f(DPU_DATA_FORMAT__IN_PRECISION, o.dpu_in)
            | f(DPU_DATA_FORMAT__PROC_PRECISION, o.dpu_proc),
    );
    c.emit(DPU_OFFSET_PEND, 0);
    c.emit(DPU_DST_BASE_ADDR, a.output);
    c.emit(
        DPU_DST_SURF_STRIDE,
        f(DPU_DST_SURF_STRIDE__DST_SURF_STRIDE, s.w * s.h),
    );
    c.emit(DPU_DATA_CUBE_WIDTH, f(DPU_DATA_CUBE_WIDTH__WIDTH, s.w - 1));
    c.emit(
        DPU_DATA_CUBE_HEIGHT,
        f(DPU_DATA_CUBE_HEIGHT__HEIGHT, s.h - 1),
    );
    c.emit(DPU_DATA_CUBE_NOTCH_ADDR, 0);
    c.emit(
        DPU_DATA_CUBE_CHANNEL,
        f(
            DPU_DATA_CUBE_CHANNEL__ORIG_CHANNEL,
            o.cube_ch.unwrap_or(s.n) - 1,
        ) | f(DPU_DATA_CUBE_CHANNEL__CHANNEL, o.cube_ch.unwrap_or(s.n) - 1),
    );
    let bs = if o.bs_bypass {
        f(DPU_BS_CFG__BS_BYPASS, 1)
            | f(DPU_BS_CFG__BS_ALU_BYPASS, 1)
            | f(DPU_BS_CFG__BS_MUL_BYPASS, 1)
            | f(DPU_BS_CFG__BS_RELU_BYPASS, 1)
    } else {
        f(DPU_BS_CFG__BS_ALU_ALGO, 2)
            | f(DPU_BS_CFG__BS_ALU_SRC, 1)
            | f(DPU_BS_CFG__BS_RELU_BYPASS, 1)
            | f(DPU_BS_CFG__BS_MUL_BYPASS, 1)
    };
    c.emit(DPU_BS_CFG, bs);
    c.emit(DPU_BS_ALU_CFG, 0);
    c.emit(DPU_BS_MUL_CFG, 0);
    c.emit(DPU_BS_RELUX_CMP_VALUE, 0);
    c.emit(
        DPU_BS_OW_CFG,
        f(DPU_BS_OW_CFG__SIZE_E_2, o.size_e)
            | f(DPU_BS_OW_CFG__SIZE_E_1, o.size_e)
            | f(DPU_BS_OW_CFG__SIZE_E_0, o.size_e)
            | f(DPU_BS_OW_CFG__OD_BYPASS, o.od_bypass as u32),
    );
    c.emit(DPU_BS_OW_OP, 0);
    c.emit(
        DPU_WDMA_SIZE_0,
        f(DPU_WDMA_SIZE_0__CHANNEL_WDMA, o.wdma_ch.unwrap_or(s.n) - 1)
            | f(DPU_WDMA_SIZE_0__SIZE_C_WDMA, o.size_c),
    );
    c.emit(
        DPU_WDMA_SIZE_1,
        f(DPU_WDMA_SIZE_1__HEIGHT_WDMA, s.h - 1) | f(DPU_WDMA_SIZE_1__WIDTH_WDMA, s.w - 1),
    );
    c.emit(
        DPU_BN_CFG,
        f(DPU_BN_CFG__BN_RELU_BYPASS, 1)
            | f(DPU_BN_CFG__BN_MUL_BYPASS, 1)
            | f(DPU_BN_CFG__BN_ALU_BYPASS, 1)
            | f(DPU_BN_CFG__BN_BYPASS, 1),
    );
    c.emit(DPU_BN_ALU_CFG, 0);
    c.emit(DPU_BN_MUL_CFG, 0);
    c.emit(DPU_BN_RELUX_CMP_VALUE, 0);
    c.emit(
        DPU_EW_CFG,
        f(DPU_EW_CFG__EW_RELU_BYPASS, 1)
            | f(DPU_EW_CFG__EW_OP_CVT_BYPASS, 1)
            | f(DPU_EW_CFG__EW_LUT_BYPASS, 1)
            | f(DPU_EW_CFG__EW_OP_BYPASS, 1)
            | f(DPU_EW_CFG__EW_BYPASS, 1),
    );
    c.emit(DPU_EW_CVT_OFFSET_VALUE, 0);
    c.emit(
        DPU_EW_CVT_SCALE_VALUE,
        f(DPU_EW_CVT_SCALE_VALUE__EW_OP_CVT_SCALE, 1),
    );
    c.emit(DPU_EW_RELUX_CMP_VALUE, 0);
    c.emit(DPU_OUT_CVT_OFFSET, o.cvt_offset);
    c.emit(
        DPU_OUT_CVT_SCALE,
        f(DPU_OUT_CVT_SCALE__OUT_CVT_SCALE, o.cvt_scale)
            | f(DPU_OUT_CVT_SCALE__FP32TOFP16_EN, o.fp32tofp16 as u32),
    );
    c.emit(
        DPU_OUT_CVT_SHIFT,
        f(DPU_OUT_CVT_SHIFT__OUT_CVT_SHIFT, o.cvt_shift),
    );
    for r in [
        DPU_EW_OP_VALUE_0,
        DPU_EW_OP_VALUE_1,
        DPU_EW_OP_VALUE_2,
        DPU_EW_OP_VALUE_3,
        DPU_EW_OP_VALUE_4,
        DPU_EW_OP_VALUE_5,
        DPU_EW_OP_VALUE_6,
        DPU_EW_OP_VALUE_7,
    ] {
        c.emit(r, 0);
    }
    c.emit(
        DPU_SURFACE_ADD,
        f(
            DPU_SURFACE_ADD__SURF_ADD,
            o.surf_add.unwrap_or(s.w * s.h * 2),
        ),
    );
    c.raw(DPU_S_POINTER.1, 0x40c4, 0);
    for r in [
        DPU_LUT_ACCESS_CFG,
        DPU_LUT_ACCESS_DATA,
        DPU_LUT_CFG,
        DPU_LUT_INFO,
        DPU_LUT_LE_START,
        DPU_LUT_LE_END,
        DPU_LUT_LO_START,
        DPU_LUT_LO_END,
        DPU_LUT_LE_SLOPE_SCALE,
        DPU_LUT_LE_SLOPE_SHIFT,
        DPU_LUT_LO_SLOPE_SCALE,
        DPU_LUT_LO_SLOPE_SHIFT,
    ] {
        c.emit(r, 0);
    }
    c.emit(
        DPU_RDMA_RDMA_DATA_CUBE_WIDTH,
        f(DPU_RDMA_RDMA_DATA_CUBE_WIDTH__WIDTH, s.w - 1),
    );
    c.emit(
        DPU_RDMA_RDMA_DATA_CUBE_HEIGHT,
        f(DPU_RDMA_RDMA_DATA_CUBE_HEIGHT__HEIGHT, s.h - 1),
    );
    c.emit(
        DPU_RDMA_RDMA_DATA_CUBE_CHANNEL,
        f(
            DPU_RDMA_RDMA_DATA_CUBE_CHANNEL__CHANNEL,
            o.rdma_ch.unwrap_or(s.n) - 1,
        ),
    );
    c.emit(DPU_RDMA_RDMA_SRC_BASE_ADDR, 0);
    // With the bias stage bypassed nothing consumes the bias stream: leave BRDMA off, or the unread
    // stream stalls a later task (int4 then int8 timed out on an RK3588S).
    c.emit(
        DPU_RDMA_RDMA_BRDMA_CFG,
        f(
            DPU_RDMA_RDMA_BRDMA_CFG__BRDMA_DATA_USE,
            (!o.bs_bypass) as u32,
        ),
    );
    c.emit(DPU_RDMA_RDMA_BS_BASE_ADDR, a.bias);
    c.emit(DPU_RDMA_RDMA_NRDMA_CFG, 0);
    c.emit(DPU_RDMA_RDMA_BN_BASE_ADDR, 0);
    c.emit(
        DPU_RDMA_RDMA_ERDMA_CFG,
        f(DPU_RDMA_RDMA_ERDMA_CFG__ERDMA_DISABLE, 1),
    );
    c.emit(DPU_RDMA_RDMA_EW_BASE_ADDR, 0);
    c.emit(DPU_RDMA_RDMA_EW_SURF_STRIDE, 0);
    c.emit(
        DPU_RDMA_RDMA_FEATURE_MODE_CFG,
        f(DPU_RDMA_RDMA_FEATURE_MODE_CFG__BURST_LEN, 15)
            | f(DPU_RDMA_RDMA_FEATURE_MODE_CFG__MRDMA_DISABLE, 1),
    );
    c.emit(DPU_RDMA_RDMA_SRC_DMA_CFG, 0);
    c.emit(DPU_RDMA_RDMA_SURF_NOTCH, 0);
    c.emit(DPU_RDMA_RDMA_PAD_CFG, 0);
    c.emit(DPU_RDMA_RDMA_WEIGHT, 0x0101_0101);
    c.emit(DPU_RDMA_RDMA_EW_SURF_NOTCH, 0);
    // Pad so body ≡ 2 (mod 4): then the driver's kick amount (B+5)/2-1 equals the chain amount align(B/2, 2).
    while c.0.len() % 4 != 2 {
        c.emit(CNA_DCOMP_REGNUM, 0);
    }
    let body = c.0.len() as u32;
    // Tail for a single task: zero next-address word, zero amount, the 0x41 word, op_en (conv = 0x1D).
    c.0.push(0);
    c.emit(PC_REGISTER_AMOUNTS, 0);
    c.0.push(0x0041_0000_0000_0000);
    c.raw(0x81, PC_OPERATION_ENABLE.0, 0x1D);
    Ok((c.0, body))
}

fn tail_word(reg: Reg, value: u32) -> u64 {
    ((reg.1 as u64) << 48) | ((value as u64) << 16) | reg.0 as u64
}

/// Many conv tasks, chained in hardware per core, submitted with one ioctl.
pub struct Program {
    task: Buffer,
    _cmd: Buffer,
    ranges: Vec<(u32, u32)>,
    core_mask: u32,
    ntasks: u32,
}

impl Program {
    pub fn build(d: &Device, items: &[(Shape, Addrs, OutCfg)], cores: u32) -> Result<Self> {
        if items.is_empty() {
            bail!("empty NPU program");
        }
        let mut bodies = Vec::with_capacity(items.len());
        for (s, a, o) in items {
            let (mut w, body) = conv_regcmd(s, a, o)?;
            w.truncate(body as usize);
            bodies.push(w);
        }
        let chunk = |b: &Vec<u64>| ((b.len() + 4) * 8).div_ceil(64) * 64;
        let total: usize = bodies.iter().map(chunk).sum();
        let mut cmd = d.alloc(
            total.max(4096),
            dev::MEM_ZEROING | dev::MEM_NON_CONTIGUOUS | dev::MEM_IOMMU,
        )?;
        let mut offs = Vec::with_capacity(bodies.len());
        let mut o = 0usize;
        for b in &bodies {
            offs.push(o);
            o += chunk(b);
        }
        let n = items.len() as u32;
        let cores = cores.clamp(1, 3).min(n);
        let mut ranges = Vec::new();
        let mut start = 0;
        for c in 0..cores {
            let cnt = n / cores + u32::from(c < n % cores);
            ranges.push((start, cnt));
            start += cnt;
        }
        let mut words: Vec<u64> = vec![0; total / 8];
        let mut tasks = vec![Task::default(); items.len()];
        for &(st, cnt) in &ranges {
            for i in st..st + cnt {
                let i = i as usize;
                let b = &bodies[i];
                let base = offs[i] / 8;
                words[base..base + b.len()].copy_from_slice(b);
                let t = base + b.len();
                if (i as u32) + 1 < st + cnt {
                    let next = cmd.dma_addr as u32 + offs[i + 1] as u32;
                    let amount = (bodies[i + 1].len() as u32 / 2).next_multiple_of(2);
                    words[t] = tail_word(PC_BASE_ADDRESS, next);
                    words[t + 1] = tail_word(PC_REGISTER_AMOUNTS, amount);
                } else {
                    words[t] = if n > 1 {
                        tail_word(PC_BASE_ADDRESS, 0)
                    } else {
                        0
                    };
                    words[t + 1] = tail_word(PC_REGISTER_AMOUNTS, 0);
                }
                words[t + 2] = 0x0041_0000_0000_0000;
                words[t + 3] = tail_word((PC_OPERATION_ENABLE.0, 0x81), 0x1D);
                tasks[i] = Task {
                    int_mask: 0x300,
                    int_clear: 0x1ffff,
                    regcfg_amount: b.len() as u32,
                    regcmd_addr: cmd.dma_addr + offs[i] as u64,
                    ..Default::default()
                };
            }
        }
        cmd.write_u64s(&words);
        let mut task = d.alloc(
            (tasks.len() * 40).max(4096),
            dev::MEM_KERNEL_MAPPING | dev::MEM_ZEROING,
        )?;
        task.write_tasks(&tasks);
        let core_mask = [1, 3, 7][cores as usize - 1];
        Ok(Program {
            task,
            _cmd: cmd,
            ranges,
            core_mask,
            ntasks: n,
        })
    }

    pub fn ntasks(&self) -> u32 {
        self.ntasks
    }

    /// Returns driver hw time in ns.
    pub fn run(&self, d: &Device) -> Result<i64> {
        let mut s = Submit {
            flags: dev::JOB_PC,
            timeout: 5000,
            task_number: self.ntasks,
            task_obj_addr: self.task.obj_addr,
            core_mask: self.core_mask,
            fence_fd: -1,
            ..Default::default()
        };
        let first = if self.ranges.len() == 3 { 2 } else { 0 };
        for (i, &(st, cnt)) in self.ranges.iter().enumerate() {
            s.subcore_task[first + i] = dev::SubcoreTask {
                task_start: st,
                task_number: cnt,
            };
        }
        if let Err(e) = d.submit(&mut s) {
            let _ = d.action(dev::ACT_RESET, 0);
            bail!(
                "NPU submit of {} tasks failed (counter {}): {e}",
                self.ntasks,
                s.task_counter
            );
        }
        Ok(s.hw_elapse_time)
    }
}

/// Feature layout [K/16][M][16].
pub fn pack_input(s: &Shape, x: &[i8], out: &mut [u8]) {
    let m = s.m as usize;
    for (r, row) in x.chunks(s.k as usize).enumerate() {
        for (kk, &v) in row.iter().enumerate() {
            out[(kk / 16) * m * 16 + r * 16 + kk % 16] = v as u8;
        }
    }
}

/// Weight layout [N/32][K/32][32 n][32 k]. `w` is row-major [N][K].
pub fn pack_weights(s: &Shape, w: &[i8], out: &mut [u8]) {
    let (k, n) = (s.k as usize, s.n as usize);
    let mut i = 0;
    for oc1 in 0..n / 32 {
        for ic1 in 0..k / 32 {
            for oc2 in 0..32 {
                for ic2 in 0..32 {
                    out[i] = w[(oc1 * 32 + oc2) * k + ic1 * 32 + ic2] as u8;
                    i += 1;
                }
            }
        }
    }
}

/// Two int4 values per byte. Default: even index in the high nibble (TALON_NIB=lo swaps, for probing).
fn nib(byte: &mut u8, idx: usize, v: i8) {
    let hi_first = std::env::var_os("TALON_NIB").is_none();
    let v = (v as u8) & 15;
    if (idx % 2 == 0) == hi_first {
        *byte = (*byte & 0x0f) | (v << 4);
    } else {
        *byte = (*byte & 0xf0) | v;
    }
}

/// int4 feature layout [K/32][M][32] nibbles (16 bytes per row per 32 channels).
pub fn pack_input4(s: &Shape, x: &[i8], out: &mut [u8]) {
    let m = s.m as usize;
    for (r, row) in x.chunks(s.k as usize).enumerate() {
        for (kk, &v) in row.iter().enumerate() {
            nib(&mut out[(kk / 32) * m * 16 + r * 16 + (kk % 32) / 2], kk, v);
        }
    }
}

/// int4 weight layout [N/64][K/32][64 n][32 k] nibbles. `w` is row-major [N][K].
pub fn pack_weights4(s: &Shape, w: &[i8], out: &mut [u8]) {
    let (k, n) = (s.k as usize, s.n as usize);
    let mut i = 0;
    for oc1 in 0..n / 64 {
        for ic1 in 0..k / 32 {
            for oc2 in 0..64 {
                for ic2 in 0..32 {
                    nib(&mut out[i / 2], i, w[(oc1 * 64 + oc2) * k + ic1 * 32 + ic2]);
                    i += 1;
                }
            }
        }
    }
}

/// Element (m, n) offset in elements of the output layout [N/16][M][16].
pub fn out_index(s: &Shape, m: usize, n: usize) -> usize {
    out_index_e(s, m, n, 1)
}

/// Element offset for 16-byte atoms holding 16/elem channels: [N/c][M][c].
pub fn out_index_e(s: &Shape, m: usize, n: usize, elem: usize) -> usize {
    let c = 16 / elem;
    (n / c) * s.m as usize * c + m * c + n % c
}

/// int4 datapath with fp32 out (OUT_PRECISION 5), M even: the DPU walks the int16 geometry with 32-byte
/// atoms. Per 64-channel block: [2 row halves][8 groups][M/2 rows][2 (n, n+32)][4] f32.
pub fn out_index_i4f32(s: &Shape, m: usize, n: usize) -> usize {
    let mm = s.m as usize;
    let hm = mm / 2;
    let (blk, g, side) = (n / 64, (n % 32) / 4, (n % 64) / 32);
    blk * 64 * mm + (m / hm) * 32 * mm + (g * hm + m % hm) * 8 + side * 4 + n % 4
}

pub struct Job {
    pub task: Buffer,
    pub cmd: Buffer,
    pub input: Buffer,
    pub weights: Buffer,
    pub bias: Buffer,
    pub output: Buffer,
}

impl Job {
    pub fn new(d: &Device, s: Shape, o: &OutCfg, flags: u32) -> Result<Self> {
        let task = d.alloc(4096, dev::MEM_KERNEL_MAPPING | dev::MEM_ZEROING | flags)?;
        let mut cmd = d.alloc(4096, dev::MEM_ZEROING | flags)?;
        let input = d.alloc(s.in_bytes().max(4096), dev::MEM_ZEROING | flags)?;
        let weights = d.alloc((s.w_bytes() * 2).max(4096), dev::MEM_ZEROING | flags)?;
        let bias = d.alloc((s.n as usize * 4).max(4096), dev::MEM_ZEROING | flags)?;
        // Output gets 4x slack so a wider-than-expected writer is visible, not a fault.
        let output = d.alloc((s.out_bytes(4) * 2).max(4096), dev::MEM_ZEROING | flags)?;
        let a = Addrs {
            input: input.dma_addr as u32,
            weights: weights.dma_addr as u32,
            bias: bias.dma_addr as u32,
            output: output.dma_addr as u32,
        };
        let (words, body) = conv_regcmd(&s, &a, o)?;
        cmd.write_u64s(&words);
        let mut job = Job {
            task,
            cmd,
            input,
            weights,
            bias,
            output,
        };
        let t = Task {
            int_mask: 0x300,
            int_clear: 0x1ffff,
            regcfg_amount: body,
            regcmd_addr: job.cmd.dma_addr,
            ..Default::default()
        };
        job.task.write_tasks(&[t]);
        Ok(job)
    }

    /// Run on one core (mask 1/2/4). Returns (hw ns, wall µs).
    pub fn run(&self, d: &Device, core_mask: u32) -> Result<(i64, u128)> {
        let idx = match core_mask {
            1 => 0,
            2 => 1,
            4 => 2,
            _ => bail!("single-core masks only"),
        };
        let mut s = Submit {
            flags: dev::JOB_PC,
            timeout: 2000,
            task_number: 1,
            task_obj_addr: self.task.obj_addr,
            core_mask,
            fence_fd: -1,
            ..Default::default()
        };
        s.subcore_task[idx] = dev::SubcoreTask {
            task_start: 0,
            task_number: 1,
        };
        if std::env::var_os("TALON_RESET").is_some() {
            d.action(dev::ACT_RESET, 0)?;
        }
        let t0 = Instant::now();
        if let Err(e) = d.submit(&mut s) {
            let _ = d.action(dev::ACT_RESET, 0);
            bail!("submit failed (task_counter {}): {e}", s.task_counter);
        }
        Ok((s.hw_elapse_time, t0.elapsed().as_micros()))
    }
}

/// Small deterministic PRNG for test data.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407))
    }
    pub fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    pub fn i8_in(&mut self, lo: i32, hi: i32) -> i8 {
        (lo + (self.next() % (hi - lo + 1) as u32) as i32) as i8
    }
}

pub fn membench() -> Result<()> {
    let d = Device::open()?;
    for (name, fl) in [
        ("plain", 0),
        ("cache", dev::MEM_CACHEABLE),
        (
            "cache+iommu+nc",
            dev::MEM_CACHEABLE | dev::MEM_IOMMU | dev::MEM_NON_CONTIGUOUS,
        ),
        ("iommu+nc", dev::MEM_IOMMU | dev::MEM_NON_CONTIGUOUS),
    ] {
        let mut b = match d.alloc(16 << 20, fl) {
            Ok(b) => b,
            Err(e) => {
                println!("{name}: alloc failed: {e}");
                continue;
            }
        };
        let t0 = Instant::now();
        b.bytes_mut().fill(1);
        let w = t0.elapsed().as_secs_f64();
        d.sync(&b, 2)?;
        let t1 = Instant::now();
        let mut v = vec![0u8; b.size];
        v.copy_from_slice(b.bytes());
        let r = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        v.copy_from_slice(b.bytes());
        let r2 = t2.elapsed().as_secs_f64();
        d.sync(&b, 2)?;
        let t3 = Instant::now();
        v.copy_from_slice(b.bytes());
        let r3 = t3.elapsed().as_secs_f64();
        let t4 = Instant::now();
        d.sync(&b, 2)?;
        let sy = t4.elapsed().as_secs_f64();
        println!(
            "{name:16} write {:.2} GB/s, read {:.2} / again {:.2} / after sync {:.2} GB/s, sync {:.0} µs ({})",
            b.size as f64 / w / 1e9,
            b.size as f64 / r / 1e9,
            b.size as f64 / r2 / 1e9,
            b.size as f64 / r3 / 1e9,
            sy * 1e6,
            v[123]
        );
        let mut x = vec![0u8; b.size];
        let t5 = Instant::now();
        v.copy_from_slice(&x);
        x[0] = v[1];
        println!(
            "  plain memcpy {:.2} GB/s",
            b.size as f64 / t5.elapsed().as_secs_f64() / 1e9
        );
    }
    Ok(())
}

pub fn info() -> Result<()> {
    let d = Device::open()?;
    let drv = d.action(dev::ACT_GET_DRV_VERSION, 0)?;
    println!("driver version {drv} (need 908)");
    if drv != 908 {
        bail!("unsupported rknpu driver {drv}");
    }
    println!("hw version {:#x}", d.action(dev::ACT_GET_HW_VERSION, 0)?);
    println!("freq {} Hz", d.action(dev::ACT_GET_FREQ, 0)?);
    println!("iommu {}", d.action(dev::ACT_GET_IOMMU_EN, 0)?);
    for (name, fl) in [
        ("plain", 0),
        ("zero", dev::MEM_ZEROING),
        ("kmap", dev::MEM_KERNEL_MAPPING | dev::MEM_ZEROING),
        ("iommu", dev::MEM_IOMMU | dev::MEM_ZEROING),
        ("cache", dev::MEM_CACHEABLE),
    ] {
        let mut b = d.alloc(1 << 20, fl)?;
        b.bytes_mut()[0] = 0x5a;
        let ok = b.bytes()[0] == 0x5a;
        println!(
            "alloc {name:5} flags={fl:#05x} size={} dma={:#010x} obj={:#x} rw={ok}",
            b.size, b.dma_addr, b.obj_addr
        );
    }
    Ok(())
}

/// One matmul on the NPU vs a CPU reference. `r` = output scale ratio (int8 path).
pub fn matmul_test(
    s: Shape,
    o: OutCfg,
    out_elem: u32,
    core_mask: u32,
    flags: u32,
    iters: u32,
) -> Result<bool> {
    let d = Device::open()?;
    if d.action(dev::ACT_GET_DRV_VERSION, 0)? != 908 {
        bail!("unsupported rknpu driver");
    }
    let mut job = Job::new(&d, s, &o, flags)?;
    let mut rng = Rng::new(42);
    let (lo, hi) = if s.int4 { (-8, 7) } else { (-8, 8) };
    let ext = std::env::var_os("TALON_EXTREME").is_some();
    let x: Vec<i8> = (0..s.m * s.k)
        .map(|_| if ext { lo as i8 } else { rng.i8_in(lo, hi) })
        .collect();
    let w: Vec<i8> = (0..s.n * s.k)
        .map(|_| if ext { lo as i8 } else { rng.i8_in(lo, hi) })
        .collect();
    if s.int4 {
        pack_input4(&s, &x, job.input.bytes_mut());
        pack_weights4(&s, &w, job.weights.bytes_mut());
    } else {
        pack_input(&s, &x, job.input.bytes_mut());
        pack_weights(&s, &w, job.weights.bytes_mut());
    }
    for b in job.output.bytes_mut() {
        *b = 0xA5; // sentinel
    }
    for b in [&job.input, &job.weights, &job.bias, &job.output, &job.cmd] {
        d.sync(b, 1)?;
    }
    let (hw, wall) = job.run(&d, core_mask)?;
    d.sync(&job.output, 2)?;
    let out = job.output.bytes();
    let touched = out
        .iter()
        .rposition(|&b| b != 0xA5)
        .map(|p| p + 1)
        .unwrap_or(0);
    println!("{s:?} core={core_mask} hw={hw} ns wall={wall} µs, writer touched {touched} bytes (int8 expect {})", s.out_bytes(1));
    // CPU reference.
    let (m, k, n) = (s.m as usize, s.k as usize, s.n as usize);
    let mut acc = vec![0i32; m * n];
    for r in 0..m {
        for c in 0..n {
            acc[r * n + c] = (0..k)
                .map(|i| x[r * k + i] as i32 * w[c * k + i] as i32)
                .sum();
        }
    }
    if let Some(path) = std::env::var_os("TALON_DUMPFILE") {
        let mut f = Vec::with_capacity(out.len() + acc.len() * 4 + 16);
        for v in [m as u32, k as u32, n as u32, touched as u32] {
            f.extend_from_slice(&v.to_le_bytes());
        }
        for v in &acc {
            f.extend_from_slice(&v.to_le_bytes());
        }
        f.extend_from_slice(out);
        std::fs::write(path, f)?;
    }
    if std::env::var_os("TALON_DUMP").is_some() {
        let a0: Vec<i32> = (0..16).map(|c| acc[c]).collect();
        println!("  acc m=0 n=0..16: {a0:?}");
        let a1: Vec<i32> = (0..16).map(|c| acc[n + c]).collect();
        println!("  acc m=1 n=0..16: {a1:?}");
        for line in out[..64.min(out.len())].chunks(16) {
            println!("  out {:02x?}", line);
        }
    }
    let scale = o.cvt_scale as f64 / (1u64 << o.cvt_shift) as f64;
    let mut bad = 0usize;
    let mut maxerr = 0f64;
    let mut shown = 0;
    let mut nz = 0usize;
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for r in 0..m {
        for c in 0..n {
            let a = acc[r * n + c] as f64;
            let got = match out_elem {
                1 => out[out_index(&s, r, c)] as i8 as f64,
                2 => {
                    let i = out_index_e(&s, r, c, 2) * 2;
                    i16::from_le_bytes([out[i], out[i + 1]]) as f64
                }
                _ => {
                    let i = if s.int4 {
                        out_index_i4f32(&s, r, c)
                    } else {
                        out_index_e(&s, r, c, 4)
                    } * 4;
                    f32::from_le_bytes([out[i], out[i + 1], out[i + 2], out[i + 3]]) as f64
                }
            };
            let want = if out_elem == 1 {
                (a * scale).round().clamp(-128.0, 127.0)
            } else {
                a * scale
            };
            if want != 0.0 {
                nz += 1;
            }
            lo = lo.min(want);
            hi = hi.max(want);
            let err = (got - want).abs();
            maxerr = maxerr.max(err);
            if err > 1.0 {
                bad += 1;
                if shown < 8 {
                    println!("  mismatch m={r} n={c}: acc={a} want={want:.2} got={got}");
                    shown += 1;
                }
            }
        }
    }
    println!(
        "  {} / {} outside ±1 (max err {maxerr:.2}); expected range [{lo}, {hi}], {nz} nonzero",
        bad,
        m * n
    );
    if iters > 1 {
        let t0 = Instant::now();
        let mut hw_sum = 0i64;
        for _ in 0..iters {
            hw_sum += job.run(&d, core_mask)?.0;
        }
        let wall = t0.elapsed().as_secs_f64() / iters as f64;
        let ops = 2.0 * (m * k * n) as f64;
        println!(
            "  {iters} runs: wall {:.1} µs/run ({:.2} GOPS), hw {:.1} µs/run ({:.2} GOPS)",
            wall * 1e6,
            ops / wall / 1e9,
            hw_sum as f64 / iters as f64 / 1e3,
            ops / (hw_sum as f64 / iters as f64)
        );
    }
    Ok(bad == 0)
}
