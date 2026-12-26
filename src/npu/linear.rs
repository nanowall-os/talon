// SPDX-License-Identifier: Apache-2.0
//! An int8 Linear on the NPU: Y[M,N] = (Xq[M,K] · Wq[N,K]^T) * xs[m] * ws[n].
//! Weights are packed once as [N/32][K/32][32][32], so any 32-aligned N tile is a contiguous slice.
//! Each call tiles M and N to fit the 384 KiB CBUF, runs one chained program over 3 cores, and
//! reads the raw accumulators back as fp32 ([N/4][Mt][4] per M tile).

use super::dev::{self, Buffer, Device};
use super::{Addrs, OutCfg, Program, Shape};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Shared device state: one fd, scratch input/output buffers reused by every linear (calls are sequential).
pub struct Ctx {
    pub dev: Device,
    pub(super) input: Mutex<Buffer>,
    pub(super) output: Mutex<Buffer>,
    bias: Buffer,
    in_dma: u64,
    out_dma: u64,
    pub cores: u32,
    /// Largest M handled in one program; longer prompts are processed in chunks.
    pub m_chunk: usize,
}

pub(super) const IN_BYTES: usize = 16 << 20;
pub(super) const OUT_BYTES: usize = 64 << 20;

impl Ctx {
    pub(super) fn bias_addr(&self) -> u32 {
        self.bias.dma_addr as u32
    }
    /// Device addresses of the scratch buffers (fixed for the Ctx's lifetime; readable while they are locked).
    pub(super) fn input_addr(&self) -> u64 {
        self.in_dma
    }
    pub(super) fn output_addr(&self) -> u64 {
        self.out_dma
    }

    pub fn open(cores: u32) -> Result<Arc<Self>> {
        let dev = Device::open()?;
        let v = dev.action(dev::ACT_GET_DRV_VERSION, 0)?;
        if v != 908 {
            bail!("unsupported rknpu driver {v} (need 908)");
        }
        let input = dev.alloc(
            IN_BYTES,
            dev::MEM_CACHEABLE | dev::MEM_NON_CONTIGUOUS | dev::MEM_IOMMU,
        )?;
        let output = dev.alloc(
            OUT_BYTES,
            dev::MEM_CACHEABLE | dev::MEM_NON_CONTIGUOUS | dev::MEM_IOMMU,
        )?;
        let bias = dev.alloc(1 << 16, dev::MEM_ZEROING)?;
        let (in_dma, out_dma) = (input.dma_addr, output.dma_addr);
        Ok(Arc::new(Ctx {
            dev,
            in_dma,
            out_dma,
            input: Mutex::new(input),
            output: Mutex::new(output),
            bias,
            cores,
            m_chunk: 512,
        }))
    }
}

struct Plan {
    prog: Program,
    mt: usize,
    /// Rows of each M tile, in order.
    tiles: Vec<usize>,
}

pub struct NpuLinear {
    ctx: Arc<Ctx>,
    w: Buffer,
    n: usize,
    npad: usize,
    k: usize,
    scale: Vec<f32>,
    plans: Mutex<HashMap<usize, Arc<Plan>>>,
}

/// Pick (M tile, N tile) by a cost model: ~35 µs per task plus weight re-reads at ~6 GB/s per core.
/// Hardware limit (measured on an RK3588S): one feature line, W*K bytes, must fit 1024 CBUF entries (W*K <= 131072);
/// wider lines give garbage. Larger M tiles are W x H images with W = max_w.
pub fn max_w(k: usize) -> usize {
    (131072 / k).clamp(1, 2047)
}

/// Rows actually taken for a tile starting with `left` rows remaining, and the image width for them.
pub(super) fn tile_rows(mt: usize, left: usize, k: usize) -> (usize, usize) {
    let mw = max_w(k);
    let mut rows = mt.min(left);
    if rows > mw {
        rows = rows / mw * mw;
    }
    (rows, rows.min(mw))
}

pub(super) fn tile_for(m: usize, k: usize, npad: usize) -> Option<(usize, usize)> {
    let mut best: Option<(f64, usize, usize)> = None;
    let mw = max_w(k);
    let mut cands = vec![m.min(mw)];
    let mut p = 1;
    while p < m.min(mw) {
        cands.push(p);
        p *= 2;
    }
    let mut j = 2;
    while mw * j <= m.min(2047) {
        cands.push(mw * j);
        j *= 2;
    }
    for mt in cands {
        let w = mt.min(mw);
        let mut nt = npad.min(1024) / 32 * 32;
        while nt >= 32 {
            if Shape::new(mt as u32, k as u32, nt as u32, w as u32).is_ok_and(|s| s.banks().is_ok())
            {
                break;
            }
            nt -= 32;
        }
        if nt < 32 {
            continue;
        }
        let mtiles = m.div_ceil(mt) as f64;
        let tasks = mtiles * npad.div_ceil(nt) as f64;
        let cost = tasks * 35e-6 + mtiles * (npad * k) as f64 / 6e9;
        if best.is_none_or(|(c, _, _)| cost < c) {
            best = Some((cost, mt, nt));
        }
    }
    best.map(|(_, mt, nt)| (mt, nt))
}

impl NpuLinear {
    /// `w` row-major [N][K] int8 (W4 values stored as i8 are fine), `scale` per output channel.
    pub fn new(ctx: Arc<Ctx>, w: &[i8], scale: &[f32], n: usize, k: usize) -> Result<Self> {
        if k % 32 != 0 {
            bail!("K={k} not a multiple of 32");
        }
        let npad = n.next_multiple_of(32);
        let mut buf = ctx
            .dev
            .alloc(npad * k, dev::MEM_NON_CONTIGUOUS | dev::MEM_IOMMU)?;
        {
            let out = buf.bytes_mut();
            let mut packed = vec![0u8; npad * k];
            packed
                .par_chunks_mut(32 * k)
                .enumerate()
                .for_each(|(oc1, dst)| {
                    let mut i = 0;
                    for ic1 in 0..k / 32 {
                        for oc2 in 0..32 {
                            let row = oc1 * 32 + oc2;
                            for ic2 in 0..32 {
                                dst[i] = if row < n {
                                    w[row * k + ic1 * 32 + ic2] as u8
                                } else {
                                    0
                                };
                                i += 1;
                            }
                        }
                    }
                });
            out[..npad * k].copy_from_slice(&packed);
        }
        Ok(NpuLinear {
            ctx,
            w: buf,
            n,
            npad,
            k,
            scale: scale.to_vec(),
            plans: Mutex::new(HashMap::new()),
        })
    }

    fn plan(&self, m: usize) -> Result<Arc<Plan>> {
        if let Some(p) = self.plans.lock().unwrap_or_else(|e| e.into_inner()).get(&m) {
            return Ok(p.clone());
        }
        let (mt, nt) = tile_for(m, self.k, self.npad)
            .ok_or_else(|| anyhow::anyhow!("no NPU tile for K={}", self.k))?;
        let ctx = &self.ctx;
        let in_base = ctx.input.lock().unwrap_or_else(|e| e.into_inner()).dma_addr as u32;
        let out_base = ctx
            .output
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dma_addr as u32;
        if m * self.k > IN_BYTES || m * self.npad * 4 > OUT_BYTES {
            bail!(
                "NPU scratch too small for M={m} K={} N={}",
                self.k,
                self.npad
            );
        }
        let mut items = Vec::new();
        let mut m0 = 0;
        while m0 < m {
            let (mrows, w) = tile_rows(mt, m - m0, self.k);
            let mut n0 = 0;
            while n0 < self.npad {
                let ncols = nt.min(self.npad - n0);
                let s = Shape::new(mrows as u32, self.k as u32, ncols as u32, w as u32)?;
                let o = OutCfg::acc_fp32(&s);
                let a = Addrs {
                    input: in_base + (m0 * self.k) as u32,
                    weights: self.w.dma_addr as u32 + (n0 * self.k) as u32,
                    bias: ctx.bias.dma_addr as u32,
                    output: out_base + (m0 * self.npad * 4 + n0 * mrows * 4) as u32,
                };
                items.push((s, a, o));
                n0 += ncols;
            }
            m0 += mrows;
        }
        let prog = Program::build(&ctx.dev, &items, ctx.cores)?;
        let tiles = items
            .iter()
            .filter(|(_, a, _)| a.weights == self.w.dma_addr as u32)
            .map(|(s, _, _)| s.m as usize)
            .collect();
        let p = Arc::new(Plan { prog, mt, tiles });
        // Cache only the shapes that repeat (decode / speculative verify M<=4 and full prefill chunks); other prompt remainders are
        // built per call and freed, so NPU command memory stays bounded across requests.
        if m <= 4 || m == ctx.m_chunk {
            self.plans
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(m, p.clone());
        }
        Ok(p)
    }

    pub fn debug_tasks(&self, m: usize) -> Result<String> {
        let p = self.plan(m.min(self.ctx.m_chunk))?;
        Ok(format!("{} (mt {})", p.prog.ntasks(), p.mt))
    }

    /// x: [t][K] f32 -> [t][N] f32.
    pub fn forward(&self, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let mut y = vec![0f32; t * self.n];
        let chunk = self.ctx.m_chunk;
        let mut r0 = 0;
        while r0 < t {
            let m = chunk.min(t - r0);
            self.forward_chunk(
                &x[r0 * self.k..(r0 + m) * self.k],
                m,
                &mut y[r0 * self.n..(r0 + m) * self.n],
            )?;
            r0 += m;
        }
        Ok(y)
    }

    fn forward_chunk(&self, x: &[f32], m: usize, y: &mut [f32]) -> Result<()> {
        let (k, n, npad) = (self.k, self.n, self.npad);
        let tq = std::time::Instant::now();
        let (xq, xs) = crate::ops::quantize_rows(x, m, k);
        let quant_us = tq.elapsed().as_secs_f64() * 1e6;
        let plan = self.plan(m)?;
        let ctx = &self.ctx;
        let mut input = ctx.input.lock().unwrap_or_else(|e| e.into_inner());
        let output = ctx.output.lock().unwrap_or_else(|e| e.into_inner());
        // Row offset of each M tile.
        let starts: Vec<usize> = plan
            .tiles
            .iter()
            .scan(0, |acc, &r| {
                let s0 = *acc;
                *acc += r;
                Some(s0)
            })
            .collect();
        {
            // Per M tile: [K/16][mrows][16] at byte offset m0*K.
            let dst = &mut input.bytes_mut()[..m * k];
            let mut parts: Vec<&mut [u8]> = Vec::new();
            let mut rest = dst;
            for &r in &plan.tiles {
                let (h, t) = rest.split_at_mut(r * k);
                parts.push(h);
                rest = t;
            }
            let pack_one = |tile: &mut [u8], m0: usize| {
                let mrows = tile.len() / k;
                for r in 0..mrows {
                    let row = &xq[(m0 + r) * k..(m0 + r + 1) * k];
                    for g in 0..k / 16 {
                        let d = g * mrows * 16 + r * 16;
                        tile[d..d + 16].copy_from_slice(bytemuck_i8(&row[g * 16..g * 16 + 16]));
                    }
                }
            };
            if m <= 4 {
                for (tile, &m0) in parts.into_iter().zip(&starts) {
                    pack_one(tile, m0);
                }
            } else {
                parts
                    .into_par_iter()
                    .zip(starts.par_iter())
                    .for_each(|(tile, &m0)| pack_one(tile, m0));
            }
        }
        let prof = std::env::var_os("TALON_PROF").is_some();
        let pack_us = tq.elapsed().as_secs_f64() * 1e6 - quant_us;
        let t0 = std::time::Instant::now();
        ctx.dev.sync_range(&input, 1, 0, m * k)?;
        let t1 = std::time::Instant::now();
        let hw = plan.prog.run(&ctx.dev)?;
        let t2 = std::time::Instant::now();
        ctx.dev.sync_range(&output, 2, 0, m * npad * 4)?;
        let t3 = std::time::Instant::now();
        let _ = (&t1, hw);
        let ob = &output.bytes()[..m * npad * 4];
        // SAFETY: the mapping is page aligned and holds m*npad f32 values written by the NPU.
        let out: &[f32] =
            unsafe { std::slice::from_raw_parts(ob.as_ptr() as *const f32, m * npad) };
        // Output per M tile: [npad/4][mrows][4] f32. Jobs of 4 rows so each 64-byte line is read once.
        let scale = &self.scale;
        let unpack = |(blk, yb): (usize, &mut [f32])| {
            let r_first = blk * 4;
            let rows_here = yb.len() / n;
            for i in 0..rows_here {
                let r = r_first + i;
                let ti = starts.partition_point(|&s0| s0 <= r) - 1;
                let m0 = starts[ti];
                let mrows = plan.tiles[ti];
                let rr = r - m0;
                let base = m0 * npad;
                let xsr = xs[r];
                let yr = &mut yb[i * n..(i + 1) * n];
                for c4 in 0..n.div_ceil(4) {
                    let src = base + (c4 * mrows + rr) * 4;
                    let lim = (n - c4 * 4).min(4);
                    for l in 0..lim {
                        let c = c4 * 4 + l;
                        yr[c] = out[src + l] * xsr * scale[c];
                    }
                }
            }
        };
        if m <= 4 {
            y.chunks_mut(4 * n).enumerate().for_each(unpack);
        } else {
            y.par_chunks_mut(4 * n).enumerate().for_each(unpack);
        }
        if prof {
            eprintln!(
                "  npu M={m} K={k} N={n}: quant {quant_us:.0} pack {pack_us:.0} sync_in {:.0} submit {:.0} (hw {:.0}) sync_out {:.0} unpack {:.0} total {:.0} µs",
                (t1 - t0).as_secs_f64() * 1e6,
                (t2 - t1).as_secs_f64() * 1e6,
                hw as f64 / 1e3,
                (t3 - t2).as_secs_f64() * 1e6,
                t3.elapsed().as_secs_f64() * 1e6,
                tq.elapsed().as_secs_f64() * 1e6
            );
        }
        Ok(())
    }
}

fn bytemuck_i8(x: &[i8]) -> &[u8] {
    // SAFETY: i8 and u8 have identical size and alignment.
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len()) }
}
