// SPDX-License-Identifier: Apache-2.0
//! int8 GEMM on the NPU with operands that change every call (attention): C[M,N] = A[M,K] · B[N,K]^T as raw
//! integer sums in f32. A goes through the shared input scratch, B through a per-Gemm weight buffer packed per
//! call, C comes back in the shared output scratch ([N/4][Mt][4] f32 per M tile, as NpuLinear).
//! Several jobs (e.g. one per attention head) run as one chained program over the NPU cores; jobs that do not fit
//! the scratch buffers together are split into batches. Optional causal skipping drops tiles whose columns all lie
//! after the tile's last row (their output is left unwritten and must not be read).

use super::dev::{self, Buffer};
use super::linear::{tile_for, tile_rows, Ctx, IN_BYTES, OUT_BYTES};
use super::{Addrs, OutCfg, Program, Shape};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

pub struct GemmJob<'a> {
    /// [m][k] row-major.
    pub a: &'a [i8],
    /// [n][k] row-major.
    pub b: &'a [i8],
    pub m: usize,
    pub k: usize,
    pub n: usize,
    /// Some(off): column j is needed for row r only if j <= r + off (causal attention, off = cache length).
    pub causal: Option<usize>,
}

/// One job's result: raw sums, read through `quad`.
pub struct GemmOut {
    npad: usize,
    /// (first row, rows) per M tile.
    tiles: Vec<(usize, usize)>,
    data: Vec<f32>,
}

impl GemmOut {
    /// M tile holding row r: (first row, rows, base offset in data).
    #[inline]
    pub fn tile_of(&self, r: usize) -> (usize, usize, usize) {
        let i = self.tiles.partition_point(|&(m0, _)| m0 <= r) - 1;
        let (m0, rows) = self.tiles[i];
        (m0, rows, m0 * self.npad)
    }
    /// The 4 values of columns 4*c4.. for row r (tile-local addressing for tight loops).
    #[inline]
    pub fn quad(&self, base: usize, rows: usize, rr: usize, c4: usize) -> &[f32] {
        let o = base + (c4 * rows + rr) * 4;
        &self.data[o..o + 4]
    }
}

pub struct Gemm {
    ctx: Arc<Ctx>,
    w: Mutex<Option<Buffer>>,
}

/// Packs B rows [n][k] as [npad/32][k/32][32][32] (zero padded rows), as NpuLinear's weights.
fn pack_b(b: &[i8], n: usize, k: usize, dst: &mut [u8]) {
    dst.par_chunks_mut(32 * k).enumerate().for_each(|(oc1, d)| {
        let mut i = 0;
        for ic1 in 0..k / 32 {
            for oc2 in 0..32 {
                let row = oc1 * 32 + oc2;
                if row < n {
                    let src = &b[row * k + ic1 * 32..row * k + ic1 * 32 + 32];
                    for (o, v) in d[i..i + 32].iter_mut().zip(src) {
                        *o = *v as u8;
                    }
                } else {
                    d[i..i + 32].fill(0);
                }
                i += 32;
            }
        }
    });
}

impl Gemm {
    pub fn new(ctx: Arc<Ctx>) -> Self {
        Gemm {
            ctx,
            w: Mutex::new(None),
        }
    }

    pub fn run(&self, jobs: &[GemmJob]) -> Result<Vec<GemmOut>> {
        for j in jobs {
            if j.k % 32 != 0 || j.a.len() < j.m * j.k || j.b.len() < j.n * j.k {
                bail!("gemm job M={} K={} N={}: bad sizes", j.m, j.k, j.n);
            }
        }
        // Batches that fit the scratch buffers.
        let mut out = Vec::with_capacity(jobs.len());
        let mut i = 0;
        while i < jobs.len() {
            let (mut inb, mut outb, mut wb) = (0usize, 0usize, 0usize);
            let mut e = i;
            while e < jobs.len() {
                let j = &jobs[e];
                let npad = j.n.next_multiple_of(32);
                let (a, o, w) = (j.m * j.k, j.m * npad * 4, npad * j.k);
                if e > i && (inb + a > IN_BYTES || outb + o > OUT_BYTES) {
                    break;
                }
                if a > IN_BYTES || o > OUT_BYTES {
                    bail!("gemm job M={} K={} N={} exceeds NPU scratch", j.m, j.k, j.n);
                }
                inb += a;
                outb += o;
                wb += w;
                e += 1;
            }
            out.extend(self.run_batch(&jobs[i..e], wb)?);
            i = e;
        }
        Ok(out)
    }

    fn run_batch(&self, jobs: &[GemmJob], wbytes: usize) -> Result<Vec<GemmOut>> {
        let t_start = std::time::Instant::now();
        let ctx = &self.ctx;
        let mut wguard = self.w.lock().unwrap_or_else(|e| e.into_inner());
        if wguard.as_ref().is_none_or(|b| b.size < wbytes) {
            *wguard = Some(ctx.dev.alloc(
                wbytes.next_multiple_of(1 << 20),
                dev::MEM_CACHEABLE | dev::MEM_NON_CONTIGUOUS | dev::MEM_IOMMU,
            )?);
        }
        let Some(wbuf) = wguard.as_mut() else {
            bail!("gemm weight buffer");
        };
        let mut input = ctx.input.lock().unwrap_or_else(|e| e.into_inner());
        let output = ctx.output.lock().unwrap_or_else(|e| e.into_inner());
        let (in_base, out_base, w_base) = (
            ctx.input_addr() as u32,
            ctx.output_addr() as u32,
            wbuf.dma_addr as u32,
        );
        // Layout: per job, its A tiles, B and C regions one after another.
        let mut items = Vec::new();
        let mut metas = Vec::with_capacity(jobs.len());
        let (mut ao, mut wo, mut oo) = (0usize, 0usize, 0usize);
        for j in jobs {
            let npad = j.n.next_multiple_of(32);
            let (mt, nt) = tile_for(j.m, j.k, npad)
                .ok_or_else(|| anyhow::anyhow!("no NPU tile for gemm K={}", j.k))?;
            let mut tiles = Vec::new();
            let mut m0 = 0;
            while m0 < j.m {
                let (mrows, w) = tile_rows(mt, j.m - m0, j.k);
                let mut n0 = 0;
                while n0 < npad {
                    let ncols = nt.min(npad - n0);
                    let skip = j.causal.is_some_and(|off| n0 > m0 + mrows - 1 + off);
                    if !skip {
                        let s = Shape::new(mrows as u32, j.k as u32, ncols as u32, w as u32)?;
                        let a = Addrs {
                            input: in_base + (ao + m0 * j.k) as u32,
                            weights: w_base + (wo + n0 * j.k) as u32,
                            bias: ctx.bias_addr(),
                            output: out_base + (oo + m0 * npad * 4 + n0 * mrows * 4) as u32,
                        };
                        items.push((s, a, OutCfg::acc_fp32(&s)));
                    }
                    n0 += ncols;
                }
                tiles.push((m0, mrows));
                m0 += mrows;
            }
            metas.push((ao, wo, oo, npad, tiles));
            ao += j.m * j.k;
            wo += npad * j.k;
            oo += j.m * npad * 4;
        }
        // Pack A ([K/16][mrows][16] per M tile) and B.
        {
            let ib = &mut input.bytes_mut()[..ao];
            let mut rest: &mut [u8] = ib;
            let mut parts: Vec<(&mut [u8], &GemmJob, usize)> = Vec::new();
            for (j, (_, _, _, _, tiles)) in jobs.iter().zip(&metas) {
                for &(m0, mrows) in tiles {
                    let (h, t) = rest.split_at_mut(mrows * j.k);
                    parts.push((h, j, m0));
                    rest = t;
                }
            }
            parts.into_par_iter().for_each(|(tile, j, m0)| {
                let mrows = tile.len() / j.k;
                for r in 0..mrows {
                    let row = &j.a[(m0 + r) * j.k..(m0 + r + 1) * j.k];
                    for g in 0..j.k / 16 {
                        let d = g * mrows * 16 + r * 16;
                        for (o, v) in tile[d..d + 16].iter_mut().zip(&row[g * 16..g * 16 + 16]) {
                            *o = *v as u8;
                        }
                    }
                }
            });
            let wb = wbuf.bytes_mut();
            for (j, &(_, wo, _, npad, _)) in jobs.iter().zip(&metas) {
                pack_b(j.b, j.n, j.k, &mut wb[wo..wo + npad * j.k]);
            }
        }
        ctx.dev.sync_range(&input, 1, 0, ao)?;
        ctx.dev.sync_range(wbuf, 1, 0, wo)?;
        let tb = std::time::Instant::now();
        let prog = Program::build(&ctx.dev, &items, ctx.cores)?;
        let tr = std::time::Instant::now();
        let hw = prog.run(&ctx.dev)?;
        if std::env::var_os("TALON_PROF_ATTN").is_some() {
            eprintln!(
                "      gemm batch {} jobs {} tasks: pack {:.1} build {:.1} run {:.1} (hw {:.1}) ms",
                jobs.len(),
                items.len(),
                (tb - t_start).as_secs_f64() * 1e3,
                (tr - tb).as_secs_f64() * 1e3,
                tr.elapsed().as_secs_f64() * 1e3,
                hw as f64 / 1e6
            );
        }
        ctx.dev.sync_range(&output, 2, 0, oo)?;
        let ob = &output.bytes()[..oo];
        // SAFETY: the mapping is page aligned and holds oo/4 f32 values written by the NPU.
        let all: &[f32] = unsafe { std::slice::from_raw_parts(ob.as_ptr() as *const f32, oo / 4) };
        Ok(jobs
            .iter()
            .zip(metas)
            .map(|(j, (_, _, oo, npad, tiles))| GemmOut {
                npad,
                tiles,
                data: all[oo / 4..oo / 4 + j.m * npad].to_vec(),
            })
            .collect())
    }
}
