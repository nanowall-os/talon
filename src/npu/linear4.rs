// SPDX-License-Identifier: Apache-2.0
//! W4A8 Linear on the NPU's int4 x int4 datapath.
//!
//! The NPU multiplies int4 by int4 only, so each int8 activation q (-127..127) is split into two int4 values:
//!   h = q >> 4 (-8..7),  l = (q & 15) - 8 (-8..7),  q = 16*h + l + 8
//! and   q·w = 16*(h·w) + (l·w) + 8*w.   Every token becomes two physical rows (h, l); the NPU reads each
//! 4-bit weight once, which halves the weight bytes of an int8 matmul (decode is bound by those bytes).
//!
//! Output is int16 per K tile ([N/8][rows][8], verified on an RK3588S; int16 saturates). The K tile of each
//! layer is chosen from its real weights so that 8*sum|w| over any tile and column stays <= 32767, which makes
//! every partial exact. The CPU sums the partials of all K tiles, adds 8*colsum and applies the scales.

use super::dev::{self, Buffer};
use super::linear::Ctx;
use super::{Addrs, OutCfg, Program, Shape};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const IN_BYTES: usize = 16 << 20;
const OUT_BYTES: usize = 64 << 20;
/// The scratch buffers are split into two slots so consecutive prompt chunks can overlap (see forward).
const SLOT_IN: usize = IN_BYTES / 2;
const SLOT_OUT: usize = OUT_BYTES / 2;
/// Largest K per task. 3072 is exact with M tiled as W x H images; 6144 works for one row but times out or
/// returns wrong values once M is tiled (measured with W=42, H=2).
const KT_MAX: usize = 3072;
/// Largest N per task (one 64 step below 8192, which is known to upset following jobs).
const NT_MAX: usize = 8128;
const BOUND: i64 = 32767;

struct Plan {
    prog: Program,
    /// K tiles in the output (int16 partials per token and column).
    nk: usize,
    /// (first physical row, rows) per M tile.
    mtiles: Vec<(usize, usize)>,
    /// (first column, columns) per N tile.
    ntiles: Vec<(usize, usize)>,
}

pub struct NpuLinear4 {
    ctx: Arc<Ctx>,
    w: Buffer,
    n: usize,
    npad: usize,
    k: usize,
    /// (first K, length) per K tile; weights for tile i start at ktile_off[i]. Few, long tiles: real activations
    /// almost never reach the int16 limit, and a chunk that does is rerun with the `safe` tiles.
    ktiles: Vec<(usize, usize)>,
    /// Int16-safe tiles (k0, len, index of the fast tile holding them): 8*sum|w| <= 32767 per tile and column.
    safe: Vec<(usize, usize, usize)>,
    /// Chunks rerun with the safe tiles (statistics).
    reruns: std::sync::atomic::AtomicUsize,
    ktile_off: Vec<usize>,
    scale: Vec<f32>,
    corr: Vec<i32>,
    plans: Mutex<HashMap<(usize, usize, bool), Arc<Plan>>>,
}

/// |w| sums per (column, 32-channel block): [n][k/32].
fn block_sums(w: &[i8], n: usize, k: usize) -> Vec<u32> {
    let kb = k / 32;
    (0..n)
        .into_par_iter()
        .flat_map_iter(|r| {
            let row = &w[r * k..(r + 1) * k];
            (0..kb).map(move |b| {
                row[b * 32..b * 32 + 32]
                    .iter()
                    .map(|v| v.unsigned_abs() as u32)
                    .sum::<u32>()
            })
        })
        .collect()
}

/// Splits blocks b0..b0+nb into the fewest balanced tiles (even block counts, <= KT_MAX) for which no column
/// overflows int16 (all of them when `blocks` is None).
fn split_range(
    blocks: Option<&[u32]>,
    n: usize,
    kb: usize,
    b0: usize,
    nb: usize,
) -> Result<Vec<(usize, usize)>> {
    for nk in 1..=nb {
        // Tiles of an odd number of 32-channel groups (e.g. 1248) give wrong rows on an RK3588S: keep them 64-aligned.
        let per = nb.div_ceil(nk).next_multiple_of(2).min(nb);
        if per * 32 > KT_MAX {
            continue;
        }
        let tiles: Vec<(usize, usize)> = (b0..b0 + nb)
            .step_by(per)
            .map(|b| (b * 32, per.min(b0 + nb - b) * 32))
            .collect();
        let ok = blocks.is_none_or(|blocks| {
            (0..n).into_par_iter().all(|r| {
                tiles.iter().all(|&(k0, len)| {
                    let s: u32 = blocks[r * kb + k0 / 32..r * kb + (k0 + len) / 32]
                        .iter()
                        .sum();
                    8 * s as i64 <= BOUND
                })
            })
        });
        if ok {
            return Ok(tiles);
        }
    }
    bail!("no int16-safe K tiling for blocks {b0}..{}", b0 + nb)
}

/// (fast tiles, safe tiles). TALON_SAFE_TILES=1 makes the fast tiles the safe ones (no reruns possible).
#[allow(clippy::type_complexity)]
fn pick_ktiles(
    w: &[i8],
    n: usize,
    k: usize,
) -> Result<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> {
    let kb = k / 32;
    let blocks = block_sums(w, n, k);
    if std::env::var_os("TALON_SAFE_TILES").is_some() {
        let t = split_range(Some(&blocks), n, kb, 0, kb)?;
        let safe = t
            .iter()
            .enumerate()
            .map(|(i, &(k0, len))| (k0, len, i))
            .collect();
        return Ok((t, safe));
    }
    let fast = split_range(None, n, kb, 0, kb)?;
    let mut safe = Vec::new();
    for (fi, &(k0, len)) in fast.iter().enumerate() {
        for (s0, slen) in split_range(Some(&blocks), n, kb, k0 / 32, len / 32)? {
            safe.push((s0, slen, fi));
        }
    }
    Ok((fast, safe))
}

impl NpuLinear4 {
    /// `w` row-major [N][K] with values in -8..=7, `scale` per output channel.
    pub fn new(ctx: Arc<Ctx>, w: &[i8], scale: &[f32], n: usize, k: usize) -> Result<Self> {
        if k % 32 != 0 {
            bail!("K={k} not a multiple of 32");
        }
        if w.iter().any(|&v| !(-8..=7).contains(&v)) {
            bail!("weights outside int4 range");
        }
        let npad = n.next_multiple_of(64);
        let (ktiles, safe) = pick_ktiles(w, n, k)?;
        let mut ktile_off = Vec::new();
        let mut off = 0;
        for &(_, len) in &ktiles {
            ktile_off.push(off);
            off += npad * len / 2;
        }
        let mut buf = ctx
            .dev
            .alloc(off, dev::MEM_NON_CONTIGUOUS | dev::MEM_IOMMU)?;
        {
            // Per K tile: [npad/64][len/32][64 n][32 k] nibbles, even k in the high nibble.
            let mut packed = vec![0u8; off];
            let mut rest = packed.as_mut_slice();
            for &(k0, len) in &ktiles {
                let (tile, r) = rest.split_at_mut(npad * len / 2);
                rest = r;
                tile.par_chunks_mut(64 * len / 2)
                    .enumerate()
                    .for_each(|(oc1, dst)| {
                        let mut i = 0;
                        for ic1 in 0..len / 32 {
                            for oc2 in 0..64 {
                                let row = oc1 * 64 + oc2;
                                for ic2 in (0..32).step_by(2) {
                                    let (a, b) = if row < n {
                                        let base = row * k + k0 + ic1 * 32 + ic2;
                                        (w[base], w[base + 1])
                                    } else {
                                        (0, 0)
                                    };
                                    dst[i] = ((a as u8) << 4) | (b as u8 & 15);
                                    i += 1;
                                }
                            }
                        }
                    });
            }
            buf.bytes_mut()[..off].copy_from_slice(&packed);
        }
        let corr = (0..n)
            .into_par_iter()
            .map(|r| 8 * w[r * k..(r + 1) * k].iter().map(|&v| v as i32).sum::<i32>())
            .collect();
        Ok(NpuLinear4 {
            ctx,
            w: buf,
            n,
            npad,
            k,
            ktiles,
            safe,
            reruns: std::sync::atomic::AtomicUsize::new(0),
            ktile_off,
            scale: scale.to_vec(),
            corr,
            plans: Mutex::new(HashMap::new()),
        })
    }

    /// Tokens per program so that input and output scratch fit (sized for the safe tiles, which may rerun).
    fn m_chunk(&self) -> usize {
        let per_token_out = 2 * self.npad * 2 * self.safe.len();
        self.ctx
            .m_chunk
            .min(SLOT_OUT / per_token_out)
            .min(SLOT_IN / self.k)
            .max(1)
    }

    fn plan(&self, m: usize, slot: usize, safe: bool) -> Result<Arc<Plan>> {
        if let Some(p) = self
            .plans
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(m, slot, safe))
        {
            return Ok(p.clone());
        }
        let ctx = &self.ctx;
        let rows = 2 * m;
        let tiles: Vec<(usize, usize, usize)> = if safe {
            self.safe.clone()
        } else {
            self.ktiles
                .iter()
                .enumerate()
                .map(|(i, &(k0, len))| (k0, len, i))
                .collect()
        };
        let kt = tiles.iter().map(|t| t.1).max().unwrap_or(32);
        // One feature line (W*kt nibbles) <= 128 KiB; input tile <= 11 CBUF banks; rows even (h, l pairs).
        let wmax = ((262144 / kt) & !1).clamp(2, 2046);
        let cap = (((720896 / kt) / wmax) * wmax).clamp(wmax, 512.max(wmax));
        let mut mtiles = Vec::new();
        let mut m0 = 0;
        while m0 < rows {
            let left = rows - m0;
            let take = if left <= wmax {
                left
            } else {
                (left.min(cap) / wmax) * wmax
            };
            mtiles.push((m0, take));
            m0 += take;
        }
        // Fast plans use wide N tiles over whole fast K tiles. Safe tiles are sub-ranges of a fast tile, whose
        // weights are contiguous only per 64-column block, so safe plans use 64-column N tiles.
        let ntiles: Vec<(usize, usize)> = if safe {
            (0..self.npad).step_by(64).map(|n0| (n0, 64)).collect()
        } else {
            let base = mtiles.len() * tiles.len();
            // Tasks are split evenly over the cores: make their count a multiple of the core count if N allows.
            let cores = ctx.cores.max(1) as usize;
            let mut want = self.npad.div_ceil(NT_MAX);
            while (base * want) % cores != 0 && want < self.npad / 64 {
                want += 1;
            }
            let want = want.min(self.npad / 64);
            let nt = (self.npad.div_ceil(want)).next_multiple_of(64);
            (0..self.npad)
                .step_by(nt)
                .map(|n0| (n0, nt.min(self.npad - n0)))
                .collect()
        };
        let in_base = (ctx.input_addr() + (slot * SLOT_IN) as u64) as u32;
        let out_base = (ctx.output_addr() + (slot * SLOT_OUT) as u64) as u32;
        if rows * self.k / 2 > SLOT_IN || rows * self.npad * 2 * tiles.len() > SLOT_OUT {
            bail!(
                "NPU scratch too small for M={m} K={} N={}",
                self.k,
                self.npad
            );
        }
        let mut items = Vec::new();
        for (ti, &(k0, klen, fi)) in tiles.iter().enumerate() {
            let (fk0, flen) = self.ktiles[fi];
            for &(r0, mrows) in &mtiles {
                let w = mrows.min(wmax);
                for &(n0, ncols) in &ntiles {
                    let s = Shape::new4(mrows as u32, klen as u32, ncols as u32, w as u32)?;
                    // Fast tile fi: [npad/64][flen/32][64][32] nibbles; a 64-column block holds its K blocks in order.
                    let woff = self.ktile_off[fi] + n0 * flen / 2 + (k0 - fk0) / 32 * 64 * 16;
                    let a = Addrs {
                        input: in_base + (r0 * self.k / 2 + k0 * mrows / 2) as u32,
                        weights: self.w.dma_addr as u32 + woff as u32,
                        bias: ctx.bias_addr(),
                        output: out_base
                            + ((ti * rows * self.npad + r0 * self.npad + n0 * mrows) * 2) as u32,
                    };
                    items.push((s, a, OutCfg::acc_i4(&s)));
                }
            }
        }
        let prog = Program::build(&ctx.dev, &items, ctx.cores)?;
        let p = Arc::new(Plan {
            prog,
            nk: tiles.len(),
            mtiles,
            ntiles,
        });
        if m <= 4 || m == self.m_chunk() {
            self.plans
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((m, slot, safe), p.clone());
        }
        Ok(p)
    }

    pub fn debug_tasks(&self, m: usize) -> Result<String> {
        let p = self.plan(m.min(self.m_chunk()), 0, false)?;
        Ok(format!(
            "{} (ktiles {:?}, mtiles {}, ntiles {})",
            p.prog.ntasks(),
            self.ktiles,
            p.mtiles.len(),
            p.ntiles.len()
        ))
    }

    /// x: [t][K] f32 -> [t][N] f32. Prompts longer than one chunk are pipelined over two scratch slots: while
    /// the NPU runs chunk i, the CPU reduces chunk i-1 and quantizes/packs chunk i+1.
    pub fn forward(&self, x: &[f32], t: usize) -> Result<Vec<f32>> {
        self.forward_glu(x, t, None)
    }

    /// With `glu = Some(inter)` the weights are [gate | up] (N = 2*inter) and the result is the MLP activation
    /// silu(gate) * up, [t][inter], computed in the reduce (the [t][N] output is never written).
    pub fn forward_glu(&self, x: &[f32], t: usize, glu: Option<usize>) -> Result<Vec<f32>> {
        let (k, n) = (self.k, self.n);
        if let Some(i) = glu {
            if 2 * i != n || i % 64 != 0 {
                bail!("GLU split {i} does not fit N={n}");
            }
        }
        let wout = glu.unwrap_or(n);
        let mut y = vec![0f32; t * wout];
        let chunk = self.m_chunk();
        let ctx = &self.ctx;
        let mut input = ctx.input.lock().unwrap_or_else(|e| e.into_inner());
        let output = ctx.output.lock().unwrap_or_else(|e| e.into_inner());
        let prof = std::env::var_os("TALON_PROF").is_some();
        let pipe = std::env::var_os("TALON_NO_PIPE").is_none();
        let starts: Vec<usize> = (0..t).step_by(chunk).collect();
        let mut ys: Vec<&mut [f32]> = y.chunks_mut(chunk * wout).collect();
        if starts.len() == 1 || !pipe {
            for (i, &r0) in starts.iter().enumerate() {
                let m = chunk.min(t - r0);
                let tq = std::time::Instant::now();
                let (plan, xs) = self.prep(&x[r0 * k..(r0 + m) * k], m, 0, &mut input, false)?;
                let tp = tq.elapsed().as_secs_f64() * 1e6;
                let t1 = std::time::Instant::now();
                let hw = plan.prog.run(&ctx.dev)?;
                let t2 = std::time::Instant::now();
                if self.reduce(&plan, m, 0, &output, &xs, ys[i], glu)? {
                    self.rerun_safe(&x[r0 * k..(r0 + m) * k], m, &mut input, &output, ys[i], glu)?;
                }
                if prof {
                    eprintln!(
                        "  npu4 M={m} K={k} N={n} kt={}: prep {tp:.0} submit {:.0} (hw {:.0}) reduce {:.0} total {:.0} µs",
                        self.ktiles.len(),
                        (t2 - t1).as_secs_f64() * 1e6,
                        hw as f64 / 1e3,
                        t2.elapsed().as_secs_f64() * 1e6,
                        tq.elapsed().as_secs_f64() * 1e6
                    );
                }
            }
            return Ok(y);
        }
        let tq = std::time::Instant::now();
        let m_of = |i: usize| chunk.min(t - starts[i]);
        let xrows = |i: usize| &x[starts[i] * k..(starts[i] + m_of(i)) * k];
        let mut cur = self.prep(xrows(0), m_of(0), 0, &mut input, false)?;
        let mut saturated: Vec<usize> = Vec::new();
        let mut prev: Option<(usize, Arc<Plan>, Vec<f32>)> = None;
        let mut hw_total = 0i64;
        for i in 0..starts.len() {
            let slot = i % 2;
            let (plan, xs) = cur;
            let started = std::sync::atomic::AtomicBool::new(false);
            let (hw, next) = std::thread::scope(
                |sc| -> Result<(i64, Option<(Arc<Plan>, Vec<f32>)>)> {
                    let ts = std::time::Instant::now();
                    let (prog, dev) = (&plan.prog, &ctx.dev);
                    let st = &started;
                    let npu = sc.spawn(move || {
                        st.store(true, std::sync::atomic::Ordering::Release);
                        let r = prog.run(dev);
                        (r, ts.elapsed().as_secs_f64() * 1e6)
                    });
                    // The CPU work below takes every core: wait until the submit thread is running, else the
                    // scheduler can leave it waiting until the reduce is done and the overlap is lost.
                    while !st.load(std::sync::atomic::Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                    std::thread::sleep(std::time::Duration::from_micros(50));
                    if let Some((j, pp, pxs)) = &prev {
                        if self.reduce(pp, m_of(*j), j % 2, &output, pxs, ys[*j], glu)? {
                            saturated.push(*j);
                        }
                    }
                    let tr = ts.elapsed().as_secs_f64() * 1e6;
                    let next = if i + 1 < starts.len() {
                        Some(self.prep(xrows(i + 1), m_of(i + 1), 1 - slot, &mut input, false)?)
                    } else {
                        None
                    };
                    let tp = ts.elapsed().as_secs_f64() * 1e6;
                    let (hw, done) = npu
                        .join()
                        .map_err(|_| anyhow::anyhow!("NPU thread panicked"))?;
                    let hw = hw?;
                    if prof {
                        eprintln!(
                        "    pipe chunk {i}: npu done {done:.0} (hw {:.0}), reduce prev until {tr:.0}, prep next until {tp:.0}, joined {:.0} µs",
                        hw as f64 / 1e3,
                        ts.elapsed().as_secs_f64() * 1e6
                    );
                    }
                    Ok((hw, next))
                },
            )?;
            hw_total += hw;
            prev = Some((i, plan, xs));
            match next {
                Some(nx) => cur = nx,
                None => break,
            }
        }
        if let Some((j, pp, pxs)) = &prev {
            if self.reduce(pp, m_of(*j), j % 2, &output, pxs, ys[*j], glu)? {
                saturated.push(*j);
            }
        }
        for j in saturated {
            self.rerun_safe(xrows(j), m_of(j), &mut input, &output, ys[j], glu)?;
        }
        if prof {
            eprintln!(
                "  npu4 pipelined M={t} K={k} N={n} kt={} chunks {}: hw {:.0} total {:.0} µs",
                self.ktiles.len(),
                starts.len(),
                hw_total as f64 / 1e3,
                tq.elapsed().as_secs_f64() * 1e6
            );
        }
        Ok(y)
    }

    /// A chunk whose fast-tile partials hit the int16 limit: run it again with the int16-safe tiles (exact).
    fn rerun_safe(
        &self,
        x: &[f32],
        m: usize,
        input: &mut Buffer,
        output: &Buffer,
        y: &mut [f32],
        glu: Option<usize>,
    ) -> Result<()> {
        let n = self
            .reruns
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("TALON_PROF").is_some() || n == 0 {
            eprintln!(
                "talon: int16 limit hit in a W4 linear (K={} N={} M={m}), rerun with safe K tiles",
                self.k, self.n
            );
        }
        let (plan, xs) = self.prep(x, m, 0, input, true)?;
        plan.prog.run(&self.ctx.dev)?;
        if self.reduce(&plan, m, 0, output, &xs, y, glu)? {
            bail!(
                "int16 limit hit with safe K tiles (K={} N={})",
                self.k,
                self.n
            );
        }
        Ok(())
    }

    /// Quantizes m rows, writes the h/l nibble rows into input slot `slot` and syncs them to the device.
    fn prep(
        &self,
        x: &[f32],
        m: usize,
        slot: usize,
        input: &mut Buffer,
        safe: bool,
    ) -> Result<(Arc<Plan>, Vec<f32>)> {
        let k = self.k;
        let plan = self.plan(m, slot, safe)?;
        let rows = 2 * m;
        #[cfg(target_arch = "aarch64")]
        if std::env::var_os("TALON_SCALAR_PACK").is_none() {
            let xs = self.quant_pack_neon(
                x,
                m,
                &plan,
                &mut input.bytes_mut()[slot * SLOT_IN..slot * SLOT_IN + rows * k / 2],
            );
            self.ctx
                .dev
                .sync_range(input, 1, slot * SLOT_IN, rows * k / 2)?;
            return Ok((plan, xs));
        }
        let (xq, xs) = crate::ops::quantize_rows(x, m, k);
        {
            // Per M tile (byte offset r0*K/2): per K tile [klen/32][mrows][32] nibbles.
            let dst = &mut input.bytes_mut()[slot * SLOT_IN..slot * SLOT_IN + rows * k / 2];
            let mut parts: Vec<(usize, &mut [u8])> = Vec::new();
            let mut rest = dst;
            for &(r0, mrows) in &plan.mtiles {
                let (h, t) = rest.split_at_mut(mrows * k / 2);
                parts.push((r0, h));
                rest = t;
            }
            let ktiles = &self.ktiles;
            let pack_one = |(r0, tile): (usize, &mut [u8])| {
                let mrows = tile.len() * 2 / k;
                for pr in 0..mrows {
                    let p = r0 + pr;
                    let row = &xq[(p / 2) * k..(p / 2 + 1) * k];
                    let lo = p % 2 == 1;
                    let split = |v: i8| -> u8 {
                        if lo {
                            ((v as u8 & 15) ^ 8) & 15
                        } else {
                            ((v >> 4) as u8) & 15
                        }
                    };
                    for &(k0, klen) in ktiles {
                        let tb = k0 * mrows / 2;
                        for g in 0..klen / 32 {
                            let d = tb + g * mrows * 16 + pr * 16;
                            let src = &row[k0 + g * 32..k0 + g * 32 + 32];
                            for j in 0..16 {
                                tile[d + j] = (split(src[2 * j]) << 4) | split(src[2 * j + 1]);
                            }
                        }
                    }
                }
            };
            if m <= 4 {
                parts.into_iter().for_each(pack_one);
            } else {
                parts.into_par_iter().for_each(pack_one);
            }
        }
        self.ctx
            .dev
            .sync_range(input, 1, slot * SLOT_IN, rows * k / 2)?;
        Ok((plan, xs))
    }

    /// quantize_rows + nibble packing in one NEON pass per token (same values: round half away from zero,
    /// clamp to +-127). Returns the per-token scales.
    #[cfg(target_arch = "aarch64")]
    fn quant_pack_neon(&self, x: &[f32], m: usize, plan: &Plan, dst: &mut [u8]) -> Vec<f32> {
        use std::arch::aarch64::*;
        let k = self.k;
        assert!(x.len() >= m * k && dst.len() >= m * k && k % 32 == 0);
        // (token, byte offset of its h row's first 16 bytes, M tile rows): l row is 16 bytes further.
        let mut toks = Vec::with_capacity(m);
        let mut off = 0;
        for &(r0, mrows) in &plan.mtiles {
            for pr in (0..mrows).step_by(2) {
                toks.push(((r0 + pr) / 2, off + pr * 16, mrows));
            }
            off += mrows * k / 2;
        }
        let mut xs = vec![1f32; m];
        let dp = SendPtr(dst.as_mut_ptr() as *mut f32);
        let one = |(&(r, o, mrows), sr): (&(usize, usize, usize), &mut f32)| {
            let dp = &dp;
            let row = &x[r * k..(r + 1) * k];
            // SAFETY: row has k floats; token r writes 16 bytes at o + g*mrows*16 (h) and +16 (l) for each
            // 32-channel group g, all inside dst (checked above) and disjoint from every other token's bytes.
            unsafe {
                let mut mx = vdupq_n_f32(0.0);
                for i in (0..k).step_by(4) {
                    mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(row.as_ptr().add(i))));
                }
                let mv = vmaxvq_f32(mx);
                let scale = if mv == 0.0 { 1.0 } else { mv / 127.0 };
                *sr = scale;
                let inv = 1.0 / scale;
                let d = dp.0 as *mut u8;
                let (f15, x8, lo127) = (vdupq_n_s8(15), vdupq_n_s8(8), vdupq_n_s8(-127));
                for g in 0..k / 32 {
                    let p = row.as_ptr().add(g * 32);
                    let mut h16 = [vdupq_n_s16(0); 4];
                    for (j, hv) in h16.iter_mut().enumerate() {
                        let a =
                            vcvtq_s32_f32(vrndaq_f32(vmulq_n_f32(vld1q_f32(p.add(8 * j)), inv)));
                        let b = vcvtq_s32_f32(vrndaq_f32(vmulq_n_f32(
                            vld1q_f32(p.add(8 * j + 4)),
                            inv,
                        )));
                        *hv = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
                    }
                    let qa = vmaxq_s8(vcombine_s8(vqmovn_s16(h16[0]), vqmovn_s16(h16[1])), lo127);
                    let qb = vmaxq_s8(vcombine_s8(vqmovn_s16(h16[2]), vqmovn_s16(h16[3])), lo127);
                    let hi = |q: int8x16_t| vreinterpretq_u8_s8(vandq_s8(vshrq_n_s8::<4>(q), f15));
                    let lw = |q: int8x16_t| vreinterpretq_u8_s8(veorq_s8(vandq_s8(q, f15), x8));
                    let pack = |a: uint8x16_t, b: uint8x16_t| {
                        vorrq_u8(vshlq_n_u8::<4>(vuzp1q_u8(a, b)), vuzp2q_u8(a, b))
                    };
                    let base = d.add(o + g * mrows * 16);
                    vst1q_u8(base, pack(hi(qa), hi(qb)));
                    vst1q_u8(base.add(16), pack(lw(qa), lw(qb)));
                }
            }
        };
        if m <= 4 {
            toks.iter().zip(xs.iter_mut()).for_each(one);
        } else {
            toks.par_iter().zip(xs.par_iter_mut()).for_each(one);
        }
        xs
    }

    /// Reads output slot `slot` back and writes y[m][N] = (corr + sum_k 16 h + l) * xs * scale.
    #[allow(clippy::too_many_arguments)]
    fn reduce(
        &self,
        plan: &Plan,
        m: usize,
        slot: usize,
        output: &Buffer,
        xs: &[f32],
        y: &mut [f32],
        glu: Option<usize>,
    ) -> Result<bool> {
        let (n, npad) = (self.n, self.npad);
        let rows = 2 * m;
        let out_len = plan.nk * rows * npad * 2;
        let tsync = std::time::Instant::now();
        self.ctx
            .dev
            .sync_range(output, 2, slot * SLOT_OUT, out_len)?;
        if m > 64 && std::env::var_os("TALON_PROF_SYNC").is_some() {
            eprintln!(
                "    sync out {} KB: {:.0} µs",
                out_len / 1024,
                tsync.elapsed().as_secs_f64() * 1e6
            );
        }
        let ob = &output.bytes()[slot * SLOT_OUT..slot * SLOT_OUT + out_len];
        // SAFETY: the slot is page aligned and holds out_len/2 int16 values written by the NPU.
        let out: &[i16] =
            unsafe { std::slice::from_raw_parts(ob.as_ptr() as *const i16, out_len / 2) };
        let nk = plan.nk;
        let (scale, corr) = (&self.scale, &self.corr);
        let mtiles = &plan.mtiles;
        // Jobs = (M tile, N tile, 64-column block). Each walks its 8 column groups row pair by row pair: per group
        // the h and l rows of a token are 32 contiguous bytes per K tile; y gets 256 contiguous bytes per token.
        let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for &(r0, mrows) in mtiles {
            for &(n0, ncols) in &plan.ntiles {
                let cols = ncols.min(n.saturating_sub(n0));
                for c64 in (0..cols).step_by(64) {
                    jobs.push((r0, mrows, n0, c64));
                }
            }
        }
        let yp = SendPtr(y.as_mut_ptr());
        let tile_stride = rows * npad;
        if let Some(inter) = glu {
            #[cfg(target_arch = "aarch64")]
            {
                // Output offset of column block (8 columns) holding `col`, inside M tile (r0, mrows).
                let nt = plan.ntiles[0].1;
                let coff = |r0: usize, mrows: usize, col: usize| {
                    let n0 = col / nt * nt;
                    r0 * npad + n0 * mrows + (col - n0) / 8 * mrows * 8
                };
                let jobs: Vec<(usize, usize, usize)> = mtiles
                    .iter()
                    .flat_map(|&(r0, mrows)| (0..inter).step_by(64).map(move |c| (r0, mrows, c)))
                    .collect();
                let job = |&(r0, mrows, c64): &(usize, usize, usize)| {
                    use std::arch::aarch64::*;
                    let yp = &yp;
                    let mut amax = 0i32;
                    let (mut ag, mut au) = ([0f32; 8], [0f32; 8]);
                    for rb in (0..mrows).step_by(RB) {
                        for g in 0..8 {
                            let cg = c64 + g * 8;
                            let cu = inter + cg;
                            let (bg, bu) = (coff(r0, mrows, cg), coff(r0, mrows, cu));
                            for pr in (rb..(rb + RB).min(mrows)).step_by(2) {
                                amax = amax.max(reduce8(
                                    out,
                                    bg + pr * 8,
                                    tile_stride,
                                    nk,
                                    &corr[cg..cg + 8],
                                    &mut ag,
                                ));
                                amax = amax.max(reduce8(
                                    out,
                                    bu + pr * 8,
                                    tile_stride,
                                    nk,
                                    &corr[cu..cu + 8],
                                    &mut au,
                                ));
                                let r = (r0 + pr) / 2;
                                let xsr = xs[r];
                                // SAFETY: row r, columns cg..cg+8 of the [m][inter] result belong to this job only;
                                // NEON is mandatory on aarch64.
                                unsafe {
                                    let dst = yp.0.add(r * inter + cg);
                                    for h in 0..2 {
                                        let gv = vmulq_f32(
                                            vmulq_n_f32(vld1q_f32(ag.as_ptr().add(4 * h)), xsr),
                                            vld1q_f32(scale.as_ptr().add(cg + 4 * h)),
                                        );
                                        let uv = vmulq_f32(
                                            vmulq_n_f32(vld1q_f32(au.as_ptr().add(4 * h)), xsr),
                                            vld1q_f32(scale.as_ptr().add(cu + 4 * h)),
                                        );
                                        let one = vdupq_n_f32(1.0);
                                        let sg = vdivq_f32(
                                            gv,
                                            vaddq_f32(one, crate::ops::exp4(vnegq_f32(gv))),
                                        );
                                        vst1q_f32(dst.add(4 * h), vmulq_f32(sg, uv));
                                    }
                                }
                            }
                        }
                    }
                    amax >= i16::MAX as i32
                };
                let sat = if m <= 4 {
                    jobs.iter().map(job).fold(false, |a, b| a | b)
                } else {
                    jobs.par_iter().map(job).reduce(|| false, |a, b| a | b)
                };
                return Ok(sat);
            }
            #[cfg(not(target_arch = "aarch64"))]
            bail!("GLU reduce needs aarch64 (inter {inter})");
        }
        let job = |&(r0, mrows, n0, c64): &(usize, usize, usize, usize)| {
            let yp = &yp;
            let cb = n0 + c64;
            let lim = (n - cb).min(64);
            let mut sc = [0f32; 64];
            let mut co = [0i32; 64];
            sc[..lim].copy_from_slice(&scale[cb..cb + lim]);
            co[..lim].copy_from_slice(&corr[cb..cb + lim]);
            // Group outer, rows inner: two sequential read streams per K tile; the job's y block stays in cache.
            // Blocks of RB physical rows: the block's y rows (64 columns each) stay in L1 across the 8 groups
            // instead of one strided store per row and group (a TLB miss each for wide N).
            let mut acc = [0f32; 8];
            let mut amax = 0i32;
            for rb in (0..mrows).step_by(RB) {
                for g in 0..lim.div_ceil(8) {
                    let gl = (lim - g * 8).min(8);
                    let gb = r0 * npad + n0 * mrows + (c64 / 8 + g) * mrows * 8;
                    let pe = (rb + RB).min(mrows);
                    #[cfg(target_arch = "aarch64")]
                    if gl == 8 {
                        // Whole group: accumulate, scale and store in NEON registers (same arithmetic as below).
                        amax = amax.max(reduce_rows8(
                            out,
                            gb,
                            rb,
                            pe,
                            tile_stride,
                            nk,
                            &co[g * 8..g * 8 + 8],
                            &sc[g * 8..g * 8 + 8],
                            xs,
                            r0,
                            // SAFETY: rows (r0+rb)/2.. of y, columns cb+g*8..+8 belong to this job only.
                            unsafe { yp.0.add(cb + g * 8) },
                            n,
                        ));
                        continue;
                    }
                    for pr in (rb..pe).step_by(2) {
                        amax = amax.max(reduce8(
                            out,
                            gb + pr * 8,
                            tile_stride,
                            nk,
                            &co[g * 8..g * 8 + 8],
                            &mut acc,
                        ));
                        let r = (r0 + pr) / 2;
                        let xsr = xs[r];
                        // SAFETY: row r, columns cb+g*8.. of y belong to this job only (one M tile, one column block).
                        let yr = unsafe {
                            std::slice::from_raw_parts_mut(yp.0.add(r * n + cb + g * 8), gl)
                        };
                        for j in 0..gl {
                            yr[j] = acc[j] * xsr * sc[g * 8 + j];
                        }
                    }
                }
            }
            // A partial at the int16 limit may have been clamped: the caller reruns the chunk with safe tiles.
            amax >= i16::MAX as i32
        };
        let sat = if m <= 4 {
            jobs.iter().map(job).fold(false, |a, b| a | b)
        } else {
            jobs.par_iter().map(job).reduce(|| false, |a, b| a | b)
        };
        Ok(sat)
    }
}

/// acc[0..8] = (corr + sum over K tiles of 16*h + l) as f32, where h = out[b..b+8], l = out[b+8..b+16] of each tile.
/// Returns the largest |partial| seen (32767 for a clamped one).
#[inline]
fn reduce8(out: &[i16], b: usize, stride: usize, nk: usize, corr: &[i32], acc: &mut [f32]) -> i32 {
    assert!(b + (nk - 1) * stride + 16 <= out.len() && corr.len() == 8 && acc.len() == 8);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds checked above; NEON is always present on aarch64.
    unsafe {
        use std::arch::aarch64::*;
        let mut lo = vld1q_s32(corr.as_ptr());
        let mut hi = vld1q_s32(corr.as_ptr().add(4));
        let mut mx = vdupq_n_s16(0);
        for ki in 0..nk {
            let p = out.as_ptr().add(b + ki * stride);
            let h = vld1q_s16(p);
            let l = vld1q_s16(p.add(8));
            mx = vmaxq_s16(mx, vmaxq_s16(vqabsq_s16(h), vqabsq_s16(l)));
            lo = vmlal_n_s16(lo, vget_low_s16(h), 16);
            hi = vmlal_high_n_s16(hi, h, 16);
            lo = vaddw_s16(lo, vget_low_s16(l));
            hi = vaddw_high_s16(hi, l);
        }
        vst1q_f32(acc.as_mut_ptr(), vcvtq_f32_s32(lo));
        vst1q_f32(acc.as_mut_ptr().add(4), vcvtq_f32_s32(hi));
        vmaxvq_s16(mx) as i32
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut a = [0i32; 8];
        a.copy_from_slice(corr);
        let mut mx = 0i32;
        for ki in 0..nk {
            let hl = &out[b + ki * stride..b + ki * stride + 16];
            for j in 0..8 {
                a[j] += 16 * hl[j] as i32 + hl[8 + j] as i32;
            }
            mx = mx.max(
                hl.iter()
                    .map(|v| (*v as i32).abs().min(32767))
                    .max()
                    .unwrap_or(0),
            );
        }
        for j in 0..8 {
            acc[j] = a[j] as f32;
        }
        mx
    }
}

/// reduce8 + scaling for physical rows rb..pe (step 2) of one 8-column group: y[r][0..8] =
/// (corr + sum 16h + l) as f32 * xs[r] * scale, written at y0 + r * ys. Returns max |partial|.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
fn reduce_rows8(
    out: &[i16],
    gb: usize,
    rb: usize,
    pe: usize,
    stride: usize,
    nk: usize,
    corr: &[i32],
    scale: &[f32],
    xs: &[f32],
    r0: usize,
    y0: *mut f32,
    ys: usize,
) -> i32 {
    use std::arch::aarch64::*;
    // Last row pair starts at pe - 2 (physical rows come in h/l pairs, so pe - rb is even).
    assert!(
        corr.len() == 8
            && scale.len() == 8
            && pe >= rb + 2
            && (pe - rb) % 2 == 0
            && gb + (pe - 2) * 8 + (nk - 1) * stride + 16 <= out.len()
            && (r0 + pe - 2) / 2 < xs.len()
    );
    // SAFETY: every load is inside `out` (checked above); the caller owns the y rows written; NEON is mandatory.
    unsafe {
        let (c_lo, c_hi) = (vld1q_s32(corr.as_ptr()), vld1q_s32(corr.as_ptr().add(4)));
        let (s_lo, s_hi) = (vld1q_f32(scale.as_ptr()), vld1q_f32(scale.as_ptr().add(4)));
        let mut mx = vdupq_n_s16(0);
        let base = out.as_ptr().add(gb);
        let nt = nt_stores() && pe - rb >= 16;
        for pr in (rb..pe).step_by(2) {
            let (mut lo, mut hi) = (c_lo, c_hi);
            let mut p = base.add(pr * 8);
            for _ in 0..nk {
                let h = vld1q_s16(p);
                let l = vld1q_s16(p.add(8));
                mx = vmaxq_s16(mx, vmaxq_s16(vqabsq_s16(h), vqabsq_s16(l)));
                lo = vmlal_n_s16(lo, vget_low_s16(h), 16);
                hi = vmlal_high_n_s16(hi, h, 16);
                lo = vaddw_s16(lo, vget_low_s16(l));
                hi = vaddw_high_s16(hi, l);
                p = p.add(stride);
            }
            let r = (r0 + pr) / 2;
            let xv = *xs.get_unchecked(r);
            let d = y0.add(r * ys);
            let (a, b) = (
                vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(lo), xv), s_lo),
                vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(hi), xv), s_hi),
            );
            if nt {
                // Non-temporal pair store: y is too large to stay cached, skip the line fill a normal store does.
                std::arch::asm!("stnp {a:q}, {b:q}, [{d}]", a = in(vreg) a, b = in(vreg) b, d = in(reg) d,
                    options(nostack, preserves_flags));
            } else {
                vst1q_f32(d, a);
                vst1q_f32(d.add(4), b);
            }
        }
        vmaxvq_s16(mx) as i32
    }
}

/// Non-temporal stores in the prompt reduce (TALON_NO_NT=1 off).
#[cfg(target_arch = "aarch64")]
fn nt_stores() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TALON_NO_NT").is_none())
}

/// Physical rows (2 per token) per reduce block.
const RB: usize = 64;

struct SendPtr(*mut f32);
// SAFETY: used only to hand disjoint column ranges of one output slice to rayon workers.
unsafe impl Sync for SendPtr {}

/// Either NPU linear; the model holds this.
pub enum AnyLinear {
    I8(super::linear::NpuLinear),
    I4(NpuLinear4),
    /// Output rows [0, split) on the NPU, the rest on the CPU at the same time (large vocab heads:
    /// the NPU alone is bound by DDR, the A76 cores add their own bandwidth).
    Split {
        npu: Box<AnyLinear>,
        cpu: Box<crate::weights::Linear>,
        split: usize,
        n: usize,
    },
    /// Debug (TALON_CHECK4=1): run on the NPU and the CPU, report any difference.
    Checked {
        npu: Box<AnyLinear>,
        cpu: Box<crate::weights::Linear>,
        id: usize,
    },
}

impl AnyLinear {
    /// For a fused [gate | up] linear: silu(gate) * up, [t][inter]. The int4 path does it inside the reduce.
    pub fn forward_glu(&self, x: &[f32], t: usize, inter: usize) -> Result<Vec<f32>> {
        if let AnyLinear::I4(l) = self {
            if !crate::ops::exact()
                && cfg!(target_arch = "aarch64")
                && std::env::var_os("TALON_NO_GLU").is_none()
            {
                return l.forward_glu(x, t, Some(inter));
            }
        }
        let gu = self.forward(x, t)?;
        let mut act = vec![0f32; t * inter];
        for (a, g) in act.chunks_mut(inter).zip(gu.chunks(2 * inter)) {
            crate::ops::silu_mul(a, &g[..inter], &g[inter..]);
        }
        Ok(act)
    }

    pub fn forward(&self, x: &[f32], t: usize) -> Result<Vec<f32>> {
        match self {
            AnyLinear::I8(l) => l.forward(x, t),
            AnyLinear::I4(l) => l.forward(x, t),
            AnyLinear::Split { npu, cpu, split, n } => {
                let (a, b) = rayon::join(|| npu.forward(x, t), || crate::ops::linear(cpu, x, t));
                let a = a?;
                let (split, n) = (*split, *n);
                let mut y = vec![0f32; t * n];
                for r in 0..t {
                    y[r * n..r * n + split].copy_from_slice(&a[r * split..(r + 1) * split]);
                    y[r * n + split..(r + 1) * n]
                        .copy_from_slice(&b[r * (n - split)..(r + 1) * (n - split)]);
                }
                Ok(y)
            }
            AnyLinear::Checked { npu, cpu, id } => {
                let a = npu.forward(x, t)?;
                let b = crate::ops::linear(cpu, x, t);
                let n = cpu.n();
                let mut bad = 0usize;
                let mut first = None;
                let mut maxd = 0f32;
                for (i, (u, v)) in a.iter().zip(&b).enumerate() {
                    if u.to_bits() != v.to_bits() {
                        bad += 1;
                        maxd = maxd.max((u - v).abs());
                        first.get_or_insert((i / n, i % n, *u, *v));
                    }
                }
                if bad > 0 {
                    eprintln!("CHECK4 linear#{id} M={t} K={} N={n}: {bad} differ, max |d| {maxd:e}, first {first:?}", cpu.k());
                    let rows: Vec<usize> = (0..t)
                        .filter(|&r| {
                            (0..n).any(|c| a[r * n + c].to_bits() != b[r * n + c].to_bits())
                        })
                        .collect();
                    let cols_bad = |r: usize| {
                        (0..n)
                            .filter(|&c| a[r * n + c].to_bits() != b[r * n + c].to_bits())
                            .count()
                    };
                    eprintln!(
                        "  plan {}; bad rows {} first..last {:?}..{:?}; row {} bad cols {}",
                        npu.debug_tasks(t.min(512))?,
                        rows.len(),
                        rows.first(),
                        rows.last(),
                        rows[0],
                        cols_bad(rows[0])
                    );
                    let xr = &x[rows[0] * cpu.k()..(rows[0] + 1) * cpu.k()];
                    let mx = xr.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let nonfinite = x.iter().filter(|v| !v.is_finite()).count();
                    eprintln!("  x row max |x| {mx:e}, nonfinite in x {nonfinite}");
                    if let Ok(path) = std::env::var("TALON_CHECK4_DUMP") {
                        let mut f = Vec::new();
                        for v in x {
                            f.extend_from_slice(&v.to_le_bytes());
                        }
                        let _ = std::fs::write(format!("{path}.{id}.x"), f);
                    }
                }
                Ok(b)
            }
        }
    }

    pub fn debug_tasks(&self, m: usize) -> Result<String> {
        match self {
            AnyLinear::I8(l) => l.debug_tasks(m),
            AnyLinear::I4(l) => l.debug_tasks(m),
            AnyLinear::Split { npu, split, .. } => {
                Ok(format!("{} (+CPU rows from {split})", npu.debug_tasks(m)?))
            }
            AnyLinear::Checked { npu, .. } => npu.debug_tasks(m),
        }
    }
}
