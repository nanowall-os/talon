// SPDX-License-Identifier: Apache-2.0
//! CPU operators. Activations are row-major f32 `[T, D]`.

use crate::weights::Linear;
use half::bf16;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Coarse decode profiler (TALON_PROF_SECTIONS=1): ns per section.
pub static PROF: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub const PROF_NAMES: [&str; 6] = [
    "npu_linear",
    "cpu_linear",
    "deltanet_core",
    "attn_core",
    "mlp_act",
    "forward_total",
];

pub fn prof_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TALON_PROF_SECTIONS").is_some())
}

pub struct ProfGuard(usize, std::time::Instant);
impl Drop for ProfGuard {
    fn drop(&mut self) {
        PROF[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}
pub fn prof(slot: usize) -> Option<ProfGuard> {
    prof_on().then(|| ProfGuard(slot, std::time::Instant::now()))
}

/// Dynamic per-token INT8 activation quantisation: scale = max|x| / 127, round half away from zero, clamp ±127.
pub fn quantize_rows(x: &[f32], t: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; t * k];
    let mut s = vec![1f32; t];
    let one = |row: &[f32], qr: &mut [i8], sr: &mut f32| {
        let m = row.iter().fold(0f32, |a, v| a.max(v.abs()));
        let scale = if m == 0.0 { 1.0 } else { m / 127.0 };
        *sr = scale;
        let inv = 1.0 / scale;
        for (d, v) in qr.iter_mut().zip(row) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    };
    if t >= 8 {
        q.par_chunks_mut(k)
            .zip(s.par_iter_mut())
            .zip(x.par_chunks(k))
            .for_each(|((qr, sr), row)| one(row, qr, sr));
    } else {
        for r in 0..t {
            one(
                &x[r * k..(r + 1) * k],
                &mut q[r * k..(r + 1) * k],
                &mut s[r],
            );
        }
    }
    (q, s)
}

#[inline]
/// SDOT dot product (ARMv8.2 dotprod, present on the RK3588's A55/A76). len must be a multiple of 16.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_sdot(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len()) / 64 * 64;
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [vdupq_n_s32(0); 4];
    let mut o = 0;
    while o < n {
        for (u, ac) in acc.iter_mut().enumerate() {
            let (x, y) = (vld1q_s8(pa.add(o + 16 * u)), vld1q_s8(pb.add(o + 16 * u)));
            // vdotq_s32 is still unstable (stdarch_neon_dotprod); the instruction itself via asm.
            std::arch::asm!(
                "sdot {acc:v}.4s, {x:v}.16b, {y:v}.16b",
                acc = inout(vreg) *ac,
                x = in(vreg) x,
                y = in(vreg) y,
                options(pure, nomem, nostack)
            );
        }
        o += 64;
    }
    let mut s = vaddvq_s32(vaddq_s32(
        vaddq_s32(acc[0], acc[1]),
        vaddq_s32(acc[2], acc[3]),
    ));
    for i in n..a.len().min(b.len()) {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

/// Four activation rows by four channels per tile. The 16 accumulators stay in
/// registers while each activation and weight vector feeds four dot products.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_tile(x: &[i8], w: &[i8], k: usize) -> [[i32; 4]; 4] {
    use std::arch::aarch64::*;
    debug_assert!(x.len() >= 4 * k && w.len() >= 4 * k && k.is_multiple_of(16));
    let mut acc = [[vdupq_n_s32(0); 4]; 4];
    for off in (0..k).step_by(16) {
        let b: [int8x16_t; 4] = std::array::from_fn(|j| vld1q_s8(w.as_ptr().add(j * k + off)));
        for (r, row) in acc.iter_mut().enumerate() {
            let a = vld1q_s8(x.as_ptr().add(r * k + off));
            for (dest, weight) in row.iter_mut().zip(b) {
                std::arch::asm!("sdot {dst:v}.4s, {a:v}.16b, {b:v}.16b",
                    dst=inout(vreg) *dest,a=in(vreg) a,b=in(vreg) weight,options(pure,nomem,nostack));
            }
        }
    }
    acc.map(|row| row.map(|a| vaddvq_s32(a)))
}

fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the CPU reports dotprod; loads stay inside both slices.
        return unsafe { dot_i8_sdot(a, b) };
    }
    let mut acc = [0i32; 16];
    let chunks = a.len() / 16;
    for c in 0..chunks {
        let (x, y) = (&a[c * 16..c * 16 + 16], &b[c * 16..c * 16 + 16]);
        for i in 0..16 {
            acc[i] += x[i] as i32 * y[i] as i32;
        }
    }
    let mut sum: i32 = acc.iter().sum();
    for i in chunks * 16..a.len() {
        sum += a[i] as i32 * b[i] as i32;
    }
    sum
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let chunks = n / 16;
        // SAFETY: NEON is mandatory on aarch64; every load reads 4 lanes inside [0, chunks*16) <= n.
        let mut sum = unsafe {
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc = [vdupq_n_f32(0.0); 4];
            for c in 0..chunks {
                let o = c * 16;
                acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(o)), vld1q_f32(pb.add(o)));
                acc[1] = vfmaq_f32(acc[1], vld1q_f32(pa.add(o + 4)), vld1q_f32(pb.add(o + 4)));
                acc[2] = vfmaq_f32(acc[2], vld1q_f32(pa.add(o + 8)), vld1q_f32(pb.add(o + 8)));
                acc[3] = vfmaq_f32(acc[3], vld1q_f32(pa.add(o + 12)), vld1q_f32(pb.add(o + 12)));
            }
            vaddvq_f32(vaddq_f32(
                vaddq_f32(acc[0], acc[1]),
                vaddq_f32(acc[2], acc[3]),
            ))
        };
        for i in chunks * 16..n {
            sum += a[i] * b[i];
        }
        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut acc = [0f32; 8];
        let chunks = n / 8;
        for c in 0..chunks {
            for i in 0..8 {
                acc[i] += a[c * 8 + i] * b[c * 8 + i];
            }
        }
        let mut sum: f32 = acc.iter().sum();
        for i in chunks * 8..n {
            sum += a[i] * b[i];
        }
        sum
    }
}

pub fn selected_scores(lin: &Linear, x: &[f32], ids: &[u32]) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        x.len() == lin.k() && ids.iter().all(|&id| (id as usize) < lin.n()),
        "invalid selection shape"
    );
    if let Linear::Q8 { w, scale, k, .. } = lin {
        let (q, xs) = quantize_rows(x, 1, *k);
        Ok(ids
            .iter()
            .map(|&id| {
                let j = id as usize;
                dot_i8(&q, &w[j * k..(j + 1) * k]) as f32 * xs[0] * scale[j]
            })
            .collect())
    } else {
        let scores = linear(lin, x, 1);
        Ok(ids.iter().map(|&id| scores[id as usize]).collect())
    }
}

/// y[T,N] = x[T,K] · Wᵀ. Q8 weights use the A8 integer path (i8·i8 → i32, then a_scale · w_scale).
pub fn linear(lin: &Linear, x: &[f32], t: usize) -> Vec<f32> {
    let (n, k) = (lin.n(), lin.k());
    debug_assert_eq!(x.len(), t * k);
    #[cfg(target_os = "linux")]
    if let Linear::Npu { lin, .. } = lin {
        let _p = prof(0);
        // Talon has no CPU copy of these weights; an NPU failure is fatal for the request.
        return lin
            .forward(x, t)
            .unwrap_or_else(|e| panic!("NPU linear failed: {e:#}"));
    }
    let _p = prof(1);
    let mut y = vec![0f32; t * n];
    match lin {
        Linear::Q8 { w, scale, .. } => {
            let (xq, xs) = quantize_rows(x, t, k);
            // Decode and two-row speculative verification. Keep the two scores
            // for a column on the same worker so they share the weight row.
            // Write directly to the result, without allocating a Vec per column.
            if t == 1 || t == 2 {
                let score = |r: usize, j: usize| {
                    let xr = &xq[r * k..(r + 1) * k];
                    dot_i8(xr, &w[j * k..(j + 1) * k]) as f32 * xs[r] * scale[j]
                };
                if n < 256 {
                    for (r, row) in y.chunks_mut(n).enumerate() {
                        for (j, dest) in row.iter_mut().enumerate() {
                            *dest = score(r, j);
                        }
                    }
                } else if t == 1 {
                    y.par_iter_mut()
                        .with_min_len(32)
                        .enumerate()
                        .for_each(|(j, dest)| {
                            *dest = score(0, j);
                        });
                } else {
                    let (first, second) = y.split_at_mut(n);
                    first
                        .par_iter_mut()
                        .zip(second.par_iter_mut())
                        .with_min_len(32)
                        .enumerate()
                        .for_each(|(j, (a, b))| {
                            *a = score(0, j);
                            *b = score(1, j);
                        });
                }
                return y;
            }
            if n < 256 && t > 1 {
                // Narrow outputs (e.g. DeltaNet in_proj_a/b, N=16): too few columns to share, split the rows.
                y.par_chunks_mut(n).enumerate().for_each(|(r, yr)| {
                    let xr = &xq[r * k..(r + 1) * k];
                    for (j, yv) in yr.iter_mut().enumerate() {
                        *yv = dot_i8(xr, &w[j * k..(j + 1) * k]) as f32 * xs[r] * scale[j];
                    }
                });
                return y;
            }
            #[cfg(target_arch = "aarch64")]
            if t >= 4
                && k.is_multiple_of(16)
                && n.is_multiple_of(4)
                && std::arch::is_aarch64_feature_detected!("dotprod")
                && !exact()
            {
                let mut blocks = vec![0f32; n * t];
                blocks
                    .par_chunks_mut(t * 4)
                    .with_min_len(8)
                    .enumerate()
                    .for_each(|(block, output)| {
                        let j = block * 4;
                        let weights = &w[j * k..(j + 4) * k];
                        for r in (0..t / 4 * 4).step_by(4) {
                            // SAFETY: four complete rows and channels, K divisible by 16,
                            // and the CPU feature was checked before spawning workers.
                            let scores = unsafe { dot_tile(&xq[r * k..(r + 4) * k], weights, k) };
                            for (i, scores) in scores.iter().enumerate() {
                                for c in 0..4 {
                                    output[(r + i) * 4 + c] =
                                        scores[c] as f32 * xs[r + i] * scale[j + c];
                                }
                            }
                        }
                        for r in t / 4 * 4..t {
                            for c in 0..4 {
                                output[r * 4 + c] =
                                    dot_i8(&xq[r * k..(r + 1) * k], &weights[c * k..(c + 1) * k])
                                        as f32
                                        * xs[r]
                                        * scale[j + c];
                            }
                        }
                    });
                for (j, block) in blocks.chunks_exact(t * 4).enumerate() {
                    for (r, values) in block.chunks_exact(4).enumerate() {
                        let start = r * n + j * 4;
                        y[start..start + 4].copy_from_slice(values);
                    }
                }
                return y;
            }
            // Parallel over output channels; each worker writes a column block of every row.
            let cols: Vec<(usize, Vec<f32>)> = (0..n)
                .into_par_iter()
                .with_min_len(16)
                .map(|j| {
                    let wr = &w[j * k..(j + 1) * k];
                    let mut out = vec![0f32; t];
                    for r in 0..t {
                        out[r] = dot_i8(&xq[r * k..(r + 1) * k], wr) as f32 * xs[r] * scale[j];
                    }
                    (j, out)
                })
                .collect();
            for (j, out) in cols {
                for r in 0..t {
                    y[r * n + j] = out[r];
                }
            }
        }
        Linear::Bf16 { w, .. } => {
            let bytes = w.bytes();
            let cols: Vec<(usize, Vec<f32>)> = (0..n)
                .into_par_iter()
                .with_min_len(16)
                .map(|j| {
                    let row: Vec<f32> = bytes[j * k * 2..(j + 1) * k * 2]
                        .chunks_exact(2)
                        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .collect();
                    let mut out = vec![0f32; t];
                    for r in 0..t {
                        out[r] = dot_f32(&x[r * k..(r + 1) * k], &row);
                    }
                    (j, out)
                })
                .collect();
            for (j, out) in cols {
                for r in 0..t {
                    y[r * n + j] = out[r];
                }
            }
        }
        #[cfg(target_os = "linux")]
        Linear::Npu { .. } => unreachable!(),
    }
    y
}

/// Qwen3.5 RMSNorm: x / rms(x) · (1 + w).
pub fn rmsnorm_1p(x: &mut [f32], w: &[f32], eps: f32) {
    let d = w.len();
    let one = |row: &mut [f32]| {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for (v, g) in row.iter_mut().zip(w) {
            *v = *v * inv * (1.0 + g);
        }
    };
    // Rows are independent: parallel for prompts (same result per row either way).
    if x.len() >= 8 * d && x.len() >= 16384 {
        x.par_chunks_exact_mut(d).for_each(one);
    } else {
        x.chunks_exact_mut(d).for_each(one);
    }
}

/// x += y, parallel for large slices.
pub fn add_inplace(x: &mut [f32], y: &[f32]) {
    if x.len() >= 65536 {
        x.par_chunks_mut(16384)
            .zip(y.par_chunks(16384))
            .for_each(|(a, b)| {
                for (p, q) in a.iter_mut().zip(b) {
                    *p += q;
                }
            });
    } else {
        for (p, q) in x.iter_mut().zip(y) {
            *p += q;
        }
    }
}

/// Gated RMSNorm of the DeltaNet output: x / rms(x) · w · silu(z).
pub fn rmsnorm_gated(x: &mut [f32], z: &[f32], w: &[f32], eps: f32) {
    let d = w.len();
    for (row, zr) in x.chunks_exact_mut(d).zip(z.chunks_exact(d)) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        if exact() {
            for ((v, g), zz) in row.iter_mut().zip(w).zip(zr) {
                *v = *v * inv * g * silu(*zz);
            }
        } else {
            let mut sz = [0f32; 256];
            for (rc, (zc, wc)) in row.chunks_mut(256).zip(zr.chunks(256).zip(w.chunks(256))) {
                let sz = &mut sz[..rc.len()];
                sz.copy_from_slice(zc);
                silu_inplace(sz);
                for ((v, g), s) in rc.iter_mut().zip(wc).zip(sz.iter()) {
                    *v = *v * inv * g * s;
                }
            }
        }
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// TALON_EXACT=1 keeps the scalar libm paths (bit-identical to earlier builds) instead of the NEON kernels.
pub fn exact() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var_os("TALON_EXACT").is_some())
}

/// exp(x) for 4 lanes: x = n ln2 + r, |r| <= ln2/2, e^r by a degree-6 polynomial, 2^n through the exponent bits.
/// Max relative error about 2e-7 on [-87, 88]; inputs are clamped to that range.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn exp4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(88.0));
    let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
    let r = vfmsq_f32(x, n, vdupq_n_f32(0.693_145_75));
    let r = vfmsq_f32(r, n, vdupq_n_f32(1.428_606_8e-6));
    let mut p = vdupq_n_f32(1.0 / 720.0);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    let e = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
    vmulq_f32(p, vreinterpretq_f32_s32(e))
}

/// x[i] = silu(x[i]).
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if !exact() {
        use std::arch::aarch64::*;
        let n4 = x.len() / 4 * 4;
        // SAFETY: every 4-lane access is inside [0, n4); NEON is mandatory on aarch64.
        unsafe {
            let p = x.as_mut_ptr();
            let one = vdupq_n_f32(1.0);
            for i in (0..n4).step_by(4) {
                let v = vld1q_f32(p.add(i));
                vst1q_f32(p.add(i), vdivq_f32(v, vaddq_f32(one, exp4(vnegq_f32(v)))));
            }
        }
        for v in &mut x[n4..] {
            *v = silu(*v);
        }
        return;
    }
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

/// out[i] = silu(g[i]) * u[i].
pub fn silu_mul(out: &mut [f32], g: &[f32], u: &[f32]) {
    let n = out.len().min(g.len()).min(u.len());
    #[cfg(target_arch = "aarch64")]
    if !exact() {
        use std::arch::aarch64::*;
        let n4 = n / 4 * 4;
        // SAFETY: every 4-lane access is inside [0, n4) of all three slices; NEON is mandatory on aarch64.
        unsafe {
            let one = vdupq_n_f32(1.0);
            for i in (0..n4).step_by(4) {
                let gv = vld1q_f32(g.as_ptr().add(i));
                let s = vdivq_f32(gv, vaddq_f32(one, exp4(vnegq_f32(gv))));
                vst1q_f32(
                    out.as_mut_ptr().add(i),
                    vmulq_f32(s, vld1q_f32(u.as_ptr().add(i))),
                );
            }
        }
        for i in n4..n {
            out[i] = silu(g[i]) * u[i];
        }
        return;
    }
    for i in 0..n {
        out[i] = silu(g[i]) * u[i];
    }
}

/// o[i] *= sigmoid(g[i]).
pub fn mul_sigmoid(o: &mut [f32], g: &[f32]) {
    let n = o.len().min(g.len());
    #[cfg(target_arch = "aarch64")]
    if !exact() {
        use std::arch::aarch64::*;
        let n4 = n / 4 * 4;
        // SAFETY: every 4-lane access is inside [0, n4) of both slices; NEON is mandatory on aarch64.
        unsafe {
            let one = vdupq_n_f32(1.0);
            for i in (0..n4).step_by(4) {
                let s = vdivq_f32(
                    one,
                    vaddq_f32(one, exp4(vnegq_f32(vld1q_f32(g.as_ptr().add(i))))),
                );
                vst1q_f32(
                    o.as_mut_ptr().add(i),
                    vmulq_f32(vld1q_f32(o.as_ptr().add(i)), s),
                );
            }
        }
        for i in n4..n {
            o[i] *= sigmoid(g[i]);
        }
        return;
    }
    for i in 0..n {
        o[i] *= sigmoid(g[i]);
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub fn l2norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod silu_tests {
    #[test]
    fn neon_silu_matches_libm() {
        let xs: Vec<f32> = (-200_000..200_000)
            .map(|i| i as f32 * 1e-3)
            .chain([-100.0, -88.0, 88.0, 100.0])
            .collect();
        let mut a = xs.clone();
        super::silu_inplace(&mut a);
        let mut worst = 0f32;
        for (x, y) in xs.iter().zip(&a) {
            let r = super::silu(*x);
            let err = (y - r).abs() / r.abs().max(1e-30);
            if r.abs() > 1e-30 {
                worst = worst.max(err);
            }
        }
        assert!(worst < 2e-6, "max rel err {worst:e}");
        let g = xs.clone();
        let u: Vec<f32> = xs.iter().map(|v| v * 0.5 + 1.0).collect();
        let mut o = vec![0f32; xs.len()];
        super::silu_mul(&mut o, &g, &u);
        for i in 0..xs.len() {
            let r = super::silu(g[i]) * u[i];
            assert!(
                (o[i] - r).abs() <= 2e-6 * r.abs() + 1e-30,
                "silu_mul at {}: {} vs {r}",
                g[i],
                o[i]
            );
        }
    }
}

#[cfg(test)]
mod sigmoid_tests {
    #[test]
    fn neon_mul_sigmoid_matches_libm() {
        let g: Vec<f32> = (-100_000..100_000).map(|i| i as f32 * 1e-3).collect();
        let mut o: Vec<f32> = g.iter().map(|v| 1.0 + v.abs()).collect();
        let o0 = o.clone();
        super::mul_sigmoid(&mut o, &g);
        for i in 0..g.len() {
            let r = o0[i] * super::sigmoid(g[i]);
            assert!(
                (o[i] - r).abs() <= 2e-6 * r.abs() + 1e-30,
                "at {}: {} vs {r}",
                g[i],
                o[i]
            );
        }
    }
}

#[cfg(test)]
mod dot_tests {
    #[test]
    fn dot_i8_matches_scalar() {
        let mut s = 0x1234_5678u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as i8
        };
        for len in [0usize, 1, 15, 16, 63, 64, 65, 2048, 6144 + 7] {
            let a: Vec<i8> = (0..len).map(|_| rnd()).collect();
            let b: Vec<i8> = (0..len).map(|_| rnd()).collect();
            let want: i32 = a.iter().zip(&b).map(|(x, y)| *x as i32 * *y as i32).sum();
            assert_eq!(super::dot_i8(&a, &b), want, "len {len}");
        }
        let a = vec![-128i8; 4096];
        assert_eq!(super::dot_i8(&a, &a), 4096 * 128 * 128);
    }
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    #[test]
    fn direct_scores_match_column_reference_bit_for_bit() {
        for (n, k) in [(16, 2048), (255, 65), (256, 64), (257, 79), (32768, 128)] {
            for bits in [4, 8] {
                let range = 1_i32 << bits;
                let w: Vec<i8> = (0..n * k)
                    .map(|i| ((i * 13 + i / k) as i32 % range - range / 2) as i8)
                    .collect();
                let scale: Vec<_> = (0..n).map(|j| 0.0007 * (1 + j % 19) as f32).collect();
                let layer = Linear::Q8 {
                    w,
                    scale,
                    n,
                    k,
                    bits,
                };
                let Linear::Q8 { w, scale, .. } = &layer else {
                    unreachable!()
                };
                for t in [1, 2, 4, 7] {
                    let x: Vec<_> = (0..t * k)
                        .map(|i| ((i * 73 % 229) as f32 - 114.) / 13.)
                        .collect();
                    let scores = linear(&layer, &x, t);
                    let ids = [0, 3, n as u32 - 1];
                    assert_eq!(
                        selected_scores(&layer, &x[..k], &ids).unwrap(),
                        ids.map(|i| scores[i as usize])
                    );
                    let (xq, xs) = quantize_rows(&x, t, k);
                    for j in 0..n {
                        for r in 0..t {
                            let expected = dot_i8(&xq[r * k..(r + 1) * k], &w[j * k..(j + 1) * k])
                                as f32
                                * xs[r]
                                * scale[j];
                            assert_eq!(scores[r * n + j].to_bits(), expected.to_bits());
                        }
                    }
                }
            }
        }
    }
}
