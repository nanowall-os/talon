// SPDX-License-Identifier: Apache-2.0
//! Chunked gated delta rule for prompts (same maths as the per-token recurrence in model.rs, reordered):
//!
//!   S_t = g_t S_{t-1} + k_t u_t^T,  u_t = b_t (v_t - g_t S_{t-1}^T k_t),  o_t = scale S_t^T q_t
//!
//! Inside a chunk of C tokens with L_r = sum_{s<=r} ln g_s, d(r,s) = exp(L_r - L_s), gamma_r = exp(L_r) and the
//! state S0 at the chunk start:
//!
//!   (I + A) U = b (V - gamma (K S0)),   A[r][s] = b_r d(r,s) (k_r . k_s) for s < r
//!   O = scale (gamma Q) S0 + M U,        M[r][s] = scale d(r,s) (q_r . k_s) for s <= r
//!   S_C = gamma_C S0 + sum_s d(C-1,s) k_s u_s^T
//!
//! Phase 1 (state free, parallel over head x chunk) builds T = (I + A)^-1 by forward substitution and the decayed
//! matrices. Phase 2 runs one job per (value head, W-column block): value columns of S are independent, so each
//! job walks the chunks in order with its dk x W block of S, using a 4x16 register-blocked NEON GEMM.
//! Results match the recurrence up to f32 rounding order (not bit-identical; TALON_EXACT keeps the recurrence).

use rayon::prelude::*;

pub const C: usize = 64;
const W: usize = 32;

/// out[M][W] (op)= sum_k at[k][m] * b[k][w], at row stride M (contiguous), b row stride ldb, out row stride W.
/// op: 0 set, 1 add, -1 subtract. M % 4 == 0.
fn gemm(op: i32, at: &[f32], m: usize, kd: usize, b: &[f32], ldb: usize, out: &mut [f32]) {
    gemm_t(op, at, m, kd, b, ldb, out, false)
}

/// As `gemm`; tri: at[k][m] == 0 for k > m (lower-triangular A), so row block m0 stops at k = m0 + 3.
#[allow(clippy::too_many_arguments)]
fn gemm_t(
    op: i32,
    at: &[f32],
    m: usize,
    kd: usize,
    b: &[f32],
    ldb: usize,
    out: &mut [f32],
    tri: bool,
) {
    assert!(
        m % 4 == 0
            && at.len() >= kd * m
            && out.len() >= m * W
            && (kd == 0 || b.len() >= (kd - 1) * ldb + W)
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: all loads/stores are inside the lengths checked above; NEON is mandatory on aarch64.
    unsafe {
        use std::arch::aarch64::*;
        for m0 in (0..m).step_by(4) {
            for w0 in (0..W).step_by(16) {
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                let kend = if tri { kd.min(m0 + 4) } else { kd };
                for k in 0..kend {
                    let a4 = vld1q_f32(at.as_ptr().add(k * m + m0));
                    let bp = b.as_ptr().add(k * ldb + w0);
                    let bv = [
                        vld1q_f32(bp),
                        vld1q_f32(bp.add(4)),
                        vld1q_f32(bp.add(8)),
                        vld1q_f32(bp.add(12)),
                    ];
                    for j in 0..4 {
                        acc[0][j] = vfmaq_laneq_f32::<0>(acc[0][j], bv[j], a4);
                        acc[1][j] = vfmaq_laneq_f32::<1>(acc[1][j], bv[j], a4);
                        acc[2][j] = vfmaq_laneq_f32::<2>(acc[2][j], bv[j], a4);
                        acc[3][j] = vfmaq_laneq_f32::<3>(acc[3][j], bv[j], a4);
                    }
                }
                for (i, row) in acc.iter().enumerate() {
                    let op_ = out.as_mut_ptr().add((m0 + i) * W + w0);
                    for (j, v) in row.iter().enumerate() {
                        let p = op_.add(4 * j);
                        let r = match op {
                            0 => *v,
                            1 => vaddq_f32(vld1q_f32(p), *v),
                            _ => vsubq_f32(vld1q_f32(p), *v),
                        };
                        vst1q_f32(p, r);
                    }
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for mi in 0..m {
        for w in 0..W {
            let mut s = 0f32;
            let kend = if tri { kd.min(mi + 1) } else { kd };
            for k in 0..kend {
                s += at[k * m + mi] * b[k * ldb + w];
            }
            let o = &mut out[mi * W + w];
            *o = match op {
                0 => s,
                1 => *o + s,
                _ => *o - s,
            };
        }
    }
}

/// Per (value head, chunk) matrices, all in "A transposed" layout for `gemm`.
struct Pre {
    wt: Vec<f32>,  // [dk][C]   (T diag(b gamma) K)^T
    qgt: Vec<f32>, // [dk][C]   (scale gamma_r q_r)^T
    t1t: Vec<f32>, // [C][C]    (T diag(b))^T, lower
    mt: Vec<f32>,  // [C][C]    M^T, lower
    kg: Vec<f32>,  // [C][dk]   d(C-1,s) k_s   (A^T of the state update)
    gamma_c: f32,
}

/// One layer's prompt: cur rows [t][conv_dim] hold q | k | v (after conv, SiLU, L2 norm); gb[(vh*t + r)*2] = (g, b);
/// lg[vh*t + r] = ln g. rec [hv][dk][dv] is the state in and out; out [t][hv*dv].
#[allow(clippy::too_many_arguments)]
pub fn run(
    cur: &[f32],
    conv_dim: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    t: usize,
    gb: &[f32],
    lg: &[f32],
    scale: f32,
    rec: &mut [f32],
    out: &mut [f32],
) {
    assert!(dk % 4 == 0 && dv % W == 0 && rec.len() == hv * dk * dv && out.len() >= t * hv * dv);
    let kd = hk * dk;
    let vd = hv * dv;
    let rep = hv / hk;
    let nc = t.div_ceil(C);
    let t0 = std::time::Instant::now();
    // Built per chunk right before its scan step, so the ~128 KB stays in L2.
    let prep = |vh: usize, c: usize| -> Pre {
        let kh = vh / rep;
        let r0 = c * C;
        let n = C.min(t - r0);
        // Row-major K [C][dk] and transposed K^T, Q^T [dk][C]; padded rows stay zero.
        let mut km = vec![0f32; C * dk];
        let mut kt = vec![0f32; dk * C];
        let mut qt = vec![0f32; dk * C];
        for r in 0..n {
            let base = (r0 + r) * conv_dim;
            let q = &cur[base + kh * dk..base + (kh + 1) * dk];
            let k = &cur[base + kd + kh * dk..base + kd + (kh + 1) * dk];
            km[r * dk..(r + 1) * dk].copy_from_slice(k);
            for i in 0..dk {
                kt[i * C + r] = k[i];
                qt[i * C + r] = q[i];
            }
        }
        let mut lc = [0f32; C];
        let mut beta = [0f32; C];
        let mut acc = 0f32;
        for r in 0..C {
            if r < n {
                acc += lg[vh * t + r0 + r];
                beta[r] = gb[(vh * t + r0 + r) * 2 + 1];
            }
            lc[r] = acc; // padded rows: g = 1, b = 0
        }
        let gamma: Vec<f32> = lc.iter().map(|l| l.exp()).collect();
        // d(r,s) = exp(L_r - L_s) = gamma_r / gamma_s while gamma stays well inside f32 range.
        let fast = lc[C - 1] > -60.0;
        let ginv: Vec<f32> = gamma.iter().map(|g| 1.0 / g).collect();
        let dec = |r: usize, s: usize| -> f32 {
            if fast {
                gamma[r] * ginv[s]
            } else {
                (lc[r] - lc[s]).exp()
            }
        };
        // KK^T and QK^T [C][C] in W-column blocks.
        let mut kk = vec![0f32; C * C];
        let mut qk = vec![0f32; C * C];
        let mut blk = vec![0f32; C * W];
        for w0 in (0..C).step_by(W) {
            for (src, dst) in [(&kt, &mut kk), (&qt, &mut qk)] {
                gemm(0, src, C, dk, &kt[w0..], C, &mut blk);
                for r in 0..C {
                    dst[r * C + w0..r * C + w0 + W].copy_from_slice(&blk[r * W..(r + 1) * W]);
                }
            }
        }
        // A (strictly lower) and T = (I + A)^-1 (unit lower) by forward substitution, row-major [C][C].
        let mut a = vec![0f32; C * C];
        for r in 1..n {
            for s in 0..r {
                a[r * C + s] = beta[r] * dec(r, s) * kk[r * C + s];
            }
        }
        let mut tm = vec![0f32; C * C];
        for r in 0..C {
            tm[r * C + r] = 1.0;
            for s in 0..r {
                let mut v = 0f32;
                for m in s..r {
                    v -= a[r * C + m] * tm[m * C + s];
                }
                tm[r * C + s] = v;
            }
        }
        let mut t1t = vec![0f32; C * C];
        let mut t2t = vec![0f32; C * C];
        for r in 0..C {
            for s in 0..=r {
                t1t[s * C + r] = tm[r * C + s] * beta[s];
                t2t[s * C + r] = tm[r * C + s] * beta[s] * gamma[s];
            }
        }
        // W = T2 K [C][dk], stored transposed for the scan.
        let mut wt = vec![0f32; dk * C];
        for i0 in (0..dk).step_by(W) {
            gemm_t(0, &t2t, C, C, &km[i0..], dk, &mut blk, true);
            for r in 0..C {
                for w in 0..W {
                    wt[(i0 + w) * C + r] = blk[r * W + w];
                }
            }
        }
        let mut mt = vec![0f32; C * C];
        let mut qgt = vec![0f32; dk * C];
        let mut kg = vec![0f32; C * dk];

        for r in 0..n {
            for s in 0..=r {
                mt[s * C + r] = scale * dec(r, s) * qk[r * C + s];
            }
            let dg = dec(C - 1, r);
            let sg = scale * gamma[r];
            for i in 0..dk {
                qgt[i * C + r] = sg * qt[i * C + r];
                kg[r * dk + i] = dg * km[r * dk + i];
            }
        }
        Pre {
            wt,
            qgt,
            t1t,
            mt,
            kg,
            gamma_c: gamma[C - 1],
        }
    };
    let nb = dv / W;
    let rp = SendPtr(rec.as_mut_ptr());
    let opt = SendPtr(out.as_mut_ptr());
    (0..hv).into_par_iter().for_each(|vh| {
        let (rp, opt) = (&rp, &opt);
        // State blocks [nb][dk][W] of head vh (this job alone owns head vh's state and output columns).
        let mut st = vec![0f32; nb * dk * W];
        for (bi, sb) in st.chunks_mut(dk * W).enumerate() {
            for i in 0..dk {
                // SAFETY: inside head vh's dk x dv state, owned by this job.
                let src = unsafe {
                    std::slice::from_raw_parts(rp.0.add(vh * dk * dv + i * dv + bi * W), W)
                };
                sb[i * W..(i + 1) * W].copy_from_slice(src);
            }
        }
        let mut vb = vec![0f32; C * W];
        let mut u = vec![0f32; C * W];
        let mut o = vec![0f32; C * W];
        for c in 0..nc {
            let p = prep(vh, c);
            let r0 = c * C;
            let n = C.min(t - r0);
            for (bi, s) in st.chunks_mut(dk * W).enumerate() {
                let j0 = bi * W;
                vb.fill(0.0);
                for r in 0..n {
                    let b = (r0 + r) * conv_dim + 2 * kd + vh * dv + j0;
                    vb[r * W..(r + 1) * W].copy_from_slice(&cur[b..b + W]);
                }
                gemm_t(0, &p.t1t, C, C, &vb, W, &mut u, true); // U = T1 V
                gemm(-1, &p.wt, C, dk, s, W, &mut u); //   - (T2 K) S0
                gemm(0, &p.qgt, C, dk, s, W, &mut o); // O = Qg S0
                gemm_t(1, &p.mt, C, C, &u, W, &mut o, true); //   + M U
                for r in 0..n {
                    // SAFETY: row r0+r, columns vh*dv+j0..+W of out belong to this job only.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(opt.0.add((r0 + r) * vd + vh * dv + j0), W)
                    };
                    dst.copy_from_slice(&o[r * W..(r + 1) * W]);
                }
                s.iter_mut().for_each(|v| *v *= p.gamma_c);
                gemm(1, &p.kg, dk, C, &u, W, s); // S = gamma_C S0 + Kg^T U
            }
        }
        for (bi, sb) in st.chunks(dk * W).enumerate() {
            for i in 0..dk {
                // SAFETY: as above.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(rp.0.add(vh * dk * dv + i * dv + bi * W), W)
                };
                dst.copy_from_slice(&sb[i * W..(i + 1) * W]);
            }
        }
    });
    if std::env::var_os("TALON_PROF_DN").is_some() {
        eprintln!(
            "    dn chunk t={t}: {:.1} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

struct SendPtr(*mut f32);
// SAFETY: jobs write disjoint ranges (see the call sites).
unsafe impl Sync for SendPtr {}

#[cfg(test)]
mod tests {
    /// Chunked vs the plain per-token recurrence on random normalised data (t not a multiple of C, rep = 2).
    #[test]
    fn chunked_matches_recurrence() {
        let (hk, hv, dk, dv, t) = (1usize, 2usize, 64usize, 64usize, 150usize);
        let kd = hk * dk;
        let conv_dim = 2 * kd + hv * dv;
        let mut s = 0x9e37_79b9u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let mut cur: Vec<f32> = (0..t * conv_dim).map(|_| rnd()).collect();
        for r in 0..t {
            for part in [0, kd] {
                let v = &mut cur[r * conv_dim + part..r * conv_dim + part + dk];
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|x| *x /= n);
            }
        }
        let mut gb = vec![0f32; hv * t * 2];
        let mut lg = vec![0f32; hv * t];
        for vh in 0..hv {
            for r in 0..t {
                let l = -0.3 * (rnd() + 1.0) - 0.01;
                lg[vh * t + r] = l;
                gb[(vh * t + r) * 2] = l.exp();
                gb[(vh * t + r) * 2 + 1] = 0.5 * (rnd() + 1.0);
            }
        }
        let scale = 1.0 / (dk as f32).sqrt();
        let rec0: Vec<f32> = (0..hv * dk * dv).map(|_| 0.1 * rnd()).collect();
        // Reference recurrence in f64.
        let mut st: Vec<f64> = rec0.iter().map(|v| *v as f64).collect();
        let mut want = vec![0f64; t * hv * dv];
        for r in 0..t {
            for vh in 0..hv {
                let kh = vh / (hv / hk);
                let q = &cur[r * conv_dim + kh * dk..r * conv_dim + (kh + 1) * dk];
                let k = &cur[r * conv_dim + kd + kh * dk..r * conv_dim + kd + (kh + 1) * dk];
                let v =
                    &cur[r * conv_dim + 2 * kd + vh * dv..r * conv_dim + 2 * kd + (vh + 1) * dv];
                let (g, b) = (gb[(vh * t + r) * 2] as f64, gb[(vh * t + r) * 2 + 1] as f64);
                let sh = &mut st[vh * dk * dv..(vh + 1) * dk * dv];
                for j in 0..dv {
                    let mem: f64 = (0..dk).map(|i| sh[i * dv + j] * k[i] as f64).sum();
                    let u = (v[j] as f64 - g * mem) * b;
                    let mut o = 0f64;
                    for i in 0..dk {
                        let x = g * sh[i * dv + j] + k[i] as f64 * u;
                        sh[i * dv + j] = x;
                        o += x * q[i] as f64 * scale as f64;
                    }
                    want[r * hv * dv + vh * dv + j] = o;
                }
            }
        }
        let mut rec = rec0.clone();
        let mut out = vec![0f32; t * hv * dv];
        super::run(
            &cur, conv_dim, hk, hv, dk, dv, t, &gb, &lg, scale, &mut rec, &mut out,
        );
        let err = |a: &[f32], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (*x as f64 - y).abs())
                .fold(0f64, f64::max)
                / b.iter().map(|y| y.abs()).fold(1e-9, f64::max)
        };
        let (eo, es) = (err(&out, &want), err(&rec, &st));
        assert!(eo < 1e-4 && es < 1e-4, "out err {eo:e}, state err {es:e}");
    }
}
