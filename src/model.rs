// SPDX-License-Identifier: Apache-2.0
//! Qwen3.5 text model (hybrid Gated DeltaNet + gated full attention), written from the published architecture
//! (HF transformers `modeling_qwen3_5.py`, Apache-2.0).
//!
//! Prefill runs every Linear on all prompt rows at once (the part an NPU accelerates); the DeltaNet recurrence,
//! the causal conv and attention run per token on the CPU in f32.

use crate::config::Config;
use crate::ops::{self, linear};
use crate::weights::{Linear, Weights};
use anyhow::Result;
use half::bf16;
use rayon::prelude::*;
use std::path::Path;

/// Linears that read the same input. When they can be concatenated (same quantization) they run as one call,
/// so the input is quantized/packed once and the NPU gets one submit; the output is [t, sum of ns] either way.
struct Fused {
    one: Option<Linear>,
    parts: Vec<Linear>,
    ns: Vec<usize>,
}

impl Fused {
    /// For [gate | up]: silu(gate) * up, [t][inter] (on the NPU path computed inside the reduce).
    fn run_glu(&self, x: &[f32], t: usize) -> Vec<f32> {
        let inter = self.ns[0];
        #[cfg(target_os = "linux")]
        if let Some(Linear::Npu { lin, .. }) = &self.one {
            let _p = ops::prof(0);
            return lin
                .forward_glu(x, t, inter)
                .unwrap_or_else(|e| panic!("NPU linear failed: {e:#}"));
        }
        let gu = self.run(x, t);
        let _p = ops::prof(4);
        let mut act = vec![0f32; t * inter];
        let f = |(ar, gr): (&mut [f32], &[f32])| ops::silu_mul(ar, &gr[..inter], &gr[inter..]);
        if t < 4 {
            act.chunks_mut(inter).zip(gu.chunks(2 * inter)).for_each(f);
        } else {
            act.par_chunks_mut(inter)
                .zip(gu.par_chunks(2 * inter))
                .for_each(f);
        }
        act
    }

    fn width(&self) -> usize {
        self.ns.iter().sum()
    }

    fn run(&self, x: &[f32], t: usize) -> Vec<f32> {
        if let Some(l) = &self.one {
            return linear(l, x, t);
        }
        let w = self.width();
        let mut y = vec![0f32; t * w];
        let mut c0 = 0;
        for (l, &n) in self.parts.iter().zip(&self.ns) {
            let p = linear(l, x, t);
            for r in 0..t {
                y[r * w + c0..r * w + c0 + n].copy_from_slice(&p[r * n..(r + 1) * n]);
            }
            c0 += n;
        }
        y
    }
}

/// Concatenates Q8 linears with the same K and bit width along N (TALON_NO_FUSE=1 keeps them apart).
fn fuse(parts: Vec<Linear>, place: &mut dyn FnMut(Linear) -> Result<Linear>) -> Result<Fused> {
    let ns: Vec<usize> = parts.iter().map(|l| l.n()).collect();
    let same = parts.windows(2).all(|p| match (&p[0], &p[1]) {
        (
            Linear::Q8 {
                k: k0, bits: b0, ..
            },
            Linear::Q8 {
                k: k1, bits: b1, ..
            },
        ) => k0 == k1 && b0 == b1,
        _ => false,
    });
    if parts.len() > 1 && same && std::env::var_os("TALON_NO_FUSE").is_none() {
        let (mut w, mut scale, mut n, mut k, mut bits) = (Vec::new(), Vec::new(), 0, 0, 0);
        for l in parts {
            if let Linear::Q8 {
                w: pw,
                scale: ps,
                n: pn,
                k: pk,
                bits: pb,
            } = l
            {
                w.extend_from_slice(&pw);
                scale.extend_from_slice(&ps);
                n += pn;
                (k, bits) = (pk, pb);
            }
        }
        return Ok(Fused {
            one: Some(place(Linear::Q8 {
                w,
                scale,
                n,
                k,
                bits,
            })?),
            parts: Vec::new(),
            ns,
        });
    }
    let parts = parts
        .into_iter()
        .map(&mut *place)
        .collect::<Result<Vec<_>>>()?;
    Ok(Fused {
        one: None,
        parts,
        ns,
    })
}

struct DeltaNet {
    /// in_proj_qkv | in_proj_z
    in_qkvz: Fused,
    in_b: Linear,
    in_a: Linear,
    conv_w: Vec<f32>, // [conv_dim, kernel]
    dt_bias: Vec<f32>,
    a_neg: Vec<f32>, // -exp(A_log)
    norm: Vec<f32>,
    out: Linear,
}

struct Attention {
    /// q_proj | k_proj | v_proj
    qkv: Fused,
    o: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum Mixer {
    Delta(DeltaNet),
    Attn(Attention),
}

struct Layer {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    mixer: Mixer,
    /// gate_proj | up_proj
    gate_up: Fused,
    down: Linear,
}

/// Qwen3.5 multi-token prediction head (from the base checkpoint): predicts token i+2 from the main model's
/// final hidden state at position i and the embedding of token i+1. Used only to draft tokens that the main
/// model then verifies, so its quality affects speed, never the output.
struct Mtp {
    pre_e: Vec<f32>,
    pre_h: Vec<f32>,
    /// [norm(embedding) | norm(hidden)] (4096) -> 2048
    fc: Linear,
    layer: Layer,
    /// k_proj | v_proj alone: rows before the last only feed the MTP KV cache.
    kv: Fused,
    norm: Vec<f32>,
    /// lm_head rows 0..vocab requantized to int4: a cheaper head for drafts (token ids >= vocab never drafted).
    head: Linear,
}

pub struct Model {
    pub cfg: Config,
    w: Weights,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    lm_head: Linear,
    inv_freq: Vec<f32>,
    mtp: Option<Mtp>,
    /// NPU int8 GEMM for prompt attention (set_gemm after an NPU load; TALON_NPU_ATTN=0 keeps it off).
    #[cfg(target_os = "linux")]
    gemm: Option<crate::npu::gemm::Gemm>,
}

/// Per-request state: conv history + DeltaNet matrix per linear layer, KV cache per attention layer.
#[derive(Clone)]
pub struct State {
    pub pos: usize,
    conv: Vec<Vec<f32>>, // per layer [conv_dim * (kernel - 1)], oldest first
    rec: Vec<Vec<f32>>,  // per layer [heads * dk * dv]
    kc: Vec<Vec<f32>>,   // per layer [pos * kv_heads * head_dim]
    vc: Vec<Vec<f32>>,
    /// Set before a forward to keep the DeltaNet/conv state after row `ckpt_row` (speculative verify), so
    /// `rollback` can drop the rows after it.
    pub ckpt_row: Option<usize>,
    ckpt_conv: Vec<Vec<f32>>,
    ckpt_rec: Vec<Vec<f32>>,
    /// MTP head: its own KV cache over the accepted positions.
    mtp_pos: usize,
    mtp_kc: Vec<f32>,
    mtp_vc: Vec<f32>,
}

impl State {
    /// After a forward of rows starting at `p0` with `ckpt_row = Some(r)`: keep rows p0..=p0+r only.
    pub fn rollback(&mut self, p0: usize, r: usize, kv: usize) {
        // A checkpoint is consumed once. The next verification overwrites both
        // checkpoint buffers, so retain their allocations rather than copying state.
        self.pos = p0 + r + 1;
        for (c, k) in self.conv.iter_mut().zip(&mut self.ckpt_conv) {
            if !k.is_empty() {
                std::mem::swap(c, k);
            }
        }
        for (c, k) in self.rec.iter_mut().zip(&mut self.ckpt_rec) {
            if !k.is_empty() {
                std::mem::swap(c, k);
            }
        }
        for c in self.kc.iter_mut().chain(self.vc.iter_mut()) {
            if !c.is_empty() {
                c.truncate(self.pos * kv);
            }
        }
    }
}

impl Model {
    /// Loads the model, passing every Linear through `place` as soon as it is decoded (e.g. to move it onto
    /// the NPU), so the CPU never holds all decoded weights at once.
    pub fn load_with(dir: &Path, place: &mut dyn FnMut(Linear) -> Result<Linear>) -> Result<Self> {
        let cfg = Config::load(dir)?;
        let w = Weights::open(dir)?;
        let mut fused = |names: &[String]| -> Result<Fused> {
            let parts = names
                .iter()
                .map(|n| w.linear(n))
                .collect::<Result<Vec<_>>>()?;
            fuse(parts, place)
        };
        // A single Linear (a one-part Fused is never concatenated).
        let single = |f: Fused| -> Result<Linear> {
            f.parts
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("missing linear"))
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let mixer = if cfg.is_full_attention(i) {
                Mixer::Attn(Attention {
                    qkv: fused(&[
                        format!("{p}.self_attn.q_proj"),
                        format!("{p}.self_attn.k_proj"),
                        format!("{p}.self_attn.v_proj"),
                    ])?,
                    o: single(fused(&[format!("{p}.self_attn.o_proj")])?)?,
                    q_norm: w.f32(&format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: w.f32(&format!("{p}.self_attn.k_norm.weight"))?,
                })
            } else {
                let a_log = w.f32(&format!("{p}.linear_attn.A_log"))?;
                Mixer::Delta(DeltaNet {
                    in_qkvz: fused(&[
                        format!("{p}.linear_attn.in_proj_qkv"),
                        format!("{p}.linear_attn.in_proj_z"),
                    ])?,
                    in_b: single(fused(&[format!("{p}.linear_attn.in_proj_b")])?)?,
                    in_a: single(fused(&[format!("{p}.linear_attn.in_proj_a")])?)?,
                    conv_w: w.f32(&format!("{p}.linear_attn.conv1d.weight"))?,
                    dt_bias: w.f32(&format!("{p}.linear_attn.dt_bias"))?,
                    a_neg: a_log.iter().map(|v| -v.exp()).collect(),
                    norm: w.f32(&format!("{p}.linear_attn.norm.weight"))?,
                    out: single(fused(&[format!("{p}.linear_attn.out_proj")])?)?,
                })
            };
            layers.push(Layer {
                ln1: w.f32(&format!("{p}.input_layernorm.weight"))?,
                ln2: w.f32(&format!("{p}.post_attention_layernorm.weight"))?,
                mixer,
                gate_up: fused(&[format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")])?,
                down: single(fused(&[format!("{p}.mlp.down_proj")])?)?,
            });
        }
        let norm = w.f32("model.norm.weight")?;
        let lm_head = if w.has("lm_head.weight") || w.has("lm_head.weight_packed") {
            single(fused(&["lm_head".to_string()])?)?
        } else {
            single(fused(&["model.embed_tokens".to_string()])?)?
        };
        let mtp = if w.has("mtp.fc.weight") && std::env::var("TALON_MTP").map_or(true, |v| v != "0")
        {
            // MTP linears come as BF16 from the base checkpoint: per-channel int4 (round to nearest) is enough
            // for a draft head and puts them on the NPU path like the rest.
            // TALON_MTP_BITS / TALON_MTP_HEAD_BITS: 4, 8 or 16 (keep as loaded).
            let bits = |k: &str, d: u32| {
                std::env::var(k)
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(d)
            };
            let (lb, hb) = (bits("TALON_MTP_BITS", 8), bits("TALON_MTP_HEAD_BITS", 4));
            let q4 = |l: Linear| -> Result<Linear> {
                if lb >= 16 {
                    Ok(l)
                } else {
                    to_intq(l, lb)
                }
            };
            let mut ml = |names: &[&str]| -> Result<Fused> {
                let parts = names
                    .iter()
                    .map(|n| q4(w.linear(&format!("mtp.{n}"))?))
                    .collect::<Result<Vec<_>>>()?;
                fuse(parts, place)
            };
            let fc = single(ml(&["fc"])?)?;
            let attn = Attention {
                qkv: ml(&[
                    "layers.0.self_attn.q_proj",
                    "layers.0.self_attn.k_proj",
                    "layers.0.self_attn.v_proj",
                ])?,
                o: single(ml(&["layers.0.self_attn.o_proj"])?)?,
                q_norm: w.f32("mtp.layers.0.self_attn.q_norm.weight")?,
                k_norm: w.f32("mtp.layers.0.self_attn.k_norm.weight")?,
            };
            let kv = ml(&["layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj"])?;
            let layer = Layer {
                ln1: w.f32("mtp.layers.0.input_layernorm.weight")?,
                ln2: w.f32("mtp.layers.0.post_attention_layernorm.weight")?,
                mixer: Mixer::Attn(attn),
                gate_up: ml(&["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"])?,
                down: single(ml(&["layers.0.mlp.down_proj"])?)?,
            };
            // TALON_MTP_VOCAB: rows of lm_head the draft head covers (low ids are the frequent tokens).
            let v: usize = std::env::var("TALON_MTP_VOCAB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(32768);
            let head_name = if w.has("lm_head.weight_packed") {
                "lm_head"
            } else {
                "model.embed_tokens"
            };
            let hl = w.linear_rows(head_name, v)?;
            let head = place(match (hb, &hl) {
                (16, _) => hl,
                (8, Linear::Q8 { bits: 8, .. }) => hl,
                _ => to_intq(hl, hb)?,
            })?;
            Some(Mtp {
                pre_e: w.f32("mtp.pre_fc_norm_embedding.weight")?,
                pre_h: w.f32("mtp.pre_fc_norm_hidden.weight")?,
                fc,
                layer,
                kv,
                norm: w.f32("mtp.norm.weight")?,
                head,
            })
        } else {
            None
        };
        let rd = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let inv_freq = (0..rd / 2)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / rd as f64)) as f32)
            .collect();
        Ok(Model {
            cfg,
            w,
            layers,
            norm,
            lm_head,
            inv_freq,
            mtp,
            #[cfg(target_os = "linux")]
            gemm: None,
        })
    }

    #[cfg(target_os = "linux")]
    pub fn set_gemm(&mut self, ctx: std::sync::Arc<crate::npu::linear::Ctx>) {
        if std::env::var("TALON_NPU_ATTN").map_or(true, |v| v != "0") {
            self.gemm = Some(crate::npu::gemm::Gemm::new(ctx));
        }
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// A `place` hook for `load_with` that moves every quantized Linear with N >= 64 onto the NPU:
    /// W4 layers use the int4 W4A8 path, W8 layers int8. Counts (moved, kept on CPU).
    #[cfg(target_os = "linux")]
    pub fn npu_placer(
        ctx: std::sync::Arc<crate::npu::linear::Ctx>,
        counts: std::rc::Rc<std::cell::Cell<(usize, usize)>>,
    ) -> impl FnMut(Linear) -> Result<Linear> {
        // TALON_NPU_INT8=1 keeps W4 layers on the int8 path (A/B comparison).
        let int8_only = std::env::var_os("TALON_NPU_INT8").is_some();
        move |l| {
            let (mut moved, mut kept) = counts.get();
            let out = match l {
                Linear::Q8 {
                    ref w,
                    ref scale,
                    n,
                    k,
                    bits,
                } if n >= 64 && k % 32 == 0 => {
                    use crate::npu::linear4::{AnyLinear, NpuLinear4};
                    let make = |w: &[i8], scale: &[f32], n: usize| -> Result<AnyLinear> {
                        Ok(if bits == 4 && !int8_only {
                            AnyLinear::I4(NpuLinear4::new(ctx.clone(), w, scale, n, k)?)
                        } else {
                            AnyLinear::I8(crate::npu::linear::NpuLinear::new(
                                ctx.clone(),
                                w,
                                scale,
                                n,
                                k,
                            )?)
                        })
                    };
                    // Vocab-sized heads: share the rows with the CPU (TALON_HEAD_CPU = CPU fraction, 0 = off).
                    let frac: f64 = std::env::var("TALON_HEAD_CPU")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.22);
                    let split = ((n as f64 * (1.0 - frac)) as usize) / 64 * 64;
                    let lin = if n >= 65536 && frac > 0.0 && split >= 64 && split < n {
                        let cpu = Linear::Q8 {
                            w: w[split * k..].to_vec(),
                            scale: scale[split..].to_vec(),
                            n: n - split,
                            k,
                            bits,
                        };
                        let npu = make(&w[..split * k], &scale[..split], split)?;
                        AnyLinear::Split {
                            npu: Box::new(npu),
                            cpu: Box::new(cpu),
                            split,
                            n,
                        }
                    } else {
                        make(w, scale, n)?
                    };
                    // TALON_CHECK4="a-b": keep CPU copies of linears #a..#b (load order) and compare every call.
                    let check = std::env::var("TALON_CHECK4").ok().and_then(|v| {
                        let (a, b) = v.split_once('-')?;
                        Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
                    });
                    let lin = if check.is_some_and(|(a, b)| (a..b).contains(&moved)) {
                        let cpu = Linear::Q8 {
                            w: w.clone(),
                            scale: scale.clone(),
                            n,
                            k,
                            bits,
                        };
                        AnyLinear::Checked {
                            npu: Box::new(lin),
                            cpu: Box::new(cpu),
                            id: moved,
                        }
                    } else {
                        lin
                    };
                    moved += 1;
                    Linear::Npu { lin, n, k }
                }
                other => {
                    kept += 1;
                    other
                }
            };
            counts.set((moved, kept));
            Ok(out)
        }
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let conv_dim = 2 * c.linear_num_key_heads * c.linear_key_head_dim
            + c.linear_num_value_heads * c.linear_value_head_dim;
        let n = c.num_hidden_layers;
        let mut st = State {
            pos: 0,
            conv: vec![vec![]; n],
            rec: vec![vec![]; n],
            kc: vec![vec![]; n],
            vc: vec![vec![]; n],
            ckpt_row: None,
            ckpt_conv: vec![vec![]; n],
            ckpt_rec: vec![vec![]; n],
            mtp_pos: 0,
            mtp_kc: Vec::new(),
            mtp_vc: Vec::new(),
        };
        for i in 0..n {
            if !c.is_full_attention(i) {
                st.conv[i] = vec![0.0; conv_dim * (c.linear_conv_kernel_dim - 1)];
                st.rec[i] =
                    vec![
                        0.0;
                        c.linear_num_value_heads * c.linear_key_head_dim * c.linear_value_head_dim
                    ];
            }
        }
        st
    }

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let e = self.w.get("model.embed_tokens.weight")?;
        let d = self.cfg.hidden_size;
        let b = e.bytes();
        let mut x = vec![0f32; tokens.len() * d];
        for (r, &t) in tokens.iter().enumerate() {
            let row = &b[t as usize * d * 2..(t as usize + 1) * d * 2];
            for (o, c) in x[r * d..(r + 1) * d].iter_mut().zip(row.chunks_exact(2)) {
                *o = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        Ok(x)
    }

    /// Runs `tokens` (prefill or one decode step) and returns the logits of the last token.
    pub fn forward(&self, tokens: &[u32], st: &mut State) -> Result<Vec<f32>> {
        Ok(self.forward_ex(tokens, st, false)?.0)
    }

    /// Runs `tokens`; returns logits ([t][vocab] if `all_logits`, else the last row) and the final normed hidden
    /// states of every row ([t][hidden], the MTP head's input).
    pub fn forward_ex(
        &self,
        tokens: &[u32],
        st: &mut State,
        all_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let t = tokens.len();
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let _pf = if t == 1 { ops::prof(5) } else { None };
        let mut x = self.hidden(tokens, st)?;
        let pre = if std::env::var_os("TALON_MTP_PRENORM").is_some() {
            Some(x.clone())
        } else {
            None
        };
        ops::rmsnorm_1p(&mut x, &self.norm, eps);
        let logits = if all_logits {
            linear(&self.lm_head, &x, t)
        } else {
            linear(&self.lm_head, &x[(t - 1) * d..t * d], 1)
        };
        Ok((logits, pre.unwrap_or(x)))
    }

    /// Avoid the vocabulary projection entirely when priming the selector.
    pub fn hidden(&self, tokens: &[u32], st: &mut State) -> Result<Vec<f32>> {
        let t = tokens.len();
        let eps = self.cfg.rms_norm_eps;
        let mut x = self.embed(tokens)?;
        let prof = std::env::var_os("TALON_PROF_LAYERS").is_some() && t > 1;
        let (mut td, mut ta, mut tm) = (0f64, 0f64, 0f64);
        for (li, layer) in self.layers.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let mut h = x.clone();
            ops::rmsnorm_1p(&mut h, &layer.ln1, eps);
            let is_delta = matches!(layer.mixer, Mixer::Delta(_));
            let mixed = match &layer.mixer {
                Mixer::Delta(dn) => self.delta(dn, &h, t, li, st),
                Mixer::Attn(at) => {
                    let p0 = st.pos;
                    self.attention(at, &h, t, p0, &mut st.kc[li], &mut st.vc[li])
                }
            };
            let t1 = std::time::Instant::now();
            if is_delta {
                td += (t1 - t0).as_secs_f64();
            } else {
                ta += (t1 - t0).as_secs_f64();
            }
            ops::add_inplace(&mut x, &mixed);
            let mut h = x.clone();
            ops::rmsnorm_1p(&mut h, &layer.ln2, eps);
            let act = layer.gate_up.run_glu(&h, t);
            let m = linear(&layer.down, &act, t);
            ops::add_inplace(&mut x, &m);
            tm += t1.elapsed().as_secs_f64();
        }
        if prof {
            eprintln!("  layers t={t}: deltanet {td:.2}s, attention {ta:.2}s, mlp {tm:.2}s");
        }
        st.pos += t;
        Ok(x)
    }

    /// The selector only needs a handful of vocabulary scores.
    pub fn choice_logits(&self, tokens: &[u32], st: &mut State, ids: &[u32]) -> Result<Vec<f32>> {
        let d = self.cfg.hidden_size;
        let mut x = self.hidden(tokens, st)?;
        let last = &mut x[(tokens.len() - 1) * d..];
        ops::rmsnorm_1p(last, &self.norm, self.cfg.rms_norm_eps);
        ops::selected_scores(&self.lm_head, last, ids)
    }

    /// MTP head over `t` accepted positions: hidden[t][d] (main final normed hidden at positions mtp_pos..)
    /// and next[t] (the token at the following position each). Returns the draft for the position after the
    /// last row's next token.
    pub fn mtp_draft(&self, hidden: &[f32], next: &[u32], st: &mut State) -> Result<u32> {
        let mt = self
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("model has no MTP head"))?;
        let (t, d, eps) = (next.len(), self.cfg.hidden_size, self.cfg.rms_norm_eps);
        let mut e = self.embed(next)?;
        ops::rmsnorm_1p(&mut e, &mt.pre_e, eps);
        let mut h = hidden[..t * d].to_vec();
        ops::rmsnorm_1p(&mut h, &mt.pre_h, eps);
        let mut cat = vec![0f32; t * 2 * d];
        let (a, b) = if std::env::var_os("TALON_MTP_SWAP").is_some() {
            (&h, &e)
        } else {
            (&e, &h)
        };
        for r in 0..t {
            cat[r * 2 * d..r * 2 * d + d].copy_from_slice(&a[r * d..(r + 1) * d]);
            cat[r * 2 * d + d..(r + 1) * 2 * d].copy_from_slice(&b[r * d..(r + 1) * d]);
        }
        let xa = linear(&mt.fc, &cat, t);
        let layer = &mt.layer;
        let Mixer::Attn(at) = &layer.mixer else {
            anyhow::bail!("MTP layer must be full attention");
        };
        let mut hn = xa.clone();
        ops::rmsnorm_1p(&mut hn, &layer.ln1, eps);
        // Rows before the last only add their K/V to the MTP cache (normed + RoPE as in attention()); the draft
        // needs the full layer for the last row alone.
        if t > 1 {
            let c = &self.cfg;
            let (kvh, hd) = (c.num_key_value_heads, c.head_dim);
            let p = t - 1;
            let kv = mt.kv.run(&hn[..p * d], p);
            let (nk, w) = (mt.kv.ns[0], mt.kv.width());
            let mut kk = vec![0f32; p * nk];
            let mut vv = vec![0f32; p * nk];
            let p0 = st.mtp_pos;
            kk.par_chunks_mut(nk)
                .zip(vv.par_chunks_mut(nk))
                .enumerate()
                .for_each(|(r, (kr, vr))| {
                    kr.copy_from_slice(&kv[r * w..r * w + nk]);
                    vr.copy_from_slice(&kv[r * w + nk..(r + 1) * w]);
                    for hh in 0..kvh {
                        let kd = &mut kr[hh * hd..(hh + 1) * hd];
                        ops::rmsnorm_1p(kd, &at.k_norm, c.rms_norm_eps);
                        self.rope(kd, p0 + r);
                    }
                });
            st.mtp_kc.extend_from_slice(&kk);
            st.mtp_vc.extend_from_slice(&vv);
            st.mtp_pos += p;
        }
        let mut x = xa[(t - 1) * d..t * d].to_vec();
        let hl = &hn[(t - 1) * d..t * d];
        let a = self.attention(at, hl, 1, st.mtp_pos, &mut st.mtp_kc, &mut st.mtp_vc);
        ops::add_inplace(&mut x, &a);
        let mut hn = x.clone();
        ops::rmsnorm_1p(&mut hn, &layer.ln2, eps);
        let act = layer.gate_up.run_glu(&hn, 1);
        let m = linear(&layer.down, &act, 1);
        ops::add_inplace(&mut x, &m);
        st.mtp_pos += 1;
        let mut last = x;
        ops::rmsnorm_1p(&mut last, &mt.norm, eps);
        Ok(ops::argmax(&linear(&mt.head, &last, 1)) as u32)
    }

    /// Floats per position in one attention layer's K (or V) cache.
    pub fn kv_width(&self) -> usize {
        self.cfg.num_key_value_heads * self.cfg.head_dim
    }

    fn delta(&self, dn: &DeltaNet, h: &[f32], t: usize, li: usize, st: &mut State) -> Vec<f32> {
        let c = &self.cfg;
        let (hk, dk, hv, dv) = (
            c.linear_num_key_heads,
            c.linear_key_head_dim,
            c.linear_num_value_heads,
            c.linear_value_head_dim,
        );
        let kd = hk * dk;
        let vd = hv * dv;
        let conv_dim = 2 * kd + vd;
        let ks = c.linear_conv_kernel_dim;
        let tl = std::time::Instant::now();
        // qkvz rows: [conv_dim inputs of the causal conv | vd gate values z].
        let qkvz = dn.in_qkvz.run(h, t);
        let qs_ = conv_dim + vd;
        let t_qkvz = tl.elapsed().as_secs_f64();
        let b = linear(&dn.in_b, h, t);
        let a = linear(&dn.in_a, h, t);
        if std::env::var_os("TALON_PROF_LAYERS").is_some() && t > 1 && li == 0 {
            eprintln!(
                "    deltanet L0 input linears {:.3}s (qkvz {t_qkvz:.3}, a+b {:.3})",
                tl.elapsed().as_secs_f64(),
                tl.elapsed().as_secs_f64() - t_qkvz
            );
        }
        let tr = std::time::Instant::now();
        let pg = ops::prof(2);
        let conv = &mut st.conv[li];
        let rec = &mut st.rec[li];
        let rep = hv / hk;
        let scale = 1.0 / (dk as f32).sqrt();
        // 1) Causal depthwise conv + SiLU for all rows (history = last ks-1 inputs), then per-head L2 norm.
        let mut cur = vec![0f32; t * conv_dim];
        {
            let hist: &[f32] = conv;
            // Taps transposed to [ks][conv_dim] so each tap is one contiguous multiply-add over a whole input row.
            // Same order per channel as before (acc = 0, then taps 0..ks), so results are bit-identical.
            let mut wt = vec![0f32; ks * conv_dim];
            for ch in 0..conv_dim {
                for j in 0..ks {
                    wt[j * conv_dim + ch] = dn.conv_w[ch * ks + j];
                }
            }
            cur.par_chunks_mut(conv_dim)
                .with_min_len(8)
                .enumerate()
                .for_each(|(r, cr)| {
                    cr.fill(0.0);
                    for j in 0..ks {
                        // input at time r - (ks-1) + j; negative indices come from the history rows.
                        let tt = r as isize - (ks as isize - 1) + j as isize;
                        let xr = if tt >= 0 {
                            &qkvz[tt as usize * qs_..tt as usize * qs_ + conv_dim]
                        } else {
                            let hr = ((ks as isize - 1) + tt) as usize;
                            &hist[hr * conv_dim..(hr + 1) * conv_dim]
                        };
                        let w = &wt[j * conv_dim..(j + 1) * conv_dim];
                        for ((c, &wv), &xv) in cr.iter_mut().zip(w).zip(xr) {
                            *c += wv * xv;
                        }
                    }
                    ops::silu_inplace(cr);
                    for hh in 0..hk {
                        ops::l2norm(&mut cr[hh * dk..(hh + 1) * dk], 1e-6);
                        ops::l2norm(&mut cr[kd + hh * dk..kd + (hh + 1) * dk], 1e-6);
                    }
                });
        }
        // New history = last ks-1 inputs (from history + this chunk).
        let mut nh = vec![0f32; (ks - 1) * conv_dim];
        for j in 0..ks - 1 {
            let tt = t as isize - (ks as isize - 1) + j as isize;
            let src = if tt >= 0 {
                &qkvz[tt as usize * qs_..tt as usize * qs_ + conv_dim]
            } else {
                &conv[((ks as isize - 1) + tt) as usize * conv_dim
                    ..((ks as isize - 1) + tt + 1) as usize * conv_dim]
            };
            nh[j * conv_dim..(j + 1) * conv_dim].copy_from_slice(src);
        }
        // Speculative verify: conv history after row ckpt_row (same rule with ckpt_row + 1 rows done).
        let ckpt = st.ckpt_row.filter(|&r| r + 1 < t);
        if let Some(cr) = ckpt {
            let done = cr + 1;
            let ch = &mut st.ckpt_conv[li];
            ch.resize((ks - 1) * conv_dim, 0.0);
            for j in 0..ks - 1 {
                let tt = done as isize - (ks as isize - 1) + j as isize;
                let src = if tt >= 0 {
                    &qkvz[tt as usize * qs_..tt as usize * qs_ + conv_dim]
                } else {
                    &conv[((ks as isize - 1) + tt) as usize * conv_dim
                        ..((ks as isize - 1) + tt + 1) as usize * conv_dim]
                };
                ch[j * conv_dim..(j + 1) * conv_dim].copy_from_slice(src);
            }
            st.ckpt_rec[li].resize(rec.len(), 0.0);
        }
        conv.copy_from_slice(&nh);
        let tconv = tr.elapsed().as_secs_f64();
        // 2) Gated delta rule. Value columns of S are independent: per token, column j needs only
        //    mem_j = sum_i S[i][j] k_i, then S[i][j] = g S[i][j] + k_i (v_j - g mem_j) beta, o_j += S[i][j] q_i.
        //    One job per (value head, 16-column block) runs all tokens with its 128x16 block of S kept in L1.
        const JB: usize = 16;
        let nb = dv / JB;
        let mut gb = vec![0f32; hv * t * 2];
        for r in 0..t {
            for vh in 0..hv {
                gb[(vh * t + r) * 2] =
                    (dn.a_neg[vh] * ops::softplus(a[r * hv + vh] + dn.dt_bias[vh])).exp();
                gb[(vh * t + r) * 2 + 1] = ops::sigmoid(b[r * hv + vh]);
            }
        }
        // TALON_EXACT=1: the scalar loops (unfused, bit-identical to earlier builds) instead of the NEON FMA kernel.
        #[cfg(target_arch = "aarch64")]
        let exact = ops::exact();
        let mut out = vec![0f32; t * vd];
        let op = SyncPtr(out.as_mut_ptr());
        let sp = SyncPtr(rec.as_mut_ptr());
        // Checkpoint target (state after row ckpt): same layout as rec.
        let ckp = SyncPtr(if ckpt.is_some() {
            st.ckpt_rec[li].as_mut_ptr()
        } else {
            std::ptr::null_mut()
        });
        // Fast path: one job per (value head, `grp` column blocks), so each token's q/k/g/beta are read once
        // for all of the job's blocks (TALON_DN_GROUP, default 4 of the 8 blocks of a head).
        #[cfg(target_arch = "aarch64")]
        let grp = if JB == 16 && !exact {
            std::env::var("TALON_DN_GROUP")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|g| *g > 0 && nb % g == 0)
                .unwrap_or(4.min(nb))
        } else {
            1
        };
        #[cfg(not(target_arch = "aarch64"))]
        let grp = 1;
        let ng = nb / grp;
        // Prompts: chunked form (matrix products over 64-token chunks) instead of the per-token recurrence.
        // Not for speculative verify (needs the per-row checkpoint) or TALON_EXACT. Opt-in (TALON_DN_CHUNK=1):
        // on 4 A76 cores it is no faster than the recurrence (49 vs 47 ms/layer at 1145 tokens).
        let chunked = t >= crate::deltachunk::C
            && ckpt.is_none()
            && !ops::exact()
            && dv % 32 == 0
            && dk % 4 == 0
            && std::env::var("TALON_DN_CHUNK").is_ok_and(|v| v == "1");
        if chunked {
            let mut lg = vec![0f32; hv * t];
            for r in 0..t {
                for vh in 0..hv {
                    lg[vh * t + r] = dn.a_neg[vh] * ops::softplus(a[r * hv + vh] + dn.dt_bias[vh]);
                }
            }
            // The optional chunk kernel still operates on row-major state.
            #[cfg(target_arch = "aarch64")]
            let mut rows = vec![0.; rec.len()];
            #[cfg(target_arch = "aarch64")]
            let chunk_state = {
                transpose_blocks(rec, &mut rows, hv, nb, dk);
                rows.as_mut_slice()
            };
            #[cfg(not(target_arch = "aarch64"))]
            let chunk_state = rec.as_mut_slice();
            crate::deltachunk::run(
                &cur,
                conv_dim,
                hk,
                hv,
                dk,
                dv,
                t,
                &gb,
                &lg,
                scale,
                chunk_state,
                &mut out,
            );
            #[cfg(target_arch = "aarch64")]
            transpose_blocks(&rows, rec, hv, dk, nb);
        }
        assert_eq!(dv % JB, 0);
        assert_eq!(rec.len(), hv * dk * dv);
        let njobs = if chunked { 0 } else { hv * ng };
        (0..njobs).into_par_iter().for_each(|job| {
            let (op, sp, ckp) = (&op, &sp, &ckp);
            let vh = job / ng;
            let j0 = (job % ng) * grp * JB;
            let kh = vh / rep;
            #[cfg(target_arch = "aarch64")]
            if grp > 1 || (JB == 16 && !exact) {
                let cols = grp * JB;
                // Keep the recurrent state in [head, block, key, 16] order
                // for both prefill and decode. No gather/scatter per token.
                let offset = (vh * dv + j0) * dk;
                // SAFETY: job owns grp consecutive blocks; the jobs partition
                // hv * dk * dv elements and no other code accesses rec here.
                let sbs = unsafe { std::slice::from_raw_parts_mut(sp.0.add(offset), cols * dk) };
                let kq = |r: usize| {
                    let cr = &cur[r * conv_dim..(r + 1) * conv_dim];
                    (
                        &cr[kd + kh * dk..kd + (kh + 1) * dk],
                        &cr[kh * dk..(kh + 1) * dk],
                    )
                };
                let mut mems = vec![[0f32; JB]; grp];
                for b in 0..grp {
                    delta_mem16(&sbs[b * dk * JB..(b + 1) * dk * JB], kq(0).0, &mut mems[b]);
                }
                for r in 0..t {
                    let (k, q) = kq(r);
                    let knext = if r + 1 < t { Some(kq(r + 1).0) } else { None };
                    let (g, beta) = (gb[(vh * t + r) * 2], gb[(vh * t + r) * 2 + 1]);
                    let vbase = r * conv_dim + 2 * kd + vh * dv + j0;
                    // SAFETY: row r, columns vh*dv+j0..+cols of out belong to this job only.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(op.0.add(r * vd + vh * dv + j0), cols)
                    };
                    for b in 0..grp {
                        let v = &cur[vbase + b * JB..vbase + (b + 1) * JB];
                        let mem = &mut mems[b];
                        let mut u = [0f32; JB];
                        for j in 0..JB {
                            u[j] = (v[j] - g * mem[j]) * beta;
                        }
                        delta_step16(
                            &mut sbs[b * dk * JB..(b + 1) * dk * JB],
                            k,
                            q,
                            scale,
                            g,
                            &u,
                            knext,
                            &mut dst[b * JB..(b + 1) * JB],
                            mem,
                        );
                    }
                    if ckpt == Some(r) {
                        // SAFETY: the checkpoint has the same disjoint block ranges
                        // and length as rec, and a separate allocation.
                        let checkpoint =
                            unsafe { std::slice::from_raw_parts_mut(ckp.0.add(offset), cols * dk) };
                        checkpoint.copy_from_slice(sbs);
                    }
                }
                return;
            }
            let mut sb = vec![0f32; dk * JB];
            for i in 0..dk {
                // SAFETY: this job alone owns columns j0..j0+JB of head vh's state.
                let src =
                    unsafe { std::slice::from_raw_parts(sp.0.add(vh * dk * dv + i * dv + j0), JB) };
                sb[i * JB..(i + 1) * JB].copy_from_slice(src);
            }
            let mut qs = vec![0f32; dk];
            for r in 0..t {
                let cr = &cur[r * conv_dim..(r + 1) * conv_dim];
                let q = &cr[kh * dk..(kh + 1) * dk];
                let k = &cr[kd + kh * dk..kd + (kh + 1) * dk];
                let v = &cr[2 * kd + vh * dv + j0..2 * kd + vh * dv + j0 + JB];
                let (g, beta) = (gb[(vh * t + r) * 2], gb[(vh * t + r) * 2 + 1]);
                let mut mem = [0f32; JB];
                for i in 0..dk {
                    let ki = k[i];
                    let row = &sb[i * JB..(i + 1) * JB];
                    for j in 0..JB {
                        mem[j] += row[j] * ki;
                    }
                }
                let mut u = [0f32; JB];
                for j in 0..JB {
                    u[j] = (v[j] - g * mem[j]) * beta;
                }
                for i in 0..dk {
                    qs[i] = q[i] * scale;
                }
                let mut o = [0f32; JB];
                for i in 0..dk {
                    let (ki, qi) = (k[i], qs[i]);
                    let row = &mut sb[i * JB..(i + 1) * JB];
                    for j in 0..JB {
                        let sv = g * row[j] + ki * u[j];
                        row[j] = sv;
                        o[j] += sv * qi;
                    }
                }
                // SAFETY: row r, columns vh*dv+j0.. of out belong to this job only.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(op.0.add(r * vd + vh * dv + j0), JB) };
                dst.copy_from_slice(&o);
                if ckpt == Some(r) {
                    for i in 0..dk {
                        // SAFETY: ckpt_rec has rec's length; this job alone owns these columns.
                        let c = unsafe {
                            std::slice::from_raw_parts_mut(
                                ckp.0.add(vh * dk * dv + i * dv + j0),
                                JB,
                            )
                        };
                        c.copy_from_slice(&sb[i * JB..(i + 1) * JB]);
                    }
                }
            }
            for i in 0..dk {
                // SAFETY: as above.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(sp.0.add(vh * dk * dv + i * dv + j0), JB)
                };
                dst.copy_from_slice(&sb[i * JB..(i + 1) * JB]);
            }
        });
        if std::env::var_os("TALON_PROF_LAYERS").is_some() && t > 1 && li == 0 {
            eprintln!(
                "    deltanet L0 conv {tconv:.3}s, conv+recurrence {:.3}s",
                tr.elapsed().as_secs_f64()
            );
        }
        drop(pg);
        let gate_norm = |(r, orow): (usize, &mut [f32])| {
            ops::rmsnorm_gated(
                orow,
                &qkvz[r * qs_ + conv_dim..(r + 1) * qs_],
                &dn.norm,
                c.rms_norm_eps,
            );
        };
        if t < 4 {
            out.chunks_mut(vd).enumerate().for_each(gate_norm);
        } else {
            out.par_chunks_mut(vd).enumerate().for_each(gate_norm);
        }
        linear(&dn.out, &out, t)
    }

    fn rope(&self, v: &mut [f32], pos: usize) {
        let half = self.inv_freq.len();
        for i in 0..half {
            let ang = pos as f32 * self.inv_freq[i];
            let (s, c) = ang.sin_cos();
            let (a, b) = (v[i], v[i + half]);
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }

    fn attention(
        &self,
        at: &Attention,
        h: &[f32],
        t: usize,
        p0: usize,
        kc: &mut Vec<f32>,
        vc: &mut Vec<f32>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let (nh, kvh, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        // Rows: [q_proj (per head [q | gate]) | k_proj | v_proj].
        let qkv = at.qkv.run(h, t);
        let (nq, nkv) = (at.qkv.ns[0], at.qkv.ns[1]);
        let rs = at.qkv.width();
        let mut kk = vec![0f32; t * nkv];
        let mut vv = vec![0f32; t * nkv];
        for r in 0..t {
            kk[r * nkv..(r + 1) * nkv].copy_from_slice(&qkv[r * rs + nq..r * rs + nq + nkv]);
            vv[r * nkv..(r + 1) * nkv].copy_from_slice(&qkv[r * rs + nq + nkv..(r + 1) * rs]);
        }
        let pg = ops::prof(3);
        let mut q = vec![0f32; t * nh * hd];
        let mut gate = vec![0f32; t * nh * hd];
        // Per row: split q | gate, per-head RMSNorm + RoPE of q and k (rows independent).
        let row = |(r, ((qr, gr), kr)): (usize, ((&mut [f32], &mut [f32]), &mut [f32]))| {
            for hh in 0..nh {
                let src = &qkv[r * rs + hh * 2 * hd..r * rs + (hh + 1) * 2 * hd];
                let qd = &mut qr[hh * hd..(hh + 1) * hd];
                qd.copy_from_slice(&src[..hd]);
                gr[hh * hd..(hh + 1) * hd].copy_from_slice(&src[hd..]);
                ops::rmsnorm_1p(qd, &at.q_norm, c.rms_norm_eps);
                self.rope(qd, p0 + r);
            }
            for hh in 0..kvh {
                let kd = &mut kr[hh * hd..(hh + 1) * hd];
                ops::rmsnorm_1p(kd, &at.k_norm, c.rms_norm_eps);
                self.rope(kd, p0 + r);
            }
        };
        if t < 4 {
            q.chunks_mut(nh * hd)
                .zip(gate.chunks_mut(nh * hd))
                .zip(kk.chunks_mut(kvh * hd))
                .enumerate()
                .for_each(row);
        } else {
            q.par_chunks_mut(nh * hd)
                .zip(gate.par_chunks_mut(nh * hd))
                .zip(kk.par_chunks_mut(kvh * hd))
                .enumerate()
                .for_each(row);
        }
        kc.extend_from_slice(&kk);
        vc.extend_from_slice(&vv);
        let (kc, vc) = (&*kc, &*vc);
        let scale = 1.0 / (hd as f32).sqrt();
        let rep = nh / kvh;
        // Tiled causal attention with online softmax: per (kv head, block of QR query rows) all `rep` query heads
        // that share the kv head walk the cache in KB-key blocks, so each K/V block is reused rep*QR times.
        const QR: usize = 16;
        const KB: usize = 64;
        let mut out = vec![0f32; t * nh * hd];
        // Decode (one query row): split the keys of each kv head into segments on all cores, then merge the
        // partial softmax states (flash-decoding). Fast path only; TALON_EXACT keeps the single pass.
        #[cfg(target_arch = "aarch64")]
        // Decode / speculative verify (few rows, long cache): split each row's keys into segments over all cores,
        // merge the partial softmaxes (flash-decoding). Row r sees keys < p0 + r + 1.
        if t <= 4 && rep == 4 && hd % 16 == 0 && !ops::exact() && kc.len() / (kvh * hd) >= 128 {
            let nk_all = kc.len() / (kvh * hd);
            let segs = (nk_all / 64).clamp(1, 8);
            let per = nk_all.div_ceil(segs);
            // One job per (kv head, key segment) runs every row over each 64-key block while it is in cache;
            // per row the blocks and their order are the same as a job per row would use.
            let parts: Vec<(usize, Vec<f32>, [f32; 4], [f32; 4])> = (0..kvh * segs)
                .into_par_iter()
                .flat_map_iter(|job| {
                    let (g, sg) = (job / segs, job % segs);
                    let k0 = sg * per;
                    let mut st: Vec<(Vec<f32>, [f32; 4], [f32; 4])> = (0..t)
                        .map(|_| (vec![0f32; 4 * hd], [f32::NEG_INFINITY; 4], [0f32; 4]))
                        .collect();
                    let mut w4 = vec![0f32; 4 * 64];
                    let k1max = ((sg + 1) * per).min(p0 + t);
                    let mut kb0 = k0;
                    while kb0 < k1max {
                        for (r, (acc, mx, den)) in st.iter_mut().enumerate() {
                            let k1 = ((sg + 1) * per).min(p0 + r + 1);
                            if kb0 >= k1 {
                                continue;
                            }
                            let kn = 64.min(k1 - kb0);
                            let qr = &q[r * nh * hd..(r + 1) * nh * hd];
                            let qs = [
                                &qr[(g * rep) * hd..(g * rep + 1) * hd],
                                &qr[(g * rep + 1) * hd..(g * rep + 2) * hd],
                                &qr[(g * rep + 2) * hd..(g * rep + 3) * hd],
                                &qr[(g * rep + 3) * hd..(g * rep + 4) * hd],
                            ];
                            attn4_block(
                                &qs, kc, vc, kb0, kn, kvh, g, hd, scale, acc, mx, den, &mut w4,
                            );
                        }
                        kb0 += 64;
                    }
                    st.into_iter()
                        .enumerate()
                        .map(move |(r, (acc, mx, den))| (r * kvh + g, acc, mx, den))
                })
                .collect();
            for rg in 0..t * kvh {
                let (r, g) = (rg / kvh, rg % kvh);
                let ps: Vec<&(usize, Vec<f32>, [f32; 4], [f32; 4])> =
                    parts.iter().filter(|p| p.0 == rg && p.3[0] > 0.0).collect();
                for h in 0..4 {
                    let m = ps.iter().fold(f32::NEG_INFINITY, |a, p| a.max(p.2[h]));
                    let o = &mut out
                        [r * nh * hd + (g * rep + h) * hd..r * nh * hd + (g * rep + h + 1) * hd];
                    let mut den = 0f32;
                    for p in &ps {
                        let c = (p.2[h] - m).exp();
                        den += p.3[h] * c;
                        for (x, a) in o.iter_mut().zip(&p.1[h * hd..(h + 1) * hd]) {
                            *x += a * c;
                        }
                    }
                    let inv = 1.0 / den;
                    for x in o.iter_mut() {
                        *x *= inv;
                    }
                }
            }
            ops::mul_sigmoid(&mut out, &gate);
            drop(pg);
            return linear(&at.o, &out, t);
        }
        // Prompt attention as two int8 GEMMs on the NPU (Q K^T, then P V), softmax on the CPU.
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        if t >= 32 && rep == 4 && !ops::exact() {
            if let Some(g) = &self.gemm {
                match attn_npu(g, &q, kc, vc, t, p0, nh, kvh, hd, scale) {
                    Ok(o) => {
                        out.copy_from_slice(&o);
                        out.par_chunks_mut(4096)
                            .zip(gate.par_chunks(4096))
                            .for_each(|(o, g)| ops::mul_sigmoid(o, g));
                        drop(pg);
                        return linear(&at.o, &out, t);
                    }
                    Err(e) => panic!("NPU attention failed: {e:#}"),
                }
            }
        }
        // TALON_ATTN_SIM=qk|qkpv: CPU emulation of int8 NPU attention (accuracy experiment only).
        if t > 1 {
            if let Ok(mode) = std::env::var("TALON_ATTN_SIM") {
                let o = attn_q8_sim(&q, kc, vc, t, p0, nh, kvh, hd, scale, mode == "qkpv");
                out.copy_from_slice(&o);
                ops::mul_sigmoid(&mut out, &gate);
                drop(pg);
                return linear(&at.o, &out, t);
            }
        }
        let blocks: Vec<(usize, usize)> = (0..kvh)
            .flat_map(|g| (0..t.div_ceil(QR)).map(move |b| (g, b)))
            .collect();
        let results: Vec<(usize, usize, Vec<f32>)> = blocks
            .par_iter()
            .map(|&(g, blk)| {
                let r0 = blk * QR;
                let rows = QR.min(t - r0);
                let nv = rows * rep;
                // vector v = (row ri, head j) -> q index (r0+ri, g*rep+j)
                let qv = |v: usize| {
                    let (ri, j) = (v / rep, v % rep);
                    let idx = (r0 + ri) * nh + g * rep + j;
                    &q[idx * hd..(idx + 1) * hd]
                };
                let mut acc = vec![0f32; nv * hd];
                let mut mx = vec![f32::NEG_INFINITY; nv];
                let mut den = vec![0f32; nv];
                let last_key = p0 + r0 + rows; // exclusive upper bound for the block's last row
                let mut sc = vec![0f32; KB];
                #[cfg(target_arch = "aarch64")]
                if rep == 4 && hd % 16 == 0 && std::env::var_os("TALON_ATTN_SCALAR").is_none() {
                    let mut w4 = vec![0f32; 4 * KB];
                    let mut kb0 = 0;
                    while kb0 < last_key {
                        let kn = KB.min(last_key - kb0);
                        for ri in 0..rows {
                            let upto = p0 + r0 + ri + 1;
                            if kb0 >= upto {
                                continue;
                            }
                            let vis = kn.min(upto - kb0);
                            let v0 = ri * 4;
                            let qs = [qv(v0), qv(v0 + 1), qv(v0 + 2), qv(v0 + 3)];
                            attn4_block(
                                &qs,
                                kc,
                                vc,
                                kb0,
                                vis,
                                kvh,
                                g,
                                hd,
                                scale,
                                &mut acc[v0 * hd..(v0 + 4) * hd],
                                &mut mx[v0..v0 + 4],
                                &mut den[v0..v0 + 4],
                                &mut w4,
                            );
                        }
                        kb0 += kn;
                    }
                    for v in 0..nv {
                        let inv = 1.0 / den[v];
                        for x in &mut acc[v * hd..(v + 1) * hd] {
                            *x *= inv;
                        }
                    }
                    return (g, r0, acc);
                }
                let mut kb0 = 0;
                while kb0 < last_key {
                    let kn = KB.min(last_key - kb0);
                    for v in 0..nv {
                        let ri = v / rep;
                        let upto = p0 + r0 + ri + 1; // keys < upto are visible
                        if kb0 >= upto {
                            continue;
                        }
                        let vis = kn.min(upto - kb0);
                        let qq = qv(v);
                        let mut bmax = f32::NEG_INFINITY;
                        for j in 0..vis {
                            let p = kb0 + j;
                            let kr = &kc[(p * kvh + g) * hd..(p * kvh + g + 1) * hd];
                            let s = ops::dot_f32(qq, kr) * scale;
                            sc[j] = s;
                            bmax = bmax.max(s);
                        }
                        let m_new = mx[v].max(bmax);
                        let corr = (mx[v] - m_new).exp();
                        let o = &mut acc[v * hd..(v + 1) * hd];
                        if corr != 1.0 {
                            for x in o.iter_mut() {
                                *x *= corr;
                            }
                        }
                        let mut dsum = den[v] * corr;
                        for j in 0..vis {
                            let w = (sc[j] - m_new).exp();
                            dsum += w;
                            let p = kb0 + j;
                            let vr = &vc[(p * kvh + g) * hd..(p * kvh + g + 1) * hd];
                            for (a, b) in o.iter_mut().zip(vr) {
                                *a += w * b;
                            }
                        }
                        den[v] = dsum;
                        mx[v] = m_new;
                    }
                    kb0 += kn;
                }
                for v in 0..nv {
                    let inv = 1.0 / den[v];
                    for x in &mut acc[v * hd..(v + 1) * hd] {
                        *x *= inv;
                    }
                }
                (g, r0, acc)
            })
            .collect();
        for (g, r0, acc) in results {
            let rows = acc.len() / (rep * hd);
            for v in 0..rows * rep {
                let (ri, j) = (v / rep, v % rep);
                let idx = (r0 + ri) * nh + g * rep + j;
                out[idx * hd..(idx + 1) * hd].copy_from_slice(&acc[v * hd..(v + 1) * hd]);
            }
        }
        if t < 4 {
            ops::mul_sigmoid(&mut out, &gate);
        } else {
            out.par_chunks_mut(4096)
                .zip(gate.par_chunks(4096))
                .for_each(|(o, g)| ops::mul_sigmoid(o, g));
        }
        drop(pg);
        linear(&at.o, &out, t)
    }
}

/// Prompt attention on the NPU: S = Q8 K8^T (Q per (row, head) scale; K centred per channel over the keys, which
/// leaves softmax unchanged, then per (key, head) scale), causal softmax in f32 on the CPU, P8 = round(127 p)
/// (p <= 1 after the max shift), O = P8 V8 (V per channel scale) / (127 sum p). Same arithmetic as attn_q8_sim.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn attn_npu(
    g: &crate::npu::gemm::Gemm,
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    t: usize,
    p0: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    use crate::npu::gemm::GemmJob;
    let nk = p0 + t;
    let nkp = nk.next_multiple_of(32);
    let rep = nh / kvh;
    let tp = std::time::Instant::now();
    let mut marks: Vec<(&str, f64)> = Vec::new();
    let mut mark = |nm: &'static str| marks.push((nm, tp.elapsed().as_secs_f64() * 1e3));
    let q8row = |v: &[f32], o: &mut [i8]| -> f32 {
        let m = v.iter().fold(0f32, |a, x| a.max(x.abs()));
        let s = if m == 0.0 { 1.0 } else { m / 127.0 };
        for (d, x) in o.iter_mut().zip(v) {
            *d = (x / s).round().clamp(-127.0, 127.0) as i8;
        }
        s
    };
    // K8 [nk][hd] + per key scales, V8^T [hd][nkp] + per channel scales, per kv head.
    let kv: Vec<(Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>)> = (0..kvh)
        .into_par_iter()
        .map(|gi| {
            let row = |c: &[f32], j: usize| -> Vec<f32> {
                c[(j * kvh + gi) * hd..(j * kvh + gi + 1) * hd].to_vec()
            };
            let mut mean = vec![0f32; hd];
            let mut vmax = vec![0f32; hd];
            for j in 0..nk {
                for (m, x) in mean
                    .iter_mut()
                    .zip(&kc[(j * kvh + gi) * hd..(j * kvh + gi + 1) * hd])
                {
                    *m += x;
                }
                for (m, x) in vmax
                    .iter_mut()
                    .zip(&vc[(j * kvh + gi) * hd..(j * kvh + gi + 1) * hd])
                {
                    *m = m.max(x.abs());
                }
            }
            mean.iter_mut().for_each(|m| *m /= nk as f32);
            let mut k8 = vec![0i8; nk * hd];
            let mut ks = vec![0f32; nk];
            k8.par_chunks_mut(hd)
                .zip(ks.par_iter_mut())
                .enumerate()
                .for_each(|(j, (d, sc))| {
                    let k: Vec<f32> = row(kc, j).iter().zip(&mean).map(|(a, b)| a - b).collect();
                    *sc = q8row(&k, d);
                });
            let vs: Vec<f32> = vmax
                .iter()
                .map(|m| if *m == 0.0 { 1.0 } else { m / 127.0 })
                .collect();
            let mut vt = vec![0i8; hd * nkp];
            vt.par_chunks_mut(nkp).enumerate().for_each(|(c, d)| {
                for (j, o) in d.iter_mut().take(nk).enumerate() {
                    *o = (vc[(j * kvh + gi) * hd + c] / vs[c])
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                }
            });
            (k8, ks, vt, vs)
        })
        .collect();
    // Q8 per head [t][hd] + per row scales.
    let qh: Vec<(Vec<i8>, Vec<f32>)> = (0..nh)
        .into_par_iter()
        .map(|h| {
            let mut a = vec![0i8; t * hd];
            let mut s = vec![0f32; t];
            a.chunks_mut(hd)
                .zip(s.iter_mut())
                .enumerate()
                .for_each(|(r, (d, sc))| {
                    *sc = q8row(&q[(r * nh + h) * hd..(r * nh + h + 1) * hd], d);
                });
            (a, s)
        })
        .collect();
    let jobs: Vec<GemmJob> = (0..nh)
        .map(|h| GemmJob {
            a: &qh[h].0,
            b: &kv[h / rep].0,
            m: t,
            k: hd,
            n: nk,
            causal: Some(p0),
        })
        .collect();
    mark("prep");
    let sraw = g.run(&jobs)?;
    mark("qk");
    // Softmax rows -> P8 [t][nkp] per head, and 127 * sum p per row.
    let pd: Vec<(Vec<i8>, Vec<f32>)> = (0..nh)
        .into_par_iter()
        .map(|h| {
            let so = &sraw[h];
            let (ks, qs) = (&kv[h / rep].1, &qh[h].1);
            let mut p8 = vec![0i8; t * nkp];
            let mut den = vec![0f32; t];
            p8.par_chunks_mut(nkp)
                .zip(den.par_iter_mut())
                .enumerate()
                .for_each(|(r, (pr, dr))| {
                    let lim = p0 + r + 1;
                    let (m0, rows, base) = so.tile_of(r);
                    let rr = r - m0;
                    let f = qs[r] * scale;
                    let n4 = lim.div_ceil(4);
                    let mut sc = vec![f32::NEG_INFINITY; n4 * 4];
                    // SAFETY: quads c4 < n4 <= npad/4 exist in the tile; ks has nk >= lim entries, read only below lim;
                    // NEON is mandatory on aarch64.
                    unsafe {
                        use std::arch::aarch64::*;
                        let mut mx = vdupq_n_f32(f32::NEG_INFINITY);
                        for c4 in 0..n4 {
                            let quad = so.quad(base, rows, rr, c4);
                            if c4 * 4 + 4 <= lim {
                                let v = vmulq_f32(
                                    vmulq_n_f32(vld1q_f32(quad.as_ptr()), f),
                                    vld1q_f32(ks.as_ptr().add(c4 * 4)),
                                );
                                vst1q_f32(sc.as_mut_ptr().add(c4 * 4), v);
                                mx = vmaxq_f32(mx, v);
                            } else {
                                for l in 0..lim - c4 * 4 {
                                    let x = quad[l] * f * ks[c4 * 4 + l];
                                    sc[c4 * 4 + l] = x;
                                    mx = vmaxq_f32(mx, vdupq_n_f32(x));
                                }
                            }
                        }
                        let mxs = vdupq_n_f32(vmaxvq_f32(mx));
                        let mut dv = vdupq_n_f32(0.0);
                        let k127 = vdupq_n_f32(127.0);
                        let mut tmp = [0i32; 4];
                        for c4 in 0..n4 {
                            // Padding lanes past lim hold -inf: exp4 clamps them to ~1e-38, which rounds to 0 below.
                            let e = crate::ops::exp4(vsubq_f32(
                                vld1q_f32(sc.as_ptr().add(c4 * 4)),
                                mxs,
                            ));
                            let n = (lim - c4 * 4).min(4);
                            let e = if n < 4 {
                                let mut z = [0f32; 4];
                                vst1q_f32(z.as_mut_ptr(), e);
                                z[n..].fill(0.0);
                                vld1q_f32(z.as_ptr())
                            } else {
                                e
                            };
                            dv = vaddq_f32(dv, e);
                            vst1q_s32(tmp.as_mut_ptr(), vcvtnq_s32_f32(vmulq_f32(e, k127)));
                            for l in 0..n {
                                pr[c4 * 4 + l] = tmp[l] as i8;
                            }
                        }
                        *dr = vaddvq_f32(dv) * 127.0;
                    }
                });
            (p8, den)
        })
        .collect();
    drop(sraw);
    mark("softmax");
    let jobs: Vec<GemmJob> = (0..nh)
        .map(|h| GemmJob {
            a: &pd[h].0,
            b: &kv[h / rep].2,
            m: t,
            k: nkp,
            n: hd,
            causal: None,
        })
        .collect();
    let oraw = g.run(&jobs)?;
    mark("pv");
    let mut out = vec![0f32; t * nh * hd];
    out.par_chunks_mut(nh * hd)
        .enumerate()
        .for_each(|(r, orow)| {
            for h in 0..nh {
                let (oo, vs, den) = (&oraw[h], &kv[h / rep].3, pd[h].1[r]);
                let (m0, rows, base) = oo.tile_of(r);
                let rr = r - m0;
                let dst = &mut orow[h * hd..(h + 1) * hd];
                for c4 in 0..hd / 4 {
                    let quad = oo.quad(base, rows, rr, c4);
                    for l in 0..4 {
                        let c = c4 * 4 + l;
                        dst[c] = quad[l] * vs[c] / den;
                    }
                }
            }
        });
    mark("out");
    if std::env::var_os("TALON_PROF_ATTN").is_some() {
        eprintln!("    npu attn t={t}: {marks:?} ms (cumulative)");
    }
    Ok(out)
}

/// int8 attention as an NPU would run it: S = q8 k8^T (Q per (row, head) scale, K mean-centred per channel then
/// per (key, head) scale), causal softmax in f32, then P V either in f32 or as int8 (P per row, V per channel).
#[allow(clippy::too_many_arguments)]
fn attn_q8_sim(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    t: usize,
    p0: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    scale: f32,
    pv8: bool,
) -> Vec<f32> {
    let nk = p0 + t;
    let rep = nh / kvh;
    let q8 = |v: &[f32]| -> (Vec<f32>, f32) {
        let m = v.iter().fold(0f32, |a, x| a.max(x.abs()));
        let s = if m == 0.0 { 1.0 } else { m / 127.0 };
        (
            v.iter()
                .map(|x| (x / s).round().clamp(-127.0, 127.0))
                .collect(),
            s,
        )
    };
    let mut out = vec![0f32; t * nh * hd];
    let per_head: Vec<(usize, Vec<f32>)> = (0..nh)
        .into_par_iter()
        .map(|h| {
            let g = h / rep;
            let kv = |j: usize, c: &[f32]| c[(j * kvh + g) * hd..(j * kvh + g + 1) * hd].to_vec();
            let mut mean = vec![0f32; hd];
            for j in 0..nk {
                for (m, x) in mean.iter_mut().zip(kv(j, kc)) {
                    *m += x;
                }
            }
            mean.iter_mut().for_each(|m| *m /= nk as f32);
            let ks: Vec<(Vec<f32>, f32)> = (0..nk)
                .map(|j| {
                    let k: Vec<f32> = kv(j, kc).iter().zip(&mean).map(|(a, b)| a - b).collect();
                    q8(&k)
                })
                .collect();
            // V per channel scale over keys.
            let mut vmax = vec![0f32; hd];
            for j in 0..nk {
                for (m, x) in vmax.iter_mut().zip(kv(j, vc)) {
                    *m = m.max(x.abs());
                }
            }
            let vs: Vec<f32> = vmax
                .iter()
                .map(|m| if *m == 0.0 { 1.0 } else { m / 127.0 })
                .collect();
            let v8: Vec<Vec<f32>> = (0..nk)
                .map(|j| {
                    kv(j, vc)
                        .iter()
                        .zip(&vs)
                        .map(|(x, s)| (x / s).round().clamp(-127.0, 127.0))
                        .collect()
                })
                .collect();
            let mut o = vec![0f32; t * hd];
            for r in 0..t {
                let qi = (r * nh + h) * hd;
                let (qq, qs) = q8(&q[qi..qi + hd]);
                let lim = p0 + r + 1;
                let mut sc: Vec<f32> = (0..lim)
                    .map(|j| {
                        let d: f32 = qq.iter().zip(&ks[j].0).map(|(a, b)| a * b).sum();
                        d * qs * ks[j].1 * scale
                    })
                    .collect();
                let mx = sc.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
                let mut den = 0f32;
                for x in sc.iter_mut() {
                    *x = (*x - mx).exp();
                    den += *x;
                }
                let orow = &mut o[r * hd..(r + 1) * hd];
                if pv8 {
                    // P row in [0, 1]: per row scale max/127 (max = 1 after the shift).
                    let pm = sc.iter().fold(0f32, |a, b| a.max(*b));
                    let ps = pm / 127.0;
                    for (j, p) in sc.iter().enumerate() {
                        let pq = (p / ps).round();
                        if pq != 0.0 {
                            for (c, ov) in orow.iter_mut().enumerate() {
                                *ov += pq * v8[j][c];
                            }
                        }
                    }
                    for (c, ov) in orow.iter_mut().enumerate() {
                        *ov *= ps * vs[c] / den;
                    }
                } else {
                    for (j, p) in sc.iter().enumerate() {
                        let vr = kv(j, vc);
                        for (ov, x) in orow.iter_mut().zip(&vr) {
                            *ov += p * x;
                        }
                    }
                    orow.iter_mut().for_each(|x| *x /= den);
                }
            }
            (h, o)
        })
        .collect();
    for (h, o) in per_head {
        for r in 0..t {
            out[(r * nh + h) * hd..(r * nh + h + 1) * hd].copy_from_slice(&o[r * hd..(r + 1) * hd]);
        }
    }
    out
}

/// Raw pointer shared with rayon jobs that write disjoint ranges.
struct SyncPtr(*mut f32);
// SAFETY: every job writes a range no other job touches (see the call sites).
unsafe impl Sync for SyncPtr {}

/// One key block of online-softmax attention for the 4 query heads that share a kv head (same query row).
/// Scores: each K row is loaded once for 4 dots. PV: per 16-wide slice of the head dim, a 4 x 16 output tile
/// stays in NEON registers while the block's V rows stream past.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn attn4_block(
    qs: &[&[f32]; 4],
    kc: &[f32],
    vc: &[f32],
    kb0: usize,
    vis: usize,
    kvh: usize,
    g: usize,
    hd: usize,
    scale: f32,
    acc: &mut [f32],
    mx: &mut [f32],
    den: &mut [f32],
    w4: &mut [f32],
) {
    use std::arch::aarch64::*;
    let kv_stride = kvh * hd;
    let base = |p: usize| (p * kvh + g) * hd;
    assert!(base(kb0 + vis - 1) + hd <= kc.len() && base(kb0 + vis - 1) + hd <= vc.len());
    assert!(acc.len() == 4 * hd && w4.len() >= 4 * vis && qs.iter().all(|q| q.len() == hd));
    // SAFETY: all pointer offsets stay inside the slices checked above; NEON is always present on aarch64.
    unsafe {
        let mut bmax = [f32::NEG_INFINITY; 4];
        for j in 0..vis {
            let kp = kc.as_ptr().add(base(kb0 + j));
            // Same summation order as ops::dot_f32 (4 accumulators over 16-wide chunks), so results are bit-identical.
            let mut a = [[vdupq_n_f32(0.0); 4]; 4];
            let mut d = 0;
            while d < hd {
                for x in 0..4 {
                    let kv = vld1q_f32(kp.add(d + 4 * x));
                    for h in 0..4 {
                        a[h][x] = vfmaq_f32(a[h][x], vld1q_f32(qs[h].as_ptr().add(d + 4 * x)), kv);
                    }
                }
                d += 16;
            }
            for h in 0..4 {
                let s = vaddvq_f32(vaddq_f32(
                    vaddq_f32(a[h][0], a[h][1]),
                    vaddq_f32(a[h][2], a[h][3]),
                )) * scale;
                w4[h * vis + j] = s;
                bmax[h] = bmax[h].max(s);
            }
        }
        let mut wscale = [0f32; 4];
        for h in 0..4 {
            let m_new = mx[h].max(bmax[h]);
            let corr = (mx[h] - m_new).exp();
            wscale[h] = corr;
            let mut dsum = den[h] * corr;
            for j in 0..vis {
                let w = (w4[h * vis + j] - m_new).exp();
                w4[h * vis + j] = w;
                dsum += w;
            }
            den[h] = dsum;
            mx[h] = m_new;
        }
        let ap = acc.as_mut_ptr();
        let mut d0 = 0;
        while d0 < hd {
            let mut o = [[vdupq_n_f32(0.0); 4]; 4];
            for h in 0..4 {
                let c = vdupq_n_f32(wscale[h]);
                for x in 0..4 {
                    o[h][x] = vmulq_f32(vld1q_f32(ap.add(h * hd + d0 + 4 * x)), c);
                }
            }
            let mut vp = vc.as_ptr().add(base(kb0) + d0);
            for j in 0..vis {
                let v = [
                    vld1q_f32(vp),
                    vld1q_f32(vp.add(4)),
                    vld1q_f32(vp.add(8)),
                    vld1q_f32(vp.add(12)),
                ];
                for h in 0..4 {
                    let w = *w4.get_unchecked(h * vis + j);
                    for x in 0..4 {
                        // Unfused multiply-add, like the scalar `a += w * b`.
                        o[h][x] = vaddq_f32(o[h][x], vmulq_n_f32(v[x], w));
                    }
                }
                vp = vp.add(kv_stride);
            }
            for h in 0..4 {
                for x in 0..4 {
                    vst1q_f32(ap.add(h * hd + d0 + 4 * x), o[h][x]);
                }
            }
            d0 += 16;
        }
    }
}

/// Transpose a per-head matrix whose elements are 16-wide value blocks.
#[cfg(target_arch = "aarch64")]
fn transpose_blocks(src: &[f32], dst: &mut [f32], heads: usize, rows: usize, cols: usize) {
    for h in 0..heads {
        for r in 0..rows {
            for c in 0..cols {
                let i = ((h * rows + r) * cols + c) * 16;
                let j = ((h * cols + c) * rows + r) * 16;
                dst[j..j + 16].copy_from_slice(&src[i..i + 16]);
            }
        }
    }
}

/// mem[j] = sum_i S[i][j] k[i] for one 128x16 block of the DeltaNet state (rows of 16 contiguous floats).
#[cfg(target_arch = "aarch64")]
fn delta_mem16(sb: &[f32], k: &[f32], mem: &mut [f32; 16]) {
    use std::arch::aarch64::*;
    let dk = k.len();
    assert!(sb.len() >= dk * 16);
    // SAFETY: row i spans sb[16 i .. 16 i + 16], inside the length checked above.
    unsafe {
        let p = sb.as_ptr();
        let mut m = [vdupq_n_f32(0.0); 4];
        for (i, &ki) in k.iter().enumerate() {
            for x in 0..4 {
                m[x] = vfmaq_n_f32(m[x], vld1q_f32(p.add(i * 16 + 4 * x)), ki);
            }
        }
        for x in 0..4 {
            vst1q_f32(mem.as_mut_ptr().add(4 * x), m[x]);
        }
    }
}

/// One token of the gated delta rule on a 128x16 state block, in one pass over the block:
/// S[i] = g S[i] + k[i] u, out = sum_i S[i] q[i] scale, and mem = sum_i S[i] knext[i] for the next token.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn delta_step16(
    sb: &mut [f32],
    k: &[f32],
    q: &[f32],
    scale: f32,
    g: f32,
    u: &[f32; 16],
    knext: Option<&[f32]>,
    out: &mut [f32],
    mem: &mut [f32; 16],
) {
    use std::arch::aarch64::*;
    let dk = k.len();
    assert!(
        sb.len() >= dk * 16
            && q.len() == dk
            && out.len() == 16
            && knext.is_none_or(|kn| kn.len() == dk)
    );
    // SAFETY: row i spans sb[16 i .. 16 i + 16], inside the length checked above; NEON is mandatory on aarch64.
    unsafe {
        let p = sb.as_mut_ptr();
        let uv = [
            vld1q_f32(u.as_ptr()),
            vld1q_f32(u.as_ptr().add(4)),
            vld1q_f32(u.as_ptr().add(8)),
            vld1q_f32(u.as_ptr().add(12)),
        ];
        let mut o = [vdupq_n_f32(0.0); 4];
        let mut m = [vdupq_n_f32(0.0); 4];
        // k, q*scale, knext 4 at a time with lane-indexed FMAs (same fused operations as a scalar broadcast).
        macro_rules! lane4 {
            ($i:expr, $k4:expr, $q4:expr, $n4:expr, $l:literal) => {
                for x in 0..4 {
                    let rp = p.add(($i + $l) * 16 + 4 * x);
                    let sv = vfmaq_laneq_f32::<$l>(vmulq_n_f32(vld1q_f32(rp), g), uv[x], $k4);
                    vst1q_f32(rp, sv);
                    o[x] = vfmaq_laneq_f32::<$l>(o[x], sv, $q4);
                    if let Some(n4) = $n4 {
                        m[x] = vfmaq_laneq_f32::<$l>(m[x], sv, n4);
                    }
                }
            };
        }
        match knext {
            Some(kn) if dk % 4 == 0 => {
                for i in (0..dk).step_by(4) {
                    let k4 = vld1q_f32(k.as_ptr().add(i));
                    let q4 = vmulq_n_f32(vld1q_f32(q.as_ptr().add(i)), scale);
                    let n4 = Some(vld1q_f32(kn.as_ptr().add(i)));
                    lane4!(i, k4, q4, n4, 0);
                    lane4!(i, k4, q4, n4, 1);
                    lane4!(i, k4, q4, n4, 2);
                    lane4!(i, k4, q4, n4, 3);
                }
            }
            Some(kn) => {
                for i in 0..dk {
                    let (ki, qi, ni) = (k[i], q[i] * scale, kn[i]);
                    for x in 0..4 {
                        let rp = p.add(i * 16 + 4 * x);
                        let sv = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(rp), g), uv[x], ki);
                        vst1q_f32(rp, sv);
                        o[x] = vfmaq_n_f32(o[x], sv, qi);
                        m[x] = vfmaq_n_f32(m[x], sv, ni);
                    }
                }
            }
            None => {
                for i in 0..dk {
                    let (ki, qi) = (k[i], q[i] * scale);
                    for x in 0..4 {
                        let rp = p.add(i * 16 + 4 * x);
                        let sv = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(rp), g), uv[x], ki);
                        vst1q_f32(rp, sv);
                        o[x] = vfmaq_n_f32(o[x], sv, qi);
                    }
                }
            }
        }
        for x in 0..4 {
            vst1q_f32(out.as_mut_ptr().add(4 * x), o[x]);
            vst1q_f32(mem.as_mut_ptr().add(4 * x), m[x]);
        }
    }
}

/// Per-output-channel symmetric int4/int8 (round to nearest, scale max|w|/qmax) of a BF16 or Q8 Linear.
fn to_intq(l: Linear, bits: u32) -> Result<Linear> {
    let qmax = if bits == 4 { 7.0f32 } else { 127.0 };
    let (wf, n, k): (Vec<f32>, usize, usize) = match l {
        Linear::Bf16 { ref w, n, k } => (w.to_f32()?, n, k),
        Linear::Q8 { w, scale, n, k, .. } => {
            let mut f = vec![0f32; n * k];
            f.par_chunks_mut(k).enumerate().for_each(|(r, fr)| {
                for (o, v) in fr.iter_mut().zip(&w[r * k..(r + 1) * k]) {
                    *o = *v as f32 * scale[r];
                }
            });
            (f, n, k)
        }
        #[allow(unreachable_patterns)]
        _ => anyhow::bail!("to_int4: unsupported linear"),
    };
    let mut w = vec![0i8; n * k];
    let mut scale = vec![0f32; n];
    w.par_chunks_mut(k)
        .zip(scale.par_iter_mut())
        .enumerate()
        .for_each(|(r, (wr, sr))| {
            let row = &wf[r * k..(r + 1) * k];
            let m = row.iter().fold(0f32, |a, v| a.max(v.abs()));
            let s = if m == 0.0 { 1.0 } else { m / qmax };
            *sr = s;
            for (o, v) in wr.iter_mut().zip(row) {
                *o = (v / s).round().clamp(-qmax - 1.0, qmax) as i8;
            }
        });
    Ok(Linear::Q8 {
        w,
        scale,
        n,
        k,
        bits,
    })
}
