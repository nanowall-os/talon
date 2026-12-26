// SPDX-License-Identifier: Apache-2.0
//! Tokenizer + chat formatting + greedy generation with timings.

use crate::model::Model;
use crate::ops;
use anyhow::{anyhow, Result};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Engine {
    pub model: Model,
    pub tok: Tokenizer,
    stop: Vec<u32>,
}

#[derive(Debug, Default, Clone)]
pub struct Timings {
    pub prompt_n: usize,
    pub prompt_ms: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    /// Speculative decoding (MTP): drafts checked and accepted.
    pub drafted: usize,
    pub accepted: usize,
}

pub struct Message {
    pub role: String,
    pub content: String,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with(dir, &mut |l| Ok(l))
    }

    pub fn load_with(
        dir: &Path,
        place: &mut dyn FnMut(crate::weights::Linear) -> Result<crate::weights::Linear>,
    ) -> Result<Self> {
        let model = Model::load_with(dir, place)?;
        let tok = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("tokenizer: {e}"))?;
        let mut stop = model.cfg.eos_ids();
        for s in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tok.token_to_id(s) {
                if !stop.contains(&id) {
                    stop.push(id);
                }
            }
        }
        Ok(Engine { model, tok, stop })
    }

    /// Qwen chat format with thinking disabled (empty think block).
    pub fn render(messages: &[Message]) -> String {
        let mut s = String::new();
        for m in messages {
            s.push_str("<|im_start|>");
            s.push_str(&m.role);
            s.push('\n');
            s.push_str(&m.content);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
        s
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tok
            .encode(text, false)
            .map_err(|e| anyhow!("encode: {e}"))?
            .get_ids()
            .to_vec())
    }

    pub fn generate(&self, prompt: &[u32], max_tokens: usize) -> Result<(String, Timings)> {
        if self.model.has_mtp() && !ops::exact() && !prompt.is_empty() {
            return self.generate_mtp(prompt, max_tokens);
        }
        let mut st = self.model.new_state();
        let t0 = Instant::now();
        let mut logits = self.model.forward(prompt, &mut st)?;
        let mut tm = Timings {
            prompt_n: prompt.len(),
            prompt_ms: t0.elapsed().as_secs_f64() * 1e3,
            ..Default::default()
        };
        if ops::prof_on() {
            use std::sync::atomic::Ordering;
            let parts: Vec<String> = ops::PROF_NAMES
                .iter()
                .zip(&ops::PROF)
                .map(|(nm, v)| format!("{nm} {:.0}ms", v.load(Ordering::Relaxed) as f64 / 1e6))
                .collect();
            eprintln!("prefill total: {}", parts.join(", "));
        }
        for v in &ops::PROF {
            v.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let t1 = Instant::now();
        let mut out = Vec::new();
        for _ in 0..max_tokens {
            let next = ops::argmax(&logits) as u32;
            if self.stop.contains(&next) {
                break;
            }
            out.push(next);
            logits = self.model.forward(&[next], &mut st)?;
        }
        tm.predicted_n = out.len();
        if ops::prof_on() && !out.is_empty() {
            use std::sync::atomic::Ordering;
            let n = out.len() as f64;
            let parts: Vec<String> = ops::PROF_NAMES
                .iter()
                .zip(&ops::PROF)
                .map(|(nm, v)| format!("{nm} {:.2}ms", v.load(Ordering::Relaxed) as f64 / 1e6 / n))
                .collect();
            eprintln!("decode per token: {}", parts.join(", "));
        }
        tm.predicted_ms = t1.elapsed().as_secs_f64() * 1e3;
        let text = self
            .tok
            .decode(&out, true)
            .map_err(|e| anyhow!("decode: {e}"))?;
        Ok((text, tm))
    }

    /// Greedy decoding with one MTP draft per step: the main model runs [y, draft] in one forward (the cost of
    /// a decode step is the weight reads, nearly the same for 2 rows), keeps the draft if it equals its own
    /// choice, else rolls the second row back. The output is the main model's greedy choice at every position.
    fn generate_mtp(&self, prompt: &[u32], max_tokens: usize) -> Result<(String, Timings)> {
        let m = &self.model;
        let kvw = m.kv_width();
        let mut st = m.new_state();
        let t0 = Instant::now();
        let (logits, hid) = m.forward_ex(prompt, &mut st, false)?;
        let mut y = ops::argmax(&logits) as u32;
        let mut out = Vec::new();
        let mut tm = Timings {
            prompt_n: prompt.len(),
            ..Default::default()
        };
        let mut draft = None;
        if !self.stop.contains(&y) && max_tokens > 0 {
            out.push(y);
        }
        if !out.is_empty() && max_tokens > 1 {
            // The MTP layer sees the last TALON_MTP_CTX prompt positions (0 = all); its attention is a draft aid,
            // so a window trades a little acceptance for prompt time.
            let p = prompt.len();
            let d = hid.len() / p;
            let ctx: usize = std::env::var("TALON_MTP_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let w = if ctx == 0 { p } else { ctx.min(p) };
            let mut next: Vec<u32> = prompt[p - w + 1..].to_vec();
            next.push(y);
            let tm0 = Instant::now();
            draft = Some(m.mtp_draft(&hid[(p - w) * d..], &next, &mut st)?);
            if ops::prof_on() {
                eprintln!(
                    "mtp prefill {w} rows: {:.0} ms (main prefill {:.0} ms)",
                    tm0.elapsed().as_secs_f64() * 1e3,
                    (tm0 - t0).as_secs_f64() * 1e3
                );
            }
        }
        tm.prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        for v in &ops::PROF {
            v.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let t1 = Instant::now();
        let (mut vt, mut dt) = (0f64, 0f64);
        while let Some(d) = draft {
            if out.len() >= max_tokens {
                break;
            }
            let p0 = st.pos;
            let d = if std::env::var_os("TALON_MTP_BADDRAFT").is_some() {
                0
            } else {
                d
            };
            st.ckpt_row = Some(0);
            let tv = Instant::now();
            let r = m.forward_ex(&[y, d], &mut st, true);
            vt += tv.elapsed().as_secs_f64();
            st.ckpt_row = None;
            let (lg, hd) = r?;
            let vocab = lg.len() / 2;
            let first = ops::argmax(&lg[..vocab]) as u32;
            tm.drafted += 1;
            if first == d {
                tm.accepted += 1;
                if self.stop.contains(&d) {
                    break;
                }
                out.push(d);
                let second = ops::argmax(&lg[vocab..]) as u32;
                if out.len() >= max_tokens || self.stop.contains(&second) {
                    break;
                }
                out.push(second);
                if out.len() >= max_tokens {
                    break;
                }
                let td = Instant::now();
                draft = Some(m.mtp_draft(&hd, &[d, second], &mut st)?);
                dt += td.elapsed().as_secs_f64();
                y = second;
            } else {
                st.rollback(p0, 0, kvw);
                if self.stop.contains(&first) {
                    break;
                }
                out.push(first);
                if out.len() >= max_tokens {
                    break;
                }
                let td = Instant::now();
                draft = Some(m.mtp_draft(&hd[..hd.len() / 2], &[first], &mut st)?);
                dt += td.elapsed().as_secs_f64();
                y = first;
            }
        }
        tm.predicted_n = out.len();
        tm.predicted_ms = t1.elapsed().as_secs_f64() * 1e3;
        if ops::prof_on() && tm.drafted > 0 {
            let k = tm.drafted as f64;
            eprintln!(
                "mtp step: verify {:.2}ms, draft {:.2}ms",
                vt * 1e3 / k,
                dt * 1e3 / k
            );
        }
        if ops::prof_on() && !out.is_empty() {
            use std::sync::atomic::Ordering;
            let n = out.len() as f64;
            let parts: Vec<String> = ops::PROF_NAMES
                .iter()
                .zip(&ops::PROF)
                .map(|(nm, v)| format!("{nm} {:.2}ms", v.load(Ordering::Relaxed) as f64 / 1e6 / n))
                .collect();
            eprintln!("decode per token: {}", parts.join(", "));
        }
        let text = self
            .tok
            .decode(&out, true)
            .map_err(|e| anyhow!("decode: {e}"))?;
        Ok((text, tm))
    }
}
