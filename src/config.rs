// SPDX-License-Identifier: Apache-2.0
//! Model configuration (Qwen3.5 text, `model_type = qwen3_5_text`).

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    pub rope_theta: f64,
    #[serde(default = "one")]
    pub partial_rotary_factor: f64,
}

fn one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    #[allow(dead_code)] // required in config.json, not used by the engine
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub layer_types: Vec<String>,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub rms_norm_eps: f32,
    #[allow(dead_code)]
    pub vocab_size: usize,
    pub rope_parameters: RopeParams,
    #[allow(dead_code)]
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json")).context("read config.json")?;
        let cfg: Config = serde_json::from_str(&text).context("parse config.json")?;
        if cfg.model_type != "qwen3_5_text" {
            bail!(
                "unsupported model_type {} (Talon v0 runs qwen3_5_text only)",
                cfg.model_type
            );
        }
        if cfg.layer_types.len() != cfg.num_hidden_layers {
            bail!("layer_types length does not match num_hidden_layers");
        }
        Ok(cfg)
    }

    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_types[layer] == "full_attention"
    }

    /// Rotary dimensions per attention head (Qwen3.5: 25 % of head_dim).
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.rope_parameters.partial_rotary_factor) as usize
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|v| vec![v as u32]).unwrap_or_default()
            }
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as u32))
                .collect(),
            _ => vec![],
        }
    }
}
