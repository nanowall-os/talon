// SPDX-License-Identifier: Apache-2.0
//! Safetensors loading (memory-mapped) and Linear weight formats.
//!
//! Supported inputs:
//! * plain BF16/F16/F32 checkpoints (e.g. a Hugging Face model directory): Linear weights stay in the mmap
//!   as BF16 and are used directly (reference path);
//! * compressed-tensors `pack-quantized` W4/W8 checkpoints: `<name>.weight_packed` (int32, packed along K,
//!   value + 2^(bits-1), lowest bits first), `<name>.weight_scale` (f32 [N,1]), `<name>.weight_shape` (i64 [2]).
//!   Both widths are unpacked to i8 [N,K] with one f32 scale per output channel.

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone)]
pub struct RawTensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    map: Arc<Mmap>,
    start: usize,
    end: usize,
}

impl RawTensor {
    pub fn bytes(&self) -> &[u8] {
        &self.map[self.start..self.end]
    }

    /// Converts any float tensor to f32.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let b = self.bytes();
        Ok(match self.dtype {
            Dtype::F32 => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Dtype::BF16 => b
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            Dtype::F16 => b
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            other => bail!("tensor dtype {other:?} is not a float type"),
        })
    }

    fn to_i64(&self) -> Result<Vec<i64>> {
        if self.dtype != Dtype::I64 {
            bail!("expected I64, got {:?}", self.dtype);
        }
        Ok(self
            .bytes()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }
}

/// A Linear layer's weight, [N out, K in].
pub enum Linear {
    /// BF16 straight from the mmap (reference / unquantized checkpoints).
    Bf16 { w: RawTensor, n: usize, k: usize },
    /// Symmetric per-output-channel integer weights (W4 or W8 both held as i8) with f32 scales.
    Q8 {
        w: Vec<i8>,
        scale: Vec<f32>,
        n: usize,
        k: usize,
        bits: u32,
    },
    /// Weights resident on the RK3588 NPU (CPU copy dropped).
    #[cfg(target_os = "linux")]
    Npu {
        lin: crate::npu::linear4::AnyLinear,
        n: usize,
        k: usize,
    },
}

impl Linear {
    pub fn n(&self) -> usize {
        match self {
            Linear::Bf16 { n, .. } | Linear::Q8 { n, .. } => *n,
            #[cfg(target_os = "linux")]
            Linear::Npu { n, .. } => *n,
        }
    }
    pub fn k(&self) -> usize {
        match self {
            Linear::Bf16 { k, .. } | Linear::Q8 { k, .. } => *k,
            #[cfg(target_os = "linux")]
            Linear::Npu { k, .. } => *k,
        }
    }
}

pub struct Weights {
    tensors: HashMap<String, RawTensor>,
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no .safetensors files in {}", dir.display());
        }
        let mut tensors = HashMap::new();
        for path in files {
            let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
            // SAFETY: the model file is read-only for the lifetime of the process; Talon never writes it.
            let map = Arc::new(unsafe { Mmap::map(&file)? });
            let (header_len, meta) =
                SafeTensors::read_metadata(&map[..]).context("safetensors header")?;
            let base = 8 + header_len;
            for (name, info) in meta.tensors() {
                let (s, e) = info.data_offsets;
                tensors.insert(
                    name.to_string(),
                    RawTensor {
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        map: map.clone(),
                        start: base + s,
                        end: base + e,
                    },
                );
            }
        }
        Ok(Weights { tensors })
    }

    pub fn get(&self, name: &str) -> Result<&RawTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.get(name)?
            .to_f32()
            .with_context(|| format!("tensor {name}"))
    }

    /// Loads the Linear `prefix` (e.g. `model.layers.0.mlp.up_proj`) in whichever format the checkpoint has.
    pub fn linear(&self, prefix: &str) -> Result<Linear> {
        self.linear_rows(prefix, usize::MAX)
    }

    /// Like `linear` but decodes only the first `max_rows` output rows of a packed checkpoint.
    pub fn linear_rows(&self, prefix: &str, max_rows: usize) -> Result<Linear> {
        let packed = format!("{prefix}.weight_packed");
        if self.has(&packed) {
            let shape = self.get(&format!("{prefix}.weight_shape"))?.to_i64()?;
            if shape.len() != 2 {
                bail!("{prefix}.weight_shape must have 2 entries");
            }
            let (n, k) = (shape[0] as usize, shape[1] as usize);
            let words = self.get(&packed)?;
            let cols = words.shape.get(1).copied().unwrap_or(0);
            let bits = if cols * 8 >= k && cols * 8 < k + 8 {
                4
            } else if cols * 4 >= k && cols * 4 < k + 4 {
                8
            } else {
                bail!(
                    "{prefix}: cannot infer bit width from packed shape {:?} for K={k}",
                    words.shape
                )
            };
            if words.dtype != Dtype::I32 {
                bail!(
                    "{prefix}: packed weights must be I32, got {:?}",
                    words.dtype
                );
            }
            let wb = words.bytes();
            if wb.len() < n * cols * 4 {
                bail!("{prefix}: packed tensor too short");
            }
            let per = 32 / bits;
            let mask = (1u32 << bits) - 1;
            let offset = 1i32 << (bits - 1);
            let mut scale = self.f32(&format!("{prefix}.weight_scale"))?;
            if scale.len() != n {
                bail!("{prefix}: {} scales for {n} rows", scale.len());
            }
            let n = n.min(max_rows);
            scale.truncate(n);
            let mut w = vec![0i8; n * k];
            w.par_chunks_mut(k).enumerate().for_each(|(row, wr)| {
                for (c, o) in wr.iter_mut().enumerate() {
                    let i = (row * cols + c / per as usize) * 4;
                    let word = u32::from_le_bytes([wb[i], wb[i + 1], wb[i + 2], wb[i + 3]]);
                    *o = (((word >> (bits * (c as u32 % per))) & mask) as i32 - offset) as i8;
                }
            });
            return Ok(Linear::Q8 {
                w,
                scale,
                n,
                k,
                bits,
            });
        }
        let t = self.get(&format!("{prefix}.weight"))?.clone();
        if t.shape.len() != 2 {
            bail!("{prefix}.weight is not 2-D");
        }
        let (n, k) = (t.shape[0], t.shape[1]);
        if t.dtype != Dtype::BF16 {
            bail!(
                "{prefix}.weight: only BF16 dense weights are supported, got {:?}",
                t.dtype
            );
        }
        Ok(Linear::Bf16 { w: t, n, k })
    }
}
