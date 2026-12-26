# Model format

Talon runs Qwen3.5 hybrid text models (Gated DeltaNet and full attention). Only the 2B size has been validated. This
repository contains no weights.

A model directory holds:

| File | Content |
|:---|:---|
| `config.json` | Text configuration with `model_type: "qwen3_5_text"` at the top level |
| `tokenizer.json` | Hugging Face tokenizer |
| `*.safetensors` | Weights; all files in the directory are loaded |
| `mtp.safetensors` | Optional: the `mtp.*` tensors, which turn on speculative decoding |

Tensor names start with `model.` (`model.layers.0.mlp.up_proj.weight`, `model.norm.weight`). Checkpoints exported from a
multimodal model often use another prefix and must be renamed.

## Weights

Quantised linear layers use the compressed-tensors `pack-quantized` layout, symmetric with one scale per output channel:

| Tensor | Type | Content |
|:---|:---|:---|
| `<name>.weight_packed` | int32 | Values packed along the input dimension, lowest bits first, stored as value + 2^(bits−1) |
| `<name>.weight_scale` | f32 `[N, 1]` | One scale per output channel |
| `<name>.weight_shape` | int64 `[2]` | `[N, K]`: output and input size |

The recommended mix is W4 for the large linear layers and W8 for `lm_head`. Activations are quantised to int8 per token at
run time, so the checkpoint needs no activation scales.

Linear layers may also be dense BF16. Those stay on the CPU, which is slow and meant for reference runs. Embeddings, norms and
convolutions can be F32, BF16 or F16.

Layers with fewer than 64 outputs, or an input size that is not a multiple of 32, run on the CPU.

## Check a conversion

Compare the CPU path with the NPU path, and both with your reference implementation:

```bash
./talon logits -m /path/to/model 1 2 3 4
```

```bash
./talon logits -m /path/to/model --npu 1 2 3 4
```
