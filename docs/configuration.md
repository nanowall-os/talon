# Configuration

## Commands

| Command | Description |
|:---|:---|
| `talon run -m MODEL_DIR [--npu] [-n 128] [--system TEXT] PROMPT` | Answer one prompt and print timings |
| `talon serve -m MODEL_DIR [--npu] [--port 18099] [--name NAME]` | [HTTP server](api.md) on `127.0.0.1` |
| `talon logits -m MODEL_DIR [--npu] IDS...` | Top 10 next-token logits for raw token ids |
| `talon step -m MODEL_DIR [--npu] [-n 128] PROMPT` | Cost of one decode step for 1 to 4 positions |
| `talon npu-info` | NPU and driver information |
| `talon npu-membench` | Bandwidth of NPU buffers |
| `talon npu-matmul [KEY=VALUE...]` | One NPU matrix multiplication against a CPU reference |
| `talon npu-linear [KEY=VALUE...]` | One NPU linear layer against a CPU reference |
| `talon --version` | Version and commit |

Without `--npu` the model runs on the CPU only, which also works on other machines. `--model` is the long form of `-m`.
The `npu-*` commands exist on Linux only.

`--name` sets the model name in API answers. Its default is `kestrel-zero`.

## Environment variables

### Runtime

| Variable | Default | Description |
|:---|:---|:---|
| `TALON_NPU_CORES` | `3` | NPU cores to use |
| `TALON_NPU_ATTN` | `1` | `0` keeps prompt attention in f32 on the CPU |
| `TALON_HEAD_CPU` | `0.22` | Share of the `lm_head` rows computed on the CPU, `0` for none |
| `TALON_MTP` | `1` | `0` turns speculative decoding off |
| `TALON_MTP_BITS` | `8` | Precision of the MTP layer: `4`, `8` or `16` (as loaded) |
| `TALON_MTP_HEAD_BITS` | `4` | Precision of the draft head: `4`, `8` or `16` (as loaded) |
| `TALON_MTP_VOCAB` | `32768` | Vocabulary rows in the draft head |
| `TALON_MTP_CTX` | `0` | Prompt positions the MTP layer sees, `0` for all |

`RAYON_NUM_THREADS` sets the number of CPU threads. By default Talon uses every core it is allowed to run on, so pin it
to the Cortex-A76 cores with `taskset -c 4-7`.

### Switches

These are on when the variable is set to **any** value, `0` included. Unset them to turn them off.

| Variable | Description |
|:---|:---|
| `TALON_EXACT` | Turn off the approximate fast paths and speculative decoding, for reference runs |
| `TALON_DISABLE_SELECTOR` | Always use the full template for [function calls](api.md#function-calls) |
| `TALON_NPU_INT8` | Keep W4 layers on the int8 path |
| `TALON_SAFE_TILES` | Always use tiles that cannot saturate int16 |
| `TALON_NO_FUSE`, `TALON_NO_GLU`, `TALON_NO_PIPE`, `TALON_NO_NT` | Turn off a single optimisation, to compare |
| `TALON_PROF`, `TALON_PROF_SECTIONS`, `TALON_PROF_LAYERS`, `TALON_PROF_ATTN` | Print timings to stderr |

`TALON_DN_CHUNK=1` selects an experimental chunked DeltaNet path for prompts.

Variables that appear only in the source are debugging aids and can change without notice.
