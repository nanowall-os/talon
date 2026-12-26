# Benchmarks

## Results

NanoPi R6S (RK3588S), nanoWall Kestrel (2B), 45 security-alert analysis requests, greedy decoding.

| Engine | Backend | Weights | Prompt (tok/s) | Generation (tok/s) | Time per request | Correct | Valid JSON |
|:---|:---|:---|---:|---:|---:|---:|---:|
| **Talon** | NPU + CPU | W4A8 + MTP | **361** | **25.7** | **10.4 s** | 44 / 45 | 45 / 45 |
| [open_rknpu2_lm_infer](https://github.com/happyme531/open_rknpu2_lm_infer) v0.14.0 | NPU + CPU | W4A8 | ~265 | 13.9 | 16.6 s | 44 / 45 | 45 / 45 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | CPU (4× A76) | Q4_0 | 66 | 19.0 | 24.2 s | 44 / 45 | 45 / 45 |
| [Rockchip RKLLM](https://github.com/airockchip/rknn-llm) 1.3.1 | NPU (3 cores) | W8A8 | 127 | 11.4 | 25.7 s | 42 / 45 | 45 / 45 |

All values are means over the requests. Time to first token on Talon is 3.4 s.

### How they were measured

| | |
|:---|:---|
| **Board** | FriendlyElec NanoPi R6S: RK3588S, 4× Cortex-A76 at 2.3 GHz, 4× Cortex-A55, 8 GB LPDDR4X |
| **Software** | FriendlyElec Linux 6.1, `rknpu` driver 0.9.8 |
| **Workload** | 45 requests, mean prompt ~1,230 tokens, mean response ~180 tokens |
| **Correct** | The verdict matches a human analyst |
| **Valid JSON** | The response parses against the output schema |
| **Dates** | Talon: 2026-12-19. Other engines: 2026-12-16 and 2026-12-17 |

### What to keep in mind

The runs are not like for like in every respect:

- **Weights.** Talon was measured with newer Kestrel weights than the other engines. The architecture is the same and the
  answers have a similar length. With the same weights as the other engines, Talon took 11.3 s per request (336 tok/s
  prompt, 23.3 tok/s generation).
- **Speculative decoding.** Talon used its MTP layer. The other engines ran without speculative decoding, although
  open_rknpu2_lm_infer supports it.
- **Prompt cache.** Talon and RKLLM processed the full prompt every time. llama.cpp and open_rknpu2_lm_infer reused the
  shared ~270-token system prompt, which is their servers' default. Their times include that saving.
- **Background load.** The appliance's network-monitoring services kept running in every measurement. llama.cpp ran at a
  low scheduling priority next to them.
- **RKLLM.** The time leaves out one request in which our test harness stalled; with it the mean is 32.8 s. The model was
  calibrated with 16 samples, because the full calibration set did not fit in GPU memory. That can affect accuracy.
- **Data.** The 45 requests and the Kestrel weights are not part of this repository, so this table cannot be reproduced
  from it. Use the script below for numbers you can compare.

## Optimisation history

Same board and workload:

| Change | Time per request | Generation (tok/s) | Prompt (tok/s) |
|:---|---:|---:|---:|
| int8 linear layers on the NPU¹ | 30.2 s | 9.8 | 106 |
| int4 weights on the NPU (W4A8) | 22.7 s | 13.7 | 130 |
| Chained NPU programs, fused gated MLP, parallel reduction | 16.9 s | 15.2 | 242 |
| Tile tuning, decode attention, CPU/NPU overlap | 14.9 s | 16.4 | 309 |
| Speculative decoding with the MTP layer | 13.3 s | 21.5 | 255 |
| MTP layer distilled onto the target model | 12.5 s | 23.4 | 262 |
| Plan caching, NEON reduction, SDOT dot products | 12.2 s | 23.2 | 285 |
| Prompt attention on the NPU (int8 QKᵀ and PV) | 11.3 s | 23.3 | 336 |
| New Kestrel weights with a retrained MTP layer, faster decode | **10.4 s** | **25.7** | **361** |

<sub>¹ 41 of the 45 requests; the run ended early.</sub>

## Run it yourself

[bench.py](bench.py) sends the prompts in [prompts.jsonl](prompts.jsonl) to a running server and prints a Markdown table.
It needs Python 3 and nothing else.

```bash
taskset -c 4-7 ./talon serve --model /path/to/model --npu --port 8081
```

```bash
python3 benchmarks/bench.py --url http://127.0.0.1:8081 --repeat 3 --csv results.csv
```

For numbers that can be compared:

1. Stop other heavy processes, and check with `top` that cores 4–7 are idle.
2. Watch the temperature. A board without a heatsink throttles within minutes.
3. Note the CPU and memory frequency governors. The memory clock has a large effect on generation speed.
4. Run one engine at a time. Two loaded models can exhaust the memory of an 8 GB board.
5. Compare two builds in the same session, and alternate them.

## Share a result

Open a [benchmark report](https://github.com/nanowall-os/talon/issues/new?template=benchmark.yml), for other boards in
particular. A pull request that claims a speed-up needs before and after numbers from the same board and model.
