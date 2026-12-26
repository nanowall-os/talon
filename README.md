<div align="center">

<h1><img src="docs/assets/talon-header.jpg" alt="nanoWall Talon: the inference engine for AI accelerators" width="100%"></h1>

**A fast LLM inference engine for AI accelerators, written in Rust.**

[![CI](https://github.com/nanowall-os/talon/actions/workflows/ci.yml/badge.svg)](https://github.com/nanowall-os/talon/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/nanowall-os/talon?sort=semver)](https://github.com/nanowall-os/talon/releases/latest)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.92%2B-orange.svg)](https://www.rust-lang.org)

[Performance](#performance) •
[Supported hardware](#supported-hardware) •
[Quick start](#quick-start) •
[Documentation](docs/README.md) •
[Limitations](#limitations) •
[Contributing](CONTRIBUTING.md)

</div>

---

Talon runs large language models on the AI accelerators found in small, low-power computers. It splits the work between the
accelerator and the fast CPU cores, and programs the accelerator directly instead of going through a closed vendor library.

The first supported accelerator is the NPU in the Rockchip RK3588 and RK3588S. Talon is not meant to stay limited to one chip
family: see [supported hardware](#supported-hardware).

It was developed for [nanoWall](https://nanowall.org), a network security appliance, where it serves **nanoWall Kestrel**, a
2B on-device model that explains intrusion-detection alerts as structured JSON.

- **No closed runtime.** Talon builds the NPU command streams in Rust and submits them to the kernel's `rknpu` driver. It does
  not use `librknnrt` or `librkllmrt`.
- **4-bit weights, 8-bit activations.** W4A8 on the RK3588, hardware that has no native int4 × int8 mode.
- **Speculative decoding.** Uses the model's multi-token-prediction (MTP) layer. The model checks every draft, so the draft layer
  affects speed and not the text.
- **One binary.** Command line and HTTP server with an OpenAI-compatible subset, including function calls.

## Performance

NanoPi R6S (RK3588S, 8 GB), nanoWall Kestrel (2B), 45 alert-analysis requests with ~1,230 tokens in and ~180 out:

| Engine | Backend | Weights | Prompt (tok/s) | Generation (tok/s) | Time per request |
|:---|:---|:---|---:|---:|---:|
| **Talon** | NPU + CPU | W4A8 + MTP | **361** | **25.7** | **10.4 s** |
| [open_rknpu2_lm_infer](https://github.com/happyme531/open_rknpu2_lm_infer) v0.14.0 | NPU + CPU | W4A8 | ~265 | 13.9 | 16.6 s |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | CPU (4× A76) | Q4_0 | 66 | 19.0 | 24.2 s |
| [Rockchip RKLLM](https://github.com/airockchip/rknn-llm) 1.3.1 | NPU (3 cores) | W8A8 | 127 | 11.4 | 25.7 s |

Only Talon used speculative decoding, and it was measured with newer weights of the same architecture. With the same weights
as the others it took 11.3 s. [Benchmarks](benchmarks/README.md) has the method, the accuracy, all caveats, and a script for
your own board.

## Supported hardware

| Accelerator | Chips | Driver | Status |
|:---|:---|:---|:---|
| Rockchip NPU | RK3588, RK3588S | Vendor `rknpu` 0.9.8 | Supported, tested on a NanoPi R6S |

Other accelerators are not supported yet. If you want to work on one, open a
[feature request](https://github.com/nanowall-os/talon/issues/new?template=feature.yml) first, so the design can be agreed
before you write code. [Architecture](docs/architecture.md) shows which parts are specific to the RK3588 today.

## Quick start

### Requirements

| | |
|:---|:---|
| SoC | RK3588 or RK3588S |
| Driver | Vendor `rknpu` 0.9.8, found in Rockchip-based kernels such as FriendlyElec 6.1. The mainline `rocket` driver is not supported yet |
| Permissions | Your user is in the `render` group, for `/dev/dri/renderD129` |
| Memory | About 2 GB for a 2B W4A8 model |
| Model | A Qwen3.5 hybrid text model in the [supported format](docs/model-format.md). This repository contains no weights |

### Install

Download a binary for Debian 12, Ubuntu 22.04 or newer from the
[releases page](https://github.com/nanowall-os/talon/releases):

```bash
VERSION=0.1.0
NAME=talon-$VERSION-aarch64-unknown-linux-gnu
curl -fLO "https://github.com/nanowall-os/talon/releases/download/v$VERSION/$NAME.tar.gz"
curl -fLO "https://github.com/nanowall-os/talon/releases/download/v$VERSION/$NAME.tar.gz.sha256"
sha256sum -c "$NAME.tar.gz.sha256" && tar xzf "$NAME.tar.gz" && cd "$NAME"
./talon npu-info
```

Or build it with Rust 1.92 or later. On the board itself:

```bash
RUSTFLAGS="-C target-cpu=cortex-a76" cargo build --release --locked
```

From another computer, with [`cross`](https://github.com/cross-rs/cross) and Docker:

```bash
RUSTFLAGS="-C target-cpu=cortex-a76" cross build --release --locked --target aarch64-unknown-linux-gnu
```

### Run

Pin Talon to the Cortex-A76 cores, which are CPUs 4–7:

```bash
taskset -c 4-7 ./talon run --model /path/to/model --npu -n 200 "Explain what a DNS server does."
```

### Serve

```bash
taskset -c 4-7 ./talon serve --model /path/to/model --npu --port 8081 --name my-model
```

```bash
curl http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

The server listens on `127.0.0.1` only and has no authentication. See the [HTTP API](docs/api.md) and the
[security policy](SECURITY.md#deployment).

## Limitations

- Qwen3.5 hybrid text models only, validated at 2B.
- Greedy decoding only: no sampling and no streaming yet. One request at a time.
- Prompt attention on the NPU is int8, so text can differ slightly from the f32 path. `TALON_NPU_ATTN=0` selects f32.
- Tested on one board (NanoPi R6S) with one driver version. [Reports from other
  boards](https://github.com/nanowall-os/talon/issues/new?template=benchmark.yml) are very welcome.

## Documentation

- [Configuration](docs/configuration.md): commands, environment variables, diagnostics
- [HTTP API](docs/api.md): endpoints and function calls
- [Model format](docs/model-format.md)
- [Architecture](docs/architecture.md) and [RK3588 NPU notes](docs/rknpu.md)
- [Changelog](CHANGELOG.md)

## Contributing

Bug reports, board reports and pull requests are welcome, and many tasks need no board. Start with
[CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities [privately](SECURITY.md).

## License

[Apache License 2.0](LICENSE). Copyright 2026 nanoWall. See [NOTICE](NOTICE) and
[third-party notices](THIRD_PARTY_NOTICES.md).

## Acknowledgements

- [Mesa `rocket`](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/gallium/drivers/rocket) (MIT), for its public
  description of the RK3588 NPU registers.
- [open_rknpu2_lm_infer](https://github.com/happyme531/open_rknpu2_lm_infer), for showing that a fast LLM engine without the
  closed Rockchip runtime is possible.
- The Qwen team, for the Qwen3.5 architecture and its multi-token-prediction layer.

<sub>Rockchip and RK3588 are trademarks of Rockchip Electronics Co., Ltd. NanoPi is a trademark of FriendlyElec. Talon is an
independent project and is not affiliated with or endorsed by either company.</sub>
