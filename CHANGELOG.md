# Changelog

Notable changes to Talon. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org).

## [Unreleased]

## [0.1.0] - 2026-12-26

First public version.

### Added

- Inference for Qwen3.5 hybrid text models on the RK3588 NPU and Cortex-A76 cores, without closed Rockchip libraries.
- W4A8 and W8A8 linear layers, and int8 prompt attention on the NPU.
- Speculative decoding with the model's multi-token-prediction layer.
- HTTP server with an OpenAI-compatible subset, including function calls.
- NPU diagnostics: `npu-info`, `npu-membench`, `npu-matmul`, `npu-linear`.

[Unreleased]: https://github.com/nanowall-os/talon/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/nanowall-os/talon/releases/tag/v0.1.0
