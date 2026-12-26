# Contributing to Talon

Bug reports, measurements from other boards, documentation and code are all welcome. By taking part you agree to the
[Code of Conduct](CODE_OF_CONDUCT.md).

Report security problems privately, as described in [SECURITY.md](SECURITY.md).

## Ways to help

You need no board for:

- the HTTP server (streaming, sampling), the command line (`--help`, better errors), tests and documentation;
- CPU operators, which build and test on any machine.

With an RK3588 board you can:

- report how Talon runs on a board, kernel or driver version we have not tested;
- check changes to the NPU code;
- help with support for the mainline `rocket` driver.

Open an issue before you start on a new model architecture, a new dependency or a large refactoring. That saves you from work we
cannot merge.

## Set up

Install [Rust](https://rustup.rs) 1.92 or later. On any machine:

```bash
git clone https://github.com/nanowall-os/talon.git
cd talon
tools/check.sh
```

`tools/check.sh` runs what every pull request must pass: licence headers, `rustfmt`, `clippy` without warnings, and the
tests.

The NEON and NPU code only compiles for aarch64 Linux. Test it with [`cross`](https://github.com/cross-rs/cross) and Docker, which runs the tests in an emulator:

```bash
RUSTFLAGS="-C target-cpu=cortex-a76" cross test --release --target aarch64-unknown-linux-gnu
```

The [architecture guide](docs/architecture.md) explains where things are.

## Hardware checks

CI has no NPU. If you change `src/npu/`, the placement of layers or the generation loop, run these on a board and paste the
results into the pull request:

```bash
./talon npu-info
./talon npu-linear m=16 k=2048 n=6144 bits=8
./talon npu-linear m=16 k=2048 n=6144 bits=4
./talon npu-linear m=16 k=2048 n=6144 bits=4 wpos=1 xpos=1
```

Each `npu-linear` run must print `MATCH`. Then compare a real answer with the reference path:

```bash
taskset -c 4-7 ./talon run -m MODEL --npu -n 100 "Explain what a DNS server does."
TALON_EXACT=1 taskset -c 4-7 ./talon run -m MODEL --npu -n 100 "Explain what a DNS server does."
```

Small differences in wording are expected with long prompts, because prompt attention on the NPU is approximate. Broken text is
a bug.

If you have no board, say so in the pull request, and a maintainer will run the checks. Performance changes need before and after numbers from the
[benchmark](benchmarks/README.md).

## Code

- `rustfmt` decides the formatting. `clippy` must be clean, and an `#[allow]` needs a good reason.
- Every `unsafe` block has a `// SAFETY:` comment that says why it is sound. Driver calls stay in `src/npu/dev.rs`.
- NEON code has a scalar version for other machines, and a test that compares the two.
- Input from the network or a model file must produce an error, not a panic.
- Comments explain why. When a value was found by measurement, say so.
- New source files start with `// SPDX-License-Identifier: Apache-2.0`.
- New dependencies must be necessary, maintained and permissively licensed. `cargo deny check` enforces the licences.
- `src/npu/regs.rs` is generated. Change `tools/gen_regs.py` instead.

## Origin of code

Talon is Apache-2.0. Only send work you have the right to submit under that licence. Do not copy or translate code from
GPL, AGPL or source-available projects, or from Rockchip's closed libraries. For hardware facts, name your source: public documentation,
permissively licensed code, or your own measurement.

You may use AI tools. You are responsible for the result: understand it, test it, and check where it came from.

## Commits and sign-off

- One logical change per commit, and every commit builds.
- The subject names the area and says what changes, in the imperative: `npu: bypass the bias stage for int4 tasks`. Aim for 72
  characters.
- The body explains the problem and why this is the right fix.
- Sign off every commit with `git commit -s`. The `Signed-off-by` line certifies the
  [Developer Certificate of Origin](https://developercertificate.org), as in the Linux kernel. There is no other agreement to sign.

To add a missing sign-off to the commits on your branch:

```bash
git rebase --signoff main
```

## Pull requests

1. Fork the repository and branch from `main`.
2. Make the change, with tests and documentation.
3. Add a line under *Unreleased* in [CHANGELOG.md](CHANGELOG.md) if users will notice it.
4. Run `tools/check.sh`.
5. Open the pull request and fill in the template. Drafts are fine for early feedback.

A maintainer from [MAINTAINERS.md](MAINTAINERS.md) reviews it. Add commits during the review rather than rewriting the ones already
reviewed. If you hear nothing for two weeks, a friendly reminder is welcome.

## Licence

Contributions are licensed under the [Apache License 2.0](LICENSE), section 5.
