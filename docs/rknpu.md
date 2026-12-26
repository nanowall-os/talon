# RK3588 NPU notes

What Talon relies on when it programs the NPU, and what was measured on the way. Everything here was checked on a NanoPi R6S
(RK3588S) with FriendlyElec Linux 6.1 and `rknpu` driver 0.9.8. Other boards and driver versions may differ.

Public sources: Mesa's [`rocket` driver](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/gallium/drivers/rocket)
(MIT) for the register map and the convolution sequence, and the
[vendor kernel driver](https://github.com/friendlyarm/kernel-rockchip/tree/nanopi6-v6.1.y/drivers/rknpu) for the ioctl
interface.

## Driver interface

The driver is a DRM render node, `/dev/dri/renderD129`. Members of the `render` group can use it without root. Request
numbers are `DRM_IOWR('d', 0x40 + n)`:

| ioctl | n | Size | Purpose |
|:---|---:|---:|:---|
| `ACTION` | 0 | 8 | Query versions and clock, reset the NPU |
| `SUBMIT` | 1 | 104 | Run a chain of tasks |
| `MEM_CREATE` | 2 | 48 | Allocate a buffer |
| `MEM_MAP` | 3 | 16 | Offset for `mmap` |
| `MEM_DESTROY` | 4 | 16 | Free a buffer |
| `MEM_SYNC` | 5 | 32 | Clean or invalidate CPU caches |

The structures are in [`dev.rs`](../src/npu/dev.rs), with compile-time size checks. Driver versions change these layouts, so
Talon runs with version 908 (0.9.8) only.

Things to know:

- Register commands hold 32-bit addresses. Every buffer must sit below 4 GiB in the NPU's address space.
- The task array needs a buffer with `KERNEL_MAPPING`.
- Buffers of about 1 MiB and more need `NON_CONTIGUOUS | IOMMU`.
- Use `CACHEABLE` buffers with explicit syncs for anything the CPU reads. Uncached reads reach only 0.6–0.8 GB/s.
- On a three-core job (`core_mask = 7`) the ranges go into `subcore_task[2..5]`. A single-core job on core `i` uses
  `subcore_task[i]`.
- After a timeout, send `ACT_RESET` before the next job.

## Register commands

A command is a 64-bit little-endian word:

```text
bits 63:48  target block
bits 47:16  value
bits 15:0   register offset
```

Each task is a list of commands followed by a four-word tail. The tail points to the next task's commands, so the hardware
walks through a chain by itself. The body is padded to a length of 2 modulo 4, which makes the driver's length for the first
task agree with the length in the chain.

## Data layouts

`M` is the number of tokens, `K` the input size, `N` the output size.

| Path | Input | Weights | Output |
|:---|:---|:---|:---|
| int8 | `[K/16][M][16]` | `[N/32][K/32][32][32]` | f32 `[N/4][M][4]` |
| int4 | `[K/32][M][32]`, half-bytes | `[N/64][K/32][64][32]`, half-bytes | int16 `[N/8][M][8]` |

In the int4 layouts the even index is in the high half of the byte. Both paths return raw sums, and the CPU applies the scales.
The f32 output of the int8 path is exact while the sum stays below 2^24.

## Hardware limits

| Limit | What happens otherwise |
|:---|:---|
| int8: input width × K ≤ 131072 bytes. Larger M becomes a W × H image | Wrong results |
| int4: tiles of K are multiples of 64 | Wrong rows in some shapes |
| int4: K ≤ 3072 per task when M is tiled | Timeouts or wrong results |
| int4: N ≤ 8128 per task | Later jobs can fail |
| int4: partial sums within int16 | They saturate without an error |
| Bias stage bypassed: the bias reader must be off too | A later int8 job times out |
| Output settings that do not match each other | Timeout, sometimes only in the next job |

Wrong settings hang a core until the timeout. They have not crashed the board so far.

## Speed

- A task costs about 30–35 µs even when it is tiny, and each ioctl adds about 10 µs. Chain as many tasks as possible.
- Generation is limited by reading weights. int4 halves those bytes.
- The memory clock idles low and rises under load. Short tests therefore look slower than real use.

## Try things safely

`talon npu-matmul` and `talon npu-linear` compare one operation with a CPU reference and print `MATCH` or `MISMATCH`:

```bash
./talon npu-linear m=16 k=2048 n=6144 bits=4 wr=7
```

```bash
./talon npu-matmul m=16 k=64 n=64 w=4 acc=fp32 elem=4
```

Run them as a normal user on a board you can restart, and look at `dmesg` after a timeout.
