---
license: mit
base_model: moonshotai/Kimi-K3.1-Pro
draft_model: Inferact/Kimi-K3.1-Pro-DSpark
tags:
- flare
- kimi
- gb10
- sm121
- tp16
- roce
- dgx-spark
library_name: flare
pipeline_tag: text-generation
---

# Kimi-K3.1-Pro — Flare runtime for 16x DGX Spark GB10 (TP16 over RoCE)

> **Updates:** follow [@ciprianveg on X](https://x.com/ciprianveg) to be notified when the next improved core is published.

Kimi-K3.1-Pro prepared as a Flare runtime core (v6 release) for a 16-node NVIDIA DGX Spark
(GB10 / SM121) cluster serving tensor-parallel 16 over the RoCE fabric.

## Performance

~1,050 tok/s prefill; 52 tok/s coding; 33 tok/s prose.

Measured configuration for the coding figure: **adaptive NST6** (`--mtp-draft-tokens 6
--mtp-adaptive-verification`), GPU clocks capped at **2300 MHz** (`nvidia-smi -lgc 0,2300`),
`content-bench code 12000`, thinking excluded (content2000), `--kv-cache-limit 1800000`, warm
server: **51.98 tok/s** (v6 core C1 ABBA mean; paired +3.07% / +1.77% vs v5 core).

**Context & batch size**: max **500,736 tokens per stream**; max batch size / concurrency
**4 concurrent streams**. Set the total KV capacity with `--kv-cache-limit 1800000`
(1,800,000 tokens); this can be increased up to **2,100,000 tokens** depending on free host
memory. The speed tests in this card were run with `--kv-cache-limit 1800000`. Without
`--kv-cache-limit`, the runtime fills whatever memory is free, so the budget — and idle host
RAM — vary from boot to boot.

## Context depth scaling

llama-benchy 0.4.0, latency mode, C=1, `--no-cache` (unique prompts), 1,500-token prose
generations, measured with the v5 core + v5 binary (v6 preserves the prefill-5120/NST6/500736 contract),
`--kv-cache-limit 1800000`, adaptive NST6,
GPU clocks capped at 2300 MHz:

| prompt tokens | TTFT | pp t/s | tg t/s (prose) |
|---:|---:|---:|---:|
| 32,000 | 30.08 s | 1064.1 | 32.61 |
| 40,000 | 38.01 s | 1052.5 | 36.12 |
| 100,000 | 97.33 s | 1027.5 | 33.97 |
| 200,000 | 198.19 s | 1009.1 | 29.48 |

The 200,000-token row is the mean of two runs.

## Recommended platform (versions used for the tested results)

- **NVIDIA driver:** `580.196.07`
- **Linux kernel:** `7.0.0-1028-nvidia`
- **ConnectX-7 firmware:** `28.50.1002` on all four HCAs
- 16x NVIDIA GB10 (DGX Spark / ASUS GX10), Ubuntu 24.04 DGX OS, Secure Boot enabled, dual-rail RoCE

These are the versions used for the measurements in this card and are recommended for reproducing them.

## What changed in v6

- **New production-signed core** (`gb10-tp16-202612271725`, publisher `ciprianv`, production
  key): prefill chunk 5120, NST6 speculative catalog (widths 1..7, 86 graphs/rank), max context
  **500,736 tokens per stream**. Activates the dual-TC fused route projection on the K3.1
  remote decode path (canonical source-patch `_dual_tc.py` kernel; fixes the previous import
  fallback to separate projections). C1 ABBA vs v5 core: **code content2000 50.75→51.98
  (+2.41%; paired +3.07%/+1.77%)**, **prose content2000 23.82→24.11 (+1.20%; paired
  +0.13%/+2.26%)**, overall flat.
- **Updated serving binary:** Flare v0.7.11 lineage with GB10 TP16 RoCE compatibility,
  width-3 sliding RoCE proxy, the P1 scheduler speculative SingleSample cost fix, and the B1
  alpha125 adaptive throughput policy (batch-1 alpha 1.25, wider batches alpha 1.0);
  sha256 `18ce3dd533e048dc244fb8b9bb44054145c870edfae445b4ba5992a35a1dc51c`,
  md5 `495ffea43bfebedf56820556e10cc1e2`.
- **KV pool sizing:** launch commands use `--kv-cache-limit 1800000` (increasable to 2,100,000
  tokens with free host memory).
- **Tested platform:** driver `580.196.07`, kernel `7.0.0-1028-nvidia`, ConnectX-7 firmware
  `28.50.1002` on 4 HCAs.

## Runtime binary

Download `flare-linux-aarch64` (v6) from this repository and install it as `flare` on
**every one of the 16 nodes** (`chmod +x flare-linux-aarch64 && sudo cp flare-linux-aarch64 /usr/local/bin/flare`).
DGX Spark / GB10 is aarch64. The legacy `flare-linux-x86_64` filename is kept in sync for
compatibility. The binary carries the GB10 TP16 transport customizations this core requires —
upstream flare binaries fail trust verification or transport connection against this core.

The exact serving source this binary was built from:
`github.com/ciprianveg/gb10-hyperflare` branch `k31-gb10-tp16` (tag `v6`).

To build or use the v6 binary from git:

```sh
git clone --branch k31-gb10-tp16 https://github.com/ciprianveg/gb10-hyperflare.git
cd gb10-hyperflare
git checkout v6
cargo build --locked --release -j1 --manifest-path flare-cli/Cargo.toml --features roce --bin flare
# install target/release/flare as /usr/local/bin/flare on all 16 nodes
```

## Download

```sh
flare download ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16
```

Run this on ONE node (or all — the package is cached under `~/.cache/flare` and
shared via NFS if your cluster mounts a common models directory).

## Run — 16-node launch

Multi-host serving needs one head command and one peer command per node. On the
HEAD node (the one others connect to), pick a rendezvous port (e.g. 29911):

```sh
flare run ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16 \
  --rank 0 --rendezvous HEAD_IP:29911 --host 0.0.0.0 --port 8000 --gpus 0 --memory-limit=-2G \
  --kv-cache-limit 1800000 --mtp-draft-tokens 6 --mtp-adaptive-verification
```

On each of the 15 PEER nodes (HEAD_IP = the head node's IP):

```sh
flare run ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16 \
  --rank N --rendezvous HEAD_IP:29911 --gpus 0 --memory-limit=-2G \
  --kv-cache-limit 1800000 --mtp-draft-tokens 6 --mtp-adaptive-verification
```

with `--rank` 1..15, one rank per node. Rank 0 serves the OpenAI-compatible API
on `:8000`.

### Publisher acceptance (first load)

This core is signed with the production key. The signer is `ciprianv`; its public
profile ships as `publisher.json` at this repository's root, and flare displays the
key fingerprint for review on first load. Accept it once on each node.

## Run — optional fixed-NST3 speculation

For a fixed-depth policy, replace the two adaptive flags above with
`--mtp-draft-tokens 3 --no-mtp-adaptive-verification --no-history-drafts` on
every node. Adaptive NST6 is the measured default.

## RoCE rails and single-rail clusters

The runtime discovers each host's RoCE fabric at serve time, but captured collective kernels
are specialized with the preparation-time `hca_count`. The published v6 core was exported on a
**dual-rail** fabric (`hca_count=2`) and requires two configured HCAs per host (same
dual-rail contract as v5).

### Single-rail clusters

There are two cases:

- **Two HCAs on the single rail (supported without re-export).** If each host exposes two
  HCAs/PCIe functions on the same physical rail (on a Spark, the two PCIe functions of one
  physical QSFP port), keep `hca_count=2` and select both in that host's
  `~/.config/flare/config.toml`:
  ```toml
  [roce]
  devices = ["rocep1s0f0", "roceP2p1s0f0"]   # both functions on the same physical rail
  ```
  We tested this on 16 nodes with the published v5 core/binary (same dual-rail contract as v6): startup reported
  `2 rails per peer: rocep1s0f0,roceP2p1s0f0`, completion checks passed, and a 40k-token
  warm single-stream run measured **pp 716.8 t/s, tg 29.33 t/s, TTFR 55.81 s** (both logical rails
  share the one physical rail's bandwidth; dual-rail reference is ~1,000 t/s pp).
- **One HCA per host (requires a one-rail-exported core).** Selecting a single device makes
  startup report `1 rails per peer`, but the first collective fails against the dual-rail
  kernels (tested 2026-12-23: `rank 15 timed out waiting for rank 0, HCA 0, at sequence 1;
  the transport is poisoned`). Export and sign a new core on a one-rail topology
  (`hca_count=1`; in our stack, expose one HCA during preparation and confirm export logs
  report `rails=1`), then serve it with `[roce] devices = ["<one-HCA>"]` on every rank. The
  same v5 binary serves both rail counts.

`B12X_ROCE_MAX_RAILS` is not used by the v6 runtime; use `[roce] devices` in each host's
config. Device names are per-host; every rank must make the same rail-count choice. Changing
device names within the same rail count only needs a restart; changing rail count requires
re-exporting the core.

## Optional: local rank staging (faster restarts)

Each node may stage **only its own** rank share (87 GiB) on local NVMe and bind
it over the NFS path, then serve with `--prestaged`:

```sh
# on each node, with the core already downloaded to /models:
cp -a /models/flare-cores/models/Kimi-K3.1-Pro/<core>/weights/tp16/rank-N  /var/lib/flare-stage/rank-N
```

```sh
flare run ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16 \
  --rank N --rendezvous HEAD_IP:29911 --gpus 0 --memory-limit=-2G \
  --prestaged --kv-cache-limit 1800000 --mtp-draft-tokens 6 --mtp-adaptive-verification
```

## Credits

- **Model**: [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (base model) and [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (the DSpark draft/preview checkpoint the speculative preparation builds on).
- **Upstream runtime**: [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (the hyperflare git — the Flare runtime this preparation was built with; our fork carries serving customizations on top).
- **LIL**: local-inference-lab (the recipes/flashinfer ecosystem the preparation pipeline draws from).
