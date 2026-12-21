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


Kimi-K3.1-Pro prepared as a Flare runtime core for a 16-node NVIDIA DGX Spark
(GB10 / SM121) cluster serving tensor-parallel 16 over the RoCE fabric.

## Performance

~890 tok/s prefill; 51 tok/s coding; 30 tok/s prose.

Measured configuration for the coding figure: **adaptive NST6** (`--mtp-draft-tokens 6
--mtp-adaptive-verification`), GPU clocks capped at **2300 MHz** (`nvidia-smi -lgc 0,2300`),
`content-bench code 12000`, thinking excluded (content2000), warm server: **51.26 tok/s**.
At the same cap the previous adaptive NST7 default measured 48.40 tok/s — same acceptance per
round (3.98 vs 4.05 tokens/round) but 1,183 vs 1,353 rounds for the same content, i.e. the 7th
draft slot cost more than it accepted. Prefill and prose figures are in the v4 depth table below.

**Context**: **4 concurrent streams x 524,288 tokens** (~2.1M aggregate KV capacity); a single
stream may use the full 524,288. Size KV deterministically with `--kv-cache-limit concurrency` (4 × 524,288 = 2,097,152 tokens, 2048 pages); without it the runtime fills whatever memory is free, so the budget — and idle host RAM — vary from boot to boot. (v2 advertised 1,048,576 tokens per request at one stream's
expense — see "What changed in v3".)

**Reproduce**: `scripts/bench-coding-low.sh` in the git mirror (content2000, `reasoning_effort=low`,
12000 max tokens, Snake-coding prompt) with `--kv-cache-limit concurrency --mtp-draft-tokens 6 --mtp-adaptive-verification` and
GPU clocks capped at 2300 MHz. Discard the first run of a boot; run-to-run spread is about ±5%.

**Long-context verification**: needle-in-a-haystack retrieval passed with a 386K-token
prompt at 50% and 90% needle depth (unique passcode, greedy decoding, single request).

## Context depth scaling

llama-benchy 0.4.0, latency mode, C=1, `--no-cache` (unique prompts), 1,500-token prose generations, measured with the v4 binary:

| prompt tokens | TTFT | pp t/s | tg t/s (prose) |
|---:|---:|---:|---:|
| 16,000 | 17.99 s | 889.6 | 34.53 |
| 32,000 | 36.46 s | 877.7 | 31.68 |
| 64,000 | 76.61 s | 835.4 | 30.76 |
| 100,000 | 120.00 s | 833.4 | 32.24 |
| 200,000 | 249.61 s | 801.3 | 29.19 |

**Prefill at 200k: +17.9 % vs v3.**

## Concurrency at four streams

All rows: adaptive **NST6** (the default above), GPU clocks capped at 2300 MHz.

**Prose decode** - llama-benchy 0.4.0, latency mode, four concurrent streams, 1,500-token
generations, `pp=0` (decode-only, first-token latency 2.26 s):

| C | aggregate tg t/s | peak | per stream |
|---:|---:|---:|---:|
| 4 | **~59-60** | **77.0** | ~15 |

**Coding content** - content2000 (thinking excluded, first 2,000 content tokens per stream),
four concurrent streams:

| C | aggregate content2000 | per stream |
|---:|---:|---:|
| 4 | **~83 t/s** | ~20-21 |

At four streams the box delivers about 2x a single stream's prose rate and about 1.7x its coding
rate, while each stream sees roughly half (prose) to 40 % (coding) of solo speed.

## What changed in v4 (binary-only)

v4 keeps the v3 core unchanged and updates only the serving binary. Against v3, the host-proxy transport adds three prefill scheduling wins at 200k context:

1. **Bounded two-wave peer-wave admission** — **+12.5 % prefill at 200k**
2. **Sliding two-wave admission** — **+3.3 % prefill at 200k**
3. **Width-3 bounded sliding waves** — **+2.2 % prefill at 200k**

No generation-speed claim. No core re-download is needed: install the updated `flare-linux-aarch64` on all 16 nodes and restart; existing v3 launch commands are unchanged.

## What changed in v3

Serving-engine and core changes relative to the v2 core (fixed NST3):

1. **Packed prefill.** Compatible requests' prefill is packed into one execution; the core ships
   packed-prefill graphs. This is what makes 524,288-token requests practical at four streams.
2. **Prefill pipeline.** Compatible non-terminal prefill chunks pipeline across two execution
   frames (on by default), improving TTFT under continuous load.
3. **Acceptance calibration.** Global per-depth calibration (realized/predicted factor, clamp 4x,
   weight cap 64), per-request calibration with a 128-token half-life shrunk to the global prior,
   cross-lane order-statistic surplus estimation, and a curve cache. Verify width adapts to the
   measured acceptance instead of a fixed geometric prior.
4. **History drafts removed** (v2's `--history-drafts` policy is gone); one fewer draft source.
5. **Graph catalog 84 vs 74** captured shapes (packed prefill plus the adaptive set).

Measured against v2 with the same client, interleaved, per request:

| dimension | v3 | v2 | delta |
|---|---:|---:|---:|
| prefill 8k (us/token, GPU) | 1430 | 1544 | -7.4% |
| prefill 16k (us/token, GPU) | 1343 | 1452 | -7.4% |
| decode, generic continuation 8k | 33.75 t/s | 31.45 t/s | +7.3% |
| decode, code content (content2000) | 51 tok/s | 37.2 t/s | +38% |

**Context trade, stated explicitly:** v2 advertised **1,048,576** tokens for a single request;
v3 advertises **524,288** per request while serving **4 concurrent streams** (~2.1M aggregate).
v3 is faster per token but halves single-stream context versus v2.

## Runtime binary

Download `flare-linux-aarch64` (v4) from this repository and install it as `flare` on
**every one of the 16 nodes** (`chmod +x flare-linux-aarch64 && sudo cp flare-linux-aarch64 /usr/local/bin/flare`).
DGX Spark / GB10 is aarch64. It carries the GB10 TP16 transport customizations
this core requires — upstream flare binaries fail trust verification or
transport connection against this core. The exact serving source this binary was
built from: `github.com/ciprianveg/gb10-hyperflare` branch `k31-gb10-tp16`
(tag `v4`; v4 is a binary-only update over the v3 core).

To build or use the new v4 binary from git:

```sh
git clone --branch k31-gb10-tp16 https://github.com/ciprianveg/gb10-hyperflare.git
cd gb10-hyperflare
git checkout v4
cargo build --locked --release -j1 --manifest-path flare-cli/Cargo.toml --features roce --bin flare
# install target/release/flare as /usr/local/bin/flare on all 16 nodes
```

## RoCE rail requirement

The published core in this repository was exported on a **dual-rail** RoCE
fabric. The rail count is compiled into the core's captured RoCE flag indexing,
so this core requires **two rails per peer** for both the TP16 and DCP8
communicators. Do not deploy it on a single-rail cluster and do not try to force
it to one rail with `B12X_ROCE_MAX_RAILS=1`: the core and native topology will
disagree (transport failures such as `ROCE_WAVE_POISONED`, collective timeouts,
or `/health` returning 200 while the prepared model runtime is unavailable).

### Single-rail clusters

Single rail is supported by the runtime, but only with a **single-rail-exported
core** (`rails=1` captured at preparation):

1. Re-run the preparation/export on a one-rail topology, exposing exactly one
   active HCA/rail on every rank during preparation (in our preparation stack,
   set `B12X_ROCE_HCA=<single-active-hca>`), and confirm the export logs report
   one rail. Sign and publish that core with your own release keys; do not reuse
   this dual-rail core.
2. Serve that single-rail core with one-rail native topology on every rank. If
   multiple RDMA devices are visible, cap the topology on every rank:
   ```sh
   B12X_ROCE_MAX_RAILS=1 flare run <your-single-rail-core> ...
   ```
   Confirm the boot logs report `rails=1` / `1 rails per peer`. Check readiness
   with a successful 1-token completion, not only `/health`.
3. Keep the core's captured rail count and the serving topology identical;
   changing rail count requires recapturing the core.

No second serving binary is required for this fork: the same binary supports
both 1- and 2-rail topologies. A binary that predates
`B12X_ROCE_MAX_RAILS`/one-rail topology support must be rebuilt.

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
  --kv-cache-limit concurrency --mtp-draft-tokens 6 --mtp-adaptive-verification
```

On each of the 15 PEER nodes (HEAD_IP = the head node's IP):

```sh
flare run ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16 \
  --rank N --rendezvous HEAD_IP:29911 --gpus 0 --memory-limit=-2G \
  --kv-cache-limit concurrency --mtp-draft-tokens 6 --mtp-adaptive-verification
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
every node. Adaptive NST6 is the measured default: at identical conditions it completes coding content in fewer rounds than NST7 (3.98 vs 4.05 tokens/round, 1,183 vs 1,353 rounds) and measured 51.3 vs 48.4 tok/s content2000.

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
  --prestaged --kv-cache-limit concurrency --mtp-draft-tokens 6 --mtp-adaptive-verification
```
## Credits

- **Model**: [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (base model) and [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (the DSpark draft/preview checkpoint the speculative preparation builds on).
- **Upstream runtime**: [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (the hyperflare git — the Flare runtime this preparation was built with; our fork carries serving customizations on top).
- **LIL**: local-inference-lab (the recipes/flashinfer ecosystem the preparation pipeline draws from).
