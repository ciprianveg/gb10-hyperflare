---
license: other
license_name: glm-5.4
license_link: https://huggingface.co/Inferact/GLM-5.4-MXFP4-FP8/blob/2c3a081fb2d8281bbb5549aa27c7a7d2fca0de70/LICENSE
base_model: Inferact/GLM-5.4-MXFP4-FP8
draft_model: Inferact/GLM-5.4-DFlash2
tags:
- flare
- glm
- glm-5.4
- gb10
- sm121
- tp8
- roce
- dgx-spark
library_name: flare
pipeline_tag: text-generation
---

# GLM-5.4-MXFP4-FP8 — Flare runtime for 8x DGX Spark GB10 (TP8 over RoCE)

GLM-5.4-MXFP4-FP8 prepared as a Flare runtime core for an 8-node NVIDIA DGX Spark
(GB10 / SM121) cluster serving tensor-parallel 8 over the RoCE fabric. The core includes
the DFlash2 speculative drafter and native multimodal vision/video support.

## Performance

Measured with llama-benchy 0.4.0 (latency mode, C=1, 1,024-token generations).
The core provides a **~1.2M-token KV context pool** with max concurrency **4 streams**.

| prompt tokens | TTFT | pp t/s | tg t/s | peak tg t/s |
|---:|---:|---:|---:|---:|
| 4,096 | 3.29 s | 1245.7 | 40.62 | 41.0 |
| 64,000 | 58.77 s | 1089.2 | 39.96 | 40.0 |
| 100,000 | 90.14 s | 1109.4 | 42.45 | 43.0 |
| 200,000 | 185.29 s | 1079.5 | 36.52 | 37.0 |
| 300,000 | 288.91 s | 1038.4 | 36.41 | 37.0 |
| 400,070 (NIAH) | 367.06 s | 1089.8 | — | — |

The 400k row is the needle-in-a-haystack test (`BLUE-HERON-7429`, cached=0, PASS);
its generation was 66 completion tokens, so no sustained tg rate is reported.

**Coding / game-bench:** **58.08 tok/s** at C=1 (Snake-game prompt,
`temperature=0`, `reasoning_effort=low`, `max_tokens=2000`; 1,702 completion
tokens, 29.3 s wall).

At C=4 (four concurrent copies of the same prompt), two measures differ:

| C=4 run | whole-run average | sum of each stream's own rate |
|---|---:|---:|
| earlier run, previous binary | 116.07 tok/s | — |
| repeat 1, current binary | 100.8 tok/s | 123.1 tok/s |
| repeat 2, current binary | 104.2 tok/s | 122.3 tok/s |

The whole-run average also counts the time after some streams have finished
while others are still generating. Summing each stream's own decode rate
gives 122–123 tok/s; the instantaneous peak observed was **154 tok/s**.
The repeats used `temperature=0`, `reasoning_effort=low`, `max_tokens=5000`.

A repeat on the current runtime binary with `max_tokens=4000` measured
**58.62 tok/s** at C=1 (same prompt, `temperature=0`, `reasoning_effort=low`;
1,653 completion tokens, 28.20 s wall).

All speeds above were measured with greedy decoding (`temperature=0`). Requests
that rely on the sampled defaults below may generate more slowly; that has not
been measured.

### Game-bench prompt

```text
Create a complete, playable Snake game in a single HTML file using JavaScript and the canvas API. Include score tracking, increasing speed, and game-over handling. Write the full code.
```

## Runtime binary

Download `flare-linux-aarch64` from this repository and install it as `flare` on
**every one of the 8 nodes** (`chmod +x flare-linux-aarch64 && sudo cp flare-linux-aarch64 /usr/local/bin/flare`).
The legacy `flare-linux-x86_64` filename is kept in sync for compatibility. The binary
carries the GB10 TP8 dual-rail RoCE transport customizations this core requires —
upstream Flare binaries fail trust verification or transport connection against this core.

Binary: sha256 `91249f8755a68754d8084564c018dde6ee6a71b6572fb3dda4fa78262d490963`,
md5 `b304047b7f23d10839575e121cc6b548`.

The previous binary (sha256 `696fd9a26bf366e51d9490dd1d611cbbdb25b86fbb48e9735c1b7c99c98923e6`,
md5 `91a2a8de7a4ed9d333045e77ffb2ca43`, tag `v1`) serves this core too, but it
has no `--default-reasoning-effort`.

The exact serving source this binary was built from:
`github.com/ciprianveg/gb10-hyperflare` branch `glm54-gb10-tp8` (tag `glm54-tp8-v2`).

To build the serving binary from git:

```sh
git clone --branch glm54-gb10-tp8 https://github.com/ciprianveg/gb10-hyperflare.git
cd gb10-hyperflare
git checkout glm54-tp8-v2
cargo build --locked --release -j1 --manifest-path flare-cli/Cargo.toml --features roce --bin flare
# install target/release/flare as /usr/local/bin/flare on all 8 nodes
```

## Download

```sh
flare download ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8
```

Run this on ONE node (or all — the package is cached under `~/.cache/flare` and
shared via NFS if your cluster mounts a common models directory).

## Run — 8-node launch

Multi-host serving needs one head command and one peer command per node. On the
HEAD node (the one others connect to), pick a rendezvous port (e.g. 29911):

```sh
flare run ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8 \
  --rank 0 --rendezvous HEAD_IP:29911 --host 0.0.0.0 --port 8000 --gpus 0 --memory-limit=-2G \
  --kv-cache-limit auto --max-concurrency 4 --scheduler-policy throughput \
  --mtp-draft-tokens 6 --no-history-drafts --default-reasoning-effort high
```

On each of the 7 PEER nodes (HEAD_IP = the head node's IP):

```sh
flare run ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8 \
  --rank N --rendezvous HEAD_IP:29911 --gpus 0 --memory-limit=-2G \
  --kv-cache-limit auto --max-concurrency 4 --scheduler-policy throughput \
  --mtp-draft-tokens 6 --no-history-drafts --default-reasoning-effort high
```

with `--rank` 1..7, one rank per node. Rank 0 serves the OpenAI-compatible API
on `:8000`.

### Defaults for requests that omit them

| Setting | Default | How it is set |
|---|---|---|
| `temperature` | 1.0 | core default |
| `top_p` | 0.95 | core default |
| `reasoning_effort` | `high` | `--default-reasoning-effort high` on every node |

A request that names any of these gets the value it asked for. Without
`--default-reasoning-effort`, an unspecified effort is `max`, which is the
model's own default. GLM-5.4 supports `low`, `high` and `max` and cannot turn
thinking off: `none` is served as `max`.

### Publisher acceptance (first load)

This core is signed with the production key. The signer is `ciprianv`; its public
profile ships as `publisher.json` at this repository's root, and Flare displays the
key fingerprint for review on first load. Accept it once on each node.

## Run — optional variants

- **Disable speculation:** replace `--mtp-draft-tokens 6 --no-history-drafts` with
  `--mtp-draft-tokens 0`.
- **Server-side greedy default:** add `--sampling-top-k 1` on every node.
- **Model-default reasoning effort (`max`):** omit `--default-reasoning-effort`.

## RoCE rails

The published core was exported on a **dual-rail** fabric (`hca_count=2`) and requires
two configured HCAs per host. All speeds above were measured on two 100 Gbit rails
(`rocep1s0f1`, `roceP2p1s0f0`). On a single 200 Gbit rail, set the HCAs to
`rocep1s0f1,roceP2p1s0f1` instead. If the host does not autodiscover the intended devices,
select them per host in `~/.config/flare/config.toml`:

```toml
[roce]
devices = ["rocep1s0f1", "roceP2p1s0f0"]  # dual 100 Gbit rails; single 200 Gbit rail: ["rocep1s0f1", "roceP2p1s0f1"]
```

Every rank must make the same rail-count choice. Changing the rail count requires
re-exporting the core.

## Credits

- **Model**: [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (original model) and [Inferact/GLM-5.4-MXFP4-FP8](https://huggingface.co/Inferact/GLM-5.4-MXFP4-FP8) (the MXFP4/FP8 checkpoint this preparation builds on).
- **Draft**: [Inferact/GLM-5.4-DFlash2](https://huggingface.co/Inferact/GLM-5.4-DFlash2) (the DFlash2 draft/preview checkpoint the speculative preparation builds on).
- **Upstream runtime**: [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (the hyperflare git — the Flare runtime this preparation was built with; our fork carries serving customizations on top).
- **LIL**: local-inference-lab (the recipes/FlashInfer ecosystem the preparation pipeline draws from).
