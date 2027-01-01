---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/418b84aa0a1f4c912fe220f544f515a44b259389/LICENSE.md
base_model: mistralai/NemoChonk-Flash-422B-A24B-Preview
tags:
- flare
- mistral
- nemochonk
- mistral-5-flash
- gb10
- sm121
- tp4
- roce
- dgx-spark
library_name: flare
pipeline_tag: text-generation
---

# NemoChonk-Flash-422B-A24B — Flare runtime for 4x DGX Spark GB10 (TP4 over RoCE)

> **Updates:** follow [@ciprianveg on X](https://x.com/ciprianveg) to be notified when the next improved core is published.
>
> **How to run:** [standalone 4-node cluster](#run--4-node-launch) (standard). The
> [split prefill/decode setup](#optional-split-prefilldecode-on-8-nodes) is optional and needs 8 nodes.

NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash) prepared as a Flare runtime
core for a 4-node NVIDIA DGX Spark (GB10 / SM121) cluster serving tensor-parallel 4
over the RoCE fabric, one rank per node. The core carries the model's own
multi-token-proposal drafter, so speculative decoding needs no separate draft
checkpoint, and it supports the model's image input.

## Performance

Measured by the publisher on four GB10 nodes with the core in this repository and
draft tokens set to 7. Each figure is from a single run and is indicative, not a
guaranteed result.

### Results (source: RigMark 0.0.4, protocol 1.3.0)

Source: RigMark (`github.com/alexellis/rigmark`, tag `v0.0.4`, git `218c8ae89a87`,
clean), one run. One 4-node TP4 instance running the published core, draft tokens 7,
quiet nodes, reasoning turned off with `reasoning_effort: none`, 8,192-token cap per
decode sample, five runs per workload, comparison ID
`nemochonk-gb10-tp4-20261231-pd-run2`. The instance was reached through the
publisher's request router, which passed every request of this run directly to it;
the metadata in the receipt describes that arrangement. Receipt and card:
`benchmarks/rigmark/` in branch `nemochonk-gb10-tp4` (raw receipt
`nemochonk-flash-422b-gb10-tp4.json`, sha256 `051988c8b2b69182…`).

| RigMark cell | Result (median) |
|---|---|
| Decode, one stream — prose | 47.0 tokens/s (range 46.3–47.5) |
| Decode, one stream — code | 79.0 tokens/s (range 74.2–80.1) |
| Decode, one stream — structured JSON | 94.7 tokens/s (range 93.9–99.2) |
| Cold prefill 8K / 32K / 64K | 3,699 / 3,693 / 3,646 tokens/s |
| Time to first token, 8K / 32K / 64K | 2.21 / 8.87 / 17.98 s (immediate replay 0.01–0.03 s) |
| Capped concurrency (code, 256 tokens) | C1 65.7, C2 102.2, C4 145.4 tokens/s together |
| Basic output gates | 15/15 passed |

RigMark measures agent-shaped prompts; its prose cell is lower than the llama-benchy
prose row above because the prompt, output length and thinking setting differ. The core
fixes sampling, so RigMark's temperature/top_p request values are ignored.

### Code generation (source: the publisher's game benchmark, reasoning off)

A Snake game in one HTML file, up to 4,000 generated tokens per request, reasoning
turned off with `reasoning_effort: none`, measured 2026-12-31 through the wrapper's
`game-bench 4000 none` command (reproduction script:
`packaging/nemochonk-tp4/game-bench-thinking-none.sh`). One run per row.

| Streams | Per stream | All streams together |
|---|---|---|
| 1 | 81 tokens/s | 81 tokens/s |
| 4 | 51 tokens/s | 201 tokens/s |
| 8 | 39 tokens/s | 282 tokens/s |

### Additional measurements

The figures below come from llama-benchy and from one prose test by the publisher;
they are not RigMark results.

| Workload (source: the publisher's own request scripts and llama-benchy) | Concurrent requests | Per request | All requests together |
|---|---|---|---|
| Prose generation (llama-benchy, 1,024 generated tokens per request) | 1 | 56 tokens/s | 56 tokens/s |
| | 4 | 33 tokens/s | 124 tokens/s |
| | 8 | 26 tokens/s | 195 tokens/s |
| Prefill of a 16,384-token prompt | 1 | 3,750 tokens/s | |

The core accepts up to 8 concurrent requests. The prose figures at 4 and 8 requests
were measured through the publisher's request router in a configuration where it
passes requests straight to the engine.

### llama-benchy 0.4.0 (latency mode, API)

One request at a time, 1,024 generated tokens per request, draft tokens set to 7,
measured 2026-12-31 09:03:31. `ctx` (cached context depth) is 0 for every row.

| prompt tokens | prefill tokens/s | generation tokens/s | peak generation tokens/s | time to first token |
|---:|---:|---:|---:|---:|
| 16,384 | 3,774.7 | 55.89 | 56.0 | 4.34 s |
| 65,000 | 3,632.6 | 57.64 | 58.0 | 17.90 s |
| 163,840 | 3,495.5 | 58.49 | 59.0 | 46.88 s |

### Reproducing the code-generation benchmark

`packaging/nemochonk-tp4/game-bench-thinking-none.sh` in branch `nemochonk-gb10-tp4`
of `github.com/ciprianveg/gb10-hyperflare` runs the Snake-game prompt with
`reasoning_effort: none` against a running server and prints per-stream and total
token rates. Pass the number of concurrent streams (1 to 8) as the argument:

```sh
BASE_URL=http://HEAD_IP:8000/v1 API_KEY=YOUR_KEY \
  packaging/nemochonk-tp4/game-bench-thinking-none.sh 8
```

Optional environment variables: `MAX_TOKENS` (default 4000), `SEED` (default 500),
`MODEL` (default `NemoChonk-Flash-422B-A24B-Preview`). `API_KEY` may be omitted
when the server has no key.

With reasoning left on, output tokens are mostly reasoning text; see
[Sampling is fixed in this core](#sampling-is-fixed-in-this-core) for how to
turn reasoning off.

## What is in this core

| Property | Value |
|---|---|
| Checkpoint | `mistralai/NemoChonk-Flash-422B-A24B-Preview` at revision `418b84aa` |
| Parallelism | tensor parallel 4, one rank per node, no context parallelism |
| Context | 1,048,576 tokens per request |
| Prefill chunk | 16,384 tokens |
| Concurrency | 8 requests (4 with images) |
| Speculation | drafter widths 1, 2, 3, 4, 5, 8; `--mtp-draft-tokens` accepts 0 to 7 (7 is the exported maximum) |
| Precision | routed experts as shipped (MXFP4); grouped-dot-product attention projections, dense projections (dense feed-forward, shared experts, latent down/up, part of the sparse attention) and the drafter head quantized to MXFP8 while loading |
| Fixed per rank | about 67 GiB of device memory; on a 128 GiB GB10 the remaining memory gives a KV pool of about 5.2 million tokens per rank |
| Graphs | 110 compiled execution graphs |

## Sampling is fixed in this core

The core serves the model's recommended settings and does not change them per
request: `temperature` 1.0, `top_p` 1.0, `min_p` 0.005. A request may still send
`temperature` or `top_p`, but the values are ignored. In particular
`temperature: 0` does **not** produce greedy output on this core.

`reasoning_effort` is honoured. Sending `none`, or `enable_thinking: false`, turns
reasoning off and `minimal` shortens it. Sending `high` or `low` gave the same
result as omitting it.
Sending `thinking: {"type": "disabled"}` has no effect. Unless reasoning is turned
off, the model reasons before answering; reasoning text is returned as
`reasoning_content` and counted in `completion_tokens`.

## Runtime binary

Download `flare-linux-aarch64` from this repository and install it as `flare` on
**every one of the 4 nodes** (`chmod +x flare-linux-aarch64 && sudo cp flare-linux-aarch64 /usr/local/bin/flare`).
The binary carries the GB10 dual-rail RoCE transport this core requires; upstream
Flare binaries fail trust verification or transport connection against this core.

Binary: sha256 `91249f8755a68754d8084564c018dde6ee6a71b6572fb3dda4fa78262d490963`,
md5 `b304047b7f23d10839575e121cc6b548`. It is the same runtime binary as the
GLM-5.4 GB10 release.

The exact serving source this binary was built from:
`github.com/ciprianveg/gb10-hyperflare` branch `glm54-gb10-tp8` (tag `glm54-tp8-v2`).
Branch `nemochonk-gb10-tp4` of the same repository holds that source together with
the export recipe and launch files used for this core (see `README-gb10-tp4.md`).

To build the serving binary from git:

```sh
git clone --branch glm54-gb10-tp8 https://github.com/ciprianveg/gb10-hyperflare.git
cd gb10-hyperflare
git checkout glm54-tp8-v2
cargo build --locked --release -j1 --manifest-path flare-cli/Cargo.toml --features roce --bin flare
# install target/release/flare as /usr/local/bin/flare on all 4 nodes
```

## Download

```sh
flare download ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4
```

Run this on ONE node (or all; the package is cached under `~/.cache/flare` and
shared via NFS if your cluster mounts a common models directory). The package is
about 242 GiB.

## Run — 4-node launch

**Standalone cluster deployment.** This is the standard setup and the one to follow for
a 4-node cluster; nothing else on this page is needed to run it.

Multi-host serving needs one head command and one peer command per node. On the
HEAD node (the one the others connect to), pick a rendezvous port (for example 29911):

```sh
flare run ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4 \
  --rank 0 --rendezvous HEAD_IP:29911 --host 0.0.0.0 --port 8000 --gpus 0 --memory-limit=-2G \
  --kv-cache-limit auto --max-concurrency 8 --scheduler-policy throughput \
  --mtp-draft-tokens 7 --no-history-drafts
```

On each of the 3 PEER nodes (HEAD_IP is the head node's IP):

```sh
flare run ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4 \
  --rank N --rendezvous HEAD_IP:29911 --gpus 0 --memory-limit=-2G \
  --kv-cache-limit auto --max-concurrency 8 --scheduler-policy throughput \
  --mtp-draft-tokens 7 --no-history-drafts
```

with `--rank` 1, 2 and 3, one rank per node. Rank 0 serves the OpenAI-compatible
API on `:8000`. The model id in requests is `NemoChonk-Flash-422B-A24B-Preview`.

### Publisher acceptance (first load)

This core is signed with the production key. The signer is `ciprianv`; its public
profile ships as `publisher.json` at this repository's root, and Flare displays the
key fingerprint for review on first load. Accept it once on each node.

### Start scripts (optional)

Instead of the commands above, the example files in
[`deployments/gb10-tp4-standalone`](deployments/gb10-tp4-standalone) start and stop the
4-node cluster with one command (`./manageNemoChonkFlare.sh start 7 0`): the launcher,
a configuration to fill in (every `<PLACEHOLDER>`), and a README. Before starting, set
`FLARE_MODELS11_MOUNT_SRC` and `FLARE_MODELS2B_MOUNT_SRC` as described there.

## Run — optional variants

- **Disable speculation:** replace `--mtp-draft-tokens 7 --no-history-drafts` with
  `--mtp-draft-tokens 0` on every node. Each request then decodes one token per
  step.
- **Smaller draft:** `--mtp-draft-tokens 3` on every node.

## RoCE rails

The published core was exported on a **dual-rail** fabric (`hca_count=2`) and requires
two configured HCAs per host, for example two 100 Gbit rails (`rocep1s0f1`,
`roceP2p1s0f0`) or a single 200 Gbit rail addressed as `rocep1s0f1,roceP2p1s0f1`.
If the host does not autodiscover the intended devices, select them per host in
`~/.config/flare/config.toml`:

```toml
[roce]
devices = ["rocep1s0f1", "roceP2p1s0f0"]  # dual 100 Gbit rails; single 200 Gbit rail: ["rocep1s0f1", "roceP2p1s0f1"]
```

Every rank must make the same rail-count choice. Changing the rail count requires
re-exporting the core.

## Re-exporting from the checkpoint

See `README-gb10-tp4.md` in branch `nemochonk-gb10-tp4` of
`github.com/ciprianveg/gb10-hyperflare` for the exact export command, the recipes
commit it was run with, and example launch files.

## Optional: split prefill/decode on 8 nodes

> **For eight nodes.** This optional setup needs eight DGX Spark nodes. For a 4-node
> cluster, use [Run — 4-node launch](#run--4-node-launch) and the files in
> [`deployments/gb10-tp4-standalone`](deployments/gb10-tp4-standalone). The folder
> [`deployments/gb10-tp4-prefill-decode`](deployments/gb10-tp4-prefill-decode) is for this
> 8-node setup: its start scripts start two instances of four nodes each and a pool
> manager.

On eight DGX Spark nodes the same core can run as two instances: four nodes generate
(the decode instance) and four prefill long prompts (the prefill instance). A prompt
prefilled on one instance is handed to the other through a shared prefix-cache pool and
is not computed again. Generation keeps its speed while new long prompts arrive:

**Concurrent streams while new long prompts arrive.** Each stream generates 4,000 tokens of
code with reasoning off; each row is one run.

| Streams | New prompts prefilled on | Per stream | Together |
|---|---|---|---|
| 4 | nowhere | 51.1 tok/s | 189 tok/s |
| 4 | prefill instance | 50.9 tok/s | 191 tok/s |
| 8 | nowhere | 39.7 tok/s | 265 tok/s |
| 8 | prefill instance | 38.7 tok/s | 273 tok/s |
| 4 | decode instance, prefill running continuously | 4.7 tok/s | 14.7 tok/s |
| 7 | decode instance, prefill running continuously | 8.4 tok/s | 51 tok/s |

The first four rows were measured with new 32k-token prompts offered one at a time. The
last two rows used fresh 100k-token prompts sent to the decode instance directly for the
whole window, so that prefill runs continuously on it (two in flight for four streams; one
at a time in the eighth request slot for seven streams, which ran at 40.0 tok/s each with
no other traffic). With eight generating streams the instance is full and a prompt to be
prefilled has no free slot; that case is not measured.

**Generation speed does not depend on other requests being prefilled.** While the prefill
instance processes the new prompts, every stream keeps the speed it has when nothing else
is happening (50.9 against 51.1 tok/s for four streams, 38.7 against 39.7 for eight). On
one instance, prefill work takes compute away from the streams: to 4.7 tok/s per stream
for four streams and 8.4 for seven when it runs continuously.

A single request on an idle service is served as in 4-node mode. Both instances keep
their checkpoints in GPU memory and write almost nothing to disk (4.98 million tokens per
rank on the decode instance, 4.66 million on the prefill instance). Prompts are handed
over when they first arrive and answered correctly at every length tested, up to 800k
tokens; a 400k-token prompt is served about 135 s after it is sent, against 250 s when it
is computed on the decode instance.

It uses Flare's existing `--prefix-cache-pool <POOL_HOST>:9400` option on both instances;
no other setting differs from the 4-node launch. Checkpoints stay in GPU memory and are
handed over from there. The pool manager is the Flare `selene` program with the
windowed-transfer change from the split branch (prebuilt in the folder).

- **Guide (how it works, setup, operating, limits):**
  [github.com/ciprianveg/gb10-hyperflare, `disaggregated/prefill-decode-disaggregation.md`](https://github.com/ciprianveg/gb10-hyperflare/blob/disaggregated-gb10/disaggregated/prefill-decode-disaggregation.md)
  on branch `disaggregated-gb10`.
- **Files:** [`deployments/gb10-tp4-prefill-decode`](deployments/gb10-tp4-prefill-decode) in
  this repository: start scripts, router, launcher, example configurations and the
  prebuilt pool manager (`selene`, Linux aarch64). The runtime binary is the same
  `flare-linux-aarch64` as for 4 nodes.

Measured on 2026-12-31 on eight nodes, one run per row. The guide states the two loads
and lists what was not tested.

## Credits

- **Model**: [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (Mistral 5 Flash Preview; the checkpoint and its drafter this preparation is built from), under the Mistral 5 Ecosystem Open Weight License.
- **Upstream runtime**: [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (the Flare runtime this preparation was built with; our fork carries serving customizations for GB10).
- **local-inference-lab**: the recipes and FlashInfer b12x ecosystem the preparation pipeline draws on; the Mistral 5 recipe used here is included in the release branch with its license and notice.
- **[MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine)**: an independent GB10 engine for this model; its published design and measurements informed two settings of this core, MXFP8 dense projections and a 16,384-token prefill chunk.
