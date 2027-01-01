# Prefill/decode disaggregation on 16x DGX Spark (GB10) with Flare — GLM-5.4-MXFP4-FP8 (TP8)

This guide explains how to run the GLM-5.4-MXFP4-FP8 TP8 core on sixteen DGX Spark nodes
as two instances of the same core: eight nodes that generate (the **decode instance**)
and eight that prefill long prompts (the **prefill instance**). A prompt prefilled on one
instance is not computed again on the other: its prefix-cache checkpoint is handed over
through a shared pool.

This is an optional setup for sixteen nodes. For one 8-node cluster use the 8-node launch
of the model card; the start scripts in this folder start two instances of eight nodes
each and a pool manager.

It was built and measured with the GLM-5.4-MXFP4-FP8 core for 8x GB10 (TP8, core
`gb10-tp8-202612291738`, draft tokens 6). The mechanism itself does not depend on the
model: it needs one Flare core that runs identically on both instances.

## What it gives you

Fresh prompts sent once each through the router (`X-PD-Warm: always`), each served in full
from the pool and answered correctly (2027-01-01, single runs):

| Prompt | Time |
|---|---|
| 4k tokens | 5 s |
| 32k | 34 s |
| 100k | 98 s |
| 200k | 196 s |
| 400k | 401 s |

Disk writing was negligible: 0.00 to 0.06 GiB per prefill node per prompt (one node
0.29 GiB at 400k), 0.014 to 0.18 GiB per decode node over a five-minute test, and nothing
from the pool manager.

- **Prefill speed:** about 1,100 tokens/s on the prefill cluster.
- **Handovers read from the prefill cluster's GPU memory** (decode metric
  `flare_host_cache_restores_total{tier="gpu"}`); the pool manager wrote nothing.
- **Token pools:** 1.09 million tokens per rank on the decode instance and 1.06 million on
  the prefill instance (the pool manager takes 2 GiB of the prefill head's memory).
- **Needle test:** two code words in a 400k-token text (at 10 and 90%) were both found and
  answered correctly.
- **Repeats:** a repeated 32k prompt was answered in 0.7 s on an idle service and in 1.7 s
  while the decode instance was busy.

**Game bench** (the Snake prompt of the model card, `temperature=0`, reasoning low, 4,000 or
5,000 new tokens per stream, sent directly to the decode instance):

| Streams | New tokens | Per stream | Together |
|---|---|---|---|
| 1 | 4,000 | 54.1 tok/s | 54 tok/s |
| 1 | 5,000 | 53.4 tok/s | 53 tok/s |
| 3 | 5,000 | 31.3 to 32.0 tok/s | 94 tok/s |
| 3, while a fresh 100k prompt is prefilled on the prefill instance | 5,000 | 30.1 to 31.6 tok/s | 88 tok/s |
| 4 (seven runs: five at 4,000, two at 5,000) | | 26.5 to 32.8 tok/s | 99 to 107 tok/s |

The row with the fresh prompt is the prefill-parallel test: the instance serves 4 requests at
most, so 3 generating streams leave the fourth slot to the prompt. That prompt (100,046
tokens) was handed over in 99 s and answered correctly. Prefilling on the other instance
costs the streams nothing measurable. For comparison, the model card lists 58.08 tok/s at
C=1 and 116.07 tok/s at C=4 for the 8-node launch (an earlier run; a repeat on the current
binary gave 58.62 at C=1 and 100.8 to 104.2 at C=4). In split mode C=4 together is about
twice C=1.
Disk writing was negligible: 0.00 to 0.06 GiB per prefill node per prompt (one node
0.29 GiB at 400k), 0.014 to 0.18 GiB per decode node over a five-minute test, and nothing
from the pool manager.

- **Prefill speed:** about 1,100 tokens/s on the prefill cluster.
- **Handovers read from the prefill cluster's GPU memory** (decode metric
  `flare_host_cache_restores_total{tier="gpu"}`); the pool manager wrote nothing.
- **Token pools:** 1.09 million tokens per rank on the decode instance and 1.06 million on
  the prefill instance (the pool manager takes 2 GiB of the prefill head's memory).
- **Needle test:** two code words in a 400k-token text (at 10 and 90%) were both found and
  answered correctly.
- **Repeats:** a repeated 32k prompt was answered in 0.7 s on an idle service and in 1.7 s
  while the decode instance was busy.

**Game bench** (the Snake prompt of the model card, `temperature=0`, reasoning `low` (the
lowest setting this model has: `none` is served as `max`, thinking on), up to 4,000 new
tokens per stream, sent directly to the decode instance):

| Streams | Per stream | Together |
|---|---|---|
| 1 | 54.2 tok/s | 54 tok/s |
| 3 | 29.0 to 33.2 tok/s | 86 tok/s |
| 4 (five runs, one after a fresh restart) | 26.5 to 31.5 tok/s | 99 to 107 tok/s |
| 3, while a fresh 100k prompt is prefilled on the prefill instance | 31.0 to 32.7 tok/s | 94 tok/s |

The last row is the prefill-parallel test: the instance serves 4 requests at most, so 3
generating streams leave the fourth slot to the prompt. That prompt (100,046 tokens) was
handed over in 99 s and answered correctly. Prefilling on the other instance costs the
streams nothing measurable. For comparison, the model card lists 58.08 tok/s at C=1 and
116.07 tok/s at C=4 for the 8-node launch (an earlier run; a repeat on the current binary
gave 100.8 to 104.2 tok/s at C=4). In split mode C=4 together is about twice C=1.

## How it works

**1. Prefix-cache checkpoints.** For every prompt, Flare can keep the computed KV of the
prompt as a checkpoint in GPU memory. If the same prompt arrives again, the checkpoint is
restored and only the new tokens are computed.

**2. Handover to a second instance.** The prefill instance keeps each prompt's checkpoint
in its GPU memory and offers it to the pool from there; the decode instance reads it from
there. The prefill instance also has a local cache directory on every rank node, with a
small size limit in the example, so that checkpoints larger than the limit stay in GPU
memory only and are not written to disk. The decode instance only restores from the pool:
it keeps what it receives in GPU memory and writes nothing to disk.

- Rank nodes on separate hosts cannot keep checkpoints in host memory, and an instance can
  hand a checkpoint to the pool only from a local record file. The prefill instance
  therefore needs a local-disk cache directory on every rank node; with the small limit
  only small checkpoints are written.
- The data goes directly from the holding instance to the requesting one, over TCP (the
  manager's port plus one). The manager only keeps the index and grants the transfers. A
  checkpoint is sent in windows, so the manager needs room for a small part of it at a
  time: a prompt of 400k tokens is handed over like one of 4k.
- The pool manager runs in memory only and writes nothing to disk. Its memory keeps a copy
  of small checkpoints; longer ones are handed over from the prefill instance's GPU memory.
- If the checkpoint is not found, or transferring it would not save time (very short
  prompts), the prompt is computed locally. That is slower but always correct.
- Checkpoints only match between instances that run the **same core, the same runtime
  binary and the same draft setting**, and that received the **identical prompt**.

**3. A prefill trigger.** The router sends the prompt to the prefill instance as a normal
request with `max_tokens: 1`. The prefill instance computes the prompt, publishes the
checkpoint to the pool, answers with one token, and that answer is discarded.

**4. The router** (`pd_router.py`, Python standard library only) listens on the public API
port (5001) on the decode head node, where the engine itself listens on its own port
(5003). For each request:

1. It decides whether to pre-warm. By default it does so only while the decode instance
   has fewer free request slots than its concurrency allows (4 for this core: read from
   `FLARE_MAX_CONCURRENCY`; `PD_IDLE_SLOTS` overrides), and only for requests of at least
   `PD_WARM_CHARS` bytes (16000 by default).
2. For short prompts it forwards the request unchanged to the decode instance.
3. For long prompts it sends the warm request (same body, `max_tokens: 1`) to the prefill
   instance, then waits 0.5 s and until the prefill instance has nothing left to hand to
   the pool (if the prefill instance answered from its own cache, only 0.5 s are waited).
4. It forwards the client's request unchanged to the decode instance, which restores the
   checkpoint and answers, and relays the response byte for byte. It never adds
   credentials: a missing or wrong API key is refused by the engine as without the router.

## Requirements

- Sixteen GB10 nodes: the decode instance on one set of eight, the prefill instance on
  eight other nodes. Each set of eight is one TP8 group: every rank node loads the same
  signed core, runtime binary, image and draft setting, and the dual-rail RoCE fabric
  between the eight nodes.
- On every rank node of the prefill instance: a directory on **local** disk (NVMe, not
  network storage) for the cache, with a size limit of 512 MiB in the example. A
  checkpoint larger than the limit is not written (see the writing figures above).
- On the pool manager's host (the prefill head in the example): 2 GiB free in `/dev/shm`
  (1 GiB of memory and 1 GiB of staging), and `selene` (see step 1). The manager has no
  disk store and writes nothing to disk.
- Every rank node must reach the pool manager's host on two TCP ports (9400 and 9401 by
  default).
- The host where you run the start scripts must reach all sixteen nodes over SSH without a
  password.

**Where the manager runs matters.** Its 2 GiB of shared memory sit on its host, and an
instance sizes its KV pool by its smallest rank. Put it on a node of the **prefill**
instance, whose pool only needs to hold prompts being prefilled.

## Setup

### 1. Get the pool manager program

Either download the prebuilt `selene-linux-aarch64` from the Hugging Face folder
`deployments/gb10-tp8-prefill-decode` of the model repository (check it with the
published SHA-256), or build it from the source tree of this branch (`selene-manager/`,
which needs Rust 1.88 or newer and `protoc`):

```sh
cd selene-manager            # of the source tree; it uses ../eos and ../selene
cargo build --release --locked
# result: target/release/selene
```

The prebuilt program is the version that sends checkpoints in windows. A manager built
from an older source tree keeps room for the whole checkpoint and hands over prompts of
limited size only.

Put the program on the manager host (the prefill head) at `~/flare-pd/selene` and make it
executable.

### 2. Configure the three instances

Copy the files in `models/` next to the start scripts and save each example without
`.example`. Replace every `<PLACEHOLDER>`:

- **`GLM-5.4-MXFP4-FP8.env`** (normal mode): the 8-node instance configuration; its port
  (5001) is the public API port in both modes.
- **`GLM-5.4-MXFP4-FP8-DECODE.env`**: the same nodes, plus `FLARE_PORT="5003"` (the
  engine's own port behind the router) and
  `FLARE_EXTRA_ARGS="--prefix-cache-pool <POOL_HOST>:9400"`. It restores from the pool and
  keeps what it receives in GPU memory, without writing to disk.
- **`GLM-5.4-MXFP4-FP8-PREFILL.env`**: a copy for eight **other** nodes, with its own
  `FLARE_HOSTS` and `FLARE_HEAD`, `FLARE_PORT="5001"`, a different rendezvous port
  (29962 in the example), its own state, cache and proxy-cache directories, and
  `FLARE_PREFIX_CACHE_DIR="<LOCAL_CACHE_DIR>"`, `FLARE_EXTRA_ARGS="--prefix-cache-disk
  /prefix-cache --prefix-cache-disk-limit 512M --prefix-cache-pool <POOL_HOST>:9400"`.

`<LOCAL_CACHE_DIR>` must be the same path on every rank node of the prefill instance, on
local disk; create it on those eight nodes. `<POOL_HOST>` is the manager host (the prefill
head). The launcher mounts two storage directories into every container: set
`FLARE_MODELS11_MOUNT_SRC` (the directory that holds the core and the runtime binary) and
`FLARE_MODELS2B_MOUNT_SRC` before starting. If one of them or a configured directory does
not exist on a node, the launcher stops before starting anything and names the path.

### 3. Start

From the host that reaches all nodes over SSH:

```sh
./glm54-pd.sh start 6 0
```

This starts, in this order: the pool manager if it is not running, the decode instance,
the prefill instance and the router. Before starting, it checks that each node has no
container and no GPU process left and enough memory free. Both instances load the core
from shared storage; allow several minutes. After a restart of the manager, restart both
instances (`./glm54-pd.sh restart`).

## Operating

| Action | Command |
|---|---|
| Split mode (16 nodes) | `./glm54-pd.sh start 6 0` |
| Status, stop | `./glm54-pd.sh status`, `./glm54-pd.sh stop` (add `--all` to stop the pool manager) |
| Force or skip pre-warming for one request | Request header `X-PD-Warm: always` or `off` |
| Normal mode (8 nodes) | `./manage-model.sh start 6 0` on the decode nodes |

The router's behaviour is set when it starts: `PD_WARM_CHARS` (minimum request size for
pre-warming, default 16000), `PD_BARRIER` (wait after pre-warming, default 0.5 s),
`PD_IDLE_SLOTS` (free request slots of the decode instance below which it counts as busy;
default: its `FLARE_MAX_CONCURRENCY`). `pd_router.py` alone takes the same settings as
environment variables; see its header.

## Limits

- **Prompt size.** Prompts are handed over when they first arrive and answered correctly
  at every length tested: 4k, 32k, 100k, 200k and 400k tokens. Longer prompts up to the
  context length (1,048,576 tokens) were not tested in split mode.
- **Repeated prompts.** A repeated prompt while the decode instance is idle is served at
  once from its GPU memory. When the router pre-warms (the decode instance busy, or the
  request carries `X-PD-Warm: always`), the prefill instance answers from its own cache in
  under a second and the router waits only 0.5 s. If the prefill instance has dropped the
  prompt, the warm request computes it again.
- **How long a handed-over checkpoint stays available.** A prompt's checkpoint is
  available while the prefill instance keeps it in GPU memory; the kept checkpoints
  together take up to about its pool, 1.06 million tokens per rank (about two 400k
  prompts or ten 100k prompts). After that, or after a restart of the prefill instance,
  the prompt is computed again when it is sent.
- **Concurrency.** The instance serves 4 requests at most (`FLARE_MAX_CONCURRENCY="4"`).
  The router pre-warms only when the decode instance has no free slot.
- **Prefill time.** The prefill cluster computes at about 1,100 tokens/s: a 400k-token
  prompt takes about 360 s to prefill and is handed over a few seconds later.

## What was verified

2027-01-01, GLM-5.4-MXFP4-FP8 TP8 core `gb10-tp8-202612291738`, sixteen GB10 nodes: fresh
prompts of 4k, 32k, 100k, 200k and 400k tokens sent once each through the router with
`X-PD-Warm: always` were served entirely from the pool and answered correctly; each
handover was read from the prefill cluster's GPU memory. Two needles at 400k tokens were
found. Repeats were answered in 0.7 s (idle) and 1.7 s (decode busy). Three game-bench
streams kept their speed while a fresh 100k prompt was prefilled on the prefill instance
(30.1 to 31.6 tok/s each, 88 together, against 94 alone) and the prompt was handed over in
99 s.

## Technical references in the Flare source

`docs/gpu-prefix-cache.md` (checkpoints), `docs/prefix-cache-offload.md` (disk tier,
pool, restore rules), `selene-manager/README.md` and `PROTOCOL.md` (pool manager, the
windowed instance-source sends on this branch), `selene/src/levels.rs` (initial
transfer-rate estimates used to decide on a restore).
