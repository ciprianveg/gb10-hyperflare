# Prefill/decode disaggregation on 8x DGX Spark (GB10) with Flare

This guide explains how to run Flare on eight DGX Spark nodes as two instances of the
same core: four nodes that generate (the **decode instance**) and four that prefill long
prompts (the **prefill instance**). A prompt prefilled on one instance is not computed
again on the other: its prefix-cache checkpoint is handed over through a shared pool.

This is an optional setup for eight nodes. For a standalone cluster of four nodes use
the standard 4-node deployment of the model card ("Run — 4-node launch"); the start
scripts in this folder need a second instance and a pool manager and cannot start with
four nodes.

It was built and measured with the NemoChonk-Flash-422B-A24B core for 4x GB10 (TP4), which
is the worked example throughout. The mechanism itself does not depend on the model: it
needs one Flare core that runs identically on both instances.

## What it gives you, and what it does not

Measured on 2026-12-31 with the core `gb10-tp4-202612302144`, eight GB10 nodes, draft
tokens 7. Each row is one run, except where two runs are listed.

**Concurrent streams while new long prompts arrive.** Each stream generates 4,000 tokens
of code with reasoning off. The first table was measured with new 32k-token prompts
offered one at a time until the streams finish.

| Streams | New prompts prefilled on | Per stream | All streams together |
|---|---|---|---|
| 4 | nowhere (no other traffic) | 51.1 tok/s | 189 tok/s |
| 4 | prefill instance | 50.9 tok/s | 191 tok/s |
| 8 | nowhere (no other traffic) | 39.7 tok/s | 265 tok/s |
| 8 | prefill instance | 38.7 tok/s | 273 tok/s |
| 8 (prose, reasoning on) | nowhere (no other traffic) | 23.1 tok/s | 183 tok/s |
| 8 (prose, reasoning on) | prefill instance | 23.3 tok/s | 174 tok/s |

**One instance under continuous prefill.** The same streams, with prefill occupying the
whole window on the instance they run on: fresh 100k-token prompts are sent to the decode
instance directly, two in flight at all times, from 3 s after the start until the last
stream finishes.

| Streams | New prompts fully prefilled in the window | Per stream | All streams together | Window |
|---|---|---|---|---|
| 4 | 29 (about 3,130 tok/s of prompt over the window) | 4.7 tok/s (4.3 to 5.3) | 14.7 tok/s | 927 s |

With four streams the decode instance spends nearly all of its time prefilling and the
streams slow to 4.7 tok/s each. An earlier run with a lighter load (32k prompts offered one
at a time) gave 13.9 tok/s per stream for four streams.

With eight generating streams the instance is full: it serves 8 requests at most, so an
incoming prompt has no slot and waits. A run with eight streams and two prompts in flight
prefilled 8 prompts in 352 s (about 2,270 tok/s of prompt, less than in the four-stream
run) while the streams ran at 17.1 tok/s each (11.4 to 36.2). This is not a measurement
under continuous prefill.

**Reading the two tables together.** While the prefill instance processes the new prompts,
every stream keeps the speed it has when nothing else is happening: 50.9 against 51.1
tok/s for four streams, 38.7 against 39.7 for eight, 23.3 against 23.1 for prose with
reasoning on. On one instance, prefill work takes compute away from the streams, down to
4.7 tok/s per stream when it runs continuously.

The tables were not measured under the same load. The prefill-instance rows carry the
32k prompts offered one at a time; they were not repeated with the continuous 100k load.
One run of four streams with that continuous load sent through the router gave 40.5 tok/s
per stream (34.8 to 49.6), below the 50.9 of the table; it was not repeated.

Every new prompt sent through the router in the runs of the first table was restored on
the decode instance instead of being computed there (7, 4 and 4 prompts). Each row is one
run. The together figures of eight streams differ by 8 to 9 tok/s between rows of the first
table (265 and 273 tok/s; 183 and 174), which is within the spread between repeated runs
of the same measurement (45.1 to 47.0 tok/s for one prose stream).

**Running streams barely slow down for one new long prompt:**

| New prompt | Path | First token of the new prompt | Streams before | Streams while it is processed |
|---|---|---|---|---|
| 32k | One instance | 9.54 s | 35.5 tok/s | 6.7 tok/s |
| 32k | Router (two runs) | 9.62 / 9.57 s | 34.1 / 28.7 tok/s | 30.4 / 25.8 tok/s |
| 100k | One instance | 32.39 s | 33.7 tok/s | 3.8 tok/s |
| 100k | Router (two runs) | 29.03 / 29.00 s | 31.2 / 29.9 tok/s | 27.2 / 26.2 tok/s |

**It does not make a single request faster.** On an idle service a request goes straight
to the decode instance, and pre-warming elsewhere would only add 0.4 to 0.9 s to the first
token. The prefill instance processes long prompts one after another, at about the speed
of a single instance (about 3,600 tokens/s for this core). The gain is that this work
no longer interrupts generation.

**It costs a little capacity on the decode instance.** The cache store reduces its KV
pool from 5,169,152 to 4,964,352 tokens per rank (3.8%) and changes neither generation
speed nor prefill speed (measured: 47.0 against 46.8 tok/s for one stream, equal prefill
times).

## How it works

Flare has no separate prefill-only or decode-only server mode. The setup combines three
things that the runtime already provides, plus a small router.

**1. Prefix-cache checkpoints.** For every prompt, Flare can keep the computed KV of the
prompt as a checkpoint in GPU memory, taken at the end of the prompt. If the same prompt
arrives again, the checkpoint is restored and only the new tokens are computed.

**2. Handover to a second instance.** With the cache store enabled, each instance also
writes its checkpoints to a directory on the local disk of every rank node and registers
them with a **pool manager** (the `selene` program of the Flare source tree). When the
decode instance receives a prompt it does not have, it looks the prompt up in the pool,
and the instance that holds the checkpoint sends it over the network. The decode instance
then restores it instead of computing the prompt again.

- Rank nodes on separate hosts cannot keep checkpoints in host memory, so each rank
  needs a local-disk cache directory. This is why the cache store is switched on in split
  mode only.
- The data goes directly from the holding instance to the requesting one, over TCP (the
  manager's port plus one). The manager only keeps the index and grants the transfers.
- If the checkpoint is not found, or transferring it would not save time (very short
  prompts), the prompt is computed locally. That is slower but always correct.
- Checkpoints only match between instances that run the **same core, the same runtime
  binary and the same draft setting**, and that received the **identical prompt** (same
  chat template, reasoning setting and tools). A mismatch is a cache miss, not an error.
  Measured: with draft tokens 0 on the prefill instance and 7 on the decode instance,
  nothing was restored and every routed prompt was computed twice.

**3. A prefill trigger.** There is no "prefill only" request in the HTTP API. The router
sends the prompt to the prefill instance as a normal request with `max_tokens: 1`. The
prefill instance computes the prompt, stores the checkpoint, answers with one token, and
that answer is discarded.

**4. The router** (`pd_router.py`, about 20 MiB, Python standard library only) listens on
the public API port on the decode head node. For each request:

1. It decides whether to pre-warm. By default it does so only while the decode instance
   has requests in flight (or the router is already relaying another request), and only
   for requests of at least 16,000 bytes; on an idle service the request goes straight to
   the decode instance.
2. Pre-warm: the `max_tokens: 1` request goes to the prefill instance.
3. It waits 0.5 s, and then until the prefill instance reports that the checkpoint is
   stored (at most 3 s in total).
4. The client's request is forwarded unchanged to the decode instance, which restores the
   checkpoint, and the response is relayed byte for byte.

Every other request and every other API path is relayed to the decode instance. The
router never adds credentials: it forwards the client's own `Authorization` header, so a
missing or wrong API key is refused by the engine exactly as without the router. If the
prefill instance is unreachable, everything is served by the decode instance alone
(tested with the prefill instance stopped).

## Requirements

- Eight DGX Spark nodes with the 4-node setup of the main guide already working on each
  group of four: the Flare runtime binary, the container image and the signed core present
  on every node, and the RoCE fabric between the four nodes of each instance.
- Both instances load the same core, binary, image and draft setting.
- Every rank node must reach the pool manager's host on two TCP ports (9400 and 9401 by
  default).
- On every rank node: a directory on **local** disk (NVMe, not network storage) for the
  cache, with a size limit of 60 GiB in the example. Each node writes its share of every
  newly prefilled prompt: about 0.85 GiB per node for a 100k-token prompt, or about
  110 GB per hour per node under continuous prefill of new 100k prompts. Reused prompts
  are not written again.
- On the pool manager's host: 16 GiB free in `/dev/shm` (4 GiB memory and 12 GiB staging
  in the example), a local disk for its store, and `selene` (see step 1).
- The host where you run the start scripts must reach the head nodes of both instances
  over SSH without a password, as for the 4-node setup.

**Where the manager runs matters.** Its 16 GiB of shared memory sit on its host, and an
instance sizes its KV pool by its smallest rank. Put it on a node of the **prefill**
instance, whose pool only needs to hold prompts being prefilled:

| Manager host | Decode KV pool, tokens per rank | Prefill KV pool, tokens per rank |
|---|---|---|
| Prefill instance (recommended) | 4,964,352 | about 3.0 to 3.15 million |
| Decode instance | 3,244,032 | 4,923,392 |
| Prefill instance, with a 32 GiB manager | 4,972,544 | 1,143,872 |

**One security note.** The cache store uses `io_uring`, which Docker's default syscall
filter blocks. The launcher therefore starts the rank containers with that filter
disabled (`--security-opt seccomp=unconfined`) when a cache directory is configured.
Normal-mode configurations are started as before.

## Setup

The files are in this folder, on Hugging Face in
`deployments/gb10-tp4-prefill-decode/`, and on Git branch `disaggregated-gb10` of
`github.com/ciprianveg/gb10-hyperflare`:

| File | Purpose |
|---|---|
| `launcher/manage-flare-model.sh` | The launcher of the 4-node setup, with the cache-directory mount added |
| `manage-model.sh` | Start script for normal mode (4 nodes) |
| `manage-model-pd.sh` | Start script for split mode (8 nodes) |
| `pd-lib.sh`, `pd-stack.sh`, `pd_router.py` | Start/stop logic, pool manager start, router |
| `models/*.env.example` | The three instance configurations |

### 1. Get the pool manager program

Either download the prebuilt `selene-linux-aarch64` from the Hugging Face folder above
(check it with the published SHA-256), or build it from the source tree on the branch.
It needs Rust 1.88 or newer and `protoc`:

```sh
cd selene-manager            # of the source tree; it uses ../eos and ../selene
cargo build --release --locked
# result: target/release/selene
```

Build it from the same source tree as the runtime binary; a manager of a different
protocol version is refused when an instance connects.

Put the program on the manager host (a node of the prefill instance) at
`~/flare-pd/selene` and make it executable.

### 2. Configure the three instances

Copy the three files from `models/` next to the start scripts (into `models/`) and save
each without `.example`. Replace every `<PLACEHOLDER>`; the values are the ones of the
4-node setup, with these differences:

- **`<MODEL>.env`** (normal mode): unchanged from the 4-node setup. The four nodes are
  the decode instance. Its port (5001) is the public API port in both modes.
- **`<MODEL>-DECODE.env`**: the same, plus `FLARE_PORT="5003"` (the engine's own port
  behind the router), `FLARE_PREFIX_CACHE_DIR="<LOCAL_CACHE_DIR>"` and
  `FLARE_EXTRA_ARGS="--prefix-cache-disk /prefix-cache --prefix-cache-disk-limit 60G --prefix-cache-pool <POOL_HOST>:9400"`.
- **`<MODEL>-PREFILL.env`**: a copy of the decode configuration for four **other** nodes,
  with its own `FLARE_HOSTS` and `FLARE_HEAD`, `FLARE_PORT="5001"`, a different
  rendezvous port (29962 in the example), and its own state directories (they must not be
  shared with the decode instance). Keep the cache directory setting and the pool address.

`<LOCAL_CACHE_DIR>` must be the same path on every rank node, on local disk; create it on
all eight nodes. `<POOL_HOST>` is the manager host.

### 3. Start

From the host that reaches all nodes over SSH:

```sh
./manage-model-pd.sh start 7 0
```

The two arguments are the draft setting of the 4-node setup.

The launcher mounts two storage directories into every container. Set both before
starting, on the host where you run the scripts (or in the configuration files):

- `FLARE_MODELS11_MOUNT_SRC`: the directory that holds the core. It is mounted as
  `/models11` in the containers, and the example configurations refer to it as
  `/models11/flare-cores/...`.
- `FLARE_MODELS2B_MOUNT_SRC`: mounted as `/models2b`. This core does not use it; any
  existing directory of the 4-node setup will do.

If one of them does not exist on a node, the launcher stops before starting anything and
names the missing path. This starts, in this order:
the pool manager if it is not running, the decode instance, the prefill instance, and the
router. It takes about three minutes. Before starting, it checks that each node has no
container and no GPU process left and at least 100 GiB of memory free.

### 4. Verify

```sh
./manage-model-pd.sh status
```

It should show the API, both engines and the pool manager. Then check a handover. Send
one long request that generates for a while, and while it runs send a second one with a
different long prompt (16,000 bytes or more) and the header `X-PD-Warm: always`. In the
router's log (`~/flare-pd/logs/router.log` on the decode head node) the second
request is listed as `routed` with the result of its pre-warm, and the decode instance's
`/metrics` shows `flare_host_cache_restores_total` increasing.

## Operating

| Action | Command |
|---|---|
| Split mode (8 nodes) | `./manage-model-pd.sh start 7 0` |
| Normal mode (4 nodes) | `./manage-model.sh start 7 0` (leaves split mode first, about 2 minutes) |
| Status, stop | `./manage-model-pd.sh status`, `./manage-model-pd.sh stop` |
| Stop the pool manager | `pd-stack.sh stop` on its host (stop both instances first) |
| Force or skip pre-warming for one request | Request header `X-PD-Warm: always` or `off` |

Other start-script commands (`logs`, `test-api`, `bench`) act on the decode instance.
The manager must be running before either instance starts; an instance that cannot reach
it fails at startup. After stopping or restarting the manager, restart both instances.

The router's behaviour is set when it starts, through variables read by `pd-lib.sh`:
`PD_WARM_CHARS` (minimum request size for pre-warming, default 16000), `PD_BARRIER`
(wait after pre-warming, default 0.5 s), `PD_MANAGER` (default: the prefill head node),
`PD_POOL_PORT` (default 9400). `pd_router.py` alone takes the same settings as
environment variables; see its header.

## Known limits

- **Very long prompts.** Prompts of 1k, 32k, 100k and 150k tokens were restored in full
  and answered correctly. A 200k-token prompt was not restored; it was computed on the
  decode instance and answered correctly. The cause is not known.
- **Manager staging.** It must hold one checkpoint per rank as one block. With 4 GiB the
  manager refused a 100k-token prompt; 12 GiB is the smallest size that worked.
- **Incoming prompts under continuous prefill.** In the four-stream run with prefill on the
  decode instance, 36 of 65 incoming prompts were answered within about a second and reported
  as served from the cache, although every prompt was fresh and shared no prefix with another.
  This was not investigated; the answers were not checked.
- **Continuous prefill with eight generating streams.** Not measured: with eight streams the
  instance has no free slot for a prompt to be prefilled (see above).
- **Several long prompts at once.** Of four 32k prompts sent together through the router,
  three were restored (first token after 8.8 to 27.1 s, against 13.2 to 35.3 s sent
  directly). Of four 100k prompts, three were restored and the first tokens came no
  earlier than when sent directly (one run).
- **Benchmarks that send one request at a time** (RigMark, for example) do not exercise
  the handover: on an idle service every request goes to the decode instance, and results
  are the same as in normal mode.
- **Syscall filter.** Rank containers of an instance with a cache store run with Docker's
  default syscall filter disabled (see the security note above).

## Not tested

- Following this guide from a fresh installation, and running the example
  configurations with their placeholders replaced by other values.

**What was run with the published scripts** (2026-12-31, on the publisher's eight nodes,
with the publisher's configurations): split-mode start (2 min 46 s from stopped, ending
with the router answering), split-mode stop (no container left on any of the eight nodes),
normal-mode start from a running split setup (ready after about 100 s, router and prefill
instance gone, KV pool 5,217,344 tokens per rank), the return to split mode, and `status`.
In both modes a correct API key was accepted and a wrong or missing key was refused.
One request with a 32k-token prompt, sent while another stream was generating, was
prefilled on the prefill instance and restored on the decode instance, and was answered
correctly.
- More than 8 concurrent requests, long soaks, prompts above 200k tokens, images and
  tools through the router, KV compression, RDMA transport for the pool, and a full disk
  cache.
- Other models. The NemoChonk core is the only one this was run with; a core with a
  different draft setting or cache page size needs its own measurement.

## Technical references in the Flare source

`docs/gpu-prefix-cache.md` (checkpoints), `docs/prefix-cache-offload.md` (disk tier,
pool, restore rules), `selene-manager/README.md` and `PROTOCOL.md` (pool manager),
`selene/src/levels.rs` (initial transfer-rate estimates used to decide on a restore).
