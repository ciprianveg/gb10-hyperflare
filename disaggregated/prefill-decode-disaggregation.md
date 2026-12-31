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

**One instance under continuous prefill.** The same kind of streams, with prefill occupying
the whole window on the instance they run on. Fresh 100k-token prompts are sent to the
decode instance directly from 3 s after the start until the last stream finishes: with four
streams two are in flight at all times; with seven streams one at a time, in the eighth
request slot. Seven streams with no other traffic ran at 40.0 tok/s each (37.2 to 42.5,
249 tok/s together).

| Streams | New prompts fully prefilled in the window | Per stream | All streams together | Window |
|---|---|---|---|---|
| 4 | 29 (about 3,130 tok/s of prompt over the window) | 4.7 tok/s (4.3 to 5.3) | 14.7 tok/s | 927 s |
| 7 | 13 (about 2,680 tok/s of prompt over the window) | 8.4 tok/s (8.0 to 8.9) | 51.1 tok/s | 485 s |

**Reading the two tables together.** While the prefill instance processes the new prompts,
every stream keeps the speed it has when nothing else is happening: 50.9 against 51.1
tok/s for four streams, 38.7 against 39.7 for eight, 23.3 against 23.1 for prose with
reasoning on. On one instance, prefill work takes compute away from the streams: to
4.7 tok/s each for four streams and 8.4 each for seven, against 40.0 for seven streams with
no other traffic. An earlier run with a lighter load on one instance (32k prompts offered
one at a time) gave 13.9 and 31.0 tok/s per stream for 4 and 8 streams.

The instance serves 8 requests at most, so with eight generating streams a prompt to be
prefilled has no free slot and waits; continuous prefill with eight generating streams
was not measured.

The tables were not measured under the same load. The prefill-instance rows carry the
32k prompts offered one at a time; they were not repeated with the continuous 100k load.
One run of four streams with that continuous load sent through the router gave 40.5 tok/s
per stream (34.8 to 49.6), below the 50.9 of the table; it was not repeated.

Every new prompt sent through the router in the runs of the first table was handed over
to the decode instance instead of being computed there (7, 4 and 4 prompts). The together
figures of eight streams differ by 8 to 9 tok/s between rows of the first table (265 and
273 tok/s; 183 and 174), which is within the spread between repeated runs of the same
measurement (45.1 to 47.0 tok/s for one prose stream).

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
no longer interrupts generation. Benchmarks that send one request at a time (RigMark,
for example) therefore show the same results as in normal mode.

**It costs nothing on the decode instance.** Started with the pool only, as in this
guide, the decode instance keeps a KV pool of 4.97 million tokens per rank, the same as
with a disk cache (4.96 million), and changes neither generation speed nor prefill speed
(measured with the disk cache: 47.0 against 46.8 tok/s for one stream, equal prefill
times).

## How it works

Flare has no separate prefill-only or decode-only server mode. The setup combines three
things that the runtime already provides, plus a small router.

**1. Prefix-cache checkpoints.** For every prompt, Flare can keep the computed KV of the
prompt as a checkpoint in GPU memory, taken at the end of the prompt. If the same prompt
arrives again, the checkpoint is restored and only the new tokens are computed.

**2. Handover to a second instance.** The prefill instance also writes its checkpoints to
a directory on the local disk of every rank node and registers them with a **pool
manager** (the `selene` program of the Flare source tree). When the
decode instance receives a prompt it does not have, it looks the prompt up in the pool,
and the instance that holds the checkpoint sends it over the network. The decode instance
then restores it instead of computing the prompt again.

- Rank nodes on separate hosts cannot keep checkpoints in host memory, and an instance
  can hand a checkpoint to the pool only from a local record file. The prefill instance
  therefore needs a local-disk cache directory on every rank node. The decode instance
  only restores from the pool: it keeps what it receives in GPU memory and writes
  nothing to disk.
- The data goes directly from the holding instance to the requesting one, over TCP (the
  manager's port plus one). The manager only keeps the index and grants the transfers. A
  checkpoint is sent in windows, so the manager needs room for a small part of it at a
  time: a prompt of 800k tokens (about 27 GiB) is handed over like one of 1k.
- Both instances compress checkpoints on the CPU (`--lossless-kv-compression cpu`)
  before they are stored, which reduces what the prefill instance writes to disk by
  about a third. It reserves no GPU memory and did not change the time of long prompts
  in the runs made (see "What was verified").
- The pool manager runs in memory only and writes nothing to disk. A checkpoint that fits
  in its memory (16 GiB holds one of about 400k tokens) is kept there too; a larger one
  stays on the local cache disks of the instance that prefilled the prompt, until that
  cache drops it or the instance restarts.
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
3. It waits 0.5 s, and then until the prefill instance has nothing left to hand to
   the pool. For short prompts it waits at most 3 s in total; for long prompts the
   maximum grows with the prompt length.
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
- On every rank node of the prefill instance: a directory on **local** disk (NVMe, not
  network storage) for the cache, with a size limit of 60 GiB in the example. The prefill
  instance writes each prompt there once per node: about 1.55 GiB per node for a
  450k-token prompt with checkpoint compression on (2.4 GiB without it). The decode
  instance needs no cache directory in this setup.
- On the pool manager's host: 18 GiB free in `/dev/shm` (16 GiB of memory and 2 GiB of
  staging in the example) and `selene` (see step 1). The manager has no disk store and
  writes nothing to disk. To add one, set `PD_POOL_NVME` (for example `128G`) before the
  start; every handed-over checkpoint is then written to it once, and the store starts
  empty at every manager start.
- The host where you run the start scripts must reach the head nodes of both instances
  over SSH without a password, as for the 4-node setup.

**Where the manager runs matters.** Its 18 GiB of shared memory sit on its host, and an
instance sizes its KV pool by its smallest rank. Put it on a node of the **prefill**
instance, whose pool only needs to hold prompts being prefilled. With the manager on a
prefill node the decode instance keeps a KV pool of 4,964,352 tokens per rank; on a decode
node it had 3,244,032. The prefill instance had room for 2.68 million tokens per rank with
the manager taking 18 GiB of its node, and for 0.85 million with 34 GiB.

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
(check it with the published SHA-256), or build it from the source tree of the runtime
binary (on this branch), which needs Rust 1.88 or newer and `protoc`. A manager built from
a different version of that source is refused when an instance connects:

```sh
cd selene-manager            # of the source tree; it uses ../eos and ../selene
cargo build --release --locked
# result: target/release/selene
```

The prebuilt program in the Hugging Face folder is the version that sends checkpoints in
windows. A manager built from an older source tree keeps room for the whole checkpoint and
hands over prompts of up to about 300k tokens.

Put the program on the manager host (a node of the prefill instance) at
`~/flare-pd/selene` and make it executable.

### 2. Configure the three instances

Copy the three files from `models/` next to the start scripts (into `models/`) and save
each without `.example`. Replace every `<PLACEHOLDER>`; the values are the ones of the
4-node setup, with these differences:

- **`<MODEL>.env`** (normal mode): unchanged from the 4-node setup. The four nodes are
  the decode instance. Its port (5001) is the public API port in both modes.
- **`<MODEL>-DECODE.env`**: the same, plus `FLARE_PORT="5003"` (the engine's own port
  behind the router) and
  `FLARE_EXTRA_ARGS="--prefix-cache-pool <POOL_HOST>:9400 --lossless-kv-compression cpu"`. It
  then restores from the pool and keeps what it receives in GPU memory, without writing
  to disk. To keep its checkpoints on disk as well, add
  `FLARE_PREFIX_CACHE_DIR="<LOCAL_CACHE_DIR>"` and the two `--prefix-cache-disk`
  arguments of the prefill configuration: its four nodes then write every checkpoint they
  hold to disk, and a follow-up request whose earlier turns have left GPU memory is
  restored from disk instead of being computed again.
- **`<MODEL>-PREFILL.env`**: a copy of the decode configuration for four **other** nodes,
  with its own `FLARE_HOSTS` and `FLARE_HEAD`, `FLARE_PORT="5001"`, a different
  rendezvous port (29962 in the example), and its own state directories (they must not be
  shared with the decode instance). Keep the cache directory setting and the pool address.

`<LOCAL_CACHE_DIR>` must be the same path on every rank node of the prefill instance, on
local disk; create it on those four nodes. `<POOL_HOST>` is the manager host. The launcher starts the containers of an
instance with a cache directory with Docker's default syscall filter switched off, because
that filter blocks the calls the cache store makes.

### 3. Start

From the host that reaches all nodes over SSH:

```sh
./manage-model-pd.sh start 7 0
```

The two arguments are the draft setting of the 4-node setup. This starts, in this order:
the pool manager if it is not running, the decode instance, the prefill instance and the
router. It takes about three minutes. Before starting, it checks that each node has no
container and no GPU process left and enough memory free (100 GiB, less the pool manager's
share on its own node).

The launcher mounts two storage directories into every container. Set both before
starting, on the host where you run the scripts (or in the configuration files):

- `FLARE_MODELS11_MOUNT_SRC`: the directory that holds the core. It is mounted as
  `/models11` in the containers, and the example configurations refer to it as
  `/models11/flare-cores/...`.
- `FLARE_MODELS2B_MOUNT_SRC`: mounted as `/models2b`. This core does not use it; any
  existing directory of the 4-node setup will do.

If one of them does not exist on a node, the launcher stops before starting anything and
names the missing path.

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

## Limits

- **Prompt size.** Prompts are handed over when they first arrive and answered correctly
  at every length tested: 1k, 100k, 300k, 400k, 450k and 800k tokens, each sent once and
  served entirely from the pool. Through the router they took 2, 31, 99, 139, 161 and 308 s.
  The prefill clusters compute at about 3,600 tokens/s (3,200 at 400k), and the handover
  adds about 10 to 15 s to a 400k or 450k prompt.
- **Repeated prompts.** A long prompt sent again while the decode instance is idle is
  served at once. When the router pre-warms (the decode instance is busy, or the request
  carries `X-PD-Warm: always`), a repeated 450k-token prompt was prefilled again on the
  prefill instance and took 158 s, about as long as a first send.
- **How long a handed-over checkpoint stays available.** One that fits in the pool
  manager's memory is kept until the manager restarts. A larger one stays only while the
  prefill instance keeps it in its local cache (60 GiB per node in the example); after
  that the prompt is computed again when it is sent.
- **Prompts sent at once.** Of four long prompts sent together through the router, three were
  handed over in the runs made; the fourth was computed on the decode instance.

## What was verified

The published start scripts were run on the publisher's eight nodes: split-mode start and
stop, the pool manager start, normal-mode start from a running split setup, the return to
split mode, and `status`. In both modes a correct API key was accepted and a wrong or
missing key was refused. Prompts prefilled on the prefill instance were restored on the
decode instance and answered correctly: fresh prompts of 1k, 100k, 300k, 400k, 450k and
800k tokens, each sent once through the router. A needle test with four code words in one
450k-token text (at 10, 40, 65 and 90% of its length) found all four, on a first send and
on three repeat sends.

Speeds measured on the same setup: prefill about 3,600 tokens/s on either instance for
prompts of 32k to 200k tokens and 3,200 at 400k; generation through the router 46 tok/s
for one stream, 32 to 35 tok/s per stream for four (125 together) and 24 to 26 per stream
for eight (184 together), and 43 tok/s for one stream after a 450k-token prompt.

The pool manager ran in memory only (16 GiB of memory, 2 GiB of staging). During the
prompt tests each of the eight nodes wrote about 36.5 GiB to its own local cache disk, the
pool manager's node as much as the others: the manager itself wrote nothing. With a disk
store of the previous kind it had written 109 GiB after a similar set of prompts. With
the decode instance started with the pool only, its four nodes wrote less than 0.2 GiB
each while two 450k prompts were prefilled and handed over; the prefill nodes wrote 4.8 GiB
each. In that run the decode instance kept 4.97 million tokens per rank, a repeated
450k prompt was answered at once, and the second turn of a conversation with a
100k-token context was answered in 1 s from memory.

With checkpoint compression on for both instances, the prefill nodes wrote 3.1 GiB
each in that test instead of 4.8 GiB. Fresh prompts of 100k, 300k, 450k and 800k tokens
were handed over on first send in 31, 100, 156 and 309 s, against 31, 99, 161 and 308 s
without compression, and answered correctly. Generation ran at 49 tok/s for one stream
(46 without). Eight streams together ran at 173, 178 and 204 tok/s in three runs with
compression and at 184 in one run without, so no difference is visible beyond the spread
between runs. The token pools were
4.98 and 2.74 million tokens per rank (4.97 and 2.73 without).

## Technical references in the Flare source

`docs/gpu-prefix-cache.md` (checkpoints), `docs/prefix-cache-offload.md` (disk tier,
pool, restore rules), `selene-manager/README.md` and `PROTOCOL.md` (pool manager),
`selene/src/levels.rs` (initial transfer-rate estimates used to decide on a restore).
