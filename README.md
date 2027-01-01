# Flare with split prefill/decode on 8x DGX Spark (GB10)

Eight DGX Spark nodes run one Flare core as two instances: four nodes generate (the
decode instance), four prefill long prompts (the prefill instance), and a shared
prefix-cache pool hands prompts from one to the other. Generation keeps its speed while
new long prompts are processed elsewhere.

This branch holds that split setup only. It is optional and needs eight nodes: a
standalone cluster of four nodes uses the standard 4-node deployment described on the
[model card](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4#run--4-node-launch),
with example files in
[`deployments/gb10-tp4-standalone`](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4/tree/main/deployments/gb10-tp4-standalone).
The start scripts here start two instances of four nodes each and a pool manager.

- **Guide (how it works, setup, operating, limits):**
  [disaggregated/prefill-decode-disaggregation.md](disaggregated/prefill-decode-disaggregation.md)
- **The same files on Hugging Face**, with the prebuilt pool manager:
  [`deployments/gb10-tp4-prefill-decode`](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4/tree/main/deployments/gb10-tp4-prefill-decode)
- **Model card and downloads** (signed core, Flare runtime binary for Linux aarch64,
  benchmarks): [huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4)

## Contents

| File | Purpose |
|---|---|
| `disaggregated/manage-model-pd.sh` | Split mode on 8 nodes: `./manage-model-pd.sh start 7 0` |
| `disaggregated/manage-model.sh` | Normal mode on the 4 decode nodes, with the same scripts: `./manage-model.sh start 7 0` |
| `disaggregated/pd-lib.sh`, `disaggregated/pd-stack.sh` | Start, stop and status logic; pool manager start |
| `disaggregated/pd_router.py` | Router on the public API port |
| `disaggregated/launcher/manage-flare-model.sh` | Launcher, with the cache-directory mount for split mode |
| `disaggregated/models/` | Example configurations: normal, decode, prefill |
| `disaggregated/prefill-decode-disaggregation.md` | The guide |
| `selene-manager/` | Source of the pool manager; the prebuilt program for Linux aarch64 is in the Hugging Face folder |

Both modes serve the same API address and enforce the same API key.

## How it attaches to Flare

Both instances reach the pool through Flare's existing `--prefix-cache-pool <POOL_HOST>:9400`
option; no other runtime setting differs from the normal-mode configuration. Checkpoints
stay in GPU memory and are handed over from there.

The pool manager is Flare's `selene` program with one change in `selene-manager/` (on this
branch): a long checkpoint is sent to the requesting instance in windows instead of
reserving room for the whole chain, so prompts of any length are handed over. The prebuilt
`selene-linux-aarch64` in the Hugging Face folder is built from this branch; the scripts in
`disaggregated/` start it with 1 GiB of memory and 1 GiB of staging.

## Result

Streams that are generating keep their speed while new long prompts are prefilled on the
other instance. Each row is one run (2026-12-31, NemoChonk-Flash-422B-A24B core; each
stream generates 4,000 tokens of code with reasoning off). The rows without continuous
prefill were measured with new 32k-token prompts offered one at a time. The two rows with
continuous prefill sent fresh 100k-token prompts to the decode instance directly for the
whole window, two in flight, so that prefill occupies it continuously (with seven
streams, one at a time in the eighth request slot).

| Streams | Generating | New prompts prefilled on | Per stream | Together |
|---|---|---|---|---|
| 4 | code, reasoning off | nowhere | 51.1 tok/s | 189 tok/s |
| 4 | code, reasoning off | prefill instance | 50.9 tok/s | 191 tok/s |
| 4 | code, reasoning off | decode instance, continuous prefill | 4.7 tok/s | 14.7 tok/s |
| 7 | code, reasoning off | decode instance, continuous prefill in the eighth slot | 8.4 tok/s | 51 tok/s |
| 8 | code, reasoning off | nowhere | 39.7 tok/s | 265 tok/s |
| 8 | code, reasoning off | prefill instance | 38.7 tok/s | 273 tok/s |
| 8 | prose, reasoning on | prefill instance | 23.3 tok/s | 174 tok/s |

With one instance, new prompts are prefilled on the same instance as the generating
streams and slow them down while the instance prefills continuously: to 4.7 tok/s per
stream for four streams and to 8.4 for seven, which ran at 40.0 with no other traffic.
With two instances they are computed elsewhere and handed over, so the generating streams
run close to the speed they have with no other traffic. A single request on an idle
service is served as in normal mode. The guide states the loads of the two measurements
and a single run that gave a lower figure.

## What this branch changes or adds

Relative to the release branch `nemochonk-gb10-tp4` the runtime crates (`helios/`, `selene/`,
`flare-cli/`, `eos/`) are unchanged and the runtime binary for Linux aarch64 is the same
for the 4-node launch and the split setup. Two things differ:

**Pool manager (`selene-manager/`, 6 files, +655/-64; 48 lines outside tests and docs)**

| File | Change |
|---|---|
| `src/pool/claims.rs` | A claim on a checkpoint held by the other instance no longer fails `NoWindows` when it does not fit `--staging`: the whole chain is still reserved when it fits, otherwise the checkpoint is sent through the existing window path. `reserved_bytes` reports the chain size for GPU sources; the size checks in `grant()` use that bound; a claim is refused before any request only if even its largest window cannot be allocated. |
| `src/pool/windows.rs` | `largest_window_bytes()` helper and unit test. |
| `src/pool/core.rs` | Staging warning text and doc comment. |
| `PROTOCOL.md` | Sections 5, 6 and 7.5 and the axioms follow the streaming fallback. |
| `tests/pool_claims.rs`, `tests/support/pool.rs` | `c20` rewritten from a refusal test into a streaming-success test; `c20b` to `c20f` added (streamed GPU-source claim larger than staging, source failure midway, cancellation, two concurrent streamed claims, staging held by another claim). |

The prebuilt `pool-manager/selene-linux-aarch64` in the Hugging Face folder is built from
these sources (sha256 `4f2b31ef232462c304acdbefce97fd57836f30327bfa92cd3895afade4dc4bd0`).

**Split setup (`disaggregated/`, new on this branch)**

| File | Role |
|---|---|
| `manage-model-pd.sh` | Start, stop, restart, status of manager, both instances and router |
| `manage-model.sh` | Normal-mode wrapper; leaves split mode first |
| `pd-lib.sh` | Split orchestration: config files, hosts, start order, node checks, manager, router, status |
| `pd-stack.sh` | Pool manager start: memory only (1 GiB memory, 1 GiB staging), port checks, optional disk store via `PD_POOL_NVME` |
| `pd_router.py` | Router on the public API port: pre-warms long prompts on the prefill instance while the decode instance is busy (busy = free slots below its concurrency), waits for the handover, relays to the decode engine |
| `launcher/manage-flare-model.sh` | Example copy of the launcher that starts the rank containers |
| `models/*.env.example` | Example configurations for normal mode, the decode instance and the prefill instance |
| `prefill-decode-disaggregation.md` | The guide |

Nothing else differs from the release branch. The Flare source is under the Apache License
2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); the model's license is stated on its card.

## Status

The published start scripts were run on the publisher's own eight nodes on 2026-12-31 and
2027-01-01: split-mode start and stop, normal-mode start from a running split setup, and
the return to split mode. With the example settings, fresh prompts of 1k to 450k tokens
were handed over on first send and answered correctly (2 to 154 s), and the instances
wrote almost nothing to disk. The guide was not followed from a fresh installation, and
the example configurations were not run with other values. The guide lists what was
measured and what was not.
