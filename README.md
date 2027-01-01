# Flare with split prefill/decode on 16x DGX Spark (GB10) — GLM-5.4-MXFP4-FP8 (TP8)

Sixteen DGX Spark nodes run one Flare core as two instances: eight nodes generate (the
decode instance), eight prefill long prompts (the prefill instance), and a shared
prefix-cache pool hands prompts from one to the other. Generation keeps its speed while
new long prompts are processed elsewhere.

This branch holds that split setup for the GLM-5.4-MXFP4-FP8 TP8 core
(`gb10-tp8-202612291738`). It is optional and needs sixteen nodes: for one 8-node cluster
use the 8-node launch described on the
[model card](https://huggingface.co/ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8). The start
scripts here start two instances of eight nodes each and a pool manager.

- **Guide (how it works, setup, operating, limits):**
  [disaggregated/prefill-decode-disaggregation.md](disaggregated/prefill-decode-disaggregation.md)
- **The same files on Hugging Face**, with the prebuilt pool manager:
  `deployments/gb10-tp8-prefill-decode` of
  [huggingface.co/ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8](https://huggingface.co/ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8/tree/main/deployments/gb10-tp8-prefill-decode)
- **Model card and downloads** (signed core, Flare runtime binary for Linux aarch64,
  benchmarks): [huggingface.co/ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8](https://huggingface.co/ciprianv/glm-5.4-mxfp4-fp8-flare-gb10-tp8)

## Contents

| File | Purpose |
|---|---|
| `disaggregated/glm54-pd.sh` | Split mode on 16 nodes: `./glm54-pd.sh start 6 0`, `stop [--all]`, `restart`, `status` |
| `disaggregated/manage-model.sh` | Normal mode on the 8 decode nodes: `./manage-model.sh start 6 0` |
| `disaggregated/pd-lib.sh`, `disaggregated/pd-stack.sh` | Start, stop and status logic; pool manager start |
| `disaggregated/pd_router.py` | Router on the public API port |
| `disaggregated/launcher/manage-flare-model.sh` | Launcher with the cache-directory mount for split mode |
| `disaggregated/models/` | Example configurations: normal, decode, prefill |
| `disaggregated/prefill-decode-disaggregation.md` | The guide |
| `selene-manager/` | Source of the pool manager (this branch sends long checkpoints in windows); the prebuilt program for Linux aarch64 is in the Hugging Face folder |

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

Measured on 2027-01-01 with the GLM-5.4-MXFP4-FP8 TP8 core, single runs:

| Check | Result |
|---|---|
| Fresh 4k to 400k-token prompts through the router (`X-PD-Warm: always`) | served in full from the pool, answered correctly (5 to 401 s) |
| Two needles in a 400k-token text | both found |
| Repeated 32k prompt | 0.7 s idle, 1.7 s while the decode instance was busy |
| Game bench, 3 streams (Snake prompt, temperature 0, reasoning low, 5,000 new tokens; the instance serves 4 requests at most), alone | 31.3 to 32.0 tok/s each, 94 tok/s together |
| Same, while fresh 100k prompts are prefilled on the decode instance itself (4th slot) | 3.1 to 3.2 tok/s each, 8 tok/s together |
| Same, while a fresh 100k prompt is prefilled on the prefill instance | 30.1 to 31.6 tok/s each, 88 tok/s together; prompt handed over in 99 s, answer correct |
| Disk writing | negligible: 0.00 to 0.06 GiB per prefill node per prompt; 0.014 to 0.18 GiB per decode node over a 5-minute test; pool manager none |
| Token pools per rank | decode 1.09 million, prefill 1.06 million |

A single request on an idle service is served as in 8-node mode: it is computed on the
decode instance. The guide states the loads and limits.

## What this branch changes or adds

Relative to the release branch `glm54-gb10-tp8` the runtime crates (`helios/`, `selene/`,
`flare-cli/`, `eos/`) are unchanged and the runtime binary for Linux aarch64 is the same
for the 8-node launch and the split setup. Two things differ:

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
| `glm54-pd.sh` | Start, stop (`--all`), restart, status of manager, both instances and router |
| `manage-model.sh`, `manage-model-pd.sh` | Normal-mode and split-mode wrappers |
| `pd-lib.sh` | Split orchestration: config files, hosts, start order, node checks, manager, router, status |
| `pd-stack.sh` | Pool manager start: memory only (1 GiB memory, 1 GiB staging), port checks |
| `pd_router.py` | Router on the public API port: pre-warms long prompts on the prefill instance while the decode instance is busy (busy = free slots below its concurrency), waits for the handover, relays to the decode engine |
| `launcher/manage-flare-model.sh` | Example copy of the launcher that starts the rank containers |
| `models/*.env.example` | Example configurations for normal mode, the decode instance and the prefill instance |
| `prefill-decode-disaggregation.md` | The guide |

Nothing else differs from the release branch. The Flare source is under the Apache License
2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); the model's license is stated on its card.

## Status

The scripts were run on the publisher's own sixteen nodes on 2027-01-01: split-mode start
and stop, the pool manager start, the router fixes for a 4-slot decode instance, and the
prompt tests above. The guide was not followed from a fresh installation, and the example
configurations were not run with other values. The guide lists what was measured and what
was not.
