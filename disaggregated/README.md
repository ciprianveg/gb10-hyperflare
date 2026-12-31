# Flare with split prefill/decode on 8x DGX Spark (GB10)

> **Optional setup for eight nodes; not for a standalone cluster.** A 4-node cluster uses
> the standard 4-node deployment (section "Run — 4-node launch" of the model card; example
> files in `deployments/gb10-tp4-standalone` on Hugging Face). The start scripts in this
> folder need a second instance and a pool manager and cannot start with four nodes.

Eight DGX Spark nodes run one Flare core as two instances: four nodes generate, four
prefill long prompts, and a shared prefix-cache pool hands prompts from one to the other.
Generation keeps its speed while new long prompts are processed elsewhere.

- **Guide (how it works, setup, operating, limits):** [prefill-decode-disaggregation.md](prefill-decode-disaggregation.md)
- **Model card and downloads** (signed core, Flare runtime binary for Linux aarch64,
  benchmarks): [huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4)
- **This kit on Hugging Face**, with the prebuilt pool manager:
  [`deployments/gb10-tp4-prefill-decode/`](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4/tree/main/deployments/gb10-tp4-prefill-decode)
- **Standalone 4-node cluster (the standard deployment):** section "Run — 4-node launch" of [README.md](../README.md#run--4-node-launch); example files in [packaging/nemochonk-tp4](../packaging/nemochonk-tp4), on Hugging Face in `deployments/gb10-tp4-standalone`

## Contents

| File | Purpose |
|---|---|
| `manage-model.sh` | Normal mode on 4 nodes: `./manage-model.sh start 7 0` |
| `manage-model-pd.sh` | Split mode on 8 nodes: `./manage-model-pd.sh start 7 0` |
| `pd-lib.sh`, `pd-stack.sh` | Start, stop and status logic; pool manager start |
| `pd_router.py` | Router on the public API port |
| `launcher/manage-flare-model.sh` | Launcher, with the cache-directory mount for split mode |
| `models/` | Example configurations: normal, decode, prefill |

Both modes serve the same API address and enforce the same API key.

The branch is based on the NemoChonk release branch (`nemochonk-gb10-tp4`) and adds
only this folder. The Flare source in this branch is the source of the runtime binary
published with the release, and of the pool manager.

## Result

Streams that are generating keep their speed while new long prompts are prefilled on
the other instance. Each row is one run (2026-12-31, NemoChonk-Flash-422B-A24B core,
4,000 tokens per stream, new 32k-token prompts arriving one after another):

| Streams | Generating | New prompts prefilled on | Per stream | Together |
|---|---|---|---|---|
| 4 | code, reasoning off | nowhere | 51.1 tok/s | 189 tok/s |
| 4 | code, reasoning off | prefill instance | 50.9 tok/s | 191 tok/s |
| 4 | code, reasoning off | decode instance | 13.9 tok/s | 49 tok/s |
| 8 | code, reasoning off | nowhere | 39.7 tok/s | 265 tok/s |
| 8 | code, reasoning off | prefill instance | 38.7 tok/s | 273 tok/s |
| 8 | code, reasoning off | decode instance | 31.0 tok/s | 162 tok/s |
| 8 | prose, reasoning on | prefill instance | 23.3 tok/s | 174 tok/s |

With one instance, the same new prompts are prefilled between the generating streams and
slow them down. With two instances they are computed elsewhere and handed over, so the
generating streams run as if nothing else were happening.

## Status

The published start scripts were run on the publisher's own eight nodes on 2026-12-31:
split-mode start and stop, normal-mode start from a running split setup, and the return
to split mode. The guide was not followed from a fresh installation, and the example
configurations were not run with other values. Costs, open limits and what was not
tested are in the guide.
