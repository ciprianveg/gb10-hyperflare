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
The start scripts here need a second instance and a pool manager and cannot start with
four nodes.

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

Both modes serve the same API address and enforce the same API key.

## Result

Streams that are generating keep their speed while new long prompts are prefilled on the
other instance. Each row is one run (2026-12-31, NemoChonk-Flash-422B-A24B core, 4,000
tokens of code per stream, reasoning off). The first six rows were measured with new
32k-token prompts offered one at a time; the last two with fresh 100k-token prompts sent to the decode instance directly for the whole
window, so that prefill occupies it continuously (with seven streams, one at a time in the
eighth request slot; seven streams with no other traffic ran at 40.0 tok/s per stream) (tokens of code per stream, reasoning off). The first six rows were measured with new
32k-token prompts offered one at a time; the last two with fresh 100k-token prompts sent
to the decode instance directly, two in flight for the whole window, so that prefill
occupies it continuously:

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
run close to the speed they have with no other traffic. The guide states the loads of the
two measurements and a single run that gave a lower figure. A single request on an idle
service is not faster.

## What this branch holds

- `disaggregated/`: the start scripts, the router, the launcher with the cache-directory
  mount, the example configurations and the guide.
- Everything else is the Flare source tree of the release branch
  [`nemochonk-gb10-tp4`](https://github.com/ciprianveg/gb10-hyperflare/tree/nemochonk-gb10-tp4),
  unchanged. It is the source of the runtime binary for Linux aarch64 published with the
  model, and of the pool manager. The Flare source is under the Apache License 2.0
  ([LICENSE](LICENSE), [NOTICE](NOTICE)); the model's license is stated on its card.
- The model card, the signed core and the benchmarks are on the
  [model repository on Hugging Face](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4)
  and on the release branch, not on this branch.

## Status

The published start scripts were run on the publisher's own eight nodes on 2026-12-31:
split-mode start and stop, normal-mode start from a running split setup, and the return
to split mode. The guide was not followed from a fresh installation, and the example
configurations were not run with other values. Costs, open limits and what was not
tested are in the guide.
