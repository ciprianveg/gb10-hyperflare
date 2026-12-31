# Flare with split prefill/decode on 8x DGX Spark (GB10)

Eight DGX Spark nodes run one Flare core as two instances: four nodes generate, four
prefill long prompts, and a shared prefix-cache pool hands prompts from one to the other.
Generation keeps its speed while new long prompts are processed elsewhere.

- **Guide (how it works, setup, operating, limits):** [prefill-decode-disaggregation.md](prefill-decode-disaggregation.md)
- **Model card and downloads** (signed core, Flare runtime binary for Linux aarch64,
  benchmarks): [huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4)
- **This kit on Hugging Face**, with the prebuilt pool manager:
  [`deployments/gb10-tp4-prefill-decode/`](https://huggingface.co/ciprianv/nemochonk-flash-422b-a24b-flare-gb10-tp4/tree/main/deployments/gb10-tp4-prefill-decode)
- **4-node setup of the same core:** [README.md](../README.md), [packaging/nemochonk-tp4](../packaging/nemochonk-tp4)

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

## Status

Built and measured on 2026-12-31 with the NemoChonk-Flash-422B-A24B core on the
publisher's own eight nodes. The guide was not followed from a fresh installation.
Results, costs and open limits are in the guide.
