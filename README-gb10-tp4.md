# NemoChonk-Flash-422B-A24B — GB10 TP4 export and launch notes

This branch holds the serving source of the runtime binary used for the
NemoChonk-Flash-422B-A24B (Mistral 5 Flash Preview) GB10 TP4 core, together with
the pieces needed to reproduce the export and to launch it:

| Path | Contents |
|---|---|
| `README.md` | model card (mirrored on the Hugging Face repository) |
| `recipes/hyperflare-blackwell-recipes/` | snapshot of the `hyperflare_recipes` package (with its `LICENSE`, `NOTICE` and `pyproject.toml`) that the core was exported with: upstream `local-inference-lab/hyperflare-blackwell-recipes` at commit `d26b37ab4b4f602905a3297703b22435f5eccb05`. Only the `mistral5` recipe is used here. |
| `packaging/nemochonk-tp4/` | example launch files with placeholders instead of local paths and keys, and `game-bench-thinking-none.sh` (reproduces the Snake-game coding benchmark with reasoning off) |
| `benchmarks/rigmark/` | RigMark protocol 1.3.0 receipt, share card, metadata and the command used for the published performance cells |

On this branch (`disaggregated-gb10`) the same core can also run as the optional
split prefill/decode setup for eight nodes, described in [README.md](README.md)
and [disaggregated/prefill-decode-disaggregation.md](disaggregated/prefill-decode-disaggregation.md).

The serving source in this branch is identical to branch `glm54-gb10-tp8`
(tag `glm54-tp8-v2`); the runtime binary is shared with the GLM-5.4 GB10 release
(sha256 `91249f8755a68754d8084564c018dde6ee6a71b6572fb3dda4fa78262d490963`).

## Reproducing the code-generation benchmark

`packaging/nemochonk-tp4/game-bench-thinking-none.sh` runs the Snake-game coding
benchmark with reasoning off (`reasoning_effort: none`) against a running server
and prints per-stream and aggregate token rates. The first argument is the number
of concurrent streams (1 to 8):

```sh
BASE_URL=http://HEAD_IP:8000/v1 API_KEY=YOUR_KEY \
  packaging/nemochonk-tp4/game-bench-thinking-none.sh 8
```

Optional environment: `MAX_TOKENS` (default 4000), `SEED` (default 500),
`MODEL` (default `NemoChonk-Flash-422B-A24B-Preview`). `API_KEY` may be omitted
when the server has no key.

## Hardware and software assumed

- 4x NVIDIA DGX Spark (GB10, SM121), one rank per node, connected by a dual-rail
  RoCE fabric; every rank must see the same number of rails.
- The `flare` runtime binary from the release installed on every node.
- Python 3.12 with PyTorch, FlashInfer and the other dependencies the recipes
  import (the recipes' own qualification instructions list them).
- A shared directory visible from all four nodes with the same path, holding the
  core cache where the export stages its payloads. All ranks must be able to
  create, rename and hard-link files there as the same user.

## Export command

Run on the rank-0 node, detached, with the four nodes otherwise idle. Paths below
are placeholders.

```sh
PYTHONPATH="$ROOT/selector:$ROOT/python:$ROOT/source:$ROOT/recipes" \
python -B -u -m hyperflare_recipes.cli export nemochonk-flash \
  --config "$ROOT/config.toml" \
  --gpus 0 --ranks 4 --rendezvous HEAD_IP:29941 \
  --checkpoint-token-file "$ROOT/rendezvous.token" \
  --max-concurrency 8 --image-concurrency 4 \
  --prefill-chunk-size 16384 \
  --mtp-draft-tokens 7 --speculative-token-capacity 128 --include-no-mtp \
  --gdp-quantization mxfp8 --draft-head-quantization mxfp8 --dense-quantization mxfp8 \
  --no-context-parallel \
  --autotune-effort default --compile-workers 1 --verbose --no-gpu-kv-codec
```

The three peer nodes join the same rendezvous with
`hyperflare_recipes.cli join HEAD_IP:29941 --rank N --ranks 4 --gpu 0`.

What the options choose:

| Option | Effect |
|---|---|
| `--prefill-chunk-size 16384` | prompts are processed 16,384 tokens at a time |
| `--gdp-quantization mxfp8` | grouped-dot-product attention projections to MXFP8 |
| `--dense-quantization mxfp8` | dense feed-forward, shared experts, latent down/up and part of the sparse attention to MXFP8 |
| `--draft-head-quantization mxfp8` | a separate MXFP8 vocabulary head for drafter proposals |
| `--mtp-draft-tokens 7 --speculative-token-capacity 128 --include-no-mtp` | drafter widths 1–5 and 8; serve with 0, 3 or 7 draft tokens |
| `--no-context-parallel` | each rank holds the full context; no KV split across ranks |
| `--max-concurrency 8 --image-concurrency 4` | 8 concurrent requests, 4 when images are attached |
| `--no-gpu-kv-codec` | no lossless KV compression codec and no reserved SM partition for it |

Not used, and why:

- `--lm-head-quantization bf12` (lossless vocabulary-layer packing) fails to
  prepare at this recipes commit with the b12x kernel sources shipped in this
  tree (the packed row index and value list disagree); it needs matched sources.
- `--native-dense-activations` changes the numerics of small-batch dense
  projections; it was left off.

## After the export

1. Sign the development-signed core with your production publisher
   (`ignition sign`), then verify it:
   `flare inspect --json --publisher-keys <publisher.json> <signed-core>`.
   Expect 4 ranks, context 1,048,576, prefill chunk 16,384, concurrency 8,
   speculation widths 1, 2, 3, 4, 5, 8.
2. Publish the signed core files (`model.safetensors`, `deployments/**`,
   `weights/tp4/**`) with `publisher.json`, the runtime binary and the card.
3. Serve as described in `README.md`, or adapt the example launch files in
   `packaging/nemochonk-tp4/`.

## Operational notes

- If the peer nodes run the same user under a different numeric user ID than
  rank 0, the exporter's hard-link step can be refused (`Operation not permitted`)
  on peers while rank 0 passes. Make the account IDs consistent, or relax
  `fs.protected_hardlinks` on the peers for the export window and restore it
  afterwards.
- Put the Triton cache on a writable per-node directory
  (`TRITON_CACHE_DIR`) when the default cache location is not writable.
- The peer-to-rank-0 payload transfer is the slowest step: about 200 GB for this
  core. It was measured at 1.8 to 2.0 Gbit/s over eight TCP streams, about 17 minutes
  in total, on a link rated at 1 Gbit/s per rail.
- When a core with the same weights already exists in the cache, the export reuses
  its weight payloads: a re-export that changes only execution graphs took 18 minutes,
  against 45 minutes when every payload is written.
