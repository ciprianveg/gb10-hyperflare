---
license: mit
base_model: moonshotai/Kimi-K3.1-Pro
draft_model: Inferact/Kimi-K3.1-Pro-DSpark
tags:
- flare
- kimi
- gb10
- sm121
- tp16
- roce
- dgx-spark
library_name: flare
pipeline_tag: text-generation
---

# Kimi-K3.1-Pro — Flare runtime for 16x DGX Spark GB10 (TP16 over RoCE)

Kimi-K3.1-Pro prepared as a Flare runtime core for a 16-node NVIDIA DGX Spark
(GB10 / SM121) cluster serving tensor-parallel 16 over the RoCE fabric.

## Performance

~750 tok/s prefill; 51 tok/s coding.

**Context**: 2.1M tokens total KV capacity — 512K (524,288) tokens per request.

## Runtime binary

Download `flare-linux-aarch64` from this repository and install it as `flare` on
**every one of the 16 nodes** (`chmod +x flare-linux-aarch64 && sudo cp flare-linux-aarch64 /usr/local/bin/flare`).
DGX Spark / GB10 is aarch64. It carries the GB10 TP16 transport customizations
this core requires — upstream flare binaries fail trust verification or
transport connection against this core. The exact serving source this binary was
built from: `github.com/ciprianveg/gb10-hyperflare` branch `k31-gb10-tp16`
(release commit for v3).

## Download

```sh
flare download ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16
```

Run this on ONE node (or all — the package is cached under `~/.cache/flare` and
shared via NFS if your cluster mounts a common models directory).

## Run — 16-node launch

Multi-host serving needs one head command and one peer command per node. On the
HEAD node (the one others connect to), pick a rendezvous port (e.g. 29911):

```sh
flare run ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16 \
  --rank 0 --rendezvous HEAD_IP:29911 --host 0.0.0.0 --port 8000 --gpus 0 --memory-limit=-2G \
  --mtp-draft-tokens 7 --mtp-adaptive-verification
```

On each of the 15 PEER nodes (HEAD_IP = the head node's IP):

```sh
flare run ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16 \
  --rank N --rendezvous HEAD_IP:29911 --gpus 0 --memory-limit=-2G \
  --mtp-draft-tokens 7 --mtp-adaptive-verification
```

with `--rank` 1..15, one rank per node. Rank 0 serves the OpenAI-compatible API
on `:8000`.

### Publisher acceptance (first load)

This core is signed by the **development** signer, not the production key:

- signer: `local-development`
- key fingerprint: `9e5c7111094d757f0fcfeda4a879f69c7b1df23286db8349277845fc8e514ce7`
- profile: `publisher.json` at this repository's root (`--publisher-keys`)

Pass the key once on first load on every node:

```sh
  --publisher-keys publisher.json \
  --dangerously-approve-key 9e5c7111094d757f0fcfeda4a879f69c7b1df23286db8349277845fc8e514ce7 \
  --dangerously-accept-publisher local-development
```

Without those flags flare refuses the core ("core signer is not a configured
publisher").

## Run — optional fixed-NST3 speculation

For a fixed-depth policy, replace the two adaptive flags above with
`--mtp-draft-tokens 3 --no-mtp-adaptive-verification --no-history-drafts` on
every node. Adaptive NST7 is the measured default.

## Optional: local rank staging (faster restarts)

Each node may stage **only its own** rank share (87 GiB) on local NVMe and bind
it over the NFS path, then serve with `--prestaged`:

```sh
# on each node, with the core already downloaded to /models:
cp -a /models/flare-cores/models/Kimi-K3.1-Pro/<core>/weights/tp16/rank-N  /var/lib/flare-stage/rank-N
```

```sh
flare run ciprianv/kimi-k3.1-pro-dspark-flare-gb10-tp16 \
  --rank N --rendezvous HEAD_IP:29911 --gpus 0 --memory-limit=-2G \
  --prestaged --mtp-draft-tokens 7 --mtp-adaptive-verification
```

`--prestaged` means "rank-local cores are already present; verify them instead
of distributing other ranks' files". Without it, a locally staged (or
bind-mounted) rank set can fail the rank handshake with
`Distribute rank cores over CX7: failed to fill whole buffer`. Staged boot on
this cluster measures ~59 s versus ~14 min from NFS.

## Credits

- **Model**: [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (base model) and [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (the DSpark draft/preview checkpoint the speculative preparation builds on).
- **Upstream runtime**: [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (the hyperflare git — the Flare runtime this preparation was built with; our fork carries serving customizations on top).
- **LIL**: local-inference-lab (the recipes/flashinfer ecosystem the preparation pipeline draws from).
