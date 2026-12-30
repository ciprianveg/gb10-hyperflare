#!/bin/bash
# Example wrapper (manageNemoChonkFlare.sh) — NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash) Flare runtime, 4x GB10 TP4 over RoCE.
#
# Current core:  see flare-gb10/models/NemoChonk-Flash-422B-A24B.env (FLARE_CORE). Lineage 2026-12-30:
#                dense MXFP8 + prefill chunk 16384, TP4 no DCP, context 1,048,576, concurrency 8,
#                MXFP8 GDP + draft head, MTP widths 1/2/3/4/5/8 (draft tokens 0/3/7).
# Config:       flare-gb10/models/NemoChonk-Flash-422B-A24B.env
# Endpoint:     http://<HEAD_IP>:<FLARE_PORT>/v1  (see the model config)
# Image:        flare-k31:k31-tp14
#
# Same commands and parameters as manageGlm54Flare.sh:
# Usage: ./manageNemoChonkFlare.sh {start|stop|status|logs|restart|nst|test-api|tool-bench|bench|game-bench|game-bench-no-temp|game-bench-content|content-bench}
#   start [draft] [fixed] - launch all 4 ranks (rank0=.111 head, :5001, api-key)
#   stop                  - remove all 4 containers
#   status                - per-rank container status + last log line + health
#   logs [N] [no-follow]  - tail rank-0 (head) container logs
#   nst [draft] [fixed]   - show/set speculation policy (persisted for next start)
#   restart [draft] [fixed] - stop -> settle -> start -> wait health (up to 3 attempts)
#   test-api              - quick curl sanity (models list + one completion)
#   tool-bench [temp] [effort] [hardmode]
#   bench [pp] [tg] [depth] [runs] [concurrency]
#   game-bench [max_tokens] [effort] [concurrency]   (temp=0)
#   game-bench-no-temp [max_tokens] [effort] [concurrency]
#   game-bench-content [max_tokens]
#   content-bench [kind|all] [max_tokens] [effort]
#
# Model notes: the core fixes sampling (temperature 1, top_p 1, min_p 0.005); temp arguments and
#   reasoning_effort are accepted but ignored by the model. Default draft tokens: 7.
#   bench/tool-bench need an HF-tokenizers file in FLARE_BENCH_TOKENIZER.
#
# Env knobs (caller env wins over config file), prefix NEMO_ (same list as GLM54_ in manageGlm54Flare.sh):
#   PORT API_KEY RENDEZVOUS HEAD MEMORY_LIMIT SCHEDULER_POLICY KV_CACHE_LIMIT MAX_CONCURRENCY
#   ROCE_HCA BENCH_TOKENIZER LADDER_DIR CORE PATCHED NEW_BIN IMAGE TRUST PUBLISHER_KEYS KEYFP
#   PUBLISHER_NAMESPACE API_KEY_FILE API_KEY_FILE_CONTAINER RENDEZVOUS_TOKEN_FILE ROCE_CACHE_DIR
#   EXTRA_ARGS EXTRA_ENV STATE_DIR HISTORY_FLAG DRAFT_TOKENS FIXED_WIDTH
#   TOOL_TIMEOUT TOOL_PARALLEL TOOL_HARDMODE CONCURRENCY="1 2 4"
#   e.g.:  NST_DRAFT=7 NST_FIXED=0 ./manageNemoChonkFlare.sh start
#   or:    ./manageNemoChonkFlare.sh start 7 0

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="${NEMO_MODEL_CFG:-${FLARE_MODEL_CFG:-$ROOT/packaging/nemochonk-tp4/NemoChonk-Flash-422B-A24B.env}}"
if [ ! -f "$CFG" ] && [ "${CFG#/}" = "$CFG" ] && [ -f "$ROOT/$CFG" ]; then
  CFG="$ROOT/$CFG"
fi
if [ ! -f "$CFG" ]; then
  echo "manageNemoChonkFlare: model config not found: $CFG" >&2
  exit 2
fi
export FLARE_MODEL_CFG="$CFG"

_map() { # $1 = caller env var, $2 = FLARE_* target (caller value wins over config file)
  local src="$1" dst="$2"
  if [[ -v "$src" ]]; then
    export "$dst=${!src}"
  fi
}
_map PORT FLARE_PORT
_map API_KEY FLARE_API_KEY
_map RENDEZVOUS FLARE_RENDEZVOUS
_map HEAD FLARE_HEAD
_map MEMORY_LIMIT FLARE_MEMORY_LIMIT
_map SCHEDULER_POLICY FLARE_SCHEDULER_POLICY
_map KV_CACHE_LIMIT FLARE_KV_CACHE_LIMIT
_map MAX_CONCURRENCY FLARE_MAX_CONCURRENCY
_map ROCE_HCA FLARE_ROCE_HCA
_map BENCH_TOKENIZER FLARE_BENCH_TOKENIZER
_map LADDER_DIR FLARE_LADDER_DIR
_map NEMO_CORE FLARE_CORE
_map NEMO_PATCHED FLARE_PATCHED
_map NEMO_NEW_BIN FLARE_NEW_BIN
_map NEMO_IMAGE FLARE_IMAGE
_map NEMO_TRUST FLARE_TRUST
_map NEMO_PUBLISHER_KEYS FLARE_PUBLISHER_KEYS
_map NEMO_KEYFP FLARE_KEYFP
_map NEMO_PUBLISHER_NAMESPACE FLARE_PUBLISHER_NAMESPACE
_map NEMO_API_KEY_FILE FLARE_API_KEY_FILE
_map NEMO_API_KEY_FILE_CONTAINER FLARE_API_KEY_FILE_CONTAINER
_map NEMO_RENDEZVOUS_TOKEN_FILE FLARE_RENDEZVOUS_TOKEN_FILE
_map NEMO_ROCE_CACHE_DIR FLARE_ROCE_CACHE_DIR
_map NEMO_ROCE_HCA FLARE_ROCE_HCA
_map NEMO_KV_CACHE_LIMIT FLARE_KV_CACHE_LIMIT
_map NEMO_MAX_CONCURRENCY FLARE_MAX_CONCURRENCY
_map NEMO_EXTRA_ARGS FLARE_EXTRA_ARGS
_map NEMO_EXTRA_ENV FLARE_EXTRA_ENV
_map NEMO_BENCH_TOKENIZER FLARE_BENCH_TOKENIZER
_map NEMO_LADDER_DIR FLARE_LADDER_DIR
_map NEMO_STATE_DIR FLARE_STATE_DIR
_map NEMO_HISTORY_FLAG FLARE_HISTORY_FLAG
_map NEMO_DRAFT_TOKENS FLARE_DRAFT_TOKENS
_map NEMO_FIXED_WIDTH FLARE_FIXED_WIDTH
# Allow NEMO_CORE to be given as a core directory as well as model.safetensors.
if [ -n "${FLARE_CORE:-}" ] && [ -d "$FLARE_CORE" ]; then
  export FLARE_CORE="$FLARE_CORE/model.safetensors"
fi

case "${1:-}" in
  -h|--help|help)
    sed -n '3,/^set -u/p' "$0" | sed '$d'
    exit 0 ;;
esac

exec "$ROOT/flare-gb10/manage-flare-model.sh" "$@"
