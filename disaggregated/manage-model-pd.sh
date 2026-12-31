#!/bin/bash
# manage-model-pd.sh — Flare on 8x GB10, split prefill/decode: the decode instance of manage-model.sh
# (4 nodes) plus a prefill instance with the same core (4 other nodes), a shared prefix-cache pool
# and a router. Guide: prefill-decode-disaggregation.md (this folder). Logic: pd-lib.sh, router: pd_router.py.
#
#   ./manage-model-pd.sh start [draft [fixed]]   pool manager, decode instance, prefill instance, router
#                                               (about 3 minutes; both instances restart)
#   ./manage-model-pd.sh stop                    router and both instances (the pool manager keeps running)
#   ./manage-model-pd.sh status                  router, both engines, KV pools, pool manager
#   any other command (logs, test-api, bench, ...) acts on the decode instance, as manage-model.sh does
#
# Configurations (made from the examples in models/): decode PD_DEC_SPLIT (default
# models/NemoChonk-Flash-422B-A24B-DECODE.env), prefill PD_PRE (default models/NemoChonk-Flash-422B-A24B-PREFILL.env);
# the normal-mode configuration PD_DEC_PLAIN gives the public port and API key.
# The API is http://<decode FLARE_HEAD>:<public port>/v1, the same address as in normal mode; the
# decode engine listens on its own FLARE_PORT (5003 in the example) behind the router.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$ROOT/pd-lib.sh"
case "${1:-}" in
  -h|--help|help) sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 0 ;;
  start|restart) cmd="$1"; shift; pd_start "$@" ;;
  stop) pd_stop ;;
  status) pd_status
    [ -f "$PD_DEC_SPLIT" ] && pd_engine "$PD_DEC_SPLIT" status 2>&1 | grep -E '^r[0-9] \(' | sort -u | cut -c1-90; exit 0 ;;
  *) [ -f "$PD_DEC_SPLIT" ] || { echo "split-mode configuration not found: $PD_DEC_SPLIT" >&2; exit 2; }
     FLARE_MODEL_CFG="$PD_DEC_SPLIT" exec "$PD_LAUNCHER" "$@" ;;
esac
