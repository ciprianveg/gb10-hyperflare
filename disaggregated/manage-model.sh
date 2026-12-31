#!/bin/bash
# manage-model.sh — one Flare instance on 4x GB10 (TP4 over RoCE) in normal mode, using the example
# launcher in launcher/ and a model configuration in models/ (default: models/NemoChonk-Flash-422B-A24B.env,
# made from the .env.example there). Override with FLARE_MODEL_CFG or PD_DEC_PLAIN.
#
#   ./manage-model.sh start [draft [fixed]]     start (about 2 minutes; leaves split mode first)
#   ./manage-model.sh stop | restart | status | logs | test-api | bench | game-bench | tool-bench ...
#   e.g.:  ./manage-model.sh start 7 0
# The API is http://<FLARE_HEAD>:<FLARE_PORT>/v1 with the API key of the configuration.
# Split (prefill/decode) mode on 8x GB10: ./manage-model-pd.sh — same API address and key.
# Other commands and parameters: see launcher/manage-flare-model.sh (help: ./manage-model.sh help).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$ROOT/pd-lib.sh"
case "${1:-}" in
  -h|--help|help) sed -n '2,/^set -u/p' "$0" | sed '$d'; echo; echo "launcher commands:"; "$PD_LAUNCHER" --help 2>&1 | head -30; exit 0 ;;
esac
# Normal mode owns the configured address and port: leave split mode before starting, restarting or stopping.
if [ -z "${PD_INNER:-}" ]; then
  case "${1:-}" in start|restart|stop) pd_leave_split ;; esac
fi
[ -f "$PD_DEC_PLAIN" ] || { echo "model configuration not found: $PD_DEC_PLAIN (copy the .env.example and fill it in)" >&2; exit 2; }
FLARE_MODEL_CFG="$PD_DEC_PLAIN" exec "$PD_LAUNCHER" "$@"
