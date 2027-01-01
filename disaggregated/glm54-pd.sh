#!/bin/bash
# glm54-pd.sh — GLM-5.4-MXFP4-FP8 (TP8) split prefill/decode on 16 DGX Spark nodes.
#
#   decode instance : eight nodes       (TP8, engine port 5003, restores from the pool only)
#   prefill instance: eight OTHER nodes (TP8, engine port 5001, local cache limit 512M + pool)
#   pool manager    : the prefill head (memory only: 1G memory + 1G staging)
#   router          : the decode head, public port 5001 (API key as in the GLM configuration)
#
#   glm54-pd.sh start [draft [fixed]]   pool manager, decode instance, prefill instance, router
#                                       (both instances restart; GLM TP8 loads its core slowly)
#   glm54-pd.sh stop                    router and both instances (pool manager keeps running)
#   glm54-pd.sh stop --all              also stop the pool manager
#   glm54-pd.sh status                  API, both engines, KV pools, pool manager
#   glm54-pd.sh restart                 stop --all, then start
#
# Uses the model-agnostic split logic in pd-lib.sh next to this script with the GLM
# configurations in models/GLM-5.4-MXFP4-FP8{,-DECODE,-PREFILL}.env.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PD_CFG="${PD_CFG:-$HERE/models}"
export PD_DEC_PLAIN="${PD_DEC_PLAIN:-$PD_CFG/GLM-5.4-MXFP4-FP8.env}"
export PD_DEC_SPLIT="${PD_DEC_SPLIT:-$PD_CFG/GLM-5.4-MXFP4-FP8-DECODE.env}"
export PD_PRE="${PD_PRE:-$PD_CFG/GLM-5.4-MXFP4-FP8-PREFILL.env}"
export FLARE_MODELS11_MOUNT_SRC="${FLARE_MODELS11_MOUNT_SRC:-/mnt/models11}"
export FLARE_MODELS2B_MOUNT_SRC="${FLARE_MODELS2B_MOUNT_SRC:-/mnt/models2b}"
: "${PD_MANAGER:=$(sed -n 's/^FLARE_HEAD="\(.*\)"$/\1/p' "$PD_PRE" | head -1)}"  # default: the prefill head
[ -z "$PD_MANAGER" ] && unset PD_MANAGER
. "$HERE/pd-lib.sh"

wait_ready() {  # host port label ; GLM TP8 may take longer than pd_wait's 6 minutes
  local url="$1" label="$2" i
  for i in $(seq 1 120); do [ "$(pd_code "$url/health")" = 200 ] && { echo "$label: ready after ~$((i * 10)) s"; return 0; }; sleep 10; done
  echo "$label: NOT ready after 20 minutes (see: docker logs flare-glm54)"; return 1
}

manager_stop() {
  local work; work="$(pd_remote_work "$PD_MANAGER")"
  [ -n "$work" ] && pd_ssh "$PD_MANAGER" "PD_WORK=$work bash $work/pd-stack.sh stop" 2>&1 | tail -1
}

start() {
  pd_split_files_ok || return 1
  pd_load
  echo "== GLM-5.4 split mode: manager $PD_MANAGER, decode ${PD_DEC_HOSTS[0]}..${PD_DEC_HOSTS[-1]}, prefill ${PD_PRE_HOSTS[0]}..${PD_PRE_HOSTS[-1]}, router $PD_ROUTER_HOST:$PD_PORT"
  pd_manager_ensure || return 1
  pd_router_stop
  pd_engine "$PD_DEC_SPLIT" stop >/dev/null 2>&1
  pd_engine "$PD_DEC_PLAIN" stop >/dev/null 2>&1
  pd_engine "$PD_PRE" stop >/dev/null 2>&1
  pd_nodes_clear "${PD_DEC_HOSTS[@]}" "${PD_PRE_HOSTS[@]}" || return 1
  echo "== start decode instance on ${PD_DEC_HOSTS[0]}..${PD_DEC_HOSTS[-1]} (port $PD_ENGINE_PORT)"
  pd_engine "$PD_DEC_SPLIT" start "$@" 2>&1 | grep -E 'speculation policy|core:|FAILED|error' | cut -c1-140
  echo "== start prefill instance on ${PD_PRE_HOSTS[0]}..${PD_PRE_HOSTS[-1]} (port $PD_PRE_PORT)"
  pd_engine "$PD_PRE" start "$@" 2>&1 | grep -E 'speculation policy|core:|FAILED|error' | cut -c1-140
  wait_ready "http://$PD_ROUTER_HOST:$PD_ENGINE_PORT" "decode instance" || return 1
  wait_ready "http://$PD_P_HEAD:$PD_PRE_PORT" "prefill instance" || return 1
  pd_router_start >/dev/null || { echo "both instances are up, the router is not (port $PD_PORT closed)" >&2; return 1; }
  [ "$(pd_code "http://$PD_ROUTER_HOST:$PD_PORT/v1/models")" = 200 ] && echo "GLM-5.4 split mode up: API http://$PD_ROUTER_HOST:$PD_PORT/v1 (router pre-warms long prompts on the prefill instance while the decode instance is busy)"
}
stop_all() { pd_split_files_ok || return 1; pd_load; pd_router_stop; pd_engine "$PD_PRE" stop >/dev/null 2>&1; pd_engine "$PD_DEC_SPLIT" stop >/dev/null 2>&1; pd_engine "$PD_DEC_PLAIN" stop >/dev/null 2>&1; echo "stopped router and both GLM-5.4 instances"; }

case "${1:-}" in
  -h|--help|help) sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 0 ;;
  start) shift; pd_split_files_ok || exit 1; start "$@" ;;
  stop) if [ "${2:-}" = --all ]; then stop_all && pd_load && manager_stop; else pd_stop; fi ;;
  restart) stop_all && pd_load && manager_stop; shift; start "$@" ;;
  status) pd_status; [ -f "$PD_DEC_SPLIT" ] && FLARE_MODEL_CFG="$PD_DEC_SPLIT" bash "$PD_LAUNCHER" status 2>&1 | grep -E '^r[0-9] \(' | sort -u | cut -c1-90; exit 0 ;;
  *) echo "usage: glm54-pd.sh start [draft [fixed]] | stop [--all] | restart | status" >&2; exit 2 ;;
esac
