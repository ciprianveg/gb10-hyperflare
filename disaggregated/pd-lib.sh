#!/bin/bash
# Start, stop and status logic shared by manage-model.sh (normal mode) and manage-model-pd.sh
# (split prefill/decode mode). Sourced by those wrappers; not run directly.
#
#   normal mode   one Flare instance serves; its API is http://<its head>:<port>/v1
#   split mode    the same instance decodes on another port, a second instance with the same core
#                 prefills, a pool manager on the prefill head node shares prefix checkpoints, and a
#                 router on the decode head node serves the original address
#
# Site values come from the instance configuration files (Flare launcher configuration):
#   PD_DEC_PLAIN   normal-mode instance      (default models/NemoChonk-Flash-422B-A24B.env)
#   PD_DEC_SPLIT   decode instance, split    (default models/NemoChonk-Flash-422B-A24B-DECODE.env)
#   PD_PRE         prefill instance, split   (default models/NemoChonk-Flash-422B-A24B-PREFILL.env)
# Hosts are read from FLARE_HOSTS / FLARE_HEAD / FLARE_PORT in them. Optional: PD_MANAGER (default:
# prefill head), PD_POOL_PORT (9400), PD_WORK (working directory on the remote hosts, default
# ~/flare-pd), PD_WARM_CHARS (16000), PD_BARRIER (0.5).
set -u
PD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PD_CFG="${PD_CFG:-$PD_ROOT/models}"
PD_DEC_PLAIN="${PD_DEC_PLAIN:-$PD_CFG/NemoChonk-Flash-422B-A24B.env}"
PD_DEC_SPLIT="${PD_DEC_SPLIT:-$PD_CFG/NemoChonk-Flash-422B-A24B-DECODE.env}"
PD_PRE="${PD_PRE:-$PD_CFG/NemoChonk-Flash-422B-A24B-PREFILL.env}"
PD_LAUNCHER="$PD_ROOT/launcher/manage-flare-model.sh"
PD_WORK="${PD_WORK:-\$HOME/flare-pd}"
PD_POOL_PORT="${PD_POOL_PORT:-9400}"
PD_WARM_CHARS="${PD_WARM_CHARS:-16000}"
PD_BARRIER="${PD_BARRIER:-0.5}"
missing() { local f; for f in "$PD_DEC_PLAIN" "$PD_LAUNCHER"; do [ -f "$f" ] || { echo "missing $f" >&2; exit 2; }; done; }

pd_val() { sed -n "s/^$2=\"\\(.*\\)\"\$/\\1/p" "$1" 2>/dev/null | head -1; }   # value of KEY="..." in a config file
pd_ssh() { timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=8 "$@"; }
pd_engine() { PD_INNER=1 FLARE_MODEL_CFG="$1" "$PD_LAUNCHER" "${@:2}"; }        # launcher call that skips the wrappers' mode switching

pd_router_stop() { [ -n "${PD_ROUTER_HOST:-}" ] && pd_ssh "$PD_ROUTER_HOST" "pkill -f '[p]d_router.py'; sleep 1" >/dev/null 2>&1; return 0; }
pd_remote_work() { pd_ssh "$1" "echo $PD_WORK" 2>/dev/null | tail -1; }   # the working directory as an absolute path on that host
pd_router_start() {
  pd_router_stop
  local work; work="$(pd_remote_work "$PD_ROUTER_HOST")"
  [ -n "$work" ] || { echo "router not started: no SSH access to $PD_ROUTER_HOST" >&2; return 1; }
  pd_ssh "$PD_ROUTER_HOST" "mkdir -p $work $work/logs" >/dev/null 2>&1
  scp -q -o BatchMode=yes "$PD_ROOT/pd_router.py" "$PD_ROUTER_HOST:$work/.pd_router.py.new" && \
    pd_ssh "$PD_ROUTER_HOST" "mv $work/.pd_router.py.new $work/pd_router.py" || { echo "router not started: pd_router.py could not be copied to $PD_ROUTER_HOST:$work" >&2; return 1; }
  # launched in its own remote command: a stop by name inside the same command would match the launch itself
  pd_ssh "$PD_ROUTER_HOST" "P_URL=http://$PD_P_HEAD:$PD_PRE_PORT D_URL=http://$PD_ROUTER_HOST:$PD_ENGINE_PORT \
      API_KEY=$PD_API_KEY WARM=busy WARM_CHARS=$PD_WARM_CHARS BARRIER=$PD_BARRIER IDLE_SLOTS=$PD_IDLE_SLOTS LISTEN=0.0.0.0:$PD_PORT \
      LOG=$work/logs/router.log nohup python3 $work/pd_router.py > $work/logs/router.out 2>&1 & \
      sleep 2; tail -1 $work/logs/router.out" 2>&1 | tail -1 | cut -c1-150
  [ "$(pd_code "http://$PD_ROUTER_HOST:$PD_PORT/v1/models")" = 200 ] && return 0
  echo "router not started: no answer on $PD_ROUTER_HOST:$PD_PORT (see $work/logs/router.out there)" >&2; return 1
}
pd_manager_ensure() {  # started only if it is not listening; a manager restart needs both instances restarted
  local up work; work="$(pd_remote_work "$PD_MANAGER")"
  up="$(pd_ssh "$PD_MANAGER" "ss -ltn | grep -c -E \":$PD_POOL_PORT \"" 2>/dev/null | tr -d '[:space:]')"
  if [ "$up" = 1 ]; then echo "pool manager listening on $PD_MANAGER"; else
    [ -n "$work" ] || { echo "pool manager not started: no SSH access to $PD_MANAGER" >&2; return 1; }
    pd_ssh "$PD_MANAGER" "mkdir -p $work" >/dev/null 2>&1
    scp -q -o BatchMode=yes "$PD_ROOT/pd-stack.sh" "$PD_MANAGER:$work/.pd-stack.sh.new" && \
      pd_ssh "$PD_MANAGER" "mv $work/.pd-stack.sh.new $work/pd-stack.sh" >/dev/null 2>&1
    pd_ssh "$PD_MANAGER" "PD_WORK=$work bash $work/pd-stack.sh manager ${PD_MANAGER_MEMORY:-1G} ${PD_MANAGER_STAGING:-1G}" 2>&1 | tail -2; fi
}
pd_nodes_clear() {  # before a start: no container, no GPU process and at least 100 GiB free on each listed node
  local h r ok=1 min
  for h in "$@"; do
    # a node hosting the pool manager has its shared memory reserved, so less free memory is expected there
    min=100; [ "$h" = "${PD_MANAGER:-}" ] && min=$((100 - $(numfmt --from=iec "${PD_MANAGER_MEMORY:-1G}") / 1073741824 - $(numfmt --from=iec "${PD_MANAGER_STAGING:-1G}") / 1073741824))
    r="$(pd_ssh "$h" 'echo "$(docker ps -q | wc -l)/$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)/$(awk "/MemAvailable/{printf \"%.0f\",\$2/1048576}" /proc/meminfo)"' 2>/dev/null)"
    case "$r" in 0/0/*) [ "${r#0/0/}" -ge "$min" ] 2>/dev/null && continue ;; esac
    case "$r" in *) echo "  $h not clear: $r (containers/gpu processes/GiB free)"; ok=0 ;; esac
  done
  [ "$ok" = 1 ] || { echo "(each node needs no container, no GPU process and 100 GiB free, less the pool manager's shared memory on its host)"; echo "nodes not clear; nothing started. If memory does not return, report it before retrying."; return 1; }
}
pd_code() { curl -s -o /dev/null -w '%{http_code}' -m 5 -H "Authorization: Bearer $PD_API_KEY" "$1" 2>/dev/null; }
pd_wait() { local i; for i in $(seq 1 "${2:-36}"); do [ "$(pd_code "$1")" = 200 ] && { echo "ready after ~$((i * 10))s"; return 0; }; sleep 10; done; echo "NOT ready after ~$((i * 10))s (see status and: docker logs flare-<container> on the nodes)"; return 1; }
pd_pool() { curl -s -m 8 -H "Authorization: Bearer $PD_API_KEY" "$1/metrics" 2>/dev/null | awk '/^flare_total_kv_pages /{printf "%.2f million tokens per rank", $2 * 64 / 1000000}'; }

# Read the site values from the configuration files. Split-mode files are optional until split mode is used.
pd_load() {
  missing
  PD_API_KEY="$(pd_val "$PD_DEC_PLAIN" FLARE_API_KEY)"
  PD_IDLE_SLOTS="${PD_IDLE_SLOTS:-$(pd_val "$PD_DEC_SPLIT" FLARE_MAX_CONCURRENCY)}"; PD_IDLE_SLOTS="${PD_IDLE_SLOTS:-8}"
  [ -f "$PD_DEC_SPLIT" ] && pd_split_hosts || true
}
pd_split_hosts() {
  PD_ROUTER_HOST="$(pd_val "$PD_DEC_SPLIT" FLARE_HEAD)"
  PD_PORT="$(pd_val "$PD_DEC_PLAIN" FLARE_PORT)"            # public API port: the engine in normal mode, the router in split mode
  PD_ENGINE_PORT="$(pd_val "$PD_DEC_SPLIT" FLARE_PORT)"     # the decode engine's own port in split mode (5003 in the example)
  PD_PRE_PORT="$(pd_val "$PD_PRE" FLARE_PORT)"
  IFS=',' read -r -a PD_DEC_HOSTS <<< "$(pd_val "$PD_DEC_SPLIT" FLARE_HOSTS)"
  PD_P_HEAD="$(pd_val "$PD_PRE" FLARE_HEAD)"; PD_MANAGER="${PD_MANAGER:-$PD_P_HEAD}"
  IFS=',' read -r -a PD_PRE_HOSTS <<< "$(pd_val "$PD_PRE" FLARE_HOSTS)"
}
pd_split_files_ok() { [ -f "$PD_DEC_SPLIT" ] && [ -f "$PD_PRE" ] || { echo "split mode needs $PD_DEC_SPLIT and $PD_PRE (see the examples in $(dirname "$PD_CFG"))" >&2; return 1; }; }

# Normal mode owns the instance's address and port: leave split mode before starting, restarting or stopping.
pd_leave_split() {
  [ -f "$PD_DEC_SPLIT" ] || return 0
  pd_split_hosts 2>/dev/null; pd_router_stop
  [ -f "$PD_PRE" ] && pd_engine "$PD_PRE" stop >/dev/null 2>&1
  return 0
}
pd_start() {
  pd_split_files_ok || return 1; pd_load
  echo "== split mode: pool manager ($PD_MANAGER), decode instance (${PD_DEC_HOSTS[*]}), prefill instance (${PD_PRE_HOSTS[*]}), router ($PD_ROUTER_HOST:$PD_PORT)"
  pd_manager_ensure || return 1
  pd_router_stop
  pd_engine "$PD_DEC_SPLIT" stop >/dev/null 2>&1
  pd_engine "$PD_DEC_PLAIN" stop >/dev/null 2>&1
  if [ "$(pd_code "http://$PD_P_HEAD:$PD_PRE_PORT/health")" = 200 ]; then pd_nodes_clear "${PD_DEC_HOSTS[@]}" || return 1   # prefill instance already up
  else pd_nodes_clear "${PD_DEC_HOSTS[@]}" "${PD_PRE_HOSTS[@]}" || return 1; fi
  pd_engine "$PD_DEC_SPLIT" start "$@" 2>&1 | grep -E 'speculation policy|core:' | cut -c1-120
  [ "$(pd_code "http://$PD_P_HEAD:$PD_PORT/health")" = 200 ] || pd_engine "$PD_PRE" start "$@" >/dev/null 2>&1
  echo "decode instance (port $PD_ENGINE_PORT): $(pd_wait "http://$PD_ROUTER_HOST:$PD_ENGINE_PORT/health")"
  echo "prefill instance: $(pd_wait "http://$PD_P_HEAD:$PD_PRE_PORT/health")"
  pd_router_start >/dev/null || { echo "split mode incomplete: both instances are up, the router is not, and port $PD_PORT is closed" >&2; return 1; }
  [ "$(pd_code "http://$PD_ROUTER_HOST:$PD_PORT/v1/models")" = 200 ] && echo "split mode up: API http://$PD_ROUTER_HOST:$PD_PORT/v1 (the router pre-warms long prompts on the prefill instance only while the decode instance is busy)"
}
pd_stop() {
  pd_split_files_ok || return 1; pd_load
  pd_router_stop
  pd_engine "$PD_PRE" stop >/dev/null 2>&1
  pd_engine "$PD_DEC_SPLIT" stop >/dev/null 2>&1
  pd_engine "$PD_DEC_PLAIN" stop >/dev/null 2>&1
  echo "stopped router, prefill and decode instances (the pool manager on $PD_MANAGER keeps running: pd-stack.sh stop there)"
}
pd_status() {
  pd_load
  if [ -f "$PD_DEC_SPLIT" ]; then
    pd_split_hosts
    echo "API  http://$PD_ROUTER_HOST:$PD_PORT/v1 -> HTTP $(pd_code "http://$PD_ROUTER_HOST:$PD_PORT/v1/models")  (router in split mode, engine in normal mode)"
    echo "decode engine  :$PD_ENGINE_PORT -> HTTP $(pd_code "http://$PD_ROUTER_HOST:$PD_ENGINE_PORT/health")   $(pd_pool "http://$PD_ROUTER_HOST:$PD_ENGINE_PORT")"
    echo "prefill engine       -> HTTP $(pd_code "http://$PD_P_HEAD:$PD_PRE_PORT/health")   $(pd_pool "http://$PD_P_HEAD:$PD_PRE_PORT")"
    echo "pool manager        -> $(pd_ssh "$PD_MANAGER" "ss -ltn | grep -c -E \":$PD_POOL_PORT \"" 2>/dev/null | tr -d '[:space:]') listening on $PD_MANAGER"
  fi
  local plain_port; plain_port="$(pd_val "$PD_DEC_PLAIN" FLARE_PORT)"; local plain_head; plain_head="$(pd_val "$PD_DEC_PLAIN" FLARE_HEAD)"
  if [ -n "${PD_ROUTER_HOST:-}" ] && [ "$(pd_ssh "$PD_ROUTER_HOST" "pgrep -f '[p]d_router.py' >/dev/null && echo yes" 2>/dev/null)" = yes ]; then
    echo "normal-mode engine   -> not running (split mode owns port $plain_port; ./manage-model.sh start leaves split mode first)"; return 0
  fi
  echo "normal-mode engine   -> HTTP $(pd_code "http://$plain_head:$plain_port/health")   $(pd_pool "http://$plain_head:$plain_port")"
}
