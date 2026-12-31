#!/bin/bash
# Pool manager for Flare's shared prefix cache (the `selene` program of the Flare source tree).
# Run ON the host that holds the manager. With separate rank processes on separate hosts, Flare can
# only publish prefix checkpoints to local disk; the manager lets a second instance restore them.
# Both Flare instances must be stopped and restarted around a manager start or stop.
#
#   pd-stack.sh manager [memory] [staging]   start the manager (default 16G memory, 2G staging)
#   pd-stack.sh stop                         stop it (stop both Flare instances first)
#   pd-stack.sh status
#
# Requirements of this host: `selene` at $SELENE (default $PD_WORK/selene; build it from the Flare
# source tree or take the prebuilt one from the Hugging Face repository), a local (not network)
# filesystem for $PD_WORK, and /dev/shm space for memory + staging. The manager is reachable from
# every rank node at this host's address and port $PD_POOL_PORT (data on the next port).
#
# The manager keeps its pool in memory and writes nothing to disk. A checkpoint is handed over in
# windows, so 2 GiB of staging is enough for prompts of any length (measured up to 800k tokens with
# the NemoChonk 4-node core). A checkpoint that fits in the manager's memory (16 GiB holds one of
# about 400k tokens) is kept there as well; a larger one stays on the local cache disks of the
# instance that prefilled it. Set PD_POOL_NVME (for example 128G) to add a store on this host's disk
# instead: every handed-over checkpoint is then written to it once.
#
# Memory and staging are reserved in /dev/shm on this host and reduce the KV pool of any Flare rank
# that runs here, so run the manager on a node of the instance whose pool matters least (the
# prefill instance only holds prompts being prefilled).
set -u
WORK="${PD_WORK:-$HOME/flare-pd}"
SELENE="${SELENE:-$WORK/selene}"
PORT="${PD_POOL_PORT:-9400}"
METRICS_PORT="${PD_METRICS_PORT:-9108}"
NVME="${PD_POOL_NVME:-}"   # empty: no disk store

need() { [ -x "$SELENE" ] || { echo "pd-stack: manager program not found or not executable: $SELENE (set SELENE=...)" >&2; exit 2; }; }
local_fs() { case "$(findmnt -no FSTYPE -T "$WORK" 2>/dev/null)" in nfs*|cifs*|fuse.sshfs|'') echo "pd-stack: $WORK is not on a usable local filesystem ($(findmnt -no FSTYPE -T "$WORK"))" >&2; return 1 ;; esac; }

start() {  # arguments after "manager": [memory] [staging]
  MEM="${1:-16G}"; STAGE="${2:-2G}"
  need; mkdir -p "$WORK/logs"; local_fs || exit 1
  local avail; avail="$(df -k --output=avail /dev/shm | tail -1)"; local want=$(( ($(numfmt --from=iec "$MEM") + $(numfmt --from=iec "$STAGE")) / 1024 ))
  [ "$avail" -gt "$want" ] || { echo "pd-stack: /dev/shm has $((avail / 1024 / 1024)) GiB free; memory + staging need $((want / 1024 / 1024)) GiB" >&2; exit 1; }
  pkill -x selene 2>/dev/null
  local i; for i in $(seq 1 60); do pgrep -x selene >/dev/null || break; sleep 1; done   # it releases its store when it exits
  pgrep -x selene >/dev/null && { echo "pd-stack: the previous manager is still stopping; wait and retry" >&2; exit 1; }
  rm -rf /dev/shm/selene
  local args=(--name flare-pd --socket "$WORK/pool.sock" --listen "0.0.0.0:$PORT" --memory "$MEM" --staging "$STAGE" --metrics "127.0.0.1:$METRICS_PORT")
  if [ -n "$NVME" ]; then   # with a store: it starts empty at every manager start
    mkdir -p "$WORK/pool"; rm -rf "$WORK/pool"/*; args+=(--root "$WORK/pool" --nvme "$NVME")
  fi
  nohup "$SELENE" "${args[@]}" > "$WORK/logs/selene.log" 2>&1 &
  sleep 3
  echo "manager: $(ss -ltn | grep -c -E ":$PORT ") of 1 port listening on $PORT (data on $((PORT + 1))), log $WORK/logs/selene.log"
  tail -3 "$WORK/logs/selene.log" | cut -c1-200
}

case "${1:-}" in
  manager) shift; start "$@" ;;
  stop) pkill -x selene 2>/dev/null; for i in $(seq 1 60); do pgrep -x selene >/dev/null || break; sleep 1; done
        pgrep -x selene >/dev/null && { echo "manager still stopping" >&2; exit 1; }; rm -rf /dev/shm/selene; echo "manager stopped" ;;
  status)
    echo "manager program: $([ -x "$SELENE" ] && echo present || echo missing) at $SELENE"
    echo "listening: $(ss -ltn | grep -c -E ":$PORT ") of 1 on port $PORT | sessions: $(curl -s -m 3 "http://127.0.0.1:$METRICS_PORT/metrics" | awk '/^selene_pool_sessions /{print $2}')"
    tail -2 "$WORK/logs/selene.log" 2>/dev/null | cut -c1-200 ;;
  *) echo "usage: pd-stack.sh manager [memory] [staging] | stop | status   (run on the manager host)" >&2; exit 2 ;;
esac
