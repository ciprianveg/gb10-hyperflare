#!/bin/bash
# Example copy of the model-agnostic Flare launcher, with the cluster-specific defaults of the original
# replaced by placeholders. Set these through the model config or the environment (see the .env.example):
# FLARE_API_KEY, FLARE_TRUST, FLARE_API_KEY_FILE, FLARE_ROCE_CACHE_DIR, FLARE_LADDER_DIR, FLARE_STAGE_ROOT,
# FLARE_HOSTS, FLARE_HEAD, FLARE_MODELS11_MOUNT_SRC, FLARE_MODELS2B_MOUNT_SRC.
# manage-flare-model.sh — model-agnostic Flare runtime launcher, 1 rank per GB10 node.
#
# Generalized from manageKimiK31.sh: keeps the same start/stop/status/logs/nst/restart/
# test-api/tool-bench/bench/game-bench*/content-bench interface and launch/trust/transport
# capabilities, configured per model via FLARE_MODEL_CFG and/or FLARE_* env variables.
#
# Usage:
#   FLARE_MODEL_CFG=flare-gb10/models/<MODEL>.env ./flare-gb10/manage-flare-model.sh <cmd> ...
# Commands:
#   start [draft] [fixed]   launch all configured ranks (optional inline draft/fixed policy)
#   nst [draft] [fixed]     show/set persisted speculation policy for next start
#   restart [draft] [fixed] stop -> settle -> start -> wait health (up to 3 attempts)
#   stop                    remove model container on every configured node
#   status                  per-rank container status + last log line + health
#   logs [N] [no-follow]    container logs from head
#   test-api                /v1/models plus one chat completion using $MODEL_NAME
#   tool-bench [temp] [effort] [hardmode]
#   bench [pp] [tg] [depth] [runs] [concurrency]
#   game-bench [max_tokens] [effort] [concurrency]   (temp=0)
#   game-bench-no-temp [max_tokens] [effort] [concurrency]
#   game-bench-content [max_tokens]
#   content-bench [kind|all] [max_tokens] [effort]
#
# Required config (FLARE_MODEL_CFG env file or exported env):
#   MODEL_NAME, FLARE_HOSTS (comma/space list; first host = rank0/HEAD), CORE, PATCHED,
#   PUBKEYS, KEYFP, plus optional IMAGE/TRUST/PORT/RENDEZVOUS/API_KEY_FILE/
#   MEMORY_LIMIT/KV_CACHE_LIMIT/MAX_CONCURRENCY/ROCE_CACHE_DIR/ROCE_HCA/LADDER_DIR etc.
# See flare-gb10/models/_TEMPLATE.env for all keys.

set -u
MODEL_CFG="${FLARE_MODEL_CFG:-}"
# Caller-exported overrides win over values in the model config file (matching
# manageKimiK31.sh's env-knob behavior, e.g. PORT/NST_DRAFT/MEMORY_LIMIT).
_CALLER_KEYS=(
  MODEL_NAME FLARE_MODEL_NAME FLARE_MODEL_SLUG FLARE_CONTAINER_NAME
  FLARE_HOSTS FLARE_HEAD HEAD FLARE_PORT PORT FLARE_API_KEY API_KEY
  FLARE_RENDEZVOUS RENDEZVOUS FLARE_CORE CORE FLARE_PATCHED PATCHED
  FLARE_NEW_BIN NEW_BIN FLARE_IMAGE IMAGE FLARE_TRUST TRUST
  FLARE_PUBLISHER_KEYS PUBKEYS FLARE_KEYFP KEYFP FLARE_PUBLISHER_NAMESPACE
  FLARE_API_KEY_FILE API_KEY_FILE FLARE_API_KEY_FILE_CONTAINER API_KEY_FILE_CONTAINER
  FLARE_RENDEZVOUS_TOKEN_FILE RENDEZVOUS_TOKEN_FILE
  FLARE_MEMORY_LIMIT MEMORY_LIMIT FLARE_KV_CACHE_LIMIT KV_CACHE_LIMIT
  FLARE_MAX_CONCURRENCY MAX_CONCURRENCY FLARE_SCHEDULER_POLICY SCHEDULER_POLICY
  FLARE_ROCE_CACHE_DIR ROCE_CACHE_DIR FLARE_ROCE_HCA ROCE_HCA
  FLARE_EXTRA_ARGS FLARE_EXTRA_ENV K31_EXTRA_ENV
  FLARE_DRAFT_TOKENS NST_DRAFT FLARE_FIXED_WIDTH NST_FIXED
  FLARE_HISTORY_FLAG HISTORY_FLAG FLARE_BENCH_TOKENIZER BENCH_TOKENIZER
  FLARE_LADDER_DIR LADDER_DIR FLARE_STATE_DIR FLARE_POLICY_FILE FLARE_PID_FILE
  FLARE_LOG_FILE FLARE_STAGE_ROOT FLARE_STAGE_BIND_CMD FLARE_SPEC_DEBUG SPEC_DEBUG
)
declare -A _CALLER_ENV=()
for _k in "${_CALLER_KEYS[@]}"; do
  if [[ -v "$_k" ]]; then _CALLER_ENV["$_k"]="${!_k}"; fi
done
[ -n "$MODEL_CFG" ] && [ -f "$MODEL_CFG" ] && . "$MODEL_CFG"
if [ "${#_CALLER_ENV[@]}" -gt 0 ]; then
  for _k in "${!_CALLER_ENV[@]}"; do printf -v "$_k" '%s' "${_CALLER_ENV[$_k]}"; done
fi
unset _CALLER_KEYS _CALLER_ENV _k
MODEL_NAME="${FLARE_MODEL_NAME:-${MODEL_NAME:-}}"
if [ -z "$MODEL_NAME" ]; then echo "manage-flare-model: MODEL_NAME / FLARE_MODEL_NAME is required" >&2; exit 2; fi
MODEL_SLUG="${FLARE_MODEL_SLUG:-$(printf '%s' "$MODEL_NAME" | tr '[:upper:].' '[:lower:]-' | tr -cd 'a-z0-9_-')}"
NAME="${FLARE_CONTAINER_NAME:-flare-${MODEL_SLUG}}"

PORT="${FLARE_PORT:-${PORT:-5001}}"
API_KEY="${FLARE_API_KEY:-${API_KEY:-set-FLARE_API_KEY}}"
CORE="${FLARE_CORE:-${CORE:-}}"
if [ -z "$CORE" ]; then echo "manage-flare-model: FLARE_CORE/CORE is required" >&2; exit 2; fi
PATCHED="${FLARE_PATCHED:-${PATCHED:-}}"
if [ -z "$PATCHED" ]; then echo "manage-flare-model: FLARE_PATCHED/PATCHED is required" >&2; exit 2; fi
NEW_BIN="${FLARE_NEW_BIN:-${NEW_BIN:-$PATCHED}}"
IMAGE="${FLARE_IMAGE:-${IMAGE:-flare-k31:k31-tp14}}"
TRUST="${FLARE_TRUST:-${TRUST:-/etc/flare/trust}}"
KEYFP="${FLARE_KEYFP:-${KEYFP:-}}"
PUBKEYS="${FLARE_PUBLISHER_KEYS:-${PUBKEYS:-}}"
if [ -z "$PUBKEYS" ] || [ -z "$KEYFP" ]; then echo "manage-flare-model: PUBKEYS and KEYFP are required" >&2; exit 2; fi
PUBLISHER_NAMESPACE="${FLARE_PUBLISHER_NAMESPACE:-${PUBLISHER_NAMESPACE:-local-development}}"
API_KEY_FILE="${FLARE_API_KEY_FILE:-${API_KEY_FILE:-/mnt/models11/flare-${MODEL_SLUG}/serving-api-key}}"
API_KEY_FILE_CONTAINER="${FLARE_API_KEY_FILE_CONTAINER:-${API_KEY_FILE_CONTAINER:-/models11/flare-${MODEL_SLUG}/serving-api-key}}"
RENDEZVOUS_TOKEN_FILE="${FLARE_RENDEZVOUS_TOKEN_FILE:-${RENDEZVOUS_TOKEN_FILE:-}}"
ROCE_CACHE_DIR="${FLARE_ROCE_CACHE_DIR:-${ROCE_CACHE_DIR:-/mnt/models11/flare-${MODEL_SLUG}/proxy-cache}}"
ROCE_HCA="${FLARE_ROCE_HCA:-${ROCE_HCA:-rocep1s0f1,rocep1s0f0}}"
MEMORY_LIMIT="${FLARE_MEMORY_LIMIT:-${MEMORY_LIMIT:--3G}}"
KV_CACHE_LIMIT="${FLARE_KV_CACHE_LIMIT:-${KV_CACHE_LIMIT:-1800000}}"
MAX_CONCURRENCY="${FLARE_MAX_CONCURRENCY:-${MAX_CONCURRENCY:-4}}"
SCHEDULER_POLICY="${FLARE_SCHEDULER_POLICY:-${SCHEDULER_POLICY:-throughput}}"
FLARE_EXTRA_ARGS="${FLARE_EXTRA_ARGS:-${FLARE_EXTRA_ARGS:-}}"
FLARE_EXTRA_ENV="${FLARE_EXTRA_ENV:-${K31_EXTRA_ENV:-}}"
BENCH_TOKENIZER="${FLARE_BENCH_TOKENIZER:-${BENCH_TOKENIZER:-/tmp/opencode/gpt2-tokenizer.json}}"
LADDER_DIR="${FLARE_LADDER_DIR:-${LADDER_DIR:-/mnt/models11/flare-${MODEL_SLUG}/ladder/internal-only}}"
STATE_DIR="${FLARE_STATE_DIR:-/tmp/opencode/flare-${MODEL_SLUG}}"
POLICY_FILE="${FLARE_POLICY_FILE:-$STATE_DIR/nst-policy}"
PID_FILE="${FLARE_PID_FILE:-$STATE_DIR/manager.pid}"
LOG_FILE="${FLARE_LOG_FILE:-$STATE_DIR/head-launch.log}"
STAGE_ROOT="${FLARE_STAGE_ROOT:-/var/tmp/flare-rankstage}"
FLARE_STAGE_BIND_CMD="${FLARE_STAGE_BIND_CMD:-}"
mkdir -p "$STATE_DIR" "$LADDER_DIR" 2>/dev/null || true

# Flare host list: comma/space separated; first entry is rank 0 / HEAD.
FLARE_HOSTS="${FLARE_HOSTS:-}"
if [ -z "$FLARE_HOSTS" ]; then
  case "${FLARE_TP:-8}" in
    16) FLARE_HOSTS="NODE11_IP,NODE12_IP,NODE13_IP,NODE14_IP,NODE15_IP,NODE16_IP,NODE17_IP,NODE18_IP,NODE11_IP1,NODE11_IP2,NODE11_IP3,NODE11_IP4,NODE11_IP5,NODE11_IP6,NODE11_IP7,NODE11_IP8" ;;
    8)  FLARE_HOSTS="NODE11_IP,NODE12_IP,NODE13_IP,NODE14_IP,NODE15_IP,NODE16_IP,NODE17_IP,NODE18_IP" ;;
    4)  FLARE_HOSTS="NODE11_IP,NODE12_IP,NODE13_IP,NODE14_IP" ;;
    *)  echo "manage-flare-model: set FLARE_HOSTS or FLARE_TP in {4,8,16}" >&2; exit 2 ;;
  esac
fi
FLARE_HOSTS="${FLARE_HOSTS//,/ }"
read -r -a HOST_ARRAY <<< "$FLARE_HOSTS"
if [ "${#HOST_ARRAY[@]}" -lt 1 ]; then echo "manage-flare-model: empty FLARE_HOSTS" >&2; exit 2; fi
HEAD="${FLARE_HEAD:-${HEAD:-${HOST_ARRAY[0]}}}"
RENDEZVOUS="${FLARE_RENDEZVOUS:-${RENDEZVOUS:-$HEAD:29911}}"
RENDEZVOUS_TOKEN_FILE="${FLARE_RENDEZVOUS_TOKEN_FILE:-${RENDEZVOUS_TOKEN_FILE:-}}"
# If a token file is configured relative to /models11, container path is same; no auto-token guess.
TRUST_MOUNT_SRC="${FLARE_TRUST_MOUNT_SRC:-$TRUST}"
MODELS2B_MOUNT_SRC="${FLARE_MODELS2B_MOUNT_SRC:-/mnt/models2b}"
MODELS11_MOUNT_SRC="${FLARE_MODELS11_MOUNT_SRC:-/mnt/models11}"
NST_DRAFT="${FLARE_DRAFT_TOKENS:-${NST_DRAFT:-6}}"
NST_FIXED="${FLARE_FIXED_WIDTH:-${NST_FIXED:-0}}"
HISTORY_FLAG="${FLARE_HISTORY_FLAG:-${HISTORY_FLAG:---no-history-drafts}}"
declare -A NODES=(
)
for _rank in "${!HOST_ARRAY[@]}"; do
  NODES["${HOST_ARRAY[$_rank]}"]=$_rank
done

ensure_api_key_file() {
  # The api-key file must exist on the HEAD node only (rank 0 reads it).
  if ! run_on "$HEAD" "test -f $API_KEY_FILE" 2>/dev/null; then
    mkdir -p "$(dirname "$API_KEY_FILE")" 2>/dev/null || true
    printf '%s' "$API_KEY" | run_on "$HEAD" "mkdir -p $(dirname "$API_KEY_FILE") && tee $API_KEY_FILE > /dev/null && chmod 600 $API_KEY_FILE"
    echo "api-key file created on $HEAD"
  fi
}

is_local_host() { # true when target is this machine (hostname or a local IPv4)
  local target="$1"
  [ "$target" = "$(hostname)" ] && return 0
  hostname -I 2>/dev/null | tr ' ' '\n' | grep -qx -- "$target"
}

run_on() { # $1 host, $2 command: run locally for this host, otherwise over ssh
  local host="$1"; shift
  if is_local_host "$host"; then
    bash -c "$1"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no "$host" "$1"
  fi
}

run_on_t() { # $1 timeout seconds, $2 host, $3 command
  local t="$1" host="$2" cmd="$3"
  if is_local_host "$host"; then
    timeout "$t" bash -c "$cmd"
  else
    timeout "$t" ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no "$host" "$cmd"
  fi
}

docker_cmd() { # $1 = rank, $2 = flare args
  local rank="$1" args="$2"
  local dev=""
  for d in uverbs0 uverbs1 uverbs2 uverbs3 rdma_cm; do dev="$dev --device /dev/infiniband/$d"; done
  # Every directory mounted into the container must exist on the node before docker runs.
  echo "for p in $MODELS2B_MOUNT_SRC $MODELS11_MOUNT_SRC $PATCHED $TRUST_MOUNT_SRC ${FLARE_PREFIX_CACHE_DIR:-}; do [ -n \"\$p\" ] && [ ! -e \"\$p\" ] && { echo \"manage-flare-model: \$p does not exist on \$(hostname); it is the source of a directory mounted into the container\" >&2; exit 2; }; done; docker rm -f $NAME >/dev/null 2>&1; docker run -d --name $NAME \
--network host --restart=no --stop-timeout 60 \
--gpus 'device=0,capabilities=compute' \
--ulimit memlock=-1:-1 --ulimit nofile=65536:65536 --cap-add IPC_LOCK \
$dev \
--mount type=bind,src=$MODELS2B_MOUNT_SRC,dst=/models,readonly \
--mount type=bind,src=$MODELS11_MOUNT_SRC,dst=/models11,readonly \
--mount type=bind,src=$PATCHED,dst=/qualification/flare,readonly \
--mount type=bind,src=$TRUST_MOUNT_SRC,dst=/trust \
${FLARE_PREFIX_CACHE_DIR:+--mount type=bind,src=$FLARE_PREFIX_CACHE_DIR,dst=/prefix-cache} \
${FLARE_PREFIX_CACHE_DIR:+--security-opt seccomp=unconfined} \
-e RUST_LOG=info,flare=debug ${FLARE_SPEC_DEBUG:+-e FLARE_SPECULATION_DEBUG=$FLARE_SPEC_DEBUG} \
$(for kv in $FLARE_EXTRA_ENV; do printf -- "-e %s " "$kv"; done) -e B12X_ROCE_CACHE_DIR=$ROCE_CACHE_DIR -e B12X_ROCE_HCA=$ROCE_HCA \
--entrypoint /qualification/flare \
$IMAGE run $args; md5sum /qualification/flare 2>/dev/null || true"
}

rank_args() { # $1 = rank
  local rank="$1"
  local spec_flags="--mtp-draft-tokens $NST_DRAFT"
  if [ "${FLARE_HAS_SAMPLING_FLAGS:-}" = "" ]; then
    if binary_supports_sampling_flags; then FLARE_HAS_SAMPLING_FLAGS=1; else FLARE_HAS_SAMPLING_FLAGS=0; fi
    export FLARE_HAS_SAMPLING_FLAGS
  fi
  if binary_supports_flag "--mtp-adaptive-verification"; then
    if [ "$NST_FIXED" = "1" ]; then
      spec_flags="$spec_flags --no-mtp-adaptive-verification"
    else
      spec_flags="$spec_flags --mtp-adaptive-verification"
    fi
  fi
  # V6 Domino is greedy-only. Its exported top_k=-1 default makes the publisher
  # withhold drafts and the finalizer reject the resulting width-4 round.
  # Only pass sampling overrides the deployed runtime actually parses: the v5-era
  # binary predates both flags, and a fixed NST policy would otherwise fail to boot
  # with "--sampling-top-k" not recognised.
  local sampled_flags=""
  if [ "${FLARE_HAS_SAMPLING_FLAGS:-}" = "1" ]; then
    if [ "$NST_DRAFT" -gt 0 ] && [ "${SAMPLING_TOP_K:-1}" != "off" ]; then
      sampled_flags="$sampled_flags --sampling-top-k ${SAMPLING_TOP_K:-1}"
    fi
    if [ -n "${SAMPLING_TOP_P:-}" ] && [ "${SAMPLING_TOP_P}" != "off" ]; then
      sampled_flags="$sampled_flags --sampling-top-p ${SAMPLING_TOP_P}"
    fi
  fi
  spec_flags="$spec_flags$sampled_flags"
  # DEFAULT_REASONING_EFFORT: effort served to requests that name none (binary-only
  # server default; request values still win). Binaries that predate the flag skip it
  # with a notice instead of failing to boot on an unrecognised option.
  local effort_flag=""
  if [ -n "${DEFAULT_REASONING_EFFORT:-}" ] && [ "${DEFAULT_REASONING_EFFORT}" != "off" ]; then
    if binary_supports_flag "--default-reasoning-effort"; then
      # Leading space: this is appended to spec_flags, which carries no trailing separator.
      effort_flag=" --default-reasoning-effort ${DEFAULT_REASONING_EFFORT}"
    else
      echo "note: DEFAULT_REASONING_EFFORT=${DEFAULT_REASONING_EFFORT} ignored - binary has no --default-reasoning-effort" >&2
    fi
  fi
  spec_flags="$spec_flags$effort_flag"
  local token_flag=""
  if [ -n "$RENDEZVOUS_TOKEN_FILE" ]; then
    if ! printf '%s' "${FLARE_EXTRA_ARGS:-}" | grep -q -- '--rendezvous-token-file'; then
      token_flag="--rendezvous-token-file $RENDEZVOUS_TOKEN_FILE"
    fi
  fi
  local history_flag="${HISTORY_FLAG:---no-history-drafts}"
  if [ -n "$history_flag" ]; then
    local hf_word
    for hf_word in $history_flag; do
      if [[ "$hf_word" == --* ]] && ! binary_supports_flag "$hf_word"; then
        history_flag=""
        break
      fi
    done
  fi
  local base="$CORE --rank $rank --rendezvous $RENDEZVOUS --gpus 0 ${FLARE_EXTRA_ARGS:-} ${token_flag} \
$spec_flags $history_flag \
--publisher-keys $PUBKEYS --trust-store /trust/trust.toml \
--dangerously-approve-key $KEYFP --dangerously-accept-publisher $PUBLISHER_NAMESPACE \
--memory-limit=${MEMORY_LIMIT:--3G} --scheduler-policy ${SCHEDULER_POLICY:-throughput} \
--kv-cache-limit ${KV_CACHE_LIMIT:-1800000} --max-concurrency ${MAX_CONCURRENCY:-4}"
  if [ "$rank" = "0" ]; then
    echo "$base --host 0.0.0.0 --port $PORT --api-key-file $API_KEY_FILE_CONTAINER"
  else
    echo "$base"
  fi
}

binary_supports_flag() {
  local flag="$1"
  local bin="${2:-$PATCHED}"
  [ -x "$bin" ] && "$bin" run --help 2>/dev/null | grep -q -- "$flag"
}

binary_supports_sampling_flags() {
  local bin="${1:-$PATCHED}"
  [ -x "$bin" ] && "$bin" run --help 2>/dev/null | grep -q -- '--sampling-top-k'
}

settle() { # wait until no rank container remains anywhere (RDMA teardown window)
  local round busy n
  for round in $(seq 1 30); do
    busy=0
    docker ps --format '{{.Names}}' | grep -qx "$NAME" && busy=1
    for n in "${!NODES[@]}"; do
      run_on "$n" \
        "docker ps --format '{{.Names}}' | grep -qx $NAME" >/dev/null 2>&1 && busy=1
    done
    [ "$busy" = 0 ] && { sleep 5; return 0; }
    sleep 2
  done
  sleep 10
}

wait_health() { # $1 = attempts (x2s); 0 when the served core answers
  local attempts="${1:-90}" code
  for _ in $(seq 1 "$attempts"); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $API_KEY" "http://$HEAD:$PORT/health")
    [ "$code" = "200" ] && return 0
    sleep 2
  done
  return 1
}

start() {
  ensure_api_key_file
  if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    stop
  fi
  settle
  if [ -f "$POLICY_FILE" ] && [ -z "${NST_POLICY_INLINE:-}" ]; then
    read -r NST_DRAFT NST_FIXED < "$POLICY_FILE"
  fi
  echo "$NST_DRAFT $NST_FIXED" > "$POLICY_FILE"
  if [ -n "$FLARE_STAGE_BIND_CMD" ]; then
    eval "$FLARE_STAGE_BIND_CMD" >/dev/null 2>&1 || true
  fi
  local core_id; core_id=$(basename "$(dirname "$CORE")")
  if [ -f "$STAGE_ROOT/$core_id/rank-0.ok" ] && ! printf '%s' "${FLARE_EXTRA_ARGS:-}" | grep -q -- '--prestaged'; then
    FLARE_EXTRA_ARGS="${FLARE_EXTRA_ARGS:-} --prestaged"; export FLARE_EXTRA_ARGS
  fi
  echo "Launching ${#NODES[@]} ranks: HEAD/rank0 = $HEAD, endpoint :$PORT (bearer api-key), rendezvous $RENDEZVOUS"
  echo "model: $MODEL_NAME  container: $NAME  image: $IMAGE"
  echo "core: $CORE"
  echo "speculation policy: draft=$NST_DRAFT fixed=$NST_FIXED"
  local r0args; r0args=$(rank_args 0)
  run_on "$HEAD" \
    "$(docker_cmd 0 "$r0args")" > "$LOG_FILE" 2>&1 &
  echo "rank 0 dispatched on $HEAD (head); dispatching peers now..."
  for n in "${!NODES[@]}"; do
    [ "$n" = "$HEAD" ] && continue
    (
      run_on "$n" \
        "$(docker_cmd "${NODES[$n]}" "$(rank_args "${NODES[$n]}")")" > /dev/null 2>&1
    ) &
  done
  wait
  if grep -q -E '^(docker: |manage-flare-model: )' "$LOG_FILE" 2>/dev/null; then  # the launch command failed on the head node
    echo "launch FAILED on $HEAD; all containers are removed again:"; grep -E '^(docker: |manage-flare-model: )' "$LOG_FILE" | head -3
    stop; return 1
  fi
  echo "$!" > "$PID_FILE"
  echo "== all ranks launched =="
  echo "Waiting for health (staged local shares: ~40-60s; unstaged/NFS core: minutes)"
  echo "Endpoint once ready: http://$HEAD:$PORT/v1/  (Authorization: Bearer $API_KEY)"
}

stop() {
  for n in "${!NODES[@]}"; do
    run_on_t 12 "$n" \
      "docker rm -f $NAME 2>/dev/null" 2>/dev/null &
  done
  wait
  rm -f "$PID_FILE"
  echo "all containers removed"
}

status() {
  for n in "${!NODES[@]}"; do
    ( run_on_t 12 "$n" \
      "docker ps -a --filter name=$NAME --format '{{.Status}}'; docker logs $NAME 2>&1 | tail -1 | cut -c1-110" 2>/dev/null \
      | sed "s/^/r${NODES[$n]} ($n): /" ) &
  done
  wait
  echo
  if [ -f "$POLICY_FILE" ]; then
    read -r pd pf < "$POLICY_FILE"
    echo "speculation policy: draft=$pd fixed=$pf $([ "$pf" = "0" ] && echo '(adaptive)' || echo '(fixed)')"
  fi
  echo "endpoint: http://$HEAD:$PORT/v1/  (api-key auth)"
  echo "core: $CORE"
  curl -s -o /dev/null -w "health from here: HTTP %{http_code}\n" \
    -H "Authorization: Bearer $API_KEY" "http://$HEAD:$PORT/health" || true
}

logs() {
  # docker logs writes to STDERR — do not discard it. Follows live (tail -f).
  # usage: ./manage-flare-model.sh logs [N] [no-follow]   (N = line count, default 40)
  # The dispatcher shifts the subcommand, so N is $1 and the follow switch $2.
  local n="${1:-40}" follow="1"
  [ "${2:-}" = "no-follow" ] && follow="0"
  if [ "$follow" = "1" ]; then
    run_on "$HEAD"       "docker logs --tail $n -f $NAME" 2>&1
  else
    run_on "$HEAD"       "docker logs --tail $n $NAME" 2>&1
  fi
}

test_api() {
  echo "== /v1/models =="
  curl -s -H "Authorization: Bearer $API_KEY" "http://$HEAD:$PORT/v1/models" | head -c 200; echo
  echo "== completion sanity =="
  curl -s -m 120 -X POST "http://$HEAD:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" -H "Authorization: Bearer $API_KEY" \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply DONE.\"}],\"max_tokens\":8,\"stream\":false}" \
    | python3 -c "
import json, sys
d = json.load(sys.stdin)
if 'error' in d:
    print('ERROR', json.dumps(d['error'])[:200]); sys.exit(1)
m = d['choices'][0]['message']
text = m.get('content') or m.get('reasoning_content') or m.get('reasoning') or ''
if not text:
    print('EMPTY content/reasoning'); sys.exit(1)
print(text[:120])"
}

tool_bench() {
  echo "=== Tool-Call Benchmark against http://$HEAD:$PORT/v1/ ==="
  for i in $(seq 1 90); do
    if curl -sf -H "Authorization: Bearer $API_KEY" "http://$HEAD:$PORT/v1/models" >/dev/null 2>&1; then
      echo "Server ready after ${i}0s"; break
    fi
    [ "$i" = "90" ] && { echo "server not ready"; exit 1; }
    sleep 10
  done
  TEMP="${1:-1}"
  EFFORT="${2:-low}"   # low|high|max; low scored best in the matched K3.1 runs
  TIMEOUT="${TOOL_TIMEOUT:-120}"  # avoid converting slow, valid chains into zero-point harness failures
  local parallel="${TOOL_PARALLEL:-1}"
  local cmd=(tool-eval-bench --base-url "http://$HEAD:$PORT/v1" --api-key "$API_KEY" --parallel "$parallel" --timeout "$TIMEOUT")
  local bk=()
  if [[ "$TEMP" =~ ^[0-9]*\.?[0-9]+$ ]]; then
    bk+=(--temperature "$TEMP"); echo "tool-bench: parallel $parallel, temperature $TEMP, timeout ${TIMEOUT}s"
  else
    echo "tool-bench: invalid temperature '$TEMP'" >&2
    return 2
  fi
  if [[ "$EFFORT" =~ ^(low|high|max)$ ]]; then
    bk+=(--backend-kwargs "{\"reasoning_effort\": \"$EFFORT\"}")
    echo "tool-bench: reasoning_effort=$EFFORT"
  else
    echo "tool-bench: invalid reasoning effort '$EFFORT' (expected low, high, or max)" >&2
    return 2
  fi
  # Hard Mode (40 frontier scenarios, 109 total): third positional arg or TOOL_HARDMODE=1
  local hardmode="${3:-${TOOL_HARDMODE:-0}}"
  case "$hardmode" in
    1|true|yes|on) bk+=(--hardmode); echo "tool-bench: --hardmode (40 Category P scenarios, 109 total)";;
    0|""|false|no|off) ;;
    *) echo "tool-bench: invalid hardmode '$hardmode' (0 or 1)" >&2; return 2;;
  esac
  cmd+=("${bk[@]}")
  PYTHONUNBUFFERED=1 "${cmd[@]}"
}

bench() {
  local pp="${1:-4096}" tg="${2:-4000}" depth="${3:-0}" runs="${4:-1}"
  # concurrency list: 5th positional arg, else $CONCURRENCY, else 1 2 4
  local conc="${5:-${CONCURRENCY:-1 2 4}}"
  echo "=== llama-benchy sweep: pp=$pp tg=$tg depth=$depth runs=$runs, C=[$conc], against http://$HEAD:$PORT/v1 ==="
  export no_proxy="127.0.0.1,localhost,::1,$HEAD"
  export NO_PROXY="$no_proxy"
  export PYTHONUNBUFFERED=1
  # pp/tg/depth are llama-benchy LIST options (nargs +): pass them as separate
  # tokens, and keep the receipt filename free of spaces.
  local pp_tag="${pp// /_}" tg_tag="${tg// /_}" d_tag="${depth// /_}"
  mkdir -p "$LADDER_DIR" 2>/dev/null || true
  local OUT="$LADDER_DIR/llamabenchy-${MODEL_SLUG}-manage-d${d_tag}-pp${pp_tag}-tg${tg_tag}-$(date +%Y%m%dT%H%M%S).json"
  llama-benchy --base-url "http://$HEAD:$PORT/v1" --model "$MODEL_NAME" \
    --api-key "$API_KEY" \
    --tokenizer "$BENCH_TOKENIZER" \
    --depth $depth --pp $pp --tg $tg --exact-tg \
    --concurrency $conc --runs "$runs" --no-cache \
    --format json --save-result "$OUT"
  # llama-benchy's json format prints nothing human-readable; render the receipt.
  if [ -s "$OUT" ]; then
    python3 - "$OUT" <<'PY'
import json, sys
v = json.load(open(sys.argv[1]))
print(f"  {'C':>2} {'ctx':>7} {'pp':>6} {'tg':>6} {'pp t/s':>9} {'tg t/s':>8} {'peak':>7} {'ttfr ms':>9}")
for b in v.get("benchmarks", []):
    print(f"  {b['concurrency']:>2} {b['context_size']:>7} {b['prompt_size']:>6} {b['response_size']:>6} "
          f"{b['pp_throughput']['mean']:>9.1f} {b['tg_throughput']['mean']:>8.2f} "
          f"{b['peak_throughput']['mean']:>7.1f} {b['ttfr']['mean']:>9.0f}")
PY
  fi
  echo "receipt saved: $OUT"
}

content_bench() {
  # content-bench [kind|all] [max_tokens] — real-content decode speed after thinking ends.
  # kinds: code (Snake game), prose (story), xml (structured catalogue).
  local kind="${1:-all}"
  local max="${2:-12000}"
  local effort="${3:-low}"
  echo "=== Content Benchmark (thinking excluded, temp=0, kind=$kind, max_tokens=$max, reasoning_effort=${effort:-default}) ==="
  for i in $(seq 1 90); do
    if curl -sf -H "Authorization: Bearer $API_KEY" "http://$HEAD:$PORT/v1/models" >/dev/null 2>&1; then
      echo "Server ready after ${i}0s"; break
    fi
    [ "$i" = "90" ] && { echo "server not ready"; exit 1; }
    sleep 10
  done
  CB_KIND="$kind" CB_MAX="$max" CB_EFFORT="$effort" GB_URL="http://$HEAD:$PORT/v1/chat/completions" GB_KEY="$API_KEY" CB_MODEL="$MODEL_NAME" GB_METRICS="${GB_METRICS:-http://$HEAD:$PORT/metrics}" python3 - <<'PYCB'
import json, os, time, urllib.request

PROMPTS = {
 "code": "Create a complete, playable Snake game in a single HTML file using JavaScript and the canvas API. Include score tracking, increasing speed, collision detection, game over and restart. Then explain the game loop, the timing strategy and the cleanup.",
 "prose": "Write a short story of roughly twenty-five hundred words about a lighthouse keeper who finds a message in a bottle that predicts tomorrow's weather. Plain prose only: no headings, no bullet points, no code. Do not summarise or stop early; write the whole story.",
 "xml": "Produce one well-formed XML document for a library catalogue. Root <library> containing at least forty <book> elements, each with attributes id and lang and child elements title, author, year, genre, isbn, a summary of two or three sentences, and a <tags> element holding three or more <tag> children. Include the XML declaration. Output only the XML document, no explanation and no markdown fences.",
}

METRICS = os.environ.get("GB_METRICS", "")

def rounds_total():
    import urllib.request as u
    try:
        txt = u.urlopen(METRICS, timeout=10).read().decode("utf-8", "ignore")
    except Exception:
        return None
    total = 0
    for line in txt.splitlines():
        if line.startswith("flare_speculative_rounds_total{") and 'batch="1"' in line:
            try:
                total += int(float(line.rsplit(" ", 1)[1]))
            except Exception:
                pass
    return total

def run(kind):
    body = {"model": os.environ["CB_MODEL"],
            "messages": [{"role": "user", "content": PROMPTS[kind]}],
            "max_tokens": int(os.environ["CB_MAX"]), "temperature": 0, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if os.environ.get("CB_EFFORT"):
        body["reasoning_effort"] = os.environ["CB_EFFORT"]
    req = urllib.request.Request(os.environ["GB_URL"], data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['GB_KEY']}", "content-type": "application/json"})
    rounds_before = rounds_total()
    t0 = time.time(); first_reason = first_content = last = None
    r = c = 0; content_times = []; usage = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            d = line[6:].strip()
            if d == b"[DONE]":
                break
            ev = json.loads(d)
            dl = ((ev.get("choices") or [{}])[0]).get("delta") or {}
            now = time.time() - t0
            if dl.get("reasoning") or dl.get("reasoning_content"):
                r += 1; first_reason = first_reason or now
            if dl.get("content"):
                c += 1; content_times.append(now)
                first_content = first_content or now; last = now
            if ev.get("usage"):
                usage = ev["usage"]
    rounds_after = rounds_total()
    rounds = (rounds_after - rounds_before) if (rounds_after is not None and rounds_before is not None) else None
    ct = (usage or {}).get("completion_tokens", r + c)
    wall = time.time() - t0
    rate = None
    if c > 1 and last and first_content and last > first_content:
        rate = (c - 1) / (last - first_content)
    w = min(512, len(content_times)); rate512 = None
    if w > 1:
        span = content_times[w-1] - content_times[0]
        rate512 = (w - 1) / span if span > 0 else None
    rate2000 = None
    w2 = min(2000, len(content_times))
    if w2 >= 2000:
        span2 = content_times[w2-1] - content_times[0]
        rate2000 = (w2 - 1) / span2 if span2 > 0 else None
    return dict(kind=kind, reason=r, content=c, total=ct, rounds=rounds, ttfr=first_reason, ttfc=first_content,
                phase=(last - first_content) if (last and first_content) else None,
                rate=rate, rate512=rate512, rate2000=rate2000, wall=wall, overall=ct / wall if wall else None)

kinds = ["code", "prose", "xml"] if os.environ.get("CB_KIND", "all") == "all" else [os.environ["CB_KIND"]]
rows = []
for k in kinds:
    r = run(k)
    rows.append(r)
    print(f"\n--- {k} ---")
    print(f"reasoning tokens {r['reason']}  content tokens {r['content']}  server completion tokens {r['total']}")
    print(f"time to first reasoning {r['ttfr'] if r['ttfr'] is not None else -1:.2f}s")
    print(f"time to first content   {r['ttfc'] if r['ttfc'] is not None else -1:.2f}s")
    if r["rate"] is not None:
        print(f"content phase {r['phase']:.2f}s  content-only rate {r['rate']:.2f} tokens/s")
        print(f"content share of tokens ~{r['content']/max(1,r['reason']+r['content'])*100:.0f}%")
    if r.get("rate2000") is not None:
        print(f"content2000 {r['rate2000']:.2f} tokens/s  (sustained; available only when the answer exceeds 2000 tokens)")
    if r.get("rounds"):
        print(f"speculative rounds {r['rounds']}  tokens/round {r['total']/r['rounds']:.2f}  (acceptance proxy)")
    print(f"total wall {r['wall']:.2f}s  overall {r['overall']:.2f} t/s")

print("\n=== summary (tokens/s; content = after thinking; content2000 needs >2000 answer tokens) ===")
print(f"{'test':>6} {'reason':>7} {'content':>8} {'ttfc_s':>7} {'content2000':>12} {'tok/round':>10} {'overall_t/s':>12}")
for r in rows:
    print(f"{r['kind']:>6} {r['reason']:>7} {r['content']:>8} "
          f"{(r['ttfc'] if r['ttfc'] is not None else -1):>7.1f} "
          f"{(r['rate2000'] if r.get('rate2000') is not None else -1):>12.2f} "
          f"{(r['total']/r['rounds'] if r.get('rounds') else -1):>10.2f} "
          f"{(r['overall'] if r['overall'] is not None else -1):>12.2f}")
PYCB
}


game_bench_concurrent() {
  local mode="$1" max_tokens="$2" effort="$3" levels="$4"
  echo "=== Game Benchmark (concurrency sweep: $levels, mode=$mode, max_tokens=$max_tokens, reasoning_effort=${effort:-low}) ==="
  python3 - "$HEAD" "$PORT" "$API_KEY" "$mode" "$max_tokens" "${effort:-}" "$levels" "$MODEL_NAME" "$LADDER_DIR" <<'PYGAME'
import concurrent.futures, json, sys, time, urllib.request
host, port, key, mode, max_tokens, effort, levels_str, model_name, ladder_dir = sys.argv[1:10]
url = f"http://{host}:{port}/v1/chat/completions"
models = f"http://{host}:{port}/v1/models"
def wait_ready(timeout=900):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            req = urllib.request.Request(models, headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception as e:
            last = e
        time.sleep(2)
    print(f"server not ready after {timeout}s: {last}", file=sys.stderr)
    sys.exit(1)
prompt = ("Create a complete, playable Snake game in a single HTML file using "
          "JavaScript and the canvas API. Include score tracking, increasing "
          "speed, and game-over handling. Write the full code.")
body = {"model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens), "temperature": 0, "seed": 0, "stream": True,
        "stream_options": {"include_usage": True}}
if mode == "no-temp":
    body.pop("temperature", None)
if effort:  # an explicit "none" is sent: on cores that honour reasoning_effort it turns reasoning off
    body["reasoning_effort"] = effort
payload = json.dumps(body).encode()

def run_once(_):
    t0 = time.time()
    req = urllib.request.Request(url, data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    first = None; completion = 0; prompt_tokens = 0; content = ""; reasoning = ""
    last = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning") or delta.get("reasoning_content")
                cc = delta.get("content")
                if rc or cc:
                    now = time.time() - t0
                    if first is None: first = now
                    last = now
                if rc: reasoning += rc
                if cc: content += cc
            u = obj.get("usage")
            if u:
                completion = u.get("completion_tokens", completion)
                prompt_tokens = u.get("prompt_tokens", prompt_tokens)
    wall = time.time() - t0
    if not completion:
        completion = max(1, len(content) + len(reasoning)) if (content or reasoning) else 0
    decode_window = wall - first if first and wall > first else wall
    return {"wall": wall, "ttft": first, "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "decode_tps": completion / decode_window if decode_window > 0 else 0.0,
            "content_chars": len(content), "reasoning_chars": len(reasoning),
            "html_ok": ("<canvas" in content and "</script>" in content),
            "content_preview": content[:200]}

levels = [int(x) for x in levels_str.split()]
wait_ready()
results = {}
for c in levels:
    if c < 1:
        print(f"invalid concurrency {c}", file=sys.stderr)
        sys.exit(2)
    t0 = time.time()
    if c == 1:
        rows = [run_once(0)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            rows = list(ex.map(run_once, range(c)))
    wall = time.time() - t0
    tokens = sum(r["completion_tokens"] for r in rows)
    agg = tokens / wall if wall > 0 else 0.0
    ttfts = [r["ttft"] for r in rows if r["ttft"] is not None]
    mean_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0
    per = [r["decode_tps"] for r in rows]
    results[str(c)] = {"concurrency": c, "wall_seconds": round(wall, 3),
        "tokens": tokens, "aggregate_tps": round(agg, 3),
        "per_stream_decode_tps": [round(p, 3) for p in per],
        "mean_ttft_seconds": round(mean_ttft, 3), "streams": rows}
    print("")
    if c == 1:
        r = rows[0]
        print(f"Completion tokens : {r['completion_tokens']}")
        print(f"Prompt tokens     : {r['prompt_tokens']}")
        print(f"Wall time         : {r['wall']:.2f}s")
        print(f"TTFT (first token): {r['ttft']:.3f}s" if r["ttft"] else "TTFT (first token): N/A")
        print(f"Decode  tok/s     : {r['decode_tps']:.2f}")
        print(f"HTML valid-ish    : {r['html_ok']}")
        print(f"GAME-BENCH: {r['decode_tps']:.2f} tok/s (decode), {agg:.2f} tok/s (aggregate), 1 prompt")
    else:
        print(f"C{c}: aggregate {agg:.2f} tok/s | per-stream "
              f"{', '.join(f'{p:.2f}' for p in per)} | mean TTFT {mean_ttft:.3f}s | wall {wall:.2f}s")
        print(f"GAME-BENCH-C{c}: {agg:.2f} tok/s (aggregate), {sum(per)/len(per):.2f} tok/s (mean stream)")
out = f"{ladder_dir}/game-bench-{model_name.replace('/','_')}-conc-{time.strftime('%Y%m%d-%H%M%S')}.json"
with open(out, "w") as f:
    json.dump({"settings": {"mode": mode, "max_tokens": int(max_tokens),
               "reasoning_effort": effort or None, "levels": levels}, "results": results}, f, indent=1)
print(f"receipt saved: {out}")
PYGAME
}

game_bench() {
  GAME_TEMP_MODE="${1:-temp0}"
  GAME_MAX_TOKENS="${2:-4000}"
  GAME_EFFORT="${3:-low}"
  GAME_CONCURRENCY="${4:-${GAME_CONCURRENCY:-1}}"
  local conc_norm="${GAME_CONCURRENCY//,/ }"
  conc_norm=$(echo "$conc_norm" | xargs)
  if [ "$conc_norm" != "1" ]; then
    game_bench_concurrent "$GAME_TEMP_MODE" "$GAME_MAX_TOKENS" "$GAME_EFFORT" "$conc_norm"
    return
  fi
  if [ "$GAME_TEMP_MODE" = "no-temp" ]; then
    echo "=== Game Benchmark (Single-Stream, temperature omitted = model default, max_tokens=$GAME_MAX_TOKENS, reasoning_effort=${GAME_EFFORT:-low}) ==="
  else
    echo "=== Game Benchmark (Single-Stream, temp=0, max_tokens=$GAME_MAX_TOKENS, reasoning_effort=${GAME_EFFORT:-low}) ==="
  fi
  for i in $(seq 1 90); do
    if curl -sf -H "Authorization: Bearer $API_KEY" "http://$HEAD:$PORT/v1/models" >/dev/null 2>&1; then
      echo "Server ready after ${i}0s"; break
    fi
    [ "$i" = "90" ] && { echo "server not ready"; exit 1; }
    sleep 10
  done
  echo "Running game benchmark (Snake game generation)..."
  START=$(date +%s.%N)
  PAYLOAD_FILE=$(mktemp)
  python3 - "$GAME_TEMP_MODE" "$PAYLOAD_FILE" "$GAME_MAX_TOKENS" "${GAME_EFFORT:-}" "$MODEL_NAME" <<'PYJSON'
import json, sys
mode, out, max_tokens, effort, model_name = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
body = {
  "model": model_name,
  "messages": [
    {
      "role": "user",
      "content": "Create a complete, playable Snake game in a single HTML file using JavaScript and the canvas API. Include score tracking, increasing speed, and game-over handling. Write the full code."
    }
  ],
  "max_tokens": 4000,
  "temperature": 0
}
body["max_tokens"] = max_tokens
if mode == "no-temp":
    body.pop("temperature", None)
body["seed"] = 0
if effort:  # an explicit "none" is sent: on cores that honour reasoning_effort it turns reasoning off
    body["reasoning_effort"] = effort
with open(out, "w") as stream:
    json.dump(body, stream)
PYJSON
  RESPONSE=$(curl -s "http://$HEAD:$PORT/v1/chat/completions" \
    -H "Authorization: Bearer $API_KEY" \
    -H "Content-Type: application/json" \
    -d @"$PAYLOAD_FILE")
  rm -f "$PAYLOAD_FILE"
  END=$(date +%s.%N)
  WALL=$(echo "$END - $START" | bc -l)
  export WALL
  echo "$RESPONSE" | python3 -c "
import sys, json, os
data = json.load(sys.stdin)
if 'choices' not in data:
    # Surface the server's own error instead of dying on KeyError.
    detail = data.get('error') or data
    print('SERVER ERROR: ' + json.dumps(detail)[:600])
    print('raw: ' + json.dumps(data)[:600])
    sys.exit(1)
usage = data.get('usage', {})
completion = usage.get('completion_tokens', 0)
wall = float(os.environ.get('WALL', '0'))
msg = data['choices'][0]['message']
content = msg.get('content') or ''
reasoning = msg.get('reasoning') or msg.get('reasoning_content') or ''
print(f'Completion tokens: {completion}')
print(f'Prompt tokens: {usage.get(\"prompt_tokens\", 0)}')
print(f'Reasoning tokens field: {len(reasoning)} chars')
print(f'Wall time: {wall:.2f}s')
if completion > 0 and wall > 0:
    print(f'tok/s: {completion / wall:.2f}')
print(f'HTML valid-ish: {\"<canvas\" in content and \"</script>\" in content}')
print(f'--- first 300 chars of output ---')
print(content[:300])
"
  echo "$RESPONSE" > "$LADDER_DIR/game-bench-${MODEL_SLUG}-$(date +%Y%m%d-%H%M%S).json"
}

case "${1:-}" in
  start)
    shift
    # optional inline policy: start [draft] [fixed]   e.g. start 7 0 = adaptive NST7
    if [ -n "${1:-}" ]; then NST_DRAFT="$1"; NST_POLICY_INLINE=1; fi
    if [ -n "${2:-}" ]; then NST_FIXED="$2"; fi
    start ;;
  nst)
    # show/set the current policy without booting
    shift
    if [ -n "${1:-}" ]; then NST_DRAFT="$1"; fi
    if [ -n "${2:-}" ]; then NST_FIXED="$2"; fi
    mkdir -p "$STATE_DIR" 2>/dev/null || true
    echo "$NST_DRAFT $NST_FIXED" > "$POLICY_FILE"
    echo "NST policy: draft=$NST_DRAFT fixed=$NST_FIXED"
    echo "  applied at NEXT start: NST_DRAFT=$NST_DRAFT NST_FIXED=$NST_FIXED ./manage-flare-model.sh start"
    echo "  (or inline: ./manage-flare-model.sh start $NST_DRAFT $NST_FIXED)" ;;
  stop) stop ;;
  status) status ;;
  logs) shift; logs "${1:-40}" "${2:-}" ;;
  restart)
    shift
    # restart [draft] [fixed] — same inline policy as start
    if [ -n "${1:-}" ]; then NST_DRAFT="$1"; NST_POLICY_INLINE=1; fi
    if [ -n "${2:-}" ]; then NST_FIXED="$2"; fi
    # RDMA channels need a settle window between container sets: an immediate
    # restart can fail with "invalid or duplicate core source channel" while the
    # previous ranks' queue pairs are still being torn down.
    for attempt in 1 2 3; do
      stop
      settle
      start
      wait_health 90 && exit 0
      echo "restart: attempt $attempt did not reach health"
    done
    echo "restart: still unhealthy — inspect docker logs $NAME" ;;
  test-api) test_api ;;
  tool-bench) shift; tool_bench "$@" ;;
  bench) shift; bench "$@" ;;
  game-bench) game_bench temp0 "${2:-}" "${3:-}" "${4:-}" ;;
  game-bench-no-temp) game_bench no-temp "${2:-}" "${3:-}" "${4:-}" ;;
  game-bench-content) content_bench code "${2:-}" ;;
  content-bench) content_bench "${2:-all}" "${3:-}" "${4:-}" ;;
  *) sed -n '3,25p' "$0" ;;
esac
