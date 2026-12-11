#!/usr/bin/env bash
# Content2000 coding benchmark for the GB10 TP16 core (v3: 51 tok/s reference).
#
# Measures the first 2,000 content tokens of the coding answer, with
# reasoning_effort=low. Thinking/reasoning tokens are excluded and the
# stream is closed as soon as the 2,000th content token arrives.
#
# Reference (v3 core gb10-tp16-202612102226, adaptive NST7): 51 tok/s content2000.
# Conditions: 16x GB10, GPU clocks capped at 2400 MHz (-lgc 0,2400), temperature 0,
# reasoning_effort=low (Kimi resolves minimal->low), MAX_TOKENS=12000, warm server
# (discard the first run of a boot). Run-to-run spread is about +-5%.
#
# Usage:
#   FLARE_BASE_URL=http://HEAD:8000/v1 FLARE_API_KEY=... ./scripts/bench-coding-low.sh
#
# Optional: FLARE_MODEL (default Kimi-K3.1-Pro), MAX_TOKENS (default 12000).
set -euo pipefail

BASE_URL="${FLARE_BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL="${FLARE_MODEL:-Kimi-K3.1-Pro}"
MAX_TOKENS="${MAX_TOKENS:-12000}"

export BENCH_URL="${BASE_URL%/}/chat/completions"
export BENCH_MODEL="$MODEL"
export BENCH_MAX="$MAX_TOKENS"
export BENCH_KEY="${FLARE_API_KEY:-}"

python3 - <<'PY'
import json, os, sys, time, urllib.request

url = os.environ["BENCH_URL"]
model = os.environ["BENCH_MODEL"]
max_tokens = int(os.environ["BENCH_MAX"])
key = os.environ.get("BENCH_KEY", "")
window = 2000

prompt = (
    "Create a complete, playable Snake game in a single HTML file using JavaScript "
    "and the canvas API. Include score tracking, increasing speed, collision detection, "
    "game over and restart. Then explain the game loop, the timing strategy and the cleanup."
)
body = {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": max_tokens,
    "temperature": 0,
    "seed": 0,
    "reasoning_effort": "low",
    "stream": True,
    "stream_options": {"include_usage": True},
}
headers = {"content-type": "application/json"}
if key:
    headers["Authorization"] = f"Bearer {key}"
request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)

times = []
t0 = time.time()
with urllib.request.urlopen(request, timeout=3600) as response:
    for line in response:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        delta = ((event.get("choices") or [{}])[0]).get("delta") or {}
        if delta.get("content"):
            times.append(time.time() - t0)
            if len(times) == window:
                break

if len(times) < window:
    print(json.dumps({
        "model": model,
        "metric": "content2000",
        "content_tokens": len(times),
        "error": f"answer reached only {len(times)} content tokens; increase MAX_TOKENS",
    }, indent=2), file=sys.stderr)
    raise SystemExit(1)

phase = times[-1] - times[0]
print(json.dumps({
    "model": model,
    "metric": "content2000",
    "reasoning_effort": "low",
    "content_tokens": window,
    "content2000_tps": round((window - 1) / phase, 2) if phase > 0 else None,
}, indent=2))
PY
