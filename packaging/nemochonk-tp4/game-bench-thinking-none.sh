#!/usr/bin/env bash
# Reproduces the Snake-game coding benchmark with reasoning turned off.
#
# Sends the same prompt to a running NemoChonk-Flash-422B-A24B Flare server with
# `reasoning_effort: "none"` and streams the response; prints per-stream decode
# speed (completion tokens / first-to-last content token time) and the aggregate
# speed (all completion tokens / wall from first to last content token).
#
# Usage:
#   BASE_URL=http://127.0.0.1:8000/v1 API_KEY=... ./game-bench-thinking-none.sh [streams]
#
# Environment: BASE_URL (default http://127.0.0.1:8000/v1), API_KEY (optional),
# MODEL (default NemoChonk-Flash-422B-A24B-Preview), STREAMS (or the first
# argument, default 1), MAX_TOKENS (default 4000), SEED (default 500).
set -euo pipefail
BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
API_KEY="${API_KEY:-}"
MODEL="${MODEL:-NemoChonk-Flash-422B-A24B-Preview}"
STREAMS="${1:-${STREAMS:-1}}"
MAX_TOKENS="${MAX_TOKENS:-4000}"
SEED="${SEED:-500}"
export BASE_URL API_KEY MODEL STREAMS MAX_TOKENS SEED
exec python3 - <<'PY'
import json, os, sys, threading, time, urllib.request

base = os.environ["BASE_URL"].rstrip("/")
key = os.environ["API_KEY"]
model = os.environ["MODEL"]
streams = int(os.environ["STREAMS"])
max_tokens = int(os.environ["MAX_TOKENS"])
seed = int(os.environ["SEED"])
prompt = ("Create a complete, playable Snake game in a single HTML file using JavaScript and the canvas API. "
          "Include score tracking, increasing speed, and game-over handling. Write the full code.")

headers = {"Content-Type": "application/json"}
if key:
    headers["Authorization"] = "Bearer " + key


def run(index, out):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed + index,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    r = {"status": None, "error": None, "first": None, "last": None, "content": 0, "reasoning": 0, "usage": None}
    try:
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=3600) as resp:
            r["status"] = resp.status
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data in ("", "[DONE]"):
                    continue
                ev = json.loads(data)
                if ev.get("usage"):
                    r["usage"] = ev["usage"]
                for ch in ev.get("choices", []):
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        now = time.time()
                        if r["first"] is None:
                            r["first"] = now
                        r["last"] = now
                        r["content"] += len(d["content"])
                    if d.get("reasoning_content"):
                        r["reasoning"] += len(d["reasoning_content"])
    except urllib.error.HTTPError as e:
        r["status"] = e.code
        r["error"] = e.read().decode("utf-8", "replace")[:300]
    except Exception as e:  # noqa: BLE001 - report any failure for this stream
        r["error"] = str(e)[:300]
    out[index] = r


res = [None] * streams
threads = [threading.Thread(target=run, args=(i, res)) for i in range(streams)]
t_start = time.time()
for t in threads:
    t.start()
for t in threads:
    t.join()

failed = [r for r in res if r["status"] != 200 or not r["usage"] or r["first"] is None]
if failed:
    for i, r in enumerate(res):
        if r in failed:
            print(f"stream {i}: status={r['status']} error={r['error']}", file=sys.stderr)
    sys.exit(1)

speeds = [r["usage"]["completion_tokens"] / (r["last"] - r["first"]) for r in res]
total_tokens = sum(r["usage"]["completion_tokens"] for r in res)
wall = max(r["last"] for r in res) - min(r["first"] for r in res)
reasoning = sum(r["usage"].get("completion_tokens_details", {}).get("reasoning_tokens") or 0 for r in res)
print(f"{streams} stream(s), max_tokens {max_tokens}, reasoning_effort none, {time.time() - t_start:.1f} s total")
print(f"  per stream: {sum(speeds) / len(speeds):.1f} tok/s (range {min(speeds):.1f} to {max(speeds):.1f})")
print(f"  together:   {total_tokens / wall:.1f} tok/s over {wall:.0f} s")
print(f"  completion tokens: {total_tokens} (reasoning tokens: {reasoning}; content chars: {sum(r['content'] for r in res)})")
PY
