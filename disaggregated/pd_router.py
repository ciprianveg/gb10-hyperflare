#!/usr/bin/env python3
"""Router for prefill/decode disaggregation on Flare (see prefill-decode-disaggregation.md (this folder)).

Flow for POST /v1/chat/completions and /v1/completions when pre-warming applies:
  1. warm: send the same request to the prefill instance with max_tokens 1 and no streaming, so it
     prefills the prompt and publishes the prompt-end checkpoint to the shared prefix-cache pool;
  2. barrier: wait BARRIER seconds, then until the prefill instance reports that it has written,
     handed over or skipped the checkpoint and has nothing left to hand over (its metrics), for at
     most BARRIER_TIMEOUT seconds or longer for long prompts; a warm request that the prefill instance answered from
     its own cache stores nothing, so only BARRIER is waited;
  3. decode: forward the client's request unchanged to the decode instance, which restores the
     checkpoint instead of prefilling, and relay the response byte for byte.
Pre-warming applies to every request in mode "always". In mode "busy" it applies only while the
decode instance has requests in flight or the router is already relaying another request, and only
to requests of at least WARM_CHARS bytes (a short prompt is cheaper to prefill directly). All other
requests, and every other path, are relayed to the decode instance. If the prefill instance cannot
be reached, the request is sent to the decode instance, which prefills locally. A request header
X-PD-Warm: always | off | busy | chars overrides the mode for that request.

Environment: P_URL, D_URL (http://host:port of the two instances), API_KEY (used for metrics and for
the warm request; client requests are relayed with the client's own Authorization header, so the
engine enforces the API key as without the router), WARM (busy | always | off | chars, default busy),
WARM_CHARS (default 16000), IDLE_SLOTS (8), BARRIER (seconds, default 0.5; 0.05 was measured too
short for this write-up's first attempts and is not used), BARRIER_TIMEOUT (default 3),
LISTEN (host:port, default 0.0.0.0:5002; pd-lib.sh sets it to the public port), LOG (file, default ~/flare-pd/router.log).
"""
import http.client
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

P_URL = os.environ["P_URL"]
D_URL = os.environ["D_URL"]
API_KEY = os.environ.get("API_KEY", "")  # used for metrics and for the warm request to the prefill instance
# Client requests are relayed with the client's own Authorization header, so the engine enforces the
# API key exactly as without the router (no header is sent on as no header).
WARM = os.environ.get("WARM", "always").lower()
WARM_CHARS = int(os.environ.get("WARM_CHARS", "16000"))  # requests smaller than this (bytes of JSON) are not pre-warmed
IDLE_SLOTS = float(os.environ.get("IDLE_SLOTS", "8"))  # free request slots of an idle decode instance (mode "busy")
BARRIER = float(os.environ.get("BARRIER", "0.5"))
BARRIER_TIMEOUT = float(os.environ.get("BARRIER_TIMEOUT", "3"))
BARRIER_PER_TOKEN = float(os.environ.get("BARRIER_PER_TOKEN", "0.00015"))  # seconds of waiting allowed per prompt token
IN_FLIGHT = ("flare_host_cache_outbound_in_flight",)  # transfers from the prefill instance to the pool in progress
LISTEN = os.environ.get("LISTEN", "0.0.0.0:5002")
LOG = os.environ.get("LOG", os.path.join(os.path.expanduser("~"), "flare-pd", "router.log"))
HDRS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
log_lock = threading.Lock()
inflight = 0  # requests this router is currently relaying; arrivals that see them are treated as a busy decode instance


def split(url):
    u = urlsplit(url)
    return u.hostname, u.port or 80


def log(entry):
    line = json.dumps(entry)
    with log_lock:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def metric(url, names):
    """Return {name: value} from an instance's /metrics (rank 0 only serves HTTP)."""
    try:
        c = http.client.HTTPConnection(*split(url), timeout=5)
        c.request("GET", "/metrics", headers={"Authorization": f"Bearer {API_KEY}"})
        body = c.getresponse().read().decode(errors="replace")
        c.close()
    except OSError:
        return None
    out = {}
    for line in body.splitlines():
        name, _, rest = line.partition(" ")
        if name.startswith("flare_") and line.startswith("flare_"):  # any flare_ series the caller asks for
            if name in names or name.split("{")[0] in names:
                try:
                    out[name] = out.get(name, 0) + float(rest.split()[0]) if rest.split()[0][0].isdigit() else 0
                except (ValueError, IndexError):
                    pass
    return out


# Counters that move when the prefill instance has dealt with a checkpoint: written to its local
# disk, handed to the pool, or skipped (a checkpoint larger than the local cache limit is not written)
PROGRESS = ("flare_host_cache_bytes_out_total", "flare_host_cache_disk_bytes", "flare_host_cache_memory_bytes",
            "flare_host_cache_stored_total", "flare_host_cache_store_skipped_total", "flare_host_cache_store_reasons_total",
            "flare_host_cache_root_records_total", "flare_host_cache_pool_refusal_drops_total")
STORED = PROGRESS   # kept under the earlier name for readers of this file


def request(target, method, path, body=None, timeout=60, auth=None):
    """auth: the Authorization value to send; default is the router's own key."""
    c = http.client.HTTPConnection(*split(target), timeout=timeout)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if auth is None:  # the router's own calls (metrics, warm request): the router's key
        headers["Authorization"] = f"Bearer {API_KEY}"
    elif auth:        # a relayed client request carries the client's header, or none if the client sent none
        headers["Authorization"] = auth
    c.request(method, path, body=body, headers=headers)
    return c, c.getresponse()


def parse_usage(tail):
    """usage object from the last streamed data event that carries one (brace matching, values only)."""
    i = tail.rfind(b'"usage"')
    if i < 0:
        return {}
    j = tail.find(b"{", i)
    depth = 0
    for k in range(j, len(tail)):
        if tail[k:k + 1] == b"{":
            depth += 1
        elif tail[k:k + 1] == b"}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(tail[j:k + 1].decode(errors="replace"))
                except ValueError:
                    return {}
    return {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def relay(self, method):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        t0 = time.time()
        conn, resp = request(D_URL, method, self.path, body, timeout=3600, auth=self.headers.get("Authorization") or "")
        self.send_response_only(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "date", "server"):
                self.send_header(k, v)
        kind = "stream" if "event-stream" in (resp.getheader("Content-Type") or "") else "fixed"
        self.send_header("Connection", "close")
        self.send_header("Transfer-Encoding", "chunked") if kind == "stream" else None
        self.end_headers()
        first = None
        tail = b""
        try:
            while True:
                chunk = resp.read1(65536) if kind == "stream" else resp.read(65536)
                if not chunk:
                    break
                now = time.time()
                if first is None and re.search(rb'"delta":\{"(content|reasoning_content|text)"', chunk + tail):
                    first = now - t0
                tail = (tail + chunk)[-6000:]
                if kind == "stream":
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if kind == "stream":
                self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()
        return t0, first, tail

    def do_GET(self):
        self.relay("GET")

    def do_DELETE(self):
        self.relay("DELETE")

    def do_POST(self):
        global inflight
        with log_lock:
            inflight += 1
        try:
            self.post()
        finally:
            with log_lock:
                inflight -= 1

    def post(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else None
        path = self.path.split("?")[0]
        mode = (self.headers.get("X-PD-Warm") or WARM).lower()  # a request may force "always" or "off"
        warm_wanted = (mode == "always" or (mode == "chars" and length >= WARM_CHARS)
                       or (mode == "busy" and length >= WARM_CHARS and (inflight > 1 or (metric(D_URL, ("flare_free_request_slots",)) or {}).get(
                           "flare_free_request_slots", IDLE_SLOTS) < IDLE_SLOTS)))
        if not raw or path not in ("/v1/chat/completions", "/v1/completions") or not warm_wanted:
            t0, first, tail = self.relay_post(raw)
            self.record("direct", None, 0.0, 0.0, t0, first, tail, length)
            return
        try:
            body = json.loads(raw)
        except ValueError:
            self.send_error(400, "invalid JSON")
            return
        warm = dict(body)
        warm["max_tokens"] = 1
        warm["stream"] = False
        for k in ("stream_options", "min_tokens", "ignore_eos", "n"):
            warm.pop(k, None)
        before = metric(P_URL, STORED) or {}
        t_w = time.time()
        warm_status, warm_ptokens, warm_cached = None, None, None
        try:  # if the prefill instance cannot be reached, the decode instance prefills locally
            conn, resp = request(P_URL, "POST", path, json.dumps(warm).encode(), timeout=3600)
            warm_resp = resp.read()
            warm_status = resp.status
            conn.close()
            try:
                usage = (json.loads(warm_resp).get("usage") or {}) if resp.status == 200 else {}
                warm_ptokens = usage.get("prompt_tokens")
                warm_cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            except ValueError:
                pass
        except OSError as e:
            log({"ts": round(t_w, 3), "mode": "warm-failed", "error": str(e)[:120]})
        warm_s = time.time() - t_w
        t_b = time.time()
        stored = False
        # The prefill instance served its warm request from its own cache: the prompt is already available
        # and nothing new is stored, so there is no store to wait for.
        reused = warm_cached is not None and warm_ptokens and warm_cached >= 0.99 * warm_ptokens
        # A large checkpoint takes longer to reach the pool (about 5 s for 400k prompt tokens): wait until the
        # prefill instance has nothing in flight for the pool, for at most a time that grows with the prompt.
        limit = max(BARRIER_TIMEOUT, (warm_ptokens or 0) * BARRIER_PER_TOKEN)
        time.sleep(BARRIER)
        while not reused:
            now = metric(P_URL, STORED)
            if now and any(now.get(k, 0) > before.get(k, 0) for k in set(now) | set(before)):
                stored = True
                in_flight = (metric(P_URL, IN_FLIGHT) or {}).get(IN_FLIGHT[0])
                if in_flight is None or float(in_flight) == 0:
                    break   # the checkpoint has been handed to the pool
            if time.time() - t_b >= limit:
                break       # give up waiting: the decode instance computes the prompt itself if it is not there
            time.sleep(0.05)
        barrier_s = time.time() - t_b
        t0, first, tail = self.relay_post(raw)
        self.record("routed", warm_status, warm_s, barrier_s, t0, first, tail, length, warm_ptokens, stored)

    def relay_post(self, raw):
        conn, resp = request(D_URL, "POST", self.path, raw, timeout=3600, auth=self.headers.get("Authorization") or "")
        self.send_response_only(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "date", "server"):
                self.send_header(k, v)
        stream = "event-stream" in (resp.getheader("Content-Type") or "")
        self.send_header("Connection", "close")
        if stream:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        first = None
        tail = b""
        t0 = time.time()
        try:
            while True:
                chunk = resp.read1(65536) if stream else resp.read(65536)
                if not chunk:
                    break
                if first is None and re.search(rb'"delta":\{"(content|reasoning_content|text)"', chunk + tail):
                    first = time.time() - t0
                tail = (tail + chunk)[-6000:]
                if stream:
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if stream:
                self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()
        return t0, first, tail

    def record(self, mode, warm_status, warm_s, barrier_s, t0, first, tail, nbytes, warm_ptokens=None, stored=None):
        usage = parse_usage(tail)
        cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        log({"ts": round(t0, 3), "mode": mode, "path": self.path.split("?")[0], "body_bytes": nbytes,
             "warm_status": warm_status, "warm_s": round(warm_s, 3), "barrier_s": round(barrier_s, 3),
             "warm_prompt_tokens": warm_ptokens, "warm_stored_seen": stored,
             "ttft_s": round(first, 3) if first is not None else None,
             "total_s": round(time.time() - t0, 3), "prompt_tokens": usage.get("prompt_tokens"),
             "cached_tokens": cached, "completion_tokens": usage.get("completion_tokens")})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    host, port = LISTEN.rsplit(":", 1)
    log({"ts": time.time(), "mode": "start", "P_URL": P_URL, "D_URL": D_URL, "WARM": WARM, "WARM_CHARS": WARM_CHARS,
         "BARRIER": BARRIER, "BARRIER_TIMEOUT": BARRIER_TIMEOUT})
    print(f"pd-router listening on {LISTEN}: prefill {P_URL}, decode {D_URL}, warm mode {WARM}", flush=True)
    Server((host, int(port)), Handler).serve_forever()
