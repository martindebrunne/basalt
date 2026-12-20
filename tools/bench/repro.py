#!/usr/bin/env python3
"""The adaptive-advance crash bed: CONVERSATIONS large conversations growing turn by turn,
interleaved, until the KV pool squeezes the expert cache into shrinking under swaps.

Replays the shape of every crash in ~/Downloads/basalt-log (13:24, 14:13-14:43, 00:57):
3-5 conversations of 160k-540k tokens, turn checkpoints given back and taken, the peer
taking hundreds of experts, and a preemption at the end.  An engine crash shows up here as
retries and in the server ring as an "adaptive advance sync" error plus a restart banner.

Env: BASALT_URL, BASALT_API_KEY, BASALT_MODEL, REPRO_CONVS, REPRO_SEED, REPRO_MIN,
REPRO_TURN, REPRO_GAP, REPRO_STAGGER, REPRO_COLD, REPRO_RETRIES, REPRO_RETRY_S.
"""
import json, os, random, threading, time, urllib.error, urllib.request

URL = os.environ.get("BASALT_URL", "https://godzilla.tailecf292.ts.net/basalt")
KEY = os.environ.get("BASALT_API_KEY") or None
MODEL = os.environ.get("BASALT_MODEL") or "Qwen4-35B-A3B"
CONVERSATIONS = int(os.environ.get("REPRO_CONVS", "4"))
SEED_TOKENS = int(os.environ.get("REPRO_SEED", "340000"))
TURN_MAX_TOKENS = int(os.environ.get("REPRO_TURN", "1000"))
GAP = float(os.environ.get("REPRO_GAP", "6"))
IDLE_GAP = (max(0.2, GAP * 0.6), GAP * 1.5)
STAGGER = float(os.environ.get("REPRO_STAGGER", "12"))
RUN_S = float(os.environ.get("REPRO_MIN", "45")) * 60.0
RETRIES = int(os.environ.get("REPRO_RETRIES", "6"))
RETRY_S = float(os.environ.get("REPRO_RETRY_S", "25"))
REQ_TIMEOUT = 900.0

WORDS = """scheduler window expert swap pool checkpoint conversation park restore preempt cell
cache rank heat routed layer blob copy stream event fence sync launch kernel batch slot turn
answer reasoning draft accept window commit upkeep tier peer vram ram disk pinned borrowed
lends keeps residence residency table shrink sweep mapping arena page segment quantised
projection attention routing experts mixture gate up down dense sparse tensor matrix rows
columns bytes megabytes gigabytes latency throughput tokens prompt decode prefill generate
streaming heartbeat session affinity checkpoint bytes state disk queue writer eviction
residency complement spare place returned lands queued worker joins reads written counts
finite malformed bucket sums samples peak average median distribution skew tail head
memory address pointer mutable immutable offset layout stride alignment padding header
driver runtime device host peer bandwidth probe calibrated profile learned ranked pairs
windows rounds swaps copies staged deferred pinned pageable synchronisation illegal access
fault sync event record query success failure error warning note exit restart banner
elastic kv ceiling backed cells moved off cuda0 cuda1 takes gives back idle conversation
turn checkpoint reused prefix bytes pieces same different rotation cycle phase ladder
bench loadladder summary report concurrency scaling table performance tab totals reset
""".split()

_lock = threading.Lock()
_stats = {"turns": 0, "retries": 0, "errors": 0}


def log(msg):
    with _lock:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def post(path, payload):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    if KEY:
        req.add_header("Authorization", f"Bearer {KEY}")
    with urllib.request.urlopen(req, timeout=REQ_TIMEOUT) as r:
        return json.loads(r.read())


def seed_text(cid, n_tokens):
    rnd = random.Random(7000 + cid)
    n_chars = int(n_tokens * 6.3)   # measured on the smoke: ~6.3 chars per token on this corpus
    out, total = [], 0
    while total < n_chars:
        s = " ".join(rnd.choice(WORDS) for _ in range(rnd.randint(9, 22)))
        s = s[0].upper() + s[1:] + rnd.choice([".", ".", ".", ";", " — "])
        out.append(s)
        total += len(s) + 1
    return " ".join(out)


def turn_prompt(cid, n):
    return (f"\n\nTurn {n} (session {cid}): continue the analysis above without repeating it. "
            f"Write the next section in about {TURN_MAX_TOKENS} tokens — concrete claims, "
            f"named numbers, no recap of what is already there.")


def chat(hist, max_tokens):
    body = {"model": MODEL, "messages": hist, "max_tokens": max_tokens}
    for attempt in range(RETRIES + 1):
        try:
            return post("/v1/chat/completions", body)
        except urllib.error.HTTPError as e:
            if e.code == 400 and max_tokens > 250:
                body["max_tokens"] = max(200, max_tokens // 4)
                with _lock:
                    _stats["retries"] += 1
                log(f"  400 overflow — shortened to {body['max_tokens']} tokens")
                continue
            if e.code in (502, 503, 504) and attempt < RETRIES:
                with _lock:
                    _stats["retries"] += 1
                log(f"  HTTP {e.code} — engine reloading? retry in {RETRY_S:.0f}s")
                time.sleep(RETRY_S)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < RETRIES:
                with _lock:
                    _stats["retries"] += 1
                log(f"  {type(e).__name__}: {e} — retry in {RETRY_S:.0f}s")
                time.sleep(RETRY_S)
                continue
            raise


def run_conv(cid, stop_at):
    time.sleep(cid * STAGGER)
    rnd = random.Random(1000 + cid)
    hist = [{"role": "user", "content": seed_text(cid, SEED_TOKENS) + turn_prompt(cid, 1)}]
    n = 0
    while time.time() < stop_at:
        n += 1
        t0 = time.time()
        try:
            r = chat(hist, TURN_MAX_TOKENS)
        except Exception as e:
            with _lock:
                _stats["errors"] += 1
            log(f"c{cid} turn {n}: gave up — {type(e).__name__}: {e}")
            time.sleep(60.0)
            continue
        dt = time.time() - t0
        u = r.get("usage") or {}
        content = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        with _lock:
            _stats["turns"] += 1
        log(f"c{cid} turn {n}: prompt={u.get('prompt_tokens')} gen={u.get('completion_tokens')} "
            f"{dt:.1f}s ({(u.get('completion_tokens') or 0) / dt:.0f} t/s)")
        hist.append({"role": "assistant", "content": content})
        hist.append({"role": "user", "content": turn_prompt(cid, n + 1)})
        time.sleep(rnd.uniform(*IDLE_GAP))
    log(f"c{cid} done: {n} turns, history ~{len(hist)} messages")


def cold_start():
    """Unload the model first: the bench's first turn then pays a reload, and the post-reload
    expert-cache refill is the state crash #2 (01:42:04) came out of in ~2.5 minutes."""
    log("cold start: unloading the model ...")
    for _ in range(12):
        try:
            post("/v1/unload", {"model": MODEL})
            break
        except urllib.error.HTTPError as e:
            if e.code != 409:
                raise
            time.sleep(5.0)                       # busy: a request is in flight, wait for it
    for _ in range(30):
        time.sleep(4.0)
        try:
            if not post("/v1/status", None).get("loaded"):
                break
        except Exception:
            pass
    log("cold start: model unloaded")


def main():
    log(f"bed: {CONVERSATIONS} conversations x ~{SEED_TOKENS // 1000}k seed, "
        f"turn cap {TURN_MAX_TOKENS}, gap {IDLE_GAP}, stagger {STAGGER:.0f}s, "
        f"{RUN_S / 60:.0f} min, model {MODEL}, url {URL}")
    if os.environ.get("REPRO_COLD") == "1":
        cold_start()
    stop_at = time.time() + RUN_S
    threads = [threading.Thread(target=run_conv, args=(c, stop_at)) for c in range(CONVERSATIONS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=RUN_S + 1800.0)
    log(f"summary: turns={_stats['turns']} retries={_stats['retries']} errors={_stats['errors']} "
        f"wall={time.time() - (stop_at - RUN_S):.0f}s")


if __name__ == "__main__":
    main()