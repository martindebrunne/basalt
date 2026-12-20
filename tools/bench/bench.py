#!/usr/bin/env python3
"""The origin-vs-fork bench driver: phases P0..P5 over the API, one jsonl line per request.

P0 settle (3 short requests, dropped from the stats), P1a cold 200k prefill, P1b the same
prompt again (prefix-cache hit), P2 solo decode, P3/P4 decode at k=4/k=8, P5 the four-minute
storm: six conversations in turns of 1k while two 200k prompts land at t=60s and t=180s.
Every line carries the request's own timings (cache_n, prompt_ms, prompt_per_second,
predicted_ms, predicted_per_second, draft counts) and its wall clock; the report reads ttft
and the per-window goulots from the engine log slice, this file carries the rates.

Env: BASALT_URL, BASALT_MODEL. Usage: python3 bench.py <cell>   (cell = C1..C4, the jsonl name).
"""
import json, os, sys, threading, time, urllib.error, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crash"))
import repro  # the WORDS corpus and seed_text of the crash bed

URL = os.environ.get("BASALT_URL", "https://godzilla.tailecf292.ts.net/basalt")
MODEL = os.environ.get("BASALT_MODEL", "Qwen4-35B-A3B")
CELL = sys.argv[1] if len(sys.argv) > 1 else "cell"
OUT = os.environ.get("BENCH_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{CELL}.jsonl")
RETRIES, RETRY_S = 12, 30
_lock = threading.Lock()


def log(msg):
    with _lock:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def post(path, payload):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    last = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=900.0) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            last = e
            log(f"retry {attempt + 1}/{RETRIES} after {e}")
            time.sleep(RETRY_S)
    raise last


def ask(phase, cid, text, max_tokens, temperature=None):
    t0 = time.time()
    payload = {"model": MODEL, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": text}]}
    if temperature is not None:
        payload["temperature"] = temperature
    try:
        u = post("/v1/chat/completions", payload)
        rec = {"phase": phase, "cid": cid, "t0": round(t0, 3), "wall": round(time.time() - t0, 3),
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("usage", {}).get("completion_tokens"),
               "timings": u.get("timings"), "error": None}
        if phase == "P6":
            rec["text"] = ((u.get("choices") or [{}])[0].get("message") or {}).get("content", "")[:1200]
    except Exception as e:                                   # a refused or dead request is a datum too
        rec = {"phase": phase, "cid": cid, "t0": round(t0, 3), "wall": round(time.time() - t0, 3),
               "prompt_tokens": None, "completion_tokens": None, "timings": None, "error": str(e)[:200]}
    with _lock:
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    log(f"{phase} c{cid}: wall={rec['wall']}s prompt={rec['prompt_tokens']} gen={rec['completion_tokens']} "
        f"decode={((rec['timings'] or {}).get('predicted_per_second'))}t/s")
    return rec


def decode_tps(rec):
    t = rec.get("timings") or {}
    return t.get("predicted_per_second") or 0.0


def pctl(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def concurrent(phase, k, tokens, n_turns=1):
    ths = []
    for i in range(k):
        def run(i=i):
            for turn in range(n_turns):
                ask(phase, f"{phase}-{i}", repro.seed_text(9000 + 10 * i + turn, tokens), 512)
        th = threading.Thread(target=run)
        ths.append(th)
        th.start()
        time.sleep(0.05)                                      # a stagger of one hundredth, not a ladder
    for th in ths:
        th.join()


def storm(minutes=4.0):
    end = time.time() + minutes * 60
    ths = []

    def conv(cid):
        turn = 1
        while time.time() < end:
            ask("P5", cid, repro.seed_text(cid, 3000) + repro.turn_prompt(cid, turn), 1000)
            turn += 1
            time.sleep(1.5)

    def inject(at, cid):
        def run():
            time.sleep(max(0.0, at - (time.time() - (end - minutes * 60))))
            ask("P5-inject", cid, repro.seed_text(cid, 200000), 256)
        return run

    for cid in range(600, 606):
        t = threading.Thread(target=conv, args=(cid,))
        ths.append(t)
        t.start()
    for at, cid in ((60.0, 700), (180.0, 701)):
        t = threading.Thread(target=inject(at, cid))
        ths.append(t)
        t.start()
    for t in ths:
        t.join()
    while any(t.is_alive() for t in ths):
        time.sleep(5)


def eval_items():
    """Quality suite of the driver: verifiable answers, no reference model needed."""
    text = repro.seed_text(4242, 3000)
    words = text.split()
    # « ceiling » apparait plusieurs fois : la question ne porte que sur un mot unique,
    # sinon la reponse du modele peut viser une autre occurrence
    i = next(k for k in range(len(words) - 1)
             if words.count(words[k]) == 1 and words[k + 1].isalpha())
    return [
        ("math", "Compute exactly: 37 * 48. Answer with the number only.",
         lambda s: "1776" in s),
        ("math", "Compute exactly: the sum of all integers from 1 to 100. Answer with the number only.",
         lambda s: "5050" in s),
        ("math", "Compute exactly: 17 percent of 240. Answer with the number only.",
         lambda s: "40.8" in s or "40,8" in s),
        ("math", "Compute exactly: 2 to the power 10 minus 7. Answer with the number only.",
         lambda s: "1017" in s),
        ("string", "Reverse the word 'orchestre'. Answer with the letters only.",
         lambda s: "ertsehcro" in s),
        ("string", "Join 'basalt' and 'basalt' with a hyphen between them. Answer with the word only.",
         lambda s: "basalt-basalt" in s),
        ("code", "In Python, give the expression that prints [3, 2, 1] from [1, 2, 3]. Answer with the expression only.",
         lambda s: "[::-1]" in s),
        ("code", "In Python, name the call that sums a list of ints. Answer with the call only.",
         lambda s: "sum(" in s),
        ("logic", "All bloops are razzies; all razzies are lazzies. Are all bloops lazzies? Answer yes or no.",
         lambda s: "yes" in s),
        ("logic", "Which weighs more: a kilo of bloops or a kilo of razzies? Answer with one word.",
         lambda s: any(w in s for w in ("same", "equal", "egal", "pareil", "identique", "neither"))),
        ("format", "Reply with JSON only, no prose: {\"answer\": <six times seven>}.",
         lambda s: "42" in s),
        ("lang", "Traduis en anglais : « le chat dort sur le lit ».",
         lambda s: "cat" in s and "bed" in s),
        ("lang", "Ecris « good morning » en allemand.",
         lambda s: "guten" in s and "morgen" in s),
        ("extract", f"In the text below, which word comes right after « {words[i]} »? "
                    f"Answer with the word only.\n\n{text}",
         lambda s: words[i + 1] in s),
        ("count", f"How many words does the text below contain? Answer with the number only.\n\n{text}",
         lambda s: str(len(words)) in s),
    ]


def run_eval():
    items = eval_items()
    fam = {}
    correct = 0
    for n, (family, question, pred) in enumerate(items):
        rec = ask("P6", 800 + n, question, 128, temperature=0.0)
        ok = pred((rec.get("text") or "").lower())
        correct += ok
        f = fam.setdefault(family, [0, 0])
        f[0] += ok
        f[1] += 1
    score = {"phase": "P6-score", "cid": "score", "t0": round(time.time(), 3), "wall": 0.0,
             "prompt_tokens": None, "completion_tokens": None, "timings": None, "error": None,
             "score": {"correct": correct, "total": len(items),
                       "families": {k: f"{v[0]}/{v[1]}" for k, v in sorted(fam.items())}}}
    with _lock:
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(score) + "\n")
    log(f"P6 eval: {correct}/{len(items)} correct, families {fam}")
    return score


def summary():
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    print(f"\n== {CELL}: {len(rows)} requests ==")
    for phase in ("P0", "P1a", "P1b", "P2", "P3", "P4", "P5", "P5-inject"):
        rs = [r for r in rows if r["phase"] == phase]
        if not rs:
            continue
        rates = [decode_tps(r) for r in rs if r["completion_tokens"]]
        walls = [r["wall"] for r in rs]
        total = sum(rates)
        print(f"{phase:9s} n={len(rs):2d}  decode p50={pctl(rates, 0.5)} p95={pctl(rates, 0.95)}  "
              f"total={total:.0f}t/s  wall p50={pctl(walls, 0.5):.1f}s")
    sc = [r for r in rows if r.get("phase") == "P6-score"]
    if sc:
        s = sc[0]["score"]
        print(f"P6 eval   : {s['correct']}/{s['total']} correct, families {s['families']}")


if __name__ == "__main__":
    open(OUT, "w").close()
    t_start = time.time()
    for i in range(3):                                        # P0: clocks, residency, page cache
        ask("P0", 90 + i, repro.seed_text(90 + i, 8000), 128)
    ask("P1a", 99, repro.seed_text(99, 200000), 256)          # the cold prefill
    ask("P1b", 99, repro.seed_text(99, 200000), 256)          # and the same prompt again: the hit
    ask("P2", 98, repro.seed_text(98, 8000), 512)             # solo decode
    concurrent("P3", 4, 8000)                                 # k=4
    concurrent("P4", 8, 8000)                                 # k=8
    storm(4.0)                                                # the saturated goulot
    run_eval()                                                # quality: verifiable answers
    log(f"cell {CELL} done in {time.time() - t_start:.0f}s")
    summary()