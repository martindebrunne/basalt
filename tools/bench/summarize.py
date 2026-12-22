#!/usr/bin/env python3
"""summarize — construit summary.md / summary.csv / index.md depuis un OutDir de bench-suite.

Usage : python3 tools/bench/summarize.py <out-dir>

Lit, par cellule (sous-dossiers C1..C4) :
  driver.jsonl  lignes de phases P0..P5 (rates, walls, prefill, hit) ;
  bb.json       sortie basalt-bench (summary + results par repetition, commit) ;
  smi.csv       sampler v2 horodate (metrics hardware par GPU, Fenetre P4+P5) ;
  engine.log    slice du engine log (GPU-reach wait, elastic KV, done lines) ;
  driver.log    stderr du driver (archive).
Ecrit :
  summary.md    tableaux par cellule + deltas inter-cellules + tables hardware ;
  summary.csv   une ligne (cell, metric, value) ;
  index.md      metadatas du run (run-meta.json si present) + inventaire des artefacts.
Stdlib uniquement.
"""
import csv
import json
import os
import re
import sys
from datetime import datetime

PHASES = ["P0", "P1a", "P1b", "P2", "P3", "P4", "P5", "P5-inject"]
EXPECT = {"P0": 3, "P1a": 1, "P1b": 1, "P2": 1, "P3": 4, "P4": 8, "P5-inject": 2}


def pctl(vals, q):
    s = sorted(vals)
    if not s:
        return None
    return s[min(len(s) - 1, int(q * len(s)))]


def fmt(v, nd=1):
    if v is None:
        return "-"
    return f"{v:.{nd}f}"


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def driver_stats(path):
    rows = read_jsonl(path)
    out = {"n": len(rows), "phases": {}, "errors": 0}
    for ph in PHASES:
        rs = [r for r in rows if r.get("phase") == ph and r.get("timings")]
        if not rs:
            continue
        rates = [(r["timings"].get("predicted_per_second") or 0.0) for r in rs]
        walls = [r["wall"] for r in rs]
        st = {"n": len(rs), "p50": pctl(rates, 0.5), "p95": pctl(rates, 0.95),
              "total": sum(rates), "wall_p50": pctl(walls, 0.5)}
        if ph == "P1a":
            st["prompt_ms"] = rs[0]["timings"].get("prompt_ms")
            st["prefill_tps"] = rs[0]["timings"].get("prompt_per_second")
        if ph == "P1b":
            st["cache_n"] = rs[0]["timings"].get("cache_n")
        if ph in ("P3", "P4"):
            st["per_slot"] = sorted(rates)
        out["phases"][ph] = st
    out["errors"] = sum(1 for r in rows if r.get("error"))
    return out


def bb_stats(path):
    # un bb tue en cours de route laisse un bb.json vide ou tronque : cellule sommayee sans stats bb
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln for ln in f.read().strip().splitlines() if ln.strip()]
        bb = json.loads(lines[-1]) if lines else None
    except (UnicodeDecodeError, ValueError, IndexError):
        return None
    if not isinstance(bb, dict):
        return None
    out = {"commit": bb.get("commit"), "engine": bb.get("engine_version")}
    for s in bb.get("summary", []):
        out[s["test"]] = s
    reps = {}
    for r in bb.get("results", []):
        reps.setdefault(r["repetition"], {})[r["test"]] = r
    out["reps"] = reps
    return out


def smi_stats(path, win=None):
    """win = (h0,m0,s0,h1,m1,s1) tuples of ints for the P4+P5 window (HH:mm:ss)."""
    per = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        rd = csv.DictReader(f)
        for row in rd:
            try:
                idx = (row.get("index") or "").strip()
                ts = (row.get("ts") or "").strip()
                if win and ts:
                    h, m, s = (int(x) for x in ts.split(":"))
                    if not (win[0] * 3600 + win[1] * 60 + win[2] <= h * 3600 + m * 60 + s <= win[3] * 3600 + win[4] * 60 + win[5]):
                        continue
                per.setdefault(idx, {"mem": [], "clk": [], "pow": [], "util": []})
                per[idx]["mem"].append(int(float(row["memory_used_mib"])))
                per[idx]["clk"].append(int(float(row["clocks_sm"])))
                per[idx]["pow"].append(float(row["power_w"]))
                per[idx]["util"].append(int(float(row["util_gpu"])))
            except (ValueError, KeyError, TypeError):
                continue
    out = {}
    for idx, d in per.items():
        out[idx] = {"n": len(d["mem"]), "vram_min": min(d["mem"]), "vram_max": max(d["mem"]),
                    "clk_p50": pctl(d["clk"], 0.5), "clk_p95": pctl(d["clk"], 0.95),
                    "pow_p50": pctl(d["pow"], 0.5), "util_p50": pctl(d["util"], 0.5)}
    return out


def engine_stats(path):
    out = {}
    waits = []
    kv_first = kv_last = None
    done = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"GPU-reach wait ([\d.]+) ms", line)
            if m:
                waits.append(float(m.group(1)))
            if "elastic KV" in line:
                if kv_first is None:
                    kv_first = line.strip()
                kv_last = line.strip()
            if re.search(r"tokens = \d+ reused", line):
                done += 1
    out["pw_n"] = len(waits)
    out["pw_p50"] = pctl(waits, 0.5)
    out["pw_p95"] = pctl(waits, 0.95)
    out["kv_first"] = kv_first
    out["kv_last"] = kv_last
    out["done"] = done
    return out


def ts_window(rows, ph_start, ph_end):
    t0 = min(r["t0"] for r in rows if r["phase"] == ph_start)
    t1 = max(r["t0"] + r["wall"] for r in rows if r["phase"] == ph_end)
    a = datetime.fromtimestamp(t0)
    b = datetime.fromtimestamp(t1)
    return (a.hour, a.minute, a.second, b.hour, b.minute, b.second)


def cell_section(cell, d):
    L = [f"## {cell}", ""]
    ds = d["driver"]
    if ds:
        L += ["### Charge reelle (driver, client Mac)", "",
              "| Phase | n | decode p50 | p95 | total t/s | wall p50 |",
              "|---|---|---|---|---|---|"]
        for ph in PHASES:
            st = ds["phases"].get(ph)
            if not st:
                continue
            L.append(f"| {ph} | {st['n']} | {fmt(st['p50'])} | {fmt(st['p95'])} | "
                     f"{fmt(st['total'], 0)} | {fmt(st['wall_p50'])} s |")
        p1a = ds["phases"].get("P1a")
        p1b = ds["phases"].get("P1b")
        extra = []
        if p1a and p1a.get("prefill_tps"):
            extra.append(f"P1a prefill froid = {fmt(p1a['prefill_tps'], 0)} t/s "
                         f"({fmt((p1a.get('prompt_ms') or 0) / 1000.0)} s)")
        if p1b:
            extra.append(f"P1b hit = {fmt(p1b['wall_p50'])} s (cache_n {p1b.get('cache_n')})")
        if extra:
            L += ["", "; ".join(extra) + "."]
        L.append("")
    bs = d["bb"]
    if bs:
        reps = bs.get("reps", {})
        L += ["### Taux propres (basalt-bench, rep 1 froide / rep 2 chaude)", "",
              "| Fixture | r1 t/s | r2 t/s | accept r1/r2 % |", "|---|---|---|---|"]
        for t in ("tg conv", "tg struct", "tg prose"):
            r1 = reps.get(1, {}).get(t, {})
            r2 = reps.get(2, {}).get(t, {})
            L.append(f"| {t} | {fmt(r1.get('tok_s'))} | {fmt(r2.get('tok_s'))} | "
                     f"{fmt(r1.get('acceptance_pct'))} / {fmt(r2.get('acceptance_pct'))} |")
        for t in ("pp16384", "pp65536"):
            r1 = reps.get(1, {}).get(t, {})
            r2 = reps.get(2, {}).get(t, {})
            L.append(f"| {t} engine t/s | {fmt(r1.get('engine_tok_s'), 0)} | "
                     f"{fmt(r2.get('engine_tok_s'), 0)} | - |")
        L.append("")
        if bs.get("commit"):
            L.append(f"Commit : `{bs['commit']}` (engine {bs.get('engine')}).")
            L.append("")
    ev = d.get("eval")
    if ev:
        L += ["### Qualité de réponse (P6 eval, questions à réponse vérifiable)", "",
              f"Score : **{ev['correct']}/{ev['total']}** — familles : "
              + ", ".join(f"{k} {v}" for k, v in ev["families"].items()), ""]
    hw = d["hw"]
    hww = d["hw_win"]
    if hw or hww:
        L += ["### Metrics hardware (sampler v2)", "",
              "| GPU | fenetre | n | VRAM min/max MiB | clocks p50/p95 MHz | power p50 W | util p50 % |",
              "|---|---|---|---|---|---|---|"]
        for label, table in (("cellule entiere", hw), ("P4+P5", hww)):
            for idx in sorted(table):
                s = table[idx]
                L.append(f"| {idx} | {label} | {s['n']} | {s['vram_min']}/{s['vram_max']} | "
                         f"{fmt(s['clk_p50'], 0)}/{fmt(s['clk_p95'], 0)} | {fmt(s['pow_p50'])} | "
                         f"{fmt(s['util_p50'], 0)} |")
        L.append("")
    es = d["engine"]
    if es and es.get("pw_n"):
        L += ["### Goulot (engine log)", "",
              f"GPU-reach wait p50/p95 = {fmt(es['pw_p50'], 2)}/{fmt(es['pw_p95'], 2)} ms "
              f"({es['pw_n']} fenetres echantillonnees) ; done lines = {es['done']}."]
        if es.get("kv_last"):
            L.append("")
            L.append("Elastic KV (derniere ligne) : `" + es["kv_last"].split("basalt: ", 1)[-1] + "`")
        L.append("")
    return L


def eval_stats(path):
    for r in read_jsonl(path):
        if r.get("phase") == "P6-score" and r.get("score"):
            return r["score"]
    return None


def delta(a, b, key):
    va, vb = a.get(key), b.get(key)
    if va in (None, 0) or vb is None:
        return "-"
    return f"{(vb - va) / va * 100.0:+.1f} %"


def main():
    out_dir = sys.argv[1]
    cells = sorted(c for c in os.listdir(out_dir)
                   if os.path.isdir(os.path.join(out_dir, c)) and re.fullmatch(r"C\d", c))
    data = {}
    for c in cells:
        cd = os.path.join(out_dir, c)
        d = {}
        dj = os.path.join(cd, "driver.jsonl")
        d["driver"] = driver_stats(dj) if os.path.exists(dj) else None
        bj = os.path.join(cd, "bb.json")
        d["bb"] = bb_stats(bj) if os.path.exists(bj) else None
        sj = os.path.join(cd, "smi.csv")
        d["hw"] = smi_stats(sj) if os.path.exists(sj) else {}
        d["hw_win"] = {}
        if d["driver"] and os.path.exists(sj):
            rows = read_jsonl(dj)
            if any(r["phase"] == "P4" for r in rows) and any(r["phase"] == "P5" for r in rows):
                d["hw_win"] = smi_stats(sj, ts_window(rows, "P4", "P5"))
        ej = os.path.join(cd, "engine.log")
        d["engine"] = engine_stats(ej) if os.path.exists(ej) else None
        d["eval"] = eval_stats(dj) if os.path.exists(dj) else None
        data[c] = d

    md = ["# Summary bench — " + os.path.basename(out_dir), "",
          f"Genere le {datetime.now().strftime('%Y-%m-%d %H:%M')} par summarize.py.", ""]
    for c in cells:
        md += cell_section(c, data[c])

    md += ["## Deltas inter-cellules", ""]
    pairs = [("C2", "C1", "fork - origin, sans 3090"), ("C3", "C2", "fork avec - sans"),
             ("C4", "C1", "origin avec - sans"), ("C3", "C4", "fork - origin, avec 3090")]
    for a, b, label in pairs:
        if a not in data or b not in data:
            continue
        da, db = data[a]["driver"], data[b]["driver"]
        if not da or not db:
            continue
        md += [f"### {label} ({a} vs {b})", "",
               "| Metrique | delta |", "|---|---|"]
        for ph, key in (("P2", "solo decode p50"), ("P5", "tempete p50"), ("P4", "k=8 total")):
            sa, sb = da["phases"].get(ph), db["phases"].get(ph)
            if not sa or not sb:
                continue
            va = sa["p50"] if ph != "P4" else sa["total"]
            vb = sb["p50"] if ph != "P4" else sb["total"]
            md.append(f"| {key} | {delta({'v': va}, {'v': vb}, 'v')} |")
        pa, pb = da["phases"].get("P1a"), db["phases"].get("P1a")
        if pa and pb and pa.get("prefill_tps") and pb.get("prefill_tps"):
            md.append(f"| P1a prefill froid t/s | {delta({'v': pa['prefill_tps']}, {'v': pb['prefill_tps']}, 'v')} |")
        ba, bb2 = data[a]["bb"], data[b]["bb"]
        if ba and bb2:
            for t in ("tg conv", "tg struct", "tg prose"):
                r1 = ba["reps"].get(2, {}).get(t, {})
                r2 = bb2["reps"].get(2, {}).get(t, {})
                if r1.get("tok_s") and r2.get("tok_s"):
                    md.append(f"| bb {t} rep2 t/s (chaud) | {delta({'v': r2['tok_s']}, {'v': r1['tok_s']}, 'v')} |")
        ea, eb = data[a].get("eval"), data[b].get("eval")
        if ea and eb and eb.get("total"):
            va = ea["correct"] / ea["total"] * 100.0
            vb = eb["correct"] / eb["total"] * 100.0
            md.append(f"| P6 eval % correct | {delta({'v': va}, {'v': vb}, 'v')} |")
        md.append("")

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    with open(os.path.join(out_dir, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "metric", "value"])
        for c in cells:
            d = data[c]
            if d["driver"]:
                for ph, st in d["driver"]["phases"].items():
                    for k in ("n", "p50", "p95", "total", "wall_p50", "prefill_tps"):
                        if st.get(k) is not None:
                            w.writerow([c, f"driver.{ph}.{k}", round(st[k], 2)])
            if d["bb"]:
                for rep in (1, 2):
                    for t, r in d["bb"]["reps"].get(rep, {}).items():
                        for k in ("tok_s", "acceptance_pct", "engine_tok_s", "ms_per_window"):
                            if r.get(k) is not None:
                                w.writerow([c, f"bb.r{rep}.{t}.{k}", round(r[k], 2)])
            if d.get("eval"):
                w.writerow([c, "driver.P6.correct", d["eval"]["correct"]])
                w.writerow([c, "driver.P6.total", d["eval"]["total"]])
                for k, v in d["eval"]["families"].items():
                    w.writerow([c, f"driver.P6.family.{k}", v])
            for label, table in (("hw", d["hw"]), ("hw_p4p5", d["hw_win"])):
                for idx, s in table.items():
                    for k, v in s.items():
                        w.writerow([c, f"{label}.gpu{idx}.{k}", round(v, 2)])

    meta = {}
    mj = os.path.join(out_dir, "run-meta.json")
    if os.path.exists(mj):
        with open(mj, encoding="utf-8") as f:
            meta = json.load(f)
    idx = ["# Index du run", ""]
    for k in ("started", "finished", "cells", "keep_routing", "failures"):
        if k in meta:
            idx.append(f"- **{k}** : {meta[k]}")
    idx += ["", "## Artefacts", ""]
    for c in cells:
        idx.append(f"- `{c}/` : " + ", ".join(sorted(os.listdir(os.path.join(out_dir, c)))))
    idx += ["", f"- racine : " + ", ".join(sorted(x for x in os.listdir(out_dir)
                                                 if os.path.isfile(os.path.join(out_dir, x))))]
    with open(os.path.join(out_dir, "index.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(idx) + "\n")
    print(f"summarize: {len(cells)} cellules -> summary.md/summary.csv/index.md dans {out_dir}")


if __name__ == "__main__":
    main()