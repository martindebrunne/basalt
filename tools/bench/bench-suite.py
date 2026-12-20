#!/usr/bin/env python3
"""bench-suite — orchestrateur Mac de la matrice de bench origin vs fork.

Lance a la main sur le Mac :

    python3 tools/bench/bench-suite.py --out-dir <dossier> [--cells C1,C2,C3,C4]
                                       [--keep-routing] [--keep-windows]

Topologie (plan .kilo/plans/1796936237786-bench-suite-script.md) :
  Mac       = cerveau + foyer des resultats : ce script, le driver (bench.py), summarize.py ;
  Windows   = hote d'execution : le watchdog boot-watchdog.ps1 possede le cycle de vie du server
              basalt (changement de hash de boot-services.json OU mort du process -> relance
              lazy) ; canal Mac->Windows = winremote-mcp en HTTP (MCP JSON-RPC) ;
  resultats = ecrits cote Mac uniquement dans --out-dir ; Windows ne garde que des transitoires
              dans D:\\bench-tmp\\, supprimes des le rapatriement de chaque cellule.

Par cellule : snapshot du routing (une fois) -> ecriture du routing -> attente de la relance
lazy -> sampler hardware -> basalt-bench (server lazy-idle, ~0 VRAM) -> rapatriement +
suppression des transitoires -> warmup -> driver local -> cooldown -> summarize.
Fin : restore du routing d'origine, warmup, summarize, index.
"""
import argparse
import base64
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

MCP_URL = "https://godzilla.tailecf292.ts.net/winremote-mcp/mcp"
BASALT_URL = "https://godzilla.tailecf292.ts.net/basalt"
MODEL = "Qwen4-35B-A3B"
MODEL_FILE = r"D:\Models\Qwen4-35B-A3B-Uncensored\UD-Q8_K_XL\Qwen4-35B-A3B-UD-Q8_K_XL.basalt"

WIN_BOOT = r"C:\Users\Asha-\Desktop\winremote-mcp\boot-services.json"
WIN_SAVES = r"C:\Users\Asha-\Desktop\winremote-mcp\saves"
WIN_WATCHDOG = r"C:\Users\Asha-\Desktop\winremote-mcp\boot-watchdog.ps1"
WIN_TMP = r"D:\bench-tmp"
WIN_SAMPLER = r"D:\bench\smi-sampler.ps1"
WIN_BENCH_PY = r"D:\bench\bench.py"
WIN_ENGINE_LOG = r"C:\Users\Asha-\.cache\basalt\611355ee22727c4c\engine.log"

PKG_V2 = r"C:\Users\Asha-\Desktop\basalt\basalt-v0.7.3-windows-x64-peer3090-v2"
PKG_ORIGIN = r"C:\Users\Asha-\Desktop\basalt\basalt-v0.7.3-windows-x64-origin-v1"

CELLS = {
    "C1": {"pkg": PKG_ORIGIN, "config": r"D:\models\bench_C1.json", "peer": False},
    "C2": {"pkg": PKG_V2, "config": r"D:\models\bench_C2.json", "peer": False},
    "C3": {"pkg": PKG_V2, "config": r"D:\models\bench_C3.json", "peer": True},
    "C4": {"pkg": PKG_ORIGIN, "config": r"D:\models\bench_C4.json", "peer": True},
}
# P6 = 15 questions vérifiables + 1 ligne de score (garder en phase avec eval_items de bench.py)
EXPECT_PHASES = {"P0": 3, "P1a": 1, "P1b": 1, "P2": 1, "P3": 4, "P4": 8, "P5-inject": 2,
                 "P6": 15, "P6-score": 1}
P5_MIN = 40
READY_BUDGET = 150
BB_BUDGET = 300
COOLDOWN_S = 120


class Mcp:
    """Minimal MCP streamable-HTTP client (initialize + tools/call)."""

    def __init__(self, url):
        self.url = url
        self.sid = None
        self.id = 0
        self.log = None
        self._post(self._payload("initialize", {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "bench-suite", "version": "0.1"}}))
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _payload(self, method, params):
        self.id += 1
        return {"jsonrpc": "2.0", "id": self.id, "method": method, "params": params}

    def _post(self, payload):
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json, text/event-stream")
        if self.sid:
            req.add_header("Mcp-Session-Id", self.sid)
        with urllib.request.urlopen(req, timeout=180) as r:
            if not self.sid:
                self.sid = r.headers.get("Mcp-Session-Id") or self.sid
            body = r.read().decode()
        body = body.strip()
        if body.startswith("{"):
            return json.loads(body)
        out = None
        for line in body.splitlines():
            if line.startswith("data:"):
                out = json.loads(line[5:].strip())
        return out or {}

    def call(self, name, args):
        t0 = time.time()
        msg = self._post(self._payload("tools/call", {"name": name, "arguments": args}))
        res = msg.get("result", {})
        txt = "".join(c.get("text", "") for c in res.get("content", []))
        # winremote prefixe chaque sortie de "[task:<id>] " : a retirer avant parse
        txt = re.sub(r"^\[task:[0-9a-f]+\]\s?", "", txt)
        head = str(args.get("command") or args.get("path") or "")[:60].replace("\n", " ")
        if self.log:
            self.log(f"mcp {name} {head!r} -> {time.time() - t0:.1f}s"
                     + (" ERR" if res.get("isError") else ""))
        if res.get("isError"):
            raise RuntimeError(f"{name}: {txt[:400]}")
        return txt

    def shell(self, command, timeout=120):
        return self.call("Shell", {"command": command, "timeout": timeout})

    def download(self, win_path):
        # FileDownload repond "base64:<n>bytes:<payload>" ; fichier vide = "(no output)"
        txt = self.call("FileDownload", {"path": win_path}).strip()
        if txt.startswith("base64:"):
            txt = txt.split(":", 2)[2]
        txt = "".join(txt.split())
        if not txt or txt == "(nooutput)":
            return b""
        return base64.b64decode(txt + "=" * (-len(txt) % 4))


class Log:
    def __init__(self, path):
        self.path = path

    def __call__(self, msg):
        line = datetime.now().strftime("%H:%M:%S") + " " + msg
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def http_up(url, timeout=5):
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def warmup(url, log):
    body = json.dumps({"model": MODEL, "max_tokens": 8,
                       "messages": [{"role": "user", "content": "warmup"}]}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()
    log(f"warmup done in {time.time() - t0:.1f}s")
    return time.time() - t0


def routing_read(mcp):
    return json.loads(mcp.shell(f"Get-Content -LiteralPath '{WIN_BOOT}' -Raw"))


def routing_write(mcp, cfg, save_backup=False, log=None):
    text = json.dumps(cfg, indent=2)
    cmd = ("CONFIRM=1\n"
           "$cfg = @'\n" + text + "\n'@\n"
           f"Set-Content -LiteralPath '{WIN_BOOT}' -Value $cfg -Encoding utf8\n")
    mcp.shell(cmd)
    if save_backup and log:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        mcp.shell(f"Copy-Item -LiteralPath '{WIN_BOOT}' '{WIN_SAVES}\\{ts}-boot-services.json'\n"
                  f"Add-Content -LiteralPath '{WIN_SAVES}\\INDEX.md' -Value "
                  f"'\"{ts} bench-suite snapshot avant rerouting ; restauration : Copy-Item "
                  f"saves\\{ts}-boot-services.json {WIN_BOOT}'\"\n")


def set_basalt_entry(cfg, pkg, config):
    svc = next(s for s in cfg["services"] if s["name"] == "basalt")
    # --lazy : le server ne preload pas son engine, donc pas de second engine 34.7 GiB
    # qui compete VRAM/RAM avec celui de basalt-bench pendant la cellule
    svc["args"] = ["-m", "serve.server", "--engine-bin",
                   os.path.join(pkg, "bin", "basalt.exe"), "--config", config, "--lazy"]
    svc["cwd"] = pkg
    return svc


def wait_ready(mcp, cell, log, budget=READY_BUDGET, binp=None):
    # Le port reste up pendant la fenetre de swap (ancien server qui écoute encore) et
    # l'entry des cellules est --lazy (aucun engine au boot) : le discriminant est la
    # cmdline de serve.server, qui porte --engine-bin du paquet de la cellule.
    binp = binp or os.path.join(CELLS[cell]["pkg"], "bin", "basalt.exe")
    # le transport winremote corrompt les and/or dans une commande mono-ligne :
    # conditions en WQL -Filter (un seul token pour le parseur PS) ou bloc simple
    query = ("Get-CimInstance Win32_Process -Filter \"CommandLine LIKE '%serve.server%'\" | "
             "Where-Object { $_.Name -ne 'powershell.exe' } | "
             "Select-Object -First 1 -ExpandProperty CommandLine")
    t0 = time.time()
    killed = False
    while time.time() - t0 < budget:
        txt = mcp.shell(query)
        up = http_up(BASALT_URL)
        log(f"{cell}: wait_ready binp={binp in txt} up={up} txt={txt[:90]!r}")
        if binp in txt and up:
            log(f"{cell}: service up (lazy), engine = {binp}")
            return
        if not killed and time.time() - t0 > budget * 0.8:
            log(f"{cell}: engine pas encore swappe, kill fallback")
            kill_basalt(mcp)
            killed = True
        time.sleep(3)
    raise RuntimeError(f"{cell}: engine cmdline still mismatched after {budget}s")


def kill_basalt(mcp, engines_only=False):
    # engines_only : ne tue que les engines (le server reste up -> le watchdog ne
    # relance pas -> son orphan kill ne tue pas l'engine de bb). Sinon server+engines.
    filt = ("Name='basalt.exe'" if engines_only else
            "Name='basalt.exe' OR (CommandLine LIKE '%serve.server%' AND ProcessId != $PID)")
    mcp.shell("Get-CimInstance Win32_Process -Filter \"" + filt + "\" | "
              "ForEach-Object { Stop-Process -Id $_.ProcessId -Force "
              "-ErrorAction SilentlyContinue }")


def preflight(mcp, log):
    # la classe d'erreurs la plus chère de la v3 : config illisible au boot du server
    # (BOM de PS 5.1) vue 13 min par cellule avant d'être diagnostiquée
    for c in ("C1", "C2", "C3", "C4"):
        txt = mcp.shell(f"[System.IO.File]::ReadAllBytes('D:\\models\\bench_{c}.json')[0]; "
                        f"Get-Content -LiteralPath 'D:\\models\\bench_{c}.json' -Raw | "
                        f"ConvertFrom-Json | Out-Null")
        if txt.strip() != "123":
            raise RuntimeError(f"preflight: bench_{c}.json premier octet = {txt.strip()!r} (BOM ?)")
    log("preflight: 4 configs bench parsables et sans BOM")


def watchdog_check(mcp, log):
    txt = mcp.shell("Get-CimInstance Win32_Process -Filter \"Name='powershell.exe'\" | "
                    "Where-Object { $_.CommandLine -like '*boot-watchdog.ps1*' } | "
                    "Measure-Object | Select-Object -ExpandProperty Count")
    if txt.strip() in ("", "0"):
        log("watchdog absent -> start boot-watchdog.ps1")
        mcp.shell("Start-Process powershell -WindowStyle Hidden -ArgumentList "
                  f"'-NoProfile','-ExecutionPolicy','Bypass','-File','{WIN_WATCHDOG}'")
        time.sleep(5)


def sampler_start(mcp, cell):
    mcp.shell(f"if (-not (Test-Path '{WIN_TMP}')) {{ New-Item -ItemType Directory -Path '{WIN_TMP}' | Out-Null }}")
    mcp.shell("Start-Process powershell -WindowStyle Hidden -ArgumentList "
              f"'-NoProfile','-ExecutionPolicy','Bypass','-File','{WIN_SAMPLER}',"
              f"'-Out','{WIN_TMP}\\smi-{cell}.csv','-Minutes','45'")


def sampler_stop(mcp):
    # le shell qui tue porte lui-meme le pattern dans sa cmdline : exclusion par PID
    mcp.shell("Get-CimInstance Win32_Process -Filter \"CommandLine LIKE '%smi-sampler.ps1%' "
              "AND ProcessId != $PID\" | "
              "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")


def bb_start(mcp, cell):
    spec = CELLS[cell]
    bb = os.path.join(spec["pkg"], "bin", "basalt-bench.exe")
    args = ["--model", MODEL_FILE, "--gpu", "1,0" if spec["peer"] else "1"]
    if spec["peer"]:
        args += ["--gpu-mode", "peer", "--peer-reserve-mib", "1024"]
    args += ["-t", "conv,struct,prose", "-p", "16384,65536", "-r", "2", "--seed", "1",
             "-o", "json", "--logs", f"{WIN_TMP}\\bb-{cell}-logs",
             "--kv", "int8", "--max-context", "786432", "--resident-experts",
             "--vram-reserve-mib", "2048", "--ram-reserve-mib", "16384",
             "--script-filter", "auto"]
    out = WIN_TMP + f"\\bb-{cell}.out"
    err = WIN_TMP + f"\\bb-{cell}.err"
    # Start-Process + redirect fait bloquer l'appel Shell jusqu'a la mort de bb (bb herite
    # du pipe MCP) : WMI Create detache l'arbre du pipe, l'appel revient immediatement
    cl = ("cmd /c " + bb + " " + " ".join(args) + " > " + out + " 2> " + err)
    txt = mcp.shell("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
                    "-Arguments @{CommandLine='" + cl + "'; CurrentDirectory='" + spec["pkg"] + "'}; "
                    "\"rv=\" + $r.ReturnValue + \" pid=\" + $r.ProcessId", timeout=60)
    if "rv=0 " not in txt:
        raise RuntimeError(f"bb {cell}: WMI Create failed: {txt[:200]!r}")


def bb_poll(mcp, cell, log):
    t0 = time.time()
    seen = set()
    timeouts = 0
    while time.time() - t0 < BB_BUDGET:
        try:
            txt = mcp.shell("Get-CimInstance Win32_Process -Filter \"Name='basalt-bench.exe'\" | "
                            "Measure-Object | Select-Object -ExpandProperty Count", timeout=170)
            timeouts = 0
        except RuntimeError:
            timeouts += 1
            log(f"bb {cell}: poll timeout ({timeouts}/3), machine saturee ?")
            if timeouts >= 3:
                return False
            time.sleep(10)
            continue
        if txt.strip() in ("", "0"):
            return True
        try:
            tail = mcp.shell(f"Get-Content -LiteralPath '{WIN_TMP}\\bb-{cell}.err' -Tail 3 "
                             "-ErrorAction SilentlyContinue", timeout=170)
            for line in tail.splitlines():
                if line.strip() and line not in seen:
                    seen.add(line)
                    log(f"bb {cell}: {line.strip()}")
        except RuntimeError:
            pass
        time.sleep(10)
    return False


def engine_slice(mcp, cell, off0):
    mcp.shell("CONFIRM=1\n"
              f"$log = '{WIN_ENGINE_LOG}'\n"
              f"$len0 = {off0}\n"
              "$fs = [System.IO.File]::Open($log, 'Open', 'Read', 'ReadWrite')\n"
              "[void]$fs.Seek($len0, 'Begin')\n"
              "$sr = New-Object System.IO.StreamReader($fs)\n"
              "$buf = $sr.ReadToEnd()\n"
              "$sr.Close(); $fs.Close()\n"
              f"[System.IO.File]::WriteAllText('{WIN_TMP}\\slice-{cell}.log', $buf)\n")


def repatriate(mcp, cell, out_cell, log):
    files = {
        f"{WIN_TMP}\\bb-{cell}.out": "bb.json",
        f"{WIN_TMP}\\bb-{cell}.err": "bb.err",
        f"{WIN_TMP}\\slice-{cell}.log": "engine.log",
        f"{WIN_TMP}\\smi-{cell}.csv": "smi.csv",
    }
    logs_dir = f"{WIN_TMP}\\bb-{cell}-logs"
    listing = mcp.shell(f"Get-ChildItem -LiteralPath '{logs_dir}' -File -ErrorAction SilentlyContinue | "
                        "Select-Object -ExpandProperty Name")
    for name in [n for n in listing.splitlines() if n.strip()]:
        files[f"{logs_dir}\\{name.strip()}"] = os.path.join("bb-logs", name.strip())
    hashes = mcp.shell("Get-FileHash -Algorithm SHA256 " +
                       ",".join("'" + p + "'" for p in files) +
                       " | ForEach-Object { \"$($_.Hash) $($_.Path)\" }")
    win_hashes = {}
    for line in hashes.splitlines():
        parts = line.strip().split(" ", 1)
        if len(parts) == 2:
            win_hashes[parts[1].lower()] = parts[0].lower()
    for win_path, rel in files.items():
        data = mcp.download(win_path)
        dst = os.path.join(out_cell, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
        mac_hash = hashlib.sha256(data).hexdigest().lower()
        wh = win_hashes.get(win_path.lower())
        if wh and wh != mac_hash:
            log(f"{cell}: HASH MISMATCH {rel} (win {wh[:12]} vs mac {mac_hash[:12]})")
        else:
            log(f"{cell}: repatriated {rel} ({len(data)} bytes, sha256 ok)")
    return sorted(files.values())


def delete_transients(mcp, cell):
    mcp.shell("CONFIRM=1\n"
              f"Remove-Item -LiteralPath '{WIN_TMP}\\smi-{cell}.csv','{WIN_TMP}\\bb-{cell}.out',"
              f"'{WIN_TMP}\\bb-{cell}.err','{WIN_TMP}\\slice-{cell}.log' -Force -ErrorAction SilentlyContinue\n"
              f"Remove-Item -LiteralPath '{WIN_TMP}\\bb-{cell}-logs' -Recurse -Force -ErrorAction SilentlyContinue\n")


def driver_run(cell, out_cell, log):
    env = dict(os.environ)
    env["BENCH_OUT"] = os.path.join(out_cell, "driver.jsonl")
    env["BASALT_URL"] = BASALT_URL
    dlog = open(os.path.join(out_cell, "driver.log"), "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "bench.py"), cell],
                         env=env, stdout=subprocess.PIPE, stderr=dlog, text=True)
    for line in p.stdout:
        log(f"driver {cell}: {line.rstrip()}")
    p.wait()
    dlog.close()
    return p.returncode


def phase_check(out_cell, log, cell):
    rows = []
    with open(os.path.join(out_cell, "driver.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    counts = {}
    for r in rows:
        counts[r["phase"]] = counts.get(r["phase"], 0) + 1
    ok = all(counts.get(p) == n for p, n in EXPECT_PHASES.items()) and counts.get("P5", 0) >= P5_MIN
    log(f"{cell}: phases {counts} -> {'ok' if ok else 'MISMATCH'}")
    return ok


def summarize(out_dir, log):
    p = subprocess.run([sys.executable, os.path.join(HERE, "summarize.py"), out_dir],
                       capture_output=True, text=True)
    log("summarize: " + (p.stdout or p.stderr).strip())
    return p.returncode == 0


def write_meta(path, meta):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cells", default="C1,C2,C3,C4")
    ap.add_argument("--keep-routing", action="store_true")
    ap.add_argument("--keep-windows", action="store_true")
    ap.add_argument("--mcp-url", default=MCP_URL)
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    run_start = time.time()
    log = Log(os.path.join(out_dir, "run.log"))
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    mcp = Mcp(args.mcp_url)
    mcp.log = log
    log(f"bench-suite start: cells={cells} out={out_dir} keep-routing={args.keep_routing} "
        f"keep-windows={args.keep_windows}")

    watchdog_check(mcp, log)
    preflight(mcp, log)
    cfg0 = routing_read(mcp)
    orig_entry = copy.deepcopy(next(s for s in cfg0["services"] if s["name"] == "basalt"))
    with open(os.path.join(out_dir, "boot-services.start.json"), "w", encoding="utf-8") as f:
        json.dump(cfg0, f, indent=2)

    meta = {"started": datetime.now().isoformat(timespec="seconds"), "cells": cells,
            "keep_routing": args.keep_routing, "per_cell": {}, "failures": []}
    failed = False
    for cell in cells:
        spec = CELLS[cell]
        out_cell = os.path.join(out_dir, cell)
        os.makedirs(out_cell, exist_ok=True)
        t_start = time.time()
        meta["per_cell"][cell] = {"status": "running"}
        write_meta(os.path.join(out_dir, "run-meta.json"), meta)
        try:
            log(f"== {cell} : routing -> {spec['pkg']} / {spec['config']} (peer={spec['peer']})")
            log(mcp.shell("nvidia-smi --query-gpu=index,memory.used,clocks.sm,power.draw,"
                          "utilization.gpu --format=csv,noheader").replace("\n", " | "))
            off0 = int(mcp.shell(f"(Get-Item -LiteralPath '{WIN_ENGINE_LOG}').Length").strip())
            cfg = copy.deepcopy(cfg0)
            set_basalt_entry(cfg, spec["pkg"], spec["config"])
            routing_write(mcp, cfg, save_backup=(cell == cells[0]), log=log)
            back = routing_read(mcp)
            svc = next(s for s in back["services"] if s["name"] == "basalt")
            want = next(s for s in cfg["services"] if s["name"] == "basalt")
            if svc["args"] != want["args"] or svc["cwd"] != want["cwd"]:
                raise RuntimeError("routing readback mismatch")
            log(f"{cell}: routing written + readback ok")
            wait_ready(mcp, cell, log)
            sampler_start(mcp, cell)
            # parite v1 : bb tourne machine propre. On ne tue que les engines : le server
            # doit rester up, sinon le watchdog relance et son orphan kill tue l'engine bb
            # une tentative de plus si le json bb revient vide : les cells peer meurent
            # parfoit au pic VRAM du pp65536 (buffers 12.25 GiB vs ~2 GiB libres)
            for attempt in (1, 2):
                kill_basalt(mcp, engines_only=True)
                # parite v1 : cache de conversation de la cellule froid (dir partage entre
                # l'engine du server et celui de bb ; des pages stale tuent la prose)
                mcp.shell("CONFIRM=1\nRemove-Item -LiteralPath 'D:\\basalt-bench-cache\\{cell}' "
                          "-Recurse -Force -ErrorAction SilentlyContinue")
                log(f"{cell}: engines killed + cache {cell} removed (v1 parity), attempt {attempt}/2")
                bb_start(mcp, cell)
                if not bb_poll(mcp, cell, log):
                    raise RuntimeError("basalt-bench still running after budget")
                if mcp.download(WIN_TMP + f"\\bb-{cell}.out"):
                    break
                log(f"{cell}: basalt-bench died with empty json (attempt {attempt}/2)")
            else:
                raise RuntimeError("basalt-bench empty json after 2 attempts")
            log(f"{cell}: basalt-bench done in {time.time() - t_start:.0f}s")
            engine_slice(mcp, cell, off0)
            repatriate(mcp, cell, out_cell, log)
            # parite v1 : le driver tourne sur un cache conversation froid (en v1 le driver
            # precedait bb ; ici bb a rempli le dir partage et ecraserait le pool KV du
            # server engine pendant le driver)
            mcp.shell("CONFIRM=1\nRemove-Item -LiteralPath 'D:\\basalt-bench-cache\\{cell}' "
                      "-Recurse -Force -ErrorAction SilentlyContinue")
            wait_ready(mcp, cell, log)
            w = warmup(BASALT_URL, log)
            meta["per_cell"][cell]["warmup_s"] = round(w, 1)
            log(f"{cell}: driver start")
            rc = driver_run(cell, out_cell, log)
            if rc != 0:
                raise RuntimeError(f"driver exit {rc}")
            if not phase_check(out_cell, log, cell):
                raise RuntimeError("phase counts mismatch")
            sampler_stop(mcp)
            # apres sampler_stop : le sampler ecrit son csv jusqu'a sa mort, supprimer
            # avant le laisserait sur Windows
            if not args.keep_windows:
                delete_transients(mcp, cell)
            meta["per_cell"][cell]["status"] = "done"
            meta["per_cell"][cell]["seconds"] = round(time.time() - t_start)
            write_meta(os.path.join(out_dir, "run-meta.json"), meta)
            summarize(out_dir, log)
            log(f"{cell}: done in {time.time() - t_start:.0f}s; cooldown {COOLDOWN_S}s")
            time.sleep(COOLDOWN_S)
        except Exception as e:
            failed = True
            meta["per_cell"][cell]["status"] = "failed"
            meta["per_cell"][cell]["error"] = str(e)[:300]
            meta["failures"].append(cell)
            write_meta(os.path.join(out_dir, "run-meta.json"), meta)
            log(f"CELL FAILED {cell}: {e}")
            try:
                sampler_stop(mcp)
                # tuer bb engine + server pour laisser un etat propre au restore / cellule suivante
                kill_basalt(mcp)
            except Exception:
                pass

    if not args.keep_routing:
        log("== restore original routing")
        cfg = copy.deepcopy(cfg0)
        svc = next(s for s in cfg["services"] if s["name"] == "basalt")
        svc.clear()
        svc.update(orig_entry)
        routing_write(mcp, cfg)
        obin = None
        oargs = orig_entry.get("args", [])
        for i, a in enumerate(oargs):
            if a == "--engine-bin" and i + 1 < len(oargs):
                obin = oargs[i + 1]
        wait_ready(mcp, cells[-1], log, binp=obin)
        warmup(BASALT_URL, log)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    write_meta(os.path.join(out_dir, "run-meta.json"), meta)
    summarize(out_dir, log)
    left = mcp.shell("Get-ChildItem -LiteralPath '" + WIN_TMP + "' -ErrorAction SilentlyContinue | "
                     "Select-Object -ExpandProperty Name")
    left = left.strip()
    if left in ("", "(no output)"):
        left = ""
    log("WINDOWS RESULTS: " + ("none" if not left else left.replace("\n", ", ")))
    log(f"bench-suite DONE in {time.time() - run_start:.0f}s total; failures={meta['failures']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()