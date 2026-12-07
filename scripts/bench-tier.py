#!/usr/bin/env python3
"""三档参数 A/B 基准：固定 prompt，每个变体重启引擎，取第二轮热态数据。

用法：
    python3 bench-tier.py 32k                       # 跑默认变体组
    python3 bench-tier.py 32k base cache1700        # 只跑指定变体

环境变量：STRATA_ROOT / MODEL_ROOT / PROFILE_DIR / STRATA_API_KEY 同 serve-tier.sh
"""
import json
import os
import pathlib
import signal
import subprocess
import time
import urllib.request

REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
STRATA = pathlib.Path(os.environ.get("STRATA_ROOT", os.path.expanduser("~/qwen4-strata")))
MODELS = pathlib.Path(os.environ.get("MODEL_ROOT", os.path.expanduser("~/qwen4-models")))
PROFILE_DIR = pathlib.Path(os.environ.get("PROFILE_DIR", REPO_DIR / "profiles"))
RUNTIME = MODELS / "runtime"
KEY = os.environ.get("STRATA_API_KEY", "")
PORT = int(os.environ.get("PORT", "18086"))
PY = os.environ.get("PYTHON_BIN", os.path.expanduser("~/qwen4-config/.venv/bin/python"))
SERVER = str(STRATA / "terminal/serve/server.py")

PROMPT = "解释一下混合专家(MoE)模型中路由与负载均衡的关系，约150字。"
MAXTOK = 200

# 变体名 -> 对 args 的覆盖（成对出现：flag, value）
VARIANTS = {
    "base": [("--expert-cache", "1000")],
    "cache1700": [("--expert-cache", "1700")],
    "cache1700_pl": [("--expert-cache", "1700"), ("--expert-cache-per-layer", None)],
    "cache1700_as": [("--expert-cache", "1700"), ("--adapt-async", "1")],
}


def apply(cfg, overrides):
    args, i = [], 0
    while i < len(cfg["args"]):
        a = cfg["args"][i]
        hit = next((o for o in overrides if o[0] == a), None)
        if hit:
            args.append(a)
            if hit[1] is not None:
                args.append(hit[1])
            i += 2
            continue
        args.append(a)
        i += 1
    for flag, val in overrides:
        if flag not in args:
            args.append(flag)
            if val is not None:
                args.append(val)
    cfg["args"] = args
    return cfg


def http_json(path, payload=None, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 method="POST" if payload else "GET")
    req.add_header("Authorization", f"Bearer {KEY}")
    data = None
    if payload is not None:
        req.add_header("Content-Type", "application/json")
        data = json.dumps(payload).encode()
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ready():
    try:
        http_json("/health", timeout=3)
        return True
    except Exception:
        return False


def run(tier, name, overrides):
    cfg = apply(json.loads((PROFILE_DIR / f"run-{tier}.json").read_text(encoding="utf-8")), overrides)
    tag = f"{tier}-{name}"
    cfg["log"] = str(RUNTIME / f"bench-{tag}.log")
    prof = RUNTIME / f"bench-{tag}.json"
    prof.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    out = open(RUNTIME / f"bench-{tag}.out", "wb")
    proc = subprocess.Popen([PY, "-u", SERVER, "--engine", "strata", "--config", str(prof),
                             "--host", "127.0.0.1", "--port", str(PORT), "--api-key", KEY],
                            cwd=str(STRATA / "terminal/serve"), stdout=out,
                            stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "PYTHONPATH": str(STRATA / "terminal")})
    res = {"run": tag, "state": "?"}
    try:
        deadline = time.time() + 300
        while time.time() < deadline:
            if proc.poll() is not None:
                res["state"] = f"died({proc.returncode})"
                break
            if ready():
                res["state"] = "ready"
                break
            time.sleep(4)
        if res["state"] == "ready":
            for rnd in (1, 2):
                d = http_json("/v1/chat/completions", {
                    "model": cfg["model_name"],
                    "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": MAXTOK, "stream": False})
                t = d.get("timings") or {}
                res[f"d{rnd}"] = round(t.get("predicted_per_second", 0), 1)
                res[f"accept{rnd}"] = f"{t.get('draft_n_accepted')}/{t.get('draft_n')}"
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except Exception:
                pass
            time.sleep(5)
        out.close()

    log = RUNTIME / f"bench-{tag}.log"
    if log.exists():
        for line in log.read_text(errors="ignore").splitlines():
            if "VRAM free with everything loaded" in line:
                res["vram"] = line.split(":")[-1].strip().split(" of ")[0]
            if "short of GPU memory" in line:
                res["vram"] = "OOM"
            if "hit rate" in line:
                res["hit"] = line.split("hit rate:")[-1].strip()[:24]
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    import sys
    tier = sys.argv[1] if len(sys.argv) > 1 else "32k"
    names = sys.argv[2:] or list(VARIANTS)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    rows = [run(tier, n, VARIANTS[n]) for n in names]
    print(f"\n{'变体':<18}{'状态':<10}{'解码1':>7}{'解码2':>7}{'草稿2':>10}{'显存余':>9}{'命中':>9}")
    for r in rows:
        print(f"{r['run']:<18}{r['state']:<10}{str(r.get('d1','-')):>7}{str(r.get('d2','-')):>7}"
              f"{str(r.get('accept2','-')):>10}{str(r.get('vram','-')):>9}{str(r.get('hit','-')):>9}")


if __name__ == "__main__":
    main()
