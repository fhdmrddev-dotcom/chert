"""Writing speed with 1..N requests at once, through the API, on a test build (CHERT_EXE).

Usage: python -I conc_bench.py SLOTS POOL_TOKENS [exe, default chert-dev.exe]
Starts the API on its own ports with SLOTS x 262K over POOL_TOKENS, prints the startup memory line, then for
n = 1..SLOTS sends n different writing prompts at once (two rounds each) and reports per-request and combined tok/s.
"""
import json
import os
import subprocess
import sys
import threading
import time

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SERVER = os.path.join(ROOT, "server")
PY = os.path.join(SERVER, ".venv", "Scripts", "python.exe")
PORT, EPORT, KEY = 8726, 8727, "conctest"
GREEDY = bool(os.environ.get("CHERT_GREEDY", ""))   # temperature 0; the replies go to texts.json (compare builds/modes)
TOPICS = ["the history of bridges", "how a refrigerator works", "the water cycle", "why the sky is blue",
          "how vaccines train the immune system", "the life of honeybees", "how compilers work", "plate tectonics"]


def ask(prompt, out, key):
    t0 = time.time()
    try:
        r = httpx.post(f"http://127.0.0.1:{PORT}/v1/messages", timeout=600,
                       headers={"x-api-key": KEY, "anthropic-version": "2023-06-01"},
                       json={"model": "x", "max_tokens": 600, "messages": [{"role": "user", "content": prompt}],
                             **({"temperature": 0} if GREEDY else {})})
        d = r.json()
        out[key] = {"ok": r.status_code == 200, "secs": time.time() - t0, "gen": (d.get("usage") or {}).get("output_tokens", 0),
                    "text": "".join(b.get("text", "") + b.get("thinking", "") for b in d.get("content") or [])}
    except Exception as e:
        out[key] = {"ok": False, "err": str(e), "secs": time.time() - t0, "gen": 0}


def main():
    slots, pool = int(sys.argv[1]), int(sys.argv[2])
    exe = sys.argv[3] if len(sys.argv) > 3 else "chert-dev.exe"
    out_dir = os.path.join(HERE, "out", f"conc_{slots}x_{pool}" + os.environ.get("CHERT_TAG", ""))
    os.makedirs(out_dir, exist_ok=True)
    elog, rlog = os.path.join(out_dir, "engine.log"), os.path.join(out_dir, "requests.jsonl")
    for f in (elog, rlog):
        if os.path.exists(f):
            os.remove(f)
    split = os.environ.get("CHERT_SPLIT", "")   # K: layers K.. on the 3080 Ti (PCI GPU 2)
    env = dict(os.environ, CHERT_EXE=exe, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0,2" if split else "0")
    args = [PY, "-I", os.path.join(SERVER, "chert_api.py"), "--port", str(PORT), "--api-key", KEY,
            "--engine-port", str(EPORT), "--log", elog, "--req-log", rlog, "--",
            "--model", os.environ.get("CHERT_MODEL") or os.path.expandvars(r"%USERPROFILE%\models\qwen4-gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
            "--ple", os.environ.get("CHERT_PLE") or os.path.expandvars(r"%USERPROFILE%\models\qwen4-llamacpp\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"),
            "--req", str(slots), "--ctx", "262144", "--pool", str(pool), "--nt", "4", "--spec", "3", "--mtp",
            "--mtp-window", "2048", "--draft-vocab", "65536", "--draft-rank", "ref/out/dv/rank.bin", "--pchunk", "2048"] + (["--split", split, "--dev2", "1"] if split else []) \
        + (["--lanes", os.environ["CHERT_LANES"]] if os.environ.get("CHERT_LANES", "") else [])
    api = subprocess.Popen(args, cwd=SERVER, env=env, stdout=open(os.path.join(out_dir, "api.out"), "wb"),
                           stderr=open(os.path.join(out_dir, "api.err"), "wb"))
    try:
        for _ in range(300):
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            if api.poll() is not None:
                print("API exited during start:")
                print(open(elog, encoding="utf-8", errors="replace").read()[-1500:])
                return 1
            time.sleep(1)
        for line in open(elog, encoding="utf-8", errors="replace"):
            if "GiB" in line and ("state" in line or "free" in line):
                print(line.rstrip())
        texts = {}
        for n in range(1, slots + 1):
            per, comb = [], []
            for rnd in range(2):
                res, th = {}, []
                t0 = time.time()
                for i in range(n):
                    p = f"Write a detailed, long explanation of {TOPICS[(i + rnd * 4) % len(TOPICS)]}. Use several paragraphs."
                    th.append(threading.Thread(target=ask, args=(p, res, i)))
                    th[-1].start()
                for t in th:
                    t.join()
                wall = time.time() - t0
                if not all(r["ok"] for r in res.values()):
                    print("errors:", res)
                for i, r in res.items():
                    texts[f"{n}x r{rnd} #{i}"] = r.get("text", "")
                comb.append(sum(r["gen"] for r in res.values()) / wall)
            recs = [json.loads(l) for l in open(rlog, encoding="utf-8")]
            last = [r for r in recs[-2 * n:] if r.get("gen", 0) > 30]
            per = sorted(r["tps"] for r in last if r.get("tps"))
            print(f"{n} at once: per request median {per[len(per) // 2]:.0f} tok/s (min {per[0]:.0f}), "
                  f"combined {max(comb):.0f} tok/s", flush=True)
        json.dump(texts, open(os.path.join(out_dir, "texts.json"), "w", encoding="utf-8"), indent=1)
    finally:
        api.terminate()
        try:
            api.wait(30)
        except subprocess.TimeoutExpired:
            api.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
