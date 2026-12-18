"""KV pool sharing test: more request slots than the pool can hold at full context.

Starts the API with a test build (CHERT_EXE) on its own ports, 3 slots x 16K context over a 24K-token pool, then:
  A. 3 requests at once, each reserving ~40 pages of the 96: the third must wait (log: "waits for KV pages"),
     all three finish without errors.
  B. a new, different request reserving ~79 pages while the 3 caches hold ~80: caches are dropped for it
     (log: "cache dropped").
  C. request A1 again: still answered (from cache if its slot survived), engine alive.
Usage: python -I pool_test.py [exe name in engine/build, default chert-dev.exe]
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
PORT, EPORT, KEY = 8726, 8727, "pooltest"
OUT = os.path.join(HERE, "out", "pool_test")
os.makedirs(OUT, exist_ok=True)
ENGINE_LOG = os.path.join(OUT, "engine.log")
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        fails.append(name)


def text_block(seed: int, approx_tokens: int) -> str:
    """Different source text per request (engine sources, cut at an offset), about approx_tokens long."""
    src = ""
    for f in ("engine.cpp", "serve.h", "kernels.cu", "prefill.cu"):
        src += open(os.path.join(ROOT, "engine", "src", f), encoding="utf-8").read()
    n = approx_tokens * 3                     # ~3 characters per token for C++ source
    start = (seed * 50021) % max(1, len(src) - n)
    return src[start:start + n]


def ask(prompt: str, max_tokens: int, out: dict, key: str):
    t0 = time.time()
    try:
        r = httpx.post(f"http://127.0.0.1:{PORT}/v1/messages", timeout=600,
                       headers={"x-api-key": KEY, "anthropic-version": "2023-06-01"},
                       json={"model": "x", "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]})
        d = r.json()
        out[key] = {"status": r.status_code, "secs": round(time.time() - t0, 1), "stop": d.get("stop_reason"),
                    "usage": d.get("usage"), "error": d.get("error")}
    except Exception as e:
        out[key] = {"status": -1, "error": str(e), "secs": round(time.time() - t0, 1)}


def log_text() -> str:
    try:
        return open(ENGINE_LOG, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else "chert-dev.exe"
    if os.path.exists(ENGINE_LOG):
        os.remove(ENGINE_LOG)
    split = os.environ.get("CHERT_SPLIT", "")   # K: layers K.. on the 3080 Ti (PCI GPU 2)
    env = dict(os.environ, CHERT_EXE=exe, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0,2" if split else "0")
    args = [PY, "-I", os.path.join(SERVER, "chert_api.py"), "--port", str(PORT), "--api-key", KEY,
            "--engine-port", str(EPORT), "--log", ENGINE_LOG, "--req-log", os.path.join(OUT, "requests.jsonl"), "--",
            "--model", os.environ.get("CHERT_MODEL") or os.path.expandvars(r"%USERPROFILE%\models\qwen4-gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
            "--ple", os.environ.get("CHERT_PLE") or os.path.expandvars(r"%USERPROFILE%\models\qwen4-llamacpp\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"),
            "--req", "3", "--ctx", "16384", "--pool", "24576", "--nt", "4", "--spec", "3", "--mtp", "--mtp-window", "2048",
            "--draft-vocab", "65536", "--draft-rank", "ref/out/dv/rank.bin", "--pchunk", "2048"] + (["--split", split, "--dev2", "1"] if split else []) \
        + (["--lanes", os.environ["CHERT_LANES"]] if os.environ.get("CHERT_LANES", "") else [])
    api = subprocess.Popen(args, cwd=SERVER, env=env, stdout=open(os.path.join(OUT, "api.out"), "wb"),
                           stderr=open(os.path.join(OUT, "api.err"), "wb"))
    try:
        for _ in range(240):
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            if api.poll() is not None:
                print("API exited during start; see", OUT)
                return 1
            time.sleep(1)
        else:
            print("not ready after 4 min")
            return 1
        print("ready", flush=True)

        # A: three at once, ~6K prompt + 4000 reply each = 40 pages, 120 > 96: one waits
        res, th = {}, []
        prompts = {f"A{i}": "Summarize what this code does in three short bullet points.\n\n" + text_block(i, 6000)
                   for i in range(3)}
        for k, p in prompts.items():
            th.append(threading.Thread(target=ask, args=(p, 4000, res, k)))
            th[-1].start()
            time.sleep(0.3)
        for t in th:
            t.join()
        for k in sorted(res):
            print(" ", k, res[k])
        check("A all answered", all(r["status"] == 200 and not r.get("error") for r in res.values()))
        check("A one request waited for pages", "waits for KV pages" in log_text())
        st = httpx.get(f"http://127.0.0.1:{PORT}/status", timeout=5).json()["slot_state"]
        # A2 waits while A0 and A1 run; it must take the unused slot 2 (an empty slot beats a template-only match)
        # rather than A0's slot; A0's cache may still be dropped to make room
        check("A2 took the unused slot", int(st[2][5:]) > 0, str(st))

        # B: a different request reserving ~79 pages: idle caches must go
        resb = {}
        ask("List the main data structures in this code.\n\n" + text_block(7, 12000), 8000, resb, "B")
        print("  B", resb["B"])
        check("B answered", resb["B"]["status"] == 200 and not resb["B"].get("error"))
        check("B dropped idle caches", "cache dropped" in log_text())

        # C: A0 again
        resc = {}
        ask(prompts["A0"], 4000, resc, "C")
        print("  C", resc["C"])
        check("C answered", resc["C"]["status"] == 200 and not resc["C"].get("error"))
        check("engine never died", "KV pool full" not in log_text() and api.poll() is None)
        st = httpx.get(f"http://127.0.0.1:{PORT}/status", timeout=5)
        print("  status", st.status_code, st.text[:200])
    finally:
        api.terminate()
        try:
            api.wait(30)
        except subprocess.TimeoutExpired:
            api.kill()
    print("[serve] lines from the engine log:")
    for line in log_text().splitlines():
        if "[serve]" in line:
            print("  " + line)
    print("all passed" if not fails else f"FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
