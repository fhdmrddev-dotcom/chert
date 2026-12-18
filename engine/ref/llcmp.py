"""Compare Chert greedy decoding with llama.cpp (llama-server) on the same token ids.

  llcmp.py prep    --url http://127.0.0.1:8081 --out DIR   tokenize prompts (llama.cpp tokenizer), write ids + cases.txt
  llcmp.py llama   --url http://127.0.0.1:8081 --out DIR   greedy 64-token continuations + top-2 logprobs -> llama.json
  llcmp.py compare --out DIR --engine engine.txt            engine output (chert --cases) vs llama.json

Raw completion (no chat template), ignore_eos, temperature 0. Long cases exercise the sparse top-2048 attention.
"""
import argparse
import json
import math
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))           # engine-2080
LLAMA_SRC = os.path.join(ROOT, "ref", "llama.cpp")

SHORT = [
    ("capital", "The capital of France is Paris. The capital of Germany is"),
    ("count", "1, 2, 3, 4, 5, 6, 7, 8,"),
    ("py_fib", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("cpp_sort", "#include <vector>\n#include <algorithm>\n\n// Sort a vector of ints in place and remove duplicates.\nvoid sort_unique(std::vector<int> & v) {\n"),
    ("story", "Once upon a time, in a small village at the edge of a great forest, there lived an old clockmaker who"),
    ("physics", "Explain why the sky is blue, in simple terms:"),
    ("json", "Here is a JSON object describing a book:\n{\n  \"title\":"),
    ("sql", "-- Find the ten customers with the highest total order value in 2025\nSELECT"),
    ("chat", "<|im_start|>user\nWrite a haiku about autumn rain.<|im_end|>\n<|im_start|>assistant\n"),
    ("chat_code", "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n<|im_start|>user\nWrite a Python function that checks whether a string is a palindrome, ignoring case and spaces.<|im_end|>\n<|im_start|>assistant\n"),
    ("arabic", "اللغة العربية هي إحدى أكثر اللغات انتشارا في العالم، و"),
    ("chinese", "人工智能是计算机科学的一个分支，它"),
    ("math", "Problem: A train travels 120 km in 1.5 hours. What is its average speed in km/h?\nSolution:"),
    ("list", "Five tips for writing clean code:\n1."),
    ("rust", "fn main() {\n    let numbers = vec![3, 1, 4, 1, 5, 9, 2, 6];\n    let sum: i32 ="),
    ("history", "The Industrial Revolution began in Britain in the late 18th century because"),
]

LONG = [  # (name, target tokens, source globs in order)
    ("long_4k_code", 4096, ["src/models/qwen4exp.cpp", "src/llama-graph.cpp"]),
    ("long_8k_prose", 8192, ["docs/build.md", "docs/function-calling.md", "README.md", "docs/multimodal.md", "tools/server/README.md"]),
    ("long_16k_code", 16384, ["ggml/src/ggml-cuda/mmvq.cu", "ggml/src/ggml-cuda/vecdotq.cuh", "src/llama-model.cpp"]),
    ("long_32k_mix", 32768, ["tools/server/README.md", "src/llama-graph.cpp", "docs/build.md", "src/llama-model.cpp", "src/llama.cpp"]),
]
GEN = 64


def post(url, path, body, timeout=1800):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def tokenize(url, text):
    return post(url, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def prep(a):
    os.makedirs(a.out, exist_ok=True)
    lines = []
    for name, text in SHORT:
        ids = tokenize(a.url, text)
        lines.append((name, ids))
    for name, target, srcs in LONG:
        text = ""
        for s in srcs:
            p = os.path.join(LLAMA_SRC, s)
            if os.path.exists(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    text += f"\n\n// ===== {s} =====\n\n" + f.read()
            if len(text) > target * 6:
                break
        ids = tokenize(a.url, text)
        if len(ids) < target:
            sys.exit(f"{name}: only {len(ids)} tokens of source, need {target}")
        lines.append((name, ids[:target]))
    with open(os.path.join(a.out, "cases.txt"), "w", newline="\n") as cf:
        for name, ids in lines:
            p = os.path.join(a.out, f"{name}.ids")
            with open(p, "w", newline="\n") as f:
                f.write(",".join(map(str, ids)))
            cf.write(f"{name} {p}\n")
            print(f"{name:16s} {len(ids):6d} tokens")


def top2(entry):
    """(chosen id, [(id, logprob) top-2]) from either completion_probabilities format."""
    if "top_logprobs" in entry:
        return entry.get("id"), [(t["id"], t["logprob"]) for t in entry["top_logprobs"][:2]]
    probs = entry.get("probs") or entry.get("top_probs") or []
    return entry.get("id"), [(t.get("id"), math.log(max(t.get("prob", 1e-30), 1e-30))) for t in probs[:2]]


def llama(a):
    res = {}
    with open(os.path.join(a.out, "cases.txt")) as cf:
        cases = [l.split(" ", 1) for l in cf.read().splitlines() if l.strip()]
    for name, path in cases:
        with open(path.strip()) as f:
            ids = [int(x) for x in f.read().split(",") if x.strip()]
        r = post(a.url, "/completion", {
            "prompt": ids, "n_predict": GEN, "temperature": 0, "top_k": 1, "n_probs": 2, "ignore_eos": True,
            "cache_prompt": False, "return_tokens": True, "seed": 0,
        })
        toks = r.get("tokens") or [p.get("id") for p in r.get("completion_probabilities", [])]
        t2 = [top2(p)[1] for p in r.get("completion_probabilities", [])]
        res[name] = {"n_prompt": len(ids), "prompt_n": r.get("timings", {}).get("prompt_n"), "tokens": toks, "top2": t2}
        print(f"{name:16s} prompt {len(ids):6d} (server evaluated {res[name]['prompt_n']})  gen {len(toks)}")
    with open(os.path.join(a.out, "llama.json"), "w") as f:
        json.dump(res, f)


def compare(a):
    with open(os.path.join(a.out, "llama.json")) as f:
        ll = json.load(f)
    eng = {}
    cur = None
    with open(a.engine, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("[case]"):
                p = line.split()
                cur = p[1]
                eng[cur] = {"n": int(p[2]), "secs": float(p[3])}
            elif line.startswith("[gen]") and cur:
                eng[cur]["tokens"] = [int(x) for x in line.split()[1:]]
            elif line.startswith("[gap]") and cur:
                eng[cur]["gap"] = [float(x) for x in line.split()[1:]]
    print(f"{'case':16s} {'prompt':>6s} {'match':>7s}  first divergence")
    full = 0
    first_ok = 0
    tie_div = 0
    for name, l in ll.items():
        e = eng.get(name)
        if not e:
            print(f"{name:16s} missing in engine output")
            continue
        lt, et = l["tokens"], e["tokens"]
        n = min(len(lt), len(et))
        k = next((i for i in range(n) if lt[i] != et[i]), n)
        full += k == n
        first_ok += k > 0
        info = ""
        if k < n:
            t2 = l["top2"][k] if k < len(l["top2"]) else []
            lp = {tid: lp for tid, lp in t2}
            d_ll = (t2[0][1] - t2[1][1]) if len(t2) == 2 else float("nan")
            in2 = et[k] in lp
            tie_div += in2 and d_ll < 0.5
            info = (f"at {k}: llama {lt[k]} engine {et[k]}; engine's token is llama's #{'2' if in2 else '>2'}, "
                    f"llama logprob gap {d_ll:.3f}, engine logit gap {e['gap'][k]:.3f}")
        print(f"{name:16s} {l['n_prompt']:6d} {k:3d}/{n:<3d}  {info}")
    print(f"\nidentical 64-token continuations: {full}/{len(ll)}; first token equal: {first_ok}/{len(ll)}; "
          f"divergences that are near-ties (engine token = llama #2, gap < 0.5 nats): {tie_div}/{len(ll) - full}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "llama", "compare"])
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "llcmp"))
    ap.add_argument("--engine", default=None)
    a = ap.parse_args()
    {"prep": prep, "llama": llama, "compare": compare}[a.cmd](a)
