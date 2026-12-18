"""Same-test benchmark for every Qwen4-35B-A3B engine candidate (llama.cpp lane, Strata, a custom engine).

Measures, per request: prompt tokens, time to first token, prompt reading speed, writing speed, and whether the
model found a fact hidden in the middle of its context (a cheap long-context sanity check). Runs 1..N requests at
once with different prompts (no shared prefix), and optionally a second turn on the same conversation to show
whether the engine reuses the cached prefix.

Standard library only. Examples:

  # one engine, contexts 32K and 128K, 1 then 2 requests at once, code and prose tasks
  python bench.py --url http://127.0.0.1:8720 --key local-2080 --model qwen4-2080 --label llamacpp-2080 \
                  --contexts 32000,128000 --streams 1,2 --tasks code,prose --turn2

  # through a gateway or any OpenAI-compatible server in front of an engine
  python bench.py --url http://127.0.0.1:8730 --key <key> --model <model name> --label other-engine --contexts 2000

Results: one JSON line per request in results/<label>-<time>.jsonl, and a summary table on stdout.
"""
from __future__ import annotations

import argparse
import glob
import http.client
import json
import os
import random
import string
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CORPUS = [r"F:\Strata-main\strata-src", r"F:\llama.cpp"]
CORPUS_EXT = (".py", ".cpp", ".hpp", ".h", ".cu", ".cuh", ".md", ".c", ".ts", ".js")
CHARS_PER_TOKEN = 2.7          # measured on this corpus (2,461 tokens for 6,600 chars); the engine's own count is what gets reported

TASKS = {
    "code": ("Now, as your answer: first state the secret project code from the material above on its own line. "
             "Then write a complete, well-commented Python module that implements a thread-safe LRU cache with "
             "per-entry time-to-live, a size limit in bytes, hit/miss statistics and a background sweeper, followed "
             "by a full pytest test suite for it. Write all of the code; do not summarise or skip parts."),
    "prose": ("Now, as your answer: first state the secret project code from the material above on its own line. "
              "Then write a long, detailed essay (at least 900 words) on how large software projects keep their "
              "architecture understandable as they grow: documentation, module boundaries, code review, testing "
              "and onboarding. Use several paragraphs and concrete examples."),
}


# ---------------------------------------------------------------- prompts
_corpus_cache: list[str] | None = None


def corpus_files(roots: list[str]) -> list[str]:
    global _corpus_cache
    if _corpus_cache is None:
        files = []
        for r in roots:
            for p in glob.glob(os.path.join(r, "**", "*"), recursive=True):
                if p.endswith(CORPUS_EXT) and os.path.isfile(p) and 2_000 < os.path.getsize(p) < 400_000 \
                        and "node_modules" not in p and os.sep + "." not in p:
                    files.append(p)
        files.sort()
        _corpus_cache = files
    return _corpus_cache


def build_prompt(roots: list[str], target_tokens: int, seed: int) -> tuple[str, str]:
    """~target_tokens of source files (a different slice per seed) with a secret code hidden at 50% depth."""
    files = corpus_files(roots)
    if not files:
        raise SystemExit(f"no corpus files under {roots}")
    rng = random.Random(seed)
    start = rng.randrange(len(files))
    want = int(target_tokens * CHARS_PER_TOKEN)
    parts, size, i = [], 0, start
    while size < want:
        p = files[i % len(files)]
        i += 1
        try:
            txt = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        block = f"\n===== FILE: {os.path.basename(p)} =====\n{txt}\n"
        parts.append(block)
        size += len(block)
    body = "".join(parts)[:want]
    code = "".join(rng.choice(string.ascii_uppercase) for _ in range(4)) + "-" + str(rng.randrange(1000, 9999))
    mid = len(body) // 2
    body = body[:mid] + f"\n\n[NOTE] The secret project code is {code}. Remember it.\n\n" + body[mid:]
    header = "Below is a large collection of source files from several projects. Read all of it carefully.\n"
    return header + body, code


# ---------------------------------------------------------------- one streamed request
def stream_request(url: str, api: str, key: str, model: str, messages: list[dict], max_tokens: int,
                   timeout: float) -> dict:
    u = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)
    base = u.path.rstrip("/")
    if api == "anthropic":
        path = base + "/v1/messages"
        body = {"model": model, "max_tokens": max_tokens, "stream": True, "messages": messages}
        headers = {"x-api-key": key, "authorization": f"Bearer {key}", "anthropic-version": "2023-06-01"}
    else:
        path = base + "/v1/chat/completions"
        body = {"model": model, "max_tokens": max_tokens, "stream": True, "messages": messages,
                "stream_options": {"include_usage": True}}
        headers = {"authorization": f"Bearer {key}"}
    headers["content-type"] = "application/json"
    raw = json.dumps(body).encode()
    r = {"prompt_tokens": None, "cached_tokens": None, "gen_tokens": None, "deltas": 0, "text": "",
         "status": None, "error": None}
    t0 = time.time()
    t_first = t_last = None
    try:
        conn.request("POST", path, body=raw, headers=headers)
        resp = conn.getresponse()
        r["status"] = resp.status
        if resp.status != 200:
            r["error"] = resp.read(2000).decode("utf-8", "replace")
            return finish(r, t0, t_first, t_last)
        buf = b""
        text_parts = []
        while True:
            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
                got = ""
                if api == "anthropic":
                    typ = ev.get("type")
                    if typ == "message_start":
                        u0 = (ev.get("message") or {}).get("usage") or {}
                        r["prompt_tokens"] = u0.get("input_tokens")
                        r["cached_tokens"] = u0.get("cache_read_input_tokens")
                    elif typ == "content_block_delta":
                        d = ev.get("delta") or {}
                        got = d.get("text") or d.get("thinking") or d.get("partial_json") or ""
                    elif typ == "message_delta":
                        u1 = ev.get("usage") or {}
                        if u1.get("output_tokens") is not None:
                            r["gen_tokens"] = u1["output_tokens"]
                        if u1.get("input_tokens") is not None:   # final usage: uncached + cache writes + cache reads
                            parts = [u1.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
                            r["prompt_tokens"] = max(sum(parts), r["prompt_tokens"] or 0)
                            if u1.get("cache_read_input_tokens") is not None:
                                r["cached_tokens"] = u1["cache_read_input_tokens"]
                    elif typ == "error":
                        r["error"] = json.dumps(ev)[:500]
                else:
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        got += (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if ev.get("timings"):              # llama.cpp / Strata: the server's own measurements
                        r["server_timings"] = ev["timings"]
                    us = ev.get("usage")
                    if us:
                        r["prompt_tokens"] = us.get("prompt_tokens")
                        r["gen_tokens"] = us.get("completion_tokens")
                        r["cached_tokens"] = (us.get("prompt_tokens_details") or {}).get("cached_tokens")
                if got:
                    now = time.time()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    r["deltas"] += 1
                    text_parts.append(got)
        r["text"] = "".join(text_parts)
    except Exception as ex:  # noqa: BLE001
        r["error"] = f"{type(ex).__name__}: {ex}"
    finally:
        conn.close()
    return finish(r, t0, t_first, t_last)


def finish(r: dict, t0: float, t_first: float | None, t_last: float | None) -> dict:
    end = time.time()
    r["t0"], r["t_first"], r["t_end"] = t0, t_first, end
    r["ttft_s"] = round(t_first - t0, 3) if t_first else None
    gen = r["gen_tokens"] if r["gen_tokens"] is not None else r["deltas"]
    r["gen_tokens"] = gen
    r["decode_tps"] = round((gen - 1) / (t_last - t_first), 1) if t_first and t_last and t_last > t_first and gen > 8 else None
    pt = r["prompt_tokens"] or 0
    r["prefill_tps"] = round(pt / r["ttft_s"], 0) if r["ttft_s"] and pt else None
    r["total_s"] = round(end - t0, 2)
    return r


# ---------------------------------------------------------------- runs
def run_group(args, ctx: int, streams: int, task: str, seed_base: int) -> list[dict]:
    results: list[dict] = [None] * streams  # type: ignore[list-item]

    def one(i: int):
        prompt, code = build_prompt(args.corpus, ctx, seed_base + i)
        msgs = [{"role": "user", "content": prompt + "\n\n" + TASKS[task]}]
        r = stream_request(args.url, args.api, args.key, args.model, msgs, args.gen, args.timeout)
        r.update(turn=1, needle=code, needle_ok=code in r["text"])
        if args.turn2 and not r["error"]:
            msgs2 = msgs + [{"role": "assistant", "content": r["text"] or "(no reply)"},
                            {"role": "user", "content": "Thanks. Now list, in five short bullet points, the main "
                                                        "risks in the code you just wrote."}]
            r2 = stream_request(args.url, args.api, args.key, args.model, msgs2, min(args.gen, 400), args.timeout)
            r["turn2"] = {k: r2.get(k) for k in ("prompt_tokens", "cached_tokens", "ttft_s", "prefill_tps",
                                                  "gen_tokens", "decode_tps", "error", "server_timings")}
        results[i] = r

    threads = [threading.Thread(target=one, args=(i,)) for i in range(streams)]
    for t in threads:
        t.start()
        time.sleep(args.stagger)
    for t in threads:
        t.join()
    return results


def summarize(label: str, ctx: int, streams: int, task: str, rs: list[dict]) -> dict:
    ok = [r for r in rs if not r["error"]]
    firsts = [r["t_first"] for r in ok if r["t_first"]]
    ends = [r["t_end"] for r in ok]
    gen = sum(r["gen_tokens"] or 0 for r in ok)
    agg = round(gen / (max(ends) - min(firsts)), 1) if firsts and ends and max(ends) > min(firsts) else None
    med = lambda xs: (lambda v: sorted(v)[len(v) // 2] if v else None)([x for x in xs if x is not None])  # noqa: E731
    return {"label": label, "ctx_target": ctx, "streams": streams, "task": task, "ok": len(ok), "errors": len(rs) - len(ok),
            "prompt_tokens": med([r["prompt_tokens"] for r in ok if r["prompt_tokens"]]),
            "ttft_s": med([r["ttft_s"] for r in ok if r["ttft_s"]]),
            "prefill_tps": med([r["prefill_tps"] for r in ok if r["prefill_tps"]]),
            "decode_tps_each": med([r["decode_tps"] for r in ok if r["decode_tps"]]),
            "decode_tps_total": agg,
            "srv_prefill_tps": med([r["server_timings"].get("prompt_per_second") for r in ok if r.get("server_timings")]),
            "srv_decode_tps": med([r["server_timings"].get("predicted_per_second") for r in ok if r.get("server_timings")]),
            "draft_accept": med([round(r["server_timings"]["draft_n_accepted"] / r["server_timings"]["draft_n"], 2)
                                 for r in ok if (r.get("server_timings") or {}).get("draft_n")]),
            "needle": f"{sum(1 for r in ok if r['needle_ok'])}/{len(ok)}",
            "turn2_ttft_s": med([r["turn2"]["ttft_s"] for r in ok if r.get("turn2") and r["turn2"]["ttft_s"]]),
            "first_error": next((r["error"][:200] for r in rs if r["error"]), None)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="engine or gateway base URL, e.g. http://127.0.0.1:8724")
    ap.add_argument("--api", choices=("anthropic", "openai"), default="anthropic")
    ap.add_argument("--key", default=os.environ.get("BENCH_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="name for this engine/setup in the results")
    ap.add_argument("--contexts", default="32000,128000", help="target prompt sizes in tokens, comma-separated")
    ap.add_argument("--streams", default="1", help="requests at once, comma-separated, e.g. 1,2,4")
    ap.add_argument("--tasks", default="code", help="code, prose or both: code,prose")
    ap.add_argument("--gen", type=int, default=1024, help="max output tokens per request")
    ap.add_argument("--turn2", action="store_true", help="send a follow-up turn to measure prefix reuse")
    ap.add_argument("--stagger", type=float, default=0.5, help="seconds between starting parallel requests")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--corpus", default=os.pathsep.join(DEFAULT_CORPUS),
                    help=f"folders of text/source files for the prompts, separated by '{os.pathsep}'")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    args.corpus = [c for c in args.corpus.split(os.pathsep) if c]

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"{args.label}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    summaries = []
    with open(out, "w", encoding="utf-8") as f:
        for ctx in [int(x) for x in args.contexts.split(",")]:
            for n in [int(x) for x in args.streams.split(",")]:
                for ti, task in enumerate(args.tasks.split(",")):
                    print(f"[bench] {args.label}: ctx~{ctx:,} streams={n} task={task} ...", flush=True)
                    # a different prompt for every (context, task, stream): no run reuses another's cached prefix
                    rs = run_group(args, ctx, n, task, args.seed * 10_000_000 + (ctx // 1000) * 1000 + n * 100 + ti * 10)
                    for r in rs:
                        rec = {k: v for k, v in r.items() if k != "text"}
                        rec.update(label=args.label, ctx_target=ctx, streams=n, task=task,
                                   text_head=r["text"][:300])
                        f.write(json.dumps(rec) + "\n")
                    s = summarize(args.label, ctx, n, task, rs)
                    summaries.append(s)
                    f.write(json.dumps({"summary": s}) + "\n")
                    f.flush()
                    print("        " + json.dumps(s), flush=True)

    cols = ("ctx_target", "streams", "task", "prompt_tokens", "ttft_s", "prefill_tps", "decode_tps_each",
            "decode_tps_total", "srv_prefill_tps", "srv_decode_tps", "draft_accept", "needle", "turn2_ttft_s", "errors")
    print("\n" + " | ".join(cols))
    for s in summaries:
        print(" | ".join(str(s[c]) for c in cols))
    print(f"\nresults: {out}")


if __name__ == "__main__":
    main()
