"""Chert API: Anthropic /v1/messages and OpenAI /v1/chat/completions in front of chert.exe --serve.

    python chert_api.py --port 8724 [--api-key KEY] [--engine-port 8725] [--no-spawn] [-- engine args...]

The front-end starts the engine (unless --no-spawn: then it connects to one already serving on --engine-port),
renders the chat template, tokenizes, streams the engine's tokens back as text, thinking and tool calls.
The engine does the scheduling and the prefix cache; see engine/src/serve.h for the line protocol.

Thinking fields understood (the ones clients send to llama.cpp): output_config.effort, thinking
{type, budget_tokens}, reasoning_effort, reasoning_budget / thinking_budget_tokens, chat_template_kwargs.
Efforts map onto the template's off / low / high / xhigh; "medium" is high with a 2000-token thinking budget.
When a thinking budget runs out, the request goes on with "</think>" appended (the engine's prefix cache makes
that free).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import os
import random
import subprocess
import time

VERSION = "0.1.3"   # see CHANGELOG.md; /props reports chert-<version>-<git short hash>
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_chat  # noqa: E402
from qwen_chat import ChatTemplate, OutputParser, QwenTokenizer, Utf8Stream  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.normpath(os.path.join(HERE, "..", "engine"))
MODEL_NAME = "qwen4-chert"


def setting(name: str, default: str = "") -> str:
    """CHERT_<name>, or E2080_<name> (Chert's former name, still read)."""
    return os.environ.get("CHERT_" + name) or os.environ.get("E2080_" + name) or default
DEFAULT_ENGINE_ARGS = ["--req", "2", "--nt", "4", "--spec", "3", "--mtp", "--mtp-window", "2048", "--draft-vocab",
                       "65536", "--draft-rank", "ref/out/dv/rank.bin", "--ctx", "262144", "--pchunk", "2048"]


def usable_engine_args(args: list[str]) -> list[str]:
    """The engine arguments, without --draft-rank when its file is missing (the engine then ranks draft tokens by id;
    engine/ref/draftvocab.py makes the file and speeds up speculation)."""
    if "--draft-rank" in args:
        i = args.index("--draft-rank")
        f = args[i + 1] if i + 1 < len(args) else ""
        if not os.path.exists(f if os.path.isabs(f) else os.path.join(ENGINE_DIR, f)):
            print(f"note: no draft rank file {f}; starting without --draft-rank", file=sys.stderr, flush=True)
            return args[:i] + args[i + 2:]
    return args


EFFORTS = {"off": "off", "none": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high",
           "xhigh": "xhigh", "max": "xhigh"}
MEDIUM_BUDGET = 2000


# ---------------------------------------------------------------- engine connection
class EngineError(Exception):
    pass


def _kill_with_us(proc):
    """Put the engine in a job object that is closed (and the engine killed) when this process ends, however it
    ends: a stop script that kills the front-end must not leave the engine holding the GPU."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.OpenProcess.restype = wintypes.HANDLE

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    job = k.CreateJobObjectW(None, None)
    info = EXT()
    info.Basic.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = job and k.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
    h = k.OpenProcess(0x0101, False, proc.pid)   # PROCESS_SET_QUOTA | PROCESS_TERMINATE
    ok = ok and h and k.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(h))
    if h:
        k.CloseHandle(wintypes.HANDLE(h))
    if not ok:
        print(f"warning: engine not tied to this process (error {ctypes.get_last_error()})", file=sys.stderr, flush=True)
    return job


class Engine:
    def __init__(self, port: int, spawn_args: list[str] | None, log_path: str):
        self.port, self.spawn_args, self.log_path = port, spawn_args, log_path
        self.proc = None
        self.reader = self.writer = None
        self.queues: dict[int, asyncio.Queue] = {}
        self.status_waiters: list[asyncio.Future] = []
        self.ids = itertools.count(1)
        self.ready = False
        self.ctx = None
        if spawn_args:
            try:
                self.ctx = int(spawn_args[spawn_args.index("--ctx") + 1])
            except (ValueError, IndexError):
                pass

    async def start(self):
        if self.spawn_args is not None:
            # CHERT_EXE: another build in engine/build (a test build beside the one a live lane runs);
            # else chert.exe, or e2080.exe from before the rename
            name = setting("EXE") or next((n for n in ("chert.exe", "e2080.exe")
                                       if os.path.exists(os.path.join(ENGINE_DIR, "build", n))), "chert.exe")
            exe = os.path.join(ENGINE_DIR, "build", os.path.basename(name))
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
            env.setdefault("CUDA_VISIBLE_DEVICES", "0")
            self.log = open(self.log_path, "ab")
            self.log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} starting engine\n".encode())
            self.log.flush()
            args = [exe, "--serve", str(self.port)] + self.spawn_args
            self.proc = subprocess.Popen(args, cwd=ENGINE_DIR, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.job = _kill_with_us(self.proc)
        t0 = time.time()
        while True:   # the engine listens once its model is loaded (about a minute)
            if self.proc is not None and self.proc.poll() is not None:
                print(f"engine exited with code {self.proc.returncode}; see {self.log_path}", flush=True)
                os._exit(1)
            try:
                self.reader, self.writer = await asyncio.open_connection("127.0.0.1", self.port, limit=1 << 24)
                break
            except OSError:
                if time.time() - t0 > 600:
                    print("engine did not start listening in 10 minutes", flush=True)
                    os._exit(1)
                await asyncio.sleep(1)
        self.ready = True
        print(f"engine ready on 127.0.0.1:{self.port}", flush=True)
        asyncio.create_task(self._read_loop())

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    async def _read_loop(self):
        try:
            while True:
                line = await self.reader.readline()
                if not line:
                    break
                f = line.decode("ascii", "replace").split()
                if not f:
                    continue
                if f[0] == "STATUS":
                    for w in self.status_waiters:
                        if not w.done():
                            w.set_result(f[1:])
                    self.status_waiters = []
                elif f[0] in ("TOK", "END", "ERR"):
                    q = self.queues.get(int(f[1]))
                    if q is not None:
                        q.put_nowait(f)
        finally:
            self.ready = False
            print("engine connection lost", flush=True)
            for q in self.queues.values():
                q.put_nowait(["ERR", "0", "the", "engine", "connection", "was", "lost"])

    async def send(self, s: str):
        if not self.ready:
            raise EngineError("the engine is not running")
        self.writer.write(s.encode("ascii") + b"\n")
        await self.writer.drain()

    async def generate(self, prompt: list[int], max_tokens: int, temp: float, top_k: int, top_p: float, min_p: float,
                       seed: int, stops: list[int]):
        """Yields ("tok", [ids]) items and finally ("end", reason, prompt, cached, gen, prompt_ms, gen_ms)."""
        rid = next(self.ids)
        q: asyncio.Queue = asyncio.Queue()
        self.queues[rid] = q
        ended = False
        try:
            await self.send(f"GEN {rid} {max_tokens} {temp:.4f} {top_k} {top_p:.4f} {min_p:.4f} {seed} {len(stops)} "
                            + " ".join(map(str, stops)) + f" {len(prompt)} " + " ".join(map(str, prompt)))
            while True:
                f = await q.get()
                if f[0] == "TOK":
                    yield ("tok", [int(x) for x in f[2:]])
                elif f[0] == "END":
                    ended = True
                    yield ("end", f[2], *[int(float(x)) for x in f[3:8]])
                    return
                else:
                    ended = True
                    raise EngineError(" ".join(f[2:]))
        finally:
            if not ended and self.ready:
                # in a task of its own: this generator may be closing because its client went away
                asyncio.get_running_loop().create_task(self._cancel(rid, q))
            else:
                self.queues.pop(rid, None)

    async def _cancel(self, rid: int, q: asyncio.Queue):
        try:
            await self.send(f"CANCEL {rid}")
            async with asyncio.timeout(60):   # until the engine confirms (the slot is free again)
                while True:
                    f = await q.get()
                    if f[0] in ("END", "ERR"):
                        break
        except Exception:
            pass
        finally:
            self.queues.pop(rid, None)

    async def status(self):
        fut = asyncio.get_running_loop().create_future()
        self.status_waiters.append(fut)
        await self.send("STATUS")
        async with asyncio.timeout(10):
            return await fut


# ---------------------------------------------------------------- requests -> template messages
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for b in content:
        if isinstance(b, str):
            out.append(b)
        elif b.get("type") == "text":
            out.append(b.get("text", ""))
        elif b.get("type") in ("image", "image_url", "document"):
            out.append("[image omitted: this model reads text only]")
    return "".join(out)


def anthropic_messages(body: dict):
    msgs = []
    sys_ = body.get("system")
    if sys_:
        msgs.append({"role": "system", "content": _text_of(sys_)})
    for m in body.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        if role == "user":
            if isinstance(content, str):
                msgs.append({"role": "user", "content": content})
                continue
            text = []
            for b in content or []:
                if b.get("type") == "tool_result":
                    if text:
                        msgs.append({"role": "user", "content": "".join(text)})
                        text = []
                    c = _text_of(b.get("content"))
                    if b.get("is_error"):
                        c = "Error: " + c
                    msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": c})
                else:
                    text.append(_text_of([b]))
            if text:
                msgs.append({"role": "user", "content": "".join(text)})
        elif role == "assistant":
            if isinstance(content, str):
                msgs.append({"role": "assistant", "content": content})
                continue
            reasoning, text, calls = [], [], []
            for b in content or []:
                t = b.get("type")
                if t == "thinking":
                    reasoning.append(b.get("thinking", ""))
                elif t == "text":
                    text.append(b.get("text", ""))
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
            a = {"role": "assistant", "content": "".join(text)}
            if reasoning:
                a["reasoning_content"] = "".join(reasoning)
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
    tools = [{"type": "function", "function": {"name": t.get("name"), "description": t.get("description", ""),
                                               "parameters": t.get("input_schema") or {}}}
             for t in body.get("tools") or [] if t.get("name")]
    return msgs, tools


def openai_messages(body: dict):
    msgs = []
    for m in body.get("messages") or []:
        role = m.get("role")
        if role in ("system", "developer", "user"):
            msgs.append({"role": "system" if role == "developer" else role, "content": _text_of(m.get("content"))})
        elif role == "assistant":
            a = {"role": "assistant", "content": _text_of(m.get("content"))}
            rc = m.get("reasoning_content") or m.get("reasoning")
            if rc:
                a["reasoning_content"] = rc
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except Exception:
                        args = {"arguments": args}
                calls.append({"id": c.get("id"), "type": "function", "function": {"name": fn.get("name"), "arguments": args}})
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
        elif role == "tool":
            msgs.append({"role": "tool", "tool_call_id": m.get("tool_call_id"), "content": _text_of(m.get("content"))})
    tools = [t for t in body.get("tools") or [] if isinstance(t, dict)]
    return msgs, tools


def thinking_settings(body: dict):
    """(template kwargs, thinking budget or None)."""
    kw = dict(body.get("chat_template_kwargs") or {})
    effort, budget = None, None
    oc = body.get("output_config") or {}
    if isinstance(oc, dict) and oc.get("effort"):
        effort = str(oc["effort"]).lower()
    if body.get("reasoning_effort"):
        effort = str(body["reasoning_effort"]).lower()
    th = body.get("thinking")
    if isinstance(th, dict):
        if th.get("type") == "disabled":
            effort = "off"
        elif th.get("budget_tokens"):
            budget = int(th["budget_tokens"])
    for k in ("thinking_budget_tokens", "reasoning_budget"):
        if body.get(k) is not None:
            try:
                b = int(body[k])
                budget = None if b < 0 else b
            except (TypeError, ValueError):
                pass
    if effort == "medium" and budget is None:
        budget = MEDIUM_BUDGET
    if effort is not None and "reasoning_effort" not in kw and "enable_thinking" not in kw:
        kw["reasoning_effort"] = EFFORTS.get(effort, "high")
    if kw.get("reasoning_effort") == "off":
        kw.pop("reasoning_effort")
        kw["enable_thinking"] = False
    if kw.get("enable_thinking") is False:
        budget = None
    return kw, budget


# ---------------------------------------------------------------- generation
class Gen:
    """One request: prompt -> engine -> parsed events. Events: ("thinking", s), ("text", s), ("tool", call)."""

    def __init__(self, state, msgs, tools, kw, budget, body: dict, api: str):
        self.S = state
        self.prompt_text = state.tmpl.render(msgs, tools=tools, add_generation_prompt=True, **kw)
        self.prompt = state.tok.encode_marked(self.prompt_text)
        self.thinking = not self.prompt_text.endswith(state.tok.marker["</think>"])
        # a streamed reply also streams its tool calls while they are written (non-streamed: whole calls)
        self.parser = OutputParser(state.tok, self.thinking, tools, stream_tools=bool(body.get("stream")))
        self.budget = budget if self.thinking else None
        self.max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        t = body.get("temperature")
        self.temp = 1.0 if t is None else float(t)
        self.top_k = int(body["top_k"]) if body.get("top_k") is not None else 20
        self.top_p = float(body["top_p"]) if body.get("top_p") is not None else 0.95
        self.min_p = float(body["min_p"]) if body.get("min_p") is not None else 0.0
        self.seed = int(body["seed"]) if body.get("seed") is not None else random.getrandbits(48)
        st = body.get("stop_sequences") if api == "anthropic" else body.get("stop")
        self.stop_seqs = [st] if isinstance(st, str) else [x for x in (st or []) if isinstance(x, str) and x]
        self.stop_reason = None
        self.stop_seq = None
        self.usage = {"prompt": len(self.prompt), "cached": 0, "gen": 0}
        self.api = api
        self.t0 = time.time()
        self.t_first = None

    def log(self, error: str | None = None):
        """One line per request in requests.jsonl (soak and speed analysis)."""
        t = time.time()
        g = self.usage["gen"]
        rec = {"ts": round(self.t0, 3), "api": self.api, "prompt": self.usage["prompt"], "cached": self.usage["cached"],
               "gen": g, "stop": self.stop_reason, "ttft": round(self.t_first - self.t0, 3) if self.t_first else None,
               "secs": round(t - self.t0, 3),
               "tps": round(g / (t - self.t_first), 1) if self.t_first and t > self.t_first and g > 8 else None}
        if error:
            rec["error"] = error
        print("chert request " + json.dumps(rec), file=sys.stderr, flush=True)   # a usage line for log readers
        try:
            with open(self.S.req_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    async def events(self):
        try:
            async for e in self._events():
                yield e
        except (GeneratorExit, asyncio.CancelledError):
            self.log(error="client disconnected")
            raise
        except Exception as ex:
            self.log(error=str(ex) or type(ex).__name__)
            raise
        else:
            self.log()

    async def _events(self):
        S = self.S
        stops = [i for i in (S.im_end, S.eot) if i is not None]
        gen_ids: list[int] = []
        u8 = Utf8Stream(S.tok)
        held = ""               # text not sent yet: it may be the start of a stop sequence
        think_n = 0
        first = True
        budget = self.budget
        while True:
            remaining = self.max_tokens - len(gen_ids)
            if remaining <= 0:
                self.stop_reason = "length"
                break
            forced = None
            agen = S.engine.generate(self.prompt + gen_ids, remaining, self.temp, self.top_k, self.top_p, self.min_p,
                                     self.seed, stops)
            try:
                async for ev in agen:
                    if ev[0] == "end":
                        if first:
                            self.usage["cached"] = ev[3]
                        self.stop_reason = ev[1]
                        break
                    ids = ev[1]
                    if self.t_first is None:
                        self.t_first = time.time()
                    gen_ids.extend(ids)
                    if ids and ids[-1] in stops:
                        ids = ids[:-1]
                    # token by token: a speculative step brings several, and clients (speed meters)
                    # count one streamed delta per token, as llama.cpp and Basalt send them
                    hit = False
                    for tid in ids:
                        text = u8.feed([tid])
                        if not text:
                            continue
                        if self.stop_seqs:
                            held += text
                            hits = [(held.find(x), x) for x in self.stop_seqs if held.find(x) >= 0]
                            if hits:
                                pos, x = min(hits)
                                text, held = held[:pos], ""
                                self.stop_reason, self.stop_seq = "stop_sequence", x
                                for e in self.parser.feed(text):
                                    yield e
                                hit = True
                                break
                            # keep back the longest end of the text that begins a stop sequence
                            k = max((n for x in self.stop_seqs for n in range(min(len(x) - 1, len(held)), 0, -1)
                                     if held.endswith(x[:n])), default=0)
                            text, held = held[:len(held) - k], held[len(held) - k:]
                            if not text:
                                continue
                        for e in self.parser.feed(text):
                            yield e
                    if hit:
                        break
                    if self.parser.mode == "think":
                        think_n += len(ids)
                        if budget is not None and think_n >= budget:
                            forced = "\n</think>\n\n"
                            break
            finally:
                await agen.aclose()   # an unfinished request is cancelled in the engine
            first = False
            if held and self.stop_reason != "stop_sequence":   # no stop sequence after all
                for e in self.parser.feed(held):
                    yield e
                held = ""
            if forced is None:
                break
            # thinking budget spent: close the thinking and go on (the engine continues from its cache)
            ftoks = S.tok.encode(forced)
            gen_ids.extend(ftoks)
            for e in self.parser.feed(u8.feed(ftoks)):
                yield e
            budget = None
        rest = u8.flush() if self.stop_reason != "stop_sequence" else ""
        for e in self.parser.feed(rest, final=True):
            yield e
        self.usage["gen"] = len(gen_ids)
        if self.stop_reason not in ("stop", "length", "stop_sequence", "cancel"):
            self.stop_reason = "stop"


def make_gen(state, body: dict, api: str) -> Gen:
    msgs, tools = anthropic_messages(body) if api == "anthropic" else openai_messages(body)
    kw, budget = thinking_settings(body)
    return Gen(state, msgs, tools, kw, budget, body, api)


# ---------------------------------------------------------------- app
class State:
    pass


def build_app(state: State) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        asyncio.create_task(state.engine.start())
        yield
        state.engine.stop()

    app = FastAPI(title="Chert API", lifespan=lifespan)

    def auth_ok(req: Request) -> bool:
        if not state.api_key:
            return True
        h = req.headers.get("authorization", "")
        k = h[7:] if h.lower().startswith("bearer ") else req.headers.get("x-api-key", "")
        return k == state.api_key

    def err(status: int, kind: str, msg: str, api: str):
        if api == "anthropic":
            return JSONResponse({"type": "error", "error": {"type": kind, "message": msg}}, status_code=status)
        return JSONResponse({"error": {"type": kind, "message": msg, "code": status}}, status_code=status)

    def too_long(g: Gen) -> str | None:
        ctx = state.engine.ctx
        if ctx and len(g.prompt) + 1 > ctx:
            return f"prompt is too long: {len(g.prompt)} tokens > {ctx - 1} maximum"
        return None

    @app.get("/health")
    async def health():
        if not state.engine.ready:
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "chert",
                                            "context_length": state.engine.ctx}]}

    @app.get("/status")
    async def status():
        try:
            f = await state.engine.status()
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=503)
        return {"slots": int(f[0]), "queued": int(f[1]), "slot_state": f[2:], "ctx": state.engine.ctx}

    @app.get("/slots")
    async def slots(req: Request):
        """llama.cpp's /slots shape, for tools that watch llama.cpp lanes."""
        if not auth_ok(req):
            return JSONResponse({"error": {"type": "authentication_error", "message": "invalid api key"}}, status_code=401)
        try:
            f = await state.engine.status()
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=503)
        out = []
        for i, s in enumerate(f[2:]):
            busy = s.startswith("prompt") or s.startswith("gen")
            n = int(s.split(":", 1)[1]) if s.startswith("gen:") else 0
            out.append({"id": i, "n_ctx": state.engine.ctx, "is_processing": busy, "state": s,
                        "id_task": state.slot_task.get(i, 0), "next_token": [{"n_decoded": n}]})
            if not busy:
                state.slot_task[i] = state.slot_task.get(i, 0) + 1
        return out

    @app.get("/props")
    async def props():
        return {"build_info": f"chert-{VERSION}-{state.build}", "version": VERSION, "total_slots": int(state.engine.spawn_args[state.engine.spawn_args.index("--req") + 1])
                if state.engine.spawn_args and "--req" in state.engine.spawn_args else None,
                "default_generation_settings": {"n_ctx": state.engine.ctx}, "model_alias": MODEL_NAME}

    @app.post("/tokenize")
    async def tokenize(req: Request):
        b = await req.json()
        return {"tokens": state.tok.encode(b.get("content", ""))}

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(req: Request):
        if not auth_ok(req):
            return err(401, "authentication_error", "invalid api key", "anthropic")
        g = make_gen(state, await req.json(), "anthropic")
        return {"input_tokens": len(g.prompt)}

    @app.post("/v1/messages")
    async def messages(req: Request):
        if not auth_ok(req):
            return err(401, "authentication_error", "invalid api key", "anthropic")
        body = await req.json()
        try:
            g = make_gen(state, body, "anthropic")
        except Exception as e:
            return err(400, "invalid_request_error", f"cannot render the chat: {e}", "anthropic")
        if m := too_long(g):
            return err(400, "invalid_request_error", m, "anthropic")
        mid = "msg_" + uuid.uuid4().hex[:24]
        model = body.get("model") or MODEL_NAME
        stop_map = {"stop": "end_turn", "length": "max_tokens", "stop_sequence": "stop_sequence", "cancel": "end_turn"}

        def usage():
            return {"input_tokens": g.usage["prompt"] - g.usage["cached"], "cache_read_input_tokens": g.usage["cached"],
                    "cache_creation_input_tokens": 0, "output_tokens": g.usage["gen"]}

        if not body.get("stream"):
            blocks, think, text = [], [], []
            try:
                async for e in g.events():
                    if e[0] == "thinking":
                        think.append(e[1])
                    elif e[0] == "text":
                        text.append(e[1])
                    else:
                        if "".join(text).strip():
                            blocks.append({"type": "text", "text": "".join(text).strip()})
                        text = []
                        blocks.append({"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24], "name": e[1]["name"],
                                       "input": e[1]["arguments"]})
            except EngineError as ex:
                return err(500, "api_error", str(ex), "anthropic")
            if "".join(text).strip():
                blocks.append({"type": "text", "text": "".join(text).strip()})
            if think:
                blocks.insert(0, {"type": "thinking", "thinking": "".join(think).strip(), "signature": ""})
            has_tool = any(b["type"] == "tool_use" for b in blocks)
            return {"id": mid, "type": "message", "role": "assistant", "model": model, "content": blocks,
                    "stop_reason": "tool_use" if has_tool else stop_map.get(g.stop_reason, "end_turn"),
                    "stop_sequence": g.stop_seq, "usage": usage()}

        async def sse():
            def ev(name, obj):
                return f"event: {name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n"
            yield ev("message_start", {"type": "message_start", "message": {
                "id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": len(g.prompt), "output_tokens": 0}}})
            idx, cur = -1, None    # index and type of the open block
            has_tool = False
            try:
                async for e in g.events():
                    kind = e[0]
                    if kind in ("thinking", "text"):
                        s = e[1]
                        if not s:
                            continue
                        if cur != kind:
                            if kind == "text" and not s.strip():
                                continue   # no text block for the blank line after the thinking
                            if cur is not None:
                                if cur == "thinking":
                                    yield ev("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                                     "delta": {"type": "signature_delta", "signature": ""}})
                                yield ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                            idx += 1
                            cur = kind
                            if kind == "text":
                                s = s.lstrip("\n")
                            blk = {"type": "thinking", "thinking": "", "signature": ""} if kind == "thinking" else {"type": "text", "text": ""}
                            yield ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": blk})
                        d = {"type": "thinking_delta", "thinking": s} if kind == "thinking" else {"type": "text_delta", "text": s}
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": d})
                    elif kind == "tool_args":    # a piece of the streamed call's input JSON
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {
                            "type": "input_json_delta", "partial_json": e[1]}})
                    elif kind == "tool" and e[1].get("streamed"):
                        yield ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                        cur = None
                    else:   # tool_start (streamed call) or a whole call
                        if cur is not None:
                            if cur == "thinking":
                                yield ev("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                                 "delta": {"type": "signature_delta", "signature": ""}})
                            yield ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                            cur = None
                        idx += 1
                        has_tool = True
                        yield ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {
                            "type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24], "name": e[1]["name"], "input": {}}})
                        if kind == "tool_start":
                            cur = "tool"
                            continue
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {
                            "type": "input_json_delta", "partial_json": json.dumps(e[1]["arguments"], ensure_ascii=False)}})
                        yield ev("content_block_stop", {"type": "content_block_stop", "index": idx})
            except EngineError as ex:
                yield ev("error", {"type": "error", "error": {"type": "api_error", "message": str(ex)}})
                return
            if cur is not None:
                if cur == "thinking":
                    yield ev("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                     "delta": {"type": "signature_delta", "signature": ""}})
                yield ev("content_block_stop", {"type": "content_block_stop", "index": idx})
            yield ev("message_delta", {"type": "message_delta", "delta": {
                "stop_reason": "tool_use" if has_tool else stop_map.get(g.stop_reason, "end_turn"),
                "stop_sequence": g.stop_seq}, "usage": usage()})
            yield ev("message_stop", {"type": "message_stop"})

        return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        if not auth_ok(req):
            return err(401, "authentication_error", "invalid api key", "openai")
        body = await req.json()
        try:
            g = make_gen(state, body, "openai")
        except Exception as e:
            return err(400, "invalid_request_error", f"cannot render the chat: {e}", "openai")
        if m := too_long(g):
            return err(400, "exceed_context_size_error", m, "openai")
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        model = body.get("model") or MODEL_NAME
        created = int(time.time())
        fin_map = {"stop": "stop", "length": "length", "stop_sequence": "stop", "cancel": "stop"}

        def usage():
            return {"prompt_tokens": g.usage["prompt"], "completion_tokens": g.usage["gen"],
                    "total_tokens": g.usage["prompt"] + g.usage["gen"],
                    "prompt_tokens_details": {"cached_tokens": g.usage["cached"]}}

        if not body.get("stream"):
            think, text, calls = [], [], []
            try:
                async for e in g.events():
                    if e[0] == "thinking":
                        think.append(e[1])
                    elif e[0] == "text":
                        text.append(e[1])
                    else:
                        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {
                            "name": e[1]["name"], "arguments": json.dumps(e[1]["arguments"], ensure_ascii=False)}})
            except EngineError as ex:
                return err(500, "server_error", str(ex), "openai")
            msg = {"role": "assistant", "content": "".join(text).strip() or (None if calls else "")}
            if think:
                msg["reasoning_content"] = "".join(think).strip()
            if calls:
                msg["tool_calls"] = calls
            return {"id": cid, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "message": msg,
                                 "finish_reason": "tool_calls" if calls else fin_map.get(g.stop_reason, "stop")}],
                    "usage": usage()}

        want_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def sse():
            def chunk(delta, fin=None):
                return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                                              "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]},
                                             ensure_ascii=False) + "\n\n"
            yield chunk({"role": "assistant", "content": ""})
            n_calls = 0
            started_text = False
            try:
                async for e in g.events():
                    if e[0] == "thinking":
                        if e[1]:
                            yield chunk({"reasoning_content": e[1]})
                    elif e[0] == "text":
                        s = e[1] if started_text else e[1].lstrip("\n")
                        if s:
                            started_text = True
                            yield chunk({"content": s})
                    elif e[0] == "tool_start":
                        yield chunk({"tool_calls": [{"index": n_calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                                     "function": {"name": e[1]["name"], "arguments": ""}}]})
                    elif e[0] == "tool_args":
                        yield chunk({"tool_calls": [{"index": n_calls, "function": {"arguments": e[1]}}]})
                    elif e[1].get("streamed"):
                        n_calls += 1
                    else:
                        yield chunk({"tool_calls": [{"index": n_calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                                     "function": {"name": e[1]["name"],
                                                                  "arguments": json.dumps(e[1]["arguments"], ensure_ascii=False)}}]})
                        n_calls += 1
            except EngineError as ex:
                yield "data: " + json.dumps({"error": {"message": str(ex), "type": "server_error"}}) + "\n\n"
                return
            yield chunk({}, "tool_calls" if n_calls else fin_map.get(g.stop_reason, "stop"))
            if want_usage:
                yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                                             "choices": [], "usage": usage()}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8724)
    ap.add_argument("--api-key", default=setting("API_KEY"))
    ap.add_argument("--engine-port", type=int, default=8725)
    ap.add_argument("--no-spawn", action="store_true", help="connect to an engine already serving on --engine-port")
    ap.add_argument("--log", default=os.path.join(HERE, "engine.log"))
    ap.add_argument("--req-log", default=os.path.join(HERE, "requests.jsonl"), help="one JSON line per request")
    ap.add_argument("--alias", default="", help="model name in /v1/models, /props and replies (default qwen4-chert)")
    a, rest = ap.parse_known_args()
    if a.alias:
        globals()["MODEL_NAME"] = a.alias
    if rest and rest[0] == "--":
        rest = rest[1:]
    st = State()
    st.api_key = a.api_key
    st.req_log = a.req_log
    st.slot_task = {}
    try:
        st.build = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                  timeout=10).stdout.strip() or "dev"
    except Exception:
        st.build = "dev"
    engine_args = rest or DEFAULT_ENGINE_ARGS
    if not a.no_spawn:
        engine_args = usable_engine_args(engine_args)
    if not os.path.exists(os.path.join(qwen_chat.TOK_DIR, "vocab.json")):     # first start: tokenizer from the GGUF
        if "--model" not in engine_args:
            sys.exit(f"no tokenizer in {qwen_chat.TOK_DIR}: run export_tokenizer.py <first GGUF shard>, or pass --model")
        from export_tokenizer import export
        print(f"exporting the tokenizer to {export(engine_args[engine_args.index('--model') + 1], qwen_chat.TOK_DIR)}",
              file=sys.stderr, flush=True)
    st.tok = QwenTokenizer()
    st.tmpl = ChatTemplate(st.tok)
    st.im_end = st.tok.id_of("<|im_end|>")
    st.eot = st.tok.id_of("<|endoftext|>")
    st.engine = Engine(a.engine_port, None if a.no_spawn else engine_args, a.log)
    if a.no_spawn and rest:
        try:
            st.engine.ctx = int(rest[rest.index("--ctx") + 1])
        except (ValueError, IndexError):
            pass
    uvicorn.run(build_app(st), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
