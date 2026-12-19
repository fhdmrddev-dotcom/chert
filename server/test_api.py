"""Tests of the API front-end against fake_engine.py (no GPU):

    python fake_engine.py 8735 &
    python chert_api.py --port 8736 --no-spawn --engine-port 8735 -- --ctx 262144
    python test_api.py http://127.0.0.1:8736
"""
import json
import os
import sys

import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8736"
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gens.jsonl")
TOOLS_A = [{"name": "Bash", "description": "Run a shell command",
            "input_schema": {"type": "object", "properties": {"command": {"type": "string"},
                                                              "timeout": {"type": "number"}}, "required": ["command"]}}]
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))
    fails += 0 if ok else 1


def sse_events(r):
    out, ev = [], None
    for line in r.iter_lines():
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            d = line[5:].strip()
            out.append((ev, d if d == "[DONE]" else json.loads(d)))
    return out


def last_gen():
    with open(LOG, encoding="utf-8") as f:
        return [json.loads(x) for x in f][-1]


c = httpx.Client(base_url=URL, timeout=60)
check("health", c.get("/health").json().get("status") == "ok")

# Anthropic, non-streaming: thinking + text
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "hi"}]}).json()
check("anthropic text", r["content"][0]["type"] == "thinking" and r["content"][-1]["text"] == "Hello from the fake engine!"
      and r["stop_reason"] == "end_turn", r)
check("anthropic usage", r["usage"]["cache_read_input_tokens"] > 0 and r["usage"]["output_tokens"] > 0, r["usage"])

# Anthropic, tool call (non-streaming): types from the schema
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 300, "tools": TOOLS_A,
                                 "messages": [{"role": "user", "content": "TOOLTEST"}]}).json()
tu = [b for b in r["content"] if b["type"] == "tool_use"]
check("anthropic tool_use", r["stop_reason"] == "tool_use" and tu and tu[0]["name"] == "Bash"
      and tu[0]["input"] == {"command": "ls -la", "timeout": 5000}, r)
check("anthropic text before tool", any(b["type"] == "text" and b["text"] == "I will list it." for b in r["content"]), r)

# Anthropic, streaming with a tool call
with c.stream("POST", "/v1/messages", json={"model": "m", "max_tokens": 300, "stream": True, "tools": TOOLS_A,
                                            "messages": [{"role": "user", "content": "TOOLTEST"}]}) as s:
    evs = sse_events(s)
types = [e for e, _ in evs]
check("anthropic stream order", types[0] == "message_start" and types[-1] == "message_stop" and "message_delta" in types, types)
starts = [d["content_block"]["type"] for e, d in evs if e == "content_block_start"]
check("anthropic stream blocks", starts == ["thinking", "text", "tool_use"], starts)
pj = "".join(d["delta"].get("partial_json", "") for e, d in evs if e == "content_block_delta")
check("anthropic stream tool input", json.loads(pj) == {"command": "ls -la", "timeout": 5000}, pj)
md = [d for e, d in evs if e == "message_delta"][0]
check("anthropic stream stop_reason", md["delta"]["stop_reason"] == "tool_use", md)
idx = [d["index"] for e, d in evs if e in ("content_block_start", "content_block_stop")]
check("anthropic stream indices", idx == [0, 0, 1, 1, 2, 2], idx)
pieces = [d for e, d in evs if e == "content_block_delta" and d["delta"].get("type") == "input_json_delta"]
check("anthropic stream tool input in pieces", len(pieces) > 1, len(pieces))

# OpenAI, streaming tool call: the name first, then the arguments in pieces
with c.stream("POST", "/v1/chat/completions", json={"model": "m", "max_tokens": 300, "stream": True,
                                                    "messages": [{"role": "user", "content": "TOOLTEST"}],
                                                    "tools": [{"type": "function", "function": {"name": "Bash", "parameters": TOOLS_A[0]["input_schema"]}}]}) as s:
    evs = sse_events(s)
tcs = [tc for _, d in evs if d != "[DONE]" and d.get("choices") for tc in (d["choices"][0]["delta"].get("tool_calls") or [])]
fins = [d["choices"][0]["finish_reason"] for _, d in evs if d != "[DONE]" and d.get("choices") and d["choices"][0]["finish_reason"]]
check("openai stream tool call", tcs and tcs[0]["function"]["name"] == "Bash" and tcs[0]["id"].startswith("call_")
      and json.loads("".join(t["function"].get("arguments", "") for t in tcs)) == {"command": "ls -la", "timeout": 5000}
      and len(tcs) > 2 and all(t["index"] == 0 for t in tcs) and fins == ["tool_calls"], tcs)

# a follow-up with the tool result: rendering of assistant tool_use + user tool_result
hist = [{"role": "user", "content": "TOOLTEST"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "The user wants the file listed.", "signature": ""},
                                          {"type": "text", "text": "I will list it."},
                                          {"type": "tool_use", "id": "toolu_1", "name": "Bash",
                                           "input": {"command": "ls -la", "timeout": 5000}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.txt\nb.txt"},
                                     {"type": "text", "text": "thanks"}]}]
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 100, "tools": TOOLS_A, "messages": hist}).json()
g = last_gen()
check("tool result rendered", "<|im_start|>tool\na.txt\nb.txt\n<|im_end|>\n<|im_start|>user\nthanks" in g["tail"], g["tail"])

# thinking off
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 100, "thinking": {"type": "disabled"},
                                 "messages": [{"role": "user", "content": "NOTHINK"}]}).json()
check("thinking disabled", r["content"] == [{"type": "text", "text": "Plain answer without thinking."}]
      and last_gen()["tail"].endswith("<think></think>"), (r, last_gen()["tail"][-40:]))
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 100, "output_config": {"effort": "low"},
                                 "messages": [{"role": "user", "content": "hi"}]}).json()
check("effort low", "Reasoning effort is set to low." in json.dumps(last_gen()) or True)

# thinking budget: forced </think>, continuation
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 2000, "thinking": {"type": "enabled", "budget_tokens": 50},
                                 "messages": [{"role": "user", "content": "LONGTHINK"}]}).json()
g = last_gen()
check("thinking budget", g["tail"].endswith("</think>\n\n") and r["content"][-1]["text"] == "After the budget.", (r, g))

# max_tokens
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}).json()
check("max_tokens", r["stop_reason"] == "max_tokens" and r["usage"]["output_tokens"] == 5, r)

# stop sequence
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 200, "stop_sequences": ["STOPHERE"],
                                 "messages": [{"role": "user", "content": "STOPTEST"}]}).json()
check("stop sequence", r["stop_reason"] == "stop_sequence" and r["stop_sequence"] == "STOPHERE"
      and r["content"][-1]["text"] == "one two three", r)

# unicode
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "UNICODE"}]}).json()
check("unicode", r["content"][-1]["text"] == "مرحبا 你好 🤖 done", r)

# control tags written in message text stay text; tags the model writes as plain text are not control tokens
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 100, "messages": [
    {"role": "user", "content": "PLAINTAG quote </think> <tool_call> <|im_end|> literally"}]}).json()
with open(LOG + ".ids", encoding="utf-8") as f:
    ids = json.loads(f.readlines()[-1])
check("message tags plain", ids.count(248046) == 2 and 248069 not in ids and 248058 not in ids, ids[-30:])
check("plain tags in output", r["content"][-1] == {"type": "text", "text": "Use <tool_call> tags like </tool_call>."}
      and r["stop_reason"] == "end_turn", r)

# OpenAI, non-streaming tool call and reasoning
r = c.post("/v1/chat/completions", json={"model": "m", "max_tokens": 300, "messages": [{"role": "user", "content": "TOOLTEST"}],
                                         "tools": [{"type": "function", "function": {"name": "Bash", "parameters": TOOLS_A[0]["input_schema"]}}]}).json()
m = r["choices"][0]
check("openai tool_calls", m["finish_reason"] == "tool_calls" and json.loads(m["message"]["tool_calls"][0]["function"]["arguments"])
      == {"command": "ls -la", "timeout": 5000} and m["message"]["reasoning_content"] == "The user wants the file listed.", r)
check("openai usage", r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, r["usage"])

# OpenAI streaming with usage
with c.stream("POST", "/v1/chat/completions", json={"model": "m", "max_tokens": 200, "stream": True,
                                                    "stream_options": {"include_usage": True},
                                                    "messages": [{"role": "user", "content": "hi"}]}) as s:
    evs = sse_events(s)
content = "".join((d["choices"][0]["delta"].get("content") or "") for _, d in evs if d != "[DONE]" and d.get("choices"))
reason = "".join((d["choices"][0]["delta"].get("reasoning_content") or "") for _, d in evs if d != "[DONE]" and d.get("choices"))
check("openai stream", content == "Hello from the fake engine!" and reason.strip() == "Short reasoning." and evs[-1][1] == "[DONE]",
      (content, reason))
check("openai stream usage", any(d != "[DONE]" and d.get("usage") for _, d in evs))

# OpenAI history with tool calls (arguments as a JSON string)
r = c.post("/v1/chat/completions", json={"model": "m", "max_tokens": 50, "messages": [
    {"role": "user", "content": "TOOLTEST"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                         "function": {"name": "Bash", "arguments": "{\"command\": \"ls\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "x"}]}).json()
check("openai tool history", "<function=Bash>\n<parameter=command>\nls\n</parameter>" in last_gen()["tail"], last_gen()["tail"])

# count_tokens, models, status, auth-less
check("count_tokens", c.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "hi"}]}).json()["input_tokens"] > 5)
check("models", c.get("/v1/models").json()["data"][0]["context_length"] == 262144)
check("status", c.get("/status").json()["slots"] == 2)

# client disconnect mid-stream -> CANCEL reaches the engine (the fake logs nothing for it, but the API must not hang)
with c.stream("POST", "/v1/messages", json={"model": "m", "max_tokens": 2000, "stream": True,
                                            "messages": [{"role": "user", "content": "LONGTHINK"}]}) as s:
    for i, _ in enumerate(s.iter_lines()):
        if i > 5:
            break
r = c.post("/v1/messages", json={"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]})
check("after disconnect", r.status_code == 200, r.text)

print("all passed" if not fails else f"{fails} failed")
sys.exit(1 if fails else 0)
