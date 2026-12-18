"""A stand-in for chert.exe --serve (same line protocol), for testing the API front-end without a GPU.

Replies are scripted from the prompt: the reply text is chosen by a keyword in the last user turn, tokenized,
and streamed a few tokens per TOK line. Every GEN is appended to a log (gens.jsonl) for the tests to inspect.
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_chat import QwenTokenizer  # noqa: E402

TOK = QwenTokenizer()
IM_END = TOK.id_of("<|im_end|>")
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gens.jsonl")

REPLIES = {
    "TOOLTEST": "The user wants the file listed.\n</think>\n\nI will list it.\n<tool_call>\n<function=Bash>\n"
                "<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n5000\n</parameter>\n</function>\n</tool_call>",
    "LONGTHINK": "step " * 400 + "\n</think>\n\nDone thinking.",
    "STOPTEST": "Counting.\n</think>\n\none two three STOPHERE four five",
    "NOTHINK": "Plain answer without thinking.",
    "UNICODE": "ok\n</think>\n\nمرحبا 你好 🤖 done",
}
DEFAULT = "Short reasoning.\n</think>\n\nHello from the fake engine!"


def reply_for(text: str) -> str:
    last = text.rsplit("<|im_start|>user", 1)[-1]
    for k, v in REPLIES.items():
        if k in last:
            return v
    return DEFAULT


async def client(reader, writer):
    tasks = {}
    cancelled = set()

    async def run(rid, max_tokens, prompt):
        text = TOK.tk.decode(prompt, skip_special_tokens=False)
        with open(LOG + ".ids", "a", encoding="utf-8") as f:
            f.write(json.dumps(prompt) + "\n")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": rid, "n": len(prompt), "max": max_tokens, "tail": text[-200:]}) + "\n")
        if text.endswith("</think>\n\n"):          # a continuation after a forced </think>
            out = TOK.encode("After the budget.") + [IM_END]
        else:
            if "PLAINTAG" in text.rsplit("<|im_start|>user", 1)[-1]:
                out = TOK.encode("ok\n</think>\n\n") + TOK.encode_plain("Use <tool_call> tags like </tool_call>.") + [IM_END]
                for i in range(0, len(out), 3):
                    writer.write(("TOK %d %s\n" % (rid, " ".join(map(str, out[i:i + 3])))).encode())
                writer.write(f"END {rid} stop {len(prompt)} 0 {len(out)} 5 50\n".encode())
                await writer.drain()
                return
            r = reply_for(text)
            if text.endswith("</think>") and "</think>" in r:
                r = r.split("</think>", 1)[1].lstrip("\n")
            out = TOK.encode(r) + [IM_END]
        reason = "stop"
        if len(out) > max_tokens:
            out, reason = out[:max_tokens], "length"
        for i in range(0, len(out), 3):
            if rid in cancelled:
                writer.write(f"END {rid} cancel {len(prompt)} 0 {i} 1 1\n".encode())
                await writer.drain()
                return
            writer.write(("TOK %d %s\n" % (rid, " ".join(map(str, out[i:i + 3])))).encode())
            await writer.drain()
            await asyncio.sleep(0.005)
        writer.write(f"END {rid} {reason} {len(prompt)} {max(0, len(prompt) - 7)} {len(out)} 5 50\n".encode())
        await writer.drain()

    while True:
        line = await reader.readline()
        if not line:
            break
        f = line.decode().split()
        if not f:
            continue
        if f[0] == "GEN":
            rid, mx = int(f[1]), int(f[2])
            i = 8
            ns = int(f[i]); i += 1 + ns
            npr = int(f[i]); i += 1
            prompt = list(map(int, f[i:i + npr]))
            tasks[rid] = asyncio.create_task(run(rid, mx, prompt))
        elif f[0] == "CANCEL":
            cancelled.add(int(f[1]))
        elif f[0] == "STATUS":
            writer.write(b"STATUS 2 0 idle:0 idle:0\n")
            await writer.drain()


async def main(port):
    srv = await asyncio.start_server(client, "127.0.0.1", port, limit=1 << 24)
    print(f"fake engine on {port}", flush=True)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 8735))
