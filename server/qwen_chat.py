"""Qwen4 chat for Chert: tokenizer, chat template, and the parser of what the model writes.

Tokenizer: byte-level BPE from the vocab.json / merges.txt / token_type.json exported from the GGUF (export_tokenizer.py)
(the same files ref/qtok.py reads), built with the HF tokenizers library: gpt2 model, the qwen35 pre-tokenizer
pattern, ignore_merges. Control and user-defined tokens are matched verbatim in the text (as llama.cpp does with
parse_special).

Template: the GGUF's own chat template (chat_template.jinja), rendered with jinja2. Its HF-only
{% generation %} tags are dropped.

Parser: the model's output after the generation prompt. Thinking runs until </think> (the prompt opens <think>),
then text, with <tool_call><function=NAME><parameter=P>value</parameter>...</function></tool_call> blocks.
"""
from __future__ import annotations

import json
import os
import re

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

# the tokenizer files export_tokenizer.py writes from the GGUF (chert_api.py exports them at first start)
TOK_DIR = os.environ.get("CHERT_TOKENIZER") or os.environ.get("QWEN4_TOK_DIR") or \
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tokenizer"))


class QwenTokenizer:
    def __init__(self, d: str = TOK_DIR):
        with open(os.path.join(d, "tokenizer.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(d, "vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        merges = []
        with open(os.path.join(d, "merges.txt"), encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line and not line.startswith("#version"):
                    a, b = line.split(" ")
                    merges.append((a, b))
        with open(os.path.join(d, "token_type.json"), encoding="utf-8") as f:
            ttype = json.load(f)
        items = [(int(k), v) for k, v in ttype.items()] if isinstance(ttype, dict) else list(enumerate(ttype))
        inv = {v: k for k, v in vocab.items()}
        self.special = {inv[i]: i for i, t in items if t in (3, 4) and i in inv}
        self.inv = inv
        self.vocab = vocab
        tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=bool(meta.get("ignore_merges", True))))
        tk.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(meta["pre_pattern"]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tk.decoder = decoders.ByteLevel()
        # the same model without special-token matching: message text is always plain text
        self.tk_plain = Tokenizer.from_str(tk.to_str())
        tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in self.special])
        self.tk = tk
        # control tokens as single marker characters (Unicode plane 15, private use): the chat template emits them
        # in place of the tags it writes, the output stream shows the model's control tokens as them
        names = sorted(self.special)
        self.marker = {n: chr(0xF0000 + i) for i, n in enumerate(names)}
        self.marker_id = {chr(0xF0000 + i): self.special[n] for i, n in enumerate(names)}
        self.id_marker = {self.special[n]: chr(0xF0000 + i) for i, n in enumerate(names)}
        self._mark_re = re.compile("([" + "".join(self.marker_id) + "])")
        self.eos = meta.get("special_ids", {}).get("tokenizer.ggml.eos_token_id")
        self.n_vocab = int(meta.get("vocab_size") or len(vocab))
        # bytes of every token, for decoding a stream without breaking UTF-8 sequences
        b2u = _bytes_to_unicode()
        u2b = {v: k for k, v in b2u.items()}
        self._bytes = {}
        for s, i in vocab.items():
            if s in self.special:
                self._bytes[i] = s.encode("utf-8")
            else:
                try:
                    self._bytes[i] = bytes(u2b[c] for c in s)
                except KeyError:
                    self._bytes[i] = s.encode("utf-8")

    def encode(self, text: str) -> list[int]:
        """Text with control tags written out (llama.cpp's parse_special): tests and forced text."""
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_plain(self, text: str) -> list[int]:
        return self.tk_plain.encode(text, add_special_tokens=False).ids if text else []

    def encode_marked(self, text: str) -> list[int]:
        """A rendered prompt: marker characters are control tokens, everything else plain text."""
        out = []
        for part in self._mark_re.split(text):
            if not part:
                continue
            if part in self.marker_id:
                out.append(self.marker_id[part])
            else:
                out.extend(self.encode_plain(part.translate(_STRIP_MARKERS)))
        return out

    def token_bytes(self, i: int) -> bytes:
        return self._bytes.get(i, b"")

    def id_of(self, s: str) -> int | None:
        return self.vocab.get(s)


_STRIP_MARKERS = {c: None for c in range(0xF0000, 0xF0000 + 64)}


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Utf8Stream:
    """Token ids in, text out, holding back an unfinished UTF-8 sequence."""

    def __init__(self, tok: QwenTokenizer):
        self.tok, self.buf = tok, b""

    def feed(self, ids) -> str:
        for i in ids:
            m = self.tok.id_marker.get(i)
            self.buf += m.encode("utf-8") if m else self.tok.token_bytes(i)
        # the longest prefix that is complete UTF-8
        cut = len(self.buf)
        for k in range(1, min(4, len(self.buf)) + 1):
            c = self.buf[-k]
            if c & 0xC0 == 0x80:
                continue
            need = 1 if c < 0x80 else 2 if c >> 5 == 6 else 3 if c >> 4 == 14 else 4 if c >> 3 == 30 else 1
            if need > k:
                cut = len(self.buf) - k
            break
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out.decode("utf-8", errors="replace")

    def flush(self) -> str:
        out, self.buf = self.buf, b""
        return out.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- template
class ChatTemplate:
    """Renders with the template's own control tags replaced by the tokenizer's marker characters, so that
    QwenTokenizer.encode_marked makes only those control tokens (message text never becomes one)."""

    def __init__(self, tok: QwenTokenizer, d: str = TOK_DIR):
        with open(os.path.join(d, "chat_template.jinja"), encoding="utf-8") as f:
            src = f.read()
        src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)
        for name in sorted(tok.marker, key=len, reverse=True):
            src = src.replace(name, tok.marker[name])
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg):
            raise jinja2.exceptions.TemplateError(msg)

        def tojson(x, indent=None, separators=None, sort_keys=False, ensure_ascii=False):
            return json.dumps(x, indent=indent, separators=separators, sort_keys=sort_keys, ensure_ascii=ensure_ascii)

        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.t = env.from_string(src)

    def render(self, messages, tools=None, add_generation_prompt=True, **kw) -> str:
        return self.t.render(messages=messages, tools=tools or None, add_generation_prompt=add_generation_prompt, **kw)


# ---------------------------------------------------------------- output parser
class OutputParser:
    """Splits the streamed output into events: ("thinking", text), ("text", text) and
    ("tool", {"name", "arguments"}) once a tool call is complete. thinking=False: no thinking phase.

    stream_tools=True also streams a call while it is written: ("tool_start", {"name"}) once its function name is
    known, then ("tool_args", s) pieces whose concatenation is the arguments as a JSON object (a string parameter
    is sent as it comes, a typed one when its closing tag arrives), then the usual ("tool", call) with
    "streamed": True. A call in the JSON form ({"name": ..., "arguments": ...}) is still sent whole."""

    def __init__(self, tok: QwenTokenizer, thinking: bool, tools=None, stream_tools: bool = False):
        self.TC_OPEN, self.TC_CLOSE = tok.marker["<tool_call>"], tok.marker["</tool_call>"]
        self.THINK_CLOSE = tok.marker["</think>"]
        self.THINK_OPEN = tok.marker["<think>"]
        self.mode = "think" if thinking else "text"
        self.buf = ""
        self.stream_tools = stream_tools
        self.ts = None          # the call being streamed: {"phase", "n", "key", ...}, or None
        self.schemas = {}
        for t in tools or []:
            f = t.get("function", t)
            self.schemas[f.get("name")] = (f.get("parameters") or f.get("input_schema") or {}).get("properties") or {}

    def _hold(self, s: str, marker: str) -> int:
        """How many trailing chars of s could start marker (kept back until more text comes)."""
        for k in range(min(len(marker) - 1, len(s)), 0, -1):
            if marker.startswith(s[-k:]):
                return k
        return 0

    def feed(self, text: str, final: bool = False):
        self.buf += text.replace(self.THINK_OPEN, "")
        ev = []
        while True:
            if self.mode == "think":
                i = self.buf.find(self.THINK_CLOSE)
                if i >= 0:
                    if i:
                        ev.append(("thinking", self.buf[:i]))
                    self.buf = self.buf[i + len(self.THINK_CLOSE):].lstrip("\n")
                    self.mode = "text"
                    continue
                k = 0 if final else self._hold(self.buf, self.THINK_CLOSE)
                if len(self.buf) > k:
                    ev.append(("thinking", self.buf[:len(self.buf) - k]))
                    self.buf = self.buf[len(self.buf) - k:]
                break
            if self.mode == "text":
                i = self.buf.find(self.TC_OPEN)
                if i >= 0:
                    if self.buf[:i].strip():
                        ev.append(("text", self.buf[:i].rstrip("\n")))
                    self.buf = self.buf[i + len(self.TC_OPEN):]
                    self.mode = "tool"
                    continue
                k = 0 if final else self._hold(self.buf, self.TC_OPEN)
                if len(self.buf) > k:
                    ev.append(("text", self.buf[:len(self.buf) - k]))
                    self.buf = self.buf[len(self.buf) - k:]
                break
            if self.stream_tools:
                done = self._stream_tool(ev, final)
                if done is None:
                    break           # needs more text
                if done:
                    continue        # the call is closed: back to text
                # not a streamable call: fall through and wait for the whole call
            # mode == "tool": wait for the whole call
            i = self.buf.find(self.TC_CLOSE)
            if i < 0:
                if final and self.buf.strip():
                    call = self._parse_call(self.buf)
                    if call:
                        ev.append(("tool", call))
                    else:
                        ev.append(("text", "<tool_call>" + self.buf))
                    self.buf = ""
                break
            call = self._parse_call(self.buf[:i])
            if call:
                ev.append(("tool", call))
            else:
                ev.append(("text", "<tool_call>" + self.buf[:i] + "</tool_call>"))
            self.buf = self.buf[i + len(self.TC_CLOSE):].lstrip("\n")
            self.mode = "text"
        return ev

    _FN_OPEN = re.compile(r"\s*<function=([^>\n]+)>")
    _PARAM_OPEN = re.compile(r"\s*<parameter=([^>\n]+)>")

    def _is_string(self, name: str, key: str) -> bool:
        typ = (self.schemas.get(name, {}).get(key) or {}).get("type")
        return typ == "string" or (isinstance(typ, list) and "string" in typ and len(typ) == 1)

    def _arg(self, ev: list, piece: str) -> None:
        self.ts["js"].append(piece)
        ev.append(("tool_args", piece))

    def _stream_tool(self, ev: list, final: bool):
        """Advance a streamed tool call over self.buf. Returns True when the call closed (mode is text again),
        None when more text is needed, False when this call is not in the streamable <function=...> form."""
        CLOSE_P, END_F = "</parameter>", "</function>"
        ts = self.ts
        if ts is None:
            m = self._FN_OPEN.match(self.buf)
            if not m:
                # still could become "<function=...>": wait, unless it is clearly something else
                head = self.buf.lstrip()
                if final or self.TC_CLOSE in self.buf or (head and not "<function=".startswith(head[:10]) and not head.startswith("<function=")):
                    return False
                return None
            ts = self.ts = {"name": m.group(1).strip(), "phase": "between", "n": 0, "js": []}
            self.buf = self.buf[m.end():]
            ev.append(("tool_start", {"name": ts["name"]}))
        while True:
            if ts["phase"] == "end":       # after </function>: skip to </tool_call>, as the whole-call parse does
                i = self.buf.find(self.TC_CLOSE)
                if i >= 0 or final:
                    return self._close_tool(ev)
                self.buf = self.buf[-(len(self.TC_CLOSE) - 1):]
                return None
            if ts["phase"] == "between":
                m = self._PARAM_OPEN.match(self.buf)
                if m:
                    key = m.group(1).strip()
                    self.buf = self.buf[m.end():]
                    ts.update(key=key, phase="str" if self._is_string(ts["name"], key) else "val", val="", lead=True)
                    self._arg(ev, ("{" if ts["n"] == 0 else ", ") + json.dumps(key, ensure_ascii=False) + ": "
                               + ('"' if ts["phase"] == "str" else ""))
                    ts["n"] += 1
                    continue
                head = self.buf.lstrip()
                if head.startswith(END_F):
                    self.buf = head[len(END_F):]
                    ts["phase"] = "end"
                    continue
                if head.startswith(self.TC_CLOSE) or final:
                    return self._close_tool(ev)
                if head and not any(x.startswith(head[:len(x)]) for x in ("<parameter=", END_F, self.TC_CLOSE)):
                    self.buf = head[1:] if head else ""   # stray text between parameters: ignored, as the full parse does
                    continue
                return None
            # inside a parameter value
            if ts["lead"]:
                if not self.buf and not final:
                    return None
                if self.buf.startswith("\n"):
                    self.buf = self.buf[1:]
                ts["lead"] = False
            i = self.buf.find(CLOSE_P)
            if i >= 0:
                piece = self.buf[:i]
                if piece.endswith("\n"):
                    piece = piece[:-1]
                self.buf = self.buf[i + len(CLOSE_P):]
                ts["val"] += piece
                if ts["phase"] == "str":
                    if piece:
                        self._arg(ev, json.dumps(piece, ensure_ascii=False)[1:-1])
                    self._arg(ev, '"')
                else:
                    try:
                        v = json.loads(ts["val"])
                    except Exception:
                        v = ts["val"]
                    self._arg(ev, json.dumps(v, ensure_ascii=False))
                ts["phase"] = "between"
                continue
            if final:
                return self._close_tool(ev)
            if ts["phase"] == "str":
                hold = "\n" + CLOSE_P
                k = next((n for n in range(min(len(hold) - 1, len(self.buf)), 0, -1) if hold.startswith(self.buf[-n:])), 0)
                piece = self.buf[:len(self.buf) - k]
                if piece:
                    self._arg(ev, json.dumps(piece, ensure_ascii=False)[1:-1])
                    ts["val"] += piece
                    self.buf = self.buf[len(self.buf) - k:]
            return None

    def _close_tool(self, ev: list) -> bool:
        ts = self.ts
        if ts["phase"] == "str":        # cut short (max tokens): close the open string
            self._arg(ev, '"')
        elif ts["phase"] == "val":
            self._arg(ev, json.dumps(ts["val"], ensure_ascii=False))
        self._arg(ev, "{}" if ts["n"] == 0 else "}")
        try:   # the arguments exactly as streamed, so the final event matches what the client assembled
            args = json.loads("".join(ts["js"]))
        except Exception:
            args = {}
        self.ts = None
        i = self.buf.find(self.TC_CLOSE)
        self.buf = self.buf[i + len(self.TC_CLOSE):].lstrip("\n") if i >= 0 else ""
        self.mode = "text"
        ev.append(("tool", {"name": ts["name"], "arguments": args, "streamed": True}))
        return True

    _FN = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.S)
    _PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)

    def _parse_call(self, s: str):
        m = self._FN.search(s)
        if not m:
            try:   # a JSON call {"name": ..., "arguments": {...}}
                j = json.loads(s.strip())
                if isinstance(j, dict) and "name" in j:
                    return {"name": j["name"], "arguments": j.get("arguments") or {}}
            except Exception:
                pass
            return None
        name = m.group(1).strip()
        props = self.schemas.get(name, {})
        args = {}
        for pm in self._PARAM.finditer(m.group(2)):
            key, raw = pm.group(1).strip(), pm.group(2)
            typ = (props.get(key) or {}).get("type")
            if typ == "string" or (isinstance(typ, list) and "string" in typ and len(typ) == 1):
                args[key] = raw
                continue
            try:
                args[key] = json.loads(raw)
            except Exception:
                args[key] = raw
        return {"name": name, "arguments": args}
