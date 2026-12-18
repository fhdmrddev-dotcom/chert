"""Export the tokenizer and chat template from a Qwen4 GGUF, in the files qwen_chat.py reads.

    python export_tokenizer.py <first GGUF shard> [out dir, default ../tokenizer]

Writes vocab.json, merges.txt, token_type.json, tokenizer.json (settings) and chat_template.jinja. Reads only the
GGUF's metadata (the first few MB), with no dependency beyond the standard library. chert_api.py runs this by
itself at start when the tokenizer folder is missing.
"""
from __future__ import annotations

import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "..", "tokenizer"))

# The pre-tokenizer split pattern for Qwen3.5 / Qwen4 vocabularies, as llama.cpp defines it
# (src/llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN35; MIT, see THIRD_PARTY_LICENSES).
PRE_PATTERNS = {
    "qwen35": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}
PRE_PATTERNS["qwen4"] = PRE_PATTERNS["qwen35"]

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_metadata(path: str) -> dict:
    """The key/value metadata of a GGUF file (versions 2 and 3)."""
    with open(path, "rb") as f:
        def rd(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack(fmt, f.read(n))[0]

        def rstr():
            return f.read(rd("<Q")).decode("utf-8", "replace")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, n = rd("<I"), rd("<Q")
                if et in _SCALAR:                       # a numeric array in one read
                    fmt = _SCALAR[et]
                    size = struct.calcsize(fmt)
                    return list(struct.unpack("<" + fmt[1] * n, f.read(size * n)))
                return [rval(et) for _ in range(n)]
            return rd(_SCALAR[t])

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = rd("<I")
        if version < 2:
            raise ValueError(f"GGUF version {version} is not supported")
        rd("<Q")                                        # tensor count
        n_kv = rd("<Q")
        meta = {}
        for _ in range(n_kv):
            key = rstr()
            meta[key] = rval(rd("<I"))
        return meta


def export(gguf: str, out: str = DEFAULT_OUT) -> str:
    m = read_metadata(gguf)
    tokens = m.get("tokenizer.ggml.tokens")
    if not tokens:
        raise ValueError(f"{gguf} has no tokenizer (give the first shard of the GGUF)")
    model, pre = m.get("tokenizer.ggml.model"), m.get("tokenizer.ggml.pre")
    if model != "gpt2" or pre not in PRE_PATTERNS:
        raise ValueError(f"unsupported tokenizer: model {model!r}, pre {pre!r} (expected gpt2 with {sorted(PRE_PATTERNS)})")
    merges = m.get("tokenizer.ggml.merges") or []
    types = m.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    template = m.get("tokenizer.chat_template")
    if not template:
        raise ValueError(f"{gguf} has no chat template")
    os.makedirs(out, exist_ok=True)

    def write(name, text):
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)

    write("vocab.json", json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False))
    write("merges.txt", "\n".join(merges) + "\n")
    write("token_type.json", json.dumps(types))
    write("chat_template.jinja", template)
    write("tokenizer.json", json.dumps({
        "model": model, "pre": pre, "vocab_size": len(tokens), "n_merges": len(merges),
        "special_ids": {k: v for k, v in m.items() if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")},
        "add_bos_token": bool(m.get("tokenizer.ggml.add_bos_token", False)),
        "ignore_merges": True,
        "pre_pattern": PRE_PATTERNS[pre],
        "pre_pattern_source": "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)",
    }, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    d = export(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT)
    print(f"tokenizer written to {d}")
