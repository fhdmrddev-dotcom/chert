"""Byte-level BPE tokenizer for Qwen4 (gpt2 model, qwen4/qwen35 pre-tokenizer, ignore_merges).

Reads the vocab.json / merges.txt / token_type.json that Strata exports from the GGUF.
"""
import json
import os

import regex

TOK_DIR = os.environ.get("CHERT_TOKENIZER") or os.environ.get("QWEN4_TOK_DIR") or \
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tokenizer"))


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


class Tokenizer:
    def __init__(self, d=TOK_DIR):
        with open(os.path.join(d, "tokenizer.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(d, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.inv = {v: k for k, v in self.vocab.items()}
        self.ranks = {}
        with open(os.path.join(d, "merges.txt"), encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.rstrip("\n")
                if not line or line.startswith("#version"):
                    continue
                a, b = line.split(" ")
                self.ranks[(a, b)] = len(self.ranks)
        with open(os.path.join(d, "token_type.json"), encoding="utf-8") as f:
            ttype = json.load(f)
        # control (3) and user-defined (4) tokens are matched verbatim before pre-tokenising
        if isinstance(ttype, dict):
            items = [(int(k), v) for k, v in ttype.items()]
        else:
            items = list(enumerate(ttype))
        self.special = {self.inv[i]: i for i, t in items if t in (3, 4) and i in self.inv}
        self.pat = regex.compile(meta["pre_pattern"])
        alts = sorted(self.special, key=len, reverse=True)
        self.special_pat = regex.compile("(" + "|".join(regex.escape(s) for s in alts) + ")") if alts else None
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.cache = {}

    def _bpe(self, word):
        if word in self.vocab:  # ignore_merges
            return [self.vocab[word]]
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
        ids = [self.vocab[p] for p in parts]
        self.cache[word] = ids
        return ids

    def _encode_plain(self, text):
        out = []
        for m in self.pat.findall(text):
            w = "".join(self.b2u[b] for b in m.encode("utf-8"))
            out.extend(self._bpe(w))
        return out

    def encode(self, text, parse_special=True):
        if not parse_special or self.special_pat is None:
            return self._encode_plain(text)
        out = []
        for piece in self.special_pat.split(text):
            if not piece:
                continue
            if piece in self.special:
                out.append(self.special[piece])
            else:
                out.extend(self._encode_plain(piece))
        return out

    def decode(self, ids):
        bs = bytearray()
        for i in ids:
            s = self.inv[i]
            if s in self.special:
                bs.extend(s.encode("utf-8"))
            else:
                bs.extend(self.u2b[c] for c in s)
        return bs.decode("utf-8", errors="replace")


if __name__ == "__main__":
    import sys
    t = Tokenizer()
    ids = t.encode(sys.argv[1] if len(sys.argv) > 1 else "The capital of France is Paris. The capital of Germany is")
    print(ids)
    print(repr(t.decode(ids)))
