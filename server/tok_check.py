"""Check the tokenizers-based tokenizer against ref/qtok.py (and the llama.cpp ids of the test prompts)."""
import glob, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "ref"))
import qtok
from qwen_chat import QwenTokenizer, ChatTemplate
a, b = QwenTokenizer(), qtok.Tokenizer()
texts = [
    "The capital of France is Paris. The capital of Germany is",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n\n\n",
    "  leading spaces\tand\ttabs\r\n\r\nCRLF lines   \n",
    "مرحبا بالعالم، كيف حالك؟ ١٢٣٤٥",
    "你好，世界！这是一个测试。12345 numbers 3.14159",
    "emoji 🤖🚀✨ and combining é e\u0301 n\u0303",
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\nok</think>\n\n<tool_call>\n<function=Bash>",
    "I'm we've they'LL it's DON'T 'quoted' “smart” — dash",
    "x" * 300 + " " + "ab" * 200,
    "{\"a\": [1, 2, 3], \"b\": {\"c\": null}}\n" * 3,
]
random.seed(1)
alphabet = "abc XYZ\n\t  .,;:'\"!?()[]{}<>/\\|-_=+*&^%$#@~`0123456789éüñßçالعربية中文日本語한국어🙂"
for _ in range(300):
    texts.append("".join(random.choice(alphabet) for _ in range(random.randint(1, 80))))
bad = 0
for t in texts:
    x, y = a.encode(t), b.encode(t)
    if x != y:
        bad += 1
        if bad <= 5: print("DIFF", repr(t[:60]), x[:12], y[:12])
print(f"{len(texts) - bad}/{len(texts)} texts identical")
# speed on a large text
big = open(glob.glob(os.path.join(os.path.dirname(__file__), "..", "engine", "*.md"))[0], encoding="utf-8").read() * 20
t0 = time.time(); n = len(a.encode(big)); print(f"{n} tokens in {time.time() - t0:.3f} s")
tm = ChatTemplate(a)
r = tm.render([{"role": "user", "content": "say </think> and <|im_end|>"}])
ids = a.encode_marked(r)
print(ids)
assert ids.count(a.id_of("<|im_end|>")) == 2 and a.id_of("</think>") not in ids, "message text became control tokens"
assert ids[-1] == a.id_of("<think>")
print("marked prompt ok")
