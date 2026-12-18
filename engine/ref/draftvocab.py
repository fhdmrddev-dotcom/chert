"""Draft vocabulary for the MTP head: the tokens the model itself writes most often.

  prep   tokenise a prompt set (different from llcmp's test prompts) -> ref/out/dv/*.ids + cases.txt
  build  read the engine's greedy continuations (chert --cases ... > ref/out/dv/gen.txt) -> ref/out/dv/rank.bin:
         int32 token ids, most frequent first (outputs counted 1, prompt tokens 0.25), then the unseen ids in order.
"""
import collections
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "dv")
N_VOCAB = 248320

U = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
S = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" + U
PROMPTS = [
    ("js_debounce", U.format("Write a debounce function in JavaScript with a short usage example.")),
    ("ts_types", U.format("Explain TypeScript generics with three code examples.")),
    ("cpp_class", "// C++17: a thread-safe bounded queue\n#include <mutex>\n#include <condition_variable>\n#include <queue>\n\ntemplate <typename T>\nclass BoundedQueue {\npublic:\n"),
    ("py_cli", "#!/usr/bin/env python3\n\"\"\"Command-line tool that renames photos by their EXIF date.\"\"\"\nimport argparse\nimport os\n"),
    ("go_http", U.format("Write a minimal HTTP server in Go with two JSON endpoints and graceful shutdown.")),
    ("bash", U.format("Write a bash script that backs up a folder to a dated tar.gz and keeps only the last 7 backups.")),
    ("html_css", U.format("Create an HTML page with a responsive pricing table using CSS grid.")),
    ("sql_q", U.format("Given tables orders(id, customer_id, total, created_at) and customers(id, name, country), write SQL for monthly revenue per country in 2025.")),
    ("react", U.format("Write a React component for a searchable dropdown with keyboard navigation.")),
    ("refactor", S.format("Refactor this code to be more readable:\n\ndef f(a):\n    r=[]\n    for i in range(len(a)):\n        if a[i]%2==0 and a[i]>10: r.append(a[i]*2)\n    return r")),
    ("bugfix", U.format("Why does this Python code print the same number three times, and how do I fix it?\n\nfuncs = [lambda: i for i in range(3)]\nprint([f() for f in funcs])")),
    ("email", U.format("Write a polite email to a landlord asking to fix a broken heater.")),
    ("essay", "The industrial revolution changed the way people lived and worked in several important ways. First,"),
    ("explain", U.format("Explain how vaccines train the immune system, in simple terms.")),
    ("summary", U.format("Summarise the main causes of the 2008 financial crisis in five bullet points.")),
    ("travel", U.format("Plan a three-day itinerary for Kyoto on a moderate budget.")),
    ("recipe", U.format("Give me a recipe for a vegetarian lasagna with step-by-step instructions.")),
    ("fiction", "Chapter One\n\nThe lighthouse keeper had not spoken to anyone in eleven days when the boat appeared on the horizon."),
    ("dialogue", U.format("Write a short dialogue between a robot and a child who is afraid of the dark.")),
    ("advice", U.format("How can I improve my sleep schedule? Give practical tips.")),
    ("md_table", U.format("Compare Python, Rust and Go for backend development in a markdown table.")),
    ("yaml", U.format("Write a GitHub Actions workflow that runs tests on push for a Node.js project.")),
    ("json_api", U.format("Design a JSON schema for a blog post with author, tags and comments.")),
    ("math_proof", U.format("Prove that the square root of 2 is irrational.")),
    ("word_prob", U.format("A train leaves at 9:00 going 80 km/h; another leaves the same station at 10:30 going 120 km/h. When does the second catch up? Show your work.")),
    ("arabic_q", U.format("اشرح لي كيف تعمل الطاقة الشمسية بطريقة بسيطة.")),
    ("arabic_text", "كان يا ما كان في قديم الزمان، كانت هناك قرية صغيرة على ضفاف النهر"),
    ("chinese_q", U.format("请用简单的语言解释什么是机器学习。")),
    ("spanish", U.format("Escribe un breve artículo sobre los beneficios de caminar todos los días.")),
    ("french", U.format("Explique la différence entre le climat et la météo.")),
]


def prep():
    sys.path.insert(0, HERE)
    from qtok import Tokenizer
    tok = Tokenizer()
    os.makedirs(OUT, exist_ok=True)
    lines = []
    for name, text in PROMPTS:
        ids = tok.encode(text)
        p = os.path.join(OUT, name + ".ids")
        with open(p, "w") as f:
            f.write(",".join(map(str, ids)))
        lines.append(f"{name} {p}")
        print(f"{name:12s} {len(ids):4d} tokens")
    with open(os.path.join(OUT, "cases.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def build():
    cnt = collections.Counter()
    with open(os.path.join(OUT, "gen.txt"), encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("[gen]"):
                for t in line.split()[1:]:
                    cnt[int(t)] += 1.0
    n_out = sum(cnt.values())
    for name, _ in PROMPTS:
        p = os.path.join(OUT, name + ".ids")
        for t in open(p).read().split(","):
            cnt[int(t)] += 0.25
    ranked = [t for t, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    seen = set(ranked)
    ranked += [t for t in range(N_VOCAB) if t not in seen]
    with open(os.path.join(OUT, "rank.bin"), "wb") as f:
        f.write(struct.pack(f"<{len(ranked)}i", *ranked))
    print(f"{int(n_out)} generated tokens, {len(seen)} distinct tokens seen; rank.bin has {len(ranked)} ids")


if __name__ == "__main__":
    {"prep": prep, "build": build}[sys.argv[1]]()
