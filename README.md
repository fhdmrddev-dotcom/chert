<p align="center"><img src="docs/logo.svg" width="112" alt="Chert logo: a chert stone striking a spark"></p>

<h1 align="center">Chert</h1>

Chert is a CUDA inference engine for **Qwen4-35B-A3B** on older NVIDIA cards. It is tuned for one
**RTX 2080 Ti 22 GB** (Turing, sm_75), and can pool it with an **RTX 3080 Ti** (Ampere, sm_86) for more speed and
more parallel requests. The API speaks the Anthropic (`/v1/messages`) and OpenAI (`/v1/chat/completions`) formats,
so Claude Code, Codex CLI, OpenCode and other tools can use it as a local model.

Like flint, chert is a hard old stone that still strikes sparks: the aim is to get as much speed, context and
parallel capacity out of a Turing card as its memory bandwidth allows.

**Status:** an early, working release. It runs one model, one quantization and Windows only, and it has been tested
on one machine (below). Expect rough edges; reports from other cards are welcome (see [Contributing](CONTRIBUTING.md)).

Current version: **v0.1.3** (see [CHANGELOG.md](CHANGELOG.md)).

## Speed

Measured on an RTX 2080 Ti 22 GB, alone and pooled with an RTX 3080 Ti 12 GB, Windows 11. Figures are given as
**typical – peak**: the median, and the speed one request in ten reaches or beats (90th percentile).

**Writing** (per request, sampling and speculative decoding with MTP):

| Setup | 1 request | 2 at once | 3 at once | 4 at once |
|---|---|---|---|---|
| Benchmark, 2080 Ti alone, 3 × 262K, short prompts | 166 tok/s | 112 each | 82 each | (4 slots: 65 each) |
| Benchmark, pooled, 4 × 262K, short prompts | 185 tok/s | 144 each | 108 each | 96 each |
| **Daily use, pooled** (40 h of Claude Code agents, 2,437 requests) | **174 – 220 tok/s** | **139 – 167 each** | **102 – 144 each** | rare |

Context length barely matters in daily use: 168 tok/s typical on prompts over 128K tokens. One request, greedy:
134 tok/s without speculation at 32K context, 206–284 with MTP on code, 163–209 on prose.

**Reading a new prompt:**

| Setup | Speed |
|---|---|
| Benchmark, 2080 Ti alone, empty cache, nothing else running | 3,077 tok/s at 4K, 2,945 at 16K, 2,700 at 64K, 2,500 at 128K |
| **Daily use, pooled** (Chert's request log) | **1,150 – 1,650 tok/s**, at most ~1,850 |
| Pooled, a 30K-token prompt while another request writes (v0.1.3) | ~1,700 tok/s (was ~1,370 before v0.1.3) |

Daily use reads more slowly than the benchmark. The prompts are short (typically ~3K new tokens on top of a cached
history, so each request's fixed costs weigh more), other requests are active, and the prompt passes through both
cards. How much each of these costs is not measured yet. A follow-up turn reads only its new tokens: 0.4–0.5 s for
1K after 15K–130K tokens of history. Output with speculation is identical to plain greedy decoding, and matches a
NumPy reference of the model.

How the engine works, how these were measured, and what was tried: [docs/DESIGN.md](docs/DESIGN.md).

## Requirements

- **Windows 10 or 11, x64.** Linux is not supported yet: the build script and the process handling are Windows-only.
- **An NVIDIA Turing (sm_75) or Ampere (sm_86) card with 22 GB or more**, e.g. a 22 GB RTX 2080 Ti. The weights
  take ~13.1 GiB of VRAM; two 262K-token requests need the rest. A stock 11 GB RTX 2080 Ti is too small. Other
  sm_75 / sm_86 cards of that size (RTX 3090, Quadro RTX 6000 / 8000, RTX A5000 / A6000) should work but are untested.
- **Optional second card** for pooled mode: an sm_86 card with ~10 GB free (tested: RTX 3080 Ti 12 GB).
- **NVIDIA driver R580 or newer** (CUDA 13).
- **32 GB of system RAM** or more. The n-gram (PLE) table, 10.7 GiB, is read from the memory-mapped model file each
  step, so it should stay in the OS file cache. Chert keeps at most 1 GiB of it in its own working set
  (`CHERT_PLE_WS_MB`, 0 = no limit); the rest stays in Windows' standby cache, which counts as available memory.
- **The model files on an internal SSD.** A USB drive is too slow for the per-step table reads.
- To build: the **CUDA 13 toolkit** and **Visual Studio 2022** (or its Build Tools) with the C++ workload.
- For the API: **Python 3.13** and [uv](https://docs.astral.sh/uv/) (or pip).

## Models

Chert runs one model: Qwen4-35B-A3B, in ISTA-DASLab's GSQ-RCO IQ3_XXS quantization. It needs two files:

| File | Size | Flag | From |
|---|---|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (weights, tokenizer, MTP layer) | 15.5 GB | `--model` | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| `UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf` (the n-gram table at IQ4_NL) | 11.5 GB | `--ple` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

The engine needs the n-gram table (`per_layer_token_embd`) at IQ4_NL, as Unsloth's second shard stores it. ISTA's
own `ngram/` files are BF16 or Q8_0, which Chert does not read yet.

```
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --local-dir C:\models\qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf --local-dir C:\models\qwen4
```

The tokenizer and chat template are read from the first file: the API exports them to `tokenizer\` at its first
start (or run `server\export_tokenizer.py <first shard>`).

## Quick start

```
git clone https://github.com/fhdmrddev-dotcom/chert
cd chert

rem 1. build engine\build\chert.exe (about 10 minutes the first time)
engine\build.bat

rem 2. the API's Python environment
cd server
uv sync
cd ..

rem 3. start the API on port 8724; it starts the engine on 8725 and stops it when it stops
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=0
server\.venv\Scripts\python.exe -I server\chert_api.py --port 8724 --api-key YOUR-KEY --engine-port 8725 -- ^
  --model C:\models\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --ple C:\models\qwen4\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf ^
  --req 2 --ctx 262144 --pool 524288 --nt 4 --spec 3 --mtp --mtp-window 2048 --draft-vocab 65536 --pchunk 2048
```

Loading takes about a minute. Then point a client at `http://127.0.0.1:8724` with the key; for example Claude Code:

```
set ANTHROPIC_BASE_URL=http://127.0.0.1:8724
set ANTHROPIC_AUTH_TOKEN=YOUR-KEY
set ANTHROPIC_MODEL=qwen4-chert
claude
```

Without uv: `python -m venv server\.venv`, then
`server\.venv\Scripts\pip install fastapi uvicorn jinja2 tokenizers regex httpx`.

### Options that matter

| Flag | What it does |
|---|---|
| `--req N` | request slots (parallel requests) |
| `--ctx N` | context per slot, up to 262144 |
| `--pool N` | KV tokens shared by all slots (default `req × ctx`). A request starts when the pool can hold its prompt and whole reply, else it waits in order; idle slots' prefix caches are dropped to make room |
| `--spec 3 --mtp` | speculative decoding with the model's own MTP layer, up to 3 draft tokens |
| `--draft-vocab 65536 --draft-rank FILE` | drafts only from the 64K most likely tokens; `engine\ref\draftvocab.py` builds the ranking file. Optional: without it the first 64K token ids are used, and fewer drafts are accepted |
| `--pchunk 2048` | prompt chunk size |
| `--serve-chunk 2048 --serve-mix 8` | while other requests write: the prompt chunk size, and their writing steps between two chunks (the defaults) |
| `--split K --dev2 1 --lanes 2` | pooled mode (below) |

API options (before the `--`): `--alias NAME` (the model name clients see, default `qwen4-chert`), `--host`
(default 127.0.0.1), `--log FILE` (engine output), `--req-log FILE` (one JSON line per request), `--no-spawn` (use
an engine already running on `--engine-port`).

### Pooled with a second card

Make both cards visible, the 2080 Ti first (`set CUDA_VISIBLE_DEVICES=0,1`, with the indexes `nvidia-smi` shows),
and add `--split 26 --dev2 1 --lanes 2`. The 2080 Ti keeps layers 0–25 and the embeddings; the second card runs
layers 26–39, the output head and the MTP layer; two lanes let each card work on a different group of requests at
once. 4 × 262K fits over a 655,360-token pool at `--split` 24 or more; 26 leaves ~1.1 GiB free on a 12 GB 3080 Ti
that also drives a display.

## Features

- int8 KV cache in a paged pool shared by the request slots
- MTP speculative decoding across all generating requests in one step, sampling on the GPU
- chunked prompt reading on Turing's int8 tensor cores; 2048-token chunks between every 8 of other requests' steps
- prefix cache per slot with GDN state checkpoints, so follow-up turns read only their new tokens
- thinking levels, tool calls and streaming in both API formats (a tool call streams while it is written); llama.cpp-style `/slots`, `/props` and `/health`
- the n-gram table read from the memory-mapped GGUF (`--ple-map`, default; ~1.3 GB of RAM at start, and at most
  1 GiB of table pages held after that), or pinned in RAM (`--ple-pin`, 12.4 GB)

## Documentation

- [engine/ARCH.md](engine/ARCH.md): the model's decode math, as the engine implements it
- [docs/DESIGN.md](docs/DESIGN.md): design, where the time goes, results, and what was tried and dropped

### Layout

- `engine/src/`: host code `engine.cpp`, serve loop `serve.h`, decode kernels `kernels.cu`, prompt kernels
  `prefill.cu`, KV page and int8 helpers, GGUF reader `gguf.h`
- `engine/vendor/ggml/`: quantized block layouts and dot products from ggml, unchanged
- `engine/ref/`: NumPy reference forward pass, tokenizer and comparison scripts
- `server/`: the API (`chert_api.py`), chat template and output parsing (`qwen_chat.py`), tokenizer export, a fake
  engine and API tests
- `bench/`: benchmarks and tests: `bench.py` (speed through any OpenAI-compatible API), `pool_test.py` (KV pool
  sharing), `conc_bench.py` (1..N requests at once)

### Build options

`engine\build.bat` builds `engine\build\chert.exe` for sm_75 and sm_86. `CHERT_ARCH=75` builds for Turing only
(faster); `CHERT_OUT=chert-dev.exe` writes another file, so a test build never replaces the one in use;
`CHERT_DEFS` passes extra `-D` flags. It finds Visual Studio with `vswhere` and CUDA from `CUDA_PATH`.

### Tests

- `server\test_api.py` against `server\fake_engine.py`: the API without a GPU
- `bench\pool_test.py` and `bench\conc_bench.py`: on the GPU, with a test build (`CHERT_EXE`), on their own ports,
  with the model files in `CHERT_MODEL` and `CHERT_PLE`.
  `CHERT_SPLIT=K` and `CHERT_LANES=2` run them pooled; `CHERT_GREEDY=1` saves greedy replies to compare builds.

The engine alone: `engine\build\chert.exe --model ... --ple ... --bench-pos 32768 --bench-steps 100` (writing
speed), `--kbench` (per-kernel timings), `--ids 760,6511,... --gen 32` (greedy tokens).

Chert was called e2080 at first; settings named `E2080_*` still work.

## Security

The API checks the key on every request; started without `--api-key`, it accepts any request. It listens on
127.0.0.1 unless `--host` says otherwise. Do not expose it to a network without a key and a firewall rule.
Reporting a vulnerability: [SECURITY.md](SECURITY.md).

## Credits

- **Code:** [ggml](https://github.com/ggml-org/ggml) and [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT):
  the quantized block layouts and dot products in `engine/vendor/ggml/` (unchanged), the arithmetic the prompt
  kernels follow, the Qwen pre-tokenizer pattern, and the model definition `engine/ARCH.md` was written from.
  Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Ideas** (from reading their code and documentation; no code copied): [Strata](https://github.com/Niko1221/Strata),
  [Basalt](https://github.com/jesdga95/basalt), Project Maya, qwen4_fast and qwen4_fast_iq. Which idea came from
  where: [docs/DESIGN.md](docs/DESIGN.md#design).
- **Model:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Apache-2.0); the
  GSQ-RCO quantization by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (Apache-2.0); the n-gram table file by [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (Apache-2.0).
  The model files are not part of this repository; their licences are on their cards.

## License

MIT, see [LICENSE](LICENSE).
