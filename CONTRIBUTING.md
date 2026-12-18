# Contributing to Chert

Thank you for helping. Chert is small and young, so the most useful contributions right now are measurements and
bug reports from cards other than the one it was built on.

## Scope

Chert runs Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) on NVIDIA Turing (sm_75) and Ampere (sm_86) cards on Windows, alone or
split across two cards. Changes that make that faster, more correct or easier to run are in scope. Other models,
quantizations, Linux support and newer architectures are welcome too, but open an issue first to agree on the design.

## Reporting a result or a bug

Please include:
- the cards (`nvidia-smi`), driver version, Windows version, CPU and RAM, and whether the model files are on an
  internal SSD;
- the exact command line, and the engine log (`--log`) from the start to the problem;
- for speed: `chert.exe --model ... --ple ... --bench-pos 32768 --bench-steps 100`, and `bench\conc_bench.py` if you
  ran it;
- for wrong output: the request, and whether it also happens with `--spec 0` (no speculation).

## What every change must include

- **The same output.** Speed changes must not change greedy output: compare replies with `CHERT_GREEDY=1
  bench\conc_bench.py` before and after (`texts.json`), and run `bench\pool_test.py` for anything that touches the
  KV pool or the serve loop.
- **A measurement.** For speed changes, the numbers before and after, on the same card, in the pull request.
- **The API tests** (`server\test_api.py` against `server\fake_engine.py`) for changes in `server/`.
- **Docs** that match: README.md for anything a user sees, `engine/ARCH.md` when the math changes.

## Code style

- C++17 and CUDA as the existing files write them: plain functions and structs, no new dependencies.
- Comments say why, not what; keep them short.
- Python: standard library plus the packages in `server/pyproject.toml`.
- Debug switches are environment variables read with `chert_env("NAME")` (`CHERT_NAME`).

## Commits and pull requests

One topic per pull request, with a message that says what changed and why, and the measurements. Do not commit
model files, build output or profiler reports (`.gitignore` covers them).

## License

By contributing, you agree that your contributions are licensed under the MIT License, as the project is.
