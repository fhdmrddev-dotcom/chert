# Changelog

Chert's versions. `/props` reports the running one as `build_info: chert-<version>-<git short hash>`.

## v0.1.1 (19 Dec 2026)

**Fix: a new prompt could wait for another request to finish (two cards, pooled).** With two pipelined lanes, prompt
chunks are read on lane 0's turn, gated by a count of token steps. Only lane 0's own steps were counted, so when a
single request was writing and sat on lane 1, the count never moved and new prompts were not read until that request
finished: an 80-token prompt waited 29 s behind one reply. Lane 0's turn now counts whenever a token step is in
flight on either lane. In the same test (one long reply writing, then a short request) the short request now finishes
in 0.21–0.28 s. One card alone was not affected.

## v0.1.0 (18 Dec 2026)

First public release: Qwen4-35B-A3B on an RTX 2080 Ti 22 GB, alone or pooled with an RTX 3080 Ti; MTP speculative
decoding, an int8 paged KV pool with a prefix cache, and the Anthropic and OpenAI APIs.
