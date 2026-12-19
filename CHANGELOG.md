# Changelog

Chert's versions. `/props` reports the running one as `build_info: chert-<version>-<git short hash>`.

## v0.1.3 (20 Dec 2026)

**Tool calls stream while they are written.** A streamed reply used to hold a tool call back until its last tag, then
send it whole; a long `Write` or `Edit` arrived all at once at the end. Now the call starts as soon as its function name
is written (Anthropic `content_block_start` with `tool_use`, OpenAI `tool_calls` with the name), and its arguments
follow in pieces (`input_json_delta` / `arguments` deltas): a string parameter as it is written, a typed one (number,
boolean, object) when it is complete. The pieces join into the same arguments as before, typed from the tool's schema.
Non-streamed replies are unchanged. Checked against the whole-call parser over 2,700 random splits of the output.

**New prompts read faster while other requests write.** While a request was writing, a new prompt was read in
512-token chunks, alternating with 4 writing steps. The default is now 2048-token chunks every 8 steps
(`--serve-chunk`, `--serve-mix`). Measured on the pooled 2080 Ti + 3080, a fresh ~30K-token prompt arriving while
another request writes (3 rounds each):

| chunk / steps | prompt waits | reading | writer during the read |
|---|---|---|---|
| 512 / 4 (old) | 21.7 s | 1,367 tok/s | 19 tok/s |
| 1024 / 4 | 18.2 s | 1,627 tok/s | 12 tok/s |
| 2048 / 4 | 17.0 s | 1,742 tok/s | 7 tok/s |
| **2048 / 8 (new)** | 17.2 s | 1,727 tok/s | 13 tok/s |

The writer keeps ~180 tok/s before and after; the read is 4.5 s shorter, so it is back to full speed sooner.

## v0.1.2 (19 Dec 2026)

**Less system RAM: Chert no longer holds the n-gram table's pages.** The n-gram (PLE) table, 10.7 GiB, is read
through the memory-mapped model file, and its rows are spread by a hash, so every page Chert touched stayed in its
working set: within a few hours of use nearly the whole table, which Windows counts as memory in use. On a 64 GB machine
also running another engine, available memory fell to 1.8 GB. Chert now hands the table's pages back to Windows'
standby cache whenever it holds more than 1 GiB of them (`CHERT_PLE_WS_MB`, 0 = no limit). The pages stay cached, so
a re-read costs microseconds, but they count as available and Windows can reuse them at once. Measured with 12 fresh
14K–49K-token prompts: the table pages held stayed under 1.1 GB (3.4 GB and growing without the limit); prompt
reading 1,812 tok/s vs 1,820 and writing 168 vs 171 tok/s.

**One pinned copy of the token embedding for both cards.** In pooled mode each card pinned its own 0.95 GiB copy;
the second card now maps the first card's copy. Replies at temperature 0 are word-for-word the same as v0.1.1.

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
