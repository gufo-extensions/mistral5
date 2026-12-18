# Mistral 5 Nano benchmarks

AMD Strix Halo (`gfx1151`, Ryzen AI Max+ 395), 128 GB unified memory, ROCm
10.1, device profile `balanced`. Mistral's checkpoint at revision `9cd610c3`:
routed experts MXFP4, the projections with FP8 block scales rounded to MXFP8
at load, the rest BF16. HTTP, greedy (temperature 0, seed 1), thinking off
(the model still reasons at effort `low`: v15 has no "off"). Gufo runs a
`release` build. llama.cpp cannot run this model yet, so its cells are N/A
(ggml-org/llama.cpp#35028 and #35025 are in review). Quality and measurement
details are in [QUALITY.md](QUALITY.md).

Measured December 18, 2026, on Gufo 0.41.0 (`06aea4c2`) with the code of
release 0.1.0, using Gufo's `tools/bench/model-bench.py`; not measured again
on Gufo 0.43.0. [Multi-token prediction](#multi-token-prediction) was
measured with 0.2.0 on Gufo 0.43.0 and its own requests. Each table ran alone
on an otherwise idle machine. Package power held 84 to 85 W under load,
with peaks of 113 W in the first seconds. The GPU ran at 64 to 78 °C with a
median clock of 2.43 to 2.90 GHz.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens. Three samples per
depth, mean ± sd. Every attention block's indexer scores all earlier keys,
so prefill slows with depth. Attention itself reads the 2,048 keys the
indexer selects, so decoding slows far less (8 % at 131,072).

<!-- bench:single-ar -->
| Mistral 5 Nano AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1315.59 ± 34.78 | N/A | N/A | 22.57 ± 0.02 | N/A | N/A |
| 8,192 | 1162.20 ± 2.33 | N/A | N/A | 22.45 ± 0.01 | N/A | N/A |
| 32,768 | 854.54 ± 11.61 | N/A | N/A | 22.07 ± 0.01 | N/A | N/A |
| 65,536 | 682.71 ± 2.02 | N/A | N/A | 21.58 ± 0.03 | N/A | N/A |
| 131,072 | 489.49 ± 1.08 | N/A | N/A | 20.74 ± 0.01 | N/A | N/A |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Multiple users, autoregressive

pp2048 / tg128 per user, prompts prepared before decoding, one sample per
level. The runner does not yet decode several sessions in one pass: it
decodes the users one step each, in turn. The table sums each request's rate
over its own decode steps, as model-bench defines it, which overstates the
throughput of turn-taking. Over the wall time of each level, the server
delivered 22.6 tok/s for 1, 2 and 4 users alike: at 4 users every request
took 22.6 s for its 128 tokens (5.7 tok/s each, 177 ms between tokens).

<!-- bench:multi-ar -->
| Mistral 5 Nano AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 22.61 | N/A | N/A |
| 2 | 45.12 | N/A | N/A |
| 4 | 90.36 | N/A | N/A |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multi-token prediction

Measured December 18, 2026, on Gufo 0.43.0 (`b4ffa663`) with the code of
release 0.2.0. One server per column (`--context 16384 --sessions 1`), the
same seven HTTP requests in the same order: four greedy chats of 256 tokens
(how a refrigerator works, in German; a Python ISO 8601 parser with tests;
TCP against UDP as a table; a German sentence's grammar), two of them again
sampled (temperature 0.8, top-p 0.95, seed 7, 200 tokens, the prompt then
cached) and one tool call, with the server's default reasoning. The rate is Gufo's
`completion_tokens_per_second`; "kept" counts the drafts the request kept
of those proposed. Each request's text is identical in all three columns
(only the tool call's random ID differs). Package power held 84 to 85 W
under load (median), the GPU ran at 56 to 73 °C with a median clock of 2.84
to 2.90 GHz. In the `--mtp-drafts 1` run, a kernel memory compaction took
one CPU core while the first request started, so its time to the first
token is left out.

| Request | Tokens | Without drafts (tok/s) | `--mtp-drafts 1` (tok/s) | Kept | Default, up to 3 (tok/s) | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Refrigerator (de) | 256 | 22.84 | 29.28 | 95/160 | 31.02 | 119/223 |
| ISO 8601 parser | 256 | 22.83 | 32.08 | 109/146 | 36.16 | 146/216 |
| TCP and UDP | 256 | 22.81 | 29.54 | 97/159 | 30.75 | 124/240 |
| Grammar (de) | 256 | 22.86 | 29.66 | 98/158 | 31.24 | 124/233 |
| Refrigerator, sampled | 200 | 22.72 | 29.27 | 76/123 | 28.17 | 85/186 |
| ISO 8601, sampled | 200 | 22.77 | 31.38 | 84/115 | 36.59 | 118/173 |
| Tool call | 51 | 21.75 | 33.25 | 25/26 | 40.26 | 34/39 |

A round stops once the drafts' probability product falls below 0.7, so the
default drafts 1.6 to 2.3 tokens per round, not 3. It beats a single draft
on every request but the sampled German one. The first token waits for the
first round's check: for the greedy prompts (28 to 39 tokens) it came after
171 to 184 ms without drafts, 235 to 243 ms with one draft and 248 to 261
ms with up to three. From the prompt cache it came after 2 ms without
drafts and 76 to 77 ms with up to three.

Loaded for one session of 16,384 tokens, the server held 60.8 GiB of GPU
memory without drafts and 63.4 GiB with them: the MTP module, the MXFP8
copy of the output head and their scratch take 2.7 GiB. The vision encoder
takes another 4.0 GiB at this size (59.5 GiB with drafts and
`--no-vision`).

## Loading time

One session, context capacity 131,072. Cold checkpoint files (their page
cache evicted with `posix_fadvise(POSIX_FADV_DONTNEED)` before the launch) to
HTTP readiness, one sample. Loading reads the 63 GB checkpoint and rounds
the projections with FP8 block scales to e4m3.

<!-- bench:loading -->
| Mistral 5 Nano<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| MXFP4/MXFP8 | 23.80 | N/A | N/A |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

One session, context capacity 131,072. Peak device memory in use, as HIP
reports it. Most of it is the weights; the session's caches are allocated
for its whole context at its start.

<!-- bench:memory -->
| Mistral 5 Nano AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 57.54 | N/A | N/A |
| 16K prefix, pp4096 + tg128 | 58.16 | N/A | N/A |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
