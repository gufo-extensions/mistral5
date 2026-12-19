# Mistral 5 Nano benchmarks

AMD Strix Halo (`gfx1151`, Ryzen AI Max+ 395), 128 GB unified memory, ROCm
10.1, device profile `balanced`. Mistral's checkpoint at revision `9cd610c3`:
routed experts MXFP4, the projections with FP8 block scales rounded to MXFP8
at load, the other BF16 matrices of the products as MXINT8 copies (the
default; `--bf16-weights` keeps them), the rest BF16. HTTP, greedy
(temperature 0, seed 1), thinking off
(the model still reasons at effort `low`: v15 has no "off"). Gufo runs a
`release` build. llama.cpp cannot run this model yet, so its cells are N/A
(ggml-org/llama.cpp#35028 and #35025 are in review). Quality and measurement
details are in [QUALITY.md](QUALITY.md).

Measured December 18, 2026, on Gufo 0.43.0 (`b4ffa663`) with the code of
release 0.3.0: the tables of Gufo's `tools/bench/model-bench.py`, the
[standard case](#standard-case) and
[multi-token prediction](#multi-token-prediction) with their own requests.
Each table ran alone on an otherwise idle machine. Package power held 84 to
85 W under load (median; 92 W in the multi-user runs), with peaks of 107 to
118 W in the first seconds. The GPU ran at 56 to 78 °C with a median clock
of 2.34 to 2.83 GHz. Release 0.1.0 (BF16 matrices, Gufo 0.41.0) decoded
22.6 tokens per second and read pp2048 at 1,316 tokens per second at depth
0 (489 at 131,072).

## Standard case

A conversation whose first turn holds 31,522 tokens (a long system prompt of
Markdown documentation and a one-sentence request) is answered and cached.
Then a new user message of 512 or 2,048 tokens follows on top of it, twice
each, with 128 tokens of answer (greedy, `reasoning_effort: none`). Only the
new message is computed (503 or about 2,038 tokens behind the cached
31,522). One server per column (`--context 40960 --sessions 1`), in this
order, in one slice. Prefill times are the server's, for the whole turn
and for the new message; with drafting, the first token comes about 60 ms
after the prefill (see [multi-token prediction](#multi-token-prediction)).

| | 0.2.0 | 0.3.0, `--bf16-weights` | 0.3.0 | 0.3.0, `--speculative mtp` |
| --- | ---: | ---: | ---: | ---: |
| First turn, 31,522 tokens (s) | 29.31 | 21.32 | 21.24 | 21.33 |
| Prefill of +512 tokens (s) | 0.712, 0.719 | 0.500, 0.503 | 0.493, 0.490 | 0.489, 0.493 |
| Prefill of +2,048 tokens (s) | 2.376, 2.394 | 1.501, 1.503 | 1.490, 1.495 | 1.504, 1.508 |
| Decode after it (tok/s) | 22.07 to 22.09 | 22.40 to 22.44 | 30.23 to 30.36 | 38.02 to 43.52 |

Against 0.2.0, the new message's prefill is 31 % (512 tokens) and 37 %
(2,048 tokens) shorter, and the first turn 28 %. Prefill hardly depends on
the weights. Decoding does: every token reads all of the matrices that the
MXINT8 copies halve, so they make it 35 % faster than the BF16 weights of
the same release.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens. Three samples per
depth, mean ± sd. Every attention block's indexer scores all earlier keys,
so prefill slows with depth (by 39 % at 131,072). Attention itself reads the
2,048 keys the indexer selects, so decoding slows far less (11 % at
131,072).

<!-- bench:single-ar -->
| Mistral 5 Nano AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1642.23 ± 72.34 | N/A | N/A | 30.89 ± 0.07 | N/A | N/A |
| 8,192 | 1495.63 ± 4.59 | N/A | N/A | 30.71 ± 0.02 | N/A | N/A |
| 32,768 | 1361.03 ± 25.98 | N/A | N/A | 30.25 ± 0.06 | N/A | N/A |
| 65,536 | 1203.32 ± 6.67 | N/A | N/A | 29.09 ± 0.03 | N/A | N/A |
| 131,072 | 994.12 ± 1.90 | N/A | N/A | 27.36 ± 0.01 | N/A | N/A |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Multiple users, autoregressive

pp2048 / tg128 per user, prompts prepared before decoding, one sample per
level. The runner does not yet decode several sessions in one pass: it
decodes the users one step each, in turn. The table sums each request's rate
over its own decode steps, as model-bench defines it, which overstates the
throughput of turn-taking. Over the wall time of each level, the server
delivered 31.1 tok/s for 1, 2 and 4 users alike: at 4 users every request
took 16.4 s for its 128 tokens (7.8 tok/s each, 129 ms between tokens).

<!-- bench:multi-ar -->
| Mistral 5 Nano AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 31.18 | N/A | N/A |
| 2 | 62.38 | N/A | N/A |
| 4 | 124.46 | N/A | N/A |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multi-token prediction

One server per column (`--context 16384 --sessions 1`), the same seven HTTP
requests in the same order: four greedy chats of 256 tokens (how a
refrigerator works, in German; a Python ISO 8601 parser with tests; TCP
against UDP as a table; a German sentence's grammar), two of them again
sampled (temperature 0.8, top-p 0.95, seed 7, 200 tokens, the prompt then
cached) and one tool call, with the server's default reasoning. The rate is
Gufo's `completion_tokens_per_second`; "kept" counts the drafts the request
kept of those proposed. Each request's text, and the tool call's name and
arguments, are identical in all three columns. Package power held 85 W under
load (median, peak 107 W), the GPU ran at 61 to 72 °C with a median clock of
2.75 GHz.

| Request | Tokens | Without drafts (tok/s) | `--mtp-drafts 1` (tok/s) | Kept | Default, up to 3 (tok/s) | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Refrigerator (de) | 256 | 31.85 | 38.95 | 96/159 | 39.23 | 120/228 |
| ISO 8601 parser | 256 | 31.58 | 39.88 | 103/152 | 44.41 | 144/213 |
| TCP and UDP | 256 | 31.53 | 38.07 | 96/160 | 37.22 | 122/252 |
| Grammar (de) | 256 | 31.50 | 38.99 | 99/156 | 38.49 | 120/228 |
| Refrigerator, sampled | 200 | 30.93 | 34.93 | 66/133 | 33.83 | 81/197 |
| ISO 8601, sampled | 200 | 31.18 | 40.02 | 83/117 | 43.54 | 112/168 |
| Tool call | 51 | 29.39 | 42.17 | 25/26 | 48.15 | 34/39 |

A round stops once the drafts' probability product falls below 0.7, so the
default drafts 1.7 to 2.3 tokens per round, not 3. It beats a single draft
on the code requests and the tool call (by 9 to 14 %) and is within about
3 % of it, either way, on the others. Since 0.3.0 decodes 38 % faster
without drafts, drafting adds less than it did with 0.2.0 (+18 to +41 % for
the greedy chats, against +35 to +58 %). The first token waits for the
first round's check: for the greedy prompts (28 to 39 tokens) it came after
147 to 153 ms without drafts, 188 to 199 ms with one draft and 205 to 218 ms
with up to three. From the prompt cache it came after 2 ms without drafts,
44 ms with one and 64 to 65 ms with up to three.

Loaded for one session of 16,384 tokens (the vision encoder included), the
server held 58.3 GiB of GPU memory without drafts and 60.1 GiB with them:
the MTP module and its scratch take 1.8 GiB. The drafts read the trunk's
MXINT8 head; with `--bf16-weights` they read an MXINT8 copy of the BF16 head
(0.8 GiB more).

## Loading time

One session, context capacity 131,072. Cold checkpoint files (their page
cache evicted with `posix_fadvise(POSIX_FADV_DONTNEED)` before the launch) to
HTTP readiness, one sample. Loading reads the 63 GB checkpoint, rounds
the projections with FP8 block scales to e4m3 and quantizes the BF16
matrices to MXINT8. It includes the vision encoder, which loads by default
since 0.2.0 (0.1.0 was ready after 23.8 s). In warm-cache starts with four
sessions and without the encoder, the MXINT8 copies took about 1 s (23.2 s
against 22.3 s with `--bf16-weights`); the start with the encoder took
33.4 s.

<!-- bench:loading -->
| Mistral 5 Nano<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| MXFP4/MXFP8/MXINT8 | 36.02 | N/A | N/A |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

One session, context capacity 131,072. Peak device memory in use, as HIP
reports it. Most of it is the weights; the session's caches are allocated
for its whole context at its start. The vision encoder is loaded (3.2 GiB of
weights);
`--bf16-weights` would add 2.6 GiB. With 0.1.0 (BF16 matrices, no encoder)
the two workloads took 57.54 and 58.16 GiB.

<!-- bench:memory -->
| Mistral 5 Nano AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 58.93 | N/A | N/A |
| 16K prefix, pp4096 + tg128 | 59.56 | N/A | N/A |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
