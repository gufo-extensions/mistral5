# Mistral 5 Nano benchmarks

AMD Strix Halo (`gfx1151`, Ryzen AI Max+ 395), 128 GB unified memory, ROCm
10.1. Two weight files:

- **Checkpoint**: Mistral's consolidated checkpoint at revision `9cd610c3`.
  Routed experts are MXFP4. The projections with FP8 block scales are
  rounded to MXFP8 at load. The other BF16 matrices of the products are
  MXINT8 copies (the default; `--bf16-weights` keeps them). The rest is BF16.
- **UD-Q4_K_XL**: Unsloth's GGUF at revision `230bd636`
  (`mistral-5-nano-q4kxl`). Routed experts are MXFP4, the other matrices of
  the products Q8_0 ([spec/gguf.md](spec/gguf.md)).

All runs use HTTP, greedy decoding (temperature 0, seed 1) and thinking off.
The model still reasons at effort `low`, because v15 has no "off". Gufo runs
a `release` build of Gufo 0.43.0 (`b4ffa663`) with the code of release
0.4.0. Two other engines read the same GGUF:

- llama.cpp b13524 (`f863e4313`, Vulkan), the reference.
- Gufo 0.44.0's built-in NemoChonk Nano support (gufo-org/gufo#2176 and the
  changes after it; tag `v0.44.0`, `6162ae2b`, a `release` build without
  extensions). It reads images too; these runs load no projector.

Quality and measurement details are in [QUALITY.md](QUALITY.md).

This extension and Gufo 0.44.0 were measured on December 21, 2026,
llama.cpp on December 20 with the same settings, all with the EC set to the
`performance` device profile. Releases up to 0.3.0 were measured in
`balanced`. This extension's multi-user tables were measured before its
prompt passes were narrowed from 16,384 to 2,048 tokens: they time decoding
only, which the pass width does not change. Each table ran alone on an
otherwise idle machine. Under load, package power held a median of 125 to
139 W (93 to 105 W in the multi-token and multi-user runs), with peaks of
145 to 158 W. The GPU reached 80 to 99 °C at a median clock of 2.66 to
2.90 GHz.

The [last section](#balanced-profile) repeats the main cells in `balanced`,
the profile the machine runs in day to day (85 W, 2.33 to 2.86 GHz). There,
decoding is up to 3.3 % slower (the Gufo engines: at most 0.5 %) and prefill
4 to 14 % slower.

## At a glance

| | Checkpoint | UD-Q4_K_XL | Gufo 0.44.0 built-in, UD-Q4_K_XL | llama.cpp, UD-Q4_K_XL |
| --- | ---: | ---: | ---: | ---: |
| pp2048 at depth 0 (tok/s) | 2,198 | 2,208 | 2,298 | 583 |
| pp2048 at depth 131,072 (tok/s) | 1,694 | 1,701 | 1,952 | 339 |
| tg128 at depth 0 (tok/s) | 42.36 | 41.91 | 38.45 | 33.80 |
| [Standard case](#standard-case): +2,048 tokens on 31,522 cached (s) | 1.02 | 1.02 | 0.99 | 4.03 |
| Decoding with drafts, greedy chats (tok/s) | 60.7 to 75.3 | 61.7 to 70.7 | 61.6 to 72.4 | 33.8 to 39.8 |
| Server throughput with 4 users (tok/s) | 42.3 | 41.8 | 123.7 | 86.5 |
| Cold start to readiness (s) | 27.0 | 18.4 | 20.0 | 37.4 |
| Device memory, pp2048 + tg128 (GiB) | 59.29 | 58.59 | 56.23 | not measured |

Our two columns include the vision encoder, which loads by default. Gufo
0.44.0's built-in support is the better choice for this model now: it
prefills 4 % (depth 0) to 15 % (131,072) faster, answers the standard
case's new message 3 % sooner, drafts at about the same rate, decodes
several sessions in one pass (with four users three times the throughput
of this extension, which decodes one session per step, in turn), and reads
images too. On the same GGUF file it needs 2.4 GiB less memory than this
extension, whose figure includes 3.2 GiB of vision encoder weights. This
extension decodes 8 to 9 % faster without drafts and is the only one of the
three that runs Mistral's own checkpoint.

## Standard case

A conversation's first turn holds 31,522 tokens: a long system prompt of
Markdown documentation and a one-sentence request. It is answered and
cached. Then a new user message of 512 or 2,048 tokens follows on top of it,
twice each, with 128 tokens of answer (greedy, `reasoning_effort: none`).
Only the new message is computed: 503 or about 2,038 tokens behind the
cached 31,522. llama.cpp recomputes 4 tokens more, because it keeps 31,518.

Each row is one server (`--context 40960 --sessions 1`), run in this order
in one slice per engine. Prefill times are the server's, for the whole first turn and
for the new message. With drafts, the first token also waits for the first
round's check (see [multi-token prediction](#multi-token-prediction)).

| Engine | First turn, 31,522 tokens (s) | +512 tokens (s) | +2,048 tokens (s) | Decode after it (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint | 15.72 | 0.361, 0.361 | 1.022, 1.027 | 41.30 to 41.48 |
| Checkpoint, `--speculative mtp` | 15.83 | 0.362, 0.365 | 1.026, 1.026 | 63.49 to 69.56 |
| UD-Q4_K_XL | 15.61 | 0.354, 0.356 | 1.023, 1.024 | 40.94 to 41.08 |
| UD-Q4_K_XL, `--speculative mtp` | 15.77 | 0.357, 0.361 | 1.022, 1.022 | 62.16 to 68.87 |
| Gufo 0.44.0 built-in | 12.95 | 0.351, 0.349 | 0.988, 0.997 | 37.70 to 37.96 |
| Gufo 0.44.0 built-in, MTP | 13.09 | 0.356, 0.353 | 1.000, 1.020 | 63.51 to 82.37 |
| llama.cpp | 57.01 | 1.066, 1.082 | 4.035, 4.028 | 31.84 to 31.93 |
| llama.cpp, MTP | 66.66 | 1.237, 1.251 | 4.704, 4.702 | 34.76 to 40.17 |

The built-in support reads the first turn in 17 to 18 % less time: this
extension prefills in passes of 2,048 tokens, so that Gufo can admit other
requests between them (with passes of 16,384 tokens it took 13.26 s). The
new message, a single pass, takes 1 to 4 % longer than with the built-in
support, and this extension decodes 8 to 9 % faster after it. Measured in
`balanced`, release 0.3.0 took 0.493/1.490 s for the new message and
decoded 30.23 to 30.36 tok/s with the checkpoint; 0.4.0 takes
0.398/1.180 s and decodes 41.25 to 41.35 tok/s
([balanced profile](#balanced-profile)).

## Single user, autoregressive

pp2048 / tg128, where depth is the cached prefix in tokens. Three samples
per depth, mean ± sd. Every attention block's indexer scores all earlier
keys, so prefill slows with depth: by 23 % at 131,072 with the checkpoint.
Attention itself reads the 2,048 keys the indexer selects, so decoding slows
far less (7 %).

The checkpoint has no GGUF, so llama.cpp cannot run it:

<!-- bench:single-ar-checkpoint -->
| Mistral 5 Nano Checkpoint AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2197.65 ± 5.03 | N/A | N/A | 42.36 ± 0.01 | N/A | N/A |
| 8,192 | 2086.96 ± 12.65 | N/A | N/A | 42.15 ± 0.00 | N/A | N/A |
| 32,768 | 1976.08 ± 57.01 | N/A | N/A | 41.42 ± 0.06 | N/A | N/A |
| 65,536 | 1904.95 ± 23.50 | N/A | N/A | 40.72 ± 0.07 | N/A | N/A |
| 131,072 | 1694.49 ± 29.73 | N/A | N/A | 39.24 ± 0.02 | N/A | N/A |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-checkpoint.svg)

Unsloth's UD-Q4_K_XL, against llama.cpp on the same file:

<!-- bench:single-ar-q4kxl -->
| Mistral 5 Nano UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2208.18 ± 17.69 | 583.45 ± 78.74 | +278.5% | 41.91 ± 0.10 | 33.80 ± 0.06 | +24.0% |
| 8,192 | 2099.99 ± 11.98 | 597.47 ± 0.30 | +251.5% | 41.75 ± 0.08 | 33.09 ± 0.07 | +26.2% |
| 32,768 | 1995.30 ± 72.96 | 496.26 ± 13.46 | +302.1% | 41.05 ± 0.05 | 31.63 ± 0.02 | +29.8% |
| 65,536 | 1920.16 ± 38.67 | 420.86 ± 8.05 | +356.2% | 40.35 ± 0.08 | 30.32 ± 0.06 | +33.1% |
| 131,072 | 1701.13 ± 27.37 | 339.25 ± 6.32 | +401.4% | 38.83 ± 0.09 | 28.70 ± 0.05 | +35.3% |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q4kxl.svg)

Against llama.cpp, the extension prefills 3.5 to 5.0 times as fast and
decodes 24 % (depth 0) to 35 % (131,072) faster. With the GGUF it decodes
1 % slower than with the checkpoint: Q8_0 stores 8.5 bits per value,
against MXINT8's 8.25.

Gufo 0.44.0's built-in support on the same file, with the same table
settings (artifacts `*-gufo-native.json`):

| Depth (tokens) | This extension pp (tok/s) | Built-in pp (tok/s) | This extension tg (tok/s) | Built-in tg (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2208.18 ± 17.69 | 2298.16 ± 11.41 | 41.91 ± 0.10 | 38.45 ± 0.08 |
| 8,192 | 2099.99 ± 11.98 | 2174.28 ± 11.46 | 41.75 ± 0.08 | 38.33 ± 0.06 |
| 32,768 | 1995.30 ± 72.96 | 2110.85 ± 53.74 | 41.05 ± 0.05 | 37.88 ± 0.07 |
| 65,536 | 1920.16 ± 38.67 | 2048.68 ± 27.51 | 40.35 ± 0.08 | 36.94 ± 0.07 |
| 131,072 | 1701.13 ± 27.37 | 1951.96 ± 4.26 | 38.83 ± 0.09 | 36.11 ± 0.08 |

The built-in support prefills 4 % (depth 0) to 15 % (131,072) faster; this
extension decodes 8 % (131,072) to 9 % (depth 0) faster. The build measured
before it (Gufo main `288e8b3e`, December 20) prefilled at 2,283 and 1,655
tok/s at depth 0 and 131,072: the indexer, top-k and attention work that
followed it (gufo-org/gufo#2234, #2240, #2246) made its long contexts 18 %
faster. The pp2048 prompts hold 2,021 to 2,051 tokens; those
of more than 2,048 take a second, short pass here, which explains the wider
spread at 32,768.

## Multiple users, autoregressive

pp2048 / tg128 per user, prompts prepared before decoding, one sample per
level. Each table sums each request's rate over its own decode steps, as
model-bench defines it.

That sum overstates this extension's throughput. The runner does not yet
decode several sessions in one pass: it decodes the users one step each, in
turn. Over the wall time of each level, the server delivered 42.3 tok/s
(checkpoint) and 41.8 tok/s (UD-Q4_K_XL) for 1, 2 and 4 users alike. By the
same wall-time measure, llama.cpp delivered 29.5, 49.0 and 86.5 tok/s, and
Gufo 0.44.0's built-in support 38.5, 72.6 and 123.7 tok/s: both decode
several sessions in one pass.

<!-- bench:multi-ar-checkpoint -->
| Mistral 5 Nano Checkpoint AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 42.44 | N/A | N/A |
| 2 | 84.80 | N/A | N/A |
| 4 | 169.55 | N/A | N/A |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-checkpoint.svg)

<!-- bench:multi-ar-q4kxl -->
| Mistral 5 Nano UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 41.90 | 29.93 | +40.0% |
| 2 | 83.90 | 52.31 | +60.4% |
| 4 | 167.78 | 88.71 | +89.1% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q4kxl.svg)

## Multi-token prediction

Each column is one server (`--context 16384 --sessions 1`), and every server
gets the same seven HTTP requests in the same order:

- four greedy chats of 256 tokens: how a refrigerator works (in German), a
  Python ISO 8601 parser with tests, TCP against UDP as a table, and a German
  sentence's grammar;
- two of them again, sampled (temperature 0.8, top-p 0.95, seed 7, 200
  tokens);
- one tool call.

Reasoning is the server's default. The rate is the server's
(`completion_tokens_per_second`, llama.cpp's `predicted_per_second`). In
parentheses: the drafts kept, of those proposed.

How the engines draft:

- This extension uses the checkpoint's MTP module, or with the GGUF
  Unsloth's `mtp-*-Q8_0.gguf` beside it. Each round drafts up to 3 tokens
  and stops at a cumulative probability of 0.7.
- The built-in support uses `--speculative mtp --mtp-model` with the same
  MTP file. In Gufo 0.44.0 it proposes more drafts per round than this
  extension.
- llama.cpp uses `--spec-type draft-mtp -md` with the same file and
  `--spec-draft-n-max 3`.

| Request | Tokens | Checkpoint | Checkpoint, MTP | UD-Q4_K_XL | UD-Q4_K_XL, MTP | Built-in | Built-in, MTP | llama.cpp | llama.cpp, MTP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Refrigerator (de) | 256 | 43.72 | 60.69 (113/239) | 43.15 | 61.70 (118/240) | 39.74 | 68.84 (146/284) | 32.61 | 33.78 (124/391) |
| ISO 8601 parser | 256 | 43.17 | 75.34 (149/221) | 42.69 | 70.66 (141/223) | 39.33 | 72.41 (154/260) | 34.03 | 36.94 (143/335) |
| TCP and UDP | 256 | 43.36 | 61.24 (122/265) | 42.88 | 62.69 (124/244) | 39.53 | 61.57 (135/297) | 34.05 | 39.77 (142/336) |
| Grammar (de) | 256 | 43.39 | 61.96 (120/246) | 42.95 | 66.13 (129/229) | 39.66 | 64.60 (139/283) | 34.06 | 36.27 (130/373) |
| Refrigerator, sampled | 200 | 40.04 | 59.32 (97/190) | 39.66 | 51.83 (80/198) | 39.45 | 53.37 (84/208) | 34.06 | 32.37 (93/314) |
| ISO 8601, sampled | 200 | 39.94 | 60.98 (101/180) | 39.38 | 72.07 (119/169) | 39.04 | 68.15 (114/170) | 34.09 | 41.39 (114/252) |
| Tool call | 51 to 54 | 38.10 | 79.44 (34/39) | 37.80 | 73.59 (34/45) | 39.66 | 87.73 (35/41) | 34.06 | 51.29 (35/54) |

These rows of this extension come from the final build, with prompt passes
of 2,048 tokens (every prompt here fits one pass). This extension and the
built-in support reach about the same rates on the greedy chats; the
built-in support proposes more drafts and keeps more of them. It is faster
on the tool call. Without drafts, the sampled requests run about 8 % slower
than the greedy ones with this extension: they compute the whole output
head and sample its row on the host, where greedy requests screen the head
on the device ([QUALITY.md](QUALITY.md#screened-head)).

With drafts, this extension writes the same greedy and sampled texts and
the same tool call as without them (only the call's random ID differs).
Gufo 0.44.0's built-in support does so for the greedy texts and the tool
call; its sampled texts with drafts differ from those without (in the
build of December 20 they were the same). llama.cpp's greedy texts with
drafts differ from its texts without them.
llama.cpp always drafts 3 tokens and keeps fewer of them, so its drafts gain
4 to 17 % on the greedy chats and lose 5 % on one sampled request.

The first token waits for the first round's check. Measured on the client
for four greedy prompts of about 30 tokens (the server's default reasoning,
`performance`), it came after 149 to 158 ms with drafts against 138 to
146 ms without them, and from the prompt cache after 40 to 41 ms against
29 to 30 ms: 11 to 12 ms later with either file.

Loaded for one session of 16,384 tokens (the vision encoder included), the
server held 58.49 GiB of GPU memory with the checkpoint and 60.50 GiB with
it and its drafts; with the GGUF 57.91 and 59.92 GiB. The MTP module and its
scratch take 2.0 GiB.

## Loading time

One session, context capacity 131,072; three samples of each Gufo engine
(mean ± sd), one of llama.cpp. Each launch starts from cold files: their page cache is evicted with
`posix_fadvise(POSIX_FADV_DONTNEED)` first. The time runs to HTTP
readiness.

With the checkpoint, loading reads the 63 GB checkpoint, rounds the
projections with FP8 block scales to e4m3 and quantizes the BF16 matrices to
MXINT8. With the GGUF, it reads 53 GB and repacks the Q8_0 and MXFP4 blocks
on the device. Both include the vision encoder. Gufo 0.44.0's built-in
support was ready after 19.98 ± 3.03 s. Loading from the GGUF varies by
seconds between launches with both Gufo engines; earlier runs of this
extension on the same day gave 17.1 to 22.8 s.

<!-- bench:loading -->
| Mistral 5 Nano<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Checkpoint | 27.01 ± 0.14 | N/A | N/A |
| UD-Q4_K_XL | 18.42 ± 1.94 | 37.44 | +103.3% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

One session, context capacity 131,072. The value is the peak device memory
in use, as HIP reports it. Most of it is the weights. This extension
allocates the session's caches for its whole context at its start, and the
buffers of one prompt pass of 2,048 tokens (0.4 GiB; 2.8 GiB for passes of
16,384 tokens). The vision encoder
is loaded (3.2 GiB of weights); `--bf16-weights` would add 2.1 GiB to the
checkpoint.

Gufo 0.44.0's built-in support used 56.23 and 66.09 GiB: it grows with the
session's content. HIP does not count the allocations of llama.cpp's Vulkan
backend, so its cells are N/A.

<!-- bench:memory-checkpoint -->
| Mistral 5 Nano Checkpoint AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 59.29 | N/A | N/A |
| 16K prefix, pp4096 + tg128 | 59.79 | N/A | N/A |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-checkpoint.svg)

<!-- bench:memory-q4kxl -->
| Mistral 5 Nano UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 58.59 | N/A | N/A |
| 16K prefix, pp4096 + tg128 | 59.22 | N/A | N/A |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q4kxl.svg)

## Balanced profile

The same machine in `balanced`, the profile it runs in day to day:
85 W median under load (peaks of 108 to 118 W), GPU at up to 78 °C with a
median clock of 2.33 to 2.86 GHz. These are the same requests, measured
right after the `performance` runs of the same day. This extension's
multi-token rows here come from the build with passes of 16,384 tokens:
every one of these prompts fits a single pass, and that build kept the
same drafts and wrote the same texts.

Single user (pp2048 / tg128, three samples each):

| Depth | Checkpoint pp / tg | UD-Q4_K_XL pp / tg | Built-in pp / tg | llama.cpp pp / tg |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1966.74 / 42.30 | 1965.53 / 41.82 | 2012.61 / 38.49 | 558.68 / 32.68 |
| 32,768 | 1693.51 / 41.31 | 1719.08 / 40.83 | 1822.21 / 37.78 | 446.44 / 30.96 |

Standard case, as above:

| Engine | First turn (s) | +512 tokens (s) | +2,048 tokens (s) | Decode after it (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint | 17.45 | 0.398, 0.397 | 1.180, 1.187 | 41.25 to 41.35 |
| Checkpoint, MTP | 17.52 | 0.404, 0.402 | 1.173, 1.186 | 63.05 to 67.83 |
| UD-Q4_K_XL | 17.27 | 0.393, 0.392 | 1.165, 1.172 | 40.80 to 40.96 |
| UD-Q4_K_XL, MTP | 17.34 | 0.399, 0.397 | 1.151, 1.173 | 61.23 to 67.32 |
| Gufo 0.44.0 built-in | 14.81 | 0.397, 0.396 | 1.144, 1.155 | 37.68 to 37.76 |
| Gufo 0.44.0 built-in, MTP | 15.05 | 0.402, 0.401 | 1.164, 1.176 | 61.89 to 80.34 |
| llama.cpp | 63.69 | 1.163, 1.225 | 4.592, 4.567 | 30.98 to 31.35 |
| llama.cpp, MTP | 75.08 | 1.337, 1.387 | 5.307, 5.352 | 33.25 to 38.24 |

Multi-token prediction, the seven requests above, greedy chats and tool
call:

| Engine | Without drafts (tok/s) | With drafts (tok/s) | Tool call with drafts (tok/s) |
| --- | ---: | ---: | ---: |
| Checkpoint | 43.18 to 43.63 | 60.26 to 75.26 | 72.98 |
| UD-Q4_K_XL | 42.73 to 43.13 | 61.44 to 70.60 | 67.73 |
| Gufo 0.44.0 built-in | 39.43 to 39.86 | 60.51 to 71.60 | 85.96 |
| llama.cpp | 32.26 to 33.49 | 32.74 to 37.57 | 47.50 |

Kept drafts are identical to `performance` for every engine and request.
