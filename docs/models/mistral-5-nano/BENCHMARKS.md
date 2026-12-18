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
on Gufo 0.43.0. Each table ran alone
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
