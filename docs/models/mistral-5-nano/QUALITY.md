# Mistral 5 Nano quality

There is no capability score yet. This page records numerical checks of the
HIP runtime against the extension's CPU reference, the extension's tests and
Gufo's functional API suites, with Mistral's checkpoint at revision
`9cd610c3` and Unsloth's GGUF files at revision `230bd636`. Unless a section
names an earlier release, the figures were measured with the code of
release 0.4.0 on Gufo 0.43.0 (`b4ffa663`) on December 21, 2026. Release
0.4.0 changed the kernels of decode and prefill passes, so these figures
replace those of 0.3.0, which the sections quote where they differ.

## The reference

No independent implementation of Mistral's checkpoint runs on this machine.
Mistral's reference is a vLLM fork that needs NVIDIA GPUs; llama.cpp (b13524
here) and Gufo's built-in support read only the GGUF conversion, which
quantizes the BF16 matrices ([GGUF files](#gguf-files)). The reference is
therefore [tools/reference/forward.py](../../../tools/reference/forward.py), a
PyTorch CPU implementation of the specs in [spec/](spec/), which describe the
vLLM fork's model code. It follows the fork's Hopper and emulation numerics:

- BF16 activations and FP32 accumulation in every linear layer. The FP8
  projections are stored as BF16 values with power-of-two block scales and
  are rounded to e4m3 at load, as vLLM does. On Blackwell, vLLM also
  quantizes the activations to MXFP8; no port can match every path bit for
  bit.
- BF16 residual streams, with the read and write weights rounded as the fork
  does.
- The GDP recurrence in FP32, token by token.
- Attention over e4m3 K/V rows with power-of-two scales, as in the FP8 cache,
  and an FP32 softmax over the keys the indexer selects.
- The routed experts as vLLM's Triton fallback computes them.

The reference answers coherently in the v15 chat format, reasoning
included. On the 2,605-token needle prompt below, where the indexer selects
2,048 keys, it finds the box and its weight.

## HIP runtime versus the reference

The checks in this section ran with the checkpoint's BF16 matrices
(`--bf16-weights`), the reference's arithmetic.
[MXINT8 weights](#mxint8-weights) repeats them with the default weights.

### Per block

`mistral5_forward_probe --dump` writes the three residual streams after every
block at every position of a prompt. `forward.py --check-blocks` then runs
each block of the reference on the runtime's own input to that block, so
the errors below are each block's own and do not accumulate. The prompt is
the 25-token `chat_high` case of the forward fixture. Errors are relative L2
over all positions. "> 1 ulp" is the share of output values that differ by
more than one BF16 ulp.

| Block | Blocks | Relative error, median (range) | > 1 ulp, median (range) |
| --- | ---: | --- | --- |
| GDP | 8 | 1.5e-4 (1.7e-5 to 3.4e-4) | 0.29 % (0.08 to 0.73 %) |
| Attention + MoE | 8 | 1.1e-3 (1.1e-4 to 1.8e-3) | 6.0 % (2.1 to 7.8 %) |
| GDP + MoE | 20 | 8.2e-4 (3.5e-4 to 2.2e-3) | 2.3 % (0.7 to 3.8 %) |
| GDP + dense FFN | 4 | 8.3e-4 (4.4e-4 to 1.3e-3) | 1.7 % (0.7 to 3.0 %) |

These are the prefill kernels of 0.4.0 (`--bf16-weights`; the probe
prefills the prompt as the runner does). The decode and verification
kernels, with the prompt appended in passes of up to 8 tokens
(`--prompt decode`), end closer to the reference: medians of 8.9e-5,
4.8e-4, 7.7e-4 and 6.0e-4, with 0.15, 2.2, 1.6 and 1.6 % of the values more
than one ulp off. The prefill kernels differ most in the attention blocks.
The code of 0.3.0, whose matrix-core kernels served both kinds of passes,
gave medians of 8.7e-5, 5.3e-4, 7.9e-4 and 7.7e-4. Over whole texts the
prefill kernels lie as far from the decode kernels as MXINT8 from BF16
weights ([prefill passes](#prefill-passes)).

These errors are of the size of BF16 rounding: both sides round the same
intermediate values to BF16, but they accumulate in different orders, so a
value near a rounding boundary can end one ulp apart and move later
roundings with it. The largest differences in ulps belong to values near
zero.

Two findings, made before 0.3.0, brought the matrix-core kernels, which
prefill passes use, back to the level of the runtime's first kernels,
which summed rows lane by lane in FP32 (medians 1.5e-4, 5.2e-4, 7.6e-4 and
6.7e-4 in the table's order):

- gfx1151's WMMA instruction rounds toward zero when it adds its products
  into a large accumulator. A product that accumulated over all 3,072 columns
  in one chain had 10 to 20 times the error of an FP32 FMA chain. The
  products now accumulate in segments of 256 columns from zero and add the
  segments in order in FP32. Measured at K = 3,072 with random operands,
  the mean error relative to sum |ab| is 4.6e-9, against 8.0e-8 for one
  chain and 9.4e-9 for an FP32 FMA chain.
- The attention weights times V's scale were rounded to BF16 for the P·V
  product, where the reference keeps FP32. They now run as two BF16 parts,
  the rounded value and the rounded remainder, with their own accumulators.

Before these changes, the medians were 3.9e-4 (GDP), 1.3e-3 (attention +
MoE), 1.6e-3 (GDP + MoE) and 1.7e-3 (GDP + dense FFN).

### Along reference continuations

The ctest `mistral5.forward` replays the two cases of
`tests/fixtures/forward_golden.json` (`mistral5.forward_mxint8` does the
same with the default weights):

- `chat_high`: a 25-token chat prompt at reasoning effort `high` and the
  reference's 24 greedy tokens;
- `harbor_topk32`: a 165-token text with the indexer's top-k lowered to 32,
  so that the key selection takes part, and 8 greedy tokens.

The runtime appends the prompt, then the reference's tokens one per pass.
Every pass must pick the reference's best token, or another of its 16 best
within 1.0 of the best, and the reference's 16 best logits may differ by
at most 2.0. With the code of 0.4.0 the largest difference was 0.68 for
`chat_high` and 0.86 for `harbor_topk32` (0.3.0: 1.19 for both). This
end-to-end figure follows near ties more than the kernels' precision: an
expert that enters the top 10 with the other rounding moves every later
value. Over one day's changes to rounding points it ranged from 0.41 to
1.57 for `chat_high` and from 0.88 to 1.30 for `harbor_topk32`. The
per-block errors are the measure of precision.

The test then resets the session three times:

- It appends the prompt one token per pass. Decode passes (up to 8 tokens)
  sum their products on the vector units, prefill passes on the matrix
  cores, both in FP32 but in different orders, and the two kinds of passes
  also run attention and the GDP recurrence in kernels of their own: they
  agree to rounding, not bit for bit. This run is held to the reference's
  tolerances.
- It appends the prompt again, which must give the first run's logits, then
  the first 8 greedy tokens as one pass, which must equal the one-token
  passes bit for bit: decode passes of one token and verification passes of
  up to 8 run the same products and attention in the same order, so drafting
  cannot change a token.
- The prompt runs in four groups of blocks while a second session appends
  the reference's tokens between two groups, as Gufo schedules a prompt
  beside decoding sessions; both sessions must again match the first run bit
  for bit.

Last, the prompt runs as one pass with three checkpoints inside it (after
its third token, in its middle and before its last token), as Gufo takes
them in a long prompt: each state the session exposes there (the logits,
every GDP block's convolution window and recurrent state, the MTP module's
hidden state) must equal what a prompt pass ending at that position leaves,
bit for bit. The prompt then runs again in passes of 3, 2 and all remaining
tokens, which must leave the one pass's state bit for bit.

A prompt's numbers do not depend on how it is cut into passes. Gufo ends
its prefill steps at its cache boundaries, so a prompt of 2,051 tokens can
arrive as steps of 2,048, 2 and 1 tokens, and the same prompt restored
from the cache runs other steps. Every pass of a prompt therefore runs the
prefill arithmetic, however few its tokens: every product kernel gives the
same bits for every row count from 1 up (`mistral5.products`), and attention
and the GDP recurrence run token by token. Decode and verification passes
(after the prompt) keep their own kernels, which agree with the prompt's to
rounding. The model loads with its MTP module for this test; the MTP checks
are described under [multi-token prediction](#multi-token-prediction).

### Long prompt

The needle prompt
[tools/reference/prompts/needle.txt](../../../tools/reference/prompts/needle.txt)
(an inventory of 180 boxes and a question about box 3; 2,605 tokens at
reasoning effort `low`) runs as one prefill pass. The probe then appends the
reference's 16 next tokens one at a time. All 17 passes pick the reference's
token; the logits differ by at most 1.16 after the prompt and 0.21 at the
last pass, and by 2.89 at the 15th pass, which also had the largest
difference with 0.1.0 (2.03; then 0.77 after the prompt and 0.32 at the
end). Of the 61 passes of the `chat_high` prompt with the reference's 60
greedy tokens, the probe's run picks the reference's token in 60; the other
is a near tie (24.526 against 24.503 in the reference), which splits
differently with each change of rounding points.

### Screened head

Greedy decoding without penalties, grammar or log probabilities does not
need the whole output head (262,144 rows): with an MXINT8 or Q8_0 head the
runner screens it. A 4-bit copy of each row, with a bound on its distance
from the row, bounds every logit; the rows whose bound stays below a logit
already computed cannot be the largest, and the others are computed in the
arithmetic of the whole head. The argmax (the lowest token on ties) is
therefore the head's, and so is every logit that is computed
([kernels/rocm/head_screen.hpp](../../../kernels/rocm/head_screen.hpp)).
`mistral5.forward_mxint8` checks this on every verify row and greedy append
of its speculative decoding: argmax and computed logits equal the one-token
passes', every row left out lies below the largest, and the logits the
continuation cache stores are completed with the whole head first. Over
the 31 screened rows of `chat_high`, 12 head rows per row were computed on
average; over the 14 of `harbor_topk32`, whose lowered top-k flattens the
distributions, 46,607. `mistral5.products` checks the screen on random heads in both
formats. With `--bf16-weights` the head is not screened.

## MXINT8 weights

By default the runtime loads the checkpoint's BF16 matrices of the products
(the GDP projections, the routed experts' latent projections, the indexer's
key projection and the output head; 5.4 GiB) as MXINT8 copies (2.8 GiB). For
each block of 32 weights of a row it takes the smallest power of two 2^k
with max |w| ≤ 127 · 2^k and stores q = w / 2^k rounded to the nearest
integer (ties to even). Every q · 2^k is a BF16 value with at most 7
significant bits, so the kernels widen it exactly and run the same products
as for BF16 weights. The largest weight of a block keeps 7 of its 8 bits;
smaller ones keep fewer. Decoding reads all of these matrices for every
token, which is why the copies make it 59 % faster (greedy HTTP requests
of 256 tokens, `performance` profile: 43.2 to 43.7 against 27.2 to 27.4
tokens per second).
Greedy decoding also [screens](#screened-head) the MXINT8 head, which BF16
weights cannot. The routers, the embedding, the MXFP8
projections and the MXFP4 experts are unchanged.

### Against the BF16 weights

`mistral5_weights_probe` runs texts teacher-forced in passes of 8 tokens,
once with each kind of weights, and compares the next-token distributions at
every position: the 32 most likely tokens of the BF16 run, plus the rest as
one outcome, so the KL divergence is a lower bound. The texts are the first
2,048 tokens each of Gufo's Markdown documentation, of Gufo 0.43.0's
`src/cli/main.cpp` and `tests/functional/test_runner.py`, and of the GNU GPL
version 3, which the model predicts almost perfectly:

| Text | Same most likely token | KL mean | KL p99 | KL max | Perplexity, BF16 | Perplexity, MXINT8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Documentation (Markdown) | 98.10 % | 0.00142 | 0.0134 | 0.167 | 3.138 | 3.141 |
| `main.cpp` | 99.32 % | 0.00109 | 0.0110 | 0.062 | 2.471 | 2.477 |
| `test_runner.py` | 98.58 % | 0.00140 | 0.0142 | 0.092 | 3.334 | 3.340 |
| GPL 3 | 100.00 % | 0.00003 | 0.0004 | 0.029 | 1.022 | 1.022 |
| All 8,192 positions | 99.00 % | 0.00099 | 0.0112 | 0.167 | 2.267 | 2.270 |

Measured with the code of 0.4.0 (0.3.0: 98.88 % and 0.00107 over all
positions, with other decode kernels).

### Against the reference

`forward.py --check-blocks` on a trace of the default weights (the same
`chat_high` prompt; the reference keeps its BF16 weights):

| Block | Blocks | Relative error, median (range) | > 1 ulp, median (range) |
| --- | ---: | --- | --- |
| GDP | 8 | 2.6e-3 (4.0e-4 to 5.4e-3) | 25 % (18 to 28 %) |
| Attention + MoE | 8 | 2.5e-3 (3.6e-4 to 4.6e-3) | 22 % (12 to 28 %) |
| GDP + MoE | 20 | 4.7e-3 (2.7e-3 to 7.7e-3) | 33 % (23 to 48 %) |
| GDP + dense FFN | 4 | 4.6e-3 (2.5e-3 to 5.8e-3) | 32 % (26 to 37 %) |

This is the rounding of the weights, 5 to 30 times the runtime's own error
with BF16 weights ([per block](#per-block)): a quarter to a third of a
block's outputs end more than one BF16 ulp from the reference's. Over whole
texts it changes little, as the table before shows.

`mistral5.forward_mxint8` replays the forward fixture with the default
weights under the same rules as `mistral5.forward`. The largest logit
difference to the reference is 1.16 for `chat_high` and 1.72 for
`harbor_topk32` (0.68 and 0.86 with BF16 weights): as above, this figure
follows near ties more than precision. One-token and 8-token passes, the
prompt in four groups of blocks beside a decoding session, and the
checkpoints inside a prefill pass again agree bit for bit.

## GGUF files

Unsloth's UD-Q4_K_XL ([spec/gguf.md](spec/gguf.md)) holds the checkpoint's
MXFP4 experts unchanged; llama.cpp's converter quantized the other matrices
to Q8_0 from the checkpoint's BF16 values and computed the connection
factors and the GDP decay rates in advance. `mistral5.gguf` checks on the
host that every tensor the loader binds holds the checkpoint's values (16
sampled rows per tensor, four experts per block): the experts, norms,
routers and factors are equal, and Q8_0 lies 0.5 to 0.9 % (relative RMS)
from the BF16 values. The converter quantizes the projections with MXFP8
block scales from their BF16 master weights and drops the MXFP8 rounding,
which the checkpoint path applies: these Q8_0 matrices lie 2.8 to 3.6 % from
the weights the model was trained with (spec/gguf.md 3.5).

### Against the BF16 weights

The texts and the comparison of [MXINT8 weights](#against-the-bf16-weights),
here the GGUF run against the checkpoint's BF16 run, and llama.cpp b13524
(`f863e4313`, Vulkan, passes of 512 tokens; `tools/llama_parity/llama_kl`)
on the same files:

| Text | Same most likely token | KL mean | KL p99 | KL max | Perplexity (BF16 run) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Documentation (Markdown) | 97.17 % | 0.00342 | 0.0303 | 0.117 | 3.140 (3.138) |
| … llama.cpp | 97.31 % | 0.00346 | 0.0298 | 0.197 | 3.140 |
| `main.cpp` | 98.73 % | 0.00242 | 0.0233 | 0.525 | 2.472 (2.471) |
| … llama.cpp | 98.78 % | 0.00259 | 0.0230 | 0.528 | 2.471 |
| `test_runner.py` | 98.10 % | 0.00298 | 0.0263 | 0.090 | 3.340 (3.334) |
| … llama.cpp | 98.05 % | 0.00312 | 0.0317 | 0.145 | 3.350 |
| GPL 3 | 99.95 % | 0.00015 | 0.0013 | 0.111 | 1.022 (1.022) |
| … llama.cpp | 99.95 % | 0.00010 | 0.0007 | 0.070 | 1.022 |
| All 8,192 positions | 98.49 % | 0.00224 | 0.0243 | 0.525 | 2.269 (2.267) |
| … llama.cpp | 98.52 % | 0.00232 | 0.0248 | 0.528 | 2.270 |

The extension and llama.cpp are equally far from the checkpoint with these
files, about twice as far as the checkpoint path's MXINT8 default (99.00 %,
KL 0.00099). The numbers are not bit-identical: llama.cpp quantizes the
activations of its Q8_0 products, the extension keeps them BF16. Compared
with each other (llama.cpp's run saved with `llama_kl --save`), the two
agree on the most likely token at 99.05 % of the positions, with a mean KL
divergence of 0.00103: as far apart as MXINT8 and BF16 weights in the
checkpoint path.

### Prefill passes

The runs above use verify passes of 8 tokens, which run the decode
products. Prefill passes multiply on the matrix cores, the GGUF's Q8_0
matrices with F16 operands ([spec/gguf.md](spec/gguf.md), 4.1). With
`--prefill 16` the probe runs the texts in prefill passes of 16 tokens and
compares each pass's last position, 516 positions in all, with the same
BF16 run (verify passes):

| Weights, prefill passes of 16 tokens | Same most likely token | KL mean | KL p99 | Perplexity (BF16 run) |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint, BF16 | 99.03 % | 0.00078 | 0.0094 | 2.226 (2.223) |
| Checkpoint, MXINT8 | 98.84 % | 0.00101 | 0.0141 | 2.225 (2.223) |
| UD-Q4_K_XL | 98.26 % | 0.00254 | 0.0313 | 2.222 (2.223) |

With passes of 64 tokens (132 positions) the three agree with the BF16 run
at 98.48, 98.48 and 97.73 % (KL 0.00123, 0.00113 and 0.00247). Prefill and
decode passes with the same BF16 weights thus lie as far apart as MXINT8
from BF16 weights. That is the size of a change of rounding order alone:
the current BF16 run against one saved with the code of December 18, whose
decode products summed in another order, agrees at 99.28 % of the 8,192
positions, with a mean KL divergence of 0.00080. The GGUF's F16 operands
add no more than that: its prefill passes lie as far from the BF16 run as
its decode passes.

### Drafting and images

- Drafting with the MTP file gives the tokens of plain decoding
  (`mistral5_mtp_bench`, four prompts of 256 greedy tokens). 1.10 of up to
  3 drafts are kept per round, 1.09 with the checkpoint on the same prompts.
- The vision encoder from `mmproj-BF16.gguf` gives the checkpoint encoder's
  outputs on the fixture images (`mistral5_vision_encoder_test fixture`):
  the file holds the same BF16 weights.

### Functional suites

All of the [text suites](#functional-api-suites) ran again with
`--model mistral-5-nano-q4kxl --no-vision`, with the same batches and
options: `--suite all` and the seven suites outside it, once without and
once with `--speculative mtp`. The image suites ran with
`--mmproj .../mmproj-BF16.gguf`. All runs used Gufo 0.43.0 and the code of
0.4.0. Every suite passed or failed as with the checkpoint, and every
failure had the same cause: 35 of the 53 results of `all` pass, as listed
there.

## Extension tests

The 16 `mistral5.*` ctests pass:

- `mistral5.config`, `mistral5.probe`: the checkpoint's `params.json` and
  the directory probe.
- `mistral5.pretokenizer`, `mistral5.tokenizer`, `mistral5.python_json`,
  `mistral5.chat_template`: Tekken and the v15 chat encoding against
  mistral-common 2.0.0rc1, on the fixtures of `tools/reference/*_golden.py`.
- `mistral5.quant`, `mistral5.checkpoint`: the E4M3, E2M1 and E8M0 codes,
  the load-time MXFP8 rounding (against digests of vLLM's rounding from
  `tools/reference/mxfp8_golden.py`), the MXINT8 rounding (scales, codes,
  edge cases), the F16 and Q8_0 rounding, and the binding of every trunk
  and MTP tensor of the checkpoint.
- `mistral5.gguf`: the GGUF files against the checkpoint on the host:
  config, tokenizer, probe, and the bound tensors' values
  ([GGUF files](#gguf-files)).
- `mistral5.tool_calls`: the `mistral-v15` tool dialect.
- `mistral5.forward`, `mistral5.forward_mxint8`: above, with BF16 and with
  MXINT8 weights.
- `mistral5.products`: every product kernel against an FP64 evaluation of
  the same operands, the decode GEMV (up to 8 rows) and the matrix-core
  kernels (more rows, and a prompt's passes of 1 to 8 rows). Each kind's
  outputs must be identical for every row count. The largest relative
  errors (of Σ|ab|) are 2.7e-8 to 2.4e-7 for BF16 weights, 4.1e-7 to 7.2e-7
  for MXFP8 and 1.5e-7 to 8.4e-7 for MXINT8 (GEMV: at most 2.7e-7); for Q8_0
  the GEMV is within 3.4e-7, the matrix cores within 1.5e-6 of their F16
  operands' product and 8e-5 to 2.3e-4 from the exact one
  ([spec/gguf.md](spec/gguf.md), 4.1). The routed experts' BF16 outputs are
  within 2.6e-3. The experts with F16 weights that carry their scales give
  the BF16 kernel's hidden and output values bit for bit, and the prefill
  kernels' activation tables give the direct activation for all 65,536 BF16
  inputs. It also checks the GGUF repacks (Q8_0 rows under the update
  reorder, MXFP4 nibbles, the Q8_0 embedding), the
  [screened head](#screened-head) on random MXINT8 and Q8_0 heads, and the
  indexer: its decode and verification scores bit for bit against a host
  emulation of the FMA chains, its prompt scores (matrix cores) within their
  summation's rounding (the largest error 0.43 of its bound) and the same
  bits in passes of 3 and 40 tokens, and both top-k kernels against a host
  selection on planted rows (random scores, wide ties, signed zeros, scores
  crowding one bin, all scores equal).
- `mistral5.vision_preprocess`, `mistral5.vision`, `mistral5.vision_prompt`:
  image preprocessing (bit-identical to mistral-common), the GPU vision
  encoder against the CPU reference, and the images of a chat prompt
  ([spec/vision.md](spec/vision.md), section 10).

## Functional API suites

Gufo's HTTP suites (`tests/functional/run.py` of Gufo 0.43.0) ran against
`gufo serve llm --model "$M" --context 32768 --sessions 4 --no-vision` with
`--sampling-preset provider --thinking-off-reasons`, with the code of 0.4.0,
four times: with the checkpoint (default MXINT8 weights) and with the
UD-Q4_K_XL GGUF, each without and with `--speculative mtp`. The four runs
gave the same results. The scheduling, cache and image suites ran again
after the prompt passes were narrowed from 16,384 to 2,048 tokens; the
other suites' answers cannot depend on the pass width, because a prompt's
numbers do not depend on how it is cut into passes. Every result is that
of 0.3.0. The cache suites ran with `--context 65536`, which
`cache-stalls` needs. `cache-bridge` and `cache-pressure` each ran on their own
with a small RAM budget, as they require: `--cache-ram-bytes 805306368`
(at most 16 of the bridge's 55 MB checkpoints) and `1073741824`.

The v15 format has no way to turn reasoning off. With thinking off the
runner asks for reasoning effort `low`
([spec/tokenizer.md](spec/tokenizer.md), section 8), and the model still
writes a short thought before it answers, mostly 10 to 50 tokens.
`--thinking-off-reasons` tells the suites that support it. Most failures
below come from suites that expect no thought, or no more than a few tokens
of it, when thinking is off.

Of the 53 results of `--suite all` (the `cache` suite reports its ten parts
separately), 35 pass. Of the seven suites outside `all`, `cache-stalls`
and `cache-bridge` pass, and `prefill-scheduling` passes with drafting.

| Suite | Result | Reason |
| --- | --- | --- |
| `discovery`, `openai-count-tokens`, `messages-count-tokens`, `responses`, `stops`, `conversation`, `structured`, `system-injection` | pass | |
| `tool-edges`, `tool-agent`, `tool-agent-loop`, `tool-history`, `messages-tools`, `tool-choice-cache`, `tool-type-unions`, `tool-schema-edges` | pass | |
| `sampling-defaults`, `sampling-ranges`, `long-context`, `state-edges`, `stream-start` | pass | |
| `cache` (all ten parts: cancellation, persistence and disk spacing, in RAM and on disk), `cache-edits`, `cache-depth`, `cache-concurrency`, `messages-image-counts` | pass | |
| `cache-stalls`, `cache-bridge` (outside `all`) | pass | |
| `structured-limits` | fail | Its length cases allow 1 to 8 tokens of a JSON answer with thinking off and expect no reasoning; the model starts its thought. |
| `tool-reasoning`, `reasoning-separator`, `tool-streaming` | fail | They expect no reasoning with thinking off. The answers themselves are right (for example `ALPHA\n\nBETA` exactly). |
| `tools` | fail | `native-tools` allows 96 tokens with thinking off; the model spends them thinking about the schema's literal `<think>literal</think>` constant and never calls. |
| `logprobs` | fail | Its JSON schema case (new in Gufo 0.42.0) asks for reasoning effort `none` and expects the token logprobs to start with the JSON answer. They start with the model's thought (`[THINK]I need to respond`...). The JSON itself is right, and the same with and without logprobs. |
| `responses-logprobs`, `progress`, `metrics` | fail | The thought uses the request's small output limit before any text. |
| `cache-rotation`, `cache-shared-prefix`; `cache-compaction`, `cache-transforms`, `cache-pressure` (outside `all`) | fail | One-word answers limited to 16 tokens with thinking off: the thought uses them first. |
| `cache-growth` | fail | Expects no reasoning with thinking off; the answers are right. |
| `cache-messages-loop` (outside `all`) | fail | The Messages history carries the model's thoughts back, while the suite's Chat control of the same history drops them, so the two prompts differ (2,683 against 2,647 tokens) where the suite expects one rendering. |
| `reasoning-budget` | fail | Model behaviour: without a budget the model reasons 41 tokens about whether 1001 is prime (correctly: 7 · 11 · 13). The suite needs more than its largest budget, 64, to observe the caps. |
| `tool-native-schemas` | fail | `native_pattern_auto`: the next turn must reuse the generated call from the cache, but the suite sends the call back without the model's thought, so the history differs from the generated tokens right after the prompt. This holds only for models that write no thought with thinking off. |
| `tool-untyped` | fail | Suite assumption of tagged argument formats: for a root schema `{"const": {"value": "alpha"}}` it expects a call without parameters, as llama.cpp's native grammar writes it. v15's JSON arguments can carry the constant, and the model writes `{"value":"alpha"}`. |
| `tool-mixed` | fail | Same kind: for `pattern_root` the suite expects the undeclared key `x_note` to be dropped, as only a tagged format would. The model writes the requested `{"value":"alpha","x_note":"beta"}`. |
| `tool-parameter-order` | fail | Gufo limit: JSON-shaped arguments are constrained to the schema's member order. The model writes `id` before `status`, after which the grammar only offers later members, so 9 of 10 cases lose `status`. Tagged formats accept any order since gufo-org/gufo#641. |
| `batch` | fail | Needs several sessions decoded in one pass (`physical_execution_width`); the runner decodes one session per step so far. |
| `prefill-scheduling` (outside `all`) | fail; passes with drafting | The short request's first text must arrive while an 8,861-token prompt is still in prefill. The prompt reports its progress after every pass of 2,048 tokens, and beside decoding sessions each pass runs in up to four groups of blocks with a decode step between two groups. But the short answer comes after 21 reasoning tokens, and the long prompt finishes first. With passes of 16,384 tokens the prompt was one pass and reported no progress. |

## Multi-token prediction

With `--speculative mtp` the checkpoint's MTP module drafts tokens and one
trunk pass verifies them ([spec/model.md](spec/model.md), section 9.1).

### Against the reference

`forward.py --mtp 3` runs the module after every greedy token of a case and
stores its three drafts and the 16 best logits of each; `mistral5.forward`
drafts after the same tokens and compares the rows for as long as the
drafts agree. The runtime ranks the vocabulary with a sign copy of the
MXINT8 head and takes each draft from the best 1,536 rows, rescored with the
head itself (with BF16 weights an MXINT8 copy of the BF16 head;
[spec/model.md](spec/model.md), section 9.1); the reference takes the argmax
of the BF16 head. The test compares the whole head's logits of each draft
row. Drafts build on each other, so their errors compound: each must be the
reference's best or within 2.0 of it, and the logits may differ by up to 3.5
(the trunk's limits are 1.0 and 2.0):

| Case | Weights | Rows compared | Drafts equal to the reference's | Largest logit difference |
| --- | --- | ---: | ---: | ---: |
| `chat_high` (24 steps) | MXINT8 | 72 | 72 | 1.12 |
| `chat_high` | BF16 | 72 | 72 | 0.98 |
| `harbor_topk32` (8 steps, top-k 32) | MXINT8 | 22 | 20 | 1.35 |
| `harbor_topk32` | BF16 | 19 | 16 | 1.74 |

A row is compared only while the drafts before it agree with the
reference's, so the number of rows follows the near ties. `harbor_topk32`
lowers the MTP's top-k to 32 as the trunk's, which the module was not
trained for; its drafts are mostly rejected.

The test then decodes each case speculatively, teacher-forced: it drafts
with the runner's cut (section 9.1 of the spec), verifies the anchor and the
drafts in one pass and keeps the drafts that are the reference's next
tokens. Every kept row's logits, and the frontier's after the rollback of
the rest, must equal the one-token passes bit for bit; they do, with both
kinds of weights. `chat_high` keeps 16 of the 18 drafts of its 7 passes,
`harbor_topk32` 2 of 9. The same holds for copies of earlier context
(verify passes of up to 8 greedy tokens, every other one with a wrong last
token) and, with the MXINT8 head, for [screened](#screened-head) verify rows
and greedy appends.

Through the server, the same requests with and without `--speculative mtp`
gave identical answers: four greedy chats of 256 tokens, two sampled ones
with a seed (temperature 0.8, top-p 0.95) and a tool call (only the random
call ID differed).

### Acceptance

`mistral5_mtp_bench` decodes four chat prompts (effort `high`, 256 tokens
each, greedy) without drafts and with them, checks that both give the same
tokens, and counts the accepted drafts per depth (conditional on the
earlier ones):

| Drafts per round | Depth 1 | Depth 2 | Depth 3 | Drafts kept per round |
| --- | ---: | ---: | ---: | ---: |
| 1 | 62 % (392/630) | | | 0.62 |
| 3 | 58 % (283/488) | 59 % (168/283) | 50 % (83/167) | 1.09 |
| up to 3, cut at 0.7 (default) | 59 % (306/519) | 58 % (138/238) | 57 % (58/102) | 0.97 of 1.83 drafted |

These are the default MXINT8 weights and the shortlist drafts of 0.4.0.
With 0.3.0, whose drafts were the argmax of the whole MXINT8 head, the rates
were 63 %; 61, 58 and 50 % (1.15 drafts kept per round); 60, 59 and 60 %
(0.98 of 1.79). The rates are up to three points lower now: the shortlist
can miss the head's best token, and the trunk's decode products round
differently since 0.4.0 (the two effects were not measured apart). With
three drafts per round, the
code prompt has the highest acceptance (74 % at depth 1), the German
explanation of a refrigerator the lowest (51 %). Speeds are in
[BENCHMARKS.md](BENCHMARKS.md#multi-token-prediction).

### Functional suites with drafting

Every suite of the text runs above but `cache-pressure` ran again with
`--speculative mtp`, on Gufo 0.43.0 with the code of 0.4.0, the same batches
and server options, with the checkpoint and with the GGUF. Every result and
failure was the same as without drafting, except `prefill-scheduling`,
which passes with drafting, as with 0.3.0: the short request's 24 tokens
(21 of them reasoning) took 10 rounds, with 14 of 21 drafts kept, so its
text arrived while the 8,861-token prompt was still in prefill.

The cache suites (`cache` with its ten parts, `cache-edits`, `cache-depth`,
`cache-concurrency`, `cache-stalls`, `cache-bridge`) pass with the MTP
module's rows in the cached state.

## Images

The image path (preprocessing, encoder, placement, cache identities) is
specified in [spec/vision.md](spec/vision.md); section 10 there has the
encoder's checks against the reference.

### Against the reference

`forward.py --image` runs the chat "Which shapes do you see in this image,
and what colour is each?" with the 224×224 test image of three shapes (64
image rows, a 102-token prompt) and 40 greedy tokens, with mistral-common's
preprocessing and the PyTorch encoder. `mistral5_forward_probe` places the
reference's image rows at the `[IMG]` tokens, or with `--image` the rows of
the GPU encoder from the same PNG file. With BF16 weights
(`--weights bf16`):

| Image rows | Distance to the reference's rows | Passes with the reference's token | Logits after the prompt | Logits over 41 passes, median |
| --- | --- | --- | --- | --- |
| reference | 0 | 41 of 41 | 3.9e-2 | 1.2e-2 |
| GPU encoder | 5.3e-2 | 41 of 41 | 8.6e-2 | 1.9e-2 |

Distances are relative (‖a − b‖ / ‖b‖). The encoder's 5.3e-2 is the size
of the reference's own BF16 error (spec/vision.md, 9 and 10). The prompt
runs as one prefill pass. With the default MXINT8 weights all 41 passes
again pick the reference's token, with medians of 2.2e-2 for both kinds of
rows (5.5e-2 and 9.1e-2 after the prompt). The code of 0.3.0 gave 4.9e-2
and 6.3e-2 after the prompt, medians 1.4e-2 and 1.8e-2. Both answers
start "[THINK]I need respond to image shapes colors. Should inspect: red
circle top left, blue square top right, green triangle bottom center."

Through `gufo prompt --image` at reasoning effort `low`, greedy, the answer
for the same image lists a red circle in the upper left, a blue square in
the upper right and a green upward-pointing triangle near the bottom
center; a 640×480 rendering of it (a 461-token prompt) gives the same three
shapes and places.

### Functional suites with images

The suites ran as the text suites, with `--mmproj "$M"` (the checkpoint
itself) and `--expected-input-modalities text,image`.

| Suite | Result | Reason |
| --- | --- | --- |
| `discovery`, `openai-count-tokens`, `messages-image-counts` | pass | |
| `messages-count-tokens` | pass alone; fails after an image request | Its first request must not reuse anything, but an image request leaves a checkpoint where its image starts: after `<s>`, the settings block and `[INST]`, 14 tokens every v15 prompt at the same effort starts with. Gufo's own image models give the text before the first image the identity of a text prompt too. |
| `image-inputs`, `image-count`, `tool-images` | fail; pass with room for the thought | Their answers are capped at 16 or 32 tokens with thinking off and their assertions expect no thought, unlike the text suites under `--thinking-off-reasons`. The thought is right ("Image solid red."). With the caps widened by the harness's own `answer_room`, `no_reasoning` in place of the no-thought assertions, and `image-count`'s context-limit case sized for this model's 30 tokens per 128-pixel image instead of Qwen's 64 (513 such images fit 32,768 tokens here, so the case expects 1,093), all three pass: every PNG, JPEG and WebP spelling, invalid uploads refused with 400, 17 images per request with full reuse on retry and in the continued conversation, the context limit refused before any encoding, and images in tool results. |
| `image-detail` | fail | Asserts Qwen's token counts (1,536 at `auto`, 160 at `low`). Here the 1536×1024 image takes 2,072 tokens at `auto` and 260 at `low` (prompts of 2,095 and 283 tokens), and the `low` request reuses only the text before the image, as the suite requires. |

## Reproduce

```sh
M=/models/NemoChonk-Nano-95B-A7B-Preview   # Mistral's checkpoint directory
# CPU reference (the needle's prefill takes about 2 minutes on 16 cores):
python3 tools/reference/forward.py "$M" --chat-file tools/reference/prompts/needle.txt \
  --effort low --generate 40 --save needle.safetensors
python3 tools/reference/forward.py "$M" --chat "Explain in two sentences why the sky is blue." \
  --effort high --generate 60 --save chat_high.safetensors

# In a Gufo build with this extension (--weights mxint8 is the default):
mistral5_forward_probe "$M" needle.safetensors --steps 16 --weights bf16
mistral5_forward_probe "$M" chat_high.safetensors --weights bf16
mistral5_forward_probe "$M" chat_high.safetensors --steps 1 --weights bf16 --dump trace.safetensors
python3 tools/reference/forward.py "$M" --check-blocks trace.safetensors
# The same with the decode kernels (the prompt appended in passes of up to 8 tokens):
mistral5_forward_probe "$M" chat_high.safetensors --steps 1 --weights bf16 --prompt decode \
  --dump trace_decode.safetensors
python3 tools/reference/forward.py "$M" --check-blocks trace_decode.safetensors
GUFO_MISTRAL5_MODEL="$M" ctest -R '^mistral5\.'

# MXINT8 against BF16 weights over texts (each file's first 2,048 tokens),
# then prefill passes of 16 tokens against the same BF16 run:
T="docs.md main.cpp test_runner.py gpl3.txt"
mistral5_weights_probe "$M" --weights bf16 --save bf16.bin $T
mistral5_weights_probe "$M" --weights mxint8 --compare bf16.bin $T
mistral5_weights_probe "$M" --weights bf16 --prefill 16 --compare bf16.bin $T
mistral5_weights_probe "$M" --weights mxint8 --prefill 16 --compare bf16.bin $T

# Images: the reference with an image file, then the probe with the
# reference's rows and with the GPU encoder's.
python3 tools/reference/forward.py "$M" --image shapes.png --generate 40 \
  --chat "Which shapes do you see in this image, and what colour is each?" \
  --save shapes.safetensors
mistral5_forward_probe "$M" shapes.safetensors --weights bf16
mistral5_forward_probe "$M" shapes.safetensors --weights bf16 --image shapes.png

# Multi-token prediction: the reference's drafts after every greedy token,
# then drafting speed and acceptance (both decodes must agree):
python3 tools/reference/forward.py "$M" --chat "Explain in two sentences why the sky is blue." \
  --effort high --generate 24 --mtp 3
mistral5_mtp_bench "$M" --drafts 3 --confidence 0.7   # also --drafts 1, --drafts 3

# Gufo's functional suites (from the Gufo checkout; a new output directory per run;
# --no-vision keeps the server text-only):
python3 tests/functional/run.py --output build/functional/mistral5 \
  --sampling-preset provider --thinking-off-reasons --record-baseline \
  --expected-input-modalities text --suite all -- \
  build/gufo serve llm --model "$M" --context 32768 --sessions 4 --no-vision
# With drafting:
python3 tests/functional/run.py --output build/functional/mistral5-mtp \
  --sampling-preset provider --thinking-off-reasons --record-baseline \
  --expected-input-modalities text --suite all -- \
  build/gufo serve llm --model "$M" --context 32768 --sessions 4 --no-vision --speculative mtp
# The image suites:
python3 tests/functional/run.py --output build/functional/mistral5-images \
  --sampling-preset provider --thinking-off-reasons --record-baseline \
  --expected-input-modalities text,image --suite image-inputs --suite image-count \
  --suite tool-images --suite image-detail -- \
  build/gufo serve llm --model "$M" --mmproj "$M" --context 32768 --sessions 4

# GGUF files: the trunk's first file, the MTP and vision files beside it.
G=/models/mistral-5-nano-q4kxl/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
GUFO_MISTRAL5_GGUF="$G" GUFO_MISTRAL5_MODEL="$M" ctest -R '^mistral5\.gguf$'
mistral5_weights_probe "$G" --compare bf16.bin $T
mistral5_weights_probe "$G" --prefill 16 --compare bf16.bin $T
llama_kl "$G" --compare bf16.bin --save llama.bin   # tools/llama_parity/README.md
mistral5_weights_probe "$G" --compare llama.bin $T
mistral5_mtp_bench "$G" --drafts 3
mistral5_vision_encoder_test fixture "$G"
```

`shapes.png` is `vision.py`'s generated image, saved with
`python3 -c "import sys; sys.path.insert(0, 'tools/reference'); import vision;
vision.generate('gen:shapes:224x224').save('shapes.png')"`.
