# Mistral 5 Nano quality

There is no capability score yet. This page records numerical checks of the
HIP runtime against the extension's CPU reference, the extension's tests and
Gufo's functional API suites, measured December 18, 2026, with Mistral's
checkpoint at revision `9cd610c3`: with the code of release 0.1.0 the
numerical checks with BF16 weights on Gufo 0.41.0 (`06aea4c2`); with the
code of release 0.2.0 the image checks and suites on 0.43.0 (`b4ffa663`);
with the code of release 0.3.0, which loads the BF16 matrices as MXINT8 by
default, the [MXINT8 checks](#mxint8-weights), the multi-token prediction
checks, the tests and the text suites on 0.43.0.

## The reference

No independent implementation of this model runs on this machine yet.
Mistral's reference is a vLLM fork that needs NVIDIA GPUs, and llama.cpp's
support is still in review (ggml-org/llama.cpp#35028, #35025). The reference is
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
| GDP | 8 | 8.7e-5 (1.8e-5 to 3.0e-4) | 0.15 % (0.03 to 0.59 %) |
| Attention + MoE | 8 | 5.3e-4 (8.5e-5 to 9.3e-4) | 1.8 % (0.8 to 2.3 %) |
| GDP + MoE | 20 | 7.9e-4 (3.9e-4 to 1.5e-3) | 1.9 % (1.0 to 4.1 %) |
| GDP + dense FFN | 4 | 7.7e-4 (7.0e-4 to 2.3e-3) | 2.2 % (0.6 to 7.0 %) |

With the code of 0.3.0 and `--bf16-weights`, the check gives the same
figures. These errors are of the size of BF16 rounding: both sides round the same
intermediate values to BF16, but they accumulate in different orders, so a
value near a rounding boundary can end one ulp apart and move later
roundings with it. The largest differences in ulps belong to values near
zero.

Two findings brought the runtime back to the level of its first kernels,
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
at most 2.0. The largest difference was 1.19 in both cases. This
end-to-end figure follows near ties more than the kernels' precision: an
expert that enters the top 10 with the other rounding moves every later
value. Over the day's changes to rounding points it ranged from 0.41 to 1.57
for `chat_high` and from 0.88 to 1.30 for `harbor_topk32`. The per-block
errors are the measure of precision.

The test then resets the session twice. It appends the prompt one token per
pass, and then the prompt again with the first greedy tokens as one pass;
both runs must equal the first bit for bit. A token's numbers do not depend
on the width of the pass that carries it: prefill passes of up to 2,048
tokens, decode passes of one token and verification passes of up to 8 run
the same products and attention in the same order. Last, the prompt runs in
four groups of blocks while a second session appends the reference's tokens
between two groups, as Gufo schedules a prompt beside decoding sessions;
both sessions must again match the first run bit for bit. The model loads
with its MTP module for this test; the MTP checks are described under
[multi-token prediction](#multi-token-prediction).

### Long prompt

The needle prompt
[tools/reference/prompts/needle.txt](../../../tools/reference/prompts/needle.txt)
(an inventory of 180 boxes and a question about box 3; 2,605 tokens at
reasoning effort `low`) runs as prefill passes of 2,048 and 557 tokens.
The probe then appends the reference's 16 next tokens one at a time. All 17
passes pick the reference's token; the logits differ by at most 0.77 after
the prompt and 0.32 at the last pass. Of the 24 passes of `chat_high`, the
probe's run picked the reference's token in 23; the other is a near tie
(within the test's margin of 1.0), which splits differently with each change
of rounding points.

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
token, which is why the copies make it 35 % faster
([BENCHMARKS.md](BENCHMARKS.md)). The routers, the embedding, the MXFP8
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
| Documentation (Markdown) | 97.80 % | 0.00161 | 0.0139 | 0.190 | 3.134 | 3.142 |
| `main.cpp` | 99.02 % | 0.00118 | 0.0151 | 0.090 | 2.470 | 2.476 |
| `test_runner.py` | 98.68 % | 0.00145 | 0.0154 | 0.112 | 3.338 | 3.336 |
| GPL 3 | 100.00 % | 0.00005 | 0.0003 | 0.049 | 1.023 | 1.023 |
| All 8,192 positions | 98.88 % | 0.00107 | 0.0131 | 0.190 | 2.267 | 2.270 |

### Against the reference

`forward.py --check-blocks` on a trace of the default weights (the same
`chat_high` prompt; the reference keeps its BF16 weights):

| Block | Blocks | Relative error, median (range) | > 1 ulp, median (range) |
| --- | ---: | --- | --- |
| GDP | 8 | 2.6e-3 (4.0e-4 to 5.4e-3) | 25 % (18 to 28 %) |
| Attention + MoE | 8 | 2.5e-3 (3.6e-4 to 4.6e-3) | 22 % (12 to 29 %) |
| GDP + MoE | 20 | 4.7e-3 (2.7e-3 to 7.6e-3) | 33 % (23 to 48 %) |
| GDP + dense FFN | 4 | 4.5e-3 (2.5e-3 to 5.8e-3) | 31 % (26 to 37 %) |

This is the rounding of the weights, 5 to 30 times the runtime's own error
with BF16 weights ([per block](#per-block)): a quarter to a third of a
block's outputs end more than one BF16 ulp from the reference's. Over whole
texts it changes little, as the table before shows.

`mistral5.forward_mxint8` replays the forward fixture with the default
weights under the same rules as `mistral5.forward`. The largest logit
difference to the reference is 0.68 for `chat_high` and 1.19 for
`harbor_topk32` (1.19 and 1.19 with BF16 weights): as above, this figure
follows near ties more than precision. Prefill, one-token and 8-token
passes, and the prompt in four groups of blocks beside a decoding session,
again agree bit for bit.

## Extension tests

The 15 `mistral5.*` ctests pass:

- `mistral5.config`, `mistral5.probe`: the checkpoint's `params.json` and
  the directory probe.
- `mistral5.pretokenizer`, `mistral5.tokenizer`, `mistral5.python_json`,
  `mistral5.chat_template`: Tekken and the v15 chat encoding against
  mistral-common 2.0.0rc1, on the fixtures of `tools/reference/*_golden.py`.
- `mistral5.quant`, `mistral5.checkpoint`: the E4M3, E2M1 and E8M0 codes,
  the load-time MXFP8 rounding (against digests of vLLM's rounding from
  `tools/reference/mxfp8_golden.py`), the MXINT8 rounding (scales, codes,
  edge cases), and the binding of every trunk and MTP tensor of the
  checkpoint.
- `mistral5.tool_calls`: the `mistral-v15` tool dialect.
- `mistral5.forward`, `mistral5.forward_mxint8`: above, with BF16 and with
  MXINT8 weights.
- `mistral5.products`: every product kernel against an FP64 evaluation of
  the same operands. Its outputs must be identical for every row count. The
  largest relative errors are 2.7e-8 to 2.4e-7 for BF16 weights, 4.1e-7 to
  7.2e-7 for MXFP8 and 2.4e-7 to 8.4e-7 for MXINT8; the routed experts'
  BF16 outputs are within 2.3e-3.
- `mistral5.vision_preprocess`, `mistral5.vision`, `mistral5.vision_prompt`:
  image preprocessing (bit-identical to mistral-common), the GPU vision
  encoder against the CPU reference, and the images of a chat prompt
  ([spec/vision.md](spec/vision.md), section 10).

## Functional API suites

Gufo's HTTP suites (`tests/functional/run.py` of Gufo 0.43.0) ran against
`gufo serve llm --model "$M" --context 32768 --sessions 4 --no-vision` with
`--sampling-preset provider --thinking-off-reasons`, with the code of 0.3.0
and its default MXINT8 weights. Every result and every failure message was
the same as with 0.2.0 and its BF16 weights. `cache-stalls` needs
`--context 65536`. `cache-bridge` and `cache-pressure` each ran on their own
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
separately), 35 pass. On Gufo 0.41.0, whose `logprobs` suite did not have
its JSON schema case yet, 36 passed; every other result and failure message
was the same. Of the seven suites outside `all`, `cache-stalls` and
`cache-bridge` pass.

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
| `prefill-scheduling` (outside `all`) | fail | The short request's first text must arrive while an 8,861-token prompt is still in prefill. The pass is split into four groups of blocks with a decode step between two groups (at most one group per 512 tokens), which brought the longest wait between two of its tokens from 1.77 s to 0.68 s. But the short answer comes after 21 reasoning tokens, and the long prompt finishes first. With passes of 256 tokens the suite passed, at a third of the prefill rate. |

## Multi-token prediction

With `--speculative mtp` the checkpoint's MTP module drafts tokens and one
trunk pass verifies them ([spec/model.md](spec/model.md), section 9.1).

### Against the reference

`forward.py --mtp 3` runs the module after every greedy token of a case and
stores its three drafts and the 16 best logits of each; `mistral5.forward`
drafts after the same tokens and compares the rows for as long as the
drafts agree, with the trunk's tolerances. The runtime drafts with the MXINT8
head (with BF16 weights, an MXINT8 copy of the BF16 head), the reference
with the BF16 head:

| Case | Weights | Rows compared | Drafts equal to the reference's | Largest logit difference |
| --- | --- | ---: | ---: | ---: |
| `chat_high` (24 steps) | MXINT8 | 72 | 72 | 1.39 |
| `chat_high` | BF16 | 72 | 72 | 0.89 |
| `harbor_topk32` (8 steps, top-k 32) | MXINT8 | 24 | 22 | 1.33 |
| `harbor_topk32` | BF16 | 22 | 20 | 1.58 |

The differing drafts are near ties of the reference (within 1.0 of its
best). `harbor_topk32` lowers the MTP's top-k to 32 as the trunk's, which
the module was not trained for; its drafts are mostly rejected.

The test then decodes each case speculatively, teacher-forced: it drafts
with the runner's cut (section 9.1 of the spec), verifies the anchor and the
drafts in one pass and keeps the drafts that are the reference's next
tokens. Every kept row's logits, and the frontier's after the rollback of
the rest, must equal the one-token passes bit for bit; they do, with both
kinds of weights. `chat_high` keeps all 17 drafts of its 6 passes,
`harbor_topk32` 2 of 9.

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
| 1 | 63 % (394/627) | | | 0.63 |
| 3 | 61 % (292/476) | 58 % (170/291) | 50 % (84/169) | 1.15 |
| up to 3, cut at 0.7 (default) | 60 % (311/515) | 59 % (139/235) | 60 % (56/94) | 0.98 of 1.79 drafted |

These are the default MXINT8 weights. With 0.2.0 (BF16 weights, drafts
from an MXFP8 copy of the head) the rates were within two points of these
(64 %; 63, 56 and 49 %; 62, 58 and 58 %). With
three drafts per round, the code prompt has the highest acceptance (67 % at
depth 1), the German grammar question the lowest (57 %). Speeds are in
[BENCHMARKS.md](BENCHMARKS.md#multi-token-prediction).

### Functional suites with drafting

Every suite of the text runs above but `cache-pressure` ran again with
`--speculative mtp`, on Gufo 0.43.0 with the code of 0.3.0, the same batches
and server options.
Every result and failure was the same as without drafting, except
`prefill-scheduling`, which passes with drafting: the short request's 24
tokens (21 of them reasoning) took 11 rounds, with 13 of 21 drafts kept, so
its text arrived while the 8,861-token prompt was still in prefill. Without
drafting it fails (above). The pass depends on how many drafts the model
accepts; it passed the same way with 0.2.0.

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
the GPU encoder from the same PNG file:

| Image rows | Distance to the reference's rows | Passes with the reference's token | Logits after the prompt | Logits over 41 passes, median |
| --- | --- | --- | --- | --- |
| reference | 0 | 41 of 41 | 4.9e-2 | 1.4e-2 |
| GPU encoder | 5.3e-2 | 41 of 41 | 6.3e-2 | 1.8e-2 |

Distances are relative (‖a − b‖ / ‖b‖). The encoder's 5.3e-2 is the size
of the reference's own BF16 error (spec/vision.md, 9 and 10). Both answers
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
  --effort high --generate 24 --save chat_high.safetensors

# In a Gufo build with this extension (--weights mxint8 is the default):
mistral5_forward_probe "$M" needle.safetensors --steps 16 --weights bf16
mistral5_forward_probe "$M" chat_high.safetensors --steps 1 --weights bf16 --dump trace.safetensors
python3 tools/reference/forward.py "$M" --check-blocks trace.safetensors
GUFO_MISTRAL5_MODEL="$M" ctest -R '^mistral5\.'

# MXINT8 against BF16 weights over texts (each file's first 2,048 tokens):
mistral5_weights_probe "$M" --weights bf16 --save bf16.bin docs.md main.cpp test_runner.py gpl3.txt
mistral5_weights_probe "$M" --weights mxint8 --compare bf16.bin docs.md main.cpp test_runner.py gpl3.txt

# Images: the reference with an image file, then the probe with the
# reference's rows and with the GPU encoder's.
python3 tools/reference/forward.py "$M" --image shapes.png --generate 40 \
  --chat "Which shapes do you see in this image, and what colour is each?" \
  --save shapes.safetensors
mistral5_forward_probe "$M" shapes.safetensors
mistral5_forward_probe "$M" shapes.safetensors --image shapes.png

# Multi-token prediction: the reference's drafts after every greedy token,
# then drafting speed and acceptance (both decodes must agree):
python3 tools/reference/forward.py "$M" --chat "Explain in two sentences why the sky is blue." \
  --effort high --generate 24 --mtp 3
mistral5_mtp_bench "$M" --drafts 3 --confidence 0.7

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
```

`shapes.png` is `vision.py`'s generated image, saved with
`python3 -c "import sys; sys.path.insert(0, 'tools/reference'); import vision;
vision.generate('gen:shapes:224x224').save('shapes.png')"`.
