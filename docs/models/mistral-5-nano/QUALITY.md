# Mistral 5 Nano quality

There is no capability score yet. This page records numerical checks of the
HIP runtime against the extension's CPU reference, the extension's tests and
Gufo's functional API suites, measured December 18, 2026, with Mistral's
checkpoint at revision `9cd610c3`: with the code of release 0.1.0 the
numerical checks on Gufo 0.41.0 (`06aea4c2`), the tests on 0.41.0 and
0.43.0, the text suites on 0.43.0 (`b4ffa663`); with the code of release
0.2.0 the image and multi-token prediction checks and suites
on 0.43.0 and the tests on both.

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

These errors are of the size of BF16 rounding: both sides round the same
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
`tests/fixtures/forward_golden.json`:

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

## Extension tests

The 14 `mistral5.*` ctests pass:

- `mistral5.config`, `mistral5.probe`: the checkpoint's `params.json` and
  the directory probe.
- `mistral5.pretokenizer`, `mistral5.tokenizer`, `mistral5.python_json`,
  `mistral5.chat_template`: Tekken and the v15 chat encoding against
  mistral-common 2.0.0rc1, on the fixtures of `tools/reference/*_golden.py`.
- `mistral5.quant`, `mistral5.checkpoint`: the E4M3, E2M1 and E8M0 codes and
  the load-time MXFP8 rounding (against digests of vLLM's rounding from
  `tools/reference/mxfp8_golden.py`), and the binding of every trunk and MTP
  tensor of the checkpoint.
- `mistral5.tool_calls`: the `mistral-v15` tool dialect.
- `mistral5.forward`: above.
- `mistral5.products`: every product kernel against an FP64 evaluation of
  the same operands. Its outputs must be identical for every row count. The
  largest relative errors are 2.7e-8 to 2.4e-7 for BF16 weights and 4.1e-7
  to 7.2e-7 for MXFP8; the routed experts' BF16 outputs are within
  2.8e-3.
- `mistral5.vision_preprocess`, `mistral5.vision`, `mistral5.vision_prompt`:
  image preprocessing (bit-identical to mistral-common), the GPU vision
  encoder against the CPU reference, and the images of a chat prompt
  ([spec/vision.md](spec/vision.md), section 10).

## Functional API suites

Gufo's HTTP suites (`tests/functional/run.py` of Gufo 0.43.0) ran against
`gufo serve llm --model "$M" --context 32768 --sessions 4` with
`--sampling-preset provider --thinking-off-reasons`. `cache-stalls` needs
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
drafts agree, with the trunk's tolerances. The runtime drafts with an MXFP8
copy of the head, the reference with the BF16 head:

| Case | Rows compared | Drafts equal to the reference's | Largest logit difference |
| --- | ---: | ---: | ---: |
| `chat_high` (24 steps) | 70 | 69 | 0.97 |
| `harbor_topk32` (8 steps, top-k 32) | 22 | 20 | 1.60 |

The differing drafts are near ties of the reference (within 1.0 of its
best). With the BF16 head, `chat_high` matched in all 72 rows (largest
difference 0.88). `harbor_topk32` lowers the MTP's top-k to 32 as the
trunk's, which the module was not trained for; its drafts are mostly
rejected.

The test then decodes each case speculatively, teacher-forced: it drafts
with the runner's cut (section 9.1 of the spec), verifies the anchor and the
drafts in one pass and keeps the drafts that are the reference's next
tokens. Every kept row's logits, and the frontier's after the rollback of
the rest, must equal the one-token passes bit for bit; they do. `chat_high`
keeps all 17 drafts of its 6 passes, `harbor_topk32` 2 of 9.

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
| 1 | 64 % (402/620) | | | 0.65 |
| 3 | 63 % (298/475) | 56 % (167/296) | 49 % (82/167) | 1.15 |
| up to 3, cut at 0.7 (default) | 62 % (318/509) | 58 % (138/238) | 58 % (57/99) | 1.01 of 1.79 drafted |

With three drafts per round, the code prompt has the highest acceptance
(74 % at depth 1), the German explanation the lowest (57 %). Speeds are in
[BENCHMARKS.md](BENCHMARKS.md#multi-token-prediction).

### Functional suites with drafting

Every suite of the text runs above ran again with `--speculative mtp`, on
Gufo 0.43.0 with the code of 0.2.0, the same batches and server options.
Every result and failure was the same as without drafting, except:

- `discovery`, `openai-count-tokens` and `messages-image-counts` fail with
  `--expected-input-modalities text`, because 0.2.0 loads the vision
  encoder by default and the server advertises image input. With
  `text,image` all three pass with drafting.
- `prefill-scheduling` passes with drafting. The short request's 24 tokens
  (21 of them reasoning) took 10 rounds, with 14 of 20 drafts kept, so its
  text arrived while the 8,861-token prompt was still in prefill. Without
  drafting it fails (above). The pass depends on how many drafts the model
  accepts.

The cache suites (`cache` with its ten parts, `cache-edits`, `cache-depth`,
`cache-concurrency`, `cache-stalls`, `cache-bridge`) pass with the MTP
module's rows in the cached state. The 14 ctests pass on 0.43.0; on 0.41.0
the extension builds and serves the same text with and without drafting.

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

# In a Gufo build with this extension:
mistral5_forward_probe "$M" needle.safetensors --steps 16
mistral5_forward_probe "$M" chat_high.safetensors --steps 1 --dump trace.safetensors
python3 tools/reference/forward.py "$M" --check-blocks trace.safetensors
GUFO_MISTRAL5_MODEL="$M" ctest -R '^mistral5\.'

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
# With drafting (the encoder loaded):
python3 tests/functional/run.py --output build/functional/mistral5-mtp \
  --sampling-preset provider --thinking-off-reasons --record-baseline \
  --expected-input-modalities text,image --suite all -- \
  build/gufo serve llm --model "$M" --context 32768 --sessions 4 --speculative mtp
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
