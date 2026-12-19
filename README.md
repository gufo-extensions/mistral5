# Mistral 5 Nano for Gufo

A Gufo source extension for Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
95.2B parameters, 6.7B active per token) on AMD Strix Halo (`gfx1151`).

> **Status:** 0.3.0 builds against Gufo 0.43.0 (extension
> API 0.3). The model runs through `gufo serve llm`: chat with reasoning,
> images, tool calls, structured output, drafting with the model's own
> multi-token prediction module, and Gufo's prompt cache. Not yet: decoding
> several sessions in one pass, GGUF files. See
> [quality](docs/models/mistral-5-nano/QUALITY.md),
> [benchmarks](docs/models/mistral-5-nano/BENCHMARKS.md) and the known limits
> below.

| | |
| --- | --- |
| Extension | `mistral5` |
| Provider | `mistral5-nano` (`text_generation`, text and image input) |
| Model ID | `mistral-5-nano` |
| Weights | Mistral's checkpoint as published: `params.json`, `tekken.json`, `consolidated-*.safetensors` (MXFP4 routed experts, FP8-grid BF16 projections with block scales, BF16 matrices loaded as MXINT8 by default) |

GGUF files are not supported yet: the llama.cpp conversion of this model is
still changing. Support follows once its format is settled.

## Use

```sh
gufo extension install /path/to/mistral5   # a clone; by name once Gufo's registry lists it
gufo model install mistral-5-nano          # the tested checkpoint, 63.3 GB
gufo serve llm --model mistral-5-nano --context 32768
```

Gufo can also build the extension in: see [Build and test](#build-and-test).
`gufo model install` fetches Mistral's checkpoint at the tested revision
(`models.lock.json`); `--model` also takes a checkpoint directory. The server
names the model `mistral-5-nano` (unless `--served-model-name` sets another
name). The context defaults to 131,072 tokens. With four
sessions of 32,768 tokens, the server holds about 57 GiB of GPU memory for
the text model; the vision encoder adds 3.9 GiB (`--no-vision` leaves it
out).

On Strix Halo, a release build decodes 30.9 tokens per second (27.4 behind
131,072 cached tokens) and reads a 2,048-token prompt at 1,642 tokens per
second (994 behind 131,072 cached tokens). Behind a conversation of 31,522
cached tokens, a new message of 2,048 tokens gets its first token after
1.5 s (0.49 s for 512 tokens), and the answer decodes at 30.3 tokens per
second. Loading from cold files takes 36 seconds. With
[multi-token prediction](#multi-token-prediction) (`--speculative mtp`),
greedy chat decodes at 37 to 44 tokens per second. Several users share the
decode rate: the runner decodes them in turn.
Details are in
[BENCHMARKS.md](docs/models/mistral-5-nano/BENCHMARKS.md); numerical checks
against the reference and Gufo's functional suites are in
[QUALITY.md](docs/models/mistral-5-nano/QUALITY.md).

## Weights

```sh
gufo serve llm --model mistral-5-nano --bf16-weights
```

Besides the MXFP4 experts and the projections with FP8 block scales, the
checkpoint stores BF16 matrices: the GDP projections, the routed experts'
latent projections, the indexer's key projection and the output head
(5.4 GiB). Decoding reads all of them for every token. By
default the extension loads them as MXINT8 copies (2.8 GiB): 8-bit integers
with a power-of-two scale per 32 weights, rounded to nearest. Decoding is
then 35 % faster and the server holds 2.6 GiB less. Against the BF16
weights, the most likely next token agrees at 98.9 % of the positions of
four texts of 2,048 tokens, the mean KL divergence of the next-token
distributions is 0.001, and the perplexity of the texts rises from 2.267 to
2.270 (QUALITY.md, [MXINT8 weights](docs/models/mistral-5-nano/QUALITY.md#mxint8-weights)).
`--bf16-weights` keeps the BF16 matrices as stored, with the reference's
arithmetic.

## Images

Requests may carry images (Chat Completions, Responses, Messages; PNG, JPEG
and WebP as Gufo decodes them). The vision encoder is part of Mistral's
checkpoint and loads with the model; `--no-vision` leaves it out, and
requests with images are then refused. `--mmproj` is not needed; it is
accepted only when it names the model itself.

- Size: as mistral-common prepares images, an image is scaled down to fit
  1540×1540 pixels and covered by cells of 28×28 pixels. Each cell is one
  token, each row of cells ends with a break token: a 1540×1540 image takes
  3,080 prompt tokens, a 1024×768 image 1,064. `detail: low` fits the image
  into 512 pixels instead (at most 19×19 cells), a Gufo extension of the
  format.
- Encoding time on Strix Halo: 0.16 s for 448×448, 0.88 s for 1024×768,
  3.4 s for 1540×1540. An image is encoded when prefill reaches it; other
  sessions decode in between, about every 250 ms.
- Transparent PNGs are composited onto white, as mistral-common does. Unlike
  mistral-common (and vLLM), the EXIF orientation is applied, so a rotated
  photo is seen as a viewer shows it.
- The prompt cache keys images by their pixels and position, so a
  conversation with images continues from the cache like a text one.

The image path follows
[spec/vision.md](docs/models/mistral-5-nano/spec/vision.md); its checks
against the reference are in
[QUALITY.md](docs/models/mistral-5-nano/QUALITY.md#images).

## Multi-token prediction

```sh
gufo serve llm --model mistral-5-nano --speculative mtp [--mtp-drafts 3]
```

The checkpoint carries a multi-token prediction (MTP) module, one block
trained to predict three tokens ahead. With `--speculative mtp` it drafts up
to `--mtp-drafts` tokens (1 to 7, default 3) after each sampled token, and
one decode pass of the model checks them all. Drafts are kept while the
request's sampler, drawing from the model's own logits at each position,
picks them; the first draw that differs becomes the next token. The answers
are those of decoding without drafts, for greedy and sampled requests alike
(the random draws are the same, so a seed gives the same text).

- A round stops early once the product of the drafts' probabilities under
  the MTP module falls below 0.7, so unpredictable text costs few drafts.
- The drafts read the same MXINT8 output head as the checks. With
  `--bf16-weights` they read an MXINT8 copy of it (0.8 GB per draft step
  instead of 1.6 GB); the checks use the BF16 head.
- Speed on Strix Halo (release build, one session, HTTP): greedy chats of
  256 tokens decode at 37.2 to 44.4 tokens per second instead of 31.5 to 31.9,
  sampled ones (temperature 0.8) at 33.8 and 43.5, a short tool call at
  48.2; with `--mtp-drafts 1`, 38.1 to 39.9
  ([BENCHMARKS.md](docs/models/mistral-5-nano/BENCHMARKS.md#multi-token-prediction)).
  In greedy chat the model accepts about 60 % of the first drafts and 1.0
  drafts per round in total; code is drafted best.
- The first token waits for the first round's check: the time to the first
  token grows by about 60 ms.
- Memory: the module and its scratch take 1.8 GiB more (with
  `--bf16-weights` also the head's MXINT8 copy, 2.6 GiB in all), and each
  session about 0.1 GiB (at 32,768 tokens).

Its checks against the reference and the acceptance per draft depth are in
[QUALITY.md](docs/models/mistral-5-nano/QUALITY.md#multi-token-prediction).

## Model

72 sublayers in the hybrid pattern of `params.json`:

- 32 GDP mixers (gated DeltaProduct linear attention, 3 Householder steps per token);
- 8 attention mixers (16 query heads, 1 KV head of 256, no positional encoding,
  DSA indexer selecting 2048 keys);
- 28 MoE blocks (512 experts, 10 per token, plus a shared expert; experts work
  in a 768-wide latent space), each stored with the mixer before it;
- 4 dense squared-ReLU FFNs;
- three residual streams mixed by learned read and write weights;
- a multi-token prediction head (depth 3) and a Pixtral-style vision encoder.

The specs this extension follows are in
[docs/models/mistral-5-nano/spec](docs/models/mistral-5-nano/spec): model,
GDP, attention and tokenizer, each from Mistral's vLLM fork and
mistral-common.

## Runtime

- Weights: the routed experts stay MXFP4 as published. The projections with
  FP8 block scales are rounded to e4m3 at load, as vLLM does, and kept as
  MXFP8. The other matrices of the products (GDP projections, latent
  projections, the indexer's key projection, the head) become MXINT8, or
  stay BF16 with `--bf16-weights`. The routers and the embedding stay BF16.
  MXFP8 and MXINT8 values widen exactly to BF16 in the kernels.
- Matrix products: one family of WMMA kernels for every pass width. Up to 16
  rows (and up to 8 tokens' routed experts), a decode kernel reads each
  weight row once per pass. Above that, a prefill kernel works in blocks of
  128 rows, with the routed experts' rows grouped by expert in chunks of
  64. Both accumulate in segments of 256 columns, added in order in FP32.
- Attention: the DSA indexer selects up to 2,048 keys per token. Attention
  runs on the matrix cores per token and chunk of 128 keys over an FP8 K/V
  cache; the chunks are combined in order.
- GDP: the gated DeltaProduct recurrence in FP32, token by token, with its
  inputs and gated norm computed for the whole pass.
- Passes: prompts run in passes of up to 2,048 tokens. A token's numbers do
  not depend on the width of the pass that carries it. While other sessions
  decode, Gufo splits a pass into up to four groups of blocks (one per 512
  tokens) and lets them decode a token between two groups.
- Prompt cache: each slot keeps the attention K/V rows, the indexer keys and
  the GDP states (with drafting also the MTP module's rows and the last
  token's hidden state), so Gufo can continue and restore conversations.
- Drafting: the MTP module's attention keeps its own K/V and indexer rows,
  written by every pass of the model from its final hidden states. A
  verification pass keeps the GDP states after each of its tokens, so
  rejected drafts roll back without recomputation.

## Known limits

- Reasoning cannot be turned off: v15 has no "off", so with thinking off the
  model still writes a short thought at effort `low`. Clients that cap the
  output at a few tokens get no text. Most of Gufo's functional suites that
  fail do so for this reason (QUALITY.md lists every result).
- Several users share one decode rate: the runner decodes them one step each,
  in turn, about 31 tokens per second in total (more with drafting, which
  each session does in its own turn).
- Beside decoding sessions, a prompt's 2,048-token pass runs in up to four
  groups of blocks, so the others wait up to about 0.7 s between tokens.
- Tool arguments are JSON. Gufo's grammar admits their members only in the
  schema's order, so an optional member the model writes out of that order
  is lost.
- An image's encoding gives other sessions a turn only between its 30
  layers: beside a 1540×1540 image they wait up to about 0.25 s between
  tokens.
- WebP images lose their transparency (Gufo's decoder drops it), and JPEG
  pixels can differ slightly from Pillow's decoder.
- Drafting is opt-in (`--speculative mtp`) and pays off less for text the
  module predicts badly; see the acceptance in QUALITY.md. With drafting,
  the first token comes about 60 ms later: it is sent with the first
  round's checked drafts.
- Not yet supported: GGUF files.
- The checkpoint is Mistral's preview release.

## Build and test

Build it with Gufo like any source extension:

```sh
cmake --preset gpu-test -B build/mistral5 -DGUFO_EXTENSION_DIRS=/absolute/path/to/mistral5
cmake --build build/mistral5 --target gufo mistral5_config_test mistral5_probe_test \
  mistral5_tekken_test mistral5_chat_template_test mistral5_checkpoint_test \
  mistral5_tool_calls_test mistral5_forward_test mistral5_products_test \
  mistral5_vision_test mistral5_vision_encoder_test
GUFO_MISTRAL5_MODEL=/models/mistral-5-nano ctest --test-dir build/mistral5 -R '^mistral5\.'
```

All 15 tests pass. Tests labeled `external-model` skip (exit 77) without `GUFO_MISTRAL5_MODEL`.
The fixtures in `tests/fixtures/` are written by the scripts in
`tools/reference/`: the tokenizer and chat fixtures with mistral-common
2.0.0rc1 (and `opencv-python-headless` for images), the MXFP8 digests and
the forward fixture with PyTorch from the checkpoint.
`tools/reference/forward.py` is the CPU reference for the whole model
([QUALITY.md](docs/models/mistral-5-nano/QUALITY.md) shows how to compare
with it). `tools/reference/vision.py` is the CPU reference for image input:
preprocessing, vision encoder and projector, as
[spec/vision.md](docs/models/mistral-5-nano/spec/vision.md) describes them.
Its fixture `vision_golden.json` drives `mistral5.vision_preprocess` (the
C++ preprocessing, bit-identical) and `mistral5.vision` (the GPU encoder,
within the reference's BF16 error); `mistral5.vision_prompt` checks the
images of a chat prompt (placeholders, cache identities, realignment);
`mistral5_vision_encoder_test probe` times the encoder on generated images
or files. `mistral5.forward` also checks the MTP module's drafts against
`forward.py --mtp` and that speculative decoding equals one-token decoding
bit for bit; `mistral5_mtp_bench MODEL [--drafts N] [--confidence C]`
(built on request) measures drafting speed and acceptance.
`mistral5.forward` runs with the BF16 matrices, `mistral5.forward_mxint8`
with their MXINT8 copies; `mistral5_weights_probe MODEL --weights
mxint8|bf16 (--save FILE | --compare FILE) TEXT...` (built on request)
compares the two over texts.

## Tokenizer and chat format

`tekken.cpp` is Mistral's Tekken tokenizer and `chat_template.cpp` the v15
instruct encoding (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`
with the reasoning effort, `[INST]`, `[THINK]`, `[TOOL_CALLS]`/`[ARGS]`,
`[TOOL_RESULTS]`, image placeholders). Requests mistral-common rejects are
rejected. Reasoning effort maps to v15's `low`, `high` and `max`; with
reasoning disabled the model still reasons, at `low`, because v15 has no
"off". Tool calls use the dialect `mistral-v15`. Where Gufo's request model
or its tool grammars differ from the reference (tool schema numbers,
`response_format`, the spelling of `[TOOL_CALLS]` in published text), see
[the tokenizer spec, section 8](docs/models/mistral-5-nano/spec/tokenizer.md#8-this-extensions-implementation).

## Supported Gufo revisions

| Extension | Gufo | Extension API |
| --- | --- | --- |
| 0.3.0 | `b4ffa663` (0.43.0) | 0.3.111 |
| 0.2.0 | `b4ffa663` (0.43.0) | 0.3.111 |
| 0.1.0 | `b4ffa663` (0.43.0) | 0.3.111 |

## Release history

- 0.3.0 (2026-12-19): the checkpoint's BF16 matrices load as MXINT8 copies by
  default (`--bf16-weights` keeps them): decoding 35 % faster, 2.6 GiB
  less memory. The MTP drafts read the trunk's head. Faster prefill (2,048
  new tokens behind 31,522 cached ones: 1.49 instead of 2.39 s): attention
  over more queries at once, the dense products' tiles grouped
  for the cache, a pipelined routed-expert product, the GDP convolution and
  the recurrence's inputs over many tokens in parallel, the indexer's scores
  in query tiles and its top-k selection from registers.
- 0.2.0 (2026-12-18): image input with Mistral's vision encoder on
  the GPU, loaded by default (`--no-vision` leaves it out). Drafting with
  the model's multi-token prediction module (`--speculative mtp`,
  `--mtp-drafts`).
- 0.1.0 (2026-12-18): first release. Text generation with reasoning, tool
  calls, structured output and the prompt cache on Mistral's checkpoint.

## License

The extension is MIT licensed (`LICENSE`); code adapted from other projects
is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model
weights are under the Mistral 5 Ecosystem Open-Weight License, which ships
with the checkpoint.

This is an independent community project, not affiliated with or endorsed by
Mistral AI or AMD. Model, product and company names belong to their owners
and only identify the model and hardware the extension supports.
