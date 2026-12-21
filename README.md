# Mistral 5 Nano for Gufo

A Gufo source extension for Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
95.2B parameters, 6.7B active per token) on AMD Strix Halo (`gfx1151`).

> **Status: deprecated.** 0.4.0 is the last release. Gufo 0.44.0 supports
> the model itself (gufo-org/gufo#2176), with images, and decodes several
> sessions in one pass: use Gufo's built-in support with Unsloth's GGUF
> files. Gufo 0.44.0 and later refuse to install 0.4.0 (see [Use](#use));
> 0.3.0 still installs there and runs Mistral's checkpoint.
>
> 0.4.0 builds against Gufo 0.43.0 and 0.41.0 (extension API 0.3). The
> model runs through `gufo serve llm`: chat with reasoning, images, tool
> calls, structured output, drafting with the model's own multi-token
> prediction module, and Gufo's prompt cache, from Mistral's checkpoint or
> Unsloth's GGUF files. Not supported: decoding several sessions in one
> pass. See [quality](docs/models/mistral-5-nano/QUALITY.md),
> [benchmarks](docs/models/mistral-5-nano/BENCHMARKS.md) and the known
> limits below.

| | |
| --- | --- |
| Extension | `mistral5` |
| Provider | `mistral5-nano` (`text_generation`, text and image input) |
| Model IDs | `mistral-5-nano` (Mistral's checkpoint), `mistral-5-nano-q4kxl` (Unsloth's GGUF files) |
| Weights | Mistral's checkpoint as published: `params.json`, `tekken.json`, `consolidated-*.safetensors` (MXFP4 routed experts, BF16 projections with MXFP8 block scales, BF16 matrices loaded as MXINT8 by default); or llama.cpp's conversion as Unsloth publishes it, see [GGUF files](#gguf-files) |

## Use

```sh
gufo extension install https://github.com/gufo-extensions/mistral5@v0.4.0
gufo model install mistral-5-nano          # the tested checkpoint, 63.3 GB
gufo serve llm --model mistral-5-nano --context 32768
```

Gufo can also build the extension in: see [Build and test](#build-and-test).

Gufo has its own support for this model since 0.44.0
(gufo-org/gufo#2176): it reads Unsloth's GGUF files, images included
(gufo-org/gufo#2242), but not Mistral's checkpoint. It claims the artifact
key `gguf:nemochonk`,
which this extension declares too, so Gufo 0.44.0 and later refuse to
install 0.4.0 (`provider mistral5-nano shares an artifact key with provider
nemochonk-nano of nemochonk_nano`). There, 0.3.0 (`…/mistral5@v0.3.0`) is
the version that installs: it runs the checkpoint, with images, and leaves
the GGUF files to the built-in support. Gufo 0.41.0 to 0.43.0 have no
built-in support for the model.
`gufo model install` fetches Mistral's checkpoint at the tested revision
(`models.lock.json`); `--model` also takes a checkpoint directory. The server
names the model `mistral-5-nano` (unless `--served-model-name` sets another
name). The context defaults to 131,072 tokens. With four
sessions of 32,768 tokens, the server holds about 55.5 GiB of GPU memory
for the text model when it starts; the vision encoder adds 3.9 GiB
(`--no-vision` leaves it out).

On Strix Halo in the `performance` device profile, a release build decodes
42.4 tokens per second from the checkpoint and 41.9 from the GGUF (39.2 and
38.8 behind 131,072 cached tokens). It reads a 2,048-token prompt at 2,198
and 2,208 tokens per second (1,694 and 1,701 behind 131,072 cached tokens).
Behind a conversation of 31,522 cached tokens, a new message of 2,048 tokens
is read in 1.0 s (0.36 s for 512 tokens), and the answer decodes at 41.4
tokens per second. Loading from cold files takes 27 seconds (checkpoint) or
18 (GGUF). With [multi-token prediction](#multi-token-prediction)
(`--speculative mtp`), greedy chat decodes at 61 to 75 tokens per second.
In the `balanced` profile prefill is 10 to 14 % slower and decoding at most
0.5 %. Several users share the decode rate: the runner decodes them in turn.
On the same GGUF, Gufo 0.44.0's built-in support (gufo-org/gufo#2176)
decodes at 38.5 tokens per second (62 to 72 with drafts), prefills 4 to
15 % faster, decodes several users in one pass (124 tokens per second for
four) and reads images too; llama.cpp b13524 decodes it at 33.8 tokens per
second and prefills at 583.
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
then 59 % faster and the server holds 2.1 GiB less. Against the BF16
weights, the most likely next token agrees at 99.0 % of the positions of
four texts of 2,048 tokens, the mean KL divergence of the next-token
distributions is 0.001, and the perplexity of the texts rises from 2.267 to
2.270 (QUALITY.md, [MXINT8 weights](docs/models/mistral-5-nano/QUALITY.md#mxint8-weights)).
`--bf16-weights` keeps the BF16 matrices as stored, with the reference's
arithmetic.

## GGUF files

```sh
gufo model install mistral-5-nano-q4kxl    # Unsloth's UD-Q4_K_XL, MTP and vision files, 60.3 GB
gufo serve llm --model mistral-5-nano-q4kxl --context 32768
```

The extension also runs llama.cpp's conversion of the model, as Unsloth
publishes it (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`): the trunk
(UD-Q4_K_XL: routed experts MXFP4 as in the checkpoint, the other matrices
Q8_0), the MTP module (`mtp-*-Q8_0.gguf`) and the vision encoder
(`mmproj-BF16.gguf`). `gufo model install mistral-5-nano-q4kxl` fetches the
three at the tested revision. `--model` also takes the trunk's first file;
the MTP and vision files are found beside it (or one directory up), or named
with `--mmproj`. As with the checkpoint, the vision encoder loads unless
`--no-vision`, and the MTP module with `--speculative mtp`.

The loader maps the GGUF tensors to the checkpoint's
([spec/gguf.md](docs/models/mistral-5-nano/spec/gguf.md)); the kernels read
Q8_0 as stored; prefill passes multiply them with F16 operands, as Gufo's
built-in support does. Against the checkpoint's BF16 weights, the most
likely next token agrees at 98.5 % of the positions of the four texts
(MXINT8 default: 99.0 %), the mean KL divergence is 0.0022 (0.0010), and the
perplexity is 2.269 (2.270); llama.cpp b13524 gives the same figures with
these files, and prefill passes are as close as decode passes (QUALITY.md,
[GGUF files](docs/models/mistral-5-nano/QUALITY.md#gguf-files)).
llama.cpp's converter quantizes the projections from their BF16 master
weights and drops their MXFP8 rounding, which the checkpoint path applies, so
the GGUF stays further from the model as trained than the checkpoint does.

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
- Speed on Strix Halo (release build, one session, HTTP, `performance`
  profile, checkpoint): greedy chats of 256 tokens decode at 60.6 to 75.6
  tokens per second instead of 43.2 to 43.6, sampled ones (temperature 0.8)
  at 59.4 and 61.1 instead of 40.0, a short tool call at 80.1; the GGUF
  reaches about the same
  ([BENCHMARKS.md](docs/models/mistral-5-nano/BENCHMARKS.md#multi-token-prediction)).
  In greedy chat the model keeps about half of the drafts; code is drafted
  best.
- The first token waits for the first round's check: the time to the first
  token grows by about 11 ms.
- Memory: the module and its scratch take 2.0 GiB more (with
  `--bf16-weights` also the head's MXINT8 copy, 0.8 GiB), and each session
  about 0.1 GiB (at 32,768 tokens).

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
  MXFP8 and MXINT8 values widen exactly to BF16 in the kernels. GGUF files
  keep their Q8_0 matrices as stored.
- Decode and verification passes (up to 8 tokens): GEMVs on the vector
  units read each weight row once per pass and sum in FP32. The down
  projections after a squared ReLU (dense FFN, shared expert, routed
  experts) skip the weights whose input is zero in every row of the pass.
  Greedy requests (no penalties, grammar or log probabilities) screen the
  MXINT8 or Q8_0 output head: a 4-bit copy with an error bound per row
  rules out the rows that cannot hold the largest logit, and the others are
  computed exactly, so the token is the whole head's.
- Prefill passes (every pass of a prompt, however few its tokens):
  matrix-core (WMMA) kernels on BF16 operands, in segments of 256 columns added in order in FP32 (gfx11's WMMA
  truncates in long chains). The routed experts' rows are grouped by expert;
  MXFP4 experts run with F16 weights that carry their block scales, bit for
  bit as with BF16 weights. The GGUF's Q8_0 matrices run on F16 operands.
  The output head of a pass's last token runs as in decode passes. Several
  kernels follow the design of Gufo's native support
  (THIRD_PARTY_NOTICES.md).
- Indexer: it scores every earlier key, in decode passes in FP32 FMA
  chains, in prefill passes on the matrix cores (FP16 operands, exact for
  the FP8 codes). The top 2,048 come from two reads of the scores: a
  histogram of their top bits, then the keys of the bin at the cut in LDS.
  Ties go to the later position.
- Attention over the selected keys, from an FP8 K/V cache, on the matrix
  cores in chunks of 128 keys. Decode passes combine the chunks' partial
  sums in order; prefill passes run one block per token with an online
  softmax, in FP16.
- GDP: the gated DeltaProduct recurrence in FP32, token by token, with its
  inputs and gated norm computed for the whole pass.
- Passes: prompts run in passes of up to 2,048 tokens, which read the
  routed experts' weights once for all of them; the model holds the buffers
  of one such pass. Wider passes would read a long prompt faster (a
  31,522-token prompt in 13.3 instead of 15.7 s with passes of 16,384), but
  Gufo admits new requests only between passes, and the buffers would
  take 2.4 GiB more. Decode and verification passes give the same bits as
  one-token passes, and a prompt's numbers do not depend on how it is cut
  into passes (Gufo ends its steps at cache boundaries, so a restored
  conversation runs other passes than the first time); prompt and decode
  passes agree to rounding, not bit for bit. While other sessions decode,
  Gufo splits a pass into up to four groups of blocks (one per 512 tokens)
  and lets them decode a token between two groups.
- Prompt cache: each slot keeps the attention K/V rows, the indexer keys and
  the GDP states (with drafting also the MTP module's rows and the last
  token's hidden state), so Gufo can continue and restore conversations.
  Gufo's checkpoints that fall inside a prefill pass are taken inside it,
  up to six per pass, each equal to the state of a pass ending there.
- Drafting: the MTP module's attention keeps its own K/V and indexer rows,
  written by every pass of the model from its final hidden states. Drafts
  come from a shortlist of the head (a sign copy ranks the vocabulary, the
  head rescores the best 1,536 rows); where the context repeats, copies of
  the earlier text replace the drafts. A verification pass keeps the GDP
  states after each of its tokens, so rejected drafts roll back without
  recomputation.

## Known limits

- Reasoning cannot be turned off: v15 has no "off", so with thinking off the
  model still writes a short thought at effort `low`. Clients that cap the
  output at a few tokens get no text. Most of Gufo's functional suites that
  fail do so for this reason (QUALITY.md lists every result).
- Several users share one decode rate: the runner decodes them one step each,
  in turn, about 42 tokens per second in total (more with drafting, which
  each session does in its own turn).
- Beside decoding sessions, a prompt's pass runs in up to four groups of
  blocks, so the others wait up to about 0.27 s between tokens (beside a
  prompt of 14,000 tokens; 0.26 s beside 5,300).
- A request that arrives while a prompt is in prefill starts after that
  prompt's current pass, up to about 1.2 s later (Gufo admits requests
  between passes).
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
  the first token comes about 11 ms later: it is sent with the first
  round's checked drafts.
- GGUF files: only Unsloth's UD-Q4_K_XL is tested; the K and IQ formats of
  its smaller variants are not read. The conversion drops the projections'
  MXFP8 rounding ([GGUF files](#gguf-files)).
- The checkpoint is Mistral's preview release.

## Build and test

Build it with Gufo like any source extension:

```sh
cmake --preset gpu-test -B build/mistral5 -DGUFO_EXTENSION_DIRS=/absolute/path/to/mistral5
cmake --build build/mistral5 --target gufo mistral5_config_test mistral5_probe_test \
  mistral5_tekken_test mistral5_chat_template_test mistral5_checkpoint_test \
  mistral5_tool_calls_test mistral5_forward_test mistral5_products_test \
  mistral5_vision_test mistral5_vision_encoder_test mistral5_gguf_test
GUFO_MISTRAL5_MODEL=/models/mistral-5-nano \
GUFO_MISTRAL5_GGUF=/models/mistral-5-nano-q4kxl/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  ctest --test-dir build/mistral5 -R '^mistral5\.'
```

All 16 tests pass. Tests labeled `external-model` skip (exit 77) without
`GUFO_MISTRAL5_MODEL`; `mistral5.gguf` also needs `GUFO_MISTRAL5_GGUF` (the
trunk's first file, with the MTP and vision files beside it). It checks the
GGUF files on the host against the checkpoint: config, tokenizer, probe, and
the values of every bound tensor.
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
with their MXINT8 copies; `mistral5_weights_probe MODEL [--weights
mxint8|bf16] (--save FILE | --compare FILE) [--prefill ROWS] TEXT...` (built
on request) compares the two over texts, in verify passes or in prefill
passes; with a GGUF trunk as MODEL it runs the GGUF.
`tools/llama_parity/llama_kl` runs llama.cpp over the same texts and
compares its logits with a saved run.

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
| 0.4.0 | `b4ffa663` (0.43.0) | 0.3.111 |
| 0.3.0 | `b4ffa663` (0.43.0) | 0.3.111 |
| 0.2.0 | `b4ffa663` (0.43.0) | 0.3.111 |
| 0.1.0 | `b4ffa663` (0.43.0) | 0.3.111 |

## Release history

- 0.4.0 (2026-12-21): Unsloth's UD-Q4_K_XL GGUF files
  (`mistral-5-nano-q4kxl`, with the MTP module and the vision encoder beside
  them), under the key `gguf:nemochonk`, which Gufo's built-in support
  (since 0.44.0) also declares. Decoding: GEMVs on the vector units for
  passes of up to 8 tokens, skipping weights whose input is zero, and a
  screened output head for greedy requests. Drafting: shortlist drafts from
  a sign copy of the head and copies where the context repeats. Prefill:
  Gufo's checkpoints taken inside a pass, the
  routed experts' products and the dense FFN after the design of Gufo's
  built-in support, FP16 prefill attention, the GDP recurrence of a
  prefill pass spread over a wave per 8 state rows, the indexer's scores on
  the matrix cores and its top-k from two reads of the scores. The mixers
  and the FFN share their pass buffers (1.3 GiB less memory). Every pass of
  a prompt runs the prefill arithmetic, however short, so a restored
  conversation gives the same numbers as the first time. Prefill and decode
  passes now agree to rounding instead of bit for bit. Prompts run in
  passes of 2,048 instead of 16,384 tokens, so Gufo admits a new request
  within about 1.2 s (2.4 GiB less memory; a 31,522-token prompt takes
  15.7 instead of 13.3 s). The last release: Gufo 0.44.0 supports the model
  itself.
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
