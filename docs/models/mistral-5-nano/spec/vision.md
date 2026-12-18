# Mistral 5 Nano: vision input specification

Scope: everything between an image in a chat request and the rows of the
text model's embedding matrix `E` that the image replaces. That is:

- decoding and preprocessing (mistral-common and OpenCV);
- the Pixtral vision encoder (30 blocks);
- the pre-projector norm, the 2×2 patch merger and the vision-language adapter;
- where the results enter the text forward pass (model.md 2.3).

The token layout of an image in the prompt is in tokenizer.md 3.6 and is
not repeated here.

Which code is authoritative: `MistralLarge5ForConditionalGeneration`
(ML5:1212-1290) subclasses vLLM's `PixtralForConditionalGeneration` (P). For
this checkpoint it changes two things:

- the adapter's GELU uses the tanh approximation (`projector_gelu_tanh_approximate`, ML5:1237-1247);
- `pre_mm_projector_norm` takes the text model's `rms_norm_eps`, 1e-5 (ML5:1248-1252).

Its weight mapper (ML5:1226-1235) renames trainer names
(`mm_embeddings.`, `vision_language_projection.{0,2}`, `mtp_`,
`image_tokens_fake_quantizer`). This checkpoint already uses the
final names (section 2), so none of those rules applies to it.

The preprocessing is mistral-common's `ImageEncoder` (MC). vLLM calls it
through `MistralCommonImageProcessor` (P:226-383).

## 0. Sources and abbreviations

| Abbrev. | Path |
| --- | --- |
| R | `vllm-fork:` (Mistral's vLLM fork, commit `16916ca8`; see model.md 0) |
| P | R/`vllm/model_executor/models/pixtral.py` |
| ML5 | R/`vllm/models/mistral/mistral_large5/nvidia/model.py` |
| MMA | R/`vllm/model_executor/layers/attention/mm_encoder_attention.py` |
| UT | R/`vllm/model_executor/models/utils.py` |
| IR | R/`vllm/ir/ops/layernorm.py` |
| VC | R/`vllm/kernels/vllm_c.py` |
| KC | R/`vllm/config/kernel.py`; R/`vllm/platforms/cuda.py` `get_default_ir_op_priority` |
| LN | R/`csrc/layernorm_kernels.cu` (`rms_norm_kernel`) |
| ACT | R/`csrc/activation_kernels.cu`; R/`vllm/model_executor/layers/activation.py` (`SiluAndMul`) |
| MC | mistral-common 2.0.0rc1, `mistral_common/tokens/tokenizers/image.py` |
| CV | OpenCV 5.1.0, `modules/imgproc/src/resize.cpp` (the `opencv-python-headless` 5.1.0.95 wheel: SSE3 baseline, no FMA in this file) |
| PIL | Pillow 12.3.0 (`Image.paste`, `Image.convert`; behaviour checked by exhaustive tests, not read) |
| PRM | `params.json` of the checkpoint, key `vision_encoder` |
| HDR | safetensors headers of the 4 shards |

Notation as in model.md 0: `bf16(x)` is round-to-nearest-even to BF16, and
`f32(x)` is an exact widening. Linear maps are `y = x·Wᵀ` with `W` stored
`[out, in]`. None of the vision linears has a bias (`adapter_bias: false`,
`use_mlp_bias=False`, `bias=False` in P).

## 1. Configuration (PRM)

| Quantity | Value | Use |
| --- | --- | --- |
| `hidden_size` | 2048 | encoder width `D` |
| `num_hidden_layers` | 30 | encoder blocks |
| `num_attention_heads` | 16 | head dim 128 |
| `intermediate_size` | 6144 | SwiGLU width |
| `patch_size` | 14 | `p` |
| `num_channels` | 3 | RGB |
| `image_size`, `max_image_size` | 1540 | 110 patches per side; also the RoPE table size |
| `rope_theta` | 10000.0 | 2D RoPE |
| `spatial_merge_size` | 2 | 2×2 patches → 1 token; 28 px per token |
| `mm_projector_id` | `patch_merge` | `PatchMerger` present |
| `add_pre_mm_projector_layer_norm` | true | `pre_mm_projector_norm` present |
| `adapter_bias` | false | |
| `projector_gelu_tanh_approximate` | true | GELU tanh in the adapter (ML5) |
| `image_token_id`, `image_break_token_id`, `image_end_token_id` | 10, 12, 13 | `[IMG]`, `[IMG_BREAK]`, `[IMG_END]` |

`tekken.json` `image` agrees: `image_patch_size` 14, `max_image_size` 1540,
`spatial_merge_size` 2 (tokenizer.md 1.1).

## 2. Weights (HDR)

There are 276 tensors, all BF16, with no scales. The vision tower is
unquantized: `VisionTransformer` is built without `quant_config` (P:672-676).

| Name | Shape |
| --- | --- |
| `vision_encoder.patch_conv.weight` | [2048, 3, 14, 14] |
| `vision_encoder.ln_pre.weight` | [2048] |
| `vision_encoder.transformer.layers.N.attention_norm.weight`, `.ffn_norm.weight` | [2048] |
| `vision_encoder.transformer.layers.N.attention.{wq,wk,wv,wo}.weight` | [2048, 2048] |
| `vision_encoder.transformer.layers.N.feed_forward.{w1,w3}.weight` | [6144, 2048] (w1 = gate, w3 = up) |
| `vision_encoder.transformer.layers.N.feed_forward.w2.weight` | [2048, 6144] |
| `pre_mm_projector_norm.weight` | [2048] |
| `patch_merger.merging_layer.weight` | [2048, 8192] |
| `vision_language_adapter.w_in.weight` | [3072, 2048] |
| `vision_language_adapter.w_out.weight` | [3072, 3072] |

Totals: 1,669,615,616 parameters, 3,339,231,232 bytes (3.11 GiB), all in
shard 3. vLLM fuses `wq|wk|wv` into `qkv_proj` and `w1|w3` into
`gate_up_proj` (P:1060-1116). The fusion does not change any value.

## 3. Preprocessing (MC, CV, PIL)

All of this runs on the host. It is exact: given the decoded 8-bit pixels,
section 3.2 to 3.5 determine every float bit. `tools/reference/inter_area.py`
reproduces CV bit for bit (section 9).

### 3.1 Decode and RGB (MC:65-114, :170-185)

- `PIL.Image.open` on the bytes (data URL, `file://` or http). EXIF
  orientation is **not** applied: the reference encodes the stored pixel grid.
- Mode `RGB`: used as is.
- Any other mode: `convert("RGBA")` (L and P replicate or expand to RGB;
  tRNS becomes alpha), then pasted onto an opaque white RGBA canvas with
  the image's alpha as mask, then `convert("RGB")`. Per channel, with
  integers `c` (colour) and `a` (alpha):
  ```
  out = round((255·(255−a) + c·a) / 255)      # = DIV255: t = 255·(255−a)+c·a+128; ((t>>8)+t)>>8
  ```
  This was checked against Pillow for all 65,536 `(c, a)` pairs. The two
  formulas agree on that whole range.

### 3.2 Token grid (MC:279-293)

```
w, h  = image size in pixels (after 3.1, i.e. without EXIF rotation)
ratio = max(h/1540, w/1540)                        # double
if ratio > 1: w = max(round(w/ratio), 1); h = max(round(h/ratio), 1)   # Python round: half to even
wt = (w−1) // 28 + 1;  ht = (h−1) // 28 + 1         # tokens per row / rows
```

The image is resized from its **original** size straight to
`(W, H) = (28·wt, 28·ht)`. The rounded `w, h` only choose the grid. So
`W ≥ w` and `H ≥ h` hold, and either axis can grow or shrink against the
original. The encoder sees `Hp × Wp = 2ht × 2wt` patches, at most
110 × 110 = 12,100.

### 3.3 Resize: `cv2.resize(float32 RGB, (W, H), interpolation=INTER_AREA)` (MC:223-243)

The input is the RGB array as float32 (values 0..255 exact), shape
(h₀, w₀, 3). The source size is `(w₀, h₀)` and the target `(W, H)`.

- `inv_x = W/w₀`, `inv_y = H/h₀` and `scale_x = 1/inv_x`,
  `scale_y = 1/inv_y`, all in double.
- `isx = cvRound(scale_x)` and `isy = cvRound(scale_y)`.
- `is_area_fast` holds iff `|scale_x − isx| < DBL_EPSILON` and
  `|scale_y − isy| < DBL_EPSILON` (CV:3343-3352).

Every product and sum below is one IEEE single operation, evaluated in the
order written. FMA contraction does not occur.

**(a) Same size** (CV `cv::resize`, after the dsize checks): copy.

**(b) Integer downscale, `scale_x ≥ 1`, `scale_y ≥ 1`, `is_area_fast`**
(`resizeAreaFast_`, CV:2566-2651). For channel `c` of pixel `(X, Y)`, let
`v₀ … v_{A−1}` be the block `src[isy·Y + i][isx·X + j][c]`, row-major
(`k = i·isx + j`), with `A = isx·isy`:

```
s = 0
for k in 0, 4, 8, … while k ≤ A−4:  s = s + (((v_k + v_{k+1}) + v_{k+2}) + v_{k+3})
for the remaining k:                s = s + v_k
out = s · (1.f / A)
```

The SIMD variant applies only to 2×2 with 1 or 4 channels, not to RGB.

**(c) General downscale, `scale_x ≥ 1`, `scale_y ≥ 1`, not fast**
(`resizeArea_`, CV:2774-2911). Weight tables come from
`computeResizeAreaTab` (CV:2928-2973). They are computed in double and
stored as float. Per destination index `d` on an axis with source size `n`
and scale `s`:

```
f1 = d·s;  f2 = f1 + s;  cell = min(s, n − f1)
i1 = ceil(f1);  i2 = min(floor(f2), n−1);  i1 = min(i1, i2)
if i1 − f1 > 1e-3:  entry (i1−1, float((i1−f1)/cell))
for i in i1 .. i2−1: entry (i, float(1/cell))
if f2 − i2 > 1e-3:  entry (i2, float(min(min(f2−i2, 1), cell)/cell))
```

1. Horizontal pass, for every source row `y`:
   `buf[X][c] = 0`, then for the entries of `X` in order,
   `buf = buf + src[y][i][c]·α`.
2. Vertical pass, for every destination row `Y` and its entries
   `(y_k, β_k)` in order: `sum = β_0·buf(y_0)`, then
   `sum = sum + β_k·buf(y_k)`.

**(d) Any axis upscaled** (`scale_x < 1` or `scale_y < 1`). This is
separable two-tap interpolation with "area" coefficients
(CV:3449-3555, `HResizeLinear` CV:1543-1595, `VResizeLinear` CV:1597-1625,
`resizeGeneric_` CV:1785-1885). It applies to both axes, including one
that shrinks. Per axis, with `s` = scale and `inv` = inverse scale:

```
i = floor(d·s);  f = float((d+1) − (i+1)·inv);  f = f ≤ 0 ? 0 : f − floor(f)
x axis only: from the first d with i+1 ≥ n on ("xmax"), out = src[n−1] (copied, no weights)
weights (1−f, f) in float
```

1. Horizontal pass, for `X` before xmax:
   `h = src[i][c]·(1−f) + src[i+1][c]·f`.
2. Vertical pass: `out = h(row i)·(1−f) + h(row min(i+1, H₀−1))·f`.
   The y axis has no copy rule. Its last rows weight the clamped row twice.

### 3.4 Normalize (MC:117-118, :188-220)

The steps run per element in float32, in this order:

```
x = x / 255.f
x = x − float(mean_c)        mean = (0.48145466, 0.4578275, 0.40821073)
x = x / float(std_c)         std  = (0.26862954, 0.26130258, 0.27577711)
```

Then transpose to CHW. vLLM casts the pixels once to BF16 (round to
nearest even) before the patch embedding (P:1368-1370).

### 3.5 Patches (P:120-128, :1824-1859)

- Patch `(r, q)` with `r < Hp` and `q < Wp` covers pixels
  `[14r, 14r+14) × [14q, 14q+14)`.
- The patch vector has 588 elements in `(c, i, j)` order: index
  `c·196 + i·14 + j`, the order of the conv weight `[2048, 3, 14, 14]`
  flattened.
- Patches are listed row-major (`n = r·Wp + q`).
- The position of patch `n` is `(r, q)`.

## 4. Encoder (P:1252-1404)

`N = Hp·Wp` rows per image, `D = 2048`. Each image is encoded on its own.
Several images in one call are packed, but the attention is block-diagonal
per image (`cu_seqlens`), so packing changes nothing (section 7).

### 4.1 Patch embedding and `ln_pre` (P:1365-1372)

```
x0 = bf16( P · Wpatchᵀ )          # [N,588]·[588,2048], BF16 operands, FP32 accumulation
x  = RMSNorm_ln_pre(x0)           # eps 1e-5
```

### 4.2 RMSNorm (all encoder and projector norms)

`RMSNorm` calls `vllm.ir.ops.rms_norm`. Which implementation runs depends
on vLLM's IR op priority (KC). The default serve configuration compiles
the text model with Inductor. That sets the priority to `["native"]`, and
the encoder itself runs eagerly (it is not compiled by default). So the
encoder runs the IR reference (IR:9-21), which is model.md 4 **Variant B**:

```
x32 = f32(x);  var = mean(x32²)                    # FP32, order unspecified
y   = bf16( x32 · rsqrt(var + 1e-5) )
out = bf16( f32(y) · f32(w) )
```

With `enforce_eager` (no Inductor), the priority is `["vllm_c", "native"]`.
Then the vLLM C kernel runs instead (VC:23-44, LN `rms_norm_kernel`):
`s = rsqrtf(Σx²/n + eps)`, `out = bf16(x·s·w)` with **one** rounding. That
is Variant A's formula. The two differ by at most one BF16 ulp, on rare
elements. We follow Variant B.

### 4.3 2D RoPE (P:964-1044)

The table is built once, on the CPU, in FP32 (`VisionTransformer.freqs_cis`,
P:1301-1316):

```
freqs[k] = 1 / (10000 ** (2k/128))                 # k = 0..63, FP32 (torch.arange(0,128,2).float()/128)
angle(r, q)[i] = r · freqs[2i]        for i = 0..31     # rows use the even frequencies
angle(r, q)[i] = q · freqs[2(i−32)+1] for i = 32..63    # columns use the odd ones
(cos, sin) = torch.polar(1, angle)                 # FP32
```

For every head, pair `i` is `(x[2i], x[2i+1])` (interleaved, not
rotate-half). In FP32, rounded once to BF16:

```
x'[2i]   = x[2i]·cos_i − x[2i+1]·sin_i
x'[2i+1] = x[2i]·sin_i + x[2i+1]·cos_i
```

Eager vLLM uses a complex multiply (P:991-1001). Whether the GPU contracts
it to FMA is not fixed, so the FP32 value before rounding is defined only
to about 1 ulp.

### 4.4 Block (P:1192-1211)

```
a  = RMSNorm_attention_norm(x)
h  = bf16( x + Attention(a) )      # BF16 residual add (FP32 sum, one rounding)
f  = RMSNorm_ffn_norm(h)
x' = bf16( h + FFN(f) )
```

### 4.5 Attention (P:1087-1165, MMA)

```
q = bf16(a·Wqᵀ), k = bf16(a·Wkᵀ), v = bf16(a·Wvᵀ)      # [N,16,128]
q, k = RoPE(q), RoPE(k)                                 # 4.3, positions (r,q) of each patch
per head:  S = q·kᵀ · 128^-0.5 (FP32);  P = softmax(S) over all N patches of the image (bidirectional, no mask)
o = bf16(P·v);  out = bf16(o·Woᵀ)
```

The backend (FlashAttention or SDPA) is not bit-defined. FlashAttention
rounds `P` to BF16 before `P·v`. The reference (section 9) keeps `P` in
FP32.

### 4.6 FFN (P:1047-1085, ACT)

```
g = bf16(f·W1ᵀ);  u = bf16(f·W3ᵀ)                       # [N,6144]
s = bf16( g / (1 + expf(−g)) )                          # SiLU in FP32, rounded
m = bf16( f32(s) · f32(u) )
out = bf16(m·W2ᵀ)
```

The custom kernel (`silu_and_mul`) and the native path
(`F.silu(g) * u`, eager) round at the same two points.

## 5. Projector (P:711-737, :1406-1530)

The order is: encoder → `pre_mm_projector_norm` → patch merger → adapter.

```
z  = RMSNorm_pre_mm(x)                                   # eps 1e-5 (ML5:1248-1252), Variant B
# patch merger: for merged token (I, J), I < Hp/2, J < Wp/2, row-major over (Hp/2, Wp/2):
m[d·4 + di·2 + dj] = z[(2I+di)·Wp + (2J+dj)][d]          # d < 2048, di, dj ∈ {0,1}: channel-major
y  = bf16( m · Wmergeᵀ )                                 # [8192] → [2048]
t  = bf16( y · W_inᵀ )                                   # [2048] → [3072]
g  = bf16( 0.5·t·(1 + tanh(√(2/π)·(t + 0.044715·t³))) )  # FP32, torch GELU(approximate="tanh")
e  = bf16( g · W_outᵀ )                                  # [3072] → [3072]
```

The merger's index order is `F.unfold(kernel 2, stride 2)` on the
(D, Hp, Wp) grid, then `view(D·4, L).t()` (P:1466-1530; `forward_packed`
with `_make_merge_indices`, P:179-201, gives the same order). `Hp` and `Wp`
are always even (3.2).

One image yields `ht·wt` rows `e`, in row-major order over the token grid.

## 6. Placement in the text model

- The prompt holds the image as `([IMG]×wt + [IMG_BREAK])×ht` with the
  last token replaced by `[IMG_END]` (tokenizer.md 3.6).
- vLLM's prompt update marks only the `[IMG]` tokens as embedding
  positions (`PromptUpdateDetails.select_token_id`, P:351-383).
  `_merge_multimodal_embeddings` (UT:809-833) writes row `k` of the image's
  `e` into the k-th `[IMG]` position of that image.
- `[IMG_BREAK]` and `[IMG_END]` keep their token embeddings.
- This happens in `E` before the three-stream repeat (model.md 2.3:
  `S = [E, E, E]`). Nothing else in the text model knows about images: no
  position ids, no masks (the trunk is NoPE).
- The image token ids are all equal, so a prefix cache must key the image
  block by the image's content, not by its token ids.

## 7. Several images, limits and cost

- Each image is encoded independently: positions restart at `(0,0)`, and
  the attention never crosses images. A batch of images gives the same
  rows as one call per image, up to backend reduction order.
- Size: at most 110×110 patches (1540×1540 px), i.e. 55×55 = 3,025
  embedding rows plus 55 break/end tokens, 3,080 prompt tokens per image.
  mistral-common sets no other limit.
- Cost per image with `N` patches, in FLOPs:
  - linears: `2·N·1.636e9` (30 blocks), plus the projector `≈ 2·N/4·3.2e7`;
  - attention: `30·4·N²·2048`.
  - Examples: 448×448 (256 patches) ≈ 0.85 TFLOP; 1024×768 (74×56 = 4,144
    patches) ≈ 17.8 TFLOP; 1540×1540 (12,100 patches) ≈ 75.8 TFLOP. At
    1540×1540 the attention is half of it.
- Memory: weights 3.34 GB BF16. Activations for 12,100 patches: 50 MB per
  `[N, 2048]` BF16 tensor; attention scores 0.59 GB per head in FP32 if
  materialised.

## 8. Gufo: inputs and intended deviations

Gufo hands the runner `ChatMessage::images` (encoded bytes, an offset into
the message text, a `detail` hint). It decodes with `core::DecodeImage` (RGB8,
display orientation) or `core::DecodeImageRgba` (`<gufo/ext/image.hpp>`).
Against 3.1 this gives the following.

| Point | Reference | Gufo | Plan |
| --- | --- | --- | --- |
| EXIF orientation (JPEG APP1, PNG eXIf) | ignored | `DecodeImage` applies it; `DecodeImageRgba` applies it for JPEG, not for PNG | apply it, i.e. encode what a viewer shows. Deliberate: vLLM feeds rotated photos sideways. |
| PNG alpha, tRNS | composited onto white (3.1) | `DecodeImage` drops alpha; `DecodeImageRgba` keeps it | decode PNG with `DecodeImageRgba` and composite as in 3.1 |
| PNG gAMA / 16-bit | Pillow: no gamma conversion; 16-bit samples per Pillow's raw modes | `DecodeImageRgba`: file gamma → sRGB, 16-bit samples rounded | accept; such files are rare |
| JPEG | libjpeg-turbo (Pillow) | Gufo's own decoder | pixel values can differ by small amounts (IDCT, chroma upsampling); exactness starts after decoding |
| WebP alpha | composited onto white | dropped (`WebPDecodeRGBInto`) | accept for now |
| `detail: low` | no such notion | `ImagePart::detail` | fit the image into 512 pixels: 3.2 with `max_image_size` 512 (at most 19×19 cells), as Gufo's own models bound `low` by 512 pixels |
| Size limits | none beyond 3.2 | 20 MB encoded, 32 Mpx decoded | Gufo's limits |

From decoded RGB8 pixels on, 3.2 to 3.5 are implemented exactly. The encoder
matches within BF16 tolerance only, because reduction orders and attention
differ.

## 9. Reference implementation in this repo

- `tools/reference/inter_area.py`: CV INTER_AREA on float32 in numpy, all
  four paths of 3.3. Its self-test compares it with the installed `cv2`.
  As of 2026-12-18: 3,011 of 3,011 random and edge-case size pairs are
  bit-identical, with integer-valued and fractional inputs.
- `tools/reference/vision.py`: 3.1 to 5 on the CPU in PyTorch. Every
  product has BF16 operands, FP32 accumulation and a BF16 result. The
  rounding points are as specified, attention in FP32. The preprocessing is
  checked against mistral-common's own `ImageEncoder` (bit-identical
  pixels). The encoder and projector are checked against transformers'
  `PixtralVisionModel` and `Mistral3MultiModalProjector`, an independent
  implementation (rotate-half RoPE with permuted `wq`/`wk`).
- `tools/reference/forward.py --image`: the text forward pass with image
  rows placed as in 6.
- `tests/fixtures/vision_golden.json` (`vision.py --fixture`): for ten
  generated images covering every resize path, RGBA and extreme aspect
  ratios, the token grid and the SHA-256 of the normalized pixels. For two
  of them (8 and 48 patches) it also holds the BF16 embedding rows.

Results (2026-12-18, torch 2.15.0+cpu, mistral-common 2.0.0rc1, cv2 5.1.0):

| Check | Result |
| --- | --- |
| preprocessing vs mistral-common `ImageEncoder` | tokens equal, pixels bit-identical for 12 images: all four resize paths, RGBA, L, LA, P with tRNS, JPEG |
| FP32 path vs transformers FP32 (8 and 48 patches) | relative error 2.7e-6 / 5.2e-6 (encoder output), 2.5e-6 / 2.9e-6 (embeddings) |
| BF16 path vs FP32 path (8, 48, 256 patches) | relative error 5.0e-2 / 4.7e-2 / 1.2e-1 (encoder output), 4.2e-2 / 7.0e-2 / 4.7e-2 (embeddings); smallest row cosine of the embeddings 0.956 |
| `forward.py --image gen:shapes:224x224` (64 image rows, 107-token prompt), "Which shapes do you see in this image, and what colour is each?" | thought: "red circle top left, blue square top right, green triangle bottom center"; answer: "I see a red circle, a blue square, and a green triangle." |

The BF16 error is the scale against which a GPU encoder is judged. A
BF16 encoder that differs from this reference by much less than the
reference differs from FP32 is as good as vLLM's.

## 10. Implementation in the extension

- `vision_image.cpp`: 3.1 to 3.5 in C++, compiled without FMA contraction.
  PNG files with transparency (colour type 4 or 6, or a tRNS chunk) are
  decoded with `DecodeImageRgba`, composited onto white as in 3.1 and
  turned by their eXIf orientation; every other file goes through
  `DecodeImage`, which applies the orientation itself (8). The resize is a
  port of CV's four INTER_AREA paths. `VisionRopeTable` builds the 4.3
  table with glibc's `cosf`/`sinf`, which `torch.polar` calls on the CPU:
  the table is bit-identical to the reference's (`rope_sha256` in the
  fixture), see 11.2.
- `vision_encoder.cpp`, `kernels/rocm/vision.hip`: 4 and 5 on the GPU. The
  products use the trunk's BF16 product (`ProductBf16`, segments of 256
  columns summed in FP32) in chunks of 1,024 rows: the prefill kernel reads
  the activation rows once per tile of 64 outputs, and with all 12,100
  rows of a 1540×1540 image (50 to 150 MB) these reads come from memory
  instead of the cache (7 instead of about 27 TFLOPS). RMSNorm is the
  trunk's variant B kernel. Attention: one kernel rotates q and k (4.3) and
  writes each head's Q and K rows and V transposed into a scratch padded to
  a multiple of 32 keys; flash attention computes S^T = K·Q^T and
  O^T = V^T·P^T on the matrix cores in tiles of 32 keys, the online softmax
  in FP32, P rounded to BF16 before P·V as FlashAttention does, each tile's
  P·V summed from zero and added to the running output in FP32 (gfx11's
  WMMA truncates when it adds into a large accumulator). SiLU, GELU-tanh,
  the residual adds and the 2×2 merger gather round as in 4 and 5.
- `vision_prompt.cpp`, `runner.cpp`, `engine.cpp`: requests with images.
  The chat encoding asks an `ImageCatalog` for each image's placeholders;
  it decodes each image once per request, also for the continuations that
  find the stable cache boundary. `PreparePrompt` packs the patches and
  hands Gufo a prompt context with the cache identities: per image a digest
  of the preprocessing, the encoder, the grid and the decoded pixels,
  combined with the image's offset; a prefix that ends at or before an
  image carries the identity of the images before it, so the text before
  the first image is shared with text prompts (6: the placeholder tokens
  alone do not tell images apart). `Realigned` moves the images with a
  retokenized answer, as Gufo's own image models do. Prefill encodes an
  image when a pass first reaches it, on the encoder's stream; beside
  decoding sessions it lets them decode after an encoder layer about every
  250 ms and after the last one. The pass then replaces the `[IMG]` rows
  of `E` by the image's embedding rows before the three streams are
  formed (6). The trunk is causal, so a pass may end inside an image; an
  image's rows are freed once a pass has passed it, and a restore inside an
  image encodes it again. `CountPromptTokens` sizes images without
  resizing them. The encoder loads by default (weights 3,226 MiB, scratch
  for 12,100 patches 582 MiB); `--no-vision` leaves it out. `--mmproj` may
  only name the model itself, since the encoder is part of the checkpoint.
- Tests: `mistral5.vision_preprocess` (CPU) checks the token grids and
  pixel hashes of all ten fixture images, the RoPE table hash, PNG alpha,
  the eight EXIF orientations and the patch packing. `mistral5.vision`
  (GPU, needs the checkpoint) encodes the two fixture images with
  embeddings, checks that encoding is deterministic, also after another
  image, and compares with both reference paths: the distance to the FP32
  path may be at most 2.5 times the BF16 reference's per image and 1.5
  times pooled over both. `mistral5_vision_encoder_test probe` times
  generated images or files and compares with reference outputs.
  `mistral5.vision_prompt` (CPU, needs `tekken.json`) checks a chat with
  three images: placeholders, offsets, patch sizes, identities (shared by
  equal pixels, changed by the encoder name and by a different image, the
  same when only sized) and realignment after inserted tokens and across a
  retokenized image.

Results (2026-12-18, gpu-test build, Strix Halo):

| Check | Result |
| --- | --- |
| preprocessing vs fixture | grids and pixel hashes of all ten images equal; RoPE table bit-identical |
| 8 / 48 patches (fixture) | relative distance to the FP32 path 4.4e-2 / 1.8e-2 (BF16 reference: 4.2e-2 / 7.0e-2); pooled 2.7e-2 vs 6.4e-2 |
| 1024×768, 4,144 patches | encoder output: distance to the FP32 path 6.3e-2 (BF16 reference 6.0e-2, ratio 1.05); embeddings 1.00e-1 (1.01e-1, ratio 0.99) |
| encode time | 448×448 (1,024 patches) 0.16 s; 1320×450 (3,264) 0.65 s; 1024×768 (4,144) 0.88 s; 4000×3000 → 1540×1155 (9,240) 2.5 s; 1540×1540 (12,100) 3.4 s |
| memory | weights 3,226 MiB (uploaded in 1.1 s); scratch for 12,100 patches 582 MiB |
| text model with image rows (`mistral5_forward_probe`, 224×224 shapes, 102-token prompt, 40 greedy tokens of `forward.py --image`) | all 41 passes pick the reference's token, with the reference's rows and with the GPU encoder's (5.3e-2 from the reference's); logits after the prompt 4.9e-2 / 6.3e-2 from the reference's (QUALITY.md, Images) |

A kernel profile at 12,100 patches before the products were chunked: products
5.5 s, attention 1.25 s (about 29 TFLOPS), RoPE and packing 0.3 s, the rest
0.2 s. Chunked products and RoPE fused with the packing brought the encode
from 7.3 to 3.4 s (9.1 s with the first attention kernel, which computed S
row-wise and transposed V into LDS by 2-byte stores). The product
microbenchmark gives
26 to 29 TFLOPS at 1,024 rows for every encoder shape.

## 11. OPEN

1. **RMSNorm variant** (4.2). The default configuration gives Variant B.
   With `enforce_eager` the C kernel rounds once. The text trunk's norms
   are compiled by Inductor, which fuses the native op. Whether Inductor
   keeps the intermediate BF16 rounding (`emulate_precision_casts` is off
   by default) is not checked. This matters for model.md 4 as well.
2. **RoPE table on the CPU.** Settled: torch's `polar` calls glibc's
   `cosf`/`sinf`, which are not correctly rounded. The extension calls the
   same functions, and its table is bit-identical (10). A table from
   correctly rounded `cos`/`sin` would differ in the last FP32 bit.
3. **Attention backend** (4.5). The P rounding and the online-softmax order
   of FlashAttention are not part of the spec. The extension rounds P to
   BF16 like FlashAttention (10); splitting P into BF16 high and low parts,
   as the trunk's attention does, left the distance to the FP32 path
   unchanged (ratios 1.02 / 0.95 vs 1.05 / 0.99 at 4,144 patches) and cost
   time. GPU parity is judged with tolerances.
