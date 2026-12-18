# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): attention layers

Implementation spec for the 8 sparse MQA attention sublayers and the MTP
attention: NoPE MQA (16 query heads, 1 KV head, head dim 256) with the DSA
"lightning indexer" (4 heads x 128, top-2048). Written so that prefill,
decode and speculative verify can be re-implemented in C++/HIP without
reading the Python.

## 0. Sources and which reference applies

All `file:line` citations refer to the vLLM fork clone
`vllm-fork:` at commit `16916ca` ("NEMOCHONK!!"). Files
that are not in its sparse checkout were read with `git show HEAD:<path>`. Abbreviations:

| Short | Path |
| --- | --- |
| `CFG` | `vllm/transformers_utils/configs/mistral.py` |
| `MCFG` | `vllm/model_executor/models/config.py` |
| `ML5/` | `vllm/models/mistral/mistral_large5/nvidia/` |
| `LP` | `vllm/models/mistral/common/layer_pattern.py` |
| `SAI` | `vllm/model_executor/layers/sparse_attn_indexer.py` |
| `TOPK` | `vllm/model_executor/layers/indexer_topk.py` |
| `DG` | `vllm/utils/deep_gemm.py` |
| `AITER` | `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` (torch reference of the DeepGEMM logits) |
| `MLAIDX` | `vllm/v1/attention/backends/mla/indexer.py` |
| `NS/` | `vllm/models/nemotron_shortcut/nvidia/` |

Config: `checkpoint: params.json`. Tensor shapes and dtypes: the
extracted safetensors headers `checkpoint: headers/*.json` and the
HF snapshot's `consolidated.safetensors.index.json` (the shards were not read).

**The code path for this checkpoint is Mistral Large 5 (ML5), not
`nemotron_shortcut`.** The repository ships no `config.json`
(requesting `config.json` returns "Entry not found"); the README
serves it with `--config-format mistral --load-format mistral`. The Mistral
config adapter maps any `params.json` with `hybrid_layer_pattern` and `gdp`
to `MistralLarge5ForCausalLM` (`CFG:41-43`, `CFG:65-67`), and with a
`vision_encoder` to `MistralLarge5ForConditionalGeneration` (`CFG:143-189`).
Its attention is `MistralSparseMQAAttention` (`ML5/sparse_mqa.py:718-813`)
with `MistralLarge5Indexer` (`ML5/indexer.py:570-704`), whose parameters
match the checkpoint names one to one (`wq_b`, `wk` + `weights_proj` merged
as `wk_weights_proj`, `q_input_norm`, `k_norm`; `ML5/mtp.py:306-309`,
`ML5/mtp.py:405-417`). `NS/sdsa/` (NVIDIA's SDSA for the HF-format
NemotronShortcut) implements a *different* indexer: one 128-dim query head
and one key head (`indexer.q_proj`, `indexer.k_proj`, `NS/model.py:176-192`),
no LayerNorms, no `weights_proj`, NVFP4 or BF16 indexer keys
(`NS/sdsa/prefill.py:48-54`). It cannot load these tensors. Section 12 lists
what it does differently; everything else in this document follows ML5.

## 1. Where the attention sits

`hybrid_layer_pattern` has 72 sublayers (`params.json`): `M` = GDP mixer,
`*` = sparse attention mixer, `-` = dense FFN, `E` = MoE FFN (`LP:9-16`). A
vLLM "block" is one mixer plus the FFN right after it (`LP:19-41`), so there
are 40 blocks. Checkpoint tensors are named by **sublayer** index
(`layers.N.*`, N = 0..71); a block's mixer and FFN live under different N
(`ML5/model.py:276-301`, test mapping `layers.5.attention.* ->
model.layers.3.self_attn.*` in `tests/models/mistral/test_mistral_large5.py:306-313`).

| Attention # | Checkpoint sublayer `layers.N` | vLLM block | `dsa.sharing[N]` |
| --- | --- | --- | --- |
| 0 | 5 | 3 | full |
| 1 | 12 | 7 | full |
| 2 | 21 | 12 | full |
| 3 | 30 | 17 | full |
| 4 | 39 | 22 | full |
| 5 | 48 | 27 | full |
| 6 | 57 | 32 | full |
| 7 | 64 | 36 | full |
| MTP | `mtp_layers.0` | 40 (draft, `layer_offset`, `ML5/mtp.py:321`) | n/a (`mtp.dsa.sharing` null) |

Checked: the `*` positions of the pattern and the `full` positions of the
sharing list are both exactly {5, 12, 21, 30, 39, 48, 57, 64}, and the index
lists indexer tensors for exactly these sublayers plus `mtp_layers.0`. Every
attention block's FFN is an `E` (MoE).

**Input of the attention sublayer.** `x_t` (bf16, 3072) is the RMSNorm of the
wide-residual read with weight `layers.N.attention_norm.weight`
(`ML5/model.py:245-246`, `ML5/model.py:333`), eps = `norm_eps` = 1e-5
(`CFG:228`). With an indexer present, the read stores `normed` in bf16 and
hands the same bf16 tensor to the QKV projection and the indexer
(`ML5/model.py:430-434`, `ML5/model.py:491`, `ML5/model.py:530`,
`ML5/wide_residual.py:446-447`, `ML5/wide_residual.py:527-541`). The output
`y_t` (bf16, 3072) is written back by the block's `attention_connection`
(wide residual; out of scope here). **No position is passed to the attention
at all**: `self_attn(linear_input, normed_hidden_states=normed)`
(`ML5/model.py:530`); positions only reach the GDP mixers (`ML5/model.py:526-528`).

## 2. Weights and their precision

| Tensor (`layers.N.attention.`) | Shape [out, in] | Stored | Served as |
| --- | --- | --- | --- |
| `wq.weight` + `wq.qscale_weight` | [4096, 3072] + F32 [4096, 96] | BF16 + F32 | MXFP8 |
| `wk.weight` + `wk.qscale_weight` | [256, 3072] + F32 [256, 96] | BF16 + F32 | MXFP8 |
| `wv.weight` + `wv.qscale_weight` | [256, 3072] + F32 [256, 96] | BF16 + F32 | MXFP8 |
| `wo.weight` + `wo.qscale_weight` | [3072, 4096] + F32 [3072, 128] | BF16 + F32 | MXFP8 |
| `indexer.wq_b.weight` + `qscale_weight` | [512, 3072] + F32 [512, 96] | BF16 + F32 | MXFP8 |
| `indexer.wk.weight` | [128, 3072] | BF16 | BF16 (unquantized) |
| `indexer.weights_proj.weight` | [4, 3072] | BF16 | BF16 (unquantized) |
| `indexer.q_input_norm.{weight,bias}` | [3072] | BF16 | BF16 |
| `indexer.k_norm.{weight,bias}` | [128] | BF16 | BF16 |

Same names and shapes under `mtp_layers.0.attention.` (headers, shards 1
and 3). No `k_scale`/`v_scale`/`q_scale` tensors exist.

- MXFP8 = FP8 E4M3 values with one power-of-two (UE8M0) scale per 1 x 32
  block along the input dimension: `params.json` `quantization` is
  `fp8_e4m3`, `BLOCK`, 1 x 32, `use_ue8m0_for_qscales`, which `CFG:277-284`
  classifies as OCP MXFP8 and maps to ModelOpt MXFP8 (`CFG:321-341`, actual
  lines: `excluded` at 327, indexer `wq_b` excluded only when
  `quantize_indexer_q_projection` is false at 328-329, here true).
- Loader: `qscale_weight` must be a positive power of two
  (`ML5/model.py:133-149`); the BF16 weight is re-quantized as
  `w8 = e4m3(clamp(W / s, -448, 448))` with `s` = the F32 block scale
  (`ML5/model.py:152-181`). Checked on the shards: the stored BF16 weights
  are not on that grid (BF16 master weights, see model.md section 6), so the
  re-quantization changes them and `w8 x s` is the served weight.
- `indexer.wk` and `weights_proj` are one unquantized BF16 linear
  `[128 + 4, 3072]` (`ML5/indexer.py:616-623`, `quant_config=None`).
- `quantize_attn_projections` and `quantize_kv_a` are not read by the ML5
  adapter (grep of `CFG` and `ML5/`); quantization follows the presence of
  `qscale_weight` (`ML5/fp8_scales.py:1-10`). `quantize_kv_a` refers to the
  MLA down-projection `wkv_a_with_mqa` of Mistral Large 3/4
  (`vllm/model_executor/models/mistral_large_3.py:32`); Nano has no such
  tensor, so the flag is irrelevant, and it has nothing to do with the KV
  cache format.

**Activation side of the MXFP8 GEMMs (platform-dependent in the
reference).** On CUDA the MXFP8 linear kernel candidates are FlashInfer
CuTe-DSL/CUTLASS (Blackwell only), then Marlin
(`vllm/model_executor/kernels/linear/__init__.py:611-621`,
`.../mxfp8/flashinfer.py:71-80,167-177`). Marlin is "MXFP8 W8A16"
(`.../mxfp8/marlin.py:19,25`): on Hopper the bf16 activations are **not**
quantized. On Blackwell the activations are quantized dynamically to MXFP8:
per 32 consecutive input values, `e = clamp(ceil(log2(amax/448)), -127, 127)`,
`a8 = e4m3(a / 2^e)` (`vllm/model_executor/layers/quantization/utils/mxfp8_utils.py:58-71`, kernels mirror it,
`:158-171`). All projection outputs are bf16. Recommendation for our port:
Hopper semantics (bf16 activations x exact dequantized weights, fp32
accumulation). E4M3 times a power of two is exactly representable in bf16,
so the weights can be fed to bf16 matrix cores exactly (not in f16: its
exponent range is too small for arbitrary block scales).

## 3. Main attention: projections, NoPE, scale

Shapes: d = 3072, H = 16 query heads, 1 KV head, D = 256 (`params.json`;
`v_head_dim` null so V is 256 too, `ML5/sparse_mqa.py:737-738`).

```
[q_t | k_t | v_t] = bf16(x_t · [Wq; Wk; Wv]^T)      # 4096 | 256 | 256, one fused QKV GEMM
q_t,h = q_t[256h : 256h + 256]                      # head-major, h = 0..15
```

(`ML5/sparse_mqa.py:740-757`, `ML5/sparse_mqa.py:801-802`.) All 16 query
heads attend to the single K/V head (MQA).

- **No q/k norm** on the main attention (no such tensors; the module has
  none).
- **NoPE on every attention layer**, trunk and MTP: no rotary or any other
  positional encoding anywhere in the attention or the indexer. ML5 refuses
  any `nope` other than `"nope"` (`CFG:519-529`); the module never receives
  positions (section 1); the MTP deletes them (`ML5/mtp.py:280`). The
  indexer is NoPE too (`rope_head_dim` 0, `match_nope` true; no rotary code
  in `ML5/indexer.py`). NVIDIA's comment on the same model family: "NoPE:
  position information only enters the model through the GDP mixers"
  (`NS/model.py:119`). Because Q and K are not rotated, any head-dim
  permutation of the Mistral export would cancel; no un-permuting is needed.
  `rope_theta` in `params.json` has no consumer in the attention.
- **Softmax scale** `1/sqrt(256) = 1/16` (`ML5/sparse_mqa.py:757`). The
  kernel works in base 2: `sm_scale_log2 = (1/16) * log2(e)`
  (`ML5/sparse_mqa_triton.py:823`).
- **No logit soft cap** (the backend raises if one is set,
  `ML5/sparse_mqa.py:448-449`), **no sliding window / ALiBi**
  (`ML5/sparse_mqa.py:446-447`; `ragged_attention` null), **no attention
  sink** (`ML5/sparse_mqa_triton.py:754-756`), **no SSMax**:
  `ssmax_scaling` false and `dsa.ssmax_scaling` false, and ML5's attention
  and indexer contain no SSMax code at all (grep). `softmax_tanh_gating`
  (null) is only the LM-head logit soft cap (`ML5/model.py:1069`,
  `ML5/mtp.py:369`), not attention.

## 4. KV cache

The ML5 config hook sets the KV cache dtype to `fp8_ds_mla` for any model
with DSA when `--kv-cache-dtype` is `auto`, and the block size to 64
(`MCFG:2121-2130`); it does not read `dsa.fp8_kv_cache` (the flag is only
copied into the config, `CFG:606`; no other consumer, git grep). For the
trunk the result agrees with `fp8_kv_cache: true`.

**Row format** (one row per token per attention layer, 528 bytes,
`ML5/sparse_mqa_fp8_cache.py:5-7,16`):

```
bytes   0..127  K[0:128]   e4m3
bytes 128..255  K[128:256] e4m3
bytes 256..383  V[0:128]   e4m3
bytes 384..511  V[128:256] e4m3
bytes 512..527  fp32 scales sK0, sK1, sV0, sV1
```

**Quantization** (`ML5/sparse_mqa_fp8_cache.py:47-66`): dynamic, per token,
per 128-value group, power-of-two scale, computed when the token's row is
written; no static/calibrated scales. For each group `a` (128 values of the
bf16 `k_t` or `v_t`, upcast to fp32):

```
m     = max(max_i |a_i|, 448 * scale_floor)        # scale_floor = 0 (absent in params.json, CFG:607-609)
sigma = pow2ceil(m / 448)                           # fp32
inv   = (sigma == 0) ? 0 : 1 / sigma                # exact
a8_i  = e4m3_rne(clamp(a_i * inv, -448, 448))
```

with `pow2ceil(y) = bitcast_f32((bitcast_u32(y) + 0x007FFFFF) & 0x7F800000)`:
the smallest power of two >= y for normal y, 0 for y = 0 (and 2^-126 for
subnormal y). E4M3 here is OCP `float8_e4m3fn` (`tl.float8e4nv`, max 448, no
infinities); the fp32 -> fp8 conversion rounds to nearest even (Triton's
default; the clamp makes it saturating). Dequantization: `â_i = sigma * a8_i`,
exact in fp32 and in bf16.

The current token is written to the cache **before** the attention reads
it (the backend has `forward_includes_kv_cache_update = False`, so vLLM runs
`do_kv_cache_update` for all tokens of the step first,
`ML5/sparse_mqa.py:176`, `ML5/sparse_mqa.py:531-547`). Every key and value
the attention uses, including the current token's own, is the quantized
one.

**Bytes per token per attention layer**: 528 (K/V) + 132 (indexer key,
section 5) = **660**. Trunk: 8 x 660 = 5280 B/token (5.16 GiB at 1,048,576
tokens). MTP layer: +660 B/token as served by the reference (fp8), or
1024 + 132 = 1156 with a bf16 K/V row (section 9). The reference's layout
packs rows in pages of a multiple of 64 tokens (`ML5/sparse_mqa.py:204-209`,
`MCFG:2129-2130`); the page layout is a storage detail and does not affect
the math (selection is per token).

## 5. The indexer

Heads Hi = 4, head dim Di = 128, eps 1e-6 (`params.json` `dsa`;
`CFG:601-604`). Module: `ML5/indexer.py:570-704`, forward `:657-683` (fused
CUDA path, `use_fused_fp8` for fp8 + head dim 128, `:627-632`).

**Inputs.** Both branches read the same `x_t` as the main QKV (bf16 RMSNorm
output). Only the query branch has the 3072-wide LayerNorm; there is no
low-rank q (`q_lora_rank` null):

```
u_t     = bf16(LayerNorm_3072(x_t; q_input_norm.weight, q_input_norm.bias, eps=1e-6))   # ML5/indexer.py:658
qI_t    = bf16(u_t · Wq_b^T)            # [512] -> view [4][128], head h = rows 128h..128h+127   (:659-660)
[kI_t | w_t] = bf16(x_t · [Wk_I; W_wp]^T)  # [128 | 4], BF16 GEMM, no quantization          (:661-662)
```

LayerNorm is the standard mean-centred one with bias and biased variance.
`q_input_norm` runs as `F.layer_norm` on bf16 input and bf16 parameters
(fp32 statistics inside, bf16 output; `vllm/model_executor/layers/layernorm.py:255-265`).

**Key path** (fused kernel `ML5/indexer.py:300-361`, `:364-420`):

```
mu    = sum(kI) / 128;  var = sum((kI - mu)^2) / 128            # fp32
kn    = (kI - mu) * rsqrt(var + 1e-6) * k_norm.weight + k_norm.bias   # fp32
kn    = float(bf16(kn))                                         # rounded to bf16, ML5/indexer.py:345
sigmaK = pow2ceil(max(max_i |kn_i|, k_amax_floor) / 448)        # one scale per token (128 values)
kI8    = e4m3_rne(clamp(kn / sigmaK, -448, 448))                # ML5/indexer.py:92-105, 276-281
```

`k_amax_floor` = `dsa.fp8_indexer_k_amax_floor` or 0 = **0** here
(`CFG:610-612`; the 1e-10 default of `ML5/indexer.py:55-56` applies only
when the config attribute is missing, `:599-605`). The key is written to the
indexer cache before any scoring of the step.

**Indexer key cache.** Per token 128 bytes e4m3 + 4 bytes scale = 132 bytes
(`ML5/indexer.py:459-464`). Within a cache page of `B` tokens the reference
stores the `B` x 128 value bytes first, then the `B` scales
(`ML5/indexer.py:288-296`). The scale is an fp32 power of two, or on
Blackwell four equal UE8M0 bytes encoding the same value (`DG:694-705`).

**Query path** (`ML5/indexer.py:133-166`): per token and head,

```
sigmaQ_h = pow2ceil(max(max_d |qI_h,d|, q_amax_floor) / 448)     # q_amax_floor = 0 (CFG:613-615)
qI8_h    = e4m3_rne(clamp(qI_h / sigmaQ_h, -448, 448))
omega_h  = float(w_h) * sigmaQ_h * weights_scale                 # fp32, ML5/indexer.py:151-155
weights_scale = Di^-0.5 * Hi^-0.5 = 1/sqrt(512) = 0.044194173824159216   (ML5/indexer.py:625)
```

The weights `w_h` are the raw signed outputs of `weights_proj` (no
softmax, sigmoid or other activation). The reference pads the 4 heads to 32
for DeepGEMM with zero queries and zero weights (`ML5/indexer.py:82-89`,
`:156-159`), which contributes exactly 0.

**Score** (DeepGEMM `fp8_mqa_logits` / `fp8_paged_mqa_logits`; their torch
references `AITER:527-575`, `AITER:994-1043`,
`tests/kernels/attention/test_deepgemm_attention.py:79-103`): for query
token t and key position s,

```
I_t(s) = sigmaK_s * sum_{h=0..3} omega_t,h * ReLU( sum_{d=0..127} qI8_t,h,d * kI8_s,d )
       = sum_h (w_t,h / sqrt(512)) * ReLU( q̂_t,h · k̂_s )      with q̂ = sigmaQ*qI8, k̂ = sigmaK*kI8
```

(the scales are positive, so they commute with the ReLU; `DG:722-725`).
No further 1/sqrt(d) and no extra scaling exist. Score precision in the
reference: fp32 logits on Hopper; on Blackwell the weights are cast to bf16
and the kernel reduces and emits bf16 logits (`DG:694-705`, `DG:714-739`,
`MCFG:74-84`). Recommendation: fp32 everywhere (the Hopper behaviour).

The `fp8_indexer` flag selects exactly this format (`CFG:605`, `CFG:617`,
`ML5/indexer.py:588-590`).

## 6. Top-k selection

For a query token at position p (0-based; the request then has L = p + 1
keys including itself):

- **Candidates** are the positions 0..p inclusive: prefill rows get
  `cu_seqlen_ke = row_start + p + 1` (`MLAIDX:497-517`); decode rows of a
  request with n rows per step (1 + drafts) get the row end
  `L_req - n + 1 + i` for row i (`MLAIDX:146-148`, `TOPK:507-527`; torch
  reference mask `k <= q_offset`, `AITER:594-632`). The current token's own
  indexer key is a candidate (it is cached before scoring).
- **K = 2048** (`dsa.topk`). If L <= 2048 the result is simply all positions
  0..p, without looking at the scores ("trivial case",
  `csrc/attention/dsa/topk/persistent_topk.cuh:686-693`; torch backend
  `TOPK:618-630`). So **attention is dense while the context has at most
  2048 tokens** (the reference still computes the scores; they are unused).
  Note this is the context *including* the current token.
- If L > 2048: the 2048 positions with the largest `I_t(s)`. Exact top-k by
  value (radix selection on the float bits). **Ties at the 2048th score are
  resolved in atomic order, i.e. nondeterministically**
  (`csrc/attention/dsa/topk/persistent_topk.cuh:602-608`,
  `csrc/attention/dsa/topk/top_k_per_row.cu:246-249`, stated explicitly in
  `vllm/model_executor/kernels/attention/dsa/fused_mqa_topk.py:75-76`).
  Exact ties are not rare: a key whose dot product is <= 0 for all 4 heads
  scores exactly 0.
- **The current token is not forced into the set** for L > 2048 (checked:
  no such logic in `ML5/indexer.py`, `SAI`, `TOPK`, `ML5/sparse_mqa.py`; the
  forced-inclusion kernel `NS/sdsa/attention.py:83-111` belongs to NVIDIA's
  MTP index sharing, section 12). **No local window, no sink tokens, no
  "first block" are added.**
- Granularity: single tokens. There is no block or page selection (ML5 does
  not use the "v4.1" candidate blocks: `SparseAttnIndexer` is built without
  them, `ML5/indexer.py:644-655`).
- Output: a row of 2048 int32 request-relative positions, -1 padded
  (`ML5/sparse_mqa.py:5-7`); the order inside the row is unspecified. The
  backend compacts the valid entries to the front and counts them
  (`vllm/v1/attention/backends/mla/sparse_utils.py:157-160`, `:594`), and the attention loops over
  exactly those (`ML5/sparse_mqa_triton.py:253-255`).

## 7. Sparse MQA over the selected keys, output projection

For query token t, selected set S_t, head h (`ML5/sparse_mqa_triton.py`
`_compute_fp8_tile` `:123-215`, final kernel `:277-300`):

```
l_h(s) = (1/16) * ( sK0_s * (q_t,h[0:128] · K8_s[0:128]) + sK1_s * (q_t,h[128:256] · K8_s[128:256]) )
p_h(s) = exp(l_h(s) - max_{s' in S_t} l_h(s'))
o_t,h  = sum_{s in S_t} p_h(s) * V̂_s / sum_{s in S_t} p_h(s)          # V̂_s = [sV0_s*V8_s[0:128], sV1_s*V8_s[128:256]]
y_t    = bf16( concat_h bf16(o_t,h) · Wo^T )                         # [4096] -> [3072], MXFP8 weights
```

Precision of the reference kernel: q is bf16 and **not** quantized; the fp8
K and V are converted to bf16 (exact) for the MMAs with fp32 accumulation;
the per-group scale is applied to each 128-wide partial dot product in fp32
(`:195-197`); online softmax in base 2 with fp32 max and sum (`:39-58`); the
P·V operand is `bf16(p * sV)` (`:212-213`) while the denominator sums the
fp32 `p`; the output is `acc / sum` in fp32, cast to bf16 (`:277-283`). With
no valid key the output would be 0 (`:277-281`); this cannot happen since
L >= 1. Then `o_proj` (`ML5/sparse_mqa.py:759-767`, `:811-813`).

## 8. The `sharing` list

`dsa.sharing` has one entry per **sublayer** of `hybrid_layer_pattern` (72),
expanded if shorter (`CFG:490-497`, `CFG:618-622`). ML5 keeps only the
entries at mixer sublayers (`M` or `*`) and maps `full -> F`, `shared -> S`,
`off -> D` (`CFG:623-630`), giving one mode per block (40). For an attention
block (`LP:95-115`):

- `F` (`full`): the layer has its own indexer, scores and writes the
  selection (`has_indexer`).
- `S` (`shared`): sparse without an indexer; it reuses the selection of the
  previous indexer layer, because all layers share one `topk_indices_buffer`
  (`ML5/model.py:711-719`, passed to every layer `:742`). KV caches are never
  shared (`kv_sharing` null).
- `D` (`off`): meant as dense attention (`test_mistral_large5.py:364-365`),
  but ML5 builds every attention mixer as `MistralSparseMQAAttention`
  regardless of `use_sparse` (`ML5/model.py:381-392`), so such a layer would
  silently reuse the previous selection. Not relevant here.
- At `M` sublayers the entry is ignored (GDP has no indexer).

For Nano all 8 attention sublayers are `full` (section 1; the ML5 test
asserts 8 `F` for this pattern, `test_mistral_large5.py:250-273`): **every
attention layer runs its own indexer; nothing is shared**.

## 9. MTP layer attention

`mtp_layers.0` is one block with a plain residual: `input_layernorm`
(`attention_norm`, RMSNorm) -> `MistralSparseMQAAttention(has_indexer=True)`
-> MoE (`ML5/mtp.py:120-192`, `:141-147`). Its input is the draft hidden
state built by `eagle_linear` from `norm_e(embedding)` and
`norm_h(target hidden)` (`ML5/mtp.py:273-297`); `mtp.depth` 3 applies the
same module three times per draft round. Differences to the trunk layers:

- Own indexer and its own selection buffer (`ML5/mtp.py:244-251`);
  `mtp.dsa.sharing` must be null (`CFG:904-907`) and NVIDIA-style "index
  sharing for MTP" is rejected (`CFG:641-644`). Indexer: same format
  (`fp8_indexer` true, `CFG:908-925`), same formulas, top-2048, NoPE
  (`mtp.nope` "nope").
- Own KV cache and indexer cache, covering every position the draft model
  has processed (the draft prefill runs over the prompt as well,
  `ML5/mtp.py:327-329`).
- **KV cache precision**: `mtp.dsa.fp8_kv_cache` is false
  (`CFG:927-928` copies it to the draft config), but nothing reads that
  field; the draft's `Attention` uses the shared `cache_config` whose dtype
  the target set to `fp8_ds_mla` (`MCFG:2126-2128`; no draft-specific
  override found by git grep). So the reference serves the MTP K/V in the
  same fp8 format as the trunk. **OPEN**: the flag suggests the MTP was
  trained or validated with a bf16 K/V cache. Either choice is defensible;
  fp8 matches the reference, bf16 (1024-byte K/V rows) matches the flag.
  This extension uses fp8, as served (model.md 9.1).

## 10. Prefill vs decode in the reference; bit-stable verify

**Paths.**

- Indexer, prefill: keys of the whole context are gathered from the fp8
  indexer cache and scored by the ragged `fp8_mqa_logits`, then a prefill
  top-k (`SAI:911-1081`). Decode (including verify rows, `next_n = 1 +
  drafts`): paged `fp8_paged_mqa_logits` on the cache, then the decode top-k
  (`SAI:1101-1299`). Both read the same quantized keys, apply the same
  formula and differ only in kernel and accumulation order.
- Attention: decodes, verify rows (spec tokens count as decodes,
  `ML5/sparse_mqa.py:290-292`) and short prefills of long contexts run the
  FP8 kernel directly on the cache rows; longer prefills dequantize their
  context once into a bf16 workspace and run the bf16 kernel
  (`ML5/sparse_mqa.py:13-19`, `:324-343`, `:619-643`). The dequantization is
  exact (`ML5/sparse_mqa_triton.py:678-712`), and since the scales are
  powers of two, `bf16(p * sV) = bf16(p) * sV`; the two paths therefore
  compute the same values up to fp32 summation order. **There is no
  approximate path**: both are exact sparse attention over the same
  selected keys.
- Small batches split the 2048 selected keys over up to 16 CTAs and merge
  the partials with an LSE combine; the split count depends on the number
  of query rows and the SM count (`ML5/sparse_mqa_triton.py:716-735`,
  merge `:586-671`). The Blackwell build may use external FlashMLA SM100
  sparse-MQA kernels (`ML5/sparse_mqa.py:143-166`), whose source is not in
  the tree; this spec follows the Triton kernels (used on Hopper and in
  precompiled builds).

**The reference is not batch-invariant**: split-K count, MXFP8 GEMM tiling,
platform-dependent activation quantization and logit dtypes (sections 2, 5)
and nondeterministic top-k ties all change bits with batch shape or GPU.

**What a port needs for verify == serial decode, bit for bit.**

1. Write the K/V rows and the indexer keys of all n verify tokens before
   scoring or attending any of them; row i (position p0 + i) uses the
   causal end p0 + i inclusive. All quantization (K/V per 128 group,
   indexer key per token, indexer query per head) depends only on the
   token's own values, so cache contents are batch-independent.
2. Projections (QKV, `wq_b`, `wk|weights_proj`, `wo`): row-independent
   reduction order (the rule our Nemotron extension already follows for
   `DecodeBatch`).
3. Index scores: fixed order (d = 0..127 per head, heads 0..3), fp32, same
   kernel for prefill, decode and verify.
4. Top-k: a deterministic total order, e.g. by (score descending, position
   descending), or any fixed rule. The reference has none, so any rule is
   as valid as the reference.
5. Attention: iterate S_t in a canonical order (ascending position) with a
   fixed tiling and split structure that does not depend on the number of
   query rows; fixed LSE merge order.
6. With L <= 2048, skip scoring (S = all positions), but still write the
   indexer key.

Rejected draft tokens leave K/V and indexer rows that the next step
overwrites; no row ever reads a later position, so nothing else needs
rolling back.

## 11. Pseudo-code: one decode step of one attention layer

```c++
constexpr int D = 3072, H = 16, HD = 256, HI = 4, HDI = 128, TOPK = 2048;
constexpr float SM_SCALE = 1.0f / 16.0f;
constexpr float W_SCALE  = 0.044194173824159216f;   // 1/sqrt(128*4)

float pow2ceil(float y) {                     // y >= 0, finite
  if (y == 0.0f) return 0.0f;
  return bit_cast<float>((bit_cast<uint32_t>(y) + 0x007FFFFFu) & 0x7F800000u);
}
void quant_e4m3(const float* a, int n, uint8_t* a8, float* sigma) {  // one scale for n values
  float m = 0; for (i < n) m = max(m, fabs(a[i]));         // amax floor 0
  *sigma = pow2ceil(m / 448.0f);
  float inv = (*sigma == 0) ? 0 : 1.0f / *sigma;           // exact
  for (i < n) a8[i] = e4m3fn_rne(clamp(a[i] * inv, -448.f, 448.f));
}

// x: bf16[D] = RMSNorm(attention_norm, eps 1e-5) of the residual read. p: 0-based position.
bf16[D] attention_decode(Layer& Lr, const bf16 x[D], int p) {
  const int L = p + 1;
  // 1. main projections (MXFP8 weights; bf16 activations, fp32 accumulate)
  bf16 qkv[4096 + 256 + 256] = gemm(x, Lr.Wqkv);           // q heads 0..15, then k, then v
  // 2. K/V cache row p: 4 groups of 128, scales sK0 sK1 sV0 sV1
  quant_e4m3(k[0..127]) -> Lr.kv[p].K8[0..127], sK0;  quant_e4m3(k[128..255]) -> K8[128..255], sK1;
  quant_e4m3(v[0..127]) -> Lr.kv[p].V8[0..127], sV0;  quant_e4m3(v[128..255]) -> V8[128..255], sV1;
  // 3. indexer
  bf16 u[D]     = layer_norm(x, Lr.gq, Lr.bq, 1e-6);                // bf16 out
  bf16 qi[512]  = gemm(u, Lr.Wq_b);                                 // MXFP8 weights
  bf16 kw[132]  = gemm(x, Lr.Wk_wp);                                // BF16 weights: kI[0..127], w[128..131]
  float kn[128] = round_bf16(layer_norm_f32(kw[0..127], Lr.gk, Lr.bk, 1e-6));
  quant_e4m3(kn, 128) -> Lr.idx[p].K8, Lr.idx[p].sigma;             // written before scoring
  int S[TOPK]; int nS;
  if (L <= TOPK) { for (s < L) S[s] = s; nS = L; }
  else {
    uint8_t q8[HI][HDI]; float om[HI];
    for (h < HI) { float sq; quant_e4m3(&qi[h * HDI], HDI, q8[h], &sq);
                   om[h] = float(kw[128 + h]) * sq * W_SCALE; }
    for (s < L) {                                                   // fp32, fixed order
      float acc = 0;
      for (h < HI) { float dot = 0; for (d < HDI) dot += e4m3_to_f32(q8[h][d]) * e4m3_to_f32(Lr.idx[s].K8[d]);
                     acc += om[h] * max(dot * Lr.idx[s].sigma, 0.0f); }
      I[s] = acc;
    }
    nS = TOPK; select_topk(I, L, TOPK, S);       // deterministic tie rule; then sort S ascending
  }
  // 4. sparse MQA, 16 heads over the same nS rows
  bf16 o[H][HD];
  for (h < H) {
    float m = -INF, Z = 0, acc[HD] = {0};
    for (j < nS) { const Row& r = Lr.kv[S[j]];
      float l = SM_SCALE * (r.sK0 * dot(q[h][0..127], r.K8[0..127]) + r.sK1 * dot(q[h][128..255], r.K8[128..255]));
      float mn = max(m, l), c = exp(m - mn), e = exp(l - mn);
      Z = Z * c + e;
      for (d < 128) acc[d] = acc[d] * c + e * r.sV0 * e4m3_to_f32(r.V8[d]);
      for (d = 128; d < 256) acc[d] = acc[d] * c + e * r.sV1 * e4m3_to_f32(r.V8[d]);
      m = mn; }
    for (d < HD) o[h][d] = bf16(acc[d] / Z);
  }
  // 5. output projection (MXFP8 weights)
  return gemm(flatten(o), Lr.Wo);                                  // bf16[D]
}
```

Prefill and verify run the same per-row computation: all rows' projections
first, then all cache writes (sections 4 and 5), then per row the selection
over positions 0..p_row and the attention. The MTP layer is the same
function with its own weights and caches.

## 12. Differences of NVIDIA's `nemotron_shortcut/nvidia/sdsa` (not this checkpoint)

Read: `NS/sdsa/attention.py` (all), `NS/sdsa/prefill.py:1-143` and
`:215-269`, `NS/sdsa/mask.py`, `NS/sdsa/__init__.py`, `NS/model.py:79-230`;
`backend.py`, `nvfp4_native.py`, `dcp.py`, `flashinfer_ops.py` and
`sdsa_cache.py` were only skimmed, since the module cannot load this
checkpoint.

- Indexer: one query and one key projection of 128 each (`q_proj`,
  `k_proj`, `NS/model.py:181-192`), no LayerNorms, no per-head weights; key
  formats NVFP4 (E2M1 + E4M3 scale per 16) or BF16 (`NS/sdsa/prefill.py:48-54`),
  scored by FlashInfer `indexer_scores` (`NS/sdsa/attention.py:624-640`).
- Selection: exact top-K by a dense selector or a fused sampled-threshold
  selector (`NS/sdsa/prefill.py:3-16`); prefill "union" core attends a
  group's union of keys with a per-row bitmask (`NS/sdsa/mask.py`), still
  exact per row.
- MTP index sharing: the MTP layer can skip its indexer and reuse the
  trunk's selection, inserting the row's own causal position by replacing
  the oldest selected key (`NS/sdsa/attention.py:83-111`, `:176-196`,
  `:404-415`). ML5 rejects this (`CFG:641-644`).
- Core: same MQA shape and scale `256^-0.5` (`NS/sdsa/attention.py:380-393`),
  K/V cache BF16, FP8 or NVFP4.

## 13. OPEN points

1. **Reference numerics depend on the GPU.** Hopper: MXFP8 weights with
   bf16 activations (Marlin W8A16) and fp32 index logits. Blackwell: MXFP8
   activation quantization and bf16 index logits. Which one Mistral
   validated is not stated (the README targets H100/H200 FP8). This spec
   recommends Hopper semantics. Checked: `kernels/linear/__init__.py:611-621`,
   `mxfp8/marlin.py:19-25`, `DG:694-739`, `MCFG:74-84`.
2. **MTP K/V precision**: fp8 in the reference vs `mtp.dsa.fp8_kv_cache:
   false` (section 9). Checked: no consumer of `dsa_fp8_kv_cache` in the
   fork; the draft shares `cache_config`. This extension follows the
   reference (fp8).
3. **Settled: fake-quantized weights.** The BF16 attention weights are not
   `e4m3(W/s) * s` (model.md 7.2); the served weight is that rounding.
4. **Top-k ties** at the 2048th score: nondeterministic in the reference;
   the port must pick a rule.
5. **FP8 rounding mode**: round-to-nearest-even assumed (Triton's default
   for `.to(tl.float8e4nv)`; the clamp precedes it). The SM100 FlashMLA
   sparse-MQA kernels (external CMake project) could not be inspected.
6. **Current token not forced** into the selection for L > 2048, and no
   local window: that is what the reference does (checked ML5 indexer,
   `SAI`, `TOPK`, sparse MQA). Whether training (Megatron) did the same is
   unknown.
7. **Training-time details** not visible in the inference fork (for
   example the bf16 rounding of the indexer key LayerNorm output and the fp8
   KV quantization during training). The fork is the only reference
   available.
