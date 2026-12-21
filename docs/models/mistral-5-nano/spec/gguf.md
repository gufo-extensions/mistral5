# Mistral 5 Nano from GGUF files: loading specification

How the extension runs the model from the GGUF files that llama.cpp's converter
writes (architecture `nemochonk`), as Unsloth and ggml-org publish them. The
forward pass is the one in [model.md](model.md); this document says which GGUF
tensor feeds which part of it, how each storage type reaches the kernels, and
where the GGUF path computes differently from the consolidated checkpoint.

## 0. Sources

| Tag | Source |
| --- | --- |
| CONV | llama.cpp b13524 (`f863e4313`), `conversion/nemochonk.py` (`NemoChonkModel`), `conversion/pixtral.py`, `conversion/llava.py` |
| LCPP | llama.cpp b13524, `src/models/nemochonk.cpp` (hparams, tensor shapes, graph) |
| UNS | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` @ `230bd63684ec5070de38c6feecec8ce2767de429` (headers read 2026-12-19) |
| GGO | `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` @ `f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b` |

GGUF dimensions are written as GGUF stores them, `[ne0, ne1, ...]`: `ne0` is
the contiguous axis. A matrix `[in, out]` is `out` rows of `in` values, the
same row-major `[out][in]` the consolidated checkpoint holds.

## 1. Files

One model is up to three files:

| File | Contents | UNS name |
| --- | --- | --- |
| Trunk | 40 blocks, embedding, head, final norm (`general.type = model`) | `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` (53.4 GB, split) |
| MTP | block 40 alone, with its own `token_embd` and `output` (`nextn_predict_layers = 1`, `block_count = 41`) | `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.5 GB) |
| Vision | Pixtral encoder and projector (`general.architecture = clip`, `general.type = mmproj`) | `mmproj-BF16.gguf` (3.4 GB) |

- The trunk carries no MTP tensors: CONV exports the MTP block separately
  (`--mtp`), and LCPP refuses a trunk that holds one without loading it as a
  draft model.
- Gufo's `GgufReader` opens the split trunk as one tensor set
  (`OpenSplitFileSet`). Gufo 0.43 does not know GGML type 39 (MXFP4), so every
  file opens with `allow_unsized_tensors` (as the Nemotron extension does for
  NVFP4), and the provider sizes type-39 tensors itself.
- The model ID `mistral-5-nano-q4kxl` installs all three into one store
  directory, keeping UNS's paths (the trunk in `UD-Q4_K_XL/`). The provider
  finds the MTP and vision files by name (`mtp-*.gguf`, `mmproj-*.gguf`, the
  first by name) in the trunk's directory or its parent; `--mmproj FILE`
  names the vision file explicitly. Each opens only when used: the vision file
  unless `--no-vision`, the MTP file with `--speculative mtp`.
- The probe takes a file whose `general.architecture` is `nemochonk` and
  whose metadata gives a `Config` (section 2). A file with
  `nextn_predict_layers > 0` (the MTP file) is refused.

### 1.1 Variants

| UNS variant | Routed experts | Other matrices | Status |
| --- | --- | --- | --- |
| UD-Q4_K_XL | MXFP4 | Q8_0 | this specification |
| UD-Q8_K_XL | MXFP4 | BF16 | the same loader: BF16 matrices as in the checkpoint path (MXINT8 copies by default) |
| GGO MXFP4 | MXFP4 | Q8_0 (indexer `proj` BF16) | the same loader |
| Q3_K_XL, IQ3_XXS, Q2_K_XL, IQ2_XXS | not read yet | | needs K/IQ kernels; OPEN |

The routed experts are MXFP4 in every variant read so far, as in Mistral's
checkpoint: CONV repacks the checkpoint's codes and scales without
requantizing them (`_mxfp4_expert_tensor`).

## 2. Metadata → `Config`

| `Config` field | GGUF key (prefix `nemochonk.`) | Nano |
| --- | --- | --- |
| `hidden_size` | `embedding_length` | 3072 |
| `blocks` | `block_count` (40) and the per-block arrays below | |
| mixer kind of block b | `attention.head_count_kv[b]`: 0 = GDP, 1 = attention | 32 GDP, 8 attention |
| FFN kind of block b | `feed_forward_length[b] > 0`: dense; `expert_feed_forward_length[b] > 0`: MoE; both 0: none | |
| `num_heads`, `num_kv_heads` | `attention.head_count`, `head_count_kv` of an attention block | 16, 1 |
| `head_dim` | `attention.key_length` (= `value_length`) | 256 |
| `dense_ffn_hidden` | the nonzero `feed_forward_length` | 12288 |
| `vocab_size` | `vocab_size` | 262144 |
| `max_positions` | `context_length` | 1048576 |
| `norm_eps` | `attention.layer_norm_rms_epsilon` | 1e-5 |
| `dsa.norm_eps` | `attention.layer_norm_epsilon` | 1e-6 |
| `dsa.top_k`, `num_heads`, `head_dim` | `attention.indexer.top_k`, `.head_count`, `.key_length` | 2048, 4, 128 |
| `moe.num_experts`, `experts_per_token` | `expert_count`, `expert_used_count` | 512, 10 |
| `moe.expert_hidden` | the nonzero `expert_feed_forward_length` | 4096 |
| `moe.latent_size` | `moe_latent_size` | 768 |
| `moe.num_shared_experts` | `expert_shared_count` | 1 |
| `moe.routed_scale` | `expert_weights_scale` | 3.16 |
| renormalized sigmoid routing | `expert_weights_norm = true`, `expert_gating_func = 2` (sigmoid) | |
| router bias added to the scores | `router_bias_space = "score"` | |
| `gdp.num_qk_heads`, `num_v_heads` | `ssm.group_count`, `ssm.time_step_rank` | 24, 24 |
| `gdp.qk_head_dim` | `ssm.state_size` | 128 |
| `gdp.v_head_dim` | `ssm.inner_size / ssm.time_step_rank` | 64 |
| `gdp.conv_kernel` | `ssm.conv_kernel` | 4 |
| `gdp.num_householder` | not stored; CONV requires 3 | 3 |
| `squared_relu_clamp` | not stored; CONV requires 16 | 16 |
| `wide_residual.num_residuals` | `hyper_connection.count` | 3 |
| `wide_residual.max_forget` | not needed: CONV bakes it into `hc_*_mix` (3.2) | |
| decay lower bound | `ssm.decay_min` (absent in UNS: none) | |

The loader rejects anything else LCPP rejects (`load_arch_hparams`), and a
`router_bias_space` other than `score`.

## 3. Trunk tensors

GGUF block b is the consolidated checkpoint's block b: CONV merges a mixer
sublayer and the FFN sublayer after it into one block (`blocks`, `block_ids`).

### 3.1 Mapping

| GGUF (`blk.b.` …) | UNS type | Shape | Our field | Transform |
| --- | --- | --- | --- | --- |
| `attn_norm.weight` | F32 | [3072] | `mixer_norm` | none |
| `hc_attn_read.weight` | F32 | [3] | mixer `read` | none: already `σ(r)` (3.2) |
| `hc_attn_write.weight` | F32 | [3] | mixer `omega` | none: already `2σ(w)` |
| `hc_attn_mix.weight` | F32 | [3, 3] | mixer `rho` | the diagonal; off-diagonal must be 0 |
| `ffn_norm.weight`, `hc_ffn_{read,write,mix}.weight` | F32 | | `ffn_norm`, FFN factors | as above |
| `hc_moe_read.weight` | F32 | [3] | `shortcut.read` | none |
| `ffn_pre_exp_norm.weight` | F32 | [3072] | `shortcut_norm` | none |
| GDP `attn_q.weight` | Q8_0 | [3072, 3072] | `gdp.in`, rows 0..3071 | none |
| GDP `attn_k.weight` | Q8_0 | [3072, 9216] | `gdp.in`, k rows | undo the update reorder (3.3) |
| GDP `attn_v.weight` | Q8_0 | [3072, 4608] | `gdp.in`, v rows | undo the update reorder |
| GDP `attn_gate.weight` | Q8_0 | [3072, 1536] | `gdp.in`, z rows (`wo_gate`) | none |
| GDP `ssm_alpha.weight` | Q8_0 | [3072, 24] | `gdp.in`, decay rows (`w_decay`) | none |
| GDP `ssm_beta.weight` | Q8_0 | [3072, 72] | `gdp.in`, beta rows | undo the update reorder |
| GDP `ssm_conv1d.weight` | F32 | [4, 16896] | `gdp.conv` [q\|k\|v channels][4] | undo the update reorder on the k and v channels |
| GDP `ssm_a.weight` | F32 | [24] | decay rate | holds `-exp(A_log)`, not `A_log` (3.2) |
| GDP `ssm_dt.bias` | F32 | [24] | `gdp.dt_bias` | none |
| GDP `ssm_norm.weight` | F32 | [1536] | `gdp.o_norm` | none |
| GDP `attn_output.weight` | Q8_0 | [1536, 3072] | `gdp.out` | none |
| attention `attn_q/k/v.weight` | Q8_0 | [3072, 4096/256/256] | `attention.qkv` | stacked q \| k \| v |
| attention `attn_output.weight` | Q8_0 | [4096, 3072] | `attention.wo` | none |
| `indexer.attn_q_b.weight` | Q8_0 | [3072, 512] | `index_q` | none |
| `indexer.attn_k.weight` | Q8_0 | [3072, 128] | `index_kw`, rows 0..127 | none |
| `indexer.proj.weight` | F32 (GGO: BF16) | [3072, 4] | `index_kw`, rows 128..131 | quantized to Q8_0 on the host to stack with `attn_k` (3.4) |
| `indexer.{q,k}_norm.{weight,bias}` | F32 | | `q_norm_w/b`, `k_norm_w/b` | none |
| `ffn_up.weight`, `ffn_down.weight` | Q8_0 | [3072, 12288], [12288, 3072] | `dense_w1`, `dense_w2` | none |
| `ffn_gate_inp.weight` | F32 | [3072, 512] | `moe.gate` | F32 → BF16 if exact (3.4) |
| `exp_probs_b.bias` | F32 | [512] | `moe.bias` | none |
| `ffn_latent_down.weight` | Q8_0 | [3072, 768] | `moe.down` | none |
| `ffn_routed_norm.weight` | F32 | [768] | `moe.latent_norm` | none |
| `ffn_latent_up.weight` | Q8_0 | [768, 3072] | `moe.up` | none |
| `ffn_up_shexp.weight`, `ffn_down_shexp.weight` | Q8_0 | | `shared_w1`, `shared_w2` | none |
| `ffn_up_exps.weight` | MXFP4 | [768, 4096, 512] | `moe.w1` | repack (4.2) |
| `ffn_down_exps.weight` | MXFP4 | [4096, 768, 512] | `moe.w2` | repack |

Top level:

| GGUF | UNS type | Our field | Transform |
| --- | --- | --- | --- |
| `token_embd.weight` | Q8_0 [3072, 262144] | `embeddings` | Q8_0 rows (4.1) |
| `output.weight` | Q8_0 [3072, 262144] | `output` | none |
| `output_norm.weight` | F32 | `final_norm` | none |
| `hc_head_read.weight` | F32 [3] | `readout.read` | none |

Attention blocks have no RoPE in either source, so nothing is permuted.

### 3.2 Constants CONV computes in BF16

CONV computes these factors from the checkpoint's BF16 logits with torch on
BF16 tensors, so each comes out rounded to BF16 and is then stored as F32:

| GGUF | Value | Checkpoint path (model.md 3) |
| --- | --- | --- |
| `hc_*_read` | `bf16(σ(r))` | the same |
| `hc_*_write` | `bf16(2·bf16(σ(w)))` | FP32 `2σ(w)` |
| `hc_*_mix` | `diag(bf16(1 − bf16(max_forget·bf16(σ(−g)))))` | FP32 `fma(σ(−g), −max_forget, 1)` |
| `ssm_a` | `−exp(A_log)`, in A_log's stored dtype | `A_log`, exponentiated in the kernel |

The GGUF path takes them as stored. The write and retention factors then
differ from the checkpoint path by up to half a BF16 ulp. The GDP kernel reads
the decay rate `a` in both paths: the GGUF path uploads `ssm_a`, the checkpoint
path computes `−exp(A_log)` once at upload with the kernels' `expf` (the
value the kernel computed per token before, bit for bit).

### 3.3 Update reorder

CONV stores the rows of GDP `wk`, `wv` and `w_beta` and the k and v channels
of the conv kernel update-major (`_reorder_updates`):

```
checkpoint row (h, u, i)   h < 24 heads, u < 3 updates, i < rows per update
GGUF row       (u, h, i)
```

`i` runs over 128 for k, 64 for v and 1 for beta. The loader permutes the rows
back to head-major. A row of a Q8_0 matrix is whole blocks, so the
permutation moves blocks without touching values.

### 3.4 F32 matrices

The router (`ffn_gate_inp`) and the indexer's `proj` are BF16 in the
checkpoint. CONV widens them to F32 (UNS) or keeps them BF16 (GGO). The loader
narrows an F32 matrix to BF16 when every value has zero low 16 bits; the
kernels then read the same bytes as the checkpoint path. A matrix with a
nonzero low half fails the load: no file read so far has one. Narrowing keeps
reads per token at 88 MB for the 28 routers instead of 176 MB.

The indexer's `proj` is stacked with its Q8_0 `attn_k` into one product
(`index_kw`), so the loader quantizes its 4 rows to Q8_0 on the host with
GGML's rounding (`quantize_row_q8_0_ref`: d = max |w| / 127 as F16, q =
round(w / d)). The checkpoint path's default holds the same rows as MXINT8;
llama.cpp keeps them F32.

### 3.5 MXFP8 scales

CONV quantizes every Q8_0 matrix from the checkpoint's BF16 values. For the
trunk linears that carry MXFP8 scales (`qscale_weight`: attention q, k, v and
output, the indexer's `wq_b`, the shared experts, the dense FFNs, the MTP
module's `eh_proj`), it ignores the scales: their Q8_0 stands for the BF16
master weight `W`, not for the weight the model was trained and is served
with, `W_eff = e4m3(W / s) · s` (model.md 7.2), which the checkpoint path
uses. The GGUF path cannot restore the rounding: the scales are not in the
file, and Q8_0 has already rounded `W`. Measured by `mistral5.gguf` on 16
sampled rows per tensor: Q8_0 lies 0.5 to 0.9 % (relative RMS) from `W` and
2.8 to 3.6 % from `W_eff`, about as far as `W` itself lies from `W_eff`.
llama.cpp runs the same values.

## 4. Storage types on the device

### 4.1 Q8_0

A GGML Q8_0 block is 34 bytes: an F16 scale `d`, then 32 int8 codes `q`.
Element j of the block is `q[j] · d`, exact in FP32 (8 × 11 significant bits).

On the device a Q8_0 matrix becomes `WeightFormat::kQ8_0`:

- codes `[rows][cols]` int8, biased by 128 as for MXINT8, rows `pitch` bytes
  apart (`ProductPitch`);
- scales `[rows][cols / 32]` F16.

Decode and verification passes (up to 8 activation rows) run the GEMV of
the other formats on the vector units: each lane sums 16 columns of a block
in FP32 from zero (BF16 activations, codes exact) and adds `d` times that
sum to its FP32 accumulator, then a fixed tree adds the lanes. These
products are exact up to FP32 rounding, and every width up to 8 gives the
same bits.

Prefill passes (every pass of a prompt, whatever its rows) run the matrix
cores on F16 operands, as
Gufo's native support does: each weight becomes `q · d` rounded once to F16
(an error of at most 2^-11 of the weight, or 2^-25 as an F16 subnormal,
below the block's own step `d` for every scale from 2^-21 on), and each BF16
activation becomes F16 (exact from 2^-17 to 65504; smaller magnitudes lose
low bits, larger ones saturate). A block is two F16 WMMAs of K = 16 from
zero. The 256-column segments of the MX formats stay (`kSegmentSteps` in
`kernels/rocm/gemm.hip`): each segment's accumulator starts from zero and
the segments add into the FP32 total in order, so every split count and
pass width of the matrix-core kernels gives the same bits; they agree with
the GEMV to rounding. `mistral5.products` measures the F16 rounding: its
outputs lie 0.8 to 2.3 · 10^-4 of Σ|ab| from the exact product, against
at most 1.5 · 10^-6 for the F16 operands themselves. Over the four texts
of QUALITY.md, prefill passes are as close to the checkpoint's BF16 run as
decode passes (QUALITY.md, "GGUF files"). Neither path quantizes
activations to 8 bits (vLLM's dynamic MXFP8 activations, model.md 7.4, are
not reproduced; llama.cpp quantizes them for its Q8_0 products).

The embedding stays Q8_0. A token's row is widened on lookup to `q · d` in FP32,
then rounded to BF16 like the checkpoint path's BF16 rows.

### 4.2 MXFP4

A GGML MXFP4 block is 17 bytes: an E8M0 scale, then 16 bytes of codes, where
element j < 16 is the low nibble of byte j and element j + 16 is the high
nibble. Our `Mxfp4Experts` holds pairs (element 2k in the low nibble of byte
k) and the scales in a separate array, as the checkpoint stores them. The
loader repacks every block; the codes and scales are the checkpoint's own.

A GGUF expert tensor `[in, out, experts]` is `experts` matrices of `out` rows,
expert-major, as `Mxfp4Experts` expects.

## 5. MTP file

Block 40 of the MTP file maps like an attention + MoE block of 3.1, with these
differences:

| GGUF (`blk.40.` …) | Our field |
| --- | --- |
| `nextn.eh_proj.weight` Q8_0 [6144, 3072] | `mtp.linear` (input order: embedding, then hidden state, as LCPP `ggml_concat(e, h)`) |
| `nextn.enorm.weight`, `nextn.hnorm.weight` | `norm_e`, `norm_h` |
| `nextn.shared_head_norm.weight` | `mtp.norm` |
| `attn_norm.weight` | `attention_norm` |
| `ffn_pre_exp_norm.weight` (LCPP: optional) | `shortcut_norm`; absent → the FFN norm's output |

- The block has no `hc_*` tensors: the MTP runs on a plain residual (model.md 9).
- The file's `token_embd` and `output` are not read: the MTP shares the
  trunk's embedding and head (model.md 9), and their 3.2 GB stay unmapped.
  CONV writes the trunk's tensors into both files.
- The draft head is the trunk's Q8_0 head, with its sign copy for the
  shortlist (model.md 9.1; the checkpoint path drafts with an MXINT8 head).

## 6. Vision file

The mmproj holds the checkpoint's vision tensors in BF16, with norms and the
patch merger in F32. CONV permutes nothing for Mistral-format checkpoints
(`is_mistral_format`).

| mmproj | Our field |
| --- | --- |
| `v.patch_embd.weight` | `patch_conv` |
| `v.pre_ln.weight` F32 [2048] | `ln_pre` |
| `v.blk.l.attn_{q,k,v,out}.weight` | `wq`, `wk`, `wv`, `wo` |
| `v.blk.l.ln1.weight`, `ln2.weight` | `attention_norm`, `ffn_norm` |
| `v.blk.l.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` | `w1`, `w3`, `w2` |
| `mm.input_norm.weight` | `pre_mm_norm` |
| `mm.patch_merger.weight` F32 [8192, 2048] | `merging_layer`, narrowed to BF16 if exact (3.4) |
| `mm.1.weight`, `mm.2.weight` | `w_in`, `w_out` |

The `clip.vision.*` keys give `VisionConfig`: `image_size` 1540, `patch_size` 14,
`embedding_length` 2048, `feed_forward_length` 6144, `block_count` 30,
`head_count` 16, `spatial_merge_size` 2, `rope.freq_base` 1e4. The image token
IDs come from the trunk's tokenizer. Preprocessing stays mistral-common's
(vision.md 3), whatever `clip.vision.image_resize_algo` says.

## 7. Tokenizer and template

- `tokenizer.ggml.model = gpt2` and `tokenizer.ggml.pre = tekken-num3`; CONV
  writes the Tekken vocabulary (`MistralVocab`) with its merges.
- The loader builds our Tekken tokenizer from `tokenizer.ggml.tokens` and
  `tokenizer.ggml.token_type`: the leading control tokens (type 3, 1000 in
  UNS) by name, every later token (type 1) from GPT-2's byte-to-unicode
  strings back to bytes (token 1000 is `Ā`, byte 0x00). IDs are ranks, as in
  `tekken.json`; the merges are not needed. `mistral5.gguf` checks that every
  ID has the same bytes and kind as in the checkpoint's `tekken.json`.
- The chat template stays ours (`chat_template.cpp`, v15). The GGUF's
  `tokenizer.chat_template` is not used.

## 8. Checks

- **Repacks** (`mistral5.products`): Q8_0 rows under the update reorder, the
  MXFP4 nibble order, the decay rate's `-exp`, and the Q8_0 embedding lookup
  against host references.
- **Values** (`mistral5.gguf`, CPU): every bound trunk and MTP tensor against
  the checkpoint's, on 16 sampled rows per tensor and four experts per block.
  Norms, biases, routers and the factors (σ, 2σ and the retention computed
  from the checkpoint's logits) are equal; `ssm_a` equals `-exp(A_log)`
  within FP32; the MXFP4 experts are identical; Q8_0 lies 0.5 to 0.9 %
  (relative RMS) from the BF16 weights (3.5).
- **Products:** Q8_0 products against an FP64 host sum at every width the
  engine uses: the GEMV within 3.4e-7 of the exact product, the matrix-core
  kernels within 1.5e-6 of their F16 operands' product (2.3e-4 from the
  exact one), each with the same bits for every pass width and split
  count.
- **Against the checkpoint and llama.cpp:** `mistral5_weights_probe` on the
  four texts of 2,048 tokens against the checkpoint's BF16 run, and
  `tools/llama_parity/llama_kl` running llama.cpp (Vulkan) on the same
  files and texts. No bit identity is expected: llama.cpp quantizes
  activations for its Q8_0 products, we do not. Results in QUALITY.md
  ("GGUF files").
- **MTP:** drafting gives the tokens of plain decoding (`mistral5_mtp_bench`).
- **Vision:** the mmproj file's encoder output equals the checkpoint's
  (`mistral5_vision_encoder_test fixture`).

## 9. OPEN

- K/IQ expert formats of the smaller UNS variants.
- Whether `ssm.decay_min` is ever set (LCPP clamps the decay when it is).
