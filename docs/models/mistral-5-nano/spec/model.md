# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): forward-pass specification

Scope: everything in the text forward pass except the internals of the two
mixers. For the GDP mixer (`layers.N.attention.*` with decay, convs, `w_beta`)
and for the sparse attention with its indexer, only the interface is given
(section 2.5). The vision tower is specified in vision.md.

Which code is authoritative: the consolidated (Mistral-format) checkpoint
loads through **`MistralLarge5ForCausalLM`**. `_remap_mistral_large5_args`
sets `architectures = ["MistralLarge5ForCausalLM"]` (CFG:64-66). The registry
maps that name to `vllm.models.mistral.mistral_large5`
(`git:vllm/model_executor/models/registry.py:180-187`), whose package exports
`nvidia/model.py` and `nvidia/mtp.py`
(`git:vllm/models/mistral/mistral_large5/__init__.py`). The weight names of
this checkpoint are mapped in ML5/model.py:119-124 and 234-303.

`vllm/models/nemotron_shortcut` is NVIDIA's HF format (fused `in_proj`). It is
used here only as a second view of the training math. Section 11 lists where it
differs.

## 0. Sources, abbreviations, notation

| Abbrev. | Path |
| --- | --- |
| R | `vllm-fork:` (vLLM fork, commit `16916ca`) |
| ML5 | R/`vllm/models/mistral/mistral_large5/nvidia` |
| NS | R/`vllm/models/nemotron_shortcut/nvidia` |
| CFG | R/`vllm/transformers_utils/configs/mistral.py` |
| LP | `git:vllm/models/mistral/common/layer_pattern.py` (read via `git show HEAD:`; outside the sparse checkout) |
| `git:` | any file read with `git show HEAD:<path>` in R |
| P | `params.json` of the checkpoint (`checkpoint: params.json`) |
| HDR | safetensors headers of the 4 shards (`checkpoint: headers/*.json`; JSON metadata only, no tensor data read) |
| IDX | `consolidated.safetensors.index.json` (HF snapshot `9cd610c3…`) |

`vllm-fork:` is Mistral's vLLM fork, `github.com/mistral/Mistral5-NemoChonk-Preview` at commit `16916ca8` ("NEMOCHONK!!").

Notation:
- `T` is the number of tokens and `H = 3072` the hidden size.
- `bf16(x)` is round-to-nearest-even to BF16.
- `σ(x) = 1/(1+e^-x)`.
- Linear maps are `y = x·Wᵀ` with `W` stored `[out, in]` (PyTorch convention).
- No linear in the trunk has a bias. The indexer's LayerNorms do; they are out of scope.

## 1. Hyperparameters (P, CFG:500-645)

| Quantity | Value | Source |
| --- | --- | --- |
| hidden `H` | 3072 | P `dim` |
| sublayers (pattern length) | 72; 40 decoder blocks | P `n_layers`, `hybrid_layer_pattern`; CFG:536-549 |
| vocab | 262144 | P |
| RMSNorm eps (all trunk/MoE/MTP RMSNorms) | 1e-5 | P `norm_eps` → `rms_norm_eps` (CFG:228) |
| positional encoding | none (NoPE). `rope_theta` is present but unused; DSA `rope_head_dim 0` | P `nope:"nope"`; ML5/gdp.py:1526-1535 ("Gated DeltaNet reads no positions"); ML5/mtp.py:280 (`del positions`) |
| DSA attention | 16 query heads × 256, 1 KV head × 256 (MQA), scale 256^-0.5, top-k 2048; indexer 4 heads × 128, LN eps 1e-6, FP8 indexer, FP8 KV cache | P `dsa`; ML5/sparse_mqa.py:740-813 |
| GDP | 24 qk heads × 128, 24 v heads × 64, conv 4, 3 Householder steps | P `gdp` |
| dense FFN | 3072 → 12288 → 3072, clamped squared ReLU, clamp scale 16 | P `hidden_dim`, `ffn_type`, `squared_relu_tanh_clamp_scale`; CFG:519-534 |
| MoE | 512 experts, top-10, `routed_scale` 3.16, expert 768 → 4096 → 768, latent 768 with RMSNorm, 1 shared expert 3072 → 4096 → 3072, sigmoid scores, normalized top-k, load-balancing bias in score space, shortcut MoE | P `moe`; CFG:578-596 |
| wide residual | 3 streams, `max_forget` 0.1 (`write_init_scale` 0.01 and `retention.init` 0.999 are training inits, not read) | P `residual.wide_residual`; CFG:574-576 |
| logits | FP32, untied head, no soft-cap | P `unemb_logits_in_fp32`, `tied_embeddings:false`, `softmax_tanh_gating:null`; CFG:636-637; ML5/model.py:1059-1070 |
| MTP | 1 layer, reused for depth 3 (draft 3 tokens), Megatron norms, MoE with shortcut, DSA with its own caches (K/V FP8 as served, attention.md 9) | P `mtp`; CFG:850-939 |

## 2. Layer structure

### 2.1 Pattern → blocks

`hybrid_layer_pattern` (P) is
`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`.

There are 72 characters, one per sublayer:
- `M` is a GDP mixer and `*` is a DSA sparse attention mixer.
- `-` (dense) and `E` (MoE) are feed-forwards. Each belongs to the mixer
  immediately before it (LP:9-41).
- A mixer followed directly by another mixer has no FFN.

`blocks_of_sublayers` assigns each sublayer to its block (LP:44-52).

Blocks (`b:sublayer` of the mixer, G = GDP, A = DSA; `+D n` = dense FFN at sublayer n; `+E` = MoE stored at the mixer's sublayer):

```
 0:0G+D1   1:2G+D3   2:4G      3:5A+E    4:7G+E    5:9G+E    6:11G     7:12A+E
 8:14G+E   9:16G+E  10:18G+E  11:20G    12:21A+E  13:23G+E  14:25G+E  15:27G+E
16:29G    17:30A+E  18:32G+E  19:34G+E  20:36G+E  21:38G    22:39A+E  23:41G+E
24:43G+E  25:45G+E  26:47G    27:48A+E  28:50G+E  29:52G+E  30:54G+E  31:56G
32:57A+E  33:59G+E  34:61G+E  35:63G    36:64A+E  37:66G+E  38:68G+D69 39:70G+D71
```

Counts:
- 20 GDP+MoE blocks.
- 8 GDP blocks without FFN. Each is the block right before a DSA block.
- 8 DSA+MoE blocks.
- 4 GDP+dense blocks (the first two and the last two).

All 8 DSA blocks have their own indexer: the `dsa.sharing` entry is `full` at
sublayers 5, 12, 21, 30, 39, 48, 57 and 64 (P; LP:78-125).

### 2.2 Checkpoint naming (HDR, checked against the loader)

Layer numbers in `layers.N.` are **sublayer positions** in the pattern. HDR has
44 distinct indices out of 0..71.

- The mixer and its `attention_norm`/`attention_connection` are stored at the
  mixer's sublayer.
- A dense FFN (`ffn.ffn.w1/w2`, `ffn_norm`, `ffn_connection`) is stored at its
  own `-` sublayer: 1, 3, 69, 71.
- An MoE (`gate`, `router_biases`, `experts.E.*`, `shared_experts.*`,
  `routed_expert_*`, `shortcut_moe_pre_norm`, `shortcut_moe_reader`,
  `ffn_norm`, `ffn_connection`) is stored **at the mixer's sublayer `n`**, not
  at the `E` position `n+1`. HDR: `gate.weight` exists exactly at
  5, 7, 9, 12, …, 66, which are mixer sublayers.

The loader maps sublayer `n` to block `blocks_of_sublayers[n]` (ML5/model.py:276-303). For `n+1` and `n`, both map to the same block, so either convention works.

Name mapping (ML5/model.py:119-124, 234-273):

| Checkpoint (`layers.n.` …) | vLLM module | Role |
| --- | --- | --- |
| `attention_norm.weight` | `input_layernorm` | RMSNorm before the mixer |
| `attention_connection.reader.read_logit` [3] | `attention_wide_residual.read_logit` | mixer read |
| `attention_connection.writer.write_logit` [3] | `attention_wide_residual.write_logit` | mixer write |
| `attention_connection.writer.discount.retention_logit` [3] | `attention_wide_residual.retention_logit` | mixer retention |
| `ffn_norm.weight` | `post_attention_layernorm` | RMSNorm before the FFN (dense or shared expert) |
| `ffn_connection.{reader.read,writer.write,writer.discount.retention}_logit` | `ffn_wide_residual.*` | FFN read/write |
| `shortcut_moe_pre_norm.weight` | `mlp.shortcut_norm` | RMSNorm of the routed path |
| `shortcut_moe_reader.read_logit` [3] | `mlp.shortcut_wide_residual.read_logit` | routed-path read (no write logits: the MoE has a single write) |
| `ffn.ffn.w1/w2` | `mlp.w1/w2` | dense FFN |
| `gate`, `router_biases`, `routed_expert_down_proj`, `routed_expert_norm`, `routed_expert_up_proj`, `shared_experts.w1/w2`, `experts.E.w1/w2` | `mlp.*` | MoE |
| `attention.decay.A_log`, `.dt_bias`, `attention.wo` | `self_attn.A_log`, `.dt_bias`, `self_attn.o_proj` | mixer |
| top level: `tok_embeddings`, `norm`, `output`, `wide_residual_readout.read_logit` | `model.embed_tokens`, `model.norm`, `lm_head`, `model.wide_residual_readout` | |
| `mtp_*` | the MTP model (section 9) | skipped by the trunk loader (ML5/model.py:278) |

### 2.3 Whole model

```
E      = tok_embeddings[ids]                          # [T,3072] BF16, no scaling
S      = [E, E, E]                                    # 3 streams [T,3,3072]; dtype see 3.6
for b in 0..39:  S = Block_b(S)
h_out  = RMSNorm_final( Read(S, readout.read_logit) ) # BF16 [T,3072]
logits = h_out · outputᵀ   (FP32 result)              # [T,262144]
```

Sources:
- Embedding and stream repeat: ML5/model.py:790-798. `wide_embedding: false`
  means all three streams start equal. Image embeddings replace rows of
  `E` before the repeat (vision.md 6).
- Final readout and norm: ML5/model.py:762-768 (the last block's
  `next_wide_reads`) and ML5/model.py:827-831.
- Head: ML5/model.py:1059-1070 and 1162-1163.

### 2.4 One block (order of operations)

ML5/model.py:415-445 (reads) and 447-685 (forward):

```
# reads at block input, both from the SAME streams S (before the mixer writes)
x_mix = RMSNorm(attention_norm)( Read(S, attention_connection.read_logit) )
if ffn == MoE:
    x_sc = RMSNorm(shortcut_moe_pre_norm)( Read(S, shortcut_moe_reader.read_logit) )

u   = Mixer(x_mix)                                     # [T,3072] BF16
S   = Write(S, u, attention_connection.{write,retention}_logit)

if ffn == none: return S
x_f = RMSNorm(ffn_norm)( Read(S, ffn_connection.read_logit) )    # sees the mixer output
if ffn == dense: u = DenseFFN(x_f)                                    # section 5
if ffn == MoE:   u = RoutedLatent(x_sc) + SharedExpert(x_f)           # section 6
S   = Write(S, u, ffn_connection.{write,retention}_logit)
return S
```

Sources:
- The reads are taken at 477, where `input_reads` returns the mixer read and
  the shortcut read.
- Mixer: 524-530.
- Mixer write fused with the FFN read: 549-575.
- MoE: 640-667.
- Final write fused with the next block's reads: 673-685.

Key point: the MoE's routed path (router + routed experts) reads the residual
at the block input, in parallel with the mixer. The shared expert reads after
the mixer's write. Both outputs are added and written once.

Fusion and ordering: the vLLM kernel fuses each write with the following reads,
including the next block's reads and the final readout. Mathematically this is
the sequential order above (ML5/wide_residual.py:176-202). On a single device,
`reduce_update` and all-reduces are no-ops.

### 2.5 Mixer interfaces (internals out of scope)

Both mixers take `x_mix` (BF16 `[T,3072]`, the normed read) and return
`[T,3072]` BF16. Neither uses positions.

- **GDP** (`self_attn = MistralGDPAttention`): `self_attn(positions, normed,
  qkv_gate_input=linear_input)` (ML5/model.py:524-529). `linear_input` is the
  same normed tensor, because GDP projections are BF16 and never pre-quantized.
  It has recurrent state (conv + delta-product state). Tensors (HDR), all BF16:
  - `wq [3072,3072]`, `wk [9216,3072]`, `wv [4608,3072]`, `wo_gate [1536,3072]`
  - `w_beta [72,3072]`, `w_decay [24,3072]`
  - `q_conv1d [3072,4]`, `k_conv1d [9216,4]`, `v_conv1d [4608,4]`
  - `decay.A_log [24]`, `decay.dt_bias [24]`, `o_norm [1536]`, `wo [3072,1536]`

  None of them has a qscale (ML5/fp8_scales.py:3-9, 26-27, 159-172; HDR).
  The shapes match ML5/gdp.py:721-790.
- **DSA** (`MistralSparseMQAAttention`): `self_attn(x_mix,
  normed_hidden_states=x_mix)` (ML5/model.py:530). `qkv_proj` produces q
  `16×256`, k `256`, v `256`. The indexer reads the same normed input,
  attention runs over the indexer's top-2048 keys, then `o_proj`
  (ML5/sparse_mqa.py:740-813). Tensors (HDR):
  - MXFP8 (BF16 + F32 qscale): `wq [4096,3072]`, `wk [256,3072]`,
    `wv [256,3072]`, `wo [3072,4096]`, and the indexer's `wq_b [512,3072]`.
  - BF16: the indexer's `wk [128,3072]` and `weights_proj [4,3072]`
    (vLLM fuses them as `wk_weights_proj [132,3072]`, ML5/indexer.py:570-625).
  - BF16 LayerNorms with weight and bias: `q_input_norm [3072]` and
    `k_norm [128]`, eps 1e-6.

  There is no q/k RMSNorm and no sink tensor. The KV cache is FP8 in the trunk
  (P `dsa.fp8_kv_cache`). The MTP's flag `mtp.dsa.fp8_kv_cache` is false,
  but the reference serves its K/V in the same FP8 format
  ([attention.md](attention.md), section 9).

## 3. Wide residual

State: `S ∈ ℝ^{T×3×H}`. Each block uses two connections; a block without an
FFN uses one. A connection has three FP32 parameters per stream:
`r_s` (read), `w_s` (write) and `g_s` (retention).

The checkpoint stores them as BF16 `[3]` (HDR). vLLM keeps them as FP32
parameters (ML5/wide_residual.py:433-447, 462-470), so their values are
BF16-exact. The MoE shortcut reader has only `r_s`. The final readout has only
`r_s` (`wide_residual_readout.read_logit`).

### 3.1 Read

```
a_s  = bf16(σ(r_s))                               # read factor, rounded to the stream dtype
mix  = Σ_{s=0,1,2} a_s · S[:, s, :]               # FP32 accumulation, s = 0,1,2 in order, fma
x    = bf16(mix)                                  # then RMSNorm (section 4, variant A)
```

Sources:
- Fused kernel: ML5/wide_residual.py:189-196. The factor is
  `div_rn(1, 1+exp(-r))` rounded to the stream dtype; `mix = fma(factor, x, mix)`.
- Rounding to BF16 before the norm: ML5/wide_residual.py:76 (`x = mix.to(w.dtype)`).
- Torch fallback: `matmul(bf16(σ(r)), S)` (ML5/wide_residual.py:442-444).

### 3.2 Write

```
ω_s  = 2·σ(w_s)                                   # FP32
ρ_s  = 1 − 0.1·σ(−g_s)                            # FP32, computed as fma(σ(−g_s), −max_forget, 1)
S[:, s, :] ← round_stream( fma(u, ω_s, S[:, s, :] · ρ_s) )      # u in FP32
```

Sources:
- Fused kernel: ML5/wide_residual.py:166-188. The same `u` is added to all
  three streams, each with its own factors. In the fused kernel the factors
  stay FP32 and there is one rounding per element to the stream dtype.
- Torch fallback (ML5/wide_residual.py:470-484): factors are rounded to the
  stream dtype first, then `addcmul(S·ρ, u, ω)`.
- In the MoE block, `u = routed + shared`, added in FP32 from the two BF16
  tensors inside the kernel (ML5/wide_residual.py:170-176).
- The non-fused branch (`next_wide_reads is None`, used only for a
  pipeline-parallel middle rank) adds them in BF16 first (ML5/model.py:675-678).
  On a single device the last block fuses with the final readout
  (ML5/model.py:762-768), so the FP32 add applies everywhere.

The reads after a write use the **rounded** new streams (ML5/wide_residual.py:182-196: `x` is reassigned after `.to(x.dtype)`).

### 3.3 Final readout

`h_out = RMSNorm(norm.weight)( bf16( Σ_s bf16(σ(r_s^ro))·S_s ) )`.

It is computed like a read (3.1) with `wide_residual_readout.read_logit`, then
the final norm with eps 1e-5 (ML5/model.py:762-768, 831). There is no other
readout term.

### 3.4 Activation function of the wide residual

There is none. The read factors are sigmoid weights (range (0,1), not
normalized to sum 1), the write factor is in (0,2) and the retention is in
[0.9, 1].

Initial values: `write_init_scale 0.01` means `2σ(w)=0.01`, so `w≈−5.29`.
`retention.init 0.999` means `σ(−g)=0.01`. Both are ignored at inference
(CFG:574-576 reads only `num_residuals` and `max_forget`).

### 3.5 Pre-quantized reads (Blackwell only)

When the linear consuming a read takes MXFP8 dynamic activations, the same
kernel also emits the MXFP8 activation. This holds for the FFN read feeding
dense `w1` or `shared_experts.w1`. The activation is quantized from the BF16
normed output (ML5/wide_residual.py:84-112, 529-535). Mathematically this
equals the activation quantization in 7.4.

### 3.6 Stream dtype

ML5 defaults to **BF16 streams**:
- `residual_in_fp32 = getattr(config, "residual_in_fp32", False)` (ML5/model.py:700).
- CFG never sets it (grep in R: only ML5 and NS read the key).
- The stream buffer dtype is `float32 if residual_in_fp32 else dtype`
  (ML5/model.py:222, ML5/wide_residual.py:49).

NVIDIA's path says the streams are FP32 (NS/resid_fast.py:1-37:
`Y = fma(U, 2σ(w), X·(1−0.1σ(−g)))` in FP32; NS/model.py:759-778).
**OPEN:** which one the model was trained with (see 12).

## 4. Norms

All model RMSNorms are plain (`x·w`, no `1+w` offset) with eps 1e-5 and BF16
weights `[3072]` or `[768]`. There is no LayerNorm outside the indexer.

Two numerical variants:

- **Variant A** (fused wide-residual read). Used for `attention_norm`,
  `ffn_norm`, `shortcut_moe_pre_norm` and the final `norm` on CUDA
  (ML5/wide_residual.py:76-80, `enable_fp_fusion=False` at :421):
  ```
  x   = bf16(mix) as f32
  var = div_rn(Σ x², 3072)                 # IEEE division
  y   = bf16( (x · rsqrt(var + eps)) · w ) # one rounding, w in f32
  ```
- **Variant B** (vLLM `RMSNorm`). Used for `routed_expert_norm` [768], all MTP
  norms, and every trunk norm on the non-CUDA fallback of `wide_reads`
  (ML5/wide_residual.py:514-528, which is the path taken on ROCm):
  ```
  x = x as f32; y = bf16( x · rsqrt(mean(x²) + eps) ); out = bf16( y · w )   # bf16 × bf16
  ```
  Sources: `git:vllm/ir/ops/layernorm.py:9-21`. The fused add-norm (MTP)
  works as follows (`layernorm.py:43-62`):
  1. `s = f32(x) + f32(residual)`.
  2. The new residual is `bf16(s)`.
  3. The norm is computed from the **unrounded** FP32 `s` (IR reference;
     vLLM's CUDA kernel not checked, see 12).

The difference between A and B is one extra BF16 rounding before the weight
multiply.

`RMSNorm` dispatches through vLLM's IR op priority
(`git:vllm/config/kernel.py`, `git:vllm/platforms/cuda.py`
`get_default_ir_op_priority`). With Inductor compilation (the serve
default), the priority is `["native"]`, i.e. the IR reference above. With
`enforce_eager` it is `["vllm_c", "native"]`. vLLM's C kernel
(`csrc/layernorm_kernels.cu`) computes `bf16(x·rsqrtf(Σx²/n + eps)·w)` with
one rounding, which is variant A's formula. Under Inductor the native op is
fused with its neighbours. Whether the fused kernel keeps the intermediate
BF16 rounding has not been checked (spec/vision.md 11).

## 5. Dense FFN (blocks 0, 1, 38, 39) and the shared expert

`ClampedReLU2FeedForward` (ML5/mlp.py:72-109) has no gate and no `w3`:

```
a = x · W1ᵀ                       # W1 [I,3072], BF16 out
a = bf16( relu( 16 · tanh( f32(a) · (1/16) ) )² )   # one rounding (Triton: ML5/mlp.py:17-35)
y = a · W2ᵀ                       # W2 [3072,I], BF16 out
```

- Dense FFN: `I = 12288` (`ffn.ffn.w1/w2`).
- Shared expert: `I = 4096` (`shared_experts.w1/w2`, ML5/moe.py:277-381;
  `num_shared_experts 1` → 4096·1).
- Both are MXFP8 linears (section 7.2).
- The clamp scale is P `squared_relu_tanh_clamp_scale = 16`
  (`activation_tanh_clamp_scale`, CFG:532).
- `relu` propagates NaN (`tl.PropagateNan.ALL`).

The activation computes `x·(1/16)` with a multiply by the reciprocal
(`inv_clamp_scale`), not a division. Its docstring says `x/scale`; for
scale 16 the two are identical (power of two).

## 6. MoE (latent "shortcut" MoE, `MistralLatentMoE`, ML5/moe.py:277-453)

Inputs:
- `x_sc`: the shortcut read, normed with `shortcut_moe_pre_norm` (block input
  streams, 2.4).
- `x_f`: the FFN read, normed with `ffn_norm` (after the mixer write).

### 6.1 Router (ML5/moe.py:51-102, 154-192, 307-367)

```
z   = x_sc · W_gateᵀ           # W_gate [512,3072] BF16, product BF16×BF16 → FP32 output (GateLinear out_dtype=float32,
                               #   ML5/moe.py:307-310; git:.../fused_moe/router/gate_linear.py:26-40)
p   = σ(z)                     # FP32
key = p + b                    # b = router_biases [512] FP32; bias in SCORE space (P router_bias_space)
                               #   NaN keys → +inf
E   = top-10 indices of key; ties → lower expert index
      (packed key | (BLOCK_E−1−col), descending: ML5/moe.py:75-90)
g_e = p_e / Σ_{e'∈E} p_e' · 3.16      for e ∈ E   (bias does NOT enter the weights; ML5/moe.py:92-96)
```

Details:
- The torch fallback (ML5/moe.py:178-188) gives the same result, except for
  tie order (`torch.topk`).
- `NORMALIZED_SIGMOID` renormalization is enforced
  (ML5/moe.py:167: "ML5 sigmoid routing always renormalizes").
- There are no expert groups.
- The routing weights are applied by the expert kernel
  (`RoutedScaleMode.ROUTER`, ML5/moe.py:367).

### 6.2 Routed path

```
r    = x_sc · W_downᵀ                 # routed_expert_down_proj [768,3072], BF16 linear → BF16 [T,768]
for e in E:
   h_e = r · W1_eᵀ                    # experts.e.w1  MXFP4 [4096, 768]
   h_e = relu(16·tanh(h_e/16))²       # CLAMPED_RELU2_NO_MUL, limit 16 (ML5/moe.py:364; flashinfer_cutedsl_mxfp4_moe.py:92-110)
   o_e = h_e · W2_eᵀ                  # experts.e.w2  MXFP4 [768, 4096]
y_lat  = Σ_{e∈E} g_e · o_e            # [T,768]
y_rout = RMSNorm_B(routed_expert_norm, eps 1e-5)(y_lat) · W_upᵀ    # routed_expert_up_proj [3072,768], BF16 linear
```

Sources: ML5/moe.py:431-453 for the order (experts → norm → up_proj) and
ML5/moe.py:326 for the norm.

`routed_expert_down_proj`, `routed_expert_up_proj` and `gate` are BF16 linears
without quantization (ML5/fp8_scales.py:3-9, 26-27, 159-172; HDR: no qscale).

Note: `routed_scale` 3.16 (≈√10) multiplies `y_lat` and is followed by an
RMSNorm. It therefore cancels except through eps and rounding
(`RMSNorm(c·y) = RMSNorm(y)` when `mean(y²) ≫ eps/c²`). Keep it for fidelity.

### 6.3 Shared expert

`y_sh = SharedExpert(x_f)`: the section 5 FFN with I = 4096, MXFP8 weights
(ML5/moe.py:453).

### 6.4 Combine

`u = y_rout + y_sh`, added in FP32 inside the wide-residual write (3.2). The
FFN connection then writes `u` (ML5/model.py:664-667, 679-685).

### 6.5 Expert numerics in the reference serve path

- **SM100 (Blackwell)**: FlashInfer CuTe-DSL fused MoE, `quant_mode` W4A8.
  - The latent input `r` is quantized to MXFP8 (1×32 blocks, E8M0 scale).
  - The intermediate is quantized again for GEMM2.
  - Routing weights are applied **after GEMM2** (ML5/flashinfer_cutedsl_mxfp4_moe.py:201-245, 322-330).
  - Output BF16.
  - Internal rounding is OPEN.
- **SM90 (Hopper)**: online BF16 → MXFP4 via Humming with
  `activation_quant_key=None`, i.e. W4A16 (ML5/mxfp4_routed_experts.py:400-404).
- **Torch reference for the activation** (ML5/moe.py:195-199):
  `bf16(16·tanh(f32(a)/16))`, then `relu`, square in BF16. This is two
  roundings, unlike section 5's one.
- **NVIDIA training kernels** (NS/moe/kernels.py:110-218) round at these
  points:
  1. GEMM1 → BF16.
  2. Clamp → BF16.
  3. relu² → BF16.
  4. Multiply by `g_e` → BF16, **before** GEMM2.
  5. In-kernel MXFP8 quantization of that, then GEMM2 → BF16.
  6. Top-k sum in FP32 in expert-id order.
  7. One rounding to BF16 (NS/moe/layer.py:70-113).

  After that: latent norm and up projection.

A re-implementation cannot be bit-exact to all of these. Recommended:
- FP32 accumulation, routing weight applied after GEMM2.
- MXFP8 activation quantization as in 7.4 if the implementation wants W4A8
  semantics.
- An FP32 sum over the 10 experts, then BF16.

## 7. Weight formats

### 7.1 Stored dtypes (HDR; IDX `total_size` 63,283,851,710 B)

| Tensor(s) | Stored | Shape | Runtime format in vLLM |
| --- | --- | --- | --- |
| DSA `wq/wk/wv/wo`, indexer `wq_b`, dense `ffn.ffn.w1/w2`, `shared_experts.w1/w2`, `mtp_linear` | **BF16** weight + **F32** `qscale_weight` | weight `[out,in]`, qscale `[out, in/32]` (e.g. `wq` `[4096,3072]` + `[4096,96]`; `mtp_linear` `[3072,6144]` + `[3072,192]`) | MXFP8 (e4m3 + E8M0 per 1×32) |
| `experts.E.w1` / `.weight_scale` | **U8** / **U8** | `[4096,384]` / `[4096,24]` per expert (512 per MoE layer) | MXFP4 (E2M1 + E8M0 per 32) |
| `experts.E.w2` / `.weight_scale` | U8 / U8 | `[768,2048]` / `[768,128]` | MXFP4 |
| `router_biases` | F32 | `[512]` | FP32 |
| `gate` | BF16 | `[512,3072]` | BF16, FP32 output |
| `routed_expert_down_proj`, `routed_expert_up_proj` | BF16 | `[768,3072]`, `[3072,768]` | BF16 |
| all GDP tensors (incl. `A_log`, `dt_bias`) | BF16 | 2.5 | BF16 |
| indexer `wk`, `weights_proj`, LayerNorms | BF16 | 2.5 | BF16 |
| all RMSNorm weights, connection/readout logits | BF16 | `[3072]`, `[768]`, `[3]` | BF16 (norms), FP32 (logits) |
| `tok_embeddings`, `output` | BF16 | `[262144,3072]` each | BF16 (head excluded from quantization: `exclude ["*lm_head","*output"]`, CFG:319-340) |

CFG:500-505 ("Consolidated ML5 checkpoints store BF16 weights alongside FP32
scales and router biases") forces dtype BF16. The checkpoint also holds vision
tensors (`vision_encoder.*`, `patch_merger`, `pre_mm_projector_norm`,
`vision_language_adapter`, all BF16), which vision.md describes.

### 7.2 MXFP8 trunk linears (ML5/model.py:133-207)

At load, vLLM re-quantizes each BF16 weight with its FP32 scale:

```
s      = qscale[n, k/32]             # FP32, must be a positive power of two (asserted on CPU, :137-145)
e8m0   = exponent bits of s          # (bits>>23)&0xFF, s = 2^(e8m0−127)
Wq     = e4m3fn_rne( clamp( f32(W[n,k]) / s, −448, 448 ) )      # :170-176
W_eff  = Wq · s                      # exactly representable in BF16 (3-bit mantissa × 2^k)
```

**Checked on the shards (all 112 tensors with `qscale_weight`):** the stored
BF16 values do *not* lie on this grid. About 6 % of `W/s` are
e4m3-representable, which is what random BF16 values give (BF16 has four
more mantissa bits). Every scale is a power of two, and `max |W/s|` is exactly
448 in every tensor. The checkpoint holds the BF16 master weights together
with the MXFP8 scales of training, so `W_eff = Wq · s` (the rounding above) is
the weight the model was trained and served with, not `W`. An implementation
must apply the rounding; storing `Wq` (1 byte) plus the E8M0 scale is then
exact. The check is `tools/reference/fp8_grid_check.py`.

### 7.3 Linear products

The product depends on the backend:
- **A16** (emulation and Marlin paths; `git:vllm/model_executor/kernels/linear/mxfp8/emulation.py:53-108`, `marlin.py:22-44`):
  `y = bf16( Σ_k x_k · W_eff[n,k] )`, with BF16 `x` and FP32 accumulation.
  The ROCm path is presumably emulation; not traced.
- **W8A8** (SM100 FlashInfer `mm_mxfp8`; `git:.../linear/mxfp8/flashinfer.py:118-148`):
  `x` is quantized per 1×32 along K (7.4). Then
  `y = bf16( Σ_blocks s_x·s_W·Σ_{k∈blk} xq_k·Wq_k )`.

Training used dynamic MXFP8 activations (P
`quantization.qdynamic_act:true, qformat_act fp8_e4m3, BLOCK 1×32, ue8m0`;
`quantize_attn_projections`, `quantize_indexer_q_projection`). W8A8 is
therefore the training-faithful semantics; A16 is an approximation with
slightly higher precision. Bit-exactness to either is not possible across
vendors. Implement W8A8 or A16 as a documented choice.

### 7.4 Dynamic MXFP8 activation quantization (per row, per 32 consecutive elements of K)

Fused Triton (ML5/wide_residual.py:84-112):

```
amax  = max |y_i| over the block  (y = BF16 normed output as f32)
t     = f32(amax · (1/448))                         # multiply by rounded reciprocal
e     = exponent field of t; m = mantissa field
e8m0  = min(e + [m≠0 and (e≠0 or m>0x400000)], 254) # = ceil(log2 t) + 127 for normal t
inv   = 0 if e8m0==0 else 2^(127−e8m0)  (built as float bits (254−e8m0)<<23)
q_i   = e4m3fn_rtne( clamp(y_i · inv, −448, 448) )
scale = e8m0   (value 2^(e8m0−127)); the scale buffer is stored swizzled for the GEMM (:101-111)
```

The torch/Triton generic version computes `sb = ceil(log2(amax/448)) + 127`,
clamped to `[0,254]`, then `x / 2^(sb−127)` → e4m3
(`git:.../quantization/utils/mxfp8_utils.py:40-87, 116-191`).

On SM100 the dispatcher uses FlashInfer `mxfp8_quantize(backend="cute-dsl")`
(`mxfp8_utils.py:283-324`). Its rounding is not visible here (OPEN; presumably
the same ceil rule).

Effect on bit-exactness: the ceil scale and RNE e4m3 keep 3 mantissa bits of
each activation. Any re-implementation differing in amax (from a different BF16
rounding upstream) changes the block scale. Expect only statistical, not
bitwise, agreement with Blackwell outputs.

### 7.5 MXFP4 experts (ML5/mxfp4_routed_experts.py:82-95, 249-282; `git:.../utils/mxfp4_utils.py:246-268`)

- Weight `[N, K/2]` U8, row-major. Byte `j` of row `n` holds element `2j` in
  the **low** nibble and element `2j+1` in the high nibble.
- A nibble is E2M1: bit 3 is the sign, bits 0-2 index
  `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. Code 8 is −0.
- Scale `[N, K/32]` U8 E8M0, linear (not swizzled) layout. Element `k` of row
  `n` uses `scale[n, k/32]`.
- Value: `E2M1(code) · 2^(scale−127)`, computed in FP32.
- `w1`: `N=4096` (intermediate), `K=768` (latent).
- `w2`: `N=768`, `K=4096`.
- There is no gate/up split (`NO_MUL`).
- The loader keeps the FP4 codes as they are and only re-tiles the scales for
  the CuTe kernel (ML5/mxfp4_routed_experts.py:89-95).
- P `experts_fake_quant: "mxfp4"` and `converted.PackMxfp4RoutedExperts: true`
  mean the experts were trained with MXFP4 fake quantization and packed
  afterwards. The packed values are therefore the trained weights.

## 8. Embedding, final norm, head

- **Embedding**: `tok_embeddings.weight` is BF16 `[262144,3072]`. Row lookup,
  no scale factor, copied into all three streams (ML5/model.py:790-798).
- **Final norm**: section 3.3. `norm.weight` `[3072]`, eps 1e-5, variant A on
  CUDA.
- **Head**: `output.weight` is BF16 `[262144,3072]` and untied
  (`tied_embeddings:false`; ML5/model.py:1065-1066 ties only if configured).
  `logits = torch.mm(h_out_bf16, Wᵀ, out_dtype=float32)`, i.e. a BF16 product
  with FP32 accumulation and FP32 output, not rounded to BF16
  (`head_dtype float32`, CFG:636-637;
  `git:vllm/model_executor/layers/logits_processor.py:140-182`).
- There is no soft-cap (`softmax_tanh_gating:null` → `soft_cap=None`,
  ML5/model.py:1067-1070) and no logit scaling.

## 9. MTP (`MistralLarge5MTP`, ML5/mtp.py; config CFG:850-939)

Structure: one module, `mtp_layers.0`, used sequentially for 3 draft tokens
(P `mtp.depth 3`; CFG builds `n_predict 1`, `mtp_depth 3`). vLLM's serve
command uses `num_speculative_tokens 3` (README).

The MTP block has a **single plain residual stream**
(`num_residual_streams 1`), with no connection logits (HDR). Its MoE has the
shortcut (`latent_moe_shortcut`), with no shortcut reader.

Inputs for drafting the token after `t_{i+1}`:
- `t_{i+1}`: the next token (target-sampled or previously drafted).
- `h_i`: the hidden state for position `i`.
  - First draft step: the trunk's `h_out`, i.e. the **final-normed readout**
    that feeds the head (`target_activation_layers "-1"`; the trunk forward
    returns it, ML5/model.py:827-831).
  - Later steps: the MTP's own normed output, which is used both for logits
    and as the next step's hidden
    (`git:vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:331-337, 384-388`).
- At image positions the embedding is the image's embedding row, as in the
  trunk's input (the drafter receives the multimodal embeddings).

```
e  = RMSNorm_B(mtp_norm_e)( tok_embeddings[t_{i+1}] )     # Megatron norm strategy (ML5/mtp.py:229-233, 284-289)
hh = RMSNorm_B(mtp_norm_h)( h_i )
x  = concat(e, hh) · W_mtpᵀ                               # order: embeddings first (ML5/mtp.py:104-117);
                                                          # mtp_linear [3072,6144], MXFP8 (BF16 + qscale [3072,192])
# decoder layer (ML5/mtp.py:166-190), positions unused (:280)
res = x
a_in = RMSNorm_B(attention_norm)(x)
sc   = RMSNorm_B(shortcut_moe_pre_norm)(res)              # routed path reads the residual BEFORE attention
a    = DSA_mtp(a_in)                                      # own indexer and caches (K/V FP8 as served, attention.md 9)
f_in, res = FusedAddRMSNorm(ffn_norm)(a, res)             # res = bf16(a + res)
m    = RoutedLatent(sc) + SharedExpert(f_in)              # BF16 add (ML5/mtp.py:189)
out, _ = FusedAddRMSNorm(mtp_norm)(m, res)                # final norm of (m + res) (ML5/mtp.py:293-296)
logits = out · outputᵀ (FP32)                             # lm_head and tok_embeddings shared with the trunk (ML5/mtp.py:360-366, 437-438)
```

The MTP's DSA, MoE and shared expert have the same shapes and formats as the
trunk's (HDR `mtp_layers.0.*`: 512 MXFP4 experts, MXFP8 attention, BF16 latent
projections and gate, FP32 `router_biases`). Names map via ML5/mtp.py:52-79:
`mtp_linear` → `eagle_linear`, `mtp_norm` → final `norm`, `mtp_norm_e/h`.

### 9.1 This extension

`--speculative mtp` loads the module; `--mtp-drafts` (1 to 7, default 3)
sets the most drafts per round. `tools/reference/forward.py --mtp N` is the
CPU reference (`Mtp` there), and its fixture drives `mistral5.forward`.

- **Cache rows.** MTP row i holds the K/V and indexer key of the pair
  (`h_i`, `t_{i+1}`), vLLM's EAGLE layout: a session at position p has p - 1
  rows. Every trunk pass (prefill, decode, verify) writes the rows of its
  tokens from the trunk's final-normed readouts. Only the keys and values
  are computed there, from the whole QKV product, so that a verify pass
  writes the rows one-token passes would (prefill passes round as the
  trunk's prefill products do). K/V and indexer keys use the trunk's FP8 format
  ([attention.md](attention.md), section 9). The cache keeps these rows,
  and the frontier's readout `h`, with the trunk's state.
- **Drafting.** From the frontier's readout and the sampled token (the
  anchor) the module runs one row per step. A step's attention sees the
  rows before it, including this round's draft rows; the verify pass
  overwrites those with the trunk's readouts. Each draft comes from the
  shared head as the trunk holds it (MXINT8 by default, Q8_0 in the GGUF;
  with BF16 weights an MXINT8 copy of the BF16 head) without reading all of
  it: a sign copy (one bit per weight, an eighth of the MXINT8 head's bytes)
  scores row r as `scale_r · Σ_c sign(w_rc) · x_c`, with `scale_r` the row's
  mean absolute weight; each of the 128 chunks of 2,048 rows contributes its
  12 best rows by that score, and the head computes the logits of these
  1,536 rows exactly. The draft is their largest logit, its probability the
  softmax over them. A head without a sign copy drafts from all rows.
  A round stops after the draft that brings the product of the drafts'
  probabilities below 0.7. The verify pass judges every draft with the
  whole head, so the shortlist changes what is proposed, never the output.
- **Copies.** Where the context repeats, the runner proposes the tokens
  that followed the earlier occurrence instead of the module's drafts
  (Gufo's prompt lookup: the last 12 tokens, 24 for sampled requests, which
  copy from their prompt only, match an earlier stretch): up to 3, or up to
  7 after a copy that kept all of its tokens. The verify pass treats them as
  drafts.
- **Verification.** The anchor and the drafts run as one trunk pass, with
  logits for every position; a token's numbers in a pass of up to 8 tokens
  are those of a one-token pass, bit for bit. Greedy requests (no
  penalties, grammar or log probabilities) take each row's argmax from the
  screened head, which equals the whole head's (QUALITY.md, "Screened
  head"). The GDP blocks keep their convolution and recurrent states
  after every token of the pass. Keeping k tokens restores the states after
  the k-th, its readout and its logits; attention rows beyond the frontier
  are overwritten by later passes.
- **Acceptance.** The runner samples every position's logits with the
  request's sampler, as one-token steps would, and keeps the drafts while the
  draw equals them; the first draw that differs is the next round's anchor.
  The tokens and the sampler's random draws are those of decoding without
  drafts.

## 10. Other findings

- There are no biases anywhere in the trunk linears.
- There is no embedding scale, no logit soft-cap, no attention sink, and no q/k
  norm in the DSA attention.
- There are no RoPE tables; `rope_theta` is a leftover.
- Recurrent/caches state per sequence:
  - GDP conv + delta state in 32 blocks.
  - DSA K/V (FP8) and indexer keys (FP8) in 8 blocks.
  - The MTP's own K/V and indexer keys (FP8 as served; the config's flag
    says BF16, [attention.md](attention.md) 9).
- Wide-residual streams are not cached across tokens; they exist only within a
  forward pass.
- The GDP blocks without FFN (2, 6, 11, …, 35) write only through
  `attention_connection`. Their next block reads from the streams right after
  that write.
- The 8 attention blocks hold 8 of the 28 MoEs. Every MoE has 512 experts with
  10 active plus 1 shared. Dense FFNs exist only in the outer 2 + 2 blocks.
- README sampling defaults: temperature 1.0, top-p 1.0, min-p 0.005.

## 11. Where `nemotron_shortcut` (NVIDIA HF path) differs

| Aspect | ML5 (loads this checkpoint) | NS |
| --- | --- | --- |
| stream dtype | BF16 (default) | FP32 (NS/resid_fast.py:1-37, 1473-1474; NS/model.py:759-778) |
| wide-residual math | same formulas | same; docstring `Y_k = γ_k X_k + 2σ(w_k) U` (NS/model.py:233-277) |
| shortcut MoE | routed read at block input, shared read after the mixer write | same (NS/model.py:401-481), plus an optional `shortcut_post_norm` (absent here) |
| dense/shared activation rounding | FP32 clamp+relu², one rounding | clamp in FP32 → BF16, then relu² (NS/mlp.py:21-34) |
| routing weight in experts | after GEMM2 (CuTe) | before GEMM2, BF16-rounded intermediates, FP32 top-k sum in expert-id order (NS/moe/kernels.py:3-9, 20-33, 110-218; NS/moe/layer.py:70-113) |
| routed + shared add | FP32 inside the write kernel | BF16 add (NS/resid_quant.py:18) |
| router bias space | score (selected by P) | also offers logit space (NS/moe/layer.py:219-264), not used here |
| MTP | `norm_e/norm_h/eagle_linear/norm` around one block | `enorm/hnorm/eh_proj/final_layernorm` around one shortcut block with plain residual (NS/mtp.py:16-24, 118-126): same structure |
| weight layout | consolidated names, separate `wq/wk/wv` etc. | HF names with fused `in_proj` |

## 12. OPEN

1. **Settled: the BF16 trunk weights are not on the MXFP8 grid** (section
   7.2): they are the master weights, and the load-time rounding gives the
   served weight. Our loader rounds the same way (`QuantizeMxfp8Rows`; the
   test `mistral5.checkpoint` compares four linears with vLLM's
   `quantize_weight_to_mxfp8`).
2. **Residual stream dtype used in training.**
   - ML5 serves with BF16 (ML5/model.py:700; CFG never sets `residual_in_fp32`).
   - NS and its fast kernels use FP32 (NS/resid_fast.py:1-37).
   - FP32 streams cost little and are probably closer to training.
3. **CuTe W4A8 expert internals.** Unknown:
   - rounding of GEMM1 before the activation
   - activation precision
   - the MXFP8 quantization rule for the intermediate
   - accumulation order and precision of the 10-expert sum

   Read: only the call site (ML5/flashinfer_cutedsl_mxfp4_moe.py:201-245, 322-330). The FlashInfer sources are not in R.
4. **FlashInfer `mxfp8_quantize(backend="cute-dsl")` rounding** (`mxfp8_utils.py:283-324`).
   - Expected: `ceil(log2(amax/448))+127`, like the Triton and torch versions (7.4).
   - Edge cases (amax·(1/448) vs amax/448, subnormals) not verified.
5. **Which expert numerics match training.**
   - NS training kernels (routing weight before GEMM2, BF16 rounding points) differ from the ML5 serve path (after GEMM2).
   - No evaluation data in R says which one the published numbers use.
6. **`moe.shortcut_moe_pos1`.**
   - It is only validated to be `True` (CFG:523).
   - Inferred from ML5 and NS: the routed path reads at "position 1", the block input before the mixer write.
7. **Fused add-RMSNorm in the MTP.**
   - The IR reference normalizes the FP32 sum (`git:vllm/ir/ops/layernorm.py:43-62`).
   - vLLM's CUDA/ROCm kernels may normalize the BF16-rounded sum; not checked.
   - The difference is at most a BF16 ulp. This extension and
     `forward.py` follow the IR reference.
8. **MXFP8 linear backend on ROCm/AMD in vLLM.** Not traced; presumably emulation (A16, 7.3).
9. **Settled: MTP token/position convention.**
   - The standard EAGLE shift: embedding of `t_{i+1}` with hidden `h_i` gives logits for `t_{i+2}`.
   - Read: the speculator lines cited in 9, not the full proposer. With this
     convention the trunk accepts about 64 % of the first drafts in greedy
     chat ([QUALITY.md](../QUALITY.md#multi-token-prediction)).
10. **E8M0 special values in the checkpoint.**
    - `0xFF` (NaN) or `0` scales in `experts.*.weight_scale` are not checked.
    - FP32 qscales are asserted to be normal powers of two only on the CPU load path (ML5/model.py:137-145).
