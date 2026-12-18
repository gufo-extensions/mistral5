# GDP (Gated DeltaProduct) token mixer of NemoChonk-Nano-95B-A7B-Preview

Implementation spec for the linear-attention mixer of Mistral 5 Nano
(`mistralai/NemoChonk-Nano-95B-A7B-Preview`, snapshot `9cd610c3`), written so
that prefill (chunked) and one-token decode can be re-implemented in C++/HIP
without reading the Python. Derived by reading only; nothing was run.

## 0. Sources and citation keys

| Key | Path |
| --- | --- |
| `ML5/` | `vllm-fork:vllm/models/mistral/mistral_large5/nvidia/` (the code path that loads this checkpoint, see below) |
| `NS/` | `vllm-fork:vllm/models/nemotron_shortcut/nvidia/` (same math, NVIDIA HF-format checkpoints; holds the clearest reference recurrence) |
| `CFG` | `vllm-fork:vllm/transformers_utils/configs/mistral.py` |
| `git:<path>` | file read with `git show HEAD:<path>` in the fork (outside its sparse checkout) |
| `IDX` | `consolidated.safetensors.index.json` of the checkpoint @ `9cd610c3` |
| `params` | `checkpoint: params.json` |

`vllm-fork:` is Mistral's vLLM fork, `github.com/mistral/Mistral5-NemoChonk-Preview` at commit `16916ca8` ("NEMOCHONK!!").

**Which reference applies.** A `params.json` with both `hybrid_layer_pattern`
and `gdp` is mapped to `MistralLarge5ForCausalLM` (CFG:41-43, 65-67); the vLLM
test builds exactly the Nano variant (dim 3072, 24/24 heads, decay
`lower_bound` None) and asserts that architecture with 40 blocks
(`git:tests/models/mistral/test_mistral_large5.py:245-271`). Its mixer is
`MistralGDPAttention` (ML5/gdp.py:684), which loads the consolidated names
`wq, wk, wv, wo_gate, w_decay, w_beta, q/k/v_conv1d, decay.A_log,
decay.dt_bias, o_norm, wo` (ML5/model.py:251-258, 1166-1178). The
`NS/` mixer computes the same function for NVIDIA's fused-`in_proj` HF format
(different weight packing, see section 3.3); its CUDA verify kernel and its
tests state the recurrence most explicitly, so both are cited.

Layer placement: in `hybrid_layer_pattern` (72 sublayers) every `M` is a GDP
mixer: sublayers 0, 2, 4, 7, 9, 11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34, 36,
38, 41, 43, 45, 47, 50, 52, 54, 56, 59, 61, 63, 66, 68, 70 (32 of the 40
mixer blocks; the other 8 are DSA attention `*`). `IDX` has the 13 GDP
tensors exactly at these 32 `layers.N`. The MTP head has no GDP layer
(ML5/mtp.py:121, 141).

## 1. Dimensions, tensors, dtypes

Config (`params` `gdp` block; CFG:547-572): `H = n_qk_heads = n_v_heads = 24`,
`DK = qk_head_dim = 128`, `DV = v_head_dim = 64`, `KC = conv_kernel_size = 4`,
`NH = num_householder = 3`, output gate `mamba2`, decay `softplus` with
`lower_bound = null` (no clamp), model dim `D = 3072`, `norm_eps = 1e-5`
(mapped to `rms_norm_eps`, CFG:228).

Derived widths (ML5/gdp.py:723-726): `CQ = H*DK = 3072`, `CK = H*NH*DK = 9216`,
`CV = H*NH*DV = 4608`, conv channels `CC = CQ+CK+CV = 16896`,
gate/output width `CO = H*DV = 1536`.

| Checkpoint tensor (per GDP layer `N`) | Shape (out, in) | Role |
| --- | --- | --- |
| `attention.wq.weight` | [3072, 3072] | q, channel `h*128 + d` |
| `attention.wk.weight` | [9216, 3072] | k, channel `(h*3 + j)*128 + d` (head-major) |
| `attention.wv.weight` | [4608, 3072] | v, channel `(h*3 + j)*64 + d` (head-major) |
| `attention.wo_gate.weight` | [1536, 3072] | output gate z, channel `h*64 + d` |
| `attention.w_decay.weight` | [24, 3072] | decay logit a, row `h` |
| `attention.w_beta.weight` | [72, 3072] | beta logit b, row `h*3 + j` (head-major) |
| `attention.q_conv1d.weight` | [3072, 4] (inferred) | depthwise filter per q channel |
| `attention.k_conv1d.weight` | [9216, 4] (inferred) | per k channel |
| `attention.v_conv1d.weight` | [4608, 4] (inferred) | per v channel |
| `attention.decay.A_log` | [24] | per-head decay scale |
| `attention.decay.dt_bias` | [24] | per-head decay bias |
| `attention.o_norm.weight` | [1536] | gated RMSNorm weight (per channel) |
| `attention.wo.weight` | [3072, 1536] | output projection |

* **No FP8.** `IDX` has no `qscale_weight` for any of the 13 GDP tensors in
  any of the 32 layers (the 8 DSA layers do have `wq/wk/wv/wo.qscale_weight`).
  vLLM then serves every GDP linear in BF16: "ML5 checkpoints keep DeltaNet
  mixers ... in BF16 without exporting `qscale_weight`" (ML5/fp8_scales.py:3-9,
  26, 159-170); `w_decay`/`w_beta` are BF16 by construction
  (ML5/gdp.py:739-748). So all projections are BF16 x BF16 with FP32
  accumulation and BF16 outputs.
* `A_log`, `dt_bias` are held in FP32 (ML5/gdp.py:786-789; NS/gdp.py:469-478).
* Conv filter shape `[C, 4]` is inferred: vLLM stacks the three filters into a
  `MergedColumnParallelLinear(4, [CQ, CK, CV])` (ML5/gdp.py:779-785) whose
  loader asserts equal shapes (`git:vllm/model_executor/layers/linear.py:875`
  and :960, inside `MergedColumnParallelLinear.weight_loader`), so a `[C,1,4]`
  tensor would not load. See OPEN-1.
* Tap order: tap `i` multiplies input `x[t-3+i]`, i.e. `w[c][3]` multiplies
  the current token (NS/gdp_front.py:20-21, ML5/gdp_decode_prep.py:91-105).
* The channel order of each filter equals the channel order of its projection
  (row `i` of `k_conv1d` filters output channel `i` of `wk`); vLLM concatenates
  both as `[q | k | v]` (ML5/gdp.py:779-785, 1536-1541, 938-959).

## 2. Data flow of one GDP layer

Input `x[T, 3072]` (BF16) is the block's normed input (attention_norm of the
wide-residual read; outside the mixer, ML5/model.py:417-424, 524-528). Both
`wqkv_gate` and `w_decay_beta` read the same `x` (ML5/gdp.py:1526-1556). No
positions/RoPE (ML5/gdp.py:1532-1533).

```
x ─┬─ wq,wk,wv ─► xr[T,16896] (raw, BF16) ─► causal conv(4)+SiLU ─► y[T,16896] (BF16)
   │                                               └─ q[T,24,128], k[T,24,3,128], v[T,24,3,64]
   ├─ wo_gate ─► z[T,1536]
   ├─ w_decay ─► a[T,24]   ─► g = -exp(A_log)·softplus(a+dt_bias),  α = exp(g)
   └─ w_beta  ─► b[T,72]   ─► β = sigmoid(b)            [T,24,3]
q,k ─► L2 norm (eps 1e-6), q·(1/√128)
recurrence per head:  S ← α S ; 3× { S ← S + β_j (v_j − S k_j) k_jᵀ } ; o = S q      (S fp32 [64×128])
o[T,1536] (BF16) ─► RMSNorm_per-head( o ⊙ silu(z) ) ⊙ o_norm.weight ─► wo ─► out[T,3072]
```

## 3. Projections

### 3.1 Formulas
For each token (row of `x`), all in BF16 weights with FP32 accumulation,
results rounded to BF16 (GEMM output dtype = model dtype):

```
xr_q = wq · x        [3072]
xr_k = wk · x        [9216]
xr_v = wv · x        [4608]
z    = wo_gate · x   [1536]
a    = w_decay · x   [24]
b    = w_beta · x    [72]
```

vLLM fuses `wq|wk|wv|wo_gate` into one GEMM (`wqkv_gate`, output split
`[q|k|v]` then gate, ML5/gdp.py:732-737, 1535-1542) and `w_decay|w_beta` into
`w_decay_beta` (split decay then beta, ML5/gdp.py:742-748, 1553-1555); the
fusion is only a layout choice. `a` and `b` come out as BF16 (the small GEMM
returns `torch.bfloat16`, ML5/gdp.py:1625-1636).

### 3.2 How num_householder = 3 multiplies k, v, beta
Per token and head there are **3 keys, 3 values and 3 betas**, but **one query,
one decay, one gate** (NS/gdp.py:380-387: "keys, values and betas are
projected per householder, while the query, the decay and the output gate stay
per token"). Head-major channel layout in the consolidated checkpoint:

* k channel `c = (h*3 + j)*128 + d` → view `[T, H, NH, DK]` (ML5/gdp.py:938-959;
  ML5/gdp_decode_prep.py:146-166 converts this "head-major `[heads, updates,
  dim]`" layout to update-major for its kernel).
* v channel `c = (h*3 + j)*64 + d` → `[T, H, NH, DV]` (same lines).
* beta row `r = h*3 + j` → `[T, H, NH]` (ML5/gdp.py:961-964;
  ML5/gdp_decode_prep.py:224-229: `j % UPDATES` = update, `j // UPDATES` = head).

`j` is also the **order of the Householder steps** (step 0 first, section 6).

### 3.3 Warning: the NS/HF packing is different
NVIDIA's HF checkpoints (the `NS/` loader) pack one `in_proj` as
`[gate, v(n), k(n), q, beta(n), decay]` with keys, values and betas
**householder-major** (`[n, heads, dim]`), and order conv channels `[v|k|q]`
(NS/gdp.py:204-232, 430-442, 584-592, 827-841). That layout does not apply to
the consolidated files: use 3.2.

## 4. Short convolution

Depthwise causal conv of width 4 over the **raw** projection outputs `xr`
(all 16896 channels: q, all 3 keys, all 3 values; never z, a, b), then SiLU
(ML5/gdp.py:1417-1427 prefill, 1429-1437 decode, 1313-1324 verify; activation `"silu"`):

```
acc[t,c] = Σ_{i=0..3} w[c][i] · xr[t-3+i, c]      (FP32, from +0, taps in order i = 0..3)
y[t,c]   = bf16( acc / (1 + exp(-acc)) )
```

* No bias. Inputs before the start of a new sequence are 0
  (NS/gdp_front.py:239-246: the halo is masked by `has_initial_state`).
* Products: current vLLM conv kernels cast both operands to FP32 before the
  multiply (`git:vllm/model_executor/layers/mamba/ops/causal_conv1d.py:471,
  1077`; ML5/gdp_decode_prep.py:100-107 "FP32 products ... match
  `_causal_conv1d_update_kernel` bitwise"). SiLU in FP32 as `acc/(1+exp(-acc))`,
  output rounded to BF16 (causal_conv1d.py:502, 1108; the output overwrites the
  BF16 input buffer). See OPEN-3 for a stale comment.
* **Decode state** per sequence: the last `KC-1 = 3` raw inputs `xr` per
  channel (pre-conv, pre-SiLU), oldest first: `conv[3][16896]` in the model
  dtype (BF16 by default, ML5/gdp.py:891-902). One step: read `s0,s1,s2`,
  compute with `x_t`, shift: `conv = [s1, s2, x_t]` (ML5/gdp_decode_prep.py:84-115).
* **Prefill state update**: after a chunk, the state is the last 3 raw inputs
  of `[old_state(3), xr_0..xr_{L-1}]` (so a prefill shorter than 3 tokens keeps
  part of the old window; NS/gdp_front.py:247-264).
* Speculative windows: see section 9.3.

## 5. q/k normalisation and gates

Split `y` per token into `q[h] = y[h*128 + d]`,
`k[h][j] = y[CQ + (h*3+j)*128 + d]`, `v[h][j] = y[CQ+CK + (h*3+j)*64 + d]`.

**L2 norm** of q and of each of the 3 keys, over the 128-wide head vector,
FP32, applied to the BF16 conv output (NS/gdp_recur.py:13-14, 182-197;
`git:vllm/third_party/flash_linear_attention/ops/l2norm.py:105, 120`):

```
k̂ = k · rsqrt(Σ_d k_d² + 1e-6)
q̂ = q · rsqrt(Σ_d q_d² + 1e-6) · (1/√128)       # the 1/√DK scale
```

The `1/√128` scale is folded into q in the verify kernel (NS/gdp_recur.py:194,
472) and applied to the output in FLA (`git:.../ops/chunk.py:263`,
`chunk_o.py:134`) and cuDNN (`scale=q.shape[-1]**-0.5`, ML5/gdp.py:344);
mathematically the same. Values are **not** normalised.
The decode kernels normalise in FP32 without rounding; the reference prefill
paths round `k̂`, `q̂` to BF16 before the chunk kernel (NS/gdp_front.py:353-369;
FLA `l2norm_fwd` keeps the input dtype).

**Beta** (per token, head, step; ML5/gdp.py:930-936; NS/gdp_recur.py:13, 210):

```
β[h][j] = sigmoid( float(b[h*3+j]) ) = 1 / (1 + exp(-b))         # FP32, in (0, 1)
```

No `×2` (no negative eigenvalues): each Householder factor `I − β k̂k̂ᵀ` has
eigenvalue `1−β ∈ (0,1)` along `k̂`. Keep β in FP32: "In float32 as in
training: in bf16, any beta above ~0.998 rounds to 1" (ML5/gdp.py:935; the
cuDNN path casts the logits to FP32 for the same reason, ML5/gdp.py:291-293).

**Decay** (per token, head; ML5/gdp.py:672-681; NS/gdp_recur.py:10, 211-215;
NS/gdp.py:624-640):

```
xg = float(a[h]) + dt_bias[h]                     # FP32
sp = (xg > 20) ? xg : log1p(exp(xg))              # softplus, threshold 20 (torch default)
g  = -exp(A_log[h]) * sp                          # log decay, g ≤ 0
α  = exp(g)                                       # linear decay in (0, 1]
```

No lower bound for Nano (`decay.lower_bound: null`; the Flash/ML5 sizes clamp
`g ≥ -20`, CFG:572, ML5/gdp.py:680, ML5/gdp_log_decay.py:30-34; the HF config
key `gdp_g_clamp_value` is absent for this checkpoint, NS/gdp.py:481).

## 6. The recurrence

State per sequence, layer and head: `S[h] ∈ R^{64×128}`, **FP32**, laid out
value-major `S[v][k]` (pool shape `[slots, H, DV, DK]`; NS/gdp.py:84-91,
94-124; ML5/gdp.py:868-902 "the recurrent state in float32 ... as the trainer
keeps it"). New sequences start from `S = 0` (NS/gdp.py:1188-1200;
ML5/gdp.py:1508-1510).

Per token `t`, per head (decay **once per token, before** the 3 steps; steps in
order `j = 0, 1, 2`; read-out **after** the last step;
`git:tests/models/nemotron_shortcut/test_gdp_kernels.py:65-81`,
NS/gdp_recur.py:8-15, 220-257, ML5/gdp.py:132-140):

```
S ← α_t · S
for j in 0, 1, 2:
    u   = S · k̂_{t,j}                      # [64]  u[v] = Σ_k S[v][k] k̂[k]
    S  ← S + β_{t,j} · (v_{t,j} − u) ⊗ k̂_{t,j}      # S[v][k] += β (v[v] − u[v]) k̂[k]
o_t = S · q̂_t                               # [64], q̂ includes 1/√128; rounded to BF16
```

Equivalent DeltaProduct form (rank-3 transition, `S` acting on keys from the
right):

```
S_t = α_t S_{t-1} H_t + B_t,
H_t = (I − β_0 k̂_0k̂_0ᵀ)(I − β_1 k̂_1k̂_1ᵀ)(I − β_2 k̂_2k̂_2ᵀ)          (K×K, step order left→right)
B_t = Σ_j β_j v_j k̂_jᵀ Π_{j'>j} (I − β_{j'} k̂_{j'}k̂_{j'}ᵀ)
```

since each step is `S ← S (I − β k̂k̂ᵀ) + β v k̂ᵀ`. Writing
`δ_{t,j} = β_{t,j}(v_{t,j} − S^{(j)} k̂_{t,j})` (with `S^{(j)}` the state before
step `j`), the token update is exactly
`S_t = α_t S_{t-1} + Σ_j δ_{t,j} k̂_{t,j}ᵀ` (useful for replay, 9.3).

Arithmetic in the reference decode: FP32 FMA chains, state never rounded
(NS/gdp_recur.py:27-32, 220-257); output `o` stored as BF16
(NS/gdp_recur.py:291). Decode/verify accept BF16 `q, k, v, a, b` and compute
l2norm, sigmoid, softplus, exp in-kernel in FP32 (NS/gdp.py:1154-1155,
1248-1275; ML5/gdp.py:576-579).

## 7. Output: mamba2 gate, o_norm, wo

`RMSNormGated(1536, eps=1e-5, group_size=64, norm_before_gate=False,
activation="silu")` (ML5/gdp.py:792-798; NS/gdp.py:484-489), i.e. gate
**before** the norm, RMS per head (group of 64), weight per channel
(`git:vllm/model_executor/layers/layernorm.py:362-393`; Triton kernel
`git:vllm/third_party/flash_linear_attention/ops/layernorm_guard.py:123-127`):

```
for h, d:  t[d] = float(o[h*64+d]) · silu(float(z[h*64+d]))       # silu(z) = z·sigmoid(z)
           r    = rsqrt( (1/64) Σ_d t[d]² + 1e-5 )
           n[h*64+d] = bf16( t[d] · r · float(o_norm.weight[h*64+d]) )
out = wo · n                                                         # [3072]
```

`o` enters as the BF16 core output, `z` as the BF16 projection output; all norm
math in FP32 (layernorm.py:367-371). The result feeds the wide-residual writer
(`attention_connection.*`), which is outside the mixer.

## 8. Chunked prefill

### 8.1 What the reference does
* NS: FlashInfer/cuDNN "FROST" `chunk_gated_delta_product(q, k, v, g, beta,
  num_householder=3, ...)` with each token's 3 steps passed as consecutive
  sub-token rows, `g` in **linear** space (`exp(log decay)`), post-sigmoid β,
  q/k pre-normalised (NS/gdp.py:150-179; NS/gdp_prefill_fast.py:34-37).
  Precision recipe: "BF16 MMA operands, FP32 state, FP32 checkpoints"; FROST's
  chunk is 64 **sub-token** steps (NS/gdp_series.py:16-17, 33-36).
* ML5 on GPUs without FROST: FLA's `chunk_gated_delta_rule` on the token's
  steps **expanded into a sequence of 3T unit delta steps**: step `3t+j` has key
  `k̂_{t,j}`, value `v_{t,j}`, strength `β_{t,j}`; log decay `g_t` on `j = 0`
  and `0` on `j = 1, 2`; query `q_t` on `j = 2` and `0` elsewhere; the token's
  output is the output of its step `j = 2`; `cu_seqlens·3`
  (ML5/gdp.py:122-147, 151-156, 160-203). This shows the GDP recurrence is
  exactly a gated delta rule on the expanded step sequence, so any standard
  chunked (WY/UT) gated-delta-rule algorithm applies with any chunk length.

### 8.2 Math (chunk of C tokens = L = 3C steps, one sequence, one head)
Index steps `s = 3τ + j` (`τ` = token within the chunk). Let `S₀` be the state
entering the chunk. Define

```
G_τ  = Σ_{τ' ≤ τ} g_{τ'}            (inclusive cumulative log decay inside the chunk, ≤ 0)
Γ_s  = G_{τ(s)}                    (equal for the 3 steps of a token)
κ_s = k̂_{τ,j},  ν_s = v_{τ,j},  b_s = β_{τ,j}
```

Strictly lower-triangular `L×L` matrix (also between steps of the same token,
where the exponential factor is 1):

```
A[s][r] = b_s · exp(Γ_s − Γ_r) · (κ_s · κ_r)     for s > r,   else 0
```

The chunk's update vectors `δ_s = b_s (ν_s − S^{(s)} κ_s)` solve the unit
lower-triangular system (UT transform `T = (I + A)⁻¹`):

```
(I + A) Δ = diag(b) N − diag(b · e^{Γ}) K S₀ᵀ           # Δ, N: [L×64], K: [L×128]
⇔ W = T diag(b e^{Γ}) K,   U = T diag(b) N,   Δ = U − W S₀ᵀ         (WY form)
⇔ forward substitution: δ_s = b_s ( ν_s − e^{Γ_s} S₀κ_s − Σ_{r<s} e^{Γ_s−Γ_r}(κ_s·κ_r) δ_r )
```

Outputs (token τ reads after its own 3 steps, so the sum includes `r ≤ 3τ+2`)
and the chunk's final state:

```
o_τ   = e^{G_τ} S₀ q̂_τ + Σ_{r ≤ 3τ+2} e^{G_τ − Γ_r} (q̂_τ · κ_r) δ_r          (q̂ includes 1/√128)
S_out = e^{G_{C−1}} S₀ + Σ_{r < L} e^{G_{C−1} − Γ_r} δ_r κ_rᵀ
```

These are FLA's kernels: `A` (`git:.../ops/chunk_scaled_dot_kkt.py:71-95`),
`T = solve_tril(A)` (`chunk.py:44-53`), `W, U` (`wy_fast.py:76-97`),
`Δ = U − W S₀ᵀ`, state recurrence with `exp(g_last − g)` scaling
(`chunk_delta_h.py:205-247, 290-294`), output (`chunk_o.py:94-135`), cumsum
inclusive per chunk (`cumsum.py:65`, `chunk.py:38-40`). Every exponent above
is `≤ 0`, so nothing overflows; `exp(Γ)` may underflow to 0 harmlessly.
Derivation check: substituting `S^{(s)} = e^{Γ_s}S₀ + Σ_{r<s} e^{Γ_s−Γ_r} δ_r κ_rᵀ`
into the definition of `δ_s` gives the forward-substitution line; then
`S^{(L)}` and `o_τ = S^{(3τ+2)} q̂_τ` give the last two lines.

Chunks never cross sequence boundaries; for a continued prefill `S₀` is the
cached state and the conv halo is the cached conv window. Chunk length is free
(the math is exact for any `C`); the reference uses 64 sub-steps (FLA, FROST)
and takes prefix-cache state checkpoints every 64 tokens = 192 sub-steps
(NS/gdp_series.py:11-15; ML5/gdp.py:437-451). A 64-token cadence is therefore
a good choice if checkpoints must match.

### 8.3 Precision
Reference prefill: inputs BF16 (`q̂, k̂` rounded to BF16 after the norm, `v`
BF16), `g`/`β` FP32, matrix products with BF16 operands and FP32 accumulation;
FLA additionally stores `T`, `W`, `U`, per-chunk `h` and `Δ` as BF16 and only
the final state as FP32 (chunk.py:51-53; chunk_delta_h.py:290, 373-375;
wy_fast.py:80, 95). Recommended for a new implementation: FP32 for `A`, the
triangular solve, `Δ`, `W`, `U` and the state, BF16 only for loaded
activations and the stored output; that is at least as accurate as the
reference. Reference tolerance of the chunked prefill against the FP32
token-by-token recurrence: output `atol = rtol = 2e-2`, final state
`atol 5e-3, rtol 2e-2` over 200 tokens ("a few state entries drift by
~2.5e-3", `git:tests/models/nemotron_shortcut/test_gdp_kernels.py:216-245`).

Beta rounding: NS's prefill gate kernel rounds `sigmoid(b)` to BF16 before use
(NS/mixed_fast.py:551-561; NS/gdp_front.py:114-119, mirroring torch's BF16
`b.sigmoid()`, NS/gdp.py:1177-1179), while the ML5 path that serves this
checkpoint and every decode kernel keep it FP32 (ML5/gdp.py:935-936;
NS/gdp_recur.py:210). Use FP32.

## 9. Decode state, sizes, speculative decoding

### 9.1 Per sequence and GDP layer
| State | Shape | Dtype | Bytes |
| --- | --- | --- | --- |
| conv window (raw `xr`, oldest first) | [3][16896] | BF16 (model dtype) | 101,376 |
| recurrent state `S` | [24][64][128] | FP32 | 786,432 |
| total | | | 887,808 (867 KiB) |

All 32 GDP layers: 28,409,856 B ≈ 27.1 MiB per sequence (conv 3.09 MiB,
recurrent 24.0 MiB). Shapes from NS/gdp.py:104-124 and ML5/gdp.py:868-887
(`conv_dim = key_dim + NH·(key_dim + value_dim)`, `conv_len = KC−1+num_spec`,
recurrent `[H, DV, DK]`); dtypes NS/gdp.py:79-91, ML5/gdp.py:891-902.
Per decode token and layer the kernel reads and writes all of `S`
(2 × 786 KB), so decode is bandwidth-bound on the state
(≈ 50 MB of state traffic per token and sequence over 32 layers).

### 9.2 Plain decode
One token, update in place: read slot = write slot (ML5/gdp.py:605-607). See
the pseudo-code in section 11.

### 9.3 Speculative verify (MTP) and rollback
vLLM verifies a window of `W = 1 + num_spec` tokens per sequence
(`num_spec` = vLLM's `num_speculative_tokens`; the checkpoint's MTP head has
depth 3, `params` `mtp`). Reference mechanics:

* **Recurrent state: one snapshot per window token.** Each sequence owns `W`
  state slots `slots[0..W-1]`. The verify starts from
  `slots[num_accepted_prev − 1]`, the snapshot after the last accepted token of
  the previous window, and after window token `t` writes the full FP32 state to
  `slots[t]` (NS/gdp.py:992-1005 "Resume from the snapshot taken after the last
  accepted token; that is what makes a rejected draft roll back";
  ML5/gdp.py:514-522; NS/gdp_recur.py:15, 258-267). Rejected tokens cost
  nothing extra: the next step just reads an earlier snapshot. Unallocated or
  padded slots (`-1`) are skipped (NS/gdp.py:997-1013). Memory: `W × 786,432` B
  per layer and sequence (e.g. 3 MiB for `num_spec = 3`).
* **Conv state: sliding window of `3 + num_spec` raw inputs.** The verify
  reads `s0,s1,s2` at offset `num_accepted_prev − 1`, stores `[s1, s2,
  x_0, …, x_{W−1}]`, and the next step again reads at offset
  `num_accepted − 1` (ML5/gdp_decode_prep.py:84-99;
  `git:vllm/model_executor/layers/mamba/ops/causal_conv1d.py:858-875`).
  Equivalent formulation: with `c = [conv_state(3), xr_0..xr_{W−1}]`, after
  accepting `n ≥ 1` tokens the conv state is `c[n .. n+2]`.
* **No recurrent replay.** vLLM's ReplaySSM (re-apply cached per-token updates
  instead of storing states) is explicitly unsupported for GDP: "the GDP
  verify kernel writes one state slot per draft token"
  (NS/model.py:650-654); the ML5 path has no replay either. If memory matters,
  replay is exact in exact arithmetic: cache per window token `α_t`, the three
  `k̂_{t,j}` and the three `δ_{t,j}` (section 6), and rebuild the accepted
  state as `S ← α_t S + Σ_j δ_{t,j} k̂_{t,j}ᵀ` (rank 3 per token). That is a
  design option, not reference behaviour.

Verify outputs must equal sequential decode of the same tokens up to
rounding; the reference tests compare the verify kernels against the
token-by-token recurrence with `atol 2e-3, rtol 2e-2` (outputs) and
`atol 2e-4, rtol 2e-3` (snapshots)
(`git:tests/models/nemotron_shortcut/test_gdp_kernels.py:87-150`).

## 10. Head mapping and other non-obvious points

* **1:1 heads.** `n_qk_heads == n_v_heads == 24` is required (CFG:556-563;
  NS/gdp.py:406-409); q head `h`, its 3 keys, 3 values, 3 betas, decay `h`,
  gate channels `h*64..h*64+63`, o_norm group `h` and state `S[h]` all belong
  together. (FLA's kernels would support grouped keys via `i_h // (H // Hg)`,
  unused here.)
* State is `[DV=64][DK=128]`: `S·k` is a dot product along the contiguous
  last dimension; the update is a rank-1 outer product `(v−u) ⊗ k̂`.
* The decay is one scalar per token and head (not per channel as in KDA).
* The conv covers all 3 keys and 3 values with separate filters; z, a, b are
  not convolved.
* The gate multiplies **before** the RMSNorm (mamba2 style), unlike Qwen3-Next
  GDN's `norm(o)·silu(z)`.
* BF16 rounding points in the reference: projection outputs, conv output,
  core output `o`, norm output. FP32: gates, l2norm (decode), state.
* Recurrent state of the reference is FP32 only (`mamba_ssm_cache_dtype` must
  be `auto`/`float32`, NS/gdp.py:86-91).

## 11. Pseudo-code: one decode step (one sequence, one GDP layer)

```cpp
constexpr int H = 24, DK = 128, DV = 64, NH = 3, D = 3072;
constexpr int CQ = H*DK, CK = H*NH*DK, CV = H*NH*DV, CC = CQ + CK + CV, CO = H*DV;

struct GdpState { bf16 conv[3][CC]; float S[H][DV][DK]; };   // zero for a new sequence

void gdp_decode_step(const bf16 x[D], GdpState& st, bf16 out[D]) {
  // 1. projections: bf16 weights, fp32 accumulation, bf16 results
  bf16 xr[CC];        // [wq; wk; wv] · x     (k, v head-major: (h*3+j)*dim + d)
  bf16 z[CO];         // wo_gate · x
  bf16 a[H];          // w_decay · x
  bf16 bl[H*NH];      // w_beta  · x          (row h*3+j)

  // 2. causal depthwise conv (taps oldest..current) + SiLU; cw = [q_conv1d; k_conv1d; v_conv1d] [CC][4]
  bf16 y[CC];
  for (int c = 0; c < CC; ++c) {
    float s0 = st.conv[0][c], s1 = st.conv[1][c], s2 = st.conv[2][c], xc = xr[c];
    float acc = 0.f;
    acc += s0 * float(cw[c][0]); acc += s1 * float(cw[c][1]);
    acc += s2 * float(cw[c][2]); acc += xc * float(cw[c][3]);
    y[c] = bf16(acc / (1.f + expf(-acc)));
    st.conv[0][c] = st.conv[1][c]; st.conv[1][c] = st.conv[2][c]; st.conv[2][c] = xr[c];
  }

  // 3. recurrence per head (all fp32)
  bf16 o[CO];
  for (int h = 0; h < H; ++h) {
    float q[DK], k[NH][DK], v[NH][DV], beta[NH];
    load(q, &y[h*DK]);                       l2norm(q, 1e-6f); scale(q, 1.f / sqrtf(DK));
    for (int j = 0; j < NH; ++j) {
      load(k[j], &y[CQ + (h*NH + j)*DK]);    l2norm(k[j], 1e-6f);   // k *= rsqrt(sum k^2 + 1e-6)
      load(v[j], &y[CQ + CK + (h*NH + j)*DV]);
      beta[j] = 1.f / (1.f + expf(-float(bl[h*NH + j])));
    }
    float xg = float(a[h]) + dt_bias[h];
    float sp = xg > 20.f ? xg : log1pf(expf(xg));
    float alpha = expf(-expf(A_log[h]) * sp);

    float (*S)[DK] = st.S[h];
    for (int r = 0; r < DV; ++r) for (int c = 0; c < DK; ++c) S[r][c] *= alpha;
    for (int j = 0; j < NH; ++j)                               // steps in order 0, 1, 2
      for (int r = 0; r < DV; ++r) {
        float u = dot(S[r], k[j], DK);
        float cf = beta[j] * (v[j][r] - u);
        for (int c = 0; c < DK; ++c) S[r][c] += cf * k[j][c];
      }
    for (int r = 0; r < DV; ++r) o[h*DV + r] = bf16(dot(S[r], q, DK));
  }

  // 4. mamba2 gate + per-head RMSNorm (eps 1e-5) + wo
  bf16 n[CO];
  for (int h = 0; h < H; ++h) {
    float t[DV], ss = 0.f;
    for (int d = 0; d < DV; ++d) {
      float zz = float(z[h*DV + d]);
      t[d] = float(o[h*DV + d]) * (zz / (1.f + expf(-zz)));
      ss += t[d] * t[d];
    }
    float rs = 1.f / sqrtf(ss / DV + 1e-5f);
    for (int d = 0; d < DV; ++d) n[h*DV + d] = bf16(t[d] * rs * float(o_norm_w[h*DV + d]));
  }
  matvec(wo /*[3072][1536]*/, n, out);       // bf16 weights, fp32 accumulation, bf16 out
}
```

Verify of a window = this step per token from the snapshot of the last
accepted token, writing `S` after every token to its own slot, with the conv
window handled as in 9.3.

## 12. OPEN points

1. **Settled: checkpoint dtypes and shapes.** The shard headers match the
   table in section 1: all 13 GDP tensors are BF16, the conv filters are
   `[C, 4]`, `A_log`/`dt_bias` `[24]`, `o_norm.weight` `[1536]`
   (`BindCheckpoint` checks every one; test `mistral5.checkpoint`). vLLM
   widens `A_log`/`dt_bias` to FP32, which is exact.
2. **cuDNN FROST and FlashInfer CAKE kernels are not in the tree** (only their
   wrappers): their internal summation order and intrinsic accuracy are known
   only from comments (BF16 MMA operands, FP32 state, NS/gdp_series.py:16-17;
   CAKE uses approximate intrinsics and flushes denormals, NS/gdp_recur.py:27-32).
   Bit-exact parity with vLLM is therefore not achievable; aim for the test
   tolerances in 8.3 and 9.3.
3. **Conv product precision comment mismatch**: NS/gdp_front.py:20 and :124
   describe BF16 tap products, while the current conv kernels multiply in FP32
   (causal_conv1d.py:471, 1077; ML5/gdp_decode_prep.py:100-107). At most a BF16
   rounding of the products; use FP32.
4. **Training-side semantics** are inferred from the inference code only (no
   training code in the tree): decay once per token before the 3 steps,
   step order `j = 0, 1, 2` as stored, sigmoid β in FP32 (ML5/gdp.py:132-140,
   935 "as in training"; test reference
   `git:tests/models/nemotron_shortcut/test_gdp_kernels.py:65-81`). All three
   inference paths and the tests agree, so this is low risk.
5. **num_spec at serving time** is a vLLM option, not a model constant; the
   conv-window length `3 + num_spec` and the `1 + num_spec` snapshots scale
   with it.
