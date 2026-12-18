"""Mistral 5 Nano text forward pass on the CPU: the numerical reference.

usage: forward.py MODEL_DIR (--tokens IDS | --chat TEXT | --chat-file PATH | --text TEXT
                             | --check-blocks TRACE.safetensors)
                  [--generate N] [--effort none|low|high|max] [--topk K]
                  [--fp32-streams] [--save OUT.safetensors] [--threads N]
                  [--fixture OUT.json --fixture-name NAME] [--image SPEC ...]
                  [--mtp N]

MODEL_DIR is the consolidated checkpoint (params.json, tekken.json,
consolidated-*.safetensors). The pass follows docs/models/mistral-5-nano/spec
(model.md, gdp.md, attention.md), which describe Mistral's vLLM fork
(`vllm/models/mistral/mistral_large5/nvidia`), with these numerics:

* every linear: BF16 activations times the served weight (BF16, or for MXFP8
  linears e4m3(W/s)*s, which is exact in BF16), FP32 accumulation, BF16 output
  (the Hopper/emulation semantics; Blackwell quantizes activations to MXFP8);
* wide residual: BF16 streams (ML5's default; `--fp32-streams` keeps them in
  FP32 as NVIDIA's kernels do), read factors rounded to the stream dtype, one
  rounding per write; norm variant A (fused read on CUDA) for the block and
  final norms, variant B for the latent expert norm;
* GDP: the token-by-token FP32 recurrence (decode semantics: q and k are
  normalized in FP32 without rounding), conv and SiLU in FP32, BF16 outputs;
* attention: K/V rows and indexer keys quantized to e4m3 with power-of-two
  scales as in the fp8 cache, FP32 softmax over the selected keys; the
  indexer scores in FP32, top-k ties broken by the later position (the
  reference leaves ties to atomic order);
* MoE: sigmoid router in FP32, top-10 by score + bias (ties to the lower
  expert), experts as vLLM's Triton fallback computes them: GEMM1 -> BF16,
  clamped squared ReLU with its BF16 rounding point, GEMM2 times the routing
  weight in FP32 -> BF16, FP32 sum over the experts -> BF16.

The state (GDP conv windows and recurrent states, K/V and indexer caches)
lives in the layers, so `--generate` decodes one token per pass like a
server. `--topk K` lowers the indexer's top-k (2048) so that short prompts
exercise the selection; the model is not trained for it.

`--save` writes the prompt and generated ids, the final logits of every pass's
last position (FP32), for the prompt pass the wide-residual streams after
every block at the last prompt position, and with `--image` the images'
embedding rows (`image_rows`, BF16, in prompt order).

`--fixture` adds the run as a case to a compact JSON fixture (prompt and
greedy ids, the 16 best logits of every pass) for the GPU test
`mistral5.forward` (tests/fixtures/forward_golden.json).

`--check-blocks TRACE` runs each block on another implementation's streams
before it (`mistral5_forward_probe --dump TRACE`) and compares with that
implementation's streams after it, so that each block's own error shows
without what earlier blocks passed on.

`--mtp N` runs the MTP module beside the trunk (spec model.md 9): its cache
rows over the prompt, then after every greedy token a chain of N greedy
drafts, which are dropped again (the trunk decodes one token at a time); it
prints the drafts and their greedy acceptance, and `--fixture` stores them.

`--image SPEC` (repeatable, with `--chat`) puts images before the chat text
of the user message, as data URLs through mistral-common's tokenizer. SPEC is
a file or a generated image of `vision.py` (`gen:shapes:224x224`). The pixels
of `vision.py`'s preprocessing are checked against the tokenizer's, and its
embeddings replace the `[IMG]` rows of the embedding matrix before the
streams are formed (spec/vision.md 6).

Run with the workspace venv (CPU torch), niced:
`python -I tools/reference/forward.py MODEL --chat "..." --generate 16`.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))  # vision.py, inter_area.py

BF16 = torch.bfloat16
F32 = torch.float32

H = 3072
EPS = 1e-5
E4M3_MAX = 448.0
MOE_TOPK = 10
ROUTED_SCALE = 3.16
CLAMP = 16.0
MAX_FORGET = 0.1

GDP_HEADS, GDP_DK, GDP_DV, GDP_NH, GDP_KC = 24, 128, 64, 3, 4
CQ = GDP_HEADS * GDP_DK
CK = GDP_HEADS * GDP_NH * GDP_DK
CV = GDP_HEADS * GDP_NH * GDP_DV
CO = GDP_HEADS * GDP_DV

ATT_HEADS, ATT_DIM = 16, 256
IDX_HEADS, IDX_DIM = 4, 128
IDX_W_SCALE = (IDX_DIM * IDX_HEADS) ** -0.5
IMG_ID = 10

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=F32)


# ---------------------------------------------------------------- checkpoint

class Checkpoint:
    def __init__(self, root: Path):
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]
        self.files = {}
        self.root = root

    def has(self, name):
        return name in self.weight_map

    def get(self, name):
        shard = self.weight_map[name]
        if shard not in self.files:
            self.files[shard] = safe_open(str(self.root / shard), framework="pt")
        return self.files[shard].get_tensor(name)


def e4m3(x):
    """Round FP32 to float8_e4m3fn (nearest even, saturated) and back."""
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(F32)


def pow2ceil(y):
    """Smallest power of two >= y (FP32 bit trick of the reference kernels)."""
    bits = y.to(F32).contiguous().view(torch.int32)
    bits = (bits + 0x007FFFFF) & 0x7F800000
    return bits.view(F32)


def quantize_e4m3_groups(a, group):
    """Per-group power-of-two scale with amax floor 0; returns the dequantized values."""
    shape = a.shape
    g = a.to(F32).reshape(*shape[:-1], shape[-1] // group, group)
    sigma = pow2ceil(g.abs().amax(-1, keepdim=True) / E4M3_MAX)
    inv = torch.where(sigma == 0, torch.zeros_like(sigma), 1.0 / sigma)
    return (e4m3(g * inv) * sigma).reshape(shape)


class Weights:
    """Served weights, converted on first use and kept as FP32 (exact)."""

    def __init__(self, ck: Checkpoint):
        self.ck = ck
        self.cache = {}

    def bf16(self, name):
        key = ("bf16", name)
        if key not in self.cache:
            self.cache[key] = self.ck.get(name).to(F32)
        return self.cache[key]

    def linear(self, prefix):
        """The served weight of `prefix` (`.weight`, MXFP8 if a qscale exists) as FP32."""
        key = ("linear", prefix)
        if key not in self.cache:
            self.cache[key] = self.served(prefix)
        return self.cache[key]

    def served(self, prefix):
        w = self.ck.get(prefix + ".weight")
        if self.ck.has(prefix + ".qscale_weight"):
            s = self.ck.get(prefix + ".qscale_weight").to(F32)
            bits = s.view(torch.int32)
            assert torch.all((bits & 0x807FFFFF) == 0) and torch.all(s > 0), prefix
            s = s.repeat_interleave(32, 1)
            w = e4m3(w.to(F32) / s) * s
        else:
            w = w.to(F32)
        return w

    def stacked(self, prefixes):
        key = ("stacked",) + tuple(prefixes)
        if key not in self.cache:
            self.cache[key] = torch.cat([self.served(p) for p in prefixes], 0)
        return self.cache[key]

    def expert(self, prefix):
        """An MXFP4 expert matrix as FP32 [N, K] (not cached)."""
        codes = self.ck.get(prefix + ".weight")
        scale = self.ck.get(prefix + ".weight_scale")
        n, half = codes.shape
        nib = torch.stack([codes & 15, codes >> 4], -1).reshape(n, 2 * half).long()
        exponent = scale.to(torch.int32) - 127
        assert torch.all(scale != 255), prefix
        factor = torch.pow(2.0, exponent.to(torch.float64)).to(F32)
        return E2M1[nib] * factor.repeat_interleave(32, 1)


def linear(x, w):
    """BF16 activations x FP32-exact weight, FP32 accumulation, BF16 out."""
    return (x.to(F32) @ w.T).to(BF16)


def rmsnorm_a(x_bf16, w):
    x = x_bf16.to(F32)
    var = (x * x).sum(-1, keepdim=True) / x.shape[-1]
    return (x * torch.rsqrt(var + EPS) * w).to(BF16)


def rmsnorm_b(x, w):
    x = x.to(F32)
    y = (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)).to(BF16)
    return (y.to(F32) * w).to(BF16)


def fused_add_rmsnorm_b(x, residual, w):
    """vLLM's fused add + RMSNorm (IR reference): the new residual is
    bf16(x + residual), the norm reads the unrounded FP32 sum."""
    s = x.to(F32) + residual.to(F32)
    y = (s * torch.rsqrt((s * s).mean(-1, keepdim=True) + EPS)).to(BF16)
    return (y.to(F32) * w).to(BF16), s.to(BF16)


def clamped_relu2_once(a):
    """Dense FFN and shared expert: one BF16 rounding (ML5/mlp.py)."""
    t = CLAMP * torch.tanh(a.to(F32) * (1.0 / CLAMP))
    return (torch.relu(t) ** 2).to(BF16)


def clamped_relu2_experts(a):
    """Routed experts: clamp -> BF16, then relu and square in BF16 (ML5/moe.py)."""
    t = (CLAMP * torch.tanh(a.to(F32) / CLAMP)).to(BF16)
    return torch.relu(t).square()


# ------------------------------------------------------------- wide residual

class Connection:
    """Read factors (and write factors with `write`) of a connection.

    `reader` is the read logit's prefix inside `prefix`: "reader." for the
    mixer and FFN connections, "" for the shortcut reader and the readout.
    """

    def __init__(self, ck, prefix, stream_dtype, write=True, reader="reader."):
        def factor(name):
            return ck.get(name).to(F32)
        self.read = torch.sigmoid(factor(prefix + reader + "read_logit")).to(stream_dtype).to(F32)
        if write:
            w = factor(prefix + "writer.write_logit")
            g = factor(prefix + "writer.discount.retention_logit")
            self.omega = 2.0 * torch.sigmoid(w)
            self.rho = 1.0 - MAX_FORGET * torch.sigmoid(-g)


def read(streams, factors):
    mix = factors[0] * streams[:, 0].to(F32)
    for s in (1, 2):
        mix = mix + factors[s] * streams[:, s].to(F32)
    return mix.to(BF16)


def write(streams, u_f32, conn):
    out = torch.empty_like(streams)
    for s in range(3):
        out[:, s] = (streams[:, s].to(F32) * conn.rho[s] + u_f32 * conn.omega[s]).to(streams.dtype)
    return out


# ------------------------------------------------------------------------ GDP

class Gdp:
    def __init__(self, wts, n):
        p = f"layers.{n}.attention."
        self.p = p
        self.wts = wts
        ck = wts.ck
        self.conv_w = torch.cat([ck.get(p + f"{x}_conv1d.weight") for x in "qkv"], 0).to(F32)
        self.a_log = ck.get(p + "decay.A_log").to(F32)
        self.dt_bias = ck.get(p + "decay.dt_bias").to(F32)
        self.o_norm = ck.get(p + "o_norm.weight").to(F32)
        self.conv = torch.zeros(GDP_KC - 1, CQ + CK + CV, dtype=BF16)
        self.state = torch.zeros(GDP_HEADS, GDP_DV, GDP_DK, dtype=F32)

    def __call__(self, x):
        p, w = self.p, self.wts
        t_len = x.shape[0]
        xr = linear(x, w.stacked([p + "wq", p + "wk", p + "wv"]))
        z = linear(x, w.linear(p + "wo_gate"))
        a = linear(x, w.linear(p + "w_decay"))
        b = linear(x, w.linear(p + "w_beta"))

        padded = torch.cat([self.conv, xr], 0).to(F32)
        acc = torch.zeros(t_len, xr.shape[1], dtype=F32)
        for i in range(GDP_KC):
            acc = acc + padded[i:i + t_len] * self.conv_w[:, i]
        y = (acc / (1.0 + torch.exp(-acc))).to(BF16).to(F32)
        self.conv = padded[-(GDP_KC - 1):].to(BF16)

        q = y[:, :CQ].reshape(t_len, GDP_HEADS, GDP_DK)
        k = y[:, CQ:CQ + CK].reshape(t_len, GDP_HEADS, GDP_NH, GDP_DK)
        v = y[:, CQ + CK:].reshape(t_len, GDP_HEADS, GDP_NH, GDP_DV)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(GDP_DK))
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b.to(F32)).reshape(t_len, GDP_HEADS, GDP_NH)
        xg = a.to(F32) + self.dt_bias
        sp = torch.where(xg > 20.0, xg, torch.log1p(torch.exp(xg)))
        alpha = torch.exp(-torch.exp(self.a_log) * sp)

        s = self.state
        o = torch.empty(t_len, GDP_HEADS, GDP_DV, dtype=F32)
        for t in range(t_len):
            s = s * alpha[t, :, None, None]
            for j in range(GDP_NH):
                kj = k[t, :, j]
                u = torch.einsum("hvk,hk->hv", s, kj)
                s = s + (beta[t, :, j, None] * (v[t, :, j] - u))[:, :, None] * kj[:, None, :]
            o[t] = torch.einsum("hvk,hk->hv", s, q[t])
        self.state = s
        o = o.to(BF16).to(F32)

        zz = z.to(F32).reshape(t_len, GDP_HEADS, GDP_DV)
        g = o * (zz / (1.0 + torch.exp(-zz)))
        r = torch.rsqrt((g * g).mean(-1, keepdim=True) + EPS)
        n = (g * r).reshape(t_len, CO) * self.o_norm
        return linear(n.to(BF16), w.linear(p + "wo"))


# ------------------------------------------------------------------ attention

class Attention:
    def __init__(self, wts, prefix, topk, fp8_kv=True):
        self.p = prefix
        self.wts = wts
        self.topk = topk
        self.fp8_kv = fp8_kv
        ck = wts.ck
        ip = prefix + "indexer."
        self.q_norm = (ck.get(ip + "q_input_norm.weight").to(F32), ck.get(ip + "q_input_norm.bias").to(F32))
        self.k_norm = (ck.get(ip + "k_norm.weight").to(F32), ck.get(ip + "k_norm.bias").to(F32))
        self.keys = torch.zeros(0, ATT_DIM, dtype=F32)
        self.values = torch.zeros(0, ATT_DIM, dtype=F32)
        self.index_keys = torch.zeros(0, IDX_DIM, dtype=F32)
        self.selections = []

    def __call__(self, x):
        p, w = self.p, self.wts
        t_len = x.shape[0]
        pos0 = self.keys.shape[0]
        qkv = linear(x, w.stacked([p + "wq", p + "wk", p + "wv"])).to(F32)
        q = qkv[:, :ATT_HEADS * ATT_DIM].reshape(t_len, ATT_HEADS, ATT_DIM)
        k = qkv[:, ATT_HEADS * ATT_DIM:ATT_HEADS * ATT_DIM + ATT_DIM]
        v = qkv[:, ATT_HEADS * ATT_DIM + ATT_DIM:]
        if self.fp8_kv:
            k, v = quantize_e4m3_groups(k, 128), quantize_e4m3_groups(v, 128)
        self.keys = torch.cat([self.keys, k], 0)
        self.values = torch.cat([self.values, v], 0)

        ip = p + "indexer."
        u = F.layer_norm(x.to(F32), (H,), self.q_norm[0], self.q_norm[1], 1e-6).to(BF16)
        qi = linear(u, w.linear(ip + "wq_b")).to(F32).reshape(t_len, IDX_HEADS, IDX_DIM)
        kw = linear(x, w.stacked([ip + "wk", ip + "weights_proj"])).to(F32)
        kn = F.layer_norm(kw[:, :IDX_DIM], (IDX_DIM,), self.k_norm[0], self.k_norm[1], 1e-6)
        kn = quantize_e4m3_groups(kn.to(BF16).to(F32), IDX_DIM)
        self.index_keys = torch.cat([self.index_keys, kn], 0)
        qi = quantize_e4m3_groups(qi, IDX_DIM)
        weights = kw[:, IDX_DIM:] * IDX_W_SCALE

        out = torch.empty(t_len, ATT_HEADS, ATT_DIM, dtype=F32)
        for t in range(t_len):
            length = pos0 + t + 1
            if length <= self.topk:
                sel = torch.arange(length)
            else:
                dots = torch.relu(torch.einsum("hd,sd->hs", qi[t], self.index_keys[:length]))
                score = (weights[t][:, None] * dots).sum(0)
                # Score descending, ties to the later position: a stable sort
                # of the positions in reverse order.
                newest_first = torch.arange(length - 1, -1, -1)
                order = torch.sort(score[newest_first], descending=True, stable=True).indices
                sel = torch.sort(newest_first[order[:self.topk]]).values
                self.selections.append(sel)
            ks, vs = self.keys[sel], self.values[sel]
            logits = (q[t] @ ks.T) * (1.0 / 16.0)
            probs = torch.softmax(logits, -1)
            out[t] = probs @ vs
        o = out.to(BF16).reshape(t_len, ATT_HEADS * ATT_DIM)
        return linear(o, w.linear(p + "wo"))

    def truncate(self, rows):
        """Drops the cache rows from `rows` on (draft rows not kept)."""
        self.keys = self.keys[:rows]
        self.values = self.values[:rows]
        self.index_keys = self.index_keys[:rows]


# ------------------------------------------------------------------------ FFN

def dense_ffn(wts, prefix, x):
    a = linear(x, wts.linear(prefix + "w1"))
    return linear(clamped_relu2_once(a), wts.linear(prefix + "w2"))


class Moe:
    def __init__(self, wts, prefix):
        self.p = prefix
        self.wts = wts
        ck = wts.ck
        self.bias = ck.get(prefix + "router_biases").to(F32)
        self.latent_norm = ck.get(prefix + "routed_expert_norm.weight").to(F32)

    def route(self, x_sc):
        z = x_sc.to(F32) @ self.wts.linear(self.p + "gate").T
        scores = torch.sigmoid(z)
        keys = scores + self.bias
        keys = torch.where(torch.isnan(keys), torch.full_like(keys, math.inf), keys)
        ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :MOE_TOPK]
        g = scores.gather(1, ids)
        return ids, g / g.sum(-1, keepdim=True) * ROUTED_SCALE

    def routed(self, x_sc):
        p, w = self.p, self.wts
        ids, gates = self.route(x_sc)
        r = linear(x_sc, w.linear(p + "routed_expert_down_proj"))
        t_len = x_sc.shape[0]
        parts = torch.zeros(t_len, MOE_TOPK, r.shape[1], dtype=BF16)
        for e in torch.unique(ids).tolist():
            rows, ranks = torch.nonzero(ids == e, as_tuple=True)
            w1 = w.expert(p + f"experts.{e}.w1")
            w2 = w.expert(p + f"experts.{e}.w2")
            h = linear(r[rows], w1)
            act = clamped_relu2_experts(h).to(F32)
            o = (act @ w2.T) * gates[rows, ranks][:, None]
            parts[rows, ranks] = o.to(BF16)
        y_lat = parts.to(F32).sum(1).to(BF16)
        return linear(rmsnorm_b(y_lat, self.latent_norm), w.linear(p + "routed_expert_up_proj")), ids


# ---------------------------------------------------------------------- model

def blocks_of(pattern):
    """(mixer sublayer, kind, ffn kind, ffn sublayer) per block (spec model.md 2.1)."""
    blocks = []
    n = 0
    while n < len(pattern):
        kind = pattern[n]
        assert kind in "M*", (n, kind)
        ffn, ffn_at = None, None
        if n + 1 < len(pattern) and pattern[n + 1] in "-E":
            ffn = pattern[n + 1]
            ffn_at = n + 1 if ffn == "-" else n
            blocks.append((n, kind, ffn, ffn_at))
            n += 2
        else:
            blocks.append((n, kind, None, None))
            n += 1
    return blocks


class Model:
    def __init__(self, root: Path, topk, fp32_streams):
        self.ck = Checkpoint(root)
        self.wts = Weights(self.ck)
        params = json.loads((root / "params.json").read_text())
        self.pattern = params["hybrid_layer_pattern"]
        self.stream_dtype = F32 if fp32_streams else BF16
        self.blocks = []
        sd = self.stream_dtype
        for n, kind, ffn, ffn_at in blocks_of(self.pattern):
            lp = f"layers.{n}."
            blk = {
                "n": n,
                "norm": self.ck.get(lp + "attention_norm.weight").to(F32),
                "mix_conn": Connection(self.ck, lp + "attention_connection.", sd),
                "mixer": Gdp(self.wts, n) if kind == "M" else Attention(self.wts, lp + "attention.", topk),
                "ffn": ffn,
            }
            if ffn is not None:
                fp = f"layers.{ffn_at}."
                blk["ffn_norm"] = self.ck.get(fp + "ffn_norm.weight").to(F32)
                blk["ffn_conn"] = Connection(self.ck, fp + "ffn_connection.", sd)
                if ffn == "-":
                    blk["ffn_prefix"] = fp + "ffn.ffn."
                else:
                    blk["moe"] = Moe(self.wts, fp)
                    blk["sc_norm"] = self.ck.get(fp + "shortcut_moe_pre_norm.weight").to(F32)
                    blk["sc_read"] = Connection(self.ck, fp + "shortcut_moe_reader.", sd, write=False, reader="")
            self.blocks.append(blk)
        self.readout = Connection(self.ck, "wide_residual_readout.", sd, write=False, reader="")
        self.final_norm = self.ck.get("norm.weight").to(F32)
        self.embeddings = self.ck.get("tok_embeddings.weight")

    def block(self, blk, streams):
        """One block on streams [tokens, 3, hidden]: the new streams and, for
        a MoE block, the routed experts [tokens, top_k]."""
        ids_e = None
        x_mix = rmsnorm_a(read(streams, blk["mix_conn"].read), blk["norm"])
        if blk["ffn"] == "E":
            x_sc = rmsnorm_a(read(streams, blk["sc_read"].read), blk["sc_norm"])
        u = blk["mixer"](x_mix)
        streams = write(streams, u.to(F32), blk["mix_conn"])
        if blk["ffn"] is not None:
            x_f = rmsnorm_a(read(streams, blk["ffn_conn"].read), blk["ffn_norm"])
            if blk["ffn"] == "-":
                u = dense_ffn(self.wts, blk["ffn_prefix"], x_f).to(F32)
            else:
                y_rout, ids_e = blk["moe"].routed(x_sc)
                y_sh = dense_ffn(self.wts, blk["moe"].p + "shared_experts.", x_f)
                u = y_rout.to(F32) + y_sh.to(F32)
            streams = write(streams, u, blk["ffn_conn"])
        return streams, ids_e

    def forward(self, ids, keep_streams=False, image_rows=None):
        e = self.embeddings[torch.tensor(ids)]
        if image_rows is not None:
            at = torch.tensor(ids) == IMG_ID
            assert int(at.sum()) == image_rows.shape[0], (int(at.sum()), image_rows.shape)
            e[at] = image_rows.to(e.dtype)
        streams = e[:, None, :].expand(-1, 3, -1).to(self.stream_dtype).contiguous()
        trace = []
        routes = []
        for blk in self.blocks:
            streams, ids_e = self.block(blk, streams)
            if ids_e is not None:
                routes.append(ids_e[-1])
            if keep_streams:
                trace.append(streams[-1].clone())
        h_out = rmsnorm_a(read(streams, self.readout.read), self.final_norm)
        logits = h_out[-1:].to(F32) @ self.wts.bf16("output.weight").T
        return logits[0], h_out, trace, routes


class Mtp:
    """The multi-token prediction module (spec model.md 9): one attention +
    MoE block on a plain residual, its own attention caches (fp8 K/V and
    indexer keys, as the reference serves them, attention.md 9).

    Its cache row i holds the input (h_i, t_{i+1}): the trunk's final-normed
    hidden of position i and the next token's embedding (the image embedding
    at image positions), the EAGLE shift. A draft row takes the MTP's own
    output as the hidden of the next."""

    def __init__(self, model, topk):
        ck, self.wts = model.ck, model.wts
        p = "mtp_layers.0."
        self.norm_e = ck.get("mtp_norm_e.weight").to(F32)
        self.norm_h = ck.get("mtp_norm_h.weight").to(F32)
        self.norm = ck.get("mtp_norm.weight").to(F32)
        self.attn_norm = ck.get(p + "attention_norm.weight").to(F32)
        self.ffn_norm = ck.get(p + "ffn_norm.weight").to(F32)
        self.sc_norm = ck.get(p + "shortcut_moe_pre_norm.weight").to(F32)
        self.attention = Attention(self.wts, p + "attention.", topk)
        self.moe = Moe(self.wts, p)
        self.shared = p + "shared_experts."
        self.embeddings = model.embeddings

    def rows(self):
        return self.attention.keys.shape[0]

    def __call__(self, embeds, hidden):
        """Appends rows for (hidden[i], embeds[i]); returns their normed
        outputs [n, H] (BF16) and the last row's logits (FP32)."""
        cat = torch.cat([rmsnorm_b(embeds, self.norm_e), rmsnorm_b(hidden, self.norm_h)], -1)
        x = linear(cat, self.wts.linear("mtp_linear"))
        a_in = rmsnorm_b(x, self.attn_norm)
        sc = rmsnorm_b(x, self.sc_norm)  # the routed path reads the block input
        a = self.attention(a_in)
        f_in, res = fused_add_rmsnorm_b(a, x, self.ffn_norm)
        routed, _ = self.moe.routed(sc)
        shared = dense_ffn(self.wts, self.shared, f_in)
        m = (routed.to(F32) + shared.to(F32)).to(BF16)
        out, _ = fused_add_rmsnorm_b(m, res, self.norm)
        logits = out[-1:].to(F32) @ self.wts.bf16("output.weight").T
        return out, logits[0]

    def embed(self, ids, image_rows=None):
        e = self.embeddings[torch.tensor(ids)].clone()
        if image_rows is not None:
            at = torch.tensor(ids) == IMG_ID
            if int(at.sum()):
                e[at] = image_rows.to(e.dtype)
        return e

    def chain(self, anchor, hidden, count):
        """Drafts `count` tokens after `anchor` greedily from the trunk's
        hidden of the position before it; keeps only the anchor's row."""
        keep = self.rows() + 1
        drafts, passes = [], []
        token, h = anchor, hidden[None]
        for _ in range(count):
            h, logits = self(self.embed([token]), h)
            token = int(torch.argmax(logits))
            drafts.append(token)
            passes.append(logits)
        self.attention.truncate(keep)
        return drafts, passes


# ----------------------------------------------------------------------- main

def top16(logits):
    top = torch.topk(logits, 16)
    return {"ids": [int(i) for i in top.indices], "logits": [round(float(v), 4) for v in top.values]}


def add_fixture_case(args, ids, generated, all_logits, mtp_steps=None):
    """Adds (or replaces) one case in a compact JSON fixture for the GPU test
    `mistral5.forward`: the prompt and greedy ids and the 16 best logits of
    every pass; with `--mtp`, per greedy token the MTP's drafts after it and
    the 16 best logits of each draft row."""
    path = args.fixture
    fixture = json.loads(path.read_text()) if path.exists() else {
        "generator": "tools/reference/forward.py --fixture", "cases": []}
    fixture["torch"] = torch.__version__
    if args.text is not None:
        prompt = {"text": args.text}
    elif args.tokens:
        prompt = {"tokens": args.tokens}
    else:
        prompt = {"chat": args.chat, "effort": args.effort}
        if args.image:
            prompt["images"] = args.image
    passes = [top16(logits) for logits in all_logits]
    case = {"name": args.fixture_name or "case", "prompt": prompt, "index_top_k": args.topk,
            "prompt_ids": ids, "generated_ids": generated, "passes": passes}
    if mtp_steps:
        case["mtp"] = [{"drafts": drafts, "passes": [top16(lg) for lg in lgs]}
                       for drafts, lgs in mtp_steps]
    fixture["cases"] = [c for c in fixture["cases"] if c["name"] != case["name"]] + [case]
    path.write_text(json.dumps(fixture, indent=1) + "\n")
    print("fixture case", case["name"], "->", path)


def check_blocks(model, path):
    """Runs every block on the streams another implementation wrote before it
    (`mistral5_forward_probe --dump`) and compares with what that
    implementation wrote after it: the error each block adds by itself,
    without what earlier blocks passed on. BF16 streams that differ only in
    rounding differ by about one unit in the last place."""
    from safetensors.torch import load_file
    dump = load_file(str(path))
    ids = dump["prompt_ids"].tolist()
    other = dump["streams"]  # [tokens, blocks, 3, hidden]
    e = model.embeddings[torch.tensor(ids)]
    inputs = e[:, None, :].expand(-1, 3, -1).to(model.stream_dtype).contiguous()
    print(f"{len(ids)} tokens; per block: relative error over all tokens and at the last,"
          " max |diff| in BF16 ulps, share of values off by more than one ulp")
    for b, blk in enumerate(model.blocks):
        out, _ = model.block(blk, inputs)
        mine = out.to(F32)
        want = other[:, b]
        diff = mine - want
        rel = float(diff.norm() / want.norm())
        rel_last = float(diff[-1].norm() / want[-1].norm())
        ulp = torch.pow(2.0, torch.floor(torch.log2(want.abs().clamp_min(1e-30))) - 7)
        ulps = diff.abs() / ulp
        kind = ("gdp " if isinstance(blk["mixer"], Gdp) else "attn") + \
            {None: "     ", "-": "+ffn ", "E": "+moe "}[blk["ffn"]]
        worst = int(torch.argmax(ulps.flatten()))
        token = worst // (3 * want.shape[-1])
        print(f"block {b:2d} {kind} rel {rel:.2e} last {rel_last:.2e} "
              f"max {float(ulps.max()):7.1f} ulp (token {token:3d}) "
              f">1ulp {float((ulps > 1).float().mean()):.2e}", flush=True)
        inputs = want.to(model.stream_dtype).contiguous()


def image_data_url(spec):
    """A data URL of SPEC: the file's own bytes, or a generated image as PNG."""
    import base64
    import io
    if spec.startswith("gen:"):
        from vision import generate
        buf = io.BytesIO()
        generate(spec).save(buf, format="PNG")
        data, mime = buf.getvalue(), "image/png"
    else:
        path = Path(spec)
        data = path.read_bytes()
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
            path.suffix.lower(), "image/png")
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def image_rows(args):
    """Embeddings of every image (spec/vision.md 3-5), checked against the
    pixels mistral-common's tokenizer produced for the same request."""
    import numpy as np
    from vision import Vision, load_image, preprocess
    vision = Vision(args.model)
    rows = []
    for spec, want in zip(args.image, args.tokenizer_images, strict=True):
        pixels, wt, ht = preprocess(load_image(spec))
        assert np.array_equal(np.asarray(want, dtype=np.float32).view(np.uint32), pixels.view(np.uint32)), spec
        t0 = time.time()
        with torch.no_grad():
            _, e = vision(pixels)
        print(f"image {spec}: {wt}x{ht} tokens, pixels as the tokenizer's, encoder {time.time() - t0:.1f} s",
              flush=True)
        rows.append(e)
    return torch.cat(rows).to(BF16)


def tokenize(args, root):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.validator import ValidationMode
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(root / "tekken.json"), mode=ValidationMode.test)
    if args.tokens:
        ids = [int(t) for t in args.tokens.split(",")]
    elif args.chat is not None:
        content = args.chat
        if args.image:
            content = [{"type": "image_url", "image_url": {"url": image_data_url(spec)}} for spec in args.image]
            content.append({"type": "text", "text": args.chat})
        request = {"messages": [{"role": "user", "content": content}]}
        if args.effort != "none":
            request["reasoning_effort"] = args.effort
        req = ChatCompletionRequest.from_openai(**request)
        encoded = tok.encode_chat_completion(req)
        ids = encoded.tokens
        args.tokenizer_images = list(encoded.images)
    else:
        raw = tok.instruct_tokenizer.tokenizer
        ids = [raw.bos_id] + raw.encode(args.text, bos=False, eos=False)
    return tok, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokens")
    src.add_argument("--chat")
    src.add_argument("--chat-file", type=Path)
    src.add_argument("--text")
    src.add_argument("--check-blocks", type=Path, metavar="TRACE")
    ap.add_argument("--effort", default="none", choices=["none", "low", "high", "max"])
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--fp32-streams", action="store_true")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--fixture", type=Path)
    ap.add_argument("--fixture-name")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--image", action="append", metavar="SPEC")
    ap.add_argument("--mtp", type=int, default=0, metavar="N")
    args = ap.parse_args()
    if args.image and args.chat is None and args.chat_file is None:
        ap.error("--image needs --chat or --chat-file")
    if args.chat_file:
        args.chat = args.chat_file.read_text()
    torch.set_num_threads(args.threads)

    if args.check_blocks:
        model = Model(args.model, args.topk, args.fp32_streams)
        check_blocks(model, args.check_blocks)
        return

    tok, ids = tokenize(args, args.model)
    raw = tok.instruct_tokenizer.tokenizer
    print(f"prompt: {len(ids)} tokens", flush=True)

    t0 = time.time()
    model = Model(args.model, args.topk, args.fp32_streams)
    print(f"setup {time.time() - t0:.1f} s", flush=True)

    rows = image_rows(args) if args.image else None
    t0 = time.time()
    logits, h_out, trace, routes = model.forward(ids, keep_streams=args.save is not None, image_rows=rows)
    print(f"prefill {time.time() - t0:.1f} s", flush=True)
    mtp, mtp_steps = None, []
    if args.mtp:
        t0 = time.time()
        mtp = Mtp(model, args.topk)
        if len(ids) > 1:
            mtp(mtp.embed(ids[1:], rows), h_out[:-1])
        print(f"MTP prefill {time.time() - t0:.1f} s", flush=True)
    pending = h_out[-1]
    all_logits = [logits]
    generated = []
    for _ in range(args.generate):
        nxt = int(torch.argmax(logits))
        generated.append(nxt)
        if nxt == raw.eos_id:
            break
        if mtp is not None:
            mtp_steps.append(mtp.chain(nxt, pending, args.mtp))
        t0 = time.time()
        logits, h, _, _ = model.forward([nxt])
        pending = h[-1]
        all_logits.append(logits)
        drafted = f" drafts {mtp_steps[-1][0]}" if mtp is not None else ""
        print(f"  {nxt:6d} {raw.id_to_piece(nxt)!r} ({time.time() - t0:.1f} s){drafted}", flush=True)
    if mtp_steps:
        # Greedy acceptance: drafts after token j against tokens j + 1, ...
        accepted, depth_hits, depth_tries = [], [0] * args.mtp, [0] * args.mtp
        for j, (drafts, _) in enumerate(mtp_steps):
            future = generated[j + 1:j + 1 + args.mtp]
            if len(future) < args.mtp:
                break
            n = 0
            while n < args.mtp and drafts[n] == future[n]:
                n += 1
            accepted.append(n)
            for d in range(min(n + 1, args.mtp)):
                depth_tries[d] += 1
                depth_hits[d] += d < n
        if accepted:
            rates = [f"{h}/{t}" for h, t in zip(depth_hits, depth_tries)]
            print(f"MTP greedy acceptance: {sum(accepted) / len(accepted):.2f} of {args.mtp} drafts per step "
                  f"over {len(accepted)} steps; per depth {rates}")

    top = torch.topk(all_logits[0], 8)
    print("top-8 after the prompt:", [(int(i), raw.id_to_piece(int(i)), round(float(v), 3))
                                      for v, i in zip(top.values, top.indices)])
    if generated:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        print("greedy:", repr(raw.decode(generated, special_token_policy=SpecialTokenPolicy.KEEP)))

    if args.save:
        from safetensors.torch import save_file
        tensors = {
            "prompt_ids": torch.tensor(ids, dtype=torch.int32),
            "generated_ids": torch.tensor(generated, dtype=torch.int32),
            "logits": torch.stack(all_logits).contiguous(),
            "streams": torch.stack(trace).to(F32).contiguous(),
            "routes": torch.stack(routes).to(torch.int32).contiguous(),
            "h_out_last": h_out[-1].to(F32).contiguous(),
        }
        if rows is not None:
            tensors["image_rows"] = rows.contiguous()
        meta = {"generator": "tools/reference/forward.py", "torch": torch.__version__,
                "topk": str(args.topk), "streams": "fp32" if args.fp32_streams else "bf16"}
        save_file(tensors, str(args.save), metadata=meta)
        print("saved", args.save)

    if args.fixture:
        add_fixture_case(args, ids, generated, all_logits, mtp_steps)


if __name__ == "__main__":
    main()
