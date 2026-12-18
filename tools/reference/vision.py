"""Mistral 5 Nano vision input on the CPU: the numerical reference.

usage: vision.py [--model MODEL_DIR] --image SPEC [--image SPEC ...]
                 [--fp32] [--check-mc] [--check-hf] [--save OUT.safetensors]
                 [--fixture OUT.json] [--threads N]

An image SPEC is a file path or a generated test image `gen:NAME:WxH`
(`pattern`: RGB, `alpha`: RGBA with varying transparency, `shapes`: a red
disc, a blue square and a green triangle on white). The generators are
integer formulas (see `generate`), so other implementations can rebuild them.

The steps follow docs/models/mistral-5-nano/spec/vision.md:

* preprocessing (sections 3.1 to 3.5): RGB conversion with transparency
  composited onto white, mistral-common's token grid, OpenCV's INTER_AREA
  resize (`inter_area.py`), normalization in float32. `--check-mc` compares
  pixels and tokens with mistral-common's own `ImageEncoder` (bit for bit).
* encoder, patch merger and adapter (sections 4 and 5): every product with
  BF16 operands, FP32 accumulation and a BF16 result; RMSNorm variant B;
  2D RoPE with interleaved pairs in FP32; attention in FP32 per image;
  SiLU and GELU-tanh in FP32 with the rounding points of vLLM.
  `--fp32` drops every BF16 rounding (for error estimates).
  `--check-hf` runs transformers' `PixtralVisionModel` and
  `Mistral3MultiModalProjector` in FP32 on the same pixels (an independent
  implementation, rotate-half RoPE with permuted wq/wk) and compares with
  this file's FP32 path.

`--save` writes the pixels, the encoder output and the embeddings per image.
`--fixture` adds (or replaces, by SPEC) cases in a JSON fixture
(tests/fixtures/vision_golden.json): the token grid and the SHA-256 of the
normalized float32 pixels (little-endian, CHW) of every image and, with
`--model`, its embedding rows (BF16 bits as hex, 4 digits per value):
`embeddings_bf16` from the BF16 path, `embeddings_fp32` (rounded to BF16
only when written) with `--fp32`. A case keeps the other path's rows while
its pixels stay the same. The fixture also records the SHA-256 of the RoPE
table (section 4.3, [110, 110, 64, 2] float32).

Run with the workspace venv (CPU torch), niced:
`python -I tools/reference/vision.py --model MODEL --image gen:shapes:224x224`.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inter_area  # noqa: E402

BF16 = torch.bfloat16
F32 = torch.float32

PATCH = 14
MERGE = 2
TOKEN_PX = PATCH * MERGE
MAX_IMAGE = 1540
D = 2048
HEADS = 16
HEAD_DIM = D // HEADS
FFN = 6144
LAYERS = 30
THETA = 10000.0
EPS = 1e-5
TEXT_H = 3072
IMG, IMG_BREAK, IMG_END = 10, 12, 13
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


# ------------------------------------------------------------- test images

def generate(spec: str) -> Image.Image:
    """`gen:NAME:WxH`. pattern: r = (3x+5y) mod 256, g = (x*y+17) mod 256,
    b = (255-2x+y) mod 256; alpha: the same plus a = (7x+11y) mod 256;
    shapes: drawn with Pillow (not meant to be rebuilt elsewhere)."""
    _, name, size = spec.split(":")
    w, h = (int(v) for v in size.split("x"))
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    if name in ("pattern", "alpha"):
        r = (3 * x + 5 * y) % 256
        g = (x * y + 17) % 256
        b = (255 - 2 * x + y) % 256
        if name == "pattern":
            return Image.fromarray(np.stack([r, g, b], -1).astype(np.uint8), "RGB")
        a = (7 * x + 11 * y) % 256
        return Image.fromarray(np.stack([r, g, b, a], -1).astype(np.uint8), "RGBA")
    if name == "shapes":
        img = Image.new("RGB", (w, h), "white")
        draw = ImageDraw.Draw(img)
        s = min(w, h)
        draw.ellipse([0.08 * w, 0.1 * h, 0.08 * w + 0.35 * s, 0.1 * h + 0.35 * s], fill=(220, 30, 30))
        draw.rectangle([0.55 * w, 0.12 * h, 0.55 * w + 0.3 * s, 0.12 * h + 0.3 * s], fill=(30, 60, 220))
        draw.polygon([(0.5 * w, 0.55 * h), (0.3 * w, 0.92 * h), (0.7 * w, 0.92 * h)], fill=(30, 170, 60))
        return img
    raise SystemExit(f"unknown generator {name!r}")


def load_image(spec: str) -> Image.Image:
    if spec.startswith("gen:"):
        return generate(spec)
    img = Image.open(spec)
    img.load()
    return img


# ----------------------------------------------------------- preprocessing

def to_rgb(img: Image.Image) -> np.ndarray:
    """Section 3.1: uint8 (h, w, 3). Modes other than RGB go through RGBA
    and are composited onto white: round((255*(255-a) + c*a) / 255)."""
    if img.mode == "RGB":
        return np.asarray(img, dtype=np.uint8).copy()
    rgba = np.asarray(img.convert("RGBA"), dtype=np.int64)
    a = rgba[..., 3:4]
    t = 255 * (255 - a) + rgba[..., :3] * a + 128
    return (((t >> 8) + t) >> 8).astype(np.uint8)


def token_grid(w: int, h: int) -> tuple[int, int]:
    """Section 3.2 (mistral-common `_image_to_num_tokens`): (wt, ht)."""
    ratio = max(h / MAX_IMAGE, w / MAX_IMAGE)
    if ratio > 1:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    return (w - 1) // TOKEN_PX + 1, (h - 1) // TOKEN_PX + 1


def image_tokens(wt: int, ht: int) -> list[int]:
    ids = ([IMG] * wt + [IMG_BREAK]) * ht
    ids[-1] = IMG_END
    return ids


def preprocess(img: Image.Image):
    """Sections 3.1 to 3.4: (pixels float32 [3, 28*ht, 28*wt], wt, ht)."""
    rgb = to_rgb(img)
    wt, ht = token_grid(img.size[0], img.size[1])
    resized = inter_area.resize(rgb.astype(np.float32), (wt * TOKEN_PX, ht * TOKEN_PX))
    x = resized / np.float32(255.0)
    x = x - np.asarray(MEAN, dtype=np.float32)
    x = x / np.asarray(STD, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)), wt, ht


def pixels_sha256(pixels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(pixels, dtype="<f4").tobytes()).hexdigest()


def check_mc(img: Image.Image, pixels: np.ndarray, wt: int, ht: int) -> bool:
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

    enc = ImageEncoder(ImageConfig(image_patch_size=PATCH, max_image_size=MAX_IMAGE, spatial_merge_size=MERGE),
                       SpecialImageIDs(img=IMG, img_break=IMG_BREAK, img_end=IMG_END))
    want = enc(ImageChunk(image=img))
    same_tokens = list(want.tokens) == image_tokens(wt, ht)
    same_pixels = want.image.shape == pixels.shape and np.array_equal(
        np.asarray(want.image, dtype=np.float32).view(np.uint32), pixels.view(np.uint32))
    print(f"  mistral-common: tokens {'equal' if same_tokens else 'DIFFER'}, "
          f"pixels {'bit-identical' if same_pixels else 'DIFFER'}")
    return same_tokens and same_pixels


# ----------------------------------------------------------------- encoder

class Checkpoint:
    def __init__(self, root: Path):
        from safetensors import safe_open
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]
        self.root = root
        self.files = {}
        self.open = safe_open

    def get(self, name):
        shard = self.weight_map[name]
        if shard not in self.files:
            self.files[shard] = self.open(str(self.root / shard), framework="pt")
        return self.files[shard].get_tensor(name).to(F32)


def rope_table() -> torch.Tensor:
    """Section 4.3, as vLLM builds it on the CPU: [110, 110, 64, 2] (cos, sin)."""
    side = MAX_IMAGE // PATCH
    freqs = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    h = torch.arange(side)
    w = torch.arange(side)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat([freqs_h[:, None, :].repeat(1, side, 1), freqs_w[None, :, :].repeat(side, 1, 1)], dim=-1)
    return torch.view_as_real(torch.polar(torch.ones_like(freqs_2d), freqs_2d))


class Vision:
    """Encoder, pre-projector norm, patch merger and adapter. Tensors are
    FP32; `self.rnd` rounds to BF16 values unless `fp32`."""

    def __init__(self, root: Path, fp32: bool = False):
        ck = Checkpoint(root)
        self.fp32 = fp32
        self.patch = ck.get("vision_encoder.patch_conv.weight").reshape(D, -1)
        self.ln_pre = ck.get("vision_encoder.ln_pre.weight")
        self.layers = []
        for n in range(LAYERS):
            p = f"vision_encoder.transformer.layers.{n}."
            self.layers.append({k: ck.get(p + v) for k, v in {
                "attention_norm": "attention_norm.weight", "ffn_norm": "ffn_norm.weight",
                "wq": "attention.wq.weight", "wk": "attention.wk.weight",
                "wv": "attention.wv.weight", "wo": "attention.wo.weight",
                "w1": "feed_forward.w1.weight", "w2": "feed_forward.w2.weight",
                "w3": "feed_forward.w3.weight"}.items()})
        self.pre_mm = ck.get("pre_mm_projector_norm.weight")
        self.merge = ck.get("patch_merger.merging_layer.weight")
        self.w_in = ck.get("vision_language_adapter.w_in.weight")
        self.w_out = ck.get("vision_language_adapter.w_out.weight")
        self.rope = rope_table()

    def rnd(self, x):
        return x if self.fp32 else x.to(BF16).to(F32)

    def linear(self, x, w):
        return self.rnd(x @ w.T)

    def rmsnorm(self, x, w):
        y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)
        return self.rnd(self.rnd(y) * w)

    def rotate(self, x, cs):
        """x [N, heads, 128]; pairs (2i, 2i+1) times (cos + i sin) in FP32."""
        xc = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
        f = torch.view_as_complex(cs.contiguous())[:, None, :]
        return self.rnd(torch.view_as_real(xc * f).flatten(-2))

    def attention(self, a, layer, cs):
        n = a.shape[0]
        q = self.rotate(self.linear(a, layer["wq"]).reshape(n, HEADS, HEAD_DIM), cs)
        k = self.rotate(self.linear(a, layer["wk"]).reshape(n, HEADS, HEAD_DIM), cs)
        v = self.linear(a, layer["wv"]).reshape(n, HEADS, HEAD_DIM)
        o = torch.empty_like(q)
        scale = HEAD_DIM ** -0.5
        for hd in range(HEADS):
            s = (q[:, hd] @ k[:, hd].T) * scale
            o[:, hd] = torch.softmax(s, dim=-1) @ v[:, hd]
        return self.linear(self.rnd(o).reshape(n, D), layer["wo"])

    def ffn(self, f, layer):
        g = self.linear(f, layer["w1"])
        u = self.linear(f, layer["w3"])
        s = self.rnd(g / (1.0 + torch.exp(-g)))
        return self.linear(self.rnd(s * u), layer["w2"])

    def encoder(self, pixels: torch.Tensor) -> torch.Tensor:
        """Section 4: pixels [3, H, W] (normalized FP32) -> [Hp*Wp, 2048]."""
        _, hgt, wid = pixels.shape
        hp, wp = hgt // PATCH, wid // PATCH
        patches = pixels.reshape(3, hp, PATCH, wp, PATCH).permute(1, 3, 0, 2, 4).reshape(hp * wp, -1)
        x = self.linear(self.rnd(patches), self.patch)
        x = self.rmsnorm(x, self.ln_pre)
        rows = torch.arange(hp).repeat_interleave(wp)
        cols = torch.arange(wp).repeat(hp)
        cs = self.rope[rows, cols]
        for layer in self.layers:
            h = self.rnd(x + self.attention(self.rmsnorm(x, layer["attention_norm"]), layer, cs))
            x = self.rnd(h + self.ffn(self.rmsnorm(h, layer["ffn_norm"]), layer))
        return x

    def project(self, x: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        """Section 5: encoder rows [Hp*Wp, 2048] -> embeddings [Hp/2*Wp/2, 3072]."""
        z = self.rmsnorm(x, self.pre_mm)
        grid = z.reshape(hp // MERGE, MERGE, wp // MERGE, MERGE, D)
        m = grid.permute(0, 2, 4, 1, 3).reshape(-1, D * MERGE * MERGE)  # index d*4 + di*2 + dj
        y = self.linear(m, self.merge)
        t = self.linear(y, self.w_in)
        g = self.rnd(0.5 * t * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (t + 0.044715 * t * t * t))))
        return self.linear(g, self.w_out)

    def __call__(self, pixels: np.ndarray):
        px = torch.from_numpy(pixels)
        x = self.encoder(px)
        e = self.project(x, px.shape[1] // PATCH, px.shape[2] // PATCH)
        return x, e


def check_hf(vision: "Vision", pixels: np.ndarray, x_ref: torch.Tensor, e_ref: torch.Tensor):
    """Runs transformers' Pixtral encoder and Mistral3 projector in FP32."""
    from transformers import MistralConfig, PixtralVisionConfig
    from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
    from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
    from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

    vcfg = PixtralVisionConfig(hidden_size=D, intermediate_size=FFN, num_hidden_layers=LAYERS,
                               num_attention_heads=HEADS, num_channels=3, image_size=MAX_IMAGE,
                               patch_size=PATCH, hidden_act="silu",
                               rope_parameters={"rope_type": "axial", "rope_theta": THETA})
    vcfg._attn_implementation = "eager"
    model = PixtralVisionModel(vcfg).to(F32).eval()

    def permute(w):  # interleaved pairs -> rotate-half halves (HF conversion script)
        return w.view(HEADS, HEAD_DIM // 2, 2, D).transpose(1, 2).reshape(D, D)

    sd = {"patch_conv.weight": vision.patch.reshape(D, 3, PATCH, PATCH), "ln_pre.weight": vision.ln_pre}
    for n, layer in enumerate(vision.layers):
        p = f"transformer.layers.{n}."
        sd.update({p + "attention_norm.weight": layer["attention_norm"], p + "ffn_norm.weight": layer["ffn_norm"],
                   p + "attention.q_proj.weight": permute(layer["wq"]),
                   p + "attention.k_proj.weight": permute(layer["wk"]),
                   p + "attention.v_proj.weight": layer["wv"], p + "attention.o_proj.weight": layer["wo"],
                   p + "feed_forward.gate_proj.weight": layer["w1"], p + "feed_forward.up_proj.weight": layer["w3"],
                   p + "feed_forward.down_proj.weight": layer["w2"]})
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all("inv_freq" in k for k in missing), (missing, unexpected)

    mcfg = Mistral3Config(vision_config=vcfg, text_config=MistralConfig(hidden_size=TEXT_H, rms_norm_eps=EPS),
                          projector_hidden_act="gelu_pytorch_tanh", spatial_merge_size=MERGE,
                          multimodal_projector_bias=False)
    proj = Mistral3MultiModalProjector(mcfg).to(F32).eval()
    proj.load_state_dict({"norm.weight": vision.pre_mm, "patch_merger.merging_layer.weight": vision.merge,
                          "linear_1.weight": vision.w_in, "linear_2.weight": vision.w_out})
    with torch.no_grad():
        px = torch.from_numpy(pixels)[None]
        sizes = [(px.shape[2], px.shape[3])]
        x = model(px, image_sizes=sizes).last_hidden_state[0]
        e = proj(x, torch.tensor(sizes))

    def rel(a, b):
        return float((a - b).norm() / b.norm())

    print(f"  transformers FP32 vs this FP32: encoder rel {rel(x, x_ref):.2e}, embeddings rel {rel(e, e_ref):.2e}")
    return rel(e, e_ref)


# -------------------------------------------------------------------- main

def bf16_hex(row: torch.Tensor) -> str:
    bits = row.to(BF16).contiguous().view(torch.int16).numpy().astype(np.uint16)
    return "".join(f"{int(b):04x}" for b in bits)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--image", action="append", required=True)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--check-mc", action="store_true")
    ap.add_argument("--check-hf", action="store_true")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--fixture", type=Path)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.check_hf and not args.fp32:
        raise SystemExit("--check-hf compares FP32 paths; add --fp32")

    vision = None
    if args.model:
        t0 = time.time()
        vision = Vision(args.model, fp32=args.fp32)
        print(f"weights {time.time() - t0:.1f} s", flush=True)

    ok = True
    cases = []
    saved = {}
    for n, spec in enumerate(args.image):
        img = load_image(spec)
        pixels, wt, ht = preprocess(img)
        digest = pixels_sha256(pixels)
        print(f"{spec}: {img.mode} {img.size[0]}x{img.size[1]} -> {wt}x{ht} tokens, "
              f"pixels {pixels.shape[2]}x{pixels.shape[1]} sha256 {digest[:16]}", flush=True)
        if args.check_mc:
            ok &= check_mc(img, pixels, wt, ht)
        case = {"image": spec, "width": img.size[0], "height": img.size[1], "tokens": [wt, ht],
                "pixels_sha256": digest}
        if vision is not None:
            t0 = time.time()
            with torch.no_grad():
                x, e = vision(pixels)
            print(f"  encoder {x.shape[0]} patches -> {e.shape[0]} rows in {time.time() - t0:.1f} s; "
                  f"|e| mean {float(e.norm(dim=-1).mean()):.3f}", flush=True)
            if args.check_hf:
                ok &= check_hf(vision, pixels, x, e) < 1e-4
            case["embeddings_fp32" if args.fp32 else "embeddings_bf16"] = [bf16_hex(r) for r in e]
            saved[f"{n}.pixels"] = torch.from_numpy(pixels)
            saved[f"{n}.encoder"] = x.contiguous()
            saved[f"{n}.embeddings"] = e.contiguous()
        cases.append(case)

    if args.save:
        from safetensors.torch import save_file
        save_file(saved, str(args.save), metadata={"generator": "tools/reference/vision.py",
                                                    "images": json.dumps(args.image),
                                                    "mode": "fp32" if args.fp32 else "bf16"})
        print("saved", args.save)
    if args.fixture:
        import cv2
        import mistral_common
        fixture = json.loads(args.fixture.read_text()) if args.fixture.exists() else {
            "generator": "tools/reference/vision.py --fixture", "cases": []}
        fixture.update({"torch": torch.__version__, "mistral_common": mistral_common.__version__,
                        "opencv": cv2.__version__,
                        "rope_sha256": hashlib.sha256(rope_table().numpy().tobytes()).hexdigest()})
        # A case keeps the embeddings of the other path; new pixels drop both.
        old = {c["image"]: c for c in fixture["cases"]}
        for case in cases:
            prev = old.get(case["image"])
            if prev is not None and prev["pixels_sha256"] == case["pixels_sha256"]:
                case = {**prev, **case}
            old[case["image"]] = case
        fixture["cases"] = list(old.values())
        args.fixture.write_text(json.dumps(fixture, indent=1) + "\n")
        print("fixture ->", args.fixture)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
