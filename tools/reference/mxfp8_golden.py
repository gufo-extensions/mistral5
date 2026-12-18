"""Write tests/fixtures/mxfp8_golden.json: load-time MXFP8 requantization.

usage: mxfp8_golden.py MODEL_DIR OUT.json

For a few BF16 trunk linears of the consolidated checkpoint, quantizes the
weight with its F32 block scale exactly as Mistral's vLLM fork does at load
(`quantize_weight_to_mxfp8`, vllm/models/mistral/mistral_large5/nvidia/
model.py): f32(weight) / scale, clamped to +-448, cast to float8_e4m3fn
(round to nearest even); the scale's biased exponent is the E8M0 code. The
fixture stores SHA-256 digests of the codes and exponents, row-major.

Run with the workspace venv (CPU torch): `python -I tools/reference/mxfp8_golden.py ...`.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

TENSORS = [
    "layers.5.attention.wk",
    "layers.5.attention.indexer.wq_b",
    "layers.1.ffn.ffn.w2",
    "mtp_linear",
]


def quantize(weight, scale):
    m, n = scale.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(torch.float8_e4m3fn)
    codes = scaled.clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    bits = scale.contiguous().view(torch.int32)
    assert torch.all((bits & 0x807FFFFF) == 0)
    exponents = ((bits >> 23) & 0xFF).to(torch.uint8)
    return codes.view(torch.uint8), exponents


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    root, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    index = json.loads((root / "consolidated.safetensors.index.json").read_text())
    records = []
    for prefix in TENSORS:
        shard = index["weight_map"][prefix + ".weight"]
        with safe_open(str(root / shard), framework="pt") as f:
            weight = f.get_tensor(prefix + ".weight")
            scale = f.get_tensor(prefix + ".qscale_weight")
        codes, exponents = quantize(weight, scale)
        on_grid = (codes.view(torch.float8_e4m3fn).float() * scale.repeat_interleave(32, 1)
                   == weight.float()).float().mean().item()
        records.append(
            {
                "name": prefix,
                "rows": weight.shape[0],
                "cols": weight.shape[1],
                "codes_sha256": hashlib.sha256(codes.numpy().tobytes()).hexdigest(),
                "exponents_sha256": hashlib.sha256(exponents.numpy().tobytes()).hexdigest(),
                "first_codes": codes.flatten()[:16].tolist(),
                "on_grid_fraction": round(on_grid, 4),
            }
        )
        print(prefix, weight.shape, f"on grid {on_grid:.4f}")
    out = {"generator": "tools/reference/mxfp8_golden.py", "torch": torch.__version__,
           "tensors": records}
    out_path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
