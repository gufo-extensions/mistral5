"""Check that BF16 weights with a qscale_weight lie on the FP8 E4M3 grid.

usage: fp8_grid_check.py SNAPSHOT_DIR [max_tensors]
For each `<name>.weight` with `<name>.qscale_weight` (F32 [out, in/32]):
w / scale must be an E4M3 value (|x| <= 448, 3 mantissa bits) and the scale
a power of two. Reads the shards with plain numpy (no torch).
"""
import json, struct, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]); limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n

def load(path, hdr, base, name):
    t = hdr[name]; b, e = t["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + b); raw = f.read(e - b)
    if t["dtype"] == "BF16":
        a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return a.view(np.float32).reshape(t["shape"])
    if t["dtype"] == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(t["shape"])
    raise ValueError(t["dtype"])

def e4m3_grid(x):
    """True where x is exactly representable in E4M3 (finite, |x|<=448)."""
    ax = np.abs(x.astype(np.float64))
    ok = ax <= 448
    nz = ax > 0
    e = np.floor(np.log2(np.where(nz, ax, 1.0)))
    e = np.maximum(e, -6)                     # subnormals below 2^-6
    q = ax / np.exp2(e - 3)                    # 3 mantissa bits
    return ok & (~nz | (np.abs(q - np.round(q)) == 0))

idx = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
done = 0; bad = 0
cache = {}
for name, shard in sorted(idx.items()):
    if not name.endswith(".qscale_weight"): continue
    wname = name[: -len("qscale_weight")] + "weight"
    shards = {idx[name], idx.get(wname)}
    if any(s is None or not (root / s).exists() or (root / s).stat().st_size == 0 for s in shards):
        continue
    for s in shards:
        if s not in cache: cache[s] = header(root / s)
    hs, bs = cache[idx[name]]; hw, bw = cache[idx[wname]]
    try:
        scale = load(root / idx[name], hs, bs, name)
        w = load(root / idx[wname], hw, bw, wname)
    except OSError:
        continue
    out, inn = w.shape; blk = inn // scale.shape[1]
    s = np.repeat(scale, blk, axis=1)
    pow2 = np.all(np.frexp(scale)[0] == 0.5)
    on = e4m3_grid(w / s)
    frac = on.mean()
    print(f"{wname:60s} {str(w.shape):14s} block {blk} pow2 {pow2} on-grid {frac:.6f} max|w/s| {np.abs(w/s).max():.1f}")
    bad += int(frac < 1.0 or not pow2); done += 1
    if done >= limit: break
print(f"checked {done}, not exact {bad}")
