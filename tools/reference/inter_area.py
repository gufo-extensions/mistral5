"""OpenCV's `cv2.resize(..., interpolation=cv2.INTER_AREA)` on float32 images,
reproduced bit for bit in numpy.

mistral-common resizes every image with it (`transform_image`), so the pixel
values the vision encoder sees depend on its rounding. This module follows
OpenCV 5.1.0 `modules/imgproc/src/resize.cpp` as built for the x86-64 wheels
(SSE3 baseline: float products and sums are separate IEEE single operations,
no fused multiply-add). docs/models/mistral-5-nano/spec/vision.md section 3
describes the three paths:

* same size: a copy;
* both scales >= 1 and both integer (`is_area_fast`): the mean of each
  iscale_y x iscale_x block, summed row-major in groups of four, times
  `1.f / area`;
* both scales >= 1 otherwise: `resizeArea_` with weights from
  `computeResizeAreaTab`, a horizontal pass per source row and a vertical
  accumulation per destination row;
* any upscaled axis: separable two-tap interpolation with the area
  coefficients of `cv::hal::resize`.

`resize(img, (width, height))` takes an (H, W, C) float32 array, like cv2.
Run this file to compare against the installed cv2 on random sizes.
"""

import math
import sys

import numpy as np

F32 = np.float32
DBL_EPSILON = sys.float_info.epsilon


def _cv_round(x: float) -> int:
    # saturate_cast<int>(double) is cvRound: round half to even.
    return int(round(x))


def _area_fast(src: np.ndarray, isx: int, isy: int) -> np.ndarray:
    sh, sw, cn = src.shape
    dh, dw = sh // isy, sw // isx
    blocks = src.reshape(dh, isy, dw, isx, cn).transpose(0, 2, 1, 3, 4).reshape(dh, dw, isy * isx, cn)
    area = isx * isy
    total = np.zeros((dh, dw, cn), dtype=F32)
    k = 0
    while k <= area - 4:
        group = ((blocks[:, :, k] + blocks[:, :, k + 1]) + blocks[:, :, k + 2]) + blocks[:, :, k + 3]
        total = total + group
        k += 4
    while k < area:
        total = total + blocks[:, :, k]
        k += 1
    return total * (F32(1.0) / F32(area))


def _area_tab(ssize: int, dsize: int, scale: float):
    """computeResizeAreaTab: per destination index the (source, weight) list."""
    tab = []
    for d in range(dsize):
        fs1 = d * scale
        fs2 = fs1 + scale
        cell = min(scale, ssize - fs1)
        s1, s2 = math.ceil(fs1), math.floor(fs2)
        s2 = min(s2, ssize - 1)
        s1 = min(s1, s2)
        entries = []
        if s1 - fs1 > 1e-3:
            entries.append((s1 - 1, F32((s1 - fs1) / cell)))
        for s in range(s1, s2):
            entries.append((s, F32(1.0 / cell)))
        if fs2 - s2 > 1e-3:
            entries.append((s2, F32(min(min(fs2 - s2, 1.0), cell) / cell)))
        tab.append(entries)
    return tab


def _padded(tab):
    m = max(len(e) for e in tab)
    idx = np.zeros((len(tab), m), dtype=np.int64)
    wgt = np.zeros((len(tab), m), dtype=F32)
    valid = np.zeros((len(tab), m), dtype=bool)
    for d, entries in enumerate(tab):
        for j, (s, w) in enumerate(entries):
            idx[d, j], wgt[d, j], valid[d, j] = s, w, True
    return idx, wgt, valid


def _area_general(src: np.ndarray, dw: int, dh: int, scale_x: float, scale_y: float) -> np.ndarray:
    sh, sw, cn = src.shape
    xi, xw, xv = _padded(_area_tab(sw, dw, scale_x))
    yi, yw, yv = _padded(_area_tab(sh, dh, scale_y))
    # Horizontal pass of every source row: buf[dx] += S[sx] * alpha in table order.
    buf = np.zeros((sh, dw, cn), dtype=F32)
    for j in range(xi.shape[1]):
        term = src[:, xi[:, j], :] * xw[None, :, j, None]
        buf = np.where(xv[None, :, j, None], buf + term, buf)
    # Vertical: sum = beta * buf for a row's first entry, then sum += beta * buf.
    out = buf[yi[:, 0]] * yw[:, 0, None, None]
    for j in range(1, yi.shape[1]):
        term = buf[yi[:, j]] * yw[:, j, None, None]
        out = np.where(yv[:, j, None, None], out + term, out)
    return out


def _linear_coeffs(ssize: int, dsize: int, scale: float, inv_scale: float):
    """Two-tap area coefficients of cv::hal::resize (area_mode)."""
    sofs = np.zeros(dsize, dtype=np.int64)
    a0 = np.zeros(dsize, dtype=F32)
    a1 = np.zeros(dsize, dtype=F32)
    vmax = dsize
    for d in range(dsize):
        s = math.floor(d * scale)
        f = F32((d + 1) - (s + 1) * inv_scale)
        f = F32(0.0) if f <= 0 else F32(f - F32(math.floor(f)))
        if s + 1 >= ssize:
            vmax = min(vmax, d)
            if s >= ssize - 1:
                f, s = F32(0.0), ssize - 1
        sofs[d] = s
        a0[d] = F32(1.0) - f
        a1[d] = f
    return sofs, a0, a1, vmax


def _linear(src: np.ndarray, dw: int, dh: int, scale_x, inv_x, scale_y, inv_y) -> np.ndarray:
    sh, sw, cn = src.shape
    xo, xa0, xa1, xmax = _linear_coeffs(sw, dw, scale_x, inv_x)
    # Horizontal (HResizeLinear): S[sx]*a0 + S[sx+cn]*a1 before xmax, S[sx] after.
    hor = np.empty((sh, dw, cn), dtype=F32)
    if xmax > 0:
        left = src[:, xo[:xmax], :]
        right = src[:, xo[:xmax] + 1, :]
        hor[:, :xmax] = left * xa0[None, :xmax, None] + right * xa1[None, :xmax, None]
    hor[:, xmax:] = src[:, xo[xmax:], :]
    # Vertical (VResizeLinear): rows sy and sy+1 (clamped), S0*b0 + S1*b1.
    yo = np.zeros(dh, dtype=np.int64)
    yb0 = np.zeros(dh, dtype=F32)
    yb1 = np.zeros(dh, dtype=F32)
    for d in range(dh):
        s = math.floor(d * scale_y)
        f = F32((d + 1) - (s + 1) * inv_y)
        f = F32(0.0) if f <= 0 else F32(f - F32(math.floor(f)))
        yo[d], yb0[d], yb1[d] = s, F32(1.0) - f, f
    r0 = np.clip(yo, 0, sh - 1)
    r1 = np.clip(yo + 1, 0, sh - 1)
    return hor[r0] * yb0[:, None, None] + hor[r1] * yb1[:, None, None]


def resize(src: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """cv2.resize(src, size, interpolation=cv2.INTER_AREA) for float32 (H, W, C)."""
    assert src.dtype == F32 and src.ndim == 3, (src.dtype, src.shape)
    dw, dh = size
    sh, sw, _ = src.shape
    if (dw, dh) == (sw, sh):
        return src.copy()
    inv_x, inv_y = dw / sw, dh / sh
    scale_x, scale_y = 1.0 / inv_x, 1.0 / inv_y
    isx, isy = _cv_round(scale_x), _cv_round(scale_y)
    fast = abs(scale_x - isx) < DBL_EPSILON and abs(scale_y - isy) < DBL_EPSILON
    if scale_x >= 1 and scale_y >= 1:
        if fast:
            return _area_fast(src, isx, isy)
        return _area_general(src, dw, dh, scale_x, scale_y)
    return _linear(src, dw, dh, scale_x, inv_x, scale_y, inv_y)


def _self_test(cases: int, seed: int) -> int:
    import cv2

    rng = np.random.default_rng(seed)
    fixed = [((56, 56), (28, 28)), ((84, 28), (28, 28)), ((30, 20), (28, 28)), ((28, 28), (56, 28)),
             ((1540, 1027), (1540, 1036)), ((3000, 2000), (1540, 1036)), ((97, 3), (112, 28)),
             ((1, 1), (28, 28)), ((29, 57), (28, 28)), ((640, 480), (644, 476)), ((15, 15), (28, 28))]
    failures = 0
    for n in range(cases + len(fixed)):
        if n < len(fixed):
            (sw, sh), (dw, dh) = fixed[n]
        else:
            sw, sh = (int(v) for v in rng.integers(1, 400, 2))
            mode = n % 4
            if mode == 0:  # what mistral-common asks for: the next multiple of 28
                dw, dh = -(-sw // 28) * 28, -(-sh // 28) * 28
            elif mode == 1:
                dw, dh = (int(v) for v in rng.integers(1, 200, 2))
            elif mode == 2:  # integer downscale on both axes
                fx, fy = (int(v) for v in rng.integers(1, 5, 2))
                dw, dh = max(sw // fx, 1), max(sh // fy, 1)
                sw, sh = dw * fx, dh * fy
            else:
                dw, dh = (int(v) for v in rng.integers(1, 600, 2))
        integral = n % 2 == 0
        img = rng.integers(0, 256, (sh, sw, 3)).astype(F32) if integral else rng.random((sh, sw, 3), dtype=F32) * 255
        want = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
        got = resize(img, (dw, dh))
        if want.shape != got.shape or not np.array_equal(want.view(np.uint32), got.view(np.uint32)):
            failures += 1
            diff = int(np.count_nonzero(want != got)) if want.shape == got.shape else -1
            print(f"MISMATCH {sw}x{sh} -> {dw}x{dh}: {diff} values differ")
    print(f"{cases + len(fixed) - failures}/{cases + len(fixed)} size pairs bit-identical to cv2 {cv2.__version__}")
    return 1 if failures else 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sys.exit(_self_test(args.cases, args.seed))
