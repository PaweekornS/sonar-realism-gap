"""Sanity check for the reconstruction metrics: reference values on real val boxes, computed exactly as in
tools/reconstruction.py.

- identity: the box against itself (SSIM 1, PSNR inf): the metric code works.
- speckle: the box against itself with multiplicative Gamma speckle at the seabed's own coefficient of
  variation (what the post-processing adds): how much noise alone lowers SSIM / PSNR.
- seabed: the box against an object-free patch of the same size, two box widths away in range: a floor.
- other real: the box against a different real val object of the same class, resized to the box: what a
  perfect generator of *some* real object would score.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from realism import real_objects  # noqa: E402


def metrics(r, f):
    ws = min(7, (min(r.shape) // 2) * 2 + 1)
    s = structural_similarity(r, f, data_range=255, win_size=ws)
    p = peak_signal_noise_ratio(r, f, data_range=255) if not np.array_equal(r, f) else np.inf
    return s, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    val = real_objects(args.domain, "val")
    out = {k: [] for k in ("identity", "speckle", "seabed", "other real")}
    for i, (g, b, c, sb) in enumerate(val):
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        r = g[y0:y1, x0:x1]
        out["identity"].append(metrics(r, r.copy()))
        # seabed CV from a ring around the box
        ring = g[max(0, y0 - bh):y1 + bh, max(0, x0 - bw):x1 + bw].astype(np.float32)
        cv = float(ring.std() / max(ring.mean(), 1))
        k = 1 / max(cv, 1e-3) ** 2
        noisy = np.clip(r * rng.gamma(k, 1 / k, r.shape), 0, 255).astype(np.uint8)
        out["speckle"].append(metrics(r, noisy))
        dx = 2 * bw * (1 if sb else -1)
        sx0 = x0 + dx
        if 0 <= sx0 and sx0 + bw <= g.shape[1]:
            out["seabed"].append(metrics(r, g[y0:y1, sx0:sx0 + bw]))
        others = [o for j, o in enumerate(val) if o[2] == c and j != i]
        if others:
            og, ob, _, osb = others[int(rng.integers(len(others)))]
            o = og[ob[1]:ob[3], ob[0]:ob[2]]
            o = o if osb == sb else o[:, ::-1]
            out["other real"].append(metrics(r, cv2.resize(o, (bw, bh), interpolation=cv2.INTER_AREA)))
    res = {k: {"n": len(v), "ssim": float(np.mean([s for s, _ in v])),
               "psnr": float(np.mean([p for _, p in v if np.isfinite(p)])) if any(np.isfinite(p) for _, p in v)
               else float("inf")} for k, v in out.items()}
    print(args.domain, json.dumps(res), flush=True)
    d = REPO / "results" / "realism"
    (d / f"{args.domain}__recon_sanity.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
