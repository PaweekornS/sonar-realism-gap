"""Reconstruction metrics (SSIM, PSNR, LPIPS) of the four final methods on real val objects.

Each real val object is replaced by what a method would put in its box, and the box is compared with the
original. Generators redraw the masked box from its context. Copy-paste methods cannot redraw a given
object, so they put a real train object of the same class into the box (resized to it, hard paste):
- copy-paste: a random one;
- physics-aware: the one from the closest normalised ground range (shadow orientation is already canonical).
- gan / diffusion: inpaint, then the same post-processing as the final sets (speckle, then highlight).
SSIM and PSNR reward blur and need a paired ground truth that no method tries to match, so they are a weak
signal of realism; they are reported with LPIPS. Each metric is computed inside the box (the area of
interest) and on the whole image (image_*). Writes results/realism/<domain>__recon4.json.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tools"))
from realism import real_objects  # noqa: E402
from postprocess_set import alpha_map  # noqa: E402
from synth import inpaint as ip  # noqa: E402
from synth import speckle, tone  # noqa: E402
from synth.geometry import analyze  # noqa: E402

METHODS = ["copy-paste", "physics-aware", "gan", "diffusion"]
RES_WHOLE = 512  # LPIPS resolution for the whole-image comparison


def with_range(objs):
    cache, out = {}, []
    for g, b, c, sb in objs:
        k = id(g)
        if k not in cache:
            cache[k] = analyze(g)
        out.append((g, b, c, sb, cache[k].range_norm((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)))
    return out


def paste(g, b, src):
    sg, sbx = src
    x0, y0, x1, y1 = b
    obj = sg[sbx[1]:sbx[3], sbx[0]:sbx[2]]
    out = g.copy()
    out[y0:y1, x0:x1] = cv2.resize(obj, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return out


def flip_to(src_g, src_b, src_sb, dst_sb):
    """Mirror a source object so its shadow points the same way as the destination's."""
    if src_sb == dst_sb:
        return src_g, src_b
    w = src_g.shape[1]
    x0, y0, x1, y1 = src_b
    return src_g[:, ::-1], (w - x1, y0, w - x0, y1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    # the frozen generators of the final sets (diffusion: v2 rank 16, step 6000 = p1d06k)
    ap.add_argument("--diffusion", default="all_s0_p100_v2r16:step6000", help="tag:ckpt")
    ap.add_argument("--gan", default="all_s0_p100:", help="tag:ckpt")
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    import lpips
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    # boxes are mostly upsampled to 64 px (bilinear); whole images are downsampled to RES_WHOLE (area)
    t = lambda a, s=64: torch.tensor(  # noqa: E731
        cv2.resize(a, (s, s), interpolation=cv2.INTER_LINEAR if s == 64 else cv2.INTER_AREA) / 127.5 - 1,
        dtype=torch.float32, device=dev)[None, None].repeat(1, 3, 1, 1)
    val = with_range(real_objects(args.domain, "val"))
    train = with_range(real_objects(args.domain, "train"))
    hl = tone.reference_p99([(g, b) for g, b, _, _, _ in train], ip.window)
    res = {}
    for m in args.methods.split(","):
        rng, np_rng = np.random.default_rng(0), np.random.default_rng(0)
        gen = None
        if m in ("gan", "diffusion"):
            from synth.generators import Inpainter
            tag, ckpt = getattr(args, m).split(":")
            gen = Inpainter(m, tag, ckpt, seed=0, device=dev)
        ssim, psnr, dist, whole = [], [], [], []
        for g, b, c, sb, r in val:
            x0, y0, x1, y1 = b
            if gen is not None:
                fake = g.copy()
                win = gen.inpaint(fake, b, args.domain, c, sb)
                a = alpha_map(g.shape, b, win, sb)
                speckle.restore(fake, a, win, np_rng)
                tone.highlight(fake, a, win, b, hl)
            else:
                pool = [o for o in train if o[2] == c]
                o = (pool[int(rng.integers(len(pool)))] if m == "copy-paste"
                     else min(pool, key=lambda o: abs(o[4] - r)))
                fake = paste(g, b, flip_to(o[0], o[1], o[3], sb))
            rr, ff = g[y0:y1, x0:x1], fake[y0:y1, x0:x1]
            ssim.append(structural_similarity(rr, ff, data_range=255, win_size=min(7, (min(rr.shape) // 2) * 2 + 1)))
            psnr.append(peak_signal_noise_ratio(rr, ff, data_range=255))
            with torch.no_grad():
                dist.append(float(lp(t(rr), t(ff))))
                # whole image (only this one object replaced); LPIPS at 512 px
                whole.append((structural_similarity(g, fake, data_range=255),
                              peak_signal_noise_ratio(g, fake, data_range=255),
                              float(lp(t(g, RES_WHOLE), t(fake, RES_WHOLE)))))
        w = np.mean(whole, 0)
        res[m] = {"n": len(ssim), "ssim": float(np.mean(ssim)), "psnr": float(np.mean(psnr)),
                  "lpips": float(np.mean(dist)),
                  "image_ssim": float(w[0]), "image_psnr": float(w[1]), "image_lpips": float(w[2])}
        print(m, res[m], flush=True)
        f = REPO / "results" / "realism" / f"{args.domain}__recon4.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({**old, **res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
