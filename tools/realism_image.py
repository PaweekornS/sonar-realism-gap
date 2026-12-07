"""Whole-image realism: FID, KID, CMMD between full real val images and full synthetic images.

The object-level metrics (scripts/realism.py) compare crops around each object (the area of interest).
Here every image is used whole, as most synthetic-data papers do; objects then cover <1% of the pixels,
so these numbers mostly measure the backgrounds. Real train images give the floor. Synthetic sets are
seed 0, 100% real; only images with at least one added object are used.
Writes results/realism/<domain>__image__<set>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import realism as rl  # noqa: E402

SETS = ["naive", "box-sea-mirror-range", "inpaint-gan-speckle-hl", "inpaint-p1d06k-speckle-hl"]
RES = 512  # images are resized before the feature extractors (Inception 299, CLIP 336 resize again)


def load(paths):
    return np.stack([cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (RES, RES), interpolation=cv2.INTER_AREA)
                     for p in paths]).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    feat = rl.Features(dev)
    split = lambda s: [rl.DATA / args.domain / "images" / f  # noqa: E731
                       for f in (REPO / "data" / "splits" / args.domain / f"{s}.txt").read_text().split()]
    ref = feat(load(split("val")))
    sets = {"real-train": split("train")}
    for s in SETS:
        d = rl.DATA / args.domain / "synth" / s / "s0_p100"
        sets[s] = [d / "images" / n for n, b in rl.generated_boxes(d, args.domain).items() if b]
    for name, paths in sets.items():
        inc, clip = feat(load(paths))
        k, ks = rl.kid(ref[0], inc)
        r = {"domain": args.domain, "set": name, "n_images": len(paths), "n_ref": len(ref[0]),
             "fid": rl.fid(ref[0], inc), "kid": k, "kid_std": ks, "cmmd": rl.cmmd(ref[1], clip)}
        (REPO / "results" / "realism" / f"{args.domain}__image__{name}.json").write_text(json.dumps(r, indent=2) + "\n")
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
