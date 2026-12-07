"""Smoke test of a diffusion inpainting LoRA: redraw a few real val objects, time it, and save a strip
(original window | generated window) per object to <ARTIFACTS>/inpaint_lora/<tag>/smoke/.

Example: python tools/smoke_inpaint.py --tag all_s0_p100_smoke_sdxl --domain mine --n 3
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from realism import real_objects  # noqa: E402
from synth.generators import Inpainter  # noqa: E402
from synth.paths import ARTIFACTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--domain", default="mine")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    t0 = time.time()
    gen = Inpainter("diffusion", args.tag, args.ckpt, seed=0)
    print(f"base {gen.base}, res {gen.res}, steps {gen.steps}, guidance {gen.guidance}, "
          f"load {time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    out = ARTIFACTS / "inpaint_lora" / args.tag / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    times = []
    for i, (g, b, c, sb) in enumerate(real_objects(args.domain, "val")[:args.n]):
        fake = g.copy()
        torch.cuda.synchronize()
        t = time.time()
        wx, wy, side = gen.inpaint(fake, b, args.domain, c, sb)
        torch.cuda.synchronize()
        times.append(time.time() - t)
        strip = np.hstack([g[wy:wy + side, wx:wx + side], fake[wy:wy + side, wx:wx + side]])
        cv2.imwrite(str(out / f"{args.domain}_{i}.png"), cv2.resize(strip, (512, 256), interpolation=cv2.INTER_AREA))
    print(f"inpaint {np.mean(times[1:] or times):.2f} s/object, peak GPU "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB -> {out}", flush=True)


if __name__ == "__main__":
    main()
