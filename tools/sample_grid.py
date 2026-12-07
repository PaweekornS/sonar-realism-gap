"""Random (not cherry-picked) real vs. synthetic object crops, per class, for the paper and slides.

Rows: classes of all domains. Column groups: real val objects, then each synthetic set (seed 0, 100% real).
Each crop is CONTEXT x the box side around the box, in the canonical orientation (shadow pointing right).
Writes results/figs/samples_k<k>.png and .pdf (all classes) and samples_<domain>_k<k>.png (one domain).
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import realism as rl  # noqa: E402

NAMES = {"cylinder2": ["cylinder", "manta"], "aquascan": ["human"], "mine": ["MILCO", "NOMBO"]}
LABEL = {"cylinder2": "Cylinder2", "aquascan": "AquaScan", "mine": "Mine"}
SETS = [("Real", None), ("Copy-paste", "naive"), ("Physics-aware", "box-sea-mirror-range"),
        ("GAN", "inpaint-gan-speckle-hl"), ("Diffusion", "inpaint-p1d06k-speckle-hl")]
CONTEXT, PX = 3.0, 128


def crop(g, b, starboard):
    x0, y0, x1, y1 = b
    side = int(max(24, CONTEXT * max(x1 - x0, y1 - y0)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    p = cv2.copyMakeBorder(g, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
    c = p[cy - side // 2 + side: cy - side // 2 + 2 * side, cx - side // 2 + side: cx - side // 2 + 2 * side]
    c = cv2.resize(c, (PX, PX), interpolation=cv2.INTER_AREA)
    return c if starboard else c[:, ::-1]


def samples(domain, k, seed):
    """{(class, set name): [k crops]}"""
    out = {}
    pools = {"Real": rl.real_objects(domain, "val")}
    for name, s in SETS[1:]:
        pools[name] = rl.synth_objects(rl.DATA / domain / "synth" / s / "s0_p100", domain)
    for ci, cname in enumerate(NAMES[domain]):
        for name, _ in SETS:
            objs = [o for o in pools[name] if o[2] == ci]
            pick = random.Random(seed).sample(objs, min(k, len(objs)))
            out[(cname, name)] = [crop(g, b, sb) for g, b, _, sb in pick]
    return out


def draw(rows, k, path):
    """rows: [(row label, {set name: crops})]"""
    gap = 0.35
    fig_w = len(SETS) * (k + gap)
    fig, ax = plt.subplots(figsize=(fig_w * 0.55, len(rows) * 0.62 + 0.35))
    ax.set_xlim(0, fig_w); ax.set_ylim(len(rows), -0.45); ax.axis("off")
    for gi, (name, _) in enumerate(SETS):
        x0 = gi * (k + gap)
        ax.text(x0 + k / 2, -0.12, name, ha="center", va="bottom", fontsize=8, weight="bold")
        for ri, (_, crops) in enumerate(rows):
            for j, c in enumerate(crops.get(name, [])):
                ax.imshow(c, cmap="gray", vmin=0, vmax=255, extent=(x0 + j, x0 + j + 0.96, ri + 0.96, ri),
                          interpolation="nearest")
    for ri, (label, _) in enumerate(rows):
        ax.text(-0.15, ri + 0.48, label, ha="right", va="center", fontsize=7)
    fig.savefig(path.with_suffix(".png"), dpi=250, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def draw_class(s, cname, k, path):
    """Slide layout, one class: rows = sets (real first), k crops each; REAL / SYNTHETIC tags on the left."""
    fig, ax = plt.subplots(figsize=(k * 0.95 + 2.4, len(SETS) * 0.95 + 0.2))
    ax.set_xlim(-2.4, k); ax.set_ylim(len(SETS) + 0.05, -0.05); ax.axis("off")
    for ri, (name, _) in enumerate(SETS):
        for j, im in enumerate(s[(cname, name)][:k]):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255, extent=(j, j + 0.96, ri + 0.96, ri), interpolation="nearest")
        ax.text(-0.12, ri + 0.48, name, ha="right", va="center", fontsize=10)
    ax.text(-2.3, 0.48, "REAL", ha="left", va="center", fontsize=10, weight="bold", color="#0E7C7B")
    ax.plot([-2.35, -2.35], [1.04, len(SETS) - 0.04], color="#C8661E", lw=2)
    ax.text(-2.3, (len(SETS) + 1) / 2, "SYNTHETIC", ha="left", va="center", fontsize=10, weight="bold",
            color="#C8661E")
    ax.axhline(0.98, xmin=0, xmax=1, color="#14213D", lw=1)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def overview(domain, cname, ci, seed, path):
    """One random real val image that contains the class, every box drawn (this class bold)."""
    import random as _r
    from realism import read_boxes
    files = (REPO / "data" / "splits" / domain / "val.txt").read_text().split()
    _r.Random(seed).shuffle(files)
    for f in files:
        g = cv2.imread(str(rl.DATA / domain / "images" / f), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        boxes = read_boxes(rl.DATA / domain / "labels" / f"{Path(f).stem}.txt", w, h)
        if any(c == ci for c, *_ in boxes):
            break
    im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    t = max(2, w // 300)
    for c, x0, y0, x1, y1 in boxes:
        col = (30, 102, 200) if c == ci else (123, 124, 14)
        cv2.rectangle(im, (x0 - 3 * t, y0 - 3 * t), (x1 + 3 * t, y1 + 3 * t), col, t)
    cv2.imwrite(str(path.with_suffix(".png")), im)
    # zoomed view of the first object of this class: 3x its box side, around the drawn box
    c, x0, y0, x1, y1 = next(b for b in boxes if b[0] == ci)
    side = int(3 * max(x1 - x0, y1 - y0) + 18 * t)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sx, sy = max(0, min(w - side, cx - side // 2)), max(0, min(h - side, cy - side // 2))
    z = cv2.resize(im[sy:sy + side, sx:sx + side], (512, 512), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path.parent / f"{path.name}_crop.png"), z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3, help="crops per set in the all-domain figure")
    ap.add_argument("--k-domain", type=int, default=6, help="crops per set in the per-domain figures")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    out = REPO / "results" / "figs"
    out.mkdir(parents=True, exist_ok=True)
    big = max(args.k, args.k_domain)
    allrows = []
    for d in NAMES:
        s = samples(d, big, args.seed)
        rows = [(f"{LABEL[d]}\n{c}", {n: s[(c, n)] for n, _ in SETS}) for c in NAMES[d]]
        for ci, c in enumerate(NAMES[d]):
            draw_class(s, c, args.k_domain, out / f"samples_{d}_{c}_k{args.k_domain}")
            overview(d, c, ci, args.seed, out / f"overview_{d}_{c}")
        allrows += [(lab, {n: v[:args.k] for n, v in cr.items()}) for lab, cr in rows]
    draw(allrows, args.k, out / f"samples_k{args.k}")


if __name__ == "__main__":
    main()
