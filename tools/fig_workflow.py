"""Workflow figure for the paper: how one synthetic object is made by inpainting.

Panels: real background image -> random box on the seafloor -> masked window -> inpainted (raw) ->
synthesized (after speckle and highlight). The real background of a synthetic
image is found as the real image of the same size that matches it outside the inpainting window.

Reads a prepared domain folder (images/, synth/<raw>/s0_p100/, synth/<final>/s0_p100/) and writes
<out>/workflow.pdf and .png:
    python tools/fig_workflow.py --data /scratch/.../data/mine --out paper/figs --stem syn_00042
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from synth import inpaint as ip  # noqa: E402
from synth.geometry import analyze  # noqa: E402


def read_box(txt):
    _, x0, y0, x1, y1 = map(int, txt.read_text().split()[:5])
    return x0, y0, x1, y1


def background(images, syn, win):
    """The real image that equals the synthetic one outside the inpainting window."""
    wx, wy, side = win
    keep = np.ones(syn.shape, bool)
    keep[wy:wy + side, wx:wx + side] = False
    best, err = None, np.inf
    for f in sorted(images.glob("*.png")):
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if g is None or g.shape != syn.shape:
            continue
        e = np.abs(g[keep].astype(int) - syn[keep]).mean()
        if e < err:
            best, err = g, e
    return best, err


def mask_rect(box, win, starboard):
    """The inpainting mask as an (x0, y0, x1, y1) rectangle in image pixels."""
    wx, wy, side = win
    m = ip.mask_in_window(box, win, starboard)
    if not starboard:
        m = m[:, ::-1]
    ys, xs = np.nonzero(m)
    s = side / m.shape[0]
    return int(wx + xs.min() * s), int(wy + ys.min() * s), int(wx + (xs.max() + 1) * s), int(wy + (ys.max() + 1) * s)


def show(ax, img, title, rects=(), fill=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for x0, y0, x1, y1, col, ls in rects:
        ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec=col, lw=.9, ls=ls))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7, weight="bold", pad=3)


def arrow(fig, x0, x1, y=.5):
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=8, lw=.9, color="0.25"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default="paper/figs", type=Path)
    ap.add_argument("--raw", default="inpaint-p1d06k", help="synthetic set before post-processing")
    ap.add_argument("--final", default="inpaint-p1d06k-speckle-hl", help="the same set after post-processing")
    ap.add_argument("--stem", default="syn_00042")
    args = ap.parse_args()
    d = args.data
    raw_dir, fin_dir = d / "synth" / args.raw / "s0_p100", d / "synth" / args.final / "s0_p100"
    raw = cv2.imread(str(raw_dir / "images" / f"{args.stem}.png"), cv2.IMREAD_GRAYSCALE)
    fin = cv2.imread(str(fin_dir / "images" / f"{args.stem}.png"), cv2.IMREAD_GRAYSCALE)
    box = read_box(raw_dir / "generated" / f"{args.stem}.txt")
    h, w = raw.shape
    win = ip.window(box, w, h)
    real, err = background(d / "images", raw, win)
    print(f"background match: mean abs diff {err:.2f} outside the window")
    starboard = analyze(real).side((box[0] + box[2]) / 2) > 0
    wx, wy, side = win
    cut = lambda a: a[wy:wy + side, wx:wx + side]  # noqa: E731
    rel = lambda r: (r[0] - wx, r[1] - wy, r[2] - wx, r[3] - wy)  # noqa: E731
    mx = mask_rect(box, win, starboard)
    masked = cut(real).copy()
    m = rel(mx)
    masked[max(m[1], 0):m[3], max(m[0], 0):m[2]] = 0

    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    fig = plt.figure(figsize=(7.0, 1.6))
    top, ph = .22, .62
    pw = ph * 1.6 / 7.0  # square crops
    rw = pw * w / h
    gap = (.99 - .005 - rw - 4 * pw) / 4
    ax = fig.add_axes([.005, top, rw, ph])
    show(ax, real, "Real image", [(wx, wy, wx + side, wy + side, "yellow", "-")])
    x = x0 = .005 + rw + gap
    arrow(fig, x - gap + .004, x - .004)
    panels = [("Random box", cut(real), [(*rel(box), "red", "-")]),
              ("Masked", masked, []),
              ("Inpainted", cut(raw), [(*rel(box), "red", ":")]),
              ("Synthesized", cut(fin), [(*rel(box), "red", "-")])]
    for i, (title, img, rects) in enumerate(panels):
        ax = fig.add_axes([x, top, pw, ph])
        show(ax, img, title, rects)
        if i < len(panels) - 1:
            arrow(fig, x + pw + .004, x + pw + gap - .004)
        x += pw + gap
    labels = ["class, size from real\nobjects; on seafloor", "box + shadow side",
              "SD 1.5 + LoRA\n(or pix2pix GAN)", "judge filter,\nspeckle, highlight"]
    for i, t in enumerate(labels):
        fig.text(x0 + i * (pw + gap) + pw / 2, top - .03, t, ha="center", va="top", fontsize=6)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "workflow.pdf")
    fig.savefig(args.out / "workflow.png", dpi=200)


if __name__ == "__main__":
    main()
