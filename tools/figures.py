"""Paper figures and tables from results/*.json and results/realism/*.json only (no hand-typed numbers).

Fig. 1  gain_vs_objects.pdf   naive - baseline test mAP50 (mean, 95% CI over paired seeds) against real
                              objects per class in the training subset, one line per domain.
Fig. 2  realism_vs_utility.pdf  KID of the synthetic objects (x) against the test mAP50 change over baseline
                              at 100% real (y), one point per (domain, method).
Table 1 table_main.tex        test mAP50 at 100% real per method and domain, with paired t-test p.
Table 2 table_realism.tex     FID, KID, CMMD, SSIM, PSNR, LPIPS per method (mean of domains); per domain + PRDC in table_realism_domain.tex.

Usage: python tools/figures.py --results results --out paper/figs
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import t as student_t, ttest_rel  # noqa: E402

DOMAINS = ["cylinder2", "aquascan", "mine"]
LABEL = {"cylinder2": "Cylinder2", "aquascan": "AquaScan-1K", "mine": "Mine"}
COLOR = {"cylinder2": "#1f77b4", "aquascan": "#2ca02c", "mine": "#d62728"}
N_CLASSES = {"cylinder2": 2, "aquascan": 1, "mine": 2}
# method key in the results -> (paper name, realism set prefix). Copy-paste is the reference method.
METHODS = {"naivex1": ("Copy-paste", "naive"), "box-sea-mirror-rangex1": ("Physics-aware", "box-sea-mirror-range"),
           "inpaint-gan-speckle-hlx1": ("GAN", "inpaint-gan-speckle-hl"),
           "inpaint-p1d06k-speckle-hlx1": ("Diffusion", "inpaint-p1d06k-speckle-hl")}
MCOLOR = {"Real only": "#555555", "Copy-paste": "#2a9d8f", "Physics-aware": "#1f77b4", "GAN": "#e07b00",
          "Diffusion": "#7b3fa0"}
# phase-1 frozen generator vs. its raw output and the LoRA-rank ablation (realism only, mean of seeds 0 and 1)
ABLATION = [("Diffusion r16, raw", "inpaint-p1d06k"), ("+ speckle", "inpaint-p1d06k-speckle"),
            ("+ speckle + highlight", "inpaint-p1d06k-speckle-hl"), ("r64, + post", "inpaint-r64d06k-speckle-hl"),
            ("r128, + post", "inpaint-r128d06k-speckle-hl")]


def load(results):
    runs = [json.loads(p.read_text()) for p in Path(results).glob("*.json")]
    cells = defaultdict(dict)  # (domain, real, cfg) -> {seed: run}
    for r in runs:
        if r.get("model") != "yolon" or r.get("aug") != "on" or r.get("synth_only") or r.get("schedule", "mix") != "mix":
            continue
        cfg = r["synth_dir"] + (f"x{r['ratio']:g}" if r["synth"] != "none" else "")
        cells[(r["domain"], r["real"], cfg)][r["seed"]] = r
    return cells


def paired(cells, domain, real, cfg, split="test", metric="map50"):
    a, b = cells.get((domain, real, cfg), {}), cells.get((domain, real, "none"), {})
    seeds = sorted(set(a) & set(b))
    x = np.array([a[s][split][metric] for s in seeds])
    y = np.array([b[s][split][metric] for s in seeds])
    return x, y


def objects_per_class(domain, pct, splits="data/splits"):
    """Expected labelled objects per class in a pct% subset (subsets are stratified, so this is the full train
    count scaled; per-seed counts differ by a few objects)."""
    rep = json.loads((Path(splits) / domain / "report.json").read_text())
    total = sum(rep["splits"]["train"]["boxes"].values())
    return total * pct / 100 / N_CLASSES[domain]


def mean_ci(v):
    half = student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
    return v.mean(), half


def fig_gain(cells, out):
    """Raw test mAP50 of real only and real + copy-paste against real objects per class, one panel per domain."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=False)
    for ax, d in zip(axes, DOMAINS):
        for cfg, name in (("none", "Real only"), ("naivex1", "Copy-paste")):
            xs, ms, hs = [], [], []
            for real in (0.05, 0.1, 0.15, 0.25, 0.5, 1.0):
                a, b = paired(cells, d, real, "naivex1")
                if len(a) < 2:
                    continue
                m, h = mean_ci(b if cfg == "none" else a)
                xs.append(objects_per_class(d, real * 100)); ms.append(m); hs.append(h)
            ms, hs = np.array(ms), np.array(hs)
            ax.plot(xs, ms, "o-", color=MCOLOR[name], label="Real + copy-paste" if cfg != "none" else name,
                    ms=3, lw=1.2)
            ax.fill_between(xs, ms - hs, ms + hs, color=MCOLOR[name], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([10, 30, 100, 300])
        ax.set_title(LABEL[d], fontsize=8)
        ax.set_xlabel("real objects per class", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("test mAP50", fontsize=7)
    axes[0].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "gain_vs_objects.pdf")
    fig.savefig(out / "gain_vs_objects.png", dpi=200)


def fig_realism(cells, realism, out):
    """Per domain: KID of each method's objects (x) against raw test mAP50 at 100% real (y, mean and 95% CI);
    the dashed line is real only. Points are labelled directly."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    short = {"Copy-paste": "CP", "Physics-aware": "Phys", "GAN": "GAN", "Diffusion": "Diff"}
    for ax, d in zip(axes, DOMAINS):
        base = np.array([r["test"]["map50"] for r in cells.get((d, 1.0, "none"), {}).values()])
        if len(base):
            ax.axhline(base.mean(), color=MCOLOR["Real only"], ls="--", lw=0.9)
            ax.text(0.02, base.mean(), "real only", transform=ax.get_yaxis_transform(), fontsize=6,
                    va="bottom", ha="left", color=MCOLOR["Real only"])
        for cfg, (name, prefix) in METHODS.items():
            rf = Path(realism) / f"{d}__{prefix}__s0_p100.json"
            v = np.array([r["test"]["map50"] for r in cells.get((d, 1.0, cfg), {}).values()])
            if not rf.exists() or len(v) < 2:
                continue
            k = json.loads(rf.read_text())["kid"]
            m, h = mean_ci(v)
            ax.errorbar(k, m, yerr=h, fmt="o", color=MCOLOR[name], ms=4, lw=1, capsize=2)
            ax.annotate(short[name], (k, m), xytext=(4, 3), textcoords="offset points", fontsize=6,
                        color=MCOLOR[name])
        ax.set_title(LABEL[d], fontsize=8)
        ax.set_xlabel(r"KID $\leftarrow$ more realistic", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("test mAP50 (100% real)", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "realism_vs_utility.pdf")
    fig.savefig(out / "realism_vs_utility.png", dpi=200)


def table_main(cells, out):
    rows = []
    cfgs = [("none", "Real only (baseline)")] + [(k, v[0]) for k, v in METHODS.items()]
    cfgs += [(k[:-2] + "x0.25", v[0] + r" $\times$0.25") for k, v in METHODS.items()]
    for cfg, name in cfgs:
        cols = []
        for d in DOMAINS:
            runs = cells.get((d, 1.0, cfg), {})
            v = np.array([r["test"]["map50"] for r in runs.values()])
            if not len(v):
                cols.append("--")
                continue
            s = f"{v.mean():.3f}$\\pm${v.std(ddof=1):.3f}".replace("0.", ".")
            if cfg != "none":
                a, b = paired(cells, d, 1.0, cfg)
                if len(a) > 1 and ttest_rel(a, b).pvalue < 0.05:
                    s += "$^*$"
            cols.append(s)
        if all(c == "--" for c in cols):
            continue
        rows.append(f"{name} & " + " & ".join(cols) + r" \\")
    head = r"\begin{tabular}{lccc}" "\n" r"\toprule" "\n" r"Method & Cylinder2 & AquaScan-1K & Mine \\" "\n" r"\midrule"
    (out / "table_main.tex").write_text(head + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


RECON = {"Copy-paste": "copy-paste", "Physics-aware": "physics-aware", "GAN": "gan", "Diffusion": "diffusion"}
DIST = [("fid", ".1f"), ("kid", ".3f"), ("cmmd", ".3f"), ("precision", ".2f"), ("recall", ".2f"),
        ("density", ".2f"), ("coverage", ".2f")]


def realism_rows(realism, domains):
    """[(set, distribution metrics, reconstruction (SSIM, PSNR, LPIPS) or None)], each the mean over `domains`."""
    rows = []
    for name, prefix in [("Real train", "real-train")] + [(v[0], f"{v[1]}__s0_p100") for v in METHODS.values()]:
        dist, rec = [], []
        for d in domains:
            f = Path(realism) / f"{d}__{prefix}.json"
            if f.exists():
                r = json.loads(f.read_text())
                dist.append([r[k] for k, _ in DIST])
            g = Path(realism) / f"{d}__recon4.json"
            r = json.loads(g.read_text()).get(RECON.get(name, "")) if g.exists() else None
            if r:
                rec.append([r["ssim"], r["psnr"], r["lpips"]])
        if len(dist) == len(domains):
            rows.append((name, np.mean(dist, 0), np.mean(rec, 0) if len(rec) == len(domains) else None))
    return rows


MAIN = 3  # FID, KID, CMMD; precision/recall/density/coverage are for inspection and the appendix only


def fmt_realism(name, dist, rec, prdc=False):
    cells = [format(v, f) for v, (_, f) in list(zip(dist, DIST))[:None if prdc else MAIN]]
    cells += ["--"] * 3 if rec is None else [f"{rec[0]:.3f}", f"{rec[1]:.1f}", f"{rec[2]:.3f}"]
    return f"{name} & " + " & ".join(cells) + r" \\"


def realism_head(prdc):
    cols = [r"FID$\downarrow$", r"KID$\downarrow$", r"CMMD$\downarrow$"]
    cols += [r"P$\uparrow$", r"R$\uparrow$", r"D$\uparrow$", r"C$\uparrow$"] if prdc else []
    cols += [r"SSIM$\uparrow$", r"PSNR$\uparrow$", r"LPIPS$\downarrow$"]
    return (r"\begin{tabular}{l" + "c" * len(cols) + "}\n" + r"\toprule" + "\n" + "Set & " + " & ".join(cols)
            + r" \\" + "\n" + r"\midrule"), len(cols) + 1


def table_realism(realism, out):
    """Main table: FID, KID, CMMD and reconstruction, each the mean over the three domains.
    Appendix table (table_realism_domain.tex): per domain, with precision/recall/density/coverage."""
    tail = "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
    head, _ = realism_head(False)
    rows = [fmt_realism(*r) for r in realism_rows(realism, DOMAINS)]
    (out / "table_realism.tex").write_text(head + "\n" + "\n".join(rows) + tail)
    head, n = realism_head(True)
    rows = []
    for d in DOMAINS:
        rows.append(r"\multicolumn{" + str(n) + r"}{l}{\emph{" + LABEL[d] + r"}} \\")
        rows += [fmt_realism(*r, prdc=True) for r in realism_rows(realism, [d])]
    (out / "table_realism_domain.tex").write_text(head + "\n" + "\n".join(rows) + tail)
    table_realism_image(realism, out, head=realism_head(False)[0], tail=tail)


def realism_image_rows(realism, domains):
    """Whole-image counterpart of realism_rows: FID/KID/CMMD of full images (tools/realism_image.py) and
    reconstruction on the full image (image_* keys of <domain>__recon4.json), mean over `domains`."""
    rows = []
    for name, prefix in [("Real train", "real-train")] + [(v[0], v[1]) for v in METHODS.values()]:
        dist, rec = [], []
        for d in domains:
            f = Path(realism) / f"{d}__image__{prefix}.json"
            if f.exists():
                r = json.loads(f.read_text())
                dist.append([r["fid"], r["kid"], r["cmmd"]])
            g = Path(realism) / f"{d}__recon4.json"
            r = json.loads(g.read_text()).get(RECON.get(name, "")) if g.exists() else None
            if r and "image_ssim" in r:
                rec.append([r["image_ssim"], r["image_psnr"], r["image_lpips"]])
        if len(dist) == len(domains):
            rows.append((name, np.mean(dist, 0), np.mean(rec, 0) if len(rec) == len(domains) else None))
    return rows


def table_realism_image(realism, out, head, tail):
    rows = []
    for name, dist, rec in realism_image_rows(realism, DOMAINS):
        cells = [f"{dist[0]:.1f}", f"{dist[1]:.3f}", f"{dist[2]:.3f}"]
        cells += ["--"] * 3 if rec is None else [f"{rec[0]:.4f}", f"{rec[1]:.1f}", f"{rec[2]:.4f}"]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    if rows:
        (out / "table_realism_image.tex").write_text(head + "\n" + "\n".join(rows) + tail)


def table_ablation(realism, out):
    """KID (mean of seeds 0, 1) for the post-processing steps and LoRA rank of the frozen generator.
    C2ST and PRDC are inspection metrics only and are not reported here."""
    rows = []
    for name, prefix in ABLATION:
        cols = []
        for d in DOMAINS:
            rs = [json.loads(f.read_text()) for f in Path(realism).glob(f"{d}__{prefix}__s[01]_p100.json")]
            cols.append(f"{np.mean([r['kid'] for r in rs]):.3f}" if rs else "--")
        rows.append(f"{name} & " + " & ".join(cols) + r" \\")
    head = (r"\begin{tabular}{lccc}" "\n" r"\toprule" "\n"
            r"Variant (KID$\downarrow$) & Cylinder2 & AquaScan-1K & Mine \\" "\n" r"\midrule")
    (out / "table_ablation.tex").write_text(head + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def write_table(out, name, spec, header, rows):
    body = [r"\begin{tabular}{" + spec + "}", r"\toprule", header + r" \\", r"\midrule", *rows, r"\bottomrule",
            r"\end{tabular}"]
    (out / name).write_text("\n".join(body) + "\n")


def table_data(splits, out):
    """Images (empty images) and objects per split, from data/splits/<domain>/report.json."""
    rows = []
    for d in DOMAINS:
        sp = json.loads((Path(splits) / d / "report.json").read_text())["splits"]
        cells = []
        for s in ("train", "val", "test"):
            n, e, b = sp[s]["images"], sp[s]["empty"], sum(sp[s]["boxes"].values())
            cells.append(f"{n} ({e}) / {b}" if e else f"{n} / {b}")
        rows.append(f"{LABEL[d]} & {N_CLASSES[d]} & " + " & ".join(cells) + r" \\")
    write_table(out, "table_data.tex", "lcccc", r"Dataset & Cls. & Train & Val & Test", rows)


FORWARD = [("none", "Real + aug."), ("naivex1", "Copy-paste"), ("box-seax1", "+ seafloor placement"),
           ("box-sea-mirrorx1", "+ shadow away from nadir"), ("box-sea-mirror-rangex1", "+ range-consistent"),
           ("box-sea-mirror-range-blendx1", "+ blending"), ("oursx1", "Signature cut + physics")]


def table_forward(cells, out, real=0.25):
    """Forward selection of physics steps at 25% real: test mAP50 change over the baseline."""
    rows = []
    for cfg, name in FORWARD:
        cols = []
        for d in DOMAINS:
            if cfg == "none":
                v = np.array([r["test"]["map50"] for r in cells.get((d, real, "none"), {}).values()])
                cols.append(f"{v.mean():.3f}" if len(v) else "--")
                continue
            a, b = paired(cells, d, real, cfg)
            if len(a) < 2:
                cols.append("--")
                continue
            p = ttest_rel(a, b).pvalue
            diff = (a - b).mean()
            cols.append(f"{'+' if diff >= 0 else '$-$'}{abs(diff):.3f}{'$^*$' if p < 0.05 else ''}")
        rows.append(f"{name} & " + " & ".join(cols) + r" \\")
    write_table(out, "table_forward.tex", "lccc", r"Method & Cylinder2 & AquaScan-1K & Mine", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = load(args.results)
    fig_gain(cells, out)
    fig_realism(cells, Path(args.results) / "realism", out)
    table_main(cells, out)
    table_realism(Path(args.results) / "realism", out)
    table_ablation(Path(args.results) / "realism", out)
    table_data(args.splits, out)
    table_forward(cells, out)
    print("written to", out)


if __name__ == "__main__":
    main()
