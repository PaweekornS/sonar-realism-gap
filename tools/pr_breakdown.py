"""Precision / recall change of each synthetic method against the baseline (100% real, YOLO11n, paired seeds).
Answers whether synthetic objects hurt by adding false positives (precision) or missing real objects (recall)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
METHODS = ["naive", "inpaint", "inpaint-gan", "inpaint-p1d06k-speckle-hl"]


def load(d, tag):
    out = {}
    for f in R.glob(f"{d}_r100_{tag}_augon_yolon_s*.json"):
        r = json.loads(f.read_text())
        out[r["seed"]] = r["test"]
    return out


for d in ["cylinder2", "aquascan", "mine"]:
    base = load(d, "none")
    print(f"\n{d}: baseline P {np.mean([v['precision'] for v in base.values()]):.3f}"
          f" R {np.mean([v['recall'] for v in base.values()]):.3f}  (n={len(base)})")
    for m in METHODS:
        for x in ["x1", "x0.25"]:
            run = load(d, m + x)
            s = sorted(set(run) & set(base))
            if len(s) < 3:
                continue
            row = f"  {m+x:34s}"
            for k in ["precision", "recall"]:
                a, b = np.array([run[i][k] for i in s]), np.array([base[i][k] for i in s])
                row += f" {k[0].upper()} {np.mean(a-b):+.3f} (p={ttest_rel(a, b).pvalue:.2f})"
            print(row)
