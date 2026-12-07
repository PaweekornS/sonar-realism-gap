"""High-recall operating points: does lowering the confidence threshold change the ranking of methods?

mAP averages over all thresholds; search tasks (e.g. drowned persons) run at high recall. For each run's
best.pt this evaluates test at conf 0.001 and reads Ultralytics' PR curve: maximum recall reached, and the
precision at recall 0.5 / 0.8 / 0.9 (precision envelope, mean over classes; 0 if that recall is never
reached). Writes results/analysis/<domain>__oppoint.json; mean and paired comparisons are done locally.
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/scratch/lt200304-dipmt/paweekorn/runs")
CFGS = ["none", "box-sea-mirror-rangex1", "inpaint-gan-speckle-hlx1", "inpaint-p1d06k-speckle-hlx1"]
LEVELS = (0.5, 0.8, 0.9)


def evaluate(run_dir):
    from ultralytics import YOLO
    m = YOLO(str(run_dir / "train" / "weights" / "best.pt"))
    box = m.val(data=str(run_dir / "data_train.yaml"), split="test", imgsz=1024, batch=16, conf=0.001,
                project=str(run_dir), name="oppoint", exist_ok=True, plots=False, verbose=False).box
    px, py = box.curves_results[0][0], box.curves_results[0][1]  # recall grid, precision per class
    out = {"map50": float(box.map50), "max_recall": float(box.r_curve.max(1).mean())}
    for lv in LEVELS:
        i = np.searchsorted(px, lv)
        out[f"p@r{lv}"] = float(py[:, i].mean())
    out["pr_recall"] = px[::10].tolist()
    out["pr_precision"] = py.mean(0)[::10].tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    res = {}
    for cfg in CFGS:
        for s in map(int, args.seeds.split(",")):
            rd = RUNS / f"{args.domain}_r100_{cfg}_augon_yolon_s{s}"
            if (rd / "train" / "weights" / "best.pt").exists():
                res[f"{cfg}/s{s}"] = r = evaluate(rd)
                print(cfg, s, {k: round(v, 3) for k, v in r.items() if not k.startswith("pr_")}, flush=True)
    d = REPO / "results" / "analysis"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{args.domain}__oppoint.json").write_text(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
