"""Why realistic synthetic objects do not help the detector: two measurements per synthetic set.

1. Detector-space realism. KID and PRDC between real val objects and each set, computed on features of a
   YOLO11n trained on real data only (RoI-pooled neck maps P3 and P4 at the object box), next to the same
   metrics on Inception features of the object crop. If a set is close in Inception space but far in
   detector space, the usual realism metrics measure the wrong thing for detection.
2. Novelty. For each object, the distance to its nearest real train object, divided by the median of the
   same distance for real val objects (which are new objects from the same distribution). A ratio well
   below 1 means the set mostly copies train objects and adds little new information; Inception space and
   raw 64x64 pixels.
3. Difficulty. The real-only detector's best confidence on each object (IoU >= 0.5 with its box, 0 if missed)
   and its recall at conf 0.25, for real val objects (unseen real) and each set. Higher than real val means
   the set is easier than real objects. Also in-box contrast (p99 - p1) / median and Laplacian variance, the
   direct test of "generated objects are sharper".

Writes results/analysis/<domain>__error.json.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import roi_align

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import realism as rl  # noqa: E402

RUNS = Path("/scratch/lt200304-dipmt/paweekorn/runs")
LAYERS = (16, 19)  # yolo11n neck outputs at stride 8 and 16 (inputs of the Detect head)
SIZE = 1024


class DetectorFeatures:
    def __init__(self, weights, device):
        from ultralytics import YOLO
        self.net = YOLO(str(weights)).model.eval().to(device)
        self.device = device
        self.maps = {}
        for i in LAYERS:
            self.net.model[i].register_forward_hook(lambda m, a, o, i=i: self.maps.__setitem__(i, o))

    @torch.no_grad()
    def __call__(self, objects):
        """objects: (gray, box, cls, starboard); grouped by image so each image is run once."""
        feats = [None] * len(objects)
        by_img = {}
        for k, (g, b, _, _) in enumerate(objects):
            by_img.setdefault(id(g), (g, []))[1].append((k, b))
        for g, items in by_img.values():
            h, w = g.shape
            s = SIZE / max(h, w)
            nh, nw = round(h * s), round(w * s)
            canvas = np.full((SIZE, SIZE), 114, np.uint8)
            canvas[:nh, :nw] = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x = torch.tensor(canvas, device=self.device, dtype=torch.float32)[None, None].repeat(1, 3, 1, 1) / 255
            self.net(x)
            boxes = torch.tensor([[0, *(np.array(b) * s)] for _, b in items], device=self.device, dtype=torch.float32)
            v = []
            for i in LAYERS:
                fm = self.maps[i]
                r = roi_align(fm.float(), boxes, output_size=2, spatial_scale=fm.shape[-1] / SIZE, aligned=True)
                v.append(r.flatten(1))
            v = torch.cat(v, 1).cpu().numpy()
            for (k, _), f in zip(items, v):
                feats[k] = f
        return np.stack(feats).astype(np.float64)


@torch.no_grad()
def difficulty(weights, objects):
    """Per object: best confidence of a matching detection (IoU >= .5, any class), in-box contrast, sharpness."""
    from ultralytics import YOLO
    from torchvision.ops import box_iou
    model = YOLO(str(weights))
    by_img = {}
    for k, (g, b, _, _) in enumerate(objects):
        by_img.setdefault(id(g), (g, []))[1].append((k, b))
    conf, contrast, sharp = np.zeros(len(objects)), np.zeros(len(objects)), np.zeros(len(objects))
    for g, items in by_img.values():
        res = model.predict(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), imgsz=SIZE, conf=0.001, verbose=False)[0].boxes
        gt = torch.tensor([b for _, b in items], dtype=torch.float32)
        if len(res):
            iou = box_iou(gt, res.xyxy.cpu().float())
            c = torch.where(iou >= 0.5, res.conf.cpu()[None, :], torch.zeros(1)).max(1).values.numpy()
        else:
            c = np.zeros(len(items))
        lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F)
        for (k, (x0, y0, x1, y1)), ck in zip(items, c):
            roi = g[y0:y1, x0:x1].astype(np.float32)
            conf[k] = ck
            contrast[k] = (np.percentile(roi, 99) - np.percentile(roi, 1)) / max(np.median(roi), 1.0)
            sharp[k] = lap[y0:y1, x0:x1].var()
    return {"conf_mean": float(conf.mean()), "conf_median": float(np.median(conf)),
            "recall@.25": float((conf >= 0.25).mean()), "contrast": float(np.median(contrast)),
            "sharpness": float(np.median(sharp))}


def nn_dist(a, ref):
    """Euclidean distance of every row of a to its nearest row of ref."""
    a, ref = torch.tensor(a), torch.tensor(ref)
    return torch.cdist(a, ref).min(1).values.numpy()


def subsample(objs, n, seed=0):
    if len(objs) <= n:
        return objs
    idx = np.random.default_rng(seed).choice(len(objs), n, replace=False)
    return [objs[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", action="append", required=True, help="synth set, e.g. naive/s0_p100")
    ap.add_argument("--detector", default="", help="best.pt of a real-only run (default: baseline seed 0)")
    ap.add_argument("--max", type=int, default=2000, help="objects per set")
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weights = args.detector or RUNS / f"{args.domain}_r100_none_augon_yolon_s0" / "train" / "weights" / "best.pt"
    det = DetectorFeatures(weights, dev)
    inc = rl.Features(dev)

    def embed(objs):
        p = rl.patches(objs)
        i, _ = inc(p)
        return {"det": det(objs), "inc": i, "pix": p.reshape(len(p), -1).astype(np.float64),
                "hard": difficulty(weights, objs)}

    train = embed(subsample(rl.real_objects(args.domain, "train"), args.max))
    val = embed(rl.real_objects(args.domain, "val"))
    out = {"n_val": len(val["det"]), "real-val": {"difficulty": val["hard"]}}
    print("real-val", json.dumps(val["hard"]), flush=True)
    # floor: real train against real val
    sets = {"real-train": train}
    for s in args.set:
        sets[s] = embed(subsample(rl.synth_objects(rl.DATA / args.domain / "synth" / s, args.domain), args.max))
    mu, sd = train["det"].mean(0), train["det"].std(0) + 1e-6  # detector maps are unnormalised; z-score on train
    for e in [val, *sets.values()]:
        if not e.get("_z"):
            e["det"], e["_z"] = (e["det"] - mu) / sd, True
    base = {k: np.median(nn_dist(val[k], train[k])) for k in ("inc", "pix", "det")}
    for name, e in sets.items():
        r = {"n": len(e["det"]), "difficulty": e["hard"]}
        for k in ("inc", "det"):
            r[f"kid_{k}"] = rl.kid(val[k], e[k])[0]
            for m, v in rl.prdc(val[k], e[k]).items():
                r[f"{m}_{k}"] = v
        if name != "real-train":
            for k in ("inc", "pix", "det"):
                rel = nn_dist(e[k], train[k]) / base[k]
                r[f"novelty_{k}"] = float(np.median(rel))
                r[f"copies_{k}"] = float((rel < 0.5).mean())  # far closer to a train object than new real objects are
        out[name] = r
        print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    d = REPO / "results" / "analysis"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{args.domain}__error.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
