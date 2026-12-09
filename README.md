# Realistic but Not Useful?

**Synthetic side-scan sonar objects for small-object detection.**

Generative models can now draw side-scan sonar (SSS) objects that metrics rate close to real ones.
This repository asks whether that realism helps a detector. In a controlled study on three public
full-swath SSS datasets, it does not: the most realistic synthetic objects (GAN and diffusion
inpainting) score best on FID/KID, yet every synthetic method, realistic or not, leaves mAP50 at or
below training on real data alone.

![Pipeline: real SSS images feed four synthetic-object methods; generator output is filtered and
post-processed; every synthetic set is scored for realism and for detection utility.](docs/assets/pipeline.svg)

## Findings

| Mean of 3 datasets | FID ↓ | KID ↓ | mAP50 ↑ | Δ vs real only |
| --- | ---: | ---: | ---: | ---: |
| Real only (no synthetic data) | – | – | **.610** | – |
| Copy-paste | 143.0 | .046 | .568 | −.042 |
| Physics-aware copy-paste | 111.9 | .021 | .553 | −.058 |
| GAN | **90.1** | **.008** | .544 | −.066 |
| Diffusion | 93.2 | .009 | .500 | −.111 |

Bold marks the best value in each column. The most realistic objects (GAN, Diffusion) give the
lowest mAP50, and no synthetic method beats real data alone.

FID and KID compare synthetic object crops (area of interest) with real val objects. mAP50 is test
mAP50 of YOLO11n at 100% real data with synthetic images added 1:1, mean of 5 paired seeds, then
averaged over the 3 datasets. Full tables, per-dataset numbers and paired t-tests are produced by
`tools/figures.py`.

## Datasets

All three are full-swath SSS. Each is trained and reported separately.

| Dataset | Classes | Images | Split |
| --- | --- | --- | --- |
| Cylinder2 (Roboflow, CC BY 4.0) | cylinder, manta | 478 | official, near-duplicates removed from train |
| Mine detection ([figshare 24574879](https://figshare.com/articles/dataset/_i_Side-scan_sonar_imaging_for_Mine_detection_i_/24574879)) | MILCO, NOMBO | 754 after removing downscaled copies | fixed-seed stratified, pHash dedup |
| AquaScan-1K (Zenodo 18771165, MIT) | human | 1032 | fixed-seed stratified, pHash dedup |

Images are single-channel intensity, because sonar colour is only a display palette. Split files and
nested low-data subsets (10% ⊂ 25% ⊂ 50% ⊂ 100%, 5 seeds) are in [data/splits/](data/splits/).

## Synthetic methods

- **Copy-paste** (`naive`): a real labelled box pasted at a random position. The reference.
- **Physics-aware copy-paste** (`box-sea-mirror-range`): seafloor-only placement, shadow away from
  nadir, pasted near its source ground range.
- **GAN**: pix2pix box inpainting, conditioned on dataset and class.
- **Diffusion**: Stable Diffusion 1.5 inpainting with a LoRA, conditioned the same way.

Both generators share the same post-processing (speckle and highlight restoration) and were frozen
before any detection run. Outputs without it are ablations.

## Pipeline

```text
scripts/prepare_data.py        raw datasets -> grayscale PNG, YOLO labels, split files
scripts/make_synth.py          copy-paste sets for one (dataset, seed, real %, method)
scripts/train_gan_inpaint.py   train the GAN inpainter
scripts/train_inpaint.py       train the diffusion LoRA
scripts/gen_inpaint.py         generative sets
scripts/realism.py             FID, KID, CMMD on object crops
scripts/train.py               one detector run -> results/<run_id>.json
scripts/summarize.py           mean ± std per config, paired t-tests by seed
tools/                         reconstruction metrics, whole-image metrics, figures and tables
```

Detector: YOLO11n, Ultralytics, COCO-pretrained, `imgsz=1024`. The primary
metric is mAP50; mAP50-95 is reported alongside.

## Running on Slurm

```bash
# CPU: data prep or copy-paste sets, one command per line
sbatch --dependency=singleton scripts/slurm/cpu.sh commands.txt
# GPU: training lines, 3 per GPU, at most 4 GPUs at once
bash scripts/slurm/submit.sh jobs.txt 3
bash scripts/slurm/gpu_hours.sh
```

Example training line:

```bash
python scripts/train.py --domain mine --real 1.0 --synth naive --ratio 1 --aug on --model yolon --seed 0
```

Every run is reproducible from (dataset, real fraction, synthetic method, ratio, model, seed).
