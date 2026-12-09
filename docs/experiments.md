# Experiment log

What was asked, the setting, the result, and what was decided. Newest last. Defaults unless stated:
YOLO11n, imgsz 1024, 3,200 steps, standard augmentation, synthetic ratio 1, test mAP50 as the mean over
seeds with a paired t-test against real only (`none/augon`). Raw results: `results/*.json`
(`scripts/summarize.py`); paper tables and figures: `tools/figures.py`.

## Current state (2026-12-10)

**Final methods** (100% real, 5 seeds, 3 datasets):

| Method | Set | Detection (mAP50 Cyl / Aqua / Mine) | Realism, mean of 3 (FID / KID) |
| --- | --- | --- | --- |
| Real only | `none` | .551 / .782 / .498 | — |
| Copy-paste | `naive` | .549 / .744\* / .412\* | 143.0 / .046 |
| Physics-aware | `box-sea-mirror-range` | .546 / .739 / .373\* | 111.9 / .021 |
| GAN | `inpaint-gan-speckle-hl` | .522 / .728\* / .383\* | 90.1 / .008 |
| Diffusion (SD 1.5) | `inpaint-p1d06k-speckle-hl` | .489 / .697\* / .313\* | 93.2 / .009 |
| Diffusion (SDXL, not in paper) | `inpaint-sdxl06k-speckle-hl` | .540 / .742\* / .324\* | 89.1 / .008 |

`*` p < .05 vs real only. No method beats real only; the most realistic ones hurt most. Ratio 0.25 hurts
less but never wins. The only significant gain anywhere is copy-paste at 10% real on Cylinder2 (17 objects
per class): +.084, 5/5 seeds, p = .001.

**Frozen generators:** diffusion = LoRA rank 16 on SD 1.5 inpainting, 6k steps
(`all_s0_p100_v2r16/step6000`); GAN = pix2pix `unet_256` + PatchGAN, vanilla, L1 100, 20k steps. Both
pooled over datasets, conditioned on (dataset, class), objects accepted by the ResNet18 judge at 90% val
recall, placement margin 32 px, then speckle + highlight post-processing.

**Metrics** (agreed 2026-11-28, trimmed 2026-12-07):
- Main: FID, KID, CMMD on object crops (area of interest) vs real val objects, mean of 3 datasets in the
  paper, per dataset in the appendix. KID is the most reliable with 69–156 val objects.
- Also: reconstruction SSIM / PSNR / LPIPS, whole-image realism (appendix).
- Inspection only (per-dataset appendix): precision / recall / density / coverage. Diagnostics, never
  reported: C2ST AUC (≈ .9–1 for every method), shadow-direction check.

## Log

### 2026-11-12 → 11-25: copy-paste track

- **Go/no-go (YOLO11s, 25% real, 3 seeds): failed.** "Ours" (signature cut + physics) beat naive in 1 of
  3 domains (Mine +.003, noise), lost on AquaScan (−.030, p = .007). Target moved to IGARSS 2027.
- **Diagnosis:** no single component (shadow, placement, scale, speckle, blending) explains it. Synth-only
  training shows the threshold-mask signature cut makes incomplete blobs (AquaScan .502 vs .609).
- **YOLO11n beats 11s** at 25% real (Aqua .644/.609, Cyl .408/.193, Mine .271/.216): switched to 11n.
- **Forward selection** (naive → +sea → +mirror → +range → +blend): no step beats real only;
  differences ±.01–.03 vs std .02–.08; `blend` is negative in all 3 domains. Physics-aware =
  `box-sea-mirror-range`.
- Pretrain→finetune (−.03 to −.05) and ratio 0.5 (±.03): no help.

### 2026-11-26 → 11-28: data size and dilution

- **Gain vs real data size** (copy-paste − real only, mAP50; 5 seeds, 25% has 3):

  | Domain | 5% | 10% | 15% | 25% | 50% | 100% |
  | --- | --- | --- | --- | --- | --- | --- |
  | Cylinder2 | −.013 | **+.084** | +.016 | +.007 | −.001 | −.002 |
  | AquaScan | −.042 | −.007 | +.006 | +.016 | −.029 | −.038 |
  | Mine | −.016 | −.029 | +.036 | −.013 | −.015 | −.086 |

  Only Cylinder2 10% is significant; at 5% the baseline is too weak to gain. No clean threshold, so the
  low-data claim rests on one point.
- **Dilution test (ratio 0.25):** hurts less, never beats real only. Diluting real data is not the cause.

### 2026-11-26 → 12-02: generative track, phase 1 (realism only, no detector)

- Plan A (user): one generator per family, pooled over datasets; judged at 100% real; low-data generative
  results would be an upper bound and are not reported. Paper framing (2026-11-30): "realistic but not
  useful", two halves of equal weight.
- **Why these two models:** one representative per family that inpaints a given box and trains on a few
  hundred objects within the budget (pix2pix from scratch; SD 1.5 inpainting with a LoRA at 512 px, which
  matches the inpainting window). Newer bases were tested later (SDXL, below).
- First detection run (v1, ratio 1): diffusion and GAN both below real only; accepted boxes sometimes
  hold almost no object or sit near nadir.
- **A realism judge as filter was dropped:** generated objects are separable at AUC .994–.9997.
- **Levers tried** (KID / C2ST on val, ratio 1, 2 seeds):
  - speckle re-injection: the first that works (Cyl diffusion KID .028 → .009, C2ST .999 → .90). Kept.
  - placement margin 32 px + stricter judge: lifts both generators on AquaScan and Cylinder2. Kept.
  - seabed `level` matching: no gain, visible squares on AquaScan. Rejected.
  - pooled `tone` quantile map: C2ST worse (.90 → .97). Rejected.
  - `highlight` stretch (p99 to the real median, gain ≤ 2): small consistent C2ST gain. Kept.
  - v2 generators (20k steps, LSGAN, L1 10): no better than v1 at equal object counts; the earlier low C2ST
    was a small-sample artefact.
  - LoRA rank 64 / 128: KID equal or worse, more steps overfit (~1.4k training objects). Rank 16 kept.
- C2ST < .85 was never reached (floor ≈ .87–.94). Mine KID target relaxed to "below copy-paste".
- **Frozen 2026-12-02:** rank 16, 6k steps + speckle + highlight, judge 0.9, margin 32.
- Incident 2026-11-29: scratch folders deleted outside our jobs (LoRAs, GANs, judges, HF weights).
  Trained models now live in `ARTIFACTS = /project/.../artifacts`.

### 2026-12-03 → 12-06: phase 2 (detector once) and phase 3 (why)

- Phase 2: frozen diffusion has the lowest KID in every domain and is the worst or tied worst detector at
  ratio 1 (Mine −.185, p < .05). mAP50-95 agrees. Realism gains bought no detection gain.
- Phase 3 additions (user): physics-aware at 100% real; GAN gets the same post-processing as diffusion.
- **Precision / recall:** the loss is mostly recall (Mine diffusion R −.133, GAN R −.100): synthetic objects
  make the detector miss real ones rather than invent new ones. Operating points agree (lower max recall
  on AquaScan and Mine).
- **Error analysis** (`tools/error_analysis.py`): no copying (novelty > 1); a real-only detector scores
  generated objects lower than real val (Cyl/Aqua .13–.19 vs .32–.36); detector-space KID shows a gap on
  AquaScan and Cylinder2 that Inception KID hides, none on Mine. Post-processing overshoots sharpness.
- Synth-only (real images with generated objects): Mine .213 vs .498.

### 2026-12-07: reconstruction and whole-image realism

- **Reconstruction** (`tools/reconstruction.py`): replace each real val object and compare the box.
  Mean of 3 (SSIM / PSNR / LPIPS): copy-paste .044 / 10.2 / .391, physics-aware .095 / 12.1 / .334,
  GAN .098 / 13.4 / .259, diffusion .061 / 12.6 / .279. Sanity check (`tools/recon_sanity.py`): another
  real object of the same class scores .044 / 10.4, so low box SSIM is expected, not a bug.
- **Whole images** (`tools/realism_image.py`, 512 px), mean of 3 (FID / KID / CMMD / SSIM / PSNR / LPIPS):
  copy-paste 58.2 / .004 / .050 / .997 / 38.8 / .007; physics-aware 55.0 / .003 / .027 / .998 / 40.7 / .005;
  GAN 55.1 / .001 / .019 / .992 / 38.7 / .006; diffusion 54.9 / .002 / .024 / .992 / 37.9 / .006
  (real train 50.0 / .000 / .001). Objects cover < 0.1% of pixels, so whole-image metrics barely separate
  methods; the area of interest is the main measure.
- The GAN checkpoint lost in the incident was retrained with the same config, for reconstruction only.

### 2026-12-07 → 12-10: newer generator (SDXL), proof of concept

- User wants to test "a newer generator would help". SD 3.5 dropped (no inpainting checkpoint). FLUX.1
  Fill [dev]: code ready, not run. SDXL inpainting: rank 16, 6k steps, 1024 px, batch 8 (3.45 s/step,
  15.7 GiB). Light protocol (user, 2026-12-08): ratio 1 only, realism on s0. Cost 17 SHr.
- **Result:** SDXL vs SD 1.5: +.051 / +.045 / +.011 mAP50 (4/5, 4/5, 3/5 seeds; p = .19 / .11 / .59).
  SDXL vs real only: p = .68 / .02 (worse) / .009 (worse). Realism (FID / KID / CMMD, s0):
  Cyl 63.7 / .007 / .051 (SD 1.5 72.3 / .010 / .049), Aqua 73.8 / .003 / .021 (77.6 / .004 / .033),
  Mine 129.7 / .013 / .111 (129.6 / .013 / .154).
- Reading: more realistic, hurts less, still never beats real only. Kept for the defence, not in the paper
  (user, 2026-12-10).

### 2026-12-10: class-aware judge (tried, reverted)

- Question (user): the judge checks object vs seabed only, so a "manta" drawn as a cylinder still passes.
  Tried a class judge: same ResNet18, softmax over seabed + one output per class, per-class threshold at
  90% recall on real val objects of that class. Full train split, s0. Cost ≈ 15 GPU-min.
- **The ResNet18 cannot separate the classes**, even on real objects (64 px crops of 15–30 px objects):
  - real val objects passing as the *other* class: Cylinder2 cylinder→manta 24%, manta→cylinder 41%;
    Mine MILCO→NOMBO 72%, NOMBO→MILCO 50%. Argmax accuracy on real val: 64–86%.
  - seabed FPR at 90% recall rises from 1.0 / 0.5 / 0.2% (binary judge) to 7.7, 5.7 / 12.3, 9.3 / 0.0%
    (Cyl / Mine / Aqua, per class): splitting the probability pushes thresholds to ≈ .01.
- Class agreement of the existing sets (argmax = requested class), as a rough reading given the above:

  | | Cyl cylinder / manta | Mine MILCO / NOMBO |
  | --- | --- | --- |
  | Real val | 86% / 66% | 64% / 83% |
  | SD 1.5 | 81% / 87% | 66% / 75% |
  | GAN | 50% / 74% | 74% / 51% |

  Diffusion is at the real level; GAN is at chance for one class per dataset. AquaScan has one class.
- **Decision (user):** reverted the code; keep the binary judge and the current sets, no regeneration.
  Class fidelity stays a limitation: class checking needs a stronger classifier than this small ResNet18.
  The `*_cls` judges remain in `artifacts/judge/` for reference.

## Pitfalls

- Jobs submitted with the conda env already active lose cv2; CRLF `.sh` files are rejected. Check logs, not
  only COMPLETED (the 5% / 15% runs once failed silently).
- Compute nodes are offline: download HF, pytorch-fid Inception and LPIPS AlexNet weights on the transfer node.
- huggingface_hub 2.x breaks transformers 5.3; keep `>=1.3,<2`. Base models load from the local snapshot
  folder (`base_path`), because offline loads of incomplete snapshots fail.
- Diffusion generation for Mine OOMs with 3 lines per GPU: use PACK 1–2.
- Box LPIPS upsamples bilinearly; `INTER_AREA` only for downsampling whole images (else up to +.03).
- Pass PIL images to diffusers; numpy uint8 is read as [0, 1] floats and gives flat grey fills.
