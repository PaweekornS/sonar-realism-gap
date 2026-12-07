# Data and models

Where every dataset and pretrained model comes from, and how this project uses it. Storage paths on
LANTA are defined in [synth/paths.py](../synth/paths.py): `SCRATCH` for data, and `ARTIFACTS` for trained
models.

## Datasets

All three are full-swath side-scan sonar. Each dataset is trained and reported separately. Images are
converted to single-channel intensity `max(R, G, B)`, because sonar colour is only a display palette.
`scripts/prepare_data.py` builds them. Split files and nested low-data subsets (5 seeds) are in
[data/splits/](../data/splits/).

| Dataset | Source | License | Classes | Images used |
| --- | --- | --- | --- | --- |
| Cylinder2 | [Roboflow Universe, `cylider2` v1](https://universe.roboflow.com/yang-1nc1y/cylider2-85fip) | CC BY 4.0 | cylinder, manta | 478 |
| Mine detection | [figshare 24574879](https://figshare.com/articles/dataset/_i_Side-scan_sonar_imaging_for_Mine_detection_i_/24574879) | see source | MILCO, NOMBO | 754 |
| AquaScan-1K | [Zenodo 18771165](https://zenodo.org/records/18771165) | MIT | human | 1032 |

### Cylinder2

- Roboflow export of 2025-06-08, YOLO format.
- Raw ids 0 (`cylider`, val/test only) and 1 (`cylinder`, train only) are the same object, so they are
  merged into `cylinder`. Raw id 2 is `manta`.
- Uses the official train/val/test split. Train images that are near-duplicates of val/test images are
  removed.
- The box covers the highlight plus the short attached shadow.

### Mine detection

- Six zips, one per survey year, all MD5-verified. Downloaded on 2026-11-12. The source also ships the
  authors' YOLOv4 configuration and weights, which are not used here.
- Images come at 416² and 1024². 416 of the 584 images at 416² are downscaled copies of 1024² images
  (pHash distance ≤ 6, identical labels) and are dropped, so they cannot leak into test.
- Split: random with a fixed seed, stratified by class and by empty images, pHash dedup before splitting
  (531 train / 113 val / 110 test). All empty images are kept.
- The box covers the object highlight only; the long cast shadow is outside it.

### AquaScan-1K

- Fishfinder screenshots with UI overlays (depth, GPS, menu, scale bars). The UI is kept, because cropping
  it would lose 9–20% of the boxes. A UI mask is detected for each image, and synthetic objects never
  overlap it.
- One source PNG is truncated (`9bf66ea1-Screenshot_2025-08-03_15.08.49.png`) and is skipped.
- Split: random with a fixed seed, stratified, pHash dedup. There are no empty images.
- The box covers the highlight plus the short attached shadow.

## Models

### Detectors

| Model | Source | Use |
| --- | --- | --- |
| YOLO11n (`yolo11n.pt`) | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) | main detector |
| YOLO11s (`yolo11s.pt`) | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) | early runs; 11n beat it at 25% real data |
| RT-DETR-l (`rtdetr-l.pt`) | [Ultralytics RT-DETR](https://docs.ultralytics.com/models/rtdetr/) | second detector |

All three are COCO-pretrained and trained with `scripts/train.py` at `imgsz=1024`, for 3,200 optimizer
steps in every config. Ultralytics repeats the grey channel to 3, so COCO weights still apply.

### Generators

Both generators inpaint a masked box. One generator of each type is trained on the full train splits of all
three datasets, conditioned on (dataset, class).

| Generator | Base | Training | Frozen weights |
| --- | --- | --- | --- |
| Diffusion | [`stable-diffusion-v1-5/stable-diffusion-inpainting`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | LoRA rank 16 on the UNet, lr 1e-4, 6,000 steps, 512 px, class prompt (`scripts/train_inpaint.py`) | `ARTIFACTS/inpaint_lora/all_s0_p100_v2r16/step6000` |
| GAN | [pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) (Isola et al., CVPR 2017), trained from scratch | `unet_256` generator, 70×70 PatchGAN, vanilla loss, L1 weight 100, Adam lr 2e-4, 20,000 steps (`scripts/train_gan_inpaint.py`) | `ARTIFACTS/inpaint_gan/all_s0_p100` |

- The pix2pix networks are imported from a clone of the official repository. The commit used is recorded
  in each run's metadata.
- Both generators share the same post-processing (speckle and highlight restoration) before their outputs
  are used.
- The GAN checkpoint was lost when scratch files were deleted, and it was retrained with the same
  configuration (see [experiments.md](experiments.md)).

### Object-vs-seabed judge

ResNet18 with ImageNet weights ([torchvision](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)), fine-tuned by `scripts/train_judge.py`.
During generation it rejects objects that look like plain seabed. It is calibrated to 90% recall on real val
objects.

### Feature extractors for realism metrics

| Metric | Network | Source |
| --- | --- | --- |
| FID, KID | Inception v3 (`pt_inception-2015-12-05`) | [pytorch-fid](https://github.com/mseitzer/pytorch-fid) |
| CMMD | CLIP ViT-L/14, 336 px | [`openai/clip-vit-large-patch14-336`](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| LPIPS | AlexNet (`alexnet-owt-7be5be79.pth`) | [LPIPS](https://github.com/richzhang/PerceptualSimilarity) |

## Offline compute nodes

LANTA compute nodes have no internet access. Download every pretrained weight on the transfer node first:

- Hugging Face models go to `SCRATCH/hf` (`HF_HOME`). Jobs run with `HF_HUB_OFFLINE=1`.
- Torch weights go to `~/.cache/torch/hub/checkpoints/`.
