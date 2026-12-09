# Models

Where every pretrained model comes from, and how this project trains and uses it. Trained models are
stored under `ARTIFACTS` (see [synth/paths.py](../synth/paths.py)). Dataset sources are in [data.md](data.md).

## Detectors

| Model | Source | Use |
| --- | --- | --- |
| YOLO11n (`yolo11n.pt`) | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) | the detector for every reported result |
| YOLO11s (`yolo11s.pt`) | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) | early runs only; 11n beat it at 25% real data in every domain, so all comparisons were redone on 11n |

RT-DETR-l was planned as a second detector, but it was never run; `scripts/train.py` still accepts it.
Both YOLO models are COCO-pretrained and trained with `scripts/train.py` at `imgsz=1024`, for 3,200 optimizer
steps in every config. Ultralytics repeats the grey channel to 3, so COCO weights still apply.

## Generators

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

## Object-vs-seabed judge

ResNet18 with ImageNet weights ([torchvision](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)), fine-tuned by `scripts/train_judge.py`.
During generation it rejects objects that look like plain seabed. It is calibrated to 90% recall on real val
objects.

## Feature extractors for realism metrics

| Metric | Network | Source |
| --- | --- | --- |
| FID, KID | Inception v3 (`pt_inception-2015-12-05`) | [pytorch-fid](https://github.com/mseitzer/pytorch-fid) |
| CMMD | CLIP ViT-L/14, 336 px | [`openai/clip-vit-large-patch14-336`](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| LPIPS | AlexNet (`alexnet-owt-7be5be79.pth`) | [LPIPS](https://github.com/richzhang/PerceptualSimilarity) |

## Offline compute nodes

LANTA compute nodes have no internet access. Download every pretrained weight on the transfer node first:

- Hugging Face models go to `SCRATCH/hf` (`HF_HOME`). Jobs run with `HF_HUB_OFFLINE=1`.
- Torch weights go to `~/.cache/torch/hub/checkpoints/`.
