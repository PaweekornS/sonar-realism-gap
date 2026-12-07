# Data

Where each dataset comes from and how this project prepares it. Prepared data is stored under
`SCRATCH` (see [synth/paths.py](../synth/paths.py)). Model sources are in [models.md](models.md).

All three are full-swath side-scan sonar. Each dataset is trained and reported separately. Images are
converted to single-channel intensity `max(R, G, B)`, because sonar colour is only a display palette.
`scripts/prepare_data.py` builds them. Split files and nested low-data subsets (5 seeds) are in
[data/splits/](../data/splits/).

| Dataset | Source | License | Classes | Images used |
| --- | --- | --- | --- | --- |
| Cylinder2 | [Roboflow Universe, `cylider2` v1](https://universe.roboflow.com/yang-1nc1y/cylider2-85fip) | CC BY 4.0 | cylinder, manta | 478 |
| Mine detection | [figshare 24574879](https://figshare.com/articles/dataset/_i_Side-scan_sonar_imaging_for_Mine_detection_i_/24574879) | CC BY 4.0 | MILCO, NOMBO | 754 |
| AquaScan-1K | [Zenodo 18771165](https://zenodo.org/records/18771165) | MIT | human | 1032 |

## Cylinder2

- Roboflow export of 2025-06-08, YOLO format.
- Raw ids 0 (`cylider`, val/test only) and 1 (`cylinder`, train only) are the same object, so they are
  merged into `cylinder`. Raw id 2 is `manta`.
- Uses the official train/val/test split. Train images that are near-duplicates of val/test images are
  removed.
- The box covers the highlight plus the short attached shadow.

## Mine detection

- Six zips, one per survey year, all MD5-verified. Downloaded on 2026-11-12. The source also ships the
  authors' YOLOv4 configuration and weights, which are not used here.
- Images come at 416² and 1024². 416 of the 584 images at 416² are downscaled copies of 1024² images
  (pHash distance ≤ 6, identical labels) and are dropped, so they cannot leak into test.
- Split: random with a fixed seed, stratified by class and by empty images, pHash dedup before splitting
  (531 train / 113 val / 110 test). All empty images are kept.
- The box covers the object highlight only; the long cast shadow is outside it.

## AquaScan-1K

- Fishfinder screenshots with UI overlays (depth, GPS, menu, scale bars). The UI is kept, because cropping
  it would lose 9–20% of the boxes. A UI mask is detected for each image, and synthetic objects never
  overlap it.
- One source PNG is truncated (`9bf66ea1-Screenshot_2025-08-03_15.08.49.png`) and is skipped.
- Split: random with a fixed seed, stratified, pHash dedup. There are no empty images.
- The box covers the highlight plus the short attached shadow.
