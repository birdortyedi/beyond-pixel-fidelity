# Beyond Pixel Fidelity: Minimizing Perceptual Distortion and Color Bias in Night Photography Rendering

**Furkan Kınlı** · Bahçeşehir University · **ICIP 2026**

[![Paper](https://img.shields.io/badge/IEEE-ICIP%202026-blue.svg)](https://ieeexplore.ieee.org/abstract/document/11630277)
[![arXiv](https://img.shields.io/badge/arXiv-2604.28136-b31b1b.svg)](https://arxiv.org/abs/2604.28136)

Official PyTorch implementation of **pHVI-ISPNet**, a RAW-to-RGB network for night photography
rendering built on the HVI color space.

![pHVI-ISPNet architecture](assets/architecture.jpg)

## Overview

Night scenes combine very dark regions with bright, spectrally different light sources. Methods tuned
for PSNR/SSIM tend to leave a visible perceptual gap: color casts and tone artifacts. pHVI-ISPNet
extends [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) with four changes:

1. **RGGB-to-Features**: a learned stem that takes the packed 4-channel Bayer RAW directly
   (feature-level demosaicking and noise handling).
2. **Wavelet-based feature propagation**: DWT/IDWT replace pooling and strided convolutions, so
   high-frequency sub-bands are kept rather than discarded.
3. **FDM loss**: exact feature distribution matching on DINO ViT-S/8 `[CLS]` features for color consistency.
4. **Sample-based dynamic loss weighting**: each sample's reconstruction loss is scaled by
   `α = max(μ_gt/μ_pred, μ_pred/μ_gt)`, the ratio of mean intensities.

## Results

NTIRE 2025 Night Photography Rendering benchmark, 200 full-resolution (2000×2000) test images.

| Method | PSNR ↑ | SSIM ↑ | ΔE ↓ | LPIPS ↓ |
|---|---|---|---|---|
| NJUST_KMG | **23.82** | **0.793** | 5.85 | 0.433 |
| Mialgo | 23.06 | 0.784 | 6.52 | 0.400 |
| DnF | 23.06 | 0.781 | 6.41 | 0.454 |
| **pHVI-ISPNet** | 23.63 | 0.785 | **5.42** | **0.388** |

See the paper for the full comparison and the ablation study.

## Installation

```bash
git clone https://github.com/birdortyedi/beyond-pixel-fidelity.git
cd beyond-pixel-fidelity
pip install -r requirements.txt
```

Download the pretrained weights from the
[v1.0 release](https://github.com/birdortyedi/beyond-pixel-fidelity/releases/tag/v1.0) into `weights/`.

## Data

Get the NTIRE 2025 Night Photography Rendering data (Huawei RAW `<id>.png` + `<id>.json`, Sony
`<id>.JPG` ground truth) from the challenge organizers, then pack and align the RAW frames:

```bash
python tools/preprocess_npr.py --data_path /path/to/huawei --output_path datasets/npr25/4ch
```

This normalizes black/white levels, packs RGGB, warps the frames onto the Sony view, and crops
them to 2000×2000. Images with id < 800 go to `train/`, and the remaining 200 go to `test/`.
Put the Sony ground truth in `datasets/npr25/sony/`.

## Testing

```bash
python test.py --weights weights/phvi_ispnet_npr25.pth \
               --input_dir datasets/npr25/4ch/test --gt_dir datasets/npr25/sony \
               --output_dir results/npr25_test
```

Without `--gt_dir`, the script only renders images. `--tta` averages predictions over flips and
rotations. Metrics follow the paper (`metrics.py`): scikit-image PSNR, SSIM and CIEDE2000, and
LPIPS from [piq](https://github.com/photosynthesis-team/piq) (VGG-16), computed on the saved 8-bit
outputs.

## Training

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py \
    --train_input datasets/npr25/4ch/train --train_gt datasets/npr25/sony \
    --test_input datasets/npr25/4ch/test --test_gt datasets/npr25/sony --eval_every 10
```

The defaults are the paper's settings: 768×768 crops, batch size 2, AdamW at 2e-4, a 3-epoch
linear warmup followed by cosine decay to 1e-5, and 2500 epochs. The paper used 2× RTX 2080 Ti;
batch size 2 at this crop size does not fit on a single 11 GB GPU. The released weights are from
epoch 2070.

For the ablations, `--fdm_weight 0`, `--delta_e_weight 0` and `--no_alpha` remove the FDM loss,
the ΔE loss and the dynamic weighting, respectively.

## Citation

```bibtex
@inproceedings{kinli2026beyond,
  title     = {Beyond Pixel Fidelity: Minimizing Perceptual Distortion and Color Bias in Night Photography Rendering},
  author    = {K{\i}nl{\i}, Furkan},
  booktitle = {2026 IEEE International Conference on Image Processing (ICIP)},
  year      = {2026},
  url       = {https://ieeexplore.ieee.org/abstract/document/11630277}
}

@article{kinli2026beyond_arxiv,
  title   = {Beyond Pixel Fidelity: Minimizing Perceptual Distortion and Color Bias in Night Photography Rendering},
  author  = {K{\i}nl{\i}, Furkan},
  journal = {arXiv preprint arXiv:2604.28136},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) (MIT license, retained in
`LICENSE`). The FDM loss uses [EFDM](https://github.com/YBZh/EFDM) and
[DINO](https://github.com/facebookresearch/dino) features. Data come from the NTIRE 2025
Night Photography Rendering Challenge.
