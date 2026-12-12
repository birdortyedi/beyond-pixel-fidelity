"""Metrics used for Table 1: scikit-image PSNR / SSIM / CIEDE2000 and piq LPIPS (VGG-16).
Inputs are uint8 RGB arrays (H, W, 3); outputs are resized to the GT size if needed."""
import cv2
import numpy as np
import torch
from piq import LPIPS
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

_lpips = LPIPS(reduction='none')


def _to_tensor(img):
    return torch.tensor(img / 255.).permute(2, 0, 1).unsqueeze(0).float()


def calculate_metrics(output_img, gt_img, metrics_to_calc=('psnr', 'ssim', 'delta_e', 'lpips')):
    if gt_img.shape != output_img.shape:
        output_img = cv2.resize(output_img, gt_img.shape[:2][::-1], interpolation=cv2.INTER_LANCZOS4)
    results = {}
    if 'psnr' in metrics_to_calc:
        results['psnr'] = psnr(gt_img, output_img, data_range=255)
    if 'ssim' in metrics_to_calc:
        results['ssim'] = ssim(gt_img, output_img, data_range=255, channel_axis=-1)
    if 'delta_e' in metrics_to_calc:
        results['delta_e'] = np.mean(deltaE_ciede2000(rgb2lab(gt_img / 255.0), rgb2lab(output_img / 255.0)))
    if 'lpips' in metrics_to_calc:
        results['lpips'] = _lpips(_to_tensor(output_img), _to_tensor(gt_img)).item()
    return results
