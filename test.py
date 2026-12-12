"""Run pHVI-ISPNet on packed RAW (.npz) files and, given ground truth, report
PSNR / SSIM / CIE2000 dE / LPIPS exactly as in Table 1 of the paper."""
import argparse
import os

import cv2
import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm

from data.util import load_npz
from net.phvi_ispnet import PHVIISPNet

TTA = [  # (forward, inverse) pairs over the spatial dims
    (lambda x: x, lambda x: x),
    (lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [3])),
    (lambda x: torch.flip(x, [2]), lambda x: torch.flip(x, [2])),
    (lambda x: torch.rot90(x, 1, (2, 3)), lambda x: torch.rot90(x, -1, (2, 3))),
    (lambda x: torch.rot90(x, 2, (2, 3)), lambda x: torch.rot90(x, -2, (2, 3))),
    (lambda x: torch.rot90(x, 3, (2, 3)), lambda x: torch.rot90(x, -3, (2, 3))),
]


def load_model(weights, device='cuda'):
    state = torch.load(weights, map_location='cpu')
    # drop thop profiling buffers if an unstripped training checkpoint is given
    state = {k: v for k, v in state.items() if not k.endswith(('total_ops', 'total_params'))}
    model = PHVIISPNet()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def evaluate(model, input_dir, gt_dir, output_dir, tta=False):
    from metrics import calculate_metrics  # imported lazily: loads the LPIPS network
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(input_dir) if f.endswith('.npz'))
    scores = []
    for name in tqdm(names, desc='test'):
        raw = torch.from_numpy(load_npz(os.path.join(input_dir, name))).float()
        raw = raw.unsqueeze(0).to(device).clamp(0, 1)
        views = TTA if tta else TTA[:1]
        out = sum(inv(model(fwd(raw))[0]) for fwd, inv in views) / len(views)
        out_path = os.path.join(output_dir, os.path.splitext(name)[0] + '.png')
        to_pil_image(out.clamp(0, 1).squeeze(0).cpu()).save(out_path)

        gt_path = os.path.join(gt_dir, os.path.splitext(name)[0] + '.JPG') if gt_dir else None
        if gt_path and os.path.exists(gt_path):
            pred = cv2.cvtColor(cv2.imread(out_path), cv2.COLOR_BGR2RGB)
            gt = cv2.cvtColor(cv2.imread(gt_path), cv2.COLOR_BGR2RGB)
            scores.append(calculate_metrics(pred, gt, ['psnr', 'ssim', 'delta_e', 'lpips']))
    model.train(was_training)
    if not scores:
        return None
    mean = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
    print(f'{len(scores)} images | PSNR {mean["psnr"]:.2f} | SSIM {mean["ssim"]:.3f} | '
          f'dE {mean["delta_e"]:.2f} | LPIPS {mean["lpips"]:.3f}')
    return mean


def main():
    p = argparse.ArgumentParser(description='Test pHVI-ISPNet')
    p.add_argument('--weights', default='./weights/phvi_ispnet_npr25.pth')
    p.add_argument('--input_dir', default='./datasets/npr25/4ch/test')
    p.add_argument('--gt_dir', default=None, help='Sony .JPG ground truth; omit for inference only')
    p.add_argument('--output_dir', default='./results/npr25_test')
    p.add_argument('--tta', action='store_true', help='average over flips and rotations (6x slower)')
    args = p.parse_args()
    model = load_model(args.weights, 'cuda' if torch.cuda.is_available() else 'cpu')
    evaluate(model, args.input_dir, args.gt_dir, args.output_dir, args.tta)


if __name__ == '__main__':
    main()
