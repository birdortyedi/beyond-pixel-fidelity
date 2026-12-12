"""Train pHVI-ISPNet on the NTIRE 2025 Night Photography Rendering data.

Defaults follow the ICIP 2026 paper: 768x768 crops, batch size 2, AdamW (lr 2e-4),
3-epoch linear warmup then cosine decay to 1e-5, 2500 epochs.

Loss (paper Eq. 1-3):
    L_total = L_p + lambda_dE * L_dE + lambda_FDM * L_FDM
    L_p     = mean_i alpha_i * sum_{RGB,HVI} (L1 + SSIM + Edge)
    alpha_i = max(mu_gt / mu_pred, mu_pred / mu_gt)
"""
import argparse
import os
import random

import numpy as np
import torch
from kornia.color import rgb_to_grayscale
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.npr import NPRDatasetFromFolder
from loss.losses import L1Loss, EdgeLoss, SSIM, DeltaE2000Loss
from net.phvi_ispnet import PHVIISPNet
from test import evaluate


def parse_args():
    p = argparse.ArgumentParser(description='Train pHVI-ISPNet')
    p.add_argument('--train_input', default='./datasets/npr25/4ch/train', help='packed RGGB .npz files (tools/preprocess_npr.py)')
    p.add_argument('--train_gt', default='./datasets/npr25/sony', help='Sony ground-truth .JPG files')
    p.add_argument('--test_input', default='./datasets/npr25/4ch/test')
    p.add_argument('--test_gt', default='./datasets/npr25/sony')
    p.add_argument('--out_dir', default='./experiments/phvi_ispnet')

    p.add_argument('--epochs', type=int, default=2500)
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--crop_size', type=int, default=768)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--min_lr', type=float, default=1e-5)
    p.add_argument('--warmup_epochs', type=int, default=3)
    p.add_argument('--accumulation_steps', type=int, default=1)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', default=None, help='checkpoint to resume from')
    p.add_argument('--start_epoch', type=int, default=0)
    p.add_argument('--save_every', type=int, default=10)
    p.add_argument('--eval_every', type=int, default=0, help='0 disables evaluation during training')
    p.add_argument('--max_iters', type=int, default=0, help='stop after this many iterations (smoke test)')

    # loss weights (ablation: set a weight to 0 to drop the term)
    p.add_argument('--hvi_weight', type=float, default=1.0)
    p.add_argument('--l1_weight', type=float, default=1.0)
    p.add_argument('--ssim_weight', type=float, default=1.0)
    p.add_argument('--edge_weight', type=float, default=50.0)
    p.add_argument('--delta_e_weight', type=float, default=10.0)
    p.add_argument('--fdm_weight', type=float, default=1.0, help='multiplies the DINO ViT-S/8 [CLS] EFDM loss (internal lambda=10)')
    p.add_argument('--no_alpha', action='store_true', help='disable the sample-based dynamic loss coefficient')
    return p.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    opt = parse_args()
    seed_all(opt.seed)
    os.makedirs(os.path.join(opt.out_dir, 'weights'), exist_ok=True)

    train_set = NPRDatasetFromFolder(opt.train_input, opt.train_gt, training=True, size=opt.crop_size)
    loader = DataLoader(train_set, batch_size=opt.batch_size, shuffle=True, num_workers=opt.threads, drop_last=True)

    model = PHVIISPNet().cuda()
    if opt.resume:
        model.load_state_dict(torch.load(opt.resume, map_location='cpu'))
    print(f'pHVI-ISPNet: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters')
    core = model
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    steps_per_epoch = max(len(loader) // opt.accumulation_steps, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.lr, betas=(0.9, 0.99))
    warmup_steps = 0 if opt.resume else opt.warmup_epochs * steps_per_epoch
    total_steps = (opt.epochs - opt.start_epoch) * steps_per_epoch
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=opt.min_lr)
    if warmup_steps:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-5, end_factor=1.0, total_iters=warmup_steps)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
    else:
        scheduler = cosine

    l1 = L1Loss(loss_weight=opt.l1_weight).cuda()
    ssim = SSIM(weight=opt.ssim_weight).cuda()
    edge = EdgeLoss(loss_weight=opt.edge_weight).cuda()
    delta_e = DeltaE2000Loss(loss_weight=opt.delta_e_weight).cuda()
    fdm = None
    if opt.fdm_weight > 0:
        from loss.vit_fdm import LossG  # loads DINO ViT-S/8 from torch.hub
        fdm = LossG().cuda()

    it = 0
    for epoch in range(opt.start_epoch + 1, opt.epochs + 1):
        model.train()
        optimizer.zero_grad()
        for step, (raw, gt, _, _) in enumerate(tqdm(loader, desc=f'epoch {epoch}')):
            raw = raw.cuda().float().clamp(0, 1)
            gt = gt.cuda().float().clamp(0, 1)
            out, _ = model(raw)

            alpha = None
            if not opt.no_alpha:
                mu_pred = rgb_to_grayscale(out.detach()).mean(dim=(1, 2, 3), keepdim=True)
                mu_gt = rgb_to_grayscale(gt).mean(dim=(1, 2, 3), keepdim=True)
                alpha = torch.maximum(mu_gt / mu_pred, mu_pred / mu_gt)

            out_hvi, gt_hvi = core.trans.HVIT(out), core.trans.HVIT(gt)
            loss_rgb = l1(out, gt, weight=alpha) + ssim(out, gt, weight=alpha) + edge(out, gt, weight=alpha)
            loss_hvi = l1(out_hvi, gt_hvi, weight=alpha) + ssim(out_hvi, gt_hvi, weight=alpha) + edge(out_hvi, gt_hvi, weight=alpha)
            loss = loss_rgb + opt.hvi_weight * loss_hvi
            if opt.delta_e_weight > 0:
                loss = loss + delta_e(out, gt)
            if fdm is not None:
                loss = loss + opt.fdm_weight * fdm(out, {'step': it, 'gt_rgb': gt})['loss']

            (loss / opt.accumulation_steps).backward()
            if (step + 1) % opt.accumulation_steps == 0 or step + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

            it += 1
            if it % 100 == 0 or it == opt.max_iters:
                print(f'epoch {epoch} iter {it} loss {loss.item():.4f} lr {optimizer.param_groups[0]["lr"]:.2e}')
            if it == opt.max_iters:
                return

        if epoch % opt.save_every == 0:
            torch.save(core.state_dict(), os.path.join(opt.out_dir, 'weights', f'epoch_{epoch}.pth'))
        if opt.eval_every and epoch % opt.eval_every == 0:
            evaluate(core, opt.test_input, opt.test_gt, os.path.join(opt.out_dir, 'val', f'epoch_{epoch}'))


if __name__ == '__main__':
    main()
