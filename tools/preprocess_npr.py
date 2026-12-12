"""Pack NTIRE 2025 NPR Huawei RAW frames into aligned 4-channel RGGB .npz files.

For every <id>.png (16-bit Bayer) with its <id>.json metadata:
black/white-level normalisation -> RGGB packing -> perspective warp onto the Sony
view -> crop with the JSON `huawei_bounds` -> 2000x2000 centre crop.
Images with id < 800 go to <output>/train, the rest (200 images) to <output>/test.
"""
import argparse
import json
import os
from functools import partial
from glob import glob
from multiprocessing import Pool

import cv2
import numpy as np
from tqdm import tqdm

# Huawei -> Sony homography (applied after a 4x downscale of the packed RAW)
TRANSFORM = np.array([[4.6784997e+00, 5.3825771e-04, -2.6050076e+02],
                      [9.1054139e-04, 4.6764960e+00, -3.4387198e+02],
                      [5.3933155e-07, 2.7009705e-07, 1.0000000e+00]], dtype=np.float32)
PRE_RESIZE = 4


def preprocess(image_path, out_root):
    name = os.path.splitext(os.path.basename(image_path))[0]
    if not name.isdigit():
        return
    split = 'train' if int(name) < 800 else 'test'
    out_dir = os.path.join(out_root, split)
    os.makedirs(out_dir, exist_ok=True)

    with open(image_path.replace('.png', '.json')) as f:
        meta = json.load(f)
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    H, W = image.shape

    black, white = meta['black_level'], float(meta['white_level'])
    if isinstance(black, list) and len(black) == 4:
        bl = np.array(black, dtype=np.float32).reshape(2, 2)
        black_map = np.tile(bl, ((H + 1) // 2, (W + 1) // 2))[:H, :W]
    else:
        black_map = float(black) * np.ones((H, W), dtype=np.float32)
    norm = np.clip(image - black_map, 0, None) / (white - black_map)

    h, w = H // 2 * 2, W // 2 * 2
    packed = np.stack((norm[0:h:2, 0:w:2], norm[0:h:2, 1:w:2],
                       norm[1:h:2, 0:w:2], norm[1:h:2, 1:w:2]), axis=-1)  # (H/2, W/2, 4) RGGB
    packed = packed.transpose(1, 0, 2)
    packed = cv2.resize(packed, (packed.shape[1] // PRE_RESIZE, packed.shape[0] // PRE_RESIZE))
    packed = cv2.warpPerspective(packed, TRANSFORM, (3072, 4096))
    packed = cv2.resize(packed, dsize=(2654, 3538))

    h0, h1, w0, w1 = meta['huawei_bounds']
    packed = packed[h0:h1, w0:w1, :]
    mid = packed.shape[1] // 2
    packed = packed[200:2200, mid - 1000:mid + 1000, :]

    np.savez_compressed(os.path.join(out_dir, name + '.npz'), packed_image=packed.transpose(2, 0, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_path', required=True, help='folder with <id>.png and <id>.json Huawei RAW files')
    p.add_argument('--output_path', required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    images = glob(os.path.join(os.path.abspath(args.data_path), '*.png'))
    print('Number of images:', len(images))
    with Pool(args.workers) as pool:
        list(tqdm(pool.imap(partial(preprocess, out_root=os.path.abspath(args.output_path)), images), total=len(images)))


if __name__ == '__main__':
    main()
