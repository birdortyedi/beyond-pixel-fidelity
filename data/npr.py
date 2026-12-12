import os
import random
import torch
import torch.utils.data as data
import numpy as np
from os import listdir
from os.path import join
from data.util import *
import torchvision.transforms as t
import torchvision.transforms.functional as TF

def transform_npr(size=256):
    def _transform(im1_pil, im2_pil):
        if isinstance(size, int):
            crop_size = (size, size)
        else:
            crop_size = size

        i, j, h, w = t.RandomCrop.get_params(im2_pil, output_size=crop_size)
        
        im1_pil = im1_pil.crop((j, i, j + w, i + h))
        im2_pil = im2_pil.crop((j, i, j + w, i + h))

        if random.random() > 0.5:
            im1_pil = TF.hflip(im1_pil)
            im2_pil = TF.hflip(im2_pil)

        if random.random() > 0.5:
            im1_pil = TF.vflip(im1_pil)
            im2_pil = TF.vflip(im2_pil)
            
        im1 = TF.to_tensor(im1_pil)
        im2 = TF.to_tensor(im2_pil)
        return im1, im2
    return _transform


def transform_npr_eval():
    def _transform(im1_pil, im2_pil):
        im1 = TF.to_tensor(im1_pil)
        im2 = TF.to_tensor(im2_pil)
        return im1, im2
    return _transform


def transform_npz(size=256):
    def _transform(im1_np, im2_np):
        if isinstance(size, int):
            crop_size = (size, size)
        else:
            crop_size = size

        h, w, _ = im1_np.shape
        th, tw = crop_size
        
        if h < th or w < tw:
            raise ValueError(f"Required crop size {(th, tw)} is larger than input image size {(h, w)}")

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)

        im1_np = im1_np[i:i+th, j:j+tw, :]
        im2_np = im2_np[i:i+th, j:j+tw, :]

        if random.random() > 0.5:
            im1_np = np.ascontiguousarray(np.fliplr(im1_np))
            im2_np = np.ascontiguousarray(np.fliplr(im2_np))

        if random.random() > 0.5:
            im1_np = np.ascontiguousarray(np.flipud(im1_np))
            im2_np = np.ascontiguousarray(np.flipud(im2_np))
        
        im1 = TF.to_tensor(im1_np)
        im2 = TF.to_tensor(im2_np)
        return im1, im2
    return _transform


def transform_npz_eval():
    def _transform(im1_np, im2_np):
        im1 = TF.to_tensor(im1_np)
        im2 = TF.to_tensor(im2_np)
        return im1, im2
    return _transform


class NPRDatasetFromFolder(data.Dataset):
    def __init__(self, input_dir, gt_dir, training=True, size=None):
        super(NPRDatasetFromFolder, self).__init__()
        
        self.input_dir = input_dir
        self.gt_dir = gt_dir
        
        self.image_filenames = [join(self.input_dir, x) for x in listdir(self.input_dir) if is_image_file(x) or is_npz_file(x)]

        is_npz = any(is_npz_file(f) for f in self.image_filenames)

        if training:
            if is_npz:
                self.transform = transform_npz(size)
            else:
                self.transform = transform_npr(size)
        else: # eval
            if is_npz:
                self.transform = transform_npz_eval()
            else:
                self.transform = transform_npr_eval()

    def __getitem__(self, index):
        
        input_path = self.image_filenames[index]
        _, filename = os.path.split(input_path)
        base_name, ext = os.path.splitext(filename)

        gt_path = join(self.gt_dir, base_name + '.JPG')
        im2_gt = load_img(gt_path)

        if ext == '.npz':
            # Input is NPZ (4, H, W), GT is JPG
            im1 = load_npz(input_path)
            im1 = im1.transpose(1, 2, 0) # Convert from (C, H, W) to (H, W, C)
            im2 = np.array(im2_gt)
        else:
            # Input is image, GT is JPG
            im1 = load_img(input_path)
            im2 = im2_gt
        
        _, file1 = os.path.split(input_path)
        _, file2 = os.path.split(gt_path)
        
        if self.transform:
            im1, im2 = self.transform(im1, im2)
            
        return im1, im2, file1, file2

    def __len__(self):
        return len(self.image_filenames)
