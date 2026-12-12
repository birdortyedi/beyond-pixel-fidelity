
from PIL import Image
import numpy as np

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in [".png", ".jpg", ".bmp", ".JPG", ".jpeg"])

def is_npz_file(filename):
    return filename.endswith(".npz")

def load_img(filepath):
    img = Image.open(filepath).convert('RGB')
    return img

def load_npz(filepath):
    with np.load(filepath) as data:
        return data[data.files[0]]
