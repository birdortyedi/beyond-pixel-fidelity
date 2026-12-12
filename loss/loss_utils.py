import functools
from functools import reduce
from math import exp
from operator import mul

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable




def reduce_loss(loss, reduction):
    """Reduce loss as specified.

    Args:
        loss (Tensor): Elementwise loss tensor.
        reduction (str): Options are 'none', 'mean' and 'sum'.

    Returns:
        Tensor: Reduced loss tensor.
    """
    reduction_enum = F._Reduction.get_enum(reduction)
    # none: 0, elementwise_mean:1, sum: 2
    if reduction_enum == 0:
        return loss
    elif reduction_enum == 1:
        return loss.mean()
    else:
        return loss.sum()


def weight_reduce_loss(loss, weight=None, reduction='mean'):
    """Apply element-wise weight and reduce loss.
    Args:
        loss (Tensor): Element-wise loss.
        weight (Tensor): Element-wise weights. Default: None.
        reduction (str): Same as built-in losses of PyTorch. Options are
            'none', 'mean' and 'sum'. Default: 'mean'.
    Returns:
        Tensor: Loss values.
    """
    # if weight is not specified, behavior is the same as `reduce_loss`
    if weight is None:
        return reduce_loss(loss, reduction)

    # if weight is specified, apply element-wise weight
    if weight.dim() < loss.dim():
        for _ in range(loss.dim() - weight.dim()):
            weight = weight.unsqueeze(-1)
    elif weight.dim() > loss.dim():
        # Handle case where weight has trailing 1s (e.g., (B, 1, 1, 1) and loss is (B, H, W))
        weight = weight.view(weight.shape[0], *([1] * (loss.dim() - 1)))

    assert weight.dim() == loss.dim(), f"Weight dimension {weight.dim()} does not match loss dimension {loss.dim()}"
    assert weight.size(1) == 1 or weight.size(1) == loss.size(1), f"Weight size {weight.size(1)} does not match loss size {loss.size(1)}"
    loss = loss * weight

    if reduction == 'none':
        return loss
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'mean':
        # `loss` is already weighted. compute sum of weights.
        if weight.size(1) > 1:
            # weight is per-pixel, per-channel
            weight_sum = weight.sum()
        else:
            # weight is per-sample, broadcasted across C, H, W
            num_elements = reduce(mul, loss.shape[1:])
            weight_sum = weight.sum() * num_elements
        
        return loss.sum() / (weight_sum + 1e-8)


def weighted_loss(loss_func):
    """Create a weighted version of a given loss function.

    To use this decorator, the loss function must have the signature like
    `loss_func(pred, target, **kwargs)`. The function only needs to compute
    element-wise loss without any reduction. This decorator will add weight
    and reduction arguments to the function. The decorated function will have
    the signature like `loss_func(pred, target, weight=None, reduction='mean',
    **kwargs)`.

    :Example:

    >>> import torch
    >>> @weighted_loss
    >>> def l1_loss(pred, target):
    >>>     return (pred - target).abs()

    >>> pred = torch.Tensor([0, 2, 3])
    >>> target = torch.Tensor([1, 1, 1])
    >>> weight = torch.Tensor([1, 0, 1])

    >>> l1_loss(pred, target)
    tensor(1.3333)
    >>> l1_loss(pred, target, weight)
    tensor(1.5000)
    >>> l1_loss(pred, target, reduction='none')
    tensor([1., 1., 2.])
    >>> l1_loss(pred, target, weight, reduction='sum')
    tensor(3.)
    """

    @functools.wraps(loss_func)
    def wrapper(pred, target, weight=None, reduction='mean', **kwargs):
        # get element-wise loss
        loss = loss_func(pred, target, **kwargs)
        loss = weight_reduce_loss(loss, weight, reduction)
        return loss

    return wrapper

@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')

@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')

@weighted_loss
def charbonnier_loss(pred, target, eps=1e-3):
    return torch.sqrt((pred - target)**2 + eps**2)

@weighted_loss
def color_loss(pred, target):
    dot_product = (pred * target).sum(dim=1)
    norm_pred = torch.sqrt((pred * pred).sum(dim=1) + 1e-8)
    norm_target = torch.sqrt((target * target).sum(dim=1) + 1e-8)
    cos_theta = dot_product / (norm_pred * norm_target + 1e-8)
    cos_theta = torch.clamp(cos_theta, -1 + 1e-7, 1 - 1e-7)
    return torch.acos(cos_theta)


def gaussian(window_size,sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss/torch.sum(gauss)  


def create_window(window_size,channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)  
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def map_ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return (ssim_map).mean()
    else:
        return (ssim_map).mean(1).mean(1).mean(1)
