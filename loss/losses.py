import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.color import rgb_to_lab

from loss.vgg_arch import VGGFeatureExtractor, Registry
from loss.loss_utils import *
from loss.delta_e import delta_e_2000


_reduction_modes = ['none', 'mean', 'sum']

class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)
        
        
class CharbonnierLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * charbonnier_loss(pred, target, weight, eps=self.eps, reduction=self.reduction)


class ColorLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(ColorLoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * color_loss(pred, target, weight, reduction=self.reduction)
        
        
        
class EdgeLoss(nn.Module):
    def __init__(self,loss_weight=1.0, reduction='mean'):
        super(EdgeLoss, self).__init__()
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        self.kernel = torch.matmul(k.t(),k).unsqueeze(0).repeat(3,1,1,1).cuda()

        self.weight = loss_weight
        
    def conv_gauss(self, img):
        n_channels, _, kw, kh = self.kernel.shape
        img = F.pad(img, (kw//2, kh//2, kw//2, kh//2), mode='replicate')
        return F.conv2d(img, self.kernel, groups=n_channels)

    def laplacian_kernel(self, current):
        filtered    = self.conv_gauss(current)
        down        = filtered[:,:,::2,::2]
        new_filter  = torch.zeros_like(filtered)
        new_filter[:,:,::2,::2] = down*4
        filtered    = self.conv_gauss(new_filter)
        diff = current - filtered
        return diff

    def forward(self, x, y, weight=None):
        loss = mse_loss(self.laplacian_kernel(x), self.laplacian_kernel(y), weight=weight)
        return loss*self.weight


class PerceptualLoss(nn.Module):
    """Perceptual loss with commonly used style loss.

    Args:
        layer_weights (dict): The weight for each layer of vgg feature.
            Here is an example: {'conv5_4': 1.}, which means the conv5_4
            feature layer (before relu5_4) will be extracted with weight
            1.0 in calculting losses.
        vgg_type (str): The type of vgg network used as feature extractor.
            Default: 'vgg19'.
        use_input_norm (bool):  If True, normalize the input image in vgg.
            Default: True.
        range_norm (bool): If True, norm images with range [-1, 1] to [0, 1].
            Default: False.
        perceptual_weight (float): If `perceptual_weight > 0`, the perceptual
            loss will be calculated and the loss will multiplied by the
            weight. Default: 1.0.
        style_weight (float): If `style_weight > 0`, the style loss will be
            calculated and the loss will multiplied by the weight.
            Default: 0.
        criterion (str): Criterion used for perceptual loss. Default: 'l1'.
    """

    def __init__(self,
                 layer_weights,
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=True,
                 perceptual_weight=1.0,
                 style_weight=0.,
                 criterion='l1'):
        super(PerceptualLoss, self).__init__()
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm)

        self.criterion_type = criterion
        if self.criterion_type == 'l1':
            self.criterion = l1_loss
        elif self.criterion_type == 'l2':
            self.criterion = mse_loss
        elif self.criterion_type == 'mse':
            self.criterion = mse_loss
        elif self.criterion_type == 'fro':
            self.criterion = None
        else:
            raise NotImplementedError(f'{criterion} criterion has not been supported.')

    def forward(self, x, gt, weight=None):
        """Forward function.

        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: Forward results.
        """
        # extract vgg features
        self.vgg.to(x.device)
        x_features = self.vgg(x)
        with torch.no_grad():
            gt_features = self.vgg(gt.detach())

        # calculate perceptual loss
        if self.perceptual_weight > 0:
            percep_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    percep_loss += torch.norm(x_features[k] - gt_features[k], p='fro') * self.layer_weights[k]
                else:
                    percep_loss += self.criterion(x_features[k], gt_features[k], weight=weight) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight
        else:
            percep_loss = None

        # calculate style loss
        if self.style_weight > 0:
            style_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    style_loss += torch.norm(self._gram_mat(x_features[k]) - self._gram_mat(gt_features[k]), p='fro') * self.layer_weights[k]
                else:
                    style_loss += self.criterion(self._gram_mat(x_features[k]), self._gram_mat(gt_features[k]), weight=weight) * self.layer_weights[k]
            style_loss *= self.style_weight
        else:
            style_loss = None

        return percep_loss, style_loss


class EFDMLoss(nn.Module):
    """EFDM loss implemented with a configurable VGG extractor.

    Args:
        layer_weights (dict): The weight for each layer of vgg feature.
            Example: {'relu3_1': 1.0, 'relu4_1': 1.0}.
        vgg_type (str): The type of vgg network used as a feature extractor.
            Default: 'vgg19'.
        use_input_norm (bool): If True, normalize the input image in vgg.
            Default: True.
        range_norm (bool): If True, norm images with range [-1, 1] to [0, 1].
            This is important if your images are not in the [0, 1] range.
            Default: True.
        efdm_weight (float): The overall weight for the EFDM loss.
            Default: 1.0.
        criterion (str): Criterion used for comparing the sorted distributions.
            Options: 'l1' or 'mse'. Default: 'mse'.
    """

    def __init__(self,
                 layer_weights,
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=True,
                 efdm_weight=1.0,
                 criterion='mse'):
        super(EFDMLoss, self).__init__()
        self.efdm_weight = efdm_weight
        self.layer_weights = layer_weights
        
        # Instantiate the VGG feature extractor with the specified layers
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm)

        # Set up the criterion for comparing the sorted feature distributions
        if criterion == 'l1':
            self.criterion = l1_loss
        elif criterion == 'mse':
            self.criterion = mse_loss
        else:
            raise NotImplementedError(f"Criterion '{criterion}' is not supported for EFDMLoss.")

    def forward(self, x, gt, weight=None):
        """
        Forward function for EFDM loss.

        Args:
            x (Tensor): Input tensor (e.g., predicted image) with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: The calculated EFDM loss.
        """
        # Extract VGG features for both input and ground truth
        x_features = self.vgg(x)
        gt_features = self.vgg(gt.detach())

        # Calculate the EFDM loss
        efdm_loss = 0
        for k in self.layer_weights.keys():
            pred_feat = x_features[k]
            target_feat = gt_features[k]

            # Flatten the feature maps to (B, C, H*W)
            pred_feat_flat = pred_feat.view(pred_feat.shape[0], pred_feat.shape[1], -1)
            target_feat_flat = target_feat.view(target_feat.shape[0], target_feat.shape[1], -1)

            # Sort the activations along the spatial dimension
            pred_feat_sorted, _ = torch.sort(pred_feat_flat, dim=2)
            target_feat_sorted, _ = torch.sort(target_feat_flat, dim=2)

            # Calculate the loss for this layer
            if weight is not None and weight.dim() > pred_feat_sorted.dim():
                weight = weight.view(weight.size(0), weight.size(1), -1)
            layer_loss = self.criterion(pred_feat_sorted, target_feat_sorted, weight=weight)
            
            # Apply the specific weight for this layer
            efdm_loss += layer_loss * self.layer_weights[k]

        # Apply the overall weight for the final EFDM loss
        efdm_loss *= self.efdm_weight

        return efdm_loss


class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True, weight=1.):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)
        self.weight = weight

    def forward(self, img1, img2, weight=None):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel

        return (1. - map_ssim(img1, img2, window, self.window_size, channel, self.size_average)) * self.weight


class DeltaE2000Loss(nn.Module):
    """
    Wrapper for the torch-fidelity CIEDE2000 implementation.
    This loss handles RGB to LAB conversion and then calls the stable
    ciede2000 function.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=10.0, reduction='mean'):
        super().__init__()
        
        if reduction not in _reduction_modes:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, **kwargs):
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)

        lab_pred = rgb_to_lab(pred)
        lab_target = rgb_to_lab(target)

        delta_e = delta_e_2000(lab_pred, lab_target)

        if self.reduction == 'mean':
            loss = delta_e.mean()
        elif self.reduction == 'sum':
            loss = delta_e.sum()
        else: # 'none'
            loss = delta_e

        return self.loss_weight * loss / 100.0



