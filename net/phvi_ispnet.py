import torch
import torch.nn as nn
from net.transformer_utils import LayerNorm
from net.LCA import CAB, IEL, HV_LCA, I_LCA
from net.dwt_utils import DWTDownsample, IWTUpsample

class NPR_HVI(nn.Module):
    def __init__(self):
        super(NPR_HVI, self).__init__()
        self.density_k = torch.nn.Parameter(torch.full([1], 0.2))
        self.pi = 3.141592653589793

    def HVIT(self, img):
        eps = 1e-8
        device = img.device
        dtypes = img.dtype
        hue = torch.zeros(img.shape[0], img.shape[2], img.shape[3], device=device, dtype=dtypes)
        value = img.max(1)[0]
        img_min = img.min(1)[0]
        
        diff = value - img_min + eps
        
        mask2 = (img[:, 2] == value)
        mask1 = (img[:, 1] == value) & (~mask2)
        mask0 = (img[:, 0] == value) & (~mask1) & (~mask2)
        
        hue[mask2] = 4.0 + (img[:, 0][mask2] - img[:, 1][mask2]) / diff[mask2]
        hue[mask1] = 2.0 + (img[:, 2][mask1] - img[:, 0][mask1]) / diff[mask1]
        hue[mask0] = (0.0 + (img[:, 1][mask0] - img[:, 2][mask0]) / diff[mask0]) % 6

        hue[img_min == value] = 0.0
        hue = hue / 6.0

        saturation = (value - img_min) / (value + eps)
        saturation[value == 0] = 0

        hue = hue.unsqueeze(1)
        saturation = saturation.unsqueeze(1)
        value = value.unsqueeze(1)
        
        color_sensitive = ((value * 0.5 * self.pi).sin() + eps).pow(self.density_k)
        ch = (2.0 * self.pi * hue).cos()
        cv = (2.0 * self.pi * hue).sin()
        H = color_sensitive * saturation * ch
        V = color_sensitive * saturation * cv
        I = value
        return torch.cat([H, V, I], dim=1)

    def PHVIT(self, img):
        eps = 1e-4 # Larger epsilon to stabilize dark regions
        H, V, I = img[:, 0, :, :], img[:, 1, :, :], img[:, 2, :, :]
        
        H = torch.clamp(H, -1, 1)
        V = torch.clamp(V, -1, 1)
        I = torch.clamp(I, 0, 1)
        
        v = I.unsqueeze(1)
        color_sensitive = ((v * 0.5 * self.pi).sin() + 1e-8).pow(self.density_k)
        
        # Stability: limit amplification in extremely dark areas
        cs_safe = color_sensitive + eps 
        H = H.unsqueeze(1) / cs_safe
        V = V.unsqueeze(1) / cs_safe
        
        h = torch.atan2(V, H) / (2 * self.pi)
        h = h % 1
        s = torch.sqrt(H**2 + V**2 + 1e-12)
        
        s = torch.clamp(s, 0, 1)
        v = torch.clamp(v, 0, 1)
        
        hi = torch.floor(h * 6.0)
        f = h * 6.0 - hi
        p = v * (1. - s)
        q = v * (1. - (f * s))
        t = v * (1. - ((1. - f) * s))
        
        r = torch.zeros_like(h)
        g = torch.zeros_like(h)
        b = torch.zeros_like(h)
        
        hi = hi.long()
        r[hi==0], g[hi==0], b[hi==0] = v[hi==0], t[hi==0], p[hi==0]
        r[hi==1], g[hi==1], b[hi==1] = q[hi==1], v[hi==1], p[hi==1]
        r[hi==2], g[hi==2], b[hi==2] = p[hi==2], v[hi==2], t[hi==2]
        r[hi==3], g[hi==3], b[hi==3] = p[hi==3], q[hi==3], v[hi==3]
        r[hi==4], g[hi==4], b[hi==4] = t[hi==4], p[hi==4], v[hi==4]
        r[hi==5], g[hi==5], b[hi==5] = v[hi==5], p[hi==5], q[hi==5]
                
        return torch.cat([r, g, b], dim=1)

class RGGBtoFeatures(nn.Module):
    def __init__(self, in_channels=4, out_channels=3):
        super(RGGBtoFeatures, self).__init__()
        feature_dim = 32
        self.conv_in = nn.Conv2d(in_channels, feature_dim, kernel_size=3, padding=1, bias=False)
        self.norm_in = LayerNorm(feature_dim)
        self.activation = nn.GELU()
        self.residual_block = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, bias=False),
            LayerNorm(feature_dim),
            nn.GELU(),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1, bias=False),
            LayerNorm(feature_dim)
        )
        self.conv_out = nn.Conv2d(feature_dim, out_channels, kernel_size=1)
        self.final_activation = nn.Hardtanh(min_val=0.0, max_val=1.0)

    def forward(self, x):
        x_identity = self.conv_in(x)
        x_res = self.residual_block(self.activation(self.norm_in(x_identity)))
        x = self.activation(x_identity + x_res)
        x = self.conv_out(x)
        return self.final_activation(x)

class PHVIISPNet(nn.Module):
    """pHVI-ISPNet: RAW (packed RGGB) to sRGB night photography rendering on the HVI color space.
    Built on HVI-CIDNet (Yan et al., CVPR 2025) with an RGGB-to-Features stem and DWT/IDWT feature propagation.
    forward(x) returns (rgb, rgb_from_rggb)."""
    def __init__(self, channels=[32, 32, 64, 128], heads=[2, 4, 8, 8, 4, 2]):
        super(PHVIISPNet, self).__init__()
        self.rggb_to_features = RGGBtoFeatures(in_channels=4, out_channels=3)        
        [ch1, ch2, ch3, ch4] = channels
        
        # HV_ways
        self.HVE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False))
        self.HVE_block1 = DWTDownsample(ch1, ch2)
        self.HVE_block2 = DWTDownsample(ch2, ch3)
        self.HVE_block3 = DWTDownsample(ch3, ch4)
        self.HVD_block3 = IWTUpsample(ch4, ch3)
        self.HVD_block2 = IWTUpsample(ch3, ch2)
        self.HVD_block1 = IWTUpsample(ch2, ch1)
        self.HVD_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False))
        
        # I_ways
        self.IE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(1, ch1, 3, stride=1, padding=0, bias=False))
        self.IE_block1 = DWTDownsample(ch1, ch2)    
        self.IE_block2 = DWTDownsample(ch2, ch3)
        self.IE_block3 = DWTDownsample(ch3, ch4)
        self.ID_block3 = IWTUpsample(ch4, ch3)
        self.ID_block2 = IWTUpsample(ch3, ch2)
        self.ID_block1 = IWTUpsample(ch2, ch1)
        self.ID_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False))
        
        self.HV_LCA1 = HV_LCA(ch2, heads[0])
        self.HV_LCA2 = HV_LCA(ch3, heads[1])
        self.HV_LCA3 = HV_LCA(ch4, heads[2])
        self.HV_LCA4 = HV_LCA(ch4, heads[3])
        self.HV_LCA5 = HV_LCA(ch3, heads[4])
        self.HV_LCA6 = HV_LCA(ch2, heads[5])
        
        self.I_LCA1 = I_LCA(ch2, heads[0])
        self.I_LCA2 = I_LCA(ch3, heads[1])
        self.I_LCA3 = I_LCA(ch4, heads[2])
        self.I_LCA4 = I_LCA(ch4, heads[3])
        self.I_LCA5 = I_LCA(ch3, heads[4])
        self.I_LCA6 = I_LCA(ch2, heads[5])

        self.trans = NPR_HVI()
        
    def forward(self, x):
        rgb_from_rggb = self.rggb_to_features(x)
        hvi = self.trans.HVIT(rgb_from_rggb)
        i = hvi[:, 2, :, :].unsqueeze(1)

        i_enc0, hv_0 = self.IE_block0(i), self.HVE_block0(hvi)
        i_enc1, hv_1 = self.IE_block1(i_enc0), self.HVE_block1(hv_0)
        
        i_enc2, hv_2 = self.I_LCA1(i_enc1, hv_1), self.HV_LCA1(hv_1, i_enc1)
        i_jump2, hv_jump2 = i_enc2, hv_2
        i_enc2, hv_2 = self.IE_block2(i_enc2), self.HVE_block2(hv_2)
        
        i_enc3, hv_3 = self.I_LCA2(i_enc2, hv_2), self.HV_LCA2(hv_2, i_enc2)
        i_jump3, hv_jump3 = i_enc3, hv_3
        i_enc3, hv_3 = self.IE_block3(i_enc3), self.HVE_block3(hv_3)
        
        i_enc4, hv_4 = self.I_LCA3(i_enc3, hv_3), self.HV_LCA3(hv_3, i_enc3)
        i_dec4, hv_4 = self.I_LCA4(i_enc4, hv_4), self.HV_LCA4(hv_4, i_enc4)
        
        hv_3 = self.HVD_block3(hv_4, hv_jump3)
        i_dec3 = self.ID_block3(i_dec4, i_jump3)

        i_dec2, hv_2 = self.I_LCA5(i_dec3, hv_3), self.HV_LCA5(hv_3, i_dec3)
        hv_2 = self.HVD_block2(hv_2, hv_jump2)
        i_dec2 = self.ID_block2(i_dec2, i_jump2)
        
        i_dec1, hv_1 = self.I_LCA6(i_dec2, hv_2), self.HV_LCA6(hv_2, i_dec2)
        i_dec0 = self.ID_block0(self.ID_block1(i_dec1, i_enc0))
        hv_0 = self.HVD_block0(self.HVD_block1(hv_1, hv_0))
        
        output_hvi = torch.cat([hv_0, i_dec0], dim=1) + hvi
        return self.trans.PHVIT(output_hvi), rgb_from_rggb


CIDNet_NPR = PHVIISPNet  # name used in the training code that produced the released weights
