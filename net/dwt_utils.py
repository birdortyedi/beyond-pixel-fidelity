import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward, DWTInverse
from einops import rearrange


class DWTDownsample(nn.Module):
    """Downsamples the input using a 2D Discrete Wavelet Transform."""
    def __init__(self, in_ch, out_ch, wave='bior4.4', mode='periodization'):
        super().__init__()
        self.dwt = DWTForward(J=1, wave=wave, mode=mode)
        # DWT creates 4 sub-bands, so the channel count is multiplied by 4.
        self.conv = nn.Conv2d(in_ch * 4, out_ch, kernel_size=1, bias=False)
        self.prelu = nn.PReLU(out_ch)

    def forward(self, x):
        # Apply DWT, splitting the input into low-pass (Yl) and high-pass (Yh)
        Yl, Yh = self.dwt(x)

        # Reshape the high-pass coefficients from a list into a single tensor
        Yh = rearrange(Yh[0], 'b c d h w -> b (c d) h w')

        # Concatenate the low-pass and high-pass coefficients
        x = torch.cat([Yl, Yh], dim=1)
        
        # Adjust the channel dimension with a 1x1 convolution
        x = self.conv(x)
        x = self.prelu(x)
        return x


class IWTUpsample(nn.Module):
    """Upsamples the input using a 2D Inverse Wavelet Transform."""
    def __init__(self, in_ch, out_ch, wave='bior4.4', mode='periodization'):
        super().__init__()
        # Prepare the input channels for the IWT operation (which expects 4 sub-bands)
        self.conv_in = nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, bias=False)
        self.iwt = DWTInverse(wave=wave, mode=mode)
        
        # This convolution merges the upsampled features with the skip connection
        self.up = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, bias=False)
        self.prelu = nn.PReLU(out_ch)

    def forward(self, x, y):
        # Adjust input channels for IWT
        x = self.conv_in(x)

        # Split the tensor into low-pass (Yl) and high-pass (Yh) components
        C_out = x.shape[1] // 4
        Yl = x[:, :C_out]
        Yh = x[:, C_out:]
        Yh = rearrange(Yh, 'b (c d) h w -> b c d h w', d=3)
        
        # Apply Inverse DWT
        x = self.iwt((Yl, [Yh]))

        # Concatenate with the skip connection from the encoder
        x = torch.cat([x, y], dim=1)
        x = self.up(x)
        x = self.prelu(x)
        
        return x
