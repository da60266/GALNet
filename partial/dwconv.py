import torch
import torch.nn as nn


class DWConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0, bias=True, dilation=1):
        super(DWConv2d, self).__init__()

        self.base_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding, stride=1, dilation=dilation, groups=in_channels, bias=bias)
        self.base_pointwiseconv = nn.Conv2d(in_channels, out_channels, 1, padding=0, stride=1, dilation=1, groups=1, bias=bias)


    def forward(self, x):
        x = self.base_pointwiseconv(self.base_conv(x))
        return x