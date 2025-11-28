import torch
import torch.nn as nn
from .wtconv import WTConv2d

class WMG(nn.Module):
    def __init__(self, rchannel=1, dchannel=3, wmchannel=30, h=1, w=1):
        super(WMG, self).__init__()
        self.wmchannel = wmchannel
        self.conv_r1 = nn.Sequential(nn.Conv2d(rchannel, dchannel, 1, 1, 0), nn.BatchNorm2d(dchannel), nn.ReLU())
        self.conv_d1 = nn.Sequential(nn.Conv2d(dchannel, dchannel, 1, 1, 0), nn.BatchNorm2d(dchannel), nn.ReLU())

        self.conv_c1 = nn.Sequential(nn.Conv2d(2*dchannel, dchannel, 3, 1, 1), nn.BatchNorm2d(dchannel), nn.ReLU())
        self.conv_c2 = nn.Sequential(nn.Conv2d(dchannel, 1, 3, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.ful = torch.ones([1,1,h,w],requires_grad=False)
        self.multiplier = torch.ones([1,self.wmchannel,h,w],requires_grad=False)
        for i in range(self.wmchannel):
            self.multiplier[:,i,:,:]*=i        

    def forward(self, image, depth):
        Fi = self.conv_r1(image)
        Fd = self.conv_d1(depth)
        WMcat = torch.cat([Fi, Fd], dim=1)
        WMconv1 = self.conv_c1(WMcat)
        WM = self.conv_c2(WMconv1)
        
        if self.ful.device != image.device :#self.ful.shape[1]>1:
            self.ful=self.ful.to(image.device)
            self.multiplier=self.multiplier.to(image.device)
        totaldiff = self.ful - WM
        stride = totaldiff / (self.wmchannel-1)        

        diffcube = stride*self.multiplier
        WMcube = self.ful - diffcube

        return Fi, Fd, WMcube