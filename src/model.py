"""
UNet model architecture for medical image segmentation.
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Double convolution block used in UNet."""
    
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    """
    2D U-Net architecture for medical image segmentation.
    
    Args:
        n_classes (int): Number of output classes (default: 1 for binary segmentation)
    """
    
    def __init__(self, n_classes=1):
        super().__init__()
        # Encoder
        self.d1 = DoubleConv(1, 64)
        self.p1 = nn.MaxPool2d(2)
        self.d2 = DoubleConv(64, 128)
        self.p2 = nn.MaxPool2d(2)
        self.d3 = DoubleConv(128, 256)

        # Decoder
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.c3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.c2 = DoubleConv(128, 64)

        self.final = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        # Encoder
        c1 = self.d1(x)
        p1 = self.p1(c1)
        c2 = self.d2(p1)
        p2 = self.p2(c2)
        c3 = self.d3(p2)

        # Decoder
        u3 = self.up3(c3)
        u3 = torch.cat([u3, c2], dim=1)
        u3 = self.c3(u3)

        u2 = self.up2(u3)
        u2 = torch.cat([u2, c1], dim=1)
        u2 = self.c2(u2)

        out = self.final(u2)
        return out
