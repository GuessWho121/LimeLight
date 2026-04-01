import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        hidden = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, in_channels), nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        return x * self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)

class ResBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        groups = min(8, in_channels)
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, in_channels)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=2, dilation=2)
        self.attention = ChannelAttention(in_channels)
    def forward(self, x):
        out = self.conv2(F.relu(self.norm2(self.conv1(F.relu(self.norm1(x))))))
        return self.attention(out) + x

class ResUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Conv2d(3, 64, 3, padding=1)
        self.res1 = ResBlock(64)
        self.enc2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.res2 = ResBlock(128)
        self.bottleneck = ResBlock(128)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1)
        )
        self.res3 = ResBlock(64)
        self.final = nn.Conv2d(64, 3, 3, padding=1)
    def forward(self, x):
        e1 = self.res1(F.relu(self.enc1(x)))
        b = self.bottleneck(self.res2(F.relu(self.enc2(e1))))
        return torch.clamp(x + self.final(self.res3(self.up1(b)) + e1), 0.0, 1.0)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        def block(in_f, out_f, stride=2):
            return nn.Sequential(
                nn.Conv2d(in_f, out_f, 4, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_f),
                nn.LeakyReLU(0.2, inplace=True)
            )
        self.model = nn.Sequential(
            block(3, 64), block(64, 128), block(128, 256),
            block(256, 512, stride=1),
            nn.Conv2d(512, 1, 4, padding=1)
        )
    def forward(self, x): return self.model(x)