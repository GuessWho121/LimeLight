import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from pytorch_msssim import ms_ssim

class RGBHybridLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features[:12].to(device).eval()
        for p in self.vgg.parameters(): p.requires_grad = False

    def forward(self, out, target, epoch):
        loss_l1 = self.l1(out, target)
        diff_h = torch.abs(out[:, :, 1:, :] - out[:, :, :-1, :])
        diff_w = torch.abs(out[:, :, :, 1:] - out[:, :, :, :-1])
        tv_loss = torch.mean(diff_h) + torch.mean(diff_w)
        
        alpha = min(1.0, (epoch - 5) / 15.0) if epoch >= 5 else 0
        loss_ssim = 1.0 - ms_ssim(out, target, data_range=1.0)
        loss_vgg = F.mse_loss(self.vgg(out), self.vgg(target))
        return loss_l1 + alpha * (0.02 * loss_ssim + 0.002 * loss_vgg) + (1e-5 * tv_loss)