import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from pytorch_msssim import ms_ssim
import os

# --- Tracking Point ---
print("--- LimeLight LITE Training Engine (Stability Mode) ---")
from dataset import LOLDataset
from model import ResUNet

# --- Optimized Loss Components ---
class CharbonnierLoss(nn.Module):
    def __init__(self, epsilon=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = epsilon**2
    def forward(self, x, y):
        return torch.mean(torch.sqrt((x - y)**2 + self.eps))

class EdgeLoss(nn.Module):
    def __init__(self):
        super(EdgeLoss, self).__init__()
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('weight_x', kernel_x)
        self.register_buffer('weight_y', kernel_y)
    def forward(self, x, y):
        x_g = torch.mean(x, dim=1, keepdim=True)
        y_g = torch.mean(y, dim=1, keepdim=True)
        grad_x = F.conv2d(x_g, self.weight_x, padding=1)
        grad_y = F.conv2d(x_g, self.weight_y, padding=1)
        target_x = F.conv2d(y_g, self.weight_x, padding=1)
        target_y = F.conv2d(y_g, self.weight_y, padding=1)
        return F.l1_loss(torch.abs(grad_x)+torch.abs(grad_y), torch.abs(target_x)+torch.abs(target_y))

class CompositeLoss(nn.Module):
    def __init__(self):
        super(CompositeLoss, self).__init__()
        self.charbonnier = CharbonnierLoss()
        self.edge = EdgeLoss()
        # Perceptual Loss is bypassed for initial stability
    def forward(self, output, target):
        l_char = self.charbonnier(output, target)
        l_msssim = 1 - ms_ssim(output, target, data_range=1.0)
        l_edge = self.edge(output, target)
        # Weighting: Denoising (1.0) + Structure (0.5) + Sharpness (0.1)
        return (1.0 * l_char) + (0.5 * l_msssim) + (0.1 * l_edge)

# --- Training Logic ---
DEVICE = torch.device("cpu")
print(f"Running on: {DEVICE} (Intel i5-12500H)")

# Batch Size 1 is safest for 8GB-16GB RAM setups
BATCH_SIZE = 1 
dataset = LOLDataset(root_dir='data/lol_dataset', split='train')
train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

model = ResUNet().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = CompositeLoss().to(DEVICE)

os.makedirs('checkpoints', exist_ok=True)

print(f"\n🚀 LITE Training Started. Total Batches: {len(train_loader)}")

for epoch in range(50):
    model.train()
    running_loss = 0.0
    
    for i, (low, high) in enumerate(train_loader):
        low, high = low.to(DEVICE), high.to(DEVICE)
        
        optimizer.zero_grad()
        output = model(low)
        loss = criterion(output, high)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        if i % 10 == 0:
            print(f"Epoch [{epoch+1}/50] | Batch [{i}/{len(train_loader)}] | Loss: {loss.item():.4f}")

    avg_loss = running_loss / len(train_loader)
    print(f"===> Epoch {epoch+1} Complete | Avg Loss: {avg_loss:.4f}")
    
    if (epoch + 1) % 5 == 0:
        torch.save(model.state_dict(), f'checkpoints/resunet_lite_epoch_{epoch+1}.pth')