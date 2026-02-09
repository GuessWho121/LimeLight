import torch
import torch.nn as nn

# --- The Building Block ---
class ResidualBlock(nn.Module):
    """
    This block helps the model learn the difference (residual) 
    between the noisy and clean image rather than starting from scratch.
    """
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # The 'Shortcut' connection: adds original input to the filtered output
        return self.relu(x + self.conv_block(x))

# --- The Full Network ---
class ResUNet(nn.Module):
    def __init__(self):
        super(ResUNet, self).__init__()

        # Encoder (Downsampling)
        self.enc1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.res1 = ResidualBlock(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck (The deepest part of the 'U')
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            ResidualBlock(128)
        )

        # Decoder (Upsampling)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.res2 = ResidualBlock(64)
        
        # Final Output Layer (3 channels for RGB)
        self.final_conv = nn.Conv2d(64, 3, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid() # Keeps pixel values between 0 and 1

    def forward(self, x):
        # 1. Downward Path
        x1 = self.res1(self.enc1(x))
        p1 = self.pool1(x1)

        # 2. Deepest part
        b = self.bottleneck(p1)

        # 3. Upward Path
        u1 = self.up1(b)
        
        # 4. Skip Connection: Combine deep features with high-res encoder features
        # This is what keeps the 'Structure' sharp!
        out = self.res2(u1 + x1) 
        
        return self.sigmoid(self.final_conv(out))

# --- Hardware Setup ---
def get_device():
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")

if __name__ == "__main__":
    # Test if the model works
    device = get_device()
    model = ResUNet().to(device)
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    output = model(dummy_input)
    print(f"Model successfully initialized on: {device}")
    print(f"Output shape: {output.shape}") # Should be [1, 3, 256, 256]