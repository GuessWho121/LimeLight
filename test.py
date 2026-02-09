import torch
import torchvision.transforms as transforms
from PIL import Image
from model import ResUNet
import os

# 1. Setup Device and Model
device = torch.device("cpu")
model = ResUNet().to(device)

# 2. Load your trained weights (Update 'epoch_5' as you progress)
checkpoint_path = 'checkpoints/resunet_256_epoch_5.pth'
if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    print(f"✅ Loaded checkpoint: {checkpoint_path}")
else:
    print("❌ Checkpoint not found! Wait for epoch 5 to finish.")
    exit()

# 3. Load a test image from your 'eval15' folder
test_img_path = 'data/lol_dataset/eval15/low/1.png' # Adjust filename as needed
image = Image.open(test_img_path).convert("RGB")
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])
input_tensor = transform(image).unsqueeze(0).to(device)

# 4. Enhance the image
with torch.no_grad():
    output = model(input_tensor)

# 5. Save the result
output_img = transforms.ToPILImage()(output.squeeze(0))
output_img.save('enhanced_result.png')
print("🚀 Enhancement complete! Check 'enhanced_result.png' in your folder.")