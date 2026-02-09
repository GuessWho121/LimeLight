import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class LOLDataset(Dataset):
    def __init__(self, root_dir, split='train'):
        # Map 'train' to 'our485' and 'val' to 'eval15' based on your image
        folder_name = 'our485' if split == 'train' else 'eval15'
        
        self.low_path = os.path.join(root_dir, folder_name, 'low')
        self.high_path = os.path.join(root_dir, folder_name, 'high')
        
        # Get list of images and sort them to ensure low and high match perfectly
        self.image_list = sorted(os.listdir(self.low_path))

        self.transform = transforms.Compose([
        transforms.Resize((256, 256)), # Set back to 256
        transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img_name = self.image_list[idx]
        
        low_img = Image.open(os.path.join(self.low_path, img_name)).convert("RGB")
        high_img = Image.open(os.path.join(self.high_path, img_name)).convert("RGB")

        return self.transform(low_img), self.transform(high_img)