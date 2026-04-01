import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class LOLDataset(Dataset):
    def __init__(self, root_dir, size=256):
        self.size = size
        self.low_dir = os.path.join(root_dir, 'low')
        self.high_dir = os.path.join(root_dir, 'high')
        
        low_files = set(os.listdir(self.low_dir))
        high_files = set(os.listdir(self.high_dir))
        self.file_names = sorted(list(low_files & high_files))
        
        self.transform = transforms.Compose([
            transforms.Resize((self.size, self.size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        low_path = os.path.join(self.low_dir, self.file_names[idx])
        high_path = os.path.join(self.high_dir, self.file_names[idx])

        try:
            low_img = Image.open(low_path).convert('RGB')
            high_img = Image.open(high_path).convert('RGB')
        except Exception as e:
            return self.__getitem__((idx + 1) % len(self))
        
        return self.transform(low_img), self.transform(high_img)