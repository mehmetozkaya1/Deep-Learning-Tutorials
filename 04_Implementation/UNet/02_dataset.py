import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.datasets as datasets
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

# Oxford-IIIT Pet: 37 cat & dog breeds, every image has a pixel-level "trimap" mask
# trainval: 3680 images, test: 3669 images (~800 MB download)
# Trimap values: 1 = pet, 2 = background, 3 = border around the pet
# We turn it into a binary task: pet (1 and 3) vs background (2)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")   # Next to this file, whatever the working directory

# Hyperparameters
IMAGE_SIZE = 256
batch_size = 16

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class PetSegmentation(Dataset):
    def __init__(self, split, train):
        self.base = datasets.OxfordIIITPet(ROOT, split=split, target_types="segmentation", download=True)
        self.train = train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        image, mask = self.base[idx]   # Both are PIL images

        # Image and mask must get exactly the same geometric transform
        image = TF.resize(image, [IMAGE_SIZE, IMAGE_SIZE])
        mask = TF.resize(mask, [IMAGE_SIZE, IMAGE_SIZE], interpolation=InterpolationMode.NEAREST)   # Nearest: keep labels as 1/2/3, no blending

        if self.train and random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        image = TF.normalize(TF.to_tensor(image), MEAN, STD)                    # (3, H, W)
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))                # (H, W) with values 1/2/3
        mask = (mask != 2).float().unsqueeze(0)                                 # (1, H, W): 1 = pet, 0 = background
        return image, mask


# Dataset
train_dataset = PetSegmentation("trainval", train=True)
test_dataset = PetSegmentation("test", train=False)

# Dataloaders
train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)
test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True, persistent_workers=True)

# Check
if __name__ == "__main__":
    images, masks = next(iter(train_dataloader))
    print(images.shape)
    print(masks.shape, masks.unique())
    print(len(train_dataset), len(test_dataset))
    print(f"Pet pixel ratio in batch: {masks.mean().item():.3f}")
