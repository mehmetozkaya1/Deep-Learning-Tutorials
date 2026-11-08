import os
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms

# Hyperparameters
batch_size = 64
dataset_exists = os.path.exists("dataset/imagenette2-160")

# Transforms
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

# Dataset
train_dataset = datasets.Imagenette(root="dataset/", split="train", size="160px", download=not dataset_exists, transform=train_transform)
test_dataset = datasets.Imagenette(root="dataset/", split="val", size="160px", download=False, transform=test_transform)

# Dataloaders
train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

# Check
if __name__ == "__main__":
    images, labels = next(iter(train_dataloader))
    print(images.shape)
    print(labels.shape)
    print(len(train_dataset), len(test_dataset))