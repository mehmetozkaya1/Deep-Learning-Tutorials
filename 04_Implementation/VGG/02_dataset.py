import torch
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms

# Hyperparameters
BATCH_SIZE = 64

# Transforms
train_transform = transforms.Compose([  
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))
])

# Dataset
train_dataset = datasets.CIFAR10(root="dataset/", train=True, transform=train_transform, download=True)
test_dataset = datasets.CIFAR10(root="dataset/", train=False, transform=test_transform, download=True)

# Dataloaders
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Check
if __name__ == "__main__":
    images, labels = next(iter(train_loader))
    print(images.shape)
    print(labels.shape)
    print(len(train_dataset), len(test_dataset))