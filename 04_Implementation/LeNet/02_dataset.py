import torch
from torch.utils.data import DataLoader, Subset
import torchvision.datasets as datasets
import torchvision.transforms as transforms

# Hyperparameters
batch_size = 64
subset_ratio = 0.2 # 1/5 of the dataset

# Transforms
transform = transforms.Compose([
    transforms.Pad(2), # To make the MNIST dataset (28 x 28) applicable to LeNet
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

# Dataset
train_dataset = datasets.MNIST(root="dataset/", train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root="dataset/", train=False, transform=transform, download=True)

# Subset
generator = torch.Generator().manual_seed(42)
train_indices = torch.randperm(len(train_dataset), generator=generator)[:int(len(train_dataset) * subset_ratio)]
test_indices = torch.randperm(len(test_dataset), generator=generator)[:int(len(test_dataset) * subset_ratio)]

train_dataset = Subset(train_dataset, train_indices.tolist())
test_dataset = Subset(test_dataset, test_indices.tolist())

# Dataloaders
train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# Check
if __name__ == "__main__":
    images, labels = next(iter(train_dataloader))
    print(images.shape)
    print(labels.shape)
    print(len(train_dataset), len(test_dataset))