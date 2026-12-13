import os
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision.datasets.utils import download_and_extract_archive

# Imagewoof: 10 dog breeds from ImageNet (harder, fine-grained sibling of Imagenette)
# ~9k train / ~3.9k val images, shortest side resized to 160px (~90 MB download)
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")   # Next to this file, whatever the working directory
DATA_DIR = os.path.join(ROOT, "imagewoof2-160")

# Folder names are WordNet IDs, map them to readable breed names
WNID_TO_NAME = {
    "n02086240": "Shih-Tzu",
    "n02087394": "Rhodesian ridgeback",
    "n02088364": "Beagle",
    "n02089973": "English foxhound",
    "n02093754": "Border terrier",
    "n02096294": "Australian terrier",
    "n02099601": "Golden retriever",
    "n02105641": "Old English sheepdog",
    "n02111889": "Samoyed",
    "n02115641": "Dingo",
}

# Hyperparameters
batch_size = 64

# Download (only once)
if not os.path.exists(DATA_DIR):
    download_and_extract_archive(URL, download_root=ROOT)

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
train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transform)
test_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=test_transform)
class_names = [WNID_TO_NAME[wnid] for wnid in train_dataset.classes]   # ImageFolder sorts folders, so index order is kept

# Dataloaders
train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)
test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True, persistent_workers=True)

# Check
if __name__ == "__main__":
    images, labels = next(iter(train_dataloader))
    print(images.shape)
    print(labels.shape)
    print(len(train_dataset), len(test_dataset))
    print(class_names)
