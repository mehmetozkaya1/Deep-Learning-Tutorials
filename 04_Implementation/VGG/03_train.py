import importlib
import json
import os
import torch
import torch.nn as nn
import torch.optim as optim

VGG = importlib.import_module("01_VGG").VGG
VGG16 = importlib.import_module("01_VGG").VGG16
data = importlib.import_module("02_dataset")
train_dataloader = data.train_loader
test_dataloader = data.test_loader

# Hyperparameters
learning_rate = 1e-3
num_epochs = 20

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model, Loss and Optimizer
model = VGG(VGG16, in_channels=3, num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

print(f"Device: {device}")
print(f"Total Parameters: {sum(p.numel() for p in model.parameters())}")

def _evaluate(loader, model):
    model.eval()
    total_loss, num_correct, num_samples = 0.0, 0.0, 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            scores = model(images)
            total_loss += criterion(scores, labels).item() * labels.size(0)
            num_correct += (scores.argmax(dim=1) == labels).sum().item()
            num_samples += labels.size(0)

    model.train()
    return total_loss / num_samples, num_correct / num_samples       

# History
history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

# Training loop
for epoch in range(num_epochs):
    model.train()
    running_loss, num_correct, num_samples = 0.0, 0, 0

    for images, labels in train_dataloader:
        images = images.to(device)
        labels = labels.to(device)

        # Forward
        scores = model(images)
        loss = criterion(scores, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # Update
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        num_correct += (scores.argmax(dim=1) == labels).sum().item()
        num_samples += labels.size(0)

    train_loss = running_loss / num_samples
    train_acc = num_correct / num_samples
    test_loss, test_acc = _evaluate(test_dataloader, model)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)

    print(f"Epoch [{epoch + 1}/{num_epochs}] "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | "
          f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc * 100:.2f}%")

# Save model and history
os.makedirs("trained_model", exist_ok=True)
torch.save(model.state_dict(), "trained_model/vgg_cifar10.pth")

with open("trained_model/history.json", "w") as f:
    json.dump(history, f, indent=4)

print("Model and history saved to trained_model/")