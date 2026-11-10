def _evaluate(loader, model):
        model.eval()
        total_loss, num_correct, num_samples = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)

                with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16):
                    scores = model(images)
                    total_loss += criterion(scores, labels).item() * labels.size(0)
                
                num_correct += (scores.argmax(dim =1) == labels).sum().item()
                num_samples += labels.size(0)

        model.train()
        return total_loss / num_samples, num_correct / num_samples

if __name__ == "__main__":
    import argparse
    import importlib
    import json
    import os
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from tqdm import tqdm

    ResNet = importlib.import_module("01_ResNet").ResNet
    Block = importlib.import_module("01_ResNet").Block
    data = importlib.import_module("02_dataset")
    train_loader = data.train_dataloader
    test_loader = data.test_dataloader

    # Mode: python 03_train.py (from scratch) | python 03_train.py --finetune (ImageNet weights)
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetune", action="store_true", help="Start from torchvision's ImageNet weights")
    args = parser.parse_args()

    # Hyperparameters
    if args.finetune:
        learning_rate = 1e-4   # Small LR so the pretrained weights are not destroyed
        num_epochs = 5
        suffix = "_finetuned"
    else:
        learning_rate = 1e-3
        num_epochs = 5
        suffix = ""

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model, Loss and Optimizer
    if args.finetune:
        import torchvision

        model = ResNet(Block, [3, 4, 6, 3], image_channels=3, num_classes=1000)

        # Load ImageNet weights (torchvision names the shortcut "downsample", ours is "identity_downsample")
        tv_weights = torchvision.models.resnet50(weights="IMAGENET1K_V1").state_dict()
        tv_weights = {k.replace("downsample", "identity_downsample"): v for k, v in tv_weights.items()}
        model.load_state_dict(tv_weights, strict=False)   # Only our conv biases are missing

        # Torchvision convs have no bias, zero ours so the BatchNorm running statistics stay valid
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, nn.Conv2d) and m.bias is not None:
                    m.bias.zero_()

        # Replace the 1000-class ImageNet head with a 10-class one
        model.fc = nn.Linear(512 * 4, 10)
    else:
        model = ResNet(Block, [3, 4, 6, 3], image_channels=3, num_classes=10)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = learning_rate)
    scaler = torch.GradScaler(device)

    print(f"Mode: {'fine-tune (ImageNet weights)' if args.finetune else 'from scratch'}")
    print(f"Device: {device}")
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters())}")

    # History
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    # Training Loop
    for epoch in range(num_epochs):
        model.train()
        running_loss, num_correct, num_samples = 0.0, 0, 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)

            # Forward
            with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16):
                scores = model(images)
                loss = criterion(scores, labels)

            # Backward
            optimizer.zero_grad()
            scaler.scale(loss).backward()

            # Update
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            num_correct += (scores.argmax(dim=1) == labels).sum().item()
            num_samples += labels.size(0)

            loop.set_postfix(loss=f"{loss.item():.4f}", acc=f"{num_correct / num_samples * 100:.2f}%")

        train_loss = running_loss / num_samples
        train_acc = num_correct / num_samples
        test_loss, test_acc = _evaluate(test_loader, model)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch [{epoch + 1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | "
        f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc * 100:.2f}%")

    # Save model and history
    os.makedirs("trained_model", exist_ok=True)
    torch.save(model.state_dict(), f"trained_model/resnet_imagewoof{suffix}.pth")

    with open(f"trained_model/history{suffix}.json", "w") as f:
        json.dump(history, f, indent=4)

    print(f"Model and history saved to trained_model/ (resnet_imagewoof{suffix}.pth, history{suffix}.json)")