import torch
import torch.nn as nn


# Dice loss: 1 - overlap between predicted and true mask, directly optimizes what we measure
class DiceLoss(nn.Module):
    def forward(self, logits, targets, eps=1e-6):
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        return 1 - ((2 * intersection + eps) / (union + eps)).mean()


# Pixel accuracy, Dice and IoU summed over a batch (prediction = sigmoid > 0.5)
def segmentation_stats(logits, targets):
    preds = (logits > 0).float()   # sigmoid(x) > 0.5  <=>  x > 0
    intersection = (preds * targets).sum().item()
    pred_sum = preds.sum().item()
    target_sum = targets.sum().item()
    correct = (preds == targets).sum().item()
    return correct, intersection, pred_sum, target_sum


def _evaluate(loader, model):
    model.eval()
    total_loss, num_samples = 0.0, 0
    correct, intersection, pred_sum, target_sum, num_pixels = 0, 0, 0, 0, 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16):
                logits = model(images)
                loss = bce(logits, masks) + dice(logits.float(), masks)

            total_loss += loss.item() * images.size(0)
            num_samples += images.size(0)

            c, i, p, t = segmentation_stats(logits, masks)
            correct += c
            intersection += i
            pred_sum += p
            target_sum += t
            num_pixels += masks.numel()

    model.train()
    pixel_acc = correct / num_pixels
    dice_score = 2 * intersection / (pred_sum + target_sum)
    iou = intersection / (pred_sum + target_sum - intersection)
    return total_loss / num_samples, pixel_acc, dice_score, iou


if __name__ == "__main__":
    import importlib
    import json
    import os
    import torch.optim as optim
    from tqdm import tqdm

    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # trained_model/ is saved next to this file
    UNet = importlib.import_module("unet").UNet
    data = importlib.import_module("02_dataset")
    train_loader = data.train_dataloader
    test_loader = data.test_dataloader

    # Hyperparameters
    learning_rate = 1e-3
    num_epochs = 20

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model, Loss and Optimizer
    model = UNet(in_channels=3, out_channels=1).to(device)
    bce = nn.BCEWithLogitsLoss()   # Per-pixel: is this pixel pet or background?
    dice = DiceLoss()              # Per-image: does the predicted shape overlap the true one?
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler = torch.GradScaler(device)

    print(f"Device: {device}")
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters())}")

    # History
    history = {"train_loss": [], "train_dice": [], "test_loss": [], "test_pixel_acc": [], "test_dice": [], "test_iou": []}

    # Training Loop
    for epoch in range(num_epochs):
        model.train()
        running_loss, num_samples = 0.0, 0
        intersection, pred_sum, target_sum = 0, 0, 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

        for images, masks in loop:
            images = images.to(device)
            masks = masks.to(device)

            # Forward
            with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16):
                logits = model(images)
                loss = bce(logits, masks) + dice(logits.float(), masks)

            # Backward
            optimizer.zero_grad()
            scaler.scale(loss).backward()

            # Update
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            num_samples += images.size(0)
            _, i, p, t = segmentation_stats(logits.detach(), masks)
            intersection += i
            pred_sum += p
            target_sum += t

            loop.set_postfix(loss=f"{loss.item():.4f}", dice=f"{2 * intersection / (pred_sum + target_sum):.4f}")

        scheduler.step()

        train_loss = running_loss / num_samples
        train_dice = 2 * intersection / (pred_sum + target_sum)
        test_loss, test_pixel_acc, test_dice, test_iou = _evaluate(test_loader, model)

        history["train_loss"].append(train_loss)
        history["train_dice"].append(train_dice)
        history["test_loss"].append(test_loss)
        history["test_pixel_acc"].append(test_pixel_acc)
        history["test_dice"].append(test_dice)
        history["test_iou"].append(test_iou)

        print(f"Epoch [{epoch + 1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f} | "
        f"Test Loss: {test_loss:.4f} | Pixel Acc: {test_pixel_acc * 100:.2f}% | "
        f"Test Dice: {test_dice:.4f} | Test IoU: {test_iou:.4f}")

    # Save model and history
    os.makedirs("trained_model", exist_ok=True)
    torch.save(model.state_dict(), "trained_model/unet_pets.pth")

    with open("trained_model/history.json", "w") as f:
        json.dump(history, f, indent=4)

    print("Model and history saved to trained_model/ (unet_pets.pth, history.json)")
