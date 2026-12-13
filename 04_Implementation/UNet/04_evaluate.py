import importlib
import json
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Colors
TRAIN_COLOR = "#2a78d6"   # blue
TEST_COLOR = "#eb6834"    # orange
IOU_COLOR = "#0ca30c"     # green
PET_COLOR = np.array([0.16, 0.47, 0.84])   # Mask overlay color
INK = "#0b0b0b"

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e",
    "xtick.color": "#898781",
    "ytick.color": "#898781",
    "axes.grid": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 0.8,
})


# Run the model over the whole test set, keep the binary mask and per-image scores
def predict(model, loader, device):
    all_preds, all_dice, all_iou = [], [], []
    totals = {"correct": 0, "pixels": 0, "inter": 0, "pred": 0, "target": 0}

    with torch.no_grad():
        for images, masks in loader:
            masks = masks.to(device)
            preds = (model(images.to(device)) > 0).float()   # (B, 1, H, W)

            inter = (preds * masks).sum(dim=(1, 2, 3))
            pred_sum = preds.sum(dim=(1, 2, 3))
            target_sum = masks.sum(dim=(1, 2, 3))

            all_dice.append(((2 * inter + 1e-6) / (pred_sum + target_sum + 1e-6)).cpu())
            all_iou.append(((inter + 1e-6) / (pred_sum + target_sum - inter + 1e-6)).cpu())
            all_preds.append(preds.squeeze(1).bool().cpu())   # Bool keeps 3669 masks small in memory

            totals["correct"] += (preds == masks).sum().item()
            totals["pixels"] += masks.numel()
            totals["inter"] += inter.sum().item()
            totals["pred"] += pred_sum.sum().item()
            totals["target"] += target_sum.sum().item()

    return torch.cat(all_preds), torch.cat(all_dice), torch.cat(all_iou), totals


def plot_training_curves(history):
    fig, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax_loss.plot(epochs, history["train_loss"], color=TRAIN_COLOR, linewidth=2, marker="o", markersize=4, label="Train")
    ax_loss.plot(epochs, history["test_loss"], color=TEST_COLOR, linewidth=2, marker="o", markersize=4, label="Test")
    ax_loss.set_title("Loss (BCE + Dice)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")

    ax_score.plot(epochs, history["train_dice"], color=TRAIN_COLOR, linewidth=2, linestyle="--", marker="o", markersize=4, label="Train Dice")
    ax_score.plot(epochs, history["test_dice"], color=TEST_COLOR, linewidth=2, marker="o", markersize=4, label="Test Dice")
    ax_score.plot(epochs, history["test_iou"], color=IOU_COLOR, linewidth=2, marker="o", markersize=4, label="Test IoU")
    ax_score.set_title("Dice & IoU")
    ax_score.set_xlabel("Epoch")
    ax_score.set_ylabel("Score")

    for ax in (ax_loss, ax_score):
        ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig("results/training_curves.png", dpi=150)
    plt.close(fig)


def plot_iou_histogram(ious):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(ious.numpy(), bins=40, range=(0, 1), color=TRAIN_COLOR, edgecolor="white")
    ax.axvline(ious.mean().item(), color=TEST_COLOR, linewidth=2, label=f"Mean = {ious.mean().item():.3f}")
    ax.set_title("Per-image IoU on the test set")
    ax.set_xlabel("IoU")
    ax.set_ylabel("Number of images")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("results/iou_histogram.png", dpi=150)
    plt.close(fig)


# One row per image: input | true mask | predicted mask | prediction overlaid on the image
def show_predictions(indices, title, filename, test_dataset, preds, dices, ious):
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 3 * len(indices)))

    for row, idx in zip(axes, indices):
        image, mask = test_dataset[idx]
        image = (image * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()   # Undo Normalize, CHW -> HWC
        pred = preds[idx].numpy()

        overlay = image.copy()
        overlay[pred] = 0.5 * overlay[pred] + 0.5 * PET_COLOR

        row[0].imshow(image)
        row[1].imshow(mask[0], cmap="gray")
        row[2].imshow(pred, cmap="gray")
        row[3].imshow(overlay)
        row[3].set_title(f"Dice {dices[idx]:.3f} | IoU {ious[idx]:.3f}", fontsize=10, color=INK)

        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)

    # Column names on the first row (the overlay column keeps its score line under the name)
    for ax, name in zip(axes[0][:3], ["Image", "True mask", "Predicted mask"]):
        ax.set_title(name, fontsize=11)
    axes[0][3].set_title(f"Overlay\n{axes[0][3].get_title()}", fontsize=10)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f"results/{filename}", dpi=120)
    plt.close(fig)


if __name__ == "__main__":   # Required on Windows because the DataLoaders use num_workers
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # trained_model/ and results/ live next to this file
    UNet = importlib.import_module("unet").UNet
    data = importlib.import_module("02_dataset")
    test_dataset = data.test_dataset
    test_dataloader = data.test_dataloader

    weights_path = "trained_model/unet_pets.pth"
    if not os.path.exists(weights_path):
        raise SystemExit(f"{weights_path} not found, run 03_train.py first")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    preds, dices, ious, totals = predict(model, test_dataloader, device)

    # Dataset-level scores (all pixels pooled) and image-level averages
    pixel_acc = totals["correct"] / totals["pixels"]
    dice = 2 * totals["inter"] / (totals["pred"] + totals["target"])
    iou = totals["inter"] / (totals["pred"] + totals["target"] - totals["inter"])

    print(f"Pixel Accuracy:      {pixel_acc * 100:.2f}%")
    print(f"Dice (all pixels):   {dice:.4f}")
    print(f"IoU  (all pixels):   {iou:.4f}")
    print(f"Mean Dice per image: {dices.mean().item():.4f}")
    print(f"Mean IoU  per image: {ious.mean().item():.4f}")
    print(f"Images with IoU < 0.5: {(ious < 0.5).sum().item()} / {len(ious)}")

    with open("trained_model/history.json") as f:
        plot_training_curves(json.load(f))
    plot_iou_histogram(ious)

    torch.manual_seed(0)
    random_indices = torch.randperm(len(test_dataset))[:6].tolist()
    show_predictions(random_indices, "Random Test Predictions", "random_predictions.png", test_dataset, preds, dices, ious)

    worst_indices = ious.argsort()[:6].tolist()
    show_predictions(worst_indices, "Worst Test Predictions (lowest IoU)", "worst_predictions.png", test_dataset, preds, dices, ious)

    print("Figures saved to results/")
