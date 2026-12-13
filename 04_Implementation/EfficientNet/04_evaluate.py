import importlib
import json
import os
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Colors
SCRATCH_COLOR = "#2a78d6"    # blue
FINETUNE_COLOR = "#eb6834"   # orange
CORRECT_COLOR = "#0ca30c"
WRONG_COLOR = "#d03b3b"
INK = "#0b0b0b"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"]
)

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

# Every trained model found in trained_model/ is evaluated: (name, file suffix, color)
MODES = [
    ("From scratch", "", SCRATCH_COLOR),
    ("Fine-tuned", "_finetuned", FINETUNE_COLOR),
]


# Run the model over the whole test set (shuffle=False, so the order matches test_dataset)
def predict(model, loader, device):
    all_labels, all_preds, all_confs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            scores = model(images.to(device))
            probs = torch.softmax(scores, dim=1)
            confs, preds = probs.max(dim=1)

            all_labels.append(labels)
            all_preds.append(preds.cpu())
            all_confs.append(confs.cpu())

    return torch.cat(all_labels), torch.cat(all_preds), torch.cat(all_confs)   # (3929,) each


# Loss and accuracy curves, one color per model, dashed = train, solid = test
def plot_training_curves(histories):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    max_epochs = 0

    for name, history, color in histories:
        epochs = range(1, len(history["train_loss"]) + 1)
        max_epochs = max(max_epochs, len(epochs))

        ax_loss.plot(epochs, history["train_loss"], color=color, linewidth=2, linestyle="--", marker="o", markersize=5)
        ax_loss.plot(epochs, history["test_loss"], color=color, linewidth=2, marker="o", markersize=5)

        ax_acc.plot(epochs, [acc * 100 for acc in history["train_acc"]], color=color, linewidth=2, linestyle="--", marker="o", markersize=5)
        ax_acc.plot(epochs, [acc * 100 for acc in history["test_acc"]], color=color, linewidth=2, marker="o", markersize=5)

    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")

    # Legend: models by color, splits by line style
    handles = [Line2D([], [], color=color, linewidth=2, label=name) for name, _, color in histories]
    handles += [
        Line2D([], [], color="#898781", linewidth=2, linestyle="--", label="Train"),
        Line2D([], [], color="#898781", linewidth=2, label="Test"),
    ]

    for ax in (ax_loss, ax_acc):
        ax.set_xticks(range(1, max_epochs + 1))
        ax.legend(handles=handles, frameon=False)

    fig.tight_layout()
    fig.savefig("results/training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(confusion, class_names, title, filename):
    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(confusion, cmap=BLUES)
    ax.grid(False)

    for i in range(num_classes):
        for j in range(num_classes):
            value = confusion[i, j].item()
            if value > 0:
                color = "white" if value > confusion.max() / 2 else INK
                ax.text(j, i, value, ha="center", va="center", color=color, fontsize=8)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(f"results/{filename}", dpi=150)
    plt.close(fig)


def print_metrics(confusion, class_names, labels, preds):
    print(f"{'Class':>20} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'Support':>7}")
    print("-" * 62)

    for c in range(len(class_names)):
        tp = confusion[c, c].item()
        predicted = confusion[:, c].sum().item()
        actual = confusion[c, :].sum().item()

        precision = tp / predicted if predicted > 0 else 0.0
        recall = tp / actual if actual > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

        print(f"{class_names[c]:>20} | {precision:>9.3f} | {recall:>6.3f} | {f1:>6.3f} | {actual:>7}")

    accuracy = confusion.diag().sum().item() / confusion.sum().item()
    print(f"\nOverall Accuracy: {accuracy * 100:.2f}%")
    print(f"Wrong predictions: {(preds != labels).sum().item()} / {len(labels)}")
    return accuracy


# Sample predictions
def show_predictions(indices, title, filename, test_dataset, labels, preds, confs, class_names):
    fig, axes = plt.subplots(3, 6, figsize=(14, 10))

    for ax, idx in zip(axes.flat, indices):
        image, _ = test_dataset[idx]   # Load on demand instead of keeping all 224x224 images in memory
        image = (image * STD + MEAN).clamp(0, 1).permute(1, 2, 0)   # Undo Normalize, CHW -> HWC
        correct = preds[idx] == labels[idx]
        mark = "âœ“" if correct else "âœ—"

        ax.imshow(image)
        ax.set_title(f"{mark} Pred: {class_names[preds[idx]]} ({confs[idx].item() * 100:.0f}%)\nTrue: {class_names[labels[idx]]}",
                     fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(CORRECT_COLOR if correct else WRONG_COLOR)
            spine.set_linewidth(3)

    for ax in axes.flat[len(indices):]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f"results/{filename}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":   # Required on Windows because the DataLoaders use num_workers
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # trained_model/ and results/ live next to this file
    EfficientNet = importlib.import_module("01_EfficientNet").EfficientNet
    data = importlib.import_module("02_dataset")
    test_dataset = data.test_dataset
    test_dataloader = data.test_dataloader
    class_names = data.class_names

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    # Same random test images for every model, so their predictions can be compared side by side
    torch.manual_seed(0)
    random_indices = torch.randperm(len(test_dataset))[:18].tolist()

    histories, summary = [], []

    for name, suffix, color in MODES:
        weights_path = f"trained_model/efficientnet_imagewoof{suffix}.pth"
        if not os.path.exists(weights_path):
            print(f"Skipping {name}: {weights_path} not found")
            continue

        print(f"\n===== {name} =====")

        # Both modes end with a 10-class head, so the same model definition loads either checkpoint
        model = EfficientNet(version="b0", num_classes=10).to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        model.eval()

        with open(f"trained_model/history{suffix}.json") as f:
            histories.append((name, json.load(f), color))

        labels, preds, confs = predict(model, test_dataloader, device)

        # Confusion matrix
        num_classes = len(class_names)
        confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
        for true, pred in zip(labels, preds):
            confusion[true, pred] += 1

        plot_confusion_matrix(confusion, class_names, f"Confusion Matrix ({name})", f"confusion_matrix{suffix}.png")
        accuracy = print_metrics(confusion, class_names, labels, preds)
        summary.append((name, accuracy))

        show_predictions(random_indices, f"Random Test Predictions ({name})", f"random_predictions{suffix}.png", test_dataset, labels, preds, confs, class_names)

        # The test set is sorted by class, so pick wrong predictions randomly instead of the first 18
        wrong = (preds != labels).nonzero().squeeze(1)
        wrong_indices = wrong[torch.randperm(len(wrong))[:18]].tolist()
        if wrong_indices:
            show_predictions(wrong_indices, f"Wrong Predictions ({name})", f"wrong_predictions{suffix}.png", test_dataset, labels, preds, confs, class_names)

    if histories:
        plot_training_curves(histories)

    if summary:
        print("\n===== Summary =====")
        for name, accuracy in summary:
            print(f"{name:>14}: {accuracy * 100:.2f}%")
        print("Figures saved to results/")
    else:
        print("No trained model found, run 03_train.py first")
