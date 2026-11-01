import importlib
import json
import os
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

LeNet = importlib.import_module("01_LeNet").LeNet
data = importlib.import_module("02_dataset")
test_dataloader = data.test_dataloader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("results", exist_ok=True)

# Colors
TRAIN_COLOR = "#2a78d6"   # blue
TEST_COLOR = "#eb6834"    # orange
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

# Load model and history
model = LeNet().to(device)
model.load_state_dict(torch.load("trained_model/lenet_mnist.pth", map_location=device, weights_only=True))
model.eval()

with open("trained_model/history.json") as f:
    history = json.load(f)

# Collect predictions on the test set
all_images, all_labels, all_preds, all_confs = [], [], [], []

with torch.no_grad():
    for images, labels in test_dataloader:
        scores = model(images.to(device))
        probs = torch.softmax(scores, dim=1)
        confs, preds = probs.max(dim=1)

        all_images.append(images)
        all_labels.append(labels)
        all_preds.append(preds.cpu())
        all_confs.append(confs.cpu())

images = torch.cat(all_images)   # (2000, 1, 32, 32)
labels = torch.cat(all_labels)   # (2000,)
preds = torch.cat(all_preds)     # (2000,)
confs = torch.cat(all_confs)     # (2000,)

# Loss and accuracy curves
epochs = range(1, len(history["train_loss"]) + 1)
fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))

ax_loss.plot(epochs, history["train_loss"], color=TRAIN_COLOR, linewidth=2, marker="o", markersize=6, label="Train")
ax_loss.plot(epochs, history["test_loss"], color=TEST_COLOR, linewidth=2, marker="o", markersize=6, label="Test")
ax_loss.set_title("Loss")
ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Cross-entropy loss")

train_acc = [acc * 100 for acc in history["train_acc"]]
test_acc = [acc * 100 for acc in history["test_acc"]]
ax_acc.plot(epochs, train_acc, color=TRAIN_COLOR, linewidth=2, marker="o", markersize=6, label="Train")
ax_acc.plot(epochs, test_acc, color=TEST_COLOR, linewidth=2, marker="o", markersize=6, label="Test")
ax_acc.set_title("Accuracy")
ax_acc.set_xlabel("Epoch")
ax_acc.set_ylabel("Accuracy (%)")

for ax in (ax_loss, ax_acc):
    ax.set_xticks(list(epochs))
    ax.legend(frameon=False)

fig.tight_layout()
fig.savefig("results/training_curves.png", dpi=150)

# Confusion matrix
num_classes = 10
confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
for true, pred in zip(labels, preds):
    confusion[true, pred] += 1

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(confusion, cmap=BLUES)
ax.grid(False)

for i in range(num_classes):
    for j in range(num_classes):
        value = confusion[i, j].item()
        if value > 0:
            color = "white" if value > confusion.max() / 2 else INK
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=9)

ax.set_xticks(range(num_classes))
ax.set_yticks(range(num_classes))
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title("Confusion Matrix")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig("results/confusion_matrix.png", dpi=150)

# Per-class metrics table
print(f"{'Class':>5} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'Support':>7}")
print("-" * 47)

for c in range(num_classes):
    tp = confusion[c, c].item()
    predicted = confusion[:, c].sum().item()
    actual = confusion[c, :].sum().item()

    precision = tp / predicted if predicted > 0 else 0.0
    recall = tp / actual if actual > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    print(f"{c:>5} | {precision:>9.3f} | {recall:>6.3f} | {f1:>6.3f} | {actual:>7}")

accuracy = confusion.diag().sum().item() / confusion.sum().item()
print(f"\nOverall Accuracy: {accuracy * 100:.2f}%")
print(f"Wrong predictions: {(preds != labels).sum().item()} / {len(labels)}")

# Sample predictions
def show_predictions(indices, title, filename):
    fig, axes = plt.subplots(3, 6, figsize=(10, 6))

    for ax, idx in zip(axes.flat, indices):
        image = images[idx].squeeze() * 0.3081 + 0.1307   # Undo Normalize
        correct = preds[idx] == labels[idx]
        mark = "✓" if correct else "✗"

        ax.imshow(image, cmap="gray")
        ax.set_title(f"{mark} Pred: {preds[idx].item()} ({confs[idx].item() * 100:.0f}%)\nTrue: {labels[idx].item()}",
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

random_indices = torch.randperm(len(labels))[:18].tolist()
show_predictions(random_indices, "Random Test Predictions", "random_predictions.png")

wrong_indices = (preds != labels).nonzero().squeeze(1)[:18].tolist()
if wrong_indices:
    show_predictions(wrong_indices, "Wrong Predictions", "wrong_predictions.png")

plt.show()