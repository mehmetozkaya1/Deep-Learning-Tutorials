# 🧠 Deep Learning Architectures - Study Roadmap

This repository holds my study plan and personal notes for learning how deep learning architectures work: through hands-on implementation and intuition rather than heavy mathematics.

The focus is on **Computer Vision** architectures, implemented from scratch in **PyTorch**.

📄 **Project report (Turkish):** [Deep_Learning_Architectures_Rapor.pdf](Deep_Learning_Architectures_Rapor.pdf): architectures, datasets with sample images, results, comparisons and references.

## 🚀 Goals
- Understand the building blocks of deep learning (backpropagation, the training loop, DataLoaders).
- Understand the inner workings of modern CNN architectures and compare them with each other.
- Study advanced vision tasks such as object detection and segmentation.
- Implement the architectures from scratch in PyTorch, not just read about them.

---

## 🗺️ Learning Plan and Resources

### 1️⃣ Foundations (Completed)
- [x] **Backpropagation and the basics:** [Andrej Karpathy - Neural Networks](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) *(first video)* → [`01_Andrej_Course/`](01_Andrej_Course/)
- [x] **PyTorch fundamentals:** [PyTorch "Learn the Basics" & "60 Minute Blitz"](https://pytorch.org/tutorials) *(tensors, Dataset/DataLoader, the training loop)* → [`02_PyTorch_Tutorials/`](02_PyTorch_Tutorials/)

### 2️⃣ Computer Vision Theory and Architectures (Completed)
- [x] **UMich - Deep Learning for Computer Vision:** [Lecture series](https://www.classcentral.com/classroom/youtube-deep-learning-for-computer-vision-46762) → [`03_Michigan_Deep_Learning/`](03_Michigan_Deep_Learning/)
  - *Lecture 7:* Convolutional Networks
  - *Lecture 8:* CNN Architectures & Comparing Backbone Architectures
  - *Lecture 10-11:* Training Neural Networks I-II
  - *Lecture 13:* Attention

### 3️⃣ Modern Architectures and Hands-on Coding (In progress)
- [ ] **Applied reading:** [Dive into Deep Learning (d2l.ai)](https://d2l.ai/chapter_introduction/index.html) *(especially chapters 7 and 8, modern CNN architectures)*
- [ ] **Coding from scratch:** [Aladdin Persson (YouTube)](https://www.youtube.com/@AladdinPersson) → [`04_Implementation/`](04_Implementation/), roadmap in [Aladdin_Persson_From_Scratch.md](Aladdin_Persson_From_Scratch.md)
- [ ] **Code analysis:** [LabML (nn.labml.ai)](https://nn.labml.ai/) *(annotated implementations of popular architectures)*

### 4️⃣ Advanced Tasks: Detection & Segmentation
- [x] **UMich - Deep Learning for Computer Vision:** [Related lectures](https://www.classcentral.com/classroom/youtube-deep-learning-for-computer-vision-46762)
  - *Lecture 15:* Object Detection
  - *Lecture 16:* Detection and Segmentation

---

## 🛠️ Implementations

Every architecture in [`04_Implementation/`](04_Implementation/) follows the same layout:

```
04_Implementation/<Model>/
├── 01_<Model>.py    # Architecture + shape test         (U-Net: unet.py)
├── 02_dataset.py    # Downloads the dataset, transforms, DataLoaders
├── 03_train.py      # Training loop → trained_model/*.pth + history*.json
├── 04_evaluate.py   # Metrics and figures → results/*.png
├── info/            # Original paper (PDF)
├── results/         # Training curves, confusion matrices, sample predictions
├── dataset/         # Downloaded data       (git-ignored)
└── trained_model/   # Weights and history   (git-ignored)
```

### Results

| Model | Paper | Params | Dataset | Mode | Epochs | Test result |
|---|---|---:|---|---|---:|---:|
| [LeNet-5](04_Implementation/LeNet/) | LeCun et al., 1998 | 0.06 M | MNIST | scratch | 10 | 98.45% acc |
| [VGG-16](04_Implementation/VGG/) | Simonyan & Zisserman, 2014 | 15.25 M | CIFAR-10 | scratch | 20 | 85.40% acc |
| [Inception v1](04_Implementation/InceptionNet/) | Szegedy et al., 2015 | 5.99 M | Imagenette | scratch | 20 | 81.15% acc |
| [ResNet-50](04_Implementation/ResNet/) | He et al., 2016 | 23.56 M | Imagewoof | scratch | 5 | 19.70% acc |
| | | | | ImageNet fine-tune | 5 | 89.82% acc |
| [EfficientNet-B0](04_Implementation/EfficientNet/) | Tan & Le, 2019 | 4.02 M | Imagewoof | scratch | 20 | 59.94% acc |
| | | | | ImageNet fine-tune | 5 | 92.49% acc |
| [U-Net](04_Implementation/UNet/) | Ronneberger et al., 2015 | 31.04 M | Oxford-IIIT Pet | scratch | 20 | 0.925 Dice / 0.860 IoU |

Trained on a single NVIDIA GeForce RTX 4060 Laptop GPU. The models use different datasets, so accuracies are only directly comparable between ResNet-50 and EfficientNet-B0.

### Sample results

<table>
  <tr>
    <td width="50%"><img src="04_Implementation/UNet/results/random_predictions.png" alt="U-Net predictions"></td>
    <td width="50%"><img src="04_Implementation/EfficientNet/results/random_predictions_finetuned.png" alt="EfficientNet-B0 predictions"><br><br>
        <img src="04_Implementation/VGG/results/confusion_matrix.png" alt="VGG-16 confusion matrix"></td>
  </tr>
  <tr>
    <td><b>U-Net</b>: image, true mask, predicted mask and overlay (Oxford-IIIT Pet)</td>
    <td><b>Top:</b> EfficientNet-B0 fine-tuned on Imagewoof (green = correct, red = wrong)<br><b>Bottom:</b> VGG-16 confusion matrix on CIFAR-10 (cat ↔ dog is the hardest pair)</td>
  </tr>
</table>

<p align="center"><img src="04_Implementation/ResNet/results/training_curves.png" alt="ResNet-50 training curves" width="85%"><br>
<em>ResNet-50 on Imagewoof: from scratch (blue) vs. ImageNet fine-tune (orange), same architecture and data.</em></p>

More figures (training curves, confusion matrices, correct and wrong predictions) are in each model's `results/` folder.

### Setup

```bash
git clone <this-repo-url>
cd Deep_Learning_Architectures
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate

# Install PyTorch with CUDA first (pick the command for your system at https://pytorch.org/get-started/locally/), e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Running an implementation

**Run the scripts from inside the model's folder.** Most `02_dataset.py` files use the relative path `dataset/`, so running from elsewhere downloads the data into the wrong place.

Every model follows the same four steps:

```bash
cd 04_Implementation/<Model>
python 01_<Model>.py      # 1. Shape test: builds the model and runs a random batch through it
python 02_dataset.py      # 2. Downloads the dataset (first run only) and prints a batch's shapes
python 03_train.py        # 3. Trains, saves trained_model/*.pth and history*.json
python 04_evaluate.py     # 4. Prints metrics and writes figures to results/
```

`03_train.py` and `04_evaluate.py` import `02_dataset.py`, so step 2 is optional: the dataset is downloaded automatically on first use.

#### LeNet-5 · MNIST

```bash
cd 04_Implementation/LeNet
python 02_dataset.py      # MNIST via torchvision (~12 MB), 60k train / 10k test, padded 28→32 px
python 03_train.py        # 10 epochs, Adam lr 1e-3, batch 64
python 04_evaluate.py
```

#### VGG-16 · CIFAR-10

```bash
cd 04_Implementation/VGG
python 02_dataset.py      # CIFAR-10 via torchvision (~170 MB), 50k train / 10k test
python 03_train.py        # 20 epochs, Adam lr 1e-3, batch 64 (VGG-16 + BatchNorm, adapted to 32×32)
python 04_evaluate.py
```

#### Inception v1 (GoogLeNet) · Imagenette

```bash
cd 04_Implementation/InceptionNet
python 02_dataset.py      # Imagenette 160px via torchvision (~95 MB), 10 easy ImageNet classes
python 03_train.py        # 20 epochs, Adam lr 1e-3, batch 64, 224×224 crops
python 04_evaluate.py
```

#### ResNet-50 · Imagewoof

```bash
cd 04_Implementation/ResNet
python 02_dataset.py              # Imagewoof 160px (~90 MB) from fast.ai, 10 dog breeds
python 03_train.py                # From scratch: 5 epochs, Adam lr 1e-3, mixed precision
python 03_train.py --finetune     # Loads torchvision's ImageNet weights: 5 epochs, lr 1e-4
python 04_evaluate.py             # Evaluates every checkpoint found (scratch and/or fine-tuned)
```

#### EfficientNet-B0 · Imagewoof

```bash
cd 04_Implementation/EfficientNet
python 02_dataset.py              # Same Imagewoof dataset as ResNet (downloaded again into this folder)
python 03_train.py                # From scratch: 20 epochs, Adam lr 1e-3, cosine LR, mixed precision
python 03_train.py --finetune     # Loads torchvision's EfficientNet-B0 ImageNet weights: 5 epochs, lr 1e-4
python 04_evaluate.py             # Compares both checkpoints in one set of figures
```

> To skip the second download, copy `04_Implementation/ResNet/dataset/imagewoof2-160` into `04_Implementation/EfficientNet/dataset/`.

#### U-Net · Oxford-IIIT Pet (segmentation)

```bash
cd 04_Implementation/UNet
python unet.py            # Shape test
python 02_dataset.py      # Oxford-IIIT Pet via torchvision (~800 MB), 3680 trainval / 3669 test, binary pet/background masks
python 03_train.py        # 20 epochs, Adam lr 1e-3, BCE + Dice loss, cosine LR, mixed precision, batch 16, 256×256
python 04_evaluate.py     # Pixel accuracy, Dice, IoU, IoU histogram, random and worst predictions
```

### Outputs

| Path | Contents |
|---|---|
| `trained_model/<model>_<dataset>[_finetuned].pth` | Model weights (`state_dict`) |
| `trained_model/history[_finetuned].json` | Per-epoch train/test loss and accuracy (Dice/IoU for U-Net) |
| `results/training_curves.png` | Loss and accuracy curves |
| `results/confusion_matrix[_finetuned].png` | Confusion matrix (classification models) |
| `results/random_predictions[_finetuned].png` | Predictions on random test images |
| `results/wrong_predictions[_finetuned].png` | Random misclassified test images |
| `results/iou_histogram.png`, `results/worst_predictions.png` | Per-image IoU distribution and lowest-IoU predictions (U-Net) |

---

## 📚 References

- Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-based learning applied to document recognition.* Proc. IEEE, 1998.
- K. Simonyan, A. Zisserman. *Very deep convolutional networks for large-scale image recognition.* ICLR 2015. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- C. Szegedy et al. *Going deeper with convolutions.* CVPR 2015. [arXiv:1409.4842](https://arxiv.org/abs/1409.4842)
- K. He, X. Zhang, S. Ren, J. Sun. *Deep residual learning for image recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- M. Tan, Q. V. Le. *EfficientNet: Rethinking model scaling for convolutional neural networks.* ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional networks for biomedical image segmentation.* MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- Datasets: [MNIST](http://yann.lecun.com/exdb/mnist/), [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [Imagenette / Imagewoof](https://github.com/fastai/imagenette), [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)

The full reference list is in the [project report](Deep_Learning_Architectures_Rapor.pdf).

## 📝 License

[MIT](LICENSE)
