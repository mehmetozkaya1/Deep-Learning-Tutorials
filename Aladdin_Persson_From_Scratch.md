# Aladdin Persson — "From Scratch" Mimari Yol Haritası

> **Kanal:** [youtube.com/@AladdinPersson](https://www.youtube.com/@AladdinPersson)
> **Tüm kodlar:** [github.com/aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection)
>
> Linkler, Aladdin'in kendi reposundaki README'den alındı (Kasım 2026).
> 🔍 işaretli videolar README'de link olarak yok; onlar için YouTube arama linki verildi.

Sıralama, tamamladığım CS231n/Michigan derslerine (Lecture 7-8, 10-11, 13, 15-16) ve d2l Bölüm 7-8'e göre yapıldı.

---

## 🔧 Aşama 0: Ön Hazırlık (Opsiyonel ama faydalı)

PyTorch temellerini bitirdim. Bunlar, sonraki projelerde lazım olacak yardımcı konular:

- [ ] [Custom Dataset (Images)](https://youtu.be/ZoZHd0Zm3RY): U-Net ve YOLO'da kendi dataset sınıfını yazacaksın
- [ ] [Transfer Learning and Fine-tuning](https://youtu.be/qaDe0qQZ5AQ)
- [ ] [Data Augmentation using Albumentations](https://youtu.be/rAdLwKJBvPM): U-Net ve YOLO videolarında kullanılıyor
- [ ] [Initialization of Weights](https://youtu.be/xWQ-p_o0Uik): Lecture 10-11 tekrarı
- [ ] [Learning Rate Scheduler](https://youtu.be/P31hB37g4Ak): Lecture 10-11 tekrarı
- [ ] [Mixed Precision Training](https://youtu.be/ks3oZ7Va8HU): Büyük modelleri hızlı eğitmek için
- [ ] [TensorBoard Example](https://youtu.be/RLqsxWaQdHE): Deneyleri karşılaştırmak için

---

## 🧱 Aşama 1: Klasik CNN Mimarileri

*Bağlantılı olduğu dersler: Lecture 7 (Convolutional Networks), Lecture 8 (CNN Architectures), d2l Bölüm 7-8*

| # | ✅ | Video | Ne öğrenirsin |
|---|---|---|---|
| 1 | [ ] | [LeNet-5 — CNN Architecture](https://youtu.be/fcOW-Zyb5Bo) | Conv, Pool ve FC katmanlarının en sade hali, ısınma için |
| 2 | [ ] | [VGG — CNN Architecture](https://youtu.be/ACmuBbuXn20) | Ağı bir config listesinden otomatik kurmak |
| 3 | [ ] | [Inception v1 (GoogLeNet) — CNN Architecture](https://youtu.be/uQc4Fs7yx5I) | Paralel kollar, 1x1 conv, `torch.cat` |
| 4 | [ ] | [ResNet — CNN Architecture](https://youtu.be/DkNIBBBvcPs) | Residual block, skip connection, bottleneck |
| 5 | [ ] | [EfficientNet — CNN Architecture](https://youtu.be/fR_0o25kigM) | Depthwise conv, Squeeze-Excitation, compound scaling |

🛠️ **Mini proje:** Kendi yazdığın VGG ve ResNet'i CIFAR-10 üzerinde eğit. Doğruluk, parametre sayısı ve eğitim süresini bir tabloda karşılaştır (Lecture 8'deki backbone karşılaştırması).

---

## 🎨 Aşama 2: Semantik Segmentasyon

*Bağlantılı olduğu ders: Lecture 16 (Detection and Segmentation)*

| # | ✅ | Video | Ne öğrenirsin |
|---|---|---|---|
| 6 | [ ] | 🔍 [U-NET Paper Walkthrough](https://www.youtube.com/results?search_query=Aladdin+Persson+U-NET+Paper+Walkthrough) | Makaleyi okumak, encoder-decoder mantığı |
| 7 | [ ] | [Semantic Segmentation with U-NET (everything from scratch)](https://youtu.be/IHq1t7NxS8k) | Custom Dataset, Albumentations, Dice score ve uçtan uca eğitim |

🛠️ **Mini proje:** Carvana veya Oxford-IIIT Pet veri setinde maske tahmini yap.

---

## 🎯 Aşama 3: Nesne Tespiti (Object Detection)

*Bağlantılı olduğu ders: Lecture 15 (Object Detection)*
📺 **Playlist:** [Object Detection Series](https://youtube.com/playlist?list=PLhhyoLH6Ijfw0TpCTVTNk42NN08H6UvNq)

Buradaki sıra önemli: ilk üç video YOLO'nun yapı taşları.

| # | ✅ | Video | Ne öğrenirsin |
|---|---|---|---|
| 8 | [ ] | [Intersection over Union (IoU)](https://youtu.be/XXYG5ZWtjj0) | Kutuların ne kadar örtüştüğünü ölçmek |
| 9 | [ ] | [Non-Max Suppression (NMS)](https://youtu.be/YDkjWEN8jNA) | Fazla kutuları elemek |
| 10 | [ ] | [Mean Average Precision (mAP)](https://youtu.be/FppOzcDvaDI) | Bir detection modelini değerlendirmek |
| 11 | [ ] | [YOLOv1 from Scratch](https://youtu.be/n9_XyCGr-MI) | Grid mantığı ve YOLO loss |
| 12 | [ ] | [YOLOv3 from Scratch](https://youtu.be/Grir6TZbc1M) | Anchor box'lar, çok ölçekli tahmin |

🛠️ **Mini proje:** Pascal VOC'un küçük bir alt kümesinde YOLOv1 eğit. Kendi yazdığın mAP fonksiyonuyla değerlendir.

---

## 🔁 Aşama 4: Sequence Modelleri → Attention → Transformer

*Bağlantılı olduğu ders: Lecture 13 (Attention)*

| # | ✅ | Video | Ne öğrenirsin |
|---|---|---|---|
| 13 | [ ] | [Recurrent Neural Network (RNN, GRU, LSTM)](https://youtu.be/Gl2WXLIMvKA) | RNN çalışmasının tekrarı |
| 14 | [ ] | [Bidirectional RNN](https://youtu.be/jGst43P-TJA) | Çift yönlü LSTM |
| 15 | [ ] | [Text Generating LSTM](https://youtu.be/WujVlF_6h5A) | Karakter seviyesinde metin üretmek |
| 16 | [ ] | [Seq2Seq — Sequence to Sequence (LSTM)](https://youtu.be/EoGUlvhRYpk) | Encoder-decoder ile çeviri |
| 17 | [ ] | [Seq2Seq + Attention](https://youtu.be/sQUqQddQtB4) | Attention'ın neden gerektiği |
| 18 | [ ] | ⭐ [Transformers from Scratch — Attention Is All You Need](https://youtu.be/U0s0f995w14) | Multi-head attention, positional encoding |
| 19 | [ ] | [Seq2Seq with Transformers](https://youtu.be/M6adRGJe5cQ) | Transformer'ı gerçek bir görevde kullanmak |
| 20 | [ ] | [Image Captioning](https://youtu.be/y2BaTt1fxJU) | CNN ve RNN'i birleştirmek (görüntü + dil) |

🛠️ **Mini proje:** Kendi Transformer'ınla Multi30k üzerinde küçük bir Almanca→İngilizce çeviri modeli eğit.

> 📌 Torchtext tarafında takılırsan: [Torchtext Playlist](https://www.youtube.com/playlist?list=PLhhyoLH6IjfzxdlsLrclcCTsS8kIcfWJb). Torchtext artık geliştirilmiyor; aynı işi Hugging Face `datasets` + `tokenizers` ile yapmak daha güncel.

---

## 🖌️ Aşama 5: Ara Proje — Neural Style Transfer

| # | ✅ | Video | Ne öğrenirsin |
|---|---|---|---|
| 21 | [ ] | [Neural Style Transfer](https://youtu.be/imX4kSKDY7s) | Önceden eğitilmiş VGG özellikleriyle loss tanımlamak |

---

## 🌀 Aşama 6 (Bonus): Üretken Modeller (GAN & VAE)

📺 **Playlist:** [GAN Series](https://youtube.com/playlist?list=PLhhyoLH6IjfwIp8bZnzX8QR30TRcHO8Va)

| # | ✅ | Video | Ne öğrenirsin |
|---|---|---|---|
| 22 | [ ] | 🔍 [Variational Autoencoder from Scratch](https://www.youtube.com/results?search_query=Aladdin+Persson+Variational+Autoencoder+from+scratch) | Latent space, reparameterization trick, KL loss |
| 23 | [ ] | [Simple FC GAN](https://youtu.be/OljTVUVzPpM) | Generator ve Discriminator mantığı |
| 24 | [ ] | [DCGAN](https://youtu.be/IZtv9s_Wx9I) | Conv tabanlı GAN |
| 25 | [ ] | [WGAN](https://youtu.be/pG0QZ7OddX4) | Wasserstein loss, kararlı eğitim |
| 26 | [ ] | 🔍 [WGAN-GP](https://www.youtube.com/results?search_query=Aladdin+Persson+WGAN-GP) | Gradient penalty |
| 27 | [ ] | 🔍 [Conditional GAN](https://www.youtube.com/results?search_query=Aladdin+Persson+Conditional+GAN) | Etikete göre üretim |
| 28 | [ ] | [Pix2Pix](https://youtu.be/SuddDSqGRzg) | Görüntüden görüntüye çeviri (U-Net generator) |
| 29 | [ ] | [CycleGAN](https://youtu.be/4LktBHGCNfw) | Eşleşmemiş veriyle çeviri |
| 30 | [ ] | [ProGAN](https://youtu.be/nkQHASviYac) | Kademeli büyüyen GAN |
| 31 | [ ] | 🔍 [SRGAN from Scratch](https://www.youtube.com/results?search_query=Aladdin+Persson+SRGAN+implementation+from+scratch) | Süper çözünürlük, VGG (perceptual) loss |
| 32 | [ ] | [ESRGAN from Scratch](https://youtu.be/ZM4_s5dAWpI) | RRDB blokları |

---

## 💡 Çalışma Yöntemi

1. **Önce videoyu sadece izle**, kod yazma.
2. **Videoyu kapat ve kendin yazmayı dene.** Takıldığın yerde videoya dön.
3. **Shape testi yaz:** Her modelin sonuna `x = torch.randn(2, 3, 224, 224); print(model(x).shape)` ekle.
4. **Aynı mimariyi [d2l.ai](https://d2l.ai) ve [nn.labml.ai](https://nn.labml.ai)'den de oku.** Aynı modelin üç farklı yazımını görmek konuyu iyi oturtur.
5. **Klasör düzeni:** Her mimariyi ayrı bir klasörde tut: `04_From_Scratch/01_LeNet/`, `02_VGG/` ...
