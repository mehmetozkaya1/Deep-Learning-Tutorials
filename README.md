# 🧠 Deep Learning Architectures - Study Roadmap

Bu depo, derin öğrenme mimarilerinin arkasındaki çalışma mantığını, ağır matematiğe boğulmadan pratik uygulamalar ve sezgisel (intuitive) bir yaklaşımla öğrenmek için oluşturduğum çalışma planını ve kişisel notlarımı içerir.

Odak noktamız ağırlıklı olarak **Bilgisayarlı Görü (Computer Vision)** mimarileri ve bu mimarilerin **PyTorch** kullanılarak kodlanmasıdır.

## 🚀 Hedefler
- Derin öğrenmenin temel yapıtaşlarını (Backpropagation, Training Loop, DataLoader) kavramak.
- CNN tabanlı modern mimarilerin iç yapısını anlamak ve birbirleriyle karşılaştırmak.
- Nesne tespiti (Object Detection) ve Bölütleme (Segmentation) gibi ileri seviye CV görevlerini incelemek.
- Mimarileri sadece kağıt üzerinde değil, PyTorch ile sıfırdan kodlayarak pratiğe dökmek.

---

## 🗺️ Öğrenme Planı ve Kaynaklar

### 1️⃣ Temeller ve Altyapı (Tamamlandı)
Bu aşamada sinir ağlarının temel çalışma mantığı ve PyTorch pratiği oturtulmuştur.

- [x] **Backpropagation ve Temel Mantık:** [Andrej Karpathy - Neural Networks](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) *(İlk video)*
- [x] **PyTorch Temelleri:** [PyTorch "Learn the Basics" & "60 Minute Blitz"](https://pytorch.org/tutorials) *(Tensor operasyonları, Dataset/DataLoader yapısı ve temel Training Loop)*

### 2️⃣ Bilgisayarlı Görü Teorisi ve Mimariler
Teorik arka planın, temel görü mimarilerinin ve optimizasyon süreçlerinin incelenmesi.

- [ ] **UMich - Deep Learning for Computer Vision:** [Eğitim Serisi](https://www.classcentral.com/classroom/youtube-deep-learning-for-computer-vision-46762)
  - *Lecture 7:* Convolutional Networks
  - *Lecture 8:* CNN Architectures & Comparing Backbone Architectures
  - *Lecture 10-11:* Training Neural Networks I-II
  - *Lecture 13:* Attention

### 3️⃣ Modern Mimariler ve Uygulamalı Kodlama
Öğrenilen teorik mimarilerin çalıştırılabilir kodlar ve adım adım implementasyonlarla pratiğe dökülmesi.

- [ ] **Uygulamalı Okuma:** [Dive into Deep Learning (d2l.ai)](https://d2l.ai/chapter_introduction/index.html) *(Lecture olarak takip edilecek - Özellikle Bölüm 7 ve 8 / Modern CNN Mimarileri)*
- [ ] **Sıfırdan Kodlama:** [Aladdin Persson (YouTube)](https://www.youtube.com/@AladdinPersson) *(Çeşitli mimarilerin PyTorch ile sıfırdan yazılması)*
- [ ] **Kod Analizi:** [LabML (nn.labml.ai)](https://nn.labml.ai/) *(Popüler mimarilerin açıklamalı / annotated kodları)*

### 4️⃣ İleri Seviye Görevler: Tespit ve Bölütleme (Detection & Segmentation)
Görüntü sınıflandırmanın ötesine geçerek daha karmaşık problemlere odaklanma.

- [ ] **UMich - Deep Learning for Computer Vision:** [İlgili Bölümler](https://www.classcentral.com/classroom/youtube-deep-learning-for-computer-vision-46762)
  - *Lecture 15:* Object Detection
  - *Lecture 16:* Detection and Segmentation