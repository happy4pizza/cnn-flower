# 🌸 Flower Classification with Deep Learning

A lightweight CNN pipeline for classifying flower species using PyTorch and transfer learning.

---

## 🚀 Overview
- Multi-class image classification
- Transfer learning (EfficientNet-B0)
- Clean data pipeline + evaluation (accuracy, F1, confusion matrix)

---

## 🧠 Model
- EfficientNet-B0 (pretrained on ImageNet)
- Frozen backbone + small classifier head
- Fast convergence on limited data

---

## 📊 Results
- Accuracy: ~98–99%
- Macro F1: ~0.98–0.99
- Converges in a few epochs

---

## 📦 Dataset
- Oxford 102 Flowers (`torchvision.datasets.Flowers102`)
- Resize → 224x224, normalize (ImageNet stats)
- Filter + remap labels for target classes

---

## ⚙️ Training
- Loss: CrossEntropy
- Optimizer: Adam (1e-3)
- Batch size: 32 | Epochs: 10

---

## ▶️ Run
pip install torch torchvision matplotlib scikit-learn
python flowers_experiment.py

---

## 📄 Report
See full write-up with plots and analysis:
- `478 Final Project - Github Showcase.pdf`

---

## 🔍 Takeaways
- Transfer learning >> naive models for vision tasks
- Small, clean pipelines can still deliver strong results

---

## 🔮 Next
- Expand to all 102 classes
- Add augmentation
- Deploy as API

---

## 👤 Author
William Crosswhite
