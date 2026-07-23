# 🎯 Real-Time Face Detection with Deep Learning

A custom face detection system built with TensorFlow and VGG16, capable of detecting and localizing faces in real-time using a webcam. The model performs both **face classification** and **bounding box regression** simultaneously.

---

## 📋 Table of Contents

- [Demo](#demo)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Results](#results)

---

## ✨ Features

- 📸 Webcam-based image collection pipeline
- 🏷️ LabelMe integration for bounding box annotation
- 🔄 Data augmentation with Albumentations (crop, flip, brightness, gamma, RGB shift)
- 🧠 Custom dual-head neural network (VGG16 backbone)
- 📦 TensorFlow `tf.data` pipeline for efficient loading
- 🎥 Real-time face detection via live webcam feed

---

## 🛠️ Requirements

- Python 3.8+
- Webcam (internal or external)
- GPU recommended (CUDA-compatible) for faster training

### Python Dependencies

```
tensorflow>=2.9
opencv-python
labelme
matplotlib
albumentations
numpy
```

---

## ⚙️ Installation

1. **Clone the repository**

```bash
git clone <your-repo-url>
cd face-detection
```

2. **Create a virtual environment** (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

3. **Install dependencies**

```bash
pip install tensorflow opencv-python labelme matplotlib albumentations numpy
```

---

## 📁 Project Structure

```
face-detection/
│
├── data/
│   ├── images/          # Raw captured images
│   ├── labels/          # LabelMe JSON annotations
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── val/
│       ├── images/
│       └── labels/
│
├── aug_data/
│   ├── train/
│   ├── test/
│   └── val/
│
├── logs/                # TensorBoard logs
├── facetracker.h5       # Saved trained model
└── FaceDetection.ipynb  # Main notebook
```

---

## 🚀 Usage

### Step 1 — Collect Images

Run the notebook's image collection cell. It captures **30 images** from your webcam and saves them to `data/images/`.

> ⚠️ If your webcam doesn't open, change `cv2.VideoCapture(1)` → `cv2.VideoCapture(0)` in the notebook.

### Step 2 — Annotate with LabelMe

```bash
labelme
```

Open your images, draw bounding boxes around faces, and save the JSON annotations to `data/labels/`.

### Step 3 — Split Data

Manually distribute images into train / test / val folders using roughly a **70 / 15 / 15** split. The notebook will move matching label files automatically.

### Step 4 — Train the Model

Run all cells in the notebook sequentially. Training runs for **10 epochs** by default.

Monitor training with TensorBoard:

```bash
tensorboard --logdir logs/
```

### Step 5 — Real-Time Detection

Run the final cell to launch live face detection from your webcam. Press **`q`** to quit.

---

## 🧠 Model Architecture

The model uses **VGG16** (pretrained, top excluded) as a shared backbone with two output heads:

| Head | Layers | Output | Loss |
|---|---|---|---|
| Classification | GlobalMaxPool → Dense(2048) → Dense(1) | Face / No Face | Binary Crossentropy |
| Regression | GlobalMaxPool → Dense(2048) → Dense(4) | Bounding Box coords | Custom Localization Loss |

**Total loss** = Localization Loss + 0.5 × Classification Loss

---

## 📊 Training

| Parameter | Value |
|---|---|
| Input size | 120 × 120 × 3 |
| Batch size | 8 |
| Epochs | 10 |
| Optimizer | Adam (lr=0.0001, decay) |
| Augmentations per image | 60 |

---

## 📝 Notes

- On **Mac/Linux**, update path separators in the notebook from `\\` to `/`
- `tensorflow-gpu` is not needed for TF 2.x — GPU support is built in
- The model is saved as `facetracker.h5` and can be reloaded with `tf.keras.models.load_model()`

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
