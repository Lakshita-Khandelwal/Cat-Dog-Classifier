# 🐱🐶 Cat vs Dog Image Classifier

A binary image classification project built in Python using **Transfer Learning** with **MobileNetV2** and **TensorFlow/Keras**. The model is trained on the classic Cats vs Dogs dataset and achieves over **99% validation accuracy** in just 10 epochs.

---

## 📋 Overview

This project fine-tunes a pre-trained MobileNetV2 model (trained on ImageNet) to classify images as either a cat or a dog. The base model's weights are frozen and only a small custom classification head is trained, making it fast, lightweight, and highly accurate.

The notebook was developed and run on **Google Colab** with a **T4 GPU**.

---

## 🏆 Results

| Epoch | Train Accuracy | Val Accuracy | Val Loss |
|-------|---------------|--------------|----------|
| 1     | 87.70%        | 98.47%       | 0.0515   |
| 2     | 95.65%        | 98.71%       | 0.0427   |
| 3     | 95.54%        | 98.76%       | 0.0397   |
| 5     | 96.25%        | 98.76%       | 0.0356   |
| 7     | 96.66%        | 98.86%       | 0.0352   |
| 9     | 96.19%        | **99.01%**   | 0.0334   |
| 10    | 96.28%        | 98.52%       | 0.0379   |

**Best validation accuracy: 99.01% (Epoch 9)**

---

## 🧠 Model Architecture

The model uses a **frozen MobileNetV2** backbone with a lightweight classification head:

```
Input (224 × 224 × 3)
        ↓
Data Augmentation (RandomFlip, RandomRotation)
        ↓
MobileNetV2 Preprocessing (preprocess_input)
        ↓
MobileNetV2 backbone — frozen (2,257,984 params)
        ↓
GlobalAveragePooling2D
        ↓
Dropout (0.2)
        ↓
Dropout (0.2)
        ↓
Dense(1, activation='sigmoid')   ← binary output
```

| Parameter Group     | Count      |
|---------------------|------------|
| Total params        | 2,259,265  |
| Trainable params    | 1,281      |
| Non-trainable params| 2,257,984  |

Only **1,281 parameters** are trained — the rest come pre-trained from ImageNet.

---

## 📁 Dataset

- **Training set:** 8,005 images (2 classes — cats and dogs)
- **Test/Validation set:** 2,023 images
- **Input size:** 224 × 224 pixels
- **Batch size:** 32
- **Label mode:** Integer (`0` = cat, `1` = dog — inferred from folder names)

The dataset is expected as two zip files uploaded to Google Colab:

```
/content/TRAIN.zip   → extracts to /content/TRAIN/
/content/TEST.zip    → extracts to /content/TEST/
```

Each folder should follow the standard Keras directory structure:

```
TRAIN/
├── cats/
│   ├── cat.001.jpg
│   └── ...
└── dogs/
    ├── dog.001.jpg
    └── ...
```

---

## ⚙️ Tech Stack

| Tool | Version / Notes |
|------|----------------|
| Python | 3.x |
| TensorFlow / Keras | 2.x |
| MobileNetV2 | Pre-trained on ImageNet |
| Google Colab | T4 GPU runtime |
| NumPy | (via TensorFlow) |

---

## 🚀 Getting Started

### Running on Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/) and upload `catdog.ipynb`
2. Set the runtime to **GPU** → Runtime → Change runtime type → T4 GPU
3. Upload `TRAIN.zip` and `TEST.zip` to `/content/` in the Colab file browser
4. Run all cells in order

### Running Locally

```bash
# Install dependencies
pip install tensorflow

# Launch the notebook
jupyter notebook catdog.ipynb
```

Update the dataset paths in the notebook from `/content/TRAIN` and `/content/TEST` to your local directories.

---

## 🔧 Key Design Choices

**Transfer Learning with frozen base** — MobileNetV2's ImageNet weights already capture rich feature representations. By freezing the base and only training the classification head, training is fast (~17–23 seconds per epoch on T4) and overfitting is reduced.

**Data Augmentation** — Random horizontal flipping and rotation (±20°) are applied during training to improve generalisation without needing more data.

**MobileNetV2 preprocessing** — Images are scaled using `preprocess_input` from the MobileNetV2 module, which normalises pixel values to the range expected by the backbone (−1 to 1).

**Double Dropout** — Two consecutive Dropout(0.2) layers are applied after pooling to further regularise the classification head.

**Binary cross-entropy + sigmoid** — Since this is a two-class problem, the model outputs a single sigmoid neuron. Predictions > 0.5 = dog, ≤ 0.5 = cat.

---

## 📊 Training Configuration

```python
optimizer  = 'adam'
loss       = 'binary_crossentropy'
metrics    = ['accuracy']
epochs     = 10
batch_size = 32
image_size = (224, 224)
```

---

## 🏷️ Suggested GitHub Topics

```
deep-learning  transfer-learning  mobilenetv2  tensorflow  keras
image-classification  computer-vision  cats-vs-dogs  binary-classification
google-colab  python  convolutional-neural-network
```

---

## 📝 License

This project is open for educational use. The Cats vs Dogs dataset is originally from the [Kaggle Dogs vs. Cats competition](https://www.kaggle.com/c/dogs-vs-cats).
