# 🔬 Skin Disease Classification from Images using Deep Learning

A final-year major project that classifies 7 skin conditions from dermoscopic images using CNNs and Transfer Learning (MobileNetV2), served via a Flask web application.

---

## 📁 Project Structure

```
SkinDiseaseProject/
├── dataset/                        # HAM10000 images & CSV (download separately)
├── models/                         # Saved model files
│   ├── skin_disease_model.h5
│   └── class_names.npy
├── notebooks/
│   └── train_model.py              # Full training pipeline
├── app/
│   ├── app.py                      # Flask backend
│   ├── static/
│   │   ├── css/style.css
│   │   └── js/main.js
│   └── templates/
│       └── index.html
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone / Download
```bash
git clone <your-repo-url>
cd SkinDiseaseProject
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Dataset
```bash
# Install Kaggle CLI
pip install kaggle

# Place your kaggle.json in ~/.kaggle/
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000
unzip skin-cancer-mnist-ham10000.zip -d dataset/
```

### 4. Train the Model
```bash
cd notebooks
python train_model.py
```
This saves `models/skin_disease_model.h5` and `models/class_names.npy`.

### 5. Run the Web App
```bash
cd app
python app.py
```
Open `http://localhost:5000` in your browser.

---

## 🧠 Model Architecture

| Layer Type          | Details                          |
|---------------------|----------------------------------|
| Base Model          | MobileNetV2 (ImageNet pretrained)|
| GlobalAveragePooling| Spatial feature compression      |
| Dense               | 256 units, ReLU                  |
| BatchNormalization  | Stabilize training               |
| Dropout             | 0.5 (prevent overfitting)        |
| Output Dense        | 7 units, Softmax                 |

**Input:** 128×128×3  |  **Output:** 7-class probabilities

---

## 🏥 Diseases Classified

| Code   | Disease                  | Risk Level |
|--------|--------------------------|-----------|
| nv     | Melanocytic Nevi (Mole)  | Low       |
| mel    | Melanoma                 | High      |
| bkl    | Benign Keratosis         | Low       |
| bcc    | Basal Cell Carcinoma     | Medium    |
| akiec  | Actinic Keratoses        | Medium    |
| vasc   | Vascular Lesion          | Low       |
| df     | Dermatofibroma           | Low       |

---

## 📊 Performance Metrics

- **Accuracy** – overall correct predictions
- **Precision** – correct positives / all predicted positives
- **Recall** – correct positives / all actual positives
- **F1-Score** – harmonic mean of precision & recall
- **Confusion Matrix** – per-class breakdown

---

## ☁️ Deployment

### Render
1. Create `render.yaml` with `startCommand: python app/app.py`
2. Push to GitHub → connect repo on render.com

### HuggingFace Spaces
1. Use `gradio` interface instead of Flask
2. Upload `app.py`, `requirements.txt`, `models/` folder
3. Set Space SDK to Gradio

### Railway
```bash
# Install Railway CLI
railway login
railway init
railway up
```

---

## ⚠️ Disclaimer

This system is for **educational and research purposes only**. It is **not** a certified medical device and should **not** replace professional dermatological diagnosis.

---

## 🎓 Credits

- Dataset: [HAM10000 – Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- Framework: TensorFlow / Keras
- Backend: Flask
