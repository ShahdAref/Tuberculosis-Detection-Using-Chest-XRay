# Tuberculosis Detection Using Chest X-Ray Images

## Overview
A research and educational computer vision project for binary classification of chest X-ray images into Normal and Tuberculosis (TB) classes. It combines a custom convolutional neural network (CNN), a desktop graphical interface, and gradient-based visual explanations (Grad-CAM).

## Features
- RGB image resizing to 224 × 224 and pixel normalization.
- Custom CNN trained with TensorFlow and Keras.
- Binary classification with softmax scores.
- Desktop image selection for JPG, JPEG and PNG files using CustomTkinter.
- Original image, heatmap and overlay visualization. An activation-map fallback is used if gradients are unavailable; it is not Grad-CAM.
- Evaluation using a classification report, confusion matrix and Matthews correlation coefficient (MCC).

## Model architecture
| Stage | Configuration |
|---|---|
| Input | 224 × 224 × 3 |
| Conv 1 + pooling | 32 filters, 5 × 5; max pooling 3 × 3, stride 1 |
| Conv 2 + pooling | 64 filters, 3 × 3; max pooling 3 × 3, stride 3 |
| Conv 3 + pooling | 96 filters, 3 × 3; max pooling 3 × 3, stride 3 |
| Conv 4 + pooling | 96 filters, 3 × 3; max pooling 3 × 3, stride 3 |
| Classifier | Flatten, Dense 512 (ReLU), Dropout 0.5, Dense 2 (softmax) |

All convolution layers use ReLU and same padding. Training uses Adam (learning rate 0.001), sparse categorical cross-entropy, batch size 32, up to 50 epochs, early stopping on validation loss (patience 5), and checkpointing on validation accuracy.

## Reported results
The supplied confusion matrix contains 600 test images (300 Normal, 300 TB). Metrics below are calculated from that matrix, not from a new execution.

| Metric | Value |
|---|---:|
| Accuracy | 99.17% |
| TB precision | 99.33% |
| TB recall / sensitivity | 99.00% |
| TB F1-score | 99.16% |
| Specificity | 99.33% |
| MCC | 0.9833 |

![Reported confusion matrix](results/confusion_matrix.webp)

The matrix shows 298 true negatives, 297 true positives, 2 false positives and 3 false negatives. The dataset source, patient-level separation and external validation have not been established in the supplied files. These results do not establish clinical performance.

## Sample inference outputs

The following screenshots show the original input, an explanation heatmap and the overlay with the predicted class and softmax score. The displayed label is a model prediction, not a verified ground-truth label. All three examples were predicted as TB.

### Sample 1 — TB (64.30%)
![Sample 1 prediction](results/Chest_prediction.webp)

### Sample 2 — TB (99.76%)
![Sample 2 prediction](results/normal-lung_prediction.webp)

The source filename suggests a normal lung, but its true label has not been verified. If it is confirmed normal, this is a false positive.

### Sample 3 — TB (99.98%)
![Sample 3 prediction](results/sample3_prediction.webp)

These illustrative outputs are not an additional test-set evaluation. Heatmaps highlight model activations or attribution, not confirmed disease locations. Some responses appear near image borders, which warrants investigation of possible shortcut learning. The original software can fall back to an activation map when gradients are unavailable; the screenshots alone cannot establish which method was used. Softmax scores are not calibrated clinical probabilities.

## Pretrained Model

Download the pretrained CNN model from the link below:

[Download Pretrained Model](https://github.com/ShahdAref/Tuberculosis-Detection-Using-Chest-XRay/releases/download/v1.0.0/best_tb_model.keras)

Place the downloaded model in the project root directory.

To launch the application, run:

python testing.py
## Project structure
```text
├── training.py
├── EVALUATION.py
├── testing.py
├── requirements.txt
├── .gitignore
├── README.md
└── results/
    ├── confusion_matrix.webp
    ├── Chest_prediction.webp
    ├── normal-lung_prediction.webp
    └── sample3_prediction.webp
```

## Installation and usage
Open the project folder in Visual Studio Code, open a terminal in that folder, and run the following commands. Python 3.12 was reported to run the desktop application after installing dependencies. Exact package versions have not been recorded.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Windows, use the virtual environment interpreter explicitly as shown below. Tkinter must be available in the Python installation.

### Run the desktop application
Obtain your trusted trained `best_tb_model.keras` file and place it in the project root. It is not included in this repository bundle. Alternatively train the model as described below.

```powershell
.venv\Scripts\python.exe testing.py
```

Click ADD and select a chest X-ray image. The application displays its predicted label, model score and visual explanation. The score is not a calibrated probability of disease.

### Train the model
Obtain a properly licensed, de-identified dataset and organize it locally as follows. Use class folder names in the order shown to ensure the intended label mapping (Normal = 0, TB = 1).

```text
dataset/
├── train/
│   ├── Normal/
│   └── TB/
├── val/
│   ├── Normal/
│   └── TB/
└── test/
    ├── Normal/
    └── TB/
```

The original dataset source and training/validation counts were not supplied. Do not assume that an arbitrary replacement dataset will reproduce the reported results.

```powershell
.venv\Scripts\python.exe training.py
```

The training script creates `best_tb_model.keras` based on validation accuracy and evaluates the in-memory model restored by early stopping; these can be different checkpoints.

### Evaluate the saved checkpoint
```powershell
.venv\Scripts\python.exe EVALUATION.py
```

## Limitations
This is an educational research prototype, not a clinically validated diagnostic tool. Do not use it to diagnose or rule out tuberculosis. Dataset provenance, independent validation, calibration and patient-level split integrity require further verification. The dependencies are unpinned because the original environment was not supplied. The packaged scripts have been syntax checked but not run end-to-end with the missing dataset and model.
