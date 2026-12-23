# Brain Tumor Detection & Classification using Deep Learning

## 📌 Project Overview
This repository containing an End-to-End deep learning and data analytics system for the detection and multi-class classification of brain tumors (Glioma, Meningioma, Pituitary, or Normal) from MRI scans.

## 📂 Folder Structure
```text
brain_tumor_project/
├── data/
│   ├── train/                 # Training MRI dataset partition
│   │   ├── tumor/
│   │   └── normal/
│   ├── val/                   # Validation MRI dataset partition
│   │   ├── tumor/
│   │   └── normal/
│   └── patient_metadata.csv   # Detailed clinical spreadsheet of patients
├── models/
│   └── best_model_weights.h5  # Saved neural network model
├── results/
│   ├── training_metrics.png   # Performance loss/accuracy graphs
│   └── confusion_matrix.png   # Class-wise prediction comparison graph
└── README.md                  # Project overview and usage guide
```

## 📊 Data Summary
The `patient_metadata.csv` contains patient demographics, diagnosis, tumor sizing, severity metrics, and classification flags used for statistical evaluations.

## 🚀 Getting Started
1. Run the preprocessing notebooks to prepare the images.
2. Execute model training in `/models`.
3. Evaluate your graphs saved inside `/results`.
