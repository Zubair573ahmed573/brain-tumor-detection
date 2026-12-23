# Brain Tumor Detection & Classification using Deep Learning

## 📌 Project Overview
This repository contains an End-to-End deep learning and data analytics system for the detection and multi-class classification of brain tumors (Glioma, Meningioma, Pituitary, or Normal) from brain MRI scans.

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

## 📊 Clinical Dataset Metadata (Spreadsheet Preview)
The `patient_metadata.csv` contains patient demographics, diagnosis classification, tumor sizes (in cm), and calculated severity levels used during cohort study statistical evaluations.

### Sample Records Preview:
| Patient_ID   |   Age | Gender   | Diagnosis_Class   |   Tumor_Size_cm |
|:-------------|------:|:---------|:------------------|----------------:|
| PAT_001      |    58 | Male     | Meningioma        |            2.56 |
| PAT_002      |    71 | Male     | No Tumor          |            0    |
| PAT_003      |    48 | Female   | No Tumor          |            0    |
| PAT_004      |    34 | Male     | Meningioma        |            3.34 |
| PAT_005      |    62 | Female   | Meningioma        |            3.01 |

---

## 📈 Model Performance & Evaluation Results
Here are the visualization charts generated dynamically from model outputs during training and validation metrics mapping:

### 1. Loss & Accuracy curves over 15 Epochs
![Training Metrics](results/training_metrics.png)

### 2. Multi-Class Prediction Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

---

## 🚀 Getting Started
1. Run the preprocessing scripts to load and partition raw DICOM/PNG files.
2. Run the main python script to trigger evaluation outputs:
   ```bash
   python main.py
   ```
3. View generated output evaluation graphs under the `/results/` directory.
