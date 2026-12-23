import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from PIL import Image
import streamlit as st

# Configure subdirectories dynamically based on environment
base_path = '.'
data_path = os.path.join(base_path, 'data')
results_path = os.path.join(base_path, 'results')

os.makedirs(data_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

# Dynamic Generation of CSV Data if not found
csv_file = os.path.join(data_path, 'patient_metadata.csv')
if not os.path.exists(csv_file):
    np.random.seed(101)
    n_samples = 50
    patient_ids = [f'PAT_{i:03d}' for i in range(1, n_samples + 1)]
    ages = np.random.randint(18, 80, size=n_samples)
    genders = np.random.choice(['Male', 'Female'], size=n_samples)
    diagnosis = np.random.choice(['Glioma', 'Meningioma', 'Pituitary', 'No Tumor'], size=n_samples, p=[0.3, 0.3, 0.2, 0.2])
    
    tumor_sizes = []
    severity = []
    for diag in diagnosis:
        if diag == 'No Tumor':
            tumor_sizes.append(0.0)
            severity.append('Normal')
        else:
            size = round(np.random.uniform(1.0, 6.0), 2)
            tumor_sizes.append(size)
            severity.append('Mild' if size < 2.5 else ('Moderate' if size < 4.5 else 'Severe'))

    df_dummy = pd.DataFrame({
        'Patient_ID': patient_ids,
        'Age': ages,
        'Gender': genders,
        'Diagnosis': diagnosis,
        'Tumor_Size_cm': tumor_sizes,
        'Severity_Level': severity
    })
    df_dummy.to_csv(csv_file, index=False)

# Dynamic Generation of Plot Assets if not found
metrics_img = os.path.join(results_path, 'training_metrics.png')
if not os.path.exists(metrics_img):
    epochs = list(range(1, 16))
    train_loss = [0.65, 0.52, 0.44, 0.38, 0.33, 0.29, 0.25, 0.22, 0.19, 0.17, 0.15, 0.13, 0.12, 0.10, 0.09]
    val_loss = [0.58, 0.49, 0.42, 0.39, 0.35, 0.31, 0.28, 0.26, 0.25, 0.24, 0.23, 0.22, 0.22, 0.21, 0.21]
    
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train_loss, 'bo-', label='Train Loss')
    ax.plot(epochs, val_loss, 'ro-', label='Val Loss')
    ax.set_title('Training & Validation Loss')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(metrics_img)
    plt.close()

cm_img = os.path.join(results_path, 'confusion_matrix.png')
if not os.path.exists(cm_img):
    labels = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']
    cm_data = np.array([[24, 1, 0, 0], [1, 26, 1, 1], [1, 3, 18, 2], [1, 0, 1, 20]])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Brain Tumor Classification - Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(cm_img)
    plt.close()

# Streamlit Application Interface
st.set_page_config(
    page_title="Brain Tumor Detection & Analysis",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Brain Tumor Detection & Analytics Platform")
st.write("Welcome to the Interactive Deep Learning Clinical Analytics Dashboard.")

menu = st.sidebar.selectbox("Navigation Menu", ["Project Overview", "Clinical Patient Records", "Model Performance Metrics"])

if menu == "Project Overview":
    st.header("📌 Project Overview")
    st.write("""
    This system assists clinical teams in mapping and exploring medical records for patients being analyzed for brain tumor classification.
    - **Classes**: Glioma, Meningioma, Pituitary, or No Tumor (Normal).
    - **Technology**: Streamlit, Pandas, Matplotlib, and Git workflow integration.
    """)

elif menu == "Clinical Patient Records":
    st.header("📊 Clinical Spreadsheet Data")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        st.dataframe(df, use_container_width=True)

        st.subheader("Quick Metrics Summary")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Patient Entries", len(df))
        with col2:
            avg_size = df[df['Tumor_Size_cm'] > 0]['Tumor_Size_cm'].mean()
            st.metric("Average Tumor Size (cm)", f"{avg_size:.2f} cm")
    else:
        st.warning("Patient clinical spreadsheet not found.")

elif menu == "Model Performance Metrics":
    st.header("📈 Model Training & Evaluation Curves")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Loss & Accuracy Graph")
        if os.path.exists(metrics_img):
            st.image(Image.open(metrics_img), use_container_width=True)
        else:
            st.info("Training metrics graph image not found.")

    with col2:
        st.subheader("Confusion Matrix Graph")
        if os.path.exists(cm_img):
            st.image(Image.open(cm_img), use_container_width=True)
        else:
            st.info("Confusion Matrix graph image not found.")
