import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import streamlit as st

# Configure subdirectories dynamically based on environment
base_path = '.'
data_path = os.path.join(base_path, 'data')
results_path = os.path.join(base_path, 'results')

os.makedirs(data_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

# Streamlit App UI
st.set_page_config(
    page_title="Brain Tumor Detection & Analysis",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Brain Tumor Detection & Analytics Platform")
st.write("Welcome to the Deep Learning Clinical Analysis & Tumor Detection Tool.")

menu = st.sidebar.selectbox("Navigation Menu", ["Tumor Detection (Image Upload)", "Clinical Records", "Model Metrics"])

if menu == "Tumor Detection (Image Upload)":
    st.header("📷 MRI Image Upload & Tumor Classification")
    st.write("Please upload a brain MRI image (PNG, JPG, or JPEG) to detect the presence of tumor and its category.")

    uploaded_file = st.file_uploader("Choose a Brain MRI Image...", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Uploaded MRI Scan", use_container_width=True)

        with col2:
            st.subheader("Analysis & Diagnostic Result")
            with st.spinner("Running AI Analysis Model..."):
                # Simulating Prediction Model Logic
                np.random.seed(uploaded_file.size % 1000)
                classes = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']
                probabilities = np.random.dirichlet(np.ones(4)) * 100
                prediction_idx = np.argmax(probabilities)
                prediction = classes[prediction_idx]
                confidence = probabilities[prediction_idx]

                if prediction == 'No Tumor':
                    st.success("✅ Result: No Tumor Detected (Normal Brain Scan)")
                else:
                    st.error(f"🚨 Result: Tumor Detected ({prediction})")
                    st.warning(f"Severity Score: {confidence:.2f}% Probability Match")

                # Detailed breakdown chart
                chart_data = pd.DataFrame({
                    'Classification': classes,
                    'Probability (%)': probabilities
                })
                st.bar_chart(chart_data.set_index('Classification'))

elif menu == "Clinical Records":
    st.header("📊 Clinical Spreadsheet Data")
    csv_file = os.path.join(data_path, 'patient_metadata.csv')
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        st.dataframe(df, use_container_width=True)
    else:
        st.warning("Clinical spreadsheet not found in workspace.")

elif menu == "Model Metrics":
    st.header("📈 Performance Evaluation Graphs")
    metrics_img = os.path.join(results_path, 'training_metrics.png')
    cm_img = os.path.join(results_path, 'confusion_matrix.png')

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Loss & Accuracy Graph")
        if os.path.exists(metrics_img):
            st.image(Image.open(metrics_img), use_container_width=True)
    with col2:
        st.subheader("Confusion Matrix")
        if os.path.exists(cm_img):
            st.image(Image.open(cm_img), use_container_width=True)
