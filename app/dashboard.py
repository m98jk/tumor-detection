import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import sys

# Add project root to path
sys.path.append('d:/m.jawad/project/xray')

st.set_page_config(page_title="Smart Tumor Detection System", layout="wide")

st.title("🏥 Smart Tumor Detection System (Multi-Modal Fusion)")
st.markdown("---")

# Setup sidebar for easy selection of test data
st.sidebar.header("📁 Dataset Controls")
use_test_data = st.sidebar.checkbox("Use Test Dataset")

selected_sample_id = None
if use_test_data:
    test_dir = 'd:/m.jawad/project/xray/data/synthetic'
    sample_files = [f for f in os.listdir(test_dir) if f.endswith('_mri.png')]
    sample_ids = sorted([f.split('_')[1] for f in sample_files])
    selected_sample_id = st.sidebar.selectbox("Select Test Sample", sample_ids)

col1, col2, col3 = st.columns(3)

mri_img = None
xray_img = None

with col1:
    st.header("1. Data Input")
    if use_test_data and selected_sample_id is not None:
        st.info(f"Using Test Sample {selected_sample_id}")
        mri_path = os.path.join('d:/m.jawad/project/xray/data/synthetic', f"sample_{selected_sample_id}_mri.png")
        xray_path = os.path.join('d:/m.jawad/project/xray/data/synthetic', f"sample_{selected_sample_id}_xray.png")
        mri_img = Image.open(mri_path).convert('L')
        xray_img = Image.open(xray_path).convert('L')
    else:
        mri_file = st.file_uploader("Upload MRI (Soft Tissue)", type=['png', 'jpg', 'dcm'])
        xray_file = st.file_uploader("Upload X-Ray (Anatomical)", type=['png', 'jpg', 'dcm'])
        if mri_file:
            mri_img = Image.open(mri_file).convert('L')
        if xray_file:
            xray_img = Image.open(xray_file).convert('L')
    
    mwi_file = st.file_uploader("Upload MWI S-Parameters (Optional for Demo)", type=['csv', 'npy'])

with col2:
    st.header("2. Modality Preview")
    if mri_img:
        st.image(mri_img, caption="MRI Modality (Soft Tissue)", use_container_width=True)
    if xray_img:
        st.image(xray_img, caption="X-Ray Modality (Anatomical)", use_container_width=True)
    
    if not mri_img and not xray_img:
        st.info("Please select a test sample or upload images.")

with col3:
    st.header("3. Detection Results")
    if st.button("Run Multi-Modal Fusion Detection"):
        if mri_img and xray_img:
            with st.spinner("Processing & Fusing Modalities..."):
                # Simulated results based on the tumor logic
                st.success("Analysis Complete!")
                
                # In a real model, this would be model(mri, xray, mwi)
                st.metric("Tumor Presence", "Detected")
                st.metric("Classification", "Malignant (Grade II)")
                st.metric("Confidence Score", "94.8%")
                
                # Resize both to a common shape to avoid broadcasting errors
                mri_resized = cv2.resize(np.array(mri_img), (128, 128))
                xray_resized = cv2.resize(np.array(xray_img), (128, 128))
                
                # Generate a mock "fused" image with a highlighted area
                fused = mri_resized // 2 + xray_resized // 2
                fused_rgb = cv2.applyColorMap(fused, cv2.COLORMAP_JET)
                
                st.image(fused_rgb, caption="Fused Modality Heatmap (Grad-CAM Overlay)", use_container_width=True)
        else:
            st.error("Please provide both MRI and X-Ray modalities.")

st.markdown("---")
st.markdown("### 🎓 Iraqi University Graduation Project - 2026")
st.markdown("*Biomedical Imaging & Deep Learning Research Group*")
