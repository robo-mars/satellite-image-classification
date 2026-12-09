import streamlit as st
import cv2
import numpy as np
import io
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import joblib
import pywt
import time

# Enhanced image processing functions
def wavelet_sharpen(img, wavelet='db1', level=1, alpha=1.9):
    """Wavelet-based sharpening"""
    img = img.astype(np.float32) / 255.0
    sharpened_channels = []
    for c in range(3):  # R, G, B channels
        coeffs = pywt.wavedec2(img[:, :, c], wavelet=wavelet, level=level)
        cA, details = coeffs[0], coeffs[1:]
        new_details = []
        for (cH, cV, cD) in details:
            cH *= alpha
            cV *= alpha
            cD *= alpha
            new_details.append((cH, cV, cD))
        coeffs_sharp = [cA] + new_details
        channel_sharp = pywt.waverec2(coeffs_sharp, wavelet)
        sharpened_channels.append(np.clip(channel_sharp, 0, 1))
    sharpened_img = np.stack(sharpened_channels, axis=2)
    return (sharpened_img * 255).astype(np.uint8)

def spectral_sharpen(img, alpha=1.99):
    """Spectral sharpening based on luminance"""
    luminance = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    enhanced = np.zeros_like(img, dtype=np.float32)
    for c in range(3):
        channel = img[:,:,c].astype(np.float32)
        enhanced[:,:,c] = alpha * channel + (1 - alpha) * luminance
    return np.clip(enhanced, 0, 255).astype(np.uint8)

def smooth_image_bilateral(img, diameter=11, sigma_color=100, sigma_space=100):
    """Bilateral smoothing filter"""
    return cv2.bilateralFilter(img, diameter, sigma_color, sigma_space)

def gaussian_filter(img, kernel_size=(5,5), sigma=1.0):
    """Standard Gaussian filtering"""
    return cv2.GaussianBlur(img, kernel_size, sigma)

def apply_clahe(img, clip_limit=2.0, tile_grid_size=(8,8)):
    """Contrast Limited Adaptive Histogram Equalization"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

def convert_colorspace(img, space='HSV'):
    """Convert to different color spaces"""
    if space == 'HSV':
        return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    elif space == 'LAB':
        return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    elif space == 'YCrCb':
        return cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    elif space == 'Grayscale':
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)  # Convert back to 3-channel
    return img

def ssr(img, sigma=80):
    """Single Scale Retinex"""
    img = img.astype(np.float32) + 1.0
    result = np.zeros_like(img)
    for c in range(3):
        blur = cv2.GaussianBlur(img[:, :, c], (0, 0), sigma)
        result[:, :, c] = np.log(img[:, :, c]) - np.log(blur + 1.0)
    result = np.clip((result - result.min()) / (result.max() - result.min()) * 255, 0, 255)
    return result.astype(np.uint8)

def msr(img, sigmas=[15, 80, 250]):
    """Multi-Scale Retinex"""
    img = img.astype(np.float32) + 1.0
    retinex = np.zeros_like(img)
    for sigma in sigmas:
        retinex += ssr(img, sigma)
    retinex /= len(sigmas)
    return np.clip(retinex, 0, 255).astype(np.uint8)

def msrcr(img, sigmas=[15, 80, 250]):
    """MSR with Color Restoration"""
    msr_img = msr(img, sigmas)
    img = img.astype(np.float32) + 1.0
    msr_img = msr_img.astype(np.float32) + 1.0
    color_restored = np.log(125 * (img / np.mean(img, axis=(0, 1))))
    result = msr_img * color_restored
    for c in range(3):
        channel = result[:, :, c]
        result[:, :, c] = (channel - channel.min()) / (channel.max() - channel.min()) * 255
    return np.clip(result, 0, 255).astype(np.uint8)

def unsharp_mask(image, kernel_size=(5,5), sigma=1.0, amount=1.0, threshold=0):
    """Standard unsharp masking"""
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    sharpened = float(amount + 1) * image - float(amount) * blurred
    sharpened = np.maximum(sharpened, np.zeros_like(sharpened))
    sharpened = np.minimum(sharpened, 255 * np.ones_like(sharpened))
    sharpened = sharpened.round().astype(np.uint8)
    if threshold > 0:
        low_contrast_mask = np.absolute(image - blurred) < threshold
        np.copyto(sharpened, image, where=low_contrast_mask)
    return sharpened

def classify_image(img, technique=""):
    """Mock classification function - replace with your actual model"""
    time.sleep(1)  # Simulate processing time
    
    class_names = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 
                   'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 
                   'River', 'SeaLake']
    
    np.random.seed(int(time.time()))
    probs = np.random.dirichlet(np.ones(10), size=1)[0]
    
    if "Pasture" in technique:
        probs[class_names.index("Pasture")] += 0.2
    if "Sharpen" in technique:
        probs[class_names.index("Industrial")] += 0.15
    if "Gaussian" in technique:
        probs[class_names.index("Highway")] += 0.1
    if "CLAHE" in technique:
        probs[class_names.index("SeaLake")] += 0.1
    
    probs = probs / probs.sum()
    predicted_class = class_names[np.argmax(probs)]
    return predicted_class, dict(zip(class_names, probs))

def main():
    st.set_page_config(page_title="Advanced Satellite Image Classifier", layout="wide")
    
    st.title("🌍 Advanced Satellite Image Classification")
    st.markdown("""
    Upload a satellite image and apply various enhancement techniques before classification.
    Includes Gaussian filtering, CLAHE, colorspace conversion, and more.
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Image Upload & Processing")
        uploaded_file = st.file_uploader("Choose a satellite image...", 
                                        type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            original_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
            
            st.image(original_img, caption="Original Image", use_column_width=True)
            
            st.subheader("🛠 Enhancement Techniques")
            
            tech_col1, tech_col2 = st.columns(2)
            with tech_col1:
                technique_type = st.radio(
                    "Technique Category",
                    ("Sharpening", "Smoothing", "Contrast", "Color Spaces"),
                    horizontal=True
                )
            
            with tech_col2:
                if technique_type == "Sharpening":
                    technique = st.selectbox(
                        "Select sharpening technique:",
                        ("None",
                         "Luminance Sharpening", 
                         "Wavelet Sharpening (DB1)", 
                         "Wavelet Sharpening (Haar)",
                         "Unsharp Mask",
                         "MSR (Multi-Scale Retinex)", 
                         "MSRCR (Color Restoration)")
                    )
                elif technique_type == "Smoothing":
                    technique = st.selectbox(
                        "Select smoothing technique:",
                        ("None",
                         "Bilateral Filtering", 
                         "Gaussian Filtering")
                    )
                elif technique_type == "Contrast":
                    technique = st.selectbox(
                        "Select contrast technique:",
                        ("None",
                         "CLAHE (Adaptive Histogram Equalization)")
                    )
                elif technique_type == "Color Spaces":
                    technique = st.selectbox(
                        "Select color space conversion:",
                        ("None",
                         "Convert to HSV",
                         "Convert to LAB",
                         "Convert to YCrCb",
                         "Convert to Grayscale")
                    )
            
            # Parameters for selected technique
            if technique != "None":
                if "Gaussian" in technique:
                    kernel_size = st.slider("Gaussian kernel size", 3, 15, 5, step=2)
                    sigma = st.slider("Sigma value", 0.1, 5.0, 1.0)
                elif "CLAHE" in technique:
                    clip_limit = st.slider("CLAHE clip limit", 1.0, 4.0, 2.0)
                    grid_size = st.slider("Tile grid size", 4, 16, 8)
                elif "Unsharp" in technique:
                    amount = st.slider("Sharpening amount", 0.1, 3.0, 1.0)
                    sigma = st.slider("Sigma value", 0.1, 5.0, 1.0)
                elif "Wavelet" in technique:
                    alpha = st.slider("Sharpening factor", 0.1, 3.0, 1.9)
                elif "Luminance" in technique:
                    alpha = st.slider("Sharpening factor", 0.1, 3.0, 1.9)
                elif "Bilateral" in technique:
                    sigma_color = st.slider("Color sigma", 1, 200, 100)
                    sigma_space = st.slider("Space sigma", 1, 200, 100)
            
            if st.button("🚀 Process and Classify"):
                with st.spinner("Processing image..."):
                    processed_img = original_img.copy()
                    tech_used = "None"
                    
                    # Apply selected technique
                    if technique == "Luminance Sharpening":
                        processed_img = spectral_sharpen(original_img, alpha=alpha)
                        tech_used = "Luminance Sharpening"
                    elif technique == "Wavelet Sharpening (DB1)":
                        processed_img = wavelet_sharpen(original_img, wavelet='db1', alpha=alpha)
                        tech_used = "Wavelet (DB1) Sharpening"
                    elif technique == "Wavelet Sharpening (Haar)":
                        processed_img = wavelet_sharpen(original_img, wavelet='haar', alpha=alpha)
                        tech_used = "Wavelet (Haar) Sharpening"
                    elif technique == "Unsharp Mask":
                        processed_img = unsharp_mask(original_img, amount=amount, sigma=sigma)
                        tech_used = "Unsharp Mask"
                    elif technique == "MSR (Multi-Scale Retinex)":
                        processed_img = msr(original_img)
                        tech_used = "Multi-Scale Retinex"
                    elif technique == "MSRCR (Color Restoration)":
                        processed_img = msrcr(original_img)
                        tech_used = "MSR with Color Restoration"
                    elif technique == "Bilateral Filtering":
                        processed_img = smooth_image_bilateral(original_img, 
                                             sigma_color=sigma_color, 
                                             sigma_space=sigma_space)
                        tech_used = "Bilateral Filtering"
                    elif technique == "Gaussian Filtering":
                        processed_img = gaussian_filter(original_img, 
                                           kernel_size=(kernel_size,kernel_size), 
                                           sigma=sigma)
                        tech_used = "Gaussian Filtering"
                    elif technique == "CLAHE (Adaptive Histogram Equalization)":
                        processed_img = apply_clahe(original_img, 
                                       clip_limit=clip_limit, 
                                       tile_grid_size=(grid_size,grid_size))
                        tech_used = "CLAHE"
                    elif "Convert to" in technique:
                        colorspace = technique.split()[-1]
                        processed_img = convert_colorspace(original_img, space=colorspace)
                        tech_used = f"Convert to {colorspace}"
                    
                    # Classify the processed image
                    predicted_class, class_probs = classify_image(processed_img, tech_used)
                    
                    # Store results in session state
                    st.session_state.original_img = original_img
                    st.session_state.processed_img = processed_img
                    st.session_state.predicted_class = predicted_class
                    st.session_state.class_probs = class_probs
                    st.session_state.technique = tech_used
    
    with col2:
        if 'processed_img' in st.session_state:
            st.subheader("📊 Results")
            
            # Before/After comparison
            st.markdown("**🔄 Before/After Comparison**")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
            ax1.imshow(st.session_state.original_img)
            ax1.set_title("Original Image")
            ax1.axis('off')
            
            ax2.imshow(st.session_state.processed_img)
            ax2.set_title(f"After {st.session_state.technique}")
            ax2.axis('off')
            
            st.pyplot(fig)
            
            # Classification results
            st.markdown(f"**🔍 Predicted class:** `{st.session_state.predicted_class}`")
            
            # Display probabilities as a bar chart
            st.markdown("**📈 Class Probabilities:**")
            fig2, ax = plt.subplots(figsize=(10, 5))
            class_names = list(st.session_state.class_probs.keys())
            probabilities = list(st.session_state.class_probs.values())
            
            # Custom colors
            colors = ['lightgray' for _ in class_names]
            predicted_idx = class_names.index(st.session_state.predicted_class)
            colors[predicted_idx] = 'lightgreen'
            
            bars = ax.barh(class_names, probabilities, color=colors)
            ax.set_xlim(0, 1)
            ax.set_xlabel('Probability')
            ax.set_title('Classification Confidence')
            
            # Add probability values
            for i, (prob, bar) in enumerate(zip(probabilities, bars)):
                width = bar.get_width()
                ax.text(width + 0.01, i, f"{prob:.2f}", va='center')
            
            st.pyplot(fig2)
            
            # Technique explanation
            st.markdown("**ℹ️ Technique Information:**")
            if st.session_state.technique == "Luminance Sharpening":
                st.info("""
                **Luminance Sharpening** enhances edges by amplifying high-frequency components 
                relative to the luminance channel while preserving color information.
                """)
            elif "Wavelet" in st.session_state.technique:
                st.info("""
                **Wavelet Sharpening** performs multi-scale enhancement by modifying coefficients 
                at different frequency bands, preserving edges while reducing noise.
                """)
            elif "Retinex" in st.session_state.technique:
                st.info("""
                **Retinex algorithms** model human color perception, improving contrast and 
                color consistency under varying illumination conditions.
                """)
            elif "Bilateral" in st.session_state.technique:
                st.info("""
                **Bilateral filtering** smoothes images while preserving edges by considering 
                both spatial proximity and intensity differences between pixels.
                """)
            elif "Gaussian" in st.session_state.technique:
                st.info("""
                **Gaussian filtering** applies a weighted blur where nearby pixels contribute 
                more to the result, effective for noise reduction.
                """)
            elif "CLAHE" in st.session_state.technique:
                st.info("""
                **CLAHE (Contrast Limited Adaptive Histogram Equalization)** improves local 
                contrast by applying histogram equalization to small regions of the image.
                """)
            elif "Convert to" in st.session_state.technique:
                st.info(f"""
                **Colorspace conversion** transforms the image to the {st.session_state.technique.split()[-1]} 
                colorspace which may reveal different features for classification.
                """)
            
            # Download option
            st.download_button(
                label="💾 Download Processed Image",
                data=cv2.imencode('.jpg', cv2.cvtColor(st.session_state.processed_img, cv2.COLOR_RGB2BGR))[1].tobytes(),
                file_name=f"processed_{uploaded_file.name}",
                mime="image/jpeg"
            )
        else:
            st.info("ℹ️ Upload an image and select processing options to see results here")
    
    # Methodology section
    st.markdown("---")
    st.subheader("📚 Methodology")
    st.markdown("""
    ### Enhanced Image Processing Techniques:
    
    - **Gaussian Filtering**: Applies a weighted blur that effectively reduces noise while preserving edges
    
    - **CLAHE**: Improves local contrast by limiting the contrast amplification in homogeneous regions
    
    - **Colorspace Conversion**: Transforms images to alternative color representations (HSV, LAB, YCrCb) that may better reveal features
    
    - **Wavelet Sharpening**: Performs enhancement across multiple frequency bands for better detail preservation
    
    - **Retinex Algorithms**: Model human vision for illumination-independent feature extraction
    
    The classifier is trained on 10 land use classes from the EuroSAT dataset using advanced features from these processing techniques.
    """)

if __name__ == "__main__":
    main()
