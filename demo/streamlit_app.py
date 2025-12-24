"""
Streamlit demo application for MRI analysis system.
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io
import base64
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.mri_models import create_model
from src.utils.device import get_device
from src.utils.explainability import create_explainability_module, create_uncertainty_module
from src.data.mri_dataset import get_mri_transforms
from omegaconf import OmegaConf

# Page configuration
st.set_page_config(
    page_title="MRI Analysis System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-box {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ IMPORTANT DISCLAIMER</h4>
    <p><strong>This is a research and educational demonstration only.</strong></p>
    <ul>
        <li>This system is NOT approved for clinical use</li>
        <li>Results should NOT be used for diagnostic purposes</li>
        <li>Always consult qualified medical professionals for medical decisions</li>
        <li>This demo uses synthetic data for illustration purposes</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🧠 MRI Analysis System</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Research & Educational Demo</p>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.title("Configuration")

# Model selection
model_name = st.sidebar.selectbox(
    "Select Model Architecture",
    ["resnet18", "efficientnet_b0", "efficientnet_b3", "convnext_tiny"],
    index=0
)

# Load model checkbox
load_pretrained = st.sidebar.checkbox("Load Pretrained Model", value=True)

# Explainability options
st.sidebar.subheader("Explainability Options")
show_gradcam = st.sidebar.checkbox("Show Grad-CAM", value=True)
show_integrated_gradients = st.sidebar.checkbox("Show Integrated Gradients", value=True)
show_saliency = st.sidebar.checkbox("Show Saliency Map", value=True)

# Uncertainty quantification
st.sidebar.subheader("Uncertainty Quantification")
show_uncertainty = st.sidebar.checkbox("Show Uncertainty Analysis", value=True)
mc_samples = st.sidebar.slider("Monte Carlo Samples", 10, 100, 50)

@st.cache_resource
def load_model(model_name: str, pretrained: bool = True):
    """Load and cache the model."""
    try:
        device = get_device()
        model = create_model(
            model_name=model_name,
            num_classes=2,
            pretrained=pretrained,
            dropout=0.1,
        ).to(device)
        
        # Load a dummy checkpoint if available
        checkpoint_path = Path("logs/best_model.pth")
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            st.success("✅ Loaded trained model checkpoint")
        else:
            st.info("ℹ️ Using pretrained weights (no fine-tuning)")
        
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

@st.cache_data
def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preprocess uploaded image."""
    # Convert to grayscale if needed
    if image.mode != 'L':
        image = image.convert('L')
    
    # Resize to 224x224
    image = image.resize((224, 224))
    
    # Convert to numpy array
    image_array = np.array(image, dtype=np.float32)
    
    # Normalize to 0-1
    image_array = image_array / 255.0
    
    # Add channel dimension and batch dimension
    image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)
    
    return image_tensor

def create_visualization(image: np.ndarray, explanations: dict, uncertainty_info: dict = None):
    """Create visualization of results."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Original MRI Image')
    axes[0, 0].axis('off')
    
    # Grad-CAM
    if 'gradcam' in explanations:
        axes[0, 1].imshow(explanations['gradcam'], cmap='hot')
        axes[0, 1].set_title('Grad-CAM')
        axes[0, 1].axis('off')
    
    # Integrated Gradients
    if 'integrated_gradients' in explanations:
        axes[0, 2].imshow(explanations['integrated_gradients'], cmap='hot')
        axes[0, 2].set_title('Integrated Gradients')
        axes[0, 2].axis('off')
    
    # Saliency Map
    if 'saliency' in explanations:
        axes[1, 0].imshow(explanations['saliency'], cmap='hot')
        axes[1, 0].set_title('Saliency Map')
        axes[1, 0].axis('off')
    
    # Prediction probabilities
    if uncertainty_info and 'probabilities' in uncertainty_info:
        probs = uncertainty_info['probabilities']
        classes = ['Normal', 'Abnormal']
        bars = axes[1, 1].bar(classes, probs, color=['green', 'red'], alpha=0.7)
        axes[1, 1].set_title('Prediction Probabilities')
        axes[1, 1].set_ylabel('Probability')
        axes[1, 1].set_ylim(0, 1)
        
        # Add probability values on bars
        for bar, prob in zip(bars, probs):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                          f'{prob:.3f}', ha='center', va='bottom')
    
    # Uncertainty
    if uncertainty_info and 'uncertainty' in uncertainty_info:
        uncertainty_val = uncertainty_info['uncertainty']
        axes[1, 2].bar(['Uncertainty'], [uncertainty_val], color='orange', alpha=0.7)
        axes[1, 2].set_title('Prediction Uncertainty')
        axes[1, 2].set_ylabel('Uncertainty Score')
        axes[1, 2].set_ylim(0, 1)
        axes[1, 2].text(0, uncertainty_val + 0.01, f'{uncertainty_val:.3f}', 
                       ha='center', va='bottom')
    
    plt.tight_layout()
    return fig

def main():
    """Main application function."""
    
    # Load model
    model, device = load_model(model_name, load_pretrained)
    
    if model is None:
        st.error("Failed to load model. Please check the configuration.")
        return
    
    # File upload
    st.subheader("📁 Upload MRI Image")
    uploaded_file = st.file_uploader(
        "Choose an MRI image file",
        type=['png', 'jpg', 'jpeg', 'nii', 'nii.gz', 'dcm'],
        help="Supported formats: PNG, JPG, JPEG, NIfTI, DICOM"
    )
    
    if uploaded_file is not None:
        try:
            # Load and preprocess image
            if uploaded_file.name.lower().endswith(('.nii', '.nii.gz', '.dcm')):
                st.warning("⚠️ DICOM/NIfTI files require specialized processing. Using placeholder for demo.")
                # Create a synthetic MRI-like image for demo
                synthetic_image = np.random.randn(224, 224) * 50 + 100
                synthetic_image = np.clip(synthetic_image, 0, 255).astype(np.uint8)
                image = Image.fromarray(synthetic_image, mode='L')
            else:
                image = Image.open(uploaded_file)
            
            # Display original image
            st.subheader("📸 Original Image")
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.image(image, caption="Uploaded MRI Image", use_column_width=True)
            
            with col2:
                st.info(f"**File:** {uploaded_file.name}")
                st.info(f"**Size:** {image.size}")
                st.info(f"**Mode:** {image.mode}")
            
            # Preprocess image
            image_tensor = preprocess_image(image)
            image_tensor = image_tensor.to(device)
            
            # Make prediction
            with torch.no_grad():
                output = model(image_tensor)
                probabilities = torch.softmax(output, dim=1)
                prediction = torch.argmax(probabilities, dim=1).item()
            
            # Display results
            st.subheader("🔍 Analysis Results")
            
            # Prediction metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Prediction",
                    "Abnormal" if prediction == 1 else "Normal",
                    delta=None
                )
            
            with col2:
                normal_prob = probabilities[0, 0].item()
                st.metric(
                    "Normal Probability",
                    f"{normal_prob:.3f}",
                    delta=f"{(normal_prob - 0.5):.3f}"
                )
            
            with col3:
                abnormal_prob = probabilities[0, 1].item()
                st.metric(
                    "Abnormal Probability",
                    f"{abnormal_prob:.3f}",
                    delta=f"{(abnormal_prob - 0.5):.3f}"
                )
            
            # Explainability analysis
            if show_gradcam or show_integrated_gradients or show_saliency:
                st.subheader("🧠 Explainability Analysis")
                
                try:
                    explainer = create_explainability_module(model, device)
                    explanations = {}
                    
                    if show_gradcam:
                        gradcam = explainer.generate_gradcam(image_tensor)
                        explanations['gradcam'] = gradcam
                    
                    if show_integrated_gradients:
                        ig = explainer.generate_integrated_gradients(image_tensor)
                        explanations['integrated_gradients'] = ig
                    
                    if show_saliency:
                        saliency = explainer.generate_saliency_map(image_tensor)
                        explanations['saliency'] = saliency
                    
                    # Uncertainty quantification
                    uncertainty_info = None
                    if show_uncertainty:
                        uncertainty_module = create_uncertainty_module(model, device)
                        mean_pred, uncertainty = uncertainty_module.monte_carlo_dropout(
                            image_tensor, num_samples=mc_samples
                        )
                        uncertainty_info = {
                            'probabilities': mean_pred.squeeze().cpu().numpy(),
                            'uncertainty': uncertainty.item()
                        }
                    
                    # Create visualization
                    image_array = image_tensor.squeeze().cpu().numpy()
                    fig = create_visualization(image_array, explanations, uncertainty_info)
                    st.pyplot(fig)
                    
                    # Download visualization
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
                    buf.seek(0)
                    
                    st.download_button(
                        label="📥 Download Analysis Results",
                        data=buf.getvalue(),
                        file_name="mri_analysis_results.png",
                        mime="image/png"
                    )
                    
                except Exception as e:
                    st.error(f"Error generating explanations: {e}")
            
            # Additional information
            st.subheader("ℹ️ Additional Information")
            
            with st.expander("Model Information"):
                st.write(f"**Architecture:** {model_name}")
                st.write(f"**Device:** {device}")
                st.write(f"**Pretrained:** {load_pretrained}")
                st.write(f"**Classes:** Normal, Abnormal")
            
            with st.expander("Analysis Details"):
                st.write("**Prediction Process:**")
                st.write("1. Image preprocessing and normalization")
                st.write("2. Forward pass through neural network")
                st.write("3. Softmax activation for probability estimation")
                st.write("4. Explainability analysis using gradient-based methods")
                st.write("5. Uncertainty quantification using Monte Carlo dropout")
            
            with st.expander("Limitations"):
                st.write("**Current Limitations:**")
                st.write("- Uses synthetic data for demonstration")
                st.write("- Not validated on real clinical data")
                st.write("- Limited to binary classification")
                st.write("- No temporal or 3D analysis")
                st.write("- Requires further validation for clinical use")
        
        except Exception as e:
            st.error(f"Error processing image: {e}")
    
    else:
        # Show example with synthetic data
        st.subheader("🎯 Try the Demo")
        st.write("Upload an MRI image above, or explore the system with our synthetic data:")
        
        if st.button("Generate Synthetic MRI Sample"):
            # Create synthetic MRI-like image
            np.random.seed(42)
            synthetic_image = np.random.randn(224, 224) * 50 + 100
            synthetic_image = np.clip(synthetic_image, 0, 255).astype(np.uint8)
            
            # Add some structure
            center_x, center_y = 112, 112
            y, x = np.ogrid[:224, :224]
            mask = (x - center_x) ** 2 + (y - center_y) ** 2 < 80 ** 2
            synthetic_image[mask] = synthetic_image[mask] * 1.2
            
            image = Image.fromarray(synthetic_image, mode='L')
            
            # Display synthetic image
            st.image(image, caption="Synthetic MRI Image", use_column_width=True)
            
            # Process synthetic image
            image_tensor = preprocess_image(image)
            image_tensor = image_tensor.to(device)
            
            # Make prediction
            with torch.no_grad():
                output = model(image_tensor)
                probabilities = torch.softmax(output, dim=1)
                prediction = torch.argmax(probabilities, dim=1).item()
            
            # Show results
            st.success(f"Prediction: {'Abnormal' if prediction == 1 else 'Normal'}")
            st.write(f"Normal probability: {probabilities[0, 0].item():.3f}")
            st.write(f"Abnormal probability: {probabilities[0, 1].item():.3f}")

if __name__ == "__main__":
    main()
