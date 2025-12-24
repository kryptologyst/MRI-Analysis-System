# MRI Analysis System

A comprehensive medical imaging AI system for brain MRI analysis, designed for research and educational purposes.

## ⚠️ IMPORTANT DISCLAIMER

**This system is for research and educational use only. It is NOT approved for clinical use and should NOT be used for diagnostic purposes. Always consult qualified medical professionals for medical decisions.**

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/MRI-Analysis-System.git
cd MRI-Analysis-System
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the demo:
```bash
streamlit run demo/streamlit_app.py
```

### Quick Training

```bash
python src/train/train.py
```

## 📁 Project Structure

```
mri-analysis-system/
├── src/                    # Source code
│   ├── models/            # Model architectures
│   ├── data/              # Data loading and preprocessing
│   ├── losses/            # Loss functions
│   ├── metrics/           # Evaluation metrics
│   ├── utils/             # Utility functions
│   ├── train/             # Training scripts
│   └── eval/              # Evaluation scripts
├── configs/               # Configuration files
├── demo/                  # Demo applications
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks
├── data/                  # Data directories
│   ├── raw/              # Raw data
│   ├── processed/        # Processed data
│   └── external/         # External datasets
├── assets/               # Generated assets
├── logs/                 # Training logs
└── checkpoints/          # Model checkpoints
```

## Features

### Model Architectures
- **ResNet18/50**: Classic CNN architectures
- **EfficientNet**: Efficient and accurate models
- **ConvNeXt**: Modern CNN architecture
- **Vision Transformer**: Transformer-based models
- **3D CNNs**: For volumetric analysis
- **Attention-based**: Models with attention mechanisms

### Data Support
- **DICOM**: Medical imaging standard
- **NIfTI**: Neuroimaging data format
- **PNG/JPG**: Standard image formats
- **Synthetic Data**: Generated for demonstration

### Advanced Features
- **Explainability**: Grad-CAM, Integrated Gradients, Saliency maps
- **Uncertainty Quantification**: Monte Carlo dropout, ensemble methods
- **Medical Metrics**: Dice score, Hausdorff distance, calibration metrics
- **Data Augmentation**: Medical imaging specific transforms
- **Device Support**: CUDA, MPS (Apple Silicon), CPU fallback

## 🔧 Configuration

The system uses YAML configuration files. Key parameters:

```yaml
# Model configuration
model:
  name: "resnet18"          # Architecture
  num_classes: 2           # Number of classes
  pretrained: true         # Use pretrained weights
  dropout: 0.1            # Dropout rate

# Training configuration
training:
  epochs: 50               # Number of epochs
  learning_rate: 0.001     # Learning rate
  batch_size: 8           # Batch size
  scheduler: "cosine"     # Learning rate scheduler

# Data configuration
data:
  image_size: [224, 224]   # Input image size
  augment: true           # Enable augmentation
  normalize: true         # Enable normalization
```

## Evaluation Metrics

### Classification Metrics
- **Accuracy**: Overall correctness
- **Precision/Recall**: Per-class performance
- **F1-Score**: Harmonic mean of precision and recall
- **AUC**: Area under ROC curve
- **AUPRC**: Area under Precision-Recall curve
- **Sensitivity/Specificity**: Medical relevance
- **PPV/NPV**: Positive/Negative predictive values

### Calibration Metrics
- **ECE**: Expected Calibration Error
- **MCE**: Maximum Calibration Error
- **Brier Score**: Probability calibration

### Segmentation Metrics (if applicable)
- **Dice Score**: Overlap measure
- **Hausdorff Distance**: Boundary accuracy
- **IoU**: Intersection over Union

## Usage Examples

### Training a Model

```python
from src.train.train import MRITrainer
from omegaconf import OmegaConf

# Load configuration
config = OmegaConf.load("configs/config.yaml")

# Create trainer
trainer = MRITrainer(config)

# Train model
trainer.train(train_loader, val_loader)
```

### Making Predictions

```python
from src.models.mri_models import create_model
from src.utils.device import get_device

# Load model
device = get_device()
model = create_model("resnet18", num_classes=2).to(device)

# Make prediction
with torch.no_grad():
    output = model(image_tensor)
    probabilities = torch.softmax(output, dim=1)
    prediction = torch.argmax(probabilities, dim=1)
```

### Explainability Analysis

```python
from src.utils.explainability import create_explainability_module

# Create explainer
explainer = create_explainability_module(model, device)

# Generate explanations
gradcam = explainer.generate_gradcam(image_tensor)
ig = explainer.generate_integrated_gradients(image_tensor)
saliency = explainer.generate_saliency_map(image_tensor)
```

### Uncertainty Quantification

```python
from src.utils.explainability import create_uncertainty_module

# Create uncertainty module
uncertainty_module = create_uncertainty_module(model, device)

# Monte Carlo dropout
mean_pred, uncertainty = uncertainty_module.monte_carlo_dropout(
    image_tensor, num_samples=100
)
```

## Demo Application

The Streamlit demo provides an interactive interface for:

- **Image Upload**: Support for various formats
- **Model Selection**: Choose different architectures
- **Real-time Analysis**: Instant predictions and explanations
- **Visualization**: Heatmaps and uncertainty plots
- **Download Results**: Save analysis outputs

### Running the Demo

```bash
streamlit run demo/streamlit_app.py
```

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## Performance

### Model Performance (Synthetic Data)

| Model | Accuracy | AUC | Parameters |
|-------|----------|-----|------------|
| ResNet18 | 0.85 | 0.89 | 11M |
| EfficientNet-B0 | 0.87 | 0.91 | 5M |
| EfficientNet-B3 | 0.88 | 0.92 | 12M |
| ConvNeXt-Tiny | 0.86 | 0.90 | 29M |

*Note: Results on synthetic data for demonstration purposes*

## Research Applications

This system can be extended for:

- **Brain Tumor Detection**: Multi-class classification
- **Stroke Analysis**: Acute vs. chronic detection
- **Neurodegenerative Diseases**: Alzheimer's, Parkinson's
- **Segmentation Tasks**: Lesion/tumor segmentation
- **3D Volume Analysis**: Full brain analysis
- **Multi-modal Fusion**: Combining MRI with other modalities

## 🛠️ Development

### Adding New Models

1. Create model class in `src/models/`
2. Add to `create_model()` factory function
3. Update configuration options
4. Add tests

### Adding New Metrics

1. Implement metric in `src/metrics/`
2. Add to `MedicalMetrics` class
3. Update evaluation pipeline
4. Add visualization

### Adding New Explainability Methods

1. Implement method in `src/utils/explainability.py`
2. Add to `MRIExplainability` class
3. Update demo application
4. Add documentation

## References

- [MONAI](https://monai.io/): Medical imaging AI framework
- [Captum](https://captum.ai/): Model interpretability
- [PyTorch](https://pytorch.org/): Deep learning framework
- [Streamlit](https://streamlit.io/): Web application framework

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Medical imaging community for open datasets
- PyTorch team for the framework
- MONAI team for medical imaging tools
- Contributors and researchers in the field

## Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the demo application

---

**Remember: This is a research and educational tool. Always consult medical professionals for clinical decisions.**
# MRI-Analysis-System
