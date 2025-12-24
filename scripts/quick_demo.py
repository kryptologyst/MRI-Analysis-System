#!/usr/bin/env python3
"""
Quick start script for MRI analysis system.
"""

import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.mri_models import create_model
from src.utils.device import get_device, set_seed
from src.data.mri_dataset import create_synthetic_mri_data
from src.metrics.metrics import create_metrics_calculator


def main():
    """Quick demonstration of the MRI analysis system."""
    print("🧠 MRI Analysis System - Quick Demo")
    print("=" * 50)
    
    # Set random seed for reproducibility
    set_seed(42, deterministic=True)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    print("\n📦 Creating model...")
    model = create_model(
        model_name="resnet18",
        num_classes=2,
        pretrained=True,
        dropout=0.1,
    ).to(device)
    
    model.eval()
    print(f"✅ Model created: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")
    
    # Create synthetic data
    print("\n📊 Creating synthetic MRI data...")
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    image_files, labels = create_synthetic_mri_data(
        output_dir=data_dir,
        num_samples=20,
        image_size=(224, 224),
        num_classes=2
    )
    print(f"✅ Created {len(image_files)} synthetic MRI images")
    
    # Test predictions
    print("\n🔍 Testing predictions...")
    metrics_calc = create_metrics_calculator(num_classes=2, class_names=["Normal", "Abnormal"])
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for i, (image_file, label) in enumerate(zip(image_files[:5], labels[:5])):
            # Load image
            image_path = data_dir / image_file
            image = Image.open(image_path).convert('L')
            
            # Convert to tensor
            image_array = np.array(image, dtype=np.float32) / 255.0
            image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0).to(device)
            
            # Make prediction
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            prediction = torch.argmax(probabilities, dim=1)
            
            all_predictions.append(prediction.cpu())
            all_targets.append(torch.tensor(label))
            all_probabilities.append(probabilities.cpu())
            
            print(f"  Image {i+1}: Predicted {'Abnormal' if prediction.item() == 1 else 'Normal'} "
                  f"(True: {'Abnormal' if label == 1 else 'Normal'}) - "
                  f"Confidence: {probabilities.max().item():.3f}")
    
    # Compute metrics
    print("\n📈 Computing metrics...")
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    all_probabilities = torch.cat(all_probabilities)
    
    metrics = metrics_calc.compute_all_metrics(all_predictions, all_targets, all_probabilities)
    
    print("Results:")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall: {metrics['recall']:.3f}")
    print(f"  F1-Score: {metrics['f1']:.3f}")
    print(f"  AUC: {metrics['auc']:.3f}")
    
    # Create visualization
    print("\n🎨 Creating visualization...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for i in range(min(6, len(image_files))):
        row = i // 3
        col = i % 3
        
        # Load and display image
        image_path = data_dir / image_files[i]
        image = Image.open(image_path)
        
        axes[row, col].imshow(image, cmap='gray')
        axes[row, col].set_title(f"Sample {i+1}: {'Abnormal' if labels[i] == 1 else 'Normal'}")
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig("assets/sample_images.png", dpi=300, bbox_inches='tight')
    print("✅ Visualization saved to assets/sample_images.png")
    
    # Summary
    print("\n🎯 Summary:")
    print("✅ Model loaded and tested successfully")
    print("✅ Synthetic data generated")
    print("✅ Predictions made and evaluated")
    print("✅ Visualization created")
    print("\n🚀 To run the full demo:")
    print("   streamlit run demo/streamlit_app.py")
    print("\n⚠️  Remember: This is for research/educational use only!")


if __name__ == "__main__":
    main()
