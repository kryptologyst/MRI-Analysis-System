"""
Basic unit tests for MRI analysis system.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.mri_models import create_model, MRIClassifier
from src.losses.losses import create_loss_function, FocalLoss, DiceLoss
from src.metrics.metrics import create_metrics_calculator, MedicalMetrics
from src.utils.device import get_device, set_seed, count_parameters
from src.data.mri_dataset import MRIDataset, create_synthetic_mri_data


class TestModels:
    """Test model creation and functionality."""
    
    def test_create_model(self):
        """Test model creation with different architectures."""
        model_names = ["resnet18", "efficientnet_b0", "convnext_tiny"]
        
        for model_name in model_names:
            model = create_model(
                model_name=model_name,
                num_classes=2,
                pretrained=False,  # Don't download pretrained weights in tests
                dropout=0.1,
            )
            
            assert isinstance(model, torch.nn.Module)
            assert count_parameters(model) > 0
    
    def test_model_forward_pass(self):
        """Test model forward pass."""
        model = create_model("resnet18", num_classes=2, pretrained=False)
        model.eval()
        
        # Create dummy input
        batch_size = 2
        input_tensor = torch.randn(batch_size, 1, 224, 224)
        
        with torch.no_grad():
            output = model(input_tensor)
        
        assert output.shape == (batch_size, 2)
        assert torch.all(torch.isfinite(output))
    
    def test_model_parameters(self):
        """Test model parameter counting."""
        model = create_model("resnet18", num_classes=2, pretrained=False)
        
        param_count = count_parameters(model)
        assert param_count > 0
        assert isinstance(param_count, int)


class TestLosses:
    """Test loss functions."""
    
    def test_create_loss_function(self):
        """Test loss function creation."""
        loss_names = ["cross_entropy", "focal", "dice"]
        
        for loss_name in loss_names:
            loss_fn = create_loss_function(loss_name)
            assert isinstance(loss_fn, torch.nn.Module)
    
    def test_focal_loss(self):
        """Test focal loss computation."""
        focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
        
        # Create dummy inputs
        batch_size = 4
        num_classes = 2
        inputs = torch.randn(batch_size, num_classes)
        targets = torch.randint(0, num_classes, (batch_size,))
        
        loss = focal_loss(inputs, targets)
        
        assert loss.item() >= 0
        assert torch.isfinite(loss)
    
    def test_dice_loss(self):
        """Test dice loss computation."""
        dice_loss = DiceLoss()
        
        # Create dummy inputs
        batch_size = 4
        num_classes = 2
        inputs = torch.randn(batch_size, num_classes, 32, 32)
        targets = torch.randint(0, num_classes, (batch_size, 32, 32))
        
        loss = dice_loss(inputs, targets)
        
        assert loss.item() >= 0
        assert torch.isfinite(loss)


class TestMetrics:
    """Test evaluation metrics."""
    
    def test_create_metrics_calculator(self):
        """Test metrics calculator creation."""
        metrics_calc = create_metrics_calculator(num_classes=2)
        assert isinstance(metrics_calc, MedicalMetrics)
    
    def test_classification_metrics(self):
        """Test classification metrics computation."""
        metrics_calc = create_metrics_calculator(num_classes=2)
        
        # Create dummy predictions and targets
        batch_size = 100
        predictions = torch.randint(0, 2, (batch_size,))
        targets = torch.randint(0, 2, (batch_size,))
        probabilities = torch.rand(batch_size, 2)
        
        metrics = metrics_calc.compute_classification_metrics(
            predictions, targets, probabilities
        )
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "auc" in metrics
        
        # Check metric ranges
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1
        assert 0 <= metrics["auc"] <= 1


class TestData:
    """Test data loading and preprocessing."""
    
    def test_create_synthetic_data(self):
        """Test synthetic data creation."""
        output_dir = Path("test_data")
        output_dir.mkdir(exist_ok=True)
        
        try:
            image_files, labels = create_synthetic_mri_data(
                output_dir=output_dir,
                num_samples=10,
                image_size=(64, 64),
                num_classes=2
            )
            
            assert len(image_files) == 10
            assert len(labels) == 10
            assert all(isinstance(label, int) for label in labels)
            assert all(0 <= label < 2 for label in labels)
            
            # Check that files were created
            for image_file in image_files:
                assert (output_dir / image_file).exists()
        
        finally:
            # Clean up test data
            import shutil
            if output_dir.exists():
                shutil.rmtree(output_dir)
    
    def test_mri_dataset(self):
        """Test MRI dataset class."""
        # Create temporary test data
        output_dir = Path("test_data")
        output_dir.mkdir(exist_ok=True)
        
        try:
            image_files, labels = create_synthetic_mri_data(
                output_dir=output_dir,
                num_samples=5,
                image_size=(64, 64),
                num_classes=2
            )
            
            # Create dataset
            dataset = MRIDataset(
                data_dir=output_dir,
                image_files=image_files,
                labels=labels,
                transforms=None
            )
            
            assert len(dataset) == 5
            
            # Test getting an item
            item = dataset[0]
            assert "image" in item
            assert "label" in item
            assert isinstance(item["image"], np.ndarray)
            assert isinstance(item["label"], np.ndarray)
        
        finally:
            # Clean up test data
            import shutil
            if output_dir.exists():
                shutil.rmtree(output_dir)


class TestUtils:
    """Test utility functions."""
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, torch.device)
        assert device.type in ["cpu", "cuda", "mps"]
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42, deterministic=True)
        
        # Test that seeds are set
        import random
        import numpy as np
        
        # This is a basic test - in practice, you'd test reproducibility
        assert True  # Placeholder for more sophisticated seed testing
    
    def test_count_parameters(self):
        """Test parameter counting."""
        model = create_model("resnet18", num_classes=2, pretrained=False)
        param_count = count_parameters(model)
        
        assert isinstance(param_count, int)
        assert param_count > 0


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_prediction(self):
        """Test end-to-end prediction pipeline."""
        # Create model
        model = create_model("resnet18", num_classes=2, pretrained=False)
        model.eval()
        
        # Create dummy image
        image = torch.randn(1, 1, 224, 224)
        
        # Make prediction
        with torch.no_grad():
            output = model(image)
            probabilities = torch.softmax(output, dim=1)
            prediction = torch.argmax(probabilities, dim=1)
        
        # Check outputs
        assert output.shape == (1, 2)
        assert probabilities.shape == (1, 2)
        assert prediction.shape == (1,)
        assert torch.allclose(probabilities.sum(dim=1), torch.ones(1), atol=1e-6)
        assert prediction.item() in [0, 1]
    
    def test_training_step(self):
        """Test a single training step."""
        # Create model and loss
        model = create_model("resnet18", num_classes=2, pretrained=False)
        loss_fn = create_loss_function("cross_entropy")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Create dummy data
        images = torch.randn(2, 1, 224, 224)
        labels = torch.randint(0, 2, (2,))
        
        # Training step
        model.train()
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        
        # Check that loss is finite
        assert torch.isfinite(loss)
        assert loss.item() >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
