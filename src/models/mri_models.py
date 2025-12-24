"""
Advanced MRI classification models.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm
from transformers import ViTModel, ViTConfig
import logging

logger = logging.getLogger(__name__)


class MRIClassifier(nn.Module):
    """
    Base MRI classifier with multiple architecture options.
    """
    
    def __init__(
        self,
        model_name: str = "resnet18",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.1,
        input_channels: int = 1,
    ):
        """
        Initialize MRI classifier.
        
        Args:
            model_name: Name of the backbone model
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            dropout: Dropout rate
            input_channels: Number of input channels
        """
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.dropout = dropout
        
        # Create backbone
        self.backbone = self._create_backbone(model_name, pretrained, input_channels)
        
        # Get feature dimension
        if hasattr(self.backbone, 'fc'):
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif hasattr(self.backbone, 'classifier'):
            feature_dim = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        else:
            # For custom models, assume 512 features
            feature_dim = 512
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        
        logger.info(f"Created {model_name} MRI classifier with {feature_dim} features")
    
    def _create_backbone(self, model_name: str, pretrained: bool, input_channels: int):
        """Create backbone model."""
        if model_name == "resnet18":
            backbone = models.resnet18(pretrained=pretrained)
            if input_channels != 3:
                backbone.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        elif model_name == "resnet50":
            backbone = models.resnet50(pretrained=pretrained)
            if input_channels != 3:
                backbone.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        elif model_name == "efficientnet_b0":
            backbone = timm.create_model('efficientnet_b0', pretrained=pretrained, in_chans=input_channels)
        elif model_name == "efficientnet_b3":
            backbone = timm.create_model('efficientnet_b3', pretrained=pretrained, in_chans=input_channels)
        elif model_name == "convnext_tiny":
            backbone = timm.create_model('convnext_tiny', pretrained=pretrained, in_chans=input_channels)
        elif model_name == "vit_base":
            backbone = ViTModel(ViTConfig.from_pretrained('google/vit-base-patch16-224'))
            # Add a custom classifier head for ViT
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        return backbone
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        
        # Handle different output formats
        if isinstance(features, tuple):
            features = features[0]
        
        # Global average pooling if needed
        if len(features.shape) > 2:
            features = F.adaptive_avg_pool2d(features, (1, 1))
            features = features.view(features.size(0), -1)
        
        return self.classifier(features)


class MRI3DClassifier(nn.Module):
    """
    3D CNN classifier for volumetric MRI analysis.
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        dropout: float = 0.1,
        input_channels: int = 1,
    ):
        """
        Initialize 3D MRI classifier.
        
        Args:
            num_classes: Number of output classes
            dropout: Dropout rate
            input_channels: Number of input channels
        """
        super().__init__()
        
        # 3D CNN backbone
        self.backbone = nn.Sequential(
            # First block
            nn.Conv3d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            
            # Second block
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            
            # Third block
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            
            # Fourth block
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        
        logger.info("Created 3D MRI classifier")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        return self.classifier(features)


class MRIAttentionClassifier(nn.Module):
    """
    MRI classifier with attention mechanism for interpretability.
    """
    
    def __init__(
        self,
        backbone_name: str = "resnet18",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.1,
        input_channels: int = 1,
    ):
        """
        Initialize attention-based MRI classifier.
        
        Args:
            backbone_name: Name of the backbone model
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            dropout: Dropout rate
            input_channels: Number of input channels
        """
        super().__init__()
        
        # Create base classifier
        self.base_classifier = MRIClassifier(
            model_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            input_channels=input_channels,
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        
        logger.info(f"Created attention-based MRI classifier with {backbone_name}")
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention.
        
        Returns:
            Tuple of (predictions, attention_map)
        """
        # Generate attention map
        attention_map = self.attention(x)
        
        # Apply attention to input
        attended_x = x * attention_map
        
        # Get predictions
        predictions = self.base_classifier(attended_x)
        
        return predictions, attention_map


def create_model(
    model_name: str = "resnet18",
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.1,
    input_channels: int = 1,
    is_3d: bool = False,
    use_attention: bool = False,
) -> nn.Module:
    """
    Factory function to create MRI models.
    
    Args:
        model_name: Name of the model architecture
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        dropout: Dropout rate
        input_channels: Number of input channels
        is_3d: Whether to create 3D model
        use_attention: Whether to use attention mechanism
        
    Returns:
        PyTorch model
    """
    if is_3d:
        return MRI3DClassifier(
            num_classes=num_classes,
            dropout=dropout,
            input_channels=input_channels,
        )
    elif use_attention:
        return MRIAttentionClassifier(
            backbone_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            input_channels=input_channels,
        )
    else:
        return MRIClassifier(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            input_channels=input_channels,
        )
