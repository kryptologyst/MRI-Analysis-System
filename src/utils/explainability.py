"""
Explainability and uncertainty quantification for MRI analysis.
"""

from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from captum.attr import GradCAM, IntegratedGradients, Saliency
from captum.attr import visualization as viz
import logging

logger = logging.getLogger(__name__)


class MRIExplainability:
    """
    Explainability methods for MRI analysis models.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        """
        Initialize explainability module.
        
        Args:
            model: Trained MRI model
            device: Device to run computations on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
        # Initialize explainability methods
        self.gradcam = GradCAM(model, model.backbone.layer4 if hasattr(model, 'backbone') else None)
        self.integrated_gradients = IntegratedGradients(model)
        self.saliency = Saliency(model)
        
        logger.info("Explainability module initialized")
    
    def generate_gradcam(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None,
        layer_name: Optional[str] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for an image.
        
        Args:
            image: Input image tensor
            target_class: Target class for explanation
            layer_name: Name of the layer to use for Grad-CAM
            
        Returns:
            Grad-CAM heatmap
        """
        if target_class is None:
            # Use predicted class
            with torch.no_grad():
                output = self.model(image)
                target_class = torch.argmax(output, dim=1).item()
        
        # Generate Grad-CAM attribution
        attribution = self.gradcam.attribute(
            image,
            target=target_class,
            relu_attributions=True,
        )
        
        # Convert to numpy and normalize
        heatmap = attribution.squeeze().cpu().numpy()
        heatmap = np.maximum(heatmap, 0)  # Apply ReLU
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        return heatmap
    
    def generate_integrated_gradients(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None,
        steps: int = 50,
    ) -> np.ndarray:
        """
        Generate Integrated Gradients attribution.
        
        Args:
            image: Input image tensor
            target_class: Target class for explanation
            steps: Number of integration steps
            
        Returns:
            Integrated Gradients attribution
        """
        if target_class is None:
            # Use predicted class
            with torch.no_grad():
                output = self.model(image)
                target_class = torch.argmax(output, dim=1).item()
        
        # Generate Integrated Gradients attribution
        attribution = self.integrated_gradients.attribute(
            image,
            target=target_class,
            n_steps=steps,
        )
        
        # Convert to numpy and normalize
        attribution = attribution.squeeze().cpu().numpy()
        attribution = np.abs(attribution)
        attribution = (attribution - attribution.min()) / (attribution.max() - attribution.min() + 1e-8)
        
        return attribution
    
    def generate_saliency_map(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate saliency map.
        
        Args:
            image: Input image tensor
            target_class: Target class for explanation
            
        Returns:
            Saliency map
        """
        if target_class is None:
            # Use predicted class
            with torch.no_grad():
                output = self.model(image)
                target_class = torch.argmax(output, dim=1).item()
        
        # Generate saliency attribution
        attribution = self.saliency.attribute(
            image,
            target=target_class,
        )
        
        # Convert to numpy and normalize
        attribution = attribution.squeeze().cpu().numpy()
        attribution = np.abs(attribution)
        attribution = (attribution - attribution.min()) / (attribution.max() - attribution.min() + 1e-8)
        
        return attribution
    
    def visualize_explanations(
        self,
        image: torch.Tensor,
        explanations: Dict[str, np.ndarray],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Visualize multiple explanations side by side.
        
        Args:
            image: Original image
            explanations: Dictionary of explanation methods and their outputs
            save_path: Path to save the visualization
            
        Returns:
            Matplotlib figure
        """
        # Convert image to numpy
        if isinstance(image, torch.Tensor):
            image = image.squeeze().cpu().numpy()
        
        # Create subplots
        num_explanations = len(explanations)
        fig, axes = plt.subplots(1, num_explanations + 1, figsize=(4 * (num_explanations + 1), 4))
        
        # Plot original image
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Plot explanations
        for i, (method_name, explanation) in enumerate(explanations.items(), 1):
            axes[i].imshow(explanation, cmap='hot')
            axes[i].set_title(f'{method_name}')
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: str = 'jet',
    ) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            image: Original image
            heatmap: Heatmap to overlay
            alpha: Transparency of heatmap
            colormap: Colormap for heatmap
            
        Returns:
            Overlaid image
        """
        # Normalize image to 0-1
        image_norm = (image - image.min()) / (image.max() - image.min())
        
        # Apply colormap to heatmap
        cmap = plt.cm.get_cmap(colormap)
        heatmap_colored = cmap(heatmap)[:, :, :3]  # Remove alpha channel
        
        # Overlay
        overlaid = alpha * heatmap_colored + (1 - alpha) * image_norm[:, :, np.newaxis]
        
        return overlaid


class UncertaintyQuantification:
    """
    Uncertainty quantification methods for MRI analysis.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        """
        Initialize uncertainty quantification module.
        
        Args:
            model: Trained MRI model
            device: Device to run computations on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
        logger.info("Uncertainty quantification module initialized")
    
    def monte_carlo_dropout(
        self,
        image: torch.Tensor,
        num_samples: int = 100,
        dropout_rate: float = 0.1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform Monte Carlo dropout for uncertainty estimation.
        
        Args:
            image: Input image
            num_samples: Number of Monte Carlo samples
            dropout_rate: Dropout rate for uncertainty estimation
            
        Returns:
            Tuple of (mean_predictions, uncertainty)
        """
        # Enable dropout
        self.model.train()
        
        predictions = []
        
        for _ in range(num_samples):
            with torch.no_grad():
                output = self.model(image)
                predictions.append(torch.softmax(output, dim=1))
        
        # Disable dropout
        self.model.eval()
        
        # Stack predictions
        predictions = torch.stack(predictions)
        
        # Compute mean and uncertainty
        mean_pred = predictions.mean(dim=0)
        uncertainty = predictions.var(dim=0).sum(dim=1)  # Total uncertainty
        
        return mean_pred, uncertainty
    
    def ensemble_prediction(
        self,
        image: torch.Tensor,
        models: List[nn.Module],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform ensemble prediction for uncertainty estimation.
        
        Args:
            image: Input image
            models: List of trained models
            
        Returns:
            Tuple of (mean_predictions, uncertainty)
        """
        predictions = []
        
        for model in models:
            model.eval()
            with torch.no_grad():
                output = model(image)
                predictions.append(torch.softmax(output, dim=1))
        
        # Stack predictions
        predictions = torch.stack(predictions)
        
        # Compute mean and uncertainty
        mean_pred = predictions.mean(dim=0)
        uncertainty = predictions.var(dim=0).sum(dim=1)  # Total uncertainty
        
        return mean_pred, uncertainty
    
    def temperature_scaling(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Apply temperature scaling for calibration.
        
        Args:
            logits: Model logits
            temperature: Temperature parameter
            
        Returns:
            Calibrated probabilities
        """
        return torch.softmax(logits / temperature, dim=1)
    
    def compute_prediction_intervals(
        self,
        predictions: torch.Tensor,
        confidence_level: float = 0.95,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute prediction intervals.
        
        Args:
            predictions: Monte Carlo predictions
            confidence_level: Confidence level for intervals
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bound = torch.quantile(predictions, lower_percentile / 100, dim=0)
        upper_bound = torch.quantile(predictions, upper_percentile / 100, dim=0)
        
        return lower_bound, upper_bound
    
    def visualize_uncertainty(
        self,
        image: torch.Tensor,
        mean_pred: torch.Tensor,
        uncertainty: torch.Tensor,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Visualize uncertainty quantification results.
        
        Args:
            image: Original image
            mean_pred: Mean predictions
            uncertainty: Uncertainty estimates
            save_path: Path to save visualization
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        if isinstance(image, torch.Tensor):
            image = image.squeeze().cpu().numpy()
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Predictions
        pred_probs = mean_pred.squeeze().cpu().numpy()
        axes[1].bar(range(len(pred_probs)), pred_probs)
        axes[1].set_title('Prediction Probabilities')
        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('Probability')
        axes[1].set_xticks(range(len(pred_probs)))
        axes[1].set_xticklabels(['Normal', 'Abnormal'])
        
        # Uncertainty
        uncertainty_val = uncertainty.squeeze().cpu().numpy()
        axes[2].bar(['Uncertainty'], [uncertainty_val])
        axes[2].set_title('Prediction Uncertainty')
        axes[2].set_ylabel('Uncertainty')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def create_explainability_module(
    model: nn.Module,
    device: torch.device,
) -> MRIExplainability:
    """
    Factory function to create explainability module.
    
    Args:
        model: Trained MRI model
        device: Device to run computations on
        
    Returns:
        MRIExplainability instance
    """
    return MRIExplainability(model, device)


def create_uncertainty_module(
    model: nn.Module,
    device: torch.device,
) -> UncertaintyQuantification:
    """
    Factory function to create uncertainty quantification module.
    
    Args:
        model: Trained MRI model
        device: Device to run computations on
        
    Returns:
        UncertaintyQuantification instance
    """
    return UncertaintyQuantification(model, device)
