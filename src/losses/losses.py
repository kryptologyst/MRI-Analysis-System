"""
Loss functions for medical imaging tasks.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging

logger = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Reference: https://arxiv.org/abs/1708.02002
    """
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for rare class
            gamma: Focusing parameter
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Predicted logits
            targets: Ground truth labels
            
        Returns:
            Focal loss
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks.
    """
    
    def __init__(
        self,
        smooth: float = 1.0,
        reduction: str = "mean",
    ):
        """
        Initialize Dice Loss.
        
        Args:
            smooth: Smoothing factor
            reduction: Reduction method
        """
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice loss.
        
        Args:
            inputs: Predicted probabilities
            targets: Ground truth labels
            
        Returns:
            Dice loss
        """
        # Convert to probabilities
        inputs = F.softmax(inputs, dim=1)
        
        # One-hot encode targets
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        
        # Compute Dice coefficient
        intersection = (inputs * targets_one_hot).sum(dim=(2, 3))
        union = inputs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice
        
        if self.reduction == "mean":
            return dice_loss.mean()
        elif self.reduction == "sum":
            return dice_loss.sum()
        else:
            return dice_loss


class TverskyLoss(nn.Module):
    """
    Tversky Loss for handling class imbalance in segmentation.
    """
    
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        smooth: float = 1.0,
        reduction: str = "mean",
    ):
        """
        Initialize Tversky Loss.
        
        Args:
            alpha: Weight for false positives
            beta: Weight for false negatives
            smooth: Smoothing factor
            reduction: Reduction method
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Tversky loss.
        
        Args:
            inputs: Predicted probabilities
            targets: Ground truth labels
            
        Returns:
            Tversky loss
        """
        # Convert to probabilities
        inputs = F.softmax(inputs, dim=1)
        
        # One-hot encode targets
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        
        # Compute Tversky index
        true_positives = (inputs * targets_one_hot).sum(dim=(2, 3))
        false_positives = (inputs * (1 - targets_one_hot)).sum(dim=(2, 3))
        false_negatives = ((1 - inputs) * targets_one_hot).sum(dim=(2, 3))
        
        tversky = (true_positives + self.smooth) / (
            true_positives + self.alpha * false_positives + self.beta * false_negatives + self.smooth
        )
        
        tversky_loss = 1.0 - tversky
        
        if self.reduction == "mean":
            return tversky_loss.mean()
        elif self.reduction == "sum":
            return tversky_loss.sum()
        else:
            return tversky_loss


class CombinedLoss(nn.Module):
    """
    Combined loss function for medical imaging tasks.
    """
    
    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_weight: float = 0.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        """
        Initialize combined loss.
        
        Args:
            ce_weight: Weight for cross-entropy loss
            dice_weight: Weight for Dice loss
            focal_weight: Weight for Focal loss
            focal_alpha: Alpha for Focal loss
            focal_gamma: Gamma for Focal loss
        """
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            inputs: Predicted logits
            targets: Ground truth labels
            
        Returns:
            Combined loss
        """
        total_loss = 0.0
        
        if self.ce_weight > 0:
            ce_loss = self.ce_loss(inputs, targets)
            total_loss += self.ce_weight * ce_loss
        
        if self.dice_weight > 0:
            dice_loss = self.dice_loss(inputs, targets)
            total_loss += self.dice_weight * dice_loss
        
        if self.focal_weight > 0:
            focal_loss = self.focal_loss(inputs, targets)
            total_loss += self.focal_weight * focal_loss
        
        return total_loss


def create_loss_function(
    loss_name: str = "cross_entropy",
    **kwargs,
) -> nn.Module:
    """
    Factory function to create loss functions.
    
    Args:
        loss_name: Name of the loss function
        **kwargs: Additional arguments for the loss function
        
    Returns:
        Loss function
    """
    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss()
    elif loss_name == "focal":
        return FocalLoss(**kwargs)
    elif loss_name == "dice":
        return DiceLoss(**kwargs)
    elif loss_name == "tversky":
        return TverskyLoss(**kwargs)
    elif loss_name == "combined":
        return CombinedLoss(**kwargs)
    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")
