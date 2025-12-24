"""
Evaluation metrics for medical imaging tasks.
"""

from typing import Dict, List, Optional, Tuple, Union
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from scipy.spatial.distance import directed_hausdorff
import logging

logger = logging.getLogger(__name__)


class MedicalMetrics:
    """
    Comprehensive metrics for medical imaging evaluation.
    """
    
    def __init__(self, num_classes: int = 2, class_names: Optional[List[str]] = None):
        """
        Initialize metrics calculator.
        
        Args:
            num_classes: Number of classes
            class_names: Names of classes
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
    
    def compute_classification_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            predictions: Predicted class labels
            targets: Ground truth labels
            probabilities: Predicted probabilities
            
        Returns:
            Dictionary of metrics
        """
        # Convert to numpy
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        if probabilities is not None and isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        
        metrics = {}
        
        # Basic metrics
        metrics["accuracy"] = accuracy_score(targets, predictions)
        metrics["precision"] = precision_score(targets, predictions, average="weighted", zero_division=0)
        metrics["recall"] = recall_score(targets, predictions, average="weighted", zero_division=0)
        metrics["f1"] = f1_score(targets, predictions, average="weighted", zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(targets, predictions, average=None, zero_division=0)
        recall_per_class = recall_score(targets, predictions, average=None, zero_division=0)
        f1_per_class = f1_score(targets, predictions, average=None, zero_division=0)
        
        for i, class_name in enumerate(self.class_names):
            metrics[f"precision_{class_name}"] = precision_per_class[i]
            metrics[f"recall_{class_name}"] = recall_per_class[i]
            metrics[f"f1_{class_name}"] = f1_per_class[i]
        
        # AUC metrics
        if probabilities is not None:
            if self.num_classes == 2:
                # Binary classification
                metrics["auc"] = roc_auc_score(targets, probabilities[:, 1])
                metrics["auprc"] = average_precision_score(targets, probabilities[:, 1])
            else:
                # Multi-class
                metrics["auc_macro"] = roc_auc_score(targets, probabilities, multi_class="ovr", average="macro")
                metrics["auc_weighted"] = roc_auc_score(targets, probabilities, multi_class="ovr", average="weighted")
                metrics["auprc_macro"] = average_precision_score(targets, probabilities, average="macro")
                metrics["auprc_weighted"] = average_precision_score(targets, probabilities, average="weighted")
        
        # Sensitivity and Specificity (for binary classification)
        if self.num_classes == 2:
            tn, fp, fn, tp = confusion_matrix(targets, predictions).ravel()
            metrics["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            metrics["ppv"] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            metrics["npv"] = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        
        return metrics
    
    def compute_dice_score(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        smooth: float = 1e-6,
    ) -> Dict[str, float]:
        """
        Compute Dice score for segmentation.
        
        Args:
            predictions: Predicted segmentation masks
            targets: Ground truth masks
            smooth: Smoothing factor
            
        Returns:
            Dictionary of Dice scores
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        dice_scores = {}
        
        for i in range(self.num_classes):
            pred_mask = (predictions == i).astype(np.float32)
            target_mask = (targets == i).astype(np.float32)
            
            intersection = np.sum(pred_mask * target_mask)
            union = np.sum(pred_mask) + np.sum(target_mask)
            
            dice = (2.0 * intersection + smooth) / (union + smooth)
            dice_scores[f"dice_{self.class_names[i]}"] = dice
        
        # Average Dice score
        dice_scores["dice_mean"] = np.mean(list(dice_scores.values()))
        
        return dice_scores
    
    def compute_hausdorff_distance(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        percentile: float = 95.0,
    ) -> Dict[str, float]:
        """
        Compute Hausdorff distance for segmentation.
        
        Args:
            predictions: Predicted segmentation masks
            targets: Ground truth masks
            percentile: Percentile for robust Hausdorff distance
            
        Returns:
            Dictionary of Hausdorff distances
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        hausdorff_distances = {}
        
        for i in range(self.num_classes):
            pred_mask = (predictions == i)
            target_mask = (targets == i)
            
            if np.sum(pred_mask) == 0 or np.sum(target_mask) == 0:
                hausdorff_distances[f"hausdorff_{self.class_names[i]}"] = float('inf')
                continue
            
            # Get boundary points
            pred_points = np.argwhere(pred_mask)
            target_points = np.argwhere(target_mask)
            
            if len(pred_points) == 0 or len(target_points) == 0:
                hausdorff_distances[f"hausdorff_{self.class_names[i]}"] = float('inf')
                continue
            
            # Compute Hausdorff distance
            try:
                hd = directed_hausdorff(pred_points, target_points)[0]
                hausdorff_distances[f"hausdorff_{self.class_names[i]}"] = hd
            except:
                hausdorff_distances[f"hausdorff_{self.class_names[i]}"] = float('inf')
        
        return hausdorff_distances
    
    def compute_calibration_metrics(
        self,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        num_bins: int = 10,
    ) -> Dict[str, float]:
        """
        Compute calibration metrics.
        
        Args:
            probabilities: Predicted probabilities
            targets: Ground truth labels
            num_bins: Number of bins for calibration
            
        Returns:
            Dictionary of calibration metrics
        """
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        # For binary classification, use positive class probabilities
        if self.num_classes == 2:
            probs = probabilities[:, 1]
        else:
            probs = np.max(probabilities, axis=1)
        
        # Compute Expected Calibration Error (ECE)
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probs > bin_lower) & (probs <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = targets[in_bin].mean()
                avg_confidence_in_bin = probs[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        # Compute Maximum Calibration Error (MCE)
        mce = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probs > bin_lower) & (probs <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = targets[in_bin].mean()
                avg_confidence_in_bin = probs[in_bin].mean()
                mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
        
        return {
            "ece": ece,
            "mce": mce,
        }
    
    def compute_all_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute all available metrics.
        
        Args:
            predictions: Predicted labels
            targets: Ground truth labels
            probabilities: Predicted probabilities
            
        Returns:
            Dictionary of all metrics
        """
        all_metrics = {}
        
        # Classification metrics
        classification_metrics = self.compute_classification_metrics(predictions, targets, probabilities)
        all_metrics.update(classification_metrics)
        
        # Calibration metrics
        if probabilities is not None:
            calibration_metrics = self.compute_calibration_metrics(probabilities, targets)
            all_metrics.update(calibration_metrics)
        
        return all_metrics


def create_metrics_calculator(
    num_classes: int = 2,
    class_names: Optional[List[str]] = None,
) -> MedicalMetrics:
    """
    Factory function to create metrics calculator.
    
    Args:
        num_classes: Number of classes
        class_names: Names of classes
        
    Returns:
        MedicalMetrics instance
    """
    return MedicalMetrics(num_classes=num_classes, class_names=class_names)
