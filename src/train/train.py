"""
Training script for MRI analysis system.
"""

import os
import logging
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from omegaconf import OmegaConf

from src.models.mri_models import create_model
from src.losses.losses import create_loss_function
from src.metrics.metrics import create_metrics_calculator
from src.data.mri_dataset import get_data_loaders
from src.utils.device import get_device, set_seed, count_parameters, get_model_size

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MRITrainer:
    """
    Trainer class for MRI analysis models.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = get_device(config.get("device", {}).get("fallback_order", ["cuda", "mps", "cpu"]))
        
        # Set random seed
        set_seed(
            seed=config.get("seed", 42),
            deterministic=config.get("deterministic", True)
        )
        
        # Create model
        self.model = create_model(
            model_name=config["model"]["name"],
            num_classes=config["model"]["num_classes"],
            pretrained=config["model"]["pretrained"],
            dropout=config["model"]["dropout"],
        ).to(self.device)
        
        # Create loss function
        self.criterion = create_loss_function(
            loss_name=config["loss"]["name"],
            **{k: v for k, v in config["loss"].items() if k != "name"}
        )
        
        # Create optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
        )
        
        # Create scheduler
        if config["training"]["scheduler"] == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config["training"]["epochs"]
            )
        elif config["training"]["scheduler"] == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=config["training"]["epochs"] // 3,
                gamma=0.1
            )
        elif config["training"]["scheduler"] == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                patience=5,
                factor=0.5
            )
        else:
            self.scheduler = None
        
        # Create metrics calculator
        self.metrics_calculator = create_metrics_calculator(
            num_classes=config["model"]["num_classes"],
            class_names=["Normal", "Abnormal"]
        )
        
        # Setup logging
        self.log_dir = Path(config["logging"]["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        if config["logging"]["tensorboard"]:
            self.writer = SummaryWriter(self.log_dir / "tensorboard")
        else:
            self.writer = None
        
        # Training state
        self.best_metric = 0.0
        self.patience_counter = 0
        self.epoch = 0
        
        logger.info(f"Model created: {count_parameters(self.model)} parameters, {get_model_size(self.model)}")
    
    def train_epoch(self, train_loader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {self.epoch}")
        for batch in pbar:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Collect metrics
            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            probabilities = torch.softmax(outputs, dim=1)
            
            all_predictions.append(predictions)
            all_targets.append(labels)
            all_probabilities.append(probabilities)
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Compute epoch metrics
        all_predictions = torch.cat(all_predictions)
        all_targets = torch.cat(all_targets)
        all_probabilities = torch.cat(all_probabilities)
        
        metrics = self.metrics_calculator.compute_all_metrics(
            all_predictions, all_targets, all_probabilities
        )
        metrics["loss"] = total_loss / len(train_loader)
        
        return metrics
    
    def validate_epoch(self, val_loader) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation")
            for batch in pbar:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Collect metrics
                total_loss += loss.item()
                predictions = torch.argmax(outputs, dim=1)
                probabilities = torch.softmax(outputs, dim=1)
                
                all_predictions.append(predictions)
                all_targets.append(labels)
                all_probabilities.append(probabilities)
                
                # Update progress bar
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Compute epoch metrics
        all_predictions = torch.cat(all_predictions)
        all_targets = torch.cat(all_targets)
        all_probabilities = torch.cat(all_probabilities)
        
        metrics = self.metrics_calculator.compute_all_metrics(
            all_predictions, all_targets, all_probabilities
        )
        metrics["loss"] = total_loss / len(val_loader)
        
        return metrics
    
    def train(self, train_loader, val_loader):
        """
        Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        logger.info("Starting training...")
        
        for epoch in range(self.config["training"]["epochs"]):
            self.epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            
            # Validate
            val_metrics = self.validate_epoch(val_loader)
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()
            
            # Log metrics
            self.log_metrics(train_metrics, val_metrics, epoch)
            
            # Save best model
            current_metric = val_metrics.get("auc", val_metrics.get("accuracy", 0.0))
            if current_metric > self.best_metric:
                self.best_metric = current_metric
                self.patience_counter = 0
                self.save_checkpoint("best_model.pth")
                logger.info(f"New best model saved with metric: {current_metric:.4f}")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if (self.config["training"]["early_stopping"] and 
                self.patience_counter >= self.config["training"]["patience"]):
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Save final model
        self.save_checkpoint("final_model.pth")
        logger.info("Training completed!")
    
    def log_metrics(self, train_metrics: Dict, val_metrics: Dict, epoch: int):
        """
        Log metrics to console and tensorboard.
        
        Args:
            train_metrics: Training metrics
            val_metrics: Validation metrics
            epoch: Current epoch
        """
        # Console logging
        logger.info(f"Epoch {epoch}:")
        logger.info(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                   f"Accuracy: {train_metrics['accuracy']:.4f}, "
                   f"AUC: {train_metrics.get('auc', 0.0):.4f}")
        logger.info(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                   f"Accuracy: {val_metrics['accuracy']:.4f}, "
                   f"AUC: {val_metrics.get('auc', 0.0):.4f}")
        
        # TensorBoard logging
        if self.writer:
            for key, value in train_metrics.items():
                self.writer.add_scalar(f"Train/{key}", value, epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f"Val/{key}", value, epoch)
            
            # Learning rate
            self.writer.add_scalar("Learning_Rate", self.optimizer.param_groups[0]['lr'], epoch)
    
    def save_checkpoint(self, filename: str):
        """
        Save model checkpoint.
        
        Args:
            filename: Checkpoint filename
        """
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_metric": self.best_metric,
            "config": self.config,
        }
        
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        torch.save(checkpoint, self.log_dir / filename)
    
    def load_checkpoint(self, filename: str):
        """
        Load model checkpoint.
        
        Args:
            filename: Checkpoint filename
        """
        checkpoint = torch.load(self.log_dir / filename, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.best_metric = checkpoint["best_metric"]
        self.epoch = checkpoint["epoch"]
        
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])


def main():
    """Main training function."""
    # Load configuration
    config_path = Path("configs/config.yaml")
    config = OmegaConf.load(config_path)
    
    # Create data loaders
    train_loader, val_loader = get_data_loaders(
        data_dir=config["data"]["input_dir"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        image_size=tuple(config["data"]["image_size"]),
        augment=config["data"]["augment"],
        normalize=config["data"]["normalize"],
    )
    
    # Create trainer
    trainer = MRITrainer(config)
    
    # Train model
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
