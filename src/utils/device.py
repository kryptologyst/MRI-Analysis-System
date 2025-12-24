"""
Utility functions for device management and reproducibility.
"""

import os
import random
from typing import Optional, List
import torch
import numpy as np
import logging

logger = logging.getLogger(__name__)


def get_device(preferred_devices: Optional[List[str]] = None) -> torch.device:
    """
    Get the best available device with fallback support.
    
    Args:
        preferred_devices: List of preferred devices in order of preference
        
    Returns:
        torch.device: The best available device
    """
    if preferred_devices is None:
        preferred_devices = ["cuda", "mps", "cpu"]
    
    for device_name in preferred_devices:
        if device_name == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
            return device
        elif device_name == "mps" and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using Apple Silicon MPS device")
            return device
        elif device_name == "cpu":
            device = torch.device("cpu")
            logger.info("Using CPU device")
            return device
    
    # Fallback to CPU if nothing else works
    logger.warning("No preferred devices available, falling back to CPU")
    return torch.device("cpu")


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
        deterministic: Whether to use deterministic algorithms
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set environment variables for additional reproducibility
        os.environ["PYTHONHASHSEED"] = str(seed)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        
        # Enable deterministic algorithms (PyTorch 1.12+)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True)
    
    logger.info(f"Random seed set to {seed}, deterministic={deterministic}")


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model: torch.nn.Module) -> str:
    """
    Get human-readable model size.
    
    Args:
        model: PyTorch model
        
    Returns:
        str: Model size in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return f"{size_all_mb:.2f} MB"
