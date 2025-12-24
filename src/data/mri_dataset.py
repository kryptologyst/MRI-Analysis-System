"""
Medical imaging data utilities and preprocessing functions.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
import pydicom
from PIL import Image
import cv2
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    Resized,
    RandFlipd,
    RandRotate90d,
    RandZoomd,
    RandGaussianNoised,
    RandAdjustContrastd,
    ToTensord,
)
from monai.data import DataLoader as MonaiDataLoader
import logging

logger = logging.getLogger(__name__)


class MRIDataset(Dataset):
    """
    MRI dataset class supporting both DICOM and NIfTI formats.
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        image_files: List[str],
        labels: List[int],
        transforms: Optional[Compose] = None,
        is_3d: bool = False,
    ):
        """
        Initialize MRI dataset.
        
        Args:
            data_dir: Directory containing image files
            image_files: List of image file paths
            labels: List of corresponding labels
            transforms: MONAI transforms to apply
            is_3d: Whether to process 3D volumes
        """
        self.data_dir = Path(data_dir)
        self.image_files = image_files
        self.labels = labels
        self.transforms = transforms
        self.is_3d = is_3d
        
        if len(image_files) != len(labels):
            raise ValueError("Number of image files must match number of labels")
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get item from dataset.
        
        Args:
            idx: Index of the item
            
        Returns:
            Dictionary containing image and label tensors
        """
        image_path = self.data_dir / self.image_files[idx]
        label = self.labels[idx]
        
        # Load image based on file extension
        if image_path.suffix.lower() in ['.nii', '.nii.gz']:
            image = self._load_nifti(image_path)
        elif image_path.suffix.lower() in ['.dcm', '.dicom']:
            image = self._load_dicom(image_path)
        elif image_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            image = self._load_image(image_path)
        else:
            raise ValueError(f"Unsupported file format: {image_path.suffix}")
        
        data = {
            "image": image,
            "label": np.array(label, dtype=np.int64),
        }
        
        if self.transforms:
            data = self.transforms(data)
        
        return data
    
    def _load_nifti(self, path: Path) -> np.ndarray:
        """Load NIfTI file."""
        try:
            nii_img = nib.load(str(path))
            return nii_img.get_fdata()
        except Exception as e:
            logger.error(f"Error loading NIfTI file {path}: {e}")
            raise
    
    def _load_dicom(self, path: Path) -> np.ndarray:
        """Load DICOM file."""
        try:
            dicom = pydicom.dcmread(str(path))
            return dicom.pixel_array
        except Exception as e:
            logger.error(f"Error loading DICOM file {path}: {e}")
            raise
    
    def _load_image(self, path: Path) -> np.ndarray:
        """Load regular image file."""
        try:
            image = Image.open(path).convert('L')  # Convert to grayscale
            return np.array(image)
        except Exception as e:
            logger.error(f"Error loading image file {path}: {e}")
            raise


def get_mri_transforms(
    image_size: Tuple[int, int] = (224, 224),
    is_3d: bool = False,
    augment: bool = True,
    normalize: bool = True,
) -> Compose:
    """
    Get MONAI transforms for MRI preprocessing.
    
    Args:
        image_size: Target image size (height, width)
        is_3d: Whether to use 3D transforms
        augment: Whether to include augmentation
        normalize: Whether to normalize intensities
        
    Returns:
        MONAI Compose transform
    """
    transforms = []
    
    # Load and ensure proper format
    transforms.extend([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
    ])
    
    if is_3d:
        # 3D specific transforms
        transforms.extend([
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            Orientationd(keys=["image"], axcodes="RAS"),
            CropForegroundd(keys=["image"], source_key="image"),
        ])
    else:
        # 2D transforms
        transforms.extend([
            Resized(keys=["image"], spatial_size=image_size, mode="bilinear"),
        ])
    
    # Normalization
    if normalize:
        transforms.append(
            ScaleIntensityRanged(
                keys=["image"],
                a_min=0,
                a_max=1000,  # Typical MRI intensity range
                b_min=0.0,
                b_max=1.0,
                clip=True,
            )
        )
    
    # Augmentation
    if augment:
        if is_3d:
            transforms.extend([
                RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
                RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 1)),
                RandZoomd(keys=["image"], prob=0.5, min_zoom=0.9, max_zoom=1.1),
                RandGaussianNoised(keys=["image"], prob=0.3, std=0.01),
                RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.8, 1.2)),
            ])
        else:
            transforms.extend([
                RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
                RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 1)),
                RandZoomd(keys=["image"], prob=0.5, min_zoom=0.9, max_zoom=1.1),
                RandGaussianNoised(keys=["image"], prob=0.3, std=0.01),
                RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.8, 1.2)),
            ])
    
    # Convert to tensor
    transforms.append(ToTensord(keys=["image", "label"]))
    
    return Compose(transforms)


def create_synthetic_mri_data(
    output_dir: Union[str, Path],
    num_samples: int = 100,
    image_size: Tuple[int, int] = (224, 224),
    num_classes: int = 2,
) -> Tuple[List[str], List[int]]:
    """
    Create synthetic MRI data for testing and demonstration.
    
    Args:
        output_dir: Directory to save synthetic data
        num_samples: Number of samples to generate
        image_size: Size of generated images
        num_classes: Number of classes
        
    Returns:
        Tuple of (image_files, labels)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_files = []
    labels = []
    
    for i in range(num_samples):
        # Generate synthetic MRI-like image
        image = np.random.randn(*image_size) * 50 + 100
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        # Add some structure to make it more realistic
        center_x, center_y = image_size[0] // 2, image_size[1] // 2
        y, x = np.ogrid[:image_size[0], :image_size[1]]
        
        # Create brain-like structure
        mask = (x - center_x) ** 2 + (y - center_y) ** 2 < (min(image_size) // 3) ** 2
        image[mask] = image[mask] * 1.2
        
        # Add some noise
        noise = np.random.normal(0, 10, image_size)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
        
        # Save image
        filename = f"synthetic_mri_{i:04d}.png"
        filepath = output_dir / filename
        
        # Convert to PIL and save
        pil_image = Image.fromarray(image, mode='L')
        pil_image.save(filepath)
        
        image_files.append(filename)
        labels.append(i % num_classes)
    
    logger.info(f"Generated {num_samples} synthetic MRI images in {output_dir}")
    return image_files, labels


def get_data_loaders(
    data_dir: Union[str, Path],
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (224, 224),
    augment: bool = True,
    normalize: bool = True,
    train_split: float = 0.8,
) -> Tuple[MonaiDataLoader, MonaiDataLoader]:
    """
    Create data loaders for training and validation.
    
    Args:
        data_dir: Directory containing data
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        image_size: Target image size
        augment: Whether to use augmentation
        normalize: Whether to normalize images
        train_split: Fraction of data to use for training
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    data_dir = Path(data_dir)
    
    # Check if synthetic data exists, create if not
    if not (data_dir / "synthetic_mri_0000.png").exists():
        logger.info("Creating synthetic MRI data...")
        create_synthetic_mri_data(data_dir, num_samples=100, image_size=image_size)
    
    # Get all image files
    image_files = [f.name for f in data_dir.glob("*.png")]
    labels = [int(f.stem.split("_")[-1]) % 2 for f in data_dir.glob("*.png")]
    
    # Split data
    num_train = int(len(image_files) * train_split)
    train_files = image_files[:num_train]
    train_labels = labels[:num_train]
    val_files = image_files[num_train:]
    val_labels = labels[num_train:]
    
    # Create transforms
    train_transforms = get_mri_transforms(
        image_size=image_size,
        augment=augment,
        normalize=normalize,
    )
    val_transforms = get_mri_transforms(
        image_size=image_size,
        augment=False,  # No augmentation for validation
        normalize=normalize,
    )
    
    # Create datasets
    train_dataset = MRIDataset(data_dir, train_files, train_labels, train_transforms)
    val_dataset = MRIDataset(data_dir, val_files, val_labels, val_transforms)
    
    # Create data loaders
    train_loader = MonaiDataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = MonaiDataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    logger.info(f"Created data loaders: {len(train_dataset)} train, {len(val_dataset)} val samples")
    return train_loader, val_loader
