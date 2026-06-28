"""
AutoML Computer Vision Module
Provides ImageDataLoader, image augmentations, and integration for Vision Models.
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional, Union
import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    HAS_CV = True
except ImportError:
    HAS_CV = False

from automl_core import logger


class ImageDataset(Dataset):
    """Custom PyTorch Dataset for Image Classification."""
    def __init__(self, file_paths: List[str], labels: Optional[List[int]] = None, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Failed to load image {img_path}: {e}")
            image = Image.new("RGB", (224, 224))
            
        if self.transform:
            image = self.transform(image)
            
        if self.labels is not None:
            label = self.labels[idx]
            return image, torch.tensor(label, dtype=torch.long)
        return image


class CVDataLoaderFactory:
    """Factory to create train and validation DataLoaders for CV tasks."""
    
    @staticmethod
    def get_transforms(is_train: bool, image_size: int = 224) -> 'transforms.Compose':
        """Get standard image transformations."""
        if not HAS_CV:
            raise ImportError("torchvision is required for Computer Vision tasks.")
            
        if is_train:
            return transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    @staticmethod
    def create_dataloaders(X_train: Union[pd.DataFrame, List[str], np.ndarray], 
                           y_train: Optional[Union[pd.Series, List[int], np.ndarray]] = None,
                           X_test: Optional[Union[pd.DataFrame, List[str], np.ndarray]] = None,
                           y_test: Optional[Union[pd.Series, List[int], np.ndarray]] = None,
                           batch_size: int = 32,
                           image_size: int = 224) -> Tuple[DataLoader, Optional[DataLoader]]:
        """
        Create train and test DataLoaders. 
        Expects X_train/X_test to be lists of paths or a 1D array of paths.
        """
        if not HAS_CV:
            raise ImportError("torchvision is required for Computer Vision tasks.")
            
        # Standardize input format
        def _to_list(data):
            if isinstance(data, pd.DataFrame):
                return data.iloc[:, 0].tolist()
            elif isinstance(data, pd.Series):
                return data.tolist()
            elif isinstance(data, np.ndarray):
                return data.flatten().tolist()
            return data

        X_train_list = _to_list(X_train)
        y_train_list = _to_list(y_train) if y_train is not None else None
        
        train_transform = CVDataLoaderFactory.get_transforms(is_train=True, image_size=image_size)
        train_ds = ImageDataset(X_train_list, labels=y_train_list, transform=train_transform)
        drop_last = len(train_ds) > batch_size
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)
        
        test_loader = None
        if X_test is not None:
            X_test_list = _to_list(X_test)
            y_test_list = _to_list(y_test) if y_test is not None else None
            test_transform = CVDataLoaderFactory.get_transforms(is_train=False, image_size=image_size)
            test_ds = ImageDataset(X_test_list, labels=y_test_list, transform=test_transform)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
            
        return train_loader, test_loader
