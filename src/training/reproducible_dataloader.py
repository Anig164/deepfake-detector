"""
Reproducible data loading with fixed random seeds for deepfake detection.

This module provides a data loader that ensures reproducible train/validation splits
across multiple runs by setting fixed random seeds for Python, NumPy, and PyTorch.
"""

import os
import random
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def set_all_seeds(seed: int):
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ReproducibleDataLoader:
    """Data loader with fixed seed for reproducible train/validation splits.
    
    This class ensures that train/validation splits are identical across multiple
    runs when using the same seed value.
    """
    
    def __init__(
        self,
        video_paths: List[str],
        labels_df: pd.DataFrame,
        seed: int = 42,
        train_ratio: float = 0.8,
        batch_size: int = 2,
        num_workers: int = 2
    ):
        """Initialize reproducible data loader.
        
        Args:
            video_paths: List of video file paths
            labels_df: DataFrame with video labels
            seed: Random seed for reproducibility (default: 42)
            train_ratio: Ratio of training data (default: 0.8)
            batch_size: Batch size for data loaders (default: 2)
            num_workers: Number of worker processes (default: 2)
        """
        self.video_paths = video_paths
        self.labels_df = labels_df
        self.seed = seed
        self.train_ratio = train_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Set all random seeds
        set_all_seeds(seed)
        
    def get_splits(
        self,
        dataset_class: type,
        transform,
        seq_len: int = 60,
        collate_fn=None
    ) -> Tuple[DataLoader, DataLoader]:
        """Create reproducible train/validation data loaders.
        
        Args:
            dataset_class: Dataset class to instantiate
            transform: Transformation to apply to frames
            seq_len: Number of frames per video (default: 60)
            collate_fn: Custom collate function (optional)
            
        Returns:
            Tuple of (train_loader, val_loader)
        """
        # Set seed again before shuffling to ensure reproducibility
        set_all_seeds(self.seed)
        
        # Shuffle video paths with fixed seed
        shuffled_paths = self.video_paths.copy()
        random.shuffle(shuffled_paths)
        
        # Split into train and validation
        split_idx = int(self.train_ratio * len(shuffled_paths))
        train_paths = shuffled_paths[:split_idx]
        val_paths = shuffled_paths[split_idx:]
        
        # Create datasets
        train_dataset = dataset_class(
            train_paths,
            self.labels_df,
            seq_len=seq_len,
            transform=transform
        )
        
        val_dataset = dataset_class(
            val_paths,
            self.labels_df,
            seq_len=seq_len,
            transform=transform
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=self._worker_init_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=self._worker_init_fn
        )
        
        return train_loader, val_loader
    
    def _worker_init_fn(self, worker_id: int):
        """Initialize worker with unique but reproducible seed.
        
        Args:
            worker_id: Worker process ID
        """
        worker_seed = self.seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
