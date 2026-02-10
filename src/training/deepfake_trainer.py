"""
Deepfake detection model trainer with reproducible checkpointing.

This module provides a trainer class that manages the training loop,
validation, and checkpoint saving with metadata for reproducibility.
"""

import json
import os
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from .reproducible_dataloader import set_all_seeds


class DeepfakeTrainer:
    """Trainer for deepfake detection models with reproducible checkpointing."""
    
    def __init__(
        self,
        model: nn.Module,
        seed: int = 42,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """Initialize trainer with reproducible random state.
        
        Args:
            model: PyTorch model to train
            seed: Random seed for reproducibility (default: 42)
            device: Device to train on (default: cuda if available, else cpu)
        """
        self.model = model.to(device)
        self.seed = seed
        self.device = device
        
        # Set all random seeds for reproducibility
        set_all_seeds(seed)
        
        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": []
        }
        
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        criterion: nn.Module,
        epochs: int,
        early_stopping_patience: int = 4,
        min_delta: float = 0.001
    ) -> Dict[str, float]:
        """Train the model and return final metrics.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer for training
            criterion: Loss function
            epochs: Number of training epochs
            early_stopping_patience: Patience for early stopping (default: 4)
            min_delta: Minimum improvement for early stopping (default: 0.001)
            
        Returns:
            Dictionary with final metrics (train_loss, train_acc, val_loss, val_acc)
        """
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Training phase
            train_loss, train_acc = self._train_one_epoch(
                train_loader, optimizer, criterion
            )
            
            # Validation phase
            val_loss, val_acc = self._validate(val_loader, criterion)
            
            # Update history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            
            # Print metrics
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
            print(f"Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
            
            # Early stopping check
            if val_acc > best_val_acc + min_delta:
                best_val_acc = val_acc
                patience_counter = 0
                print("Validation accuracy improved!")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        # Return final metrics
        return {
            "train_loss": self.history["train_loss"][-1],
            "train_acc": self.history["train_acc"][-1],
            "val_loss": self.history["val_loss"][-1],
            "val_acc": self.history["val_acc"][-1],
            "best_val_acc": best_val_acc
        }
    
    def _train_one_epoch(
        self,
        loader: DataLoader,
        optimizer: Optimizer,
        criterion: nn.Module
    ) -> tuple:
        """Train for one epoch.
        
        Args:
            loader: Training data loader
            optimizer: Optimizer
            criterion: Loss function
            
        Returns:
            Tuple of (average_loss, average_accuracy)
        """
        self.model.train()
        total_loss = 0.0
        total_acc = 0.0
        valid_batches = 0
        
        for batch in tqdm(loader, desc="Training", leave=False):
            if batch is None:
                continue
            
            x, y = batch
            x, y = x.to(self.device), y.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(x)
            loss = criterion(outputs, y)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Calculate metrics
            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            total_acc += (predictions == y).float().mean().item()
            valid_batches += 1
        
        avg_loss = total_loss / valid_batches if valid_batches > 0 else 0.0
        avg_acc = total_acc / valid_batches if valid_batches > 0 else 0.0
        
        return avg_loss, avg_acc
    
    def _validate(
        self,
        loader: DataLoader,
        criterion: nn.Module
    ) -> tuple:
        """Validate the model.
        
        Args:
            loader: Validation data loader
            criterion: Loss function
            
        Returns:
            Tuple of (average_loss, average_accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        valid_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(loader, desc="Validation", leave=False):
                if batch is None:
                    continue
                
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
                
                # Forward pass
                outputs = self.model(x)
                loss = criterion(outputs, y)
                
                # Calculate metrics
                total_loss += loss.item()
                predictions = torch.argmax(outputs, dim=1)
                all_preds.extend(predictions.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                valid_batches += 1
        
        avg_loss = total_loss / valid_batches if valid_batches > 0 else 0.0
        
        # Calculate accuracy
        if len(all_labels) > 0:
            correct = sum(p == l for p, l in zip(all_preds, all_labels))
            avg_acc = correct / len(all_labels)
        else:
            avg_acc = 0.0
        
        return avg_loss, avg_acc
    
    def save_checkpoint(
        self,
        path: str,
        metadata: Optional[Dict] = None,
        optimizer: Optional[Optimizer] = None
    ):
        """Save model checkpoint with metadata for reproducibility.
        
        Args:
            path: Path to save checkpoint
            metadata: Additional metadata to save (optional)
            optimizer: Optimizer state to save (optional)
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        # Prepare checkpoint data
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "seed": self.seed,
            "history": self.history,
            "timestamp": datetime.now().isoformat()
        }
        
        # Add optimizer state if provided
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        
        # Add custom metadata if provided
        if metadata is not None:
            checkpoint["metadata"] = metadata
        
        # Save checkpoint
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
        
        # Also save metadata as JSON for easy inspection
        metadata_path = path.replace(".pth", "_metadata.json")
        metadata_dict = {
            "seed": self.seed,
            "timestamp": checkpoint["timestamp"],
            "history": self.history
        }
        if metadata is not None:
            metadata_dict.update(metadata)
        
        with open(metadata_path, "w") as f:
            json.dump(metadata_dict, f, indent=2)
        print(f"Metadata saved to {metadata_path}")
    
    def load_checkpoint(
        self,
        path: str,
        optimizer: Optional[Optimizer] = None
    ) -> Dict:
        """Load model checkpoint and return metadata.
        
        Args:
            path: Path to checkpoint file
            optimizer: Optimizer to load state into (optional)
            
        Returns:
            Dictionary with checkpoint metadata
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        # Load optimizer state if provided
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        # Restore history
        if "history" in checkpoint:
            self.history = checkpoint["history"]
        
        # Restore seed
        if "seed" in checkpoint:
            self.seed = checkpoint["seed"]
            set_all_seeds(self.seed)
        
        print(f"Checkpoint loaded from {path}")
        
        return {
            "seed": checkpoint.get("seed"),
            "timestamp": checkpoint.get("timestamp"),
            "metadata": checkpoint.get("metadata", {})
        }
