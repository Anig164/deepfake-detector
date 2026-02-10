"""
KAGGLE NOTEBOOK - FOR LOCAL UPLOADED FILES

Use this if you upload the zip files and CSV directly to your Kaggle notebook.

Instructions:
1. Create new Kaggle notebook
2. Upload these files to the notebook:
   - Celeb_fake_face_only.zip
   - Celeb_real_face_only.zip
   - DFDC_FAKE_Face_only_data.zip
   - DFDC_REAL_Face_only_data.zip
   - FF_Face_only_data.zip
   - Gobal_metadata.csv
3. Enable GPU (P100 or T4)
4. Copy this ENTIRE file into ONE cell
5. Run it!
"""

# ============================================================================
# STEP 1: Extract ZIP files
# ============================================================================

import zipfile
import os

print("="*80)
print("EXTRACTING ZIP FILES")
print("="*80)

# Create data directory
os.makedirs('data', exist_ok=True)

# List of zip files to extract
zip_files = [
    'Celeb_fake_face_only.zip',
    'Celeb_real_face_only.zip',
    'DFDC_FAKE_Face_only_data.zip',
    'DFDC_REAL_Face_only_data.zip',
    'FF_Face_only_data.zip'
]

# Extract each zip file
for zip_file in zip_files:
    if os.path.exists(f'/kaggle/working/{zip_file}'):
        print(f"\nExtracting {zip_file}...")
        with zipfile.ZipFile(f'/kaggle/working/{zip_file}', 'r') as zip_ref:
            zip_ref.extractall('data/')
        print(f"✓ {zip_file} extracted")
    else:
        print(f"⚠ {zip_file} not found - make sure you uploaded it!")

print("\n✓ All files extracted to 'data/' directory")

# ============================================================================
# STEP 2: Setup Helper Files
# ============================================================================

print("\n" + "="*80)
print("CREATING HELPER FILES")
print("="*80)

os.makedirs('src/training', exist_ok=True)

# Save reproducible_dataloader.py
with open('src/training/reproducible_dataloader.py', 'w') as f:
    f.write('''"""
Reproducible data loading with fixed random seeds for deepfake detection.
"""

import os
import random
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def set_all_seeds(seed: int):
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ReproducibleDataLoader:
    """Data loader with fixed seed for reproducible train/validation splits."""
    
    def __init__(
        self,
        video_paths: List[str],
        labels_df: pd.DataFrame,
        seed: int = 42,
        train_ratio: float = 0.8,
        batch_size: int = 2,
        num_workers: int = 2
    ):
        self.video_paths = video_paths
        self.labels_df = labels_df
        self.seed = seed
        self.train_ratio = train_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        set_all_seeds(seed)
        
    def get_splits(
        self,
        dataset_class: type,
        transform,
        seq_len: int = 60,
        collate_fn=None
    ) -> Tuple[DataLoader, DataLoader]:
        """Create reproducible train/validation data loaders."""
        set_all_seeds(self.seed)
        
        shuffled_paths = self.video_paths.copy()
        random.shuffle(shuffled_paths)
        
        split_idx = int(self.train_ratio * len(shuffled_paths))
        train_paths = shuffled_paths[:split_idx]
        val_paths = shuffled_paths[split_idx:]
        
        train_dataset = dataset_class(
            train_paths, self.labels_df, seq_len=seq_len, transform=transform
        )
        val_dataset = dataset_class(
            val_paths, self.labels_df, seq_len=seq_len, transform=transform
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, collate_fn=collate_fn,
            worker_init_fn=self._worker_init_fn
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=collate_fn,
            worker_init_fn=self._worker_init_fn
        )
        
        return train_loader, val_loader
    
    def _worker_init_fn(self, worker_id: int):
        worker_seed = self.seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
''')

print("✓ reproducible_dataloader.py created")

# Save deepfake_trainer.py (same as before, shortened for brevity)
with open('src/training/deepfake_trainer.py', 'w') as f:
    f.write('''"""
Deepfake detection model trainer with reproducible checkpointing.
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

import sys
sys.path.insert(0, '/kaggle/working')
from src.training.reproducible_dataloader import set_all_seeds


class DeepfakeTrainer:
    """Trainer for deepfake detection models with reproducible checkpointing."""
    
    def __init__(
        self,
        model: nn.Module,
        seed: int = 42,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = model.to(device)
        self.seed = seed
        self.device = device
        set_all_seeds(seed)
        self.history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": []
        }
        
    def train(
        self, train_loader: DataLoader, val_loader: DataLoader,
        optimizer: Optimizer, criterion: nn.Module, epochs: int,
        early_stopping_patience: int = 4, min_delta: float = 0.001
    ) -> Dict[str, float]:
        """Train the model and return final metrics."""
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\\nEpoch {epoch + 1}/{epochs}")
            
            train_loss, train_acc = self._train_one_epoch(
                train_loader, optimizer, criterion
            )
            val_loss, val_acc = self._validate(val_loader, criterion)
            
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
            print(f"Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
            
            if val_acc > best_val_acc + min_delta:
                best_val_acc = val_acc
                patience_counter = 0
                print("Validation accuracy improved!")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        return {
            "train_loss": self.history["train_loss"][-1],
            "train_acc": self.history["train_acc"][-1],
            "val_loss": self.history["val_loss"][-1],
            "val_acc": self.history["val_acc"][-1],
            "best_val_acc": best_val_acc
        }
    
    def _train_one_epoch(self, loader, optimizer, criterion):
        self.model.train()
        total_loss, total_acc, valid_batches = 0.0, 0.0, 0
        
        for batch in tqdm(loader, desc="Training", leave=False):
            if batch is None:
                continue
            
            x, y = batch
            x, y = x.to(self.device), y.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            total_acc += (predictions == y).float().mean().item()
            valid_batches += 1
        
        return (total_loss / valid_batches if valid_batches > 0 else 0.0,
                total_acc / valid_batches if valid_batches > 0 else 0.0)
    
    def _validate(self, loader, criterion):
        self.model.eval()
        total_loss, all_preds, all_labels, valid_batches = 0.0, [], [], 0
        
        with torch.no_grad():
            for batch in tqdm(loader, desc="Validation", leave=False):
                if batch is None:
                    continue
                
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
                outputs = self.model(x)
                loss = criterion(outputs, y)
                
                total_loss += loss.item()
                predictions = torch.argmax(outputs, dim=1)
                all_preds.extend(predictions.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                valid_batches += 1
        
        avg_loss = total_loss / valid_batches if valid_batches > 0 else 0.0
        avg_acc = (sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
                   if len(all_labels) > 0 else 0.0)
        
        return avg_loss, avg_acc
    
    def save_checkpoint(self, path: str, metadata: Optional[Dict] = None,
                       optimizer: Optional[Optimizer] = None):
        """Save model checkpoint with metadata for reproducibility."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "seed": self.seed,
            "history": self.history,
            "timestamp": datetime.now().isoformat()
        }
        
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        if metadata is not None:
            checkpoint["metadata"] = metadata
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
        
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
''')

print("✓ deepfake_trainer.py created")
print("\n✓ Setup complete!")

# ============================================================================
# STEP 3: Import and Setup
# ============================================================================

print("\n" + "="*80)
print("IMPORTING LIBRARIES")
print("="*80)

import sys
sys.path.insert(0, '/kaggle/working')

import glob
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import Dataset
import cv2
import numpy as np

from src.training.reproducible_dataloader import ReproducibleDataLoader
from src.training.deepfake_trainer import DeepfakeTrainer

# Configuration - UPDATED FOR LOCAL FILES
DATA_ROOT = "/kaggle/working/data"  # Changed to local data directory
CSV_PATH = "/kaggle/working/Gobal_metadata.csv"  # CSV in working directory

VIDEO_DIRS = [
    "Celeb_fake_face_only",
    "Celeb_real_face_only",
    "DFDC_FAKE_Face_only_data",
    "DFDC_REAL_Face_only_data",
    "FF_Face_only_data"
]

RANDOM_SEED = 42
BATCH_SIZE = 2
NUM_WORKERS = 2
LEARNING_RATE = 1e-4
EPOCHS = 15
SEQ_LEN = 60

print("✓ Libraries imported")

# ============================================================================
# STEP 4: Dataset and Model Classes
# ============================================================================

class VideoDataset(Dataset):
    def __init__(self, video_paths, labels_df, seq_len=60, transform=None):
        self.video_paths = video_paths
        self.labels_df = labels_df
        self.seq_len = seq_len
        self.transform = transform
        self.label_map = {"FAKE": 0, "REAL": 1}

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        video_name = os.path.basename(video_path)
        row = self.labels_df[self.labels_df["file"] == video_name]
        
        if len(row) == 0:
            return None
        
        label_str = row["label"].values[0]
        label = self.label_map[label_str]
        frames = self._load_frames(video_path)
        return frames, label

    def _load_frames(self, path):
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total - 1, self.seq_len).astype(int)
        frames = []

        for i in range(total):
            ret, frame = cap.read()
            if not ret:
                break
            if i in indices:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.transform:
                    frame = self.transform(frame)
                frames.append(frame)

        cap.release()
        if len(frames) < self.seq_len:
            frames += [frames[-1]] * (self.seq_len - len(frames))
        return torch.stack(frames)


class DeepFakeModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        base = models.efficientnet_b0(pretrained=True)
        self.cnn = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.lstm = nn.LSTM(
            input_size=1280, hidden_size=512, num_layers=1,
            bidirectional=True, batch_first=True
        )
        self.fc = nn.Linear(1024, num_classes)
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        x = self.cnn(x)
        x = self.pool(x).squeeze(-1).squeeze(-1)
        x = x.view(b, t, -1)
        x, _ = self.lstm(x)
        x = torch.mean(x, dim=1)
        x = self.dropout(x)
        return self.fc(x)


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.default_collate(batch)

# ============================================================================
# STEP 5: Main Training
# ============================================================================

print("\n" + "="*80)
print("REPRODUCIBLE DEEPFAKE DETECTION TRAINING")
print("="*80)
print(f"\nRandom Seed: {RANDOM_SEED}")

# Load labels
print("\nLoading labels...")
labels_df = pd.read_csv(CSV_PATH, names=["file", "label"])
print(f"Total labels: {len(labels_df)}")

# Collect video paths
print("\nCollecting video paths...")
video_paths = []
for d in VIDEO_DIRS:
    paths = glob.glob(f"{DATA_ROOT}/{d}/**/*.mp4", recursive=True)
    video_paths.extend(paths)
    print(f"  {d}: {len(paths)} videos")

print(f"Total videos: {len(video_paths)}")

if len(video_paths) == 0:
    print("\n⚠ ERROR: No videos found!")
    print("Make sure you:")
    print("1. Uploaded all ZIP files")
    print("2. ZIP files were extracted correctly")
    print("3. Check the 'data/' directory")
else:
    # Transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Create data loaders
    print("\nCreating reproducible data splits...")
    data_loader = ReproducibleDataLoader(
        video_paths=video_paths, labels_df=labels_df,
        seed=RANDOM_SEED, train_ratio=0.8,
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
    )

    train_loader, val_loader = data_loader.get_splits(
        dataset_class=VideoDataset, transform=transform,
        seq_len=SEQ_LEN, collate_fn=collate_fn
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Create model and trainer
    print("\nInitializing model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = DeepFakeModel(num_classes=2)
    trainer = DeepfakeTrainer(model=model, seed=RANDOM_SEED, device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Train
    print("\nStarting training...")
    print("="*80)

    final_metrics = trainer.train(
        train_loader=train_loader, val_loader=val_loader,
        optimizer=optimizer, criterion=criterion,
        epochs=EPOCHS, early_stopping_patience=4, min_delta=0.001
    )

    # Results
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"\nFinal Metrics:")
    print(f"  Train Loss: {final_metrics['train_loss']:.4f}")
    print(f"  Train Acc:  {final_metrics['train_acc']:.4f}")
    print(f"  Val Loss:   {final_metrics['val_loss']:.4f}")
    print(f"  Val Acc:    {final_metrics['val_acc']:.4f}")
    print(f"  Best Val Acc: {final_metrics['best_val_acc']:.4f}")

    val_acc = final_metrics['val_acc']
    if 0.88 <= val_acc <= 0.92:
        print(f"\n✓ Validation accuracy ({val_acc:.2%}) is within target range (88-92%)")
    else:
        print(f"\n⚠ Validation accuracy ({val_acc:.2%}) is outside target range (88-92%)")

    # Save checkpoint
    print("\nSaving checkpoint...")
    os.makedirs("models", exist_ok=True)
    metadata = {
        "architecture": "EfficientNet-B0 + BiLSTM",
        "datasets": ["Celeb-DF", "DFDC", "FaceForensics++"],
        "total_videos": len(video_paths),
        "final_metrics": final_metrics
    }

    trainer.save_checkpoint(
        path="models/best_deepfake_model_reproducible.pth",
        metadata=metadata, optimizer=optimizer
    )

    print("\n" + "="*80)
    print("All done! Model saved with reproducible metadata.")
    print("="*80)
