"""
Reproducible training script for deepfake detection model.

This script demonstrates how to use the ReproducibleDataLoader and DeepfakeTrainer
to train a deepfake detection model with fixed random seeds for reproducibility.
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import glob
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import Dataset
import cv2
import numpy as np

from training.reproducible_dataloader import ReproducibleDataLoader
from training.deepfake_trainer import DeepfakeTrainer


# ============================================================================
# Configuration
# ============================================================================

DATA_ROOT = "/kaggle/input/preprocessed-deepfake-data"
CSV_PATH = f"{DATA_ROOT}/Gobal_metadata.csv"

VIDEO_DIRS = [
    "Celeb_fake_face_only/Celeb_fake_face_only",
    "Celeb_real_face_only/Celeb_real_face_only",
    "DFDC_FAKE_Face_only_data/DFDC_FAKE_Face_only_data",
    "DFDC_REAL_Face_only_data/DFDC_REAL_Face_only_data",
    "FF_Face_only_data/FF_Face_only_data"
]

# Training configuration
RANDOM_SEED = 42
BATCH_SIZE = 2
NUM_WORKERS = 2
LEARNING_RATE = 1e-4
EPOCHS = 15
SEQ_LEN = 60

# ============================================================================
# Dataset Class (from original notebook)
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


# ============================================================================
# Model Class (from original notebook)
# ============================================================================

class DeepFakeModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        base = models.efficientnet_b0(pretrained=True)
        self.cnn = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.lstm = nn.LSTM(
            input_size=1280,
            hidden_size=512,
            num_layers=1,
            bidirectional=True,
            batch_first=True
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


# ============================================================================
# Helper Functions
# ============================================================================

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.default_collate(batch)


# ============================================================================
# Main Training Script
# ============================================================================

def main():
    print("=" * 80)
    print("REPRODUCIBLE DEEPFAKE DETECTION TRAINING")
    print("=" * 80)
    print(f"\nRandom Seed: {RANDOM_SEED}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Sequence Length: {SEQ_LEN}")
    
    # Load labels
    print("\nLoading labels...")
    labels_df = pd.read_csv(CSV_PATH, names=["file", "label"])
    print(f"Total labels: {len(labels_df)}")
    
    # Collect video paths
    print("\nCollecting video paths...")
    video_paths = []
    for d in VIDEO_DIRS:
        paths = glob.glob(f"{DATA_ROOT}/{d}/*.mp4")
        video_paths.extend(paths)
        print(f"  {d}: {len(paths)} videos")
    
    print(f"Total videos: {len(video_paths)}")
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Create reproducible data loader
    print("\nCreating reproducible data splits...")
    data_loader = ReproducibleDataLoader(
        video_paths=video_paths,
        labels_df=labels_df,
        seed=RANDOM_SEED,
        train_ratio=0.8,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )
    
    train_loader, val_loader = data_loader.get_splits(
        dataset_class=VideoDataset,
        transform=transform,
        seq_len=SEQ_LEN,
        collate_fn=collate_fn
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print("\nInitializing model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    model = DeepFakeModel(num_classes=2)
    
    # Create trainer
    trainer = DeepfakeTrainer(model=model, seed=RANDOM_SEED, device=device)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Train model
    print("\nStarting training...")
    print("=" * 80)
    
    final_metrics = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        epochs=EPOCHS,
        early_stopping_patience=4,
        min_delta=0.001
    )
    
    # Print final results
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"\nFinal Metrics:")
    print(f"  Train Loss: {final_metrics['train_loss']:.4f}")
    print(f"  Train Acc:  {final_metrics['train_acc']:.4f}")
    print(f"  Val Loss:   {final_metrics['val_loss']:.4f}")
    print(f"  Val Acc:    {final_metrics['val_acc']:.4f}")
    print(f"  Best Val Acc: {final_metrics['best_val_acc']:.4f}")
    
    # Check if accuracy is in target range
    val_acc = final_metrics['val_acc']
    if 0.88 <= val_acc <= 0.92:
        print(f"\n✓ Validation accuracy ({val_acc:.2%}) is within target range (88-92%)")
    else:
        print(f"\n⚠ Validation accuracy ({val_acc:.2%}) is outside target range (88-92%)")
    
    # Save checkpoint
    print("\nSaving checkpoint...")
    metadata = {
        "architecture": "EfficientNet-B0 + BiLSTM",
        "datasets": ["Celeb-DF", "DFDC", "FaceForensics++"],
        "total_videos": len(video_paths),
        "train_videos": len(train_loader.dataset),
        "val_videos": len(val_loader.dataset),
        "final_metrics": final_metrics
    }
    
    trainer.save_checkpoint(
        path="models/best_deepfake_model_reproducible.pth",
        metadata=metadata,
        optimizer=optimizer
    )
    
    print("\n" + "=" * 80)
    print("All done! Model saved with reproducible metadata.")
    print("=" * 80)


if __name__ == "__main__":
    main()
