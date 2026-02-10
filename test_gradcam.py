"""
Test script for Grad-CAM implementation.

This script loads the trained model and generates heatmaps for a sample video.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
import cv2
import sys
import os

# Add src to path
sys.path.insert(0, 'src')

from explainability.gradcam import GradCAMExtractor, TemporalGradCAM
from explainability.visualizer import HeatmapOverlay, TemporalVisualizer


# Define the model architecture (same as training)
class DeepFakeModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        base = models.efficientnet_b0(pretrained=False)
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


def load_model(checkpoint_path):
    """Load trained model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")
    
    # Create model
    model = DeepFakeModel(num_classes=2)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✓ Model loaded successfully")
    print(f"  Seed: {checkpoint['seed']}")
    print(f"  Timestamp: {checkpoint['timestamp']}")
    
    if 'metadata' in checkpoint:
        print(f"  Best Val Acc: {checkpoint['metadata']['final_metrics']['best_val_acc']:.4f}")
    
    return model


def create_dummy_video_tensor(num_frames=10):
    """Create a dummy video tensor for testing."""
    print(f"\nCreating dummy video tensor ({num_frames} frames)...")
    
    # Create random frames (T, C, H, W)
    # Simulate normalized ImageNet input
    video_tensor = torch.randn(num_frames, 3, 224, 224)
    
    print(f"✓ Created tensor shape: {video_tensor.shape}")
    return video_tensor


def test_gradcam_single_frame(model):
    """Test Grad-CAM on a single frame."""
    print("\n" + "="*80)
    print("TEST 1: Single Frame Grad-CAM")
    print("="*80)
    
    # Create single frame
    frame = torch.randn(3, 224, 224)
    
    # Initialize Grad-CAM
    # Target layer: last convolutional layer of EfficientNet-B0
    target_layer = "cnn.8"  # Final block of EfficientNet-B0
    
    try:
        extractor = GradCAMExtractor(model, target_layer)
        print(f"✓ GradCAMExtractor initialized with target layer: {target_layer}")
        
        # Generate heatmap
        heatmap = extractor.generate_heatmap(frame, target_class=1)
        
        print(f"✓ Heatmap generated successfully")
        print(f"  Shape: {heatmap.shape}")
        print(f"  Value range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
        print(f"  Mean: {heatmap.mean():.4f}")
        
        # Verify properties
        assert heatmap.ndim == 2, "Heatmap should be 2D"
        assert heatmap.min() >= 0 and heatmap.max() <= 1, "Heatmap should be in [0, 1]"
        
        print("✓ All assertions passed!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_temporal_gradcam(model):
    """Test Temporal Grad-CAM on video sequence."""
    print("\n" + "="*80)
    print("TEST 2: Temporal Grad-CAM")
    print("="*80)
    
    # Create video tensor
    num_frames = 5
    video_tensor = create_dummy_video_tensor(num_frames)
    
    # Initialize Temporal Grad-CAM
    target_layer = "cnn.8"
    
    try:
        temporal_gradcam = TemporalGradCAM(model, target_layer)
        print(f"✓ TemporalGradCAM initialized with target layer: {target_layer}")
        
        # Generate heatmaps
        heatmaps = temporal_gradcam.generate_video_heatmaps(video_tensor, target_class=1)
        
        print(f"✓ Heatmaps generated successfully")
        print(f"  Shape: {heatmaps.shape}")
        print(f"  Expected: ({num_frames}, H, W)")
        print(f"  Value range: [{heatmaps.min():.4f}, {heatmaps.max():.4f}]")
        
        # Verify properties
        assert heatmaps.shape[0] == num_frames, f"Should have {num_frames} heatmaps"
        assert heatmaps.ndim == 3, "Heatmaps should be 3D (T, H, W)"
        
        print("✓ All assertions passed!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_heatmap_overlay():
    """Test heatmap overlay visualization."""
    print("\n" + "="*80)
    print("TEST 3: Heatmap Overlay")
    print("="*80)
    
    # Create dummy frame and heatmap
    frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    heatmap = np.random.rand(56, 56)  # Different size to test resizing
    
    try:
        overlay = HeatmapOverlay(colormap="jet", alpha=0.4)
        print("✓ HeatmapOverlay initialized")
        
        # Create overlay
        result = overlay.overlay_heatmap(frame, heatmap)
        
        print(f"✓ Overlay created successfully")
        print(f"  Input frame shape: {frame.shape}")
        print(f"  Input heatmap shape: {heatmap.shape}")
        print(f"  Output shape: {result.shape}")
        print(f"  Output dtype: {result.dtype}")
        print(f"  Value range: [{result.min()}, {result.max()}]")
        
        # Verify properties
        assert result.shape == frame.shape, "Output should match frame dimensions"
        assert result.dtype == np.uint8, "Output should be uint8"
        assert result.min() >= 0 and result.max() <= 255, "Values should be in [0, 255]"
        
        print("✓ All assertions passed!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_temporal_visualizer():
    """Test temporal visualizer."""
    print("\n" + "="*80)
    print("TEST 4: Temporal Visualizer")
    print("="*80)
    
    # Create dummy frames and heatmaps
    num_frames = 3
    frames = np.random.randint(0, 255, (num_frames, 224, 224, 3), dtype=np.uint8)
    heatmaps = np.random.rand(num_frames, 224, 224)
    
    try:
        visualizer = TemporalVisualizer(colormap="jet", alpha=0.4)
        print("✓ TemporalVisualizer initialized")
        
        # Create visualizations
        visualizations = visualizer.create_video_visualization(frames, heatmaps)
        
        print(f"✓ Visualizations created successfully")
        print(f"  Number of frames: {len(visualizations)}")
        print(f"  Frame shape: {visualizations[0].shape}")
        
        # Verify properties
        assert len(visualizations) == num_frames, f"Should have {num_frames} visualizations"
        assert visualizations[0].shape == frames[0].shape, "Output should match input dimensions"
        
        print("✓ All assertions passed!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*80)
    print("GRAD-CAM IMPLEMENTATION TEST SUITE")
    print("="*80)
    
    # Check if model exists
    model_path = "models/best_deepfake_model_reproducible.pth"
    if not os.path.exists(model_path):
        print(f"\n✗ Error: Model file not found at {model_path}")
        print("Please ensure the model is downloaded from Kaggle.")
        return
    
    # Load model
    try:
        model = load_model(model_path)
    except Exception as e:
        print(f"\n✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Run tests
    results = []
    
    results.append(("Single Frame Grad-CAM", test_gradcam_single_frame(model)))
    results.append(("Temporal Grad-CAM", test_temporal_gradcam(model)))
    results.append(("Heatmap Overlay", test_heatmap_overlay()))
    results.append(("Temporal Visualizer", test_temporal_visualizer()))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Grad-CAM implementation is working correctly.")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review the errors above.")


if __name__ == "__main__":
    main()
