"""
Demo script for Grad-CAM visualization on a video.

This script loads a video, runs the model, and generates heatmap visualizations.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
import cv2
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

from explainability.gradcam import TemporalGradCAM
from explainability.visualizer import TemporalVisualizer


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
    
    model = DeepFakeModel(num_classes=2)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✓ Model loaded successfully")
    return model


def extract_frames_from_video(video_path, max_frames=10, target_size=(224, 224)):
    """Extract frames from video file."""
    print(f"\nExtracting frames from {video_path}...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"  Total frames: {total_frames}")
    print(f"  FPS: {fps:.2f}")
    
    # Sample frames evenly
    frame_indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
    
    frames = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count in frame_indices:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize
            frame_resized = cv2.resize(frame_rgb, target_size)
            frames.append(frame_resized)
        
        frame_count += 1
    
    cap.release()
    
    frames = np.array(frames)
    print(f"✓ Extracted {len(frames)} frames, shape: {frames.shape}")
    
    return frames


def preprocess_frames(frames):
    """Preprocess frames for model input."""
    print("\nPreprocessing frames...")
    
    # ImageNet normalization
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Apply transform to each frame
    tensors = []
    for frame in frames:
        tensor = transform(frame)
        tensors.append(tensor)
    
    # Stack into (T, C, H, W)
    video_tensor = torch.stack(tensors)
    
    print(f"✓ Preprocessed tensor shape: {video_tensor.shape}")
    return video_tensor


def predict(model, video_tensor):
    """Run prediction on video."""
    print("\nRunning prediction...")
    
    # Add batch dimension (1, T, C, H, W)
    input_tensor = video_tensor.unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(output, dim=1).item()
        confidence = probabilities[0, prediction].item()
    
    label = "FAKE" if prediction == 0 else "REAL"
    
    print(f"✓ Prediction: {label}")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  Raw scores: Real={probabilities[0, 1]:.4f}, Fake={probabilities[0, 0]:.4f}")
    
    return prediction, confidence


def generate_heatmaps(model, video_tensor, target_class):
    """Generate Grad-CAM heatmaps."""
    print("\nGenerating Grad-CAM heatmaps...")
    
    target_layer = "cnn.8"  # Final conv layer of EfficientNet-B0
    gradcam = TemporalGradCAM(model, target_layer)
    
    heatmaps = gradcam.generate_video_heatmaps(video_tensor, target_class)
    
    print(f"✓ Generated {len(heatmaps)} heatmaps, shape: {heatmaps.shape}")
    return heatmaps


def create_visualizations(frames, heatmaps, output_dir="output"):
    """Create and save heatmap visualizations."""
    print(f"\nCreating visualizations...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    visualizer = TemporalVisualizer(colormap="jet", alpha=0.4)
    visualizations = visualizer.create_video_visualization(frames, heatmaps)
    
    # Save each frame
    for i, vis_frame in enumerate(visualizations):
        output_path = os.path.join(output_dir, f"frame_{i:03d}_heatmap.jpg")
        # Convert RGB to BGR for OpenCV
        vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, vis_frame_bgr)
    
    print(f"✓ Saved {len(visualizations)} visualizations to {output_dir}/")
    
    # Also save original frames for comparison
    for i, frame in enumerate(frames):
        output_path = os.path.join(output_dir, f"frame_{i:03d}_original.jpg")
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, frame_bgr)
    
    return visualizations


def main():
    """Run Grad-CAM demo."""
    print("="*80)
    print("GRAD-CAM DEMO: Deepfake Detection with Explainability")
    print("="*80)
    
    # Check for video file
    if len(sys.argv) < 2:
        print("\n⚠️  No video file provided!")
        print("\nUsage:")
        print("  python3 demo_gradcam.py <path_to_video.mp4>")
        print("\nExample:")
        print("  python3 demo_gradcam.py sample_video.mp4")
        print("\nNote: You'll need a video file to test with.")
        print("You can use any MP4/AVI video file (real or fake face video).")
        return
    
    video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"\n✗ Error: Video file not found: {video_path}")
        return
    
    # Load model
    model_path = "models/best_deepfake_model_reproducible.pth"
    if not os.path.exists(model_path):
        print(f"\n✗ Error: Model file not found: {model_path}")
        return
    
    model = load_model(model_path)
    
    # Extract frames
    try:
        frames = extract_frames_from_video(video_path, max_frames=10)
    except Exception as e:
        print(f"\n✗ Error extracting frames: {e}")
        return
    
    # Preprocess
    video_tensor = preprocess_frames(frames)
    
    # Predict
    prediction, confidence = predict(model, video_tensor)
    
    # Generate heatmaps (use predicted class)
    heatmaps = generate_heatmaps(model, video_tensor, target_class=prediction)
    
    # Create visualizations
    output_dir = f"output_{Path(video_path).stem}"
    visualizations = create_visualizations(frames, heatmaps, output_dir)
    
    # Summary
    print("\n" + "="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print(f"\n📊 Results:")
    print(f"  Video: {video_path}")
    print(f"  Prediction: {'FAKE' if prediction == 0 else 'REAL'}")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  Frames analyzed: {len(frames)}")
    print(f"\n📁 Output:")
    print(f"  Directory: {output_dir}/")
    print(f"  Files:")
    print(f"    - frame_XXX_original.jpg (original frames)")
    print(f"    - frame_XXX_heatmap.jpg (with Grad-CAM overlay)")
    print(f"\n💡 Interpretation:")
    print(f"  Red/yellow regions = areas the model focused on")
    print(f"  These regions influenced the {['FAKE', 'REAL'][prediction]} prediction")
    print("\n🎉 Grad-CAM visualization complete!")


if __name__ == "__main__":
    main()
