"""
Complete Deepfake Detection System - End-to-End Demo

This script demonstrates the complete pipeline:
1. Load trained PyTorch model
2. Export to ONNX (optional, for faster inference)
3. Process video
4. Generate prediction + Grad-CAM heatmaps
5. Save visualizations

Usage:
    python3 complete_system.py <video_path>
"""

import sys
import os
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
import numpy as np

# Add src to path
sys.path.insert(0, 'src')

from preprocessing.video_processor import VideoFrameExtractor, FrameTransformer
from explainability.gradcam import TemporalGradCAM
from explainability.visualizer import TemporalVisualizer
from export.onnx_exporter import ModelExporter


# Model definition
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


class DeepfakeDetectionSystem:
    """Complete deepfake detection system with explainability."""
    
    def __init__(self, model_path: str, max_frames: int = 60):
        """Initialize the system.
        
        Args:
            model_path: Path to trained PyTorch model checkpoint
            max_frames: Number of frames to extract per video
                       60 = High accuracy (matches training, slower ~10-15s)
                       10 = Fast inference (slight accuracy trade-off, ~2-3s)
        """
        print("="*80)
        print("INITIALIZING DEEPFAKE DETECTION SYSTEM")
        print("="*80)
        
        # Load model
        print("\n1. Loading model...")
        self.model = self._load_model(model_path)
        print("   ✓ Model loaded")
        
        # Initialize components
        print("\n2. Initializing components...")
        self.frame_extractor = VideoFrameExtractor(target_fps=10, max_frames=max_frames)
        self.frame_transformer = FrameTransformer(image_size=224)
        self.gradcam = TemporalGradCAM(self.model, target_layer="cnn.8")
        self.visualizer = TemporalVisualizer(colormap="jet", alpha=0.4)
        print("   ✓ All components ready")
        
        print("\n✓ System initialized successfully!")
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load trained model from checkpoint."""
        model = DeepFakeModel(num_classes=2)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model
    
    def analyze_video(self, video_path: str, output_dir: str = None):
        """Analyze video and generate results.
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save results (optional)
            
        Returns:
            dict: Analysis results with prediction, confidence, and visualizations
        """
        print("\n" + "="*80)
        print(f"ANALYZING VIDEO: {video_path}")
        print("="*80)
        
        # 1. Extract frames
        print("\n[1/5] Extracting frames...")
        frames = self.frame_extractor.extract_frames(video_path)
        print(f"      ✓ Extracted {len(frames)} frames")
        
        # 2. Preprocess
        print("\n[2/5] Preprocessing frames...")
        video_tensor = self.frame_transformer.transform_frames(frames)
        print(f"      ✓ Tensor shape: {video_tensor.shape}")
        
        # 3. Predict
        print("\n[3/5] Running prediction...")
        prediction, confidence, probabilities = self._predict(video_tensor)
        label = "FAKE" if prediction == 0 else "REAL"
        print(f"      ✓ Prediction: {label}")
        print(f"      ✓ Confidence: {confidence:.2%}")
        
        # 4. Generate heatmaps
        print("\n[4/5] Generating Grad-CAM heatmaps...")
        heatmaps = self.gradcam.generate_video_heatmaps(video_tensor, prediction)
        print(f"      ✓ Generated {len(heatmaps)} heatmaps")
        
        # 5. Create visualizations
        print("\n[5/5] Creating visualizations...")
        visualizations = self.visualizer.create_video_visualization(frames, heatmaps)
        print(f"      ✓ Created {len(visualizations)} visualizations")
        
        # Save results if output directory specified
        if output_dir:
            self._save_results(frames, visualizations, output_dir, video_path)
        
        # Return results
        results = {
            'video_path': video_path,
            'prediction': label,
            'confidence': confidence,
            'probabilities': {
                'FAKE': float(probabilities[0]),
                'REAL': float(probabilities[1])
            },
            'num_frames': len(frames),
            'frames': frames,
            'heatmaps': heatmaps,
            'visualizations': visualizations
        }
        
        self._print_summary(results)
        
        return results
    
    def _predict(self, video_tensor: torch.Tensor):
        """Run prediction on video tensor."""
        input_tensor = video_tensor.unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            prediction = torch.argmax(output, dim=1).item()
            confidence = probabilities[prediction].item()
        
        return prediction, confidence, probabilities.numpy()
    
    def _save_results(self, frames, visualizations, output_dir, video_path):
        """Save analysis results to disk."""
        import cv2
        
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Save original frames and visualizations
        for i, (frame, vis) in enumerate(zip(frames, visualizations)):
            # Original
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_dir / f"frame_{i:03d}_original.jpg"), frame_bgr)
            
            # Visualization
            vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_dir / f"frame_{i:03d}_heatmap.jpg"), vis_bgr)
        
        print(f"\n      ✓ Results saved to: {output_dir}/")
    
    def _print_summary(self, results):
        """Print analysis summary."""
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE")
        print("="*80)
        print(f"\n📊 Results:")
        print(f"   Video: {results['video_path']}")
        print(f"   Prediction: {results['prediction']}")
        print(f"   Confidence: {results['confidence']:.2%}")
        print(f"   Frames analyzed: {results['num_frames']}")
        print(f"\n📈 Probabilities:")
        print(f"   FAKE: {results['probabilities']['FAKE']:.2%}")
        print(f"   REAL: {results['probabilities']['REAL']:.2%}")
    
    def export_to_onnx(self, output_path: str = "models/deepfake_model.onnx"):
        """Export model to ONNX format for faster inference.
        
        Args:
            output_path: Path to save ONNX model
        """
        print("\n" + "="*80)
        print("EXPORTING MODEL TO ONNX")
        print("="*80)
        
        exporter = ModelExporter()
        exporter.export_to_onnx(self.model, output_path)
        
        # Validate
        print("\nValidating ONNX export...")
        max_diff = exporter.validate_onnx(self.model, output_path)
        
        if max_diff >= 0 and max_diff < 1e-5:
            print("\n✓ ONNX export successful and validated!")
        elif max_diff >= 0:
            print(f"\n⚠️  ONNX export complete but validation shows difference: {max_diff:.2e}")
        else:
            print("\n⚠️  ONNX export complete (validation skipped - install onnxruntime)")
        
        return output_path


def main():
    """Main function."""
    
    if len(sys.argv) < 2:
        print("\n⚠️  No video file provided!")
        print("\nUsage:")
        print("  python3 complete_system.py <video_path>")
        print("\nExample:")
        print("  python3 complete_system.py test_videos/id33_id34_0001.mp4")
        return
    
    video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"\n✗ Error: Video file not found: {video_path}")
        return
    
    # Check model
    model_path = "models/best_deepfake_model_reproducible.pth"
    if not os.path.exists(model_path):
        print(f"\n✗ Error: Model file not found: {model_path}")
        return
    
    # Ask user for frame count preference
    print("\nFrame extraction options:")
    print("  1. Fast mode (10 frames) - ~2-3 seconds per video")
    print("  2. Accurate mode (60 frames) - ~10-15 seconds per video, matches training")
    
    choice = input("\nSelect mode (1 or 2, default=2): ").strip()
    max_frames = 10 if choice == "1" else 60
    
    print(f"\n✓ Using {max_frames} frames per video\n")
    
    # Initialize system
    system = DeepfakeDetectionSystem(model_path, max_frames=max_frames)
    
    # Analyze video
    output_dir = f"output_{Path(video_path).stem}"
    results = system.analyze_video(video_path, output_dir=output_dir)
    
    # Optional: Export to ONNX
    print("\n" + "="*80)
    export_onnx = input("Export model to ONNX for faster inference? (y/n): ").lower().strip()
    if export_onnx == 'y':
        system.export_to_onnx()
    
    print("\n🎉 All done!")


if __name__ == "__main__":
    main()
