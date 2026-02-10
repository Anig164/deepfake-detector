"""
Benchmark PyTorch vs ONNX inference speed.

Compares inference time and accuracy between PyTorch and ONNX models.
"""

import sys
import time
import torch
import torch.nn as nn
from torchvision import models
import numpy as np

sys.path.insert(0, 'src')

from preprocessing.video_processor import VideoFrameExtractor, FrameTransformer

# Check if onnxruntime is available
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("⚠️  onnxruntime not installed. Install with: pip install onnxruntime")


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


def load_pytorch_model(model_path):
    """Load PyTorch model."""
    model = DeepFakeModel(num_classes=2)
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def load_onnx_model(onnx_path):
    """Load ONNX model."""
    if not ONNX_AVAILABLE:
        return None
    
    session = ort.InferenceSession(
        onnx_path,
        providers=['CPUExecutionProvider']
    )
    return session


def benchmark_pytorch(model, video_tensor, num_runs=10):
    """Benchmark PyTorch inference."""
    print("\n" + "="*80)
    print("BENCHMARKING PYTORCH MODEL")
    print("="*80)
    
    input_tensor = video_tensor.unsqueeze(0)
    
    # Warmup
    print("\nWarming up...")
    for _ in range(3):
        with torch.no_grad():
            _ = model(input_tensor)
    
    # Benchmark
    print(f"Running {num_runs} inference iterations...")
    times = []
    
    for i in range(num_runs):
        start = time.time()
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            prediction = torch.argmax(output, dim=1).item()
        end = time.time()
        times.append(end - start)
        
        if i == 0:
            # Store first prediction for comparison
            first_pred = prediction
            first_probs = probabilities.numpy()
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    
    print(f"\n✓ PyTorch Results:")
    print(f"   Average time: {avg_time*1000:.2f}ms")
    print(f"   Std dev: {std_time*1000:.2f}ms")
    print(f"   Min time: {min_time*1000:.2f}ms")
    print(f"   Max time: {max_time*1000:.2f}ms")
    print(f"   Prediction: {'FAKE' if first_pred == 0 else 'REAL'}")
    print(f"   Confidence: {first_probs[first_pred]:.2%}")
    
    return {
        'avg_time': avg_time,
        'std_time': std_time,
        'min_time': min_time,
        'max_time': max_time,
        'prediction': first_pred,
        'probabilities': first_probs
    }


def benchmark_onnx(session, video_tensor, num_runs=10):
    """Benchmark ONNX inference."""
    print("\n" + "="*80)
    print("BENCHMARKING ONNX MODEL")
    print("="*80)
    
    if session is None:
        print("\n✗ ONNX Runtime not available")
        return None
    
    input_tensor = video_tensor.unsqueeze(0).numpy()
    input_name = session.get_inputs()[0].name
    
    # Warmup
    print("\nWarming up...")
    for _ in range(3):
        _ = session.run(None, {input_name: input_tensor})
    
    # Benchmark
    print(f"Running {num_runs} inference iterations...")
    times = []
    
    for i in range(num_runs):
        start = time.time()
        output = session.run(None, {input_name: input_tensor})[0]
        probabilities = np.exp(output[0]) / np.sum(np.exp(output[0]))
        prediction = np.argmax(output[0])
        end = time.time()
        times.append(end - start)
        
        if i == 0:
            # Store first prediction for comparison
            first_pred = prediction
            first_probs = probabilities
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    
    print(f"\n✓ ONNX Results:")
    print(f"   Average time: {avg_time*1000:.2f}ms")
    print(f"   Std dev: {std_time*1000:.2f}ms")
    print(f"   Min time: {min_time*1000:.2f}ms")
    print(f"   Max time: {max_time*1000:.2f}ms")
    print(f"   Prediction: {'FAKE' if first_pred == 0 else 'REAL'}")
    print(f"   Confidence: {first_probs[first_pred]:.2%}")
    
    return {
        'avg_time': avg_time,
        'std_time': std_time,
        'min_time': min_time,
        'max_time': max_time,
        'prediction': first_pred,
        'probabilities': first_probs
    }


def compare_results(pytorch_results, onnx_results):
    """Compare PyTorch and ONNX results."""
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    
    if onnx_results is None:
        print("\n⚠️  Cannot compare - ONNX Runtime not available")
        return
    
    # Speed comparison
    speedup = pytorch_results['avg_time'] / onnx_results['avg_time']
    time_saved = (pytorch_results['avg_time'] - onnx_results['avg_time']) * 1000
    
    print(f"\n⚡ Speed:")
    print(f"   PyTorch: {pytorch_results['avg_time']*1000:.2f}ms")
    print(f"   ONNX: {onnx_results['avg_time']*1000:.2f}ms")
    print(f"   Speedup: {speedup:.2f}x faster")
    print(f"   Time saved: {time_saved:.2f}ms per inference")
    
    # Accuracy comparison
    pred_match = pytorch_results['prediction'] == onnx_results['prediction']
    prob_diff = np.abs(pytorch_results['probabilities'] - onnx_results['probabilities'])
    max_prob_diff = np.max(prob_diff)
    
    print(f"\n🎯 Accuracy:")
    print(f"   Predictions match: {'✓ Yes' if pred_match else '✗ No'}")
    print(f"   Max probability difference: {max_prob_diff:.6f}")
    
    if pred_match and max_prob_diff < 1e-4:
        print(f"   ✓ ONNX model is accurate and {speedup:.2f}x faster!")
    elif pred_match:
        print(f"   ✓ Predictions match, minor probability differences")
    else:
        print(f"   ⚠️  Different predictions - validation needed")
    
    # Real-world impact
    print(f"\n📊 Real-World Impact:")
    print(f"   For 100 videos:")
    print(f"      PyTorch: {pytorch_results['avg_time']*100:.1f}s ({pytorch_results['avg_time']*100/60:.1f} minutes)")
    print(f"      ONNX: {onnx_results['avg_time']*100:.1f}s ({onnx_results['avg_time']*100/60:.1f} minutes)")
    print(f"      Time saved: {time_saved*100/1000:.1f}s ({time_saved*100/60000:.1f} minutes)")


def main():
    """Main benchmark function."""
    print("="*80)
    print("PYTORCH vs ONNX INFERENCE BENCHMARK")
    print("="*80)
    
    # Paths
    pytorch_model_path = "models/best_deepfake_model_reproducible.pth"
    onnx_model_path = "models/deepfake_model.onnx"
    test_video = "test_videos/Celeb_fake_face_only/id33_id34_0001.mp4"
    
    # Check files exist
    import os
    if not os.path.exists(pytorch_model_path):
        print(f"\n✗ PyTorch model not found: {pytorch_model_path}")
        return
    
    if not os.path.exists(onnx_model_path):
        print(f"\n✗ ONNX model not found: {onnx_model_path}")
        print("   Run complete_system.py and export to ONNX first")
        return
    
    if not os.path.exists(test_video):
        print(f"\n✗ Test video not found: {test_video}")
        return
    
    # Ask user for frame count
    print("\nFrame extraction options:")
    print("  1. Fast mode (10 frames)")
    print("  2. Accurate mode (60 frames)")
    
    choice = input("\nSelect mode (1 or 2, default=2): ").strip()
    max_frames = 10 if choice == "1" else 60
    
    # Load test video
    print(f"\nLoading test video with {max_frames} frames...")
    extractor = VideoFrameExtractor(target_fps=10, max_frames=max_frames)
    transformer = FrameTransformer(image_size=224)
    
    frames = extractor.extract_frames(test_video)
    video_tensor = transformer.transform_frames(frames)
    print(f"✓ Loaded video: {len(frames)} frames, shape: {video_tensor.shape}")
    
    # Load models
    print("\nLoading models...")
    pytorch_model = load_pytorch_model(pytorch_model_path)
    print("✓ PyTorch model loaded")
    
    onnx_session = load_onnx_model(onnx_model_path)
    if onnx_session:
        print("✓ ONNX model loaded")
    else:
        print("⚠️  ONNX model not loaded (onnxruntime not installed)")
    
    # Benchmark
    num_runs = 20
    print(f"\nBenchmarking with {num_runs} runs each...")
    
    pytorch_results = benchmark_pytorch(pytorch_model, video_tensor, num_runs)
    onnx_results = benchmark_onnx(onnx_session, video_tensor, num_runs) if onnx_session else None
    
    # Compare
    compare_results(pytorch_results, onnx_results)
    
    print("\n🎉 Benchmark complete!")


if __name__ == "__main__":
    main()
