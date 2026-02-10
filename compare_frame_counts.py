"""
Compare inference speed with different frame counts.

Shows the trade-off between speed and accuracy for 10 vs 60 frames.
"""

import sys
import time
import torch
import torch.nn as nn
from torchvision import models
import numpy as np

sys.path.insert(0, 'src')

from preprocessing.video_processor import VideoFrameExtractor, FrameTransformer

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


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
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    return session


def benchmark_inference(model, video_tensor, num_runs=10, model_type="PyTorch"):
    """Benchmark inference speed."""
    input_tensor = video_tensor.unsqueeze(0)
    
    # Warmup
    for _ in range(3):
        with torch.no_grad():
            _ = model(input_tensor)
    
    # Benchmark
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
            first_pred = prediction
            first_probs = probabilities.numpy()
    
    avg_time = np.mean(times)
    
    return {
        'avg_time': avg_time,
        'prediction': first_pred,
        'probabilities': first_probs,
        'model_type': model_type
    }


def benchmark_onnx_inference(session, video_tensor, num_runs=10):
    """Benchmark ONNX inference speed."""
    if session is None:
        return None
    
    input_tensor = video_tensor.unsqueeze(0).numpy()
    input_name = session.get_inputs()[0].name
    
    # Warmup
    for _ in range(3):
        _ = session.run(None, {input_name: input_tensor})
    
    # Benchmark
    times = []
    for i in range(num_runs):
        start = time.time()
        output = session.run(None, {input_name: input_tensor})[0]
        probabilities = np.exp(output[0]) / np.sum(np.exp(output[0]))
        prediction = np.argmax(output[0])
        end = time.time()
        times.append(end - start)
        
        if i == 0:
            first_pred = prediction
            first_probs = probabilities
    
    avg_time = np.mean(times)
    
    return {
        'avg_time': avg_time,
        'prediction': first_pred,
        'probabilities': first_probs,
        'model_type': 'ONNX'
    }


def main():
    """Main comparison function."""
    print("="*80)
    print("FRAME COUNT COMPARISON: 10 vs 60 frames")
    print("="*80)
    
    # Paths
    pytorch_model_path = "models/best_deepfake_model_reproducible.pth"
    onnx_model_path = "models/deepfake_model.onnx"
    test_video = "test_videos/Celeb_fake_face_only/id33_id34_0001.mp4"
    
    # Check files
    import os
    if not os.path.exists(pytorch_model_path):
        print(f"\n✗ PyTorch model not found: {pytorch_model_path}")
        return
    
    if not os.path.exists(test_video):
        print(f"\n✗ Test video not found: {test_video}")
        return
    
    # Load models
    print("\nLoading models...")
    pytorch_model = load_pytorch_model(pytorch_model_path)
    print("✓ PyTorch model loaded")
    
    onnx_session = None
    if os.path.exists(onnx_model_path) and ONNX_AVAILABLE:
        onnx_session = load_onnx_model(onnx_model_path)
        print("✓ ONNX model loaded (10 frames only)")
    
    results = {}
    
    # Test with 10 frames
    print("\n" + "="*80)
    print("TEST 1: 10 FRAMES (Fast Mode)")
    print("="*80)
    
    extractor_10 = VideoFrameExtractor(target_fps=10, max_frames=10)
    transformer = FrameTransformer(image_size=224)
    
    frames_10 = extractor_10.extract_frames(test_video)
    video_tensor_10 = transformer.transform_frames(frames_10)
    print(f"\n✓ Loaded: {len(frames_10)} frames")
    
    print("\nBenchmarking PyTorch (10 frames)...")
    results['pytorch_10'] = benchmark_inference(pytorch_model, video_tensor_10, num_runs=20)
    print(f"   Time: {results['pytorch_10']['avg_time']*1000:.2f}ms")
    print(f"   Prediction: {'FAKE' if results['pytorch_10']['prediction'] == 0 else 'REAL'}")
    print(f"   Confidence: {results['pytorch_10']['probabilities'][results['pytorch_10']['prediction']]:.2%}")
    
    if onnx_session:
        print("\nBenchmarking ONNX (10 frames)...")
        results['onnx_10'] = benchmark_onnx_inference(onnx_session, video_tensor_10, num_runs=20)
        print(f"   Time: {results['onnx_10']['avg_time']*1000:.2f}ms")
        print(f"   Prediction: {'FAKE' if results['onnx_10']['prediction'] == 0 else 'REAL'}")
        print(f"   Confidence: {results['onnx_10']['probabilities'][results['onnx_10']['prediction']]:.2%}")
    
    # Test with 60 frames
    print("\n" + "="*80)
    print("TEST 2: 60 FRAMES (Accurate Mode)")
    print("="*80)
    
    extractor_60 = VideoFrameExtractor(target_fps=10, max_frames=60)
    
    frames_60 = extractor_60.extract_frames(test_video)
    video_tensor_60 = transformer.transform_frames(frames_60)
    print(f"\n✓ Loaded: {len(frames_60)} frames")
    
    print("\nBenchmarking PyTorch (60 frames)...")
    results['pytorch_60'] = benchmark_inference(pytorch_model, video_tensor_60, num_runs=20)
    print(f"   Time: {results['pytorch_60']['avg_time']*1000:.2f}ms")
    print(f"   Prediction: {'FAKE' if results['pytorch_60']['prediction'] == 0 else 'REAL'}")
    print(f"   Confidence: {results['pytorch_60']['probabilities'][results['pytorch_60']['prediction']]:.2%}")
    
    # Comparison
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    print("\n📊 PyTorch Model:")
    print(f"   10 frames: {results['pytorch_10']['avg_time']*1000:.2f}ms")
    print(f"   60 frames: {results['pytorch_60']['avg_time']*1000:.2f}ms")
    print(f"   Slowdown: {results['pytorch_60']['avg_time']/results['pytorch_10']['avg_time']:.2f}x")
    
    if onnx_session:
        print(f"\n📊 ONNX Model (10 frames only):")
        print(f"   10 frames: {results['onnx_10']['avg_time']*1000:.2f}ms")
        speedup = results['pytorch_10']['avg_time'] / results['onnx_10']['avg_time']
        print(f"   Speedup vs PyTorch: {speedup:.2f}x faster")
    
    print("\n🎯 Accuracy Comparison:")
    pred_10 = 'FAKE' if results['pytorch_10']['prediction'] == 0 else 'REAL'
    pred_60 = 'FAKE' if results['pytorch_60']['prediction'] == 0 else 'REAL'
    conf_10 = results['pytorch_10']['probabilities'][results['pytorch_10']['prediction']]
    conf_60 = results['pytorch_60']['probabilities'][results['pytorch_60']['prediction']]
    
    print(f"   10 frames: {pred_10} ({conf_10:.2%})")
    print(f"   60 frames: {pred_60} ({conf_60:.2%})")
    
    if pred_10 == pred_60:
        print(f"   ✓ Same prediction")
    else:
        print(f"   ⚠️  Different predictions!")
    
    print("\n💡 Recommendations:")
    print(f"   • Use 10 frames for: Quick demos, real-time apps, batch processing")
    print(f"   • Use 60 frames for: Maximum accuracy, research results, critical decisions")
    if onnx_session:
        print(f"   • Use ONNX for: Production deployment, faster inference, smaller package")
    
    print("\n🎉 Comparison complete!")


if __name__ == "__main__":
    main()
