# Setup Instructions

## Prerequisites

- Python 3.8 or higher
- Mac M1 (or any system with CPU)
- Downloaded model files from Kaggle

## Installation Steps

### 1. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate  # On Mac/Linux
# OR
venv\Scripts\activate  # On Windows
```

### 2. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

**Note for Mac M1 users**: PyTorch should automatically detect and use Apple Silicon optimizations.

### 3. Verify Installation

```bash
# Check PyTorch installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Check if MPS (Metal Performance Shaders) is available on Mac M1
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

### 4. Verify Model Files

Make sure you have these files in the `models/` directory:

```
models/
├── best_deepfake_model_reproducible.pth
└── best_deepfake_model_reproducible_metadata.json
```

## Testing the Implementation

### Test Grad-CAM Implementation

```bash
python test_gradcam.py
```

Expected output:
```
================================================================================
GRAD-CAM IMPLEMENTATION TEST SUITE
================================================================================

Loading model from models/best_deepfake_model_reproducible.pth...
✓ Model loaded successfully
  Seed: 42
  Timestamp: 2026-02-07T12:28:07.417984
  Best Val Acc: 0.9333

================================================================================
TEST 1: Single Frame Grad-CAM
================================================================================
✓ GradCAMExtractor initialized with target layer: cnn.8
✓ Heatmap generated successfully
  Shape: (7, 7)
  Value range: [0.0000, 1.0000]
  Mean: 0.XXXX
✓ All assertions passed!

... (more tests)

================================================================================
TEST SUMMARY
================================================================================
✓ PASS: Single Frame Grad-CAM
✓ PASS: Temporal Grad-CAM
✓ PASS: Heatmap Overlay
✓ PASS: Temporal Visualizer

Total: 4/4 tests passed

🎉 All tests passed! Grad-CAM implementation is working correctly.
```

## Troubleshooting

### Issue: "No module named 'torch'"

**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: "Model file not found"

**Solution**: Download model from Kaggle
1. Go to your Kaggle notebook
2. Navigate to Output tab
3. Download both `.pth` and `.json` files
4. Place them in `models/` folder

### Issue: "CUDA not available" (expected on Mac)

**Solution**: This is normal! The system will use CPU or MPS (Mac M1).
```python
# Check available device
python -c "import torch; print(torch.device('mps' if torch.backends.mps.is_available() else 'cpu'))"
```

### Issue: PyTorch installation fails on Mac M1

**Solution**: Use conda instead
```bash
# Install conda if not already installed
# Then:
conda install pytorch torchvision -c pytorch
```

## Next Steps

After successful testing:

1. **Continue implementation**: Video preprocessing, ONNX export
2. **Build desktop app**: GUI for local video analysis
3. **Performance optimization**: Target <3s inference on Mac M1

## File Structure

```
.
├── models/                              # Downloaded from Kaggle
│   ├── best_deepfake_model_reproducible.pth
│   └── best_deepfake_model_reproducible_metadata.json
├── src/
│   ├── training/                        # Phase 1: Training
│   │   ├── reproducible_dataloader.py
│   │   └── deepfake_trainer.py
│   └── explainability/                  # Phase 2: Explainability
│       ├── __init__.py
│       ├── gradcam.py
│       └── visualizer.py
├── requirements.txt                     # Dependencies
├── test_gradcam.py                      # Test script
├── SETUP_INSTRUCTIONS.md                # This file
└── IMPLEMENTATION_STATUS.md             # Progress tracker
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Test Grad-CAM
python test_gradcam.py

# 3. Check status
cat IMPLEMENTATION_STATUS.md
```

## Support

If you encounter issues:
1. Check Python version: `python --version` (should be 3.8+)
2. Check pip version: `pip --version`
3. Try upgrading pip: `pip install --upgrade pip`
4. Check if virtual environment is activated
5. Review error messages carefully

## Performance Notes

- **CPU inference**: Works on all systems
- **Mac M1 (MPS)**: Faster than CPU, automatic detection
- **CUDA (NVIDIA GPU)**: Not needed for this project (CPU-optimized)

Target performance (after ONNX optimization):
- Inference time: <3 seconds per video
- Memory usage: <4GB during processing
- Idle memory: <100MB
