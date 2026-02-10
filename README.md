# Privacy-Preserving Deepfake Detector

A desktop application for detecting deepfakes with explainable AI (Grad-CAM heatmaps). All processing happens locally on your device - no cloud upload required.

## 🎯 Features

- ✅ **93.33% Accuracy** on validation set
- ✅ **Privacy-Preserving** - All processing happens locally
- ✅ **Explainable AI** - Grad-CAM heatmaps show where the model is looking
- ✅ **Fast Inference** - 5.4x speedup with ONNX optimization
- ✅ **Cross-Platform** - Works on Windows, macOS, Linux
- ✅ **Two Modes** - Fast (10 frames, ~0.4s) or Accurate (60 frames, ~2.5s)

## 📦 What's Included

- Desktop GUI application
- Trained model (93.33% accuracy)
- Complete source code
- Test videos (5 FAKE + 5 REAL)
- Benchmarking scripts

## 🚀 Quick Setup

### Step 1: Install Python

Make sure you have **Python 3.8 or higher** installed:
```bash
python3 --version
```

If not installed, download from: https://www.python.org/downloads/

### Step 2: Install Dependencies

```bash
pip install torch torchvision opencv-python pillow numpy onnxruntime
```

**For Windows users:**
```bash
pip install torch torchvision opencv-python pillow numpy onnxruntime
```

**For Mac users:**
```bash
pip3 install torch torchvision opencv-python pillow numpy onnxruntime
```

**For Linux users:**
```bash
sudo apt install python3-tk  # Install Tkinter
pip3 install torch torchvision opencv-python pillow numpy onnxruntime
```

### Step 3: Run the Application

```bash
python3 deepfake_detector_app.py
```

**On Windows:**
```bash
python deepfake_detector_app.py
```

## 📁 Files to Send to Your Friend

### **Essential Files (MUST SEND):**

1. **Application:**
   - `deepfake_detector_app.py` - Main GUI application
   - `complete_system.py` - Core detection system
   - `requirements.txt` - Python dependencies

2. **Source Code (`src/` folder):**
   - `src/preprocessing/video_processor.py`
   - `src/preprocessing/__init__.py`
   - `src/explainability/gradcam.py`
   - `src/explainability/visualizer.py`
   - `src/explainability/__init__.py`
   - `src/export/onnx_exporter.py`
   - `src/export/__init__.py`

3. **Model Files (`models/` folder):**
   - `models/best_deepfake_model_reproducible.pth` (⚠️ ~130MB)
   - `models/best_deepfake_model_reproducible_metadata.json`
   - `models/deepfake_model.onnx` (optional, for faster inference)

4. **Documentation:**
   - `README.md` (this file)
   - `SETUP_INSTRUCTIONS.md` (detailed setup guide)

### **Optional Files (Nice to Have):**

5. **Test Videos (`test_videos/` folder):**
   - 5 FAKE videos in `test_videos/Celeb_fake_face_only/`
   - 5 REAL videos in `test_videos/Celeb_real_face_only/`

6. **Benchmarking Scripts:**
   - `benchmark_pytorch_vs_onnx.py` - Compare PyTorch vs ONNX speed
   - `compare_frame_counts.py` - Compare 10 vs 60 frames
   - `batch_test.py` - Test accuracy on multiple videos

## 📂 Folder Structure

```
deepfake_detector/
├── deepfake_detector_app.py          # Main GUI application
├── complete_system.py                 # Core detection system
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
├── SETUP_INSTRUCTIONS.md              # Detailed setup
│
├── models/                            # Trained models
│   ├── best_deepfake_model_reproducible.pth
│   ├── best_deepfake_model_reproducible_metadata.json
│   └── deepfake_model.onnx (optional)
│
├── src/                               # Source code
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── video_processor.py
│   ├── explainability/
│   │   ├── __init__.py
│   │   ├── gradcam.py
│   │   └── visualizer.py
│   └── export/
│       ├── __init__.py
│       └── onnx_exporter.py
│
└── test_videos/                       # Sample videos (optional)
    ├── Celeb_fake_face_only/
    └── Celeb_real_face_only/
```

## 🎮 How to Use

1. **Launch the app:**
   ```bash
   python3 deepfake_detector_app.py
   ```

2. **Select frame mode:**
   - ⚡ **Fast** (10 frames, ~0.4s) - Quick testing
   - 🎯 **Accurate** (60 frames, ~2.5s) - Maximum accuracy

3. **Upload a video:**
   - Click "📁 Select Video File"
   - Choose a video (MP4, AVI, MOV)

4. **View results:**
   - See prediction (FAKE or REAL)
   - View confidence score
   - Navigate through Grad-CAM heatmaps

## 🧪 Testing

### Test with Sample Videos:

```bash
# Test with a REAL video
python3 complete_system.py test_videos/Celeb_real_face_only/id50_0005.mp4

# Test with a FAKE video
python3 complete_system.py test_videos/Celeb_fake_face_only/id61_id60_0005.mp4
```

### Run Batch Tests:

```bash
python3 batch_test.py
```

### Benchmark Performance:

```bash
python3 benchmark_pytorch_vs_onnx.py
```

## 📊 Performance

- **Accuracy**: 93.33% (validation), 90% (test)
- **Speed (PyTorch)**: ~2.5s per video (60 frames)
- **Speed (ONNX)**: ~0.4s per video (10 frames)
- **Speedup**: 5.4x with ONNX optimization
- **Model Size**: ~130MB (PyTorch), ~130MB (ONNX)
- **Memory Usage**: <4GB during processing

## 🔧 Troubleshooting

### "Model file not found"
Make sure `models/best_deepfake_model_reproducible.pth` exists in the models folder.

### "No module named 'torch'"
Install PyTorch:
```bash
pip install torch torchvision
```

### "No module named 'cv2'"
Install OpenCV:
```bash
pip install opencv-python
```

### GUI doesn't appear
Make sure Tkinter is installed:
- **Mac/Windows**: Included with Python
- **Linux**: `sudo apt install python3-tk`

### Slow performance
- Use Fast mode (10 frames) instead of Accurate mode
- Close other applications
- Ensure you're not running on battery power (laptops)

## 💡 Tips

- **First time users**: Start with Fast mode (10 frames) to test quickly
- **Important videos**: Use Accurate mode (60 frames) for best results
- **Batch processing**: Use `batch_test.py` to test multiple videos
- **Offline use**: Works completely offline - no internet required!

## 📝 System Requirements

**Minimum:**
- CPU: Intel i3 (6th gen) or equivalent
- RAM: 4GB
- Storage: 500MB
- OS: Windows 7+, macOS 10.13+, Linux (any recent)

**Recommended:**
- CPU: Intel i5 (8th gen) or equivalent
- RAM: 8GB
- Storage: 1GB
- OS: Windows 10+, macOS 11+, Ubuntu 20.04+

## 🤝 For Research Paper

This system demonstrates:
- **Privacy-preserving** edge deployment (no cloud upload)
- **Explainable AI** with Grad-CAM visualizations
- **Optimized inference** with ONNX (5.4x speedup)
- **Reproducible** training and evaluation
- **Practical deployment** on consumer hardware

## 📧 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Ensure all dependencies are installed
3. Verify the model file exists
4. Try running the test scripts first

## 🎓 Citation

If you use this system in your research, please cite:

```
[Your paper citation will go here]
```

## 📄 License

[Add your license here]

---

**Built with ❤️ for privacy-preserving deepfake detection**
