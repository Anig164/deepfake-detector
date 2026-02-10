# Minimal Package for Friend (Running + Paper Writing)

## 📦 Essential Files to Send

Your friend needs these files to RUN the system and write the paper:

### **1. CORE CODE FILES (Must Have)**

```
src/
├── explainability/
│   ├── __init__.py
│   ├── gradcam.py
│   └── visualizer.py
├── preprocessing/
│   ├── __init__.py
│   └── video_processor.py
└── export/
    ├── __init__.py
    └── onnx_exporter.py
```

### **2. MAIN SCRIPTS (Must Have)**

- `complete_system.py` - Core detection system
- `deepfake_detector_app.py` - GUI application
- `requirements.txt` - Dependencies

### **3. MODEL FILES (Must Have)**

```
models/
├── best_deepfake_model_reproducible.pth (168MB)
├── best_deepfake_model_reproducible_metadata.json
└── deepfake_model.onnx (optional, can regenerate)
```

### **4. TEST VIDEOS (Must Have - for demo)**

```
test_videos/
├── Celeb_fake_face_only/ (5 videos)
└── Celeb_real_face_only/ (5 videos)
```

### **5. DOCUMENTATION (Must Have)**

- `README.md` - Complete overview
- `FRIEND_SETUP_GUIDE.md` - Setup instructions
- `DEMO_RESULTS.md` - Results for paper

---

## 📋 Complete File List (Copy These)

```
deep_fake_detect/
├── src/
│   ├── explainability/
│   │   ├── __init__.py
│   │   ├── gradcam.py
│   │   └── visualizer.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── video_processor.py
│   └── export/
│       ├── __init__.py
│       └── onnx_exporter.py
├── models/
│   ├── best_deepfake_model_reproducible.pth
│   └── best_deepfake_model_reproducible_metadata.json
├── test_videos/
│   ├── Celeb_fake_face_only/
│   │   ├── id29_id37_0005.mp4
│   │   ├── id33_id34_0001.mp4
│   │   ├── id3_id2_0004.mp4
│   │   ├── id53_id55_0005.mp4
│   │   └── id61_id60_0005.mp4
│   └── Celeb_real_face_only/
│       ├── id0_0009.mp4
│       ├── id17_0000.mp4
│       ├── id43_0003.mp4
│       ├── id50_0000.mp4
│       └── id50_0005.mp4
├── complete_system.py
├── deepfake_detector_app.py
├── requirements.txt
├── README.md
├── FRIEND_SETUP_GUIDE.md
└── DEMO_RESULTS.md
```

---

## ❌ Files NOT Needed (Don't Send)

- `train_reproducible.py` (training code - not needed)
- `src/training/` folder (training code)
- `kaggle_notebook_*.py` (Kaggle-specific)
- `batch_test.py` (testing script)
- `benchmark_pytorch_vs_onnx.py` (benchmarking)
- `compare_*.py` (comparison scripts)
- `test_*.py` (test scripts)
- `demo_gradcam.py` (demo script)
- `cross_dataset_evaluation.py` (evaluation script)
- `.kiro/` folder (development specs)
- `__pycache__/` folders (Python cache)
- `*.zip` files (datasets)
- `output_*` folders (old outputs)
- All the setup/instruction markdown files except the 3 listed above

---

## 📦 How to Package

### **Option 1: Create Clean ZIP (Recommended)**

Run this command in your project folder:

```bash
cd ..
zip -r deepfake_minimal.zip deep_fake_detect \
  -i "deep_fake_detect/src/explainability/*" \
  -i "deep_fake_detect/src/preprocessing/*" \
  -i "deep_fake_detect/src/export/*" \
  -i "deep_fake_detect/models/best_deepfake_model_reproducible.*" \
  -i "deep_fake_detect/test_videos/Celeb_*/*.mp4" \
  -i "deep_fake_detect/complete_system.py" \
  -i "deep_fake_detect/deepfake_detector_app.py" \
  -i "deep_fake_detect/requirements.txt" \
  -i "deep_fake_detect/README.md" \
  -i "deep_fake_detect/FRIEND_SETUP_GUIDE.md" \
  -i "deep_fake_detect/DEMO_RESULTS.md" \
  -x "*__pycache__*" \
  -x "*.pyc" \
  -x "*.DS_Store"
```

### **Option 2: Manual Copy**

1. Create new folder: `deepfake_minimal/`
2. Copy only the files listed above
3. ZIP the folder
4. Send to friend

---

## 📊 Expected Package Size

- **With model (.pth)**: ~170MB
- **Without model**: ~2MB (friend downloads model separately)

If 170MB is too large for email, use:
- Google Drive
- Dropbox
- WeTransfer
- Or send model file separately

---

## ✅ What Your Friend Can Do With This

1. **Run the GUI**: `python3 deepfake_detector_app.py`
2. **Test on videos**: Use the 10 test videos included
3. **See results**: Get predictions + heatmaps
4. **Take screenshots**: For the paper
5. **Write paper**: Using README.md and DEMO_RESULTS.md

---

## 🚀 Quick Setup for Friend

```bash
# 1. Extract ZIP
unzip deepfake_minimal.zip
cd deep_fake_detect

# 2. Install dependencies
pip3 install -r requirements.txt

# 3. Run GUI
python3 deepfake_detector_app.py

# 4. Test with included videos
# Click "Select Video File" and choose from test_videos/
```

---

## 📝 Files Summary

**Total files to send: ~25 files**
- 9 Python source files
- 2 model files
- 10 test videos
- 3 documentation files
- 1 requirements.txt

**Total size: ~170MB** (mostly the .pth model file)

This is the MINIMAL package - everything needed to run and demo, nothing extra!
