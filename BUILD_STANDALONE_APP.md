# Build Standalone Executable App

## 📦 What This Does

Converts your Tkinter GUI app into a **standalone executable** that users can run with just a double-click:

- ✅ No Python installation needed
- ✅ No pip install requirements
- ✅ All libraries bundled inside
- ✅ Model file embedded
- ✅ 100% offline operation
- ✅ Same Tkinter GUI you already have

## 🚀 Quick Start

### Step 1: Install PyInstaller

```bash
pip3 install pyinstaller
```

### Step 2: Build the Executable

```bash
python3 build_executable.py
```

This will take 5-10 minutes and create:
- **macOS**: `dist/DeepfakeDetector` (no extension)
- **Windows**: `dist/DeepfakeDetector.exe`
- **Linux**: `dist/DeepfakeDetector`

### Step 3: Test It

```bash
# macOS/Linux
./dist/DeepfakeDetector

# Windows
dist\DeepfakeDetector.exe
```

### Step 4: Distribute

Just send the single file from `dist/` folder to users!

---

## 📊 Expected File Sizes

- **Executable size**: ~400-600 MB
  - Python interpreter: ~50 MB
  - PyTorch: ~200 MB
  - Model file: ~168 MB
  - Other libraries: ~100 MB

This is normal for bundled Python apps with deep learning models.

---

## 🎯 Two Ways to Run Your App

### Option 1: Python Script (Development)
```bash
python3 deepfake_detector_app.py
```
- Requires Python + dependencies
- Easy to modify code
- Good for development

### Option 2: Standalone Executable (Distribution)
```bash
./DeepfakeDetector
```
- No Python needed
- No dependencies needed
- Just double-click and run
- Good for end users

**Both use the exact same Tkinter GUI!**

---

## 🔧 Advanced: Manual PyInstaller Command

If you want to customize the build:

```bash
pyinstaller deepfake_detector_app.py \
  --name=DeepfakeDetector \
  --onefile \
  --windowed \
  --add-data="models/best_deepfake_model_reproducible.pth:models" \
  --add-data="models/best_deepfake_model_reproducible_metadata.json:models" \
  --add-data="src/explainability:src/explainability" \
  --add-data="src/preprocessing:src/preprocessing" \
  --add-data="src/export:src/export" \
  --hidden-import=torch \
  --hidden-import=torchvision \
  --hidden-import=cv2 \
  --hidden-import=PIL \
  --hidden-import=onnxruntime \
  --hidden-import=efficientnet_pytorch
```

---

## 📝 For Your Research Paper

You can now claim:

**"Production-Ready Deployment"**
> "Our system is distributed as a standalone executable application requiring no technical setup. Users simply download and run a single file - all dependencies, libraries, and the trained model are bundled within the executable, enabling immediate use without Python installation or package management."

**"True Edge Deployment"**
> "The application runs entirely on the user's local device with zero network connectivity required. All processing, including model inference and visualization, occurs client-side, ensuring complete data privacy."

**"Accessibility for Non-Technical Users"**
> "Unlike typical research prototypes requiring command-line expertise, our system provides a graphical user interface packaged as a native application, making deepfake detection accessible to journalists, content moderators, and general users without technical backgrounds."

---

## ⚠️ Important Notes

### File Size
- The executable will be large (~500 MB) because it includes PyTorch
- This is normal for deep learning applications
- Users download once, run forever offline

### Platform-Specific
- Build on macOS → creates macOS app
- Build on Windows → creates Windows .exe
- Build on Linux → creates Linux executable
- Need to build separately for each platform

### First Run
- First launch might be slow (10-20 seconds) as it unpacks
- Subsequent runs are faster
- This is normal for PyInstaller apps

---

## 🐛 Troubleshooting

### "PyInstaller not found"
```bash
pip3 install pyinstaller
```

### "Model file not found"
Make sure `models/best_deepfake_model_reproducible.pth` exists

### "Import errors"
Add missing imports to `--hidden-import` in build script

### "Executable too large"
This is normal. Deep learning models + PyTorch = large files.

### "Antivirus blocks executable"
Some antivirus software flags PyInstaller apps as suspicious. This is a false positive. Users may need to whitelist the app.

---

## ✅ Benefits for Your Project

1. **Easy Distribution**: Send one file instead of code + instructions
2. **Professional**: Looks like a real application, not a script
3. **Privacy**: Everything runs locally, no internet needed
4. **User-Friendly**: Non-technical users can use it
5. **Research Impact**: Shows real-world deployment readiness

---

## 🎉 Summary

Your Tkinter GUI stays exactly the same. PyInstaller just wraps it into a standalone executable that anyone can run without Python!

**Current workflow:**
1. Install Python
2. Install dependencies
3. Download code
4. Run script

**New workflow:**
1. Download executable
2. Double-click
3. Done!

This is a HUGE improvement for real-world deployment! 🚀
