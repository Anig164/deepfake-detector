# Setup Guide for Your Friend

Hey! Here's everything you need to run the Deepfake Detector on your laptop.

## 📦 What You'll Receive

You'll get a ZIP file or folder with these files:

### **Must Have (Essential):**
1. `deepfake_detector_app.py` - The main app
2. `complete_system.py` - Core system
3. `requirements.txt` - List of dependencies
4. `README.md` - Documentation
5. `src/` folder - Source code (3 subfolders)
6. `models/` folder - Trained model files (~130MB)

### **Nice to Have (Optional):**
7. `test_videos/` folder - Sample videos to test
8. Benchmark scripts - For testing performance

## 🚀 Step-by-Step Setup

### **Step 1: Check Python**

Open Terminal (Mac/Linux) or Command Prompt (Windows) and type:

```bash
python3 --version
```

or on Windows:

```bash
python --version
```

You should see something like `Python 3.8.10` or higher.

**If you don't have Python:**
- Download from: https://www.python.org/downloads/
- Install it (make sure to check "Add Python to PATH" on Windows)

### **Step 2: Extract Files**

1. Extract the ZIP file to a folder (e.g., `deepfake_detector`)
2. Open Terminal/Command Prompt
3. Navigate to that folder:

```bash
cd path/to/deepfake_detector
```

### **Step 3: Install Dependencies**

**On Mac/Linux:**
```bash
pip3 install -r requirements.txt
```

**On Windows:**
```bash
pip install -r requirements.txt
```

**If that doesn't work, install manually:**
```bash
pip install torch torchvision opencv-python pillow numpy onnxruntime
```

This will take 2-5 minutes to download and install.

### **Step 4: Verify Installation**

Check if everything is installed:

```bash
python3 -c "import torch, cv2, PIL; print('✓ All dependencies installed!')"
```

### **Step 5: Run the App!**

**On Mac/Linux:**
```bash
python3 deepfake_detector_app.py
```

**On Windows:**
```bash
python deepfake_detector_app.py
```

You should see a window pop up with the title "🔒 Deepfake Detector"

## 🎮 How to Use

1. **Wait for initialization** - The app will say "✓ Ready" when it's loaded
2. **Choose mode:**
   - ⚡ Fast (10 frames) - Quick testing, ~0.4 seconds
   - 🎯 Accurate (60 frames) - Best accuracy, ~2.5 seconds
3. **Click "📁 Select Video File"**
4. **Choose a video** (MP4, AVI, or MOV)
5. **Wait for analysis** - Progress bar will show
6. **View results:**
   - Prediction: FAKE or REAL
   - Confidence: How sure the model is
   - Heatmaps: Where the model is looking

## 🧪 Test with Sample Videos

If you have the `test_videos` folder:

1. Click "📁 Select Video File"
2. Navigate to `test_videos/Celeb_real_face_only/`
3. Select `id50_0005.mp4` (this is a REAL video)
4. Should predict: REAL with high confidence

Then try:
1. Navigate to `test_videos/Celeb_fake_face_only/`
2. Select `id61_id60_0005.mp4` (this is a FAKE video)
3. Should predict: FAKE with high confidence

## ⚠️ Common Issues

### Issue 1: "Model file not found"
**Solution:** Make sure the `models` folder is in the same directory as the app, and it contains `best_deepfake_model_reproducible.pth`

### Issue 2: "No module named 'torch'"
**Solution:** Install PyTorch:
```bash
pip install torch torchvision
```

### Issue 3: "No module named 'cv2'"
**Solution:** Install OpenCV:
```bash
pip install opencv-python
```

### Issue 4: GUI doesn't appear (Linux only)
**Solution:** Install Tkinter:
```bash
sudo apt install python3-tk
```

### Issue 5: Very slow performance
**Solutions:**
- Use Fast mode (10 frames) instead of Accurate
- Close other applications
- Make sure laptop is plugged in (not on battery)

### Issue 6: "Permission denied" (Mac/Linux)
**Solution:** Make the file executable:
```bash
chmod +x deepfake_detector_app.py
```

## 📊 What to Expect

### **Performance on Different Laptops:**

**High-end (i7, 16GB RAM):**
- Fast mode: ~0.4 seconds
- Accurate mode: ~2.5 seconds

**Mid-range (i5, 8GB RAM):**
- Fast mode: ~0.7 seconds
- Accurate mode: ~4 seconds

**Low-end (i3, 4GB RAM):**
- Fast mode: ~1.5 seconds
- Accurate mode: ~8 seconds

## 🔍 Folder Structure Check

Make sure your folder looks like this:

```
deepfake_detector/
├── deepfake_detector_app.py  ← Main app
├── complete_system.py         ← Core system
├── requirements.txt           ← Dependencies
├── README.md                  ← Documentation
│
├── models/                    ← Model files
│   ├── best_deepfake_model_reproducible.pth  ← MUST HAVE
│   └── best_deepfake_model_reproducible_metadata.json
│
└── src/                       ← Source code
    ├── preprocessing/
    │   ├── __init__.py
    │   └── video_processor.py
    ├── explainability/
    │   ├── __init__.py
    │   ├── gradcam.py
    │   └── visualizer.py
    └── export/
        ├── __init__.py
        └── onnx_exporter.py
```

## 💡 Quick Tips

1. **First time?** Start with Fast mode to test quickly
2. **Important analysis?** Use Accurate mode for best results
3. **Works offline!** No internet needed after setup
4. **Navigate heatmaps** using Previous/Next buttons
5. **Try different videos** to see how the model performs

## 📱 Sharing Results

To share results with the group:
1. Take screenshots of the prediction
2. Save the heatmap visualizations (they're in `output_*` folders)
3. Note the confidence scores

## 🆘 Still Having Issues?

1. **Check Python version:** Must be 3.8 or higher
2. **Check all files are present:** Especially the `models` folder
3. **Try reinstalling dependencies:**
   ```bash
   pip uninstall torch torchvision opencv-python
   pip install torch torchvision opencv-python
   ```
4. **Contact me** with the error message

## ✅ Success Checklist

- [ ] Python 3.8+ installed
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] `models` folder with `.pth` file present
- [ ] `src` folder with all subfolders present
- [ ] App launches without errors
- [ ] Can select and analyze a video
- [ ] Results display correctly

## 🎉 You're All Set!

Once you see the GUI and can analyze a video, you're good to go!

Try analyzing some videos and share your results with the group.

---

**Questions?** Contact me!
