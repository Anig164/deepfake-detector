# Kaggle Setup Guide: Testing Reproducible Training

## Quick Start (5 minutes)

Follow these steps to test the reproducible training infrastructure on Kaggle.

---

## Step 1: Upload Files to Kaggle

### Option A: Upload via Kaggle Notebook Interface

1. Go to Kaggle and create a new notebook
2. Click "Add Data" → "Upload" 
3. Upload these files:
   - `src/training/reproducible_dataloader.py`
   - `src/training/deepfake_trainer.py`
   - `train_reproducible.py`

### Option B: Create Kaggle Notebook Directly

Create a new notebook and copy the code from `train_reproducible.py` into cells.

---

## Step 2: Kaggle Notebook Setup

### Cell 1: Install Dependencies (if needed)
```python
# Usually not needed, but just in case
!pip install torch torchvision opencv-python pandas tqdm
```

### Cell 2: Create Directory Structure
```python
import os

# Create src/training directory
os.makedirs('src/training', exist_ok=True)
```

### Cell 3: Copy reproducible_dataloader.py
```python
%%writefile src/training/reproducible_dataloader.py
# Copy entire content from src/training/reproducible_dataloader.py
```

### Cell 4: Copy deepfake_trainer.py
```python
%%writefile src/training/deepfake_trainer.py
# Copy entire content from src/training/deepfake_trainer.py
```

### Cell 5: Copy and Run Training Script
```python
# Copy entire content from train_reproducible.py
# Then run it
```

---

## Step 3: Configure Kaggle Settings

**IMPORTANT**: Make sure these settings are enabled:

1. **GPU**: Enable GPU (P100 or T4)
   - Click "Settings" → "Accelerator" → Select "GPU P100" or "GPU T4"

2. **Internet**: Enable if you need to download pretrained weights
   - Click "Settings" → "Internet" → Enable

3. **Dataset**: Add your deepfake dataset
   - Click "Add Data" → Search for your dataset
   - Or use the dataset ID from your original notebook

---

## Step 4: Run Training

1. Click "Run All" or run cells sequentially
2. Monitor the output for:
   - ✅ "Reproducible data splits created"
   - ✅ Training progress bars
   - ✅ Validation accuracy in 88-92% range
   - ✅ "Checkpoint saved" message

---

## Step 5: Verify Results

### Check Output

Look for this in the final output:
```
================================================================================
TRAINING COMPLETE
================================================================================

Final Metrics:
  Train Loss: X.XXXX
  Train Acc:  X.XXXX
  Val Loss:   X.XXXX
  Val Acc:    X.XXXX
  Best Val Acc: X.XXXX

✓ Validation accuracy (XX.XX%) is within target range (88-92%)
```

### Download Checkpoint Files

After training completes, download these files:
- `models/best_deepfake_model_reproducible.pth` (model weights)
- `models/best_deepfake_model_reproducible_metadata.json` (metadata)

---

## Step 6: Test Reproducibility (Optional but Recommended)

1. **Run the notebook again** (without changing anything)
2. **Compare the two metadata JSON files**:
   - They should have identical train/val sample counts
   - Final metrics should be very similar (within 0.5%)
   - This proves reproducibility works!

---

## Expected Training Time

- **With P100 GPU**: ~6-8 hours (15 epochs)
- **With T4 GPU**: ~8-10 hours (15 epochs)
- **Early stopping**: May finish earlier if validation accuracy plateaus

---

## Troubleshooting

### Issue: "Module not found: training"

**Solution**: Make sure you created the `src/training/` directory and files correctly.

```python
import os
print(os.listdir('src'))  # Should show 'training'
print(os.listdir('src/training'))  # Should show both .py files
```

### Issue: "CUDA out of memory"

**Solution**: Reduce batch size in the script:
```python
BATCH_SIZE = 1  # Instead of 2
```

### Issue: "Dataset not found"

**Solution**: Update `DATA_ROOT` path to match your Kaggle dataset location:
```python
DATA_ROOT = "/kaggle/input/your-dataset-name"
```

### Issue: Accuracy below 88%

**Possible causes**:
1. Training stopped too early (increase epochs)
2. Learning rate too high/low (try 5e-5 or 2e-4)
3. Data loading issue (check video paths)

**Action**: Report results and we'll debug together.

### Issue: Accuracy above 92%

**This is good!** It means the reproducible infrastructure didn't hurt performance.

---

## What to Report Back

After training completes, please share:

1. **Final validation accuracy**: X.XX%
2. **Training time**: X hours
3. **Any errors or warnings**: (if any)
4. **Metadata JSON content**: (optional, for verification)

Example report:
```
✅ Training completed successfully!
- Final Val Acc: 90.78%
- Training time: 7.5 hours
- No errors
- Checkpoint saved successfully
```

---

## Next Steps After Successful Test

Once you confirm training works and accuracy is 88-92%:

1. I'll continue implementing remaining tasks:
   - Grad-CAM heatmaps
   - ONNX export
   - Desktop application
   - Testing infrastructure

2. You can keep training on Kaggle while I work on other components

3. We'll integrate everything at the end

---

## Quick Checklist

Before running:
- [ ] Files uploaded to Kaggle
- [ ] GPU enabled (P100 or T4)
- [ ] Dataset added and path configured
- [ ] Directory structure created (`src/training/`)

During training:
- [ ] Monitor progress (should show training/validation bars)
- [ ] Check for errors in output
- [ ] Note the final validation accuracy

After training:
- [ ] Download checkpoint files
- [ ] Verify accuracy is 88-92%
- [ ] (Optional) Test reproducibility by running again
- [ ] Report results back to me

---

## Need Help?

If you encounter any issues:
1. Copy the error message
2. Share the last few lines of output
3. Let me know which step failed
4. I'll help debug immediately

---

Good luck! The training should work smoothly since we're using the same architecture and data as your original notebook, just with added reproducibility. 🚀
