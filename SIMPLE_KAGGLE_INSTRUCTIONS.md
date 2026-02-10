# SIMPLEST KAGGLE INSTRUCTIONS (3 Steps)

## Step 1: Open Kaggle

1. Go to Kaggle.com
2. Click "Code" → "New Notebook"

## Step 2: Setup

1. **Add your dataset**:
   - Click "Add Data" button (right side)
   - Search for "preprocessed-deepfake-data" (or your dataset name)
   - Click "Add"

2. **Enable GPU**:
   - Click "Settings" (right side)
   - Under "Accelerator", select "GPU P100" or "GPU T4"
   - Click "Save"

## Step 3: Run Training

1. **Delete the default cell** in the notebook

2. **Create ONE new cell**

3. **Copy the ENTIRE content** from `kaggle_notebook_complete.py` file

4. **Paste it** into the cell

5. **Click "Run"** (or press Shift+Enter)

6. **Wait** 6-8 hours for training to complete

---

## That's It!

The script will:
- ✅ Create all necessary files
- ✅ Load your dataset
- ✅ Train the model with reproducible seeds
- ✅ Save the checkpoint
- ✅ Show you the final accuracy

---

## What to Look For

At the end, you should see:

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

Checkpoint saved to models/best_deepfake_model_reproducible.pth
Metadata saved to models/best_deepfake_model_reproducible_metadata.json

================================================================================
All done! Model saved with reproducible metadata.
================================================================================
```

---

## After Training Completes

**Report back with**:
- Final validation accuracy: ____%
- Any errors: Yes/No

**Then I'll continue** with the remaining 47 tasks!

---

## Questions?

**Q: Do I need to upload the dataset files?**
**A:** NO! Just add your existing Kaggle dataset using "Add Data" button.

**Q: Which file do I run?**
**A:** Copy the content from `kaggle_notebook_complete.py` into ONE cell and run it.

**Q: How long will it take?**
**A:** 6-8 hours on P100 GPU, 8-10 hours on T4 GPU.

**Q: Can I close my browser?**
**A:** YES! Training continues in the background. Check back later.

---

## Quick Checklist

- [ ] Opened Kaggle notebook
- [ ] Added dataset (preprocessed-deepfake-data)
- [ ] Enabled GPU (P100 or T4)
- [ ] Copied content from `kaggle_notebook_complete.py`
- [ ] Pasted into ONE cell
- [ ] Clicked "Run"
- [ ] Waiting for results...

---

**That's all you need to do! 🚀**
