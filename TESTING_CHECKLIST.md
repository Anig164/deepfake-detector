# Testing Checklist: Reproducible Training on Kaggle

## Pre-Flight Check ✈️

- [ ] I have access to Kaggle
- [ ] I have the deepfake dataset available on Kaggle
- [ ] I have GPU quota available (P100 or T4)
- [ ] I've read the KAGGLE_SETUP_GUIDE.md

---

## Setup Phase (5 minutes)

- [ ] Created new Kaggle notebook
- [ ] Enabled GPU (P100 or T4)
- [ ] Added deepfake dataset to notebook
- [ ] Created `src/training/` directory structure
- [ ] Copied `reproducible_dataloader.py` to `src/training/`
- [ ] Copied `deepfake_trainer.py` to `src/training/`
- [ ] Copied `train_reproducible.py` content to notebook
- [ ] Updated `DATA_ROOT` path if needed

---

## Training Phase (6-8 hours)

- [ ] Started training (clicked "Run All")
- [ ] Confirmed GPU is being used (check Kaggle GPU usage indicator)
- [ ] Saw "Reproducible data splits created" message
- [ ] Training progress bars are showing
- [ ] No errors in output so far

**While training runs, you can**:
- Close the browser (training continues)
- Check back periodically
- Do other work
- Sleep (if running overnight)

---

## Verification Phase (5 minutes)

### After Training Completes

- [ ] Training finished without errors
- [ ] Saw "TRAINING COMPLETE" message
- [ ] Final validation accuracy displayed
- [ ] Checkpoint saved successfully

### Check Results

**Validation Accuracy**: ______%

- [ ] Accuracy is between 88% and 92% ✅
- [ ] OR Accuracy is outside range ⚠️ (report this)

### Download Files

- [ ] Downloaded `best_deepfake_model_reproducible.pth`
- [ ] Downloaded `best_deepfake_model_reproducible_metadata.json`

---

## Reproducibility Test (Optional, 10 minutes)

- [ ] Ran training script again (same settings)
- [ ] Downloaded second metadata JSON file
- [ ] Compared both metadata files
- [ ] Train/val splits are identical ✅
- [ ] Final metrics are similar (within 0.5%) ✅

---

## Report Back

### Success Report Template

```
✅ TRAINING SUCCESSFUL

Results:
- Final Val Acc: ____%
- Training Time: ___ hours
- GPU Used: P100 / T4
- Errors: None

Status: Ready to proceed with next phase!
```

### Issue Report Template

```
⚠️ ISSUE ENCOUNTERED

Problem: [Describe what went wrong]

Error Message:
[Copy error message here]

Last Output:
[Copy last few lines of output]

Status: Need help debugging
```

---

## What Happens Next?

### If Training Succeeded (88-92% accuracy)

I will:
1. ✅ Continue implementing Grad-CAM heatmaps
2. ✅ Implement ONNX export and optimization
3. ✅ Build desktop application
4. ✅ Create testing infrastructure
5. ✅ Complete all remaining 47 tasks

You can:
- Keep the trained model for later use
- Continue with other work
- Check back in ~12-18 hours for complete implementation

### If Training Had Issues

I will:
1. Debug the specific issue
2. Fix the code
3. Provide updated files
4. Guide you through retry

---

## Time Estimates

| Phase | Time Required | Your Involvement |
|-------|---------------|------------------|
| Setup | 5 minutes | Active |
| Training | 6-8 hours | Passive (can leave) |
| Verification | 5 minutes | Active |
| Reproducibility Test | 10 minutes | Active (optional) |
| **Total** | **~7-9 hours** | **~20 minutes active** |

---

## Quick Reference

**Files to upload**:
1. `src/training/reproducible_dataloader.py`
2. `src/training/deepfake_trainer.py`
3. `train_reproducible.py`

**Settings to enable**:
- GPU: P100 or T4
- Internet: On (for pretrained weights)

**Expected output**:
- Validation accuracy: 88-92%
- Checkpoint saved: Yes
- Errors: None

---

## Current Status

**Date**: ___________
**Time Started**: ___________
**Status**: [ ] Not Started / [ ] In Progress / [ ] Complete / [ ] Issues

**Notes**:
_______________________________________________________________________
_______________________________________________________________________
_______________________________________________________________________

---

## Ready to Start?

When you're ready:
1. ✅ Check all boxes in "Pre-Flight Check"
2. ✅ Follow KAGGLE_SETUP_GUIDE.md
3. ✅ Start training
4. ✅ Report back results

**Good luck! 🚀**
