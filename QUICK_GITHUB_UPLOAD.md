# Quick GitHub Upload Commands
## For: https://github.com/Anig164

Copy and paste these commands in your terminal to upload your project to GitHub.

---

## 🚀 Quick Upload (5 Minutes)

### Step 1: Create Repository on GitHub

1. Go to: https://github.com/Anig164
2. Click **"New"** button (green button)
3. Repository name: `deepfake-detector`
4. Description: `Privacy-Preserving Deepfake Detection with Explainable AI`
5. Make it **Public**
6. **DO NOT** check "Initialize with README"
7. Click **"Create repository"**

### Step 2: Run These Commands

Open terminal in your project folder and run:

```bash
# Navigate to project folder
cd /Users/aviraldimri/Downloads/deep_fake_detect

# Initialize git
git init

# Add all files
git add .

# Create first commit
git commit -m "Initial commit: Privacy-preserving deepfake detection system"

# Add your GitHub repository
git remote add origin https://github.com/Anig164/deepfake-detector.git

# Push to GitHub
git branch -M main
git push -u origin main
```

### Step 3: Enter Credentials

When prompted:
- **Username**: `Anig164`
- **Password**: Use a Personal Access Token (NOT your password)
  - Generate at: https://github.com/settings/tokens
  - Click "Generate new token (classic)"
  - Select scope: `repo`
  - Copy the token and paste as password

---

## 📦 Upload Model File to Google Drive

Your model file is too large for GitHub (130MB). Upload it separately:

1. Go to: https://drive.google.com
2. Click **"New"** → **"File upload"**
3. Select: `models/best_deepfake_model_reproducible.pth`
4. After upload, right-click → **"Get link"**
5. Set to: **"Anyone with the link can view"**
6. Copy the link

---

## 📝 Update README with Model Link

After uploading to Google Drive, add this to your README.md:

```markdown
## 📥 Download Model Weights

The trained model file is too large for GitHub. Download it here:

**Model**: [best_deepfake_model_reproducible.pth (130MB)](YOUR_GOOGLE_DRIVE_LINK)

Place the downloaded file in the `models/` folder:
```
models/
└── best_deepfake_model_reproducible.pth
```

Then commit and push the updated README:

```bash
git add README.md
git commit -m "Add model download link"
git push
```

---

## 🎓 Your Repository Link for Paper

After uploading, use this link in your research paper:

```
https://github.com/Anig164/deepfake-detector
```

### In your paper's "Code Availability" section:

```
The complete source code and documentation are publicly available at:
https://github.com/Anig164/deepfake-detector

The repository includes the complete system implementation, training scripts,
desktop GUI application, and comprehensive documentation. Model weights are
available via the link provided in the repository README.
```

---

## ✅ Verification

After upload, check:

1. Visit: https://github.com/Anig164/deepfake-detector
2. Verify all files are there
3. Check README displays correctly
4. Test model download link works

---

## 🔄 If You Need to Update Later

```bash
# Make changes to your files
# Then:

git add .
git commit -m "Description of changes"
git push
```

---

## 🚨 Troubleshooting

### If you get "repository already exists":

```bash
# Remove old remote
git remote remove origin

# Add correct remote
git remote add origin https://github.com/Anig164/deepfake-detector.git

# Push again
git push -u origin main
```

### If authentication fails:

You MUST use a Personal Access Token, not your password:
1. Go to: https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Give it a name: "Deepfake Project"
4. Select scope: `repo` (check the box)
5. Click "Generate token"
6. **COPY THE TOKEN** (you won't see it again!)
7. Use this token as your password when pushing

---

## 🎉 Done!

Your repository will be live at:
**https://github.com/Anig164/deepfake-detector**

Use this link in your research paper!
