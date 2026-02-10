# GitHub Upload Guide
## For Research Paper Code Sharing

This guide will help you upload your deepfake detection project to GitHub and get a link for your research paper.

---

## 📋 Prerequisites

1. **GitHub Account**: Create one at https://github.com if you don't have one
2. **Git Installed**: Check by running `git --version` in terminal
   - If not installed: Download from https://git-scm.com/downloads

---

## 🚀 Step-by-Step Upload Process

### Step 1: Create GitHub Repository

1. Go to https://github.com
2. Click the **"+"** icon (top right) → **"New repository"**
3. Fill in:
   - **Repository name**: `privacy-preserving-deepfake-detector`
   - **Description**: `Privacy-Preserving Deepfake Detection with Explainable AI for Edge Deployment`
   - **Visibility**: Choose **Public** (so reviewers can access it)
   - **DO NOT** check "Initialize with README" (we already have one)
4. Click **"Create repository"**

### Step 2: Initialize Git in Your Project

Open terminal in your project folder and run:

```bash
# Navigate to your project folder
cd /Users/aviraldimri/Downloads/deep_fake_detect

# Initialize git repository
git init

# Add all files (respects .gitignore)
git add .

# Create first commit
git commit -m "Initial commit: Privacy-preserving deepfake detection system"
```

### Step 3: Connect to GitHub

Replace `YOUR_USERNAME` with your actual GitHub username:

```bash
# Add remote repository
git remote add origin https://github.com/YOUR_USERNAME/privacy-preserving-deepfake-detector.git

# Verify remote was added
git remote -v
```

### Step 4: Push to GitHub

```bash
# Push code to GitHub
git branch -M main
git push -u origin main
```

**If prompted for credentials:**
- Username: Your GitHub username
- Password: Use a **Personal Access Token** (not your password)
  - Generate token at: https://github.com/settings/tokens
  - Select scopes: `repo` (full control)
  - Copy the token and paste it as password

---

## 📦 What Gets Uploaded

### ✅ Files that WILL be uploaded:

- All Python source code (`.py` files)
- Documentation (`README.md`, guides)
- Model metadata (`models/*.json`)
- Requirements file (`requirements.txt`)
- Source code in `src/` folder

### ❌ Files that WON'T be uploaded (too large):

- Model weights (`*.pth`, `*.onnx`) - 130MB+
- Dataset files (`*.zip`) - GBs of data
- Test videos (`*.mp4`, `*.avi`)
- Build artifacts (`dist/`, `__pycache__/`)

**Why?** GitHub has a 100MB file size limit. Large files should be hosted elsewhere.

---

## 🔗 Hosting Large Model Files

Since your model file is ~130MB, you need to host it separately:

### Option 1: Google Drive (Recommended)

1. Upload `models/best_deepfake_model_reproducible.pth` to Google Drive
2. Right-click → **"Get link"** → Set to **"Anyone with the link"**
3. Copy the link
4. Add to README.md:

```markdown
## Model Weights

Download the trained model (130MB):
- [Google Drive Link](YOUR_GOOGLE_DRIVE_LINK)
- Place in `models/` folder
```

### Option 2: Hugging Face Hub (Professional)

1. Create account at https://huggingface.co
2. Create a new model repository
3. Upload your `.pth` file
4. Link in README

### Option 3: Kaggle Dataset

1. Upload model to Kaggle as a dataset
2. Make it public
3. Link in README

---

## 📝 Update README for GitHub

Add this section to your README.md:

```markdown
## 📥 Installation

### 1. Clone Repository

\`\`\`bash
git clone https://github.com/YOUR_USERNAME/privacy-preserving-deepfake-detector.git
cd privacy-preserving-deepfake-detector
\`\`\`

### 2. Install Dependencies

\`\`\`bash
pip install -r requirements.txt
\`\`\`

### 3. Download Model Weights

Download the trained model (130MB) from [Google Drive](YOUR_LINK) and place it in the `models/` folder:

\`\`\`
models/
└── best_deepfake_model_reproducible.pth
\`\`\`

### 4. Run Application

\`\`\`bash
python3 deepfake_detector_app.py
\`\`\`
```

---

## 🎓 For Your Research Paper

### In the "Code Availability" section:

```
The complete source code, trained models, and documentation are publicly 
available at:

GitHub: https://github.com/YOUR_USERNAME/privacy-preserving-deepfake-detector

The repository includes:
- Complete system implementation
- Training scripts and reproducible experiments
- Desktop GUI application
- Model weights and metadata
- Comprehensive documentation

All code is released under the MIT License for reproducibility and 
further research.
```

### In the "Reproducibility" section:

```
To ensure reproducibility, we provide:

1. Complete source code on GitHub
2. Trained model weights (130MB)
3. Training metadata with random seed (seed=42)
4. Detailed setup instructions
5. Requirements file with exact package versions

Researchers can reproduce our results by following the instructions in 
the repository README.
```

---

## 🔒 Add a License

Create a `LICENSE` file for your repository:

```bash
# MIT License (most permissive)
# Copy from: https://opensource.org/licenses/MIT
```

Or use GitHub's license picker when creating the repository.

---

## ✅ Verification Checklist

After uploading, verify:

- [ ] Repository is public
- [ ] README.md displays correctly
- [ ] All source code files are present
- [ ] Model download link works
- [ ] Requirements.txt is included
- [ ] License file is present
- [ ] Repository description is clear

---

## 🚨 Common Issues

### Issue 1: "File too large" error

**Solution**: The file is in `.gitignore`. If you accidentally tried to add it:

```bash
git rm --cached models/*.pth
git commit -m "Remove large model file"
```

### Issue 2: Authentication failed

**Solution**: Use Personal Access Token instead of password:
1. Go to https://github.com/settings/tokens
2. Generate new token
3. Use token as password

### Issue 3: Repository already exists

**Solution**: 

```bash
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/NEW_REPO_NAME.git
git push -u origin main
```

---

## 📧 Final Steps

1. **Test the repository**: Clone it in a different folder and verify it works
2. **Add repository link to paper**: Use the GitHub URL
3. **Create a release** (optional): Tag your code version
   - Go to repository → Releases → Create new release
   - Tag: `v1.0.0`
   - Title: "Initial Release - Research Paper Submission"

---

## 🎉 You're Done!

Your code is now publicly available for:
- Paper reviewers
- Other researchers
- Reproducibility
- Citations

**Repository URL format:**
```
https://github.com/YOUR_USERNAME/privacy-preserving-deepfake-detector
```

Use this link in your research paper!

---

## 📞 Need Help?

If you encounter issues:
1. Check GitHub's documentation: https://docs.github.com
2. Search Stack Overflow
3. Check git status: `git status`
4. Check git log: `git log --oneline`

Good luck with your paper! 🚀
