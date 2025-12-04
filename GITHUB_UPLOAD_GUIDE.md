# GitHub Upload Instructions for CS516-HW3

## 📋 Pre-Upload Checklist

Before uploading to GitHub, ensure:

✅ Virtual environment (`.venv/`) will be excluded (already in `.gitignore`)  
✅ Large index file (`index_news.pkl`) will be excluded (already in `.gitignore`)  
✅ Dataset CSV will be excluded (users download separately from Kaggle)  
✅ Results folder will be excluded (auto-generated)  
✅ All code is clean and well-commented  

---

## 🚀 Step-by-Step GitHub Upload

### Step 1: Create GitHub Repository

1. **Go to GitHub:**
   - Visit: https://github.com/ShahzaibCheema57
   - Click the `+` icon (top-right) → "New repository"

2. **Repository Settings:**
   - **Name:** `CS516-HW3-IR-System`
   - **Description:** `Local Information Retrieval System for CS516 Homework 3 - Implements Boolean, TF-IDF, BM25, and Language Model retrieval on Kaggle News Articles dataset`
   - **Visibility:** ✅ Public (so instructors can access)
   - **DO NOT** initialize with README (we already have one)
   - Click "Create repository"

### Step 2: Initialize Git Locally

Open PowerShell in project directory and run:

```powershell
# Navigate to project directory
cd "E:\Information Retrival\Assignment-3"

# Initialize git repository
git init

# Add all files (respects .gitignore)
git add .

# Create first commit
git commit -m "Initial commit: CS516-HW3 IR System with 4 retrieval models"

# Rename branch to main
git branch -M main

# Add remote repository (replace with your actual repo URL)
git remote add origin https://github.com/ShahzaibCheema57/CS516-HW3-IR-System.git

# Push to GitHub
git push -u origin main
```

### Step 3: Verify Upload

1. Visit: https://github.com/ShahzaibCheema57/CS516-HW3-IR-System
2. Check that you see:
   - ✅ `README.md` displaying properly
   - ✅ `src/` folder with all Python files
   - ✅ `data/news_articles/` folder (but NOT the CSV file)
   - ✅ `tests/` folder with test files
   - ✅ `requirements.txt`
   - ✅ `TECHNICAL_REPORT.md`
   - ✅ `.gitignore` file
   - ❌ NO `.venv/` folder
   - ❌ NO `index_news.pkl` file
   - ❌ NO `results/` folder

---

## 🔧 Troubleshooting

### Problem: Authentication Error

**Solution 1: Use Personal Access Token (Recommended)**

1. Go to: https://github.com/settings/tokens
2. Click "Generate new token" → "Generate new token (classic)"
3. Give it a name: "CS516-HW3-Upload"
4. Select scopes: ✅ `repo` (full control)
5. Click "Generate token"
6. **Copy the token** (you won't see it again!)
7. When git asks for password, paste the token instead

**Solution 2: Use GitHub Desktop**

1. Download: https://desktop.github.com/
2. Install and sign in
3. Add repository: File → Add Local Repository
4. Select: `E:\Information Retrival\Assignment-3`
5. Click "Publish repository"

---

## 📦 What Gets Uploaded vs. Excluded

### ✅ UPLOADED (Included in Git):
```
✓ src/               (All Python source code)
✓ tests/             (Unit tests)
✓ data/news_articles/PLACE_DATASET_HERE.txt
✓ main.py
✓ run_ir_system.py
✓ requirements.txt
✓ README.md
✓ TECHNICAL_REPORT.md
✓ FILE_EXPLANATION.md
✓ .gitignore
```

### ❌ EXCLUDED (Not uploaded):
```
✗ .venv/             (Virtual environment - 500+ MB)
✗ index_news.pkl     (Generated index - 1,155 MB)
✗ results/           (Auto-generated results)
✗ data/news_articles/Articles.csv (Dataset - users download from Kaggle)
✗ __pycache__/       (Python cache files)
```

**Why exclude these?**
- Too large for GitHub (>100 MB files cause issues)
- Users can regenerate by running the system
- Dataset should be downloaded from official Kaggle source

---

## 📝 Repository Description

Add this to your GitHub repository description:

```
🔍 Local Information Retrieval System for CS516-HW3

Features:
• 4 Retrieval Models: Boolean, TF-IDF, BM25, Language Model
• Dataset: 2,692 Kaggle News Articles
• Advanced text preprocessing with lemmatization
• Comprehensive evaluation metrics (Precision, Recall, F1, MAP, NDCG)
• 100% local deployment (no cloud services)

Tech Stack: Python, NLTK, NumPy, pandas, SciPy
```

---

## 🏷️ Add Topics/Tags

In your GitHub repo, click "⚙️ Settings" → Scroll to "Topics":

Add these tags:
- `information-retrieval`
- `ir-system`
- `bm25`
- `tf-idf`
- `nlp`
- `text-processing`
- `search-engine`
- `kaggle-dataset`
- `cs516`
- `academic-project`

---

## ✅ Final Verification Checklist

After uploading, verify:

1. ☐ README.md displays correctly on GitHub homepage
2. ☐ All source code files are visible in `src/`
3. ☐ Tests are present in `tests/`
4. ☐ `.gitignore` is working (no `.venv/`, no `.pkl` files)
5. ☐ Repository is PUBLIC (instructors can access)
6. ☐ Clone the repo in a new location and test:
   ```bash
   git clone https://github.com/ShahzaibCheema57/CS516-HW3-IR-System.git
   cd CS516-HW3-IR-System
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   # Download dataset, then:
   python main.py
   ```

---

## 🎓 Submission Notes for Instructor

When submitting the assignment, include:

1. **GitHub Repository Link:**
   ```
   https://github.com/ShahzaibCheema57/CS516-HW3-IR-System
   ```

2. **Reproducibility Statement:**
   ```
   The complete source code is available on GitHub with reproducible 
   instructions in README.md. The system can be run locally by:
   1. Cloning the repository
   2. Installing dependencies (requirements.txt)
   3. Downloading the Kaggle dataset
   4. Running: python main.py
   
   All results are reproducible on any machine with Python 3.8+.
   ```

---

## 🆘 Need Help?

If you encounter issues:

1. **Git not installed?**
   - Download: https://git-scm.com/downloads
   - After installing, restart PowerShell

2. **Repository already exists?**
   ```powershell
   git remote set-url origin https://github.com/ShahzaibCheema57/CS516-HW3-IR-System.git
   git push -u origin main --force
   ```

3. **File too large error?**
   - Make sure `.gitignore` is working
   - Run: `git rm --cached index_news.pkl`
   - Commit and push again

---

**Good luck with your submission! 🚀**
