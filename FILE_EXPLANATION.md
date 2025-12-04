# CS516-HW3: Essential Files Explanation

## What Each File/Folder Does:

### **REQUIRED FILES (For Assignment Submission):**

1. **main.py** ✅ REQUIRED
   - Main script that runs the IR system
   - Loads news articles, builds index, tests retrieval models
   - This is what you run: `python main.py`

2. **README.md** ✅ REQUIRED
   - Documentation explaining how to use the system
   - Installation instructions
   - Assignment requirement: Must include README

3. **TECHNICAL_REPORT.md** ✅ REQUIRED
   - Your technical report (will convert to PDF)
   - Contains all evaluation results
   - Assignment requirement: Must submit report PDF

4. **requirements.txt** ✅ REQUIRED
   - Lists all Python packages needed
   - For installation: `pip install -r requirements.txt`

---

### **CORE FOLDERS:**

5. **src/** ✅ REQUIRED - Core IR System Code
   ```
   src/
   ├── __init__.py             (Package marker)
   ├── data_loader.py          (Loads Kaggle CSV)
   ├── preprocessing.py        (Text cleaning, tokenization, lemmatization)
   ├── indexer.py              (Inverted index builder)
   ├── retrieval_models.py     (Boolean, TF-IDF, BM25, Language Model)
   ├── query_processor.py      (Query enhancement)
   ├── evaluator.py            (Precision, Recall, F1-Score)
   └── search_engine.py        (Main orchestrator)
   ```
   **Why needed**: This IS your IR system!

6. **data/** ✅ REQUIRED
   ```
   data/
   └── news_articles/
       └── articles.csv        (Your 2,692 news articles)
   ```
   **Why needed**: Your dataset (assignment requirement)

7. **tests/** ✅ REQUIRED
   ```
   tests/
   ├── test_preprocessing.py   (Unit tests)
   ├── test_indexer.py
   └── test_retrieval.py
   ```
   **Why needed**: Shows code quality, good practice

8. **results/** ✅ AUTO-GENERATED
   ```
   results/
   └── summary.json            (Performance metrics)
   ```
   **Why needed**: Created when you run main.py

---

### **GENERATED FILES:**

9. **index_news.pkl** ✅ AUTO-GENERATED
   - Saved inverted index (1.15 GB)
   - Created when you run main.py
   - Can reload quickly without re-indexing

10. **.venv/** ⚠️ OPTIONAL (Virtual Environment)
    - Python packages installed here
    - Don't need to submit this
    - Will be excluded from ZIP

---

## Retrieval Strategies Used:

### **Assignment Says:**
> "You may use any retrieval strategy (or combination of strategies)"

### **What We Implemented:**

1. **Boolean Retrieval** (`src/retrieval_models.py` - BooleanRetrieval class)
   - Handles: AND, OR, NOT operators
   - Example: "karachi AND oil"
   - Speed: 5.57 ms

2. **Vector Space Model / TF-IDF** (`src/retrieval_models.py` - VectorSpaceModel class)
   - TF-IDF weighting
   - Cosine similarity for ranking
   - Speed: 220.93 ms

3. **BM25** (`src/retrieval_models.py` - BM25 class) ⭐ BEST
   - Probabilistic ranking
   - Parameters: k1=1.5, b=0.75
   - Speed: 4.89 ms (FASTEST and BEST results)

4. **Language Model** (`src/retrieval_models.py` - LanguageModel class)
   - Query likelihood approach
   - Jelinek-Mercer smoothing
   - Speed: 4,261 ms (slow, needs optimization)

**Result: BM25 is the winner** (mentioned in technical report)

---

## What Was Removed (NOT Needed):

❌ `web/` folder - Web interface (Flask app) - NOT REQUIRED
❌ `notebooks/` folder - Jupyter notebook demos - NOT REQUIRED  
❌ `QUICKSTART_CS516.md` - Extra guide - README.md is enough
❌ `SYSTEM_OVERVIEW.md` - Extra documentation - NOT REQUIRED
❌ `test_search.py` - Demo script - main.py is enough

---

## Minimal File Structure (What You Have Now):

```
Assignment-3/
├── main.py                    ← Run this!
├── README.md                  ← Installation & usage guide
├── TECHNICAL_REPORT.md        ← Your report (export to PDF)
├── requirements.txt           ← Dependencies
├── index_news.pkl             ← Generated index
│
├── src/                       ← Your IR system code
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── indexer.py
│   ├── retrieval_models.py   ← 4 retrieval strategies here!
│   ├── query_processor.py
│   ├── evaluator.py
│   └── search_engine.py
│
├── data/
│   └── news_articles/
│       └── articles.csv       ← Kaggle dataset
│
├── tests/                     ← Unit tests
│   ├── test_preprocessing.py
│   ├── test_indexer.py
│   └── test_retrieval.py
│
└── results/                   ← Auto-generated results
    └── summary.json
```

**This is MINIMAL and SUFFICIENT for the assignment!** ✅

---

## To Submit:

1. **Source Code (ZIP)**: All files above (exclude .venv)
2. **Technical Report (PDF)**: Export TECHNICAL_REPORT.md to PDF

**That's it!** Simple and clean. 🎯
