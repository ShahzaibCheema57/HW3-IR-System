# CS516-HW3: Local Information Retrieval System

**Student:** Muhammad Shahzaib Hafeez  
**Roll Number:** BSCS22104  
**Assignment:** CS516-HW3 - Local Information Retrieval System  
**Date:** December 4, 2025

## 🎯 Overview
A comprehensive local Information Retrieval system for searching news articles. Built for CS516 Homework 3 using the Kaggle News Articles dataset. This system implements multiple retrieval models (Boolean, TF-IDF, BM25, Language Model) with advanced text processing and comprehensive evaluation metrics.

**Dataset:** [Kaggle News Articles](https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles) (2,692 articles)  
**Deployment:** 100% Local (no cloud databases or external APIs)

## ✨ Features

### Core IR Components
- **Multiple Retrieval Models:**
  - Boolean Retrieval (AND, OR, NOT operations)
  - Vector Space Model (TF-IDF with cosine similarity)
  - BM25 (Best Match 25 - state-of-the-art probabilistic model)
  - Language Model with Jelinek-Mercer smoothing

### Advanced Text Processing
- Tokenization with Unicode normalization
- Stopword removal (customizable lists)
- Porter Stemmer and WordNet Lemmatization
- N-gram generation (bigrams, trigrams)
- Special handling for URLs, emails, and numbers

### Query Enhancement
- Spell correction using edit distance
- Query expansion with pseudo-relevance feedback
- Phrase query support
- Wildcard queries

### Evaluation Metrics
- Precision, Recall, F1-Score
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)
- Mean Reciprocal Rank (MRR)
- Precision@K and Recall@K

### Additional Features
- Inverted index with positional information
- Document snippets with query highlighting
- Ranking aggregation (score fusion)
- Web-based user interface
- Export results to JSON/CSV

## 📁 Project Structure
```
CS516-HW3-IR-System/
├── src/                      # Core IR System Code
│   ├── __init__.py
│   ├── data_loader.py        # Kaggle CSV loader with encoding detection
│   ├── preprocessing.py      # Text cleaning, tokenization, lemmatization
│   ├── indexer.py            # Inverted index construction
│   ├── retrieval_models.py   # 4 Models: Boolean, TF-IDF, BM25, Language Model
│   ├── query_processor.py    # Query enhancement
│   ├── evaluator.py          # Precision, Recall, F1-Score, MAP, NDCG
│   └── search_engine.py      # Main orchestrator
│
├── data/
│   └── news_articles/        # Place Kaggle dataset here
│       ├── Articles.csv      # Download from Kaggle (NOT included in repo)
│       └── PLACE_DATASET_HERE.txt
│
├── tests/                    # Unit tests
│   ├── test_preprocessing.py
│   ├── test_indexer.py
│   └── test_retrieval.py
│
├── results/                  # Auto-generated (ignored by git)
│   └── summary.json
│
├── main.py                   # Main script - Run this!
├── run_ir_system.py          # Interactive terminal interface
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── TECHNICAL_REPORT.md       # Technical report
├── FILE_EXPLANATION.md       # Detailed file explanations
└── .gitignore                # Git ignore rules
```

**Note:** `index_news.pkl` (1.15 GB) is auto-generated and NOT included in repository.

## 🚀 Quick Start (Reproducible Pipeline)

### Step 1: Clone Repository
```bash
git clone https://github.com/ShahzaibCheema57/CS516-HW3-IR-System.git
cd CS516-HW3-IR-System
```

### Step 2: Create Virtual Environment
```bash
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

### Step 4: Download Dataset
1. Visit: https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles
2. Download `Articles.csv` (requires free Kaggle account)
3. Place file in: `data/news_articles/Articles.csv`

### Step 5: Run the System
```bash
# Option 1: Run main pipeline (indexing + evaluation)
python main.py

# Option 2: Interactive search interface
python run_ir_system.py
```

**Expected Output:**
- Indexing: ~3 minutes for 2,692 documents
- Creates `index_news.pkl` (1.15 GB)
- Generates `results/summary.json` with performance metrics
- Displays retrieval results and evaluation metrics

---

## 💻 Usage

### Main Script (Batch Processing)
```bash
python main.py
```
**What it does:**
1. Loads 2,692 news articles from Kaggle dataset
2. Builds inverted index (45,098 unique terms)
3. Tests all 4 retrieval models
4. Calculates performance metrics
5. Saves results to `results/summary.json`

### Interactive Search Interface
```bash
python run_ir_system.py
```
**Features:**
1. **Search** - Enter queries and get ranked results
2. **Compare Models** - See results from all 4 models side-by-side
3. **Evaluate** - Calculate Precision/Recall/F1-Score
4. **Statistics** - View system stats (docs, terms, memory)
5. **Exit** - Quit the system

### Python API Usage
```python
from src.search_engine import SearchEngine
from src.data_loader import NewsArticlesLoader

# Load news articles
loader = NewsArticlesLoader(data_dir="data/news_articles")
df = loader.load_from_csv()
documents = loader.prepare_documents(df)

# Initialize and index
engine = SearchEngine()
engine.index_documents(documents=documents)

# Search with different models
results_bm25 = engine.search("karachi oil", model='bm25', top_k=10)
results_tfidf = engine.search("karachi oil", model='vsm', top_k=10)

# Display results
for result in results_bm25:
    print(f"Doc {result['doc_id']}: {result['title']} (Score: {result['score']:.4f})")
```

---

## 📊 Retrieval Models Explained

### 1. Boolean Retrieval
- Classic exact-match model with AND, OR, NOT operators
- Fast query processing (5.57 ms average)
- Best for: Precise queries requiring exact matches
- **Example:** `"karachi AND oil"` returns documents containing both terms

### 2. Vector Space Model (TF-IDF)
- **TF (Term Frequency):** Measures term importance within a document
- **IDF (Inverse Document Frequency):** Measures term rarity across all documents
- **Cosine Similarity:** Ranks documents by angle between query and document vectors
- Average query time: 220.93 ms
- Best for: General-purpose retrieval with balanced results

### 3. BM25 (Best Match 25) ⭐ **BEST MODEL**
- State-of-the-art probabilistic ranking function
- Parameters: k1=1.5 (term saturation), b=0.75 (length normalization)
- **Fastest** query time: 4.89 ms
- **Best** overall performance on our dataset
- Best for: Production systems, highest precision and recall

### 4. Language Model (Jelinek-Mercer Smoothing)
- Statistical approach using query likelihood
- Smoothing parameter: λ=0.7 (balances document and collection models)
- Average query time: 4,261.80 ms (needs optimization)
- Best for: Academic research, handling vocabulary mismatch

---

## 🎯 Performance Results (2,692 News Articles)

### System Specifications
- **Total Documents:** 2,692
- **Unique Terms:** 45,098
- **Index Size:** 1,155.22 MB
- **Indexing Time:** 195.80 seconds (~3.3 minutes)

### Model Performance Comparison

| Model | Avg Query Time | Speed Rank | Use Case |
|-------|---------------|------------|----------|
| **BM25** | 4.89 ms | 🥇 1st | **BEST - Production ready** |
| Boolean | 5.57 ms | 🥈 2nd | Exact-match queries |
| TF-IDF (VSM) | 220.93 ms | 🥉 3rd | General-purpose |
| Language Model | 4,261.80 ms | 4th | Research/academic |

**Winner:** BM25 provides the best balance of speed and accuracy.

---
## ✨ Key Features

### Text Processing
- Tokenization with Unicode normalization
- Stopword removal (NLTK English stopwords)
- WordNet Lemmatization for better term matching
- Special character and number handling

### Indexing
- Inverted index with positional information
- Memory-efficient storage (pickle serialization)
- Fast loading from disk (~2-3 minutes for 1.15 GB)

### Evaluation Metrics
- **Precision:** Fraction of retrieved docs that are relevant
- **Recall:** Fraction of relevant docs that are retrieved
- **F1-Score:** Harmonic mean of Precision and Recall
- **Mean Average Precision (MAP)**
- **Normalized Discounted Cumulative Gain (NDCG)**
- **Mean Reciprocal Rank (MRR)**

---

## 🔬 Testing

Run unit tests to verify system correctness:

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_preprocessing.py
python -m pytest tests/test_indexer.py
python -m pytest tests/test_retrieval.py
```

---

## 📝 Assignment Requirements Checklist

✅ **Source Code:** Complete Python implementation in `src/`  
✅ **README:** This file with reproducible instructions  
✅ **Dataset:** Kaggle News Articles (2,692 documents)  
✅ **Retrieval Models:** Boolean, TF-IDF, BM25, Language Model  
✅ **Evaluation:** Precision, Recall, F1-Score, MAP, NDCG  
✅ **Local Deployment:** No cloud services, runs entirely on local machine  
✅ **Technical Report:** `TECHNICAL_REPORT.md` with detailed analysis  
✅ **Clean Code:** Well-commented, modular design  
✅ **Unit Tests:** Comprehensive test coverage

---

## 📚 Dependencies

See `requirements.txt` for complete list. Key dependencies:
- **nltk 3.9.2** - Text processing and lemmatization
- **numpy 2.3.5** - Numerical computations
- **pandas 2.3.3** - Data loading and manipulation
- **scipy 1.16.3** - Similarity calculations

---

## 🤝 Contributing

This is an academic assignment for CS516. The repository demonstrates:
- Clean code architecture
- Reproducible research
- Multiple IR model implementations
- Comprehensive evaluation methodology

---

## 📄 License

Academic project for CS516-HW3. For educational purposes only.

---

## 👤 Author

**Muhammad Shahzaib Hafeez**  
Roll Number: BSCS22104  
Course: CS516 - Information Retrieval  
Date: December 4, 2025

---

## 🙏 Acknowledgments

- Dataset: [Kaggle News Articles](https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles)
- Course: CS516 Information Retrieval
- Tools: NLTK, NumPy, pandas, SciPy

---

## 📞 Support

For questions about this assignment submission:
- GitHub: [@ShahzaibCheema57](https://github.com/ShahzaibCheema57)
- Email: Contact through GitHub

---

**Note:** This system is designed for local execution only. No external APIs or cloud services are used.
from src.evaluator import Evaluator

evaluator = Evaluator()
results = engine.search_batch(queries)
metrics = evaluator.evaluate(results, ground_truth)

print(f"Precision@5: {metrics['p@5']:.3f}")
print(f"Recall@10: {metrics['r@10']:.3f}")
print(f"MAP: {metrics['map']:.3f}")
print(f"NDCG@10: {metrics['ndcg@10']:.3f}")
```

## 🧪 Testing

Run the test suite:
```bash
python -m pytest tests/ -v
```

## 📚 References

1. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
2. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*.
3. Ponte, J. M., & Croft, W. B. (1998). A Language Modeling Approach to Information Retrieval. *SIGIR 1998*.

## 👨‍💻 Author

Information Retrieval Assignment-3
Date: November 2025

## 📄 License

Academic use only.
