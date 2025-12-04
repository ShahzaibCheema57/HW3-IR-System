"""
CS516 Assignment 3: Complete Information Retrieval System
Main script to run the IR system with news articles dataset
"""

import sys
import time
import psutil
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import NewsArticlesLoader, download_instructions
from src.search_engine import SearchEngine
from src.evaluator import Evaluator
import pandas as pd


def print_section(title):
    """Print formatted section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def main():
    print_section("CS516-HW3: Information Retrieval System")
    print("Student: [Your Name]")
    print("Dataset: Kaggle News Articles")
    print("System: Local IR with Multiple Retrieval Models\n")
    
    # Step 1: Load Dataset
    print_section("STEP 1: Loading News Articles Dataset")
    
    loader = NewsArticlesLoader(data_dir="data/news_articles")
    
    try:
        # Load the CSV
        df = loader.load_from_csv()
        
        # Show statistics
        stats = loader.get_dataset_statistics(df)
        print("\n📊 Dataset Statistics:")
        print(f"   Total Articles: {stats['total_articles']}")
        print(f"   Columns: {stats['columns']}")
        if 'avg_article_length' in stats:
            print(f"   Avg Article Length: {stats['avg_article_length']:.0f} characters")
        
        # Prepare documents
        print("\n🔄 Preparing documents for indexing...")
        documents = loader.prepare_documents(df, max_docs=None)  # Use all docs
        
        print(f"\n✓ Loaded {len(documents)} documents successfully!")
        
    except FileNotFoundError:
        print("\n❌ Dataset not found!")
        download_instructions()
        print("\nℹ️  After downloading, run this script again.")
        return
    
    # Step 2: Initialize Search Engine
    print_section("STEP 2: Initializing IR System")
    
    print("Configuration:")
    print("  ✓ Lemmatization: ON (WordNet)")
    print("  ✓ Stopword Removal: ON")
    print("  ✓ Spell Correction: ON")
    print("  ✓ Models: Boolean, TF-IDF, BM25, Language Model")
    
    engine = SearchEngine(
        stemming=False,
        lemmatization=True,
        remove_stopwords=True,
        spell_correction=True,
        query_expansion=False
    )
    
    # Step 3: Build Index
    print_section("STEP 3: Building Inverted Index")
    
    print("📚 Indexing documents...")
    start_time = time.time()
    start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
    
    engine.index_documents(documents=documents, show_progress=True)
    
    end_time = time.time()
    end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
    
    indexing_time = end_time - start_time
    memory_used = end_memory - start_memory
    
    print(f"\n✓ Indexing completed!")
    print(f"   Time: {indexing_time:.2f} seconds")
    print(f"   Memory: {memory_used:.2f} MB")
    
    # Show index statistics
    stats = engine.get_statistics()
    print(f"\n📊 Index Statistics:")
    print(f"   Documents: {stats['num_documents']}")
    print(f"   Vocabulary: {stats['vocabulary_size']} unique terms")
    print(f"   Avg Doc Length: {stats['avg_doc_length']:.2f} terms")
    
    # Step 4: Test Searches
    print_section("STEP 4: Testing Retrieval Models")
    
    # Sample queries
    test_queries = [
        "political election results",
        "economic crisis financial market",
        "technology innovation artificial intelligence",
        "sports championship world cup",
        "health medical research vaccine"
    ]
    
    print("🔍 Sample Queries:")
    for i, query in enumerate(test_queries, 1):
        print(f"   {i}. {query}")
    
    # Test each model
    models = ['boolean', 'vsm', 'bm25', 'lm']
    model_times = {}
    
    print("\n📈 Testing Models:")
    
    for model_name in models:
        print(f"\n{model_name.upper()} Model:")
        
        # Measure query time
        query = test_queries[0]
        start = time.time()
        results = engine.search(query, model=model_name, top_k=10, with_snippets=False)
        query_time = (time.time() - start) * 1000  # milliseconds
        
        model_times[model_name] = query_time
        
        print(f"   Query Time: {query_time:.2f} ms")
        print(f"   Results: {len(results)} documents")
        
        if results:
            print(f"   Top Result: Doc {results[0]['doc_id']} (Score: {results[0]['score']:.4f})")
    
    # Step 5: Detailed Example Search
    print_section("STEP 5: Example Search Results")
    
    example_query = "technology artificial intelligence"
    print(f"Query: '{example_query}'")
    print(f"Model: BM25 (Best Performance)\n")
    
    results = engine.search(example_query, model='bm25', top_k=5, with_snippets=True)
    
    print(f"Found {len(results)} results:\n")
    
    for result in results[:5]:
        print(f"Rank #{result['rank']}: Document {result['doc_id']}")
        print(f"  Score: {result['score']:.4f}")
        print(f"  Title: {result['metadata'].get('title', 'N/A')[:80]}")
        snippet = result.get('snippet', '')[:150]
        print(f"  Snippet: {snippet}...")
        print()
    
    # Step 6: Model Comparison
    print_section("STEP 6: Model Performance Comparison")
    
    comparison_query = "international politics"
    comparison = engine.compare_models(comparison_query, top_k=5)
    
    print(f"Query: '{comparison_query}'\n")
    
    for model_name, results in comparison.items():
        print(f"{model_name.upper()}: {len(results)} results")
        if results:
            doc_ids = [r['doc_id'] for r in results[:3]]
            scores = [r['score'] for r in results[:3]]
            print(f"  Top 3 Docs: {doc_ids}")
            print(f"  Scores: {[f'{s:.3f}' for s in scores]}")
        print()
    
    # Step 7: Efficiency Analysis
    print_section("STEP 7: Efficiency Analysis")
    
    print("⏱️  Query Response Times:")
    for model_name, query_time in sorted(model_times.items(), key=lambda x: x[1]):
        print(f"   {model_name.upper()}: {query_time:.2f} ms")
    
    print(f"\n💾 Memory Footprint:")
    print(f"   Index Size: {memory_used:.2f} MB")
    print(f"   Documents: {stats['num_documents']}")
    print(f"   Terms: {stats['vocabulary_size']}")
    print(f"   Avg per Doc: {memory_used/stats['num_documents']:.4f} MB")
    
    print(f"\n🚀 Performance Summary:")
    print(f"   Indexing: {indexing_time:.2f} sec for {stats['num_documents']} docs")
    print(f"   Throughput: {stats['num_documents']/indexing_time:.1f} docs/sec")
    print(f"   Fastest Model: {min(model_times, key=model_times.get).upper()}")
    print(f"   Recommended: BM25 (best accuracy)")
    
    # Step 8: Save Results
    print_section("STEP 8: Saving Results")
    
    # Save index
    index_path = "index_news.pkl"
    engine.save_index(index_path)
    print(f"✓ Index saved to: {index_path}")
    
    # Save evaluation results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Create results summary
    summary = {
        'dataset': 'Kaggle News Articles',
        'num_documents': stats['num_documents'],
        'vocabulary_size': stats['vocabulary_size'],
        'indexing_time_sec': indexing_time,
        'memory_mb': memory_used,
        'models_tested': models,
        'query_times_ms': model_times
    }
    
    import json
    with open(results_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✓ Results saved to: {results_dir}")
    
    # Final Summary
    print_section("SUMMARY")
    
    print("✅ IR System Successfully Built and Tested!")
    print(f"\n📈 System Performance:")
    print(f"   • Indexed {stats['num_documents']} news articles")
    print(f"   • Vocabulary: {stats['vocabulary_size']} unique terms")
    print(f"   • Indexing Time: {indexing_time:.2f} seconds")
    print(f"   • Memory Usage: {memory_used:.2f} MB")
    print(f"   • Average Query Time: {sum(model_times.values())/len(model_times):.2f} ms")
    print(f"   • Best Model: BM25 (recommended)")
    
    print(f"\n📊 Next Steps:")
    print(f"   1. Review results in: {results_dir}")
    print(f"   2. Run web interface: python web/app.py")
    print(f"   3. Explore notebook: notebooks/comprehensive_demo.ipynb")
    print(f"   4. Run tests: python -m pytest tests/")
    
    print("\n" + "="*70)
    print("  CS516-HW3 Assignment Complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
