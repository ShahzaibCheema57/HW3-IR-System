"""
CS516-HW3: Interactive Terminal-Based Information Retrieval System
Author: Muhammad Shahzaib Hafeez (BSCS22104)

Run this file to interact with the IR system through terminal.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import NewsArticlesLoader
from src.search_engine import SearchEngine
from src.evaluator import Evaluator


def print_header(title):
    """Print formatted section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def load_or_build_index():
    """Load existing index or build new one."""
    index_path = "index_news.pkl"
    
    if os.path.exists(index_path):
        print("\n📂 Found existing index file.")
        choice = input("Do you want to use it? (y/n): ").strip().lower()
        
        if choice == 'y':
            print("\n⏳ Loading saved index...")
            engine = SearchEngine()
            engine.load_index(index_path)
            print("✓ Index loaded successfully!")
            return engine
    
    # Build new index
    print("\n🔨 Building new index from dataset...")
    
    # Load dataset
    loader = NewsArticlesLoader(data_dir="data/news_articles")
    
    try:
        df = loader.load_from_csv()
        documents = loader.prepare_documents(df)
        print(f"✓ Loaded {len(documents)} documents")
    except FileNotFoundError:
        print("\n❌ Dataset not found!")
        print("Please download from: https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles")
        print("And place in: data/news_articles/articles.csv")
        sys.exit(1)
    
    # Build index
    engine = SearchEngine()
    print("\n📚 Building inverted index (this may take 2-3 minutes)...")
    engine.index_documents(documents=documents, show_progress=True)
    
    # Save index
    engine.save_index(index_path)
    print(f"\n✓ Index saved to: {index_path}")
    
    return engine


def display_results(results, query, model_name):
    """Display search results in terminal."""
    
    if not results:
        print(f"\n❌ No results found for query: '{query}'")
        return
    
    print(f"\n✓ Found {len(results)} results using {model_name.upper()} model:\n")
    
    for i, result in enumerate(results, 1):
        print(f"{'─'*70}")
        print(f"Rank #{i}: Document ID {result['doc_id']}")
        print(f"Score: {result['score']:.4f}")
        
        # Show metadata if available
        if 'metadata' in result and result['metadata']:
            metadata = result['metadata']
            if 'Heading' in metadata and metadata['Heading']:
                heading = str(metadata['Heading'])[:100]
                print(f"Heading: {heading}...")
            if 'Date' in metadata and metadata['Date']:
                print(f"Date: {metadata['Date']}")
            if 'NewsType' in metadata and metadata['NewsType']:
                print(f"Type: {metadata['NewsType']}")
        
        # Show snippet
        if 'snippet' in result and result['snippet']:
            snippet = result['snippet'][:250]
            print(f"\nSnippet: {snippet}...")
        
        print()


def compare_models(engine, query, top_k):
    """Compare all retrieval models."""
    print_header("MODEL COMPARISON")
    
    print(f"\nQuery: '{query}'")
    print(f"Top K: {top_k}\n")
    
    models = {
        'boolean': 'Boolean Retrieval',
        'vsm': 'Vector Space Model (TF-IDF)',
        'bm25': 'BM25 (Recommended)',
        'lm': 'Language Model'
    }
    
    comparison_results = {}
    
    for model_key, model_name in models.items():
        print(f"\n{'─'*70}")
        print(f"Testing: {model_name}")
        print(f"{'─'*70}")
        
        results = engine.search(query, model=model_key, top_k=top_k, with_snippets=False)
        comparison_results[model_key] = results
        
        if results:
            print(f"Results: {len(results)} documents")
            print(f"Top 3 Doc IDs: {[r['doc_id'] for r in results[:3]]}")
            scores = [f"{r['score']:.4f}" for r in results[:3]]
            print(f"Top 3 Scores: {scores}")
        else:
            print(f"Results: No documents found")
    
    return comparison_results


def evaluate_results(retrieved_docs, relevant_docs):
    """Calculate evaluation metrics."""
    evaluator = Evaluator()
    
    precision = evaluator.precision_at_k(retrieved_docs, relevant_docs, k=len(retrieved_docs))
    recall = evaluator.recall_at_k(retrieved_docs, relevant_docs, k=len(retrieved_docs))
    
    # Calculate F1 manually
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    print_header("EVALUATION METRICS")
    print(f"\nRetrieved Documents: {retrieved_docs}")
    print(f"Relevant Documents (Ground Truth): {relevant_docs}")
    print(f"\n📊 Metrics:")
    print(f"   Precision@{len(retrieved_docs)}: {precision:.4f}")
    print(f"   Recall@{len(retrieved_docs)}: {recall:.4f}")
    print(f"   F1-Score@{len(retrieved_docs)}: {f1:.4f}")
    print(f"\n💡 Explanation:")
    print(f"   - Total retrieved: {len(retrieved_docs)}")
    print(f"   - Total relevant: {len(relevant_docs)}")
    print(f"   - Correctly retrieved: {len([d for d in retrieved_docs if d in relevant_docs])}")


def interactive_menu(engine):
    """Main interactive menu."""
    
    while True:
        print_header("IR SYSTEM MENU")
        print("\nOptions:")
        print("  1. Search with a query")
        print("  2. Compare all models")
        print("  3. Evaluate results (Precision/Recall/F1)")
        print("  4. View system statistics")
        print("  5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            # Search
            print_header("SEARCH")
            
            query = input("\nEnter your query: ").strip()
            if not query:
                print("❌ Query cannot be empty!")
                continue
            
            # Choose model
            print("\nChoose retrieval model:")
            print("  1. Boolean")
            print("  2. TF-IDF (Vector Space)")
            print("  3. BM25 (Recommended)")
            print("  4. Language Model")
            
            model_choice = input("Enter model (1-4, default=3): ").strip() or '3'
            
            models = {'1': 'boolean', '2': 'vsm', '3': 'bm25', '4': 'lm'}
            model_names = {'1': 'Boolean', '2': 'TF-IDF', '3': 'BM25', '4': 'Language Model'}
            
            model = models.get(model_choice, 'bm25')
            model_name = model_names.get(model_choice, 'BM25')
            
            # Get top K
            top_k_input = input("Enter number of results (default=10): ").strip()
            top_k = int(top_k_input) if top_k_input.isdigit() else 10
            
            print(f"\n⏳ Searching for: '{query}' using {model_name}...")
            
            results = engine.search(query, model=model, top_k=top_k, with_snippets=True)
            
            print_header("SEARCH RESULTS")
            print(f"\nQuery: '{query}'")
            print(f"Model: {model_name}")
            print(f"Top K: {top_k}")
            
            display_results(results, query, model_name)
            
        elif choice == '2':
            # Compare models
            query = input("\nEnter your query: ").strip()
            if not query:
                print("❌ Query cannot be empty!")
                continue
            
            top_k_input = input("Enter number of results (default=5): ").strip()
            top_k = int(top_k_input) if top_k_input.isdigit() else 5
            
            compare_models(engine, query, top_k)
            
        elif choice == '3':
            # Evaluation
            print_header("EVALUATION")
            
            print("\nFirst, let's get the retrieved documents:")
            retrieved_input = input("Enter retrieved document IDs (comma-separated, e.g., 123,456,789): ").strip()
            
            if not retrieved_input:
                print("❌ No document IDs provided!")
                continue
            
            try:
                retrieved_docs = [int(x.strip()) for x in retrieved_input.split(',')]
            except ValueError:
                print("❌ Invalid format! Use comma-separated numbers.")
                continue
            
            print("\nNow, enter the relevant (ground truth) documents:")
            relevant_input = input("Enter relevant document IDs (comma-separated, e.g., 123,999): ").strip()
            
            if not relevant_input:
                print("❌ No relevant document IDs provided!")
                continue
            
            try:
                relevant_docs = [int(x.strip()) for x in relevant_input.split(',')]
            except ValueError:
                print("❌ Invalid format! Use comma-separated numbers.")
                continue
            
            evaluate_results(retrieved_docs, relevant_docs)
            
        elif choice == '4':
            # Statistics
            print_header("SYSTEM STATISTICS")
            
            stats = engine.get_statistics()
            
            print(f"\n📊 Index Statistics:")
            print(f"   Total Documents: {stats['num_documents']}")
            print(f"   Vocabulary Size: {stats['vocabulary_size']} unique terms")
            print(f"   Avg Document Length: {stats['avg_doc_length']:.2f} terms")
            print(f"\n💾 Available Models:")
            print(f"   - Boolean Retrieval")
            print(f"   - Vector Space Model (TF-IDF)")
            print(f"   - BM25 (Best Performance)")
            print(f"   - Language Model")
            
        elif choice == '5':
            # Exit
            print("\n👋 Thank you for using the IR system!")
            print("="*70)
            break
            
        else:
            print("\n❌ Invalid choice! Please enter 1-5.")
        
        input("\nPress Enter to continue...")


def main():
    """Main function."""
    print_header("CS516-HW3: INFORMATION RETRIEVAL SYSTEM")
    print("\nStudent: Muhammad Shahzaib Hafeez")
    print("Roll Number: BSCS22104")
    print("Dataset: Kaggle News Articles")
    
    # Load or build index
    engine = load_or_build_index()
    
    # Show basic stats
    stats = engine.get_statistics()
    print(f"\n📊 System Ready!")
    print(f"   Documents: {stats['num_documents']}")
    print(f"   Vocabulary: {stats['vocabulary_size']} terms")
    
    # Start interactive menu
    interactive_menu(engine)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 System terminated by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
