"""
Main Search Engine Orchestrator
Combines all components into a unified search system
"""

import os
import json
from typing import List, Dict, Tuple, Optional, Set
from pathlib import Path

from .preprocessing import TextPreprocessor
from .indexer import InvertedIndex
from .retrieval_models import BooleanRetrieval, VectorSpaceModel, BM25, LanguageModel, EnsembleRetrieval
from .query_processor import QueryProcessor, QueryLogger
from .evaluator import Evaluator


class SearchEngine:
    """
    Complete search engine integrating all IR components.
    """
    
    def __init__(
        self,
        stemming: bool = False,
        lemmatization: bool = True,
        remove_stopwords: bool = True,
        spell_correction: bool = True,
        query_expansion: bool = False
    ):
        """
        Initialize search engine.
        
        Args:
            stemming: Enable stemming
            lemmatization: Enable lemmatization
            remove_stopwords: Enable stopword removal
            spell_correction: Enable spell correction
            query_expansion: Enable query expansion
        """
        # Initialize preprocessing
        self.preprocessor = TextPreprocessor(
            stemming=stemming,
            lemmatization=lemmatization,
            remove_stopwords=remove_stopwords
        )
        
        # Initialize index
        self.index = InvertedIndex(self.preprocessor)
        
        # Initialize query processor
        self.query_processor = QueryProcessor(
            self.index,
            spell_correction=spell_correction,
            query_expansion=query_expansion
        )
        
        # Initialize retrieval models
        self.models = {
            'boolean': None,
            'vsm': None,
            'bm25': None,
            'lm': None,
            'ensemble': None
        }
        
        # Initialize evaluator and logger
        self.evaluator = Evaluator()
        self.query_logger = QueryLogger()
        
        # State
        self.is_indexed = False
    
    def index_documents(
        self, 
        documents: List[Tuple[int, str, Optional[dict]]] = None,
        directory: str = None,
        file_pattern: str = "*.txt",
        show_progress: bool = True
    ) -> None:
        """
        Index documents from list or directory.
        
        Args:
            documents: List of (doc_id, content, metadata) tuples
            directory: Directory containing documents
            file_pattern: File pattern for directory indexing
            show_progress: Show progress bar
        """
        if documents is None and directory is None:
            raise ValueError("Either documents or directory must be provided")
        
        if directory:
            documents = self._load_documents_from_directory(directory, file_pattern)
        
        # Build index
        self.index.build_index(documents, show_progress=show_progress)
        
        # Initialize retrieval models
        self.models['boolean'] = BooleanRetrieval(self.index)
        self.models['vsm'] = VectorSpaceModel(self.index)
        self.models['bm25'] = BM25(self.index, k1=1.5, b=0.75)
        self.models['lm'] = LanguageModel(self.index, lambda_param=0.7)
        self.models['ensemble'] = EnsembleRetrieval(
            [self.models['bm25'], self.models['vsm'], self.models['lm']],
            weights=[0.5, 0.3, 0.2]
        )
        
        self.is_indexed = True
        
        print(f"\n✓ Indexed {self.index.num_documents} documents")
        print(f"✓ Vocabulary size: {len(self.index.vocabulary)} terms")
        print(f"✓ Average document length: {self.index.avg_doc_length:.2f} terms")
    
    def _load_documents_from_directory(
        self, 
        directory: str, 
        file_pattern: str
    ) -> List[Tuple[int, str, dict]]:
        """
        Load documents from a directory.
        
        Args:
            directory: Directory path
            file_pattern: File pattern (e.g., "*.txt")
            
        Returns:
            List of (doc_id, content, metadata) tuples
        """
        documents = []
        path = Path(directory)
        
        for i, file_path in enumerate(sorted(path.glob(file_pattern)), start=1):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                metadata = {
                    'filename': file_path.name,
                    'path': str(file_path)
                }
                
                documents.append((i, content, metadata))
            except Exception as e:
                print(f"Warning: Could not read {file_path}: {e}")
        
        return documents
    
    def search(
        self,
        query: str,
        model: str = 'bm25',
        top_k: int = 10,
        with_snippets: bool = True,
        snippet_length: int = 200
    ) -> List[Dict]:
        """
        Search for documents matching query.
        
        Args:
            query: Search query
            model: Retrieval model ('boolean', 'vsm', 'bm25', 'lm', 'ensemble')
            top_k: Number of results
            with_snippets: Include document snippets
            snippet_length: Length of snippets in characters
            
        Returns:
            List of result dictionaries
        """
        if not self.is_indexed:
            raise RuntimeError("Index not built. Call index_documents() first.")
        
        if model not in self.models:
            raise ValueError(f"Unknown model: {model}")
        
        # Process query
        processed_query = self.query_processor.process_query(query)
        
        # Get initial results
        retrieval_model = self.models[model]
        results = retrieval_model.search(query, top_k=top_k)
        
        # Apply query expansion if enabled
        if self.query_processor.query_expansion and results:
            expanded_query = self.query_processor.expand_query(
                query, 
                results,
                top_docs=5,
                top_terms=5
            )
            
            # Re-run search with expanded query
            expanded_query_str = ' '.join(expanded_query)
            results = retrieval_model.search(expanded_query_str, top_k=top_k)
        
        # Format results
        formatted_results = []
        
        for rank, (doc_id, score) in enumerate(results, start=1):
            result = {
                'rank': rank,
                'doc_id': doc_id,
                'score': float(score),
                'metadata': self.index.get_document_metadata(doc_id)
            }
            
            if with_snippets:
                content = self.index.get_document(doc_id)
                snippet = self._generate_snippet(
                    content, 
                    processed_query, 
                    snippet_length
                )
                result['snippet'] = snippet
            
            formatted_results.append(result)
        
        # Log query
        self.query_logger.log_query(query, len(results))
        
        return formatted_results
    
    def _generate_snippet(
        self, 
        content: str, 
        query_terms: List[str], 
        length: int
    ) -> str:
        """
        Generate document snippet highlighting query terms.
        
        Args:
            content: Document content
            query_terms: Processed query terms
            length: Snippet length in characters
            
        Returns:
            Snippet string
        """
        if not content:
            return ""
        
        # Find best position (where most query terms appear)
        content_lower = content.lower()
        best_pos = 0
        max_matches = 0
        
        # Slide window through document
        window_size = length
        for i in range(0, len(content) - window_size + 1, 50):
            window = content_lower[i:i+window_size]
            matches = sum(1 for term in query_terms if term in window)
            
            if matches > max_matches:
                max_matches = matches
                best_pos = i
        
        # Extract snippet
        snippet = content[best_pos:best_pos+length]
        
        # Add ellipsis if needed
        if best_pos > 0:
            snippet = "..." + snippet
        if best_pos + length < len(content):
            snippet = snippet + "..."
        
        # Highlight query terms (simple version)
        for term in query_terms:
            import re
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            snippet = pattern.sub(f'**{term}**', snippet)
        
        return snippet
    
    def get_document(self, doc_id: int) -> Dict:
        """
        Get full document by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Dictionary with document information
        """
        if not self.is_indexed:
            raise RuntimeError("Index not built.")
        
        return {
            'doc_id': doc_id,
            'content': self.index.get_document(doc_id),
            'metadata': self.index.get_document_metadata(doc_id),
            'length': self.index.get_document_length(doc_id)
        }
    
    def compare_models(
        self, 
        query: str, 
        top_k: int = 10
    ) -> Dict[str, List[Dict]]:
        """
        Compare results from different retrieval models.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            Dictionary mapping model names to results
        """
        if not self.is_indexed:
            raise RuntimeError("Index not built.")
        
        comparison = {}
        
        for model_name in ['boolean', 'vsm', 'bm25', 'lm']:
            try:
                results = self.search(query, model=model_name, top_k=top_k, with_snippets=False)
                comparison[model_name] = results
            except Exception as e:
                comparison[model_name] = []
                print(f"Error with {model_name}: {e}")
        
        return comparison
    
    def evaluate(
        self,
        queries: List[str],
        ground_truth: List[Set[int]],
        model: str = 'bm25',
        top_k: int = 10
    ) -> Dict[str, float]:
        """
        Evaluate search engine on a set of queries.
        
        Args:
            queries: List of query strings
            ground_truth: List of relevant document sets
            model: Retrieval model to evaluate
            top_k: Number of results
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_indexed:
            raise RuntimeError("Index not built.")
        
        # Get results for all queries
        results = []
        for query in queries:
            search_results = self.search(query, model=model, top_k=top_k, with_snippets=False)
            doc_ids = [r['doc_id'] for r in search_results]
            results.append(doc_ids)
        
        # Evaluate
        metrics = self.evaluator.evaluate_system(queries, results, ground_truth)
        
        return metrics
    
    def get_statistics(self) -> Dict:
        """
        Get search engine statistics.
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            'is_indexed': self.is_indexed
        }
        
        if self.is_indexed:
            stats.update(self.index.get_statistics())
            stats.update(self.query_logger.get_query_statistics())
        
        return stats
    
    def save_index(self, filepath: str) -> None:
        """
        Save index to disk.
        
        Args:
            filepath: Path to save file
        """
        if not self.is_indexed:
            raise RuntimeError("No index to save.")
        
        self.index.save(filepath)
        print(f"✓ Index saved to {filepath}")
    
    def load_index(self, filepath: str) -> None:
        """
        Load index from disk.
        
        Args:
            filepath: Path to load file
        """
        self.index.load(filepath)
        
        # Reinitialize models
        self.models['boolean'] = BooleanRetrieval(self.index)
        self.models['vsm'] = VectorSpaceModel(self.index)
        self.models['bm25'] = BM25(self.index)
        self.models['lm'] = LanguageModel(self.index)
        self.models['ensemble'] = EnsembleRetrieval(
            [self.models['bm25'], self.models['vsm'], self.models['lm']],
            weights=[0.5, 0.3, 0.2]
        )
        
        self.is_indexed = True
        print(f"✓ Index loaded from {filepath}")
    
    def export_results(
        self, 
        results: List[Dict], 
        filepath: str, 
        format: str = 'json'
    ) -> None:
        """
        Export search results to file.
        
        Args:
            results: Search results
            filepath: Output file path
            format: Export format ('json' or 'csv')
        """
        if format == 'json':
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        elif format == 'csv':
            import csv
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                if results:
                    writer = csv.DictWriter(f, fieldnames=results[0].keys())
                    writer.writeheader()
                    writer.writerows(results)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        print(f"✓ Results exported to {filepath}")


if __name__ == "__main__":
    # Example usage
    print("=== Search Engine Demo ===\n")
    
    # Create sample documents
    documents = [
        (1, "Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention.", {'title': 'Machine Learning Introduction'}),
        (2, "Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised.", {'title': 'Deep Learning Overview'}),
        (3, "Natural language processing is a subfield of linguistics, computer science, and artificial intelligence concerned with the interactions between computers and human language.", {'title': 'NLP Basics'}),
        (4, "Computer vision is an interdisciplinary scientific field that deals with how computers can gain high-level understanding from digital images or videos.", {'title': 'Computer Vision'}),
        (5, "Reinforcement learning is an area of machine learning concerned with how intelligent agents ought to take actions in an environment in order to maximize the notion of cumulative reward.", {'title': 'Reinforcement Learning'}),
    ]
    
    # Initialize and index
    engine = SearchEngine(
        stemming=False,
        lemmatization=True,
        spell_correction=True,
        query_expansion=False
    )
    
    engine.index_documents(documents, show_progress=False)
    
    # Perform search
    query = "machine learning and artificial intelligence"
    print(f"\nQuery: '{query}'\n")
    
    results = engine.search(query, model='bm25', top_k=3)
    
    print("Top 3 Results (BM25):")
    for result in results:
        print(f"\n  Rank {result['rank']}: Doc {result['doc_id']} (Score: {result['score']:.4f})")
        print(f"  Title: {result['metadata'].get('title', 'N/A')}")
        print(f"  Snippet: {result['snippet'][:100]}...")
    
    # Compare models
    print("\n\n=== Model Comparison ===")
    comparison = engine.compare_models(query, top_k=3)
    
    for model_name, model_results in comparison.items():
        print(f"\n{model_name.upper()}:")
        doc_ids = [r['doc_id'] for r in model_results]
        scores = [r['score'] for r in model_results]
        print(f"  Top docs: {doc_ids}")
        print(f"  Scores: {[f'{s:.3f}' for s in scores]}")
    
    # Statistics
    print("\n\n=== Statistics ===")
    stats = engine.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
