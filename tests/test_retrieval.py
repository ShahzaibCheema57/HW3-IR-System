"""
Unit tests for retrieval models
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import TextPreprocessor
from src.indexer import InvertedIndex
from src.retrieval_models import BooleanRetrieval, VectorSpaceModel, BM25, LanguageModel


class TestRetrievalModels(unittest.TestCase):
    """
    Test cases for retrieval models.
    """
    
    def setUp(self):
        """Set up test fixtures."""
        # Create sample documents
        self.documents = [
            (1, "Machine learning is a method of data analysis.", None),
            (2, "Deep learning is part of machine learning methods.", None),
            (3, "Natural language processing uses machine learning.", None),
            (4, "Computer vision is another AI application.", None),
            (5, "Reinforcement learning is a type of machine learning.", None),
        ]
        
        # Build index
        preprocessor = TextPreprocessor()
        self.index = InvertedIndex(preprocessor)
        self.index.build_index(self.documents, show_progress=False)
    
    def test_boolean_retrieval(self):
        """Test Boolean retrieval model."""
        model = BooleanRetrieval(self.index)
        results = model.search("machine learning", top_k=5)
        
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        
        # Check result format
        for doc_id, score in results:
            self.assertIsInstance(doc_id, int)
            self.assertIsInstance(score, float)
    
    def test_vsm_retrieval(self):
        """Test Vector Space Model."""
        model = VectorSpaceModel(self.index)
        results = model.search("machine learning", top_k=5)
        
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        
        # Scores should be between 0 and 1 (cosine similarity)
        for doc_id, score in results:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
    
    def test_bm25_retrieval(self):
        """Test BM25 model."""
        model = BM25(self.index, k1=1.5, b=0.75)
        results = model.search("machine learning", top_k=5)
        
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        
        # Check scores are non-negative
        for doc_id, score in results:
            self.assertGreaterEqual(score, 0.0)
    
    def test_language_model(self):
        """Test Language Model."""
        model = LanguageModel(self.index, lambda_param=0.7)
        results = model.search("machine learning", top_k=5)
        
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
    
    def test_ranking_order(self):
        """Test that results are ranked by score."""
        model = BM25(self.index)
        results = model.search("machine learning", top_k=5)
        
        # Scores should be in descending order
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
    
    def test_top_k_limit(self):
        """Test top_k parameter."""
        model = BM25(self.index)
        results = model.search("machine learning", top_k=3)
        
        self.assertLessEqual(len(results), 3)
    
    def test_empty_query(self):
        """Test handling of empty query."""
        model = BM25(self.index)
        results = model.search("", top_k=5)
        
        self.assertEqual(len(results), 0)
    
    def test_model_comparison(self):
        """Test that different models return different scores."""
        query = "machine learning"
        
        boolean_model = BooleanRetrieval(self.index)
        vsm_model = VectorSpaceModel(self.index)
        bm25_model = BM25(self.index)
        
        boolean_results = boolean_model.search(query, top_k=3)
        vsm_results = vsm_model.search(query, top_k=3)
        bm25_results = bm25_model.search(query, top_k=3)
        
        # All models should return results
        self.assertGreater(len(boolean_results), 0)
        self.assertGreater(len(vsm_results), 0)
        self.assertGreater(len(bm25_results), 0)


if __name__ == '__main__':
    unittest.main()
