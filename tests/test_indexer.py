"""
Unit tests for inverted index
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import TextPreprocessor
from src.indexer import InvertedIndex


class TestInvertedIndex(unittest.TestCase):
    """
    Test cases for InvertedIndex.
    """
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = TextPreprocessor()
        self.index = InvertedIndex(self.preprocessor)
        
        # Sample documents
        self.documents = [
            (1, "Machine learning is a subset of artificial intelligence.", None),
            (2, "Deep learning is a subset of machine learning.", None),
            (3, "Natural language processing uses machine learning.", None),
        ]
        
        self.index.build_index(self.documents, show_progress=False)
    
    def test_index_creation(self):
        """Test index creation."""
        self.assertEqual(self.index.num_documents, 3)
        self.assertGreater(len(self.index.vocabulary), 0)
    
    def test_postings_retrieval(self):
        """Test postings list retrieval."""
        postings = self.index.get_postings('learning')
        
        self.assertIsInstance(postings, dict)
        self.assertGreater(len(postings), 0)
    
    def test_document_frequency(self):
        """Test document frequency calculation."""
        df = self.index.get_document_frequency('learning')
        
        self.assertGreater(df, 0)
        self.assertLessEqual(df, self.index.num_documents)
    
    def test_term_frequency(self):
        """Test term frequency calculation."""
        tf = self.index.get_term_frequency('learning', 1)
        
        self.assertIsInstance(tf, float)
        self.assertGreaterEqual(tf, 0.0)
        self.assertLessEqual(tf, 1.0)
    
    def test_tfidf_calculation(self):
        """Test TF-IDF calculation."""
        tfidf = self.index.get_tfidf('learning', 1)
        
        self.assertIsInstance(tfidf, float)
        self.assertGreaterEqual(tfidf, 0.0)
    
    def test_boolean_and(self):
        """Test boolean AND operation."""
        result = self.index.boolean_and('machine', 'learning')
        
        self.assertIsInstance(result, set)
        # Both terms should appear in at least one document
        self.assertGreater(len(result), 0)
    
    def test_boolean_or(self):
        """Test boolean OR operation."""
        result = self.index.boolean_or('machine', 'artificial')
        
        self.assertIsInstance(result, set)
        self.assertGreater(len(result), 0)
    
    def test_boolean_not(self):
        """Test boolean NOT operation."""
        result = self.index.boolean_not('artificial')
        
        self.assertIsInstance(result, set)
        # Should return documents that don't contain the term
        self.assertGreater(len(result), 0)
    
    def test_phrase_query(self):
        """Test phrase query."""
        result = self.index.phrase_query(['machine', 'learning'])
        
        self.assertIsInstance(result, set)
        # At least one document should contain the phrase
        self.assertGreater(len(result), 0)
    
    def test_document_vector(self):
        """Test document vector retrieval."""
        vector = self.index.get_document_vector(1)
        
        self.assertIsNotNone(vector)
        self.assertEqual(len(vector), len(self.index.vocabulary))
    
    def test_statistics(self):
        """Test statistics calculation."""
        stats = self.index.get_statistics()
        
        self.assertIn('num_documents', stats)
        self.assertIn('vocabulary_size', stats)
        self.assertIn('avg_doc_length', stats)
        
        self.assertEqual(stats['num_documents'], 3)


if __name__ == '__main__':
    unittest.main()
