"""
Unit tests for text preprocessing module
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import TextPreprocessor, QueryPreprocessor


class TestTextPreprocessor(unittest.TestCase):
    """
    Test cases for TextPreprocessor.
    """
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = TextPreprocessor(
            stemming=False,
            lemmatization=True,
            remove_stopwords=True
        )
    
    def test_basic_preprocessing(self):
        """Test basic text preprocessing."""
        text = "Machine Learning is AMAZING!"
        tokens = self.preprocessor.preprocess(text)
        
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        self.assertTrue(all(isinstance(t, str) for t in tokens))
    
    def test_lowercase(self):
        """Test lowercase conversion."""
        text = "MACHINE Learning"
        tokens = self.preprocessor.preprocess(text)
        
        # All tokens should be lowercase
        self.assertTrue(all(t.islower() for t in tokens))
    
    def test_stopword_removal(self):
        """Test stopword removal."""
        text = "the machine learning is a subset of artificial intelligence"
        tokens = self.preprocessor.preprocess(text)
        
        # Common stopwords should be removed
        self.assertNotIn('the', tokens)
        self.assertNotIn('is', tokens)
        self.assertNotIn('a', tokens)
        self.assertNotIn('of', tokens)
    
    def test_lemmatization(self):
        """Test lemmatization."""
        text = "running runs ran"
        tokens = self.preprocessor.preprocess(text)
        
        # All should be lemmatized to base form
        self.assertIn('run', tokens)
    
    def test_punctuation_removal(self):
        """Test punctuation removal."""
        text = "Hello, World! How are you?"
        tokens = self.preprocessor.preprocess(text)
        
        # No tokens should contain punctuation
        self.assertTrue(all(t.isalnum() for t in tokens))
    
    def test_min_word_length(self):
        """Test minimum word length filtering."""
        preprocessor = TextPreprocessor(min_word_length=3)
        text = "I am a machine learning engineer"
        tokens = preprocessor.preprocess(text)
        
        # All tokens should be >= 3 characters
        self.assertTrue(all(len(t) >= 3 for t in tokens))
    
    def test_ngram_generation(self):
        """Test n-gram generation."""
        tokens = ['machine', 'learning', 'algorithm']
        bigrams = self.preprocessor.generate_ngrams(tokens, n=2)
        
        self.assertEqual(len(bigrams), 2)
        self.assertIn('machine_learning', bigrams)
        self.assertIn('learning_algorithm', bigrams)
    
    def test_empty_input(self):
        """Test handling of empty input."""
        tokens = self.preprocessor.preprocess("")
        self.assertEqual(tokens, [])
        
        tokens = self.preprocessor.preprocess(None)
        self.assertEqual(tokens, [])
    
    def test_unicode_normalization(self):
        """Test Unicode normalization."""
        text = "café résumé"
        normalized = self.preprocessor.normalize_unicode(text)
        
        # Should remove accents
        self.assertNotIn('é', normalized)


class TestQueryPreprocessor(unittest.TestCase):
    """
    Test cases for QueryPreprocessor.
    """
    
    def setUp(self):
        """Set up test fixtures."""
        self.query_preprocessor = QueryPreprocessor()
    
    def test_boolean_query_parsing(self):
        """Test boolean query parsing."""
        query = "machine AND learning OR algorithm NOT neural"
        parsed = self.query_preprocessor.parse_boolean_query(query)
        
        self.assertIn('and_terms', parsed)
        self.assertIn('or_terms', parsed)
        self.assertIn('not_terms', parsed)
    
    def test_phrase_query_extraction(self):
        """Test phrase query extraction."""
        query = 'machine learning "neural networks" algorithm'
        phrases = self.query_preprocessor.extract_phrase_queries(query)
        
        self.assertGreater(len(phrases), 0)


if __name__ == '__main__':
    # Download NLTK data if needed
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading required NLTK data...")
        nltk.download('punkt')
        nltk.download('stopwords')
        nltk.download('wordnet')
        nltk.download('averaged_perceptron_tagger')
    
    unittest.main()
