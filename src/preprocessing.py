"""
Advanced Text Preprocessing Module
Handles tokenization, normalization, stemming, lemmatization, and stopword removal
"""

import re
import string
import unicodedata
from typing import List, Set, Optional
from collections import Counter

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords, wordnet
from nltk import pos_tag


class TextPreprocessor:
    """
    Comprehensive text preprocessing with multiple options for IR systems.
    """
    
    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        remove_numbers: bool = False,
        remove_stopwords: bool = True,
        stemming: bool = False,
        lemmatization: bool = True,
        min_word_length: int = 2,
        max_word_length: int = 50,
        custom_stopwords: Optional[Set[str]] = None
    ):
        """
        Initialize the preprocessor with configuration options.
        
        Args:
            lowercase: Convert text to lowercase
            remove_punctuation: Remove punctuation marks
            remove_numbers: Remove numeric tokens
            remove_stopwords: Remove common stopwords
            stemming: Apply Porter stemming
            lemmatization: Apply WordNet lemmatization
            min_word_length: Minimum word length to keep
            max_word_length: Maximum word length to keep
            custom_stopwords: Additional stopwords to remove
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.remove_stopwords = remove_stopwords
        self.stemming = stemming
        self.lemmatization = lemmatization
        self.min_word_length = min_word_length
        self.max_word_length = max_word_length
        
        # Initialize NLTK components
        self.stemmer = PorterStemmer() if stemming else None
        self.lemmatizer = WordNetLemmatizer() if lemmatization else None
        
        # Load stopwords
        self.stopwords = set(stopwords.words('english'))
        if custom_stopwords:
            self.stopwords.update(custom_stopwords)
        
        # Compile regex patterns for efficiency
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.number_pattern = re.compile(r'\b\d+\b')
        self.punctuation_pattern = re.compile(f'[{re.escape(string.punctuation)}]')
        self.whitespace_pattern = re.compile(r'\s+')
        
    def preprocess(self, text: str, return_positions: bool = False) -> List[str]:
        """
        Preprocess text with all enabled options.
        
        Args:
            text: Input text to preprocess
            return_positions: If True, return (token, position) tuples
            
        Returns:
            List of processed tokens or list of (token, position) tuples
        """
        if not text or not isinstance(text, str):
            return []
        
        # Normalize Unicode characters
        text = self.normalize_unicode(text)
        
        # Handle special entities
        text = self.handle_special_entities(text)
        
        # Lowercase conversion
        if self.lowercase:
            text = text.lower()
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Store original positions if needed
        if return_positions:
            token_positions = [(token, idx) for idx, token in enumerate(tokens)]
        
        # Process tokens
        processed_tokens = []
        
        for idx, token in enumerate(tokens):
            # Remove punctuation
            if self.remove_punctuation:
                token = self.punctuation_pattern.sub('', token)
            
            # Skip empty tokens
            if not token:
                continue
            
            # Remove numbers
            if self.remove_numbers and token.isdigit():
                continue
            
            # Length filtering
            if len(token) < self.min_word_length or len(token) > self.max_word_length:
                continue
            
            # Stopword removal
            if self.remove_stopwords and token in self.stopwords:
                continue
            
            # Stemming
            if self.stemming and self.stemmer:
                token = self.stemmer.stem(token)
            
            # Lemmatization
            if self.lemmatization and self.lemmatizer:
                # Get POS tag for better lemmatization
                pos = self.get_wordnet_pos(token)
                token = self.lemmatizer.lemmatize(token, pos=pos)
            
            if return_positions:
                processed_tokens.append((token, idx))
            else:
                processed_tokens.append(token)
        
        return processed_tokens
    
    def preprocess_documents(self, documents: List[str]) -> List[List[str]]:
        """
        Preprocess multiple documents.
        
        Args:
            documents: List of text documents
            
        Returns:
            List of preprocessed token lists
        """
        return [self.preprocess(doc) for doc in documents]
    
    def normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode characters (NFD normalization).
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        # Normalize Unicode to decomposed form
        text = unicodedata.normalize('NFD', text)
        # Remove combining characters (accents, etc.)
        text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')
        return text
    
    def handle_special_entities(self, text: str) -> str:
        """
        Handle URLs, emails, and other special entities.
        
        Args:
            text: Input text
            
        Returns:
            Text with special entities handled
        """
        # Replace URLs with a special token
        text = self.url_pattern.sub(' URL ', text)
        
        # Replace emails with a special token
        text = self.email_pattern.sub(' EMAIL ', text)
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)
        
        return text.strip()
    
    def get_wordnet_pos(self, token: str) -> str:
        """
        Map POS tag to WordNet POS tag for better lemmatization.
        
        Args:
            token: Input token
            
        Returns:
            WordNet POS tag
        """
        try:
            tag = pos_tag([token])[0][1][0].upper()
            tag_dict = {
                'J': wordnet.ADJ,
                'N': wordnet.NOUN,
                'V': wordnet.VERB,
                'R': wordnet.ADV
            }
            return tag_dict.get(tag, wordnet.NOUN)
        except:
            return wordnet.NOUN
    
    def generate_ngrams(self, tokens: List[str], n: int = 2) -> List[str]:
        """
        Generate n-grams from tokens.
        
        Args:
            tokens: List of tokens
            n: N-gram size (2=bigram, 3=trigram, etc.)
            
        Returns:
            List of n-grams as strings
        """
        if len(tokens) < n:
            return []
        
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = '_'.join(tokens[i:i+n])
            ngrams.append(ngram)
        
        return ngrams
    
    def get_vocabulary(self, documents: List[str]) -> Set[str]:
        """
        Extract vocabulary from documents.
        
        Args:
            documents: List of text documents
            
        Returns:
            Set of unique terms
        """
        vocab = set()
        for doc in documents:
            tokens = self.preprocess(doc)
            vocab.update(tokens)
        return vocab
    
    def get_term_frequencies(self, text: str) -> Counter:
        """
        Get term frequencies for a document.
        
        Args:
            text: Input text
            
        Returns:
            Counter object with term frequencies
        """
        tokens = self.preprocess(text)
        return Counter(tokens)
    
    def extract_sentences(self, text: str) -> List[str]:
        """
        Extract sentences from text.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        return sent_tokenize(text)
    
    def get_document_statistics(self, text: str) -> dict:
        """
        Get various statistics about a document.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with statistics
        """
        tokens = self.preprocess(text)
        sentences = self.extract_sentences(text)
        term_freq = Counter(tokens)
        
        return {
            'num_tokens': len(tokens),
            'num_unique_tokens': len(set(tokens)),
            'num_sentences': len(sentences),
            'avg_sentence_length': len(tokens) / len(sentences) if sentences else 0,
            'vocabulary_richness': len(set(tokens)) / len(tokens) if tokens else 0,
            'most_common_terms': term_freq.most_common(10)
        }


class QueryPreprocessor(TextPreprocessor):
    """
    Specialized preprocessor for search queries.
    Extends TextPreprocessor with query-specific features.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize query preprocessor.
        Usually less aggressive than document preprocessing.
        """
        # Default settings for queries (less aggressive)
        defaults = {
            'lowercase': True,
            'remove_punctuation': False,  # Keep for phrase queries
            'remove_numbers': False,
            'remove_stopwords': False,  # Keep stopwords in queries
            'stemming': False,
            'lemmatization': True,
            'min_word_length': 1
        }
        defaults.update(kwargs)
        super().__init__(**defaults)
    
    def parse_boolean_query(self, query: str) -> dict:
        """
        Parse a boolean query into components.
        
        Args:
            query: Boolean query string (e.g., "machine AND learning NOT deep")
            
        Returns:
            Dictionary with parsed components
        """
        query = query.upper()
        
        # Split by boolean operators
        and_parts = []
        or_parts = []
        not_parts = []
        
        # Simple parsing (can be enhanced with proper query parser)
        parts = re.split(r'\s+(AND|OR|NOT)\s+', query)
        
        current_op = 'AND'  # Default operator
        for i, part in enumerate(parts):
            if part in ['AND', 'OR', 'NOT']:
                current_op = part
            else:
                tokens = self.preprocess(part)
                if current_op == 'AND':
                    and_parts.extend(tokens)
                elif current_op == 'OR':
                    or_parts.extend(tokens)
                elif current_op == 'NOT':
                    not_parts.extend(tokens)
        
        return {
            'and_terms': and_parts,
            'or_terms': or_parts,
            'not_terms': not_parts
        }
    
    def extract_phrase_queries(self, query: str) -> List[str]:
        """
        Extract phrase queries (enclosed in quotes).
        
        Args:
            query: Query string with potential phrases
            
        Returns:
            List of phrase queries
        """
        # Find all quoted phrases
        phrases = re.findall(r'"([^"]*)"', query)
        return [self.preprocess(phrase) for phrase in phrases]
    
    def expand_query_wildcards(self, query: str, vocabulary: Set[str]) -> List[str]:
        """
        Expand wildcard queries (e.g., "comput*" matches "computer", "computing").
        
        Args:
            query: Query with potential wildcards
            vocabulary: Set of valid terms
            
        Returns:
            List of matching terms
        """
        if '*' not in query and '?' not in query:
            return [query]
        
        # Convert wildcard to regex
        pattern = query.replace('*', '.*').replace('?', '.')
        pattern = f'^{pattern}$'
        regex = re.compile(pattern, re.IGNORECASE)
        
        # Find matching terms in vocabulary
        matches = [term for term in vocabulary if regex.match(term)]
        return matches[:50]  # Limit expansion


def download_nltk_data():
    """
    Download required NLTK data packages.
    Run this once during setup.
    """
    packages = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'omw-1.4']
    for package in packages:
        try:
            nltk.download(package, quiet=True)
        except:
            print(f"Warning: Could not download {package}")


if __name__ == "__main__":
    # Example usage and testing
    download_nltk_data()
    
    # Test document preprocessing
    preprocessor = TextPreprocessor(stemming=False, lemmatization=True)
    
    sample_text = """
    Machine learning is a subset of artificial intelligence (AI) that provides 
    systems the ability to automatically learn and improve from experience without 
    being explicitly programmed. Machine learning focuses on the development of 
    computer programs that can access data and use it to learn for themselves.
    """
    
    tokens = preprocessor.preprocess(sample_text)
    print("Preprocessed tokens:", tokens[:20])
    
    stats = preprocessor.get_document_statistics(sample_text)
    print("\nDocument statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test query preprocessing
    query_preprocessor = QueryPreprocessor()
    query = "machine learning AND artificial intelligence"
    boolean_query = query_preprocessor.parse_boolean_query(query)
    print("\nBoolean query parsing:", boolean_query)
