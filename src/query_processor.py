"""
Query Processing and Expansion
Includes spell correction and pseudo-relevance feedback
"""

import re
from typing import List, Set, Dict, Tuple
from collections import Counter
import Levenshtein

from .preprocessing import QueryPreprocessor
from .indexer import InvertedIndex


class QueryProcessor:
    """
    Advanced query processing with spell correction and query expansion.
    """
    
    def __init__(
        self, 
        index: InvertedIndex,
        spell_correction: bool = True,
        query_expansion: bool = False,
        expansion_terms: int = 5
    ):
        """
        Initialize query processor.
        
        Args:
            index: InvertedIndex instance
            spell_correction: Enable spell correction
            query_expansion: Enable query expansion
            expansion_terms: Number of terms to add in expansion
        """
        self.index = index
        self.preprocessor = QueryPreprocessor()
        self.spell_correction = spell_correction
        self.query_expansion = query_expansion
        self.expansion_terms = expansion_terms
    
    def process_query(self, query: str) -> List[str]:
        """
        Process query with all enabled features.
        
        Args:
            query: Raw query string
            
        Returns:
            List of processed query terms
        """
        # Basic preprocessing
        terms = self.preprocessor.preprocess(query)
        
        # Spell correction
        if self.spell_correction:
            terms = [self.correct_spelling(term) for term in terms]
        
        return terms
    
    def correct_spelling(
        self, 
        term: str, 
        max_distance: int = 2
    ) -> str:
        """
        Correct spelling of a term using edit distance.
        
        Args:
            term: Term to correct
            max_distance: Maximum edit distance to consider
            
        Returns:
            Corrected term
        """
        # If term exists in vocabulary, no correction needed
        if term in self.index.vocabulary:
            return term
        
        # Find closest terms in vocabulary
        candidates = []
        
        for vocab_term in self.index.vocabulary:
            # Skip if length difference is too large
            if abs(len(term) - len(vocab_term)) > max_distance:
                continue
            
            # Calculate edit distance
            distance = Levenshtein.distance(term, vocab_term)
            
            if distance <= max_distance:
                # Weight by document frequency (prefer common terms)
                df = self.index.get_document_frequency(vocab_term)
                candidates.append((vocab_term, distance, df))
        
        if not candidates:
            return term
        
        # Sort by distance (ascending) and document frequency (descending)
        candidates.sort(key=lambda x: (x[1], -x[2]))
        
        # Return best candidate
        return candidates[0][0]
    
    def expand_query(
        self, 
        query: str, 
        initial_results: List[Tuple[int, float]],
        top_docs: int = 5,
        top_terms: int = 10
    ) -> List[str]:
        """
        Expand query using pseudo-relevance feedback (Rocchio algorithm).
        
        Args:
            query: Original query
            initial_results: Initial search results (doc_id, score) tuples
            top_docs: Number of top documents to use for expansion
            top_terms: Number of terms to add to query
            
        Returns:
            Expanded query terms
        """
        # Get original query terms
        original_terms = self.process_query(query)
        
        if not initial_results:
            return original_terms
        
        # Get top documents
        top_doc_ids = [doc_id for doc_id, _ in initial_results[:top_docs]]
        
        # Collect terms from top documents
        term_scores = Counter()
        
        for doc_id in top_doc_ids:
            # Get terms from document
            for term, tfidf in self.index.tfidf[doc_id].items():
                # Skip terms already in query
                if term not in original_terms:
                    term_scores[term] += tfidf
        
        # Get top scoring terms
        expansion_terms = [term for term, _ in term_scores.most_common(top_terms)]
        
        # Combine original and expansion terms
        expanded_query = original_terms + expansion_terms
        
        return expanded_query
    
    def parse_phrase_query(self, query: str) -> Tuple[List[str], List[List[str]]]:
        """
        Parse query and extract phrase queries.
        
        Args:
            query: Query with potential phrases in quotes
            
        Returns:
            Tuple of (regular_terms, phrase_lists)
        """
        # Extract phrases (text in quotes)
        phrases = re.findall(r'"([^"]*)"', query)
        
        # Remove phrases from query
        query_without_phrases = re.sub(r'"[^"]*"', '', query)
        
        # Process regular terms
        regular_terms = self.process_query(query_without_phrases)
        
        # Process phrase terms
        phrase_lists = []
        for phrase in phrases:
            phrase_terms = self.preprocessor.preprocess(phrase)
            if phrase_terms:
                phrase_lists.append(phrase_terms)
        
        return regular_terms, phrase_lists
    
    def suggest_queries(
        self, 
        query: str, 
        max_suggestions: int = 5
    ) -> List[str]:
        """
        Suggest alternative queries based on spelling correction.
        
        Args:
            query: Original query
            max_suggestions: Maximum number of suggestions
            
        Returns:
            List of suggested queries
        """
        terms = self.preprocessor.preprocess(query)
        suggestions = []
        
        for term in terms:
            if term not in self.index.vocabulary:
                # Get correction candidates
                candidates = []
                
                for vocab_term in self.index.vocabulary:
                    distance = Levenshtein.distance(term, vocab_term)
                    if distance <= 2:
                        df = self.index.get_document_frequency(vocab_term)
                        candidates.append((vocab_term, distance, df))
                
                # Sort by distance and frequency
                candidates.sort(key=lambda x: (x[1], -x[2]))
                
                # Add top candidates
                for candidate, _, _ in candidates[:max_suggestions]:
                    # Replace term in query
                    new_query = query.replace(term, candidate)
                    if new_query not in suggestions:
                        suggestions.append(new_query)
        
        return suggestions[:max_suggestions]
    
    def extract_query_features(self, query: str) -> Dict:
        """
        Extract features from query for analysis.
        
        Args:
            query: Search query
            
        Returns:
            Dictionary with query features
        """
        terms = self.preprocessor.preprocess(query)
        
        # Calculate query features
        features = {
            'num_terms': len(terms),
            'num_unique_terms': len(set(terms)),
            'has_boolean': any(op in query.upper() for op in ['AND', 'OR', 'NOT']),
            'has_phrases': '"' in query,
            'has_wildcards': '*' in query or '?' in query,
            'avg_term_length': sum(len(t) for t in terms) / len(terms) if terms else 0,
            'query_length': len(query)
        }
        
        return features
    
    def rewrite_query(self, query: str) -> str:
        """
        Rewrite query for better retrieval (e.g., add synonyms, fix common patterns).
        
        Args:
            query: Original query
            
        Returns:
            Rewritten query
        """
        # Simple query rewriting rules
        rewrites = {
            'how to': '',  # Remove common question patterns
            'what is': '',
            'where can i find': '',
            'who is': '',
            '?': ''  # Remove question marks
        }
        
        rewritten = query.lower()
        for pattern, replacement in rewrites.items():
            rewritten = rewritten.replace(pattern, replacement)
        
        rewritten = ' '.join(rewritten.split())  # Normalize whitespace
        
        return rewritten if rewritten else query


class QueryLogger:
    """
    Log queries for analysis and improvement.
    """
    
    def __init__(self):
        """
        Initialize query logger.
        """
        self.query_log = []
    
    def log_query(
        self, 
        query: str, 
        num_results: int, 
        clicked_docs: List[int] = None
    ):
        """
        Log a query and its results.
        
        Args:
            query: Search query
            num_results: Number of results returned
            clicked_docs: List of document IDs that were clicked
        """
        entry = {
            'query': query,
            'num_results': num_results,
            'clicked_docs': clicked_docs or []
        }
        self.query_log.append(entry)
    
    def get_popular_queries(self, top_k: int = 10) -> List[Tuple[str, int]]:
        """
        Get most popular queries.
        
        Args:
            top_k: Number of top queries
            
        Returns:
            List of (query, count) tuples
        """
        query_counts = Counter(entry['query'] for entry in self.query_log)
        return query_counts.most_common(top_k)
    
    def get_failed_queries(self) -> List[str]:
        """
        Get queries that returned no results.
        
        Returns:
            List of failed queries
        """
        return [entry['query'] for entry in self.query_log if entry['num_results'] == 0]
    
    def get_query_statistics(self) -> Dict:
        """
        Get statistics about logged queries.
        
        Returns:
            Dictionary with statistics
        """
        if not self.query_log:
            return {}
        
        total_queries = len(self.query_log)
        failed_queries = len(self.get_failed_queries())
        avg_results = sum(entry['num_results'] for entry in self.query_log) / total_queries
        
        return {
            'total_queries': total_queries,
            'failed_queries': failed_queries,
            'success_rate': 1 - (failed_queries / total_queries),
            'avg_results_per_query': avg_results
        }


if __name__ == "__main__":
    # Example usage
    from preprocessing import TextPreprocessor
    from indexer import InvertedIndex
    
    # Create sample documents
    documents = [
        (1, "Machine learning algorithms for classification and regression tasks.", None),
        (2, "Deep learning neural networks with multiple hidden layers.", None),
        (3, "Natural language processing techniques for text analysis.", None),
        (4, "Computer vision systems for image recognition.", None),
        (5, "Reinforcement learning agents in game playing.", None),
    ]
    
    # Build index
    preprocessor = TextPreprocessor()
    index = InvertedIndex(preprocessor)
    index.build_index(documents, show_progress=False)
    
    # Test query processor
    processor = QueryProcessor(index, spell_correction=True)
    
    # Test spell correction
    print("Spell Correction:")
    print(f"  'machne' -> '{processor.correct_spelling('machne')}'")
    print(f"  'lerning' -> '{processor.correct_spelling('lerning')}'")
    print(f"  'algoritm' -> '{processor.correct_spelling('algoritm')}'")
    
    # Test query processing
    print("\nQuery Processing:")
    query = "machne lerning algoritms"
    processed = processor.process_query(query)
    print(f"  Original: '{query}'")
    print(f"  Processed: {processed}")
    
    # Test phrase parsing
    print("\nPhrase Query Parsing:")
    phrase_query = 'machine learning "neural networks" classification'
    regular, phrases = processor.parse_phrase_query(phrase_query)
    print(f"  Query: '{phrase_query}'")
    print(f"  Regular terms: {regular}")
    print(f"  Phrases: {phrases}")
    
    # Test query suggestions
    print("\nQuery Suggestions:")
    suggestions = processor.suggest_queries("machne lerning")
    print(f"  Query: 'machne lerning'")
    print(f"  Suggestions: {suggestions}")
