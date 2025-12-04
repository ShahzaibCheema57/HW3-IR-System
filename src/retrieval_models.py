"""
Multiple Retrieval Models Implementation
Includes: Boolean, Vector Space Model (TF-IDF), BM25, and Language Model
"""

import math
from typing import List, Dict, Tuple, Set
from collections import Counter, defaultdict
import numpy as np

from .indexer import InvertedIndex
from .preprocessing import QueryPreprocessor


class RetrievalModel:
    """
    Base class for retrieval models.
    """
    
    def __init__(self, index: InvertedIndex):
        """
        Initialize retrieval model with an inverted index.
        
        Args:
            index: InvertedIndex instance
        """
        self.index = index
        self.query_preprocessor = QueryPreprocessor()
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            List of (doc_id, score) tuples sorted by score
        """
        raise NotImplementedError("Subclasses must implement search method")
    
    def _preprocess_query(self, query: str) -> List[str]:
        """
        Preprocess query text.
        
        Args:
            query: Raw query string
            
        Returns:
            List of processed query terms
        """
        return self.query_preprocessor.preprocess(query)


class BooleanRetrieval(RetrievalModel):
    """
    Boolean retrieval model supporting AND, OR, NOT operations.
    """
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Boolean search with basic ranking by number of query terms matched.
        
        Args:
            query: Boolean query (supports AND, OR, NOT)
            top_k: Number of results
            
        Returns:
            List of (doc_id, score) tuples
        """
        # Parse boolean query
        parsed = self.query_preprocessor.parse_boolean_query(query)
        
        # Start with all documents
        result_docs = set(self.index.doc_ids)
        
        # Apply AND terms (must have all)
        if parsed['and_terms']:
            and_docs = None
            for term in parsed['and_terms']:
                postings = self.index.get_postings(term)
                term_docs = set(postings.keys())
                
                if and_docs is None:
                    and_docs = term_docs
                else:
                    and_docs &= term_docs
            
            if and_docs is not None:
                result_docs &= and_docs
        
        # Apply OR terms (have at least one)
        if parsed['or_terms']:
            or_docs = set()
            for term in parsed['or_terms']:
                postings = self.index.get_postings(term)
                or_docs |= set(postings.keys())
            
            result_docs &= or_docs
        
        # Apply NOT terms (must not have)
        if parsed['not_terms']:
            for term in parsed['not_terms']:
                postings = self.index.get_postings(term)
                not_docs = set(postings.keys())
                result_docs -= not_docs
        
        # If no boolean operators, treat as simple AND of all terms
        if not parsed['and_terms'] and not parsed['or_terms'] and not parsed['not_terms']:
            query_terms = self._preprocess_query(query)
            result_docs = None
            
            for term in query_terms:
                postings = self.index.get_postings(term)
                term_docs = set(postings.keys())
                
                if result_docs is None:
                    result_docs = term_docs
                else:
                    result_docs &= term_docs
            
            result_docs = result_docs or set()
        
        # Score by number of query terms matched (for ranking)
        scores = []
        query_terms = self._preprocess_query(query)
        
        for doc_id in result_docs:
            score = sum(1 for term in query_terms if term in self.index.tf.get(doc_id, {}))
            scores.append((doc_id, float(score)))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:top_k]


class VectorSpaceModel(RetrievalModel):
    """
    Vector Space Model using TF-IDF and cosine similarity.
    """
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Search using TF-IDF vectors and cosine similarity.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of (doc_id, score) tuples
        """
        # Preprocess query
        query_terms = self._preprocess_query(query)
        
        if not query_terms:
            return []
        
        # Build query vector
        query_vector = self._build_query_vector(query_terms)
        
        # Calculate cosine similarity with all documents
        scores = []
        for doc_id in self.index.doc_ids:
            doc_vector = self.index.get_document_vector(doc_id)
            
            if doc_vector is not None:
                # Cosine similarity
                similarity = np.dot(query_vector, doc_vector)
                
                if similarity > 0:
                    scores.append((doc_id, float(similarity)))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:top_k]
    
    def _build_query_vector(self, query_terms: List[str]) -> np.ndarray:
        """
        Build TF-IDF vector for query.
        
        Args:
            query_terms: Preprocessed query terms
            
        Returns:
            Normalized TF-IDF vector
        """
        vocab_size = len(self.index.vocabulary)
        query_vector = np.zeros(vocab_size)
        
        # Calculate term frequencies in query
        term_counts = Counter(query_terms)
        query_length = len(query_terms)
        
        for term, count in term_counts.items():
            if term in self.index.term_to_index:
                # TF: normalized frequency
                tf = count / query_length
                # IDF: from index
                idf = self.index.idf.get(term, 0)
                # TF-IDF
                tfidf = tf * idf
                
                query_vector[self.index.term_to_index[term]] = tfidf
        
        # Normalize vector
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm
        
        return query_vector


class BM25(RetrievalModel):
    """
    BM25 (Best Match 25) probabilistic retrieval model.
    State-of-the-art ranking function.
    """
    
    def __init__(
        self, 
        index: InvertedIndex, 
        k1: float = 1.5, 
        b: float = 0.75
    ):
        """
        Initialize BM25 model.
        
        Args:
            index: InvertedIndex instance
            k1: Term saturation parameter (typically 1.2-2.0)
            b: Length normalization parameter (typically 0.5-0.8)
        """
        super().__init__(index)
        self.k1 = k1
        self.b = b
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Search using BM25 ranking function.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of (doc_id, score) tuples
        """
        # Preprocess query
        query_terms = self._preprocess_query(query)
        
        if not query_terms:
            return []
        
        # Calculate BM25 scores for all documents
        scores = defaultdict(float)
        
        for term in query_terms:
            # Get IDF for term
            idf = self._calculate_idf(term)
            
            # Get postings for term
            postings = self.index.get_postings(term)
            
            for doc_id, positions in postings.items():
                # Term frequency in document
                tf = len(positions)
                
                # Document length
                doc_length = self.index.get_document_length(doc_id)
                
                # Average document length
                avg_doc_length = self.index.avg_doc_length
                
                # BM25 score component for this term
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / avg_doc_length))
                
                score = idf * (numerator / denominator)
                scores[doc_id] += score
        
        # Convert to list and sort
        result = [(doc_id, score) for doc_id, score in scores.items()]
        result.sort(key=lambda x: x[1], reverse=True)
        
        return result[:top_k]
    
    def _calculate_idf(self, term: str) -> float:
        """
        Calculate IDF for a term using BM25 formula.
        
        Args:
            term: Search term
            
        Returns:
            IDF value
        """
        # Document frequency
        df = self.index.get_document_frequency(term)
        
        if df == 0:
            return 0.0
        
        # BM25 IDF formula
        N = self.index.num_documents
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        
        return idf


class LanguageModel(RetrievalModel):
    """
    Language Model with Jelinek-Mercer smoothing.
    """
    
    def __init__(
        self, 
        index: InvertedIndex, 
        lambda_param: float = 0.7
    ):
        """
        Initialize Language Model.
        
        Args:
            index: InvertedIndex instance
            lambda_param: Smoothing parameter (0-1), typically 0.6-0.8
        """
        super().__init__(index)
        self.lambda_param = lambda_param
        
        # Calculate collection language model
        self.collection_lm = self._build_collection_lm()
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Search using language model with smoothing.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of (doc_id, score) tuples
        """
        # Preprocess query
        query_terms = self._preprocess_query(query)
        
        if not query_terms:
            return []
        
        # Calculate query likelihood for all documents
        scores = []
        
        for doc_id in self.index.doc_ids:
            score = self._calculate_query_likelihood(query_terms, doc_id)
            
            if score > 0:
                scores.append((doc_id, score))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:top_k]
    
    def _build_collection_lm(self) -> Dict[str, float]:
        """
        Build collection language model (term probabilities).
        
        Returns:
            Dictionary mapping terms to collection probabilities
        """
        collection_lm = {}
        
        for term in self.index.vocabulary:
            # Count total occurrences of term across all documents
            total_count = 0
            postings = self.index.get_postings(term)
            
            for doc_id, positions in postings.items():
                total_count += len(positions)
            
            # Probability = count / total terms in collection
            collection_lm[term] = total_count / self.index.total_terms if self.index.total_terms > 0 else 0
        
        return collection_lm
    
    def _calculate_query_likelihood(
        self, 
        query_terms: List[str], 
        doc_id: int
    ) -> float:
        """
        Calculate query likelihood given document using Jelinek-Mercer smoothing.
        
        Args:
            query_terms: Preprocessed query terms
            doc_id: Document ID
            
        Returns:
            Log likelihood score
        """
        score = 0.0
        doc_length = self.index.get_document_length(doc_id)
        
        if doc_length == 0:
            return 0.0
        
        for term in query_terms:
            # Document language model probability
            term_freq = 0
            postings = self.index.get_postings(term)
            if doc_id in postings:
                term_freq = len(postings[doc_id])
            
            doc_prob = term_freq / doc_length
            
            # Collection language model probability
            collection_prob = self.collection_lm.get(term, 1e-10)
            
            # Jelinek-Mercer smoothing
            smoothed_prob = (self.lambda_param * doc_prob + 
                           (1 - self.lambda_param) * collection_prob)
            
            # Add log probability
            if smoothed_prob > 0:
                score += math.log(smoothed_prob)
        
        return score


class EnsembleRetrieval:
    """
    Ensemble retrieval combining multiple models.
    """
    
    def __init__(
        self, 
        models: List[RetrievalModel], 
        weights: List[float] = None
    ):
        """
        Initialize ensemble retrieval.
        
        Args:
            models: List of retrieval models
            weights: Weights for each model (must sum to 1)
        """
        self.models = models
        
        if weights is None:
            # Equal weights
            self.weights = [1.0 / len(models)] * len(models)
        else:
            assert len(weights) == len(models), "Number of weights must match number of models"
            assert abs(sum(weights) - 1.0) < 1e-6, "Weights must sum to 1"
            self.weights = weights
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Search using ensemble of models with score fusion.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of (doc_id, score) tuples
        """
        # Get results from all models
        all_results = []
        for model in self.models:
            results = model.search(query, top_k=100)  # Get more for better fusion
            all_results.append(results)
        
        # Normalize scores for each model
        normalized_results = []
        for results in all_results:
            if results:
                max_score = max(score for _, score in results)
                if max_score > 0:
                    normalized = [(doc_id, score / max_score) for doc_id, score in results]
                else:
                    normalized = results
            else:
                normalized = []
            normalized_results.append(normalized)
        
        # Combine scores with weights
        combined_scores = defaultdict(float)
        
        for weight, results in zip(self.weights, normalized_results):
            for doc_id, score in results:
                combined_scores[doc_id] += weight * score
        
        # Convert to list and sort
        final_results = [(doc_id, score) for doc_id, score in combined_scores.items()]
        final_results.sort(key=lambda x: x[1], reverse=True)
        
        return final_results[:top_k]


if __name__ == "__main__":
    # Example usage
    from preprocessing import TextPreprocessor
    from indexer import InvertedIndex
    
    # Create sample documents
    documents = [
        (1, "Machine learning is a subset of artificial intelligence that provides systems the ability to learn.", None),
        (2, "Deep learning is a specialized subset of machine learning using neural networks.", None),
        (3, "Natural language processing enables computers to understand and process human language.", None),
        (4, "Computer vision allows machines to interpret and understand visual information from images.", None),
        (5, "Reinforcement learning is a type of machine learning where agents learn through trial and error.", None),
    ]
    
    # Build index
    preprocessor = TextPreprocessor(stemming=False, lemmatization=True)
    index = InvertedIndex(preprocessor)
    index.build_index(documents, show_progress=False)
    
    # Test different retrieval models
    query = "machine learning systems"
    
    print(f"Query: '{query}'\n")
    
    # Boolean retrieval
    print("Boolean Retrieval:")
    boolean_model = BooleanRetrieval(index)
    results = boolean_model.search(query, top_k=5)
    for doc_id, score in results:
        print(f"  Doc {doc_id}: {score:.4f}")
    
    # Vector Space Model
    print("\nVector Space Model (TF-IDF):")
    vsm_model = VectorSpaceModel(index)
    results = vsm_model.search(query, top_k=5)
    for doc_id, score in results:
        print(f"  Doc {doc_id}: {score:.4f}")
    
    # BM25
    print("\nBM25:")
    bm25_model = BM25(index)
    results = bm25_model.search(query, top_k=5)
    for doc_id, score in results:
        print(f"  Doc {doc_id}: {score:.4f}")
    
    # Language Model
    print("\nLanguage Model:")
    lm_model = LanguageModel(index)
    results = lm_model.search(query, top_k=5)
    for doc_id, score in results:
        print(f"  Doc {doc_id}: {score:.4f}")
