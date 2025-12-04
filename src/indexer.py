"""
Inverted Index Implementation
Supports positional indexing, TF-IDF calculation, and efficient retrieval
"""

import math
import pickle
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict, Counter
import numpy as np
from tqdm import tqdm

from .preprocessing import TextPreprocessor


class InvertedIndex:
    """
    Inverted index with positional information and TF-IDF weights.
    """
    
    def __init__(self, preprocessor: Optional[TextPreprocessor] = None):
        """
        Initialize the inverted index.
        
        Args:
            preprocessor: TextPreprocessor instance for document processing
        """
        self.preprocessor = preprocessor or TextPreprocessor()
        
        # Main inverted index: term -> {doc_id: [positions]}
        self.index: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        
        # Document metadata
        self.doc_ids: List[int] = []
        self.doc_lengths: Dict[int, int] = {}  # Number of terms in each document
        self.doc_contents: Dict[int, str] = {}  # Original document text
        self.doc_metadata: Dict[int, dict] = {}  # Additional metadata
        
        # Collection statistics
        self.num_documents: int = 0
        self.total_terms: int = 0
        self.avg_doc_length: float = 0.0
        self.vocabulary: Set[str] = set()
        
        # TF-IDF and other weights
        self.tf: Dict[int, Dict[str, float]] = defaultdict(dict)  # doc_id -> {term: tf}
        self.idf: Dict[str, float] = {}  # term -> idf
        self.tfidf: Dict[int, Dict[str, float]] = defaultdict(dict)  # doc_id -> {term: tfidf}
        
        # Document vectors (normalized TF-IDF for cosine similarity)
        self.doc_vectors: Dict[int, np.ndarray] = {}
        self.term_to_index: Dict[str, int] = {}
        self.index_to_term: Dict[int, str] = {}
    
    def add_document(
        self, 
        doc_id: int, 
        content: str, 
        metadata: Optional[dict] = None
    ) -> None:
        """
        Add a single document to the index.
        
        Args:
            doc_id: Unique document identifier
            content: Document text content
            metadata: Optional metadata dictionary
        """
        # Preprocess document with position information
        tokens_with_positions = self.preprocessor.preprocess(content, return_positions=True)
        
        # Store document information
        self.doc_ids.append(doc_id)
        self.doc_contents[doc_id] = content
        self.doc_lengths[doc_id] = len(tokens_with_positions)
        self.doc_metadata[doc_id] = metadata or {}
        
        # Build inverted index with positions
        term_positions = defaultdict(list)
        for token, position in tokens_with_positions:
            term_positions[token].append(position)
            self.vocabulary.add(token)
        
        # Add to inverted index
        for term, positions in term_positions.items():
            self.index[term][doc_id] = positions
        
        # Calculate term frequencies for this document
        term_counts = Counter([token for token, _ in tokens_with_positions])
        for term, count in term_counts.items():
            # Normalized TF (frequency / document length)
            self.tf[doc_id][term] = count / len(tokens_with_positions) if tokens_with_positions else 0
        
        self.num_documents += 1
        self.total_terms += len(tokens_with_positions)
    
    def build_index(
        self, 
        documents: List[Tuple[int, str, Optional[dict]]], 
        show_progress: bool = True
    ) -> None:
        """
        Build index from multiple documents.
        
        Args:
            documents: List of (doc_id, content, metadata) tuples
            show_progress: Show progress bar
        """
        iterator = tqdm(documents, desc="Indexing documents") if show_progress else documents
        
        for doc_id, content, metadata in iterator:
            self.add_document(doc_id, content, metadata)
        
        # Calculate collection statistics
        self._calculate_statistics()
    
    def _calculate_statistics(self) -> None:
        """
        Calculate collection-wide statistics (IDF, average document length, etc.)
        """
        # Calculate average document length
        if self.num_documents > 0:
            self.avg_doc_length = self.total_terms / self.num_documents
        
        # Calculate IDF for each term
        for term in self.vocabulary:
            # Number of documents containing the term
            df = len(self.index[term])
            # IDF = log(N / df) where N is total number of documents
            self.idf[term] = math.log((self.num_documents + 1) / (df + 1)) + 1
        
        # Calculate TF-IDF
        for doc_id in self.doc_ids:
            for term in self.tf[doc_id]:
                self.tfidf[doc_id][term] = self.tf[doc_id][term] * self.idf[term]
        
        # Build term-to-index mapping
        sorted_vocab = sorted(self.vocabulary)
        self.term_to_index = {term: idx for idx, term in enumerate(sorted_vocab)}
        self.index_to_term = {idx: term for term, idx in self.term_to_index.items()}
        
        # Create document vectors (for efficient cosine similarity)
        vocab_size = len(self.vocabulary)
        for doc_id in self.doc_ids:
            vector = np.zeros(vocab_size)
            for term, tfidf_value in self.tfidf[doc_id].items():
                if term in self.term_to_index:
                    vector[self.term_to_index[term]] = tfidf_value
            
            # Normalize vector
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            
            self.doc_vectors[doc_id] = vector
    
    def get_postings(self, term: str) -> Dict[int, List[int]]:
        """
        Get postings list for a term.
        
        Args:
            term: Search term
            
        Returns:
            Dictionary mapping doc_id to list of positions
        """
        processed_term = self.preprocessor.preprocess(term)
        if not processed_term:
            return {}
        
        term = processed_term[0]
        return dict(self.index.get(term, {}))
    
    def get_document_frequency(self, term: str) -> int:
        """
        Get document frequency (number of documents containing term).
        
        Args:
            term: Search term
            
        Returns:
            Document frequency
        """
        processed_term = self.preprocessor.preprocess(term)
        if not processed_term:
            return 0
        
        term = processed_term[0]
        return len(self.index.get(term, {}))
    
    def get_term_frequency(self, term: str, doc_id: int) -> float:
        """
        Get term frequency in a specific document.
        
        Args:
            term: Search term
            doc_id: Document ID
            
        Returns:
            Term frequency (normalized)
        """
        processed_term = self.preprocessor.preprocess(term)
        if not processed_term:
            return 0.0
        
        term = processed_term[0]
        return self.tf.get(doc_id, {}).get(term, 0.0)
    
    def get_tfidf(self, term: str, doc_id: int) -> float:
        """
        Get TF-IDF weight for a term in a document.
        
        Args:
            term: Search term
            doc_id: Document ID
            
        Returns:
            TF-IDF weight
        """
        processed_term = self.preprocessor.preprocess(term)
        if not processed_term:
            return 0.0
        
        term = processed_term[0]
        return self.tfidf.get(doc_id, {}).get(term, 0.0)
    
    def get_document_vector(self, doc_id: int) -> Optional[np.ndarray]:
        """
        Get normalized TF-IDF vector for a document.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Numpy array representing document vector
        """
        return self.doc_vectors.get(doc_id)
    
    def get_document(self, doc_id: int) -> Optional[str]:
        """
        Get original document content.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document content
        """
        return self.doc_contents.get(doc_id)
    
    def get_document_metadata(self, doc_id: int) -> dict:
        """
        Get document metadata.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Metadata dictionary
        """
        return self.doc_metadata.get(doc_id, {})
    
    def get_document_length(self, doc_id: int) -> int:
        """
        Get document length (number of terms).
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document length
        """
        return self.doc_lengths.get(doc_id, 0)
    
    def boolean_and(self, term1: str, term2: str) -> Set[int]:
        """
        Boolean AND operation on two terms.
        
        Args:
            term1: First term
            term2: Second term
            
        Returns:
            Set of document IDs containing both terms
        """
        postings1 = self.get_postings(term1)
        postings2 = self.get_postings(term2)
        
        return set(postings1.keys()) & set(postings2.keys())
    
    def boolean_or(self, term1: str, term2: str) -> Set[int]:
        """
        Boolean OR operation on two terms.
        
        Args:
            term1: First term
            term2: Second term
            
        Returns:
            Set of document IDs containing either term
        """
        postings1 = self.get_postings(term1)
        postings2 = self.get_postings(term2)
        
        return set(postings1.keys()) | set(postings2.keys())
    
    def boolean_not(self, term: str) -> Set[int]:
        """
        Boolean NOT operation on a term.
        
        Args:
            term: Term to negate
            
        Returns:
            Set of document IDs NOT containing the term
        """
        postings = self.get_postings(term)
        all_docs = set(self.doc_ids)
        
        return all_docs - set(postings.keys())
    
    def phrase_query(self, phrase: List[str]) -> Set[int]:
        """
        Find documents containing exact phrase.
        
        Args:
            phrase: List of terms in phrase
            
        Returns:
            Set of document IDs containing the phrase
        """
        if not phrase:
            return set()
        
        # Process each term in phrase
        processed_phrase = []
        for term in phrase:
            processed = self.preprocessor.preprocess(term)
            if processed:
                processed_phrase.append(processed[0])
        
        if not processed_phrase:
            return set()
        
        # Get postings for first term
        first_term = processed_phrase[0]
        candidate_docs = set(self.index.get(first_term, {}).keys())
        
        # Filter documents that contain the phrase
        result_docs = set()
        
        for doc_id in candidate_docs:
            # Get positions of first term
            positions = self.index[first_term][doc_id]
            
            # Check if phrase exists starting from these positions
            for start_pos in positions:
                phrase_found = True
                
                # Check if subsequent terms appear at consecutive positions
                for i, term in enumerate(processed_phrase[1:], start=1):
                    expected_pos = start_pos + i
                    
                    if term not in self.index or doc_id not in self.index[term]:
                        phrase_found = False
                        break
                    
                    if expected_pos not in self.index[term][doc_id]:
                        phrase_found = False
                        break
                
                if phrase_found:
                    result_docs.add(doc_id)
                    break
        
        return result_docs
    
    def get_statistics(self) -> dict:
        """
        Get index statistics.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'num_documents': self.num_documents,
            'vocabulary_size': len(self.vocabulary),
            'total_terms': self.total_terms,
            'avg_doc_length': self.avg_doc_length,
            'index_size_bytes': self._estimate_size()
        }
    
    def _estimate_size(self) -> int:
        """
        Estimate memory size of index in bytes.
        
        Returns:
            Estimated size in bytes
        """
        try:
            return len(pickle.dumps(self.index))
        except:
            return 0
    
    def save(self, filepath: str) -> None:
        """
        Save index to disk.
        
        Args:
            filepath: Path to save file
        """
        data = {
            'index': dict(self.index),
            'doc_ids': self.doc_ids,
            'doc_lengths': self.doc_lengths,
            'doc_contents': self.doc_contents,
            'doc_metadata': self.doc_metadata,
            'num_documents': self.num_documents,
            'total_terms': self.total_terms,
            'avg_doc_length': self.avg_doc_length,
            'vocabulary': self.vocabulary,
            'tf': dict(self.tf),
            'idf': self.idf,
            'tfidf': dict(self.tfidf),
            'doc_vectors': {k: v.tolist() for k, v in self.doc_vectors.items()},
            'term_to_index': self.term_to_index,
            'index_to_term': self.index_to_term
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, filepath: str) -> None:
        """
        Load index from disk.
        
        Args:
            filepath: Path to load file
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.index = defaultdict(lambda: defaultdict(list), data['index'])
        self.doc_ids = data['doc_ids']
        self.doc_lengths = data['doc_lengths']
        self.doc_contents = data['doc_contents']
        self.doc_metadata = data['doc_metadata']
        self.num_documents = data['num_documents']
        self.total_terms = data['total_terms']
        self.avg_doc_length = data['avg_doc_length']
        self.vocabulary = data['vocabulary']
        self.tf = defaultdict(dict, data['tf'])
        self.idf = data['idf']
        self.tfidf = defaultdict(dict, data['tfidf'])
        self.doc_vectors = {k: np.array(v) for k, v in data['doc_vectors'].items()}
        self.term_to_index = data['term_to_index']
        self.index_to_term = data['index_to_term']


if __name__ == "__main__":
    # Example usage
    from preprocessing import TextPreprocessor
    
    # Create sample documents
    documents = [
        (1, "Machine learning is a subset of artificial intelligence.", {'title': 'Doc 1'}),
        (2, "Deep learning is a subset of machine learning.", {'title': 'Doc 2'}),
        (3, "Natural language processing uses machine learning techniques.", {'title': 'Doc 3'}),
        (4, "Computer vision is another application of deep learning.", {'title': 'Doc 4'}),
    ]
    
    # Build index
    preprocessor = TextPreprocessor(stemming=False, lemmatization=True)
    index = InvertedIndex(preprocessor)
    index.build_index(documents)
    
    # Print statistics
    print("Index Statistics:")
    stats = index.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test queries
    print("\n\nTest Queries:")
    print("Postings for 'learning':", index.get_postings('learning'))
    print("Boolean AND ('machine', 'learning'):", index.boolean_and('machine', 'learning'))
    print("Phrase query ['machine', 'learning']:", index.phrase_query(['machine', 'learning']))
