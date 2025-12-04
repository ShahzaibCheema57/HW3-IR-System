"""
Evaluation Metrics for Information Retrieval
Includes: Precision, Recall, F1, MAP, NDCG, MRR, and more
"""

import math
from typing import List, Dict, Set, Tuple
import numpy as np


class Evaluator:
    """
    Comprehensive IR evaluation metrics.
    """
    
    def __init__(self):
        """
        Initialize evaluator.
        """
        pass
    
    def precision(
        self, 
        retrieved: List[int], 
        relevant: Set[int]
    ) -> float:
        """
        Calculate precision: |retrieved ∩ relevant| / |retrieved|
        
        Args:
            retrieved: List of retrieved document IDs
            relevant: Set of relevant document IDs
            
        Returns:
            Precision score (0-1)
        """
        if not retrieved:
            return 0.0
        
        retrieved_set = set(retrieved)
        relevant_set = set(relevant) if not isinstance(relevant, set) else relevant
        true_positives = len(retrieved_set & relevant_set)
        
        return true_positives / len(retrieved)
    
    def recall(
        self, 
        retrieved: List[int], 
        relevant: Set[int]
    ) -> float:
        """
        Calculate recall: |retrieved ∩ relevant| / |relevant|
        
        Args:
            retrieved: List of retrieved document IDs
            relevant: Set of relevant document IDs
            
        Returns:
            Recall score (0-1)
        """
        if not relevant:
            return 0.0
        
        retrieved_set = set(retrieved)
        relevant_set = set(relevant) if not isinstance(relevant, set) else relevant
        true_positives = len(retrieved_set & relevant_set)
        
        return true_positives / len(relevant_set)
    
    def f1_score(
        self, 
        retrieved: List[int], 
        relevant: Set[int]
    ) -> float:
        """
        Calculate F1 score: harmonic mean of precision and recall.
        
        Args:
            retrieved: List of retrieved document IDs
            relevant: Set of relevant document IDs
            
        Returns:
            F1 score (0-1)
        """
        p = self.precision(retrieved, relevant)
        r = self.recall(retrieved, relevant)
        
        if p + r == 0:
            return 0.0
        
        return 2 * (p * r) / (p + r)
    
    def precision_at_k(
        self, 
        retrieved: List[int], 
        relevant: Set[int], 
        k: int
    ) -> float:
        """
        Calculate Precision@K.
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevant: Set of relevant document IDs
            k: Cut-off rank
            
        Returns:
            Precision@K score
        """
        return self.precision(retrieved[:k], relevant)
    
    def recall_at_k(
        self, 
        retrieved: List[int], 
        relevant: Set[int], 
        k: int
    ) -> float:
        """
        Calculate Recall@K.
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevant: Set of relevant document IDs
            k: Cut-off rank
            
        Returns:
            Recall@K score
        """
        return self.recall(retrieved[:k], relevant)
    
    def average_precision(
        self, 
        retrieved: List[int], 
        relevant: Set[int]
    ) -> float:
        """
        Calculate Average Precision (AP).
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevant: Set of relevant document IDs
            
        Returns:
            Average Precision score
        """
        if not relevant:
            return 0.0
        
        score = 0.0
        num_relevant = 0
        
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant:
                num_relevant += 1
                precision_at_i = num_relevant / (i + 1)
                score += precision_at_i
        
        return score / len(relevant) if relevant else 0.0
    
    def mean_average_precision(
        self, 
        results: List[Tuple[List[int], Set[int]]]
    ) -> float:
        """
        Calculate Mean Average Precision (MAP) across multiple queries.
        
        Args:
            results: List of (retrieved, relevant) tuples for each query
            
        Returns:
            MAP score
        """
        if not results:
            return 0.0
        
        ap_scores = [self.average_precision(retrieved, relevant) 
                    for retrieved, relevant in results]
        
        return sum(ap_scores) / len(ap_scores)
    
    def dcg_at_k(
        self, 
        retrieved: List[int], 
        relevance_scores: Dict[int, float], 
        k: int
    ) -> float:
        """
        Calculate Discounted Cumulative Gain (DCG@K).
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevance_scores: Dictionary mapping doc_id to relevance score
            k: Cut-off rank
            
        Returns:
            DCG@K score
        """
        dcg = 0.0
        
        for i, doc_id in enumerate(retrieved[:k]):
            rel = relevance_scores.get(doc_id, 0)
            # DCG formula: rel / log2(i + 2)
            dcg += rel / math.log2(i + 2)
        
        return dcg
    
    def ndcg_at_k(
        self, 
        retrieved: List[int], 
        relevance_scores: Dict[int, float], 
        k: int
    ) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain (NDCG@K).
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevance_scores: Dictionary mapping doc_id to relevance score
            k: Cut-off rank
            
        Returns:
            NDCG@K score (0-1)
        """
        dcg = self.dcg_at_k(retrieved, relevance_scores, k)
        
        # Ideal DCG: sort documents by relevance
        ideal_ranking = sorted(relevance_scores.keys(), 
                             key=lambda x: relevance_scores[x], 
                             reverse=True)
        idcg = self.dcg_at_k(ideal_ranking, relevance_scores, k)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def mean_ndcg(
        self, 
        results: List[Tuple[List[int], Dict[int, float]]], 
        k: int = 10
    ) -> float:
        """
        Calculate Mean NDCG across multiple queries.
        
        Args:
            results: List of (retrieved, relevance_scores) tuples
            k: Cut-off rank
            
        Returns:
            Mean NDCG score
        """
        if not results:
            return 0.0
        
        ndcg_scores = [self.ndcg_at_k(retrieved, relevance_scores, k) 
                      for retrieved, relevance_scores in results]
        
        return sum(ndcg_scores) / len(ndcg_scores)
    
    def reciprocal_rank(
        self, 
        retrieved: List[int], 
        relevant: Set[int]
    ) -> float:
        """
        Calculate Reciprocal Rank (RR): 1/rank of first relevant document.
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevant: Set of relevant document IDs
            
        Returns:
            Reciprocal Rank score
        """
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant:
                return 1.0 / (i + 1)
        
        return 0.0
    
    def mean_reciprocal_rank(
        self, 
        results: List[Tuple[List[int], Set[int]]]
    ) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR) across multiple queries.
        
        Args:
            results: List of (retrieved, relevant) tuples for each query
            
        Returns:
            MRR score
        """
        if not results:
            return 0.0
        
        rr_scores = [self.reciprocal_rank(retrieved, relevant) 
                    for retrieved, relevant in results]
        
        return sum(rr_scores) / len(rr_scores)
    
    def r_precision(
        self, 
        retrieved: List[int], 
        relevant: Set[int]
    ) -> float:
        """
        Calculate R-Precision: Precision@R where R = |relevant|.
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevant: Set of relevant document IDs
            
        Returns:
            R-Precision score
        """
        r = len(relevant)
        return self.precision_at_k(retrieved, relevant, r)
    
    def interpolated_precision(
        self, 
        retrieved: List[int], 
        relevant: Set[int], 
        recall_levels: List[float] = None
    ) -> Dict[float, float]:
        """
        Calculate interpolated precision at standard recall levels.
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevant: Set of relevant document IDs
            recall_levels: List of recall levels (default: 11-point)
            
        Returns:
            Dictionary mapping recall levels to interpolated precision
        """
        if recall_levels is None:
            recall_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        
        # Calculate precision and recall at each position
        precisions = []
        recalls = []
        num_relevant = 0
        
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant:
                num_relevant += 1
            
            p = num_relevant / (i + 1)
            r = num_relevant / len(relevant) if relevant else 0.0
            
            precisions.append(p)
            recalls.append(r)
        
        # Interpolate precision at each recall level
        interpolated = {}
        
        for recall_level in recall_levels:
            # Find maximum precision at or above this recall level
            max_precision = 0.0
            
            for p, r in zip(precisions, recalls):
                if r >= recall_level:
                    max_precision = max(max_precision, p)
            
            interpolated[recall_level] = max_precision
        
        return interpolated
    
    def evaluate_ranking(
        self, 
        retrieved: List[int], 
        relevant: Set[int],
        relevance_scores: Dict[int, float] = None,
        k_values: List[int] = None
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of a ranking.
        
        Args:
            retrieved: List of retrieved document IDs (ranked)
            relevant: Set of relevant document IDs (binary relevance)
            relevance_scores: Dictionary of graded relevance scores
            k_values: List of K values for @K metrics
            
        Returns:
            Dictionary with all metrics
        """
        if k_values is None:
            k_values = [5, 10, 20]
        
        metrics = {
            'precision': self.precision(retrieved, relevant),
            'recall': self.recall(retrieved, relevant),
            'f1': self.f1_score(retrieved, relevant),
            'average_precision': self.average_precision(retrieved, relevant),
            'reciprocal_rank': self.reciprocal_rank(retrieved, relevant),
            'r_precision': self.r_precision(retrieved, relevant)
        }
        
        # Add @K metrics
        for k in k_values:
            metrics[f'precision@{k}'] = self.precision_at_k(retrieved, relevant, k)
            metrics[f'recall@{k}'] = self.recall_at_k(retrieved, relevant, k)
        
        # Add NDCG if graded relevance is available
        if relevance_scores:
            for k in k_values:
                metrics[f'ndcg@{k}'] = self.ndcg_at_k(retrieved, relevance_scores, k)
        
        return metrics
    
    def evaluate_system(
        self,
        queries: List[str],
        results: List[List[int]],
        ground_truth: List[Set[int]],
        relevance_scores: List[Dict[int, float]] = None
    ) -> Dict[str, float]:
        """
        Evaluate entire IR system across multiple queries.
        
        Args:
            queries: List of query strings
            results: List of retrieved document lists
            ground_truth: List of relevant document sets
            relevance_scores: List of relevance score dictionaries (optional)
            
        Returns:
            Dictionary with aggregated metrics
        """
        assert len(results) == len(ground_truth), "Mismatched result and ground truth sizes"
        
        # Calculate per-query metrics
        all_metrics = []
        
        for i, (retrieved, relevant) in enumerate(zip(results, ground_truth)):
            rel_scores = relevance_scores[i] if relevance_scores else None
            metrics = self.evaluate_ranking(retrieved, relevant, rel_scores)
            all_metrics.append(metrics)
        
        # Aggregate metrics
        aggregated = {}
        
        # Average all metrics
        if all_metrics:
            metric_names = all_metrics[0].keys()
            for metric_name in metric_names:
                values = [m[metric_name] for m in all_metrics]
                aggregated[f'mean_{metric_name}'] = np.mean(values)
                aggregated[f'std_{metric_name}'] = np.std(values)
        
        # Calculate corpus-level metrics
        aggregated['map'] = self.mean_average_precision(
            [(r, g) for r, g in zip(results, ground_truth)]
        )
        aggregated['mrr'] = self.mean_reciprocal_rank(
            [(r, g) for r, g in zip(results, ground_truth)]
        )
        
        if relevance_scores:
            aggregated['mean_ndcg@10'] = self.mean_ndcg(
                [(r, rel) for r, rel in zip(results, relevance_scores)],
                k=10
            )
        
        return aggregated


def create_relevance_judgments(
    doc_ids: List[int],
    relevant_ids: Set[int],
    graded: bool = False
) -> Dict[int, float]:
    """
    Create relevance judgment dictionary.
    
    Args:
        doc_ids: All document IDs
        relevant_ids: Set of relevant document IDs
        graded: Use graded relevance (0-3 scale) vs binary (0-1)
        
    Returns:
        Dictionary mapping doc_id to relevance score
    """
    judgments = {}
    
    for doc_id in doc_ids:
        if doc_id in relevant_ids:
            # For graded relevance, you would assign different scores
            judgments[doc_id] = 1.0 if not graded else 2.0
        else:
            judgments[doc_id] = 0.0
    
    return judgments


if __name__ == "__main__":
    # Example usage
    evaluator = Evaluator()
    
    # Example: single query evaluation
    retrieved = [1, 3, 5, 7, 9, 2, 4, 6, 8, 10]
    relevant = {1, 2, 5, 8}
    
    print("Single Query Evaluation:")
    print(f"  Retrieved: {retrieved[:5]}...")
    print(f"  Relevant: {relevant}")
    print(f"  Precision: {evaluator.precision(retrieved, relevant):.4f}")
    print(f"  Recall: {evaluator.recall(retrieved, relevant):.4f}")
    print(f"  F1 Score: {evaluator.f1_score(retrieved, relevant):.4f}")
    print(f"  Precision@5: {evaluator.precision_at_k(retrieved, relevant, 5):.4f}")
    print(f"  Average Precision: {evaluator.average_precision(retrieved, relevant):.4f}")
    print(f"  Reciprocal Rank: {evaluator.reciprocal_rank(retrieved, relevant):.4f}")
    
    # Example with graded relevance
    relevance_scores = {1: 3, 2: 2, 3: 0, 4: 0, 5: 3, 6: 0, 7: 1, 8: 2, 9: 0, 10: 0}
    print(f"\n  NDCG@5: {evaluator.ndcg_at_k(retrieved, relevance_scores, 5):.4f}")
    print(f"  NDCG@10: {evaluator.ndcg_at_k(retrieved, relevance_scores, 10):.4f}")
    
    # Example: system evaluation with multiple queries
    print("\n\nSystem Evaluation (3 queries):")
    queries = ["query1", "query2", "query3"]
    results = [
        [1, 3, 5, 7, 9],
        [2, 4, 6, 8, 10],
        [1, 2, 3, 4, 5]
    ]
    ground_truth = [
        {1, 2, 5},
        {2, 4, 8},
        {1, 3, 5}
    ]
    
    system_metrics = evaluator.evaluate_system(queries, results, ground_truth)
    print("System-level metrics:")
    for metric, value in sorted(system_metrics.items()):
        print(f"  {metric}: {value:.4f}")
