"""LightGCN recommendation engine for the graduation thesis project.

Milestone 1: a complete offline LightGCN pipeline for the Amazon-Book
dataset -- data preprocessing, bipartite graph construction, LightGCN model,
BPR training with negative sampling, full-ranking evaluation (Recall@20,
NDCG@20), visualization, checkpointing and top-N recommendation.
"""

__version__ = "0.1.0"

from .config import Config

__all__ = ["Config", "__version__"]
