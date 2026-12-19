"""Baseline recommendation algorithms for the experimental comparison.

* :mod:`recommendation.baselines.mf_bpr`   - MF-BPR (matrix factorization + BPR loss)
* :mod:`recommendation.baselines.item_knn` - ItemKNN (item-item cosine top-K)
* :mod:`recommendation.baselines.ngcf`     - NGCF (Wang et al., SIGIR 2019)
* :mod:`recommendation.baselines.trainer`  - shared BPR trainer (LightGCN, MF-BPR, NGCF)
* :mod:`recommendation.baselines.common`   - shared model/adjacency helpers
"""

from .common import (
    ALL_MODELS,
    TRAINABLE_MODELS,
    build_adjacency,
    build_model,
    final_embeddings,
    initial_embeddings,
    validate_model_type,
)
from .item_knn import (
    ItemKNN,
    fit_item_knn,
    item_knn_scorer,
    load_item_knn_checkpoint,
    save_item_knn_checkpoint,
)
from .mf_bpr import MFBPR, train_mf_bpr
from .ngcf import NGCF, train_ngcf
from .trainer import DISPLAY_NAMES, train_bpr_model

__all__ = [
    "ALL_MODELS",
    "TRAINABLE_MODELS",
    "DISPLAY_NAMES",
    "MFBPR",
    "NGCF",
    "ItemKNN",
    "build_adjacency",
    "build_model",
    "final_embeddings",
    "initial_embeddings",
    "validate_model_type",
    "train_bpr_model",
    "train_mf_bpr",
    "train_ngcf",
    "fit_item_knn",
    "item_knn_scorer",
    "save_item_knn_checkpoint",
    "load_item_knn_checkpoint",
]
