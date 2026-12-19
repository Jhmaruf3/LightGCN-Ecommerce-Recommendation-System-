"""Saving and loading model checkpoints.

Supports the LightGCN model (the original format, unchanged) and the
trainable baselines added for the experimental comparison: MF-BPR and NGCF.
Checkpoints created before the comparison stage carry no ``model_type`` key
and are treated as LightGCN checkpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from .config import Config
from .lightgcn import LightGCN


def _construct_model(checkpoint: Dict[str, Any]):
    """Instantiate the model architecture stored in a checkpoint."""
    model_type = str(checkpoint.get("model_type", "lightgcn"))
    num_users = int(checkpoint["num_users"])
    num_items = int(checkpoint["num_items"])
    embedding_dim = int(checkpoint.get("embedding_dim", 64))

    if model_type == "lightgcn":
        return LightGCN(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=embedding_dim,
            n_layers=int(checkpoint.get("n_layers", 3)),
        )
    if model_type == "mf_bpr":
        from .baselines.mf_bpr import MFBPR

        return MFBPR(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=embedding_dim,
        )
    if model_type == "ngcf":
        from .baselines.ngcf import NGCF

        return NGCF(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=embedding_dim,
            n_layers=int(checkpoint.get("n_layers", 3)),
            dropout=float(checkpoint.get("dropout", 0.1)),
            alpha=float(checkpoint.get("alpha", 0.2)),
        )
    raise ValueError(f"Unknown model type in checkpoint: {model_type!r}")


def save_checkpoint(
    path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[Config] = None,
) -> Path:
    """Save model weights, optimizer state, metrics and configuration."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_type = str(getattr(model, "model_type", "lightgcn"))
    checkpoint = {
        "model_type": model_type,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "metrics": {str(key): float(value) for key, value in (metrics or {}).items()},
        "num_users": int(model.num_users),
        "num_items": int(model.num_items),
        "embedding_dim": int(getattr(model, "embedding_dim", 0)),
        "n_layers": int(getattr(model, "n_layers", 0)),
        "config": config.to_dict() if config is not None else None,
    }
    if model_type == "ngcf":
        # Architecture parameters required to rebuild the model on load.
        checkpoint["dropout"] = float(model.dropout)
        checkpoint["alpha"] = float(model.alpha)
    torch.save(checkpoint, path)
    return path


def load_checkpoint(
    path: Union[str, Path],
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint and restore model (and optionally optimizer) state.

    If ``model`` is not given, the architecture stored in the checkpoint is
    created automatically (LightGCN, MF-BPR or NGCF depending on
    ``model_type``; checkpoints without ``model_type`` are LightGCN).

    Returns:
        Dictionary with keys ``model``, ``model_type``, ``epoch``, ``metrics``,
        ``config``, ``num_users``, ``num_items``, ``embedding_dim``,
        ``n_layers``, ``path``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint format: {path}")
    if checkpoint.get("model_type") == "item_knn":
        raise ValueError(
            f"{path} is an ItemKNN checkpoint (no PyTorch weights); load it with "
            "recommendation.baselines.item_knn.load_item_knn_checkpoint()."
        )
    for key in ("model_state_dict", "num_users", "num_items"):
        if key not in checkpoint:
            raise ValueError(f"Invalid checkpoint (missing '{key}'): {path}")

    if model is None:
        model = _construct_model(checkpoint)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return {
        "model": model,
        "model_type": str(checkpoint.get("model_type", "lightgcn")),
        "epoch": checkpoint.get("epoch"),
        "metrics": checkpoint.get("metrics", {}),
        "config": checkpoint.get("config") or {},
        "num_users": int(checkpoint["num_users"]),
        "num_items": int(checkpoint["num_items"]),
        "embedding_dim": int(checkpoint.get("embedding_dim", model.embedding_dim)),
        "n_layers": int(checkpoint.get("n_layers", getattr(model, "n_layers", 0))),
        "path": str(path),
    }
