"""Saving and loading LightGCN model checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from .config import Config
from .lightgcn import LightGCN


def save_checkpoint(
    path: Union[str, Path],
    model: LightGCN,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[Config] = None,
) -> Path:
    """Save model weights, optimizer state, metrics and configuration."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "metrics": {str(key): float(value) for key, value in (metrics or {}).items()},
        "num_users": int(model.num_users),
        "num_items": int(model.num_items),
        "embedding_dim": int(model.embedding_dim),
        "n_layers": int(model.n_layers),
        "config": config.to_dict() if config is not None else None,
    }
    torch.save(checkpoint, path)
    return path


def load_checkpoint(
    path: Union[str, Path],
    model: Optional[LightGCN] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint and restore model (and optionally optimizer) state.

    If ``model`` is not given, a :class:`LightGCN` with the architecture stored
    in the checkpoint is created automatically.

    Returns:
        Dictionary with keys ``model``, ``epoch``, ``metrics``, ``config``,
        ``num_users``, ``num_items``, ``embedding_dim``, ``n_layers``, ``path``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint format: {path}")
    for key in ("model_state_dict", "num_users", "num_items"):
        if key not in checkpoint:
            raise ValueError(f"Invalid checkpoint (missing '{key}'): {path}")

    if model is None:
        model = LightGCN(
            num_users=int(checkpoint["num_users"]),
            num_items=int(checkpoint["num_items"]),
            embedding_dim=int(checkpoint.get("embedding_dim", 64)),
            n_layers=int(checkpoint.get("n_layers", 3)),
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return {
        "model": model,
        "epoch": checkpoint.get("epoch"),
        "metrics": checkpoint.get("metrics", {}),
        "config": checkpoint.get("config") or {},
        "num_users": int(checkpoint["num_users"]),
        "num_items": int(checkpoint["num_items"]),
        "embedding_dim": int(checkpoint.get("embedding_dim", model.embedding_dim)),
        "n_layers": int(checkpoint.get("n_layers", model.n_layers)),
        "path": str(path),
    }
