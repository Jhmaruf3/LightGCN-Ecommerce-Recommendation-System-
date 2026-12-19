"""Central configuration for the LightGCN recommendation engine.

All tunable parameters live here instead of being hardcoded across modules.
A configuration can additionally be loaded from a JSON file (see
``experiments/configs/default.json``) and overridden from the command line.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional, Union

# ---------------------------------------------------------------------------
# Project paths (all derived from the repository root, never from the CWD)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_RAW_DIR = DATASET_DIR / "raw" / "amazon-book"
DEFAULT_PROCESSED_DIR = DATASET_DIR / "processed" / "amazon-book"
SAMPLE_RAW_DIR = DATASET_DIR / "sample"
SAMPLE_PROCESSED_DIR = DATASET_DIR / "processed" / "sample"

DEFAULT_SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"

_PATH_FIELDS = {
    "raw_data_dir",
    "processed_data_dir",
    "saved_models_dir",
    "results_dir",
    "figures_dir",
}

_VALID_DEVICES = {"auto", "cpu", "cuda"}


def _resolve_path(value: Union[str, Path]) -> Path:
    """Resolve a path relative to the project root unless it is absolute."""
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


@dataclass
class Config:
    """Configuration for preprocessing, training, evaluation and inference."""

    # -- Paths ------------------------------------------------------------
    raw_data_dir: Path = DEFAULT_RAW_DIR
    processed_data_dir: Path = DEFAULT_PROCESSED_DIR
    saved_models_dir: Path = DEFAULT_SAVED_MODELS_DIR
    results_dir: Path = DEFAULT_RESULTS_DIR
    figures_dir: Path = DEFAULT_FIGURES_DIR

    # -- Preprocessing / data splitting ------------------------------------
    validation_ratio: float = 0.10
    min_user_interactions: int = 1
    min_item_interactions: int = 1

    # -- Random seed (used for data splitting and model training) ----------
    seed: int = 42

    # -- LightGCN model -----------------------------------------------------
    embedding_dim: int = 64
    n_layers: int = 3

    # -- Training -----------------------------------------------------------
    lr: float = 0.001
    weight_decay: float = 1e-4
    batch_size: int = 2048
    epochs: int = 100
    early_stopping_patience: Optional[int] = None
    # Number of (positive, negative) pairs sampled per training user per
    # epoch (the shared BPR trainer; 1 reproduces the original schedule).
    samples_per_user: int = 1

    # -- Baseline hyperparameters (experimental comparison) -----------------
    # NGCF only.
    ngcf_dropout: float = 0.1
    ngcf_alpha: float = 0.2
    # ItemKNN only.
    knn_k_neighbors: int = 100
    knn_similarity: str = "cosine"

    # -- Evaluation ---------------------------------------------------------
    top_k: int = 20
    eval_batch_size: int = 512

    # -- Runtime / bookkeeping ---------------------------------------------
    device: str = "auto"
    experiment_name: str = "lightgcn"

    def __post_init__(self) -> None:
        for name in _PATH_FIELDS:
            setattr(self, name, Path(getattr(self, name)))

        if not 0.0 < self.validation_ratio < 1.0:
            raise ValueError("validation_ratio must be in (0, 1)")
        if self.min_user_interactions < 1 or self.min_item_interactions < 1:
            raise ValueError("interaction filters must be >= 1")
        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")
        if self.n_layers < 0:
            raise ValueError("n_layers must be >= 0")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch sizes must be >= 1")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1 or None")
        if self.samples_per_user < 1:
            raise ValueError("samples_per_user must be >= 1")
        if not 0.0 <= self.ngcf_dropout < 1.0:
            raise ValueError("ngcf_dropout must be in [0, 1)")
        if self.ngcf_alpha < 0:
            raise ValueError("ngcf_alpha must be >= 0")
        if self.knn_k_neighbors < 1:
            raise ValueError("knn_k_neighbors must be >= 1")
        if self.knn_similarity != "cosine":
            raise ValueError("knn_similarity must be 'cosine'")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.device.split(":")[0] not in _VALID_DEVICES:
            raise ValueError(f"device must be one of {sorted(_VALID_DEVICES)} or 'cuda:N'")

    # ------------------------------------------------------------------
    # Derived paths
    # ------------------------------------------------------------------
    @property
    def checkpoint_path(self) -> Path:
        """Location of the best model checkpoint for this experiment."""
        return self.saved_models_dir / f"{self.experiment_name}_best.pt"

    @property
    def history_csv_path(self) -> Path:
        """Per-epoch training / validation history CSV."""
        return self.results_dir / f"{self.experiment_name}_history.csv"

    @property
    def test_results_csv_path(self) -> Path:
        """Test-set evaluation results CSV."""
        return self.results_dir / f"{self.experiment_name}_test_results.csv"

    # ------------------------------------------------------------------
    # Device handling
    # ------------------------------------------------------------------
    def resolve_device(self):
        """Return the torch device requested ('cuda' falls back to CPU)."""
        import torch

        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(self.device)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """JSON-serializable dictionary representation."""
        data = asdict(self)
        for name in _PATH_FIELDS:
            data[name] = str(data[name])
        return data

    def save_json(self, path: Union[str, Path]) -> None:
        """Write this configuration to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "Config":
        """Build a Config from a dictionary, rejecting unknown keys."""
        valid_names = {f.name for f in fields(cls)}
        unknown = set(values) - valid_names
        if unknown:
            raise ValueError(f"Unknown configuration option(s): {sorted(unknown)}")
        cleaned: Dict[str, Any] = {}
        for key, value in values.items():
            if key in _PATH_FIELDS and value is not None:
                value = _resolve_path(value)
            cleaned[key] = value
        return cls(**cleaned)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "Config":
        """Load a Config from a JSON file, filling in defaults for missing keys."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Configuration file must contain a JSON object: {path}")
        return cls.from_dict(data)

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------
    @classmethod
    def for_sample(cls) -> "Config":
        """Configuration for the small synthetic sample dataset."""
        return cls(
            raw_data_dir=SAMPLE_RAW_DIR,
            processed_data_dir=SAMPLE_PROCESSED_DIR,
            experiment_name="sample_lightgcn",
        )

    def apply_sample_paths(self) -> "Config":
        """Switch paths (in place) to the synthetic sample dataset."""
        self.raw_data_dir = SAMPLE_RAW_DIR
        self.processed_data_dir = SAMPLE_PROCESSED_DIR
        return self
