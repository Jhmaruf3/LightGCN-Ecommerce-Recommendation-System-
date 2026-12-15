"""Shared pytest fixtures.

Every test that needs a dataset uses a small synthetic sample dataset created
on the fly (30 users x 24 items) so the full test suite runs in seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recommendation.config import Config  # noqa: E402
from recommendation.data_loader import load_processed_dataset  # noqa: E402
from recommendation.preprocessing import preprocess_dataset  # noqa: E402
from recommendation.sample_data import generate_sample_dataset  # noqa: E402


@pytest.fixture(scope="session")
def sample_raw_dir(tmp_path_factory):
    """Small synthetic raw dataset in the Amazon-Book text format."""
    raw_dir = tmp_path_factory.mktemp("sample_raw")
    generate_sample_dataset(raw_dir, n_users=30, n_items=24, n_clusters=3, seed=123)
    return raw_dir


@pytest.fixture(scope="session")
def processed_dir(tmp_path_factory, sample_raw_dir):
    """Processed sample dataset (train/valid/test + mappings + metadata)."""
    out_dir = tmp_path_factory.mktemp("sample_processed")
    preprocess_dataset(sample_raw_dir, out_dir, validation_ratio=0.10, seed=42, verbose=False)
    return out_dir


@pytest.fixture(scope="session")
def processed_dataset(processed_dir):
    return load_processed_dataset(processed_dir)


@pytest.fixture
def small_config(tmp_path, processed_dir):
    """Tiny training configuration writing into the test's tmp directory."""
    return Config(
        processed_data_dir=processed_dir,
        saved_models_dir=tmp_path / "saved_models",
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        embedding_dim=8,
        n_layers=2,
        lr=0.01,
        weight_decay=1e-4,
        batch_size=16,
        epochs=2,
        top_k=5,
        eval_batch_size=8,
        seed=7,
        experiment_name="smoke_lightgcn",
    )
