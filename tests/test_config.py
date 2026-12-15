"""Tests for recommendation.config."""

import json

import pytest

from recommendation.config import (
    PROJECT_ROOT,
    Config,
    DEFAULT_RAW_DIR,
    SAMPLE_PROCESSED_DIR,
    SAMPLE_RAW_DIR,
)


def test_default_hyperparameters_match_specification():
    config = Config()
    assert config.embedding_dim == 64
    assert config.n_layers == 3
    assert config.lr == 0.001
    assert config.top_k == 20
    assert config.validation_ratio == 0.10
    assert config.seed == 42
    assert config.weight_decay > 0
    assert config.checkpoint_path.name == "lightgcn_best.pt"
    assert config.history_csv_path.name == "lightgcn_history.csv"


def test_sample_config_paths():
    config = Config.for_sample()
    assert config.raw_data_dir == SAMPLE_RAW_DIR
    assert config.processed_data_dir == SAMPLE_PROCESSED_DIR
    assert config.experiment_name == "sample_lightgcn"
    assert config.raw_data_dir != DEFAULT_RAW_DIR


@pytest.mark.parametrize(
    "kwargs",
    [
        {"validation_ratio": 0.0},
        {"validation_ratio": 1.0},
        {"embedding_dim": 0},
        {"n_layers": -1},
        {"lr": 0.0},
        {"weight_decay": -0.1},
        {"batch_size": 0},
        {"epochs": 0},
        {"early_stopping_patience": 0},
        {"top_k": 0},
        {"device": "tpu"},
        {"min_user_interactions": 0},
    ],
)
def test_invalid_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_unknown_keys_rejected():
    with pytest.raises(ValueError, match="Unknown configuration option"):
        Config.from_dict({"not_a_real_option": 1})


def test_json_roundtrip_and_relative_paths(tmp_path):
    config = Config(epochs=7, embedding_dim=32, processed_data_dir=tmp_path / "p")
    path = tmp_path / "config.json"
    config.save_json(path)

    loaded = Config.from_json(path)
    assert loaded.to_dict() == config.to_dict()

    # Paths in JSON files are resolved relative to the project root.
    relative = tmp_path / "relative.json"
    relative.write_text(
        json.dumps({"processed_data_dir": "custom/processed", "epochs": 3}),
        encoding="utf-8",
    )
    loaded_relative = Config.from_json(relative)
    assert loaded_relative.processed_data_dir == PROJECT_ROOT / "custom" / "processed"
    assert loaded_relative.epochs == 3


def test_default_json_config_file_loads():
    config_path = PROJECT_ROOT / "experiments" / "configs" / "default.json"
    assert config_path.exists()
    config = Config.from_json(config_path)
    defaults = Config()
    for field in ("embedding_dim", "n_layers", "lr", "weight_decay", "batch_size",
                  "epochs", "top_k", "seed", "validation_ratio"):
        assert getattr(config, field) == getattr(defaults, field)
