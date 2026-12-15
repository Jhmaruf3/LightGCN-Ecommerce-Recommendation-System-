"""Tests for saving and loading model checkpoints."""

import pytest
import torch

from recommendation.checkpoint import load_checkpoint, save_checkpoint
from recommendation.config import Config
from recommendation.graph_builder import build_normalized_adjacency
from recommendation.lightgcn import LightGCN

INTERACTIONS = {0: [0, 1], 1: [1, 2], 2: [0]}


def _trained_model():
    torch.manual_seed(0)
    model = LightGCN(3, 3, embedding_dim=6, n_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    adjacency = build_normalized_adjacency(INTERACTIONS, 3, 3)
    user_emb, item_emb = model.get_user_item_embeddings(adjacency)
    loss = -(user_emb[0] * item_emb[0]).sum() + (user_emb[0] * item_emb[2]).sum()
    loss.backward()
    optimizer.step()
    return model, optimizer, adjacency


def test_checkpoint_roundtrip_restores_weights_metrics_and_config(tmp_path):
    model, optimizer, _ = _trained_model()
    config = Config(experiment_name="roundtrip", embedding_dim=6, n_layers=2)
    path = tmp_path / "model.pt"

    save_checkpoint(
        path,
        model,
        optimizer=optimizer,
        epoch=7,
        metrics={"valid_recall": 0.25, "valid_ndcg": 0.125},
        config=config,
    )

    loaded = load_checkpoint(path, device="cpu")

    assert loaded["epoch"] == 7
    assert loaded["metrics"] == {"valid_recall": 0.25, "valid_ndcg": 0.125}
    assert loaded["num_users"] == 3
    assert loaded["num_items"] == 3
    assert loaded["embedding_dim"] == 6
    assert loaded["n_layers"] == 2
    assert loaded["config"]["experiment_name"] == "roundtrip"
    assert loaded["config"]["embedding_dim"] == 6
    assert isinstance(loaded["model"], LightGCN)
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded["model"].state_dict()[name], tensor)


def test_reloaded_model_produces_identical_predictions(tmp_path):
    model, _, adjacency = _trained_model()
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, epoch=1)

    users = torch.tensor([0, 1, 2])
    expected = model.score_all_items(users, adjacency)

    loaded = load_checkpoint(path, device="cpu")
    actual = loaded["model"].score_all_items(users, adjacency)
    assert torch.allclose(actual, expected)


def test_load_checkpoint_into_existing_model_and_optimizer(tmp_path):
    model, optimizer, _ = _trained_model()
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, optimizer=optimizer, epoch=2)

    fresh_model = LightGCN(3, 3, embedding_dim=6, n_layers=2)
    fresh_optimizer = torch.optim.Adam(fresh_model.parameters(), lr=0.01)
    loaded = load_checkpoint(path, model=fresh_model, optimizer=fresh_optimizer)

    assert loaded["model"] is fresh_model
    for name, tensor in model.state_dict().items():
        assert torch.equal(fresh_model.state_dict()[name], tensor)
    # Adam step counter was restored from the optimizer state.
    state = fresh_optimizer.state_dict()["state"]
    assert state[0]["step"] == optimizer.state_dict()["state"][0]["step"]


def test_missing_and_invalid_checkpoints_raise_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "does_not_exist.pt")

    corrupt = tmp_path / "corrupt.pt"
    torch.save({"unrelated": 1}, corrupt)
    with pytest.raises(ValueError, match="missing 'model_state_dict'"):
        load_checkpoint(corrupt)
