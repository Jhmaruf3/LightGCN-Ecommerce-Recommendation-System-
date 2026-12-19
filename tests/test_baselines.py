"""Tests for the baseline models: MF-BPR, NGCF and ItemKNN."""

import numpy as np
import pytest
import torch

from recommendation.baselines import (
    ItemKNN,
    MFBPR,
    NGCF,
    build_adjacency,
    build_model,
    final_embeddings,
    initial_embeddings,
    load_item_knn_checkpoint,
    save_item_knn_checkpoint,
)
from recommendation.baselines.item_knn import item_knn_scorer
from recommendation.checkpoint import load_checkpoint, save_checkpoint
from recommendation.config import Config
from recommendation.data_loader import ProcessedDataset
from recommendation.graph_builder import (
    build_interaction_matrix,
    build_normalized_adjacency,
    build_normalized_adjacency_with_self_loops,
)
from recommendation.evaluation import evaluate_ranking

TRAIN = {0: [0, 1], 1: [1, 2], 2: [0, 2], 3: [3], 4: [3, 4], 5: [4, 5]}
NUM_USERS, NUM_ITEMS = 6, 6


# ---------------------------------------------------------------------------
# MF-BPR
# ---------------------------------------------------------------------------
def test_mf_bpr_shapes_scores_and_validation():
    model = MFBPR(4, 5, embedding_dim=3)
    assert model.model_type == "mf_bpr"
    assert model.n_layers == 0

    user_e, item_e = model.get_user_item_embeddings()
    assert user_e.shape == (4, 3)
    assert item_e.shape == (5, 3)
    init_user, init_item = model.get_initial_embeddings()
    assert init_user is model.user_embedding.weight
    assert init_item is model.item_embedding.weight

    users = torch.tensor([0, 1, 2])
    items = torch.tensor([1, 2, 3])
    manual = (user_e[users] * item_e[items]).sum(dim=-1)
    assert torch.allclose(model.score_pairs(users, items), manual)
    assert torch.allclose(model.score_all_items(users), user_e[users] @ item_e.t())

    with pytest.raises(ValueError):
        MFBPR(0, 5)
    with pytest.raises(ValueError):
        MFBPR(4, 5, embedding_dim=0)


def test_mf_bpr_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = MFBPR(4, 5, embedding_dim=6)
    path = tmp_path / "mf.pt"
    save_checkpoint(path, model, epoch=3, metrics={"valid_recall": 0.25})

    loaded = load_checkpoint(path)
    assert isinstance(loaded["model"], MFBPR)
    assert loaded["model_type"] == "mf_bpr"
    assert loaded["n_layers"] == 0
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded["model"].state_dict()[name], tensor)
    users = torch.tensor([0, 1])
    assert torch.allclose(
        model.score_all_items(users), loaded["model"].score_all_items(users)
    )


# ---------------------------------------------------------------------------
# NGCF
# ---------------------------------------------------------------------------
def test_ngcf_is_a_distinct_model_and_validates_arguments():
    with pytest.raises(ValueError):
        NGCF(3, 4, n_layers=0)
    with pytest.raises(ValueError):
        NGCF(3, 4, dropout=1.0)
    with pytest.raises(ValueError):
        NGCF(3, 4, alpha=-0.1)

    lightgcn = build_model("lightgcn", 3, 4, Config(embedding_dim=8, n_layers=2))
    ngcf = NGCF(3, 4, embedding_dim=8, n_layers=2)
    assert ngcf.model_type == "ngcf"
    # LightGCN has a single embedding table and no transformations.
    assert not hasattr(lightgcn, "weight_w1")
    param_names = dict(ngcf.named_parameters())
    assert "embedding.weight" in param_names
    for layer in range(2):
        assert f"weight_w1.{layer}" in param_names
        assert f"weight_w2.{layer}" in param_names
    # NGCF's learnable parameter count exceeds LightGCN's (W1/W2 per layer).
    assert sum(p.numel() for p in ngcf.parameters()) > sum(
        p.numel() for p in lightgcn.parameters()
    )
    # Final representation is the concatenation of K + 1 layers.
    assert ngcf.output_dim == 3 * 8


def test_ngcf_propagation_concatenation_normalization_and_gradients():
    torch.manual_seed(0)
    interactions = {0: [0, 1], 1: [1, 2], 2: [0, 2]}
    adjacency = build_normalized_adjacency_with_self_loops(interactions, 3, 3)
    model = NGCF(3, 3, embedding_dim=4, n_layers=2, dropout=0.5)

    with pytest.raises(ValueError, match="normalized adjacency"):
        model.propagate()

    model.eval()
    with torch.no_grad():
        final = model.propagate(adjacency)
    assert final.shape == (6, 12)
    # Eval mode disables message dropout -> deterministic propagation.
    assert torch.allclose(final, model.propagate(adjacency))

    user_emb, item_emb = model.get_user_item_embeddings(adjacency)
    assert user_emb.shape == (3, 12)
    assert item_emb.shape == (3, 12)

    blocks = final.view(6, 3, 4)
    # Layer 0 is the raw embedding table; layers 1..K are L2-normalized rows.
    assert torch.allclose(blocks[:, 0, :], model.embedding.weight)
    for layer in (1, 2):
        norms = blocks[:, layer, :].norm(dim=1)
        assert torch.allclose(norms, torch.ones(6), atol=1e-5)
    # Concatenation, not the LightGCN mean: blocks are the individual layers.
    assert not torch.allclose(final[:, :4], final[:, 4:8])

    # Gradients reach the embedding table and every W1/W2 transformation.
    model.train()
    model.zero_grad()
    loss = model.propagate(adjacency).pow(2).sum()
    loss.backward()
    assert model.embedding.weight.grad is not None
    assert float(model.embedding.weight.grad.abs().sum()) > 0
    for parameter in list(model.weight_w1) + list(model.weight_w2):
        assert parameter.grad is not None
        assert float(parameter.grad.abs().sum()) > 0


def test_ngcf_batch_triples_gather_matches_full_concatenation():
    # The trainer gathers the batch rows from every NGCF layer and
    # concatenates only those slices (avoids the full (num_nodes, (K+1)*d)
    # tensor). That must equal gathering from the full concatenation.
    from recommendation.baselines.trainer import _batch_triples

    torch.manual_seed(3)
    interactions = {0: [0, 1], 1: [1, 2], 2: [0, 2]}
    adjacency = build_normalized_adjacency_with_self_loops(interactions, 3, 3)
    model = NGCF(3, 3, embedding_dim=4, n_layers=2, dropout=0.0)

    users = torch.tensor([0, 2, 1])
    positives = torch.tensor([1, 0, 2])
    negatives = torch.tensor([2, 1, 0])

    # Eval mode: the per-layer outputs concatenate exactly to propagate().
    model.eval()
    layers = model.propagate_layers(adjacency)
    assert len(layers) == 3
    assert torch.equal(torch.cat(layers, dim=1), model.propagate(adjacency))

    # Train mode (gradient-checkpointed path, dropout off): the gathered
    # batch triples equal the rows of the full concatenated embeddings.
    model.train()
    final = model.propagate(adjacency)
    init = model.embedding.weight
    expected = (
        final[users],
        final[3 + positives],
        final[3 + negatives],
        init[users],
        init[3 + positives],
        init[3 + negatives],
    )
    got = _batch_triples(model, "ngcf", adjacency, users, positives, negatives, 3)
    for got_tensor, expected_tensor in zip(got, expected):
        assert torch.allclose(got_tensor, expected_tensor, atol=1e-6)


def test_ngcf_checkpoint_roundtrip_restores_architecture(tmp_path):
    torch.manual_seed(1)
    model = NGCF(3, 4, embedding_dim=6, n_layers=2, dropout=0.2, alpha=0.1)
    path = tmp_path / "ngcf.pt"
    save_checkpoint(path, model, epoch=4, metrics={"valid_recall": 0.3})

    loaded = load_checkpoint(path)
    assert isinstance(loaded["model"], NGCF)
    assert loaded["model_type"] == "ngcf"
    assert loaded["model"].dropout == pytest.approx(0.2)
    assert loaded["model"].alpha == pytest.approx(0.1)
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded["model"].state_dict()[name], tensor)

    adjacency = build_normalized_adjacency_with_self_loops({0: [0], 1: [1]}, 3, 4)
    model.eval()
    loaded["model"].eval()
    users = torch.tensor([0, 2])
    assert torch.allclose(
        model.score_all_items(users, adjacency),
        loaded["model"].score_all_items(users, adjacency),
    )


# ---------------------------------------------------------------------------
# Adjacency helpers
# ---------------------------------------------------------------------------
def test_build_adjacency_per_model_uses_training_graph_only():
    interactions = {0: [0, 1], 1: [1, 2]}
    num_users, num_items = 2, 3
    base_edges = 2 * 4  # symmetric bipartite adjacency: 4 interactions x 2 directions

    light = build_adjacency("lightgcn", interactions, num_users, num_items)
    ngcf = build_adjacency("ngcf", interactions, num_users, num_items)
    assert light._nnz() == base_edges  # no self-loops for LightGCN
    assert ngcf._nnz() == base_edges + num_users + num_items  # NGCF keeps A + I
    assert build_adjacency("mf_bpr", interactions, num_users, num_items) is None
    with pytest.raises(ValueError):
        build_adjacency("unknown", interactions, num_users, num_items)

    # Numerical equality with the scipy reference implementations.
    from recommendation.graph_builder import scipy_to_torch_sparse

    expected = build_normalized_adjacency(interactions, num_users, num_items)
    light_dense = light.to_dense()
    assert torch.allclose(light_dense, expected.to_dense(), atol=1e-6)
    expected_ngcf = build_normalized_adjacency_with_self_loops(
        interactions, num_users, num_items
    )
    assert torch.allclose(ngcf.to_dense(), expected_ngcf.to_dense(), atol=1e-6)
    assert scipy_to_torch_sparse is not None


def test_build_model_and_embedding_helpers():
    cfg = Config(embedding_dim=8, n_layers=2, ngcf_dropout=0.3, ngcf_alpha=0.05)
    light = build_model("lightgcn", 3, 4, cfg)
    mf = build_model("mf_bpr", 3, 4, cfg)
    ngcf = build_model("ngcf", 3, 4, cfg)
    assert light.model_type == "lightgcn"
    assert mf.model_type == "mf_bpr"
    assert ngcf.model_type == "ngcf"
    assert ngcf.dropout == pytest.approx(0.3)
    assert ngcf.alpha == pytest.approx(0.05)
    with pytest.raises(ValueError):
        build_model("item_knn", 3, 4, cfg)

    adj_light = build_adjacency("lightgcn", {0: [0], 1: [1]}, 3, 4)
    user_e, item_e = final_embeddings(light, adj_light)
    assert user_e.shape == (3, 8) and item_e.shape == (4, 8)
    init_u, init_i = initial_embeddings(light)
    assert init_u.shape == (3, 8) and init_i.shape == (4, 8)
    assert torch.equal(init_u, light.embedding.weight[:3])

    mf_u, mf_i = final_embeddings(mf)
    assert mf_u.shape == (3, 8) and mf_i.shape == (4, 8)
    mf_init_u, _ = initial_embeddings(mf)
    assert mf_init_u is mf.user_embedding.weight

    adj_ngcf = build_adjacency("ngcf", {0: [0], 1: [1]}, 3, 4)
    ng_u, ng_i = final_embeddings(ngcf, adj_ngcf)
    assert ng_u.shape == (3, 24) and ng_i.shape == (4, 24)  # (K + 1) * d


# ---------------------------------------------------------------------------
# ItemKNN
# ---------------------------------------------------------------------------
def _brute_force_cosine(interactions, num_users, num_items):
    R = np.zeros((num_users, num_items), dtype=np.float64)
    for user_id, items in interactions.items():
        R[user_id, items] = 1.0
    norms = np.linalg.norm(R, axis=0)
    norms[norms == 0] = 1.0
    return (R.T @ R) / np.outer(norms, norms)


def _neighbor_row(knn, item):
    start, stop = knn.neighbors.indptr[item], knn.neighbors.indptr[item + 1]
    return knn.neighbors.indices[start:stop], knn.neighbors.data[start:stop]


def test_item_knn_matches_brute_force_cosine_top_k():
    cosine = _brute_force_cosine(TRAIN, NUM_USERS, NUM_ITEMS)
    knn = ItemKNN(k_neighbors=2).fit(TRAIN, NUM_USERS, NUM_ITEMS)

    for item in range(NUM_ITEMS):
        cols, vals = _neighbor_row(knn, item)
        assert item not in cols  # self-similarity excluded
        assert len(cols) <= 2
        assert np.all(np.diff(vals) <= 1e-6)  # sorted by descending similarity
        assert np.allclose(vals, cosine[item, cols], atol=1e-6)

        truth = cosine[item].copy()
        truth[item] = -1.0
        top_values = np.sort(truth)[::-1][: len(cols)]
        assert np.allclose(np.sort(vals)[::-1], top_values, atol=1e-6)


def test_item_knn_truncate_matches_building_with_smaller_k():
    knn3 = ItemKNN(k_neighbors=3).fit(TRAIN, NUM_USERS, NUM_ITEMS)
    knn1 = knn3.truncate(1)
    full1 = ItemKNN(k_neighbors=1).fit(TRAIN, NUM_USERS, NUM_ITEMS)
    assert np.array_equal(knn1.neighbors.toarray(), full1.neighbors.toarray())
    assert knn1.k_neighbors == 1

    # Truncating to a larger K keeps every stored neighbour.
    knn5 = knn3.truncate(5)
    assert np.array_equal(knn5.neighbors.toarray(), knn3.neighbors.toarray())


def test_item_knn_scores_sum_similarities_over_history():
    knn = ItemKNN(k_neighbors=2).fit(TRAIN, NUM_USERS, NUM_ITEMS)
    history_matrix = build_interaction_matrix(TRAIN, NUM_USERS, NUM_ITEMS)
    scores = knn.score_batch(history_matrix, [0, 1])
    dense = knn.neighbors.toarray()

    # score(u, i) = sum_{j in history(u)} sim(i, j) using the top-K matrix.
    expected_row0 = dense[:, 0] + dense[:, 1]  # user 0 history: items 0, 1
    expected_row1 = dense[:, 1] + dense[:, 2]  # user 1 history: items 1, 2
    assert np.allclose(scores[0], expected_row0, atol=1e-6)
    assert np.allclose(scores[1], expected_row1, atol=1e-6)

    torch_scores = item_knn_scorer(knn, history_matrix)([0, 1])
    assert torch.allclose(
        torch_scores, torch.from_numpy(np.stack([expected_row0, expected_row1]).astype(np.float32)), atol=1e-6
    )


def test_item_knn_ranking_masks_history_and_never_recommends_seen_items():
    knn = ItemKNN(k_neighbors=2).fit(TRAIN, NUM_USERS, NUM_ITEMS)
    history_matrix = build_interaction_matrix(TRAIN, NUM_USERS, NUM_ITEMS)

    # Masking the history in the evaluator must equal an explicitly masked
    # score vector (same top-K code path, tie-safe comparison).
    raw_scores = knn.score_batch(history_matrix, [0])[0].astype(np.float32)
    masked_scores = raw_scores.copy()
    masked_scores[TRAIN[0]] = -np.inf

    metrics = evaluate_ranking(
        item_knn_scorer(knn, history_matrix),
        targets={0: [2]},
        history={0: TRAIN[0]},
        num_items=NUM_ITEMS,
        k=2,
        batch_size=4,
    )
    metrics_manual = evaluate_ranking(
        lambda user_ids: torch.from_numpy(masked_scores.copy()).unsqueeze(0),
        targets={0: [2]},
        history={},
        num_items=NUM_ITEMS,
        k=2,
        batch_size=4,
    )
    assert metrics["recall"] == pytest.approx(metrics_manual["recall"])
    assert metrics["ndcg"] == pytest.approx(metrics_manual["ndcg"])

    # A seen (training) item is masked to -inf and never enters the top-2.
    seen_metrics = evaluate_ranking(
        item_knn_scorer(knn, history_matrix),
        targets={0: list(TRAIN[0])},
        history={0: TRAIN[0]},
        num_items=NUM_ITEMS,
        k=2,
        batch_size=4,
    )
    assert seen_metrics["recall"] == 0.0
    assert seen_metrics["ndcg"] == 0.0


def test_item_knn_similarity_never_uses_valid_or_test_interactions(tmp_path):
    # Items 3 and 4 never occur in the training split (they only appear in
    # valid/test), so any similarity involving them would be leakage.
    num_users, num_items = 4, 5
    train = {0: [0], 1: [1], 2: [0, 1], 3: [2]}
    dataset_a = ProcessedDataset(
        train=train, valid={0: [3]}, test={0: [4]}, num_users=num_users, num_items=num_items
    )
    dataset_b = ProcessedDataset(
        train=train, valid={1: [4]}, test={2: [3]}, num_users=num_users, num_items=num_items
    )

    from recommendation.baselines import fit_item_knn

    results = []
    for name, dataset in (("a", dataset_a), ("b", dataset_b)):
        cfg = Config(
            saved_models_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
            figures_dir=tmp_path / "figures",
            top_k=5,
            eval_batch_size=8,
            experiment_name=f"knn_{name}",
        )
        fit_item_knn(cfg, dataset=dataset, verbose=False, block_size=2)
        loaded = load_item_knn_checkpoint(cfg.checkpoint_path)
        results.append(loaded["model"])

    knn_a, knn_b = results
    assert np.array_equal(knn_a.neighbors.toarray(), knn_b.neighbors.toarray())
    # Items that only occur in valid/test have no similarity row or column.
    for item in (3, 4):
        assert knn_a.neighbors[item].nnz == 0
        assert knn_a.neighbors[:, item].nnz == 0


def test_item_knn_checkpoint_roundtrip_and_errors(tmp_path):
    knn = ItemKNN(k_neighbors=3).fit(TRAIN, NUM_USERS, NUM_ITEMS)
    path = tmp_path / "knn.pt"
    save_item_knn_checkpoint(
        path, knn, metrics={"valid_recall": 0.5}, config=Config(experiment_name="knn_smoke")
    )

    loaded = load_item_knn_checkpoint(path)
    assert loaded["model_type"] == "item_knn"
    assert loaded["metrics"] == {"valid_recall": 0.5}
    restored = loaded["model"]
    assert restored.k_neighbors == 3
    assert restored.num_users == NUM_USERS
    assert restored.num_items == NUM_ITEMS
    assert np.allclose(restored.neighbors.toarray(), knn.neighbors.toarray())

    history_matrix = build_interaction_matrix(TRAIN, NUM_USERS, NUM_ITEMS)
    assert np.allclose(restored.score_batch(history_matrix, [0, 3]), knn.score_batch(history_matrix, [0, 3]))

    # The generic (torch) checkpoint loader refuses ItemKNN checkpoints clearly.
    with pytest.raises(ValueError, match="ItemKNN checkpoint"):
        load_checkpoint(path)
    with pytest.raises(FileNotFoundError):
        load_item_knn_checkpoint(tmp_path / "missing.pt")

    # Unfitted / invalid usage.
    with pytest.raises(ValueError):
        ItemKNN(k_neighbors=0)
    with pytest.raises(ValueError):
        ItemKNN(similarity="jaccard")
    unfitted = ItemKNN(k_neighbors=2)
    with pytest.raises(ValueError):
        unfitted.score_batch(history_matrix, [0])
    with pytest.raises(ValueError):
        unfitted.truncate(1)
    with pytest.raises(ValueError):
        save_item_knn_checkpoint(tmp_path / "unfitted.pt", unfitted)
