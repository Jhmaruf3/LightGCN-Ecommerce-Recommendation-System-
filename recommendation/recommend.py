"""Top-N item recommendation with a trained LightGCN checkpoint.

Recommendations exclude every item the user has already interacted with in
the known history (processed train + validation splits), and map internal
item ids back to the original Amazon item ids via ``item_mapping.tsv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from .checkpoint import load_checkpoint
from .config import Config
from .data_loader import load_mappings, load_processed_dataset, merge_interactions
from .graph_builder import build_normalized_adjacency


def build_inference_state(
    config: Config,
    checkpoint_path: Optional[Path] = None,
) -> Dict:
    """Load everything needed for inference: model, graph, mappings, history."""
    dataset = load_processed_dataset(config.processed_data_dir)
    device = config.resolve_device()
    ckpt_path = Path(checkpoint_path) if checkpoint_path else config.checkpoint_path

    loaded = load_checkpoint(ckpt_path, device=device)
    model = loaded["model"]
    if model.num_users != dataset.num_users or model.num_items != dataset.num_items:
        raise ValueError(
            "Checkpoint dimensions "
            f"(users={model.num_users}, items={model.num_items}) do not match the "
            f"processed dataset (users={dataset.num_users}, items={dataset.num_items})."
        )

    adjacency = build_normalized_adjacency(
        dataset.train, dataset.num_users, dataset.num_items, device=device
    )
    user_id_map, item_id_map = load_mappings(config.processed_data_dir)
    history = merge_interactions(dataset.train, dataset.valid)

    return {
        "model": model,
        "adjacency": adjacency,
        "dataset": dataset,
        "user_id_map": user_id_map,
        "item_id_map": item_id_map,
        "history": history,
        "device": device,
        "checkpoint": loaded,
    }


@torch.no_grad()
def recommend_items(
    model: torch.nn.Module,
    adjacency: torch.Tensor,
    user_id: int,
    num_items: int,
    history_items: Tuple[int, ...] = (),
    top_k: int = 10,
    device: Optional[torch.device] = None,
) -> List[Tuple[int, float]]:
    """Return the top-K ``(internal_item_id, score)`` pairs for one user.

    Items in ``history_items`` are excluded from the candidates.
    """
    if not 0 <= user_id < model.num_users:
        raise ValueError(
            f"User id {user_id} out of range [0, {model.num_users})"
        )
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    was_training = model.training
    model.eval()
    run_device = torch.device(device) if device is not None else model.embedding.weight.device

    users = torch.as_tensor([user_id], dtype=torch.long, device=run_device)
    scores = model.score_all_items(users, adjacency).squeeze(0)  # (num_items,)

    excluded = sorted(
        {int(item) for item in history_items if 0 <= int(item) < num_items}
    )
    if excluded:
        scores = scores.clone()
        excluded_index = torch.as_tensor(excluded, dtype=torch.long, device=scores.device)
        scores[excluded_index] = float("-inf")

    eligible = num_items - len(excluded)
    k = min(int(top_k), eligible)
    results: List[Tuple[int, float]] = []
    if k > 0:
        top_scores, top_indices = torch.topk(scores, k=k)
        results = [
            (int(item_id), float(score))
            for item_id, score in zip(
                top_indices.cpu().tolist(), top_scores.cpu().tolist()
            )
        ]

    if was_training:
        model.train()
    return results


def recommend_for_user(
    config: Config,
    user_id: int,
    top_k: int = 10,
    checkpoint_path: Optional[Path] = None,
    verbose: bool = True,
) -> List[Dict]:
    """Generate top-N recommendations for an internal user id.

    Returns:
        List of ``{"rank", "item_id", "original_item_id", "score"}`` dicts.
    """
    state = build_inference_state(config, checkpoint_path=checkpoint_path)
    dataset = state["dataset"]
    history_items = state["history"].get(user_id, [])

    top_items = recommend_items(
        state["model"],
        state["adjacency"],
        user_id=user_id,
        num_items=dataset.num_items,
        history_items=tuple(history_items),
        top_k=top_k,
        device=state["device"],
    )

    recommendations = [
        {
            "rank": rank,
            "item_id": item_id,
            "original_item_id": state["item_id_map"].get(item_id, str(item_id)),
            "score": score,
        }
        for rank, (item_id, score) in enumerate(top_items, start=1)
    ]

    if verbose:
        original_user_id = state["user_id_map"].get(user_id, str(user_id))
        print(
            f"Top-{top_k} recommendations for user {user_id} "
            f"(original id: {original_user_id})"
        )
        print(
            f"Checkpoint: {state['checkpoint']['path']} | "
            f"excluded history items: {len(history_items)}"
        )
        for rec in recommendations:
            print(
                f"  {rec['rank']:>2}. item {rec['item_id']:>6} | "
                f"original id {rec['original_item_id']:<16} | "
                f"score {rec['score']:.4f}"
            )

    return recommendations
