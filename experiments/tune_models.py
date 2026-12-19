#!/usr/bin/env python
"""Hyperparameter tuning for the four algorithms of the experimental comparison.

Protocol
--------
* Tuning uses the **validation split only**. Models are trained/fitted on the
  training split and scored with full-ranking Recall@K / NDCG@K on the
  validation split through the shared evaluator
  (:func:`recommendation.evaluation.evaluate_ranking`).
* The test split is never read or used here (no training, no negative
  sampling, no similarity construction, no model selection).
* For every algorithm the candidate with the best validation Recall@K
  (validation NDCG@K as tie-break) is stored in
  ``experiments/results/best_configs.json``; every candidate, including
  failed ones with their error message, is recorded in
  ``experiments/results/tuning_results.csv``. Results are re-written after
  each algorithm, so an interrupted tuning run keeps completed algorithms.
* The grids below are intentionally small: the target machine is an ordinary
  CPU-only computer (see ``TUNING_BUDGET`` for the epochs / batch sizes used
  during tuning).

Usage
-----
    python experiments/tune_models.py                 # real Amazon-Book dataset
    python experiments/tune_models.py --sample        # small synthetic dataset
    python experiments/tune_models.py --models lightgcn mf_bpr
    python experiments/tune_models.py --grid my_grid.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recommendation.baselines import (  # noqa: E402
    ALL_MODELS,
    TRAINABLE_MODELS,
    ItemKNN,
    item_knn_scorer,
    train_bpr_model,
)
from recommendation.config import (  # noqa: E402
    DEFAULT_FIGURES_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAVED_MODELS_DIR,
    SAMPLE_PROCESSED_DIR,
    Config,
)
from recommendation.data_loader import load_processed_dataset  # noqa: E402
from recommendation.evaluation.evaluator import evaluate_ranking  # noqa: E402
from recommendation.graph_builder import build_interaction_matrix  # noqa: E402

# ---------------------------------------------------------------------------
# Default search spaces (small on purpose; override with --grid FILE)
# ---------------------------------------------------------------------------
DEFAULT_GRID: Dict[str, List[Dict[str, Any]]] = {
    "lightgcn": [
        {"embedding_dim": 32},
        {"embedding_dim": 64},
        {"embedding_dim": 128},
    ],
    "mf_bpr": [
        {"embedding_dim": 32},
        {"embedding_dim": 64},
        {"embedding_dim": 128},
    ],
    # NGCF: embedding dim x number of graph layers. dim=128 is not searched
    # for NGCF because the concatenated final representation has
    # (n_layers + 1) * dim dimensions, which makes the full-ranking scoring
    # matrix product expensive on CPU (documented as a budget limitation).
    "ngcf": [
        {"embedding_dim": 64, "n_layers": 2, "ngcf_dropout": 0.1},
        {"embedding_dim": 64, "n_layers": 3, "ngcf_dropout": 0.1},
        {"embedding_dim": 32, "n_layers": 3, "ngcf_dropout": 0.1},
    ],
    "item_knn": [
        {"knn_k_neighbors": 20},
        {"knn_k_neighbors": 50},
        {"knn_k_neighbors": 100},
        {"knn_k_neighbors": 200},
    ],
}

# Training budget used while comparing candidates on the validation split.
# The final models (experiments/run_comparison.py) are trained with larger
# epoch budgets; tuning only needs a ranking signal that fits in CPU time.
TUNING_BUDGET: Dict[str, Dict[str, Any]] = {
    "lightgcn": {
        "epochs": 4,
        "batch_size": 32768,
        "samples_per_user": 4,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "n_layers": 3,
        "eval_batch_size": 256,
    },
    "mf_bpr": {
        "epochs": 12,
        "batch_size": 8192,
        # Same number of sampled (u, +, -) triples per user per epoch as the
        # graph models (they need the larger batch only for propagation cost).
        "samples_per_user": 4,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "eval_batch_size": 256,
    },
    "ngcf": {
        "epochs": 4,
        "batch_size": 32768,
        "samples_per_user": 4,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "ngcf_dropout": 0.1,
        "eval_batch_size": 256,
    },
    "item_knn": {"block_size": 1024, "eval_batch_size": 256},
}

# Smaller budgets for the synthetic sample dataset (fast smoke runs).
SAMPLE_BUDGET: Dict[str, Dict[str, Any]] = {
    "lightgcn": {
        "epochs": 3,
        "batch_size": 128,
        "samples_per_user": 2,
        "lr": 0.01,
        "weight_decay": 1e-4,
        "n_layers": 3,
    },
    "mf_bpr": {
        "epochs": 10,
        "batch_size": 128,
        "samples_per_user": 1,
        "lr": 0.01,
        "weight_decay": 1e-4,
    },
    "ngcf": {
        "epochs": 3,
        "batch_size": 128,
        "samples_per_user": 2,
        "lr": 0.01,
        "weight_decay": 1e-4,
        "ngcf_dropout": 0.1,
    },
    "item_knn": {"block_size": 256},
}

TUNING_FIELDS = [
    "model",
    "candidate_index",
    "status",
    "valid_recall",
    "valid_ndcg",
    "k",
    "n_users",
    "best_epoch",
    "epochs",
    "batch_size",
    "samples_per_user",
    "lr",
    "weight_decay",
    "train_seconds",
    "hyperparameters",
    "experiment_name",
    "checkpoint_path",
    "error",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _format_row(row: Dict[str, Any]) -> Dict[str, str]:
    """Convert a tuning row to CSV-friendly strings ('' for missing)."""
    formatted: Dict[str, str] = {}
    for field in TUNING_FIELDS:
        value = row.get(field)
        if value is None:
            formatted[field] = ""
        elif isinstance(value, float):
            formatted[field] = "" if math.isnan(value) else f"{value:.6f}"
        else:
            formatted[field] = str(value)
    return formatted


def _write_tuning_csv(rows: Sequence[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUNING_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in TUNING_FIELDS})


def _write_best_configs(best_configs: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(best_configs, indent=2), encoding="utf-8")


def build_tuning_config(
    model_type: str,
    index: int,
    hyperparameters: Dict[str, Any],
    budget: Dict[str, Any],
    sample: bool,
    seed: int,
    saved_models_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    device: str,
    processed_dir: Path,
) -> Config:
    """Full Config for one tuning candidate."""
    data = Config().to_dict()
    data["processed_data_dir"] = str(processed_dir)
    for key, value in budget.items():
        if key == "block_size":  # ItemKNN-only knob, not a Config field
            continue
        data[key] = value
    data.update(hyperparameters)
    data["seed"] = int(seed)
    data["device"] = device
    data["saved_models_dir"] = str(saved_models_dir / "tuning")
    data["results_dir"] = str(results_dir / "tuning")
    data["figures_dir"] = str(figures_dir / "tuning")
    prefix = "sample_" if sample else ""
    data["experiment_name"] = f"{prefix}tune_{model_type}_{index:02d}"
    return Config.from_dict(data)


# ---------------------------------------------------------------------------
# Tuning loops
# ---------------------------------------------------------------------------
def tune_trainable_model(
    model_type: str,
    grid: List[Dict[str, Any]],
    budget: Dict[str, Any],
    dataset,
    *,
    sample: bool,
    seed: int,
    device: str,
    saved_models_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    processed_dir: Path,
    epochs_override: Optional[int] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Train/validate every candidate configuration of a trainable model."""
    rows: List[Dict[str, Any]] = []
    k = Config().top_k
    for index, hyperparameters in enumerate(grid):
        candidate_budget = dict(budget)
        if epochs_override is not None:
            candidate_budget["epochs"] = int(epochs_override)
        config = build_tuning_config(
            model_type,
            index,
            hyperparameters,
            candidate_budget,
            sample,
            seed,
            saved_models_dir,
            results_dir,
            figures_dir,
            device,
            processed_dir,
        )
        label = f"[{model_type} {index + 1}/{len(grid)}] {hyperparameters}"
        start = time.perf_counter()
        try:
            # Validation only at the last epoch during tuning (budget).
            result = train_bpr_model(
                model_type,
                config,
                dataset=dataset,
                validate_every=config.epochs,
                save_plots=False,
                verbose=False,
            )
            elapsed = time.perf_counter() - start
            row: Dict[str, Any] = {
                "model": model_type,
                "candidate_index": index,
                "status": "ok",
                "valid_recall": float(result["best_valid_recall"]),
                "valid_ndcg": float(result["best_valid_ndcg"]),
                "k": config.top_k,
                "n_users": sum(1 for items in dataset.valid.values() if items),
                "best_epoch": result["best_epoch"],
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "samples_per_user": config.samples_per_user,
                "lr": config.lr,
                "weight_decay": config.weight_decay,
                "train_seconds": elapsed,
                "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
                "experiment_name": config.experiment_name,
                "checkpoint_path": result["checkpoint_path"],
                "error": "",
            }
            if verbose:
                print(
                    f"{label} -> valid Recall@{k}: {row['valid_recall']:.4f} | "
                    f"valid NDCG@{k}: {row['valid_ndcg']:.4f} | {elapsed:.1f}s"
                )
        except Exception as exc:  # noqa: BLE001 - report failures, never invent scores
            elapsed = time.perf_counter() - start
            row = {
                "model": model_type,
                "candidate_index": index,
                "status": "error",
                "valid_recall": float("nan"),
                "valid_ndcg": float("nan"),
                "k": config.top_k,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "samples_per_user": config.samples_per_user,
                "lr": config.lr,
                "weight_decay": config.weight_decay,
                "train_seconds": elapsed,
                "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
                "experiment_name": config.experiment_name,
                "checkpoint_path": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
            if verbose:
                print(f"{label} -> FAILED: {row['error']}")
                traceback.print_exc()
        rows.append(row)
    return rows


def tune_item_knn(
    grid: List[Dict[str, Any]],
    budget: Dict[str, Any],
    dataset,
    *,
    sample: bool,
    seed: int,
    device: str,
    saved_models_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    processed_dir: Path,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Fit ItemKNN once with the largest K and validate every K candidate."""
    rows: List[Dict[str, Any]] = []
    base_config = build_tuning_config(
        "item_knn",
        0,
        {},
        budget,
        sample,
        seed,
        saved_models_dir,
        results_dir,
        figures_dir,
        device,
        processed_dir,
    )
    k_cut = base_config.top_k
    block_size = int(budget.get("block_size", 1024))
    num_users, num_items = dataset.num_users, dataset.num_items

    ks = sorted(
        int(hp.get("knn_k_neighbors", base_config.knn_k_neighbors)) for hp in grid
    )
    if not ks:
        return rows
    max_k = ks[-1]

    # Similarity construction uses the training split only.
    start = time.perf_counter()
    try:
        base_model = ItemKNN(k_neighbors=max_k, similarity=base_config.knn_similarity)
        base_model.fit(
            dataset.train,
            num_users=num_users,
            num_items=num_items,
            block_size=block_size,
            verbose=verbose,
        )
        fit_seconds = time.perf_counter() - start
        history_matrix = build_interaction_matrix(dataset.train, num_users, num_items)
    except Exception as exc:  # noqa: BLE001
        fit_seconds = time.perf_counter() - start
        error = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"[item_knn] similarity construction FAILED: {error}")
            traceback.print_exc()
        for index, hyperparameters in enumerate(grid):
            rows.append(
                {
                    "model": "item_knn",
                    "candidate_index": index,
                    "status": "error",
                    "valid_recall": float("nan"),
                    "valid_ndcg": float("nan"),
                    "k": k_cut,
                    "train_seconds": fit_seconds,
                    "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
                    "experiment_name": base_config.experiment_name,
                    "checkpoint_path": "",
                    "error": error,
                }
            )
        return rows

    if verbose:
        print(
            f"[item_knn] built top-{max_k} cosine similarity matrix from training "
            f"interactions in {fit_seconds:.1f}s"
        )

    for index, hyperparameters in enumerate(grid):
        k_neighbors = int(hyperparameters.get("knn_k_neighbors", max_k))
        label = f"[item_knn {index + 1}/{len(grid)}] {hyperparameters}"
        start = time.perf_counter()
        try:
            model = base_model if k_neighbors == max_k else base_model.truncate(k_neighbors)
            metrics = evaluate_ranking(
                item_knn_scorer(model, history_matrix),
                targets=dataset.valid,
                history=dataset.train,
                num_items=num_items,
                k=k_cut,
                batch_size=base_config.eval_batch_size,
                num_users=num_users,
            )
            elapsed = time.perf_counter() - start
            row: Dict[str, Any] = {
                "model": "item_knn",
                "candidate_index": index,
                "status": "ok",
                "valid_recall": float(metrics["recall"]),
                "valid_ndcg": float(metrics["ndcg"]),
                "k": k_cut,
                "n_users": metrics["n_users"],
                "train_seconds": elapsed,
                "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
                "experiment_name": f"{base_config.experiment_name.rsplit('_', 1)[0]}_{index:02d}",
                "checkpoint_path": "",
                "error": "",
            }
            if verbose:
                print(
                    f"{label} -> valid Recall@{k_cut}: {row['valid_recall']:.4f} | "
                    f"valid NDCG@{k_cut}: {row['valid_ndcg']:.4f} | {elapsed:.1f}s"
                )
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - start
            row = {
                "model": "item_knn",
                "candidate_index": index,
                "status": "error",
                "valid_recall": float("nan"),
                "valid_ndcg": float("nan"),
                "k": k_cut,
                "train_seconds": elapsed,
                "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
                "experiment_name": "",
                "checkpoint_path": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
            if verbose:
                print(f"{label} -> FAILED: {row['error']}")
                traceback.print_exc()
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune LightGCN, MF-BPR, NGCF and ItemKNN on the validation split "
            "(full-ranking Recall@20 / NDCG@20)."
        )
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use the synthetic sample dataset instead of Amazon-Book.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(ALL_MODELS),
        default=list(ALL_MODELS),
        help="Algorithms to tune (default: all four).",
    )
    parser.add_argument(
        "--grid",
        metavar="FILE",
        default=None,
        help="Optional JSON file overriding the default search grid, e.g. "
        '{"lightgcn": [{"embedding_dim": 64, "lr": 0.001}]}.',
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default 42).")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the tuning epochs for the trainable models.",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Processed dataset directory (default: dataset/processed/amazon-book, "
        "or dataset/processed/sample with --sample).",
    )
    parser.add_argument("--saved-models-dir", default=str(DEFAULT_SAVED_MODELS_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--figures-dir", default=str(DEFAULT_FIGURES_DIR))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    sample = bool(args.sample)
    prefix = "sample_" if sample else ""
    saved_models_dir = Path(args.saved_models_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    seed = 42 if args.seed is None else int(args.seed)

    grid: Dict[str, List[Dict[str, Any]]] = {
        model: [dict(hp) for hp in candidates] for model, candidates in DEFAULT_GRID.items()
    }
    if args.grid:
        custom = json.loads(Path(args.grid).read_text(encoding="utf-8"))
        if not isinstance(custom, dict):
            raise ValueError("--grid file must contain a JSON object: model -> list of configs")
        for model, candidates in custom.items():
            if model not in ALL_MODELS:
                raise ValueError(f"Unknown model in grid file: {model!r}")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"Grid for {model!r} must be a non-empty list of objects")
            grid[model] = [dict(hp) for hp in candidates]

    budget_table = SAMPLE_BUDGET if sample else TUNING_BUDGET

    if args.processed_dir:
        processed_dir = Path(args.processed_dir)
    else:
        processed_dir = SAMPLE_PROCESSED_DIR if sample else Config().processed_data_dir
    dataset = load_processed_dataset(processed_dir)
    print(
        f"Tuning dataset: {processed_dir} | users={dataset.num_users:,} "
        f"items={dataset.num_items:,} | train/valid/test interactions: "
        f"{dataset.interaction_counts()['train']:,}/"
        f"{dataset.interaction_counts()['valid']:,}/"
        f"{dataset.interaction_counts()['test']:,}"
    )

    results_path = results_dir / f"{prefix}tuning_results.csv"
    best_path = results_dir / f"{prefix}best_configs.json"

    # Resume support: keep rows / selections of algorithms not re-tuned now.
    existing_rows: List[Dict[str, str]] = []
    if results_path.exists():
        with results_path.open("r", encoding="utf-8", newline="") as handle:
            existing_rows = [dict(row) for row in csv.DictReader(handle)]
    best_configs: Dict[str, Any] = {}
    if best_path.exists():
        try:
            loaded = json.loads(best_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                best_configs = {k: v for k, v in loaded.items() if k != "_meta"}
        except json.JSONDecodeError:
            best_configs = {}

    started_at = datetime.now().isoformat(timespec="seconds")
    for model_type in args.models:
        print(f"\n=== Tuning {model_type} ({len(grid[model_type])} candidates) ===")
        start = time.perf_counter()
        if model_type in TRAINABLE_MODELS:
            rows = tune_trainable_model(
                model_type,
                grid[model_type],
                budget_table[model_type],
                dataset,
                sample=sample,
                seed=seed,
                device=args.device,
                saved_models_dir=saved_models_dir,
                results_dir=results_dir,
                figures_dir=figures_dir,
                processed_dir=processed_dir,
                epochs_override=args.epochs,
                verbose=True,
            )
        else:
            rows = tune_item_knn(
                grid[model_type],
                budget_table[model_type],
                dataset,
                sample=sample,
                seed=seed,
                device=args.device,
                saved_models_dir=saved_models_dir,
                results_dir=results_dir,
                figures_dir=figures_dir,
                processed_dir=processed_dir,
                verbose=True,
            )
        model_seconds = time.perf_counter() - start

        # Replace this model's rows, keep the other models' rows.
        existing_rows = [r for r in existing_rows if r.get("model") != model_type]
        existing_rows.extend(_format_row(r) for r in rows)
        _write_tuning_csv(existing_rows, results_path)

        ok_rows = [r for r in rows if r["status"] == "ok"]
        if ok_rows:
            best = max(ok_rows, key=lambda r: (r["valid_recall"], r["valid_ndcg"]))
            best_configs[model_type] = {
                "model_type": model_type,
                "status": "ok",
                "hyperparameters": json.loads(best["hyperparameters"]),
                "tuning_budget": {
                    k: v for k, v in budget_table[model_type].items() if k != "block_size"
                },
                "valid_recall": float(best["valid_recall"]),
                "valid_ndcg": float(best["valid_ndcg"]),
                "k": int(best["k"]),
                "candidate_index": int(best["candidate_index"]),
                "experiment": best["experiment_name"],
                "checkpoint_path": best["checkpoint_path"],
                "tuning_seconds": model_seconds,
                "error": None,
            }
            print(
                f"Selected {model_type}: {best_configs[model_type]['hyperparameters']} | "
                f"valid Recall@{best_configs[model_type]['k']}: "
                f"{best_configs[model_type]['valid_recall']:.4f} | "
                f"valid NDCG@{best_configs[model_type]['k']}: "
                f"{best_configs[model_type]['valid_ndcg']:.4f}"
            )
        else:
            error = rows[-1]["error"] if rows else "no candidates"
            best_configs[model_type] = {
                "model_type": model_type,
                "status": "error",
                "hyperparameters": None,
                "error": error,
            }
            print(f"No successful candidate for {model_type}: {error}")

        best_configs["_meta"] = {
            "dataset": "sample" if sample else "amazon-book",
            "processed_data_dir": str(processed_dir),
            "num_users": int(dataset.num_users),
            "num_items": int(dataset.num_items),
            "top_k": int(Config().top_k),
            "selection_rule": "max validation Recall@K, validation NDCG@K as tie-break",
            "test_split_used": False,
            "seed": seed,
            "started_at": started_at,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "tuning_results_csv": str(results_path),
        }
        _write_best_configs(best_configs, best_path)
        print(f"Updated {results_path} and {best_path}")

    print("\nTuning finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
