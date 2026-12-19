#!/usr/bin/env python
"""Run the final LightGCN vs MF-BPR vs ItemKNN vs NGCF comparison.

Fair-comparison protocol
------------------------
* All four algorithms use the same processed dataset, id mappings,
  train/validation/test splits and candidate item set.
* Hyperparameters come from ``experiments/results/best_configs.json``
  (selected on the validation split by ``experiments/tune_models.py``).
* Each algorithm is fitted on the **training** split only:
  graph models propagate over the training graph, MF-BPR samples negatives
  from non-training items, ItemKNN builds similarities from training
  interactions only.
* Validation metrics (reported per epoch during training for the trainable
  models) are used only for model selection / diagnostics.
* The **test split is used only once**, for the final evaluation of the
  saved best checkpoint, through the shared full-ranking evaluator
  (:func:`recommendation.evaluation.evaluate_ranking`) with the same
  history masking and the same Recall@20 / NDCG@20 code for every algorithm.

Outputs (``experiments/results`` unless overridden):
    comparison_results.csv     - one row per algorithm (test + validation)
    comparison_table.md        - Algorithm | Recall@20 | NDCG@20
    <algorithm>_test_results.csv / _valid_results.csv (via checkpoint eval)
    <algorithm>_history.csv, <algorithm>_config.json (per run)
Checkpoints: ``saved_models/<algorithm>_best.pt``.
Figures (``experiments/figures``):
    comparison_recall_at_20.png, comparison_ndcg_at_20.png,
    comparison_training_loss.png, comparison_validation_recall.png,
    comparison_validation_ndcg.png

Usage
-----
    python experiments/run_comparison.py
    python experiments/run_comparison.py --sample
    python experiments/run_comparison.py --models lightgcn mf_bpr
    python experiments/run_comparison.py --skip-train      # re-evaluate saved checkpoints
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
    DISPLAY_NAMES,
    fit_item_knn,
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
from recommendation.evaluation.checkpoint_eval import (  # noqa: E402
    evaluate_algorithm_checkpoint,
)
from recommendation.visualization import (  # noqa: E402
    plot_bar_comparison,
    plot_hyperparameter_comparison,
)

# Final training budgets. The selected hyperparameters (embedding_dim,
# n_layers, ngcf_dropout, knn_k_neighbors) come from best_configs.json; these
# are the shared training knobs for the final runs.
FINAL_TRAINING: Dict[str, Dict[str, Any]] = {
    "lightgcn": {
        "epochs": 20,
        "batch_size": 32768,
        "samples_per_user": 4,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "n_layers": 3,
        "eval_batch_size": 256,
    },
    "mf_bpr": {
        "epochs": 20,
        "batch_size": 8192,
        # Same number of sampled (u, +, -) triples per user per epoch as the
        # graph models (they need the larger batch only for propagation cost).
        "samples_per_user": 4,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "eval_batch_size": 256,
    },
    "ngcf": {
        "epochs": 15,
        "batch_size": 32768,
        "samples_per_user": 4,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "ngcf_dropout": 0.1,
        "eval_batch_size": 256,
    },
    "item_knn": {"block_size": 1024, "eval_batch_size": 256},
}

SAMPLE_FINAL_TRAINING: Dict[str, Dict[str, Any]] = {
    "lightgcn": {
        "epochs": 5,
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
        "epochs": 5,
        "batch_size": 128,
        "samples_per_user": 2,
        "lr": 0.01,
        "weight_decay": 1e-4,
        "ngcf_dropout": 0.1,
    },
    "item_knn": {"block_size": 256},
}

RESULT_FIELDS = [
    "algorithm",
    "display_name",
    "recall_at_20",
    "ndcg_at_20",
    "validation_recall_at_20",
    "validation_ndcg_at_20",
    "k",
    "n_users",
    "best_epoch",
    "train_seconds",
    "status",
    "error",
    "hyperparameters",
    "experiment_name",
    "checkpoint_path",
    "history_csv_path",
    "test_results_csv",
    "valid_results_csv",
]

#: Colors kept identical between figures.
ALGORITHM_COLORS = {
    "lightgcn": "#1f77b4",
    "mf_bpr": "#ff7f0e",
    "item_knn": "#2ca02c",
    "ngcf": "#d62728",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_final_config(
    model_type: str,
    best_entry: Dict[str, Any],
    final_budget: Dict[str, Any],
    *,
    sample: bool,
    seed: int,
    device: str,
    saved_models_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    processed_dir: Path,
    epochs_override: Optional[int] = None,
) -> Config:
    data = Config().to_dict()
    data["processed_data_dir"] = str(processed_dir)
    for key, value in final_budget.items():
        if key == "block_size":  # ItemKNN fit-time knob, not a Config field
            continue
        data[key] = value
    if epochs_override is not None and model_type != "item_knn":
        data["epochs"] = int(epochs_override)
    data.update(best_entry.get("hyperparameters") or {})
    data["seed"] = int(seed)
    data["device"] = device
    data["saved_models_dir"] = str(saved_models_dir)
    data["results_dir"] = str(results_dir)
    data["figures_dir"] = str(figures_dir)
    data["experiment_name"] = f"{'sample_' if sample else ''}{model_type}"
    return Config.from_dict(data)


def _format_csv_row(row: Dict[str, Any]) -> Dict[str, str]:
    formatted: Dict[str, str] = {}
    for field in RESULT_FIELDS:
        value = row.get(field)
        if value is None:
            formatted[field] = ""
        elif isinstance(value, float):
            formatted[field] = "" if math.isnan(value) else f"{value:.6f}"
        else:
            formatted[field] = str(value)
    return formatted


def _write_results_csv(rows: Sequence[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in RESULT_FIELDS})


def _load_existing_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_markdown_table(
    rows: Sequence[Dict[str, str]],
    path: Path,
    *,
    dataset_name: str,
    k: int,
    updated_at: str,
) -> None:
    lines = [
        "# Algorithm comparison results",
        "",
        f"Dataset: {dataset_name} | full-ranking evaluation (all items, "
        f"known history masked) | top-K = {k} | updated {updated_at}",
        "",
        "## Test split (final evaluation)",
        "",
        f"| Algorithm | Recall@{k} | NDCG@{k} |",
        "| --- | --- | --- |",
    ]
    errors: List[str] = []
    for row in rows:
        name = row.get("display_name") or row.get("algorithm", "")
        if row.get("status") == "ok":
            recall = float(row["recall_at_20"])
            ndcg = float(row["ndcg_at_20"])
            lines.append(f"| {name} | {recall:.4f} | {ndcg:.4f} |")
        else:
            lines.append(f"| {name} | — | — |")
            errors.append(f"- **{name}**: {row.get('error') or 'failed'}")

    lines += [
        "",
        "## Validation split (used for hyperparameter / model selection)",
        "",
        f"| Algorithm | Recall@{k} | NDCG@{k} |",
        "| --- | --- | --- |",
    ]
    for row in rows:
        name = row.get("display_name") or row.get("algorithm", "")
        if row.get("status") == "ok":
            lines.append(
                f"| {name} | {float(row['validation_recall_at_20']):.4f} | "
                f"{float(row['validation_ndcg_at_20']):.4f} |"
            )
        else:
            lines.append(f"| {name} | — | — |")

    if errors:
        lines += ["", "## Errors", ""] + errors

    lines += [
        "",
        "Test metrics are computed once from the saved best checkpoint with the "
        "shared evaluator (`recommendation.evaluation.evaluate_ranking`). "
        "Rows marked — failed or were not run; no score is reported for them.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _update_figures(
    result_rows: Sequence[Dict[str, str]],
    figures_dir: Path,
    k: int,
    prefix: str = "",
    verbose: bool = True,
) -> List[Path]:
    """Regenerate all comparison figures from the recorded result rows."""
    ordered = [r for r in result_rows if r.get("algorithm") in ALL_MODELS]
    ok_rows = [r for r in ordered if r.get("status") == "ok"]
    figure_paths: List[Path] = []
    if not ok_rows:
        return figure_paths

    labels = [r["display_name"] for r in ok_rows]
    colors = [ALGORITHM_COLORS.get(r["algorithm"], "#1f77b4") for r in ok_rows]

    figure_paths.append(
        plot_bar_comparison(
            labels,
            [float(r["recall_at_20"]) for r in ok_rows],
            title=f"Test Recall@{k} by Algorithm",
            ylabel=f"Recall@{k}",
            output_path=figures_dir / f"{prefix}comparison_recall_at_{k}.png",
            colors=colors,
        )
    )
    figure_paths.append(
        plot_bar_comparison(
            labels,
            [float(r["ndcg_at_20"]) for r in ok_rows],
            title=f"Test NDCG@{k} by Algorithm",
            ylabel=f"NDCG@{k}",
            output_path=figures_dir / f"{prefix}comparison_ndcg_at_{k}.png",
            colors=colors,
        )
    )

    # Training curves: only trainable algorithms have per-epoch histories.
    runs: Dict[str, str] = {}
    for row in ok_rows:
        history_path = row.get("history_csv_path")
        if row["algorithm"] != "item_knn" and history_path and Path(history_path).exists():
            runs[row["display_name"]] = history_path
    curve_specs = [
        ("train_loss", f"{prefix}comparison_training_loss.png"),
        ("valid_recall", f"{prefix}comparison_validation_recall.png"),
        ("valid_ndcg", f"{prefix}comparison_validation_ndcg.png"),
    ]
    for metric, filename in curve_specs:
        if not runs:
            break
        figure_paths.append(
            plot_hyperparameter_comparison(
                runs, figures_dir / filename, metric=metric, k=k
            )
        )

    if verbose:
        print("Saved comparison figures:")
        for path in figure_paths:
            print(f"  - {path}")
    return figure_paths


# ---------------------------------------------------------------------------
# Per-algorithm run
# ---------------------------------------------------------------------------
def run_algorithm(
    model_type: str,
    best_entry: Optional[Dict[str, Any]],
    *,
    final_budget: Dict[str, Any],
    dataset,
    sample: bool,
    seed: int,
    device: str,
    saved_models_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    processed_dir: Path,
    epochs_override: Optional[int],
    skip_train: bool,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train (or reuse) one algorithm, evaluate valid + test, return its row."""
    display = DISPLAY_NAMES[model_type]
    if not best_entry or best_entry.get("status") != "ok":
        message = "no tuned configuration found (run experiments/tune_models.py first)"
        if best_entry and best_entry.get("error"):
            message = f"tuning failed: {best_entry['error']}"
        return {
            "algorithm": model_type,
            "display_name": display,
            "k": 20,
            "status": "error",
            "error": message,
        }

    config = build_final_config(
        model_type,
        best_entry,
        final_budget,
        sample=sample,
        seed=seed,
        device=device,
        saved_models_dir=saved_models_dir,
        results_dir=results_dir,
        figures_dir=figures_dir,
        processed_dir=processed_dir,
        epochs_override=epochs_override,
    )
    checkpoint_path = config.checkpoint_path
    start = time.perf_counter()
    best_epoch: Optional[int] = None

    try:
        if skip_train and checkpoint_path.exists():
            if verbose:
                print(f"[{display}] --skip-train: reusing {checkpoint_path}")
        else:
            if model_type == "item_knn":
                result = fit_item_knn(
                    config,
                    dataset=dataset,
                    verbose=verbose,
                    block_size=int(final_budget.get("block_size", 1024)),
                )
                best_epoch = 0
            else:
                result = train_bpr_model(
                    model_type,
                    config,
                    dataset=dataset,
                    validate_every=1,
                    save_plots=True,
                    verbose=verbose,
                )
                best_epoch = int(result["best_epoch"])
        train_seconds = time.perf_counter() - start

        # Same checkpoint-evaluation code path for all four algorithms.
        valid_eval = evaluate_algorithm_checkpoint(
            config, model_type, split="valid", dataset=dataset, verbose=verbose
        )
        test_eval = evaluate_algorithm_checkpoint(
            config, model_type, split="test", dataset=dataset, verbose=verbose
        )
        if best_epoch is None:
            best_epoch = valid_eval.get("checkpoint_epoch")
            if best_epoch is None:
                best_epoch = 0

        return {
            "algorithm": model_type,
            "display_name": display,
            "recall_at_20": float(test_eval["recall"]),
            "ndcg_at_20": float(test_eval["ndcg"]),
            "validation_recall_at_20": float(valid_eval["recall"]),
            "validation_ndcg_at_20": float(valid_eval["ndcg"]),
            "k": int(test_eval["k"]),
            "n_users": int(test_eval["n_users"]),
            "best_epoch": best_epoch,
            "train_seconds": train_seconds,
            "status": "ok",
            "error": "",
            "hyperparameters": json.dumps(best_entry.get("hyperparameters") or {}, sort_keys=True),
            "experiment_name": config.experiment_name,
            "checkpoint_path": str(checkpoint_path),
            "history_csv_path": (
                "" if model_type == "item_knn" else str(config.history_csv_path)
            ),
            "test_results_csv": test_eval["csv_path"],
            "valid_results_csv": valid_eval["csv_path"],
        }
    except Exception as exc:  # noqa: BLE001 - report failures, never invent scores
        elapsed = time.perf_counter() - start
        error = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"[{display}] FAILED: {error}")
            traceback.print_exc()
        return {
            "algorithm": model_type,
            "display_name": display,
            "k": 20,
            "train_seconds": elapsed,
            "status": "error",
            "error": error,
            "hyperparameters": json.dumps(best_entry.get("hyperparameters") or {}, sort_keys=True),
            "experiment_name": config.experiment_name,
            "checkpoint_path": str(checkpoint_path),
            "history_csv_path": (
                "" if model_type == "item_knn" else str(config.history_csv_path)
            ),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the tuned LightGCN, MF-BPR, ItemKNN and NGCF models on the "
            "training split, evaluate on validation and test, save results, "
            "tables and figures."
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
        help="Algorithms to run (default: all four, in canonical order).",
    )
    parser.add_argument(
        "--best-configs",
        metavar="FILE",
        default=None,
        help="best_configs.json written by tune_models.py "
        "(default experiments/results/[sample_]best_configs.json).",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default 42).")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the final training epochs of the trainable models.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse existing checkpoints and only re-run the evaluation.",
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
    dataset_name = "sample (synthetic)" if sample else "amazon-book"
    saved_models_dir = Path(args.saved_models_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    seed = 42 if args.seed is None else int(args.seed)

    if args.processed_dir:
        processed_dir = Path(args.processed_dir)
    else:
        processed_dir = SAMPLE_PROCESSED_DIR if sample else Config().processed_data_dir
    dataset = load_processed_dataset(processed_dir)
    k = int(Config().top_k)

    best_path = (
        Path(args.best_configs)
        if args.best_configs
        else results_dir / f"{prefix}best_configs.json"
    )
    if not best_path.exists():
        print(
            f"Error: tuned configurations not found at {best_path}. "
            "Run 'python experiments/tune_models.py"
            + (" --sample" if sample else "")
            + "' first."
        )
        return 1
    best_configs = json.loads(best_path.read_text(encoding="utf-8"))

    budget_table = SAMPLE_FINAL_TRAINING if sample else FINAL_TRAINING
    results_csv = results_dir / f"{prefix}comparison_results.csv"
    table_md = results_dir / f"{prefix}comparison_table.md"

    # Canonical algorithm order; resume support keeps rows of other models.
    ordered_models = [m for m in ALL_MODELS if m in args.models]
    existing_rows = _load_existing_rows(results_csv)
    rows_by_model: Dict[str, Dict[str, str]] = {
        r["algorithm"]: r for r in existing_rows if r.get("algorithm")
    }

    for model_type in ordered_models:
        print(f"\n=== {DISPLAY_NAMES[model_type]} ===")
        row = run_algorithm(
            model_type,
            best_configs.get(model_type),
            final_budget=budget_table[model_type],
            dataset=dataset,
            sample=sample,
            seed=seed,
            device=args.device,
            saved_models_dir=saved_models_dir,
            results_dir=results_dir,
            figures_dir=figures_dir,
            processed_dir=processed_dir,
            epochs_override=args.epochs,
            skip_train=bool(args.skip_train),
            verbose=True,
        )
        rows_by_model[model_type] = _format_csv_row(row)

        ordered_rows = [rows_by_model[m] for m in ALL_MODELS if m in rows_by_model]
        _write_results_csv(ordered_rows, results_csv)
        updated_at = datetime.now().isoformat(timespec="seconds")
        _write_markdown_table(
            ordered_rows, table_md, dataset_name=dataset_name, k=k, updated_at=updated_at
        )
        if row.get("status") == "ok":
            print(
                f"{row['display_name']}: test Recall@{k} {row['recall_at_20']:.4f} | "
                f"test NDCG@{k} {row['ndcg_at_20']:.4f} | "
                f"valid Recall@{k} {row['validation_recall_at_20']:.4f} | "
                f"valid NDCG@{k} {row['validation_ndcg_at_20']:.4f}"
            )
        else:
            print(f"{row['display_name']}: FAILED - {row['error']}")

    final_rows = [rows_by_model[m] for m in ALL_MODELS if m in rows_by_model]
    _write_results_csv(final_rows, results_csv)
    print(f"\nSaved results CSV : {results_csv}")
    print(f"Saved results table: {table_md}")
    figure_paths = _update_figures(final_rows, figures_dir, k=k, prefix=prefix, verbose=True)

    # Exit status: non-zero only when a requested algorithm failed.
    failed = [
        r["algorithm"] for r in final_rows
        if r["algorithm"] in ordered_models and r.get("status") != "ok"
    ]
    if failed:
        print(f"Failed algorithms: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
