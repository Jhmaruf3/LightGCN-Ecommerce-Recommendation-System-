#!/usr/bin/env python
"""Command line interface for the LightGCN recommendation engine (Milestone 1).

Commands
--------
    python main.py preprocess   Clean, map and split the raw dataset.
    python main.py train        Train LightGCN and save the best checkpoint.
    python main.py evaluate     Evaluate a checkpoint on validation/test.
    python main.py recommend    Top-N recommendations for one user.
    python main.py compare      Plot a metric comparison across runs.

Use ``--sample`` on any command to work with the small synthetic sample
dataset (dataset/sample) instead of the real Amazon-Book dataset.
Use ``--config FILE`` to load hyperparameters from a JSON file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence

from recommendation.config import Config
from recommendation.evaluate import evaluate_checkpoint
from recommendation.preprocessing import preprocess_dataset
from recommendation.recommend import recommend_for_user
from recommendation.train import train_model
from recommendation.visualization import plot_hyperparameter_comparison

# CLI argument name -> Config field name (only applied when explicitly given).
_ARG_TO_FIELD = {
    "raw_dir": "raw_data_dir",
    "processed_dir": "processed_data_dir",
    "saved_models_dir": "saved_models_dir",
    "results_dir": "results_dir",
    "figures_dir": "figures_dir",
    "validation_ratio": "validation_ratio",
    "min_user_interactions": "min_user_interactions",
    "min_item_interactions": "min_item_interactions",
    "seed": "seed",
    "embedding_dim": "embedding_dim",
    "n_layers": "n_layers",
    "lr": "lr",
    "weight_decay": "weight_decay",
    "batch_size": "batch_size",
    "epochs": "epochs",
    "early_stopping_patience": "early_stopping_patience",
    "top_k": "top_k",
    "eval_batch_size": "eval_batch_size",
    "device": "device",
    "experiment_name": "experiment_name",
}


def build_config(args: argparse.Namespace) -> Config:
    """Resolve the effective configuration: defaults < JSON file < CLI flags."""
    config_file = getattr(args, "config", None)
    config = Config.from_json(config_file) if config_file else Config()

    # --sample switches to the synthetic sample dataset paths.
    if getattr(args, "sample", False):
        config.apply_sample_paths()
        if getattr(args, "experiment_name", None) is None and config.experiment_name == "lightgcn":
            config.experiment_name = "sample_lightgcn"

    overrides: Dict[str, object] = {}
    for arg_name, field_name in _ARG_TO_FIELD.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            overrides[field_name] = value

    if overrides:
        data = config.to_dict()
        data.update(overrides)
        config = Config.from_dict(data)

    return config


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use the synthetic sample dataset in dataset/sample instead of Amazon-Book.",
    )
    parser.add_argument(
        "--config",
        metavar="FILE",
        help="JSON configuration file overriding the defaults (see experiments/configs/default.json).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=None,
        help="Compute device (default: auto -> CUDA if available, else CPU).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")


def _add_path_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-dir", default=None, help="Raw dataset directory.")
    parser.add_argument("--processed-dir", default=None, help="Processed dataset directory.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Offline LightGCN recommendation engine (graduation thesis milestone 1).",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ------------------------------------------------------------------
    # preprocess
    # ------------------------------------------------------------------
    pre = subparsers.add_parser(
        "preprocess",
        help="Clean, map and split the raw dataset into processed files.",
    )
    _add_common_options(pre)
    _add_path_options(pre)
    pre.add_argument("--validation-ratio", type=float, default=None,
                     help="Per-user fraction of training items held out for validation (default 0.10).")
    pre.add_argument("--min-user-interactions", type=int, default=None,
                     help="Minimum training interactions per user (k-core filtering).")
    pre.add_argument("--min-item-interactions", type=int, default=None,
                     help="Minimum training interactions per item (k-core filtering).")

    def _run_preprocess(args: argparse.Namespace) -> int:
        config = build_config(args)
        preprocess_dataset(
            config.raw_data_dir,
            config.processed_data_dir,
            validation_ratio=config.validation_ratio,
            min_user_interactions=config.min_user_interactions,
            min_item_interactions=config.min_item_interactions,
            seed=config.seed,
            verbose=True,
        )
        return 0

    pre.set_defaults(func=_run_preprocess)

    # ------------------------------------------------------------------
    # train
    # ------------------------------------------------------------------
    trn = subparsers.add_parser(
        "train",
        help="Train LightGCN with BPR and save the best checkpoint + plots.",
    )
    _add_common_options(trn)
    _add_path_options(trn)
    trn.add_argument("--saved-models-dir", default=None, help="Directory for model checkpoints.")
    trn.add_argument("--results-dir", default=None, help="Directory for CSV results.")
    trn.add_argument("--figures-dir", default=None, help="Directory for training figures.")
    trn.add_argument("--experiment-name", default=None,
                     help="Name prefix for checkpoint/results/figures (default 'lightgcn').")
    trn.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    trn.add_argument("--embedding-dim", type=int, default=None, help="Embedding dimension (default 64).")
    trn.add_argument("--n-layers", type=int, default=None, help="Number of propagation layers (default 3).")
    trn.add_argument("--lr", type=float, default=None, help="Adam learning rate (default 0.001).")
    trn.add_argument("--weight-decay", type=float, default=None,
                     help="L2 regularization coefficient on layer-0 embeddings.")
    trn.add_argument("--batch-size", type=int, default=None, help="Mini-batch size (users per batch).")
    trn.add_argument("--eval-batch-size", type=int, default=None,
                     help="Users per evaluation batch (memory control).")
    trn.add_argument("--early-stopping-patience", type=int, default=None,
                     help="Stop after this many epochs without validation improvement (optional).")
    trn.add_argument("--top-k", type=int, default=None, help="Evaluation cut-off K (default 20).")

    def _run_train(args: argparse.Namespace) -> int:
        config = build_config(args)
        train_model(config, verbose=True)
        return 0

    trn.set_defaults(func=_run_train)

    # ------------------------------------------------------------------
    # evaluate
    # ------------------------------------------------------------------
    ev = subparsers.add_parser(
        "evaluate",
        help="Evaluate a saved checkpoint on the validation or test split.",
    )
    _add_common_options(ev)
    _add_path_options(ev)
    ev.add_argument("--saved-models-dir", default=None, help="Directory containing model checkpoints.")
    ev.add_argument("--results-dir", default=None, help="Directory for the CSV results.")
    ev.add_argument("--experiment-name", default=None,
                    help="Experiment name used for the results CSV filename.")
    ev.add_argument("--checkpoint", default=None,
                    help="Checkpoint path (default saved_models/<experiment>_best.pt).")
    ev.add_argument("--split", choices=["valid", "test"], default="test",
                    help="Which split to evaluate (default test).")
    ev.add_argument("--top-k", type=int, default=None, help="Evaluation cut-off K (default 20).")
    ev.add_argument("--eval-batch-size", type=int, default=None,
                    help="Users per evaluation batch (memory control).")

    def _run_evaluate(args: argparse.Namespace) -> int:
        config = build_config(args)
        evaluate_checkpoint(config, split=args.split, checkpoint_path=args.checkpoint, verbose=True)
        return 0

    ev.set_defaults(func=_run_evaluate)

    # ------------------------------------------------------------------
    # recommend
    # ------------------------------------------------------------------
    rec = subparsers.add_parser(
        "recommend",
        help="Generate top-N item recommendations for one user.",
    )
    _add_common_options(rec)
    _add_path_options(rec)
    rec.add_argument("--saved-models-dir", default=None, help="Directory containing model checkpoints.")
    rec.add_argument("--experiment-name", default=None,
                     help="Experiment name used for the default checkpoint filename.")
    rec.add_argument("--user", type=int, required=True, help="Internal (processed) user id.")
    rec.add_argument("--topk", type=int, default=10, help="Number of items to recommend (default 10).")
    rec.add_argument("--checkpoint", default=None,
                     help="Checkpoint path (default saved_models/<experiment>_best.pt).")

    def _run_recommend(args: argparse.Namespace) -> int:
        config = build_config(args)
        recommend_for_user(
            config,
            user_id=args.user,
            top_k=args.topk,
            checkpoint_path=args.checkpoint,
            verbose=True,
        )
        return 0

    rec.set_defaults(func=_run_recommend)

    # ------------------------------------------------------------------
    # compare (hyperparameter comparison plots)
    # ------------------------------------------------------------------
    cmp_parser = subparsers.add_parser(
        "compare",
        help="Plot a metric comparison across multiple training runs.",
    )
    cmp_parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        metavar="LABEL=HISTORY_CSV",
        help="Run label and history CSV path, e.g. dim64=experiments/results/run_a_history.csv",
    )
    cmp_parser.add_argument(
        "--output",
        default="experiments/figures/hyperparameter_comparison.png",
        help="Destination PNG file.",
    )
    cmp_parser.add_argument(
        "--metric",
        choices=["valid_recall", "valid_ndcg", "train_loss"],
        default="valid_recall",
        help="Metric to compare (default valid_recall).",
    )
    cmp_parser.add_argument("--k", type=int, default=20, help="Cut-off shown in the title.")

    def _run_compare(args: argparse.Namespace) -> int:
        runs: Dict[str, Path] = {}
        for entry in args.runs:
            if "=" not in entry:
                raise ValueError(
                    "--runs entries must look like LABEL=path/to/history.csv"
                )
            label, csv_path = entry.split("=", 1)
            runs[label.strip()] = Path(csv_path.strip())
        output = Path(args.output)
        if not output.is_absolute():
            output = Path(__file__).resolve().parent / output
        result = plot_hyperparameter_comparison(
            runs, output, metric=args.metric, k=args.k
        )
        print(f"Saved comparison figure to {result}")
        return 0

    cmp_parser.set_defaults(func=_run_compare)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "func"):
        parser.print_help()
        return 0

    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
