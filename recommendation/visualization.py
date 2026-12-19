"""Matplotlib visualization for training diagnostics and comparisons.

All figures are written to ``experiments/figures`` by default with clear
titles, axis labels and legends.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")  # headless backend: figures are saved, never shown
import matplotlib.pyplot as plt  # noqa: E402


def _plot_curve(
    epochs: Sequence[int],
    values: Sequence[float],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    label: str,
    output_path: Path,
    color: Optional[str] = None,
) -> Path:
    """Plot a single curve with title, axis labels, grid and legend."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(
        epochs,
        values,
        marker="o",
        markersize=3,
        linewidth=1.5,
        color=color,
        label=label,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_training_loss(
    epochs: Sequence[int], losses: Sequence[float], output_path: Path
) -> Path:
    """Plot training loss per epoch."""
    return _plot_curve(
        epochs,
        losses,
        title="Training Loss per Epoch",
        xlabel="Epoch",
        ylabel="BPR Loss",
        label="Training loss",
        output_path=output_path,
        color="#1f77b4",
    )


def plot_validation_metric(
    epochs: Sequence[int],
    values: Sequence[float],
    metric_name: str,
    output_path: Path,
) -> Path:
    """Plot a validation metric (e.g. 'Recall@20') per epoch."""
    return _plot_curve(
        epochs,
        values,
        title=f"Validation {metric_name} per Epoch",
        xlabel="Epoch",
        ylabel=metric_name,
        label=f"Validation {metric_name}",
        output_path=output_path,
        color="#2ca02c",
    )


def plot_training_curves(
    history: Sequence[Mapping[str, float]],
    output_dir: Path,
    prefix: str = "lightgcn",
    k: int = 20,
) -> List[Path]:
    """Generate the three standard training/validation figures.

    Args:
        history: Per-epoch rows with keys ``epoch``, ``train_loss``,
            ``valid_recall`` and ``valid_ndcg``.
        output_dir: Directory for the PNG files.
        prefix: Filename prefix (usually the experiment name).
        k: Cut-off used in the metric labels.

    Returns:
        Paths of the generated figures.
    """
    if not history:
        raise ValueError("history is empty; nothing to plot")

    output_dir = Path(output_dir)
    epochs = [int(row["epoch"]) for row in history]
    paths = [
        plot_training_loss(
            epochs,
            [float(row["train_loss"]) for row in history],
            output_dir / f"{prefix}_training_loss.png",
        ),
        plot_validation_metric(
            epochs,
            [float(row["valid_recall"]) for row in history],
            f"Recall@{k}",
            output_dir / f"{prefix}_validation_recall.png",
        ),
        plot_validation_metric(
            epochs,
            [float(row["valid_ndcg"]) for row in history],
            f"NDCG@{k}",
            output_dir / f"{prefix}_validation_ndcg.png",
        ),
    ]
    return paths


def plot_bar_comparison(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    ylabel: str,
    output_path: Path,
    colors: Optional[Sequence[str]] = None,
    xlabel: str = "Algorithm",
) -> Path:
    """Bar chart comparing one metric across algorithms (value labels on top)."""
    if len(labels) != len(values):
        raise ValueError("labels and values must have the same length")
    if not labels:
        raise ValueError("labels must contain at least one entry")
    if colors is not None and len(colors) != len(labels):
        raise ValueError("colors must have the same length as labels")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    positions = list(range(len(labels)))
    bars = ax.bar(
        positions,
        [float(v) for v in values],
        width=0.6,
        color=list(colors) if colors is not None else "#1f77b4",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(list(labels))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    top = max(float(v) for v in values)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            float(value),
            f"{float(value):.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, (top if top > 0 else 1.0) * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _read_history_csv(path: Union[str, Path]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({key: float(value) for key, value in row.items()})
    return rows


def plot_hyperparameter_comparison(
    runs: Mapping[str, Union[str, Path]],
    output_path: Path,
    metric: str = "valid_recall",
    k: int = 20,
) -> Path:
    """Compare one validation metric across multiple training runs.

    Args:
        runs: ``label -> history CSV path`` mapping (CSV files written by
            :func:`recommendation.train.save_history_csv`).
        output_path: Destination PNG file.
        metric: History column to compare (``valid_recall``, ``valid_ndcg``
            or ``train_loss``).
        k: Cut-off shown in the title for metric columns.

    Returns:
        Path of the saved figure.
    """
    valid_metrics = {"valid_recall", "valid_ndcg", "train_loss"}
    if metric not in valid_metrics:
        raise ValueError(f"metric must be one of {sorted(valid_metrics)}")
    if not runs:
        raise ValueError("runs must contain at least one 'label=history.csv' entry")

    pretty = {
        "valid_recall": f"Validation Recall@{k}",
        "valid_ndcg": f"Validation NDCG@{k}",
        "train_loss": "Training Loss",
    }[metric]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for label, csv_path in runs.items():
        history = _read_history_csv(csv_path)
        epochs = [int(row["epoch"]) for row in history]
        values = [row[metric] for row in history]
        ax.plot(epochs, values, marker="o", markersize=3, linewidth=1.5, label=label)
    ax.set_title(f"{pretty} Comparison Across Runs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(pretty)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
