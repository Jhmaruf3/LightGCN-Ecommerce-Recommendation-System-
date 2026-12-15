"""Tests for the command line interface (main.py)."""

import json

import main as cli
from recommendation.config import SAMPLE_PROCESSED_DIR, SAMPLE_RAW_DIR


def test_cli_end_to_end(tmp_path, sample_raw_dir, capsys):
    processed = tmp_path / "processed"
    models = tmp_path / "models"
    results = tmp_path / "results"
    figures = tmp_path / "figures"

    # --- preprocess ------------------------------------------------------
    code = cli.main(
        [
            "preprocess",
            "--raw-dir", str(sample_raw_dir),
            "--processed-dir", str(processed),
            "--validation-ratio", "0.1",
            "--seed", "42",
        ]
    )
    assert code == 0
    for name in (
        "train.txt",
        "valid.txt",
        "test.txt",
        "metadata.json",
        "user_mapping.tsv",
        "item_mapping.tsv",
    ):
        assert (processed / name).exists()
    capsys.readouterr()

    # --- train -----------------------------------------------------------
    code = cli.main(
        [
            "train",
            "--processed-dir", str(processed),
            "--saved-models-dir", str(models),
            "--results-dir", str(results),
            "--figures-dir", str(figures),
            "--experiment-name", "cli_run",
            "--epochs", "1",
            "--embedding-dim", "8",
            "--n-layers", "1",
            "--lr", "0.01",
            "--batch-size", "16",
            "--eval-batch-size", "8",
            "--top-k", "5",
            "--seed", "7",
            "--device", "cpu",
        ]
    )
    assert code == 0
    checkpoint = models / "cli_run_best.pt"
    history_csv = results / "cli_run_history.csv"
    assert checkpoint.exists()
    assert history_csv.exists()
    assert (results / "cli_run_config.json").exists()
    capsys.readouterr()

    # --- evaluate --------------------------------------------------------
    code = cli.main(
        [
            "evaluate",
            "--processed-dir", str(processed),
            "--results-dir", str(results),
            "--saved-models-dir", str(models),
            "--experiment-name", "cli_run",
            "--checkpoint", str(checkpoint),
            "--split", "test",
            "--top-k", "5",
            "--eval-batch-size", "8",
            "--device", "cpu",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "Evaluation [test]" in output
    assert (results / "cli_run_test_results.csv").exists()

    # --- recommend -------------------------------------------------------
    code = cli.main(
        [
            "recommend",
            "--processed-dir", str(processed),
            "--saved-models-dir", str(models),
            "--experiment-name", "cli_run",
            "--checkpoint", str(checkpoint),
            "--user", "0",
            "--topk", "3",
            "--device", "cpu",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "Top-3 recommendations for user 0" in output
    assert output.count("sample_item_") >= 3

    # --- compare ---------------------------------------------------------
    comparison_png = figures / "comparison.png"
    code = cli.main(
        ["compare", "--runs", f"cli_run={history_csv}", "--output", str(comparison_png)]
    )
    assert code == 0
    assert comparison_png.exists()
    assert "Saved comparison figure" in capsys.readouterr().out


def test_cli_reports_errors_with_nonzero_exit_code(tmp_path, capsys):
    code = cli.main(
        [
            "evaluate",
            "--processed-dir", str(tmp_path / "missing"),
            "--checkpoint", str(tmp_path / "missing.pt"),
            "--device", "cpu",
        ]
    )
    assert code == 1
    assert "Error:" in capsys.readouterr().out


def test_cli_without_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "usage:" in capsys.readouterr().out.lower()


def test_sample_flag_switches_to_sample_dataset():
    args = cli.build_parser().parse_args(["train", "--sample", "--epochs", "3"])
    config = cli.build_config(args)
    assert config.raw_data_dir == SAMPLE_RAW_DIR
    assert config.processed_data_dir == SAMPLE_PROCESSED_DIR
    assert config.experiment_name == "sample_lightgcn"
    assert config.epochs == 3


def test_config_file_precedence_defaults_json_cli(tmp_path):
    config_path = tmp_path / "run.json"
    config_path.write_text(
        json.dumps({"epochs": 7, "embedding_dim": 16, "experiment_name": "from_json"}),
        encoding="utf-8",
    )

    args = cli.build_parser().parse_args(
        ["train", "--config", str(config_path), "--epochs", "3"]
    )
    config = cli.build_config(args)

    assert config.epochs == 3  # explicit CLI flag wins over the JSON file
    assert config.embedding_dim == 16  # JSON value overrides the default
    assert config.experiment_name == "from_json"
    assert config.n_layers == 3  # untouched default
