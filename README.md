# LightGCN E-Commerce Recommendation Engine (Milestones 1–2)

Offline implementation of **LightGCN** ("LightGCN: Simplifying and Powering Graph
Convolution Network for Recommendation", He et al., SIGIR 2020) for the
Amazon-Book recommendation benchmark. This is the first milestone of the
graduation thesis *"Design and Implementation of an E-Commerce Recommendation
System Based on LightGCN"*: a clean, modular, reproducible offline
recommendation engine.

**Milestone 1 scope.** This milestone contains only the offline ML pipeline:
data preprocessing, graph construction, LightGCN training, evaluation, plotting
and top-N recommendation. It intentionally contains **no** database, web
framework, authentication, frontend, admin dashboard, external AI API or
deployment. Those belong to later milestones and build on this engine.

**Milestone 2 scope (30–45 % of the thesis): experimental comparison stage.**
MF-BPR, ItemKNN and NGCF are added as baselines next to LightGCN, all on the
same processed Amazon-Book splits with one shared full-ranking evaluator,
validation-only hyperparameter tuning and a final test-only comparison table,
figures and CSVs (Section 9). Full details of the algorithms, the fair
protocol, the tuning results and the limitations are in
[`experiments/README.md`](experiments/README.md).

---

## 1. Project structure

```text
LightGCN-Ecommerce/
├── main.py                          # CLI entry point: preprocess / train / evaluate / recommend / compare
├── requirements.txt
├── pytest.ini
├── README.md
├── recommendation/                  # Core Python package
│   ├── __init__.py
│   ├── config.py                    # Central Config dataclass, default paths, JSON load/save, device resolution
│   ├── data_loader.py               # Raw / processed dataset loaders, ID list parsing, mappings
│   ├── preprocessing.py             # Cleaning, k-core filtering, ID remapping, train/valid splitting, verification
│   ├── graph_builder.py             # Bipartite adjacency + symmetric normalization + scipy->torch sparse
│   ├── lightgcn.py                  # LightGCN model (embeddings, propagation, scoring)
│   ├── loss.py                      # BPR loss + L2 regularization on layer-0 embeddings
│   ├── sampler.py                   # Uniform negative sampler (never samples a user's interacted items)
│   ├── checkpoint.py                # Save/load checkpoints, optimizer state and config
│   ├── evaluate.py                  # Full-ranking Recall@K / NDCG@K, batched evaluation, CSV results
│   ├── train.py                     # Training loop, validation each epoch, best checkpoint, early stopping
│   ├── recommend.py                 # Top-N recommendations for a user (history excluded, ids mapped back)
│   ├── visualization.py             # Loss / validation curves + hyperparameter comparison plots
│   ├── sample_data.py               # Synthetic latent-cluster sample dataset generator (NOT real data)
│   ├── baselines/                   # Milestone 2 comparison algorithms (same splits, same evaluator)
│   │   ├── common.py                # build_adjacency / build_model / final_embeddings for all models
│   │   ├── mf_bpr.py                # MF-BPR: matrix factorization + pairwise BPR loss
│   │   ├── ngcf.py                  # NGCF (Wang et al., 2019): W1/W2, LeakyReLU, dropout, L2 norm, concat
│   │   ├── item_knn.py              # ItemKNN: block-wise item-item cosine top-K (training data only)
│   │   └── trainer.py               # Shared BPR trainer for LightGCN, MF-BPR and NGCF
│   └── evaluation/                  # Shared full-ranking evaluation protocol
│       ├── metrics.py               # recall_at_k / ndcg_at_k (single metric implementation)
│       ├── evaluator.py             # evaluate_ranking: full ranking, history masking, batching
│       └── checkpoint_eval.py       # evaluate_algorithm_checkpoint: valid/test eval of any saved model
├── scripts/
│   └── generate_sample_dataset.py   # CLI wrapper around recommendation.sample_data
├── dataset/
│   ├── raw/
│   │   └── amazon-book/             # Raw Amazon-Book files (not committed; see Section 3)
│   │       ├── train.txt
│   │       ├── test.txt
│   │       ├── user_list.txt
│   │       └── item_list.txt
│   ├── sample/                      # Small synthetic sample dataset (clearly labelled, NOT Amazon-Book)
│   ├── processed/
│   │   ├── amazon-book/             # Processed real dataset (train/valid/test + mappings + metadata)
│   │   └── sample/                  # Processed sample dataset
├── saved_models/                    # Checkpoints: <experiment>_best.pt
├── experiments/
│   ├── README.md                    # Milestone 2 documentation: algorithms, protocol, tuning, results
│   ├── tune_models.py               # Validation-only hyperparameter tuning -> best_configs.json
│   ├── run_comparison.py            # Final training + valid/test evaluation of all four algorithms
│   ├── configs/default.json         # Hyperparameter JSON (mirrors Config defaults)
│   ├── results/                     # tuning_results.csv, best_configs.json, comparison_results.csv,
│   │                                #   comparison_table.md, per-model history/config/result CSVs, logs/, tuning/
│   └── figures/                     # Training curves and comparison plots (PNG); tuning/ for tuning curves
└── tests/                           # pytest suite (118 tests, uses the small sample dataset)
```

Every script derives its paths from the project root (`recommendation/config.py`),
never from the current working directory.

---

## 2. Environment and installation

Requirements: **Python 3.11+** (developed and tested with Python 3.14.5) and the
packages in `requirements.txt`: PyTorch, NumPy, Pandas, SciPy, scikit-learn,
Matplotlib, tqdm, pytest. No GPU is required (CUDA is used automatically if
available).

```bash
# from the project root (LightGCN-Ecommerce/)
python -m venv .venv

# Windows (cmd / PowerShell)
.venv\Scripts\activate
# Windows (Git Bash) or Linux / macOS
source .venv/Scripts/activate        # Git Bash
source .venv/bin/activate            # Linux / macOS

pip install -r requirements.txt
# CPU-only PyTorch (smaller download, no CUDA needed):
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# then: pip install -r requirements.txt
```

All commands below assume the virtual environment is active and the current
directory is the project root. Without activation, replace `python` with
`.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (Linux/macOS).

---

## 3. Dataset

### 3.1 Amazon-Book format

The official LightGCN release of Amazon-Book consists of four text files:

| File | Format |
|------|--------|
| `train.txt` | one user per line: `user_id item_id item_id ...` (remapped integer ids) |
| `test.txt`  | same format; the held-out test interactions per user |
| `user_list.txt` | header `org_id remap_id`, then lines `APP_USER_ID 0` (original string id → remapped integer id) |
| `item_list.txt` | header `org_id remap_id`, then lines `ASIN 0` (original ASIN string → remapped integer id) |

The loaders accept this exact format. Blank lines, records with non-integer or
negative tokens, duplicate items within a line and duplicated user lines are
handled safely (counted and cleaned, with a warning; `strict=True` raises
instead). Duplicate user lines are merged, not dropped.

### 3.2 Benchmark statistics (verified on the real data in `dataset/raw/amazon-book`)

| Quantity | Value |
|----------|-------|
| Users | 52,643 |
| Items | 91,599 |
| Interactions (train + test) | 2,984,108 (train 2,380,730 + test 603,378) |
| Density | 2,984,108 / (52,643 × 91,599) ≈ 0.000619 (≈ 0.00062) |
| Train/test overlap | none |

### 3.3 Preprocessing pipeline (`recommendation/preprocessing.py`)

`python main.py preprocess` performs:

1. **Load** `train.txt` / `test.txt` (+ optional `user_list.txt` / `item_list.txt`).
2. **Clean**: remove duplicate `(user, item)` pairs and users left without items.
3. **Configurable k-core filtering** on the training interactions
   (`--min-user-interactions`, `--min-item-interactions`, default 1 = no
   filtering). Iterative: removing low-degree users can lower item degrees and
   vice versa until stable. The filtered-out users/items are also removed from
   the test split (`test_interactions_dropped`), so the vocabulary is consistent.
   Default filtering removes nothing from Amazon-Book (all users/items have
   degree ≥ 1).
4. **Continuous internal IDs**: original ids are sorted and mapped to
   `0..N-1`; mappings back to the original user ids / ASINs are saved as
   `user_mapping.tsv` and `item_mapping.tsv` (`internal_id<TAB>original_id`).
   For Amazon-Book the remapped ids are already `0..N-1`, so the internal ids
   coincide with the raw ids, while the TSV files map them back to the original
   Amazon ids.
5. **Train / validation split** of the training interactions (see 3.4).
6. **Verification** (`verify_splits`): no duplicates inside a split, no
   train/valid overlap, no test overlap with train or validation, all ids in
   range. A failure aborts preprocessing.
7. **Save** `train.txt`, `valid.txt`, `test.txt`, `user_mapping.tsv`,
   `item_mapping.tsv`, `metadata.json` and print a statistics report.

Processed Amazon-Book result (default settings, `validation_ratio=0.10`, `seed=42`):

| Split | Users | Interactions |
|-------|-------|--------------|
| Train | 52,643 | 2,167,218 |
| Validation | 52,643 | 213,512 |
| Test | 52,639 | 603,378 |
| Total | | 2,984,108 |

(Train + validation = 2,380,730 = raw train exactly. 4 users in the raw test
file have zero test interactions and therefore do not appear in `test.txt`;
they still exist in the user vocabulary because they have training
interactions. `valid` can be empty for a user with a single training item.)

### 3.4 Splitting strategy

* **Test** is the official Amazon-Book `test.txt` (kept as released).
* **Validation** is a per-user random holdout of the raw training interactions:
  for each user (ascending id order) the item list is shuffled with
  `random.Random(seed)`; `n_valid = min(max(1, floor(0.10 × n)), n − 1)` items
  are moved to validation and the rest stay in train. Users with a single item
  keep it in train (empty validation). With `seed=42` this reproduces the
  previously verified split byte-for-byte (line endings aside).
* The split is deterministic and reproducible (`seed`), per-user disjoint and
  complete, and is written once to `dataset/processed/` so every future model
  (ItemKNN, MF-BPR, NGCF, ...) evaluates on **the same split**.
* **Leakage guards**:
  * Training graphs (`A_hat`) are built **only** from `train` interactions —
    validation and test interactions are never seen during training.
  * Validation evaluation: targets = `valid`, excluded history = `train`.
  * Test evaluation: targets = `test`, excluded history = `train ∪ valid`
    (the complete known history before the test period).
  * `verify_splits` asserts the three splits are pairwise disjoint.

---

## 4. Model, loss and sampling

### 4.1 LightGCN (`recommendation/lightgcn.py`)

Following He et al. (2020):

* A single learnable embedding table `E0 ∈ R^{(num_users + num_items) × d}`
  (users and items share one table, users at rows `0..num_users−1`, items at
  rows `num_users..num_users+num_items−1`). No feature transformation
  matrices, no non-linear activations, **no self-connections**.
* Symmetric normalized bipartite adjacency built from the training graph only:
  `A = [[0, R], [Rᵀ, 0]]`, `A_hat = D^{-1/2} A D^{-1/2}` (isolated nodes get
  degree 1 to avoid division by zero). Built with SciPy sparse and converted to
  a coalesced PyTorch sparse COO tensor; propagation uses `torch.sparse.mm`.
* Propagation: `E^(k+1) = A_hat · E^(k)`, for `k = 0..K−1`.
* Layer combination (uniform weights): `E_final = (1/(K+1)) Σ_{k=0}^{K} E^(k)`.
* Score: inner product `ŷ(u, i) = e_u^T · e_i` of the final user/item embeddings.
* Default hyperparameters: `embedding_dim=64`, `n_layers=3`, `lr=0.001`
  (Adam), `weight_decay=1e-4`, `batch_size=2048`, `epochs=100`, `seed=42`.
  Embeddings are initialized `N(0, 0.1²)`.

### 4.2 BPR loss (`recommendation/loss.py`)

For a mini-batch of B triples `(u, i, j)` (user, positive item, negative item):

```text
L_BPR = −(1/B) Σ log σ(ŷ(u,i) − ŷ(u,j))     (positive scored above negative)
L     = L_BPR + weight_decay · 0.5 · (‖e_u^(0)‖² + ‖e_i^(0)‖² + ‖e_j^(0)‖²) / B
```

The L2 penalty is applied to the **layer-0** embeddings of the sampled
users/items only (standard LightGCN practice). `−log σ(·)` is computed via
`torch.nn.functional.logsigmoid` (numerically stable for extreme scores).
`weight_decay=0` disables regularization; `weight_decay>0` requires the layer-0
embeddings.

### 4.3 Negative sampling (`recommendation/sampler.py`)

* Uniform sampling of a negative item `j ∉ positives(u)` — a user's interacted
  items are **never** sampled as negatives. Vectorized rejection sampling
  (10 rounds) with an exact per-user fallback, so even near-complete users get
  a valid negative. A user who interacted with every item raises a clear
  `ValueError`.
* Training schedule per epoch: every training user is visited once with one
  sampled positive and one sampled negative item (users shuffled every epoch,
  `ceil(n_users / batch_size)` mini-batches per epoch). This "1 positive + 1
  negative per user per epoch" scheme is the same triples-per-epoch budget as
  the LightGCN reference implementation while keeping CPU training practical.
  It is deterministic for a given `seed`.

---

## 5. Evaluation protocol (`recommendation/evaluate.py`)

* **Full ranking**, never sampled evaluation: for every evaluated user all
  `num_items` candidate items are scored with one matrix product
  `user_embeddings[batch] @ item_embeddings.T` (batched, `eval_batch_size=512`,
  to bound memory).
* **History masking**: the user's known history is set to `−inf` before
  ranking, so already-interacted items can never be recommended.
  * validation: targets = `valid`, history = `train`;
  * test: targets = `test`, history = `train ∪ valid`.
* Only users with at least one target item are evaluated.
* Metrics (binary relevance, same implementation for validation and test):
  * `Recall@K = |targets ∩ topK| / |targets|`
  * `NDCG@K  = DCG@K / IDCG@K`, `DCG@K = Σ_{hits at rank r ≤ K} 1 / log2(r + 1)`,
    `IDCG@K = Σ_{r=1..min(|targets|, K)} 1 / log2(r + 1)`
  * Default `K = 20`.
* **Model selection uses validation only**: after every epoch the model is
  evaluated on `valid`; the checkpoint with the best validation Recall@20
  (NDCG@20 as tie-breaker) is saved to `saved_models/<experiment>_best.pt`.
  The test split is never used for hyperparameter or checkpoint selection and is
  only evaluated afterwards (`python main.py evaluate --split test`).
* Results are written as CSV rows (`experiments/results/<experiment>_test_results.csv`,
  `<experiment>_valid_results.csv`) with experiment, split, k, recall, ndcg,
  n_users, checkpoint, epoch, dimensions and timestamp.

> **Milestone 2:** the same protocol is now factored into the shared package
> `recommendation/evaluation/` (`evaluate_ranking`, `recall_at_k`, `ndcg_at_k`);
> `recommendation/evaluate.py` delegates to it, and MF-BPR, ItemKNN and NGCF
> are evaluated through exactly the same code path (Section 9).

---

## 6. Command line usage

```bash
python main.py --help
python main.py preprocess --help
python main.py train --help
python main.py evaluate --help
python main.py recommend --help
python main.py compare --help
```

| Command | Purpose |
|---------|---------|
| `preprocess` | Clean, filter, map, split and save the dataset |
| `train` | Train LightGCN, validate each epoch, save best checkpoint + history CSV + plots |
| `evaluate` | Evaluate a checkpoint on `valid` or `test` (full ranking) and save a results CSV |
| `recommend` | Top-N item recommendations for a user (history excluded, original ids shown) |
| `compare` | Plot one metric across several runs' history CSVs (hyperparameter comparison) |

Common options: `--sample` (use the synthetic sample dataset in
`dataset/sample` instead of Amazon-Book; experiment name defaults to
`sample_lightgcn`), `--config FILE` (JSON), `--device {auto,cpu,cuda}`,
`--seed N`, `--raw-dir`, `--processed-dir`.

Configuration precedence: **defaults < JSON config < `--sample` paths <
explicit CLI flags**. Every training run also saves its exact effective
configuration to `experiments/results/<experiment>_config.json`. The defaults
are mirrored in `experiments/configs/default.json`:

```bash
python main.py train --config experiments/configs/default.json
```

---

## 7. Small end-to-end sample experiment (verified results)

The repository ships a **synthetic** sample dataset (300 users, 250 items,
5 latent clusters, 4,255 train + 582 test interactions) used for tests,
demos and development. It is clearly separated (`dataset/sample`,
`dataset/processed/sample`, experiment name `sample_lightgcn`) and is **not**
real Amazon-Book data — the pipeline never substitutes it for the real data
unless `--sample` is passed explicitly.

```bash
python scripts/generate_sample_dataset.py     # writes dataset/sample (already generated)
python main.py preprocess --sample
python main.py train --sample --epochs 50 --batch-size 64
python main.py evaluate --sample --split valid
python main.py evaluate --sample --split test
python main.py recommend --sample --user 0 --topk 10
```

Actual results of this run (CPU, 64-dim, 3 layers, lr 0.001, weight_decay 1e-4,
batch 2048 → 5 batches/epoch, seed 42, 50 epochs, ~0.1 s/epoch):

| Epoch | train_loss | valid Recall@20 | valid NDCG@20 |
|------:|-----------:|----------------:|--------------:|
| 1 | 0.6889 | 0.1400 | 0.0537 |
| 10 | 0.6794 | 0.3817 | 0.1376 |
| 21 (best) | 0.6418 | **0.4467** | **0.1506** |
| 50 | 0.3893 | 0.4133 | 0.1428 |

Per-epoch values are in `experiments/results/sample_lightgcn_history.csv`.

* Best checkpoint: epoch **21**, saved to `saved_models/sample_lightgcn_best.pt`.
* Validation at the best checkpoint: **Recall@20 = 0.4467, NDCG@20 = 0.1506**
  (`experiments/results/sample_lightgcn_valid_results.csv`).
* Test (history = train ∪ valid): **Recall@20 = 0.4894, NDCG@20 = 0.2016**
  (`experiments/results/sample_lightgcn_test_results.csv`).
* Figures written to `experiments/figures/`: `sample_lightgcn_training_loss.png`,
  `sample_lightgcn_validation_recall.png`, `sample_lightgcn_validation_ndcg.png`.
* `recommend --sample --user 0 --topk 10` returns 10 items (original ids
  `sample_item_0130`, ...) none of which is in the user's 17 known history
  items; each score is the inner product of the final embeddings.
* Training loss keeps falling while validation Recall@20/NDCG@20 rise and then
  plateau around epoch 21 — mild over-fitting, which is why the best-validation
  checkpoint (epoch 21) is kept instead of the last epoch.
* Optional hyperparameter comparison (20 epochs each, only `n_layers` varied):

  ```bash
  python main.py train --sample --epochs 20 --batch-size 64 --n-layers 1 --experiment-name sample_l1
  python main.py train --sample --epochs 20 --batch-size 64 --n-layers 3 --experiment-name sample_l3
  python main.py train --sample --epochs 20 --batch-size 64 --n-layers 5 --experiment-name sample_l5
  python main.py compare \
      --runs layers1=experiments/results/sample_l1_history.csv \
             layers3=experiments/results/sample_l3_history.csv \
             layers5=experiments/results/sample_l5_history.csv \
      --output experiments/figures/hyperparameter_comparison.png
  ```

  Measured on this synthetic sample: best valid Recall@20 = 0.1783 (1 layer),
  0.4433 (3 layers), 0.4467 (5 layers) — on this easy clustered toy data 3
  layers are already enough; the comparison figure is
  `experiments/figures/hyperparameter_comparison.png`. (Sample-data numbers
  are illustrative only and say nothing about real Amazon-Book performance.)

---

## 8. Training on the real Amazon-Book dataset

The real data is already in `dataset/raw/amazon-book/` and processed into
`dataset/processed/amazon-book/` (Section 3). Exact commands:

```bash
# 1. Preprocess (cleans, maps ids, splits train/valid, saves processed files)
python main.py preprocess

# 2. Train with the default LightGCN hyperparameters (100 epochs, dim 64, 3 layers)
python main.py train

#    or with a JSON config / explicit flags, e.g.:
python main.py train --config experiments/configs/default.json --epochs 100
python main.py train --epochs 100 --embedding-dim 64 --n-layers 3 --lr 0.001 \
    --weight-decay 0.0001 --batch-size 2048 --early-stopping-patience 10

# 3. Evaluate the best validation checkpoint on the test split
python main.py evaluate --split test

# 4. Top-10 recommendations for internal user 0
python main.py recommend --user 0 --topk 10
```

What to expect and measured CPU performance (8-core CPU, PyTorch CPU build,
~4.3 M non-zeros in `A_hat`):

| Stage | Time on this machine |
|-------|----------------------|
| Load processed data + build `A_hat` | ~5 s |
| One training step (batch 2048) | ~8.4 s |
| Training pass per epoch (26 batches, 52,643 users) | ~3.5–4 min |
| Full-ranking validation over 52,643 users (57 evaluation batches) | ~1 min |
| **Total per epoch** | **~4.5–5 min** (measured: 291 s for 1 epoch) |

So 100 epochs is roughly 7–8 hours on this CPU-only machine; a CUDA GPU is
strongly recommended for the full run (`--device auto` picks CUDA when
available). Practical tips: run the long training in the background / overnight,
use `--early-stopping-patience N` to stop when validation Recall@20 stalls, use
`--n-layers` / `--embedding-dim` sweeps on small epoch counts for the thesis
hyperparameter study, and keep `experiments/results/<experiment>_history.csv`
+ the generated curves as experiment evidence. A 1-epoch real-data smoke run
(`--epochs 1 --experiment-name smoke`) is a cheap way to verify the full real
pipeline end-to-end before launching the full training.

Outputs of a real training run:

* `saved_models/lightgcn_best.pt` — best validation checkpoint (weights,
  optimizer state, epoch, metrics, config, dimensions),
* `experiments/results/lightgcn_history.csv` — per-epoch train loss, valid
  Recall@20, valid NDCG@20, epoch time,
* `experiments/results/lightgcn_config.json` — exact effective configuration,
* `experiments/figures/lightgcn_training_loss.png`,
  `lightgcn_validation_recall.png`, `lightgcn_validation_ndcg.png`,
* after `evaluate`: `experiments/results/lightgcn_test_results.csv` (and
  `lightgcn_valid_results.csv` for `--split valid`).

> Note (Milestone 1 status): no **full** real-data training had been run yet
> in Milestone 1. The real pipeline was verified end-to-end with a temporary
> 1-epoch smoke run (default 64-dim, 3 layers, batch 2048): epoch time 291 s,
> train_loss 0.6916, valid Recall@20 0.0003, valid NDCG@20 0.0002;
> `evaluate --split test` over 52,639 test users and `recommend --user 0`
> (original id `A3GT2VY34AXBOJ`) also ran correctly on that checkpoint. The
> temporary smoke artifacts were removed afterwards so a real training run
> starts from a clean slate. Real-data comparison numbers are reported in
> Section 9 (Milestone 2) — no results are invented.

> **Milestone 2 update:** real Amazon-Book experiments are now run through
> `experiments/tune_models.py` + `experiments/run_comparison.py` (all four
> algorithms, CPU-sized budgets, batch 32,768 for the graph models). The
> verified real-data results are reported in Section 9.

---

## 9. Experimental comparison results (Milestone 2, real Amazon-Book)

All four algorithms were tuned on the validation split
(`experiments/tune_models.py`) and then trained / evaluated once on the test
split (`experiments/run_comparison.py`) with the same shared full-ranking
evaluator. Protocol details, implementation notes, tuning tables, figure
list, OOM history and the honest reading of the numbers:
[`experiments/README.md`](experiments/README.md) §5–§6. Every number below is
an actual output recorded in `experiments/results/comparison_results.csv` and
`comparison_table.md` (nothing hand-filled).

### 9.1 Test-split comparison table (final evaluation)

Full ranking over all 91,599 items, known history masked (train ∪ valid),
52,639 test users, K = 20:

| Algorithm | Recall@20 | NDCG@20 |
| --- | --- | --- |
| LightGCN | 0.0109 | 0.0084 |
| MF-BPR | 0.0005 | 0.0004 |
| NGCF | 0.0179 | 0.0136 |
| ItemKNN | 0.0667 | 0.0557 |

Validation split (used for hyperparameter and checkpoint selection; all
52,643 users), Recall@20 / NDCG@20: LightGCN 0.0219 / 0.0123, MF-BPR
0.0008 / 0.0004, NGCF 0.0449 / 0.0244, ItemKNN 0.1812 / 0.1213.

### 9.2 Selected configurations and final runs

| Algorithm | Selected hyperparameters | Epochs | Best epoch | Test Recall@20 | Test NDCG@20 |
| --- | --- | --- | --- | --- | --- |
| LightGCN | `embedding_dim = 128`, `n_layers = 3` | 20 | 16 | 0.010884 | 0.008422 |
| MF-BPR | `embedding_dim = 128` | 20 | 20 | 0.000454 | 0.000396 |
| NGCF | `embedding_dim = 64`, `n_layers = 3`, `ngcf_dropout = 0.1` | 15 | 15 | 0.017852 | 0.013643 |
| ItemKNN | `knn_k_neighbors = 20` (cosine) | — | — | 0.066687 | 0.055689 |

Shared: Adam `lr = 0.001`, `weight_decay = 1e-4` (L2 on layer-0 embeddings),
`samples_per_user = 4`, batch 32,768 (graph models) / 8,192 (MF-BPR),
`eval_batch_size = 256`, seed 42, `top_k = 20`. ItemKNN: cosine item-item
similarity from training interactions only, K = 20.

### 9.3 Results files, figures and checkpoints

* `experiments/results/comparison_results.csv` — one row per algorithm (test +
  validation metrics, best epoch, hyperparameters, status, paths) and
  `comparison_table.md` — the table above + validation table.
* `experiments/results/tuning_results.csv` (13 candidates, all `ok`) and
  `best_configs.json` — validation-only tuning (`test_split_used: false`).
* Per-model `experiments/results/<model>_{history.csv,config.json,valid_results.csv,test_results.csv}`;
  console logs in `experiments/results/logs/`.
* Figures (`experiments/figures/`): `comparison_recall_at_20.png`,
  `comparison_ndcg_at_20.png`, `comparison_training_loss.png`,
  `comparison_validation_recall.png`, `comparison_validation_ndcg.png` plus
  per-model `lightgcn_*`, `mf_bpr_*`, `ngcf_*` curves.
* Checkpoints: `saved_models/{lightgcn,mf_bpr,ngcf,item_knn}_best.pt`.
* Reproduce: `python experiments/tune_models.py` then
  `python experiments/run_comparison.py` (or `--skip-train` to re-evaluate the
  saved checkpoints); full instructions in `experiments/README.md` §4.

### 9.4 Honest reading and limitations

* **Within this CPU-feasible protocol LightGCN does not outperform the
  baselines**: ItemKNN 0.0667 > NGCF 0.0179 > LightGCN 0.0109 > MF-BPR 0.0005
  test Recall@20 (same order on validation). This is reported as measured.
* The embedding models are far from converged: 20 / 20 / 15 epochs are only
  140 / 520 / 105 optimizer steps at `lr = 0.001` (tuning used even shorter
  horizons, 4 / 12 / 4 epochs, and small grids: embedding dim for
  LightGCN/MF-BPR, 3 `(dim, layers)` pairs for NGCF, `K` for ItemKNN; NGCF
  dim 128, lr and L2 were not searched; single seed). LightGCN's validation
  Recall@20 peaks at epoch 16 and then plateaus while its training loss keeps
  falling; MF-BPR and NGCF select their last epoch (still improving). These
  numbers characterise the four algorithms **under this budget**, not at
  convergence — reproducing the original papers' numbers needs GPU-scale
  training.
* NGCF learning much faster than LightGCN in this short regime is a model
  property (per-layer `W1/W2` transforms, nonlinearity, L2-normalised
  concatenated embeddings), not a data leak — all four algorithms share the
  same training-only graphs / similarities, sampler, loss, evaluator, masking
  and splits (`tests/test_comparison_leakage.py`,
  `tests/test_evaluator_shared.py`, `tests/test_baselines.py`).
* **OOM history:** the first final comparison run failed with CPU OOM for
  LightGCN (epoch 7) and NGCF (epoch 2) on the ~7 GB RAM machine and recorded
  them as `status = error` rows (no fabricated scores). Both were fixed with
  mathematically identical memory-lean implementations — incremental layer
  mean in `LightGCN.propagate` (peak working set ~1.28 GB → ~956 MB) and a
  layer-wise batch gather via `NGCF.propagate_layers()` in the trainer
  (~1,187 MB → ~873 MB; NGCF also uses per-layer gradient checkpointing) —
  and re-run in fresh processes to `status = ok` (logs
  `real_comparison_lightgcn.log`, `real_comparison_ngcf.log`; details in
  `experiments/README.md` §6.4).

---

## 10. Tests

```bash
python -m pytest            # or: python -m pytest -q
```

The suite (118 tests, ~35 s on CPU) uses a tiny on-the-fly synthetic dataset
(30 users × 24 items) and covers:

* **Configuration** — defaults, validation of invalid values, JSON round-trip,
  `experiments/configs/default.json` matches the defaults.
* **Data loading** — Amazon-Book format, invalid records, duplicates, ID lists,
  processed dataset loading, mappings, merging splits.
* **Preprocessing** — deduplication, iterative k-core filtering, split
  reproducibility/disjointness/completeness, leakage detection, continuous ID
  mapping, end-to-end output files and metadata, filtering of test
  interactions, save round-trip.
* **Graph building** — binary interaction matrix, bipartite adjacency
  structure/symmetry/no self-loops, normalized weights
  `1/√(d_u d_i)`, scipy↔torch sparse equality, isolated nodes finite,
  invalid ids.
* **LightGCN model** — single embedding parameter, no linear/activation
  layers, propagation equals the manual layered computation, uniform layer
  combination, `n_layers=0`, no self-connection, embeddings split, scoring.
* **BPR loss** — exact match with the manual formula with/without L2,
  numerical stability for extreme scores, gradient flow, empty batch.
* **Negative sampling** — every training user once per epoch, positives in the
  user's items, negatives never in the user's items (incl. near-complete
  users), determinism by seed, batching, invalid configurations.
* **Evaluation** — Recall@K/NDCG@K hand-computed cases, history masking,
  batching consistency, empty-target users, `evaluate_checkpoint` CSV output
  and dimension checks.
* **Checkpointing** — save/load round-trip (weights, epoch, metrics, config,
  optimizer state), identical predictions after reload, missing/corrupt files.
* **Pipeline** — small training run (2 epochs) produces finite metrics,
  checkpoint, history CSV, 3 figures and config snapshot; reproducibility with
  the same seed; early stopping; validation/test evaluation; top-N
  recommendation excludes history and maps original ids.
* **CLI** — in-process end-to-end `preprocess → train → evaluate → recommend →
  compare`, `--sample` switching, `--config` precedence, error handling.
* **Baselines (Milestone 2)** — MF-BPR scores/embeddings, NGCF layer update
  (W1/W2, LeakyReLU, dropout, L2 norm, concatenation) and adjacency with
  self-loops vs. LightGCN's loop-free adjacency, ItemKNN brute-force cosine
  top-K match, `truncate(k)` consistency, ItemKNN similarity invariance to
  validation/test interactions (no leakage), adjacency built from training
  interactions only.
* **Shared evaluator** — `evaluate_ranking` equals the legacy LightGCN
  evaluator, controlled-score masking test, batching/users/argument
  validation, checkpoint evaluation for all four model types and mismatch
  rejection, test evaluation masks train **and** valid history.
* **Comparison leakage / fairness** — sampler never draws interactable items
  as negatives, training loss trajectories are independent of the
  validation/test splits (LightGCN, MF-BPR, NGCF), validation checkpoint
  evaluation is independent of the test split, end-to-end
  `tune_models.main` → `run_comparison.main` on the sample dataset
  (files, rows, figures, table, `--skip-train` reproducibility), and failed
  algorithms are reported as errors with no fabricated score.

---

## 11. Key implementation decisions (for the thesis / defense)

1. **One shared embedding table** of size `(num_users + num_items) × d`
   exactly as in LightGCN; user node `u` is row `u`, item node `i` is row
   `num_users + i`. This makes `A_hat @ E` a simple sparse matrix product.
2. **SciPy → PyTorch sparse adjacency** built once per run from the training
   interactions (`torch.sparse.mm`), so propagation costs `O(|E|·d)` instead
   of building dense subgraphs per batch (the original LightGCN reference
   samples a subgraph per batch; full-graph propagation on this bipartite
   graph is simpler, exact and standard for CPU-friendly implementations).
3. **BPR with one sampled positive and one sampled negative per training user
   per epoch** — uniform negative sampling that never picks an interacted
   item, vectorized via a CSR membership matrix (`R[users, negatives]`) with
   exact rejection fallback. The sampler RNG is seeded, so training is
   reproducible.
4. **L2 regularization on layer-0 embeddings only** (not on the propagated
   embeddings), scaled by `1/batch_size`, as in the LightGCN paper's BPR setup.
5. **Best-checkpoint selection by validation Recall@20 (NDCG@20 tie-break)**;
   the checkpoint stores model weights, optimizer state, epoch, metrics,
   dimensions and the full config. Loading uses `torch.load(weights_only=True)`.
6. **Full-ranking evaluation with history masking** identical for validation
   and test; batched scoring keeps memory at `O(batch × num_items)` floats.
7. **The validation split is carved out of the raw train file** (per-user 10%
   holdout, seeded) because the official Amazon-Book `test.txt` is a strictly
   held-out test set. Test is never used for model selection.
8. **Clean deterministic files**: processed files are written sorted by user
   with Unix newlines and `seed=42`; re-running preprocessing on the same raw
   files reproduces the processed `train.txt` / `valid.txt` exactly.
9. **Sample vs real data separation**: the synthetic sample generator lives in
   `recommendation/sample_data.py`, uses separate directories
   (`dataset/sample`, `dataset/processed/sample`) and experiment name
   (`sample_lightgcn`), and is only used with the explicit `--sample` flag. The
   engine never silently replaces real data with synthetic data.
10. **One evaluation code path for all algorithms (Milestone 2)**: the shared
    `recommendation.evaluation.evaluate_ranking` is used for validation and
    test of LightGCN, MF-BPR, ItemKNN and NGCF; the legacy
    `recommendation.evaluate` of Milestone 1 delegates to the same metric
    functions (tested to produce identical numbers). Test is evaluated once
    from the saved best checkpoint.
11. **Shared BPR recipe for the trainable models**: LightGCN, MF-BPR and NGCF
    use the same sampler, loss, optimizer settings and validation-driven
    checkpoint selection (`baselines/trainer.py`); only the model (how final
    embeddings are produced) differs. Per-user sampling budget is identical
    (4 triples/user/epoch), so no model sees more training signal per epoch.
12. **NGCF gradient checkpointing** (`torch.utils.checkpoint`,
    `use_reentrant=False`): per-layer activation recomputation in backward
    makes the NGCF full-graph propagation fit in ~7 GB RAM on CPU; dropout RNG
    state is preserved so model outputs are unchanged.
13. **Memory-lean full-graph propagation (final comparison runs):**
    LightGCN's layer mean is accumulated incrementally (the
    `(num_nodes, K + 1, d)` stacked tensor is never materialised), and NGCF's
    training gathers only the batch rows of each layer from
    `NGCF.propagate_layers()` instead of building the full concatenated
    embedding. Both are mathematically identical to the direct formulation
    (gradient-equivalence tests) and were required for the final LightGCN /
    NGCF runs to fit in ~7 GB RAM (`experiments/README.md` §6.4).

---

## 12. Limitations and next steps (later milestones)

* **Experimental comparison (Milestone 2) limitations** — short CPU epoch
  budgets (tuning 4/12/4 epochs, final 20/20/15), small grids (only embedding
  dim for LightGCN/MF-BPR, 3 `(dim, layers)` pairs for NGCF, `K` for ItemKNN),
  fixed lr 0.001 / L2 1e-4, single seed, NGCF `embedding_dim = 128` not
  searched. Under this budget LightGCN does not beat the baselines (test
  Recall@20: ItemKNN 0.0667 > NGCF 0.0179 > LightGCN 0.0109 > MF-BPR 0.0005,
  Section 9.4). Consequences and the honest reading of the numbers are
  documented in Section 9 and in `experiments/README.md`.
* A full hyperparameter study on the real Amazon-Book dataset (learning rate,
  regularization, more layers, early stopping, multiple seeds) on GPU remains
  future work; the scripts already accept `--grid`, `--device cuda`, `--seed`.
* Later milestones: persistence (database), API/backend, frontend UI, admin
  dashboard and deployment (out of scope for Milestones 1–2).
