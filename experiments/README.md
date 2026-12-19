# Experimental comparison: LightGCN vs MF-BPR vs ItemKNN vs NGCF

This directory contains the **experimental comparison stage** (30–45 % of the
graduation thesis *"Design and Implementation of an E-Commerce Recommendation
System Based on LightGCN"*). Four recommendation algorithms are implemented and
compared on the **same Amazon-Book dataset**, with the same ID mappings, the
same train / validation / test splits, the same candidate item set and the same
full-ranking evaluation code.

* Out of scope for this stage: MySQL database, user registration, login,
  frontend and backend. Those belong to later milestones.
* Every number reported here is an **actual output** of
  `experiments/tune_models.py` / `experiments/run_comparison.py` on the real
  Amazon-Book data. Nothing is hand-filled. If an algorithm fails, the error is
  written to `results/comparison_results.csv` (column `error`) and its row in
  the table shows `—` instead of a score.
* Files whose names start with `sample_` were produced on the **synthetic
  sample dataset** (`--sample`) and are smoke-test artifacts only. They are
  never reported as experimental results.

---

## 1. Algorithms

| Algorithm | File | Type | Trained? |
| --- | --- | --- | --- |
| LightGCN | `recommendation/lightgcn.py` (existing model; memory-lean layer mean, §1.1) | graph CF, BPR | yes |
| MF-BPR | `recommendation/baselines/mf_bpr.py` | matrix factorization, BPR | yes |
| NGCF | `recommendation/baselines/ngcf.py` | graph CF (Wang et al., SIGIR 2019), BPR | yes |
| ItemKNN | `recommendation/baselines/item_knn.py` | item-item cosine kNN | no (non-parametric) |

Shared pieces (so that the comparison is fair):

* `recommendation/sampler.py` – `BPRSampler`: uniform negatives from items the
  user has **not** interacted with in the training split.
* `recommendation/loss.py` – `bpr_loss`: BPR loss + L2 regularization on the
  layer-0 embeddings.
* `recommendation/baselines/trainer.py` – `train_bpr_model`: one BPR training
  loop (Adam, mini-batches, seeded sampler, per-epoch validation, best
  checkpoint by validation Recall@20 with NDCG@20 as tie-break, history CSV,
  curves) used for **LightGCN, MF-BPR and NGCF**.
* `recommendation/baselines/common.py` – model/adjacency builders
  (`build_adjacency`, `build_model`, `final_embeddings`, `initial_embeddings`).
* `recommendation/evaluation/` – `metrics.py` (`recall_at_k`, `ndcg_at_k`),
  `evaluator.py` (`evaluate_ranking`, `embeddings_scorer`),
  `checkpoint_eval.py` (`evaluate_algorithm_checkpoint`).

### 1.1 LightGCN

The existing Milestone-1 implementation is reused (model definition and
training recipe unchanged):

* One embedding table `(num_users + num_items) × d`.
* Propagation `E^(k+1) = A_hat @ E^(k)` with
  `A_hat = D^-1/2 A D^-1/2` (no self-loops), built from the training
  interactions only.
* Final embeddings are the **mean** of all layers; score is the inner product.
* The layer mean is accumulated incrementally
  (`total = E^(0); total += E^(k); E_final = total / (K + 1)`) instead of
  `torch.stack(layers, dim=1).mean(dim=1)`. Mathematically identical (a
  gradient-equivalence test was added) but it never materialises the
  `(num_nodes, K + 1, d)` stacked tensor, which caused the CPU OOM of the
  first final LightGCN run (§6.4).

### 1.2 MF-BPR (`recommendation/baselines/mf_bpr.py`)

* Separate learnable user and item embedding tables, initialized `N(0, 0.1)`.
* Score `s(u, i) = <e_u, e_i>`; there is **no** user-item graph and no
  propagation (`n_layers = 0` in the shared report) – the final embeddings are
  the embedding tables themselves.
* Trained with the shared `bpr_loss` + `BPRSampler` on `(u, +, -)` triples,
  Adam, L2 regularization, mini-batches, best checkpoint on validation
  Recall@20 / NDCG@20, CPU or CUDA (`--device`).

### 1.3 NGCF (`recommendation/baselines/ngcf.py`)

NGCF is a **separate model** – it is not a re-parametrized LightGCN. It keeps
the components that LightGCN removed (Wang et al., SIGIR 2019):

* Adjacency **with self-connections**: `P = D^-1/2 (A + I) D^-1/2`, built from
  the training interactions only.
* Each layer `k` has two learnable `d × d` transformation matrices `W1[k]`,
  `W2[k]` (Xavier-uniform init) and a LeakyReLU (`alpha = 0.2`):

  ```text
  side    = P @ E^(k)                          (neighbour aggregation)
  sum_msg = side @ W1[k]                       (transformed sum message)
  bi_msg  = (E^(k) * side) @ W2[k]             (element-wise interaction message)
  E^(k+1) = LeakyReLU(sum_msg + bi_msg)
  E^(k+1) = dropout(E^(k+1))                   (message dropout, p = ngcf_dropout)
  E^(k+1) = E^(k+1) / ||E^(k+1)||_2            (L2 normalisation per layer)
  ```

* Initial embeddings: Xavier-uniform. Final embeddings: **concatenation** of all
  layers `[E^(0); …; E^(K)]`, dimension `(K + 1) · d`.
* Trained with the same shared BPR recipe as LightGCN / MF-BPR (sampler, loss,
  Adam, L2 on layer-0 embeddings, mini-batches, validation checkpointing,
  CPU/CUDA, configurable `embedding_dim`, `n_layers`, `ngcf_dropout`).
* **Gradient checkpointing.** During training, each propagation layer runs under
  `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, so layer
  activations are recomputed in the backward pass instead of being stored. This
  cuts NGCF's activation memory by several times and was required to fit the
  full-graph propagation of Amazon-Book (144,242 nodes) in the ~7 GB RAM of the
  target CPU-only machine. The dropout RNG state is preserved, so the model
  outputs are unchanged. Checkpointing is active only while training under
  `torch.enable_grad()`; evaluation propagates normally. It can be disabled with
  the `gradient_checkpointing=False` constructor argument.
* **Layer-wise batch gather.** The trainer obtains the per-layer embeddings
  from `NGCF.propagate_layers()` and gathers only the `(u, +, -)` batch rows
  of each layer before concatenating them, so the training loss never
  materialises the full `(num_nodes, (K + 1) · d)` concatenated embedding or
  its gradient. It computes exactly the same batch embeddings as
  `propagate(...)[rows]` (§6.4).

### 1.4 ItemKNN (`recommendation/baselines/item_knn.py`)

* Binary interaction matrix `R` (users × items) built from the **training**
  interactions only.
* Item-item **cosine similarity**, computed block-wise (rows of items at a time,
  `block_size = 1024`) with sparse matrix products: `sim(i, j) = R[:, i]·R[:, j] / (||R[:, i]||·||R[:, j]||)`.
  Similarity is normalized to `[0, 1]` by the cosine denominator.
* For every item only its `knn_k_neighbors` most similar items are kept
  (self-similarity excluded); rows stay in descending-similarity order so
  `truncate(k)` can later produce any smaller-`K` variant from the same fit.
* Score of a user for a candidate item is the sum of similarities to the items
  in the user's **training** history:
  `score(u, i) = Σ_{j ∈ history(u)} sim(i, j)` (sparse `history @ S^T`).
* Validation and test interactions are **never** used for the similarity
  matrix or for user histories. The shared evaluator additionally masks every
  training item of the user before ranking, so already-seen items are never
  recommended.
* No training loop, no loss. Fitted model = sparse top-K neighbour matrix (+
  metadata); saved as a checkpoint (`saved_models/item_knn_best.pt`).

---

## 2. Fair-comparison protocol

* **Same data**: the processed Amazon-Book dataset
  (`dataset/processed/amazon-book/`): 52,643 users, 91,599 items,
  2,167,218 train / 213,512 validation / 603,378 test interactions. ID mappings
  and splits come from the existing Milestone-1 preprocessing; no algorithm gets
  its own split.
* **Training data only for fitting**: graph adjacency (LightGCN `A`, NGCF
  `A + I`), MF-BPR negatives, ItemKNN similarities, sampler positives and
  sampler negatives all come from the training split.
* **Validation for selection**: hyperparameters are chosen on the validation
  split (`tune_models.py`), and the best checkpoint of each trainable model is
  the epoch with the best validation Recall@20 (`trainer.py`).
* **Test only for final evaluation**: `run_comparison.py` evaluates the saved
  best checkpoint **once** on the test split through
  `evaluate_algorithm_checkpoint(..., split="test")`. No test interaction is
  used for training, negative sampling, similarity construction, checkpoint
  selection or tuning.
* **Same evaluator for everything**: every algorithm is scored by
  `recommendation.evaluation.evaluate_ranking` – full ranking over all 91,599
  items (no sampled negatives), history masking (`-inf`), same Recall@K /
  NDCG@K code path, same `k = 20`.
* **Same per-user sampling budget**: LightGCN, NGCF and MF-BPR each sample
  `samples_per_user = 4` triples per training user per epoch
  (52,643 × 4 = 210,572 triples/epoch). The graph models need the larger batch
  size (32,768) only because of propagation cost; MF-BPR uses batch 8,192 with
  the same number of triples per epoch.
* **Same regularization / optimizer knob**: Adam, `lr = 0.001`,
  `weight_decay = 1e-4` (L2 on layer-0 embeddings) for all three trainable
  models; NGCF keeps its own layer dropout (`ngcf_dropout = 0.1`).
* **History masking**:
  * validation evaluation: targets = validation items, masked history =
    training items;
  * test evaluation: targets = test items, masked history = training **and**
    validation items (the full known history before test).
* **Only users with at least one held-out target** contribute to the mean.

Leakage / fairness tests (all in the pytest suite):

| Test file | What it proves |
| --- | --- |
| `tests/test_evaluator_shared.py` | the shared evaluator equals the legacy LightGCN evaluator; history masking; batching; checkpoint evaluation for all 4 models; test evaluation masks train + valid history |
| `tests/test_comparison_leakage.py` | sampler never picks interactables as negatives; training loss trajectory does not depend on validation/test splits (LightGCN, MF-BPR, NGCF); validation checkpoint eval does not depend on test split; end-to-end `tune_models.main` → `run_comparison.main`; failures are reported, never fabricated |
| `tests/test_baselines.py` | adjacency is built from training interactions only; ItemKNN similarity is invariant to validation/test interactions; adjacency nnz counts (LightGCN no self-loops, NGCF with self-loops) |
| `tests/test_sampler.py`, `tests/test_evaluate.py` | sampler invariants; metric correctness on hand-computed cases |

---

## 3. How Recall@20 and NDCG@20 are computed

Implemented once in `recommendation/evaluation/metrics.py` and used for every
algorithm:

```text
Recall@K(u) = |T_u ∩ topK(u)| / |T_u|

DCG@K(u)    = Σ_{r = 1..K}  1[topK(u)[r] ∈ T_u] / log2(r + 1)
NDCG@K(u)   = DCG@K(u) / IDCG@K(u),
              IDCG@K(u) = Σ_{r = 1..min(|T_u|, K)} 1 / log2(r + 1)
```

* Binary relevance: an item is either a held-out target (`T_u`, validation or
  test split items of `u`) or not.
* **Full ranking**: `evaluate_ranking` scores the user against **all**
  `num_items = 91,599` items (`user_embeddings[batch] @ item_embeddings.T`;
  ItemKNN uses the sparse `history @ S^T` scores), sets the user's known history
  to `-inf`, and takes `torch.topk(scores, k)`.
* The reported Recall@20 / NDCG@20 is the **macro average over all evaluated
  users** (all test users for test, all validation users for validation).
* Users are processed in batches (`eval_batch_size = 256`) – purely a memory
  knob, results do not depend on the batch size (tested).

---

## 4. How to run

All commands are run from the project root
(`D:\Graduation\LightGCN-Ecommerce`) with the venv active
(`.venv/Scripts/python.exe` on Windows). The default device is `auto`
(CUDA if available, otherwise CPU).

```bash
# 1. Hyperparameter tuning on the validation split (writes best_configs.json)
python experiments/tune_models.py

# 2. Final training + evaluation on validation and test (reads best_configs.json)
python experiments/run_comparison.py

# Re-evaluate saved checkpoints without retraining
python experiments/run_comparison.py --skip-train

# Run a subset of algorithms
python experiments/tune_models.py --models lightgcn mf_bpr
python experiments/run_comparison.py --models ngcf item_knn

# Smoke test on the synthetic sample dataset (artifacts prefixed sample_)
python experiments/tune_models.py --sample
python experiments/run_comparison.py --sample

# Override the search grid with a JSON file {model: [config, ...]}
python experiments/tune_models.py --grid my_grid.json

# Tests
python -m pytest
```

Useful flags: `--device {auto,cpu,cuda}`, `--seed` (default 42), `--epochs`
(final training epochs override), `--best-configs FILE`,
`--processed-dir`, `--results-dir`, `--figures-dir`, `--saved-models-dir`.

Both scripts are **resumable**: `tune_models.py` rewrites
`results/tuning_results.csv` and `results/best_configs.json` after each
algorithm; `run_comparison.py` merges previous rows of
`results/comparison_results.csv` and rewrites the CSV and Markdown table after
each algorithm. A failed algorithm is recorded with `status = error`, its error
message, empty metrics and a `—` row in the table; the script exits non-zero.
Logs of the real runs are kept in `results/logs/`: `real_tuning.log`, and
`real_comparison.log` for the first combined run plus
`real_comparison_lightgcn.log` / `real_comparison_ngcf.log` for the reruns
described in §6.4.

---

## 5. Hyperparameter tuning (real Amazon-Book, validation split only)

Selection rule: **max validation Recall@20, validation NDCG@20 as tie-break**
(`best_configs.json : _meta.selection_rule`, `"test_split_used": false`).

### 5.1 Search grids (`DEFAULT_GRID` in `tune_models.py`)

| Algorithm | Candidates | Fixed during tuning |
| --- | --- | --- |
| LightGCN | `embedding_dim ∈ {32, 64, 128}` | `n_layers = 3`, lr 0.001, wd 1e-4, 4 epochs, batch 32,768, 4 samples/user |
| MF-BPR | `embedding_dim ∈ {32, 64, 128}` | lr 0.001, wd 1e-4, 12 epochs, batch 8,192, 4 samples/user |
| NGCF | `(embedding_dim, n_layers) ∈ {(64,2), (64,3), (32,3)}`, `ngcf_dropout = 0.1` | lr 0.001, wd 1e-4, 4 epochs, batch 32,768, 4 samples/user |
| ItemKNN | `knn_k_neighbors ∈ {20, 50, 100, 200}` | cosine similarity, training interactions only |

The grids are deliberately small so that tuning completes on an ordinary CPU
computer (~38 min for all 13 candidates: LightGCN 11.5 min, MF-BPR 5 min,
NGCF 16.5 min, ItemKNN 5 min). `lr` and `weight_decay` are
configurable (`Config`, `--grid` file) but were not searched: lr was fixed at
the standard LightGCN value 0.001.

Known budget limits of the grid (documented for the thesis):

* NGCF `embedding_dim = 128` was **not** searched: its concatenated final
  representation has `(n_layers + 1) · d` dimensions (512 for 128 × 3), which
  makes full-ranking scoring on CPU too expensive for this machine.
* LightGCN / MF-BPR / NGCF tuning uses a short epoch horizon (4 / 12 / 4
  epochs) – the ranking after tuning is coarse for the slowly learning models
  (see §6).

### 5.2 Actual tuning results (`results/tuning_results.csv`)

| Algorithm | Hyperparameters | Valid Recall@20 | Valid NDCG@20 | Train time |
| --- | --- | --- | --- | --- |
| LightGCN | `embedding_dim = 32` | 0.000507 | 0.000261 | 195 s |
| LightGCN | `embedding_dim = 64` | 0.000662 | 0.000435 | 210 s |
| **LightGCN** | **`embedding_dim = 128`** | **0.001038** | **0.000656** | 283 s |
| MF-BPR | `embedding_dim = 32` | 0.000262 | 0.000154 | 72 s |
| MF-BPR | `embedding_dim = 64` | 0.000154 | 0.000087 | 90 s |
| **MF-BPR** | **`embedding_dim = 128`** | **0.000362** | **0.000180** | 140 s |
| NGCF | `embedding_dim = 64, n_layers = 2` | 0.036871 | 0.020180 | 279 s |
| **NGCF** | **`embedding_dim = 64, n_layers = 3`** | **0.037065** | **0.020413** | 374 s |
| NGCF | `embedding_dim = 32, n_layers = 3` | 0.025160 | 0.013697 | 339 s |
| **ItemKNN** | **`knn_k_neighbors = 20`** | **0.181184** | **0.121279** | 56 s |
| ItemKNN | `knn_k_neighbors = 50` | 0.175929 | 0.117161 | 78 s |
| ItemKNN | `knn_k_neighbors = 100` | 0.172048 | 0.114175 | 78 s |
| ItemKNN | `knn_k_neighbors = 200` | 0.167818 | 0.111346 | 55 s |

All 13 candidates finished with `status = ok` (no tuning failures). ItemKNN is
non-parametric: the similarity matrix is built once (top-200, 37 s) and each
`K` candidate only re-evaluates on the validation split.

### 5.3 Selected configurations (`results/best_configs.json`)

| Algorithm | Selected hyperparameters | Tuning valid Recall@20 | Tuning valid NDCG@20 |
| --- | --- | --- | --- |
| LightGCN | `embedding_dim = 128` | 0.001038 | 0.000656 |
| MF-BPR | `embedding_dim = 128` | 0.000362 | 0.000180 |
| NGCF | `embedding_dim = 64, n_layers = 3, ngcf_dropout = 0.1` | 0.037065 | 0.020413 |
| ItemKNN | `knn_k_neighbors = 20` | 0.181184 | 0.121279 |

Final training budgets (`FINAL_TRAINING` in `run_comparison.py`): LightGCN
20 epochs, MF-BPR 20 epochs, NGCF 15 epochs, all with `lr = 0.001`,
`weight_decay = 1e-4`, `samples_per_user = 4`, `eval_batch_size = 256`
(batch 32,768 for the graph models, 8,192 for MF-BPR); ItemKNN
`block_size = 1024`.

## 6. Final comparison results (real Amazon-Book, test split)

Produced by `experiments/run_comparison.py` on 2026-12-17 from the saved best
checkpoint of every algorithm (`best_configs.json`) with the single shared
full-ranking evaluator. All four algorithms finished with `status = ok`
(`results/comparison_results.csv`). Every number below is copied from
`results/comparison_table.md` / `results/comparison_results.csv` — no value is
invented or edited.

### 6.1 Comparison table (test split — final evaluation)

Full ranking over all 91,599 items, known history masked (train ∪ validation),
52,639 test users, K = 20 (same order as `comparison_results.csv`):

| Algorithm | Recall@20 | NDCG@20 |
| --- | --- | --- |
| LightGCN | 0.0109 | 0.0084 |
| MF-BPR | 0.0005 | 0.0004 |
| NGCF | 0.0179 | 0.0136 |
| ItemKNN | 0.0667 | 0.0557 |

Exact values (6 decimals, including the validation split used for model
selection):

| Algorithm | Test Recall@20 | Test NDCG@20 | Valid Recall@20 | Valid NDCG@20 |
| --- | --- | --- | --- | --- |
| LightGCN | 0.010884 | 0.008422 | 0.021918 | 0.012266 |
| MF-BPR | 0.000454 | 0.000396 | 0.000808 | 0.000414 |
| NGCF | 0.017852 | 0.013643 | 0.044943 | 0.024375 |
| ItemKNN | 0.066687 | 0.055689 | 0.181163 | 0.121265 |

### 6.2 Final run per algorithm

| Algorithm | Hyperparameters (selected on validation) | Epochs | Best epoch | Test Recall@20 | Test NDCG@20 | `train_seconds` |
| --- | --- | --- | --- | --- | --- | --- |
| LightGCN | `embedding_dim = 128`, `n_layers = 3` | 20 | 16 | 0.010884 | 0.008422 | 10,942.6 s * |
| MF-BPR | `embedding_dim = 128` | 20 | 20 | 0.000454 | 0.000396 | 1,301.8 s |
| NGCF | `embedding_dim = 64`, `n_layers = 3`, `ngcf_dropout = 0.1` | 15 | 15 | 0.017852 | 0.013643 | 3,061.6 s |
| ItemKNN | `knn_k_neighbors = 20` (cosine) | — | — | 0.066687 | 0.055689 | 94.3 s |

Common to the three trainable models: `lr = 0.001` (Adam),
`weight_decay = 1e-4` (L2 on layer-0 embeddings), `samples_per_user = 4`,
`eval_batch_size = 256`, batch 32,768 (LightGCN, NGCF) / 8,192 (MF-BPR),
seed 42. `train_seconds` is the CSV column: training + per-epoch validation
(for ItemKNN: similarity fit + in-fit validation evaluation); it excludes the
final valid/test evaluations (~50–75 s per split).

\* LightGCN epoch 15 alone took 8,604 s because the machine was suspended
during that epoch; the other 19 epochs took 102–229 s each, so the active
compute is ≈ 2,338 s (~39 min).

### 6.3 Training and validation curves (actual)

* **Training loss** (`comparison_training_loss.png`, `results/<model>_history.csv`):
  LightGCN 0.6900 → 0.5618 over 20 epochs; MF-BPR 0.6953 → 0.6232 over 20
  epochs; NGCF 0.4038 → 0.1864 over 15 epochs. (The losses are not on the
  same scale: NGCF's BPR loss starts much lower because its L2-normalised
  concatenated embeddings produce larger, better-separated scores early.)
* **Validation Recall@20 / NDCG@20 per epoch**
  (`comparison_validation_recall.png`, `comparison_validation_ndcg.png`):
  LightGCN climbs from 0.0003 to **0.021918 / 0.012266 at epoch 16** and then
  stays flat (0.0215–0.0219) while its training loss keeps falling — the saved
  best checkpoint is epoch 16; MF-BPR is still improving when its budget ends
  (best epoch 20: 0.000808 / 0.000414); NGCF is still improving when its
  budget ends (best epoch 15: 0.044943 / 0.024375). ItemKNN has no training
  curve.
* Per-model figures: `figures/<model>_training_loss.png`,
  `figures/<model>_validation_recall.png`, `figures/<model>_validation_ndcg.png`.

### 6.4 The first final run failed with OOM — what was changed

The first combined final run (log `results/logs/real_comparison.log`) produced
`ok` rows for MF-BPR and ItemKNN, but LightGCN and NGCF hit CPU out-of-memory
on the ~7 GB RAM, CPU-only machine. They were recorded as `status = error`
rows: no score reported, a `—` row in `comparison_table.md`, exit code 1.

* **LightGCN** failed at epoch 7:
  `RuntimeError: DefaultCPUAllocator: not enough memory: you tried to allocate 73851904 bytes`
  inside the layer combination `torch.stack(layer_embeddings, dim=1).mean(dim=1)`
  (the `(144,242, 4, 128)` stacked tensor and its gradient).
  *Fix (mathematically identical):* `LightGCN.propagate` now accumulates the
  layer sum incrementally and divides by `K + 1` (§1.1); a gradient-equivalence
  test was added in `tests/test_lightgcn.py`. Peak working set ~1.28 GB → ~956 MB.
* **NGCF** failed at epoch 2:
  `... you tried to allocate 36925952 bytes` while materialising the full
  `(144,242, 256)` concatenated embeddings and their gradient during training.
  *Fix (mathematically identical):* `NGCF.propagate_layers()` returns
  `[E^(0), …, E^(K)]` and `trainer._batch_triples` gathers only the
  `(u, +, -)` rows of each layer and concatenates those batch slices (the full
  `propagate(...)[rows]` is no longer materialised, §1.3). Peak working set
  ~1,187 MB → ~873 MB.
  (During development NGCF had already needed per-layer gradient
  checkpointing, §1.3, because of the same RAM limit.)

After a full green test run (118 tests), LightGCN and NGCF were re-run in
fresh processes — `run_comparison.py --models lightgcn` (log
`real_comparison_lightgcn.log`) and then `--models ngcf` (log
`real_comparison_ngcf.log`). The script merges with the existing MF-BPR /
ItemKNN rows and rewrites `comparison_results.csv`, `comparison_table.md` and
the comparison figures after each algorithm. Both reruns finished with
`status = ok`; the final CSV has four `ok` rows and no error.

### 6.5 Reading the comparison honestly

* **Within this protocol LightGCN does not beat the baselines**: test
  Recall@20 is ItemKNN 0.0667 > NGCF 0.0179 > LightGCN 0.0109 > MF-BPR 0.0005
  (the same order holds on validation). This is reported as measured.
* **The embedding models are far from converged.** With `lr = 0.001` and 7
  mini-batches per epoch, 20 / 20 / 15 epochs are only 140 / 520 / 105
  optimizer steps. NGCF learns much faster in this short regime (its
  validation metrics are already substantial at epoch 1); LightGCN takes off
  only after epoch 4–5 and plateaus at epoch 16; MF-BPR is still improving
  when its budget ends. The comparison therefore characterises the four
  algorithms **under this CPU-feasible budget**, not at convergence; the
  original papers train for ~1000 epochs on GPUs.
* **ItemKNN is a strong baseline on this sparse dataset** (cosine item-item
  similarity, K = 20): no training is required and its test Recall@20 (0.0667)
  is ~3.7× NGCF and ~6× LightGCN in this regime.
* **No leakage between algorithms**: all four share the same training-only
  graphs / similarities, sampler, loss, evaluator, masking and splits (tests
  in §2). NGCF's edge over LightGCN is a model property, not a protocol
  difference.
* **ItemKNN tiny tuning/final difference**: `tuning_results.csv` shows valid
  Recall@20 0.181184 for K = 20; the final re-evaluation gives 0.181163. The
  tuning run truncates a top-200 neighbour matrix to its first 20 entries
  (`ItemKNN.truncate`), while the final run fits K = 20 directly. Item rows
  whose cosine similarities are tied at the 20th position can keep a different
  tied item (`np.argpartition` tie-breaking): 31,045 of the 91,599 rows differ
  only by tied boundary items, although both matrices have the same nnz and
  the same boundary similarity values (verified). K, the training-only
  similarity data and the evaluator are identical; the difference is 2.1e-5
  (≈ 0.01 %).

---

## 7. Output files

| Path | Content |
| --- | --- |
| `results/tuning_results.csv` | every tuning candidate (status, metrics, hyperparameters, error) |
| `results/best_configs.json` | selected configuration per algorithm + selection metadata (`test_split_used: false`) |
| `results/comparison_results.csv` | one row per algorithm: test Recall@20 / NDCG@20, validation metrics, best epoch, train time, hyperparameters, status, error, paths |
| `results/comparison_table.md` | the comparison table (Algorithm \| Recall@20 \| NDCG@20) + validation table + errors section |
| `results/<model>_history.csv` | per-epoch training loss, validation Recall@20 / NDCG@20, epoch time (trainable models) |
| `results/<model>_valid_results.csv`, `<model>_test_results.csv` | the checkpoint-evaluation rows written by `evaluate_algorithm_checkpoint` |
| `results/<model>_config.json` | full config snapshot of the final run |
| `results/tuning/tune_<model>_<i>_history.csv`, `_config.json` | per tuning candidate history and config |
| `results/logs/real_tuning.log`, `real_comparison.log`, `real_comparison_lightgcn.log`, `real_comparison_ngcf.log` | console logs of the real runs (first combined run + LightGCN / NGCF reruns, §6.4) |
| `figures/comparison_recall_at_20.png` | Recall@20 bar chart, all algorithms |
| `figures/comparison_ndcg_at_20.png` | NDCG@20 bar chart, all algorithms |
| `figures/comparison_training_loss.png` | training loss curves of the trainable models |
| `figures/comparison_validation_recall.png` | validation Recall@20 per epoch |
| `figures/comparison_validation_ndcg.png` | validation NDCG@20 per epoch |
| `figures/<model>_training_loss.png`, `<model>_validation_recall.png`, `<model>_validation_ndcg.png` | per-model curves |
| `saved_models/<model>_best.pt` | best checkpoint per algorithm (weights/optimizer for trainable models, neighbour matrix for ItemKNN) |
| `saved_models/tuning/tune_<model>_<i>_best.pt` | best checkpoint of each tuning candidate |

Files prefixed `sample_` in `results/`, `figures/`, `figures/tuning/` and
`saved_models/` come from the synthetic sample dataset and are smoke-test
artifacts only.

---

## 8. Environment, runtime and memory

* Target machine: Windows 11, 8 CPU cores, **no CUDA** (PyTorch CPU build),
  ~7.2 GB RAM. Everything also runs on CUDA automatically (`--device auto`).
* The graph models propagate over the full graph each step
  (LightGCN: `A_hat @ E`; NGCF: `P @ E` per layer with `W1/W2`, LeakyReLU,
  dropout, L2 norm, concatenation). Measured cost (batch 32,768,
  `samples_per_user = 4`, 7 steps/epoch):
  * LightGCN 128 × 3: ~8–10 s/step (~52–63 s of training per epoch), peak
    working set ~956 MB after the memory-lean layer mean (§6.4); the final
    run measured 102–229 s per epoch *including* the per-epoch validation;
  * NGCF 64 × 3 with gradient checkpointing and layer-wise batch gather:
    ~10 s/step (~65–84 s of training per epoch), peak working set ~873 MB
    after the gather (§6.4) (without checkpointing NGCF exhausted the ~7 GB
    RAM during backward); the final run measured 159–253 s per epoch including
    the per-epoch validation;
  * MF-BPR 128: ~7 s of training per epoch (26 steps/epoch at batch 8,192),
    no graph; the final run measured 54–90 s per epoch including the per-epoch
    validation;
  * full-ranking evaluation of one split with `eval_batch_size = 256`:
    ~50 s (LightGCN / MF-BPR), ~75 s (NGCF, 256-dim concatenated embeddings).
* ItemKNN: block cosine product + top-K selection ~25–37 s (top-200 matrix);
  each validation evaluation ~55–78 s; final fit (K = 20) + validation
  evaluation 94.3 s (`train_seconds`).
* During tuning the validation metrics are computed only at the last epoch of
  each candidate (`validate_every = epochs`, intermediate history rows are
  `nan`); during the final comparison every epoch is validated (best
  checkpoint selection).

---

## 9. Limitations and failed experiments

* **Small epoch budget on CPU.** The absolute Recall@20 / NDCG@20 of the
  embedding models are low: with `lr = 0.001` and 7 mini-batches per epoch,
  20 epochs are only 140 optimizer steps. The tuned configurations are
  therefore the best *within this budget*, not converged optima. Reproducing
  the numbers of the original papers would require GPU-scale training.
* **Tuning horizon is short.** LightGCN and MF-BPR were tuned after 4 and 12
  epochs; their validation metrics there (≤ 0.001) are close to noise, so the
  "best" embedding dimension for them is weakly identified (though both the
  fixed final budget and the tuning rule were applied identically for every
  candidate). ItemKNN shows a clear, monotone effect: smaller `K` beats larger
  `K` on validation (0.1812 → 0.1678), so `K = 20` was selected.
* **NGCF grid excludes `embedding_dim = 128`** (see §5.1) and only searches 3
  of the `(dim, layers)` combinations.
* **Learning rate and L2 were not searched** (fixed to the standard LightGCN
  values 0.001 / 1e-4); they are configurable through `Config` / `--grid`.
* **Single seed** (42) per configuration; no variance estimate over seeds.
* **LightGCN does not outperform the baselines under this budget.** Test
  Recall@20: ItemKNN 0.0667 > NGCF 0.0179 > LightGCN 0.0109 > MF-BPR 0.0005
  (§6.1). The embedding models are far from converged at 140 / 520 / 105
  optimizer steps, so this is a statement about the protocol, not about the
  algorithms at convergence (§6.5). Reproducing the original papers' numbers
  needs GPU-scale training.
* **NGCF faster early learning.** After the same short budgets NGCF's
  validation Recall@20 is much higher than LightGCN's and MF-BPR's. This is a
  property of the model (per-layer `W1/W2` transformations, nonlinearity and
  L2-normalized concatenated representations produce a usable ranking much
  earlier), not a data leak: all four algorithms share the same adjacency
  source (training interactions only), sampler, loss, evaluator and masking
  (verified by the leakage tests listed in §2).
* **Failed experiments (real data).** Two CPU out-of-memory incidents happened
  on the ~7 GB RAM machine before the four final results existed (full detail
  in §6.4):
  * during development, NGCF 64 × 2 on the full Amazon-Book graph failed with
    `RuntimeError: DefaultCPUAllocator: not enough memory` during backward;
    per-layer gradient checkpointing (§1.3) fixed it and all tuning candidates
    ran;
  * in the first combined final run, LightGCN failed at epoch 7 (73.8 MB
    allocation inside the stacked layer mean) and NGCF failed at epoch 2
    (36.9 MB allocation); they were recorded as `status = error` rows (no
    score reported, `—` rows in the table, exit code 1). A memory-lean
    LightGCN layer mean and NGCF's layer-wise batch gather — both
    mathematically identical to the original computation — fixed both, and
    the reruns completed with `status = ok`.

  The final `results/comparison_results.csv` has four `ok` rows and no failed
  algorithm. Any earlier run that fails on a smaller machine is reported the
  same way: an error row in the CSV, a `—` row in the table, a non-zero exit
  code — scores are never fabricated.
