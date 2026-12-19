# Algorithm comparison results

Dataset: sample (synthetic) | full-ranking evaluation (all items, known history masked) | top-K = 20 | updated 2026-12-17T16:26:49

## Test split (final evaluation)

| Algorithm | Recall@20 | NDCG@20 |
| --- | --- | --- |
| LightGCN | 0.4683 | 0.2055 |
| MF-BPR | 0.0706 | 0.0328 |
| NGCF | 0.4639 | 0.2140 |
| ItemKNN | 0.4739 | 0.2068 |

## Validation split (used for hyperparameter / model selection)

| Algorithm | Recall@20 | NDCG@20 |
| --- | --- | --- |
| LightGCN | 0.4800 | 0.1645 |
| MF-BPR | 0.1167 | 0.0375 |
| NGCF | 0.4833 | 0.1602 |
| ItemKNN | 0.4517 | 0.1506 |

Test metrics are computed once from the saved best checkpoint with the shared evaluator (`recommendation.evaluation.evaluate_ranking`). Rows marked — failed or were not run; no score is reported for them.
