# Algorithm comparison results

Dataset: amazon-book | full-ranking evaluation (all items, known history masked) | top-K = 20 | updated 2026-12-17T22:12:54

## Test split (final evaluation)

| Algorithm | Recall@20 | NDCG@20 |
| --- | --- | --- |
| LightGCN | 0.0109 | 0.0084 |
| MF-BPR | 0.0005 | 0.0004 |
| NGCF | 0.0179 | 0.0136 |
| ItemKNN | 0.0667 | 0.0557 |

## Validation split (used for hyperparameter / model selection)

| Algorithm | Recall@20 | NDCG@20 |
| --- | --- | --- |
| LightGCN | 0.0219 | 0.0123 |
| MF-BPR | 0.0008 | 0.0004 |
| NGCF | 0.0449 | 0.0244 |
| ItemKNN | 0.1812 | 0.1213 |

Test metrics are computed once from the saved best checkpoint with the shared evaluator (`recommendation.evaluation.evaluate_ranking`). Rows marked — failed or were not run; no score is reported for them.
