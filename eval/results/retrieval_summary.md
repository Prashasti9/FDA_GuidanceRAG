| Mode | Recall@5 | MRR@5 | Single | Keyword | Multi (any) | Multi (all) | Median ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| vector | 85% | 0.61 | 84% | 75% | 100% | n/a | 226 | 464 |
| hybrid | 88% | 0.62 | 89% | 75% | 100% | n/a | 248 | 366 |
| hybrid_rerank | 92% | 0.73 | 93% | 83% | 100% | n/a | 564 | 745 |
| hybrid_rerank_cohere | 98% | 0.87 | 98% | 100% | 100% | n/a | 966 | 1928 |

66 answerable questions. At this sample size each recall figure carries roughly +/-10 points of uncertainty, so treat small gaps as ties.

Abstention signal preview (higher gap = easier to set a refusal threshold):
- `hybrid_rerank` top_score median: answerable **+5.918** vs unanswerable **+0.021**
- `hybrid_rerank_cohere` top_score median: answerable **+1.000** vs unanswerable **+0.321**
