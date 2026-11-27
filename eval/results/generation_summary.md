| Mode | Answered | Wrong refusals | Forced refusals | Correct refusals | Citations valid | Cited right page | Faithfulness | Answer relevancy | Median s | p95 s | ~Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vector | 92% (61/66) | 8% (5/66) | 0 | 100% (12/12) | 100% (61/61) | 82% (50/61) | 0.98 (n=61) | 0.88 (n=61) | 2.0 | 4.4 | $0.04 |
| hybrid_rerank | 100% (66/66) | 0% (0/66) | 0 | 100% (12/12) | 100% (66/66) | 85% (56/66) | 0.98 (n=66) | 0.89 (n=66) | 2.3 | 4.8 | $0.04 |
| hybrid_rerank_cohere | 98% (65/66) | 2% (1/66) | 1 | 100% (12/12) | 100% (65/65) | 91% (59/65) | 0.97 (n=65) | 0.89 (n=65) | 3.0 | 5.7 | $0.04 |

Refusals are not yet driven by the retrieval score - the model decides on its own. Calibrating a score threshold is the next step.
Judge: gpt-4o-mini, temperature 0. Cost is a rough estimate from assumed list prices.

Vague questions (no right answer; shown for interest):
- `vector`: refused 6 of 8 vague questions
- `hybrid_rerank`: refused 5 of 8 vague questions
- `hybrid_rerank_cohere`: refused 3 of 8 vague questions
