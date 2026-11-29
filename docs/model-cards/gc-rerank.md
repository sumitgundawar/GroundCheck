# gc-rerank

Cross-encoder that reorders retrieval candidates (query, passage) for label questions. It never decides whether to answer.

## Contract
- Only reorders. The hybrid retriever's top candidates (pool 20) are rescored; the top-k are returned with their original cosine scores. The retrieval gate uses `RankedResults.gate_score`, the best cosine of the original top-k, so reordering cannot turn a refusal into an answer (`app/models/rerank.py`, `retrieval.search`, one line in `pipeline.run`). Invariants are checked in code and fall back to the original list; property tests in `tests/test_rerank.py`.
- Off by default. `GC_MODEL_RERANK=shadow` logs reorderings and returns the original order; `enforce` returns the reordered list. No weights, onnxruntime or tokenizers means no change. `GC_RERANK_POOL` overrides the pool size.

## Model
Fine-tuned sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0) with a one-logit head, listwise softmax loss over 1 positive and 7 negatives, int8 ONNX (about 22M parameters), about 130 ms per 12 passages on 3 loaded CPU threads (about 220 ms for the pool of 20). int8 vs fp32 score correlation 0.977. Weights in `models/gc-rerank` (gitignored). Rerankers fine-tuned on MS MARCO were not used because of its licence terms. A first run from the raw MiniLM-L6-H384 base did not converge in the time available and was discarded.

## Data (tier A)
Questions and passages come from the TRAIN split of the real FDA labels (DailyMed, US public domain, licence unverified in the manifest). Positives: passages of the same label holding the expected section's text. Negatives: the retriever's own candidates restricted to train-split labels, plus random train passages. 8,878 training queries, templated questions (16 section groups), no dev or test label used. Selection on dev; test read once.

## Results (`eval/rerank_metrics.json`)
Hybrid candidates, top 20, answerable questions:
| split | system | R@1 | R@4 | R@10 | MRR@20 |
|---|---|---|---|---|---|
| dev (1,500) | hybrid | 0.285 | 0.523 | 0.685 | 0.413 |
| dev | rerank pool 20 | 0.636 | 0.765 | 0.799 | 0.697 |
| test (2,000) | hybrid | 0.335 | 0.572 | 0.727 | 0.461 |
| test | rerank pool 12 | 0.626 | 0.738 | 0.759 | 0.683 |
| test | rerank pool 20 | 0.619 | 0.778 | 0.824 | 0.693 |

End-to-end ext-labels-qa (test split, stratified sample of 800: 571 answerable, 229 must-refuse; `eval/rerank_ext_eval.test.json`):
| | off | enforce |
|---|---|---|
| correct end to end (answerable) | 0.755 (431/571) | 0.751 (429/571) |
| answered (answerable) | 0.955 | 0.967 |
| absent-section questions answered | 21/229 | 26/229 |
| questions about a medicine not in the corpus answered | 0 | 0 |
| latency p50 / p95 ms | 120 / 246 | 379 / 1,694 |

The retrieval gains do not carry through to the answer: end-to-end correctness is unchanged (within noise) and a few more absent-section questions get answered from a neighbouring section, because the better-ranked passage of the same label now passes the later guards. The default stays off; do not enable enforce on this evidence.

## Limits
Under-trained (stopped at about 2,400 steps). Templated questions: gains on clinician-written phrasing are untested. English only. Not run on BioASQ. Shadow mode not run on real traffic.
