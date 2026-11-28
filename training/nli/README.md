# gc-nli model card

Claim-entailment cross-encoder: given a source passage (one or two sentences) and a claim, it returns
P(entailed), P(neutral), P(contradicted). It is optional, off by default (`GC_MODEL_NLI=off|shadow|enforce`),
and can only make a verification verdict stricter (see `app/models/base.py`, `tests/test_nli_integration.py`).

- Base model: `microsoft/deberta-v3-small` (MIT, 44M backbone + 98M embeddings, embeddings frozen). Chosen
  after checking the Hub on 2026-11-28: no biomedical NLI small model with a clear licence exists; the
  MIT biomedical encoder BioClinical-ModernBERT-base (150M) was too slow for the budget on this laptop.
  Weights: `data/models/gc-nli/` (int8 ONNX, gitignored). Use `GC_MODEL_NLI_PATH=data/models/gc-nli`.
- Training data (tier A only; hashes in `data/models/gc-nli/manifest.json`, `eval/benchmarks/*.manifest.json`):
  - gc-verify-perturb train split (282,531 pairs built, 48,000 used): synthetic perturbations of real DailyMed
    label sentences, split by ingredient. Licence recorded as public domain (US Government) in the registry but
    NOT verified (`licence_verified: false`). Shipping the weights depends on that being confirmed.
  - PubHealth train (MIT): explanation is the source, true is entailed, false is contradicted.
  - MedHallu `pqa_artificial`, 90% by question (MIT): ground truth entailed, hallucinated answer labelled
    contradicted (an approximation: hallucinations are often unsupported rather than contradicted).
  - Not used: MNLI (mixed, unverified licence), SNLI (unverified), SciFact and HealthVer (tier B, evaluation only).
- Training: 2,600 steps (~29k examples, less than one epoch of the mix), batch 12, lr 3e-5, label smoothing 0.05,
  MPS, 80 min. Dev macro-F1 was still rising at the last step (0.806, 0.874, 0.889, 0.902): undertrained.
- Selection: checkpoint, temperature (0.9466) and contradiction threshold chosen on dev only
  (perturb dev, PubHealth validation, MedHallu 10% held-out questions). Test was read once, on the exported int8 model
  (`eval/nli_metrics.json`).
- Threshold: P(contradicted) >= 0.9455, chosen on dev (1% false flag on pooled dev entailed). Label smoothing 0.05
  caps the model's confidence near 0.97, so any threshold above that switches it off (a first 0.99 attempt
  did exactly that and changed nothing). The neutral veto is off (threshold above 1): not evaluated.

## Test results (held out, int8 ONNX, threshold 0.9455 as calibrated on dev)

| Set | n | 3-way macro-F1 | contradiction recall / false flag on entailed at tau |
|---|---|---|---|
| gc-verify-perturb test (75 labels not in train) | 20,000 | 0.994 | 0.987 / 0.36% |
| MedHallu pqa_labeled (A, external) | 2,000 | 0.773 | 0.072 / 0.9% (recall 0.376 at 5% false flag) |
| PubHealth test (A, external) | 987 | 0.824 | 0.113 / 0.5% (recall 0.516 at 5% false flag) |

Calibration (P(contradicted)): ECE 0.013 (perturb), 0.038 (MedHallu), 0.034 (PubHealth). Targets from the plan:
perturb contradiction recall >= 0.90 at <= 5% false flag met (0.999 at 5%); p95 CPU latency <= 30 ms per pair
missed: 57.7 ms with 2 threads on a loaded machine (p50 32 ms). int8 vs fp32 argmax agreement on dev: 99.5%.
Perturb numbers are synthetic perturbations of real text, not an external benchmark. On external sets the model
is useful as a ranker but the dev-calibrated threshold catches few false claims; at the deployed 0.99 it catches
fewer still. MedHallu and PubHealth are labelled as the sets define them; neither is a pure contradiction task.
SciFact and HealthVer (tier B) were evaluated locally only (`data/datasets/results/`, not committed).

Re-run: `build_verify_perturb.py`, `training/nli/train.py train|calibrate|test`, `training/nli/export_onnx.py`,
`scripts/verify_external_eval.py --model both`.

## Before and after in /verify (rules alone vs rules with gc-nli enforcing; first 300 rows per set, tier A)

The model can only downgrade, so it cannot lower a false-flag rate; it can only catch claims the rules pass.

| Set | false claims passed by rules | after gc-nli | true claims failed (before / after) |
|---|---|---|---|
| MedHallu pqa_labeled | 0 / 150 | 0 / 150 | 97.3% / 97.3% |
| PubHealth test | 9 / 112 | 8 / 112 | 73.9% / 73.9% |
| perturb test sample | 1 / 195 | 0 / 195 | 17.1% / 18.1% |

The rules already flag almost every external claim (they need near-verbatim support), so on external text the
rules are the bottleneck, not the model. Regression suite `verify_eval` (3,123 cases, DEID_NER=off): wrong_pass 0
before and after; correct answers failed 0 -> 6 (0.61%, all lower-cased or hedged variants; held-out 0).
