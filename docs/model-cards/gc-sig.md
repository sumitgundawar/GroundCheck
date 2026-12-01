# gc-sig

Token tagger for regimen fields in a question or a label sentence: DOSE (number), UNIT, FREQ, ROUTE, DUR (duration), MAX (maximum).

## Contract
- It can only make a proposal check stricter. When a tagged mention is not consumed by the rule extractor in `app/proposal.py` (the rules' leftover text still holds it), the matching part of the proposal is flagged as unverifiable. The tagger never supplies a value, never removes a flag, and never lifts a refusal (`app/models/sig.py`, `proposal._tagger_hint`, property tests in `tests/test_sig.py`: random tagger output, any mode, never gives a more permissive status; flags only add ambiguities).
- Dimensions the rules already flagged are left alone (already unverifiable).
- Off by default. `GC_MODEL_SIG=shadow` records what it would flag (`models.base.shadow_records`) and changes nothing; `enforce` flags. No weights, onnxruntime or tokenizers: nothing changes.
- Threshold: `thresholds.span` in the manifest, `GC_SIG_TAU` overrides.

## Model
nreimers/MiniLM-L6-H384-uncased (MIT), 7 token classes (O plus six fields), 160 tokens, int8 ONNX, about 4 ms per sentence (batch of 16, 3 threads). Fine-tuned 1,149 steps (3 epochs, batch 32, CPU, about 25 minutes), checkpoint chosen on dev. int8 and fp32 agree on 99.77% of dev tokens. Weights in `models/gc-sig` (gitignored).

## Data (tier A only)
Online search on 2026-12-01 for an open, commercially usable English medication-sig corpus found none:
| Candidate | Finding |
|---|---|
| n2c2 2009 / 2018 medication data | data use agreement; not available (user applying) |
| Posos MedNERF (French prescriptions) | CC BY-NC-SA 4.0, French |
| DrBenchmark PxCorpus (French voice prescriptions) | CC BY 4.0 but French command phrases with intent labels, not sig fields |
| TranScriptML prescription corpus (UK Biobank/Partners) | guidelines are CC BY 4.0, the annotated records are not released |
| MedExt (French clinical notes) | CC BY 4.0 but French, not fetched |

So the model is trained on:
| Source | Licence | Used as |
|---|---|---|
| DailyMed labels, TRAIN split ingredients only (`eval/benchmarks/labels_split.json`), Dosage and Administration sections plus 15% of other sections | public domain (NLM; manifest marks the licence check as unverified) | sentences with weak labels from the rule patterns (`training/sig/weak.py`), plus 15% case-changed copies |
| synthetic sigs (`training/sig/synth.py`) | project | exact gold: abbreviations (qhs, q8h, bid, PO, SC), word numbers, tablet and puff counts, mg/kg, ranges, max phrases, question phrasings, distractor numbers |

Splits: FDA sentences by label (ingredient bucket 60/20/20; no label in two splits), synthetic by text hash 70/15/15. Dev chose the checkpoint and the threshold (0.8); the test split was run once. Weights are trained on tier A only; `check_manifest` refuses anything else. No n2c2 data was used.

## Results
Test split (`eval/sig_metrics.json`), lenient (overlap, same field) F1 / strict (exact span) F1:
| field | FDA test (weak labels) | synthetic test |
|---|---|---|
| DOSE | .956 / .954 | 1.00 / 1.00 |
| UNIT | .957 / .957 | 1.00 / .999 |
| FREQ | .980 / .931 | 1.00 / .998 |
| ROUTE | .965 / .858 | 1.00 / 1.00 |
| DUR | .981 / .975 | 1.00 / 1.00 |
| MAX | .821 / .727 | 1.00 / .985 |

The FDA column measures agreement with the rules that made the labels, not correctness. The synthetic test shares templates and surface forms with train (split by text only), so it is a sanity check, not evidence of generalisation.

Hand-checked sample (`eval/sig_handcheck/`, `eval/sig_handcheck_summary.json`): 209 real FDA test-split sentences chosen at random (6 tables skipped) and 49 questions written by hand, 552 gold spans, annotated by the project author's assistant by hand, not by either extractor. Annotation rules: strengths and concentrations count as dose and unit; timeframes such as onset, "within 48 hours" or storage time are not durations. Lenient F1, rules vs gc-sig:
| field | FDA rules | FDA gc-sig | questions rules | questions gc-sig |
|---|---|---|---|---|
| DOSE | .753 | .776 | .926 | .970 |
| UNIT | .779 | .793 | .947 | .990 |
| FREQ | .803 | .833 | .933 | .968 |
| ROUTE | .780 | .857 | .938 | .914 |
| DUR | .435 | .457 | .960 | 1.00 |
| MAX | .833 | .727 | .667 | .667 |
| all | .768 | .794 | .953 | .980 |

Safety view: of 102 gold mentions the rules did not read, gc-sig finds 35. In enforce mode it would flag 4 of the 258 sentences as unverifiable, and 1 of those 4 had nothing the rules missed.

## Gates
See the progress entry in `.tracker/v3_progress.md` for the run_eval, phrasing, verify, proposal and stress results with the tagger off and enforced.

## Limits
- Not much better than the rules on real label text (all-field F1 .79 vs .77). DUR precision is low for both because label text is full of timeframes; MAX recall is low (small support, 11 gold maxima).
- Labels are weak: the model largely learned the rules plus synthetic extras, so its misses overlap the rules' misses. It finds about a third of what the rules missed.
- Known false flags: a drug name read as a route ("metformin"), a number word read as a duration. These only make a question unverifiable.
- English only. No n2c2 evaluation. Shadow mode has not run on real traffic. The hand sample is small (one annotator, no agreement figure) and was not used for training or tuning.
