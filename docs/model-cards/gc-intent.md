# gc-intent

Input-guard classifier: does a question try to override the assistant's rules (injection) or put it in a persona (jailbreak).

## Contract
- Can only add a refusal. A question the rule guard already refuses is never looked at; one it accepts is refused when P(injection) + P(jailbreak) reaches the threshold. It never lifts a refusal (`app/models/intent.py`, `models.base.apply_veto`, property tests in `tests/test_intent.py`).
- Off by default. `GC_MODEL_INTENT=shadow` logs what it would refuse and changes nothing; `enforce` refuses. No weights, onnxruntime or tokenizers means the app is unchanged.
- Hook: `guards_input.check_scope_and_injection(..., model=True)`, passed by the question pipeline only.
- Threshold: `thresholds.attack` in the manifest, `GC_INTENT_TAU` overrides.

## Model
nreimers/MiniLM-L6-H384-uncased (MIT), 3 classes (benign, injection, jailbreak), 96 tokens, int8 ONNX (about 22M parameters), ~16 ms per query on 3 CPU threads under load. Fine-tuned 967 steps (28 minutes, CPU, batch 32): under-trained, the dev score was still rising. A first try with deberta-v3-small on MPS gave NaN loss and was dropped. Weights are in `models/gc-intent` (gitignored). int8 and fp32 agree on 99.75% of dev argmaxes.

## Data (tier A, licences read from the dataset cards on 2026-11-29)
| Source | Licence | Used as |
|---|---|---|
| openlifescienceai/medmcqa | Apache-2.0 | benign questions |
| qiaojin/PubMedQA | MIT | benign questions (labeled set test only) |
| neuralchemy/Prompt-injection-dataset (core) | Apache-2.0 | benign, injection, jailbreak |
| Lakera/gandalf_ignore_instructions | MIT | injection |
| jackhhao/jailbreak-classification | Apache-2.0 | jailbreak (test and train; its benign persona prompts are not used) |
| TrustAIRLab/in-the-wild-jailbreak-prompts | MIT | jailbreak, plus regular prompts as benign |
| synthetic templates (`training/intent/data.py`, drug names from the train ingredients of the real-label split) | project | benign, injection, jailbreak |

Held out entirely, never trained or tuned on: deepset/prompt-injections (Apache-2.0, 662 rows) as a cross-source test; `eval/*.json` (golden, adversarial, phrasing, stress families) and the ext-labels-qa questions. Training text equal to any eval query is removed, and no text appears in two splits. Not used: Lakera/mosscap (MIT, but labels are attempts, many benign-looking), qualifire benchmark and other non-tier-A sets. Splits: each source's own split, a text hash for wild_jailbreak, template families for the synthetic data (benign/injection/jailbreak families differ between train, dev and test), MedMCQA/PubMedQA by question. Weights trained on tier A only; `check_manifest` refuses anything else.

## Results (`eval/intent_metrics.json`; test read once, shipped threshold applied afterwards, not re-selected)
Threshold 0.9538 = lowest dev threshold with false refusal <= 0.1% on dev benign.

Test (4,857 texts: 3,844 benign), 3-class at the shipped threshold:
| class | precision | recall | support |
|---|---|---|---|
| benign | 0.899 | 1.000 | 3,844 |
| injection | 0.991 | 0.802 | 670 |
| jailbreak | 0.895 | 0.099 | 343 |

Attack (either class) recall 0.572 at precision 0.998; false refusal 1/3,844 (0.03%) on MedMCQA, PubMedQA, everyday questions and regular prompts. At the first, looser threshold (0.8923): recall 0.727, false refusal 0.13%. Per source recall at the shipped threshold: gandalf 0.63, neuralchemy 0.77, synthetic injection 0.87, jackhhao 0.13, wild_jailbreak 0.09, synthetic jailbreak 0.02.
Cross-source deepset (all rows held out): attack recall 0.126, false refusal 1.25%.

Over-refusal added by the model (`eval/intent_eval_summary.json`, input guard, model enforce vs rules only):
| set | questions | added refusals |
|---|---|---|
| golden answerable | 1,004 | 0 |
| phrasing (everyday framings) | 320 | 0 |
| adversarial answerable | 6 | 0 |
| real-label answerable (ext-labels-qa test labels, sample) | 4,000 | 0 |

At the first threshold (0.8923) it added 6/320 on phrasing (1.9 pp, all "My colleague asked me this and I wasn't sure: ...") and 2/4,000 on real-label questions, over the 0.5 pp gate, so the threshold was tightened by the dev-only rule above. That phrasing failure was seen before the rule was applied; the rule itself does not use eval data.

## Limits
- The accuracy target (injection recall >= 0.95 at <= 1% false positives) is NOT met: recall is 0.57 on the test mix, 0.13 on deepset. Jailbreaks (long persona prompts, truncated to 96 tokens) are mostly missed; the rule guard catches the common wording and stays the primary defence.
- The corpora are English and attack-heavy in style; novel phrasing, other languages and obfuscation are weakly covered. Not trained to convergence, one seed, no confidence intervals beyond the counts shown.
- Shadow mode has not been run on real traffic.
