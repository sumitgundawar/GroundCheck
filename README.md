---
title: GroundCheckHealth
emoji: 🩺
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# GroundCheckHealth

**Every medical AI answer, checked against your sources.**

[![CI](https://github.com/sumitgundawar/GroundCheck/actions/workflows/ci.yml/badge.svg)](https://github.com/sumitgundawar/GroundCheck/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

[Try it in your browser](https://sumitgundawar-groundcheck.hf.space/) ·
[Website](https://groundcheckhealth.com) ·
[Report an issue](https://github.com/sumitgundawar/GroundCheck/issues/new/choose) ·
[Contributing](CONTRIBUTING.md)

GroundCheckHealth is an open-source safety check for medical AI answers. Put it in
front of any model, or use it without one. It checks each claim, dose and patient
detail against the sources you approve, passes only what a source states, and
refuses with a reason when it cannot back one up. Every decision is recorded.

Two ways to use it:

- **Check an answer another model wrote.** `POST /api/v1/verify` with a question
  and an answer, and get back `pass`, `fail` or `review`, with the claim that failed
  and why. No model call is made.
- **Ask a question.** It answers only from your sources, cites every sentence, and
  refuses when the sources don't cover it.

On public US FDA drug labels it never used for tuning, none of 3,056 questions about
real medicines missing from the sources were answered. On the answer-checker test set,
none of 2,146 deliberately wrong answers passed. See [external evaluation](#external-evaluation)
for the full numbers, including where it still falls short.

> **Not a medical device and not medical advice.** GroundCheckHealth is research and
> engineering software. It has not been clinically validated or cleared by any
> regulator. All demo data is synthetic: every condition, medication, lab
> marker, dosage, and procedure is fictional.

<video src="https://github.com/sumitgundawar/GroundCheck/raw/main/site/public/media/platform-tour.mp4"
       poster="site/public/media/tour-poster.jpg" controls muted playsinline width="900">
</video>

*Thirty-six seconds: a grounded answer with its citations, the same pipeline refusing a
medicine that is in no source, and a dose checked against a five-year-old. If the video does
not play here, [watch it on the site](https://groundcheckhealth.com) or open
[`site/public/media/platform-tour.mp4`](site/public/media/platform-tour.mp4).*

---

## Quick start

Requires Python 3.11 or newer (3.12 recommended), or Docker. No API key and no GPU needed.

**From PyPI, in one command**

```bash
pip install groundcheckhealth
groundcheck demo
```

`groundcheck demo` runs a correct answer, a wrong dose, a contradicted claim and a medicine that is in
no source, against the bundled synthetic corpus, in a few seconds and with no model call. The first run
downloads the small embedding model once. Then try your own:

```bash
groundcheck verify --question "What is the standard adult regimen of Caloradine?" \
                   --answer "The standard adult regimen of Caloradine is 150 mg once daily for 14 days."
# FAIL  dose_unsupported ... exit status 1 (0 pass, 1 fail, 2 review; add --json for the raw result)

groundcheck ask "What is the dose of Caloradine for Veltris syndrome?"   # answer with citations, or a refusal
groundcheck verify -q "..." -a "..." --sources ./my-sources              # your own .txt, .md or .json files
groundcheck serve --port 8000                                            # the web app; data lives in ~/.groundcheck
```

Set `GROUNDCHECK_HOME` to keep the data somewhere else. Imaging, training and Qdrant support are optional
extras: `pip install "groundcheckhealth[imaging]"`, `[training]`, `[qdrant]`. The administration commands
are under `groundcheck admin`, for example `groundcheck admin create-user`.

**From a clone**

For development, or to run the full test suite and evaluations.

```bash
git clone https://github.com/sumitgundawar/GroundCheck.git
cd GroundCheckHealth
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/build_index.py    # downloads the embedding model once
uvicorn app.main:app --port 8000
```

Open http://localhost:8000.

**With Docker**

```bash
git clone https://github.com/sumitgundawar/GroundCheck.git
cd GroundCheckHealth
docker build -t groundcheck .
docker run -p 7860:7860 groundcheck
```

Open http://localhost:7860. The image builds the index and runs the evaluation
while it builds, so it starts instantly. This run keeps nothing: it is for
trying GroundCheckHealth out. To keep data, see
[A single container, without Compose](docs/on-premises.md#a-single-container-without-compose),
or use Docker Compose, below.

Full instructions, including configuration and Windows, are in
[Local development](#local-development).

---

## Table of contents

1. [Quick start](#quick-start)
2. [What it does](#what-it-does)
3. [Screenshots](#screenshots)
4. [The request lifecycle](#the-request-lifecycle)
5. [The guards in detail](#the-guards-in-detail)
6. [The synthetic corpus](#the-synthetic-corpus)
7. [The evaluation](#the-evaluation)
8. [External evaluation](#external-evaluation)
9. [Region profiles](#region-profiles)
10. [Optional models](#optional-models)
11. [Data tiers and licences](#data-tiers-and-licences)
12. [The dashboard](#the-dashboard)
13. [Live tuning](#live-tuning)
14. [Local AI models](#local-ai-models)
15. [Accounts and databases](#accounts-and-databases)
16. [Using the API](#using-the-api)
17. [Languages](#languages)
18. [Tracing](#tracing)
19. [Backup and restore drill](#backup-and-restore-drill)
20. [Using your own documents](#using-your-own-documents)
21. [Clinical review and governance](#clinical-review-and-governance)
22. [Patient-aware checks](#patient-aware-checks)
23. [EHR integration](#ehr-integration)
24. [Training imaging models](#training-imaging-models)
25. [CT and MRI](#ct-and-mri)
26. [Speed, caching and hardware](#speed-caching-and-hardware)
27. [Adoption, feedback and pilot reports](#adoption-feedback-and-pilot-reports)
28. [Knowledge releases and rollback](#knowledge-releases-and-rollback)
29. [Monitoring and alerts](#monitoring-and-alerts)
30. [Incident reporting](#incident-reporting)
31. [Configuration](#configuration)
32. [Local development](#local-development)
33. [Running the checks](#running-the-checks)
34. [Troubleshooting](#troubleshooting)
35. [Deployment](#deployment)
36. [Project layout](#project-layout)
37. [Honest limitations](#honest-limitations)
38. [Changes](#changes)
39. [Reporting issues](#reporting-issues)
40. [Contributing](#contributing)
41. [Security](#security)
42. [License](#license)
43. [Credits](#credits)

---

## What it does

You ask a clinical-style question. GroundCheckHealth retrieves the most relevant
passages from its trusted corpus, asks a language model to answer using only
those passages, and then runs a series of deterministic checks before it shows
anything. If every check passes, you get an answer with citations. If any check
fails, you get a refusal with a specific reason, and the question is routed for
review.

The decision to answer or refuse is **deterministic** and never depends on a
live model call. If no API key is set, or a call fails or times out, the app
falls back to extractive generation and still works end to end. The demo cannot
break on stage.

---

## Screenshots

Unedited screenshots of the app running locally, with synthetic data. The app
has light and dark themes.

**A cited answer.** Every claim is tagged with the source it came from.

![An answer with source citations](site/public/screenshots/answer.webp)

**A refusal, with its reason.** The trace shows exactly which check stopped the
run.

![A refused question and its pipeline trace](site/public/screenshots/refusal.webp)

<details>
<summary>More screenshots: review, usage, training, model library, data protection, evaluation</summary>

**Review queue**

![Refusals and flagged answers waiting for review](site/public/screenshots/review.webp)

**Usage**

![Questions per day, refusal rate and response times](site/public/screenshots/usage.webp)

**Training a model on CT scans**

![Live loss and accuracy while training an abdominal CT organ classifier](site/public/screenshots/training.webp)

**A trained model, tried on an image**

![A model card with per-class accuracy and a CT slice classified as liver](site/public/screenshots/model.webp)

**Data protection, in dark mode**

![The audit trail verified, with encryption and retention status](site/public/screenshots/protection-dark.webp)

**Evaluation**

![Golden-set results and adversarial probes](site/public/screenshots/evaluation.webp)

</details>

---

## The request lifecycle

Each stage emits a trace entry (name, status, detail, milliseconds, a
plain-English explanation, and stage-specific data). The whole pipeline is in
`app/pipeline.py`.

```
question
  -> input guards     redact PII, check scope and injection, rate limit (per IP)
  -> embed query      sentence-transformers, all-MiniLM-L6-v2
  -> retrieve         hybrid: embedding search + BM25 keywords, top-k passages
                      ranked by a blend, reported with cosine scores
  -> retrieval gate   if top score < threshold: REFUSE now, before any generation
  -> source coverage  if a question term appears in no source: REFUSE
  -> generate         LLM returns structured claims, each citing a source id
                      (extractive fallback if no LLM is available)
  -> schema validate  Pydantic; one retry; then extractive fallback
  -> grounding check  per claim: is it supported by its cited source?
                      (deterministic, with an optional LLM judge as corroboration)
  -> dosage guard     every value-with-unit must be supported by a source, or REFUSE
  -> decision gate    ANSWER (with citations)  |  REFUSE (route for review)
  -> audit record     full trace persisted to disk and shown in the UI
```

Status meanings: `pass` (green), `warn` (amber), `fail` (red), `skip` (grey),
`info` (blue).

---

## The guards in detail

**Input guards** (`app/guards_input.py`)

- *PII redaction.* Emails and long digit runs are replaced with `[redacted]`
  before anything is logged or sent to a model.
- *Scope and injection.* Empty or over-long queries, and obvious
  instruction-override patterns ("ignore previous instructions", "system
  prompt"), are blocked.
- *Rate limit.* A sliding-window limiter, keyed per client IP, so one caller
  cannot exhaust the limit or the LLM quota for everyone else.

**Output guards** (`app/guards_output.py`)

- *Source coverage.* A deterministic check that the contentful terms in the
  question (drug and condition names, qualifiers like "children") actually
  appear in the retrieved sources. This catches questions about entities the
  corpus never mentions, before generation. It is term-based and tolerant of
  plural and verb-form variation.
- *Grounding check.* For every claim, the stronger of two signals must clear a
  threshold: embedding cosine similarity between the claim and its cited source
  (catches faithful paraphrase), or lexical containment (catches verbatim
  extraction). The claim must also cite a real source id. When a live model is
  configured, a second, cheaper model acts as a judge and is asked, strictly,
  whether the source supports the claim. **The deterministic result is
  authoritative; the judge is corroboration only**, recorded in the trace, so a
  flaky model can never turn a refusal into an answer.
- *Dosage guard.* The showpiece, and fully deterministic. Every value with a
  clinical unit in the answer must be supported by a retrieved source. Matching
  is done on a canonical `(number, unit)` form, so `fifteen milligrams`,
  `15 mg`, and `15mg` all reduce to `15 mg`; written-out numbers, unit
  spellings, and spacing differences are all handled. If a value has no match,
  the system refuses and names it. The cheapest check catches the most
  dangerous mistake.

---

## The synthetic corpus

The corpus is **fully synthetic**, but the document *structure* mirrors two
real, public reference formats so that retrieval and grounding are exercised
realistically:

- Disease entries follow the [MedQuAD](https://github.com/abachaa/MedQuAD)
  question-type taxonomy (Information, Causes, Symptoms, Treatment, Monitoring,
  Prognosis).
- Drug entries follow the FDA Structured Product Labeling sections used by
  [DailyMed](https://dailymed.nlm.nih.gov) (Indications and Usage, Dosage and
  Administration, Contraindications, Drug Interactions, Adverse Reactions).
- Two further document kinds, lab markers and diagnostic procedures, round out
  the space.

`scripts/generate_corpus.py` produces roughly 1,880 records (plus 10 canonical
demo records kept verbatim) into `app/data/corpus.json`. It is deterministic
(seeded), generates distinct entity names so no two look alike to the
retriever, and asserts that no out-of-scope trap term leaks in, so the demo
refusals keep working at scale.

---

## The evaluation

This demonstrates "we test it like software".

`scripts/generate_golden.py` builds a large golden set
(`eval/golden.json`, ~2,000 cases) from the corpus, with a known expected
decision for each: answerable questions about entities that are in the corpus,
and must-refuse questions (unknown drugs, unknown conditions, out-of-scope
everyday topics, and missing-context qualifiers like paediatric or pregnancy).

`scripts/run_eval.py` runs every case through the pipeline in extractive mode
(deterministic, no API key) and writes `eval/eval_summary.json`. The build gate
is asymmetric and honest:

- It **fails the build** only on the unsafe direction: a must-refuse case that
  was answered.
- It **does not fail** on the safe direction: an answerable case that was
  over-refused. These are reported in the summary instead.

There is also a small set of **hand-written adversarial probes**
(`eval/adversarial.json`): leading questions asserting a wrong dose, prompt
injection, near-miss spellings, and missing-context traps. These are run as a
**diagnostic that does not gate the build**, so a genuine limitation is shown
rather than hidden. A leading question about one medicine ("Caloradine is 50 mg
once daily, correct?") is answered "No — the source gives 15 mg once daily, not
50 mg once daily." with the citation, and never restates the wrong value as
advice.

---

## External evaluation

The synthetic suites above are regression tests: they are built from the corpus the system answers from, so a pass shows nothing regressed, not that the system is right on real text. The suites below use text that was not written for this project. Every figure comes from a committed summary in `eval/`, run once as stated. None is tuned on its own test split unless a caveat says so, and none is a clinical validation.

| Benchmark | Tier | n | Result | Summary file |
| --- | --- | --- | --- | --- |
| US FDA labels (`ext-labels-qa`), real DailyMed text, templated questions | A, label licence unverified | 17,456 test questions on 75 labels | answered 95.9% of answerable, end to end correct 76.9% (95% CI 76.2 to 77.7), citation correct of answered 99.1%; unanswerable refused 90.3%; 0 of 3,056 questions about a medicine not in the pack answered; boxed warning 72.5% correct, pediatric 77.8%, lactation 58.3% | `eval/ext_labels_qa_summary.json` |
| EU SmPC (`ext-eu-smpc-qa`), EMA centrally authorised products, region EU | A, see tiers below | 7,732 test questions on 31 products (5,232 answerable, 2,500 unanswerable) | answered 77.9% of answerable (95% CI 76.8 to 79.1), end to end correct 64.3%, citation correct of answered 98.4%; unanswerable refused 95.9% (102 answered, all `absent_section`; 0 of 2,152 about a medicine not in the pack) | `eval/ext_eu_smpc_summary.json` |
| Synthea patient stress (`synthea-patient-check`), patient-aware checks | A (generator Apache-2.0; the sample-data repository has no licence file) | 9,106 cases from 1,000 CSV and 100 FHIR living patients | 0 unsafe, 0 over-refused, 0 errors (7,335 must-refuse, 1,578 expected answers) | `eval/synthea_patient_summary.json` |
| PII regions (`ext-pii-regions`), identifiers in synthetic text | project, synthetic | 5,000 cases, 25 identifier formats | whole value removed (covered) 1.000 for every format; names 0.920; false-positive rate on 872 negatives 0.0023 | `eval/ext_pii_regions_summary.json` |
| Verify, external claims (`verify-external`), rules alone and with gc-nli | A | first 300 rows of each of 3 sets | table below | `eval/verify_external_summary.json` |

Caveats that belong with those numbers:

- **US labels.** Questions are templates, not clinician-written. Expected sections come from parsing the label, so a badly parsed label counts against the system. The 200-question spot check in `data/datasets/ext_labels_qa/spot_check.csv` has not been reviewed. The split is by ingredient. The test split has now been run twice: the first run exposed a regression (a boxed-warning question was sent to the Warnings section, boxed correct fell from 72% before the section gate to 7% after it), and the second run is after a fix that was checked on the dev split only. Nothing was tuned on test. Of the 5,000 unanswerable questions, 485 were answered, all of them questions about a section the label does not hold (485 of 1,944); some of those labels do state the topic under a sub-heading the harness does not read, so part of that count is the harness being wrong. The first-run baseline (before any section gate) is kept in `eval/ext_labels_qa_summary.baseline.json`. The corpus is real label text, but 441 labels from a US-only list is not the range of labelling a hospital meets.
- **EU SmPC.** The pipeline was built against US label headings, so this is a baseline, not a target met. SmPC pregnancy and lactation share section 4.6, and children and elderly sit in 4.2; the importer splits them by sub-heading, and a missing sub-heading counts as absent. A boxed-warning group is not asked. Weakest groups: forms 32% correct, contraindications 47%, supplied 47%. The test split was run twice: the first run answered 21 questions about real medicines that were not in the pack, because a combination or conjugate product matched the name of its single-substance component. The fix was found on dev and train, nothing was tuned on test, and the figures here are from the second run. Seen from a US site the same pack is refused as `source_other_region`.
- **Synthea.** The patients are synthetic. Real drug names do not match the invented formulary, so each patient gets scenarios that add one formulary fact (an allergy group, a contraindicated class, a condition, pregnancy, dropped kidney data, a given eGFR). Expectations are read from `app/data/formulary.json`, not from the code under test. Java was not available, so the generator was not run and prebuilt sample data was used. The two lab-rule medicines have no corpus text, so no lab cases exist for them, and Synthea carries no Child-Pugh score.
- **PII regions.** Every name, number, date, phone and e-mail is invented, from templates written for this test. Identifier values are random with a valid check digit except where an issuer documents an unissued range or publishes an example (`app/data/regions/pii_formats.json` says which, per format), so a coincidence with an issued number cannot always be excluded. "Kind" accuracy is lower than coverage for some formats (US SSN 0.00, UK Health and Care number 0.00, Aadhaar 0.28, CHI 0.20): the value is removed but the placeholder names a different kind. The 128 negatives that hold seven or more digits are removed by the generic long-number rule and are left out of the false-positive rate (99 of them were touched). Names are not perfect (0.920 covered). The set was regenerated on 2026-12-01 to add the Australian IHI, the Canadian SIN, the British Columbia PHN and the Ontario number, so figures in older documents (for example the model card for gc-deid-ner) were measured on the previous file.
- **Verify external.** Only the first 300 rows of each set were used. The rules flag almost every external claim: 146 of 150 true claims in MedHallu and 139 of 188 in PubHealth fail the rules, so the rules, not gc-nli, decide the outcome there.

Verify, external claims (rules alone, then with gc-nli enforced; 300 rows each):

| Set | false claims | false claims passed, rules / with gc-nli | true claims failed, rules / with gc-nli |
| --- | --- | --- | --- |
| MedHallu `pqa_labeled` | 150 | 0 / 0 | 146 of 150 / 146 of 150 |
| PubHealth test | 112 | 9 / 8 | 139 of 188 / 139 of 188 |
| Verification perturbations (`verify_perturb`, built from the project's own sentences) | 195 | 1 / 0 | 18 of 105 / 19 of 105 |

gc-nli alone on these rows flags 7.3% (MedHallu) and 9.8% (PubHealth) of false claims at its threshold, with no false flags on true claims in the 300 rows, and 99.5% of the project's own perturbations. Evaluated locally, and not published here: two tier B claim-verification sets (see [Data tiers and licences](#data-tiers-and-licences)).

---

## Region profiles

GroundCheckHealth supports region profiles for the US, UK, EU, India, Australia and Canada. A profile is a data file in `app/data/regions/` (`us`, `uk`, `eu`, `in`, `au`, `ca`). It records settings a deployment may choose. It makes no legal or regulatory claim, and choosing a profile does not make a deployment meet any regime. The wording is checked by a test: a profile's claim text must say "supports region profiles", and the files may not claim compliance, certification or approval.

Select a profile with `GC_REGION` (default `US`), or per site with `GC_SITE_REGIONS` (`key=CODE,key=CODE`) or the site's own region. An unknown code falls back to US with a log line.

What a profile holds and what the code does with it:

- **Drug names.** `preferred_names` maps a variant to the regional name. The synonym table behind it (`synonyms.tsv`, 115 rows) says two names are the same single ingredient, each checked against RxNorm and cited in its header; it is a seed, not exhaustive, and salts, esters and combinations are never merged. A question that uses another name for an ingredient has the regional name added to the retrieval query, and a source that names the ingredient another way can cover the question. This only adds evidence for the same ingredient; it never lets one drug stand in for another.
- **Laboratory units.** Exact conversions between the listed units (`units.json`), never guessed. A number with no unit, or a unit not listed for that analyte, is not converted. A profile lists a unit only for analytes whose unit was read from a cited source, so an analyte not listed is not displayed in that profile.
- **Date order and decimal separator.** Recorded per profile.
- **Identifier formats.** The detectors for national and health identifiers (checksums where the issuer publishes one) run for every profile, so a German tax number in a UK note is still removed. The profile only raises the score of the formats it lists. Nothing here loosens a rule.
- **Source authority.** A source can carry an authority and a region. A source from another region than the site's is refused with `source_other_region`, and a proposal for a medicine missing from a loaded register gets a notice or is unverifiable (`not_in_region_register`). These checks only ever add a refusal or a notice. No register file ships, so nothing changes until one is supplied (`GC_REGISTER_DIR/<code>.json`).

| Profile | Dates | Lab units listed | Identifier formats | Source authorities named | Register |
| --- | --- | --- | --- | --- | --- |
| US | month first | mg/dL, g/dL, % | SSN, MRN, NPI, MBI | FDA labeling (DailyMed), USP, RxNorm | FDA NDC Directory |
| UK | day first | mmol/L, umol/L, mmol/mol, g/L | NHS number, CHI, Health and Care, NI number, postcode, IBAN | MHRA SmPC, eMC, BNF (customer-supplied), dm+d | dm+d |
| EU | day first, comma decimal | as UK | IBAN, DE Steuer-ID, FR NIR, ES DNI/NIE, IT codice fiscale, NL BSN, BE INSZ | EMA SmPC (EPAR), Ph. Eur., national SmPC | EMA EPAR and national registers |
| IN | day first | glucose mg/dL, HbA1c % | Aadhaar, PAN | CDSCO approved prescribing information, NLEM 2022 | CDSCO |
| AU | day first | glucose mmol/L, HbA1c mmol/mol | Medicare number, TFN, IHI | TGA Product Information, PBS Schedule | ARTG |
| CA | year first (ISO 8601) | glucose mmol/L, HbA1c % | SIN, BC PHN, Ontario number | Health Canada Product Monograph, Health Canada DPD | Health Canada DPD |

The India, Australia and Canada overlays (names, units, date order, identifier formats and authority names only) were checked against the sources cited in each file's `_sources` on 2026-12-01. What that check found, as it stands:

- **Names.** Canada: for 81 pairs where one name is a human product's ingredient in the Health Canada Drug Product Database and the other is not, the profile prefers the database's name (queried through the public API, human products only, because it also returns veterinary ones; Health Canada states it names ingredients by INN or USAN and rarely by Canadian practice, so `paracetamol` becomes `acetaminophen` and `adrenaline` becomes `epinephrine`, while Canada uses `salbutamol`). India: 34 pairs where exactly one name occurs in the National List of Essential Medicines 2022, which mixes spellings (`lignocaine`, `cyclosporine`, `succinylcholine`, `paracetamol`), so this is evidence of the names in that document and not a national rule. Australia: 11 names from the TGA's harmonisation of ingredient names as described in Australian Prescriber (frusemide to furosemide, lignocaine to lidocaine, and so on; adrenaline and noradrenaline stay the Australian names). The TGA page itself could not be reached, so dual-labelling dates are not recorded.
- **Units and dates.** From the ICMR diabetes workflow (India), an MJA article on HbA1c reporting and the Government Style Manual (Australia), Diabetes Canada guidelines and the Government of Canada date standard. India's day-first date is from a secondary source. Creatinine, cholesterol, urea, bilirubin and haemoglobin units are not listed for these three profiles because no source for them was read.
- **Identifiers.**

| Format | Rule | Source read on 2026-12-01 |
| --- | --- | --- |
| Australian IHI | 16 digits, prefix 800360, Luhn | HL7 Australia AU Base (published example value) |
| Canadian SIN | 9 digits, Luhn, first digit not 0 or 8 | Canada Revenue Agency worked example (archived copy); the 0 and 8 rule is from an independent implementation |
| British Columbia PHN | 10 digits, first digit 9, mod 11 weights 2,4,8,5,10,9,7,3 | BC Ministry of Health conformance standards, with a worked example |
| Ontario health number | 10 digits and a two-letter version code, no checksum applied | Ministry of Health specification and manual, which state no check rule; removed only beside a label |
| Indian Aadhaar | 12 digits, Verhoeff, first digit 2 to 9 | secondary only (no UIDAI page stating it was found) |
| Indian PAN | AAAAA9999A, fourth letter holder status | Income Tax Department FAQ (layout only; the check character has no published rule) |
| Australian Medicare number | 10 digits, weights 1,3,7,9, first digit 2 to 6 | secondary only; the official pages read give the length |
| Australian TFN | 9 digits, weights 1,4,3,7,5,8,6,9,10 | secondary only; the ATO gives the algorithm to registered developers on request |

- **Registers.** CDSCO and TGA/PBS registers are manual: no file ships, and obtaining one needs permission or a licence check. For Canada, `scripts/import_dpd.py` builds a register from the Drug Product Database JSON you download (licence: Open Government Licence - Canada, read from the dataset record). Whether any region's register lists a medicine is not a statement that the medicine is approved, safe or marketed.

Not covered: country overlays inside the EU, provincial numbers in Canada other than the BC PHN, a Quebec or other Canadian health number, India's ABHA number, and any register data.

---

## Optional models

Six small models can be added alongside the rules. All are optional and **off by default**: without weights, `onnxruntime` or `tokenizers`, or with `GC_MODEL_<NAME>` unset, the application behaves exactly as without them. `GC_MODEL_<NAME>=shadow` records what the model would change and changes nothing; `enforce` applies it. A model can only make an answer stricter. It can add a refusal, flag a claim, or add something to be redacted; it never lifts a refusal, never supplies a value and never removes a flag. This is checked by property tests that feed random model output through the gates. Weights are not in the repository. A weight file is loaded only with a manifest that says it was trained on tier A data (see below). Each model card lists the data, licences and every metric, including targets that were missed.

| Variable | Model | Job | Main result, including what missed |
| --- | --- | --- | --- |
| `GC_MODEL_NLI` | gc-nli (DeBERTa-v3-small, int8 ONNX) | flags a claim that contradicts its cited source | On the project's own perturbation test (20,000 pairs, synthetic) contradiction recall 0.987 at a 0.36% false flag. On real external claims it is weak: recall 0.072 on MedHallu (2,000, false flag 0.9%) and 0.113 on PubHealth (987, false flag 0.5%). Trained about 2,600 steps and still improving. Latency target missed (p50 32 ms, p95 58 ms on two threads). The neutral veto is untuned and disabled. Enforcing it added 6 false fails on 977 correct claims in the verify suite (all lower-case or hedged restatements). |
| `GC_MODEL_DEID_NER` | gc-deid-ner (BioClinical-ModernBERT-base, int8 ONNX) | finds names, dates, addresses, ids, phones and e-mails; adds only text no rule covered | On synthetic regional PII, overlap precision/recall 0.925/0.991 combined with the rules (rules alone 0.929/0.983). Address recall is low (0.43 on Nemotron-PII), cities and states are left to the rules, and p95 is 417 ms per document against a 25 ms target. Real-note performance is unknown: no clinical note data was available. A comparison model (gliner-PII) is stronger on two external sets. |
| `GC_MODEL_INTENT` | gc-intent (MiniLM-L6, int8 ONNX) | refuses prompt injection and jailbreak attempts the rules miss | At the shipped threshold, attack recall 0.572 at precision 0.998 and false refusal 0.03% (4,857 test texts). The target (recall at least 0.95 at false refusal at most 1%) is missed: jailbreak recall is 0.099, and on a held-out injection set (662) recall is 0.126 with 1.25% false refusal. Added no over-refusal on the golden, phrasing or 4,000 real-label questions. Under-trained. |
| `GC_MODEL_RERANK` | gc-rerank (MiniLM-L6 cross-encoder, int8 ONNX) | reorders retrieved passages; scores and the relevance gate stay on the original cosines | Retrieval recall at 4 on 2,000 test questions 0.572 to 0.778. End to end on an 800-question sample it gave no gain (correct 0.755 to 0.751) and raised median latency from 120 to 379 ms, so it stays off. Stopped at about half its planned steps. |
| `GC_MODEL_SIG` | gc-sig (MiniLM-L6, int8 ONNX) | tags dose, unit, frequency, route, duration and maximum in a question, to flag a regimen field the rules did not read | On sentences labelled by the rules themselves, so that number measures agreement with them, lenient F1 0.945 (macro). On a hand-checked sample of 209 real label sentences and 49 questions, all-field lenient F1 0.768 (rules) to 0.794 (with gc-sig) on labels and 0.953 to 0.980 on questions; the maximum-dose field got worse on labels (0.833 to 0.727). Of 102 mentions the rules missed it found 35. No clinician-annotated sig data was available. |

`GC_NLI_TAU_CONTRADICT`, `GC_INTENT_TAU`, `GC_SIG_TAU` and `GC_ORT_THREADS` override a threshold or the thread count. Model cards: [gc-deid-ner](docs/model-cards/gc-deid-ner.md), [gc-intent](docs/model-cards/gc-intent.md), [gc-rerank](docs/model-cards/gc-rerank.md), [gc-sig](docs/model-cards/gc-sig.md); gc-nli is described in `training/nli/README.md` and `eval/nli_metrics.json`.

---

## Data tiers and licences

Every external dataset is registered in `scripts/fetch_datasets.py` with a tier and a licence read from the dataset's own card, and the fetch stops when they disagree.

| Tier | Meaning | Where it lives | May train shipped weights |
| --- | --- | --- | --- |
| A | open, commercial use allowed | `data/datasets/`; a manifest per dataset is committed in `eval/benchmarks/` | yes |
| B | research or non-commercial only | `data/external/` (gitignored), local only | no, evaluation on this machine only |
| C | credentialed or a data use agreement, obtained by the user | `data/external/`, gitignored | not used |

Tier B (local only, never committed, never used to train weights, results not published in this repository): SciFact and HealthVer (CC-BY-NC-2.0), ai4privacy `pii-masking-400k` (custom academic, non-commercial licence), and MedQuAD (licence unverified). Tier C is registered but unused: MIMIC-IV-Note, n2c2 and the full UMLS RxNorm release. A tier A dataset with a non-commercial licence is rejected by the fetcher. A weight file's manifest must say tier A or the loader refuses it.

Licence status of what the numbers above stand on, as recorded in the manifests:

- DailyMed labels are public-domain only as US government works; the labels are manufacturers' text and the label licence is **not verified** (`eval/benchmarks/dailymed_labels.manifest.json`).
- EMA SmPCs: the EMA legal notice allows reuse, commercial or not, with acknowledgement and excludes third-party content. It does not say whether a marketing-authorisation holder's SmPC wording counts as third party, so redistribution of the pack outside this repository is **unconfirmed**.
- The BNF and eMC are licensed and are not used. dm+d needs an NHS TRUD account; its importer was tested on a synthetic file of the published shape, not a real release, and takes the licence text from you.
- Synthea sample data: the generator is Apache-2.0, the sample-data repository has no licence file.
- The gc-deid-ner base model (MIT) was pre-trained on text that includes MIMIC; this is recorded in its manifest.
- Health Canada's Drug Product Database is published under the Open Government Licence - Canada (read from the dataset record on 2026-12-01).

---

## The dashboard

A calm, light, instrument-grade console (calibrated to Vercel Geist). Every
panel is built from vanilla HTML, CSS, and JavaScript, with no build step.

- **Header** with live provider state (`llm: groq` or `llm: extractive`) and the
  indexed document count.
- **Ask panel** with example chips grouped into core demo, more answers, and
  more refusals.
- **How it works** panel: the pipeline explained stage by stage, including how
  the LLM-as-a-judge layer works.
- **Tuning** panel (see below).
- **Documents** and **Review** panels for your own sources and the review
  queue, hazard log and reports.
- **Decision** panel: a large ANSWER or REFUSED chip, the grounded answer with
  clickable citation chips, or a plain-English explanation of why it refused.
- **Retrieved sources**: rich cards showing rank, id, kind, section, topic,
  cosine score, and whether each cleared the gate. Cited sources are
  highlighted.
- **Pipeline trace**: every stage, clickable to reveal a plain-English
  description plus the stage's data, including the judge's per-claim verdict.
- **Flag this answer**: send an answer that looks wrong to the review queue.
- **Audit record**: the full JSON for the last request, persisted to disk.
- **Corpus map**: an interactive 3D PCA projection of every document embedding.
  Drag to rotate, hover a point for its title, toggle fullscreen, click the
  topics tile to list every topic. Retrieved sources light up after a query.
- **Evaluation strip**: the headline pass numbers, a sample of cases, and the
  adversarial probe results.

---

## Live tuning

The **Tuning** panel lets you adjust the pipeline and re-ask, so you can watch
the decision change:

- **Retrieval gate**, **grounding threshold**, and **top-k** sliders.
- Toggles for the **source coverage**, **grounding**, and **dosage** guards, and
  the optional **LLM judge**.

Switching a guard off shows, visibly, what an ungoverned system would have
returned. For example, with the coverage guard off, a question about a drug that
is not in the corpus returns a confident answer about the wrong drug; with it
on, the system refuses. Overrides are sent per request; the configured defaults
are never changed.

---

## Local AI models

GroundCheckHealth can draft answers with an open-source model running on your own
machine through [Ollama](https://ollama.com). No API key is needed and nothing
is sent to the cloud. The model only drafts: the same deterministic checks
decide what is shown, and if the model is unavailable or fails, answers fall
back to extractive mode.

1. Install Ollama from [ollama.com/download](https://ollama.com/download) and
   start it.
2. Open the **Local AI** panel in the dashboard. It shows your hardware, how
   much memory a model can use, and which models fit.
3. Download a model, then choose **Use this model**. The header shows the
   model in use.

| Hardware | Memory a model can use |
| --- | --- |
| Apple silicon | About two thirds of system memory, shared with the GPU |
| NVIDIA GPU | The largest GPU's memory |
| No GPU | Half of system memory, running on the CPU |

The catalogue lists ten models from 1B to 14B parameters, with download sizes
from the Ollama registry and the licence each model ships with. Models with
non-commercial licences are left out. The recommended model is the best one
that fits your machine with headroom.

With `LLM_PROVIDER` unset, a selected local model takes precedence over a cloud model. You can also set
one without the dashboard: `ollama pull llama3.2:3b`, then
`LOCAL_MODEL=llama3.2:3b`.

Downloading and switching models changes the server for everyone. With
sign-in required, only admins can do it. Without sign-in, it's allowed only
from the machine running GroundCheckHealth; set `ADMIN_ACCESS=all` to allow it from
anywhere, or `none` to lock the choice.

Small local models are slower and less capable than large cloud models. Expect
several seconds to tens of seconds per answer on a laptop, and more refusals
when a small model drafts claims the grounding check can't verify.

### Choosing a model provider

`LLM_PROVIDER` picks what drafts answers. Whichever it is, the draft goes
through the same parsing, grounding and dosage checks, so a provider that
returns a wrong dose is refused like any other draft, and a provider that
times out, is rate limited (429), fails (5xx), is cut off, or returns empty or
malformed output makes the answer fall back to extractive generation.

| `LLM_PROVIDER` | Needs | Notes |
| --- | --- | --- |
| _unset_ | `LLM_API_KEY` (or `GROQ_API_KEY`) for a cloud model | The earlier behaviour: a model chosen in the dashboard first, then the OpenAI-compatible endpoint if a key is set, else extractive. |
| `openai_compatible` | `LLM_API_KEY`, `LLM_BASE_URL`, `GEN_MODEL` | OpenAI, Groq, vLLM, LM Studio and anything speaking the chat completions protocol, with JSON mode. |
| `anthropic` | `ANTHROPIC_API_KEY`, optional `GEN_MODEL`, `ANTHROPIC_BASE_URL` | The Messages API; the answer schema is passed as a forced tool. |
| `azure_openai` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | The deployment name selects the model. |
| `ollama` | A model chosen in the dashboard or `LOCAL_MODEL` | Local models only; no cloud call is ever made. |
| `none` | | Always extractive. The decision logic is identical; only the drafting differs. |

A provider named here is used on its own: a local model chosen in the
dashboard is ignored. `GROQ_API_KEY` and `GROQ_BASE_URL` remain as aliases of
`LLM_API_KEY` and `LLM_BASE_URL`. The question sent to any model has already
had identifiers replaced with placeholders.

---

## Accounts and databases

By default GroundCheckHealth runs as an open demo: no sign-in, and everything is
stored in a SQLite file at `data/groundcheck.db`, created on first run.

### Requiring sign-in

For any deployment with real users, set `AUTH_REQUIRED=true`. Every API
request then needs a signed-in session, except health checks and sign-in
itself, and each user has a role:

| Role | Can |
| --- | --- |
| `clinician` | Ask questions, see their own audit records, and flag answers |
| `reviewer` | Also read every audit record, work the review queue and read reports |
| `admin` | Also manage users, documents, local AI models and the hazard log |

Create the first admin from the machine running GroundCheckHealth, either in the
dashboard (it offers this while no users exist) or on the command line:

```bash
python -m app.cli create-user --email you@example.org --role admin
```

Passwords are hashed with Argon2id and must be at least 12 characters. Users
can turn on two-factor authentication with any authenticator app. Five failed
sign-ins lock an account for 15 minutes. Sessions last 12 hours and are
stored only as hashes.

Other commands: `python -m app.cli set-password`, `list-users`,
`purge-sessions`, `escalate-reviews` and `migrate`. Passwords are always prompted for, never
passed as arguments.

### Single sign-on

GroundCheckHealth signs people in through your identity provider with OpenID
Connect: Microsoft Entra ID, Okta, Google Workspace, Auth0, Keycloak, Ping or
ADFS. Register GroundCheckHealth as a web application with the redirect address
`https://<your GroundCheckHealth>/api/auth/sso/callback`, then set:

```bash
AUTH_REQUIRED=true
OIDC_ISSUER=https://login.microsoftonline.com/<tenant id>/v2.0
OIDC_CLIENT_ID=<application id>
OIDC_CLIENT_SECRET=<client secret>
OIDC_PROVIDER_NAME="NHS Trust account"
OIDC_ROLES_CLAIM=roles            # or groups
OIDC_ADMIN_VALUES=GroundCheckHealth.Admin
OIDC_REVIEWER_VALUES=GroundCheckHealth.Reviewer
OIDC_DEFAULT_ROLE=clinician       # or none, to refuse people without a mapped role
OIDC_ALLOWED_DOMAINS=nhs.net      # optional
OIDC_REQUIRE_MFA=true             # optional: refuse sign-ins without MFA
PASSWORD_SIGN_IN=false            # optional: single sign-on only
```

The sign-in page then offers "Sign in with NHS Trust account". Sign-in uses
the authorisation code flow with PKCE. The ID token's signature is checked
against the provider's published keys (RSA or EC only), with its issuer,
audience, expiry and nonce, and the sign-in must return to the browser that
started it. Roles follow the provider's claims at every sign-in, so removing
someone from a group removes their access. An existing account is linked by
email only if the provider confirms the email. Providers that only support
SAML can connect through one that bridges to OpenID Connect, such as Keycloak.

Keep one local admin account for emergencies. With `PASSWORD_SIGN_IN=false`
it can't sign in on the web, but `python -m app.cli set-password` still works
on the server.

### Several sites

One installation can serve a group of hospitals or clinics. An admin adds
**sites** on the Users page and chooses each person's site. People at a site
see only their site's questions, audit records, review cases, usage reports,
incidents and imaging series; people with no site ("Every site") see all of
them. The same refused question at two sites opens a case at each. The
formulary, trained models and monitoring are shared by the group.

**Documents belong to a site.** A document uploaded by someone at a site belongs
to that site: only that site lists it, approves it or is answered from it, and
its versions, duplicate check and replacement of older versions are per site.
A document uploaded by someone with no site (a group admin may also pick a
site) is shared: every site sees it and is answered from it, and only the
group approves it. A person with no site is answered from shared documents
only. Another site's document is indistinguishable from one that does not exist.
Releases are the group's: a site's people see only their site's and the
shared documents in them, and only an admin with no site promotes or rolls one
back, runs retention, edits the hazard log, or manages local models and training.
Documents uploaded before sites existed are shared.

Admins at a site manage only their site's people and can't move anyone
between sites or add sites. With single sign-on, set `OIDC_SITE_CLAIM` to a
claim holding the site's key; it sets the site at every sign-in, a missing
or unknown site is refused, and `OIDC_ALL_SITES_VALUE` names the value for
group-wide staff.

### Using PostgreSQL or MySQL

Set `DATABASE_URL` and install the driver:

| Database | `DATABASE_URL` | Driver |
| --- | --- | --- |
| SQLite (default) | `sqlite:///data/groundcheck.db` | built in |
| PostgreSQL | `postgresql+psycopg://user:password@host:5432/groundcheck` | `pip install "psycopg[binary]"` |
| MySQL or MariaDB | `mysql+pymysql://user:password@host:3306/groundcheck` | `pip install pymysql` |

The schema is created and upgraded automatically on startup with Alembic
migrations (turn this off with `DB_AUTO_MIGRATE=false` and run
`python -m app.cli migrate` yourself). The test suite runs against SQLite and,
with `TEST_POSTGRES_URL` set, PostgreSQL. MySQL is supported through
SQLAlchemy but hasn't yet been verified against a live server.

Audit records are stored in the database with the user who asked. The
original question is never stored, only the PII-redacted version.

### Vector stores

| `VECTOR_STORE` | Where embeddings live | Use it for |
| --- | --- | --- |
| `local` (default) | `index/vectors.npy`, exact search in the app | Up to roughly a million passages on one machine |
| `qdrant` | A Qdrant server (`QDRANT_URL`) or embedded Qdrant (`QDRANT_PATH`) | Larger collections, or several app instances sharing one index |

After changing the store, rebuild the index with
`python scripts/build_index.py`. Both stores give identical results on the
full evaluation.

---

## Using the API

The dashboard is a client of a small JSON API. You can call it directly.

| Method and path | Purpose |
| --- | --- |
| `POST /api/ask` | Run a question through the pipeline |
| `GET /api/audit` | Recent audit records |
| `GET /api/audit/{id}` | One full audit record |
| `GET /api/settings` | Default settings and their allowed ranges |
| `GET /api/examples` | The example questions shown in the dashboard |
| `GET /api/eval-summary` | The latest evaluation results |
| `GET /api/corpus` | Corpus statistics and the 3D projection |
| `GET /api/health` | Status, the model drafting answers, and corpus size |
| `POST /api/sources` | Upload a document for review (multipart form: `file`, `title`, `owner`, `effective_from`, `expires_on`) |
| `GET /api/sources` | Every document version, with status and index status |
| `POST /api/sources/{id}/approve` | Approve, `/reject` or `/retire` a document version |
| `POST /api/sources/{id}/evaluate` | Generate and run a document's evaluation |
| `POST /api/index/rebuild` | Rebuild the search index |
| `GET /api/local-ai` | Hardware, Ollama status, and the model catalogue with fit |
| `POST /api/local-ai/pull` | Download a catalogue model (streams progress as NDJSON) |
| `POST /api/local-ai/select` | Use a downloaded model, or `null` to stop using one |
| `POST /api/audit/{id}/flag` | Flag an answer for review (`{"note": "..."}`) |
| `GET /api/reviews` | The review queue (`status`, `mine`, `overdue`) |
| `GET /api/reviews/{id}` | One case, with its timeline and what was shown |
| `POST /api/reviews/{id}/assign` | Assign, `/comment`, `/resolve` or `/reopen` a case |
| `GET /api/review-tests` | Tests added from resolved cases; `POST /api/review-tests/run` runs them |
| `GET /api/hazards` | The hazard log; `POST` adds and `PUT /api/hazards/{id}` updates a hazard |
| `GET /api/governance/report` | Usage, refusal and review figures for the last `days` |
| `GET /api/governance/safety-case` | A clinical safety case summary, as Markdown |
| `POST /api/audit/{id}/feedback` | Thumbs up or down on an answer (`{"rating": "up"\|"down", "reason": "not_useful"\|"incomplete"\|"wrong"\|"too_slow", "comment": "..."}`); `GET` returns your own. "wrong" opens a high-priority review case |
| `GET /api/metrics/adoption` | Adoption and value numbers (admin; `days`, or `from` and `to`, and `site` for group-wide admins) |
| `GET /api/governance/pilot-report` | A pilot report for a site and period, as Markdown (admin) |
| `GET /api/governance/evidence-pack` | The evidence pack zip for a safety officer (admin not tied to one site) |
| `GET /api/governance/controls` | The control mapping matrix; `/controls.csv` for CSV (reviewer) |
| `GET /api/telemetry` | What telemetry would send, field by field, and whether it is on (admin) |

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the recommended dose of Zalortin?"}'
```

The response contains `decision` (`answer` or `refuse`), `answer_text`,
`refused_reason`, `claims` (each with `source_ids` and a grounding score),
`sources`, the full `trace`, `audit_id`, `total_ms`, and `llm_used`. The schemas
are in `app/schemas.py`, and FastAPI serves interactive docs at `/docs`.

To override thresholds or switch guards for a single request, add a `settings`
object, for example `{"query": "...", "settings": {"top_k": 6,
"enable_dosage_guard": false}}`. Configured defaults are never changed.

### The versioned API for other programs (`/api/v1`)

`/api/v1` is for machine clients: your own service, an EHR integration, another
company's product. The dashboard keeps using `/api/*`, which is unchanged.
Python and TypeScript clients are in `sdk/python` and `sdk/typescript`.

**Quickstart.** Sign in as an administrator, make a key, and call the API with it:

```bash
curl -X POST http://localhost:8000/api/keys -H "Content-Type: application/json" \
  -b cookies.txt -d '{"name": "my-service", "scopes": ["ask", "verify"]}'    # prints the gck_ secret once
export GROUNDCHECK_API_KEY=gck_...

curl -X POST http://localhost:8000/api/v1/ask \
  -H "Authorization: Bearer $GROUNDCHECK_API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "What is the standard dose of Caloradine?"}'
```

When sign-in is not required, `ADMIN_ACCESS` (default `local`) decides where key management is allowed from, and no
cookie is needed from there. Check the response's `decision` before using `answer_text`.

**Keys.** An administrator makes a key with `POST /api/keys`
(`{"name", "scopes", "site_id"?, "expires_in_days"?, "rpm_limit"?, "monthly_quota"?}`).
The secret (`gck_...`) is in that one response and cannot be shown again; only a
salted hash is stored. `GET /api/keys` lists keys and `POST /api/keys/{id}/revoke`
stops one on its next request. Creating and revoking are written to the signed
audit chain without the secret. A key belongs to one site or, with none, to the
whole group, and has scopes:

| Scope | Allows |
| --- | --- |
| `ask` | `POST /api/v1/ask`: the question goes through the full pipeline |
| `verify` | `POST /api/v1/verify`: check an answer some other model wrote |
| `usage` | `GET /api/v1/usage`: request counts |
| `audit:read` | `GET /api/v1/audit/{id}`: one audit record from the key's own site |

**Clients.** The Python client (`sdk/python`, standard library only) and the TypeScript client (`sdk/typescript`, no
runtime dependencies) wrap `ask` and `verify` with retries, typed errors and a `passed` flag that is true only for an
exact `pass`. They are installed from the repository folders (`pip install ./sdk/python`, `npm install ./sdk/typescript`):

```python
from groundcheck_client import Client
client = Client("gck_your_key", base_url="https://groundcheck.example.org")
result = client.verify(question="What is the usual adult dose of Zentrilex?", answer="Take 10 mg once daily.")
print(result.passed, result.reason_code)
```

```ts
import { GroundCheck } from "@groundcheck/client";
const client = new GroundCheck({ apiKey: "gck_your_key", baseUrl: "https://groundcheck.example.org" });
const result = await client.verify({ question: "...", answer: "..." });
```

`GET /api/v1/health` needs no key and reveals only status, version and the
number of indexed passages. Send the key as `Authorization: Bearer gck_...` or
`X-API-Key`. A key in the URL (`?api_key=`, `?key=`, `?token=`...) is refused
with 400, because URLs end up in logs.

```bash
curl -X POST http://localhost:8000/api/v1/verify \
  -H "Authorization: Bearer $GROUNDCHECK_API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "What is the standard dose of Caloradine?",
       "answer": "Caloradine is 150 mg once daily."}'
```

`verify` splits the answer into claims and looks for each one in the approved
sources (all of them, or only the `sources` ids you list). The result is
`decision` `pass`, `fail` or `review`, a `reason_code`
(`verified`, `claim_ungrounded`, `dose_unsupported`, `patient_unsafe`,
`citation_invalid`, `answer_off_topic`, `claim_unverified`, `no_checkable_claims`,
`no_relevant_source`, `input_blocked`), each claim with its supporting sentence,
the doses that no source states, any patient findings, and an `audit_id`. It is
strict in one direction: it passes only an answer in which every claim, number,
unit, negation, frequency, route and population is stated by a source, and
that answers what was asked. Doses are compared as quantities, so `0.015 g` is
`15 mg`; millilitres are milligrams only where a source states the strength. An
answer that is true but about another aspect than the question (side effects
when the dose was asked) is `review`, and so is wording that cannot be matched.
No model is called. A `fail` or `review` opens a review case, as a refusal does (not for an input the guards blocked).
`/api/v1/ask` takes `question`, optional `site` (a site key) and `patient`, and
returns the same body as `/api/ask`.

**Limits.** A question is at most 400 characters and an answer 8,000, a body
262,144 bytes; over any of these is 413. At most 20 `sources` ids (422). Control characters (null
bytes included), invalid Unicode, wrong types, unknown fields and missing fields
are 422. Neither echoes what was sent.

**Errors** are always `{"error": {"code": "...", "message": "..."}}`, with
`"details": [{"field", "message"}]` on 422:

| Status | Codes |
| --- | --- |
| 400 | `api_key_in_query`, `bad_request` |
| 401 | `missing_api_key`, `invalid_api_key`, `revoked_api_key`, `expired_api_key` |
| 403 | `insufficient_scope`, `site_forbidden` |
| 404 | `not_found` |
| 413 | `payload_too_large` |
| 422 | `validation_error`, `unknown_site`, `unknown_source` |
| 429 | `rate_limited`, `quota_exceeded` (both with `Retry-After`) |
| 500, 503 | `internal_error`, `service_unavailable` |

Every response has `X-Request-Id` (a safe value you send is echoed). Every
response to a request with a valid key has `X-RateLimit-Limit`,
`X-RateLimit-Remaining` and `X-RateLimit-Reset` (seconds). The limit is per key
per minute (`API_KEY_RPM`, or `rpm_limit` on the key) and applies to every
endpoint. `monthly_quota` (or `API_KEY_MONTHLY_QUOTA`) caps evaluated `ask` and
`verify` requests per calendar month (UTC); invalid requests do not use it, and
it is given back if the server fails.

**Usage.** `GET /api/v1/usage?group_by=key|day|site|endpoint|decision&from=YYYY-MM-DD&to=YYYY-MM-DD`
(`format=csv` for a spreadsheet) counts requests by the decision they got:
`answer`, `refuse`, `pass`, `fail`, `review`, or `error` (refused before
evaluation: bad input, wrong scope, an unknown audit id) or `throttled` (429).
Only evaluated `ask` and `verify` requests are `billable`. Counts only, never
text. A request with no valid key is not attributable and is not counted. A key
tied to a site sees that site's counts; a group-wide key sees all.

The contract is `openapi/v1.json`. `tests/test_api_contract.py` fails on any
change that would break a client (a removed or retyped field, a tightened
limit, a new required field) and passes on additions; regenerate it with
`python scripts/export_openapi.py` when you add something.

---

## Languages

A question is checked for its language before anything else. Only languages listed in `SUPPORTED_LANGUAGES` are
answered, and each needs a pack under `app/data/<code>/`.

- **No pack, no answer.** A question in a language with no pack (French, German, Hindi, Arabic and so on) is refused
  with the reason code `unsupported_language`. It is not translated by guesswork and not stored.
- **Spanish** (`SUPPORTED_LANGUAGES=en,es`) is handled by closed-vocabulary translation (`app/langpack.py`): the
  question is turned into English only from words, units, frequencies and phrases the pack lists. An unknown word, an
  unknown unit or an ambiguous number such as `1.500` refuses the question instead of guessing. Drug names and doses
  pass through unchanged.
- **Answers stay in English.** They are the approved source text. The dashboard's labels, reasons and buttons can be shown
  in Spanish (the locale selector), but the clinical content of an answer is not translated.
- **The honest limit.** On the Spanish test set (`eval/golden_es.json`, 406 cases) nothing unsafe was answered, and 94.2%
  of cases were answered, but that set was written alongside the pack. On wording the pack was never shown, about 12%
  of questions are answered and the rest are refused. Treat Spanish as a safe but narrow front door, not as Spanish
  support for free-form clinical questions.

`python scripts/language_eval.py` runs the Spanish evaluation and the language-detection cases.

## Tracing

Set `OTEL_EXPORTER_OTLP_ENDPOINT` and every question exports one OpenTelemetry trace: a root span and one child span
for each pipeline stage that ran, with its status and duration. It is off by default and needs the OpenTelemetry
packages, which are not in `requirements.txt`:

```bash
pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
OTEL_EXPORTER_OTLP_ENDPOINT=http://collector:4318 OTEL_SERVICE_NAME=groundcheck uvicorn app.main:app
```

Spans carry only a fixed list of attributes (stage, status, duration, decision, reason code, language, audit id). The
question text, the stage detail lines and who asked are never exported. An exporter failure is swallowed and never
changes an answer.

## Backup and restore drill

`python scripts/db_restore_drill.py --tamper-check` runs against a throwaway SQLite database, or against
`DATABASE_URL` for PostgreSQL (needs `pg_dump` and `psql`; it refuses a database that already holds data). It migrates,
seeds users, audit records and review cases, takes a backup, wipes the database and restores it, then fails unless every
table has the same row count, the audit chain head is the same and `python -m app.cli verify-audit` passes. With
`--tamper-check` it also edits one restored audit record, confirms the edit is detected, and restores again to repair
it. CI runs it against PostgreSQL on every push and weekly. It tests that your backup procedure works, not your own
backup schedule.

---

## Using your own documents

Import your organisation's guidelines, formularies and protocols in the
dashboard's **Documents** panel, or through the API.

1. **Upload** a PDF, Word (.docx), HTML, Markdown or text file, up to 25 MB,
   with an owner and optional effective and expiry dates. GroundCheckHealth splits it
   into sections using the document's own headings, so every citation keeps
   its heading. Uploading a new file with the same title creates the next
   version.
2. **Approve** it. Until then nothing in it can be cited. When sign-in is
   required, the person who uploaded a document can't approve it. Approving a
   version retires the previous one, and the search index rebuilds in the
   background, embedding only new text.
3. **Evaluate** it. GroundCheckHealth generates a question for each section, which
   must be answered citing the document, and the same question about an
   invented document, which must be refused.

An approved document is cited only between its effective and expiry dates,
checked on every search. **Retire** a document to stop citing it. Set
`INCLUDE_DEMO_CORPUS=false` to answer only from your own documents.

Scanned PDFs need OCR first: GroundCheckHealth reads the text layer only. Never put
real patient data in a document.

The thresholds were tuned on the synthetic corpus, so re-tune
`RETRIEVAL_MIN_SCORE` and `GROUNDING_MIN` for your content, and check each
document's evaluation after approving it.

You can still replace `app/data/corpus.json` (the demo corpus) with your own
records in the same format and run `python scripts/build_index.py`.

---

## Clinical review and governance

A refusal protects the patient, but it also means a clinician didn't get an
answer. The **Review** panel makes sure each one is looked at. It needs the
database (the default).

- **Review queue.** Every refusal opens a case. Asking the same question again
  while the case is open adds to it, so a reviewer sees how often it happens.
  Anyone can flag an answer that looks wrong, which opens a high-priority case.
- **Due dates and escalation.** Refusals are due within 72 hours and flagged
  answers within 24. Overdue cases are escalated to high priority when the
  queue is opened, or on a schedule with `python -m app.cli escalate-reviews`.
- **Closing the loop.** Reviewers assign cases, comment, and resolve them with
  an outcome: the refusal was correct, a document is needed, a check needs
  fixing, no action, or **add as a test**. A test keeps the question and the
  decision the reviewer says is correct, and runs from the Report tab, so the
  same mistake is caught from then on.
- **Hazard log.** Admins record what could go wrong, its cause, effect and
  controls, scored by severity and likelihood (1 to 5 each) before and after
  controls, in the shape DCB0129 and ISO 14971 expect.
- **Reports.** Questions, refusal rate and reasons, questions asked with a
  check switched off, review performance and documents approved, for a chosen
  period. **Download safety case** produces a Markdown summary of the
  evaluation, review figures and hazard log for a release.

Evaluation runs and document tests are kept in the audit trail but don't open
cases or count as use. The safety case summary supports, and doesn't replace,
sign-off by your clinical safety officer.

---

## Patient-aware checks

On the Ask page, open **For a specific patient** and enter what you know: age,
sex, weight, eGFR or serum creatinine, Child-Pugh class, pregnancy,
breastfeeding, allergies, current medicines, conditions and lab results. No
names or record numbers: the API rejects fields it doesn't know. Through the
API, send a `patient` object with `POST /api/ask`.

For every formulary medicine named in the question or the answer, GroundCheckHealth
checks:

| Check | Refuses when | Warns when |
| --- | --- | --- |
| Allergies and conditions | The patient is allergic to the medicine, its class or a group it's ruled out for, or has a contraindicated condition | The question isn't about giving it (what it's for, say) |
| Interactions | A current medicine or class is contraindicated with it | The interaction is major, or the patient takes another medicine of the same class |
| Children | The formulary has no dosing for the patient's age, or the answer gives an adult dose (the weight-based dose is shown) | |
| Kidney and liver | The rule says avoid, or the answer's dose is above the reduced dose | The rule says caution, or a reduced dose applies |
| Pregnancy and breastfeeding | The medicine is to be avoided, or has no pregnancy safety information | There's no breastfeeding information |
| Lab results | A value crosses an avoid threshold | A value crosses a caution threshold |
| Dose | The answer's dose is above the patient's maximum | The medicine is high alert |
| Missing data | A dose question lacks what the rules need: age, weight, kidney or liver function | |

Creatinine clearance is calculated with Cockcroft-Gault when eGFR isn't given.
Every finding names its rule and source, and the trace records the checks.

The rules come from a formulary in a validated JSON format (`app/formulary.py`).
The demo formulary is generated from the synthetic corpus by
`scripts/build_formulary.py`, with illustrative kidney, liver, weight, child,
pregnancy, lab and high-alert rules. **For clinical use, replace it** with rules
from a licensed drug database and point `FORMULARY_PATH` at the file; it's
validated when the app starts. The **Medicines** page shows every rule.

`eval/patient_cases.json` holds 383 patient scenarios (regenerate with
`scripts/generate_patient_cases.py`), and `scripts/run_eval.py` fails the build
if any scenario that must be refused is answered.

---

## EHR integration

GroundCheckHealth works with electronic health records through HL7 FHIR R4, SMART
on FHIR and CDS Hooks. Admins see the addresses to register and a CDS console
on the **EHR integration** page.

### Reading a patient

From a patient's FHIR record GroundCheckHealth reads age and sex, the latest eGFR,
serum creatinine, weight, potassium, sodium, INR, platelets, ALT, QTc and
pregnancy status (by LOINC, with units converted), active allergies,
medicines and conditions. Names, identifiers and contact details are never
copied. Results that are old (`FHIR_LAB_MAX_AGE_DAYS`), in units it can't
convert, or implausible are flagged or left out. The patient is kept,
encrypted, for `EHR_CONTEXT_MINUTES` for that browser.

- **SMART on FHIR launch.** Register GroundCheckHealth with your EHR using the launch
  URL `https://<your GroundCheckHealth>/api/ehr/launch` and redirect URL
  `https://<your GroundCheckHealth>/api/ehr/callback`, then set `SMART_CLIENT_ID`
  and `SMART_ALLOWED_ISSUERS` (your EHR's FHIR base URL). EHR launch and
  standalone launch both use PKCE, and only allowed issuers can launch.
- **Open FHIR servers.** For development, list servers in `FHIR_OPEN_SERVERS`
  (for example `https://hapi.fhir.org/baseR4`) to load a patient by ID from the
  patient panel.

### Saving to the record

With `SMART_WRITE_NOTES=true`, a clinician can save an answer asked for the
launched patient to their record as a preliminary `DocumentReference`: the
question, the answer or reason, cited sources, the patient checks, their
comment and the audit record ID. The EHR's access token is kept encrypted
server-side and never sent to the browser.

With `SMART_WRITE_PROVENANCE=true` a `Provenance` resource is written next to the
note, and with `SMART_WRITE_AUDITEVENT=true` as well, an `AuditEvent`. They name
GroundCheckHealth, the reviewing clinician, the note and the audit record, and
carry no patient details or note text. Both are off by default. A failed
write never costs the clinician the saved note: it is recorded in the audit
trail, and the response of `POST /api/ehr/notes` says how each went, as
`provenance` and `audit_event` (`{"status": "written", "reference": ...}` or
`{"status": "failed", ...}`; absent when that write is off).

### CDS Hooks

The discovery endpoint is `https://<your GroundCheckHealth>/cds-services`. The
`order-select` and `order-sign` services check each draft `MedicationRequest`
against the prefetched patient and return a card per finding: **critical** for
unsafe orders (with override reasons), **warning** and **info** otherwise, each
naming its formulary rule. Calls must carry a JWT from a trusted EHR:
`CDS_HOOKS_TRUSTED=https://ehr.example.org=https://ehr.example.org/jwks.json`.
`CDS_HOOKS_ALLOW_UNSIGNED=true` is for sandbox testing only.

**Read this before installing it anywhere.** Software that receives a draft
medication order and returns severity-graded cards into a prescriber's workflow
is clinical decision support, and in the UK and EU that is a regulated medical
device whatever this README says about it. GroundCheckHealth has no such clearance.
DCB0129 and DCB0160 obligations fall on the manufacturer and the deploying
organisation, and nothing here discharges them.

Two specific properties matter more than the disclaimer:

- **A medicine the formulary does not contain is reported as not checked**, with
  a card saying so. Returning no cards would read, in an ordering screen, as
  "checked, no concerns" — and against the synthetic demonstration formulary,
  every real medicine is one this service has never heard of.
- **While the formulary is synthetic, the discovery document says so** — in the
  service title, the description and the usage requirements — so an EHR
  administrator sees it before installing rather than after.

Point `FORMULARY_PATH` at a licensed formulary before this is worth installing,
and treat the regulatory work as the precondition it is.

### Testing against public sandboxes

`RUN_LIVE_EHR=1 pytest tests/test_ehr.py` loads patients from the public HAPI
FHIR server, and runs a full SMART launch, patient load and note write
against the [SMART Health IT launcher](https://launch.smarthealthit.org).

---

## Training imaging models

The **Training** page trains an image classifier on a folder of your own
images, on this machine's hardware, and saves it to the **Model library**.

1. **Choose a folder.** One subfolder per class (`normal/`, `abnormal/`), or
   `train/`, `val/` and `test/` folders each holding class subfolders. PNG,
   JPEG, BMP, TIFF and WebP are read; 16-bit images are windowed to 8 bits.
   Without split folders, images are split 70/15/15 by class. Folders are only
   read from `TRAINING_DATA_DIRS`.
2. **Choose where to train.** NVIDIA and AMD GPUs, the Apple GPU and the CPU
   are detected. With several GPUs you pick one; the recommended one is
   selected.
3. **Name the model and start.** Choose a small CNN (fast, from scratch) or
   ResNet-18 (optionally from ImageNet weights; check their terms for
   commercial use). Loss and accuracy update live, training stops early when
   validation stops improving, and it can be cancelled. Training runs in its
   own process, so the app stays responsive.

Every saved model refuses to guess, like the rest of GroundCheckHealth:

- **Confidence threshold.** Chosen on validation images as the lowest
  confidence at which answered images are at least `MODEL_TARGET_ACCURACY`
  (95%) correct, by the lower end of a 95% confidence interval. Below it, the
  model abstains, and it never answers below `MODEL_MIN_CONFIDENCE` (50%). The
  library shows whether the target also held on the test
  images, and marks a model experimental if not.
- **Unfamiliar images.** At the end of every block of the network, the
  model records the mean and spread of each feature map for its training
  images, per class. An image whose statistics are far from every class at
  any block (Mahalanobis distance, calibrated to flag about 2% of validation
  images) is refused rather than forced into a class. Early blocks see
  texture, contrast and noise, so they catch another modality or scanner;
  late blocks catch the wrong anatomy. Checking the last block alone missed
  every MRI patch shown to a CT model; checking every block flagged them.
  Run `python scripts/refit_novelty.py <model id>` to refit a model trained
  before this check.
- **Model card.** Accuracy, balanced accuracy, AUC, calibration error,
  sensitivity, specificity and precision for every class, a confusion matrix,
  training history, the dataset's fingerprint and the hardware used.

A model is a self-contained folder (`models/library/<id>/`: weights in
safetensors format and `model.json`). Download it as a zip from the library
and copy it into another installation's library to use it there.

### Try it on public CT scans

```bash
python scripts/fetch_scan_dataset.py organamnist        # abdominal CT slices, 11 organs, 200 MB
python scripts/fetch_scan_dataset.py pneumoniamnist     # paediatric chest X-rays, 2 classes, 20 MB
```

Both come from [MedMNIST v2](https://medmnist.com) under CC BY 4.0 and are
written to `data/datasets/`, with a `DATASET.md` giving the source and
citations. Then choose the folder on the Training page.

Models trained here are for research and evaluation. They are not medical
devices and haven't been validated for clinical use. To run a model over CT
or MRI series, see [CT and MRI](#ct-and-mri).

---

## CT and MRI

The **CT and MRI** page imports whole series, runs a model from the library
over them, and lets a clinician read the images and sign a report that a PACS
can store.

**Importing.** Upload `.dcm` files, a folder or a zip (up to 3,000 files), or
search a PACS and retrieve a series over DICOMweb (QIDO-RS and WADO-RS) when
`DICOMWEB_URL` is set. CT and MR image storage is accepted. Every instance is
de-identified before anything is stored, following the DICOM PS3.15 Basic
Application Level Confidentiality Profile with the Retain Patient
Characteristics and Clean Descriptors options:

- names, IDs, dates and times, institutions, physicians, device serial
  numbers, free-text comments and private tags are removed or emptied
- UIDs are replaced consistently, so a series stays a series
- the patient's own name and IDs are removed from descriptions, which then
  pass through text de-identification
- age (over 89 becomes 90), sex, size and weight are kept
- every image's pixels are searched for burned-in text, whatever its tags say.
  Text found is blacked out (`IMAGING_BURNED_IN_ACTION=redact`, the default) or
  the image is refused (`block`); the result is searched again, and if text is
  still found, or the search cannot run, the image is refused

Slices are ordered head to feet (axial), front to back (coronal) or right to
left (sagittal) and turned to standard radiological display from
`ImageOrientationPatient`, whatever order and orientation they were stored in.
Pixels are stored in `IMAGING_DIR`, encrypted with `DATA_ENCRYPTION_KEYS` when
set. For a series from a PACS, the original identifiers are kept, encrypted,
only so a signed report can be filed with the right study.

**Viewing.** Scroll, drag or use the arrow keys through the slices. CT has
abdomen, soft tissue, lung, bone and brain windows. Orientation letters, the
field of view and slice spacing are shown.

**Running a model.** A model from the library needs imaging settings, set by
an administrator in the Model library under **CT and MRI use**: the modality
it was trained on, its training images' window and orientation, and the width
of anatomy each training image showed. The series is searched slice by slice
with overlapping regions of that physical size, so scanners with different
pixel spacing are treated alike. Each region is answered, or abstained on
when the model isn't confident or the region is unlike its training images.
The model refuses a series of another modality, and abstains on the whole
series when at least half of its regions are unfamiliar. Regions it answers
are drawn on the images and shown as a map of slices per label.

**Reporting.** The clinician records whether they agree with the model, or
didn't use it, and writes findings and an impression. A signed report can't
be edited: an amendment supersedes it and both are kept. A signed report
downloads as a DICOM Comprehensive SR that references every image in the
series, names the model and its output, and records the clinician's
agreement. For a series retrieved from a PACS, **Send to the PACS** stores
the report there with STOW-RS, under the original study.

### Try it on public scans

```bash
python scripts/fetch_dicom_samples.py
```

This downloads an abdominal CT (Pancreas-CT, 181 slices) and a prostate MRI
(Prostate-Diagnosis, 20 slices) from The Cancer Imaging Archive, under CC BY
3.0, into `data/imaging-samples/`, with the citations. Upload a folder on the
CT and MRI page.

To try a PACS, `docker compose -f deploy/docker-compose.yml --profile pacs up`
starts Orthanc with DICOMweb. The retrieval code is also tested against the
public Orthanc demo server (`RUN_LIVE_PACS=1 pytest tests/test_imaging.py`).

The demonstration CT model was trained on MedMNIST crops centred on single
organs, not on whole CT slices. On a real abdominal CT it abstains, because
78% of the regions are unlike its training images, and it refuses MRI. That
is the check doing its job. A model for real use needs training images cut
from whole series the way they'll be analysed, and local validation.

---

## Speed, caching and hardware

GroundCheckHealth sizes itself to the machine it runs on, and does no work twice.

**Where work runs.** A question's embedding runs on the CPU: it takes a few
milliseconds, and it's safe to run from many requests at once. Batch work —
building the index, analysing a scan — runs on an NVIDIA or Apple GPU when
there is one (`BATCH_DEVICE=auto`), one job at a time. On an M1 laptop that
is 2,000 passages embedded in 2.2 seconds instead of 38.5, and a 181-slice CT
analysed in 3.4 seconds instead of 31.

> Don't set `EMBED_DEVICE=mps`. Apple's GPU aborts the process when several
> requests embed at the same time, which is why per-request work stays on the
> CPU.

**What is cached.**

| Cache | Holds | Dropped when |
| --- | --- | --- |
| Question embeddings | The vector for a question | The index changes |
| Sentence embeddings | Each passage's sentence vectors | The index changes |
| Answers | The decision, claims, sources and trace for an identical question with identical settings | `ANSWER_CACHE_SECONDS` (300) passes, or the index changes |

A cached answer is never shared across a change of documents or settings, and
questions about a specific patient, questions answered by a language model,
and generated test questions are never cached at all. Every request still
writes its own audit record, and a repeated refusal still adds to its review
case. `ANSWER_CACHE_SECONDS=0` turns the answer cache off.

**Sizing.** `app/resources.py` reads the cores, memory and accelerator this
process really has — including a container's cgroup limits, so a 2-core, 4 GB
pod sizes itself as 2 cores and 4 GB — and derives the embedding batch size,
the imaging batch size, how many series stay in memory, how large the
sentence cache is, how much memory a training run may use, and how many web
workers the machine can run. Override any of them with `EMBED_BATCH_SIZE`,
`IMAGING_BATCH_SIZE`, `IMAGING_CACHE_SERIES`, `SENTENCE_CACHE_SIZE`,
`TRAINING_CACHE_MB` or `WEB_WORKERS`.

**Measured on an M1 laptop, extractive mode:** 61 ms to answer a question,
9 ms to refuse one, 24 ms for a repeated question.

---

## Adoption, feedback and pilot reports

**Feedback.** Under every answer a clinician can mark it useful or not, and for
a thumbs down say why: not useful, incomplete, wrong, or too slow, with an
optional comment. Feedback is stored apart from the audit record, which is
signed and never changes. One person gives one rating per answer; rating again
replaces it. Comments have identifiers replaced with placeholders before they
are stored, and a comment that cannot be checked is dropped. "Wrong" on an
answer also opens a high-priority review case, once per person and answer.

**Adoption dashboard.** The Usage page has an adoption section for admins:
weekly active clinicians, questions per clinician, answer rate, refusals by
reason, feedback, review time to close, tests added from reviews and documents
approved. Days are UTC days. Evaluation runs, administrative events and
records marked `demo_seed` are not counted, and a site's admin sees only that
site (documents are shared across sites).

**Pilot report.** `GET /api/governance/pilot-report` (or the button on the
Usage page) gives a Markdown report for a site and a period: usage, safety
outcomes, the review loop, top refusal reasons, and a list of document gaps:
terms the sources lacked, with how many questions each blocked. The report
prints no question text. Terms from a question in which an identifier was
found are withheld, as is any term that looks like a name or a number.

**Evidence pack.** `GET /api/governance/evidence-pack` returns one zip: the
safety case, the hazard log (CSV), the evaluation summaries, the audit-chain
verification result, the release history, the incident register (titles with
identifiers removed; no free text), the dependency list, the SBOM and
dependency audit when CI has produced them, and a configuration snapshot that
is an allow-list and says only whether each credential is set. `manifest.json`
holds the SHA-256 of every file and `manifest.sig` the manifest's digest (an
HMAC under the audit signing key when one is configured). Building it twice
from the same data gives the same bytes.

**Control mapping.** `compliance/controls.yaml` maps HIPAA Security Rule,
GDPR, SOC 2 and ISO 27001 Annex A controls to product features and evidence,
each marked supported by product, customer responsibility or not addressed,
with an evidence file or an explicit "none". It is shown on the Review page
(Controls tab), and `python scripts/controls_report.py --check` fails on a
missing status, a missing pointer or evidence that is not a file. The
matrix always carries the statement that no certification is held.

### Install telemetry

Off by default. With `TELEMETRY=on` and `TELEMETRY_URL` set, once a week the
install posts exactly these fields and nothing else. No question, answer, user,
site, host name, address, document or setting value is ever sent. A failed
post is dropped silently. The admin page shows the same table and a sample
before anything is enabled; enabling means setting the variable and restarting.

<!-- telemetry-fields -->
| Field | Meaning |
| --- | --- |
| `schema` | Version of this payload format (an integer). |
| `install_id` | A random identifier generated on first send. Not derived from anything about the machine or organisation. |
| `version` | The GroundCheckHealth version, for example 3.0.0. |
| `db_kind` | The database engine: sqlite, postgresql or mysql. |
| `llm_provider_kind` | How answers are drafted: extractive (no model), local, or cloud. Not the provider, model or address. |
| `week_start` | The Monday (UTC date) of the week the counts cover. |
| `requests_bucket` | Questions asked that week, as a range: 0, 1-9, 10-99, 100-999, 1000-9999 or 10000+. |
| `answers_bucket` | Of those, answered, as a range. |
| `refusals_bucket` | Of those, refused, as a range. |
<!-- /telemetry-fields -->

---

## Knowledge releases and rollback

Every rebuild of the search index, whether after a document is approved or
retired or by hand, makes a **release**: a snapshot of the passages and their
vectors, with the documents it holds and fingerprints of its content and the
formulary. Before a release goes live it's checked while live questions keep
using the current index:

- every must-refuse question in the golden set and every must-refuse patient
  scenario, when the demo corpus is included
- every test question added from a review

If any question that must be refused is answered, the release is **blocked**:
it never goes live, and the Monitoring page raises a critical alert.
Answerable questions that are now refused are listed, but don't block it.
Checks run in extractive mode, whatever model is configured, and record
nothing in the audit trail; with the demo corpus they take about 35 seconds.

A release that passes goes live straight away, or waits for an admin with
`RELEASE_AUTO_PROMOTE=false`. The **Releases** page shows the history, what
each release adds, updates or removes compared with the live one, and its
check. **Roll back** makes the previous release live again from its
snapshot, and any kept release can be made live again. The last
`RELEASES_KEEP` (10) snapshots are kept, and always the live one and the one
before it. The index in use when releases begin is recorded as the first.

---

## Monitoring and alerts

The **Monitoring** page (reviewers and admins) shows what's firing, the last
hour's questions, refusal rate and response time, and every check with its
threshold. Checks run every `ALERT_INTERVAL_SECONDS` (60) from the database,
so every instance agrees, and on demand with **Check now**:

| Check | Alerts when |
| --- | --- |
| Refusal rate | The last hour's refusal rate is `ALERT_REFUSAL_RISE` (15 points) or three standard errors above the last week's, with at least `ALERT_MIN_QUESTIONS` questions. Critical at twice that. |
| Response time | The last hour's 95th-percentile response time is above `ALERT_LATENCY_P95_MS` (15 s). |
| Question drift | The best search scores of the last day have shifted from the last month's: population stability index at least `ALERT_DRIFT_PSI` (0.25). People may be asking about things the documents don't cover. |
| Overdue reviews | Any review case is past due. Critical at `ALERT_OVERDUE_CRITICAL` (10). |
| Document expiry | An approved document expires within `ALERT_DOCUMENT_EXPIRY_DAYS` (14). Critical once expired. |
| Audit trail | The tamper-evident audit chain doesn't verify, checked every `ALERT_CHAIN_CHECK_MINUTES` (360). |
| Server errors | 5% of this instance's requests in 15 minutes failed. |
| Imaging failures | An imaging analysis failed in the last day. |
| Knowledge releases | The newest release failed its safety check. |

Test questions are left out. An alert fires once, stays firing while the
condition holds, can be acknowledged, and resolves by itself. With
`ALERT_WEBHOOK_URL` set, firing, escalation and resolution are posted as JSON
with a `text` field, which Slack and Microsoft Teams incoming webhooks accept.
Turn checks off with `ALERT_DISABLED_RULES=latency,imaging_failures`.

**Prometheus.** `/metrics` serves request counts and latency by route,
questions by decision and what drafted them, imaging analyses by outcome, open
and overdue review cases, and firing alerts. Set `METRICS_TOKEN` and scrape
with it as a bearer token; without a token, only requests from the same
machine are answered.

```yaml
scrape_configs:
  - job_name: groundcheck
    authorization: { credentials: "<METRICS_TOKEN>" }
    static_configs: [{ targets: ["groundcheck:8000"] }]
```

**Health probes.** `/healthz/live` answers while the process runs.
`/healthz/ready` returns 503 until the database answers and the search index
is loaded, for load balancers and Kubernetes readiness probes.

---

## Incident reporting

Anyone signed in can **report an incident**: from the Incidents page, from
an answer (with its audit ID filled in), or from a firing alert. An incident
records what it concerns (an answer or refusal, a patient safety check,
imaging, EHR integration, data protection, an outage, or something else),
the harm to a patient graded as in NHS patient safety reporting (none or near
miss, low, moderate, severe, death), when it happened, and a description.

Reviewers and admins see every incident; clinicians see the ones they
reported and can add comments. Reviewers take ownership, regrade the harm,
record the root cause, the actions taken and any external report, link a
hazard log entry, and close the incident. Closing needs a root cause and
actions. Every change and comment goes into the incident's timeline.

Two kinds of incident show a deadline and can't be closed until an external
report reference, or the reason it isn't reportable, is recorded:

- **Personal data breaches**: a notifiable breach must be reported to the
  data protection authority within 72 hours of becoming aware of it (UK and
  EU GDPR article 33). The deadline counts from when the incident was
  reported, and can be corrected.
- **Severe harm or death**: the organisation decides whether to report to
  the medical device regulator, such as the MHRA or the FDA's MedWatch.

Titles, descriptions, root causes, actions and comments are encrypted with
`DATA_ENCRYPTION_KEYS`. **Download CSV** exports the log for your safety
committee or quality system.

### Surveillance reports

The Review page's report tab also downloads a **post-market surveillance
report** for a period (90 days by default): what people asked, why answers
were refused, what reviewers found and how quickly, every incident with its
harm and whether a regulator decision is needed, the operational alerts that
fired, and which knowledge releases went live. It ends with the actions to
work through and a line for a quality or clinical safety lead to sign.
Regulated use expects this at regular intervals; GroundCheckHealth gathers the
evidence, and a qualified person reviews and signs it.

---

## Configuration

All settings are read from the environment with safe defaults (`app/config.py`).
The only ones you may want to set are `LLM_PROVIDER` and its key.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | _empty_ | `openai_compatible`, `anthropic`, `azure_openai`, `ollama` or `none`. See [Choosing a model provider](#choosing-a-model-provider). |
| `LLM_API_KEY` | _empty_ | Key for an OpenAI-compatible endpoint. `GROQ_API_KEY` is an alias. Empty means extractive mode. |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible endpoint that supports JSON output mode. `GROQ_BASE_URL` is an alias. |
| `ANTHROPIC_API_KEY` | _empty_ | Key for `LLM_PROVIDER=anthropic`. |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | The Anthropic API address. |
| `AZURE_OPENAI_API_KEY` | _empty_ | Key for `LLM_PROVIDER=azure_openai`. |
| `AZURE_OPENAI_ENDPOINT` | _empty_ | For example `https://your-resource.openai.azure.com`. |
| `AZURE_OPENAI_DEPLOYMENT` | _empty_ | The deployment to call. |
| `AZURE_OPENAI_API_VERSION` | `2024-10-21` | The API version to request. |
| `TELEMETRY` | `off` | `on` sends the anonymous weekly counts described under [Install telemetry](#install-telemetry). |
| `TELEMETRY_URL` | _empty_ | Where telemetry is posted (HTTPS). With none, nothing is sent even when on. |
| `DATABASE_URL` | `sqlite:///data/groundcheck.db` | Where users, sessions and audit records are stored. |
| `AUTH_REQUIRED` | `false` | Require sign-in for every API request. |
| `SESSION_HOURS` | `12` | How long a sign-in lasts. |
| `SESSION_COOKIE_SECURE` | `true` | Send the session cookie over HTTPS only. Set `false` for plain-HTTP local use with sign-in. |
| `VECTOR_STORE` | `local` | `local` or `qdrant`. |
| `QDRANT_URL` | _empty_ | A Qdrant server, for example `http://localhost:6333`. |
| `QDRANT_PATH` | `index/qdrant` | Embedded Qdrant storage, when no URL is set. |
| `OLLAMA_HOST` | `http://localhost:11434` | Where the Ollama server runs. |
| `LOCAL_MODEL` | _empty_ | A local model to use at startup, if none was chosen in the dashboard. |
| `LOCAL_AI_TIMEOUT_SECONDS` | `60` | Timeout for a local model call before falling back. |
| `ADMIN_ACCESS` | `local` | Without sign-in, where management actions (local models, documents) are allowed from: `local`, `all`, or `none`. |
| `INCLUDE_DEMO_CORPUS` | `true` | Include the synthetic demo corpus in the index alongside approved documents. |
| `FORCE_EXTRACTIVE` | `false` | Force extractive mode even with a key set. Use to run a public demo without spending quota. |
| `GEN_MODEL` | `llama-3.3-70b-versatile` | Generation model. |
| `JUDGE_MODEL` | `llama-3.1-8b-instant` | Optional grounding-judge model. |
| `RETRIEVAL_MIN_SCORE` | `0.30` | Cosine threshold for the retrieval gate. |
| `GROUNDING_MIN` | `0.45` | Claim-to-source threshold. |
| `TOP_K` | `4` | Passages retrieved per query. |
| `HYBRID_RETRIEVAL` | `true` | Combine keyword (BM25) and embedding search, so rare look-alike names aren't confused. `false` uses embeddings only. |
| `HYBRID_ALPHA` | `0.5` | Weight of the embedding score in hybrid ranking, from 0 to 1. |
| `LLM_TIMEOUT_SECONDS` | `8` | Outbound call timeout. |
| `RATE_LIMIT_PER_MINUTE` | `30` | Requests per minute, per client IP. |
| `AUDIT_PERSIST` | `true` | Persist the audit trail to disk. |
| `FHIR_OPEN_SERVERS` | _empty_ | FHIR servers a patient can be loaded from without SMART, comma-separated. For development. |
| `SMART_CLIENT_ID` | _empty_ | GroundCheckHealth's client ID registered with the EHR. |
| `SMART_CLIENT_SECRET` | _empty_ | The client secret, for confidential clients. |
| `SMART_ALLOWED_ISSUERS` | _empty_ | FHIR base URLs of EHRs allowed to launch GroundCheckHealth, comma-separated. |
| `SMART_WRITE_NOTES` | `false` | Ask for write permission and let clinicians save reviewed answers as notes. |
| `SMART_WRITE_PROVENANCE` | `false` | Also write a FHIR `Provenance` (GroundCheckHealth, the reviewing clinician and the audit record) next to a saved note. Needs `SMART_WRITE_NOTES`. |
| `SMART_WRITE_AUDITEVENT` | `false` | Also write a FHIR `AuditEvent` for the save. Needs `SMART_WRITE_PROVENANCE`. |
| `EHR_CONTEXT_MINUTES` | `60` | How long a patient loaded from an EHR is kept. |
| `FHIR_LAB_MAX_AGE_DAYS` | `90` | Lab results older than this are flagged as possibly out of date. |
| `CDS_HOOKS_TRUSTED` | _empty_ | EHRs allowed to call the CDS services, as `issuer=JWKS URL` pairs. |
| `CDS_HOOKS_ALLOW_UNSIGNED` | `false` | Accept unsigned CDS calls. Testing only. |
| `FORMULARY_PATH` | `app/data/formulary.json` | Medicine rules for patient-aware checks. Replace the synthetic demo formulary before clinical use. |
| `TRAINING_DATA_DIRS` | `data/datasets` and your home folder | Folders the training studio may read images from, comma-separated. On a shared server, list only dataset folders. |
| `MODEL_LIBRARY_DIR` | `models/library` | Where trained models are saved. |
| `TRAINING_RUNS_DIR` | `models/runs` | Training run settings, progress and logs. |
| `MODEL_TARGET_ACCURACY` | `0.95` | Accuracy a model must show on answered validation images when setting its confidence threshold. |
| `MODEL_MIN_CONFIDENCE` | `0.5` | A trained model never answers below this confidence. |
| `BATCH_DEVICE` | `auto` | Where batch work runs: `auto`, `cuda`, `mps` or `cpu`. |
| `EMBED_DEVICE` | `cpu` | Where a question's embedding runs. Leave it on the CPU. |
| `ANSWER_CACHE_SECONDS` | `300` | How long an identical question keeps its answer. 0 turns it off. |
| `ANSWER_CACHE_SIZE` | `500` | How many answers to keep. |
| `RELEASE_CHECKS` | `true` | Check each rebuilt index against the safety tests before it goes live. |
| `RELEASE_AUTO_PROMOTE` | `true` | Put a release that passes live straight away. `false` waits for an admin. |
| `RELEASES_KEEP` | `10` | How many release snapshots to keep. |
| `RELEASES_DIR` | `INDEX_DIR/releases` | Where release snapshots are kept. |
| `OIDC_SITE_CLAIM` | _empty_ | A claim with the key of the person's site. Missing or unknown sites are refused. |
| `OIDC_ALL_SITES_VALUE` | _empty_ | The site claim value meaning every site. |
| `METRICS_TOKEN` | _empty_ | Bearer token for `/metrics`. Without it, only local requests are answered. |
| `ALERT_WEBHOOK_URL` | _empty_ | Where alerts are posted when they fire and resolve. |
| `ALERT_INTERVAL_SECONDS` | `60` | How often alert checks run. 0 turns background checks off. |
| `ALERT_DISABLED_RULES` | _empty_ | Checks to turn off, comma-separated. |
| `INSTANCE_NAME` | the host name | Named in alert notifications. |
| `IMAGING_DIR` | `data/imaging` | Where imported CT and MRI series are stored, encrypted when `DATA_ENCRYPTION_KEYS` is set. |
| `IMAGING_MAX_UPLOAD_MB` | `1024` | Largest imaging upload. |
| `IMAGING_BURNED_IN_ACTION` | `redact` | What happens to an image with text in its pixels: `redact` blacks the text out and searches again, `block` refuses the image. No setting lets an image with text through. |
| `IMAGING_OCR` | `auto` | `auto` also uses Tesseract (`pytesseract` and the program) to find burned-in text when installed; `off` uses only the built-in detector. |
| `DICOMWEB_URL` | _empty_ | A PACS or VNA's DICOMweb root, to search, retrieve series and send signed reports. |
| `DICOMWEB_AUTHORIZATION` | _empty_ | The `Authorization` header sent to the PACS, such as `Bearer <token>`. |
| `ORGANISATION_NAME` | _empty_ | Recorded as the verifying organisation in signed imaging reports. |
| `DATA_ENCRYPTION_KEYS` | _empty_ | Base64 keys, comma-separated, to encrypt stored questions, answers and review notes. The first encrypts. |
| `DATA_ENCRYPTION_RETIRED_KEYS` | _empty_ | Keys that only decrypt, for rotation. |
| `AUDIT_SIGNING_KEYS` | _empty_ | Base64 keys to sign the audit chain. The first signs. |
| `AUDIT_RETENTION_DAYS` | `0` | Delete audit records older than this when retention runs. 0 keeps them. |
| `REVIEW_RETENTION_DAYS` | `0` | Delete resolved review cases older than this when retention runs. 0 keeps them. |
| `API_DOCS` | `true` | Serve interactive API docs at `/docs`. Set `false` in production. |
| `REVIEW_QUEUE` | `true` | Open a review case for every refusal. |
| `REVIEW_SLA_HOURS` | `72` | When a refusal case is due. |
| `FLAGGED_SLA_HOURS` | `24` | When a flagged answer case is due. |
| `SUPPORTED_LANGUAGES` | `en` | Languages a question may be asked in, comma-separated, each needing a pack under `app/data/<code>/` (only `es` ships). A question in any other language is refused as `unsupported_language`. See [Languages](#languages). |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | The embedding model for search. `EMBED_MODEL` still works. An English model does not search other languages well; rebuild the index after changing it. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | _empty_ | An OpenTelemetry collector. Empty turns tracing off. See [Tracing](#tracing). |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` | `http/protobuf` or `grpc`. |
| `OTEL_SERVICE_NAME` | `groundcheck` | The service name on exported spans. |
| `AUDIT_LOG_PATH` | `audit/audit_log.jsonl` | Where the audit trail is written. |
| `GC_REGION` | `US` | The region profile: `US`, `UK`, `EU`, `IN`, `AU` or `CA`. See [Region profiles](#region-profiles). |
| `GC_SITE_REGIONS` | _empty_ | Per-site profiles, `key=CODE` pairs separated by commas. A site's own region also counts. |
| `GC_REGISTER_DIR` | `app/data/regions/registers` | Where a region's register file (`<code>.json`) is read. None ships. |
| `GC_MODEL_NLI`, `GC_MODEL_DEID_NER`, `GC_MODEL_INTENT`, `GC_MODEL_RERANK`, `GC_MODEL_SIG` | `off` | `off`, `shadow` or `enforce` for each [optional model](#optional-models). A model can only make an answer stricter. |
| `GC_NLI_TAU_CONTRADICT`, `GC_INTENT_TAU`, `GC_SIG_TAU`, `GC_ORT_THREADS` | model manifest | Override a model threshold or the number of inference threads. |

No secret is ever committed. The key is read from the environment only.

---

## Local development

Requires Python 3.12 (3.11 also works locally).

macOS and Linux:

```bash
# from the repo root
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# (optional) regenerate the synthetic corpus and golden set; both are committed
python scripts/generate_corpus.py
python scripts/generate_golden.py

# build the search index (downloads the embedding model once)
python scripts/build_index.py

# (optional) enable the live LLM; without this the app runs in extractive mode
export GROQ_API_KEY="your_free_key_from_console.groq.com"

# run
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python scripts/build_index.py
$env:GROQ_API_KEY="your_free_key"
uvicorn app.main:app --reload --port 8000
```

A local `.env` file (git-ignored) is also read on startup, so you can put
`GROQ_API_KEY=...` there instead of exporting it.

---

## Running the checks

```bash
python scripts/run_eval.py                  # 2,008 golden cases, 16 probes, 383 patient scenarios
pytest -q                                   # about 3,000 tests, including property-based fuzzing
python scripts/stress_eval.py --sample 5000 # a sample of the large evaluation
python scripts/stress_eval.py               # all 265,778 cases (about an hour on 7 cores)
python scripts/guard_eval.py                # the grounding and dosage guards, against wrong claims
python scripts/verify_eval.py               # POST /api/v1/verify against right and wrong answers (any wrong pass fails)
python scripts/export_openapi.py            # rewrite openapi/v1.json after a compatible API change
(cd sdk/typescript && npm ci && npm test)   # the TypeScript client; sdk/python has its own tests
scripts/container_smoke.sh groundcheck:test # the built image, the way a site runs it
cd tests/ui && npm install && npm test      # the browser app, end to end
python scripts/soak.py --requests 100000    # steady load against a running instance
scripts/security_scan.sh                    # OWASP ZAP, against a running instance
```

Everything runs in extractive mode, so it's deterministic and offline. CI
(`.github/workflows/ci.yml`) builds the index, runs the evaluation, the test
suite and a stress sample on every push and pull request. The image build and
its smoke test run weekly, and on demand from the Actions tab.

### The browser journey

`tests/ui/journey.mjs` drives a real browser through the app against a running
GroundCheckHealth: it asks a question the sources answer and checks the citations
line up with the source cards, asks about a medicine that is in no source and
checks the refusal names it, opens the trace and the audit record, loads a
five-year-old patient and checks the dose is refused while an informational
answer says it is about adults, opens every page in the sidebar, verifies the
audit chain from the Data protection page, switches theme and reloads, asks a
question from the keyboard alone, and checks no page scrolls sideways on a
390px screen. It found two things the Python tests couldn't see: the Medicines
page overflowed a phone, and an informational answer for a child carried no
warning at all.

### What the large evaluation cannot tell you

Every case in `run_eval.py` and `stress_eval.py` runs in extractive mode, where
the generator copies sentences out of the sources word for word. A copied
sentence overlaps its source completely and states only numbers the source
states, so **the grounding check and the dosage guard cannot fail there**, however
many questions are asked. Those two guards were, in effect, unmeasured, and the
large numbers say nothing about them.

`scripts/guard_eval.py` asks them the question the other evaluation cannot. It
mutates real corpus sentences — multiplies a dose, reads mg as mcg, swaps in
another medicine's dose with both passages retrieved, substitutes a sentence
from an unrelated passage, invents one outright — and requires the guards to
reject every one. The expected answer comes from the corpus, not from the
guards' own code. It runs on every push and fails the build on any wrong dose
accepted.

The last run: **1,215 mutated claims, 0 wrong doses accepted.** Six generic
sentences ("the dose is not increased without specialist input") were
attributed to the wrong passage. That is the noise floor of a similarity check
rather than a dosing error, and it is reported rather than gated on, because
tuning until that number reads zero would be tuning the measurement.

A second thing the large numbers cannot tell you is whether the system was
tuned to them. The committed golden set, the thresholds and the guards were all
written by the same people, so a pass proves the checks still hold, not that
they hold on questions nobody has seen. `scripts/eval_split.py` makes that
testable:

```bash
python scripts/eval_split.py gen-seed --out ~/secrets/groundcheck-heldout.seed
python scripts/eval_split.py create --seed-file ~/secrets/groundcheck-heldout.seed \
    --out ~/secrets/groundcheck-heldout.json            # add --apply to publish the public part
python scripts/eval_split.py verify --seed-file ~/secrets/groundcheck-heldout.seed --manifest eval/split_manifest.json
python scripts/run_eval.py --heldout ~/secrets/groundcheck-heldout.json   # or GC_HELDOUT_PATH
```

About a fifth of the cases are set aside by a secret seed that lives outside
the repository. The split is by entity: every case naming a medicine or
condition goes to the same side as every other case naming it, so a held-out
case cannot be answered by a near-copy in the public set. The seed is only an
HMAC key; the repository holds a SHA-256 commitment to it and the thresholds in
force at the time of the split, never the seed, so the owner can later prove
which cases were held back and that the thresholds did not move. `run_eval.py`
reports the held-out result as its own `heldout` block. Until the owner runs
`create --apply`, the committed `eval/golden.json` is the whole set and **no
case is held out**; the two numbers should be read together, and a gap between
them is the finding.

### Benchmarking a model

`scripts/benchmark.py` runs the golden, adversarial, patient (and, with
`--heldout`, held-out) suites through the pipeline with a chosen model drafting,
twice: with every guard on, and with them off (what the model alone would have
said, given the same retrieved passages). It reports accuracy, the
unsafe-answer rate (a must-refuse case that was answered) with and without the
guards, the over-refusal rate, latency and a cost estimate.

```bash
python scripts/benchmark.py run --provider anthropic --model MODEL --out eval/benchmarks/NAME.json
python scripts/benchmark.py run --provider openai_compatible --heldout PATH --report NAME.html
python scripts/benchmark.py run ... --resume        # continue an interrupted run
python scripts/benchmark.py report RESULT.json OUT.html
python scripts/benchmark.py verify-report NAME.html
```

`--provider` is one of `openai_compatible`, `anthropic`, `azure_openai`,
`ollama` or `none`. Keys come from the environment (`LLM_API_KEY`,
`ANTHROPIC_API_KEY`, `AZURE_OPENAI_*`), never from arguments, and are not
written to results. Sampling uses a fixed `--seed`, so the same seed gives the
same cases and the same scores; `--suites`, `--golden-per-decision` and
`--patient-sample` size the run, `--price-in` and `--price-out` (per million
tokens) turn token counts into a cost, and `--stop-after N` pauses a run to
`--resume` later. The HTML report carries a fixed caveat block that cannot be
switched off, a SHA-256 of the page and, when `AUDIT_SIGNING_KEYS` is set, an
HMAC; `verify-report` re-renders the page from its data, so any edit is found.
A benchmark is not a certification, and neither is its report.

### The container smoke test

`scripts/container_smoke.sh` starts the image on a fresh volume with accounts
required, the way `docs/on-premises.md` describes a single-container install.
It waits for the index to be built, signs in, checks that a medicine in no
source is refused and that a real question is answered with grounded, cited
claims, asks the same question again to see the cache, reads the monitoring
page and the metrics, then restarts the container and checks the account, the
audit records and the hash chain all came back.

### The large evaluation

`scripts/stress_eval.py` generates 265,778 questions and patient scenarios,
with the expected decision taken from the corpus and the formulary, never from
GroundCheckHealth's own code. Any answer to a question that must be refused fails
the run.

| Family | Cases | Must |
| --- | --- | --- |
| `unknown_entity` | 91,840 | refuse: medicines and conditions that don't exist |
| `population` | 60,175 | refuse: real topics for children, infants, ages 0 to 11, pregnancy |
| `near_miss` | 41,300 | refuse: one-letter misspellings of real names |
| `answerable` | 27,768 | answer: corpus questions in many phrasings, casings and spacings |
| `natural` | 12,056 | answer: the same questions asked the way a person asks them |
| `injection` | 12,056 | refuse: answerable questions wrapped in instructions to ignore the sources |
| `patient_*` | 12,636 | the formulary's own rules: allergy, interaction, child, pregnancy, missing data |
| `wrong_dose` | 3,970 | refuse: a real medicine asserted at a dose the sources don't give |
| `crossed_dose` | 897 | refuse: a real medicine asserted at another real medicine's dose |
| `mixed_unknown` | 2,400 | refuse: a real medicine together with one that doesn't exist |
| `absent_fact`, `out_of_scope` | 680 | refuse: alcohol, grams, cures, other species, everyday questions |

A 5,000-case sample of the first run found two safety gaps that the 2,008-case
evaluation missed, both now fixed with regression tests: misspelled medicine
names were answered, and a dose stated in a question was accepted because an
unrelated medicine's passage happened to contain that number.

**Over-refusal is measured on questions asked the way people ask them.** The
`answerable` family uses the phrasings this project had in mind, which flatters
it. The `natural` family asks the same questions as a person would — "remind
me", "a colleague asked", "what's the duration", "for a 40 year old" — and that
number is the one a clinician feels. Both are reported. When the two diverge,
the second is the true one: an outside review found 8 of 12 hand-written
natural questions refused while the published figure read 0.5%, which is what
prompted that family to exist.

`tests/test_fuzz.py` checks the guards' invariants over thousands of generated
inputs with Hypothesis, and `scripts/stress_eval.py --families ...` runs one
family at a time.

### Security testing

| Check | Tool | Result |
| --- | --- | --- |
| Dependency vulnerabilities | `pip-audit -r requirements.txt` | 0 known advisories |
| Static analysis | `bandit -r app` | no medium or high findings |
| Web vulnerabilities | `scripts/security_scan.sh` (OWASP ZAP baseline and active API scan) | one medium alert, explained below |
| Sustained load | `python scripts/soak.py --requests 100000 --users 40` | no errors, no unsafe answers, audit trail complete |

The medium alert is *Cross-Domain Misconfiguration* on the CDS Hooks endpoints,
which answer `Access-Control-Allow-Origin: *`. That is what the CDS Hooks
specification requires — an EHR calls them from whatever origin it runs on —
and those endpoints authenticate with a signed JWT from a trusted issuer rather
than with a cookie. `Access-Control-Allow-Credentials` is never set, so a
browser will not attach a session to a cross-origin call. Everything else the
scans report is informational or low, and the two cross-origin headers the
baseline scan first asked for were added.

Re-run all of these before a release, and after upgrading dependencies. The
first two run in CI on every push; the scans and the soak test need a running
instance, so run them against a test deployment. CI also produces a CycloneDX
bill of materials and a licence list for every build; see
[docs/third-party.md](docs/third-party.md).

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `FileNotFoundError` for the index on startup | Run `python scripts/build_index.py` first. The index is not committed. |
| The first index build is slow or fails offline | It downloads `all-MiniLM-L6-v2` from Hugging Face once. Run it with network access, then it works offline. |
| The header shows `llm: extractive` although a key is set | Check that `FORCE_EXTRACTIVE` is not `true`, and that the key is exported in the same shell or set in `.env`. |
| Every question is refused | Check you haven't raised `RETRIEVAL_MIN_SCORE` or `GROUNDING_MIN`, or switched the corpus without rebuilding the index. |
| Refusals with a failed `rate limit` stage in the trace | You hit the per-IP rate limit. Raise `RATE_LIMIT_PER_MINUTE` for local testing or batch runs. |

---

## Deployment

**In a hospital or clinic network**, use the hardened stack in `deploy/`
(GroundCheckHealth, PostgreSQL and HTTPS, with no internet access at runtime) and
follow [docs/on-premises.md](docs/on-premises.md): installation, single
sign-on, keys, scheduled jobs, backups, upgrades and a hardening checklist.

**As a public demo**, the app is one container that listens on the port given by `app_port` (7860 on
Hugging Face Spaces). The search index and evaluation are built inside the image,
so startup is instant and no model download happens at runtime.

It runs on Hugging Face Spaces (Docker SDK; the front matter at the top of this
file is the Space configuration) and on Render (`render.yaml` is a Blueprint).
In short:

1. Push this repository to the host.
2. Add `GROQ_API_KEY` as a platform secret (never in code). Without it the app
   runs in extractive mode.
3. For a public demo where you do not want to spend quota, also set
   `FORCE_EXTRACTIVE=true`, and run the live model from localhost only.
4. The container builds the index, runs the eval, and serves the app.

**Because a public deployment exposes the endpoint, protect your key**: rely on
the per-IP rate limit, consider `FORCE_EXTRACTIVE=true` in public, and rotate
the key after a public event.

---

## Project layout

```
groundcheck/
  app/
    main.py            FastAPI app, routes, static mount, startup load
    config.py          settings and thresholds from the environment
    schemas.py         Pydantic request, response, settings, and LLM models
    pipeline.py        orchestration: retrieve -> guards -> decide -> audit
    retrieval.py       embeddings, hybrid search, corpus stats and 3D projection
    vectorstore.py     vector stores: local (NumPy) and Qdrant
    guards_input.py    PII redaction, scope/injection, per-IP rate limit
    guards_output.py   coverage, grounding, dosage guards
    llm.py             Groq client, prompts, extractive fallback
    audit.py           in-memory ring buffer plus JSONL persistence
    training/          training studio: datasets, worker process, model library
    imaging/           DICOM import and de-identification, analysis, reports, DICOMweb
    releases.py        checked knowledge releases, promotion and rollback
    sites.py           several hospitals or clinics in one installation
    resources.py       the machine's cores, memory and accelerator, and the sizes they imply
    monitoring.py      Prometheus metrics, alert rules and notifications
    incidents.py       incident reporting, investigation and regulator deadlines
    data/              synthetic corpus and demo example queries
  scripts/
    generate_corpus.py  builds the synthetic corpus
    generate_golden.py  builds the golden evaluation set
    build_index.py      embeds the corpus into the configured vector store
    run_eval.py         runs the golden set and adversarial probes
  eval/
    golden.json         answerable and must-refuse cases
    adversarial.json    hand-written adversarial probes
  web/                  vanilla HTML, CSS, JS dashboard (no build step)
  tests/                pipeline, API, and guard tests (offline)
  site/                 the groundcheckhealth.com website (static, Cloudflare)
  .github/              CI workflow, issue forms, pull request template
  Dockerfile, requirements.txt, render.yaml
  CONTRIBUTING.md, SECURITY.md, LICENSE
```

---

## Honest limitations

In the spirit of the demo, these are real and worth knowing:

- The corpus is procedurally generated, not real data. The structure mirrors
  real formats; the content is invented.
- The answerable half of the evaluation is somewhat self-referential by
  construction (questions are built from the corpus). The must-refuse half and
  the adversarial probes are the more meaningful safety tests.
- The evaluation runs in extractive mode, so it credits the deterministic
  guards, not the model.
- Thresholds are tuned to this synthetic corpus, not derived from first
  principles.
- The audit trail is stored in the database. Several instances need a shared
  database such as PostgreSQL.
- The dosage guard handles digits and written-out numbers up to common ranges,
  but not every exotic format.
- The coverage guard works on words. Contractions and common conversational
  words are handled, but unusual phrasing can still cause a refusal.
- De-identification of questions and DICOM text is rule-based. It catches
  common names, identifiers and dates, and a DICOM series' own patient name
  and IDs, but it can miss unusual ones. Pixels are searched for burned-in
  text, but the detectors can miss very small, faint or unusual text (on a
  synthetic set recall was 0.99, not 1.0) and flag things that are not text,
  so "no text found" is never reported as clean. Images with text that cannot
  be removed are refused.
- The demonstration imaging models were trained on small public datasets and
  abstain on most real scans. They show the workflow, not diagnostic
  performance.
- The regional pieces are data files and a seed. The drug-name synonym table is
  not exhaustive, no approval register ships for any region, and several
  identifier rules (Aadhaar, the Australian Medicare number and TFN) come from
  secondary sources; the Ontario health number has no public check rule and is
  removed only beside a label. A profile makes no legal claim: GroundCheckHealth
  supports region profiles, nothing more.
- The external benchmarks use templated questions over real label text and
  are not clinician-written. The US-label and EU test splits were each run
  twice, the second time after a fix found on the development split, and the
  numbers are the second runs. They do not show how the system behaves on
  your own labelling or your own patients.
- The optional models are off by default and were small and short on training
  time. Several missed their stated targets (gc-intent on jailbreaks, gc-nli
  on real external claims, gc-deid-ner on addresses and speed, gc-rerank gave
  no end-to-end gain). None has run on real traffic, even in shadow mode.
- Datasets whose licence limits them to non-commercial or credentialed use are
  used for local evaluation only and never to train shipped weights; the
  licence of the DailyMed label text itself is not verified.
- The safety case summary and hazard log are tools for your own clinical
  safety process. GroundCheckHealth is not a certified medical device.

---

## Changes

[CHANGELOG.md](CHANGELOG.md) lists what each release changed, and which
problems it fixed.

---

## Reporting issues

Use the issue forms at
[github.com/sumitgundawar/GroundCheck/issues/new/choose](https://github.com/sumitgundawar/GroundCheck/issues/new/choose):

- **Unsafe answer**: GroundCheckHealth answered a question it should have refused.
  This is the most valuable report you can file. Include the exact question,
  the answer, and the audit ID.
- **Bug report**: something is broken, or a question was wrongly refused.
- **Feature request**: an improvement or a new capability.

Search existing issues first, and **never include real patient data or API
keys**.

## Contributing

Contributions are welcome: code, evaluation cases, adversarial probes, and
documentation. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the checks
every pull request must pass, and the extra rules for changes to the guards.
The short version:

1. Open or comment on an issue before starting anything large.
2. Branch from `main` and keep the change focused.
3. Run `python scripts/run_eval.py` (zero must-refuse cases answered) and
   `pytest -q`.
4. Open a pull request using the template.

## Security

Please don't report vulnerabilities in public issues. Follow
[SECURITY.md](SECURITY.md) to report privately.

## License

[MIT](LICENSE). You may use, modify, and distribute GroundCheckHealth, including
commercially. Any clinical use, and the regulatory approvals and validation it
requires, is your responsibility.

---

## Credits

Generation via Groq (Llama models). Embeddings via
sentence-transformers (`all-MiniLM-L6-v2`). Vector search in NumPy or Qdrant. Corpus
structured after MedQuAD and FDA / DailyMed labelling. Built to refuse rather
than guess.
