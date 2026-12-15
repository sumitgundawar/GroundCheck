# GroundCheckHealth

**Every medical AI answer, checked against your sources.**

GroundCheckHealth is an open-source safety check for medical AI answers. Put it in front of any
model, or use it without one. It checks each claim, dose and patient detail against the sources
you approve, passes only what a source states, and refuses with a reason when it cannot back one up.

```bash
pip install groundcheckhealth
groundcheck demo
groundcheck verify --question "What is the standard adult regimen of Caloradine?" \
  --answer "Caloradine is 150 mg once daily for 14 days."
groundcheck ask "What is Mendel solution used for?"
groundcheck serve --port 8000
```

`verify` exits 0 for pass, 1 for fail and 2 for review, and `--json` prints the full result.
`--sources DIR` checks against your own `.txt`, `.md` or `.json` documents instead of the
bundled demo corpus, which is synthetic: every medicine and dose in it is invented.

Optional extras: `[imaging]` for DICOM and images, `[training]`, `[qdrant]`, `[ml]`.

- Try it in your browser: https://sumitgundawar-groundcheck.hf.space/
- Website and test results: https://groundcheckhealth.com
- Source, full documentation and the HTTP API: https://github.com/sumitgundawar/GroundCheck

Not a medical device and not medical advice. It has not been clinically validated or cleared by
any regulator. MIT licensed.
