# External benchmark manifests

One `<name>.manifest.json` per tier A dataset fetched with `scripts/fetch_datasets.py`. Tier B and C data and
manifests stay under `data/external/` (gitignored) and are never committed. Downloaded data itself is never
committed either; only the manifest is.

Fields: `name`, `url`, `version` (the source commit or export date), `sha256` (over the sorted per-file
hashes), `files` (path, size, sha256), `licence`, `licence_text` (copied from the source card or terms
page at retrieval time, not paraphrased), `licence_source_url`, `licence_verified`, `licence_check` (how the
card was matched against the registry), `tier`, `retrieved_at`.

Tiers: A open and commercial use allowed; B research or non-commercial only, local evaluation; C
credentialed or DUA, obtained by the user.

`licence_verified: false` means the registry has not confirmed the licence from a source page. Such a
dataset is fetched only with `--allow-unverified` and must be confirmed before shipped weights use it.

Frozen test sets are split by source document and never trained on. The project's synthetic sets stay as
regression suites and are reported separately from these.
