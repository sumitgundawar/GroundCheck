"""Write app/data/demo_vectors.npz: the demo corpus embedded once, so `groundcheck verify` starts without embedding it.

Run from the repository root after changing app/data/corpus.json or the embedding model:
    python scripts/build_demo_vectors.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app import config, console, retrieval  # noqa: E402


def main() -> None:
    records = retrieval.load_demo_corpus()
    vectors = retrieval.embed_batch([r["text"] for r in records])
    out = config.DATA_DIR / "demo_vectors.npz"
    np.savez_compressed(out, vectors=vectors.astype("float32"), fingerprint=np.array(console._fingerprint(records)))
    print(f"Wrote {out} ({len(records)} passages, {out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
