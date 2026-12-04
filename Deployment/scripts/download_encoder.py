"""Download the sentence encoder (``all-MiniLM-L6-v2``) into ``assets/encoder/`` at image build time.

The data pipeline embedded every plot with this encoder; serving must use the same one. Saving it into the
image means the service never downloads anything at startup (``HF_HUB_OFFLINE=1`` at runtime).

    python scripts/download_encoder.py [--dest assets/encoder] [--name sentence-transformers/all-MiniLM-L6-v2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main(argv: list[str] | None = None) -> int:
    """Download and save the encoder; print its folder and output dimension."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", default=str(DEPLOYMENT_DIR / "assets" / "encoder"))
    parser.add_argument("--name", default=ENCODER_NAME)
    args = parser.parse_args(argv)

    from sentence_transformers import SentenceTransformer

    dest = Path(args.dest)
    encoder = SentenceTransformer(args.name, device="cpu")
    encoder.save(str(dest))
    dim = int(encoder.get_sentence_embedding_dimension())
    (dest / "vibespace_encoder.json").write_text(
        json.dumps({"name": args.name, "dim": dim}, indent=2), encoding="utf-8"
    )
    print(json.dumps({"encoder": args.name, "dest": str(dest), "dim": dim}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
