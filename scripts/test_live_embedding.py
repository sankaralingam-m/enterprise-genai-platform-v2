"""Temporary live integration test for embeddings/ollama_embedder.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.ollama_embedder import OllamaEmbedder, OllamaEmbedderError


EXPECTED_DIMENSIONS = 768
TEST_TEXT = "Employee annual leave policy"


def main() -> int:
    embedder = OllamaEmbedder(
        model="nomic-embed-text",
        base_url="http://localhost:11434",
    )

    print(f"Model: {embedder.model}")
    print(f"Endpoint: {embedder.endpoint}")

    try:
        vector = embedder.embed_text(TEST_TEXT)
    except OllamaEmbedderError as exc:
        print("Vector dimensions: N/A")
        print(f"Status: FAILURE ({exc})")
        return 1

    dimensions = len(vector)
    all_finite_numeric = all(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        for value in vector
    )

    print(f"Vector dimensions: {dimensions}")

    if dimensions != EXPECTED_DIMENSIONS:
        print(
            "Status: FAILURE "
            f"(expected {EXPECTED_DIMENSIONS} dimensions, got {dimensions})"
        )
        return 1

    if not all_finite_numeric:
        print("Status: FAILURE (vector contains non-numeric or non-finite values)")
        return 1

    print("Status: SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
