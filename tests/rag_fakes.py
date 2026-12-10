"""Shared test helpers (not named conftest: solution/tests has one too)."""

import hashlib
import re

import numpy as np

from src.config import PROJECT_ROOT

KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"


class FakeEmbedder:
    """Bag-of-words hashing embedder: deterministic, no model download."""

    name = "fake-hash"
    dimension = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1
            out[row] /= np.linalg.norm(out[row]) or 1.0
        return out
