import pytest
from rag_fakes import KB_DIR, FakeEmbedder

from src.config import Settings


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def make_settings(tmp_path):
    """Settings for the real corpus; thresholds overridable per test."""

    def _make(**overrides):
        values = dict(
            knowledge_base_dir=KB_DIR,
            index_path=tmp_path / "index",
            embedding_model="fake",
            embedding_revision=None,
            generation_mode="extractive",
        )
        values.update(overrides)
        return Settings(**values)

    return _make
