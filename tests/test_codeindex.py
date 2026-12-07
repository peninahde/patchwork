"""The cached code index: what is re-embedded, and what happens when the saved index is damaged
or cannot be written. A small fake embedder replaces EmbeddingGemma, so no model is loaded."""

import json

import numpy as np
import pytest
from patchwork import codeindex

WORDS = ["add", "count", "report", "words"]


class FakeEmbedder:
    """One dimension per known word: enough to rank chunks by meaning-ish overlap, instantly."""

    def __init__(self):
        self.embedded: list[str] = []

    def _vector(self, text: str) -> np.ndarray:
        v = np.array([text.lower().count(w) for w in WORDS], dtype=np.float32) + 0.01
        return v / np.linalg.norm(v)

    def documents(self, texts: list[str]) -> np.ndarray:
        self.embedded += texts
        return np.stack([self._vector(t) for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self._vector(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def indexed(ws, embedder):
    """The workspace with a second file, indexed and saved once."""
    (ws / "report.py").write_text("def report(words):\n    return count_words(words)\n")
    index = codeindex.CodeIndex(ws, embedder)
    index.refresh()
    embedder.embedded.clear()
    return ws


def index_file(ws):
    return ws / codeindex.CACHE_FOLDER / codeindex.INDEX_FILE


def test_a_saved_index_is_reused_and_only_edited_files_are_embedded_again(indexed, embedder):
    index = codeindex.CodeIndex(indexed, embedder)
    assert index.refresh().summary() == "index up to date"
    assert embedder.embedded == []

    (indexed / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    report = index.refresh()

    assert report.changed == ["calc.py"] and report.embedded_chunks == 1
    assert len(embedder.embedded) == 1 and "add" in embedder.embedded[0]


def test_deleted_files_leave_the_index_and_search_finds_by_meaning(indexed, embedder):
    index = codeindex.CodeIndex(indexed, embedder)
    assert [c.path for c, _ in index.search("count the words for the report", 1)] == ["report.py"]

    (indexed / "report.py").unlink()

    assert index.refresh().removed == ["report.py"]
    assert {c.path for c in index.chunks} == {"calc.py"}
    assert len(index.vectors) == len(index.chunks)


@pytest.mark.parametrize("damage", [
    lambda ws: index_file(ws).write_text("{not json"),
    lambda ws: index_file(ws).write_bytes(b"\xff\xfe"),
    lambda ws: index_file(ws).write_text(json.dumps([1, 2])),
    lambda ws: index_file(ws).write_text(json.dumps({**json.loads(index_file(ws).read_text()), "chunks": [{}]})),
    lambda ws: (ws / codeindex.CACHE_FOLDER / codeindex.VECTORS_FILE).write_bytes(b"not numpy"),
    lambda ws: np.save(ws / codeindex.CACHE_FOLDER / codeindex.VECTORS_FILE, np.zeros((5, 4), np.float32)),
    lambda ws: (index_file(ws).unlink(), index_file(ws).mkdir()),
])
def test_a_damaged_saved_index_is_rebuilt_not_trusted(indexed, embedder, damage):
    damage(indexed)

    index = codeindex.CodeIndex(indexed, embedder)
    report = index.refresh()

    assert sorted(report.added) == ["calc.py", "report.py"]
    assert "saved index not used" in report.summary()
    assert len(index.vectors) == len(index.chunks) == 2
    assert [c.path for c, _ in index.search("add", 1)] == ["calc.py"]


def test_an_index_that_cannot_be_saved_still_searches_and_says_so(ws, embedder, monkeypatch):
    def cannot_write(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(codeindex.CodeIndex, "_save", cannot_write)

    index = codeindex.CodeIndex(ws, embedder)
    report = index.refresh()

    assert "(not saved: Permission denied)" in report.summary()
    assert [c.path for c, _ in index.search("add", 1)] == ["calc.py"]


def test_a_file_with_a_syntax_error_is_skipped_and_reported(ws, embedder):
    (ws / "broken.py").write_text("def broken(:\n")

    report = codeindex.CodeIndex(ws, embedder).refresh()

    assert report.skipped == ["broken.py"]
    assert "skipped (syntax error): broken.py" in report.summary()
