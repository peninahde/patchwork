"""Find code by meaning: functions and top-level blocks embedded with a local model, cached on disk."""

import ast
import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from patchwork import workspace

MODEL_NAME = "google/embeddinggemma-2"
MODEL_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"  # pinned: always the same model weights
QUERY_PROMPT = "CodeRetrieval"  # EmbeddingGemma 2 task prompt for "a question that should find code"
CACHE_FOLDER = ".patchwork"  # inside the workspace; excluded from every tool and from the test sandbox
INDEX_FILE = "code_index.json"
VECTORS_FILE = "code_vectors.npy"
INDEX_VERSION = 1


# ---------------------------------------------------------------- chunking


@dataclass
class Chunk:
    """One searchable piece of code: a function, a class or a group of top-level statements."""

    path: str
    name: str
    kind: str  # "function", "class" or "block"
    start: int  # first line, 1-based
    end: int  # last line, inclusive

    @property
    def id(self) -> str:
        return f"{self.path}::{self.name}"

    def location(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


def _block_name(nodes: list[ast.stmt]) -> str:
    if all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes):
        return "<imports>"
    for node in nodes:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        for target in targets:
            if isinstance(target, ast.Name):
                return target.id
    return "<module code>"


def chunk_source(path: str, source: str) -> list[Chunk]:
    """Cut a Python file into functions, classes and top-level blocks, each with exact line ranges.

    Consecutive top-level statements form one block, but imports and other statements are kept
    apart. A module docstring on its own is not code, so it is not indexed.
    """
    tree = ast.parse(source)
    chunks: list[Chunk] = []
    pending: list[ast.stmt] = []

    def flush() -> None:
        if not pending:
            return
        if not (len(pending) == 1 and isinstance(pending[0], ast.Expr)
                and isinstance(getattr(pending[0], "value", None), ast.Constant)):
            chunks.append(Chunk(path, _block_name(pending), "block", pending[0].lineno, pending[-1].end_lineno))
        pending.clear()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            flush()
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.append(Chunk(path, node.name, kind, start, node.end_lineno))
            continue
        is_import = isinstance(node, (ast.Import, ast.ImportFrom))
        if pending and is_import != isinstance(pending[-1], (ast.Import, ast.ImportFrom)):
            flush()
        pending.append(node)
    flush()

    # Two blocks can end up with the same name (e.g. two "<module code>" groups); keep ids unique.
    seen: dict[str, int] = {}
    for chunk in chunks:
        seen[chunk.name] = seen.get(chunk.name, 0) + 1
        if seen[chunk.name] > 1:
            chunk.name = f"{chunk.name}#{seen[chunk.name]}"
    return chunks


def chunk_text(chunk: Chunk, source_lines: list[str]) -> str:
    """What gets embedded: the model card's document format, with the location as the title."""
    code = "\n".join(source_lines[chunk.start - 1 : chunk.end])
    return f"title: {chunk.path} {chunk.name} | text: {code}"


def source_files(ws: Path) -> list[str]:
    """Program source files only: .py files outside tests/, after the shared exclusions."""
    return [f for f in workspace.list_files(ws) if f.endswith(".py") and not f.startswith("tests/")]


def chunk_at(chunks: list[Chunk], path: str, line: int) -> Chunk | None:
    """The chunk that contains a given line, used to turn a grep hit into a function or block."""
    for chunk in chunks:
        if chunk.path == path and chunk.start <= line <= chunk.end:
            return chunk
    return None


# ---------------------------------------------------------------- embedding model


def _quiet_model_libraries() -> None:
    """Hide loading bars and library notices; real errors still show."""
    for name, value in (("TOKENIZERS_PARALLELISM", "false"), ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
                        ("HF_HUB_VERBOSITY", "error"), ("TRANSFORMERS_VERBOSITY", "error")):
        os.environ.setdefault(name, value)
    # PyTorch logs "NOTE: Redirects are currently not supported in MacOs." when it is imported.
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(lambda record: False)
    try:
        from transformers.utils import logging as transformers_logging

        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()
    except ImportError:
        pass


class Embedder:
    """Loads EmbeddingGemma 2 (text part only) the first time it is needed."""

    def __init__(self) -> None:
        self._model = None
        self.load_seconds = 0.0

    def _load(self):
        if self._model is None:
            _quiet_model_libraries()
            from sentence_transformers import SentenceTransformer  # slow import, so only when needed

            start = time.perf_counter()
            options = dict(
                revision=MODEL_REVISION,
                config_kwargs={"vision_config": None, "audio_config": None},  # text only: ~270M parameters
            )
            try:  # use the cached copy without contacting Hugging Face
                self._model = SentenceTransformer(MODEL_NAME, local_files_only=True, **options)
            except OSError:  # not downloaded yet
                self._model = SentenceTransformer(MODEL_NAME, **options)
            self.load_seconds = time.perf_counter() - start
        return self._model

    def documents(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        return np.asarray(
            model.encode(texts, prompt_name="Document", normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def query(self, text: str) -> np.ndarray:
        model = self._load()
        return np.asarray(
            model.encode(text, prompt_name=QUERY_PROMPT, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


# ---------------------------------------------------------------- the cached index


@dataclass
class RefreshReport:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # files with syntax errors
    embedded_chunks: int = 0
    seconds: float = 0.0
    rebuilt_reason: str = ""  # why the saved index was not used, if it was not
    save_error: str = ""  # why the refreshed index could not be saved, if it could not

    def summary(self) -> str:
        notes = ""
        if self.rebuilt_reason:
            notes += f" (saved index not used: {self.rebuilt_reason})"
        if self.save_error:
            notes += f" (not saved: {self.save_error})"
        if not (self.added or self.changed or self.removed or self.skipped):
            return "index up to date" + notes
        parts = []
        for label, files in (("added", self.added), ("re-embedded", self.changed), ("removed", self.removed),
                             ("skipped (syntax error)", self.skipped)):
            if files:
                parts.append(f"{label}: {', '.join(files)}")
        return f"index refreshed in {self.seconds:.2f}s ({self.embedded_chunks} chunks embedded); " + "; ".join(parts) + notes


class CodeIndex:
    """Vectors for every chunk, plus a fingerprint of each file, saved in <workspace>/.patchwork/."""

    def __init__(self, ws: Path, embedder: Embedder | None = None) -> None:
        self.ws = ws.resolve()
        self.embedder = embedder or get_embedder()
        self.folder = self.ws / CACHE_FOLDER
        self.file_hashes: dict[str, str] = {}
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.load_problem = ""  # set when a saved index existed but could not be used
        self._load()

    def _load(self) -> None:
        """Use the saved index if it is complete and readable; otherwise start empty and rebuild it."""
        index_path, vectors_path = self.folder / INDEX_FILE, self.folder / VECTORS_FILE
        if not (index_path.exists() and vectors_path.exists()):
            return
        try:
            data = json.loads(index_path.read_text())
            if (data.get("version"), data.get("model"), data.get("revision")) != (INDEX_VERSION, MODEL_NAME, MODEL_REVISION):
                return  # built with a different model: start over
            file_hashes = dict(data["files"])
            chunks = [Chunk(**c) for c in data["chunks"]]
            vectors = np.load(vectors_path)
            if len(chunks) != len(vectors):
                raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Unreadable, damaged or mismatched: a wrong index would give wrong results, so rebuild it.
            self.load_problem = str(exc) or type(exc).__name__
            return
        self.file_hashes, self.chunks, self.vectors = file_hashes, chunks, vectors

    def _save(self) -> None:
        """Raises OSError if the index cannot be written; refresh() reports it."""
        self.folder.mkdir(exist_ok=True)
        data = {
            "version": INDEX_VERSION, "model": MODEL_NAME, "revision": MODEL_REVISION,
            "files": self.file_hashes, "chunks": [asdict(c) for c in self.chunks],
        }
        (self.folder / INDEX_FILE).write_text(json.dumps(data, indent=1))
        np.save(self.folder / VECTORS_FILE, self.vectors)

    def refresh(self) -> RefreshReport:
        """Bring the index in line with the files: embed new or edited files, drop deleted ones."""
        start = time.perf_counter()
        report = RefreshReport(rebuilt_reason=self.load_problem)
        self.load_problem = ""
        current = source_files(self.ws)
        keep = np.ones(len(self.chunks), dtype=bool)
        new_chunks: list[Chunk] = []
        new_texts: list[str] = []

        for path in sorted(set(self.file_hashes) - set(current)):
            report.removed.append(path)
            del self.file_hashes[path]
            keep &= np.array([c.path != path for c in self.chunks], dtype=bool)

        for path in current:
            source = workspace.read_file(self.ws, path)
            digest = hashlib.sha256(source.encode()).hexdigest()
            if self.file_hashes.get(path) == digest:
                continue
            (report.changed if path in self.file_hashes else report.added).append(path)
            self.file_hashes[path] = digest
            keep &= np.array([c.path != path for c in self.chunks], dtype=bool)
            try:
                file_chunks = chunk_source(path, source)
            except SyntaxError:
                report.skipped.append(path)
                continue
            lines = source.splitlines()
            new_chunks += file_chunks
            new_texts += [chunk_text(c, lines) for c in file_chunks]

        if report.removed or report.added or report.changed or report.skipped:
            kept = [c for c, k in zip(self.chunks, keep) if k]
            kept_vectors = self.vectors[keep] if len(self.chunks) else self.vectors
            if new_texts:
                new_vectors = self.embedder.documents(new_texts)
                kept_vectors = new_vectors if not kept else np.vstack([kept_vectors, new_vectors])
            self.chunks = kept + new_chunks
            self.vectors = kept_vectors if self.chunks else np.zeros((0, 0), dtype=np.float32)
            report.embedded_chunks = len(new_texts)
            try:
                self._save()
            except OSError as exc:  # the search still works from memory; it is just not cached
                report.save_error = exc.strerror or str(exc)
        report.seconds = time.perf_counter() - start
        return report

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """The k chunks closest in meaning to the query (cosine similarity of normalized vectors)."""
        if not self.chunks:
            return []
        scores = self.vectors @ self.embedder.query(query)
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]
