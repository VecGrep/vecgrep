"""Shared fixtures for VecGrep tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

# Import graph module here so its import-time tree-sitter probe runs before
# test_chunker_ast.py replaces sys.modules["tree_sitter_languages"] with a mock.
import vecgrep.graph  # noqa: F401
from vecgrep import migrate, server
from vecgrep.store import VectorStore


def _use_vecgrep_home(home: Path) -> None:
    server.VECGREP_HOME = home
    server._WATCH_STATE_FILE = home / "watched.json"
    migrate.VECGREP_HOME = home


@pytest.fixture(autouse=True)
def vecgrep_home(tmp_path_factory):
    """Give each test its own index folder, so none of them touch the real ~/.vecgrep.

    The real path is never put back: a live sync timer can fire after its test has
    ended, and would then write to the developer's own data.
    """
    home = tmp_path_factory.mktemp("vecgrep_home")
    _use_vecgrep_home(home)
    yield home
    server._stop_all_observers()


@pytest.fixture()
def store(tmp_path):
    """A fresh VectorStore backed by a temp directory."""
    s = VectorStore(tmp_path / "test_store")
    yield s


def make_unit_vecs(n: int, dim: int = 384, seed: int = 42) -> np.ndarray:
    """Return n random unit-normalised float32 vectors."""
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


def make_rows(
    n: int,
    file_path: str = "a.py",
    file_hash: str = "filehash",
) -> list[dict]:
    """Return n minimal chunk-row dicts."""
    return [
        {
            "file_path": file_path,
            "start_line": i + 1,
            "end_line": i + 1,
            "content": f"content_{i}",
            "file_hash": file_hash,
            "chunk_hash": f"chunkhash_{i}",
            "mtime": 123456789.0,
            "size": 1024,
        }
        for i in range(n)
    ]
