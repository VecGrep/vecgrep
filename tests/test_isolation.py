"""The test suite must never use the developer's own ~/.vecgrep folder."""

from __future__ import annotations

import json
from pathlib import Path

from vecgrep import migrate, server


def test_every_index_path_points_at_the_temporary_home(vecgrep_home):
    assert vecgrep_home != Path.home() / ".vecgrep"
    assert server.VECGREP_HOME == vecgrep_home
    assert migrate.VECGREP_HOME == vecgrep_home
    assert server._WATCH_STATE_FILE.parent == vecgrep_home


def test_indexing_and_watching_write_to_the_temporary_home(tmp_path, vecgrep_home):
    (tmp_path / "a.py").write_text("def foo(): pass\n")

    assert "Indexed 1 file(s)" in server.index_codebase(str(tmp_path), watch=True)

    assert (vecgrep_home / server._project_hash(str(tmp_path.resolve()))).is_dir()
    watched = json.loads((vecgrep_home / "watched.json").read_text())
    assert watched == [str(tmp_path.resolve())]
