"""Unit tests for .gitignore matching."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from vecgrep.gitignore import is_ignored


class TestIsIgnored:
    def test_no_patterns_ignores_nothing(self):
        assert not is_ignored("src/a.py", [])

    def test_comments_and_blank_lines_ignore_nothing(self):
        assert not is_ignored("src/a.py", ["# src/", "", "   "])

    def test_trailing_slash_matches_directory_and_its_contents(self):
        assert is_ignored("out", ["out/"], is_dir=True)
        assert is_ignored("packages/app/out", ["out/"], is_dir=True)
        assert is_ignored("out/deep/bundle.py", ["out/"])

    def test_trailing_slash_does_not_match_a_file(self):
        assert not is_ignored("out", ["out/"])

    def test_leading_slash_matches_only_at_the_root(self):
        assert is_ignored("logs/gen.py", ["/logs"])
        assert not is_ignored("src/logs/gen.py", ["/logs"])

    def test_last_matching_pattern_decides(self):
        assert not is_ignored("keep.txt", ["*.txt", "!keep.txt"])
        assert is_ignored("keep.txt", ["!keep.txt", "*.txt"])

    def test_negation_cannot_reach_into_an_ignored_directory(self):
        assert is_ignored("out/keep.py", ["out/", "!out/keep.py"])

    def test_allowlist_keeps_only_the_listed_files(self):
        patterns = ["*", "!*/", "!*.py"]
        assert not is_ignored("src/deep", patterns, is_dir=True)
        assert not is_ignored("src/deep/a.py", patterns)
        assert is_ignored("src/deep/a.txt", patterns)

    def test_double_star_ignores_contents_but_not_the_directory(self):
        patterns = ["lib/**", "!lib/keep.py"]
        assert not is_ignored("lib", patterns, is_dir=True)
        assert is_ignored("lib/deep/a.py", patterns)
        assert not is_ignored("lib/keep.py", patterns)

    @pytest.mark.parametrize("invalid", ["!", "/", "foo\\", "[z-a]", "[abc", "[[:alpha:]]"])
    def test_invalid_pattern_is_skipped_and_the_rest_still_apply(self, invalid):
        assert is_ignored("out/a.py", [invalid, "out/"])
        assert not is_ignored("src/a.py", [invalid, "out/"])


GIT_COMPARISON_PATHS = [
    "a.py", "b.py", "!a.py", "x y", "keep.txt", "logs/a.py", "src/a.py", "src/b.txt",
    "src/lib/a.py", "src/lib/deep/a.py", "src/logs/a.txt", "out/a.py", "docs/guide/a.md",
]  # fmt: skip


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
@pytest.mark.parametrize(
    "patterns",
    [
        ["out/", "/logs"],
        ["*.txt", "!keep.txt"],
        ["*", "!*/", "!*.py"],
        ["/*", "!/src", "/src/*", "!/src/lib"],
        ["*.py", "!/src"],
        ["src/**/a.py"],
        ["**/lib"],
        ["src/lib/**", "!src/lib/a.py"],
        ["docs/*.md", "docs/*/a.md"],
        ["[!a].py"],
        ["[]a-c].p?"],
        ["\\!a.py", "x\\ y", "logs/ "],
    ],
)
def test_agrees_with_git(tmp_path, patterns):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("\n".join(patterns) + "\n")
    for name in GIT_COMPARISON_PATHS:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x")

    result = subprocess.run(
        ["git", "-C", str(tmp_path), "-c", "core.excludesFile=", "check-ignore", "--stdin", "-z"],
        input="\0".join(GIT_COMPARISON_PATHS) + "\0",
        capture_output=True,
        text=True,
    )
    assert result.stderr == ""

    ignored_by_git = {name for name in result.stdout.split("\0") if name}
    assert {name for name in GIT_COMPARISON_PATHS if is_ignored(name, patterns)} == ignored_by_git
