"""Match paths against .gitignore patterns the way Git does."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

_log = logging.getLogger(__name__)


class _Rule(NamedTuple):
    regex: re.Pattern[str]
    is_negated: bool
    is_dir_only: bool


def is_ignored(rel_path: str, patterns: list[str], *, is_dir: bool = False) -> bool:
    """Return True if Git would ignore a path, given relative to the .gitignore file.

    Pass is_dir=True for directories, so patterns such as "out/" match them.
    """
    rules = _compile_rules(tuple(patterns))
    if not rules:
        return False
    parts = Path(rel_path).parts
    # From the top down: once a directory is ignored, nothing inside can be brought back.
    for depth in range(1, len(parts) + 1):
        is_dir_here = is_dir or depth < len(parts)
        if _is_matched("/".join(parts[:depth]), rules, is_dir_here):
            return True
    return False


def _is_matched(path: str, rules: tuple[_Rule, ...], is_dir: bool) -> bool:
    # The last pattern that matches decides.
    for rule in reversed(rules):
        if (is_dir or not rule.is_dir_only) and rule.regex.fullmatch(path):
            return not rule.is_negated
    return False


@lru_cache(maxsize=32)
def _compile_rules(patterns: tuple[str, ...]) -> tuple[_Rule, ...]:
    rules: list[_Rule] = []
    for pattern in patterns:
        try:
            rule = _parse_rule(pattern)
        except (ValueError, re.error) as exc:
            # Git skips invalid patterns too
            _log.warning("Skipping .gitignore pattern %r: %s", pattern, exc)
            continue
        if rule is not None:
            rules.append(rule)
    return tuple(rules)


def _parse_rule(line: str) -> _Rule | None:
    """Parse one line. Returns None for a blank line or a comment."""
    body = line
    while body.endswith(" ") and not body.endswith("\\ "):
        body = body[:-1]
    if not body or body.startswith("#"):
        return None

    is_negated = body.startswith("!")
    if is_negated:
        body = body[1:]
    is_dir_only = body.endswith("/")
    if is_dir_only:
        body = body[:-1]
    if not body:
        raise ValueError("pattern is empty")

    # A slash at the start or in the middle ties the pattern to the root
    is_anchored = "/" in body
    regex = _translate_path(body.removeprefix("/"))
    if not is_anchored:
        regex = f"(?:.*/)?{regex}"
    return _Rule(re.compile(regex, re.DOTALL), is_negated, is_dir_only)


def _translate_path(body: str) -> str:
    *parents, last = body.split("/")
    # "**" stands for any number of directories, or for everything inside at the end
    regex = "".join(
        "(?:[^/]+/)*" if part == "**" else f"{_translate_name(part)}/" for part in parents
    )
    return regex + (".+" if last == "**" and parents else _translate_name(last))


def _translate_name(name: str) -> str:
    """Translate the part of a pattern between two slashes."""
    regex: list[str] = []
    i = 0
    while i < len(name):
        char = name[i]
        i += 1
        if char == "*":
            regex.append("[^/]*")
            i += len(name[i:]) - len(name[i:].lstrip("*"))
        elif char == "?":
            regex.append("[^/]")
        elif char == "\\":
            if i == len(name):
                raise ValueError("backslash at the end")
            regex.append(re.escape(name[i]))
            i += 1
        elif char == "[":
            char_class, i = _translate_class(name, i)
            regex.append(char_class)
        else:
            regex.append(re.escape(char))
    return "".join(regex)


def _translate_class(name: str, start: int) -> tuple[str, int]:
    """Translate a class such as [a-z] that opens before start. Also returns where it ends."""
    i = start
    is_negated = name[i : i + 1] in ("!", "^")
    if is_negated:
        i += 1
    first = i
    members: list[str] = []
    while i < len(name) and (name[i] != "]" or i == first):
        if name.startswith("[:", i):
            raise ValueError("named character classes are not supported")
        if name[i] == "\\":
            i += 1
        if i < len(name):
            is_range = name[i] == "-" and name[i - 1] != "\\"
            members.append("-" if is_range else re.escape(name[i]))
        i += 1
    if i >= len(name):
        raise ValueError("[ is never closed")
    return f"(?!/)[{'^' if is_negated else ''}{''.join(members)}]", i + 1
