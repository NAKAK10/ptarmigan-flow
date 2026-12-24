"""Find where a still-growing text may be part-way through a regex match."""

from __future__ import annotations

import re
import re._constants as sre
import re._parser as sre_parser
from collections.abc import Callable, Iterable
from functools import lru_cache

_CATEGORY_TESTS: dict[object, Callable[[str], bool]] = {
    sre.CATEGORY_SPACE: str.isspace,
    sre.CATEGORY_NOT_SPACE: lambda char: not char.isspace(),
    sre.CATEGORY_DIGIT: str.isdecimal,
    sre.CATEGORY_NOT_DIGIT: lambda char: not char.isdecimal(),
    sre.CATEGORY_WORD: lambda char: char.isalnum() or char == "_",
    sre.CATEGORY_NOT_WORD: lambda char: not (char.isalnum() or char == "_"),
}


class _Unsupported(Exception):
    """The pattern uses syntax whose partial matches are not modelled here."""


def partial_match_start(pattern: str, text: str) -> int:
    """Return the earliest tail of ``text`` that could still become a match.

    ``len(text)`` means that no text appended later can start a match before the
    end. A match that already reaches the end counts, because it may still grow.
    Only the last ``len(pattern)`` characters are considered, so an open-ended
    pattern such as ``A.*B`` cannot hold back a whole utterance. Syntax outside
    the modelled subset (anchors, lookaround, backreferences, inline flags)
    holds back that entire window.
    """
    window = max(0, len(text) - len(pattern))
    nodes = _parse(pattern)
    if nodes is None:
        return window
    try:
        for start in range(window, len(text)):
            if len(text) in _advance(nodes, text, {start}):
                return start
    except _Unsupported:
        return window
    return len(text)


@lru_cache(maxsize=512)
def _parse(pattern: str) -> tuple[tuple[object, object], ...] | None:
    parsed = sre_parser.parse(pattern)
    if parsed.state.flags & ~re.UNICODE:
        return None
    return tuple(parsed)


def _advance(nodes: Iterable[tuple[object, object]], text: str, positions: set[int]) -> set[int]:
    """Return every position reachable after ``nodes``.

    Running out of text mid-pattern is what makes a match partial, so the end
    of the text stays reachable once any branch gets there.
    """
    end = len(text)
    at_end = end in positions
    for op, arg in nodes:
        positions = _step(op, arg, text, positions)
        at_end = at_end or end in positions
        if not positions:
            break
    return positions | {end} if at_end else positions


def _step(op: object, arg: object, text: str, positions: set[int]) -> set[int]:
    if op in (sre.LITERAL, sre.NOT_LITERAL, sre.ANY, sre.IN):
        return {
            index + 1 for index in positions if index < len(text) and _accepts(op, arg, text[index])
        }
    if op is sre.SUBPATTERN:
        _group, add_flags, del_flags, nodes = arg
        if add_flags or del_flags:
            raise _Unsupported
        return _advance(nodes, text, positions)
    if op is sre.BRANCH:
        return set().union(*(_advance(nodes, text, positions) for nodes in arg[1]))
    if op in (sre.MAX_REPEAT, sre.MIN_REPEAT):
        minimum, maximum, nodes = arg
        return _repeat(minimum, maximum, nodes, text, positions)
    raise _Unsupported


def _repeat(
    minimum: int, maximum: int, nodes: Iterable[tuple[object, object]], text: str, start: set[int]
) -> set[int]:
    reached = set(start) if minimum == 0 else set()
    current = start
    seen: set[int] = set()
    count = 0
    while current and count < maximum:
        current = _advance(nodes, text, current)
        count += 1
        if len(text) in current:
            reached.add(len(text))
        if count >= minimum:
            reached |= current
            current = current - seen
            seen |= current
        elif count > len(text):
            # Only empty or exhausted iterations remain; they cannot move on.
            reached |= current
            break
    return reached


def _accepts(op: object, arg: object, char: str) -> bool:
    if op is sre.LITERAL:
        return ord(char) == arg
    if op is sre.NOT_LITERAL:
        return ord(char) != arg
    if op is sre.ANY:
        return char != "\n"
    negate = False
    matched = False
    for kind, value in arg:
        if kind is sre.NEGATE:
            negate = True
        elif kind is sre.LITERAL:
            matched = matched or ord(char) == value
        elif kind is sre.RANGE:
            matched = matched or value[0] <= ord(char) <= value[1]
        elif kind is sre.CATEGORY and value in _CATEGORY_TESTS:
            matched = matched or _CATEGORY_TESTS[value](char)
        else:
            raise _Unsupported
    return matched != negate
