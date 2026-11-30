"""Read the fields of a conversion result in a test: the release it was read at, and the codes of its notes."""

from __future__ import annotations

from typing import Any

from idtrack.releases import ReleaseRange


def one_release(release: int) -> ReleaseRange:
    """Return a release as the range of one release that a result's ``read_at`` holds."""
    return ReleaseRange(release, release)


def release_read(result: Any) -> int | None:
    """Return the one release a result was read at (``None`` where it was read at none)."""
    return None if result.read_at is None else result.read_at.release


def release_given(result: Any) -> int | None:
    """Return the one release given as ``from_release`` (``None`` where none was given)."""
    return None if result.read_at_given is None else result.read_at_given.release


def release_inferred(result: Any) -> bool:
    """Return whether the release a result was read at was chosen by the rule without a release."""
    return result.read_at_given is None or result.read_at_fallback


def first_note(result: Any) -> str | None:
    """Return the code of a result's first note (``None`` without a note)."""
    return result.notes[0].code if result.notes else None


def note_codes(result: Any) -> tuple[str, ...]:
    """Return the codes of a result's notes, in order."""
    return result.note_codes()


def shared_identifier_links(result, candidate) -> tuple[int, int]:
    """Return the links through a shared identifier on a candidate's explained path, and their gap.

    The first number counts the links (each has two steps of kind ``shared_identifier``: one leaves a gene through an
    identifier, one enters another gene); the second sums, over the links, the releases between the two sides.

    Args:
        result: A conversion made with ``explain=True`` (a result of the API or a conversion of the engine).
        candidate: One of its candidates.

    Returns:
        tuple[int, int]: ``(links, releases between their sides)``; ``(0, 0)`` for a path of Ensembl's history alone.
    """
    steps = [result.path.steps[index] for index in candidate.path]
    out = [step for step in steps if step.kind == "shared_identifier" and step.reason == "shared_identifier_out"]
    into = [step for step in steps if step.kind == "shared_identifier" and step.reason == "shared_identifier_in"]
    assert len(out) == len(into) == sum(step.kind == "shared_identifier" for step in steps) // 2
    return len(out), sum(abs(b.release - a.release) for a, b in zip(out, into, strict=True))


def ranking_criterion(api, identifier: str, **arguments) -> str | None:
    """Return the criterion by which the engine's ranking put the best answer before the runner-up.

    It is a word of the engine's ranking (:py:mod:`idtrack.engine.ranking`), which a result does not carry.

    Args:
        api: The API over a graph.
        identifier: The identifier, read by the engine as the API reads it.
        arguments: The arguments of the conversion (``from_release``, ``to_release``, ``to_database``).

    Returns:
        str | None: The criterion; ``None`` without a runner-up.
    """
    return api.engine.convert(identifier, **arguments).decided_by
