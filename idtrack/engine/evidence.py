"""What every answer carries beside its genes: its rows of evidence in order, and how many independent origins agree.

**Agreement.** A kind of statement **speaks** where it names a gene (the record its genes, the content and the keys the
genes of the most votes, the place the genes at the identical place, a shared identifier the genes it reaches); it is
**for** the answer where it names a gene of the best answer, **against** where it speaks and names none of them. An
origin (:py:data:`idtrack.results.ORIGINS`: Ensembl's mapping behind the record and the content, the coordinates behind
the place, the attachment of another database's record behind the keys and a shared identifier) is for where one of its
statements is for, against where one of its statements is against; the mapping can be both. The agreement is
``contested`` where an origin is against, ``corroborated`` where two or three are for and none against, ``single``
where one is for.
"""

from __future__ import annotations

from collections.abc import Iterable

from idtrack.results import EVIDENCE_KINDS, ORIGINS

#: The origin behind each kind of statement.
ORIGIN_OF: dict[str, str] = {kind.statement: kind.origin for kind in EVIDENCE_KINDS.values()}


def agreement(
    named: dict[str, Iterable[str]], best: Iterable[str]
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    """Return the agreement of the origins on an answer, and the origins for and against it.

    Args:
        named: Per kind of statement (a key of :py:data:`idtrack.results.STATEMENTS`), the genes it names about the
            genes read the answer rests on.
        best: The genes of the best answer.

    Returns:
        tuple: A key of :py:data:`idtrack.results.AGREEMENTS` (``None`` without an answer, or where no statement for it
        speaks: the answer is the release's own table), the origins for and the origins against, each in the order of
        :py:data:`idtrack.results.ORIGINS`.
    """
    best = set(best)
    supporting: set[str] = set()
    opposing: set[str] = set()
    for statement, genes in named.items():
        genes = set(genes)
        if not genes:
            continue
        origin = ORIGIN_OF[statement]
        (supporting if genes & best else opposing).add(origin)
    origins_for = tuple(o for o in ORIGINS if o in supporting)
    origins_against = tuple(o for o in ORIGINS if o in opposing)
    if not best or not origins_for:
        return None, origins_for, origins_against
    if origins_against:
        return "contested", origins_for, origins_against
    return ("corroborated" if len(origins_for) > 1 else "single"), origins_for, origins_against


__all__ = ["ORIGIN_OF", "agreement"]
