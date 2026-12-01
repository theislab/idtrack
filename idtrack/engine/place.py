"""The statement of place: the gene of a target release at the identical place of a gene read, and how near others lie.

Place asserts that two genes are one only where the places are **identical**: one assembly (or a place carried onto
the other's assembly by Ensembl's mapping of the two), one sequence region and strand, the same first and last base
(:py:meth:`idtrack.TheGraph.genes_at_place`). A nearer class of place (each covering at least half of the other; any
shared base on the strand: :py:data:`idtrack.results.PLACE_CLASSES`) never names a gene: it only selects among genes
another kind of statement named (:py:meth:`idtrack.TheGraph.place_class`). A gene that only overlaps or contains the
place is a **part**: a row of evidence, never the answer by that fact.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from idtrack.results import EvidenceRow

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph


def _places_at(graph: TheGraph, gene: str, release: int) -> list[tuple[int, str, int, int, int]]:
    """The places of a gene version at a release, own and carried: ``(assembly, region, strand, start, end)``."""
    found = [(p.assembly, p.region, p.strand, p.start, p.end) for p in graph.places(gene) if release in p.releases]
    found += [
        (p.assembly, p.region, p.strand, p.start, p.end) for p in graph.carried_places(gene) if release in p.releases
    ]
    return sorted(set(found))


def identical(graph: TheGraph, gene: str, read_release: int, target: int) -> tuple[EvidenceRow, ...]:
    """Return the genes of the target release at the identical place of a gene read, as rows ``same_coordinates``.

    Args:
        graph: The graph.
        gene: The gene read (a version active at ``read_release``).
        read_release: The release read.
        target: The target release.

    Returns:
        tuple[EvidenceRow, ...]: One voting row per gene, ordered by gene; empty where no gene lies there (or the
        places cannot be compared: two assemblies that no mapping joins).
    """
    genes: set[str] = set()
    for assembly, region, strand, start, end in _places_at(graph, gene, read_release):
        genes.update(graph.genes_at_place(assembly, region, strand, start, end, target))
    # identical as the graph compares two genes (:py:meth:`idtrack.TheGraph.place_class`): on one assembly, or one place
    # carried onto the other's assembly; two places each carried onto a third assembly are not compared
    genes = {other for other in genes if graph.place_class(gene, read_release, other, target) == "identical"}
    return tuple(
        EvidenceRow(
            kind="same_coordinates",
            entry_gene=gene,
            gene=named,
            objects=(),
            events=(),
            read_release=read_release,
            held_release=target,
            votes=True,
            place="identical",
        )
        for named in sorted(genes)
    )


def nearest(
    graph: TheGraph, gene: str, read_release: int, target: int, named: Iterable[str]
) -> tuple[EvidenceRow, ...]:
    """Return how near each of some genes of the target release lies to a gene read, as rows ``nearest_place``.

    Args:
        graph: The graph.
        gene: The gene read.
        read_release: The release read.
        target: The target release.
        named: Genes of the target release that another kind of statement named.

    Returns:
        tuple[EvidenceRow, ...]: One row per gene whose place shares a base with the gene read's (``votes`` only where
        identical), ordered by gene; genes apart or not comparable have none.
    """
    rows = []
    for other in sorted(set(named)):
        found = graph.place_class(gene, read_release, other, target)
        if found is None:
            continue
        rows.append(
            EvidenceRow(
                kind="nearest_place",
                entry_gene=gene,
                gene=other,
                objects=(),
                events=(),
                read_release=read_release,
                held_release=target,
                votes=found == "identical",
                place=found,
            )
        )
    return tuple(rows)


#: The class of place of the genes listed as parts: each covering at least half of the other. A gene that shares only
#: a few bases with the gene read (a host gene, a neighbour on the strand) is no candidate.
PART_CLASSES: frozenset[str] = frozenset({"half"})


def parts(
    graph: TheGraph, gene: str, read_release: int, target: int, beside: Iterable[str] = ()
) -> tuple[EvidenceRow, ...]:
    """Return the genes of the target release that only overlap a gene read's place, as rows ``part``.

    Only the genes of :py:data:`PART_CLASSES` (each covering at least half of the other, not identical) are listed.

    Args:
        graph: The graph.
        gene: The gene read.
        read_release: The release read.
        target: The target release.
        beside: Genes already named (left out).

    Returns:
        tuple[EvidenceRow, ...]: One row per gene, never voting (rule F), with its class of place, ordered by gene.
    """
    overlapping: set[str] = set()
    for assembly, region, strand, start, end in _places_at(graph, gene, read_release):
        overlapping.update(graph.genes_overlapping(assembly, region, strand, start, end, target))
    rows = []
    for other in sorted(overlapping - set(beside)):
        found = graph.place_class(gene, read_release, other, target)
        if found not in PART_CLASSES:
            continue
        rows.append(
            EvidenceRow(
                kind="part",
                entry_gene=gene,
                gene=other,
                objects=(),
                events=(),
                read_release=read_release,
                held_release=target,
                votes=False,
                place=found,
            )
        )
    return tuple(rows)


def apart(graph: TheGraph, gene: str, read_release: int, other: str, target: int) -> bool:
    """Tell whether two genes lie apart: their places can be compared and share no base on one strand.

    The places are compared on one assembly, own or carried (:py:meth:`idtrack.TheGraph.place_class` gives no class);
    two genes of which one has no place at its release, or whose places lie on assemblies that no mapping joins, are
    not apart: nothing compares them.

    Args:
        graph: The graph.
        gene: The gene read.
        read_release: The release read.
        other: A gene of the target release.
        target: The target release.

    Returns:
        bool: ``True`` where the places are compared and share no base.
    """
    mine = {place[0] for place in _places_at(graph, gene, read_release)}
    theirs = {place[0] for place in _places_at(graph, other, target)}
    if not mine & theirs:
        return False
    return graph.place_class(gene, read_release, other, target) is None


__all__ = ["PART_CLASSES", "apart", "identical", "nearest", "parts"]
