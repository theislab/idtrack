"""The records of other databases: the genes of a target release that hold the records the gene read held.

A record of another database (a naming committee's record, an NCBI gene, a protein or transcript entry, a family's
accession) attached to the gene read at the release read is read at the target release: the genes that hold it there
(:py:meth:`idtrack.TheGraph.holders_of_key`). Where nothing holds it at the target release, it is read at the release
nearest the target at which something does (:py:meth:`idtrack.TheGraph.key_releases`), and Ensembl's gene record is
walked on from its holders there (:py:func:`idtrack.engine.record.walk`). The rows (``record_key``) travel with an
answer as evidence and decide nothing in this version: no definition of a key that could decide is built
(:py:data:`idtrack.engine.defaults.KEYS_ARE_A_KIND`, :py:data:`idtrack.engine.defaults.KEYS_SEPARATE`,
:py:data:`idtrack.engine.defaults.KEYS_IN_AGREEMENT`). One record, one count: the statement's count names the genes the
most records name, for those constants.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from idtrack.engine import record
from idtrack.results import EvidenceRow

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph
    from idtrack.graph.types import Event


@dataclass(frozen=True)
class Keys:
    """What the keys of one gene read say at a target release.

    Attributes:
        rows: The rows of evidence (``record_key``), ordered by gene named.
        votes: Per gene of the target release, the keys that name it.
    """

    rows: tuple[EvidenceRow, ...]
    votes: dict[str, int]

    @property
    def named(self) -> tuple[str, ...]:
        """The genes the most keys name, ascending; empty where no key names one."""
        if not self.votes:
            return ()
        most = max(self.votes.values())
        return tuple(sorted(gene for gene, count in self.votes.items() if count == most))


def _event_row(event: Event, reverse: bool) -> tuple[str, str, int, int, float | None, int | None]:
    group, size = (event.merge, event.merge_size) if reverse else (event.fork, event.fork_size)
    return (event.old, event.new, event.old_release, event.new_release, event.score, group if size > 1 else None)


def keys(
    graph: TheGraph,
    gene: str,
    read_release: int,
    target: int,
    spend: Callable[[int], None] | None = None,
    same_gene: Callable[[str, str], bool] | None = None,
) -> Keys:
    """Read the records of other databases of a gene read at a release at a target release.

    Args:
        graph: The graph.
        gene: The gene read.
        read_release: The release read.
        target: The target release.
        spend: Counts the record's walks against the budget of the conversion.
        same_gene: As for :py:func:`idtrack.engine.record.walk`.

    Returns:
        Keys: The rows and the votes.
    """
    named: dict[str, dict[str, tuple[int, set[tuple]]]] = {}  # gene -> key -> (release held, events)
    for key in graph.keys_of(gene, read_release, own=False):
        text = f"{key.database}:{key.accession}"
        holders = {holder.gene for holder in graph.holders_of_key(key, target)}
        if holders:
            for held in holders:
                named.setdefault(held, {})[text] = (target, set())
            continue
        releases = sorted(graph.key_releases(key), key=lambda r: (abs(r - target), -r))
        if not releases:
            continue
        nearest = releases[0]
        reverse = nearest > target
        for holder in sorted({h.gene for h in graph.holders_of_key(key, nearest)}):
            walked = record.walk(graph, holder, nearest, target, spend, same_gene)
            for reached in walked.genes:
                if reached in walked.across:
                    continue  # no lineage between the mitochondrial genome and a nuclear sequence
                events = {_event_row(event, reverse) for event in walked.walks[reached]}
                named.setdefault(reached, {})[text] = (nearest, events)
    rows = []
    votes: dict[str, int] = {}
    for held in sorted(named):
        by_release: dict[int, tuple[list[str], set[tuple]]] = {}
        for text, (release, events) in sorted(named[held].items()):
            objects, all_events = by_release.setdefault(release, ([], set()))
            objects.append(text)
            all_events.update(events)
        for release, (objects, events) in sorted(by_release.items()):
            rows.append(
                EvidenceRow(
                    kind="record_key",
                    entry_gene=gene,
                    gene=held,
                    objects=tuple(sorted(objects)),
                    events=tuple(sorted(events, key=lambda e: (e[2], e[0], e[1]))),
                    read_release=read_release,
                    held_release=release,
                    votes=True,
                )
            )
        votes[held] = len(named[held])
    return Keys(tuple(rows), votes)


def held_by(graph: TheGraph, gene: str, read_release: int, target: int, genes: set[str]) -> Keys:
    """Read the records of a gene read that given genes hold at the target release: rows of evidence on them only.

    The records the gene read held at the release read (:py:meth:`idtrack.TheGraph.keys_of`) that each given gene holds
    at the target release; a record no given gene holds there gives no row, and no record is walked from another
    release (the rows travel with genes another kind names and decide nothing).

    Args:
        graph: The graph.
        gene: The gene read.
        read_release: The release read.
        target: The target release.
        genes: The genes of the target release the rows may name.

    Returns:
        Keys: The rows and the counts of records per gene.
    """
    read = {f"{key.database}:{key.accession}" for key in graph.keys_of(gene, read_release, own=False)}
    rows = []
    votes: dict[str, int] = {}
    if not read:
        return Keys((), {})
    for held in sorted(genes):
        objects = sorted(read & {f"{key.database}:{key.accession}" for key in graph.keys_of(held, target, own=False)})
        if not objects:
            continue
        rows.append(
            EvidenceRow(
                kind="record_key",
                entry_gene=gene,
                gene=held,
                objects=tuple(objects),
                events=(),
                read_release=read_release,
                held_release=target,
                votes=False,
            )
        )
        votes[held] = len(objects)
    return Keys(tuple(rows), votes)


__all__ = ["Keys", "held_by", "keys"]
