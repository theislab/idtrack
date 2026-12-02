"""The statement of content: the genes of a target release that hold the transcripts a gene had at the release read.

A gene is a bundle of transcripts, each with a stable id of its own that Ensembl keeps while it keeps the transcript's
model. For a gene version read at one release and a target release, later or earlier, every transcript the gene holds
at the release read (:py:meth:`idtrack.TheGraph.parts_of`) is **carried** to the target release by its own record and
the gene that holds it **there** is read (:py:meth:`idtrack.TheGraph.holders_of_part`), never the first gene met on the
way: a transcript that sat under a host for some releases and then under a gene of its own arrives at that gene.

**Carried.** A transcript is carried by its own stable id where that id is listed at the target release
(:py:meth:`idtrack.TheGraph.versions_at`); else by its own recorded events (:py:meth:`idtrack.TheGraph.part_events`,
the events whose stable id changes: towards a later target those that leave it, towards an earlier one those that enter
it, read from their new side), followed until they reach ids listed at the target release. A transcript that neither
carries is stood for by its translation, carried the same way: a translation is never counted beside its transcript.

**One transcript, one vote.** A transcript votes for the gene that holds, at the target release, the one id its record
leads to. Where its record leads to several ids listed there (a fork in a part's record, or events at several releases
that end apart), or the one id is held by several genes, every gene reached is a candidate and the transcript votes for
none. A holder that lies on the mitochondrial genome where the gene read lies on a nuclear sequence, or the reverse
(:py:func:`idtrack.graph.genes.joins_mitochondrial_and_nuclear`: Ensembl gave the id of one to the other), is a
candidate and gets no vote, as the record's step between them counts for nothing; so is a holder of another stable id
that lies apart from the gene read where :py:data:`idtrack.engine.defaults.CONTENT_HOLDER_APART_VOTES` says so (the gene
read's own id, which the record names where it is listed, holds its transcripts wherever it lies). The statement names
the gene or genes with the most votes; the counts are shown ("7 of 8": the votes, of the transcripts the gene read
had). No threshold and no weight.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from idtrack import ids
from idtrack.engine import defaults, place, record
from idtrack.errors import UnknownReleaseError
from idtrack.graph import genes
from idtrack.results import EvidenceRow

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph
    from idtrack.graph.types import Event

#: The kinds of a row of content, per (form, kept): carried by its own id, or by its own recorded events.
_KINDS = {
    ("transcript", True): "kept_transcript",
    ("transcript", False): "transcript_record",
    ("translation", True): "kept_translation",
    ("translation", False): "translation_record",
}


@dataclass(frozen=True)
class Content:
    """What the content of one gene read says at a target release.

    Attributes:
        gene: The gene read (``<id>.<version>``).
        read_release: The release at which it was read.
        target: The target release.
        transcripts: The number of transcripts the gene read holds at the release read.
        rows: The rows of evidence, ordered by gene named, kind, then the voting rows first.
        votes: Per gene of the target release, the transcripts that vote for it.
    """

    gene: str
    read_release: int
    target: int
    transcripts: int
    rows: tuple[EvidenceRow, ...]
    votes: dict[str, int]

    @property
    def named(self) -> tuple[str, ...]:
        """The genes with the most votes, ascending; empty where no transcript votes."""
        if not self.votes:
            return ()
        most = max(self.votes.values())
        return tuple(sorted(gene for gene, count in self.votes.items() if count == most))


@dataclass(frozen=True)
class _Branch:
    """One id listed at the target release that a part's record leads to, with the events on the way."""

    stable_id: str
    events: tuple[Event, ...]


class _Carrier:
    """Carries the parts of one conversion's genes to a target release, each id's record read once."""

    def __init__(self, graph: TheGraph, target: int, spend: Callable[[int], None] | None) -> None:
        self.graph = graph
        self.target = target
        self.spend = spend
        self._memo: dict[tuple[str, int, str], tuple[_Branch, ...]] = {}

    def carry(self, stable_id: str, release: int, form: str) -> tuple[_Branch, ...]:
        """Return the ids listed at the target release that a part's stable id read at a release leads to.

        The events followed are those of the part's own level (Ensembl's transcript or translation events).

        Args:
            stable_id: A transcript or translation stable id, listed at ``release``.
            release: The release from which it is carried.
            form: ``"transcript"`` or ``"translation"``: the level whose events carry it.

        Returns:
            tuple[_Branch, ...]: Each id reached with the events that carried it, ordered by id; ``(stable_id, ())``
            where its own id is listed at the target release; empty where its record reaches nothing there.
        """
        key = (stable_id, release, form)
        found = self._memo.get(key)
        if found is not None:
            return found
        if self.spend is not None:
            self.spend(1)
        graph, target = self.graph, self.target
        self._memo[key] = ()  # a record that returns to an id already on the way adds nothing
        if graph.versions_at(stable_id, target):
            found = (_Branch(stable_id, ()),)
        else:
            reverse = release > target
            branches: dict[tuple[str, tuple[Event, ...]], _Branch] = {}
            for version in graph.versions_of(stable_id):
                for event in graph.part_events(version, reverse=reverse, form=form):
                    if reverse:
                        if not (target < event.new_release <= release):
                            continue
                        following, at = ids.split(event.old)[0], event.old_release
                    else:
                        if not (release <= event.old_release < target):
                            continue
                        following, at = ids.split(event.new)[0], event.new_release
                    for branch in self.carry(following, at, form):
                        events = (event, *branch.events) if not reverse else (*branch.events, event)
                        branches.setdefault((branch.stable_id, events), _Branch(branch.stable_id, events))
            found = tuple(branches[key] for key in sorted(branches, key=lambda k: (k[0], _events_key(k[1]))))
        self._memo[key] = found
        return found


def _events_key(events: tuple[Event, ...]) -> tuple:
    return tuple((event.old_release, event.old, event.new) for event in events)


def _event_row(event: Event, reverse: bool) -> tuple[str, str, int, int, float | None, int | None]:
    """An event as a row of evidence writes it: ids, releases, score, and its group where it names several ids."""
    group, size = (event.merge, event.merge_size) if reverse else (event.fork, event.fork_size)
    return (event.old, event.new, event.old_release, event.new_release, event.score, group if size > 1 else None)


def _first_holder(
    graph: TheGraph,
    branch: _Branch,
    read_release: int,
    target: int,
    form: str,
    spend: Callable[[int], None] | None,
    gene: str,
) -> tuple[str, ...] | None:
    """The genes of the target release that the record walks to from the first gene of another stable id to hold a part.

    The part is the id a branch ends on, held from the release after the read one (or after its last event); the first
    release at which a gene of another stable id than the gene read holds it gives that gene, whose record is walked to
    the target release. ``None`` where no other gene holds it before the target release.
    """
    step = 1 if target >= read_release else -1
    if not branch.events:
        begin = read_release
    else:  # the id the branch ends on is held from the far side of its last event
        begin = branch.events[-1].new_release - step if step > 0 else branch.events[0].old_release - step
    own = ids.split(gene)[0]
    for release in sorted(graph.releases, reverse=step < 0):
        if (release - begin) * step <= 0 or (target - release) * step < 0:
            continue
        found = sorted(
            {
                holder.gene
                for holder in graph.holders_of_part(branch.stable_id, release)
                if (holder.via is None) == (form == "transcript") and ids.split(holder.gene)[0] != own
            }
        )
        if found:
            walked = [record.walk(graph, held, release, target, spend) for held in found]
            reached = {g for w in walked for g in w.genes if g not in w.across}
            return tuple(sorted(reached))
    return None


def _relation(graph: TheGraph, read_release: int, target: int) -> str | None:
    """How the assemblies of two releases relate (``None`` where a graph names no assembly of a release)."""
    try:
        return graph.assembly_relation(read_release, target)
    except UnknownReleaseError:
        return None


def _across(graph: TheGraph, gene: str, read_release: int, held: str, target: int) -> bool:
    """Tell whether a gene read and a holder at the target lie one on the mitochondrial genome, one on a nuclear one."""
    if read_release <= target:
        return genes.joins_mitochondrial_and_nuclear(graph, gene, read_release, held, target)
    return genes.joins_mitochondrial_and_nuclear(graph, held, target, gene, read_release)


def content(
    graph: TheGraph,
    gene: str,
    read_release: int,
    target: int,
    spend: Callable[[int], None] | None = None,
    at_target: bool = True,
) -> Content:
    """Read the content of a gene read at a release at a target release.

    Args:
        graph: The graph.
        gene: A gene version, active at ``read_release``.
        read_release: The release at which it was read.
        target: The target release (later, earlier or the same).
        spend: Counts each id carried against the budget of the conversion; ``None``: no budget.
        at_target: Read the holder of each transcript at the target release (``True``); else the first gene of
            another stable id that holds it after the release read, and Ensembl's gene record walked on from there
            (:py:data:`idtrack.engine.defaults.HOLDER_AT_TARGET`).

    Returns:
        Content: The rows, the votes and the genes named.
    """
    reverse = read_release > target
    carrier = _Carrier(graph, target, spend)
    transcripts = graph.parts_of(gene, read_release, "transcript")
    translations_of: dict[str, list[str]] = {}
    for translation in graph.parts_of(gene, read_release, "translation"):
        for holder in graph.holders_of_part(ids.split(translation)[0], read_release):
            if holder.gene == gene and holder.object == translation and holder.via is not None:
                translations_of.setdefault(holder.via, []).append(translation)

    # per (kind, gene named, votes): the objects and the events
    grouped: dict[tuple[str, str, bool], tuple[set[str], set[tuple]]] = {}
    votes: dict[str, int] = {}
    apart: dict[str, bool] = {}  # per holder: no vote (across the two genomes, or apart where that is in force)
    relation = _relation(graph, read_release, target)
    for transcript in transcripts:
        stable = ids.split(transcript)[0]
        form, carried_as, branches = "transcript", stable, carrier.carry(stable, read_release, "transcript")
        if not branches:
            for translation in sorted(translations_of.get(transcript, ())):
                translation_id = ids.split(translation)[0]
                found = carrier.carry(translation_id, read_release, "translation")
                if found:
                    form, carried_as, branches = "translation", translation_id, found
                    break
        holders: list[tuple[_Branch, str]] = []
        for branch in branches:
            first = None if at_target else _first_holder(graph, branch, read_release, target, form, spend, gene)
            if first is not None:
                holders.extend((branch, reached) for reached in first)
                continue
            for holder in graph.holders_of_part(branch.stable_id, target):
                if (holder.via is None) == (form == "transcript"):
                    holders.append((branch, holder.gene))
        for _, held in holders:
            if held not in apart:
                apart[held] = _across(graph, gene, read_release, held, target) or (
                    not defaults.CONTENT_HOLDER_APART_VOTES
                    and relation in defaults.PLACE_RELATIONS
                    and ids.split(held)[0] != ids.split(gene)[0]  # the gene read's own id counts wherever it lies
                    and place.apart(graph, gene, read_release, held, target)
                )
        across = {held for _, held in holders if apart[held]}
        lineage = [(branch, held) for branch, held in holders if held not in across]
        genes_reached = {held for _, held in lineage}
        voting = len({branch.stable_id for branch, _ in lineage}) == 1 and len(genes_reached) == 1
        for branch, held in holders:
            kind = _KINDS[(form, branch.stable_id == carried_as)]
            objects, events = grouped.setdefault((kind, held, voting and held not in across), (set(), set()))
            objects.add(carried_as)
            events.update(_event_row(event, reverse) for event in branch.events)
        if voting:
            (held,) = genes_reached
            votes[held] = votes.get(held, 0) + 1

    order = list(_KINDS.values())
    rows = tuple(
        EvidenceRow(
            kind=kind,
            entry_gene=gene,
            gene=held,
            objects=tuple(sorted(objects)),
            events=tuple(sorted(events, key=lambda e: (e[2], e[0], e[1]))),
            read_release=read_release,
            held_release=target,
            votes=voting,
        )
        for (kind, held, voting), (objects, events) in sorted(
            grouped.items(), key=lambda item: (item[0][1], order.index(item[0][0]), not item[0][2])
        )
    )
    return Content(gene, read_release, target, len(transcripts), rows, votes)


__all__ = ["Content", "content"]
