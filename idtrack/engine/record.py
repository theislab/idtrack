"""The statement of Ensembl's gene record: the genes of a target release that the gene-level events reach from a gene.

For a gene version read at one release and a target release, later or earlier, the record names the genes of the
target release that Ensembl's gene-level events reach from it, and the gene's own id where it is listed at the target
release. It is the one walk of the engine: the other statements are look-ups.

**The walk.** From a gene version at a release it either stands at the target release (the version is active there
without another event: it is reached) or takes an event of :py:meth:`idtrack.TheGraph.gene_events` that leaves it
inside its active range before the target release (towards an earlier target, an event that enters it, read from its
new side: one code path for both directions). The walk takes every event: what the record names is what Ensembl's
gene-level events alone give. A step between a gene of the mitochondrial genome and a gene of a nuclear sequence
(:py:func:`idtrack.graph.genes.joins_mitochondrial_and_nuclear`: Ensembl gave the id of one to the other) is walked and
marked: a gene the record reaches only through such a step, or a version of the gene read's own id on the other side of
such a step, is named and does not count for the decision (:py:attr:`RecordWalk.across`), and the comparison of forks
leaves such steps out.

**Forks.** A fork is the set of events of one old stable id at one release step that name more than one new id
(:py:attr:`idtrack.graph.Event.fork`); walking to an earlier release, a merge is the fork (:py:attr:`Event.merge`).
Ensembl's score of an event says how much of the old gene the new one keeps: it is compared only between the branches
of one fork, never multiplied along a walk, and a later event (a change of version of one id, a self event, another
fork) never enters a comparison between two genes. A gene of the target release is **preferred** by the record when
it is reached through the highest-scored branch of every fork on its way, among the branches that reach the target
release at all (an event without a score ranks below every scored one; branches of equal score are all kept).

Every walk is bounded by the budget of its conversion: each state reached costs one unit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from idtrack.graph import genes

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph
    from idtrack.graph.types import Event

#: A state of the walk: a gene version and the release at which the walk stands on it.
State = tuple[str, int]


@dataclass(frozen=True)
class RecordWalk:
    """What Ensembl's gene record says of one gene read, at a target release.

    Attributes:
        gene: The gene read (``<id>.<version>``).
        read_release: The release at which it was read.
        target: The target release.
        genes: Every gene version of the target release the record names, ascending: those the walk reaches, and the
            versions of the gene read's own stable id listed at the target release.
        listed: The versions of the gene read's own stable id that are listed at the target release.
        preferred: The genes of :py:attr:`genes` that are reached through the highest-scored branch of every fork on
            their way, without a step between the mitochondrial genome and a nuclear sequence (the own versions listed
            on the gene read's side are preferred: no event is compared to reach them).
        walks: Per gene of :py:attr:`genes`, one walk to it: the fewest events, then the least sequence of the new
            release and new id of its events, in the order the walk takes them; empty for a version listed without an
            event. A walk without a step between the mitochondrial genome and a nuclear sequence is taken where there
            is one.
        across: The genes of :py:attr:`genes` that the record names only across the mitochondrial genome and a nuclear
            sequence: reached only through such a step, or a version of the gene read's own id on the other side of
            one (where a stable id was reused, ``same_gene`` of :py:func:`walk` tells the sides apart).
    """

    gene: str
    read_release: int
    target: int
    genes: tuple[str, ...]
    listed: tuple[str, ...]
    preferred: frozenset[str]
    walks: dict[str, tuple[Event, ...]]
    across: frozenset[str] = frozenset()


def _range_at(graph: TheGraph, version: str, release: int) -> tuple[float, float] | None:
    """Return the active range of a gene version that holds a release, ``None`` where it is not active then."""
    for first, last in graph.active_ranges(version):
        if first <= release <= last:
            return first, last
    return None


def _score(event: Event) -> float:
    """Return an event's score for a comparison inside its fork: an event without a score below every scored one."""
    return -1.0 if event.score is None else float(event.score)


def walk(
    graph: TheGraph,
    gene: str,
    read_release: int,
    target: int,
    spend: Callable[[int], None] | None = None,
    same_gene: Callable[[str, str], bool] | None = None,
) -> RecordWalk:
    """Walk Ensembl's gene record from a gene read at a release to a target release.

    Args:
        graph: The graph.
        gene: A gene version, active at ``read_release``.
        read_release: The release at which it was read.
        target: The target release (later, earlier or the same).
        spend: Counts each state reached against the budget of the conversion (it raises when the budget is spent);
            ``None``: no budget.
        same_gene: Tells whether two versions of one stable id are one gene (``False`` for the two sides of an id
            Ensembl reused across the mitochondrial genome and a nuclear sequence); ``None``: always one gene.

    Returns:
        RecordWalk: The genes the record names, the preferred ones, and a walk to each.
    """
    reverse = read_release > target
    edges: dict[State, list[tuple[Event, State]]] = {}
    crossing: set[tuple[Event, State]] = set()
    arrivals: dict[State, str] = {}
    pending: list[State] = [(gene, read_release)]
    seen: set[State] = set()
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        if spend is not None:
            spend(1)
        version, release = state
        window = _range_at(graph, version, release)
        if window is None:
            continue
        first, last = window
        if (not reverse and target <= last) or (reverse and target >= first):
            arrivals[state] = version
        found: list[tuple[Event, State]] = []
        for event in graph.gene_events(version, reverse=reverse):
            if not reverse:
                if event.new == version or not (release <= event.old_release <= last and event.old_release < target):
                    continue
                entered: State = (event.new, event.new_release)
            else:
                if event.old == version or not (first <= event.new_release <= release and event.new_release > target):
                    continue
                entered = (event.old, event.old_release)
            if genes.joins_mitochondrial_and_nuclear(graph, event.old, event.old_release, event.new, event.new_release):
                crossing.add((event, entered))  # walked, and no lineage for the decision
            found.append((event, entered))
            pending.append(entered)
        if found:
            edges[state] = found

    start: State = (gene, read_release)
    lineage = edges
    if crossing:
        lineage = {state: [step for step in found if step not in crossing] for state, found in edges.items()}
    live = _live_states(lineage, set(arrivals))
    kept = _kept_by_forks(lineage, live, reverse)
    preferred = _reached(lineage, kept, start, arrivals)

    stable_id = graph.base_id(gene)
    listed = graph.versions_at(stable_id, target)
    own_side = {version for version in listed if same_gene is None or version == gene or same_gene(gene, version)}
    walks = _shortest_walks(edges, start, arrivals)
    clean = walks if lineage is edges else _shortest_walks(lineage, start, arrivals)
    walks = {**walks, **clean}
    across = {named for named in (*walks, *listed) if named not in clean and named not in own_side}
    for version in listed:
        walks.setdefault(version, ())
    return RecordWalk(
        gene=gene,
        read_release=read_release,
        target=target,
        genes=tuple(sorted(set(walks))),
        listed=tuple(listed),
        preferred=frozenset(preferred) | frozenset(own_side),
        walks=walks,
        across=frozenset(across),
    )


def _live_states(edges: dict[State, list[tuple[Event, State]]], arrived: set[State]) -> set[State]:
    """Return the states from which the walk reaches the target release."""
    entering: dict[State, list[State]] = {}
    for state, found in edges.items():
        for _, entered in found:
            entering.setdefault(entered, []).append(state)
    live = set(arrived)
    pending = list(arrived)
    while pending:
        state = pending.pop()
        for earlier in entering.get(state, ()):
            if earlier not in live:
                live.add(earlier)
                pending.append(earlier)
    return live


def _kept_by_forks(
    edges: dict[State, list[tuple[Event, State]]], live: set[State], reverse: bool
) -> set[tuple[Event, State]]:
    """Return the steps that lead to the target release and are a highest-scored branch of their fork (if any).

    A step is an event and the state it enters. Steps whose event belongs to no fork are kept; of the steps of one fork
    that lead to the target release, those of the highest score are kept.
    """
    best: dict[int, float] = {}
    for found in edges.values():
        for event, entered in found:
            group, size = (event.merge, event.merge_size) if reverse else (event.fork, event.fork_size)
            if size > 1 and entered in live:
                best[group] = max(best.get(group, -2.0), _score(event))
    kept: set[tuple[Event, State]] = set()
    for found in edges.values():
        for event, entered in found:
            if entered not in live:
                continue
            group, size = (event.merge, event.merge_size) if reverse else (event.fork, event.fork_size)
            if size <= 1 or _score(event) == best[group]:
                kept.add((event, entered))
    return kept


def _reached(
    edges: dict[State, list[tuple[Event, State]]],
    kept: set[tuple[Event, State]],
    start: State,
    arrivals: dict[State, str],
) -> set[str]:
    """Return the genes of the target release reached from the start through kept steps only."""
    reached: set[str] = set()
    pending, seen = [start], {start}
    while pending:
        state = pending.pop()
        if state in arrivals:
            reached.add(arrivals[state])
        for step in edges.get(state, ()):
            if step in kept and step[1] not in seen:
                seen.add(step[1])
                pending.append(step[1])
    return reached


def _shortest_walks(
    edges: dict[State, list[tuple[Event, State]]], start: State, arrivals: dict[State, str]
) -> dict[str, tuple[Event, ...]]:
    """Return, per gene reached, the walk of fewest events, then of the least sequence of ``(new release, new id)``."""
    best: dict[State, tuple[Event, ...]] = {start: ()}
    frontier = [start]
    while frontier:
        following: dict[State, tuple[Event, ...]] = {}
        for state in frontier:
            for event, entered in edges.get(state, ()):
                if entered in best:
                    continue
                candidate = (*best[state], event)
                held = following.get(entered)
                if held is None or _walk_key(candidate) < _walk_key(held):
                    following[entered] = candidate
        best.update(following)
        frontier = sorted(following)
    walks: dict[str, tuple[Event, ...]] = {}
    for state, version in arrivals.items():
        found = best.get(state)
        if found is None:
            continue  # not reached from the start by these steps
        held = walks.get(version)
        if held is None or (len(found), _walk_key(found)) < (len(held), _walk_key(held)):
            walks[version] = found
    return walks


def _walk_key(events: tuple[Event, ...]) -> tuple[tuple[int, str], ...]:
    """The order of two walks of equal length: the sequence of ``(new release, new id)`` of their events."""
    return tuple((event.new_release, event.new) for event in events)


__all__ = ["RecordWalk", "walk"]
