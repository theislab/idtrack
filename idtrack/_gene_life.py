"""One gene id's life over the releases of a graph, read from the graph's stored look-ups (:py:meth:`idtrack.API.gene_page`).

Everything comes from what the graph stores per node: the versions of a stable id (:py:meth:`idtrack.TheGraph.versions_of`),
each version's history edges and its events with their fork and merge groups (:py:meth:`idtrack.TheGraph.gene_events`),
its places and the releases at which it lies outside the reference sequence, and the names attached to it
(:py:meth:`idtrack.TheGraph.names_of`). The cost is that of the id's own versions, their edges and their names: no table
over the graph is made.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from idtrack import _arguments, ids, reading
from idtrack.engine.explain import history_counts
from idtrack.errors import IntegrityError, InvalidArgumentError, UnknownIdentifierError, UnknownVersionError
from idtrack.graph import genes
from idtrack.graph.types import ReleaseSet
from idtrack.results import GeneLife, GenePlace, GeneVersion, NameMatch, PathStep

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph
    from idtrack.graph.types import Event


def read_gene_id(graph: TheGraph, gene: str) -> tuple[str, tuple[str, ...], str | None]:
    """Return the stable id a gene id names, every version of it the graph holds, and the version given, or refuse it.

    The version given is the node of the version written after the id (``None`` for an id without version); an id is
    read with or without it as :py:meth:`idtrack.API.gene_page` and :py:meth:`idtrack.API.names_of` read it.

    Raises:
        ArgumentTypeError: If *gene* is not a string.
        InvalidArgumentError: If *gene* is one of the graph's internal names (``<id>.Void``, ``<id>.Retired``).
        UnknownIdentifierError: If *gene* is no gene id of the graph, with or without its version.
        UnknownVersionError: If *gene* has a version the graph does not hold.
    """
    text = _arguments.string(gene, "gene")
    head, delimiter, tail = text.rpartition(ids.ID_VERSION_DELIMITER)
    internal = reading.internal_name(text)
    if internal is None and delimiter and tail.casefold() in (ids.VOID.casefold(), ids.RETIRED.casefold()):
        what = "birth" if tail.casefold() == ids.VOID.casefold() else "retirement"
        internal = f"`{tail}` is the graph's mark of a gene id's {what}, not a version"
    if internal is not None:
        raise InvalidArgumentError(f"`gene`={text!r} is refused: {internal}.", argument="gene", value=text)
    stable_id, version = text, None
    if delimiter and tail.isdigit():  # a version is the digits after the last delimiter
        stable_id, version = head, tail
    versions = tuple(name for name in graph.versions_of(stable_id) if graph.node_type(name) == ids.GENE)
    if not versions:
        raise UnknownIdentifierError(
            f"{text!r} is not an Ensembl gene id of this graph (with or without its version); a name is turned into its "
            "genes first (`genes_named`, or a conversion).",
            argument="gene",
            value=text,
        )
    given = next((name for name in versions if ids.split(name)[1] == version), None)
    if version is not None and given is None:
        raise UnknownVersionError(text, versions)
    return ids.split(versions[0])[0], versions, given


def _version(graph: TheGraph, name: str) -> GeneVersion:
    """Return one version: its releases, the releases outside the reference sequence, its places."""
    last = graph.snapshot_release
    outside = graph.non_reference_releases(name)
    return GeneVersion(
        gene=name,
        active=tuple(
            (int(first), last if end == float("inf") else int(end)) for first, end in graph.active_ranges(name)
        ),
        non_reference=outside.ranges(),
        places=tuple(
            GenePlace(
                assembly=int(place.assembly),
                region=str(place.region),
                start=int(place.start),
                end=int(place.end),
                strand=int(place.strand),
                releases=place.releases.ranges(),
                reference=not place.releases.mask & outside.mask,
            )
            for place in graph.places(name)
        ),
    )


def _step(graph: TheGraph, event: Event, facts: dict[str, genes.GeneFacts]) -> PathStep:
    """Return a stored event of Ensembl's gene history as a step from its earlier version to its later one.

    Its splits, merges and reason are those of every history step IDTrack shows, read from the event's stored fork
    and merge groups (:py:func:`idtrack.engine.explain.history_counts`); a scored re-mapping of a version to itself is
    a ``self_loop``.
    """
    loop = event.old == event.new
    splits, merges, reason = history_counts(
        graph, "self_loop" if loop else "history", event.old, event.new, event.old_release, event.new_release
    )
    key = next(
        (
            edge.key
            for edge in graph.history_edges(event.old)
            if edge.node == event.new
            and edge.old_release == event.old_release
            and edge.new_release == event.new_release
        ),
        None,
    )
    if key is None:  # pragma: no cover - an event is a history edge of the graph
        raise IntegrityError(f"No history edge {event.old} -> {event.new} at {event.old_release} in the graph.")
    places = None
    if not loop:
        for name in (event.old, event.new):
            if name not in facts:
                facts[name] = genes.facts_of_nodes(graph, [name])
        places = genes.relation(facts[event.old], facts[event.new])
    serving = graph.serving_assembly
    new_assembly, old_assembly = serving.get(event.new_release), serving.get(event.old_release)
    return PathStep(
        kind="self_loop" if loop else "history",
        source=event.old,
        target=event.new,
        key=int(key),
        old_release=event.old_release,
        new_release=event.new_release,
        weight=event.score,
        splits=splits,
        merges=merges,
        assembly=None if new_assembly is None else int(new_assembly),
        old_assembly=None if old_assembly is None else int(old_assembly),
        reason=reason,
        places=places,
    )


def _in_order(steps: list[PathStep]) -> tuple[PathStep, ...]:
    """Return steps in the order of releases (then by their ends and key), each once."""
    return tuple(sorted(set(steps), key=lambda s: (s.old_release, s.new_release, s.source or "", s.target, s.key or 0)))


def _retired(graph: TheGraph, active: tuple[tuple[int, int], ...]) -> int | None:
    """Return the first release of the graph after the id's last listing, or ``None`` when the last release lists it."""
    releases = graph.releases
    position = releases.index(active[-1][1]) + 1
    return None if position == len(releases) else int(releases[position])


def gene_life(graph: TheGraph, gene: str) -> GeneLife:
    """Return a gene id's life over the releases of a graph (:py:meth:`idtrack.API.gene_page`).

    Args:
        graph: The graph.
        gene: An Ensembl gene id, with or without its version.

    Returns:
        GeneLife: The life of the gene id as a whole.

    Raises:
        ArgumentTypeError: If *gene* is not a string.
        InvalidArgumentError: If *gene* is one of the graph's internal names (``<id>.Void``, ``<id>.Retired``).
        UnknownIdentifierError: If *gene* is no gene id of the graph.
        UnknownVersionError: If *gene* has a version the graph does not hold.
    """
    stable_id, names, _ = read_gene_id(graph, gene)
    versions = tuple(_version(graph, name) for name in names)
    found_names: list[NameMatch] = []
    within: list[PathStep] = []
    before: list[PathStep] = []
    after: list[PathStep] = []
    facts: dict[str, genes.GeneFacts] = {}
    for name in names:
        found_names.extend(graph.names_of(name))
        for event in graph.gene_events(name):
            same = ids.split(event.new)[0] == stable_id
            (within if same else after).append(_step(graph, event, facts))
        for event in graph.gene_events(name, reverse=True):
            if ids.split(event.old)[0] != stable_id:
                before.append(_step(graph, event, facts))
    mask = 0
    for name in names:
        mask |= graph.active_releases(name).mask
    active = ReleaseSet.from_mask(mask).ranges()
    return GeneLife(
        gene=stable_id,
        organism=str(graph.organism),
        active=active,
        retired=_retired(graph, active),
        versions=versions,
        names=tuple(sorted(found_names, key=lambda m: (m.database, m.synonym, m.releases[0], m.name, m.gene))),
        within=_in_order(within),
        before=_in_order(before),
        after=_in_order(after),
    )
