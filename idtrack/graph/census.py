"""The census of a graph: for the gene ids its snapshot release no longer lists, which kinds of statement can speak.

Counted over every gene stable id of the graph that is not listed at the snapshot release (:py:meth:`idtrack.TheGraph.
versions_at`): from the id's last version at its last release, whether each of four kinds of statement finds a gene at
the snapshot, each by look-ups in the graph's stored tables and nothing else:

- **record**: an event of Ensembl's gene history leaves the last version at its last release for a version of another
  stable id (:py:meth:`idtrack.TheGraph.gene_events`);
- **content**: a transcript the last version holds at its last release is held by some gene at the snapshot
  (:py:meth:`idtrack.TheGraph.holders_of_part`), or an event of the transcript's own history leaves it
  (:py:meth:`idtrack.TheGraph.part_events`);
- **place**: a gene listed at the snapshot lies at the identical place, on the snapshot's assembly or carried onto it by
  Ensembl's mapping of the assemblies (:py:meth:`idtrack.TheGraph.genes_at_place`);
- **keys**: a record of another database that is the last version's own at its last release is some gene's own at the
  snapshot (:py:meth:`idtrack.TheGraph.keys_of`, :py:meth:`idtrack.TheGraph.holders_of_key`).

A pattern is the four answers as ``0`` and ``1`` in that order (``"1010"``: the record and the place speak). The ids
are counted by the relation of the assembly that serves the id's last release to the one that serves the snapshot
(:py:meth:`idtrack.TheGraph.assembly_relation`). The census says where each kind **can** speak, an upper bound: the
rules of a conversion decide whether it does.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from idtrack import ids
from idtrack.results import ASSEMBLY_RELATIONS

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph


def _stable_ids(graph: TheGraph) -> dict[str, list[str]]:
    """Return the gene versions of every gene stable id of the graph (births and retirements left out), by name."""
    store = graph._frozen()
    gene = ids.ENSEMBL_TYPE[ids.BACKBONE_FORM]
    if gene not in store.node_types:
        return {}
    code = store.node_types.index(gene)
    found: dict[str, list[str]] = {}
    for number, name in enumerate(store.names):
        if store.ntype_list[number] == code and ids.is_versioned_name(name):
            stable_id, version = ids.split(name)
            if version not in ids.SENTINEL_VERSIONS:
                found.setdefault(stable_id, []).append(name)
    return {stable_id: sorted(versions) for stable_id, versions in sorted(found.items())}


def pattern(graph: TheGraph, versions: list[str], snapshot: int) -> tuple[str, int] | None:
    """Return the pattern of one gene stable id and its last release, or ``None`` for an id listed at the snapshot.

    Args:
        graph: The graph.
        versions: The gene versions of the stable id.
        snapshot: The snapshot release.

    Returns:
        tuple[str, int] | None: The four characters of record, content, place and keys, and the id's last release.
    """
    lived = {version: graph.active_releases(version) for version in versions}
    last = max((max(releases) for releases in lived.values() if releases), default=None)
    if last is None or last >= snapshot:
        return None
    holders = [version for version, releases in lived.items() if last in releases]
    stable_id = ids.split(holders[0])[0]
    record = any(
        event.old_release == last and ids.split(event.new)[0] != stable_id
        for version in holders
        for event in graph.gene_events(version)
    )
    content = any(
        graph.holders_of_part(ids.split(transcript)[0], snapshot) or graph.part_events(transcript)
        for version in holders
        for transcript in graph.parts_of(version, last)
    )
    assembly = graph.serving_assembly.get(snapshot)
    places = [
        place
        for version in holders
        for place in (*graph.places(version), *graph.carried_places(version))
        if place.assembly == assembly and last in place.releases
    ]
    place = any(graph.genes_at_place(p.assembly, p.region, p.strand, p.start, p.end, snapshot) for p in places)
    keys = any(
        graph.holders_of_key(key, snapshot, own=True)
        for version in holders
        for key in graph.keys_of(version, last, own=True)
    )
    return "".join("1" if spoken else "0" for spoken in (record, content, place, keys)), last


def census(graph: TheGraph) -> dict[str, Any]:
    """Count, for the gene stable ids the snapshot release no longer lists, where each kind of statement can speak.

    Args:
        graph: A frozen graph with its record (the snapshot and the assemblies serving each release).

    Returns:
        dict: ``{"retired": n, "relations": {relation: {"ids": n, "patterns": {pattern: n}}}}`` with every relation of
        :py:data:`idtrack.results.ASSEMBLY_RELATIONS` and, per relation, the patterns that occur, in sorted order:
        what :py:attr:`idtrack.graph.GraphRecord.census` holds.
    """
    snapshot = graph.snapshot_release
    counted: dict[str, Counter] = {relation: Counter() for relation in ASSEMBLY_RELATIONS}
    for versions in _stable_ids(graph).values():
        found = pattern(graph, versions, snapshot)
        if found is not None:
            counted[graph.assembly_relation(found[1], snapshot)][found[0]] += 1
    return {
        "retired": sum(sum(c.values()) for c in counted.values()),
        "relations": {
            relation: {"ids": sum(c.values()), "patterns": dict(sorted(c.items()))} for relation, c in counted.items()
        },
    }


__all__ = ["census", "pattern"]
