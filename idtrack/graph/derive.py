"""Tables of the graph's evidence made from the rest of its content: event groups, holders of a part, gene facts.

Three tables of a graph file are functions of what the graph holds besides them: the fork and merge groups of the
gene-level events (of the history edges), the holders of a part (of the membership edges of the transcripts and
translations), and the facts of every gene (of its places, its marks outside the reference sequence and its history).
A graph made in memory (:py:meth:`idtrack.TheGraph.freeze`) makes them here when it is first asked; for a graph that is
built or loaded they are part of its content. This module states each rule a second time, apart from the code that
writes the tables at build, so that the two can be compared.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from idtrack import ids
from idtrack.errors import IntegrityError
from idtrack.graph import genes as genes_rule
from idtrack.graph.store import _EventGroups, _GeneFacts, _masks_to_words, _PartHolders, _words_to_masks
from idtrack.graph.types import _KIND_HISTORY, served_mask

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph


def stable_ranks(names: list[str], nodes: np.ndarray) -> np.ndarray:
    """Return, per node, the rank of its stable id among those of the nodes given, in the order of their names.

    Args:
        names: The node names of the graph.
        nodes: Node numbers of Ensembl ``<id>.<version>`` nodes.

    Returns:
        np.ndarray: ``int64`` ranks; two nodes have one rank exactly when they are versions of one stable id, and ranks
        ascend with the stable ids' names (as the numbers of their base nodes do in a built graph).
    """
    stable = np.asarray([ids.split(names[i])[0] for i in nodes.tolist()], dtype=object)
    if not len(stable):
        return np.zeros(0, dtype=np.int64)
    _unique, inverse = np.unique(stable, return_inverse=True)
    return inverse.astype(np.int64)


def gene_groups(graph: TheGraph) -> _EventGroups:
    """Return the fork and merge groups of the gene-level events (:py:class:`idtrack.graph.store._EventGroups`).

    An event edge is a history edge between two gene versions (neither a birth's ``<id>.Void`` nor a retirement's
    ``<id>.Retired``) whose new side is a release; its fork group holds every event edge that leaves the versions of one
    old stable id at one release step, its merge group every event edge that enters the versions of one new stable id
    at one release step.

    Args:
        graph: A frozen graph.

    Returns:
        _EventGroups: The groups, aligned with the history's rows.
    """
    store = graph._frozen()
    rows = len(store.h_old)
    edges = np.flatnonzero(store.e_kind == _KIND_HISTORY)
    source = np.full(rows, -1, dtype=np.int64)
    target = np.full(rows, -1, dtype=np.int64)
    source[store.e_ref[edges]] = store.e_src[edges]
    target[store.e_ref[edges]] = store.e_dst[edges]
    gene_type = ids.ENSEMBL_TYPE[ids.BACKBONE_FORM]
    is_version = np.zeros(store.n, dtype=bool)
    if gene_type in store.node_types:
        code = store.node_types.index(gene_type)
        for node in np.flatnonzero(store.ntype == code).tolist():
            name = store.names[node]
            is_version[node] = ids.is_versioned_name(name) and ids.split(name)[1] not in ids.SENTINEL_VERSIONS
    known = (source >= 0) & (target >= 0)
    event = np.zeros(rows, dtype=bool)
    event[known] = is_version[source[known]] & is_version[target[known]]
    event &= store.h_new >= 0
    chosen = np.flatnonzero(event)
    ends = np.concatenate([source[chosen], target[chosen]])
    ranks = stable_ranks(store.names, ends)
    old_key = np.full(rows, -1, dtype=np.int64)
    new_key = np.full(rows, -1, dtype=np.int64)
    old_key[chosen], new_key[chosen] = ranks[: len(chosen)], ranks[len(chosen) :]
    return _EventGroups.of(event, old_key, new_key, store.h_old.astype(np.int64))


def part_holders(graph: TheGraph) -> _PartHolders:
    """Return the holders of every part (:py:class:`idtrack.graph.store._PartHolders`) from the membership edges.

    A transcript version is held by a gene version at the releases at which its edge to the gene counts (on the
    assembly that serves the release: :py:func:`idtrack.graph.served_mask`); a translation version is held by the gene
    that holds its transcript, through that transcript, at the releases at which both edges count. The relation is read
    by its database (``ensembl_transcript``, ``ensembl_translation``), not by the type of the node: Ensembl gave a few
    ids to a transcript at some releases and to a translation at others, and the graph has one node of one type for
    such an id.

    Args:
        graph: A frozen graph.

    Returns:
        _PartHolders: The holders.
    """
    store = graph._frozen()
    types = store.node_types
    transcript, translation, gene = (
        ids.ENSEMBL_TYPE[form] for form in ("transcript", "translation", ids.BACKBONE_FORM)
    )
    if transcript not in types or gene not in types:
        return _PartHolders.empty()
    src, dst, ref, connections = graph._xref_arrays()
    line = graph.serving_line

    def served(chosen: np.ndarray, database: str) -> np.ndarray:
        """The releases at which each chosen edge counts, as rows of words."""
        codes, compact = np.unique(ref[chosen], return_inverse=True)
        words = _masks_to_words([served_mask(connections[int(c)].items, line, database) for c in codes.tolist()])
        return words[compact] if len(chosen) else np.zeros((0, words.shape[1]), dtype=np.uint64)

    def code(node_type: str) -> int:
        return types.index(node_type) if node_type in types else -2

    parts = np.isin(store.ntype[src], [code(transcript), code(translation)])

    def edges(database: str, upper: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The edges of a relation (by its database) from a part to a node of the types given, with their releases."""
        chosen = np.flatnonzero(parts & np.isin(store.ntype[dst], [code(t) for t in upper]))
        words = served(chosen, database)
        keep = words.any(axis=1)
        return src[chosen][keep].astype(np.int64), dst[chosen][keep].astype(np.int64), words[keep]

    # an id that is a transcript at some releases and a translation at others is a node of one type: the relation's
    # database says what it is at each release
    t_part, t_gene, t_words = edges(transcript, [gene])
    l_part, l_via, l_words = edges(translation, [transcript, translation])
    width = max(t_words.shape[1], l_words.shape[1])
    t_words = np.pad(t_words, ((0, 0), (0, width - t_words.shape[1])))
    l_words = np.pad(l_words, ((0, 0), (0, width - l_words.shape[1])))
    # every translation edge with every gene edge of its transcript
    by_part = np.argsort(t_part, kind="stable")
    sorted_parts = t_part[by_part]
    low = np.searchsorted(sorted_parts, l_via, "left")
    counts = np.searchsorted(sorted_parts, l_via, "right") - low
    inner = np.repeat(np.arange(len(l_part)), counts)
    offsets = np.arange(len(inner)) - np.repeat(np.cumsum(counts) - counts, counts)
    outer = by_part[np.repeat(low, counts) + offsets]
    part = np.concatenate([t_part, l_part[inner]])
    holder = np.concatenate([t_gene, t_gene[outer]])
    via = np.concatenate([np.full(len(t_part), -1, dtype=np.int64), l_via[inner]])
    words = np.concatenate([t_words, l_words[inner] & t_words[outer]])
    keep = words.any(axis=1)
    part, holder, via, words = part[keep], holder[keep], via[keep], words[keep]
    order = np.lexsort((via, holder, part))
    return _PartHolders(part[order], holder[order], via[order], words[order])


def _history_releases(graph: TheGraph, name: str) -> int:
    """Return the releases at which a gene version lives by its history, as a mask (0 where it has no history)."""
    try:
        return graph.active_releases(name).mask
    except IntegrityError:  # a node without history edges in a graph made in memory: the graph does not say
        return 0


def gene_fact_maps(graph: TheGraph) -> tuple[dict[str, genes_rule.GeneFacts], dict[str, frozenset[str]]]:
    """Return the facts of every gene by stable id and the stable ids Ensembl's history joins (for ``count_genes``).

    A version lives at the releases of its places; a version of which the graph holds no place (a graph made in
    memory) at the releases of its history. The facts are assembled by
    :py:func:`idtrack.graph.genes.facts_by_stable_id`, the one place where the builder assembles them too.

    Args:
        graph: A frozen graph.

    Returns:
        tuple: ``{stable id: facts}`` and ``{stable id: the stable ids joined to it}``.
    """
    store = graph._frozen()
    names = store.names
    table = store.places
    per_version: dict[str, list[tuple[int, str, int, int, int, int, str]]] = {}
    if len(table):
        masks = _words_to_masks(table.masks)
        for j, node in enumerate(table.node.tolist()):
            per_version.setdefault(names[node], []).append(
                (
                    int(table.assembly[j]),
                    table.regions[int(table.region[j])],
                    int(table.start[j]),
                    int(table.end[j]),
                    int(table.strand[j]),
                    masks[j],
                    genes_rule.PLACE_KINDS[int(table.kind[j])],
                )
            )
    unplaced: set[str] = set()
    history: set[tuple[str, str]] = set()
    if store.backbone_code >= 0:  # gene versions, not the history's marks of a birth or a retirement
        unplaced = {
            names[int(i)]
            for i in np.flatnonzero(store.ntype == store.backbone_code).tolist()
            if ids.is_versioned_name(names[int(i)]) and ids.split(names[int(i)])[1] not in ids.SENTINEL_VERSIONS
        } - set(per_version)
        steps = np.flatnonzero(store.e_kind == _KIND_HISTORY)
        src, dst = store.e_src[steps], store.e_dst[steps]
        keep = (store.ntype[src] == store.backbone_code) & (store.ntype[dst] == store.backbone_code) & (src != dst)
        history = {(names[a], names[b]) for a, b in set(zip(src[keep].tolist(), dst[keep].tolist()))}
    outside = {names[node]: releases.mask for node, releases in store.non_reference.items()}
    carried: dict[str, list[tuple[int, str, int, int, int]]] = {}
    moved = store.carried
    for j, node in enumerate(moved.node.tolist()):
        carried.setdefault(names[node], []).append(
            (
                int(moved.assembly[j]),
                moved.regions[int(moved.region[j])],
                int(moved.start[j]),
                int(moved.end[j]),
                int(moved.strand[j]),
            )
        )
    return genes_rule.facts_by_stable_id(
        per_version,
        outside,
        history,
        graph.repeated_regions,
        lambda name: _history_releases(graph, name),
        unplaced,
        carried,
        graph.exception_regions,
    )


def gene_facts(graph: TheGraph) -> _GeneFacts:
    """Return the facts of every gene as the table of a graph file (:py:class:`idtrack.graph.store._GeneFacts`).

    Args:
        graph: A frozen graph whose gene stable ids are nodes (base gene nodes), as in every built graph.

    Returns:
        _GeneFacts: The table of :py:func:`gene_fact_maps`.

    Raises:
        IntegrityError: If a gene stable id is no node of the graph.
    """
    facts, joined = gene_fact_maps(graph)
    index = graph._frozen().index
    missing = sorted(stable_id for stable_id in facts if stable_id not in index)
    if missing:
        raise IntegrityError(f"Gene stable ids that are no node of the graph: {missing[:5]}.")
    return _GeneFacts.of(facts, joined, index)


__all__: list[str] = []
