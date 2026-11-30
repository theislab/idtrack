#!/usr/bin/env python3

# Kemal Inecik
# k.inecik@gmail.com

"""The tables of a graph file that the builder computes beside its nodes and edges.

Each function makes one stored table of the graph file from what the build holds (Ensembl's tables through the
managers, the history edges, the packed store): the fork and merge groups of the gene-level events
(:py:func:`history_groups`); the transcript- and translation-level events whose stable id changes, with their groups
(:py:func:`placed_part_events`, :py:func:`part_events`); and the holders of every transcript and translation version
(:py:func:`part_holders`).

Every table is a tuple of NumPy arrays with the dtypes, shapes and row orders the graph layer reads
(:py:mod:`idtrack.graph.store`). Node numbers are positions in the graph's sorted node names; a release mask is a row of
64-bit words, lowest word first, bit ``r`` set for release ``r``, and every mask of one graph has the same number of
words (:py:func:`mask_words`). A link counts at a release on the assembly that serves the release
(:py:class:`ServedLinks`), as everywhere in IDTrack.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from idtrack import ids
from idtrack.errors import IntegrityError
from idtrack.graph.types import _KIND_XREF, serving_line

# ---------------------------------------------------------------------------------------------- release masks


def mask_words(releases: Iterable[int]) -> int:
    """Return the number of 64-bit words of every release mask of a graph: enough for its highest release.

    Args:
        releases: The releases of the graph.

    Returns:
        int: ``highest release // 64 + 1`` (2 for a graph that ends at a release between 64 and 127).
    """
    return max((int(r) for r in releases), default=0) // 64 + 1


def masks_of(masks: Sequence[int], words: int) -> np.ndarray:
    """Return release masks (Python integers) as rows of ``words`` 64-bit words, lowest word first.

    Args:
        masks: Bit ``r`` set for release ``r``.
        words: The number of words (:py:func:`mask_words`).

    Returns:
        numpy.ndarray: uint64 ``[len(masks), words]``.

    Raises:
        IntegrityError: If a mask holds a release beyond the words.
    """
    rows = np.zeros((len(masks), words), dtype=np.uint64)
    for row, mask in enumerate(masks):
        if int(mask) >> (64 * words):
            raise IntegrityError(f"A release mask needs more than {words} words of 64 bits.")
        for word in range(words):
            rows[row, word] = (int(mask) >> (64 * word)) & 0xFFFFFFFFFFFFFFFF
    return rows


def bits_of(releases: np.ndarray, words: int) -> np.ndarray:
    """Return one release mask per row with the single bit of that row's release set.

    Args:
        releases: Releases, one per row.
        words: The number of words.

    Returns:
        numpy.ndarray: uint64 ``[len(releases), words]``.
    """
    releases = np.asarray(releases, dtype=np.int64)
    rows = np.zeros((len(releases), words), dtype=np.uint64)
    if len(releases):
        if int(releases.min()) < 0 or int(releases.max()) >= 64 * words:
            raise IntegrityError(f"A release lies outside a mask of {words} words of 64 bits.")
        rows[np.arange(len(releases)), releases >> 6] = np.left_shift(np.uint64(1), (releases & 63).astype(np.uint64))
    return rows


def grouped_masks(keys: Sequence[np.ndarray], masks: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Return the distinct rows of some key columns, ascending, with the union of the masks of each.

    Args:
        keys: Integer columns of equal length; the rows are ordered by the first, then the second, ...
        masks: uint64 ``[n, words]``, one per row.

    Returns:
        tuple: The key columns of the distinct rows (ascending, in the order of ``keys``) and their masks.
    """
    n = len(masks)
    words = masks.shape[1] if masks.ndim == 2 else 1
    if not n:
        return [np.asarray(k, dtype=np.int64)[:0] for k in keys], np.zeros((0, words), dtype=np.uint64)
    columns = [np.asarray(k, dtype=np.int64) for k in keys]
    order = np.lexsort(tuple(reversed(columns)))
    columns = [c[order] for c in columns]
    sorted_masks = masks[order]
    change = np.zeros(n, dtype=bool)
    change[0] = True
    for c in columns:
        change[1:] |= c[1:] != c[:-1]
    starts = np.flatnonzero(change)
    return [c[starts] for c in columns], np.bitwise_or.reduceat(sorted_masks, starts, axis=0)


# ---------------------------------------------------------------------------------------------- 1.1 history groups


class HistoryGroups(NamedTuple):
    """The fork and merge groups of the gene-level events (graph format, section 1.1).

    Attributes:
        h_fork: int32 ``[H]``, aligned with the history rows (``h_old``): the fork group of an event edge, ``-1`` for
            an edge that is no event edge.
        hf_size: int32 ``[F]``: per fork group, the number of distinct new stable ids its events name.
        h_merge: int32 ``[H]``: the merge group of an event edge, ``-1`` likewise.
        hm_size: int32 ``[M]``: per merge group, the number of distinct old stable ids its events name.
    """

    h_fork: np.ndarray
    hf_size: np.ndarray
    h_merge: np.ndarray
    hm_size: np.ndarray


def is_event_edge(old: str, new: str, new_release: float) -> bool:
    """Tell whether a history edge is an event edge: between two gene versions, ending at a release.

    An event edge joins two versions (neither end the mark of a birth, ``<id>.Void``, or of a retirement,
    ``<id>.Retired``) and has a new release (the self-loop of an id of the snapshot release has none): an event between
    two stable ids, an id's event onto itself, or a change of version of one id.

    Args:
        old: The old end's node name.
        new: The new end's node name.
        new_release: The new release (``math.inf`` or ``-1`` on the self-loops of the snapshot release).

    Returns:
        bool: Whether the edge is an event edge.
    """
    if new_release == math.inf or new_release == -1:
        return False
    return all(ids.is_versioned_name(name) and ids.split(name)[1] not in ids.SENTINEL_VERSIONS for name in (old, new))


def _groups(key_node: np.ndarray, release: np.ndarray, other: np.ndarray, event: np.ndarray) -> tuple:
    """Number the groups of ``(key node, release)`` ascending and count the distinct ``other`` of each."""
    group = np.full(len(key_node), -1, dtype=np.int32)
    if not event.any():
        return group, np.zeros(0, dtype=np.int32)
    keys = (key_node[event].astype(np.int64) << 16) | release[event].astype(np.int64)
    distinct, inverse = np.unique(keys, return_inverse=True)
    group[event] = inverse.astype(np.int32)
    pairs = np.unique((inverse.astype(np.int64) << 32) | other[event].astype(np.int64))
    size = np.bincount((pairs >> 32).astype(np.int64), minlength=len(distinct)).astype(np.int32)
    return group, size


def history_groups(history_edges: Sequence[tuple], number: Mapping[str, int]) -> HistoryGroups:
    """Return the fork and merge groups of the gene-level events.

    A fork group holds the event edges that leave the versions of one old stable id at one release step (one
    ``old_release``); its size is the number of distinct new stable ids they name, the old id itself counted where the
    group holds its event onto itself or its change of version. A merge group holds the event edges that enter the
    versions of one new stable id at one release step, sized by the distinct old stable ids. A group of size above 1 is
    a fork (a merge); a merge is the fork of a walk to an earlier release. Groups are numbered ascending by the node
    number of the stable id's base gene node, then the release.

    Args:
        history_edges: The keyed history edges of :py:meth:`idtrack.build.GraphMaker.history` in the order of the
            graph's history rows: ``(old, new, old release, new release, weight, key)``.
        number: The node number of every node name of the graph (the base gene nodes among them).

    Returns:
        HistoryGroups: The four arrays.

    Raises:
        IntegrityError: If the stable id of an event edge has no base gene node.
    """
    n = len(history_edges)
    event = np.zeros(n, dtype=bool)
    old_base = np.zeros(n, dtype=np.int64)
    new_base = np.zeros(n, dtype=np.int64)
    old_release = np.zeros(n, dtype=np.int64)
    new_release = np.zeros(n, dtype=np.int64)
    for row, edge in enumerate(history_edges):
        old, new, old_at, new_at = edge[0], edge[1], edge[2], edge[3]
        if not is_event_edge(old, new, new_at):
            continue
        event[row] = True
        for name, column in ((old, old_base), (new, new_base)):
            stable_id = ids.split(name)[0]
            found = number.get(stable_id)
            if found is None:
                raise IntegrityError(f"The gene {stable_id!r} of the history edge {old} → {new} has no base gene node.")
            column[row] = found
        old_release[row], new_release[row] = int(old_at), int(new_at)
    h_fork, hf_size = _groups(old_base, old_release, new_base, event)
    h_merge, hm_size = _groups(new_base, new_release, old_base, event)
    return HistoryGroups(h_fork, hf_size, h_merge, hm_size)


# ---------------------------------------------------------------------------------------------- 1.2 part events


class PartEvents(NamedTuple):
    """The transcript- and translation-level events whose stable id changes (graph format, section 1.2).

    Attributes:
        pe_old: int32 ``[P]``: node number of the old part version.
        pe_new: int32 ``[P]``: node number of the new part version (of the same type).
        pe_old_release: int32 ``[P]``: the last release of the old side.
        pe_new_release: int32 ``[P]``: the first release of the new side (the next release of the graph).
        pe_score: float64 ``[P]``: Ensembl's score; ``NaN`` where Ensembl wrote 0 or nothing, or scored the event twice
            with different scores.
        pe_fork: int32 ``[P]``: the group of the events that leave one old part stable id at one release step.
        pf_size: int32 ``[PF]``: distinct new stable ids per fork group.
        pe_merge: int32 ``[P]``: the group of the events that enter one new part stable id at one release step.
        pm_size: int32 ``[PM]``: distinct old stable ids per merge group.
        report: Per form, what the record says of them: the events of Ensembl's table, those placed, kept and left
            out, and the sessions whose recorded releases were corrected.
    """

    pe_old: np.ndarray
    pe_new: np.ndarray
    pe_old_release: np.ndarray
    pe_new_release: np.ndarray
    pe_score: np.ndarray
    pe_fork: np.ndarray
    pf_size: np.ndarray
    pe_merge: np.ndarray
    pm_size: np.ndarray
    report: dict


def placed_part_events(maker, form: str) -> tuple[list[tuple], dict]:
    """Return the events of one part form between two different stable ids, placed as the gene history places events.

    The rows of Ensembl's ``stable_id_event`` of the form (:py:meth:`idtrack.build.DatabaseManager.create_id_history`
    of the form's manager) go through the gene history's own steps: the events and their sessions
    (:py:meth:`idtrack.build.GraphMaker._sessions`, with the votes of their version changes), each session placed at the
    pair of consecutive releases its events fit in the id tables of the form, with the same corrections
    (:py:meth:`idtrack.build.GraphMaker._place_sessions`).

    Args:
        maker: The graph maker (:py:class:`idtrack.build.GraphMaker`).
        form: ``"transcript"`` or ``"translation"``.

    Returns:
        tuple: The placed events ``(old, new, old release, new release, score)`` whose stable ids differ, and the
        form's report (the events of the table, those placed, moved, contradicting the tables or of ids in no table,
        the events placed with the version of the release, the corrected sessions).

    Raises:
        IntegrityError: If the form is not a part form.
        HistoryValidationError: If a session of the form cannot be placed (as for the gene history).
    """
    if form == ids.BACKBONE_FORM or form not in ids.FORMS:
        raise IntegrityError(f"Part events are of the transcript or translation form, not {form!r}.")

    manager = maker._form_manager(form)
    releases = maker.graph_releases()
    timeline, alive = maker._timeline(form, releases)
    table = manager.get_db("idhistory_narrow").copy()
    _events, _weights, sessions = maker._sessions(table, releases, alive, False)
    edges, _loops, report_sessions, corrections, versions_placed = maker._place_sessions(
        sessions, releases, form, timeline, alive
    )
    report = {
        "events": int(sum(s["events"] for s in report_sessions)),
        "event_edges": int(sum(s["edges"] for s in report_sessions)),
        "events_of_ids_in_no_table": int(sum(s["absent"] for s in report_sessions)),
        "events_moved_to_another_pair": int(sum(s["moved"] for s in report_sessions)),
        "events_contradicting_tables": int(sum(s["contradicting"] for s in report_sessions)),
        "events_placed_with_the_version_of_the_release": versions_placed,
        "corrections": corrections,
    }
    return [e for e in edges if ids.split(e[0])[0] != ids.split(e[1])[0]], report


def part_events(
    placed: Mapping[str, tuple[Sequence[tuple], dict]], names: Sequence[str], node_types: Sequence[str]
) -> PartEvents:
    """Return the transcript- and translation-level events whose stable id changes, with their groups.

    The events are those of :py:func:`placed_part_events` for each part form. Only events between two different
    stable ids are stored: whether a part's own id lives on is read from the holders of the part
    (:py:func:`part_holders`), so its births, retirements, changes of version and events onto itself are not. An event
    whose two ends are not both nodes of the form's type (an id that another form took over) is left out and counted.
    An event that two sessions placed at one release step is one row; its score is Ensembl's where both give the same
    and ``NaN`` where they differ (a pair scored twice is read as unscored, as the scores of the gene history's changes
    of version are).

    The groups are those of the gene events (:py:func:`history_groups`): a fork group holds the events that leave one
    old part stable id at one release step, sized by the distinct new stable ids; a merge group those that enter one
    new part stable id, sized by the distinct old ones. Groups are numbered ascending by the least node number among
    the versions of the stable id, then the release.

    Args:
        placed: ``{form: (events, report)}`` of :py:func:`placed_part_events`.
        names: The graph's node names, sorted (the position is the node number).
        node_types: The type of every node, by node number.

    Returns:
        PartEvents: The events, ordered by ``(pe_old, pe_old_release, pe_new)``, with their groups and the report.
    """
    number = {name: i for i, name in enumerate(names)}
    rows: dict[tuple[int, int, int], tuple[int, set[float]]] = {}
    report: dict[str, dict] = {}
    for form, (edges, form_report) in placed.items():
        report[form] = dict(form_report)
        wanted = ids.ENSEMBL_TYPE[form]
        other_form = 0
        kept = len(rows)
        for old, new, old_release, new_release, score in edges:
            a, b = number.get(old), number.get(new)
            if a is None or b is None or node_types[a] != wanted or node_types[b] != wanted:
                other_form += 1
                continue
            entry = rows.setdefault((a, int(old_release), b), (int(new_release), set()))
            entry[1].add(-1.0 if score != score else float(score))  # NaN as -1.0: one value for "no score"
        report[form]["events_between_ids_of_another_form"] = other_form
        report[form]["part_events"] = len(rows) - kept
    keys = sorted(rows)
    n = len(keys)
    pe_old = np.asarray([k[0] for k in keys], dtype=np.int64)
    pe_old_release = np.asarray([k[1] for k in keys], dtype=np.int64)
    pe_new = np.asarray([k[2] for k in keys], dtype=np.int64)
    pe_new_release = np.asarray([rows[k][0] for k in keys], dtype=np.int64)
    pe_score = np.asarray([min(rows[k][1]) if len(rows[k][1]) == 1 else -1.0 for k in keys], dtype=np.float64)
    pe_score[pe_score < 0] = np.nan
    twice = [k for k in keys if len(rows[k][1]) > 1]
    for form in placed:
        wanted = ids.ENSEMBL_TYPE[form]
        report[form]["events_scored_twice"] = sum(1 for k in twice if node_types[k[0]] == wanted)
    least: dict[str, int] = {}
    for i in set(pe_old.tolist()) | set(pe_new.tolist()):
        stable_id = ids.split(names[i])[0]
        if stable_id not in least:
            least[stable_id] = bisect.bisect_left(names, ids.versions_prefix(stable_id))
    old_least = np.asarray([least[ids.split(names[i])[0]] for i in pe_old.tolist()], dtype=np.int64)
    new_least = np.asarray([least[ids.split(names[i])[0]] for i in pe_new.tolist()], dtype=np.int64)
    every = np.ones(n, dtype=bool)
    pe_fork, pf_size = _groups(old_least, pe_old_release, new_least, every)
    pe_merge, pm_size = _groups(new_least, pe_new_release, old_least, every)
    return PartEvents(
        pe_old.astype(np.int32),
        pe_new.astype(np.int32),
        pe_old_release.astype(np.int32),
        pe_new_release.astype(np.int32),
        pe_score,
        pe_fork,
        pf_size,
        pe_merge,
        pm_size,
        report,
    )


# ---------------------------------------------------------------------------------------------- the links of a store


class ServedLinks:
    """The cross-reference edges of a packed store per database, each with the releases at which it counts.

    A link counts at a release on the assembly that serves the release (:py:func:`idtrack.graph.types.served_mask`,
    the one rule); an edge whose database counts at no release is not a link of that database.
    """

    def __init__(self, store, serving_assembly: Mapping[int, int], words: int):
        """Read the connections of the store's cross-reference edges once, per database.

        Args:
            store: The packed store (:py:class:`idtrack.graph.store._Store`).
            serving_assembly: ``{release: assembly that serves it}``.
            words: The number of words of a release mask (:py:func:`mask_words`).
        """
        self.store = store
        self.words = words
        self.edges = np.flatnonzero(store.e_kind == _KIND_XREF)
        codes = store.e_ref[self.edges].astype(np.int64)
        line = {a: r.mask for a, r in serving_line(serving_assembly).items()}
        found: dict[str, tuple[list[int], list[int]]] = {}
        for code in np.unique(codes).tolist():
            per_database: dict[str, int] = {}
            for database, assembly, releases in store.connections[code].items:
                served = line.get(assembly)
                if served is not None and releases.mask & served:
                    per_database[database] = per_database.get(database, 0) | (releases.mask & served)
            for database, mask in per_database.items():
                entry = found.setdefault(database, ([], []))
                entry[0].append(code)
                entry[1].append(mask)
        self._codes = codes
        self._by_database = {
            database: (np.asarray(c, dtype=np.int64), masks_of(m, words)) for database, (c, m) in found.items()
        }

    @property
    def databases(self) -> list[str]:
        """Return the databases that have a link, sorted."""
        return sorted(self._by_database)

    def of(self, database: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the links of one database: sources, targets and release masks (uint64 ``[n, words]``)."""
        entry = self._by_database.get(database)
        if entry is None:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, np.zeros((0, self.words), dtype=np.uint64)
        codes, masks = entry
        position = np.searchsorted(codes, self._codes)
        position[position >= len(codes)] = 0
        hit = codes[position] == self._codes
        edges = self.edges[hit]
        return (
            self.store.e_src[edges].astype(np.int64),
            self.store.e_dst[edges].astype(np.int64),
            masks[position[hit]],
        )


# ---------------------------------------------------------------------------------------------- 1.3 part holders


class PartHolders(NamedTuple):
    """The holders of a part: membership resolved to the gene and the release (graph format, section 1.3).

    Attributes:
        hp_part: int32 ``[R]``: a transcript or translation version.
        hp_gene: int32 ``[R]``: the gene version that holds it.
        hp_via: int32 ``[R]``: for a translation, the transcript version through which the gene holds it; ``-1``
            for a transcript.
        hp_mask: uint64 ``[R, W]``: the releases at which it does (for a translation: both memberships count then).
    """

    hp_part: np.ndarray
    hp_gene: np.ndarray
    hp_via: np.ndarray
    hp_mask: np.ndarray


def part_holders(links: ServedLinks) -> PartHolders:
    """Return the holders of every transcript and translation version, from the membership edges of the store.

    A transcript version is held by the gene version of its membership edge (database ``ensembl_transcript``) at the
    releases the edge counts; a translation version by the gene version that holds its transcript version, through
    that transcript, at the releases at which both memberships count. Rows with an empty mask are left out.

    Args:
        links: The links of the packed store (:py:class:`ServedLinks`).

    Returns:
        PartHolders: The rows, ordered by ``(hp_part, hp_gene, hp_via)``, each triple once.
    """
    t_src, t_dst, t_mask = links.of(ids.ENSEMBL_TYPE["transcript"])
    p_src, p_dst, p_mask = links.of(ids.ENSEMBL_TYPE["translation"])
    order = np.argsort(t_src, kind="stable")
    t_src, t_dst, t_mask = t_src[order], t_dst[order], t_mask[order]
    first = np.searchsorted(t_src, p_dst, side="left")
    last = np.searchsorted(t_src, p_dst, side="right")
    count = last - first
    translation_rows = np.repeat(np.arange(len(p_src)), count)
    transcript_rows = (
        np.concatenate([np.arange(a, b) for a, b in zip(first.tolist(), last.tolist()) if b > a])
        if count.sum()
        else np.zeros(0, dtype=np.int64)
    )
    both = p_mask[translation_rows] & t_mask[transcript_rows]
    part = np.concatenate([t_src, p_src[translation_rows]])
    gene = np.concatenate([t_dst, t_dst[transcript_rows]])
    via = np.concatenate([np.full(len(t_src), -1, dtype=np.int64), p_dst[translation_rows]])
    masks = np.concatenate([t_mask, both])
    held = masks.any(axis=1)
    (part, gene, via), masks = grouped_masks([part[held], gene[held], via[held]], masks[held])
    return PartHolders(part.astype(np.int32), gene.astype(np.int32), via.astype(np.int32), masks)


__all__ = [
    "HistoryGroups",
    "PartEvents",
    "PartHolders",
    "ServedLinks",
    "bits_of",
    "grouped_masks",
    "history_groups",
    "is_event_edge",
    "mask_words",
    "masks_of",
    "part_events",
    "part_holders",
    "placed_part_events",
]
