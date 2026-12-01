#!/usr/bin/env python3

# Kemal Inecik
# k.inecik@gmail.com

"""The tables of a graph file that the builder computes beside its nodes and edges.

Each function makes one stored table of the graph file from what the build holds (Ensembl's tables through the
managers, the history edges, the packed store): the fork and merge groups of the gene-level events
(:py:func:`history_groups`); the transcript- and translation-level events whose stable id changes, with their groups
(:py:func:`placed_part_events`, :py:func:`part_events`); the holders of every transcript and translation version
(:py:func:`part_holders`); the label and record of one cross reference and the holders of every record key with the
releases at which the record is the gene's own (:py:func:`record_keys`, from the paired rows that
:py:meth:`idtrack.build.DatabaseManager.get_db` stores as ``external_pairs``); the meanings of every label
(:py:func:`meanings`), with one list of the databases of these three tables (:py:func:`key_databases`); the forms of
every database's identifiers, the forms that embed another identifier, how it spells its accessions and its accession
scheme (:py:func:`identifier_schemes`); and the facts of every gene stable id
that the one rule of a gene compares (:py:func:`store_gene_facts`, :py:func:`gene_facts`).

Every table is a tuple of NumPy arrays with the dtypes, shapes and row orders the graph layer reads
(``idtrack.graph.store``). Node numbers are positions in the graph's sorted node names; a release mask is a row of
64-bit words, lowest word first, bit ``r`` set for release ``r``, and every mask of one graph has the same number of
words (:py:func:`mask_words`). A link counts at a release on the assembly that serves the release
(:py:class:`ServedLinks`), as everywhere in IDTrack.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from idtrack import ids
from idtrack.errors import IntegrityError
from idtrack.graph.types import _KIND_HISTORY, _KIND_XREF, serving_line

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

    The fields:

    - ``h_fork``: int32 ``[H]``, aligned with the history rows (``h_old``): the fork group of an event edge, ``-1`` for
      an edge that is no event edge.
    - ``hf_size``: int32 ``[F]``: per fork group, the number of distinct new stable ids its events name.
    - ``h_merge``: int32 ``[H]``: the merge group of an event edge, ``-1`` likewise.
    - ``hm_size``: int32 ``[M]``: per merge group, the number of distinct old stable ids its events name.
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


def _groups(keys: Sequence[np.ndarray], other: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number the groups of equal ``keys`` (the first the most significant) ascending; count the distinct ``other``."""
    group = np.full(len(other), -1, dtype=np.int32)
    if not event.any():
        return group, np.zeros(0, dtype=np.int32)
    columns = [np.asarray(k, dtype=np.int64)[event] for k in keys]
    order = np.lexsort(tuple(reversed(columns)))
    change = np.zeros(len(order), dtype=bool)
    change[0] = True
    for column in columns:
        ordered = column[order]
        change[1:] |= ordered[1:] != ordered[:-1]
    numbers = np.empty(len(order), dtype=np.int64)
    numbers[order] = np.cumsum(change) - 1
    group[event] = numbers.astype(np.int32)
    pairs = np.unique((numbers << 32) | np.asarray(other, dtype=np.int64)[event])
    size = np.bincount((pairs >> 32).astype(np.int64), minlength=int(change.sum())).astype(np.int32)
    return group, size


def _name_ranks(stable_ids: Sequence[str]) -> np.ndarray:
    """Return the rank of every stable id among the distinct ones, in the order of their names."""
    order = {s: i for i, s in enumerate(sorted(set(stable_ids)))}
    return np.asarray([order[s] for s in stable_ids], dtype=np.int64).reshape(len(stable_ids))


def history_groups(history_edges: Sequence[tuple], number: Mapping[str, int]) -> HistoryGroups:
    """Return the fork and merge groups of the gene-level events.

    A fork group holds the event edges that leave the versions of one old stable id at one release step (one
    ``old_release``); its size is the number of distinct new stable ids they name, the old id itself counted where the
    group holds its event onto itself or its change of version. A merge group holds the event edges that enter the
    versions of one new stable id at one release step, sized by the distinct old stable ids. A group of size above 1 is
    a fork (a merge); a merge is the fork of a walk to an earlier release. Groups are numbered ascending by the stable
    id (by its name), then the release.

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
    old_ids = [""] * n
    new_ids = [""] * n
    old_release = np.zeros(n, dtype=np.int64)
    new_release = np.zeros(n, dtype=np.int64)
    for row, edge in enumerate(history_edges):
        old, new, old_at, new_at = edge[0], edge[1], edge[2], edge[3]
        if not is_event_edge(old, new, new_at):
            continue
        event[row] = True
        old_ids[row], new_ids[row] = ids.split(old)[0], ids.split(new)[0]
        for stable_id in (old_ids[row], new_ids[row]):
            if stable_id not in number:
                raise IntegrityError(f"The gene {stable_id!r} of the history edge {old} → {new} has no base gene node.")
        old_release[row], new_release[row] = int(old_at), int(new_at)
    ranks = _name_ranks(old_ids + new_ids)
    old_rank, new_rank = ranks[:n], ranks[n:]
    h_fork, hf_size = _groups([old_rank, old_release], new_rank, event)
    h_merge, hm_size = _groups([new_rank, new_release], old_rank, event)
    return HistoryGroups(h_fork, hf_size, h_merge, hm_size)


# ---------------------------------------------------------------------------------------------- 1.2 part events


#: The levels of the part events, by their code in ``pe_level``: the form of the rows of Ensembl's ``stable_id_event``.
PART_LEVELS: tuple[str, ...] = ("transcript", "translation")


class PartEvents(NamedTuple):
    """The transcript- and translation-level events whose stable id changes (graph format, section 1.2).

    The fields:

    - ``pe_old``: int32 ``[P]``: node number of the old part version.
    - ``pe_new``: int32 ``[P]``: node number of the new part version.
    - ``pe_old_release``: int32 ``[P]``: the last release of the old side.
    - ``pe_new_release``: int32 ``[P]``: the first release of the new side (the next release of the graph).
    - ``pe_level``: int8 ``[P]``: the level of the event, the form of Ensembl's rows: 0 transcript, 1 translation
      (:py:data:`PART_LEVELS`).
    - ``pe_score``: float64 ``[P]``: Ensembl's score; ``NaN`` where Ensembl wrote 0 or nothing, or scored the event twice
      with different scores.
    - ``pe_fork``: int32 ``[P]``: the group of the events that leave one old part stable id at one release step.
    - ``pf_size``: int32 ``[PF]``: distinct new stable ids per fork group.
    - ``pe_merge``: int32 ``[P]``: the group of the events that enter one new part stable id at one release step.
    - ``pm_size``: int32 ``[PM]``: distinct old stable ids per merge group.
    - ``report``: Per form, what the record says of them: the events of Ensembl's table, those placed, kept and left
      out, and the sessions whose recorded releases were corrected.
    """

    pe_old: np.ndarray
    pe_new: np.ndarray
    pe_old_release: np.ndarray
    pe_new_release: np.ndarray
    pe_level: np.ndarray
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
    (:py:func:`part_holders`), so its births, retirements, changes of version and events onto itself are not. The level
    of an event is the form of Ensembl's rows (``pe_level``), a fact of the row: an id that Ensembl gave to a transcript
    at some releases and to a translation at others is one node, of either type. An event whose two ends are not both
    transcript or translation nodes is left out and counted. An event that two sessions placed at one release step is
    one row per level; its score is Ensembl's where both give the same and ``NaN`` where they differ (a pair scored twice
    is read as unscored, as the scores of the gene history's changes of version are).

    The groups are those of the gene events (:py:func:`history_groups`), inside one level: a fork group holds the events
    of one level that leave one old part stable id at one release step, sized by the distinct new stable ids; a merge
    group those that enter one new part stable id, sized by the distinct old ones. Groups are numbered ascending by the
    level, the stable id (by its name), then the release.

    Args:
        placed: ``{form: (events, report)}`` of :py:func:`placed_part_events`.
        names: The graph's node names, sorted (the position is the node number).
        node_types: The type of every node, by node number.

    Returns:
        PartEvents: The events, ordered by ``(pe_old, pe_old_release, pe_new, pe_level)``, with their groups and the
        report.
    """
    number = {name: i for i, name in enumerate(names)}
    part_types = {ids.ENSEMBL_TYPE["transcript"], ids.ENSEMBL_TYPE["translation"]}
    rows: dict[tuple[int, int, int, int], tuple[int, set[float]]] = {}
    report: dict[str, dict] = {}
    for form, (edges, form_report) in placed.items():
        report[form] = dict(form_report)
        level = PART_LEVELS.index(form)
        absent = 0
        kept = len(rows)
        for old, new, old_release, new_release, score in edges:
            a, b = number.get(old), number.get(new)
            if a is None or b is None or node_types[a] not in part_types or node_types[b] not in part_types:
                absent += 1
                continue
            entry = rows.setdefault((a, int(old_release), b, level), (int(new_release), set()))
            entry[1].add(-1.0 if score != score else float(score))  # NaN as -1.0: one value for "no score"
        report[form]["events_of_ids_that_are_no_part"] = absent
        report[form]["part_events"] = len(rows) - kept
    keys = sorted(rows)
    n = len(keys)
    pe_old = np.asarray([k[0] for k in keys], dtype=np.int64).reshape(n)
    pe_old_release = np.asarray([k[1] for k in keys], dtype=np.int64).reshape(n)
    pe_new = np.asarray([k[2] for k in keys], dtype=np.int64).reshape(n)
    pe_level = np.asarray([k[3] for k in keys], dtype=np.int64).reshape(n)
    pe_new_release = np.asarray([rows[k][0] for k in keys], dtype=np.int64).reshape(n)
    pe_score = np.asarray([min(rows[k][1]) if len(rows[k][1]) == 1 else -1.0 for k in keys], dtype=np.float64)
    pe_score = pe_score.reshape(n)
    pe_score[pe_score < 0] = np.nan
    for form in placed:
        level = PART_LEVELS.index(form)
        report[form]["events_scored_twice"] = sum(1 for k in keys if k[3] == level and len(rows[k][1]) > 1)
    stable = [ids.split(names[i])[0] for i in pe_old.tolist()] + [ids.split(names[i])[0] for i in pe_new.tolist()]
    ranks = _name_ranks(stable)
    old_rank, new_rank = ranks[:n], ranks[n:]
    every = np.ones(n, dtype=bool)
    pe_fork, pf_size = _groups([pe_level, old_rank, pe_old_release], new_rank, every)
    pe_merge, pm_size = _groups([pe_level, new_rank, pe_new_release], old_rank, every)
    return PartEvents(
        pe_old.astype(np.int32),
        pe_new.astype(np.int32),
        pe_old_release.astype(np.int32),
        pe_new_release.astype(np.int32),
        pe_level.astype(np.int8),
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

    The fields:

    - ``hp_part``: int32 ``[R]``: a transcript or translation version.
    - ``hp_gene``: int32 ``[R]``: the gene version that holds it.
    - ``hp_via``: int32 ``[R]``: for a translation, the transcript version through which the gene holds it; ``-1``
      for a transcript.
    - ``hp_mask``: uint64 ``[R, W]``: the releases at which it does (for a translation: both memberships count then).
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


# ---------------------------------------------------------------------------------------------- 1.4 record keys


class RecordKeys(NamedTuple):
    """Record keys: the label and the record of one row, and the holders of a key (graph format, section 1.4).

    Database codes are positions in ``databases`` until :py:func:`key_databases` puts the codes of every table of keys
    in one list (``tables.key_databases``).

    The fields:

    - ``kl_label``: int32 ``[L]``: the label's external node (a synonym's node for a row of ``external_synonym``).
    - ``kl_label_db``: int32 ``[L]``: the code of the database the label row is filed under.
    - ``kl_key``: int32 ``[L]``: the external node of the row's accession.
    - ``kl_db``: int32 ``[L]``: the code of the accession's database.
    - ``kl_mask``: uint64 ``[L, W]``: the releases at which a cross reference attached to an object of the graph holds both.
    - ``hk_key``: int32 ``[K]``: the accession's external node.
    - ``hk_db``: int32 ``[K]``: the code of its database.
    - ``hk_object``: int32 ``[K]``: the Ensembl node the cross reference attaches; the level of the attachment at a
      release is the level at which ``hk_gene`` holds it there (:py:func:`part_holders`).
    - ``hk_gene``: int32 ``[K]``: the gene version that holds that object then (the object itself at the gene level).
    - ``hk_mask``: uint64 ``[K, W]``: the releases at which the attachment counts and the gene holds the object.
    - ``hk_own``: uint64 ``[K, W]``: the releases, among those of ``hk_mask``, at which the record is the gene's own.
    - ``databases``: The database names of the codes, sorted.
    - ``carriers``: ``(label, label database code, key, key database code, gene version)`` of the attachments that
      hold a label with its key, with their releases (``[n, W]``): what :py:func:`meanings` reads.
    - ``counts``: ``keys_named_by_scheme`` (records named by a spelling that Ensembl's rows never wrote),
      ``rows_label_in_accession_column`` and ``keys_outside_scheme`` (accessions that differ from their label and
      are not of the database's scheme: kept as keys).
    """

    kl_label: np.ndarray
    kl_label_db: np.ndarray
    kl_key: np.ndarray
    kl_db: np.ndarray
    kl_mask: np.ndarray
    hk_key: np.ndarray
    hk_db: np.ndarray
    hk_object: np.ndarray
    hk_gene: np.ndarray
    hk_mask: np.ndarray
    hk_own: np.ndarray
    databases: list[str]
    carriers: tuple[tuple[np.ndarray, ...], np.ndarray]
    counts: dict


class NodeFinder:
    """The external node of an identifier as the graph names it: its own name, else its spelling in another case."""

    def __init__(self, store):
        """Keep the store (its index of names and of lower-case names)."""
        self.store = store
        self._found: dict[str, int] = {}

    def __call__(self, value: str) -> int:
        """Return the node number of an external identifier, ``-1`` where the graph has no such external node."""
        found = self._found.get(value)
        if found is None:
            store = self.store
            found = store.index.get(value, -1)
            if found < 0 or store.ntype_list[found] != store.external_code:
                candidates = [
                    i for i in store.lower_candidates(value.lower()) if store.ntype_list[i] == store.external_code
                ]
                found = candidates[0] if len(candidates) == 1 else -1
            self._found[value] = found
        return found


def _edge_masks(links: ServedLinks, database: str, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return the release mask at which each ``(source, target)`` link of a database counts (zero where it is none)."""
    src, dst, masks = links.of(database)
    keys = (src << 32) | dst
    order = np.argsort(keys, kind="stable")
    keys, masks = keys[order], masks[order]
    wanted = (np.asarray(sources, dtype=np.int64) << 32) | np.asarray(targets, dtype=np.int64)
    position = np.searchsorted(keys, wanted)
    position[position >= len(keys)] = 0
    found = np.zeros((len(wanted), links.words), dtype=np.uint64)
    hit = (keys[position] == wanted) if len(keys) else np.zeros(len(wanted), dtype=bool)
    found[hit] = masks[position[hit]]
    return found


def key_database_names(databases: Iterable[str], label_names: Collection[str]) -> list[str]:
    """Return the databases of a graph whose external nodes are accessions: every database but labels and Ensembl's.

    Args:
        databases: The databases of the graph's links.
        label_names: The names of the databases' label rows (:py:meth:`idtrack.DatabaseManager.label_names`).

    Returns:
        list[str]: The accessions' databases, sorted: neither a name of label rows, nor a synonym's database, nor a
        relation between Ensembl's forms.
    """
    ensembl = set(ids.ENSEMBL_TYPE.values()) | set(ids.BASE_ENSEMBL_TYPE.values())
    labels = set(label_names)
    return sorted(d for d in databases if d not in labels and not d.startswith(ids.SYNONYM_PREFIX) and d not in ensembl)


def record_nodes(
    rows_of_release: Iterable[tuple[int, Any]],
    records: Collection[str],
    objects: Collection[str],
    spellings: Mapping[str, Sequence[Mapping]] | None = None,
    schemes: Mapping[str, str | None] | None = None,
) -> list[str]:
    """Return the names of the nodes that the records of the records class need: their keys, in canonical spelling.

    A database of the records class gives the graph no link, so its accessions are nodes only by this: every accession
    of its paired rows that attaches to an object of the graph, named by the canonical spelling of its database's scheme
    (:py:func:`idtrack.build.continuity.canonical_spelling`); a row whose accession repeats its label and is not of the
    database's scheme holds a label in the accession's column and names no record (:py:func:`record_keys`).

    Args:
        rows_of_release: ``(release, paired rows)`` of every form and release, each on the assembly that serves the
            release (:py:meth:`idtrack.DatabaseManager.get_db`, ``external_pairs``).
        records: The databases of the records class.
        objects: The names of the graph's Ensembl nodes.
        spellings: Per key database, its measured boundaries.
        schemes: Per key database, its accession scheme or ``None``.

    Returns:
        list[str]: The names, sorted, each once.
    """
    from idtrack.build.continuity import canonical_spelling, identifier_form

    records = set(records)
    spellings = spellings or {}
    schemes = schemes or {}
    found: set[str] = set()
    if not records:
        return []
    for _release, rows in rows_of_release:
        if not len(rows):
            continue
        mine = rows[rows["key_db"].astype(str).isin(records)]
        for graph_id, label, key, database in zip(
            mine["graph_id"].tolist(), mine["label"].astype(str).tolist(), mine["key"].astype(str).tolist(),
            mine["key_db"].astype(str).tolist(),
        ):  # fmt: skip
            if graph_id not in objects:
                continue
            canonical = canonical_spelling(key, spellings.get(database, ()))
            scheme = schemes.get(database)
            if key == label and scheme is not None and identifier_form(canonical) != scheme:
                continue
            found.add(canonical)
    return sorted(found)


def record_keys(
    rows_of_release: Iterable[tuple[int, Any]],
    store,
    links: ServedLinks,
    holders: PartHolders,
    label_names: Collection[str],
    records: Collection[str] = (),
    spellings: Mapping[str, Sequence[Mapping]] | None = None,
    schemes: Mapping[str, str | None] | None = None,
) -> RecordKeys:
    """Return the label and record of one row (``kl_*``) and the holders of every key with the own bit (``hk_*``).

    **A record and its spelling.** An accession names its record by the spelling of the latest release of its
    database's scheme (:py:func:`idtrack.build.continuity.canonical_spelling` over the database's measured boundaries):
    the key is the node of that spelling. In a database with an accession scheme, a row whose accession repeats its
    label and is not of the scheme holds a label in the accession's column and names no record: it gives no row here.

    **Label and record.** A paired row (:py:meth:`idtrack.DatabaseManager.get_db`, ``external_pairs``) holds a label and
    the accession of one cross reference on one Ensembl object; it counts at its release where the graph holds both:
    the label's node is linked to the object under the label's database, and the accession, for a database of the
    identifier class, is linked to it under the accession's database, each at that release (:py:class:`ServedLinks`);
    for a database of the records class the paired row itself, read on the assembly that serves the release, is the
    attachment. External nodes are found as the graph names them (merged spellings share one node). A row whose label
    and accession are one node, under whatever names the two are filed, gives no ``kl`` row: it names no record apart
    from the label.

    **Holders of a key.** For a database of the identifier class every link of its accessions (:py:func:`key_database_names`)
    attaches the key to an object at the releases it counts (a link the graph leaves out is no holder); for a database
    of the records class the paired rows do. The gene that holds the object then is the object itself at the gene level
    and, for a transcript or a translation, the gene of its holders (:py:func:`part_holders`) at the releases both hold.
    The record is the gene's **own** at a release where the key's row is the gene's display cross reference there
    (``gene.display_xref_id``), or where no gene of another stable id that lies on the reference sequence then holds
    the key in that database.

    Args:
        rows_of_release: ``(release, paired rows)`` of every form and release, each on the assembly that serves the
            release.
        store: The packed store.
        links: Its links (:py:class:`ServedLinks`).
        holders: The holders of the parts (:py:func:`part_holders`).
        label_names: The names of the databases' label rows.
        records: The databases of the records class (nodes and key rows, no link).
        spellings: Per key database, its measured boundaries (``key_spellings`` of
            :py:class:`idtrack.build.continuity.Filing`).
        schemes: Per key database, its accession scheme or ``None``
            (``key_schemes`` of :py:class:`idtrack.build.continuity.Filing`).

    Returns:
        RecordKeys: ``kl`` ordered by ``(label, label database, key, key database)``, ``hk`` by ``(key, database, gene,
        object)``, and the counts ``keys_named_by_scheme``, ``rows_label_in_accession_column``, ``keys_outside_scheme``.
    """
    from idtrack.build.continuity import canonical_spelling, identifier_form

    words = links.words
    find = NodeFinder(store)
    index = store.index
    names = store.names
    records = set(records)
    spellings = spellings or {}
    schemes = schemes or {}
    kl_parts: list[tuple] = []
    carriers: list[tuple] = []
    display: list[tuple] = []
    record_parts: list[tuple] = []
    in_column: list[tuple] = []  # (key, db, object, mask): a label in the accession's column at the release
    proper: list[tuple] = []  # (key, db, object, mask): a row of the record at the release
    database_code: dict[str, int] = {}
    canonical_of: dict[tuple[str, str], str] = {}
    written: set[tuple[str, str]] = set()
    outside: set[tuple[str, str]] = set()
    label_in_column = 0

    def code_of(values) -> np.ndarray:
        return np.asarray([database_code.setdefault(v, len(database_code)) for v in values], dtype=np.int64)

    def canonical(value: str, database: str) -> str:
        found = canonical_of.get((value, database))
        if found is None:
            found = canonical_of[(value, database)] = canonical_spelling(value, spellings.get(database, ()))
        return found

    hp_order = np.argsort(holders.hp_part, kind="stable")
    hp_part = holders.hp_part[hp_order].astype(np.int64)
    hp_gene = holders.hp_gene[hp_order].astype(np.int64)
    hp_mask = holders.hp_mask[hp_order]

    def genes_of(objects: np.ndarray, release: int) -> np.ndarray:
        """The gene version that holds each object at the release (``-1`` where none)."""
        genes = np.full(len(objects), -1, dtype=np.int64)
        gene_level = store.ntype[objects] == store.backbone_code
        genes[gene_level] = objects[gene_level]
        first = np.searchsorted(hp_part, objects, side="left")
        last = np.searchsorted(hp_part, objects, side="right")
        for j in np.flatnonzero(~gene_level).tolist():
            for h in range(first[j], last[j]):
                if hp_mask[h, release >> 6] >> np.uint64(release & 63) & np.uint64(1):
                    genes[j] = hp_gene[h]
                    break
        return genes

    for release, rows in rows_of_release:
        if not len(rows):
            continue
        key_db = rows["key_db"].astype(str).to_numpy(dtype=object)
        raw_keys = rows["key"].astype(str).tolist()
        raw_labels = rows["label"].astype(str).tolist()
        canonical_keys = [canonical(k, d) for k, d in zip(raw_keys, key_db.tolist())]
        # a label in the accession's column: the accession repeats the label and is not of the database's scheme
        repeat = np.asarray(
            [
                k == lab and schemes.get(d) is not None and identifier_form(c) != schemes[d]
                for k, lab, c, d in zip(raw_keys, raw_labels, canonical_keys, key_db.tolist())
            ],
            dtype=bool,
        ).reshape(len(rows))
        objects = np.asarray([index.get(g, -1) for g in rows["graph_id"].tolist()], dtype=np.int64)
        labels = np.asarray([find(v) for v in raw_labels], dtype=np.int64)
        keys = np.asarray([find(v) for v in canonical_keys], dtype=np.int64)
        label_db = rows["label_db"].astype(str).to_numpy(dtype=object)
        is_record = np.asarray([d in records for d in key_db.tolist()], dtype=bool).reshape(len(rows))
        for k, c, d, rep in zip(raw_keys, canonical_keys, key_db.tolist(), repeat.tolist()):
            if rep:
                label_in_column += 1
                continue
            written.add((d, k))
            if schemes.get(d) is not None and identifier_form(c) != schemes[d]:
                outside.add((d, c))
        present = (objects >= 0) & (keys >= 0)
        bit = bits_of(np.full(len(rows), int(release)), words)
        # what the rows say of each attachment at the release: a label in the accession's column, or the record
        for chosen, sink in ((present & repeat, in_column), (present & ~repeat, proper)):
            sink.append((keys[chosen], code_of(key_db[chosen]), objects[chosen], bit[chosen]))
        usable = present & ~repeat
        key_holds = np.zeros(len(rows), dtype=np.bool_)
        holds = np.zeros(len(rows), dtype=np.bool_)
        for database in sorted(set(label_db[usable & (labels >= 0)].tolist())):
            at = np.flatnonzero(usable & (labels >= 0) & (label_db == database))
            holds[at] = (_edge_masks(links, database, labels[at], objects[at]) & bit[at]).any(axis=1)
        for database in sorted(set(key_db[usable].tolist())):
            at = np.flatnonzero(usable & (key_db == database))
            if database in records:
                key_holds[at] = True  # the paired row on the serving assembly is the attachment
            else:
                key_holds[at] = (_edge_masks(links, database, keys[at], objects[at]) & bit[at]).any(axis=1)
        # the holders of a record of the records class: its paired rows
        attached = usable & is_record
        if attached.any():
            genes = genes_of(objects[attached], int(release))
            known = genes >= 0
            record_parts.append(
                (keys[attached][known], code_of(key_db[attached][known]), genes[known], objects[attached][known],
                 bit[attached][known])
            )  # fmt: skip
        # a row whose label and accession are one node names no record apart from the label, under whatever names
        both = holds & key_holds & (labels != keys)
        kl_parts.append((labels[both], code_of(label_db[both]), keys[both], code_of(key_db[both]), bit[both]))
        genes = genes_of(objects[both], int(release))
        known = genes >= 0
        carriers.append(
            (
                labels[both][known],
                code_of(label_db[both][known]),
                keys[both][known],
                code_of(key_db[both][known]),
                genes[known],
                bit[both][known],
            )
        )
        shown_rows = rows["is_display"].to_numpy(dtype=bool) & key_holds
        display.append((keys[shown_rows], code_of(key_db[shown_rows]), objects[shown_rows], bit[shown_rows]))

    def joined(parts: list[tuple], columns: int) -> tuple[list[np.ndarray], np.ndarray]:
        if not parts:
            return [np.zeros(0, dtype=np.int64)] * columns, np.zeros((0, words), dtype=np.uint64)
        return grouped_masks(
            [np.concatenate([p[i] for p in parts]) for i in range(columns)], np.concatenate([p[-1] for p in parts])
        )

    (kl_label, kl_label_db, kl_key, kl_db), kl_mask = joined(kl_parts, 4)
    (c_label, c_label_db, c_key, c_db, c_gene), c_mask = joined(carriers, 5)
    (d_key, d_db, d_gene), d_mask = joined(display, 3)
    # the releases at which only a label in the accession's column attaches a string to an object: no holder then
    (col_key, col_db, col_object), col_mask = joined(in_column, 3)
    (ok_key, ok_db, ok_object), ok_mask = joined(proper, 3)
    not_held: dict[tuple[int, int, int], int] = {}
    for k, d, o, m in zip(col_key.tolist(), col_db.tolist(), col_object.tolist(), _rows_to_ints(col_mask)):
        not_held[(k, d, o)] = m
    for k, d, o, m in zip(ok_key.tolist(), ok_db.tolist(), ok_object.tolist(), _rows_to_ints(ok_mask)):
        if (k, d, o) in not_held:
            not_held[(k, d, o)] &= ~m

    # holders of every key: the links of a database of the identifier class, the paired rows of the records class
    parts: list[tuple] = list(record_parts)
    for database in key_database_names(links.databases, label_names):
        if database in records:
            continue
        src, dst, masks = links.of(database)
        external = store.ntype[src] == store.external_code
        src, dst, masks = src[external], dst[external], masks[external]
        code = database_code.setdefault(database, len(database_code))
        if not_held:
            dropped = masks_of(
                [not_held.get((int(k), code, int(o)), 0) for k, o in zip(src.tolist(), dst.tolist())], words
            )
            masks = masks & ~dropped
        gene_level = store.ntype[dst] == store.backbone_code
        parts.append((src[gene_level], np.full(int(gene_level.sum()), code), dst[gene_level], dst[gene_level],
                      masks[gene_level]))  # fmt: skip
        part_src, part_dst, part_masks = src[~gene_level], dst[~gene_level], masks[~gene_level]
        first = np.searchsorted(hp_part, part_dst, side="left")
        last = np.searchsorted(hp_part, part_dst, side="right")
        count = last - first
        at = np.repeat(np.arange(len(part_src)), count)
        holder_rows = (
            np.concatenate([np.arange(a, b) for a, b in zip(first.tolist(), last.tolist()) if b > a])
            if count.sum()
            else np.zeros(0, dtype=np.int64)
        )
        held = part_masks[at] & hp_mask[holder_rows]
        parts.append((part_src[at], np.full(len(at), code), hp_gene[holder_rows], part_dst[at], held))
    (hk_key, hk_db, hk_gene, hk_object), hk_mask = joined(parts, 4)
    keep = hk_mask.any(axis=1)
    hk_key, hk_db, hk_gene, hk_object, hk_mask = (
        hk_key[keep],
        hk_db[keep],
        hk_gene[keep],
        hk_object[keep],
        hk_mask[keep],
    )
    hk_own = _own_releases(store, names, hk_key, hk_db, hk_gene, hk_mask, (d_key, d_db, d_gene, d_mask))

    databases = sorted(database_code)
    recode = np.zeros(max(len(database_code), 1), dtype=np.int64)
    for name, old in database_code.items():
        recode[old] = databases.index(name)
    kl = _reordered([kl_label, recode[kl_label_db], kl_key, recode[kl_db]], [kl_mask])
    hk = _reordered([hk_key, recode[hk_db], hk_gene, hk_object], [hk_mask, hk_own])
    carried = _reordered([c_label, recode[c_label_db], c_key, recode[c_db], c_gene], [c_mask])
    named_by_scheme = {
        (d, c) for (k, d), c in canonical_of.items() if d in records and (d, c) not in written and (d, k) in written
    }
    return RecordKeys(
        kl[0][0].astype(np.int32),
        kl[0][1].astype(np.int32),
        kl[0][2].astype(np.int32),
        kl[0][3].astype(np.int32),
        kl[1][0],
        hk[0][0].astype(np.int32),
        hk[0][1].astype(np.int32),
        hk[0][3].astype(np.int32),
        hk[0][2].astype(np.int32),
        hk[1][0],
        hk[1][1],
        databases,
        (tuple(carried[0]), carried[1][0]),
        {
            "keys_named_by_scheme": len(named_by_scheme),
            "rows_label_in_accession_column": label_in_column,
            "keys_outside_scheme": len(outside),
        },
    )


def _reordered(keys: list[np.ndarray], masks: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return rows sorted by their key columns (the first first), with their mask columns in the same order."""
    if not len(keys[0]):
        return keys, masks
    order = np.lexsort(tuple(reversed(keys)))
    return [k[order] for k in keys], [m[order] for m in masks]


def _own_releases(store, names, key, db, gene, mask, display) -> np.ndarray:
    """Return, per holder row of a key, the releases at which the record is the gene's own (:py:func:`record_keys`)."""
    words = mask.shape[1] if mask.ndim == 2 else 1
    own = np.zeros_like(mask)
    if not len(key):
        return own
    non_reference = {node: releases.mask for node, releases in store.non_reference.items()}
    shown: dict[tuple[int, int, int], int] = {}
    d_key, d_db, d_gene, d_mask = display
    for k, d, g, m in zip(d_key.tolist(), d_db.tolist(), d_gene.tolist(), _rows_to_ints(d_mask)):
        shown[(k, d, g)] = shown.get((k, d, g), 0) | m
    stable_of: dict[int, str] = {}
    masks = _rows_to_ints(mask)
    groups = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]) | (db[1:] != db[:-1])])
    bounds = np.r_[groups, len(key)]
    for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        on_reference: dict[str, int] = {}
        for row in range(a, b):
            g = int(gene[row])
            stable = stable_of.get(g)
            if stable is None:
                stable = stable_of[g] = ids.split(names[g])[0]
            on_reference[stable] = on_reference.get(stable, 0) | (masks[row] & ~non_reference.get(g, 0))
        seen = several = 0
        for m in on_reference.values():
            several |= seen & m
            seen |= m
        for row in range(a, b):
            g = int(gene[row])
            mine = on_reference[stable_of[g]]
            others = several | (seen & ~mine)
            value = masks[row] & (~others | shown.get((int(key[row]), int(db[row]), g), 0))
            for word in range(words):
                own[row, word] = (value >> (64 * word)) & 0xFFFFFFFFFFFFFFFF
    return own


def _rows_to_ints(rows: np.ndarray) -> list[int]:
    """Return masks stored as rows of words as Python integers."""
    if not len(rows):
        return []
    value = rows[:, 0].astype(object)
    for word in range(1, rows.shape[1]):
        value = value | (rows[:, word].astype(object) << (64 * word))
    return value.tolist()


# ---------------------------------------------------------------------------------------------- 1.5 meanings


class Meanings(NamedTuple):
    """Per label, the releases over which it denotes one entity of its issuer (graph format, section 1.5).

    The fields:

    - ``mn_label``: int32 ``[N]``: the label's external node.
    - ``mn_db``: int32 ``[N]``: the code of the database its rows are filed under.
    - ``mn_key``: int32 ``[N]``: the key the label denotes in this meaning; ``-1`` for a meaning without a record.
    - ``mn_key_db``: int32 ``[N]``: the key's database code; ``-1`` likewise.
    - ``mn_gene``: int32 ``[N]``: for a meaning without a record, the base gene node of the gene id that carries the label
      at the meaning's first release (the least where several); ``-1`` for a meaning with a record.
    - ``mn_mask``: uint64 ``[N, W]``: the releases of the meaning.
    - ``databases``: The database names of the codes, sorted.
    - ``report``: Counts: labels, meanings with and without a record, groups that join several keys' meanings.
    """

    mn_label: np.ndarray
    mn_db: np.ndarray
    mn_key: np.ndarray
    mn_key_db: np.ndarray
    mn_gene: np.ndarray
    mn_mask: np.ndarray
    databases: list[str]
    report: dict


def place_keys(store) -> dict[str, set[tuple]]:
    """Return, per gene stable id, its places as the keys of identity: on its own assembly and carried onto later ones.

    Two places are identical when assembly, region, strand, first and last base are equal; a place of an earlier
    assembly is compared through its places carried by Ensembl's chain onto the later assembly.
    """
    found: dict[str, set[tuple]] = {}
    for table in (store.places, store.carried):
        for j, node in enumerate(table.node.tolist()):
            key = (
                int(table.assembly[j]),
                table.regions[int(table.region[j])],
                int(table.strand[j]),
                int(table.start[j]),
                int(table.end[j]),
            )
            found.setdefault(ids.split(store.names[node])[0], set()).add(key)
    return found


def meanings(
    store, links: ServedLinks, holders: PartHolders, keys: RecordKeys, label_names: Collection[str], joined: Mapping
) -> Meanings:
    """Return the meanings of every label: the releases over which it denotes one entity of its issuer.

    The rule, per label and database its rows are filed under: (1) every key that shares a row with the label
    (``kl``) is one meaning, over all releases at which they share one; a change of the gene id that carries the key
    is no change of meaning. (2) At the releases at which the label is attached without a key (a name only Ensembl
    displays; an issuer whose accession rows the graph does not hold then), the gene stable ids that carry it there are
    grouped, two ids being one entity when Ensembl's gene history joins them or two of their places are identical
    (:py:func:`place_keys`), closed transitively inside the label's holders; a group one of whose ids carries the label
    with a key at another release joins that key's meaning (each such key's, where it carried several); each other
    group is a meaning of its own. Two meanings of one label may hold one release (a label on two records at once).

    Args:
        store: The packed store.
        links: Its links (:py:class:`ServedLinks`).
        holders: The holders of the parts (:py:func:`part_holders`).
        keys: The record keys (:py:func:`record_keys`), whose ``carriers`` say which gene carried a label with a key.
        label_names: The names of the databases' label rows (synonyms' databases carry the synonym prefix).
        joined: ``{gene stable id: the stable ids Ensembl's history joins to it}`` (:py:func:`store_gene_facts`).

    Returns:
        Meanings: Ordered by ``(label, database, first release, key, key's database, gene)``, strictly.
    """
    words = links.words
    names = store.names
    labels_of = set(label_names)
    databases = [d for d in links.databases if d in labels_of or (ids.is_synonym_database(d))]
    hp_order = np.argsort(holders.hp_part, kind="stable")
    hp_part = holders.hp_part[hp_order].astype(np.int64)
    hp_gene = holders.hp_gene[hp_order].astype(np.int64)
    hp_mask = holders.hp_mask[hp_order]
    stable_of: dict[int, str] = {}

    def stable(node: int) -> str:
        found = stable_of.get(node)
        if found is None:
            found = stable_of[node] = ids.split(names[node])[0]
        return found

    # what keys say: per (label, database) the keys' masks, and per (label, database, key) the stable ids carrying it
    kl_masks: dict[tuple[int, str], dict[tuple[int, str], int]] = {}
    for label, db, key, key_db, mask in zip(
        keys.kl_label.tolist(),
        keys.kl_label_db.tolist(),
        keys.kl_key.tolist(),
        keys.kl_db.tolist(),
        _rows_to_ints(keys.kl_mask),
    ):
        kl_masks.setdefault((label, keys.databases[db]), {})[(key, keys.databases[key_db])] = mask
    with_key: dict[tuple[int, str, str], set[tuple[int, str]]] = {}
    (c_label, c_db, c_key, c_key_db, c_gene), _c_mask = keys.carriers
    for label, db, key, key_db, gene in zip(c_label.tolist(), c_db.tolist(), c_key.tolist(), c_key_db.tolist(),
                                            c_gene.tolist()):  # fmt: skip
        with_key.setdefault((label, keys.databases[db], stable(gene)), set()).add((key, keys.databases[key_db]))
    places = None
    rows: list[tuple[int, str, int, int, str, int, int]] = []  # label, db, first release, key, key db, gene, mask
    report = {"labels": 0, "meanings_with_a_record": 0, "meanings_without": 0, "groups_joining_several_keys": 0}
    for database in databases:
        src, dst, masks = links.of(database)
        external = store.ntype[src] == store.external_code
        src, dst, masks = src[external], dst[external], masks[external]
        gene_level = store.ntype[dst] == store.backbone_code
        lab = [src[gene_level]]
        gen = [dst[gene_level]]
        msk = [masks[gene_level]]
        part_src, part_dst, part_masks = src[~gene_level], dst[~gene_level], masks[~gene_level]
        first = np.searchsorted(hp_part, part_dst, side="left")
        last = np.searchsorted(hp_part, part_dst, side="right")
        count = last - first
        at = np.repeat(np.arange(len(part_src)), count)
        holder_rows = (
            np.concatenate([np.arange(a, b) for a, b in zip(first.tolist(), last.tolist()) if b > a])
            if count.sum()
            else np.zeros(0, dtype=np.int64)
        )
        lab.append(part_src[at])
        gen.append(hp_gene[holder_rows])
        msk.append(part_masks[at] & hp_mask[holder_rows])
        (label_col, gene_col), carry = grouped_masks([np.concatenate(lab), np.concatenate(gen)], np.concatenate(msk))
        carry_ints = _rows_to_ints(carry)
        bounds = np.r_[np.flatnonzero(np.r_[True, label_col[1:] != label_col[:-1]]), len(label_col)]
        for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            label = int(label_col[a])
            per_stable: dict[str, int] = {}
            least_gene: dict[str, int] = {}
            for row in range(a, b):
                if carry_ints[row]:
                    s = stable(int(gene_col[row]))
                    per_stable[s] = per_stable.get(s, 0) | carry_ints[row]
            if not per_stable:
                continue
            report["labels"] += 1
            key_masks = kl_masks.get((label, database), {})
            meaning_mask = {**key_masks}
            with_keys = 0
            for m in key_masks.values():
                with_keys |= m
            attached = 0
            for m in per_stable.values():
                attached |= m
            without = attached & ~with_keys
            if without:
                holders_there = {s: m & without for s, m in per_stable.items() if m & without}
                if places is None:
                    places = place_keys(store)
                groups = _entities(holders_there, joined, places)
                for group in groups:
                    releases = 0
                    for s in group:
                        releases |= holders_there[s]
                    carried_keys = set()
                    for s in group:
                        carried_keys |= with_key.get((label, database, s), set())
                    if carried_keys:
                        if len(carried_keys) > 1:
                            report["groups_joining_several_keys"] += 1
                        for k in carried_keys:
                            meaning_mask[k] = meaning_mask.get(k, 0) | releases
                        continue
                    first_release = (releases & -releases).bit_length() - 1
                    there = [s for s in group if holders_there[s] >> first_release & 1]
                    for s in there:
                        least_gene.setdefault(s, store.index[s])
                    gene = min(least_gene[s] for s in there)
                    rows.append((label, database, first_release, -1, "", gene, releases))
                    report["meanings_without"] += 1
            for (key, key_db), m in meaning_mask.items():
                rows.append((label, database, (m & -m).bit_length() - 1, key, key_db, -1, m))
                report["meanings_with_a_record"] += 1
    names_used = sorted({r[1] for r in rows} | {r[4] for r in rows if r[4]})
    code = {name: i for i, name in enumerate(names_used)}
    rows.sort(key=lambda r: (r[0], code[r[1]], r[2], r[3], code[r[4]] if r[4] else -1, r[5]))
    n = len(rows)
    return Meanings(
        np.asarray([r[0] for r in rows], dtype=np.int32).reshape(n),
        np.asarray([code[r[1]] for r in rows], dtype=np.int32).reshape(n),
        np.asarray([r[3] for r in rows], dtype=np.int32).reshape(n),
        np.asarray([code[r[4]] if r[4] else -1 for r in rows], dtype=np.int32).reshape(n),
        np.asarray([r[5] for r in rows], dtype=np.int32).reshape(n),
        masks_of([r[6] for r in rows], words),
        names_used,
        report,
    )


def _entities(holders: Mapping[str, int], joined: Mapping, places: Mapping[str, set]) -> list[list[str]]:
    """Group gene stable ids into entities: joined by Ensembl's history or by an identical place, transitively."""
    parent = {s: s for s in holders}

    def root(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    def union(a: str, b: str) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_place: dict[tuple, str] = {}
    for s in sorted(holders):
        for other in joined.get(s, ()):
            if other in parent:
                union(s, other)
        for key in places.get(s, ()):
            if key in by_place:
                union(s, by_place[key])
            else:
                by_place[key] = s
    groups: dict[str, list[str]] = {}
    for s in sorted(holders):
        groups.setdefault(root(s), []).append(s)
    return [groups[r] for r in sorted(groups)]


def key_databases(keys: RecordKeys, found: Meanings) -> tuple[RecordKeys, Meanings, list[str]]:
    """Return the record keys and the meanings with their database codes in one list (``tables.key_databases``).

    Args:
        keys: :py:func:`record_keys`.
        found: :py:func:`meanings`.

    Returns:
        tuple: The two tables recoded and the sorted names of every database they use.
    """
    names = sorted(set(keys.databases) | set(found.databases))
    position = {name: i for i, name in enumerate(names)}

    def recode(codes: np.ndarray, local: list[str]) -> np.ndarray:
        table = np.asarray([position[name] for name in local] + [-1], dtype=np.int32)
        return table[np.where(codes < 0, len(local), codes)].astype(np.int32)

    (c_label, c_db, c_key, c_key_db, c_gene), c_mask = keys.carriers
    keys = keys._replace(
        kl_label_db=recode(keys.kl_label_db, keys.databases),
        kl_db=recode(keys.kl_db, keys.databases),
        hk_db=recode(keys.hk_db, keys.databases),
        databases=names,
        carriers=((c_label, recode(c_db, keys.databases), c_key, recode(c_key_db, keys.databases), c_gene), c_mask),
    )
    found = found._replace(
        mn_db=recode(found.mn_db, found.databases),
        mn_key_db=recode(found.mn_key_db, found.databases),
        databases=names,
    )
    return keys, found, names


# ---------------------------------------------------------------------------------------------- 1.7 identifier schemes


def _spelling_entry(entry: Mapping) -> dict:
    """Return a measured boundary as the record states it: the share is the lesser of the two that decide."""
    return {
        "form": entry["form"],
        "affix": entry["affix"],
        "side": entry["side"],
        "canonical_form": entry["canonical_form"],
        "older": int(entry["older"]),
        "newer": int(entry["newer"]),
        "links_leaving": int(entry["links_leaving"]),
        "links_moved": int(entry["links_moved"]),
        "links_arriving": int(entry["links_arriving"]),
        "share": float(min(entry["share"], entry["share_arriving"])),
        "joined": bool(entry["joined"]),
    }


def identifier_schemes(
    store,
    links: ServedLinks,
    keys: RecordKeys,
    spellings: Mapping[str, Sequence[Mapping]] | None = None,
    schemes: Mapping[str, str | None] | None = None,
    share: float | None = None,
) -> dict[str, dict]:
    """Return, per database of the graph, the forms of its identifiers, its spellings, its scheme, and embedded schemes.

    ``forms`` are the forms of the database's identifiers (:py:func:`idtrack.build.continuity.identifier_form`) with the
    number of distinct identifiers of each: the nodes of its links, and for a database of the records class its key
    nodes (canonical spellings only). ``spellings`` are the boundaries measured where the leading form of a key
    database's accessions changes, joined or not (:py:func:`idtrack.build.continuity.spelling_boundary`), and
    ``scheme`` its accession scheme (``None`` for a database without one, or that holds no keys).

    An entry of ``embeds`` says that identifiers are ``<prefix><an accession of "database">``, measured among the
    identifiers of one form (at least ``share`` of them, :py:data:`idtrack.build.continuity.SCHEME_SHARE`), or ``<an
    accession of "database"><suffix>`` (the suffix given by its form), measured among all identifiers of the database
    (at least that share of them; the entry's ``form`` is then ``""``); an entry rests on more than one identifier, and
    ``rows`` is the number of distinct identifiers that fit. Both are measured over the label and the accession of one
    row (``kl``: NCBI's ``LOC<gene id>``) and over the accessions of two databases that Ensembl attaches to one object
    at one release (an isoform accession ``<accession>-<n>``).

    Args:
        store: The packed store.
        links: Its links.
        keys: The record keys (:py:func:`record_keys`).
        spellings: Per key database, its measured boundaries.
        schemes: Per key database, its accession scheme.
        share: The least share; :py:data:`idtrack.build.continuity.SCHEME_SHARE` by default.

    Returns:
        dict: ``{database: {"forms": {form: identifiers}, "embeds": [{"form", "prefix", "suffix", "database", "rows",
        "share"}, ...], "spellings": [...], "scheme": str | None}}``, databases and forms sorted.
    """
    from idtrack.build import continuity

    least = continuity.SCHEME_SHARE if share is None else share
    names = store.names
    spellings = spellings or {}
    schemes = schemes or {}
    form_of: dict[int, str] = {}

    def form(node: int) -> str:
        found = form_of.get(node)
        if found is None:
            found = form_of[node] = continuity.identifier_form(names[node].removeprefix(ids.SYNONYM_PREFIX))
        return found

    nodes_of: dict[str, set[int]] = {}
    for database in links.databases:
        src, _dst, _masks = links.of(database)
        found = set(np.unique(src[store.ntype[src] == store.external_code]).tolist())
        if found:
            nodes_of[database] = found
    for key, db in zip(keys.hk_key.tolist(), keys.hk_db.tolist()):
        database = keys.databases[db]
        if database not in links.databases:  # a database of the records class: its key nodes
            nodes_of.setdefault(database, set()).add(key)
    result: dict[str, dict] = {}
    for database, found in nodes_of.items():
        counts: dict[str, int] = {}
        for node in found:
            counts[form(node)] = counts.get(form(node), 0) + 1
        result[database] = {
            "forms": dict(sorted(counts.items())),
            "embeds": [],
            "spellings": [_spelling_entry(e) for e in spellings.get(database, ())],
            "scheme": schemes.get(database),
        }
    for database in set(spellings) | set(schemes):
        result.setdefault(
            database,
            {"forms": {}, "embeds": [], "spellings": [_spelling_entry(e) for e in spellings.get(database, ())],
             "scheme": schemes.get(database)},
        )  # fmt: skip

    prefixed: dict[tuple[str, str, str], dict[str, set[int]]] = {}  # (database, form, other) -> prefix -> identifiers
    suffixed: dict[tuple[str, str], dict[str, set[int]]] = {}  # (database, other) -> suffix form -> identifiers

    def compare(node: int, database: str, accession_node: int, other: str) -> None:
        text, accession = names[node].removeprefix(ids.SYNONYM_PREFIX), names[accession_node]
        if node == accession_node or len(text) <= len(accession):
            return
        if text.endswith(accession):
            prefixed.setdefault((database, form(node), other), {}).setdefault(text[: -len(accession)], set()).add(node)
        elif text.startswith(accession):
            suffix = continuity.identifier_form(text[len(accession) :])
            suffixed.setdefault((database, other), {}).setdefault(suffix, set()).add(node)

    # a label against the accession of its own row
    for label, db, key, key_db in zip(
        keys.kl_label.tolist(), keys.kl_label_db.tolist(), keys.kl_key.tolist(), keys.kl_db.tolist()
    ):
        compare(label, keys.databases[db], key, keys.databases[key_db])
    # the accessions of two databases on one object: one an accession of the other with a suffix
    by_object: dict[int, set[tuple[int, str]]] = {}
    for key, db, obj in zip(keys.hk_key.tolist(), keys.hk_db.tolist(), keys.hk_object.tolist()):
        by_object.setdefault(obj, set()).add((key, keys.databases[db]))
    for held in by_object.values():
        if len({d for _k, d in held}) < 2:
            continue
        for key, database in held:
            for other_key, other in held:
                if other != database and names[key].startswith(names[other_key]):
                    compare(key, database, other_key, other)

    def total(database: str, shape: str | None) -> int:
        forms = result.get(database, {}).get("forms", {})
        return int(forms.get(shape, 0)) if shape is not None else int(sum(forms.values()))

    for (database, shape, other), by_prefix in sorted(prefixed.items()):
        prefix, members = max(sorted(by_prefix.items()), key=lambda item: len(item[1]))
        whole = total(database, shape)
        if len(members) > 1 and whole and len(members) >= least * whole:
            result[database]["embeds"].append(
                {"form": shape, "prefix": prefix, "suffix": "", "database": other, "rows": len(members),
                 "share": round(len(members) / whole, 6)}  # fmt: skip
            )
    for (database, other), by_suffix in sorted(suffixed.items()):
        suffix, members = max(sorted(by_suffix.items()), key=lambda item: len(item[1]))
        whole = total(database, None)
        if len(members) > 1 and whole and len(members) >= least * whole:
            result[database]["embeds"].append(
                {"form": "", "prefix": "", "suffix": suffix, "database": other, "rows": len(members),
                 "share": round(len(members) / whole, 6)}  # fmt: skip
            )
    for entry in result.values():
        entry["embeds"].sort(key=lambda e: (e["form"], e["database"], e["prefix"], e["suffix"]))
    return dict(sorted(result.items()))


# ---------------------------------------------------------------------------------------------- 1.10 gene facts


class GeneFactsTable(NamedTuple):
    """The facts of every gene stable id that the one rule of a gene compares (graph format, section 1.10).

    One row per gene stable id (:py:class:`idtrack.graph.genes.GeneFacts`, every version together), its places as
    segment rows, the names of its whole sequences, and the pairs of ids that Ensembl's history joins.

    The fields:

    - ``facts_gene``: int32 ``[G]``: the base gene node, ascending.
    - ``facts_alive``: uint64 ``[G, W]``: :py:attr:`GeneFacts.alive`.
    - ``facts_outside``: uint64 ``[G, W]``: :py:attr:`GeneFacts.outside_at`.
    - ``facts_flags``: uint8 ``[G]``: bit 0 ``placed``, bit 1 ``sequences`` is not ``None``, bit 2 ``region_sequences``
      is not ``None``.
    - ``facts_seg_gene``: int32 ``[S]``: the row of ``facts_gene``, ascending.
    - ``facts_seg_kind``: int8 ``[S]``: 0 a place on the reference sequence (``spans``), 1 a carried place
      (``carried``), 2 a region a copy stands for (``regions``).
    - ``facts_seg_assembly``: int32 ``[S]``: the assembly key.
    - ``facts_seg_region``: int32 ``[S]``: the region's code in ``regions``.
    - ``facts_seg_start``: int64 ``[S]``: the first base.
    - ``facts_seg_end``: int64 ``[S]``: the last base.
    - ``facts_seg_strand``: int8 ``[S]``: ``1``, ``-1``; ``0`` for kind 2.
    - ``facts_seg_mask``: uint64 ``[S, W]``: kind 0: the releases of the span; else zero.
    - ``facts_seq_gene``: int32 ``[Q]``: the row of ``facts_gene``.
    - ``facts_seq_kind``: int8 ``[Q]``: 0 a name of ``sequences``, 1 of ``region_sequences``.
    - ``facts_seq_name``: int32 ``[Q]``: the name's code in ``regions``.
    - ``facts_join_a``: int32 ``[J]``: the row of one id that an event edge joins to another.
    - ``facts_join_b``: int32 ``[J]``: the row of the other (``a < b``; each pair once).
    - ``regions``: The names of the regions and sequences, sorted (``tables.facts_regions``).
    """

    facts_gene: np.ndarray
    facts_alive: np.ndarray
    facts_outside: np.ndarray
    facts_flags: np.ndarray
    facts_seg_gene: np.ndarray
    facts_seg_kind: np.ndarray
    facts_seg_assembly: np.ndarray
    facts_seg_region: np.ndarray
    facts_seg_start: np.ndarray
    facts_seg_end: np.ndarray
    facts_seg_strand: np.ndarray
    facts_seg_mask: np.ndarray
    facts_seq_gene: np.ndarray
    facts_seq_kind: np.ndarray
    facts_seq_name: np.ndarray
    facts_join_a: np.ndarray
    facts_join_b: np.ndarray
    regions: list[str]


def store_gene_facts(store, repeats, exceptions) -> tuple[dict, dict]:
    """Return the facts of every gene by stable id and the ids Ensembl's history joins, from a packed store.

    The facts are those a built graph holds (:py:meth:`idtrack.TheGraph.count_genes`): every gene version's places with
    the kinds of their regions and their releases (a version lives at the releases of its places), the releases at
    which it lies outside the reference sequence, its places carried onto later assemblies, and Ensembl's history
    between two gene versions; they are assembled by the one function of the rule
    (:py:func:`idtrack.graph.genes.facts_by_stable_id`).

    Args:
        store: The packed store.
        repeats: The organism's regions that repeat another (:py:func:`idtrack.organisms.pseudoautosomal_repeats`).
        exceptions: Ensembl's assembly exceptions by assembly and region (:py:data:`idtrack.graph.genes.Exceptions`).

    Returns:
        tuple: ``{stable id: GeneFacts}`` and ``{stable id: the stable ids the history joins to it}``.

    Raises:
        IntegrityError: If a gene version of the store holds no place (a built graph places every version).
    """
    from idtrack.graph import genes as genes_rule
    from idtrack.graph.store import _words_to_masks

    names = store.names
    per_version: dict[str, list[tuple]] = {}
    table = store.places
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
    history: set[tuple[str, str]] = set()
    if store.backbone_code >= 0:
        versions = np.flatnonzero(store.ntype == store.backbone_code).tolist()
        unplaced = [
            names[i]
            for i in versions
            if ids.is_versioned_name(names[i])
            and ids.split(names[i])[1] not in ids.SENTINEL_VERSIONS
            and names[i] not in per_version
        ]
        if unplaced:
            raise IntegrityError(f"Gene versions of the graph hold no place: {unplaced[:5]}.")
        steps = np.flatnonzero(store.e_kind == _KIND_HISTORY)
        src, dst = store.e_src[steps], store.e_dst[steps]
        keep = (store.ntype[src] == store.backbone_code) & (store.ntype[dst] == store.backbone_code) & (src != dst)
        history = {(names[a], names[b]) for a, b in set(zip(src[keep].tolist(), dst[keep].tolist()))}
    outside = {names[node]: releases.mask for node, releases in store.non_reference.items()}
    carried: dict[str, list[tuple]] = {}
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
    return genes_rule.facts_by_stable_id(per_version, outside, history, repeats, None, (), carried, exceptions)


def gene_facts(facts: Mapping, joined: Mapping, number: Mapping[str, int], words: int) -> GeneFactsTable:
    """Return the facts of every gene stable id as the arrays of the graph file.

    Args:
        facts: ``{stable id: GeneFacts}`` (:py:func:`store_gene_facts`).
        joined: ``{stable id: the stable ids Ensembl's history joins to it}``.
        number: The node number of every node name (the base gene nodes among them).
        words: The number of words of a release mask.

    Returns:
        GeneFactsTable: The rows; segment rows ordered by ``(gene, kind, assembly, region, start, end, strand)`` and,
        where a gene holds one place on the reference sequence at releases of two versions, by the mask; name rows by
        ``(gene, kind, name)``; join rows by ``(a, b)``.

    Raises:
        IntegrityError: If a stable id has no base gene node, or the history joins an id that has no facts.
    """
    missing = [s for s in facts if s not in number]
    if missing:
        raise IntegrityError(f"Gene stable ids without a base gene node: {missing[:5]}.")
    stable_ids = sorted(facts, key=lambda s: number[s])
    row_of = {s: i for i, s in enumerate(stable_ids)}
    names: set[str] = set()
    for s in stable_ids:
        one = facts[s]
        names.update(segment[0] for _a, segment, _m in one.spans)
        names.update(segment[0] for segments in one.carried.values() for segment in segments)
        names.update(region[0] for found in one.regions.values() for region in found)
        names.update(one.sequences or ())
        names.update(one.region_sequences or ())
    regions = sorted(names)
    code = {name: i for i, name in enumerate(regions)}
    segments: list[tuple] = []
    sequences: list[tuple[int, int, int]] = []
    for g, s in enumerate(stable_ids):
        one = facts[s]
        for assembly, (region, start, end, strand), mask in one.spans:
            segments.append((g, 0, int(assembly), code[region], int(start), int(end), int(strand), int(mask)))
        for assembly, found in one.carried.items():
            for region, start, end, strand in found:
                segments.append((g, 1, int(assembly), code[region], int(start), int(end), int(strand), 0))
        for assembly, found in one.regions.items():
            for region, start, end in found:
                segments.append((g, 2, int(assembly), code[region], int(start), int(end), 0, 0))
        sequences.extend((g, 0, code[name]) for name in one.sequences or ())
        sequences.extend((g, 1, code[name]) for name in one.region_sequences or ())
    segments.sort()
    sequences.sort()
    pairs: set[tuple[int, int]] = set()
    for s, others in joined.items():
        for other in others:
            if s not in row_of or other not in row_of:
                raise IntegrityError(f"Ensembl's history joins {s!r} and {other!r}, and one of them has no facts.")
            a, b = row_of[s], row_of[other]
            if a != b:
                pairs.add((min(a, b), max(a, b)))
    join = sorted(pairs)

    def column(rows: list[tuple], i: int, dtype) -> np.ndarray:
        return np.asarray([r[i] for r in rows], dtype=dtype).reshape(len(rows))

    flags = [
        (1 if facts[s].placed else 0)
        | (2 if facts[s].sequences is not None else 0)
        | (4 if facts[s].region_sequences is not None else 0)
        for s in stable_ids
    ]
    return GeneFactsTable(
        np.asarray([number[s] for s in stable_ids], dtype=np.int32).reshape(len(stable_ids)),
        masks_of([facts[s].alive for s in stable_ids], words),
        masks_of([facts[s].outside_at for s in stable_ids], words),
        np.asarray(flags, dtype=np.uint8).reshape(len(stable_ids)),
        column(segments, 0, np.int32),
        column(segments, 1, np.int8),
        column(segments, 2, np.int32),
        column(segments, 3, np.int32),
        column(segments, 4, np.int64),
        column(segments, 5, np.int64),
        column(segments, 6, np.int8),
        masks_of([r[7] for r in segments], words),
        column(sequences, 0, np.int32),
        column(sequences, 1, np.int8),
        column(sequences, 2, np.int32),
        column(join, 0, np.int32),
        column(join, 1, np.int32),
        regions,
    )


__all__ = [
    "GeneFactsTable",
    "HistoryGroups",
    "Meanings",
    "NodeFinder",
    "PartEvents",
    "PartHolders",
    "RecordKeys",
    "ServedLinks",
    "bits_of",
    "gene_facts",
    "grouped_masks",
    "history_groups",
    "identifier_schemes",
    "is_event_edge",
    "key_database_names",
    "key_databases",
    "mask_words",
    "masks_of",
    "meanings",
    "part_events",
    "part_holders",
    "place_keys",
    "placed_part_events",
    "record_keys",
    "store_gene_facts",
]
